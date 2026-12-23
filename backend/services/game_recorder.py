"""Фоновая запись завершённых партий (задача 83).

Принимает полную партию (список ходов UCI + результат), проигрывает её,
оценивает позицию после каждого полухода через Stockfish и классифицирует
ход по падению вероятности победы - той же моделью, что использует разбор
партии. Оценки и классы сохраняются в games + game_moves.

Раньше ход сравнивался с отдельным поиском «лучшего хода», а класс
ставился по сантипешкам (20/50/100/300/500 cp). Из-за этого в уже
проигранной позиции любой ход выглядел «лучшим», и точность по этапам
в профиле была завышена. Теперь достаточно одной оценки на полуход:
соседние оценки и дают потерю игрока.

Запускается через FastAPI BackgroundTasks после ответа клиенту,
чтобы длительная оценка Stockfish (0.5 с на ход) не блокировала запрос.
"""

from datetime import datetime

import chess
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError

from backend.analysis.brilliant import brilliant_sacrifice, sacrifice_candidate
from backend.analysis.classifier import classify_move
from backend.analysis.win_probability import is_decided, player_win_percent
from backend.analysis.engine_eval import ensure_single_line, position_eval
from backend.api_gateway.state import ensure_stockfish, stockfish_lock
from backend.db.session import async_session_factory
from backend.models.game import Game, GameMove
from backend.models.game_mistake import GameMistake
from backend.services.game_mistakes import classify_game_mistake_topic
from backend.services.game_identity import game_fingerprint


def _opening_label(start_fen, moves):
    # Ленивый импорт: opening_explorer не должен загружаться на импорте
    # модуля game_recorder (в нём httpx уже импортирован, но запросов нет).
    from backend.services.opening_explorer import resolve_opening

    try:
        board = chess.Board(start_fen or chess.STARTING_FEN)
        for move in moves:
            board.push_uci(move)
        opening = resolve_opening(board.fen(), moves if not start_fen else None)
    except Exception:
        return None
    if not isinstance(opening, dict):
        return None
    eco = opening.get("eco") or ""
    name = opening.get("name") or opening.get("name_ru") or ""
    name_ru = opening.get("name_ru") or name
    label = f"{eco}: {name_ru or name}"
    return str(label)[:128] or None


# Время поиска на полуход в фоновой записи. Разбор партии использует
# 300 мс, здесь чуть больше: запись идёт в фоне и не мешает клиенту.
SEARCH_MS = 500
# Extra search only on the human player's turns; keeps background analysis bounded.
BRILLIANT_SEARCH_MS = 250


def _start_board(start_fen: str | None) -> chess.Board:
    """Доска с начальной позиции партии, при невалидном FEN - стандартная.

    FEN приходит от клиента и мог сохраниться битым: запись партии не
    должна теряться из-за одной строки, поэтому мусор молча откатывается
    на стандартную расстановку.
    """
    if start_fen:
        try:
            return chess.Board(start_fen)
        except ValueError as exc:
            print(f"[Game analysis] Invalid start FEN; using standard position: {exc}")
    return chess.Board()


def _classify_game(
    moves: list[str],
    start_fen: str | int | None = None,
    evaluate: bool = True,
    search_ms: int = SEARCH_MS,
    player_color: str = "w",
) -> list[dict]:
    """Проигрывает партию и оценивает каждый ход.

    Оценка берётся один раз на позицию: стартовая позиция, затем позиция
    после каждого полухода. Потеря хода - разница соседних оценок от лица
    стороны, делавшей ход; класс - по падению вероятности победы.

    Returns:
        Список записей ходов: fen, uci, san, turn, classification,
        ev_before, ev_after (сантипешки от лица белых), mate.
    """
    # Совместимость с вызовами восстановления _classify_game(moves, search_ms).
    if isinstance(start_fen, int):
        search_ms, start_fen = start_fen, None
    board = _start_board(start_fen)
    try:
        engine = ensure_stockfish() if evaluate else None
    except Exception as exc:
        print(f"[Game analysis] Stockfish unavailable; saving moves without scores: {exc}")
        engine = None
    records: list[dict] = []
    player_turn = chess.WHITE if player_color == "w" else chess.BLACK

    prev_cp: float | None = None
    if engine is not None:
        try:
            with stockfish_lock:
                ensure_single_line(engine)
            prev_cp, _ = position_eval(engine, board, search_ms)
        except Exception as exc:
            print(f"[Game analysis] Stockfish failed; saving moves without scores: {exc}")
            engine = None

    for uci in moves:
        try:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                break
        except ValueError:
            break

        fen_before = board.fen()
        turn = board.turn
        san = board.san(move)
        is_player_move = turn == player_turn
        board_before = board.copy(stack=False) if is_player_move else None

        best_uci = None
        if engine is not None and is_player_move and sacrifice_candidate(board, move)["is_brilliant"]:
            try:
                with stockfish_lock:
                    engine.set_fen_position(fen_before)
                    best_uci = engine.get_best_move_time(BRILLIANT_SEARCH_MS)
            except Exception as exc:
                # Best-move metadata is optional: never lose the whole game record.
                print(f"[Game analysis] Brilliant search failed for {uci}: {exc}")

        board.push(move)

        cp: float | None = None
        mate: int | None = None
        if engine is not None:
            try:
                cp, mate = position_eval(engine, board, search_ms)
            except Exception as exc:
                print(f"[Game analysis] Stockfish failed; saving remaining moves without scores: {exc}")
                engine = None

        classification = None
        diff_cp = None
        if cp is not None and prev_cp is not None:
            classification = classify_move(prev_cp, cp, turn)
            # Потеря в сантипешках от лица ходившей стороны: пригодится
            # для отладки и старых клиентов.
            sign = 1.0 if turn == chess.WHITE else -1.0
            diff_cp = round(max(0.0, (prev_cp - cp) * sign), 1)

        brilliant = {"is_brilliant": False, "sacrifice_value": 0, "reason": None}
        if is_player_move and classification is not None:
            brilliant = brilliant_sacrifice(
                board_before,
                move,
                best_uci=best_uci,
                classification=classification,
            )

        records.append({
            "fen": fen_before,
            "uci": uci,
            "san": san,
            "turn": "w" if turn == chess.WHITE else "b",
            "classification": classification,
            "ev_before": prev_cp,
            "ev_after": cp,
            "mate": mate,
            "diff_cp": diff_cp,
            "best_uci": best_uci,
            "brilliant": brilliant["is_brilliant"],
            "brilliant_reason": brilliant["reason"],
            "sacrifice_value": brilliant["sacrifice_value"],
        })

        if cp is not None:
            prev_cp = cp

    return records


async def record_game(
    moves: list[str],
    user_id: int | None,
    elo: int | None,
    engine: str,
    result: str,
    status: str,
    white: str = "player",
    black: str = "AI",
    start_fen: str | None = None,
    hints_used: int = 0,
    finish_ref: str | None = None,
    client_game_id: str | None = None,
    played_at: datetime | None = None,
) -> bool:
    """Сохраняет партию, ходы и ошибки одной транзакцией. Возвращает True при записи.

    ``start_fen`` - позиция, с которой начата партия (партия из FEN или
    линии дебюта). Ходы проигрываются с неё; невалидный FEN откатывается
    на стандартную расстановку, чтобы партия всё равно сохранилась.
    """
    if not moves:
        return False

    fingerprint = None
    if user_id is not None:
        fingerprint = game_fingerprint(
            engine=engine, elo=elo, result=result, status=status,
            white=white, black=black, moves=moves, client_game_id=client_game_id,
        )

    async def already_recorded(db) -> bool:
        if user_id is None:
            return False
        keys = []
        if finish_ref:
            keys.append(Game.finish_ref == finish_ref)
        if fingerprint is not None:
            keys.append(Game.game_fingerprint == fingerprint)
        if not keys:
            return False
        existing = await db.scalar(
            select(Game.id).where(Game.user_id == user_id, or_(*keys)).limit(1)
        )
        return existing is not None

    # Повторный finish или повторное восстановление из архива.
    if user_id is not None:
        async with async_session_factory() as db:
            if await already_recorded(db):
                return False

    if engine == "import":
        # External archives are evaluated on demand in the review screen.
        classified = await run_in_threadpool(_classify_game, moves, start_fen, False)
    elif black == "player":
        classified = await run_in_threadpool(_classify_game, moves, start_fen, player_color="b")
    elif start_fen:
        classified = await run_in_threadpool(_classify_game, moves, start_fen)
    else:
        classified = await run_in_threadpool(_classify_game, moves)

    async with async_session_factory() as db:
        game = Game(
            opening=_opening_label(start_fen, moves),
            user_id=user_id,
            white=white,
            black=black,
            result=result,
            status=status,
            elo=elo,
            engine=engine,
            hints_used=hints_used,
            finish_ref=finish_ref,
            meta={"start_fen": start_fen} if start_fen else None,
            game_fingerprint=fingerprint,
            **({"created_at": played_at} if played_at is not None else {}),
        )
        db.add(game)
        try:
            await db.flush()
            saved_moves = []
            for i, rec in enumerate(classified, start=1):
                move_row = GameMove(
                    game_id=game.id, move_no=i, fen=rec["fen"], uci=rec["uci"],
                    san=rec["san"], turn=rec["turn"],
                    classification=rec["classification"],
                    ev_before=rec["ev_before"], ev_after=rec["ev_after"],
                    diff_cp=rec["diff_cp"],
                    eval_raw={
                        "model": "win_probability",
                        "mate": rec["mate"],
                        "best_uci": rec.get("best_uci"),
                        "brilliant": bool(rec.get("brilliant")),
                        "brilliant_reason": rec.get("brilliant_reason"),
                        "sacrifice_value": int(rec.get("sacrifice_value") or 0),
                    },
                )
                db.add(move_row)
                saved_moves.append((i, rec, move_row))
            await db.flush()  # game_move_id is now known for unique mistake rows

            if user_id is not None:
                player_color = "w" if white == "player" else "b"
                for i, rec, move_row in saved_moves:
                    if rec["turn"] != player_color:
                        continue  # never save Maia's errors to the user's profile
                    if rec["classification"] not in ("mistake", "blunder"):
                        continue  # invalid/unscored positions must never look scored
                    if rec["ev_before"] is None or rec["ev_after"] is None:
                        continue
                    if is_decided(player_win_percent(
                        rec["ev_before"], player_color == "w"
                    )):
                        continue
                    topic_slug, topic_source = classify_game_mistake_topic(
                        rec["fen"], rec["uci"], rec["ev_after"], rec["mate"]
                    )
                    db.add(GameMistake(
                        user_id=user_id, game_id=game.id, game_move_id=move_row.id,
                        ply=i, fen_before=rec["fen"], played_move_uci=rec["uci"],
                        played_move_san=rec["san"], player_color=player_color,
                        classification=rec["classification"],
                        eval_before_cp=rec["ev_before"], eval_after_cp=rec["ev_after"],
                        loss_cp=rec["diff_cp"] or 0.0,
                        topic_slug=topic_slug, topic_source=topic_source,
                    ))
            await db.commit()
        except IntegrityError:
            # Две фоновые задачи могли проверить одну партию до первого commit.
            await db.rollback()
            if await already_recorded(db):
                return False
            raise
        return True
