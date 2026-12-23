"""Игровые endpoint'ы: легальные ходы, выполнение хода, ход AI."""

import hashlib
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta

import chess
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api_gateway.dependecies import get_current_user, get_optional_current_user
from backend.api_gateway.models import (
    CapturedMaterialRequest,
    CompareMovesRequest,
    FenRequest,
    FenSquare,
    FinishGameRequest,
    GameReviewRequest,
    MoveRequest,
    NewGameRequest,
)
from backend.api_gateway.state import (
    elo_to_temperature,
    ensure_stockfish,
    get_maia3,
    maia3_lock,
    reset_maia3,
    reset_stockfish,
    stockfish_lock,
)
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.game_hint import (
    HINT_LIMIT,
    GameHint,
    is_prefix_of,
    moves_key,
)
from backend.models.user import User
from backend.services.ai_error_log import record_ai_error
from backend.services.game_recorder import record_game
from backend.services.game_review import EngineUnavailable
from backend.services.achievements import MAIA_MILESTONES
from backend.services.gigacoin_service import (
    MAIA_DRAW_COINS,
    MAIA_FAIR_GAP,
    MAIA_LOSS_COINS,
    MAIA_WIN_COINS,
    award_gigacoins,
    charge_maia_loss,
    maia_loss_penalty,
    maia_win_reward,
    maia_level_clear_reward,
)
from backend.services.review_cache import review_game_cached

router = APIRouter(tags=["game"])

# Endpoint активного запроса для журнала ошибок ИИ. ContextVar не меняет
# сигнатуры внутренних функций (их подменяют в тестах) и потокобезопасен:
# sync-эндпоинты выполняются в пуле потоков, у каждого свой контекст.
_AI_ENDPOINT: ContextVar[str | None] = ContextVar("ai_call_endpoint", default=None)


@contextmanager
def _ai_endpoint(endpoint: str | None):
    token = _AI_ENDPOINT.set(endpoint)
    try:
        yield
    finally:
        _AI_ENDPOINT.reset(token)


def _current_ai_endpoint(default: str | None = None) -> str | None:
    return _AI_ENDPOINT.get() or default


LEVELS = [
    {"level": 1, "name": "Новичок", "elo": 1100, "engine": "maia3"},
    {"level": 2, "name": "Любитель", "elo": 1300, "engine": "maia3"},
    {"level": 3, "name": "Клубный", "elo": 1500, "engine": "maia3"},
    {"level": 4, "name": "Опытный", "elo": 1700, "engine": "maia3"},
    {"level": 5, "name": "Сильный", "elo": 1900, "engine": "maia3"},
    {"level": 6, "name": "Мастер", "elo": 2200, "engine": "maia3"},
    {"level": 7, "name": "Гроссмейстер", "elo": 2600, "engine": "maia3"},
    {"level": 8, "name": "Максимум (Stockfish)", "elo": 3600, "engine": "stockfish"},
]
MAIA_PROGRESS_LEVELS = tuple(range(800, 2601, 100))

# Ценность фигур (в пешках) для подсчёта съеденного материала.
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# Буквы фигур в нижнем регистре (как в FEN) для ответа API.
PIECE_LETTERS = {
    chess.PAWN: "p",
    chess.KNIGHT: "n",
    chess.BISHOP: "b",
    chess.ROOK: "r",
    chess.QUEEN: "q",
    chess.KING: "k",
}


@router.get("/api/levels")
def get_levels():
    """Возвращает список доступных уровней игры."""
    return {"levels": LEVELS}


@router.post("/api/legal-moves")
def legal_moves(req: FenSquare):
    """Возвращает все легальные ходы для фигуры на указанном поле."""
    board = chess.Board(req.fen)
    sq = chess.parse_square(req.square)
    moves = [
        chess.square_name(move.to_square)
        for move in board.legal_moves
        if move.from_square == sq
    ]
    return {"moves": moves}


@router.post("/api/move")
def make_move(req: MoveRequest):
    """Выполняет шахматный ход и возвращает новую позицию."""
    board = chess.Board(req.fen)
    from_sq = chess.parse_square(req.from_sq)
    to_sq = chess.parse_square(req.to_sq)

    promo = None
    piece = board.piece_at(from_sq)
    if piece and piece.piece_type == chess.PAWN:
        if chess.square_rank(to_sq) in (0, 7):
            promo_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
            promo = promo_map.get(req.promotion, chess.QUEEN)

    move = chess.Move(from_sq, to_sq, promotion=promo)

    if move not in board.legal_moves:
        return {"error": "Недопустимый ход", "fen": req.fen}

    san = board.san(move)
    board.push(move)

    status = "playing"
    if board.is_checkmate():
        status = "checkmate"
    elif board.is_stalemate():
        status = "stalemate"
    elif board.is_check():
        status = "check"

    return {
        "fen": board.fen(),
        "san": san,
        "status": status,
        "turn": "w" if board.turn == chess.WHITE else "b",
    }


@router.post("/api/stockfish-analysis")
def stockfish_analysis(req: FenRequest):
    """Анализирует позицию 10 секунд: лучший ход + оценка + топ ходов.

    Фронтенд вызывает этот эндпойнт после каждого хода игрока
    и рисует стрелку от from_sq к to_sq на лучший ход.
    """
    board = chess.Board(req.fen)
    if board.is_game_over():
        return {"error": "Партия окончена", "fen": req.fen}

    stockfish = ensure_stockfish()
    if not stockfish:
        record_ai_error(
            component="stockfish",
            provider="stockfish",
            category="model_unavailable",
            message="Stockfish не загружен",
            endpoint="/api/stockfish-analysis",
        )
        return {"error": "Stockfish не загружен", "fen": req.fen}

    try:
        with stockfish_lock:
            print(f"[Analysis] Анализ позиции {req.fen} (10 сек)...")
            stockfish.update_engine_parameters({"UCI_LimitStrength": False})
            stockfish.set_fen_position(req.fen)
            best_uci = stockfish.get_best_move_time(10000)
            evaluation = stockfish.get_evaluation(searchtime=1000)
            print(f"[Analysis] Лучший ход: {best_uci}, оценка: {evaluation}")
    except Exception as e:
        print(f"[Analysis] Ошибка: {e}")
        record_ai_error(
            component="stockfish",
            provider="stockfish",
            message=str(e),
            exc=e,
            endpoint="/api/stockfish-analysis",
        )
        reset_stockfish()
        return {"error": "Stockfish временно недоступен", "fen": req.fen}

    if not best_uci:
        record_ai_error(
            component="stockfish",
            provider="stockfish",
            category="empty_response",
            message="Stockfish не вернул лучший ход",
            endpoint="/api/stockfish-analysis",
        )
        return {"error": "Не удалось найти ход", "fen": req.fen}

    move = chess.Move.from_uci(best_uci)
    from_name = chess.square_name(move.from_square)
    to_name = chess.square_name(move.to_square)

    return {
        "fen": req.fen,
        "best_move": best_uci,
        "from": from_name,
        "to": to_name,
        "san": board.san(move),
        "evaluation": evaluation,
    }


@router.post("/api/maia-move")
@router.post("/api/stockfish-move")
def ai_move(req: FenRequest):
    """Получает ход от AI.

    Maia3 играет как человек заданного Elo (req.elo + req.moves для истории).
    Если выбранный движок недоступен, ход не подменяется другим движком.
    """
    board = chess.Board(req.fen)
    if board.is_game_over():
        return {"error": "Партия окончена", "fen": req.fen}

    with _ai_endpoint(
        "/api/maia-move" if req.engine == "maia3" else "/api/stockfish-move"
    ):
        if req.engine == "maia3":
            move = _maia3_move(req, board)
            if move is None:
                raise HTTPException(
                    status_code=503,
                    detail="Maia3 сейчас недоступна; ход не был выполнен.",
                )
        else:
            move = _stockfish_move(board)
            if move is None:
                print("[AI] Stockfish не вернул ход; запрос отклонён")
                raise HTTPException(
                    status_code=503,
                    detail="Stockfish сейчас недоступен; ход не был выполнен.",
                )

    san = board.san(move)
    from_name = chess.square_name(move.from_square)
    to_name = chess.square_name(move.to_square)
    board.push(move)

    status = "playing"
    if board.is_checkmate():
        status = "checkmate"
    elif board.is_stalemate():
        status = "stalemate"
    elif board.is_check():
        status = "check"

    evaluation = None
    if req.engine == "stockfish":
        sf = ensure_stockfish()
        if sf:
            try:
                with stockfish_lock:
                    sf.set_fen_position(board.fen())
                    evaluation = sf.get_evaluation(searchtime=1000)
                # Движок отвечает от лица стороны, чей ход; шкала у доски
                # ждёт оценку от лица белых, как и /api/eval.
                if evaluation and board.turn == chess.BLACK:
                    evaluation = {
                        "type": evaluation.get("type"),
                        "value": -(evaluation.get("value") or 0),
                    }
            except Exception as e:
                print(f"[Stockfish] Ошибка eval: {e}")
                record_ai_error(
                    component="stockfish",
                    provider="stockfish",
                    message=str(e),
                    exc=e,
                    endpoint="/api/stockfish-move",
                )

    return {
        "fen": board.fen(),
        "san": san,
        "from": from_name,
        "to": to_name,
        "status": status,
        "turn": "w" if board.turn == chess.WHITE else "b",
        "evaluation": evaluation,
        "engine": "maia3" if req.engine == "maia3" else "stockfish",
    }


# Сколько ждём ход Maia3 и сколько раз пробуем.
#
# engine.play() ждёт bestmove без ограничения: зависший процесс держал бы
# не только свой запрос, но и мьютекс движка, а за мьютексом вставали бы
# все следующие ходы - партия «замирала» навсегда.
MAIA3_PLAY_TIMEOUT = 30.0

MAIA3_ATTEMPTS = 2


def _same_position(left: chess.Board, right: chess.Board) -> bool:
    """Совпадают ли позиции, если не смотреть на счётчики FEN.

    Счётчики полуходов и номер хода на игру не влияют: Maia3 запущена с
    include_time_info=False. Поле en passant разные библиотеки заполняют
    по-своему. Сравнение по полной строке FEN из-за этого могло счесть
    верную историю чужой и обнулить её - тогда движок играл вслепую.
    """

    return (
        left.board_fen() == right.board_fen()
        and left.turn == right.turn
        and left.castling_xfen() == right.castling_xfen()
    )


def _history_board(req: FenRequest, board: chess.Board) -> chess.Board:
    """Доска с историей партии: Maia3 запущена с --use-uci-history.

    Контекст передаётся только стеком ходов доски: python-chess сам
    превращает его в "position fen ... moves ...". Без стека движок видит
    текущую позицию, повторённую 8 раз, и резко слабеет.
    """

    if not req.moves:
        return board

    try:
        replay = chess.Board()

        for uci in req.moves:
            replay.push_uci(uci)
    except ValueError as exc:
        print(
            f"[Maia3] Некорректная история ходов ({exc}); "
            "играем без истории - качество хода будет ниже."
        )
        return board

    if _same_position(replay, board):
        return replay

    print(
        "[Maia3] История не сходится с позицией: "
        f"{len(req.moves)} ходов дают {replay.fen()}, а доска {board.fen()}. "
        "Играем без истории - качество хода будет ниже."
    )
    return board


def _play_maia(engine, board: chess.Board, elo: int) -> chess.Move | None:
    """Один ход на готовом движке, с жёстким таймаутом.

    Ход считается в отдельном потоке: python-chess не умеет обрывать
    ожидание bestmove, а зависший движок не должен блокировать сервер.
    """

    import chess.engine

    temperature = elo_to_temperature(elo)
    print(f"[Maia3] Ход на Elo {elo}, temp={temperature}...")

    outcome: dict[str, object] = {}

    def worker() -> None:
        try:
            engine.configure({
                "Elo": elo,
                "SelfElo": elo,
                "OppoElo": elo,
                "Temperature": temperature,
            })

            outcome["move"] = engine.play(
                board,
                limit=chess.engine.Limit(time=3),
            ).move
        except Exception as exc:  # ошибку разбирает вызывающий код
            outcome["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(MAIA3_PLAY_TIMEOUT)

    if thread.is_alive():
        raise TimeoutError(
            f"Maia3 не ответила за {MAIA3_PLAY_TIMEOUT:.0f} с"
        )

    error = outcome.get("error")

    if error is not None:
        raise error

    move = outcome.get("move")

    return move if isinstance(move, chess.Move) else None


def _ask_maia(board: chess.Board, elo: int) -> chess.Move | None:
    """Ход Maia3 с перезапуском движка при сбое.

    Смерть процесса раньше давала 503 на один ход и «висящую» партию:
    мёртвый хэндл оставался в глобальной переменной до следующего
    запроса. Теперь движок перезапускается тут же и ход повторяется.
    Повтор безопасен: история партии приходит в самом запросе.
    """

    last_error: object = None

    for attempt in range(1, MAIA3_ATTEMPTS + 1):

        engine = get_maia3()

        if engine is None:
            print("[Maia3] Недоступна; ход не выполнен")
            record_ai_error(
                component="maia3",
                provider="maia3",
                category="model_unavailable",
                message="Maia3 недоступна; ход не выполнен",
                endpoint=_current_ai_endpoint(),
                meta={"elo": elo, "attempt": attempt},
            )
            return None

        try:
            with maia3_lock():
                return _play_maia(engine, board, elo)
        except Exception as exc:
            last_error = exc
            print(
                f"[Maia3] Ошибка хода (попытка {attempt} из "
                f"{MAIA3_ATTEMPTS}): {exc}"
            )
            record_ai_error(
                component="maia3",
                provider="maia3",
                message=str(exc),
                exc=exc,
                endpoint=_current_ai_endpoint(),
                meta={"elo": elo, "attempt": attempt},
            )
            # Процесс мог умереть (Windows-ошибка канала, OOM) или зависнуть.
            # Держать такой хэндл дальше бессмысленно.
            reset_maia3()

    print(f"[Maia3] Ход не выполнен: {last_error}")
    return None


def _maia3_move(req: FenRequest, board: chess.Board) -> chess.Move | None:
    """Ход Maia3: человекоподобная игра на уровне req.elo."""

    move = _ask_maia(_history_board(req, board), req.elo)

    if move is None:
        return None

    print(f"[Maia3] Ход: {move}")

    if move in board.legal_moves:
        return move

    print(f"[Maia3] Ход {move} не легален в текущей позиции")
    record_ai_error(
        component="maia3",
        provider="maia3",
        category="illegal_move",
        message=f"Maia3 вернула нелегальный ход: {move}",
        endpoint=_current_ai_endpoint(),
        meta={"elo": req.elo},
    )
    return None


def _maia3_move_strict(
    req: FenRequest,
    board: chess.Board,
) -> chess.Move | None:
    """Получает ход Maia3 без fallback на Stockfish.

    Нужен для hybrid-анализа, где важно отличать
    настоящий ход Maia3 от fallback-хода Stockfish.
    """

    with _ai_endpoint("/api/explain-move"):
        move = _ask_maia(_history_board(req, board), req.elo)

    if move is None:
        return None

    if move not in board.legal_moves:
        print(f"[Maia3] Strict move {move} is not legal")
        record_ai_error(
            component="maia3",
            provider="maia3",
            category="illegal_move",
            message=f"Maia3 вернула нелегальный ход: {move}",
            endpoint="/api/explain-move",
            meta={"elo": req.elo},
        )
        return None

    return move


def _stockfish_move(board: chess.Board) -> chess.Move | None:
    """Ход Stockfish на максимальной силе."""
    from backend.api_gateway.state import engine_pool
    try:
        with engine_pool.acquire() as engine:
            print("[AI] Начало расчёта хода...")
            engine.update_engine_parameters({"UCI_LimitStrength": False})
            engine.set_fen_position(board.fen())
            best_uci = engine.get_best_move_time(10000)
            print(f"[AI] Ход: {best_uci}")
            if best_uci:
                return chess.Move.from_uci(best_uci)
    except Exception as exc:
        print(f"[Stockfish] Ошибка хода: {exc}")
        record_ai_error(
            component="stockfish",
            provider="stockfish",
            message=str(exc),
            exc=exc,
            endpoint=_current_ai_endpoint(),
        )
    return None


@router.post("/api/compare-moves")
async def compare_moves(
    req: CompareMovesRequest,
    user: User | None = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Сравнивает лучший ход Stockfish с ходом Maia3.

    Подсказки учитываются только здесь, на сервере: каждая новая позиция
    авторизованного пользователя с ``game_uid`` записывается в game_hints.
    """

    board = chess.Board(req.fen)

    if board.is_game_over():
        return {
            "error": "Партия окончена",
            "fen": req.fen,
        }

    # ---------------- Stockfish ----------------

    # Endpoint стал async ради учёта подсказок в БД, поэтому длинный
    # расчёт движков уходит в пул потоков: event loop не блокируется.
    with _ai_endpoint("/api/compare-moves"):
        stockfish_move = await run_in_threadpool(_stockfish_move, board.copy())

    stockfish_result = None

    if stockfish_move is not None:
        stockfish_result = {
            "move": stockfish_move.uci(),
            "from": chess.square_name(stockfish_move.from_square),
            "to": chess.square_name(stockfish_move.to_square),
            "san": board.san(stockfish_move),
        }

        with _ai_endpoint("/api/compare-moves"):
            evaluation = await run_in_threadpool(_evaluate_position, req.fen)

        if evaluation is not None:
            stockfish_result["evaluation"] = evaluation

    # ---------------- Maia3 ----------------

    with _ai_endpoint("/api/compare-moves"):
        maia_move = await run_in_threadpool(_maia3_move, req, board.copy())

    maia_result = None

    if maia_move is not None:
        maia_result = {
            "move": maia_move.uci(),
            "from": chess.square_name(maia_move.from_square),
            "to": chess.square_name(maia_move.to_square),
            "san": board.san(maia_move),
            "elo": req.elo,
        }

    # ---------------- Результат ----------------

    same_move = (
        stockfish_move is not None
        and maia_move is not None
        and stockfish_move == maia_move
    )

    hints_used = None
    if user is not None and req.game_uid:
        hints_used = await _register_hint(db, user.id, req.game_uid, req.moves)

    return {
        "fen": req.fen,
        "stockfish": stockfish_result,
        "maia3": maia_result,
        "same_move": same_move,
        "hints_used": hints_used,
        "hint_limit": HINT_LIMIT,
    }


def _evaluate_position(fen: str) -> dict | None:
    """Оценка позиции через Stockfish; None, если движок недоступен."""
    from backend.api_gateway.state import engine_pool
    try:
        with engine_pool.acquire() as stockfish:
            stockfish.set_fen_position(fen)
            return stockfish.get_evaluation(searchtime=1000)

    except Exception as e:
        print(f"[Compare] Ошибка оценки Stockfish: {e}")
        record_ai_error(
            component="stockfish",
            provider="stockfish",
            message=str(e),
            exc=e,
            endpoint=_current_ai_endpoint("/api/compare-moves"),
        )
        return None


def position_key(fen: str) -> str:
    """Ключ позиции для сравнения: раскладка и сторона хода.

    Поле рокировки и счётчики в ключ не входят: клиент может прислать
    те же фигуры с ``-`` вместо ``KQkq``, и это должна быть та же
    позиция. Для учёта подсказок ключ используется только как метка в
    отладке, сам учёт идёт по истории ходов.
    """
    board_fen = " ".join(fen.split()[:4])
    parts = board_fen.split()
    if len(parts) >= 2:
        return f"{parts[0]} {parts[1]}"
    return board_fen


async def _register_hint(
    db: AsyncSession,
    user_id: int,
    game_uid: str,
    moves: list[str],
) -> int:
    """Записывает подсказку и возвращает число подсказок этой партии.

    Ключ - история ходов: повторный запрос на том же состоянии партии
    (включая гонку двух одновременных запросов) счётчик не увеличивает.
    """
    prefix = moves_key(moves)
    exists = await db.scalar(select(GameHint.id).where(
        GameHint.user_id == user_id,
        GameHint.game_uid == game_uid,
        GameHint.moves_prefix == prefix,
    ).limit(1))
    if exists is None:
        # Уникальный индекс (user_id, game_uid, moves_prefix) закрывает гонку:
        # второй INSERT откатывается, счётчик читается из БД.
        try:
            db.add(GameHint(user_id=user_id, game_uid=game_uid, moves_prefix=prefix))
            await db.commit()
        except IntegrityError:
            await db.rollback()
    # Счётчик для интерфейса - подсказки той же партии по её uid.
    return int(await db.scalar(select(func.count(GameHint.id)).where(
        GameHint.user_id == user_id,
        GameHint.game_uid == game_uid,
    )) or 0)


def _replay_maia_result(
    req: FinishGameRequest, allowed_levels, minimum_moves: int = 8
) -> str | None:
    """Replay the submitted game and trust only an actual terminal result."""
    if req.start_fen or req.engine != "maia3" or req.elo not in allowed_levels:
        return None
    if len(req.moves) < minimum_moves:
        return None
    board = chess.Board()
    for token in req.moves:
        if board.is_game_over(claim_draw=True):
            return None
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            return None
        if move not in board.legal_moves:
            return None
        board.push(move)
    if not board.is_game_over(claim_draw=True):
        return None
    actual_result = board.result(claim_draw=True)
    return actual_result if actual_result == req.result else None


def _verified_maia_result(req: FinishGameRequest) -> str | None:
    return _replay_maia_result(req, MAIA_WIN_COINS)


def _verified_maia_loss(req: FinishGameRequest) -> bool:
    if req.start_fen or req.engine != "maia3" or maia_loss_penalty(req.elo) <= 0:
        return False
    expected = "0-1" if req.player_color == "w" else "1-0"
    # Таймаут - поражение игрока, аналогично сдаче: время кончилось у него,
    # реплей при этом обязан быть легальным (см. ниже). Победа по таймауту
    # невозможна: _replay_maia_result для победы требует терминальный мат.
    if req.result != expected or req.status not in ("resigned", "checkmate", "timeout"):
        return False
    if req.status == "checkmate":
        return _replay_maia_result(req, MAIA_LOSS_COINS, minimum_moves=1) == expected
    board = chess.Board()
    player_moves = 0
    for index, token in enumerate(req.moves):
        if board.is_game_over(claim_draw=True):
            return False
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            return False
        if move not in board.legal_moves:
            return False
        if index % 2 == (0 if req.player_color == "w" else 1):
            player_moves += 1
        board.push(move)
    return player_moves > 0 and not board.is_game_over(claim_draw=True)


def _verified_maia_achievement(req: FinishGameRequest) -> str | None:
    return _replay_maia_result(req, MAIA_PROGRESS_LEVELS, minimum_moves=1)


@router.get("/api/game/achievements")
async def game_achievements(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from backend.api_gateway.routes.achievements import get_achievements

    items = await get_achievements(db=db, current_user=user)
    return {"achievements": [
        {**item, "awarded": item["reward"] if item["unlocked"] else 0}
        for item in items if item["code"] in MAIA_MILESTONES
    ]}


@router.get("/api/game/maia-achievements")
async def maia_achievements(
    user: User | None = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return Maia levels where this user has a verified checkmate win."""
    if user is None:
        return {"levels": []}

    games = await db.scalars(
        select(Game)
        .options(selectinload(Game.moves))
        .where(
            Game.user_id == user.id,
            Game.engine == "maia3",
            Game.status == "checkmate",
            Game.elo.in_(MAIA_PROGRESS_LEVELS),
            # Партия с перебором подсказок не даёт уровень: он должен
            # подтверждать самостоятельную игру.
            Game.hints_used <= HINT_LIMIT,
            or_(
                and_(Game.white == "player", Game.result == "1-0"),
                and_(Game.black == "player", Game.result == "0-1"),
            ),
        )
        .order_by(Game.id)
    )

    achieved = set()
    for game in games:
        if (game.meta or {}).get("start_fen"):
            continue
        player_color = "w" if game.white == "player" else "b"
        request = FinishGameRequest(
            moves=[move.uci for move in game.moves],
            elo=game.elo,
            engine=game.engine,
            result=game.result,
            status=game.status,
            player_color=player_color,
        )
        verified = _verified_maia_achievement(request)
        player_result = "1-0" if player_color == "w" else "0-1"
        if verified == player_result:
            achieved.add(game.elo)

    return {"levels": sorted(achieved)}


@router.get("/api/game/local-history")
async def local_game_history(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    limit: int | None = None,
    cursor: int | None = None,
    kind: str = "all",
):
    paged = limit is not None or cursor is not None or kind != "all"
    if kind not in {"all","bot","pvp"} or (limit is not None and not 1 <= limit <= 100):
        raise HTTPException(422, "Invalid history filter")
    limit = limit or 20
    is_pvp_participant = or_(
        Game.meta["white_user_id"].as_integer() == user.id,
        Game.meta["black_user_id"].as_integer() == user.id,
    )
    bot = and_(Game.user_id == user.id, Game.engine == "maia3")
    pvp = and_(Game.engine == "pvp", is_pvp_participant)
    imported = and_(Game.user_id == user.id, Game.engine == "import")
    query = select(Game).options(selectinload(Game.moves)).where(
        {"bot": bot, "pvp": pvp, "all": or_(bot, pvp, imported)}[kind]
    ).order_by(Game.id.desc())
    if cursor is not None:
        query = query.where(Game.id < cursor)
    games = (await db.scalars(query.limit(limit + 1) if paged else query)).all()
    next_cursor = str(games[limit-1].id) if paged and len(games) > limit else None
    if paged:
        games = games[:limit]
    history = []
    for game in games:
        meta = game.meta or {}
        is_pvp = game.engine == "pvp"
        player_color = (
            "w" if meta.get("white_user_id") == user.id else "b"
        ) if is_pvp else ("w" if game.white == "player" else "b")
        history.append({
            "id": game.id,
            "played_at": game.created_at,
            "elo": game.elo,
            "result": game.result,
            "player_color": player_color,
            "engine": game.engine,
            "opponent": (meta.get("black_name") if player_color == "w" else meta.get("white_name")) if is_pvp else None,
            "white": meta.get("white_name", game.white),
            "black": meta.get("black_name", game.black),
            "start_fen": meta.get("start_fen"),
            "moves": [move.uci for move in game.moves],
        })
    return {"items": history, "next_cursor": next_cursor} if paged else history


# Строковые пути вроде /api/game/mistakes обслуживают отдельные роутеры.
@router.get("/api/game/{game_id:int}")
async def get_game(
    game_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Возвращает одну партию с ходами (uci, san, classification).

    Права: владелец user_id или участник PvP по meta. Иначе 404.
    """
    # Находим игру
    game = await db.get(Game, game_id, options=[selectinload(Game.moves)])
    if game is None:
        raise HTTPException(status_code=404, detail="Game not found")

    # Проверка прав: владелец или участник PvP
    is_owner = game.user_id == user.id
    is_pvp_participant = False
    if game.engine == "pvp":
        is_pvp_participant = (
            game.meta and (
                game.meta.get("white_user_id") == user.id or
                game.meta.get("black_user_id") == user.id
            )
        )

    if not is_owner and not is_pvp_participant:
        raise HTTPException(status_code=404, detail="Game not found")

    # Формируем ответ с ходами
    meta = game.meta or {}
    history = [
        {"uci": move.uci, "san": move.san, "classification": move.classification}
        for move in game.moves
    ]
    return {
        "id": game.id,
        "played_at": game.created_at,
        "elo": game.elo,
        "result": game.result,
        "engine": game.engine,
        "user_id": game.user_id,
        "player_color": "w" if (meta.get("white_user_id") == user.id if game.engine == "pvp" else game.white == "player") else "b",
        "start_fen": meta.get("start_fen"),
        "white": meta.get("white_name", game.white),
        "black": meta.get("black_name", game.black),
        "moves": history,
    }


@router.post("/api/game/finish")
async def finish_game(
    req: FinishGameRequest,
    background_tasks: BackgroundTasks,
    user: User | None = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Сохраняет завершённую партию в БД с классификацией ходов.

    Классификация каждого хода через Stockfish (1с на ход) выполняется
    в фоне, чтобы не блокировать ответ фронтенду. Там же, после появления
    id партии, засчитываются использованные в ней подсказки.
    """
    # Игрок может играть и за чёрных: тогда AI - белые, а игрок - чёрные.
    if req.player_color == "b":
        white, black = "AI", "player"
    else:
        white, black = "player", "AI"

    # Отпечаток партии: повторная отправка тех же ходов тем же игроком
    # не создаёт вторую партию и не начисляет монеты второй раз.
    finish_ref = _finish_ref(req, user.id if user else None)
    hint_prefixes: list[str] = []
    hints_used = 0
    if user is not None and db is not None:
        hint_prefixes = await _hint_prefixes_for_game(db, user.id, req.moves, finish_ref)
        hints_used = len(set(hint_prefixes))
        if finish_ref:
            # Засчитываем до начисления наград: повторная отправка той же
            # партии уже не найдёт подсказок, а награды отсечёт finish_ref.
            await _consume_hints(db, user.id, finish_ref, hint_prefixes)
    assisted = hints_used > HINT_LIMIT
    already_counted = False
    if user is not None and db is not None and finish_ref:
        stored = await db.scalar(
            select(Game.hints_used).where(
                Game.user_id == user.id,
                Game.finish_ref == finish_ref,
            ).limit(1)
        )
        if stored is not None:
            # Партия уже засчитана: отвечаем её сохранёнными значениями.
            # Иначе повторный finish показывал бы ноль подсказок, хотя
            # партия помечена assisted и наград за неё нет.
            already_counted = True
            hints_used = int(stored)
            assisted = hints_used > HINT_LIMIT

    coins_earned = 0
    unlocked = []
    if user is not None and not already_counted:
        verified_result = _verified_maia_result(req)
        verified_loss = _verified_maia_loss(req)
        if verified_result is not None and not verified_loss:
            ref_payload = f"{req.engine}:{req.elo}:{req.player_color}:{','.join(req.moves)}:{verified_result}"
            ref = hashlib.sha256(ref_payload.encode("utf-8")).hexdigest()
            coins_earned = await award_gigacoins(db, user, "game_activity", ref, 0)
        player_won = verified_result == ("1-0" if req.player_color == "w" else "0-1")
        player_drew = verified_result == "1/2-1/2"
        player_rating = int(user.elo or user.rating_estimate or 1000)
        fair_level = req.elo is not None and req.elo + MAIA_FAIR_GAP >= player_rating
        requested_coins = (
            maia_win_reward(req.elo)
            if player_won
            else MAIA_DRAW_COINS
            if player_drew
            else 0
        )
        # Партия с перебором подсказок не приносит и не списывает монеты
        # за игру с Maia3: награда за победу — за самостоятельную игру.
        # Активность за партию остаётся в любом случае.
        if requested_coins and fair_level and not assisted:
            coins_earned += await award_gigacoins(db, user, "maia_game", ref, requested_coins)
            if player_won:
                coins_earned += await award_gigacoins(
                    db, user, "maia_level_complete", str(req.elo), maia_level_clear_reward(req.elo)
                )
        if verified_loss and not assisted:
            loss_ref = hashlib.sha256(
                f"{req.engine}:{req.elo}:{req.player_color}:{','.join(req.moves)}:{req.result}:{req.status}".encode("utf-8")
            ).hexdigest()
            coins_earned -= await charge_maia_loss(db, user, loss_ref, maia_loss_penalty(req.elo))
        # Only a replayed terminal position counts. Never pay for a resignation,
        # an imported position or a game beyond the hint limit.
        terminal = verified_result
        if terminal is None and 4 <= len(req.moves) < 8:
            terminal = _replay_maia_result(req, MAIA_PROGRESS_LEVELS, minimum_moves=4)
        if terminal and not assisted and fair_level:
            codes = ["first_game"]
            if terminal != "1/2-1/2":
                won = terminal == ("1-0" if req.player_color == "w" else "0-1")
                codes.append("first_mate" if won else "first_loss")
            for code in codes:
                title, _, icon, reward = MAIA_MILESTONES[code]
                amount = await award_gigacoins(db, user, "achievement", code, reward, exempt_daily_cap=True)
                if amount:
                    coins_earned += amount
                    unlocked.append({"code": code, "title": title, "reward": reward, "icon": icon})
        if terminal is not None or verified_loss:
            await db.commit()

    background_tasks.add_task(
        record_game,
        moves=req.moves,
        # The authenticated identity is authoritative; ignore client-supplied user_id.
        user_id=user.id if user else None,
        elo=req.elo,
        engine=req.engine,
        result=req.result,
        status=req.status,
        white=white,
        black=black,
        start_fen=req.start_fen,
        hints_used=hints_used,
        finish_ref=finish_ref,
        client_game_id=req.client_game_id,
    )
    return {
        "ok": True,
        "status": "scheduled",
        "achievements": unlocked,
        "gigacoins_earned": coins_earned,
        "gigacoins_balance": int(user.gigacoins or 0) if user else 0,
        "hints_used": hints_used,
        "assisted": assisted,
    }


def _finish_ref(req: FinishGameRequest, user_id: int | None) -> str | None:
    """Отпечаток отправленной партии для идемпотентности finish.

    В отпечаток входят только поля самой партии: ни game_uid, ни время
    не участвуют, иначе повторная отправка выглядела бы новой партией.
    """
    if user_id is None:
        return None
    raw = "|".join((
        str(user_id),
        req.engine,
        str(req.elo),
        req.player_color,
        req.result,
        req.status,
        *([req.start_fen] if req.start_fen else []),
        ",".join(m.strip().lower() for m in req.moves),
    ))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:64]


# Срок жизни незасчитанной подсказки. Брошенная партия не завершается,
# поэтому её подсказки иначе висели бы вечно и помечали следующую честную
# партию с тем же дебютом.
HINT_TTL = timedelta(hours=2)


async def _hint_prefixes_for_game(
    db: AsyncSession, user_id: int, moves: list[str], finish_ref: str | None,
) -> list[str]:
    """Незасчитанные истории подсказок, являющиеся префиксом этой партии.

    Свежесть ограничена ``HINT_TTL``: подсказки заброшенной партии не
    должны портить партию, начатую через несколько часов.
    """
    fresh_after = datetime.now(UTC).replace(tzinfo=None) - HINT_TTL
    prefixes = list(await db.scalars(
        select(GameHint.moves_prefix).where(
            GameHint.user_id == user_id,
            # A retry can arrive while the background recorder is still evaluating.
            or_(
                GameHint.consumed_ref == finish_ref,
                and_(GameHint.consumed_ref.is_(None), GameHint.created_at >= fresh_after),
            ),
        )
    ))
    return [prefix for prefix in prefixes if is_prefix_of(prefix, moves)]


async def _consume_hints(
    db: AsyncSession,
    user_id: int,
    finish_ref: str,
    prefixes: list[str],
) -> None:
    """Засчитывает подсказки партии сразу при завершении.

    Делать это в фоне нельзя: пока идёт классификация ходов, тот же клиент
    может отправить партию ещё раз, и подсказки достались бы второй
    отправке - то есть обнулили бы счётчик.
    """
    if not prefixes:
        return
    await db.execute(
        update(GameHint)
        .where(
            GameHint.user_id == user_id,
            GameHint.moves_prefix.in_(set(prefixes)),
            GameHint.created_at >= datetime.now(UTC).replace(tzinfo=None) - HINT_TTL,
            GameHint.consumed_ref.is_(None),
        )
        .values(consumed_ref=finish_ref)
    )
    await db.commit()


@router.post("/api/game/new")
def new_game(req: NewGameRequest):
    """Стартовая позиция новой партии за выбранную сторону игрока.

    Возвращает FEN, сторону игрока и сторону AI, а также ``ai_to_move``:
    если игрок играет чёрными, первый ход делает AI. ``clock_enabled``
    показывает, что партия играется с контролем времени (time_control > 0).
    """
    board = chess.Board()
    ai_color = "b" if req.player_color == "w" else "w"
    return {
        "fen": board.fen(),
        "player_color": req.player_color,
        "ai_color": ai_color,
        "turn": "w" if board.turn == chess.WHITE else "b",
        "ai_to_move": ai_color == "w",
        "time_control": req.time_control,
        "increment": req.increment,
        "clock_enabled": req.time_control > 0,
    }


@router.post("/api/game/captured-material")
def captured_material(req: CapturedMaterialRequest):
    """Съеденный материал по истории ходов партии (stateless).

    Реплеит партию от ``req.fen`` (по умолчанию - начальная позиция) и
    собирает взятые фигуры по сторонам, включая взятие на проходе.
    """
    board = chess.Board(req.fen) if req.fen else chess.Board()

    # captured[turn] - фигуры, взятые стороной turn (взятые чужие фигуры).
    captured: dict[bool, list[int]] = {chess.WHITE: [], chess.BLACK: []}

    for index, token in enumerate(req.moves, start=1):
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Недопустимый ход на позиции {index}: {token}",
            )
        if move not in board.legal_moves:
            raise HTTPException(
                status_code=400,
                detail=f"Недопустимый ход на позиции {index}: {token}",
            )

        if board.is_en_passant(move):
            captured_square = chess.square(
                chess.square_file(move.to_square),
                chess.square_rank(move.from_square),
            )
            victim = board.piece_at(captured_square)
        else:
            victim = board.piece_at(move.to_square)

        if victim is not None:
            captured[board.turn].append(victim.piece_type)

        board.push(move)

    def letters(piece_types: list[int]) -> list[str]:
        return [PIECE_LETTERS[piece_type] for piece_type in piece_types]

    def counts(piece_types: list[int]) -> dict[str, int]:
        result = {"p": 0, "n": 0, "b": 0, "r": 0, "q": 0}
        for piece_type in piece_types:
            letter = PIECE_LETTERS[piece_type]
            if letter in result:
                result[letter] += 1
        return result

    def value(piece_types: list[int]) -> int:
        return sum(PIECE_VALUES.get(piece_type, 0) for piece_type in piece_types)

    white_value = value(captured[chess.WHITE])
    black_value = value(captured[chess.BLACK])
    diff = white_value - black_value
    if diff > 0:
        advantage = "white"
    elif diff < 0:
        advantage = "black"
    else:
        advantage = "equal"

    response = {
        "fen": board.fen(),
        "captured_by_white": letters(captured[chess.WHITE]),
        "captured_by_black": letters(captured[chess.BLACK]),
        "counts": {
            "white": counts(captured[chess.WHITE]),
            "black": counts(captured[chess.BLACK]),
        },
        "material": {
            "white": white_value,
            "black": black_value,
            "diff": diff,
            "advantage": advantage,
        },
    }

    if req.player_color is not None:
        response["player_advantage"] = diff if req.player_color == "w" else -diff

    return response


@router.post("/api/game/review")
async def review_finished_game(
    req: GameReviewRequest,
    db: AsyncSession = Depends(get_db),
):
    """Разбор партии движком: точность игры, звёзды и оценка ходов.

    Оценивается позиция после каждого полухода (для истории с подписями),
    а точность и классификация считаются только по ходам игрока. Звёзды
    ограничены результатом: победа - до 3, ничья - до 2, поражение - до 1.
    При промахе кэша движок работает в пуле потоков: на позицию даётся
    до 300 мс, а для длинных партий время на ход ужимается под общий
    бюджет разбора ~24 секунды (см. search_time_for_game; партии длиннее
    ~160 полуходов упираются в пол 150 мс и считаются дольше). С
    ``both_sides`` оба отчёта строятся за один проход движка.
    """
    if not req.moves:
        raise HTTPException(status_code=400, detail="Нет ходов для разбора")

    try:
        # Разбор детерминирован для набора ходов, поэтому готовый отчёт
        # берётся из кэша: страница разбора запрашивает его при каждом
        # открытии партии, и повторный проход Stockfish не нужен.
        return await review_game_cached(
            db,
            moves=req.moves,
            player_color=req.player_color,
            start_fen=req.start_fen,
            both_sides=req.both_sides,
        )
    except EngineUnavailable:
        raise HTTPException(
            status_code=503,
            detail="Stockfish недоступен, разбор партии временно невозможен",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
