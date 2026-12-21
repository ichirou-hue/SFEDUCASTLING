"""Точность ходов по этапам партии: дебют, миттельшпиль, эндшпиль.

Считается так же, как точность в разборе партии: оценка позиции
переводится в вероятность победы, а падение этой вероятности даёт
точность хода. Точность этапа - середина между средним арифметическим
и средним гармоническим по ходам этапа: одно грубое зедение не должно
растворяться в длинном списке спокойных ходов.

В решённых позициях (порог - 15 % вероятности победы) падение шансов
не видно: у предела любой ход выглядит безупречным. Поэтому такие ходы
оцениваются по потере в сантипешках, а не по вероятности победы. Иначе
эндшпиль выигранной партии показывал 95-98 %, а в проигранной партии
этап вообще оставался без процента: живых ходов набиралось меньше трёх.

Шкалы не смешиваются внутри хода: живой ход меряется вероятностью
победы, ход в решённой позиции - сантипешками. В среднем по этапу обе
шкалы дают проценты точности, поэтому этап получает оценку в любом
случае, а ``moves_decided`` показывает, сколько ходов посчитано второй
шкалой.
"""

from __future__ import annotations

from typing import Iterable

import chess
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.analysis.win_probability import (
    DECIDED_WIN_PERCENT,
    accuracy_by_loss,
    classify,
    classify_by_loss,
    is_decided,
    move_accuracy,
    player_win_percent,
)
from backend.models.game import Game, GameMove

PHASES = (
    ("opening", "Дебют"),
    ("middlegame", "Миттельшпиль"),
    ("endgame", "Эндшпиль"),
)
ERROR_CLASSES = ("inaccuracy", "mistake", "blunder")
QUALITY_CLASSES = ("best", "excellent", "good", *ERROR_CLASSES)
VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}
PLAYER_NAMES = {"player", "user"}

# Вероятность победы, за пределами которой ход уже ничего не решает.
# 15 %, а не 5 %: в безнадёжной позиции ход почти не меняет и без того
# низкие шансы, поэтому такой этап показывал бы 90 %+ даже в проигранной
# партии. Константа живёт в backend.analysis.win_probability: то же
# правило применяется в разборе партии.
# Меньше этого числа ходов - процент строить нельзя, он будет случайным.
MIN_SCORED_MOVES = 3

# Оценки в этом формате пишет game_recorder начиная с модели вероятности
# победы. Старые записи (сравнение с «лучшим ходом») не используем:
# их значения несопоставимы между собой.
EVAL_MODEL = "win_probability"

# Ценность фигур для границы эндшпиля: пешки и короли не считаются.
PIECE_POINTS = {
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# Предел материала для эндшпиля. Считается суммарно по обеим сторонам
# или (без ферзей) по каждой стороне отдельно: 13 очков - это, например,
# две ладьи и конь, но не две ладьи и два коня.
ENDGAME_MATERIAL = 13

# До этого полного хода дебют не проверяем по книге: ранний размен
# фигур не делает позицию миттельшпилем, если ходы ещё книжные.
OPENING_FREE_FULLMOVES = 10

# Дальше этого полного хода дебют не тянется: книгу дебютов оставляем
# только для позиций внутри первых 20 ходов.
OPENING_LAST_FULLMOVE = 20


def _player_color(game) -> chess.Color:
    # В PvP-партии имена белых и чёрных - это ники соперников, а не
    # «player»/«AI», поэтому сторону задаёт load_user_phase_accuracy
    # через player_side по meta.white_user_id/black_user_id.
    side = getattr(game, "player_side", None)
    if side == "w":
        return chess.WHITE
    if side == "b":
        return chess.BLACK
    white = str(game.white or "").casefold()
    black = str(game.black or "").casefold()
    if black in PLAYER_NAMES and white not in PLAYER_NAMES:
        return chess.BLACK
    return chess.WHITE


def _side_material(board: chess.Board, color: chess.Color, *, queens: bool = True) -> int:
    """Стоимость фигур одной стороны без пешек и короля."""
    return sum(
        len(board.pieces(piece_type, color)) * value
        for piece_type, value in PIECE_POINTS.items()
        if queens or piece_type != chess.QUEEN
    )


def _in_opening_book(fen: str) -> bool:
    """Позиция есть в оффлайн-книге дебютов."""
    try:
        # Ленивый импорт: книга поднимает индекс базы и не нужна модулю
        # при импорте, а сбой книги не должен ронять расчёт этапов.
        from backend.services.opening_explorer import resolve_opening

        return bool(resolve_opening(fen))
    except Exception:
        return False


def _phase_for_position(fen: str, move_no: int) -> str:
    """Этап партии: дебют по книге, затем миттельшпиль или эндшпиль.

    Дебют - первые 20 полных ходов, но только пока позиция книжная:
    до 10-го хода книга не требуется, после - позиция должна в ней быть.
    Иначе ранняя потеря фигур записывала бы весь дебют в эндшпиль, а
    ранний размен ферзей - в эндшпиль на 8-м ходу.

    Эндшпиль - по материалу: суммарно по обеим сторонам не больше
    13 очков (N3, B3, R5, Q9) либо ферзей нет и у каждой стороны не
    больше 13 очков без ферзя. Остальное - миттельшпиль.
    """
    board = chess.Board(fen)
    fullmove_number = (move_no + 1) // 2

    if fullmove_number <= OPENING_LAST_FULLMOVE and (
        fullmove_number <= OPENING_FREE_FULLMOVES or _in_opening_book(fen)
    ):
        return "opening"

    white = _side_material(board, chess.WHITE)
    black = _side_material(board, chess.BLACK)
    if white + black <= ENDGAME_MATERIAL:
        return "endgame"

    queens_present = bool(
        board.pieces(chess.QUEEN, chess.WHITE) or board.pieces(chess.QUEEN, chess.BLACK)
    )
    if not queens_present:
        white = _side_material(board, chess.WHITE, queens=False)
        black = _side_material(board, chess.BLACK, queens=False)
        if white <= ENDGAME_MATERIAL and black <= ENDGAME_MATERIAL:
            return "endgame"

    return "middlegame"


def _move_measure(move) -> tuple[float, str, bool] | None:
    """Точность, класс и признак решённой позиции для хода игрока.

    Живой ход меряется падением вероятности победы, ход в решённой
    позиции - потерей в сантипешках: у предела шансов падение не видно.

    ``None`` - оценок нет или они записаны старой моделью.
    """
    raw = move.eval_raw if isinstance(move.eval_raw, dict) else {}
    if raw.get("model") != EVAL_MODEL:
        return None
    if move.ev_before is None or move.ev_after is None:
        return None

    turn = chess.WHITE if move.turn == "w" else chess.BLACK
    ev_before = float(move.ev_before)
    ev_after = float(move.ev_after)
    win_before = player_win_percent(ev_before, turn)
    win_after = player_win_percent(ev_after, turn)

    if is_decided(win_before):
        sign = 1.0 if turn == chess.WHITE else -1.0
        loss_cp = max(0.0, (ev_before - ev_after) * sign)
        return accuracy_by_loss(loss_cp), classify_by_loss(loss_cp), True

    return (
        move_accuracy(win_before, win_after),
        classify(win_before, win_after),
        False,
    )


def _harmonic_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return len(values) / sum(1.0 / max(value, 0.001) for value in values)


def _errors_per_100_moves(row: dict) -> float | None:
    """Ошибки на 100 оценённых ходов этапа."""
    scored = len(row["accuracies"])
    if not scored:
        return None
    errors = sum(row["quality"][name] for name in ERROR_CLASSES)
    return round(100.0 * errors / scored, 1)


def _phase_accuracy(values: list[float]) -> float | None:
    """Середина арифметического и гармонического средних."""
    if len(values) < MIN_SCORED_MOVES:
        return None
    plain = sum(values) / len(values)
    return round((plain + _harmonic_mean(values)) / 2.0, 1)


def build_phase_accuracy(games: Iterable) -> dict:
    """Aggregate move accuracy and error counts for finished games."""
    counters = {
        phase: {
            "moves_total": 0,
            "moves_evaluated": 0,
            "moves_decided": 0,
            "moves_without_eval": 0,
            "accuracies": [],
            "quality": {name: 0 for name in QUALITY_CLASSES},
        }
        for phase, _ in PHASES
    }
    games_count = 0

    for game in games:
        if game.result not in VALID_RESULTS:
            continue
        games_count += 1
        player_color = _player_color(game)
        for move in game.moves:
            is_player_move = (move.turn == "w") == (player_color == chess.WHITE)
            if not is_player_move:
                continue

            phase = _phase_for_position(move.fen, move.move_no)
            row = counters[phase]
            row["moves_total"] += 1

            measure = _move_measure(move)
            if measure is None:
                row["moves_without_eval"] += 1
                continue

            accuracy, classification, decided = measure
            row["moves_evaluated"] += 1
            if decided:
                row["moves_decided"] += 1

            row["quality"][classification] += 1
            row["accuracies"].append(accuracy)

    phases = []
    for phase, label in PHASES:
        row = counters[phase]
        phases.append({
            "key": phase,
            "label": label,
            "accuracy_percent": _phase_accuracy(row["accuracies"]),
            "moves_total": row["moves_total"],
            "moves_evaluated": row["moves_evaluated"],
            "moves_scored": len(row["accuracies"]),
            "moves_decided": row["moves_decided"],
            "moves_without_eval": row["moves_without_eval"],
            "errors": {
                name: row["quality"][name] for name in ERROR_CLASSES
            },
            "errors_per_100_moves": _errors_per_100_moves(row),
        })

    return {
        "games_analyzed": games_count,
        "phases": phases,
        "method": {
            "accuracy": (
                "Точность по падению вероятности победы (модель Lichess): "
                "середина среднего и гармонического среднего по ходам этапа. "
                "В решённых позициях (вероятность победы ниже 15 % или выше "
                "85 %) падение шансов не видно, поэтому там ход оценивается "
                "потерей в сантипешках: ошибки в выигранной или проигранной "
                "позиции видны, а спокойные ходы не завышают этап. Меньше трёх "
                "ходов на этап - процент не строится."
            ),
            "opening_full_moves": OPENING_FREE_FULLMOVES,
            "opening_rule": (
                "Дебют - до 20-го полного хода, но после 10-го позиция должна "
                "быть в книге дебютов: вне книги партия уже миттельшпиль."
            ),
            "endgame_rule": (
                "Эндшпиль - когда у обеих сторон вместе не больше 13 очков "
                "фигур (N3, B3, R5, Q9) или когда ферзей нет и у каждой "
                "стороны не больше 13 очков без ферзя."
            ),
            "errors_per_100_moves": (
                "Ошибки (неточность, ошибка, зевок) на 100 оценённых ходов этапа."
            ),
        },
    }


async def load_user_phase_accuracy(db: AsyncSession, *, user_id: int) -> dict:
    """Load completed games with moves and aggregate their phase accuracy.

    Кроме партий с ботом учитываются PvP-партии, где пользователь -
    участник по meta.white_user_id/black_user_id и где есть хотя бы
    один ход с оценкой win_probability: PvP пишется без оценок, этапы
    появляются только после разбора партии движком.
    """
    is_pvp_participant = or_(
        Game.meta["white_user_id"].as_integer() == user_id,
        Game.meta["black_user_id"].as_integer() == user_id,
    )
    # Фильтр по оценкам - в SQL: иначе пришлось бы тянуть все PvP-партии
    # пользователя вместе с ходами и отсеивать их в Python.
    has_scored_move = Game.moves.any(
        GameMove.eval_raw["model"].as_string() == EVAL_MODEL
    )
    games = (await db.scalars(
        select(Game)
        .options(selectinload(Game.moves))
        .where(
            Game.result.in_(VALID_RESULTS),
            or_(
                and_(Game.user_id == user_id, Game.engine != "pvp"),
                and_(Game.engine == "pvp", is_pvp_participant, has_scored_move),
            ),
        )
        .order_by(Game.created_at, Game.id)
    )).all()

    for game in games:
        if game.engine != "pvp":
            continue
        # Сторона игрока в PvP - только по meta: white/black здесь хранят
        # ники соперников. Атрибут ставится на загруженный экземпляр и
        # в БД не попадает, его первым читает _player_color.
        meta = game.meta or {}
        if meta.get("white_user_id") == user_id:
            game.player_side = "w"
        elif meta.get("black_user_id") == user_id:
            game.player_side = "b"

    return build_phase_accuracy(games)
