"""Разбор завершённой партии: точность, звёзды и оценка каждого хода.

Аналог game review на chess.com, но без хранения: эндпоинт получает
историю ходов (UCI) и сторону игрока, прогоняет позиции через Stockfish
и считает, насколько каждый ход хуже лучшего.

Оценка позиции берётся у движка в сантипешках, мат переводится
в предельную оценку ``±MATE_CP``: точное число ходов до мата на таком
поиске недостоверно, а для шкалы и точности важно только то, что
позиция решена.

Точность считается по модели Lichess. Оценка переводится в вероятность
победы, падение этой вероятности между позицией до хода и после даёт
точность хода. Итоговая точность - среднее двух величин: взвешенного
среднего (вес растёт там, где оценка сильно менялась, то есть в острых
позициях) и среднего гармонического (оно сильно проседает из-за
отдельных грубых ошибок). Одно взвешенное среднее сглаживало бы зевки,
одно гармоническое - наоборот, слишком зависело бы от одного хода.

Ходы из уже решённых позиций не учитываются (то же правило, что
в точности по этапам). Когда партия выиграна или проиграна, вероятность
победы упирается в предел, и любой ход выглядит безупречным: король,
который гулял по полю в проигранной партии, получал 100 % за каждый ход
и вытягивал итог к 70-100 %, хотя партия была потеряна раньше.

Классификация ходов тоже считается по падению вероятности победы,
а не по сантипешкам: потеря 100 cp в равной позиции и потеря 100 cp
в безнадёжной - это разные по значению события.

Поверх классов есть ``brilliant``: лучший или отличный ход, после
которого соперник принимает жертву не меньше качества, а позиция
игрока не проседает. Это консервативное приближение chess.com-разбора:
непринятые жертвы и жертвы пешки намеренно не помечаются, чтобы значок
не появлялся на обычных разменах.

Звёзды (3/2/1) - пороги по итоговой точности, но результат партии
ограничивает максимум: за победу доступны все три, за ничью - две,
за поражение - одна.

Кроме агрегатов разбор отдаёт ``plies`` - оценку после каждого полухода.
По ним фронтенд рисует историю ходов с подписью и даёт листать партию.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import chess

from backend.analysis.engine_eval import (
    ensure_single_line,
    position_eval,
    search_time_for_game,
)
from backend.analysis.win_probability import (
    DECIDED_WIN_PERCENT,
    DROP_EXCELLENT,
    MATE_CP,
    accuracy_by_loss,
    classify,
    classify_by_loss,
    is_decided,
    move_accuracy,
    player_win_percent,
    win_percent,
)
from backend.api_gateway.state import ensure_stockfish, stockfish_lock

# Псевдонимы для тестов и старого кода: сама реализация живёт в
# backend.analysis.engine_eval.
_position_eval = position_eval
_ensure_single_line = ensure_single_line

# Пороги звёзд по итоговой точности (проценты).
STAR_THRESHOLDS: tuple[tuple[int, float], ...] = (
    (3, 85.0),
    (2, 70.0),
    (1, 50.0),
)

# Потолок звёзд по результату партии.
STAR_CAP_BY_OUTCOME: dict[str, int] = {
    "win": 3,
    "draw": 2,
    "loss": 1,
}

# Окно для оценки «остроты» позиции: чем сильнее гуляла оценка рядом,
# тем весомее ход. Как в Lichess, от 2 до 8 полуходов.
_WINDOW_MIN = 2
_WINDOW_MAX = 8
_WEIGHT_MIN = 0.5
_WEIGHT_MAX = 12.0


class EngineUnavailable(RuntimeError):
    """Stockfish не загружен - разбор партии невозможен."""


# Ценность фигур для поиска жертвы. Король не участвует в материале:
# его нельзя взять, а мат определяется отдельно.
_PIECE_VALUES: dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
}

# Бриллиантовый ход должен отдать хотя бы качество (две пешки). Пешки
# тоже иногда жертвуют красиво, но без глубокого расчёта вариантов
# отличать осмысленную жертву пешки от случайно подставленной слишком
# шумно для значка.
_MIN_BRILLIANT_SACRIFICE = 2.0


def _material_value(board: chess.Board, color: chess.Color) -> float:
    """Стоимость фигур одной стороны на доске в пешках."""
    total = 0.0
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None and piece.color == color:
            total += _PIECE_VALUES.get(piece.piece_type, 0.0)
    return total


def _material_balance(board: chess.Board, color: chess.Color) -> float:
    """Материальный перевес стороны: свои фигуры минус фигуры соперника."""
    opponent = chess.BLACK if color == chess.WHITE else chess.WHITE
    return _material_value(board, color) - _material_value(board, opponent)


def _is_brilliant_sacrifice(
    plies: list[dict],
    index: int,
    win_values: list[float],
    player_turn: chess.Color,
) -> bool:
    """Похож ли ход игрока на бриллиантовую жертву.

    Достоверного определения «бриллианта» без перебора вариантов нет:
    chess.com учитывает жертву, единственность хода и глубину расчёта.
    Здесь используется консервативное приближение по фактам партии:

    - ход признан лучшим или отличным и позиция ещё не решена;
    - соперник ответил взятием, и за два полухода игрок суммарно
      потерял не меньше качества (две пешки);
    - после ответа соперника вероятность победы не просела сильнее,
      чем допускает класс ``excellent``.

    Принятая жертва без ухудшения оценки - это самый надёжный признак
    красивой комбинации, доступный без дополнительных запросов к
    движку. Отклонённые жертвы и жертвы с малым материальным уроном
    намеренно не помечаются, чтобы значок не появлялся на обычных
    разменах.
    """
    if not 0 <= index < len(plies):
        return False

    entry = plies[index]
    if (
        not entry.get("by_player")
        or entry.get("decided")
        or entry.get("classification") not in ("best", "excellent")
        or entry.get("eval_cp") is None
    ):
        return False

    if index + 1 >= len(plies):
        return False

    reply = plies[index + 1]
    if (
        reply.get("by_player")
        or reply.get("eval_cp") is None
        or not reply.get("fen_after")
    ):
        return False

    try:
        board_before = chess.Board(entry["fen"])
        board_after_reply = chess.Board(reply["fen_after"])
    except (KeyError, ValueError):
        return False

    # Смотрим баланс материала, а не «свои фигуры»: иначе обычный
    # размен (взял коня, отдал слона) выглядел бы потерей слона.
    lost = _material_balance(board_before, player_turn) - _material_balance(
        board_after_reply, player_turn
    )
    if lost + 1e-9 < _MIN_BRILLIANT_SACRIFICE:
        return False

    # Ответ соперника не должен превращать ход в потерю позиции. Для
    # чёрных вероятность победы в ``win_values`` хранится от белых.
    if index + 2 >= len(win_values):
        return False

    win_before = win_values[index]
    win_after_reply = win_values[index + 2]
    if player_turn == chess.BLACK:
        win_before = 100.0 - win_before
        win_after_reply = 100.0 - win_after_reply

    return win_after_reply >= win_before - DROP_EXCELLENT


def stars_for_accuracy(accuracy: float | None) -> int:
    """Сколько звёзд заслуживает партия с такой точностью."""
    if accuracy is None:
        return 0
    for stars, threshold in STAR_THRESHOLDS:
        if accuracy >= threshold:
            return stars
    return 0


def star_cap_for_outcome(outcome: str | None) -> int:
    """Максимум звёзд при таком результате партии."""
    return STAR_CAP_BY_OUTCOME.get(outcome or "", 3)


def game_outcome(board: chess.Board, player_turn: chess.Color) -> str | None:
    """Результат партии для игрока: win / draw / loss или None.

    ``board`` - позиция после последнего хода. На мате очередь хода
    у проигравшей стороны, поэтому сравниваем её со стороной игрока.
    """
    if board.is_checkmate():
        return "loss" if board.turn == player_turn else "win"
    if board.is_game_over(claim_draw=True):
        return "draw"
    return None


def _standard_deviation(values: list[float]) -> float:
    """Выборочное стандартное отклонение; для одного значения - ноль."""
    if len(values) < 2:
        return 0.0

    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _harmonic_mean(values: list[float]) -> float:
    """Среднее гармоническое: проседает от одного низкого значения."""
    if not values:
        return 0.0

    return len(values) / sum(1.0 / max(value, 0.001) for value in values)


def _position_weights(win_values: list[float]) -> list[float]:
    """Вес каждого полухода по «остроте» позиции, как в Lichess.

    Вес - стандартное отклонение вероятности победы в окне вокруг хода.
    В спокойной позиции оценка почти не меняется, и ход мало что решает;
    в остром положении любая ошибка резко меняет оценку. Вес ограничен
    снизу, чтобы спокойные ходы не выпадали из расчёта совсем, и сверху,
    чтобы один резкий отрезок не перекрыл всю партию.
    """
    count = len(win_values)
    window = min(_WINDOW_MAX, max(_WINDOW_MIN, (count - 1) // 10))

    weights: list[float] = []

    for index in range(max(0, count - 1)):
        start = min(max(0, index - window // 2), max(0, count - window))
        spread = _standard_deviation(win_values[start : start + window])
        weights.append(min(_WEIGHT_MAX, max(_WEIGHT_MIN, spread)))

    return weights


def game_accuracy(
    win_values: list[float],
    player_color: chess.Color,
    decided_win_percent: float = DECIDED_WIN_PERCENT,
) -> float | None:
    """Итоговая точность игрока по оценкам всех его ходов.

    Args:
        win_values: Вероятность победы (с точки зрения белых) по порядку:
            стартовая позиция, затем позиция после каждого полухода.
        player_color: Сторона игрока.
        decided_win_percent: Порог решённой позиции, сохранённый для
            совместимости. Все ходы игрока включаются в итоговую точность.

    Returns:
        Точность в процентах или ``None``, если засчитывать нечего.
    """
    weights = _position_weights(win_values)
    weighted: list[tuple[float, float]] = []
    plain: list[float] = []

    for index in range(len(win_values) - 1):
        white_moves = index % 2 == 0

        if white_moves != (player_color == chess.WHITE):
            continue

        # win_values хранятся с точки зрения белых. Для чёрных рост
        # вероятности белых - это потеря, поэтому оценку надо перевернуть:
        # иначе плохой ход чёрных выглядел бы как стопроцентно точный
        # (вероятность белых выросла, а не упала).
        win_before = win_values[index]
        win_after = win_values[index + 1]
        if player_color == chess.BLACK:
            win_before = 100.0 - win_before
            win_after = 100.0 - win_after

        # Учитываем все ходы, в том числе после того, как исход партии
        # практически предрешён: отчёт должен отражать всю партию.
        accuracy = move_accuracy(win_before, win_after)
        plain.append(accuracy)

        if index < len(weights):
            weighted.append((accuracy, weights[index]))

    if not plain:
        return None

    total_weight = sum(weight for _, weight in weighted)

    if total_weight <= 0:
        return round(sum(plain) / len(plain), 1)

    weighted_mean = sum(accuracy * weight for accuracy, weight in weighted) / total_weight
    harmonic = _harmonic_mean([accuracy for accuracy, _ in weighted])

    return round((weighted_mean + harmonic) / 2.0, 1)


def _review_sides(
    moves: list[str],
    sides: Iterable[str],
    *,
    start_fen: str | None = None,
    search_time_ms: int | None = None,
    max_player_moves: int | None = None,
    max_plies: int | None = None,
) -> dict[str, dict]:
    """Разбирает партию для нескольких сторон за один проход движка.

    Оценка позиции не зависит от того, за кого играем, поэтому партия
    прогоняется через Stockfish ровно один раз: стартовая позиция (если
    с неё ходит кто-то из запрошенных сторон) и каждый полуход. Отчёты
    сторон собираются из общих оценок, каждая на своей копии полуходов.

    Args:
        moves: Полная история партии в UCI от начальной позиции.
        sides: Стороны ("w"/"b"), для которых нужен отчёт.
        start_fen: Начальная позиция для игры, загруженной из FEN/линии.
        search_time_ms: Время поиска движка на одну позицию. ``None`` -
            подобрать под длину партии (см. ``search_time_for_game``):
            длинные партии считаются быстрее, чтобы разбор не тянулся
            минуту и больше.
        max_player_moves: Необязательный предел ходов каждой стороны.
            По умолчанию оцениваются все ходы партии.
        max_plies: Необязательный предел оцениваемых полуходов.
            По умолчанию оцениваются все ходы партии.

    Returns:
        Отчёты по сторонам, без поля ``player_color``.

    Raises:
        EngineUnavailable: Stockfish не загружен.
        ValueError: История содержит недопустимый ход.
    """
    if search_time_ms is None:
        # Считаем по числу поисков: каждый оцениваемый полуход и, как
        # правило, стартовая позиция. max_plies ограничивает оценку,
        # поэтому и время подбирается под фактическое число поисков.
        evaluated = len(moves) if max_plies is None else min(len(moves), max_plies)
        search_time_ms = search_time_for_game(evaluated + 1)

    engine = ensure_stockfish()
    if engine is None:
        raise EngineUnavailable("Stockfish недоступен, разбор невозможен")

    turns = {side: chess.WHITE if side == "w" else chess.BLACK for side in sides}

    with stockfish_lock:
        _ensure_single_line(engine)

    try:
        start_board = chess.Board(start_fen) if start_fen else chess.Board()
    except ValueError as exc:
        raise ValueError(f"Некорректный начальный FEN: {exc}") from exc

    # Оценка стартовой позиции нужна как «до» для первого хода стороны,
    # которая ходит первой. Ищем её один раз: остальным сторонам «до»
    # первого хода придёт из следующего поиска, поэтому для них старт
    # не оценивается (так же, как в одиночном разборе).
    start_cp: float | None = None
    if any(turn == start_board.turn for turn in turns.values()):
        start_cp, _ = _position_eval(engine, start_board, search_time_ms)

    prev_cp = {
        side: start_cp if start_cp is not None and turn == start_board.turn else 0.0
        for side, turn in turns.items()
    }
    win_values: dict[str, list[float]] = {
        side: [win_percent(prev_cp[side])] for side in turns
    }
    plies: dict[str, list[dict]] = {side: [] for side in turns}
    player_moves: dict[str, list[dict]] = {side: [] for side in turns}
    analyzed: dict[str, int] = {side: 0 for side in turns}
    truncated: dict[str, bool] = {side: False for side in turns}

    board = start_board.copy()

    for index, token in enumerate(moves, start=1):
        try:
            move = chess.Move.from_uci(token)
        except ValueError as exc:
            raise ValueError(f"Недопустимый ход на позиции {index}: {token}") from exc
        if move not in board.legal_moves:
            raise ValueError(f"Недопустимый ход на позиции {index}: {token}")

        mover = board.turn
        fen_before = board.fen()
        san = board.san(move)
        move_no = board.fullmove_number

        board.push(move)

        # Поля, общие для всех сторон: доска одна, сторона хода одна.
        base: dict = {
            "ply": index,
            "move_no": move_no,
            "san": san,
            "uci": token,
            "fen": fen_before,
            "fen_after": board.fen(),
            "eval_cp": None,
            "mate": None,
            "loss_cp": None,
            "accuracy": None,
            "classification": None,
            "grade": None,
            "accuracy_model": None,
            "decided": False,
        }

        evaluated = max_plies is None or index <= max_plies
        cp = 0.0
        mate: int | None = None
        if evaluated:
            cp, mate = _position_eval(engine, board, search_time_ms)

        for side, turn in turns.items():
            is_player = mover == turn
            entry = {**base, "by_player": is_player}

            if evaluated:
                entry["eval_cp"] = round(cp, 1)
                entry["mate"] = mate
                win_values[side].append(win_percent(cp))

                if is_player and (
                    max_player_moves is None or analyzed[side] < max_player_moves
                ):
                    # Потеря игрока: падение оценки от его лица. Для чёрных
                    # рост оценки белых - это его потеря, поэтому знак.
                    sign = 1.0 if turn == chess.WHITE else -1.0
                    loss_cp = max(0.0, (prev_cp[side] - cp) * sign)
                    win_before = player_win_percent(prev_cp[side], turn)
                    win_after = player_win_percent(cp, turn)
                    entry["loss_cp"] = round(loss_cp, 1)

                    if is_decided(win_before):
                        # Позиция уже решена: ход её не меняет, и оценивать
                        # его качество бессмысленно - в безнадёжном положении
                        # любой ход получает 100 % точности.
                        entry["decided"] = True
                        entry["accuracy"] = round(accuracy_by_loss(loss_cp), 1)
                        entry["classification"] = classify_by_loss(loss_cp)
                        entry["accuracy_model"] = "centipawn_loss"
                    else:
                        accuracy = move_accuracy(win_before, win_after)
                        entry["accuracy"] = round(accuracy, 1)
                        entry["classification"] = classify(win_before, win_after)
                        entry["accuracy_model"] = "win_probability"

                        entry["grade"] = entry["classification"]

                    player_moves[side].append(entry)
                    analyzed[side] += 1
                else:
                    if is_player:
                        truncated[side] = True

                    prev_cp[side] = cp
            else:
                truncated[side] = True
                # Оценки нет, но порядок полуходов сохраняем: при расчёте
                # точности важна чётность индекса.
                win_values[side].append(win_values[side][-1])

            plies[side].append(entry)

    reports: dict[str, dict] = {}

    for side, turn in turns.items():
        side_plies = plies[side]
        side_moves = player_moves[side]
        side_wins = win_values[side]

        accuracy = game_accuracy(side_wins, turn)

        # Показать класс и у ходов соперника, не добавляя их в счётчики.
        for index, entry in enumerate(side_plies):
            if entry["by_player"] or entry["classification"] is not None:
                continue
            if index == 0 or entry["eval_cp"] is None:
                continue
            previous_cp = side_plies[index - 1]["eval_cp"]
            if previous_cp is None:
                continue
            opponent = not turn
            before = player_win_percent(previous_cp, opponent)
            after = player_win_percent(entry["eval_cp"], opponent)
            loss = max(0.0, (before - after) * 4.0)
            entry["grade"] = classify_by_loss(loss) if is_decided(before) else classify(before, after)

        # Бриллиант - надстройка над классом хода, а не отдельная ступень
        # падения оценки. Помечаем после прохода, когда известен ответ
        # соперника и можно проверить, была ли жертва принята.
        for index, entry in enumerate(side_plies):
            if _is_brilliant_sacrifice(side_plies, index, side_wins, turn):
                entry["classification"] = "brilliant"

        scored = [m for m in side_moves if m["classification"] is not None]
        decided = [m for m in side_moves if m["decided"]]

        losses = [
            m["loss_cp"]
            for m in scored
            if m["accuracy_model"] == "win_probability" and m["loss_cp"] is not None
        ]
        average_loss = round(sum(losses) / len(losses), 1) if losses else None

        counts = {
            "brilliant": 0,
            "best": 0,
            "excellent": 0,
            "good": 0,
            "inaccuracy": 0,
            "mistake": 0,
            "blunder": 0,
        }
        for item in scored:
            classification = item["classification"]
            if classification in counts:
                counts[classification] += 1

        outcome = game_outcome(board, turn)
        star_cap = star_cap_for_outcome(outcome)
        stars = min(stars_for_accuracy(accuracy), star_cap)

        reports[side] = {
            "outcome": outcome,
            "moves_analyzed": len(side_moves),
            "moves_scored": len(scored),
            "moves_decided": len(decided),
            "truncated": truncated[side],
            "accuracy": accuracy,
            "stars": stars,
            "star_cap": star_cap,
            "thresholds": {str(stars): threshold for stars, threshold in STAR_THRESHOLDS},
            "average_centipawn_loss": average_loss,
            "counts": counts,
            "moves": side_moves,
            "plies": side_plies,
        }

    return reports


def review_game(
    moves: list[str],
    player_color: str = "w",
    search_time_ms: int | None = None,
    max_player_moves: int | None = None,
    max_plies: int | None = None,
    start_fen: str | None = None,
) -> dict:
    """Разбирает партию и возвращает точность, звёзды и оценки ходов.

    Args:
        moves: Полная история партии в UCI от начальной позиции.
        start_fen: Начальная позиция для игры, загруженной из FEN/линии.
        player_color: Сторона игрока ("w" или "b").
        search_time_ms: Время поиска движка на одну позицию. ``None`` -
            подобрать под длину партии (см. ``search_time_for_game``).
        max_player_moves: Необязательный предел ходов игрока. По умолчанию
            оцениваются все ходы партии.
        max_plies: Необязательный предел оцениваемых полуходов. По умолчанию
            оцениваются все ходы партии.

    Raises:
        EngineUnavailable: Stockfish не загружен.
        ValueError: История содержит недопустимый ход.
    """
    side = "w" if player_color == "w" else "b"
    report = _review_sides(
        moves,
        (side,),
        start_fen=start_fen,
        search_time_ms=search_time_ms,
        max_player_moves=max_player_moves,
        max_plies=max_plies,
    )[side]

    return {"player_color": side, **report}


def review_both_sides(
    moves: list[str],
    start_fen: str | None = None,
    search_time_ms: int | None = None,
) -> dict[str, dict]:
    """Разбор партии сразу за обе стороны за один проход движка.

    Оценки позиций от стороны игрока не зависят, поэтому отчёт для
    соперника строится из того же прохода, что и отчёт для игрока:
    второй раз гонять Stockfish по всей партии не нужно.

    Args:
        moves: Полная история партии в UCI от начальной позиции.
        start_fen: Начальная позиция для игры, загруженной из FEN/линии.
        search_time_ms: Время поиска движка на одну позицию. ``None`` -
            подобрать под длину партии (см. ``search_time_for_game``).

    Returns:
        ``{"white": отчёт, "black": отчёт}``; каждый отчёт совпадает
        с тем, что вернул бы ``review_game`` для своей стороны.

    Raises:
        EngineUnavailable: Stockfish не загружен.
        ValueError: История содержит недопустимый ход.
    """
    reports = _review_sides(
        moves,
        ("w", "b"),
        start_fen=start_fen,
        search_time_ms=search_time_ms,
    )

    return {
        "white": {"player_color": "w", **reports["w"]},
        "black": {"player_color": "b", **reports["b"]},
    }
