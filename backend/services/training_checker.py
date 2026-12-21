"""Детерминированная проверка стандартных учебных заданий.

Базовый учебный курс не использует LLM и Stockfish: ответы проверяются
через python-chess и заранее заданные варианты в payload.
"""

from dataclasses import dataclass
from typing import Any

import chess

from backend.models.training_task import TrainingTask


class TrainingCheckError(ValueError):
    """Некорректно настроенное задание или ответ неподходящего формата."""


@dataclass(slots=True)
class TrainingCheckResult:
    correct: bool
    score: float
    feedback: str
    expected: dict[str, Any]
    details: dict[str, Any]


# Сбор звёзд (механика lichess «learn»): звёзды - это чужие пешки, которые
# стоят на доске невидимо для игрока. Сбор звезды = взятие этой пешки,
# поэтому каждый ход ответа обязан быть взятием ещё не собранной звезды.
MAX_COLLECT_MOVES = 40
# Ограничение поиска при проверке решаемости задания: позиции курса
# маленькие, лимит защищает только от патологического payload.
_MAX_REACHABILITY_STATES = 20000


def _board_for_task(task: TrainingTask) -> chess.Board:
    try:
        board = chess.Board(task.fen)
    except ValueError as exc:
        raise TrainingCheckError(f"Некорректный FEN в задании {task.id}: {exc}") from exc

    if not board.is_valid():
        raise TrainingCheckError(f"Позиция задания {task.id} не является корректной")
    return board


def _source_square(task: TrainingTask) -> int:
    if not task.source_square:
        raise TrainingCheckError("Для задания не задано source_square")
    try:
        return chess.parse_square(task.source_square.lower())
    except ValueError as exc:
        raise TrainingCheckError("Некорректное source_square") from exc


def _legal_moves_from(board: chess.Board, source_square: int) -> list[chess.Move]:
    return [move for move in board.legal_moves if move.from_square == source_square]


def _mode(task: TrainingTask) -> str:
    payload = task.payload or {}
    return str(payload.get("mode") or "all_legal_moves")


def _moves_for_mode(
    board: chess.Board,
    task: TrainingTask,
    source_square: int,
) -> list[chess.Move]:
    legal = _legal_moves_from(board, source_square)
    mode = _mode(task)

    if mode in {"all_legal_moves", "any_legal_move"}:
        return legal
    if mode in {"capture_squares", "legal_capture"}:
        return [move for move in legal if board.is_capture(move)]
    if mode == "accepted_moves":
        accepted = {
            str(move).strip().lower()
            for move in ((task.payload or {}).get("accepted_moves") or [])
        }
        return [move for move in legal if move.uci() in accepted]

    raise TrainingCheckError(f"Неизвестный режим проверки: {mode}")


def _normalize_squares(value: Any) -> set[str]:
    if not isinstance(value, list):
        raise TrainingCheckError("Ожидается массив selected_squares")

    result: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise TrainingCheckError("Названия клеток должны быть строками")
        square = item.strip().lower()
        try:
            chess.parse_square(square)
        except ValueError as exc:
            raise TrainingCheckError(f"Некорректная клетка: {item}") from exc
        result.add(square)
    return result


def _check_select_squares(
    board: chess.Board,
    task: TrainingTask,
    answer: dict[str, Any],
) -> TrainingCheckResult:
    source = _source_square(task)
    expected_moves = _moves_for_mode(board, task, source)
    # При превращении у пешки может быть четыре UCI-хода на одно и то же поле.
    # Для задания выбора клеток это по-прежнему одна конечная клетка.
    expected = {chess.square_name(move.to_square) for move in expected_moves}
    selected = _normalize_squares(answer.get("selected_squares"))

    correct = selected == expected
    union = selected | expected
    score = 1.0 if not union else len(selected & expected) / len(union)

    missing = sorted(expected - selected)
    extra = sorted(selected - expected)

    if correct:
        feedback = "Верно. Все необходимые клетки отмечены правильно."
    elif missing and extra:
        feedback = "Ответ частично верный: есть пропущенные и лишние клетки."
    elif missing:
        feedback = "Ответ частично верный: отмечены не все доступные клетки."
    else:
        feedback = "В ответе отмечены клетки, которые не подходят к условию."

    return TrainingCheckResult(
        correct=correct,
        score=round(score, 3),
        feedback=feedback,
        expected={"selected_squares": sorted(expected)},
        details={"missing": missing, "extra": extra},
    )


def _check_make_move(
    board: chess.Board,
    task: TrainingTask,
    answer: dict[str, Any],
) -> TrainingCheckResult:
    raw_move = answer.get("move")
    if not isinstance(raw_move, str) or not raw_move.strip():
        raise TrainingCheckError("Ожидается поле move в формате UCI")

    try:
        move = chess.Move.from_uci(raw_move.strip().lower())
    except ValueError as exc:
        raise TrainingCheckError("Некорректный UCI-ход") from exc

    source = _source_square(task)
    mode = _mode(task)
    if mode in {"all_legal_moves", "any_legal_move"}:
        # «Сделай любой ход» делает задание бессмысленным (ответ только что
        # показан предыдущим «отметьте все ходы»). Для make_move допустимы
        # только целевые режимы: accepted_moves или legal_capture.
        raise TrainingCheckError(
            "Задание make_move не должно принимать произвольный легальный ход: "
            "задайте accepted_moves или режим legal_capture."
        )
    acceptable = _moves_for_mode(board, task, source)
    acceptable_uci = sorted(m.uci() for m in acceptable)

    from_expected_square = move.from_square == source
    legal = move in board.legal_moves
    correct = from_expected_square and move in acceptable
    if correct:
        feedback = "Верно. Ход соответствует условию задания."
    elif not from_expected_square:
        feedback = f"Нужно сделать ход фигурой с поля {task.source_square}."
    elif not legal:
        feedback = "Этот ход нелегален в данной позиции."
    elif mode in {"capture_squares", "legal_capture"}:
        feedback = "Ход легален, но по условию необходимо выполнить взятие."
    else:
        feedback = "Ход легален, но не соответствует условию задания."

    return TrainingCheckResult(
        correct=correct,
        score=1.0 if correct else 0.0,
        feedback=feedback,
        expected={"moves": acceptable_uci},
        details={"legal": legal, "from_expected_square": from_expected_square},
    )


def _check_choose_option(
    task: TrainingTask,
    answer: dict[str, Any],
) -> TrainingCheckResult:
    payload = task.payload or {}
    options = payload.get("options") or []
    correct_option = payload.get("correct_option")

    if not isinstance(correct_option, str) or not correct_option:
        raise TrainingCheckError("Для choose_option не задан correct_option")
    if not isinstance(options, list) or not options:
        raise TrainingCheckError("Для choose_option не заданы options")

    available: dict[str, str] = {}
    for option in options:
        if not isinstance(option, dict):
            raise TrainingCheckError("Некорректный формат options")
        option_id = option.get("id")
        label = option.get("label")
        if isinstance(option_id, str) and isinstance(label, str):
            available[option_id] = label

    if correct_option not in available:
        raise TrainingCheckError("correct_option отсутствует в options")

    selected = answer.get("option")
    if not isinstance(selected, str) or selected not in available:
        raise TrainingCheckError("Ожидается поле option с идентификатором варианта")

    correct = selected == correct_option
    return TrainingCheckResult(
        correct=correct,
        score=1.0 if correct else 0.0,
        feedback=(
            "Верно. Выбран правильный вариант."
            if correct
            else "Ответ неверный. Попробуйте ещё раз и обратитесь к теории урока."
        ),
        expected={
            "option": correct_option,
            "label": available[correct_option],
        },
        details={
            "selected_option": selected,
            "selected_label": available[selected],
        },
    )


def _star_squares(task: TrainingTask) -> list[int]:
    """Клетки звёзд из payload.apples."""
    payload = task.payload or {}
    apples = payload.get("apples")
    if not isinstance(apples, list) or not apples:
        raise TrainingCheckError("Для collect_stars не заданы звёзды (payload.apples)")

    squares: list[int] = []
    for item in apples:
        if not isinstance(item, str):
            raise TrainingCheckError("Клетки звёзд должны быть строками")
        name = item.strip().lower()
        try:
            square = chess.parse_square(name)
        except ValueError as exc:
            raise TrainingCheckError(f"Некорректная клетка звезды: {item}") from exc
        if square in squares:
            raise TrainingCheckError(f"Клетка звезды повторяется: {name}")
        # chess.js отказывается строить FEN с пешкой на 1-й или 8-й
        # горизонтали («some pawns are on the edge rows»), поэтому звёзды
        # там запрещены: такое задание нерешаемо в UI.
        if chess.square_rank(square) in (0, 7):
            raise TrainingCheckError(
                f"Звезда не может стоять на крайней горизонтали: {name}"
            )
        squares.append(square)

    if len(squares) > MAX_COLLECT_MOVES:
        raise TrainingCheckError(f"Слишком много звёзд: максимум {MAX_COLLECT_MOVES}")
    return squares


def _nb_moves(task: TrainingTask) -> int:
    """Целевое число ходов задания collect_stars."""
    payload = task.payload or {}
    value = payload.get("nb_moves")
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise TrainingCheckError(
            "Для collect_stars nb_moves должно быть положительным целым"
        )
    return value


def _board_with_stars(board: chess.Board, squares: list[int]) -> chess.Board:
    """Ставит на клетки звёзд пешки соперника (цвет против хода игрока)."""
    for square in squares:
        if board.piece_at(square) is not None:
            raise TrainingCheckError(
                f"Звезда на клетке {chess.square_name(square)} занята фигурой"
            )

    star = chess.Piece(chess.PAWN, not board.turn)
    result = board.copy()
    for square in squares:
        # Дублирует проверку _star_squares: метод может быть вызван напрямую
        # с произвольным списком клеток.
        if chess.square_rank(square) in (0, 7):
            raise TrainingCheckError(
                "Звезда не может стоять на крайней горизонтали: "
                f"{chess.square_name(square)}"
            )
        result.set_piece_at(square, star)
    return result


def _play_player_move(board: chess.Board, move: chess.Move) -> None:
    """Играет ход игрока и возвращает ему очередь хода.

    Звёзды - неподвижные пешки соперника, поэтому после хода игрока
    соперник «пропускает ход» (null move). Иначе второй ход ответа
    достался бы другой стороне.
    """
    board.push(move)
    board.push(chess.Move.null())


def _all_stars_collectable(board: chess.Board, stars: frozenset[int], piece: str = "") -> bool:
    """Есть ли последовательность ходов, собирающая все звёзды.

    Перебираются только взятия звёзд: проверка ответа не принимает
    «пустых» ходов, поэтому задание, где фигуре нужно сначала
    перестроиться, нерешаемо. Взятие на проходе звезду не собирает -
    так же считает и проверка ответа.
    """
    seen: set[tuple[str, frozenset[int]]] = set()
    stack: list[tuple[chess.Board, frozenset[int]]] = [(board, stars)]

    while stack and len(seen) < _MAX_REACHABILITY_STATES:
        current, remaining = stack.pop()
        if not remaining:
            return True
        key = (current.fen(), remaining)
        if key in seen:
            continue
        seen.add(key)
        for move in current.legal_moves:
            if piece and current.piece_at(move.from_square).symbol().upper() != piece:
                continue
            if not current.is_capture(move) or move.to_square not in remaining:
                continue
            next_board = current.copy()
            _play_player_move(next_board, move)
            stack.append((next_board, remaining - {move.to_square}))

    return False


def _check_collect_stars(
    board: chess.Board,
    task: TrainingTask,
    answer: dict[str, Any],
) -> TrainingCheckResult:
    stars = _star_squares(task)
    nb_moves = _nb_moves(task)
    if nb_moves < len(stars):
        raise TrainingCheckError(
            f"Задание collect_stars некорректно: nb_moves ({nb_moves}) "
            f"меньше количества звёзд ({len(stars)})"
        )
    board = _board_with_stars(board, stars)
    remaining = frozenset(stars)

    piece = str(task.payload.get("piece") or "").upper()
    if not _all_stars_collectable(board, remaining, piece):
        raise TrainingCheckError(
            "Задание collect_stars некорректно: не все звёзды достижимы"
        )

    moves = answer.get("moves")
    if not isinstance(moves, list) or not moves:
        raise TrainingCheckError("Ожидается непустой массив moves в формате UCI")
    if len(moves) > MAX_COLLECT_MOVES:
        raise TrainingCheckError(f"Слишком много ходов: максимум {MAX_COLLECT_MOVES}")

    collected: list[str] = []
    for index, raw in enumerate(moves, start=1):
        if not isinstance(raw, str):
            raise TrainingCheckError(f"Ход {index} должен быть строкой UCI")
        uci = raw.strip().lower()
        try:
            move = chess.Move.from_uci(uci)
        except ValueError as exc:
            raise TrainingCheckError(f"Ход {index}: некорректный UCI") from exc
        if move not in board.legal_moves:
            raise TrainingCheckError(f"Ход {index} ({uci}) нелегален")

        if piece and board.piece_at(move.from_square).symbol().upper() != piece:
            raise TrainingCheckError(f"Ход {index}: используйте фигуру задания")

        if not remaining:
            return TrainingCheckResult(
                correct=False,
                score=0.0,
                feedback=f"Ход {index} не собирает звезду",
                expected={"nb_moves": nb_moves},
                details={
                    "failed_move": index,
                    "collected": collected,
                    "remaining": sorted(
                        chess.square_name(square) for square in remaining
                    ),
                },
            )

        _play_player_move(board, move)
        if move.to_square in remaining:
            remaining = remaining - {move.to_square}
            collected.append(chess.square_name(move.to_square))

    # Every target can be captured directly in a valid task, one per move.
    # A quiet move is legal, but makes a perfect route impossible.
    complete = not remaining
    minimum = len(stars)
    if complete and len(moves) == minimum:
        earned, feedback = 3, "Все цели собраны за минимум ходов!"
    elif complete:
        earned, feedback = 2, "Все цели собраны. Попробуйте пройти без лишних ходов."
    else:
        earned = 2 if len(collected) * 2 >= minimum else int(bool(collected))
        feedback = f"Собрано {len(collected)} из {minimum}. Для зачёта соберите все цели."

    return TrainingCheckResult(
        correct=complete,
        score=round(earned / 3, 2),
        feedback=feedback,
        expected={"nb_moves": minimum},
        details={
            "stars": earned,
            "collected": collected,
            "remaining": sorted(chess.square_name(square) for square in remaining),
            "moves_used": len(moves),
            "nb_moves": minimum,
        },
    )


def check_training_task(
    task: TrainingTask,
    answer: dict[str, Any],
) -> TrainingCheckResult:
    """Проверяет ответ в зависимости от типа стандартного задания."""
    if not isinstance(answer, dict):
        raise TrainingCheckError("answer должен быть JSON-объектом")

    # FEN проверяем для всех типов заданий: даже текстовый вопрос относится
    # к конкретной шахматной позиции, показанной пользователю.
    board = _board_for_task(task)

    if task.task_type == "select_squares":
        return _check_select_squares(board, task, answer)
    if task.task_type == "make_move":
        return _check_make_move(board, task, answer)
    if task.task_type == "choose_option":
        return _check_choose_option(task, answer)
    if task.task_type == "collect_stars":
        return _check_collect_stars(board, task, answer)

    raise TrainingCheckError(f"Тип задания {task.task_type!r} пока не поддерживается")
