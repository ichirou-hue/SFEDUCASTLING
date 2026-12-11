"""Данные модуля «Дебюты»: 30 дебютов, развилки и вариации.

Каждый урок описывает общую линию (ходы до развилки) и 2-3 вариации.
Задание строится из SAN-хода: FEN, ``source_square`` и UCI-эталон
вычисляются python-chess, поэтому в данных нет продублированных
позиций и эталонных ходов - рассинхронизировать их нельзя.

Формат шага линии:

- кортеж ``(SAN, заголовок, инструкция, пояснение)`` - ход игрока
  (белых), из него создаётся учебное задание;
- строка ``"SAN"`` - ответ соперника, задание не создаётся.

Развилка (вариация) начинается с ответа соперника: именно он и
определяет, по какой ветке пойдёт урок. Клиент проигрывает этот ход
на доске и показывает задания выбранной ветки.
"""

from __future__ import annotations

import json
from pathlib import Path

import chess

Step = str | tuple[str, str, str, str]

PIECE_RU = {
    chess.PAWN: "пешку",
    chess.KNIGHT: "коня",
    chess.BISHOP: "слона",
    chess.ROOK: "ладью",
    chess.QUEEN: "ферзя",
    chess.KING: "короля",
}
CENTER = {"d4", "e4", "c4", "d5", "e5"}
THEORY_PATH = Path(__file__).resolve().parents[1] / "knowledge" / "openings.json"
_THEORY: list[dict] | None = None
_POSITIONS: dict[tuple, list[tuple[int, dict, int]]] | None = None
BASE_MOVES: dict[str, list[str]] = {}

# Сколько первых полуходов урока проигрывается без заданий. Так урок не
# начинается каждый раз с общих 1.e4/1.d4/1.Nf3: ученик сразу видит
# позицию дебюта, а первым заданием становится характерный ход.
START_PLIES: dict[str, int] = {
    "italian": 4,
    "ruy-lopez": 4,
    "scotch": 4,
    "petrov": 4,
    "vienna": 2,
    "kings-gambit": 2,
    "four-knights": 4,
    "danish-gambit": 4,
    "sicilian": 1,
    "french": 1,
    "caro-kann": 1,
    "scandinavian": 1,
    "alekhine": 1,
    "pirc": 1,
    "modern": 1,
    "queens-gambit": 2,
    "slav": 2,
    "catalan": 2,
    "london": 2,
    "nimzo-indian": 2,
    "queens-indian": 2,
    "kings-indian": 2,
    "grunfeld": 2,
    "dutch": 1,
    "benoni": 2,
    "budapest": 2,
    "english": 0,
    "reti": 2,
    "bird": 0,
    "trompowsky": 2,
}


def _theory() -> list[dict]:
    """Теория дебютов из lichess-org/chess-openings (читается один раз)."""
    global _THEORY
    if _THEORY is None:
        data = json.loads(THEORY_PATH.read_text(encoding="utf-8"))
        _THEORY = data["openings"]
    return _THEORY


def _positions() -> dict[tuple, list[tuple[int, dict, int]]]:
    """Индекс "позиция -> линии базы", который строится за один проход.

    Без него каждый урок заново переигрывал всю базу (3 МБ теории) для
    поиска продолжений: сборка LESSONS на импорте занимала ~55 с.
    """

    global _POSITIONS
    if _POSITIONS is None:
        index: dict[tuple, list[tuple[int, dict, int]]] = {}
        for order, entry in enumerate(_theory()):
            entry_moves = entry.get("moves") or []
            if not entry_moves:
                continue
            board = chess.Board()
            for position, uci in enumerate(entry_moves):
                index.setdefault(board._transposition_key(), []).append(
                    (order, entry, position)
                )
                try:
                    board.push(chess.Move.from_uci(uci))
                except ValueError:
                    break
        _POSITIONS = index
    return _POSITIONS


def _describe(board: chess.Board, move: chess.Move) -> tuple[str, str, str]:
    """Заголовок, инструкция и пояснение для хода из теории дебютов."""
    san = board.san(move)
    dest = chess.square_name(move.to_square)
    piece = board.piece_at(move.from_square)
    after = board.copy()
    after.push(move)
    if (
        piece is not None
        and piece.piece_type == chess.KING
        and abs(move.to_square - move.from_square) == 2
    ):
        side = "короткая" if move.to_square > move.from_square else "длинная"
        return (
            "Рокировка",
            "Уведите короля из центра рокировкой.",
            f"{san} - {side} рокировка: король в безопасности, ладья вступает в игру.",
        )
    if board.is_capture(move):
        target = board.piece_at(move.to_square)
        name = PIECE_RU[target.piece_type] if target is not None else "фигуру"
        return (
            f"Взятие на {dest}",
            f"Возьмите {name} на {dest}.",
            f"{san}: белые берут {name} на {dest} и сохраняют инициативу.",
        )
    if after.is_checkmate():
        return (
            "Мат",
            "Завершите атаку матующим ходом.",
            f"{san} ставит мат.",
        )
    if after.is_check():
        return (
            "Шах",
            "Объявите шах, продолжая линию.",
            f"{san} объявляет шах и заставляет соперника реагировать.",
        )
    if piece is not None and piece.piece_type == chess.PAWN and dest in CENTER:
        return (
            f"Центр: {dest}",
            "Займите центр пешкой.",
            f"{san} укрепляет центр и открывает пространство фигурам.",
        )
    if piece is not None and piece.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) in (0, 7):
        return (
            f"Развитие: {dest}",
            "Развейте фигуру к центру.",
            f"{san} выводит фигуру с последней горизонтали и усиливает контроль над центром.",
        )
    return (
        f"План: {san}",
        "Продолжите теоретическую линию.",
        f"Теория рекомендует {san}: ход продолжает развитие и борется за центр.",
    )


def _candidates(board: chess.Board, prefix: list[str]):
    """Линии из базы, продолжающие позицию: сначала точный порядок ходов."""
    seen: set[str] = set()
    key = board._transposition_key()
    scoped: set[int] = set()
    if prefix:
        for order, entry in enumerate(_theory()):
            moves = entry.get("moves") or []
            if moves[: len(prefix)] != prefix:
                continue
            rest = moves[len(prefix) :]
            if not rest:
                continue
            token = " ".join(rest)
            if token in seen:
                continue
            seen.add(token)
            scoped.add(order)
            yield entry, rest
    yielded: set[int] = set()
    for order, entry, position in _positions().get(key, ()):
        if order in scoped or order in yielded:
            continue
        yielded.add(order)
        rest = (entry.get("moves") or [])[position:]
        token = " ".join(rest)
        if not rest or token in seen:
            continue
        seen.add(token)
        yield entry, rest


def _signature(board: chess.Board, move: chess.Move) -> tuple:
    """Ключ задания, совпадающий с сигнатурой в training_course_data."""
    return (
        board.fen(),
        chess.square_name(move.from_square),
        "make_move",
        ("accepted_moves", (move.uci(),)),
    )


def _task_signature(task: dict) -> tuple:
    payload = task.get("payload") or {}
    return (
        task["fen"],
        task["source_square"],
        task["task_type"],
        (payload.get("mode"), tuple(payload.get("accepted_moves") or ())),
    )


def _line_signatures(start: chess.Board, variations: list[dict]) -> set[tuple]:
    """Сигнатуры заданий из уже написанных веток."""
    result: set[tuple] = set()
    for variation in variations:
        board = start.copy()
        for step in variation["line"]:
            san = step if isinstance(step, str) else step[0]
            try:
                move = board.parse_san(san)
            except (ValueError, AssertionError):
                break
            if isinstance(step, tuple):
                result.add(_signature(board, move))
            board.push(move)
    return result


def _auto_variations(
    base_board: chess.Board,
    base_moves: list[str],
    used_keys: set[tuple[str, str]],
    need: int,
    used_intros: set[str] | None = None,
    used_signatures: set[tuple] | None = None,
) -> list[dict]:
    """Добирает ветки из базы дебютов, пока в уроке не станет 12 заданий."""
    if need <= 0:
        return []
    result: list[dict] = []
    used: set[tuple[str, str]] = set(used_keys)
    intros: set[str] = set(used_intros or ())
    signatures: set[tuple] = set(used_signatures or ())
    for entry, rest in sorted(
        _candidates(base_board, base_moves), key=lambda item: len(item[1]), reverse=True
    ):
        if len(rest) < 2:
            continue
        board = base_board.copy()
        intro_uci = rest[0]
        first_uci = rest[1]
        key = (intro_uci, first_uci)
        if key in used or intro_uci in intros:
            continue
        try:
            intro_move = chess.Move.from_uci(intro_uci)
        except ValueError:
            continue
        if intro_move not in board.legal_moves:
            continue
        intro_san = board.san(intro_move)
        intros.add(intro_uci)
        board.push(intro_move)
        steps: list[Step] = [intro_san]
        new_signatures: list[tuple] = []
        white_moves = 0
        for index, uci in enumerate(rest[1:]):
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                break
            if move not in board.legal_moves:
                break
            san = board.san(move)
            if index % 2 == 0:
                signature = _signature(board, move)
                if signature in signatures or signature in new_signatures:
                    break
                steps.append((san, *_describe(board, move)))
                new_signatures.append(signature)
                white_moves += 1
                if white_moves >= 3:
                    break
            else:
                steps.append(san)
            board.push(move)
        if white_moves < 2:
            continue
        used.add(key)
        signatures.update(new_signatures)
        result.append(
            {
                "id": f"auto-{len(result) + 1}-{intro_uci}-{first_uci}",
                "label": f"Вариант {intro_san} {steps[1][0] if len(steps) > 1 else ''}".strip(),
                "description": f"Теория: {entry.get('pgn', '')}.",
                "line": steps,
                "_white": white_moves,
            }
        )
        need -= white_moves
        if need <= 0:
            break
    return result


def _extend_variations(
    base_board: chess.Board,
    base_moves: list[str],
    variations: list[dict],
    need: int,
    used_signatures: set[tuple] | None = None,
) -> int:
    """Удлиняет уже написанные ветки, продолжая их линией из базы дебютов."""
    if need <= 0:
        return need
    signatures: set[tuple] = set(used_signatures or ())
    while need > 0:
        progress = False
        for variation in variations:
            if need <= 0:
                break
            board = base_board.copy()
            try:
                for step in variation["line"]:
                    san = step if isinstance(step, str) else step[0]
                    board.push(board.parse_san(san))
            except (ValueError, AssertionError):
                continue
            for entry, rest in sorted(_candidates(board, []), key=lambda item: len(item[1]), reverse=True):
                if not rest:
                    continue
                trial = board.copy()
                additions: list[Step] = []
                added_signatures: list[tuple] = []
                added = 0
                for uci in rest:
                    try:
                        move = chess.Move.from_uci(uci)
                    except ValueError:
                        break
                    if move not in trial.legal_moves:
                        break
                    san = trial.san(move)
                    if trial.turn == chess.WHITE:
                        signature = _signature(trial, move)
                        if signature in signatures:
                            break
                        additions.append((san, *_describe(trial, move)))
                        added_signatures.append(signature)
                        added += 1
                    else:
                        additions.append(san)
                    trial.push(move)
                    if added >= min(need, 3):
                        break
                if added:
                    variation["line"] = list(variation["line"]) + additions
                    signatures.update(added_signatures)
                    need -= added
                    progress = True
                    break
        if not progress:
            break
    if used_signatures is not None:
        used_signatures.update(signatures)
    return need


def _task(
    board: chess.Board,
    move: chess.Move,
    *,
    order: int,
    difficulty: int,
    title: str,
    instruction: str,
    explanation: str,
    branch: str | None,
) -> dict:
    piece = board.piece_at(move.from_square)
    payload: dict = {
        "piece": piece.symbol().upper() if piece else "P",
        "mode": "accepted_moves",
        "accepted_moves": [move.uci()],
    }
    if branch:
        payload["branch"] = branch
    return {
        "task_type": "make_move",
        "title": title,
        "instruction": instruction,
        "fen": board.fen(),
        "source_square": chess.square_name(move.from_square),
        "difficulty": difficulty,
        "payload": payload,
        "explanation": explanation,
        "sort_order": order,
    }


def _play(
    board: chess.Board,
    step: Step,
    *,
    branch: str | None,
    order: int,
    difficulty: int,
    tasks: list[dict],
    sans: list[str],
) -> None:
    if isinstance(step, tuple):
        san, title, instruction, explanation = step
        move = board.parse_san(san)
        tasks.append(
            _task(
                board,
                move,
                order=order,
                difficulty=difficulty,
                title=title,
                instruction=instruction,
                explanation=explanation,
                branch=branch,
            )
        )
        board.push(move)
        sans.append(san)
        return

    move = board.parse_san(step)
    board.push(move)
    sans.append(step)


def _line_text(start: chess.Board, sans: list[str]) -> str:
    """Нотационная запись ветки: ``3...Bc5 4.c3 Nf6 5.d4``."""
    board = start.copy()
    parts: list[str] = []
    for index, san in enumerate(sans):
        number = board.fullmove_number
        if board.turn == chess.WHITE:
            parts.append(f"{number}.{san}")
        elif index == 0:
            # Ветка начинается с хода соперника - только тут нужен "N...".
            parts.append(f"{number}...{san}")
        else:
            parts.append(san)
        board.push(board.parse_san(san))
    return " ".join(parts)


def _lesson(
    *,
    slug: str,
    title: str,
    section: str,
    order: int,
    theory: str,
    line: list[Step],
    variations: list[dict],
) -> dict:
    board = chess.Board()
    tasks: list[dict] = []
    common_sans: list[str] = []
    player_move = 0

    steps = list(line)
    start_plies = START_PLIES.get(slug, 0)
    for step in steps[:start_plies]:
        san = step if isinstance(step, str) else step[0]
        board.push(board.parse_san(san))
        common_sans.append(san)

    for step in steps[start_plies:]:
        player_move += 1 if isinstance(step, tuple) else 0
        _play(
            board,
            step,
            branch=None,
            order=len(tasks) + 1,
            difficulty=min(3, 1 + player_move // 3),
            tasks=tasks,
            sans=common_sans,
        )

    base_fen = board.fen()
    base_board = board.copy()
    base_moves = [move.uci() for move in board.move_stack]
    BASE_MOVES[slug] = base_moves

    # Если в рукописной линии мало заданий, добираем продолжения из базы
    # дебютов: так урок получает 12-15 ходов вместо 2-3 веток по два хода.
    variations = list(variations) + [
        dict(item) for item in EXTRA_VARIATIONS.get(slug, [])
    ]
    used_keys: set[tuple[str, str]] = set()
    intro_ucis: set[str] = set()
    existing_moves = 0
    for variation in variations:
        steps = variation["line"]
        existing_moves += sum(1 for step in steps if isinstance(step, tuple))
        probe = base_board.copy()
        intro_uci = None
        first_uci = None
        try:
            for step in steps:
                san = step if isinstance(step, str) else step[0]
                move = probe.parse_san(san)
                if intro_uci is None and not isinstance(step, tuple):
                    intro_uci = move.uci()
                if first_uci is None and isinstance(step, tuple):
                    first_uci = move.uci()
                probe.push(move)
        except (ValueError, AssertionError):
            continue
        if intro_uci and first_uci:
            used_keys.add((intro_uci, first_uci))
            intro_ucis.add(intro_uci)
    need = 12 - len(tasks) - existing_moves
    used_signatures = {_task_signature(task) for task in tasks}
    used_signatures |= _line_signatures(base_board, variations)
    if need > 0:
        need = _extend_variations(
            base_board, base_moves, variations, need, used_signatures
        )
    if need > 0:
        need = _apply_tails(base_board, slug, variations, need, used_signatures)
    if need > 0:
        auto = _auto_variations(
            base_board, base_moves, used_keys, need, intro_ucis, used_signatures
        )
        for item in auto:
            item.pop("_white", None)
        variations.extend(auto)

    variations_meta: list[dict] = []

    for index, variation in enumerate(variations, start=1):
        branch_board = base_board.copy()
        steps = list(variation["line"])
        intro_san = None
        intro_move = None

        if steps and not isinstance(steps[0], tuple):
            intro_san = steps.pop(0)
            move = branch_board.parse_san(intro_san)
            intro_move = move.uci()
            branch_board.push(move)

        branch_tasks: list[dict] = []
        branch_sans: list[str] = [intro_san] if intro_san else []
        branch_move = 0
        for step in steps:
            branch_move += 1 if isinstance(step, tuple) else 0
            _play(
                branch_board,
                step,
                branch=variation["id"],
                order=100 * index + len(branch_tasks) + 1,
                difficulty=min(3, 1 + branch_move // 3),
                tasks=branch_tasks,
                sans=branch_sans,
            )

        tasks.extend(branch_tasks)
        variations_meta.append(
            {
                "id": variation["id"],
                "label": variation["label"],
                "description": variation.get("description", ""),
                "fen": base_fen,
                "intro_move": intro_move,
                "intro_san": intro_san,
                "line": _line_text(base_board, branch_sans),
            }
        )

    unique_tasks: list[dict] = []
    seen_tasks: set[tuple] = set()
    for task in tasks:
        signature = _task_signature(task)
        if signature in seen_tasks:
            continue
        seen_tasks.add(signature)
        unique_tasks.append(task)
    tasks = unique_tasks

    return {
        "slug": slug,
        "title": title,
        "section_title": section,
        "theory": theory,
        "sort_order": order,
        "variations": variations_meta,
        "tasks": tasks,
    }


# Дополнительные ветки для дебютов, у которых база openings.json
# заканчивается раньше 12 заданий. Ходы проверены python-chess и
# соответствуют общепринятой теории: развивающие ходы обеих сторон.
EXTRA_VARIATIONS: dict[str, list[dict]] = {
    "vienna": [
        {
            "id": "bc5",
            "label": "2...Bc5 - симметричное развитие",
            "description": (
                "Чёрные выводят слона на активную диагональ. Белые играют "
                "Bc4, d3 и Nf3, спокойно заканчивая развитие."
            ),
            "line": [
                "Bc5",
                ("Bc4", "Слон на c4", "Чёрные вывели слона на c5. Поставьте слона f1 на c4.",
                 "3.Bc4 занимает активную диагональ и смотрит на f7."),
                "Nf6",
                ("d3", "Пешка d3", "Чёрные развили коня и напали на пешку e4. Сыграйте d2-d3.",
                 "4.d3 защищает пешку e4 и открывает слону c1 дорогу."),
                "d6",
                ("Nf3", "Развитие коня", "Чёрные сыграли d6. Развивайте коня g1 на f3.",
                 "5.Nf3 завершает развитие: белые готовы рокироваться."),
            ],
        },
    ],
    "danish-gambit": [
        {
            "id": "d3",
            "label": "4...d3 - пешка вклинивается",
            "description": (
                "Чёрные отдают пешку, чтобы задержать развитие белых. Белые "
                "забирают её слонами и заканчивают развитие."
            ),
            "line": [
                "d3",
                ("Bxd3", "Слон забирает пешку", "Чёрные толкнули пешку на d3. Возьмите её слоном f1.",
                 "5.Bxd3 забирает пешку и выводит слона на диагональ a6-f1."),
                "d5",
                ("exd5", "Размен в центре", "Чёрные ударили по центру. Возьмите пешку d5.",
                 "6.exd5 вскрывает линию e и оставляет чёрным изолированную пешку."),
                "Qxd5",
                ("O-O", "Рокировка", "Ферзь чёрных отыграл пешку. Рокируйтесь.",
                 "7.O-O завершает развитие: у белых пара слонов и открытые линии."),
            ],
        },
    ],
    "caro-kann": [
        {
            "id": "g6",
            "label": "3...g6 - фианкетто",
            "description": (
                "Чёрные строят фианкетто и давят на центр слоном g7. Белые "
                "спокойно развиваются и рокируются."
            ),
            "line": [
                "g6",
                ("Nf3", "Развитие коня", "Чёрные готовят слона на g7. Развивайте коня g1 на f3.",
                 "4.Nf3 занимает центр и готовит короткую рокировку."),
                "Bg7",
                ("Bc4", "Слон на c4", "Слон чёрных встал на g7. Выведите слона f1 на c4.",
                 "5.Bc4 нацелен на f7 и поддерживает давление в центре."),
                "Nf6",
                ("O-O", "Рокировка", "Чёрные развили коня. Рокируйтесь.",
                 "6.O-O уводит короля и завершает развитие белых."),
            ],
        },
        {
            "id": "e6",
            "label": "3...e6 - закрытый центр",
            "description": (
                "Чёрные укрепляют центр пешкой e6 и развивают слона на e7. "
                "Белые заканчивают развитие без осложнений."
            ),
            "line": [
                "e6",
                ("Nf3", "Развитие коня", "Чёрные укрепили центр пешкой e6. Выведите коня g1 на f3.",
                 "4.Nf3 развивает фигуру и защищает пешку e4."),
                "Nf6",
                ("Bd3", "Слон на d3", "Чёрные развили коня. Поставьте слона f1 на d3.",
                 "5.Bd3 готовит рокировку и смотрит на королевский фланг."),
                "Be7",
                ("O-O", "Рокировка", "Чёрные вывели слона на e7. Рокируйтесь.",
                 "6.O-O завершает развитие: у белых надёжный центр и пара слонов."),
            ],
        },
    ],
    "alekhine": [
        {
            "id": "exchange",
            "label": "3...Nxc3 - разменный вариант",
            "description": (
                "Чёрные разменивают коня, чтобы испортить белым пешки. Белые "
                "получают пару слонов и открытую линию b."
            ),
            "line": [
                "Nxc3",
                ("bxc3", "Взятие пешкой", "Конь чёрных взял вашего коня. Возьмите его пешкой b2.",
                 "4.bxc3 укрепляет центр: у белых пара слонов и полуоткрытая линия b."),
                "d6",
                ("Nf3", "Развитие коня", "Чёрные напали на пешку e5. Развивайте коня g1 на f3.",
                 "5.Nf3 защищает пешку e5 и готовит развитие."),
                "dxe5",
                ("Nxe5", "Возврат пешки", "Чёрные взяли на e5. Заберите их пешку конём.",
                 "6.Nxe5 ставит коня в центр и сохраняет перевес в развитии."),
            ],
        },
    ],
    "pirc": [
        {
            "id": "a6",
            "label": "4...a6 - подготовка b5",
            "description": (
                "Чёрные готовят наступление на ферзевом фланге. Белые "
                "заканчивают развитие и рокируются в длинную сторону."
            ),
            "line": [
                "a6",
                ("f3", "Укрепление e4", "Чёрные готовят b5. Сыграйте f2-f3.",
                 "5.f3 защищает пешку e4 и не даёт чёрным ударить по центру."),
                "b5",
                ("Qd2", "Ферзь на d2", "Чёрные начали наступление. Поставьте ферзя на d2.",
                 "6.Qd2 готовит длинную рокировку и связывает план."),
                "Bb7",
                ("O-O-O", "Длинная рокировка", "Слон чёрных вышел на b7. Рокируйтесь в длинную сторону.",
                 "7.O-O-O уводит короля и подключает ладью d1 к борьбе за центр."),
            ],
        },
        {
            "id": "nbd7",
            "label": "4...Nbd7 - схема с c6",
            "description": (
                "Чёрные развивают коня и готовят c6. Белые играют f3, Qd2 и "
                "закрывают центр ходом d5."
            ),
            "line": [
                "Nbd7",
                ("f3", "Укрепление e4", "Чёрные развили коня. Сыграйте f2-f3.",
                 "5.f3 забирает у чёрных поле e5 и защищает центр."),
                "c6",
                ("Qd2", "Ферзь на d2", "Чёрные сыграли c6. Поставьте ферзя на d2.",
                 "6.Qd2 готовит длинную рокировку."),
                "e5",
                ("d5", "Закрытие центра", "Чёрные ударили по центру. Продвиньте пешку d4 на d5.",
                 "7.d5 закрывает центр и оставляет белым больше пространства."),
            ],
        },
    ],
    "modern": [
        {
            "id": "c6",
            "label": "4...c6 - подготовка b5",
            "description": (
                "Чёрные готовят b5 и давление на ферзевом фланге. Белые "
                "заканчивают развитие и рокируются в длинную сторону."
            ),
            "line": [
                "c6",
                ("Qd2", "Ферзь на d2", "Чёрные сыграли c6. Поставьте ферзя на d2.",
                 "5.Qd2 готовит длинную рокировку."),
                "b5",
                ("f3", "Укрепление e4", "Чёрные начали b5. Сыграйте f2-f3.",
                 "6.f3 защищает пешку e4 и готовит g4."),
                "Nbd7",
                ("O-O-O", "Длинная рокировка", "Чёрные развили коня. Рокируйтесь в длинную сторону.",
                 "7.O-O-O уводит короля из центра и подключает ладью d1."),
            ],
        },
        {
            "id": "b6",
            "label": "4...b6 - фианкетто ферзевого слона",
            "description": (
                "Чёрные выводят слона на b7. Белые играют f3 и Qd2, готовя "
                "длинную рокировку."
            ),
            "line": [
                "b6",
                ("f3", "Укрепление e4", "Чёрные готовят слона на b7. Сыграйте f2-f3.",
                 "5.f3 защищает пешку e4."),
                "Bb7",
                ("Qd2", "Ферзь на d2", "Слон чёрных встал на b7. Поставьте ферзя на d2.",
                 "6.Qd2 готовит длинную рокировку и план атаки."),
                "Nbd7",
                ("O-O-O", "Длинная рокировка", "Чёрные развили коня. Рокируйтесь в длинную сторону.",
                 "7.O-O-O завершает расстановку: белые готовы к атаке на королевском фланге."),
            ],
        },
    ],
    "london": [
        {
            "id": "be7",
            "label": "4...Be7 - спокойное развитие",
            "description": (
                "Чёрные не торопятся с c5 и просто развиваются. Белые ставят "
                "слона на d3 и коня на d2."
            ),
            "line": [
                "Be7",
                ("Bd3", "Слон на d3", "Чёрные вывели слона на e7. Поставьте слона f1 на d3.",
                 "5.Bd3 развивает слона на активную диагональ."),
                "O-O",
                ("Nbd2", "Конь на d2", "Чёрные рокировались. Развивайте коня b1 на d2.",
                 "6.Nbd2 укрепляет центр и готовит Ne5."),
            ],
        },
        {
            "id": "c6",
            "label": "4...c6 - крепкий центр",
            "description": (
                "Чёрные укрепляют центр пешкой c6. Белые развивают слона и "
                "коня, не торопясь с активными действиями."
            ),
            "line": [
                "c6",
                ("Bd3", "Слон на d3", "Чёрные сыграли c6. Поставьте слона f1 на d3.",
                 "5.Bd3 выводит слона на активную диагональ."),
                "Be7",
                ("Nbd2", "Конь на d2", "Чёрные развили слона. Развивайте коня b1 на d2.",
                 "6.Nbd2 готовит Ne5 и укрепляет центр."),
            ],
        },
    ],
    "queens-indian": [
        {
            "id": "d5",
            "label": "4...d5 - захват центра",
            "description": (
                "Чёрные занимают центр пешкой d5. Белые завершают фианкетто "
                "и рокируются."
            ),
            "line": [
                "d5",
                ("Bg2", "Фианкетто", "Чёрные заняли центр. Поставьте слона f1 на g2.",
                 "5.Bg2 защищает короля и давит по большой диагонали."),
                "Be7",
                ("O-O", "Рокировка", "Чёрные вывели слона на e7. Рокируйтесь.",
                 "6.O-O завершает развитие белых."),
            ],
        },
    ],
    "dutch": [
        {
            "id": "d6",
            "label": "4...d6 - классическая схема",
            "description": (
                "Чёрные играют d6 и заканчивают развитие. Белые строят "
                "фианкетто и рокируются."
            ),
            "line": [
                "d6",
                ("g3", "Фианкетто", "Чёрные сыграли d6. Завершите фианкетто ходом g2-g3.",
                 "5.g3 готовит слона на g2 и укрепляет короля."),
                "Be7",
                ("Bg2", "Слон на g2", "Чёрные вывели слона на e7. Поставьте слона f1 на g2.",
                 "6.Bg2 защищает короля и давит по большой диагонали."),
                "O-O",
                ("O-O", "Рокировка", "Чёрные рокировались. Рокируйтесь и вы.",
                 "7.O-O завершает развитие: обе стороны разыграли классическую схему."),
            ],
        },
        {
            "id": "bb4",
            "label": "4...Bb4 - связка коня",
            "description": (
                "Чёрные связывают коня c3. Белые снимают связку слоном d2 и "
                "спокойно развиваются."
            ),
            "line": [
                "Bb4",
                ("Bd2", "Развязка коня", "Чёрные связали коня c3. Поставьте слона c1 на d2.",
                 "5.Bd2 снимает связку и готовит e3."),
                "O-O",
                ("e3", "Пешка e3", "Чёрные рокировались. Сыграйте e2-e3.",
                 "6.e3 укрепляет центр и открывает слону f1 дорогу."),
                "d6",
                ("Bd3", "Слон на d3", "Чёрные сыграли d6. Поставьте слона f1 на d3.",
                 "7.Bd3 завершает развитие ферзевого фланга."),
            ],
        },
    ],
    "budapest": [
        {
            "id": "g5",
            "label": "4...g5 - гамбитное продолжение",
            "description": (
                "Чёрные прогоняют слона и продолжают атаку на пешку e5. "
                "Белые отступают слоном и развиваются."
            ),
            "line": [
                "g5",
                ("Bg3", "Отступление слона", "Чёрные ударили пешкой g5 по слону. Отступите на g3.",
                 "5.Bg3 сохраняет слона на диагонали h2-b8."),
                "Bg7",
                ("Nf3", "Развитие коня", "Чёрные вывели слона. Развивайте коня g1 на f3.",
                 "6.Nf3 защищает пешку e5 и готовит рокировку."),
            ],
        },
        {
            "id": "d6",
            "label": "4...d6 - удар по пешке e5",
            "description": (
                "Чёрные сразу атакуют пешку e5. Белые развивают коня и "
                "удерживают лишнюю пешку."
            ),
            "line": [
                "d6",
                ("Nf3", "Развитие коня", "Чёрные напали на пешку e5. Развивайте коня g1 на f3.",
                 "5.Nf3 защищает пешку e5."),
                "Nc6",
                ("exd6", "Размен в центре", "Чёрные развили коня. Возьмите пешку d6.",
                 "6.exd6 вскрывает центр и оставляет чёрным отсталую пешку."),
                "Bxd6",
                ("Bxd6", "Размен слонов", "Слон чёрных взял на d6. Разменяйтесь.",
                 "7.Bxd6 убирает активного слона и упрощает позицию."),
            ],
        },
    ],
    "english": [
        {
            "id": "nd4",
            "label": "4...Nd4 - конь в центре",
            "description": (
                "Чёрные ставят коня на d4 и разменивают его. Белые получают "
                "пару слонов и удобную игру."
            ),
            "line": [
                "Nd4",
                ("Bg2", "Фианкетто", "Чёрные заняли поле d4. Завершите фианкетто ходом Bg2.",
                 "5.Bg2 защищает короля и давит на центр."),
                "Nxf3+",
                ("Bxf3", "Взятие слоном", "Конь чёрных взял вашего коня с шахом. Возьмите его слоном g2.",
                 "6.Bxf3 сохраняет белым пару слонов и контроль над центром."),
            ],
        },
    ],
    "reti": [
        {
            "id": "b6",
            "label": "5...b6 - фианкетто ферзевого слона",
            "description": (
                "Чёрные готовят слона на b7. Белые играют b3 и Bb2, занимая "
                "большую диагональ."
            ),
            "line": [
                "b6",
                ("b3", "Пешка b3", "Чёрные готовят фианкетто. Сыграйте b2-b3.",
                 "6.b3 готовит слона c1 на b2."),
                "Bb7",
                ("Bb2", "Слон на b2", "Слон чёрных встал на b7. Поставьте слона c1 на b2.",
                 "7.Bb2 занимает большую диагональ и поддерживает центр."),
            ],
        },
    ],
    "bird": [
        {
            "id": "nbd7",
            "label": "5...Nbd7 - развитие ферзевого коня",
            "description": (
                "Чёрные развивают коня и готовят c6. Белые играют d3 и Qe1, "
                "готовя атаку на королевском фланге."
            ),
            "line": [
                "Nbd7",
                ("d3", "Пешка d3", "Чёрные развили коня. Сыграйте d2-d3.",
                 "6.d3 открывает слону c1 дорогу."),
                "c6",
                ("Qe1", "Ферзь на e1", "Чёрные сыграли c6. Поставьте ферзя на e1.",
                 "7.Qe1 готовит перевод ферзя на h4 для атаки."),
            ],
        },
        {
            "id": "b6",
            "label": "5...b6 - фианкетто ферзевого слона",
            "description": (
                "Чёрные выводят слона на b7. Белые играют d3 и Qe1."
            ),
            "line": [
                "b6",
                ("d3", "Пешка d3", "Чёрные готовят слона на b7. Сыграйте d2-d3.",
                 "6.d3 открывает слону c1 дорогу."),
                "Bb7",
                ("Qe1", "Ферзь на e1", "Слон чёрных встал на b7. Поставьте ферзя на e1.",
                 "7.Qe1 готовит атаку на королевском фланге."),
            ],
        },
    ],
    "trompowsky": [
        {
            "id": "a6",
            "label": "5...a6 - подготовка b5",
            "description": (
                "Чёрные готовят b5 и игру на ферзевом фланге. Белые ставят "
                "ферзя на d2 и рокируются в длинную сторону."
            ),
            "line": [
                "a6",
                ("Qd2", "Ферзь на d2", "Чёрные сыграли a6. Поставьте ферзя на d2.",
                 "6.Qd2 готовит длинную рокировку."),
                "b5",
                ("O-O-O", "Длинная рокировка", "Чёрные начали b5. Рокируйтесь в длинную сторону.",
                 "7.O-O-O уводит короля из центра и подключает ладью d1."),
            ],
        },
        {
            "id": "c5",
            "label": "5...c5 - удар по центру",
            "description": (
                "Чёрные атакуют пешку d4. Белые продвигают её вперёд и "
                "развивают ферзя."
            ),
            "line": [
                "c5",
                ("d5", "Продвижение d5", "Чёрные ударили по центру. Продвиньте пешку d4 на d5.",
                 "6.d5 вскрывает игру и оставляет чёрным слабую пешку e6."),
                "Bd6",
                ("Qd2", "Ферзь на d2", "Чёрные вывели слона на d6. Поставьте ферзя на d2.",
                 "7.Qd2 готовит длинную рокировку и защищает пешку d5."),
            ],
        },
    ],
}


# Продолжения для уже написанных веток: короткий список SAN, который
# дописывается к линии (используется там, где новая ветка дублировала бы
# вступительный ход).
EXTRA_TAILS: dict[str, dict[str, list[str]]] = {
    "scandinavian": {"qd6": ["c6", "Bc4"], "qa5": ["Bg6", "h4"]},
    "petrov": {"stafford": ["Bc5", "Nc3", "O-O", "Be2"]},
    "danish-gambit": {
        "declined": ["Bg4", "Be2"],
        "accepted": ["d5", "exd5", "Qxd5", "Nc3"],
    },
    "alekhine": {"modern": ["c6", "Be2", "Nd7", "O-O"], "four-pawns": ["Be7", "O-O"]},
}



def _apply_tails(
    base_board: chess.Board,
    slug: str,
    variations: list[dict],
    need: int,
    used_signatures: set[tuple] | None = None,
) -> int:
    """Дописывает ручные продолжения к конкретным веткам урока."""
    tails = EXTRA_TAILS.get(slug, {})
    if not tails or need <= 0:
        return need
    signatures: set[tuple] = set(used_signatures or ())
    for variation in variations:
        if need <= 0:
            break
        sans = tails.get(variation["id"])
        if not sans:
            continue
        board = base_board.copy()
        try:
            for step in variation["line"]:
                san = step if isinstance(step, str) else step[0]
                board.push(board.parse_san(san))
        except (ValueError, AssertionError):
            continue
        additions: list[Step] = []
        for san in sans:
            try:
                move = board.parse_san(san)
            except ValueError:
                # Ход уже сыгран базой дебютов - пропускаем его.
                continue
            if board.turn == chess.WHITE:
                signature = _signature(board, move)
                if signature in signatures:
                    break
                additions.append((san, *_describe(board, move)))
                signatures.add(signature)
                need -= 1
            else:
                additions.append(san)
            board.push(move)
            if need <= 0:
                break
        if additions:
            variation["line"] = list(variation["line"]) + additions
    if used_signatures is not None:
        used_signatures.update(signatures)
    return need



LESSONS: list[dict] = [
    #
    # ОТКРЫТЫЕ ДЕБЮТЫ
    #
    _lesson(
        slug="italian",
        title="Итальянская партия",
        section="Открытые дебюты",
        order=1,
        theory=(
            "Итальянская партия начинается ходами 1.e4 e5 2.Nf3 Nc6 3.Bc4. Белые выводят "
            "слона на c4, нацеливаясь на слабую пешку f7. После этого игра расходится на "
            "две большие развилки: спокойная итальянская с 3...Bc5 и защита двух коней "
            "с 3...Nf6, где чёрные сразу контратакуют пешку e4."
        ),
        line=[
            ("e4", "Первый ход итальянской", "Белые открывают игру пешкой. Сделайте ход e2-e4.",
             "1.e4 занимает центр и открывает диагонали слону f1 и ферзю d1."),
            "e5",
            ("Nf3", "Развитие коня", "Чёрные ответили 1...e5. Развивайте коня g1 на f3.",
             "2.Nf3 атакует пешку e5 и развивает коня к центру."),
            "Nc6",
            ("Bc4", "Слон на c4", "Чёрные сыграли 2...Nc6. Выведите слона f1 на c4.",
             "3.Bc4 готовит давление на пешку f7 - слабое место чёрных в начале партии."),
        ],
        variations=[
            {
                "id": "giuoco-piano",
                "label": "3...Bc5 - классическая итальянская",
                "description": (
                    "Симметричный ответ: чёрные тоже выводят слона и готовят рокировку. "
                    "Белые играют c3 и d4, захватывая центр."
                ),
                "line": [
                    "Bc5",
                    ("c3", "Подготовка d2-d4", "После 3...Bc5 подготовьте продвижение пешки центра ходом c2-c3.",
                     "4.c3 поддерживает будущий d4 и забирает у коня чёрных поле d4."),
                    "Nf6",
                    ("d4", "Захват центра", "Чёрные развили коня. Сыграйте d2-d4.",
                     "5.d4 вскрывает центр и даёт белым пространственное преимущество."),
                ],
            },
            {
                "id": "two-knights",
                "label": "3...Nf6 - защита двух коней",
                "description": (
                    "Чёрные не защищают пешку e5, а сразу нападают на e4. Игра становится "
                    "острой: белые жертвуют пешку ради быстрого развития."
                ),
                "line": [
                    "Nf6",
                    ("d4", "Удар по центру", "Чёрные напали на пешку e4. Сыграйте d2-d4.",
                     "4.d4 сразу вскрывает центр и не даёт чёрным спокойно развиться."),
                    "exd4",
                    ("O-O", "Рокировка вместо возврата пешки", "Чёрные взяли на d4. Не отыгрывайте пешку - рокируйтесь.",
                     "5.O-O важнее пешки: король в безопасности, а конь f3 и слон c4 уже смотрят на f7."),
                ],
            },
        ],
    ),
    _lesson(
        slug="ruy-lopez",
        title="Испанская партия",
        section="Открытые дебюты",
        order=2,
        theory=(
            "Испанская партия (дебют Руи Лопеса) возникает после 1.e4 e5 2.Nf3 Nc6 3.Bb5. "
            "Слон не берёт коня, а давит на него, косвенно создавая угрозу пешке e5. Это "
            "один из самых гибких дебютов: после него игра может идти по берлинскому, "
            "разменному или закрытому варианту."
        ),
        line=[
            ("e4", "Начало испанской", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 борется за центр и открывает игру."),
            "e5",
            ("Nf3", "Конь против e5", "После 1...e5 выведите коня g1 на f3.",
             "2.Nf3 атакует пешку e5 и развивает коня."),
            "Nc6",
            ("Bb5", "Слон на b5", "Чёрные защитили пешку ходом 2...Nc6. Поставьте слона f1 на b5.",
             "3.Bb5 давит на коня c6 и косвенно угрожает пешке e5."),
        ],
        variations=[
            {
                "id": "berlin",
                "label": "3...Nf6 - берлинская защита",
                "description": (
                    "Чёрные отвечают контратакой на e4. После размена ферзей партия часто "
                    "переходит в спокойный эндшпиль, который любят играть чёрные."
                ),
                "line": [
                    "Nf6",
                    ("O-O", "Рокировка", "Соперник напал на пешку e4. Не защищайте её - рокируйтесь.",
                     "4.O-O отдаёт пешку, но гарантирует безопасность короля и быстрый перевес в развитии."),
                    "Nxe4",
                    ("Re1", "Ладья на открытую линию", "Чёрные взяли пешку e4. Поставьте ладью f1 на e1.",
                     "5.Re1 давит на коня e4 по открытой линии и готовит d4."),
                ],
            },
            {
                "id": "morphy",
                "label": "3...a6 - разменный вариант",
                "description": (
                    "Чёрные спрашивают у слона, что он будет делать. Размен на c6 вскрывает "
                    "белым линию b и даёт удобную игру без теории."
                ),
                "line": [
                    "a6",
                    ("Bxc6", "Размен слона", "Чёрные прогнали слона ходом 3...a6. Возьмите коня на c6.",
                     "4.Bxc6 разменивает активного коня чёрных и портит им пешки."),
                    "dxc6",
                    ("O-O", "Рокировка", "Чёрные взяли слоном пешкой. Заканчивайте развитие короля.",
                     "5.O-O безопасно: у белых здоровая структура и линия d для ладьи."),
                ],
            },
        ],
    ),
    _lesson(
        slug="scotch",
        title="Шотландская партия",
        section="Открытые дебюты",
        order=3,
        theory=(
            "Шотландская партия начинается ходами 1.e4 e5 2.Nf3 Nc6 3.d4. Белые сразу "
            "вскрывают центр вместо спокойного развития. После 3...exd4 4.Nxd4 конь "
            "занимает центральное поле d4, а игра расходится на классический вариант "
            "4...Bc5 и вариант Шмидта с 4...Nf6."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e5",
            ("Nf3", "Развитие коня", "После 1...e5 выведите коня на f3.",
             "2.Nf3 атакует пешку e5."),
            "Nc6",
            ("d4", "Вскрытие центра", "Чёрные сыграли 2...Nc6. Вскройте центр ходом 3.d4.",
             "3.d4 атакует e5 и открывает линии белым фигурам."),
            "exd4",
            ("Nxd4", "Конь в центре", "Чёрные взяли на d4. Верните пешку ходом коня.",
             "4.Nxd4 ставит коня в центр и возвращает пешку."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "4...Bc5 - классический вариант",
                "description": (
                    "Чёрные развивают слона с темпом на коня d4. Белые отвечают Be3 и "
                    "завершают развитие."
                ),
                "line": [
                    "Bc5",
                    ("Be3", "Защита коня", "Чёрные напали слоном на коня d4. Закройте его ходом Be3.",
                     "5.Be3 защищает коня и развивает слона на удобную диагональ."),
                    "Qf6",
                    ("c3", "Укрепление центра", "Чёрные давят ферзём на d4. Сыграйте c2-c3.",
                     "6.c3 поддерживает коня d4 и ограничивает слона c5."),
                ],
            },
            {
                "id": "schmidt",
                "label": "4...Nf6 - вариант Шмидта",
                "description": (
                    "Чёрные развивают коня и готовят давление на e4. Белый конь берёт c6, "
                    "портит чёрным пешки, а затем белые играют e5."
                ),
                "line": [
                    "Nf6",
                    ("Nxc6", "Размен коня", "Чёрные напали на пешку e4. Возьмите коня на c6.",
                     "5.Nxc6 разрушает пешечную структуру чёрных на ферзевом фланге."),
                    "bxc6",
                    ("e5", "Пешка вперёд", "Чёрные взяли пешкой. Продвиньте пешку e4 на e5.",
                     "6.e5 выигрывает пространство и выгоняет коня f6 с активной позиции."),
                ],
            },
        ],
    ),
    _lesson(
        slug="petrov",
        title="Русская партия",
        section="Открытые дебюты",
        order=4,
        theory=(
            "Русская партия (защита Петрова) начинается ходами 1.e4 e5 2.Nf3 Nf6. Чёрные "
            "не защищают пешку e5, а сами атакуют e4. После 3.Nxe5 игра обычно переходит "
            "в симметричную позицию, где важнее точность, чем теория."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e5",
            ("Nf3", "Развитие коня", "После 1...e5 выведите коня на f3.",
             "2.Nf3 атакует пешку e5."),
            "Nf6",
            ("Nxe5", "Взятие пешки", "Чёрные контратаковали пешку e4. Возьмите пешку e5.",
             "3.Nxe5 выигрывает пешку, но требует аккуратной игры: чёрные сразу вернут материал."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "3...d6 - классическая русская",
                "description": (
                    "Чёрные выгоняют коня и затем отыгрывают пешку. Позиция остаётся "
                    "симметричной, и всё решает развитие."
                ),
                "line": [
                    "d6",
                    ("Nf3", "Отступление коня", "Чёрные напали на коня. Отступите на f3.",
                     "4.Nf3 возвращает коня на активное поле и защищает e4."),
                    "Nxe4",
                    ("d4", "Захват центра", "Чёрные отыграли пешку. Сыграйте d2-d4.",
                     "5.d4 занимает центр и открывает слона c1."),
                ],
            },
            {
                "id": "stafford",
                "label": "3...Nc6 - гамбит Стаффорда",
                "description": (
                    "Чёрные не отыгрывают пешку сразу, а развиваются с темпом. Белым "
                    "нужно точно разменяться и не попасть под тактические удары."
                ),
                "line": [
                    "Nc6",
                    ("Nxc6", "Размен коня", "Чёрные атаковали коня. Возьмите на c6.",
                     "4.Nxc6 убирает активного коня и вскрывает чёрным сдвоенные пешки."),
                    "dxc6",
                    ("d3", "Укрепление e4", "Чёрные взяли пешкой. Сыграйте d2-d3, укрепляя пешку e4.",
                     "5.d3 надёжнее, чем 5.d4: пешка e4 защищена, и чёрные не получают тактических ударов."),
                ],
            },
        ],
    ),
    _lesson(
        slug="vienna",
        title="Венская партия",
        section="Открытые дебюты",
        order=5,
        theory=(
            "Венская партия начинается ходами 1.e4 e5 2.Nc3. Белые развивают коня, "
            "оставляя открытой пешку f2, и готовят f4 - агрессивный план, похожий на "
            "королевский гамбит, но с уже развитым конём."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e5",
            ("Nc3", "Конь на c3", "Чёрные ответили 1...e5. Развивайте коня b1 на c3.",
             "2.Nc3 развивает коня и не блокирует пешку f, которая может пойти на f4."),
        ],
        variations=[
            {
                "id": "vienna-gambit",
                "label": "2...Nf6 - венский гамбит",
                "description": (
                    "Самый принципиальный вариант: белые играют f4 и жертвуют пешку ради "
                    "атаки по линии f."
                ),
                "line": [
                    "Nf6",
                    ("f4", "Пешка f4", "Чёрные развили коня. Сыграйте f2-f4.",
                     "3.f4 атакует пешку e5 и открывает линию f для ладьи."),
                    "d5",
                    ("fxe5", "Взятие на e5", "Чёрные ударили по центру ходом 3...d5. Возьмите пешку e5.",
                     "4.fxe5 выигрывает пешку; чёрным придётся тратить время на её возврат."),
                ],
            },
            {
                "id": "quiet",
                "label": "2...Nc6 - спокойная венская",
                "description": (
                    "Чёрные развивают коня и готовятся к борьбе за центр. Белые выводят "
                    "слона и ставят ферзя на активную позицию."
                ),
                "line": [
                    "Nc6",
                    ("Bc4", "Слон на c4", "Чёрные развили коня. Выведите слона f1 на c4.",
                     "3.Bc4 нацеливает слона на f7 и готовит атаку."),
                    "Bc5",
                    ("Qg4", "Ферзь в атаку", "Чёрные поставили слона на c5. Выведите ферзя на g4.",
                     "4.Qg4 создаёт давление на g7 и готовит удар по королевскому флангу."),
                ],
            },
        ],
    ),
    _lesson(
        slug="kings-gambit",
        title="Королевский гамбит",
        section="Открытые дебюты",
        order=6,
        theory=(
            "Королевский гамбит начинается ходами 1.e4 e5 2.f4. Белые предлагают пешку, "
            "чтобы освободить линию f и атаковать короля. Чёрные могут принять гамбит "
            "ходом 2...exf4 или отклонить его ходом 2...Bc5."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e5",
            ("f4", "Гамбитная пешка", "Чёрные ответили 1...e5. Сыграйте f2-f4.",
             "2.f4 предлагает пешку и открывает линию f для ладьи."),
        ],
        variations=[
            {
                "id": "accepted",
                "label": "2...exf4 - принятый гамбит",
                "description": (
                    "Чёрные забирают пешку. Белые развивают коня и готовят d4, получая "
                    "сильный центр в обмен на материал."
                ),
                "line": [
                    "exf4",
                    ("Nf3", "Развитие коня", "Чёрные взяли пешку f4. Развивайте коня g1 на f3.",
                     "3.Nf3 не даёт чёрным закрепить пешку f4 и развивает фигуру."),
                    "d6",
                    ("d4", "Центр", "Чёрные защитили пешку ходом d6. Сыграйте d2-d4.",
                     "4.d4 строит мощный пешечный центр и открывает слону c1 дорогу."),
                ],
            },
            {
                "id": "declined",
                "label": "2...Bc5 - отклонённый гамбит",
                "description": (
                    "Чёрные игнорируют пешку и развивают слона. Белые всё равно играют "
                    "Nf3 и d4, получая удобную игру."
                ),
                "line": [
                    "Bc5",
                    ("Nf3", "Развитие коня", "Чёрные развили слона. Выведите коня на f3.",
                     "3.Nf3 защищает пешку f4 и готовит d4."),
                    "d6",
                    ("c3", "Пешечный центр", "Чёрные сыграли d6. Укрепите центр ходом c2-c3.",
                     "4.c3 готовит d4 и даёт белым прочную пешечную цепь."),
                ],
            },
        ],
    ),
    _lesson(
        slug="four-knights",
        title="Дебют четырёх коней",
        section="Открытые дебюты",
        order=7,
        theory=(
            "Дебют четырёх коней начинается ходами 1.e4 e5 2.Nf3 Nc6 3.Nc3 Nf6. Обе "
            "стороны развивают коней и избегают ранних осложнений. После 4.Bb5 игра "
            "может стать симметричной или свернуть в вариант Рубинштейна с 4...Nd4."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e5",
            ("Nf3", "Развитие коня", "После 1...e5 выведите коня на f3.",
             "2.Nf3 атакует e5."),
            "Nc6",
            ("Nc3", "Второй конь", "Чёрные развили коня. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку e4 и развивает фигуру."),
            "Nf6",
            ("Bb5", "Слон на b5", "Чёрные развили второго коня. Поставьте слона на b5.",
             "4.Bb5 связывает коня c6 и давит на пешку e5."),
        ],
        variations=[
            {
                "id": "symmetrical",
                "label": "4...Bb4 - симметричный вариант",
                "description": (
                    "Чёрные отвечают зеркально. Партия часто заканчивается быстрыми "
                    "разменами и спокойной позицией."
                ),
                "line": [
                    "Bb4",
                    ("O-O", "Рокировка", "Чёрные связали коня. Рокируйтесь.",
                     "5.O-O уводит короля из центра и готовит Re1."),
                    "O-O",
                    ("d3", "Укрепление e4", "Чёрные тоже рокировались. Сыграйте d2-d3.",
                     "6.d3 защищает пешку e4 и открывает слону c1 дорогу."),
                ],
            },
            {
                "id": "rubinstein",
                "label": "4...Nd4 - вариант Рубинштейна",
                "description": (
                    "Чёрные меняют коня на слона, чтобы получить пешечное преимущество "
                    "и освободиться от связки."
                ),
                "line": [
                    "Nd4",
                    ("Nxd4", "Размен", "Чёрные поставили коня на d4 с темпом. Возьмите его.",
                     "5.Nxd4 убирает активного коня чёрных и сохраняет белым инициативу."),
                    "exd4",
                    ("Nd5", "Конь в центр", "Чёрные взяли пешкой. Поставьте коня c3 на d5.",
                     "6.Nd5 занимает сильное центральное поле и мешает чёрным развиваться."),
                ],
            },
        ],
    ),
    _lesson(
        slug="danish-gambit",
        title="Датский гамбит",
        section="Открытые дебюты",
        order=8,
        theory=(
            "Датский гамбит начинается ходами 1.e4 e5 2.Nf3 Nc6 3.d4 exd4 4.c3. Белые "
            "жертвуют одну или две пешки, чтобы быстро развить слонов и получить атаку. "
            "Чёрные могут принять гамбит или отклонить его ходом 4...d5."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e5",
            ("Nf3", "Развитие коня", "После 1...e5 выведите коня на f3.",
             "2.Nf3 атакует пешку e5."),
            "Nc6",
            ("d4", "Вскрытие центра", "Чёрные сыграли 2...Nc6. Сыграйте d2-d4.",
             "3.d4 атакует e5 и открывает линии."),
            "exd4",
            ("c3", "Жертва пешки", "Чёрные взяли на d4. Предложите ещё одну пешку ходом c2-c3.",
             "4.c3 убирает пешку d4 с пути и открывает диагональ слону f1."),
        ],
        variations=[
            {
                "id": "accepted",
                "label": "4...dxc3 - принятый гамбит",
                "description": (
                    "Чёрные забирают вторую пешку. Белые выводят слона на c4 и получают "
                    "сильную атаку по диагонали a2-g8."
                ),
                "line": [
                    "dxc3",
                    ("Bc4", "Слон в атаку", "Чёрные взяли пешку. Выведите слона f1 на c4.",
                     "5.Bc4 нацеливается на f7 и открывает ферзю дорогу."),
                    "cxb2",
                    ("Bxb2", "Возврат материала", "Чёрные взяли пешку b2. Заберите пешку слоном.",
                     "6.Bxb2 возвращает материал и оставляет белым двух активных слонов."),
                ],
            },
            {
                "id": "declined",
                "label": "4...d5 - отклонённый гамбит",
                "description": (
                    "Чёрные отдают центр, но не берут пешку. Белые размениваются на d5 и "
                    "сохраняют инициативу."
                ),
                "line": [
                    "d5",
                    ("exd5", "Взятие в центре", "Чёрные сыграли 4...d5. Возьмите пешку на d5.",
                     "5.exd5 убирает пешку e5 и открывает слону c1 дорогу."),
                    "Qxd5",
                    ("cxd4", "Возврат пешки", "Чёрные взяли ферзём. Заберите пешку на d4.",
                     "6.cxd4 восстанавливает материал и даёт белым сильный пешечный центр."),
                ],
            },
        ],
    ),
    #
    # ПОЛУОТКРЫТЫЕ ДЕБЮТЫ
    #
    _lesson(
        slug="sicilian",
        title="Сицилианская защита",
        section="Полуоткрытые дебюты",
        order=9,
        theory=(
            "Сицилианская защита начинается с 1.e4 c5. Чёрные не повторяют ход белых, а "
            "сразу борются за центр с фланга. После 2.Nf3 d6 3.d4 игра расходится на "
            "открытый вариант с 3...cxd4 и вариант Найдорфа с 3...Nf6."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "c5",
            ("Nf3", "Мобилизация", "Чёрные ответили 1...c5. Развивайте коня на f3.",
             "2.Nf3 развивает коня и готовит d4."),
            "d6",
            ("d4", "Прорыв центра", "Чёрные сыграли 2...d6. Сыграйте d2-d4.",
             "3.d4 вскрывает центр и создаёт напряжение."),
        ],
        variations=[
            {
                "id": "open",
                "label": "3...cxd4 - открытая сицилианская",
                "description": (
                    "Чёрные размениваются в центре. Белые возвращают пешку конём и "
                    "получают удобную фигурную игру."
                ),
                "line": [
                    "cxd4",
                    ("Nxd4", "Возврат пешки", "Чёрные взяли на d4. Верните пешку конём.",
                     "4.Nxd4 ставит коня в центр и открывает ферзю и слону c1 дорогу."),
                    "Nf6",
                    ("Nc3", "Развитие", "Чёрные развили коня. Выведите коня b1 на c3.",
                     "5.Nc3 защищает коня d4 и развивает фигуру."),
                ],
            },
            {
                "id": "najdorf",
                "label": "3...Nf6 - вариант Найдорфа",
                "description": (
                    "Чёрные развивают коня и готовят a6 и e5. Белые занимают центр конём "
                    "и развивают слона на e3."
                ),
                "line": [
                    "Nf6",
                    ("Nc3", "Развитие", "Чёрные развили коня. Выведите коня b1 на c3.",
                     "4.Nc3 защищает пешку e4 и готовит развитие."),
                    "cxd4",
                    ("Nxd4", "Возврат пешки", "Чёрные взяли на d4. Возьмите конём.",
                     "5.Nxd4 занимает центр и готовит Be3."),
                ],
            },
        ],
    ),
    _lesson(
        slug="french",
        title="Французская защита",
        section="Полуоткрытые дебюты",
        order=10,
        theory=(
            "Французская защита образуется ходами 1.e4 e6 2.d4 d5. Чёрные строят прочную "
            "пешечную цепь и готовят контригру на ферзевом фланге. После 3.Nc3 игра "
            "расходится на классический вариант с 3...Nf6 и вариант Винавера с 3...Bb4."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "e6",
            ("d4", "Ферзевая пешка", "После 1...e6 сыграйте d2-d4.",
             "2.d4 занимает сильное центральное поле."),
            "d5",
            ("Nc3", "Развитие коня", "Чёрные ответили 2...d5. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку e4 и развивает фигуру."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "3...Nf6 - классическая французская",
                "description": (
                    "Чёрные давят на e4. Белые продвигают пешку на e5 и получают "
                    "пространство на королевском фланге."
                ),
                "line": [
                    "Nf6",
                    ("e5", "Пешка на e5", "Чёрные напали на пешку e4. Продвиньте её на e5.",
                     "4.e5 выигрывает пространство и выгоняет коня f6."),
                    "Nfd7",
                    ("f4", "Поддержка пешки", "Чёрные отступили конём. Сыграйте f2-f4.",
                     "5.f4 закрепляет пешку e5 и открывает белым план атаки на короля."),
                ],
            },
            {
                "id": "winawer",
                "label": "3...Bb4 - вариант Винавера",
                "description": (
                    "Чёрные связывают коня и угрожают взять e4. Белые идут на острый "
                    "вариант с пешкой e5 и a3."
                ),
                "line": [
                    "Bb4",
                    ("e5", "Пешка на e5", "Чёрные связали коня. Продвиньте пешку e4 на e5.",
                     "4.e5 выигрывает пространство и не даёт чёрным спокойно развиться."),
                    "c5",
                    ("a3", "Атака слона", "Чёрные ударили по центру ходом c5. Прогоните слона ходом a3.",
                     "5.a3 заставляет слона b4 определиться и готовит размен."),
                ],
            },
        ],
    ),
    _lesson(
        slug="caro-kann",
        title="Защита Каро-Канн",
        section="Полуоткрытые дебюты",
        order=11,
        theory=(
            "Защита Каро-Канн начинается ходами 1.e4 c6 2.d4 d5. В отличие от французской "
            "защиты, чёрные не запирают слона c8, а готовят его вывод на f5. После "
            "3.Nc3 игра может идти на классический вариант с 3...dxe4 или продвижение "
            "с 3...Nf6."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "c6",
            ("d4", "Центр", "Чёрные подготовили d5 ходом 1...c6. Сыграйте d2-d4.",
             "2.d4 занимает центр и создаёт напряжение."),
            "d5",
            ("Nc3", "Развитие коня", "Чёрные сыграли 2...d5. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку e4."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "3...dxe4 - классический вариант",
                "description": (
                    "Чёрные меняют пешки в центре и выводят слона на f5. Белые "
                    "развиваются через Ng3 и h3."
                ),
                "line": [
                    "dxe4",
                    ("Nxe4", "Возврат пешки", "Чёрные взяли на e4. Заберите пешку конём.",
                     "4.Nxe4 возвращает материал и ставит коня в центр."),
                    "Bf5",
                    ("Ng3", "Атака слона", "Чёрные вывели слона на f5. Атакуйте его конём.",
                     "5.Ng3 выигрывает темп и заставляет слона отступить."),
                ],
            },
            {
                "id": "advance",
                "label": "3...Nf6 - продвижение",
                "description": (
                    "Чёрные давят на e4 конём. Белые продвигают пешку на e5 и играют f4, "
                    "получая пространство."
                ),
                "line": [
                    "Nf6",
                    ("e5", "Пешка на e5", "Чёрные напали на e4. Продвиньте пешку на e5.",
                     "4.e5 выигрывает пространство и выгоняет коня f6."),
                    "Nfd7",
                    ("f4", "Поддержка", "Чёрные отступили конём. Сыграйте f2-f4.",
                     "5.f4 закрепляет пешку e5 и готовит атаку на королевском фланге."),
                ],
            },
        ],
    ),
    _lesson(
        slug="scandinavian",
        title="Скандинавская защита",
        section="Полуоткрытые дебюты",
        order=12,
        theory=(
            "Скандинавская защита начинается ходом 1...d5 в ответ на 1.e4. Чёрные сразу "
            "меняют центральную пешку и выводят ферзя. После 3.Nc3 ферзь должен "
            "отступить: на a5 или на d6 - это и есть главная развилка дебюта."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "d5",
            ("exd5", "Взятие", "Чёрные сыграли 1...d5. Возьмите пешку на d5.",
             "2.exd5 убирает пешку d5 и открывает линию e."),
            "Qxd5",
            ("Nc3", "Развитие с темпом", "Чёрные взяли ферзём. Атакуйте ферзя конём b1-c3.",
             "3.Nc3 развивает коня и заставляет ферзя отступить."),
        ],
        variations=[
            {
                "id": "qa5",
                "label": "3...Qa5 - классическая скандинавская",
                "description": (
                    "Ферзь уходит на a5, откуда давит на d2. Белые спокойно развиваются "
                    "и готовят рокировку."
                ),
                "line": [
                    "Qa5",
                    ("d4", "Центр", "Ферзь отступил на a5. Займите центр ходом d2-d4.",
                     "4.d4 строит сильный центр и открывает слону c1 дорогу."),
                    "Nf6",
                    ("Nf3", "Развитие", "Чёрные развили коня. Выведите коня g1 на f3.",
                     "5.Nf3 развивает фигуру и защищает пешку d4."),
                ],
            },
            {
                "id": "qd6",
                "label": "3...Qd6 - современная скандинавская",
                "description": (
                    "Ферзь остаётся в центре на d6. Белые развиваются и готовят удар "
                    "по ферзю."
                ),
                "line": [
                    "Qd6",
                    ("d4", "Центр", "Ферзь встал на d6. Сыграйте d2-d4.",
                     "4.d4 занимает центр и открывает диагональ слону c1."),
                    "Nf6",
                    ("Nf3", "Развитие", "Чёрные развили коня. Выведите коня на f3.",
                     "5.Nf3 завершает развитие и готовит Be3 с темпом на ферзя."),
                ],
            },
        ],
    ),
    _lesson(
        slug="alekhine",
        title="Защита Алехина",
        section="Полуоткрытые дебюты",
        order=13,
        theory=(
            "Защита Алехина начинается ходом 1...Nf6 в ответ на 1.e4. Чёрные провоцируют "
            "белых на продвижение пешек, чтобы потом атаковать растянутый центр. После "
            "2.e5 Nd5 3.d4 игра расходится на современный вариант с 3...d6 и вариант "
            "четырёх пешек с 3...Nb6."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "Nf6",
            ("e5", "Атака коня", "Чёрные вывели коня на f6. Продвиньте пешку на e5.",
             "2.e5 выгоняет коня и выигрывает пространство."),
            "Nd5",
            ("d4", "Центр", "Конь отступил на d5. Сыграйте d2-d4.",
             "3.d4 поддерживает пешку e5 и занимает центр."),
        ],
        variations=[
            {
                "id": "modern",
                "label": "3...d6 - современный вариант",
                "description": (
                    "Чёрные подрывают пешку e5. Белые развивают коня и отыгрывают пешку."
                ),
                "line": [
                    "d6",
                    ("Nf3", "Развитие", "Чёрные подорвали пешку e5. Развивайте коня g1 на f3.",
                     "4.Nf3 защищает пешку e5 и развивает фигуру."),
                    "dxe5",
                    ("Nxe5", "Возврат пешки", "Чёрные взяли на e5. Заберите пешку конём.",
                     "5.Nxe5 отыгрывает материал и ставит коня в центр."),
                ],
            },
            {
                "id": "four-pawns",
                "label": "3...Nb6 - вариант четырёх пешек",
                "description": (
                    "Чёрные отводят коня и готовятся бить по центру. Белые играют Nf3 и "
                    "развивают слона."
                ),
                "line": [
                    "Nb6",
                    ("Nf3", "Развитие", "Чёрные отвели коня на b6. Развивайте коня g1 на f3.",
                     "4.Nf3 защищает пешку e5 и готовит Be2."),
                    "e6",
                    ("Be2", "Развитие слона", "Чёрные сыграли e6. Поставьте слона f1 на e2.",
                     "5.Be2 готовит рокировку и укрепляет центр."),
                ],
            },
        ],
    ),
    _lesson(
        slug="pirc",
        title="Защита Пирца",
        section="Полуоткрытые дебюты",
        order=14,
        theory=(
            "Защита Пирца начинается ходами 1.e4 d6 2.d4 Nf6 3.Nc3 g6. Чёрные строят "
            "фианкетто и готовят контрудар по центру. Белые занимают центр и играют "
            "Be3 с f3, а чёрные выбирают между схемой 4...Bg7 и чешским вариантом "
            "с 4...c6."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "d6",
            ("d4", "Центр", "Чёрные сыграли 1...d6. Сыграйте d2-d4.",
             "2.d4 занимает центр и готовит развитие."),
            "Nf6",
            ("Nc3", "Развитие", "Чёрные развили коня. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку e4."),
            "g6",
            ("Be3", "Слон на e3", "Чёрные готовят фианкетто. Развивайте слона c1 на e3.",
             "4.Be3 поддерживает центр и готовит ферзевый план."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "4...Bg7 - классическая схема",
                "description": (
                    "Чёрные заканчивают фианкетто. Белые играют f3 и Qd2, готовя длинную "
                    "рокировку."
                ),
                "line": [
                    "Bg7",
                    ("f3", "Укрепление e4", "Чёрные вывели слона на g7. Сыграйте f2-f3.",
                     "5.f3 защищает пешку e4 и готовит Qd2 с длинной рокировкой."),
                    "O-O",
                    ("Qd2", "Ферзь на d2", "Чёрные рокировались. Поставьте ферзя на d2.",
                     "6.Qd2 связывает план с длинной рокировкой и атакой на королевском фланге."),
                ],
            },
            {
                "id": "czech",
                "label": "4...c6 - чешский вариант",
                "description": (
                    "Чёрные готовят b5 и давление на ферзевом фланге. Белые играют f3 и "
                    "развивают коня."
                ),
                "line": [
                    "c6",
                    ("f3", "Укрепление e4", "Чёрные готовят b5. Сыграйте f2-f3.",
                     "5.f3 защищает пешку e4 и готовит Qd2."),
                    "Nbd7",
                    ("Qd2", "Ферзь на d2", "Чёрные развили коня. Поставьте ферзя на d2.",
                     "6.Qd2 завершает расстановку и готовит длинную рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="modern",
        title="Современная защита",
        section="Полуоткрытые дебюты",
        order=15,
        theory=(
            "Современная защита начинается ходами 1.e4 g6 2.d4 Bg7. Чёрные отдают центр, "
            "чтобы потом атаковать его фигурами. Белые занимают пространство и "
            "выбирают между классической схемой с Nf6 и системой с a6."
        ),
        line=[
            ("e4", "Первый ход", "Сделайте первый ход белыми - e2-e4.",
             "1.e4 занимает центр."),
            "g6",
            ("d4", "Центр", "Чёрные готовят фианкетто. Сыграйте d2-d4.",
             "2.d4 занимает центр."),
            "Bg7",
            ("Nc3", "Развитие", "Чёрные вывели слона на g7. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку e4."),
            "d6",
            ("Be3", "Слон на e3", "Чёрные сыграли d6. Развивайте слона c1 на e3.",
             "4.Be3 поддерживает центр и готовит Qd2."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "4...Nf6 - классическая схема",
                "description": (
                    "Чёрные развивают коня. Белые играют Qd2 и f3, готовя длинную рокировку."
                ),
                "line": [
                    "Nf6",
                    ("Qd2", "Ферзь на d2", "Чёрные развили коня. Поставьте ферзя на d2.",
                     "5.Qd2 готовит длинную рокировку и связывает план атаки."),
                    "c6",
                    ("f3", "Укрепление e4", "Чёрные сыграли c6. Сыграйте f2-f3.",
                     "6.f3 защищает пешку e4 и завершает расстановку."),
                ],
            },
            {
                "id": "a6",
                "label": "4...a6 - система с a6",
                "description": (
                    "Чёрные готовят b5 и игру на ферзевом фланге. Белые спокойно "
                    "завершают развитие."
                ),
                "line": [
                    "a6",
                    ("Qd2", "Ферзь на d2", "Чёрные готовят b5. Поставьте ферзя на d2.",
                     "5.Qd2 готовит длинную рокировку."),
                    "b5",
                    ("f3", "Укрепление e4", "Чёрные начали наступление на ферзевом фланге. Сыграйте f2-f3.",
                     "6.f3 защищает пешку e4 и не даёт чёрным ударить по центру."),
                ],
            },
        ],
    ),
    #
    # ЗАКРЫТЫЕ ДЕБЮТЫ
    #
    _lesson(
        slug="queens-gambit",
        title="Ферзевый гамбит",
        section="Закрытые дебюты",
        order=16,
        theory=(
            "Ферзевый гамбит начинается ходами 1.d4 d5 2.c4. Белые предлагают пешку в "
            "обмен на контроль над центром. Чёрные могут принять гамбит ходом 2...dxc4 "
            "или отклонить его ходом 2...e6."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 борется за центральные поля d5 и e5."),
            "d5",
            ("c4", "Предложение пешки", "После 1...d5 сыграйте c2-c4.",
             "2.c4 атакует пешку d5 и предлагает гамбит."),
        ],
        variations=[
            {
                "id": "declined",
                "label": "2...e6 - отклонённый гамбит",
                "description": (
                    "Чёрные удерживают центр. Белые развивают коня и выводят слона, "
                    "постепенно усиливая давление."
                ),
                "line": [
                    "e6",
                    ("Nc3", "Развитие", "Чёрные укрепили центр. Выведите коня b1 на c3.",
                     "3.Nc3 развивает коня и поддерживает пешку c4."),
                    "Nf6",
                    ("Bg5", "Слон на g5", "Чёрные развили коня. Выведите слона c1 на g5.",
                     "4.Bg5 связывает коня f6 и усиливает давление на d5."),
                ],
            },
            {
                "id": "accepted",
                "label": "2...dxc4 - принятый гамбит",
                "description": (
                    "Чёрные забирают пешку. Белые возвращают её позже, получая "
                    "пространство и активных слонов."
                ),
                "line": [
                    "dxc4",
                    ("e3", "Подготовка возврата", "Чёрные взяли пешку. Сыграйте e2-e3.",
                     "3.e3 готовит возврат пешки ходом Bxc4."),
                    "b5",
                    ("a4", "Атака на пешку b5", "Чёрные защитили пешку ходом b5. Сыграйте a2-a4.",
                     "4.a4 подрывает пешку b5 и вскрывает позицию на ферзевом фланге."),
                ],
            },
        ],
    ),
    _lesson(
        slug="slav",
        title="Славянская защита",
        section="Закрытые дебюты",
        order=17,
        theory=(
            "Славянская защита начинается ходами 1.d4 d5 2.c4 c6. Чёрные защищают центр "
            "пешкой c6 и сохраняют возможность вывести слона c8 на f5. После 3.Nf3 Nf6 "
            "4.Nc3 игра расходится на главный вариант с 4...dxc4 и полу-славянский с "
            "4...e6."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "d5",
            ("c4", "Гамбит", "После 1...d5 сыграйте c2-c4.",
             "2.c4 атакует пешку d5."),
            "c6",
            ("Nf3", "Развитие", "Чёрные защитили центр ходом c6. Развивайте коня g1 на f3.",
             "3.Nf3 развивает коня и готовит Nc3."),
            "Nf6",
            ("Nc3", "Развитие", "Чёрные развили коня. Выведите коня b1 на c3.",
             "4.Nc3 поддерживает пешку c4 и готовит e3."),
        ],
        variations=[
            {
                "id": "main",
                "label": "4...dxc4 - главный вариант",
                "description": (
                    "Чёрные берут пешку и собираются удержать её. Белые играют a4, не "
                    "давая закрепить пешку b5, и готовят возврат материала слоном."
                ),
                "line": [
                    "dxc4",
                    ("a4", "Пешка a4", "Чёрные взяли пешку. Сыграйте a2-a4.",
                     "5.a4 не даёт чёрным закрепить пешку b5 и готовит возврат."),
                    "Bf5",
                    ("e3", "Возврат пешки", "Чёрные вывели слона на f5. Сыграйте e2-e3.",
                     "6.e3 готовит Bxc4 и открывает слону f1 дорогу."),
                ],
            },
            {
                "id": "semi-slav",
                "label": "4...e6 - полу-славянская",
                "description": (
                    "Чёрные строят прочный центр и готовят развитие слона. Белые "
                    "развивают слона на d3."
                ),
                "line": [
                    "e6",
                    ("e3", "Развитие слона", "Чёрные сыграли e6. Сыграйте e2-e3.",
                     "5.e3 открывает слону f1 дорогу и укрепляет центр."),
                    "Nbd7",
                    ("Bd3", "Слон на d3", "Чёрные развили коня. Выведите слона f1 на d3.",
                     "6.Bd3 нацеливается на королевский фланг и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="catalan",
        title="Каталонское начало",
        section="Закрытые дебюты",
        order=18,
        theory=(
            "Каталонское начало возникает после 1.d4 Nf6 2.c4 e6 3.g3 d5 4.Nf3. Белые "
            "выводят слона на длинную диагональ g2-a8 и давят на ферзевый фланг. После "
            "4...Be7 или 4...dxc4 игра идёт по разным стратегическим руслам."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр и готовит g3."),
            "e6",
            ("Nf3", "Развитие", "Чёрные сыграли e6. Развивайте коня g1 на f3.",
             "3.Nf3 развивает коня и готовит g3."),
            "d5",
            ("g3", "Фианкетто", "Чёрные заняли центр пешкой d5. Сыграйте g2-g3.",
             "4.g3 готовит фианкетто слона f1 на g2."),
        ],
        variations=[
            {
                "id": "closed",
                "label": "4...Be7 - закрытое каталонское",
                "description": (
                    "Чёрные спокойно развиваются. Белые заканчивают фианкетто и рокируют."
                ),
                "line": [
                    "Be7",
                    ("Bg2", "Слон на g2", "Чёрные развили слона. Поставьте слона f1 на g2.",
                     "5.Bg2 давит по длинной диагонали на ферзевый фланг чёрных."),
                    "O-O",
                    ("O-O", "Рокировка", "Чёрные рокировались. Рокируйтесь и вы.",
                     "6.O-O завершает развитие и готовит давление по линии d."),
                ],
            },
            {
                "id": "open",
                "label": "4...dxc4 - открытое каталонское",
                "description": (
                    "Чёрные забирают пешку и пытаются удержать её ходом b5. Белые "
                    "подрывают пешку b5 ходом a4 и возвращают материал."
                ),
                "line": [
                    "dxc4",
                    ("Bg2", "Слон на g2", "Чёрные взяли пешку. Поставьте слона f1 на g2.",
                     "5.Bg2 сохраняет давление и готовит возврат пешки."),
                    "b5",
                    ("a4", "Подрыв пешки b5", "Чёрные защитили пешку ходом b5. Подорвите её ходом a2-a4.",
                     "6.a4 бьёт по опоре пешки c4: после axb5 чёрным трудно удержать материал."),
                ],
            },
        ],
    ),
    _lesson(
        slug="london",
        title="Лондонская система",
        section="Закрытые дебюты",
        order=19,
        theory=(
            "Лондонская система начинается ходами 1.d4 d5 2.Bf4. Белые выводят слона "
            "до хода e3, чтобы он не оказался запертым. Затем они строят пешечный "
            "треугольник c3-e3, развивают коней и уводят слона на g3, где он не мешает "
            "своим фигурам."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "d5",
            ("Bf4", "Слон на f4", "Чёрные заняли центр пешкой d5. Выведите слона c1 на f4.",
             "2.Bf4 выводит слона до e3, чтобы он остался активным."),
            "Nf6",
            ("e3", "Пешечный треугольник", "Чёрные развили коня. Сыграйте e2-e3.",
             "3.e3 строит прочный центр и открывает слону f1 дорогу."),
            "e6",
            ("Nf3", "Развитие", "Чёрные сыграли e6. Развивайте коня g1 на f3.",
             "4.Nf3 развивает коня и защищает пешку d4."),
        ],
        variations=[
            {
                "id": "main",
                "label": "4...c5 - основная схема",
                "description": (
                    "Чёрные бьют по центру. Белые укрепляют d4, развивают коня b1 и "
                    "уводят слона на g3."
                ),
                "line": [
                    "c5",
                    ("c3", "Укрепление d4", "Чёрные атаковали центр ходом c5. Сыграйте c2-c3.",
                     "5.c3 защищает пешку d4 и готовит Nd2."),
                    "Nc6",
                    ("Nbd2", "Развитие коня", "Чёрные развили коня. Выведите коня b1 на d2.",
                     "6.Nbd2 поддерживает центр и готовит Ngf3."),
                    "Bd6",
                    ("Bg3", "Слон на g3", "Чёрные вывели слона на d6. Отступите слоном на g3.",
                     "7.Bg3 предлагает размен слонов: после Bxg3 hxg3 у белых откроется линия h."),
                ],
            },
            {
                "id": "b6",
                "label": "4...b6 - схема с b6",
                "description": (
                    "Чёрные готовят фианкетто. Белые развивают коня b1 и ставят слона на d3."
                ),
                "line": [
                    "b6",
                    ("Nbd2", "Развитие коня", "Чёрные готовят фианкетто. Выведите коня b1 на d2.",
                     "5.Nbd2 готовит Bd3 и держит центр."),
                    "Bb7",
                    ("Bd3", "Слон на d3", "Чёрные вывели слона на b7. Поставьте слона f1 на d3.",
                     "6.Bd3 нацеливается на королевский фланг и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="nimzo-indian",
        title="Защита Нимцовича",
        section="Закрытые дебюты",
        order=20,
        theory=(
            "Защита Нимцовича начинается ходами 1.d4 Nf6 2.c4 e6 3.Nc3 Bb4. Чёрные "
            "связывают коня и борются за центр фигурами. Белые играют e3 и Bd3, а "
            "чёрные выбирают между рокировкой (вариант Рубинштейна) и фианкетто "
            "с b6 (вариант Санкт-Петербурга)."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр."),
            "e6",
            ("Nc3", "Развитие", "Чёрные сыграли e6. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку d4."),
            "Bb4",
            ("e3", "Укрепление центра", "Чёрные связали коня слоном. Сыграйте e2-e3.",
             "4.e3 укрепляет центр и открывает слону f1 дорогу."),
        ],
        variations=[
            {
                "id": "rubinstein",
                "label": "4...O-O - вариант Рубинштейна",
                "description": (
                    "Чёрные рокируются и готовят d5. Белые развивают слона на d3 и "
                    "заканчивают развитие."
                ),
                "line": [
                    "O-O",
                    ("Bd3", "Слон на d3", "Чёрные рокировались. Выведите слона f1 на d3.",
                     "5.Bd3 нацеливается на королевский фланг и готовит рокировку."),
                    "d5",
                    ("Nf3", "Развитие", "Чёрные ударили по центру ходом d5. Развивайте коня g1 на f3.",
                     "6.Nf3 защищает пешку c4 и завершает развитие."),
                ],
            },
            {
                "id": "classical",
                "label": "4...b6 - вариант Санкт-Петербурга",
                "description": (
                    "Чёрные готовят фианкетто. Белые развивают слона и коня, сохраняя "
                    "гибкую позицию."
                ),
                "line": [
                    "b6",
                    ("Bd3", "Слон на d3", "Чёрные готовят фианкетто. Выведите слона f1 на d3.",
                     "5.Bd3 развивает слона на активную диагональ."),
                    "Bb7",
                    ("Nf3", "Развитие", "Чёрные вывели слона на b7. Развивайте коня g1 на f3.",
                     "6.Nf3 защищает пешку c4 и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="queens-indian",
        title="Новоиндийская защита",
        section="Закрытые дебюты",
        order=21,
        theory=(
            "Новоиндийская защита начинается ходами 1.d4 Nf6 2.c4 e6 3.Nf3 b6. Чёрные "
            "выводят слона на b7 и давят на центр с фланга. Белые строят фианкетто, а "
            "чёрные выбирают между спокойным Be7 и активным Ba6."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр."),
            "e6",
            ("Nf3", "Развитие", "Чёрные сыграли e6. Развивайте коня g1 на f3.",
             "3.Nf3 готовит фианкетто."),
            "b6",
            ("g3", "Фианкетто", "Чёрные готовят фианкетто. Сыграйте g2-g3.",
             "4.g3 готовит слона f1 на g2."),
        ],
        variations=[
            {
                "id": "main",
                "label": "4...Bb7 - классическая новоиндийская",
                "description": (
                    "Чёрные заканчивают фианкетто. Белые развивают слона и рокируют."
                ),
                "line": [
                    "Bb7",
                    ("Bg2", "Слон на g2", "Чёрные вывели слона на b7. Поставьте слона f1 на g2.",
                     "5.Bg2 давит по длинной диагонали и готовит рокировку."),
                    "Be7",
                    ("O-O", "Рокировка", "Чёрные развили слона. Рокируйтесь.",
                     "6.O-O завершает развитие короля."),
                ],
            },
            {
                "id": "petrosian",
                "label": "4...Ba6 - система Петросяна",
                "description": (
                    "Чёрные выводят слона на a6, чтобы атаковать пешку c4. Белые "
                    "защищают её ходом b3."
                ),
                "line": [
                    "Ba6",
                    ("b3", "Защита c4", "Чёрные напали слоном на c4. Сыграйте b2-b3.",
                     "5.b3 защищает пешку c4 и готовит фианкетто."),
                    "Bb7",
                    ("Bg2", "Слон на g2", "Чёрные отвели слона на b7. Поставьте слона f1 на g2.",
                     "6.Bg2 заканчивает фианкетто и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="kings-indian",
        title="Староиндийская защита",
        section="Закрытые дебюты",
        order=22,
        theory=(
            "Староиндийская защита начинается ходами 1.d4 Nf6 2.c4 g6 3.Nc3 Bg7 4.e4 d6. "
            "Чёрные отдают центр, чтобы потом атаковать его пешечными ударами e5 или c5. "
            "Белые выбирают между классической схемой с Nf3 и агрессивной с f3."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр."),
            "g6",
            ("Nc3", "Развитие", "Чёрные готовят фианкетто. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку d4."),
            "Bg7",
            ("e4", "Большой центр", "Чёрные вывели слона на g7. Займите центр ходом e2-e4.",
             "4.e4 строит мощный пешечный центр."),
            "d6",
            ("Nf3", "Развитие", "Чёрные сыграли d6. Развивайте коня g1 на f3.",
             "5.Nf3 защищает пешку e4 и готовит Be2."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "5...O-O - классическая схема",
                "description": (
                    "Чёрные рокируются и готовят e5. Белые развивают слона и рокируют."
                ),
                "line": [
                    "O-O",
                    ("Be2", "Слон на e2", "Чёрные рокировались. Выведите слона f1 на e2.",
                     "6.Be2 готовит рокировку и поддерживает пешку d4."),
                    "e5",
                    ("O-O", "Рокировка", "Чёрные ударили по центру ходом e5. Рокируйтесь.",
                     "7.O-O завершает развитие и вскрывает линию f для ладьи."),
                ],
            },
            {
                "id": "e5-system",
                "label": "5...e5 - система с e5",
                "description": (
                    "Чёрные сразу бьют по центру. Белые закрывают центр ходом d5 и "
                    "развивают слона."
                ),
                "line": [
                    "e5",
                    ("d5", "Закрытие центра", "Чёрные сыграли e5. Закройте центр ходом d4-d5.",
                     "6.d5 фиксирует центр и даёт белым пространство на ферзевом фланге."),
                    "Nbd7",
                    ("Be2", "Слон на e2", "Чёрные развили коня. Выведите слона f1 на e2.",
                     "7.Be2 готовит рокировку и поддерживает план c5."),
                ],
            },
        ],
    ),
    _lesson(
        slug="grunfeld",
        title="Защита Грюнфельда",
        section="Закрытые дебюты",
        order=23,
        theory=(
            "Защита Грюнфельда начинается ходами 1.d4 Nf6 2.c4 g6 3.Nc3 d5. Чёрные "
            "атакуют центр с фланга и позволяют белым построить большой пешечный центр, "
            "чтобы потом его подорвать. После размена на d5 игра идёт по разным схемам."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр."),
            "g6",
            ("Nc3", "Развитие", "Чёрные готовят фианкетто. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку d4."),
            "d5",
            ("cxd5", "Размен в центре", "Чёрные ударили по центру ходом d5. Возьмите пешку.",
             "4.cxd5 вскрывает центр и даёт белым пространство."),
            "Nxd5",
            ("e4", "Большой центр", "Чёрные взяли конём. Займите центр ходом e2-e4.",
             "5.e4 строит большой пешечный центр и выгоняет коня."),
            "Nxc3",
            ("bxc3", "Возврат пешки", "Чёрные взяли коня. Возьмите пешкой b2.",
             "6.bxc3 укрепляет центр и открывает ладье линию b."),
        ],
        variations=[
            {
                "id": "exchange",
                "label": "6...Bg7 - разменный вариант",
                "description": (
                    "Чёрные заканчивают фианкетто. Белые развивают слона на c4 и "
                    "заканчивают развитие."
                ),
                "line": [
                    "Bg7",
                    ("Bc4", "Слон на c4", "Чёрные вывели слона на g7. Поставьте слона f1 на c4.",
                     "7.Bc4 нацеливается на f7 и поддерживает центр."),
                    "c5",
                    ("Ne2", "Развитие коня", "Чёрные атаковали центр ходом c5. Выведите коня g1 на e2.",
                     "8.Ne2 защищает пешку d4 и готовит рокировку."),
                ],
            },
            {
                "id": "modern",
                "label": "6...c5 - современный вариант",
                "description": (
                    "Чёрные сразу бьют по центру. Белые развивают слона и коня, сохраняя "
                    "напряжение."
                ),
                "line": [
                    "c5",
                    ("Bc4", "Слон на c4", "Чёрные ударили по центру. Поставьте слона f1 на c4.",
                     "7.Bc4 развивает слона на активную диагональ."),
                    "Nc6",
                    ("Ne2", "Развитие коня", "Чёрные развили коня. Выведите коня g1 на e2.",
                     "8.Ne2 защищает пешку d4 и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="dutch",
        title="Голландская защита",
        section="Закрытые дебюты",
        order=24,
        theory=(
            "Голландская защита начинается ходами 1.d4 f5. Чёрные захватывают контроль "
            "над e4 и готовят атаку на королевском фланге. Белые могут строить "
            "классическую схему с g3 или каменную стену с d5."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "f5",
            ("c4", "Гамбит", "Чёрные сыграли f5. Сыграйте c2-c4.",
             "2.c4 занимает центр и готовит развитие."),
            "Nf6",
            ("Nc3", "Развитие", "Чёрные развили коня. Выведите коня b1 на c3.",
             "3.Nc3 защищает пешку e4 и развивает фигуру."),
            "e6",
            ("Nf3", "Развитие", "Чёрные сыграли e6. Развивайте коня g1 на f3.",
             "4.Nf3 готовит g3 и рокировку."),
        ],
        variations=[
            {
                "id": "classical",
                "label": "4...Be7 - классическая голландская",
                "description": (
                    "Чёрные спокойно развиваются. Белые строят фианкетто и рокируют."
                ),
                "line": [
                    "Be7",
                    ("g3", "Фианкетто", "Чёрные развили слона. Сыграйте g2-g3.",
                     "5.g3 готовит слона f1 на g2 и укрепляет королевский фланг."),
                    "O-O",
                    ("Bg2", "Слон на g2", "Чёрные рокировались. Поставьте слона f1 на g2.",
                     "6.Bg2 заканчивает фианкетто и готовит рокировку."),
                ],
            },
            {
                "id": "stonewall",
                "label": "4...d5 - каменная стена",
                "description": (
                    "Чёрные строят пешечную стену d5-e6-f5. Белые развивают слона на d3 "
                    "и готовятся к борьбе за e4."
                ),
                "line": [
                    "d5",
                    ("e3", "Укрепление центра", "Чёрные построили каменную стену. Сыграйте e2-e3.",
                     "5.e3 укрепляет центр и открывает слону f1 дорогу."),
                    "c6",
                    ("Bd3", "Слон на d3", "Чёрные сыграли c6. Выведите слона f1 на d3.",
                     "6.Bd3 давит на пешку f5 и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="benoni",
        title="Защита Бенони",
        section="Закрытые дебюты",
        order=25,
        theory=(
            "Современная защита Бенони начинается ходами 1.d4 Nf6 2.c4 c5 3.d5 e6. "
            "Чёрные получают игру на ферзевом фланге, а белые - большой центр. После "
            "4.Nc3 exd5 5.cxd5 d6 игра расходится на схемы с g6 и Be7."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр."),
            "c5",
            ("d5", "Закрытие центра", "Чёрные сыграли c5. Закройте центр ходом d4-d5.",
             "3.d5 фиксирует центр и даёт белым пространство."),
            "e6",
            ("Nc3", "Развитие", "Чёрные подрывают центр. Выведите коня b1 на c3.",
             "4.Nc3 защищает пешку d5."),
            "exd5",
            ("cxd5", "Возврат пешки", "Чёрные взяли на d5. Возьмите пешкой c4.",
             "5.cxd5 восстанавливает пешечную цепь и открывает линию c."),
            "d6",
            ("e4", "Большой центр", "Чёрные сыграли d6. Закрепите центр ходом e2-e4.",
             "6.e4 строит мощный центр и готовит развитие."),
        ],
        variations=[
            {
                "id": "modern",
                "label": "6...g6 - современная схема",
                "description": (
                    "Чёрные развивают слона на g7. Белые играют Nf3 и Be2, завершая "
                    "развитие."
                ),
                "line": [
                    "g6",
                    ("Nf3", "Развитие", "Чёрные готовят фианкетто. Развивайте коня g1 на f3.",
                     "7.Nf3 развивает коня и защищает пешку e4."),
                    "Bg7",
                    ("Be2", "Слон на e2", "Чёрные вывели слона на g7. Поставьте слона f1 на e2.",
                     "8.Be2 готовит рокировку и укрепляет королевский фланг."),
                ],
            },
            {
                "id": "classical",
                "label": "6...Be7 - классическая схема",
                "description": (
                    "Чёрные развивают слона на e7 и готовят рокировку. Белые спокойно "
                    "заканчивают развитие."
                ),
                "line": [
                    "Be7",
                    ("Nf3", "Развитие", "Чёрные развили слона. Развивайте коня g1 на f3.",
                     "7.Nf3 развивает коня и готовит рокировку."),
                    "O-O",
                    ("Be2", "Слон на e2", "Чёрные рокировались. Поставьте слона f1 на e2.",
                     "8.Be2 завершает развитие и готовит рокировку."),
                ],
            },
        ],
    ),
    _lesson(
        slug="budapest",
        title="Будапештский гамбит",
        section="Закрытые дебюты",
        order=26,
        theory=(
            "Будапештский гамбит начинается ходами 1.d4 Nf6 2.c4 e5. Чёрные отдают "
            "пешку ради активной игры конём g4. После 3.dxe5 Ng4 4.Bf4 игра расходится "
            "на главный вариант с 4...Nc6 и вариант Фаяровича с 4...Bb4+."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("c4", "Гамбит", "Чёрные развили коня. Сыграйте c2-c4.",
             "2.c4 занимает центр."),
            "e5",
            ("dxe5", "Взятие пешки", "Чёрные предложили пешку. Возьмите её на e5.",
             "3.dxe5 выигрывает пешку, но чёрные получают активность конём."),
            "Ng4",
            ("Bf4", "Слон на f4", "Чёрные напали конём на пешку e5. Защитите её слоном.",
             "4.Bf4 защищает пешку e5 и развивает слона."),
        ],
        variations=[
            {
                "id": "main",
                "label": "4...Nc6 - главный вариант",
                "description": (
                    "Чёрные развивают коня и давят на e5. Белые играют Nf3 и развивают "
                    "коня b1."
                ),
                "line": [
                    "Nc6",
                    ("Nf3", "Развитие", "Чёрные развили коня. Выведите коня g1 на f3.",
                     "5.Nf3 защищает пешку e5 и развивает фигуру."),
                    "Bb4+",
                    ("Nbd2", "Блокировка шаха", "Чёрные дали шах слоном. Закройте его конём b1-d2.",
                     "6.Nbd2 блокирует шах и развивает коня."),
                ],
            },
            {
                "id": "fajarowicz",
                "label": "4...Bb4+ - вариант Фаяровича",
                "description": (
                    "Чёрные сразу дают шах, чтобы быстрее развиться. Белые закрываются "
                    "конём и продолжают развитие."
                ),
                "line": [
                    "Bb4+",
                    ("Nd2", "Блокировка шаха", "Чёрные дали шах слоном. Закройте его конём b1-d2.",
                     "5.Nd2 блокирует шах и развивает коня."),
                    "Nc6",
                    ("Nf3", "Развитие", "Чёрные развили коня. Выведите коня g1 на f3.",
                     "6.Nf3 защищает пешку e5 и завершает развитие."),
                ],
            },
        ],
    ),
    #
    # ФЛАНГОВЫЕ НАЧАЛА
    #
    _lesson(
        slug="english",
        title="Английское начало",
        section="Фланговые начала",
        order=27,
        theory=(
            "Английское начало открывается ходом 1.c4. Белые контролируют поле d5 и "
            "готовятся к игре на ферзевом фланге. После 1...e5 2.Nc3 Nf6 3.Nf3 Nc6 "
            "игра расходится на вариант с d5 и симметричную схему с Bb4."
        ),
        line=[
            ("c4", "Первый ход", "Сделайте первый ход белыми - c2-c4.",
             "1.c4 контролирует поле d5 и занимает ферзевый фланг."),
            "e5",
            ("Nc3", "Развитие", "Чёрные ответили 1...e5. Выведите коня b1 на c3.",
             "2.Nc3 развивает коня и давит на пешку e5."),
            "Nf6",
            ("Nf3", "Развитие", "Чёрные развили коня. Развивайте коня g1 на f3.",
             "3.Nf3 развивает коня и готовит g3."),
            "Nc6",
            ("g3", "Фианкетто", "Чёрные развили коня. Сыграйте g2-g3.",
             "4.g3 готовит слона f1 на g2."),
        ],
        variations=[
            {
                "id": "d5",
                "label": "4...d5 - вариант с d5",
                "description": (
                    "Чёрные занимают центр. Белые меняются на d5 и развивают слона."
                ),
                "line": [
                    "d5",
                    ("cxd5", "Размен", "Чёрные сыграли d5. Возьмите пешку на d5.",
                     "5.cxd5 вскрывает центр и даёт белым удобную игру."),
                    "Nxd5",
                    ("Bg2", "Слон на g2", "Чёрные взяли конём. Поставьте слона f1 на g2.",
                     "6.Bg2 заканчивает фианкетто и готовит рокировку."),
                ],
            },
            {
                "id": "symmetrical",
                "label": "4...Bb4 - симметричная схема",
                "description": (
                    "Чёрные связывают коня и готовят рокировку. Белые спокойно "
                    "развиваются."
                ),
                "line": [
                    "Bb4",
                    ("Bg2", "Слон на g2", "Чёрные связали коня. Поставьте слона f1 на g2.",
                     "5.Bg2 заканчивает фианкетто и готовит рокировку."),
                    "O-O",
                    ("O-O", "Рокировка", "Чёрные рокировались. Рокируйтесь.",
                     "6.O-O уводит короля и завершает развитие."),
                ],
            },
        ],
    ),
    _lesson(
        slug="reti",
        title="Дебют Рети",
        section="Фланговые начала",
        order=28,
        theory=(
            "Дебют Рети начинается ходом 1.Nf3. Белые развивают коня и готовят "
            "фианкетто, борясь за центр с фланга. После 1...d5 2.c4 e6 3.g3 Nf6 4.Bg2 "
            "игра может перейти в каталонскую или в спокойную схему с b3."
        ),
        line=[
            ("Nf3", "Первый ход", "Сделайте первый ход белыми - g1-f3.",
             "1.Nf3 развивает коня и держит под контролем центр."),
            "d5",
            ("c4", "Гамбит", "Чёрные заняли центр. Сыграйте c2-c4.",
             "2.c4 атакует пешку d5 и готовит фианкетто."),
            "e6",
            ("g3", "Фианкетто", "Чёрные сыграли e6. Сыграйте g2-g3.",
             "3.g3 готовит слона f1 на g2."),
            "Nf6",
            ("Bg2", "Слон на g2", "Чёрные развили коня. Поставьте слона f1 на g2.",
             "4.Bg2 давит по длинной диагонали."),
            "Be7",
            ("O-O", "Рокировка", "Чёрные развили слона. Рокируйтесь.",
             "5.O-O уводит короля и готовит игру в центре."),
        ],
        variations=[
            {
                "id": "main",
                "label": "5...O-O - основная схема",
                "description": (
                    "Чёрные рокируются. Белые играют b3 и Bb2, строя давление на "
                    "ферзевом фланге."
                ),
                "line": [
                    "O-O",
                    ("b3", "Фианкетто ферзевого фланга", "Чёрные рокировались. Сыграйте b2-b3.",
                     "6.b3 готовит слона c1 на b2 и укрепляет c4."),
                    "c5",
                    ("Bb2", "Слон на b2", "Чёрные атаковали центр. Поставьте слона c1 на b2.",
                     "7.Bb2 давит по длинной диагонали и поддерживает d4."),
                ],
            },
            {
                "id": "dxc4",
                "label": "5...dxc4 - взятие пешки",
                "description": (
                    "Чёрные забирают пешку. Белые возвращают её ферзём и сохраняют "
                    "инициативу."
                ),
                "line": [
                    "dxc4",
                    ("Qc2", "Ферзь на c2", "Чёрные взяли пешку. Поставьте ферзя на c2.",
                     "6.Qc2 готовит возврат пешки и давит на c4."),
                    "a6",
                    ("Qxc4", "Возврат пешки", "Чёрные сыграли a6. Заберите пешку ферзём.",
                     "7.Qxc4 возвращает материал и оставляет белым активного ферзя."),
                ],
            },
        ],
    ),
    _lesson(
        slug="bird",
        title="Дебют Берда",
        section="Фланговые начала",
        order=29,
        theory=(
            "Дебют Берда начинается ходом 1.f4. Белые контролируют e5 и готовят атаку "
            "на королевском фланге. После 1...d5 2.Nf3 g6 3.e3 Bg7 4.Be2 Nf6 белые "
            "рокируются и выбирают план с d3 или с давлением по линии f."
        ),
        line=[
            ("f4", "Первый ход", "Сделайте первый ход белыми - f2-f4.",
             "1.f4 контролирует e5 и готовит атаку на королевском фланге."),
            "d5",
            ("Nf3", "Развитие", "Чёрные заняли центр. Развивайте коня g1 на f3.",
             "2.Nf3 развивает коня и защищает пешку f4."),
            "g6",
            ("e3", "Центр", "Чёрные готовят фианкетто. Сыграйте e2-e3.",
             "3.e3 открывает слону f1 дорогу и укрепляет центр."),
            "Bg7",
            ("Be2", "Слон на e2", "Чёрные вывели слона на g7. Поставьте слона f1 на e2.",
             "4.Be2 готовит рокировку."),
            "Nf6",
            ("O-O", "Рокировка", "Чёрные развили коня. Рокируйтесь.",
             "5.O-O уводит короля и завершает развитие."),
        ],
        variations=[
            {
                "id": "main",
                "label": "5...O-O - основная схема",
                "description": (
                    "Чёрные рокируются. Белые играют d3 и развивают слона, готовя "
                    "борьбу за e4."
                ),
                "line": [
                    "O-O",
                    ("d3", "Пешка на d3", "Чёрные рокировались. Сыграйте d2-d3.",
                     "6.d3 укрепляет e4 и открывает слону c1 дорогу."),
                    "Nc6",
                    ("Qe1", "Ферзь на e1", "Чёрные развили коня. Поставьте ферзя на e1.",
                     "7.Qe1 готовит перевод ферзя на h4 для атаки."),
                ],
            },
            {
                "id": "c5",
                "label": "5...c5 - удар по центру",
                "description": (
                    "Чёрные сразу атакуют центр. Белые играют d3 и развивают ферзя."
                ),
                "line": [
                    "c5",
                    ("d3", "Пешка на d3", "Чёрные ударили по центру. Сыграйте d2-d3.",
                     "6.d3 поддерживает пешку e4 и открывает слона c1."),
                    "Nc6",
                    ("Qe1", "Ферзь на e1", "Чёрные развили коня. Поставьте ферзя на e1.",
                     "7.Qe1 готовит атаку на королевском фланге."),
                ],
            },
        ],
    ),
    _lesson(
        slug="trompowsky",
        title="Атака Тромповского",
        section="Фланговые начала",
        order=30,
        theory=(
            "Атака Тромповского начинается ходами 1.d4 Nf6 2.Bg5. Белые сразу меняют "
            "коня f6, чтобы испортить чёрным пешки и получить удобную игру без "
            "большой теории. После 2...e6 3.e4 h6 4.Bxf6 Qxf6 игра расходится на "
            "схемы с d6 и с b6."
        ),
        line=[
            ("d4", "Первый ход", "Сделайте первый ход белыми - d2-d4.",
             "1.d4 занимает центр."),
            "Nf6",
            ("Bg5", "Слон на g5", "Чёрные развили коня. Выведите слона c1 на g5.",
             "2.Bg5 связывает коня f6 и готовит его размен."),
            "e6",
            ("e4", "Центр", "Чёрные сыграли e6. Займите центр ходом e2-e4.",
             "3.e4 строит центр и готовит размен на f6."),
            "h6",
            ("Bxf6", "Размен", "Чёрные прогнали слона. Разменяйте коня на f6.",
             "4.Bxf6 портит чёрным пешки и лишает их защиты короля."),
            "Qxf6",
            ("Nc3", "Развитие", "Чёрные взяли ферзём. Выведите коня b1 на c3.",
             "5.Nc3 развивает коня и защищает пешку e4."),
        ],
        variations=[
            {
                "id": "main",
                "label": "5...d6 - основная схема",
                "description": (
                    "Чёрные строят центр. Белые развивают коня и ферзя, готовя длинную "
                    "рокировку."
                ),
                "line": [
                    "d6",
                    ("Nf3", "Развитие", "Чёрные сыграли d6. Развивайте коня g1 на f3.",
                     "6.Nf3 развивает коня и готовит Qd2."),
                    "g6",
                    ("Qd2", "Ферзь на d2", "Чёрные готовят фианкетто. Поставьте ферзя на d2.",
                     "7.Qd2 готовит длинную рокировку."),
                ],
            },
            {
                "id": "b6",
                "label": "5...b6 - схема с b6",
                "description": (
                    "Чёрные готовят фианкетто. Белые развивают коня и ферзя, занимая "
                    "удобную позицию."
                ),
                "line": [
                    "b6",
                    ("Nf3", "Развитие", "Чёрные готовят фианкетто. Развивайте коня g1 на f3.",
                     "6.Nf3 развивает коня и готовит Qd2."),
                    "Bb7",
                    ("Qd2", "Ферзь на d2", "Чёрные вывели слона на b7. Поставьте ферзя на d2.",
                     "7.Qd2 готовит длинную рокировку и связывает план."),
                ],
            },
        ],
    ),
]


def build_openings_lessons() -> list[dict]:
    """Возвращает уроки модуля «Дебюты» с уже вычисленными заданиями."""
    return LESSONS
