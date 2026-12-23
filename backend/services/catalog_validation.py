"""Валидация JSON-справочников паззлов и дебютов для загрузки через админку.

Модуль не зависит от FastAPI: чистые функции разбора и проверки. Справочники
читаются сервером целиком при старте (`state.load_puzzles` / `state.load_knowledge`)
и должны сохранять прежний формат:

- паззлы: ``{"source": "...", "puzzles": [{"id", "fen", "moves", ...}, ...]}``;
- дебюты: ``{"source": "...", "openings": [{"eco", "name", "pgn", "moves",
  "fens", "fen"}, ...]}``.

Возвращаем отчёт с ограниченным списком ошибок (первые 50) и статистикой
для предпросмотра перед применением.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import chess

from backend.services.puzzle_validation import validate_puzzle

CATALOG_KINDS = ("puzzles", "openings")
MAX_REPORTED_ERRORS = 50
MAX_EXAMPLES = 5

_ECO_RE = re.compile(r"^[A-E]\d{2}$")


def _report(
    kind: str,
    *,
    errors: list[str],
    error_count: int,
    stats: dict[str, Any],
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "valid": error_count == 0 and not errors,
        "error_count": error_count,
        "errors": errors[:MAX_REPORTED_ERRORS],
        "stats": stats,
        "examples": examples,
    }


def _invalid(kind: str, message: str, stats: dict[str, Any] | None = None) -> dict[str, Any]:
    return _report(
        kind,
        errors=[message],
        error_count=1,
        stats=stats or {},
        examples=[],
    )


def _validate_puzzles(data: dict[str, Any]) -> dict[str, Any]:
    puzzles = data.get("puzzles")
    if not isinstance(puzzles, list) or not puzzles:
        return _invalid("puzzles", "В файле нет непустого массива «puzzles»")

    error_count = 0
    errors: list[str] = []

    def add_error(message: str) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < MAX_REPORTED_ERRORS:
            errors.append(message)

    seen_ids: set[str] = set()
    ratings: list[int] = []
    themes: set[str] = set()
    examples: list[dict[str, Any]] = []

    for index, puzzle in enumerate(puzzles):
        label = f"#{index + 1}"
        if not isinstance(puzzle, dict):
            add_error(f"{label}: элемент должен быть JSON-объектом")
            continue

        puzzle_id = puzzle.get("id")
        if isinstance(puzzle_id, str) and puzzle_id.strip():
            label = f"#{index + 1} ({puzzle_id})"
            if puzzle_id in seen_ids:
                add_error(f"{label}: повторяющийся id")
            seen_ids.add(puzzle_id)

        for problem in validate_puzzle(puzzle, check_piece=False):
            add_error(f"{label}: {problem}")

        rating = puzzle.get("rating")
        if isinstance(rating, (int, float)) and not isinstance(rating, bool):
            ratings.append(int(rating))
        elif rating is not None:
            add_error(f"{label}: рейтинг должен быть числом")

        raw_themes = puzzle.get("themes")
        if isinstance(raw_themes, list):
            themes.update(item for item in raw_themes if isinstance(item, str))
        elif raw_themes is not None:
            add_error(f"{label}: themes должен быть массивом")

        if len(examples) < MAX_EXAMPLES:
            examples.append(
                {
                    "id": puzzle_id if isinstance(puzzle_id, str) else None,
                    "rating": int(rating)
                    if isinstance(rating, (int, float)) and not isinstance(rating, bool)
                    else None,
                    "themes": [
                        item for item in (raw_themes or [])[:4] if isinstance(item, str)
                    ]
                    if isinstance(raw_themes, list)
                    else [],
                }
            )

    stats = {
        "count": len(puzzles),
        "min_rating": min(ratings) if ratings else None,
        "max_rating": max(ratings) if ratings else None,
        "themes": len(themes),
    }
    return _report(
        "puzzles",
        errors=errors,
        error_count=error_count,
        stats=stats,
        examples=examples,
    )


def _opening_problems(entry: dict[str, Any]) -> list[str]:
    """Проверяет одну запись линии дебюта; возвращает список проблем."""
    problems: list[str] = []

    eco = entry.get("eco")
    if not isinstance(eco, str) or not _ECO_RE.match(eco):
        problems.append("некорректный код ECO (ожидается A00-E99)")

    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        problems.append("не заполнено название")

    pgn = entry.get("pgn")
    if not isinstance(pgn, str) or not pgn.strip():
        problems.append("не заполнено поле pgn")

    moves = entry.get("moves")
    if not isinstance(moves, list) or not moves:
        problems.append("пустой список ходов moves")
        return problems

    board = chess.Board()
    expected_fens: list[str] = [board.board_fen()]
    for ply, token in enumerate(moves, start=1):
        if not isinstance(token, str) or len(token) not in (4, 5):
            problems.append(f"ход {ply}: некорректная запись хода {token!r}")
            return problems
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            problems.append(f"ход {ply}: некорректная запись хода {token!r}")
            return problems
        if move not in board.legal_moves:
            problems.append(f"ход {ply} ({token}) нелегален из текущей позиции")
            return problems
        board.push(move)
        expected_fens.append(board.board_fen())

    fens = entry.get("fens")
    if not isinstance(fens, list):
        problems.append("нет массива fens")
    elif len(fens) != len(expected_fens):
        problems.append(
            f"fens содержит {len(fens)} позиций, а по ходам ожидается {len(expected_fens)}"
        )
    else:
        for position, (given, expected) in enumerate(zip(fens, expected_fens), start=1):
            placement = given.strip().split()[0] if isinstance(given, str) and given.strip() else ""
            if placement != expected:
                problems.append(
                    f"fens[{position - 1}] не совпадает с позицией после "
                    f"{position - 1} полухода(ов)"
                )
                break

    final_fen = entry.get("fen")
    if final_fen is not None:
        placement = (
            final_fen.strip().split()[0]
            if isinstance(final_fen, str) and final_fen.strip()
            else ""
        )
        if placement != expected_fens[-1]:
            problems.append("поле fen не совпадает с конечной позицией линии")

    return problems


def _validate_openings(data: dict[str, Any]) -> dict[str, Any]:
    openings = data.get("openings")
    if not isinstance(openings, list) or not openings:
        return _invalid("openings", "В файле нет непустого массива «openings»")

    error_count = 0
    errors: list[str] = []

    def add_error(message: str) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < MAX_REPORTED_ERRORS:
            errors.append(message)

    seen_lines: set[tuple[str, str]] = set()
    ecos: set[str] = set()
    longest_line = 0
    examples: list[dict[str, Any]] = []

    for index, opening in enumerate(openings):
        label = f"#{index + 1}"
        if not isinstance(opening, dict):
            add_error(f"{label}: элемент должен быть JSON-объектом")
            continue

        eco = opening.get("eco") if isinstance(opening.get("eco"), str) else ""
        name = opening.get("name") if isinstance(opening.get("name"), str) else ""
        if eco or name:
            label = f"#{index + 1} ({eco} · {name})".replace("( · ", "(").replace(" · )", ")")

        if eco:
            ecos.add(eco)
        moves = opening.get("moves")
        if isinstance(moves, list):
            longest_line = max(longest_line, len(moves))

        pgn = opening.get("pgn") if isinstance(opening.get("pgn"), str) else ""
        if eco and pgn:
            line_key = (eco, pgn)
            if line_key in seen_lines:
                add_error(f"{label}: повторяющаяся линия eco+pgn")
            seen_lines.add(line_key)

        for problem in _opening_problems(opening):
            add_error(f"{label}: {problem}")

        if len(examples) < MAX_EXAMPLES:
            examples.append(
                {
                    "eco": eco or None,
                    "name": name or None,
                    "pgn": pgn or None,
                }
            )

    stats = {
        "count": len(openings),
        "eco_codes": len(ecos),
        "longest_line": longest_line,
    }
    return _report(
        "openings",
        errors=errors,
        error_count=error_count,
        stats=stats,
        examples=examples,
    )


def validate_catalog_payload(kind: str, raw: str) -> dict[str, Any]:
    """Разбирает JSON-текст справочника и возвращает отчёт валидации."""
    if kind not in CATALOG_KINDS:
        raise ValueError(f"Неизвестный справочник: {kind}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return _invalid(
            kind,
            f"Некорректный JSON: {exc.msg} (строка {exc.lineno}, колонка {exc.colno})",
        )
    if not isinstance(data, dict):
        return _invalid(kind, "Корень файла должен быть JSON-объектом")
    return _validate_puzzles(data) if kind == "puzzles" else _validate_openings(data)


def validate_catalog_file(kind: str, path: Path) -> dict[str, Any]:
    """Читает файл справочника с диска и валидирует его содержимое."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return _invalid(kind, "Файл не является текстом UTF-8")
    return validate_catalog_payload(kind, raw)
