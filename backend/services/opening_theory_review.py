"""Дебютный слой «Разбора партии»: теория, отклонения, статистика.

По истории ходов партии (UCI) слой отвечает на три вопроса:

1. Шла ли партия по теории и до какого полухода.
2. Где первое отклонение и какой ход предлагала теория («ожидался ход»).
3. Какие продолжения позиции популярны у мастеров (Lichess) или в книге.

Это чистая логика без движка: Stockfish для дебютного слоя не нужен,
оценки позиций уже считает основной разбор. Источники — локальная книга
``openings.json`` и (по желанию) Opening Explorer Lichess; если сети нет,
слой работает по одной книге.

Механика намеренно «мягкая», как у тренажёра: неверный/некнижный ход не
проваливает разбор, а только помечается как отклонение с подсказкой.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import chess

from backend.services.opening_explorer import (
    book_moves,
    explore,
    resolve_opening,
)

# Сколько первых полуходов партии проверяем по книге. Самая длинная линия
# в openings.json - 36 полуходов, поэтому 40 закрывает книгу целиком и не
# обрывает проверку до её конца.
MAX_BOOK_PLIES = 40
# Сколько продолжений показывать в таблице позиции отклонения.
CONTINUATIONS_LIMIT = 6
# Сколько продолжений запрашивать у Lichess, чтобы доли считались по
# всем популярным ответам, а не только по показанной шестёрке.
LOOKUP_LIMIT = 12

SIDE_LABELS = {True: "w", False: "b"}
OPENING_LINES_PATH = Path(__file__).resolve().parents[1] / "knowledge" / "opening_lines.json"


@lru_cache(maxsize=1)
def _curated_lines() -> tuple[dict[str, Any], ...]:
    """Теоретические линии из собранной базы (``opening_lines.json``).

    Файл необязательный: если его нет или он битый, дебютный слой просто
    не показывает основную линию, а разбор по-прежнему работает.
    """
    try:
        payload = json.loads(OPENING_LINES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    lines = payload.get("lines") if isinstance(payload, dict) else None
    return tuple(line for line in (lines or []) if isinstance(line, dict))


def _family_name(name: str) -> str:
    """Семейство дебюта: часть названия до уточнения через двоеточие."""
    return (name or "").split(":", 1)[0].strip().lower()


def _curated_main_line(opening: dict[str, Any] | None, played: list[str]) -> dict[str, Any] | None:
    """Основная линия дебюта из базы линий: PGN, популярность, оценка.

    Подходит линия того же семейства или с тем же названием, которая
    совпала с партией хотя бы на один полуход. Одного ECO мало: код A00
    объединяет десятки разных дебютов.
    """
    if not opening:
        return None
    name = opening.get("name") or ""
    family = _family_name(name)
    if not family:
        return None

    def common_prefix(line: dict[str, Any]) -> int:
        moves = line.get("moves") or []
        count = 0
        for line_move, game_move in zip(moves, played):
            if line_move != game_move:
                break
            count += 1
        return count

    candidates: list[tuple[int, dict[str, Any]]] = []
    for line in _curated_lines():
        line_name = line.get("name") or ""
        same_name = bool(name) and line_name == name
        same_family = bool(family) and _family_name(line_name) == family
        if not (same_name or same_family):
            continue
        matched = common_prefix(line)
        if matched <= 0:
            continue
        candidates.append((matched, line))
    if not candidates:
        return None

    matched, best = max(
        candidates,
        key=lambda item: (
            item[0],
            int(item[1].get("masters_games") or 0),
            len(item[1].get("moves") or []),
        ),
    )
    result: dict[str, Any] = {
        "id": best.get("id") or "",
        "eco": best.get("eco") or "",
        "name": best.get("name") or "",
        "name_ru": best.get("name_ru") or "",
        "pgn": best.get("pgn") or "",
        "plies": int(best.get("plies") or len(best.get("moves") or [])),
        "matched_plies": matched,
    }
    if best.get("masters_games") is not None:
        result["masters_games"] = int(best["masters_games"])
    if best.get("eval_cp") is not None:
        result["eval_cp"] = best["eval_cp"]
    if best.get("mate") is not None:
        result["mate"] = best["mate"]
    return result


def _half_moves_word(count: int) -> str:
    """Русская форма слова «полуход» для числа."""
    tail = abs(int(count)) % 100
    if 11 <= tail <= 14:
        return "полуходов"
    tail %= 10
    if tail == 1:
        return "полуход"
    if 2 <= tail <= 4:
        return "полухода"
    return "полуходов"


def _knowledge_ready() -> bool:
    """Загружена ли книга дебютов (иначе слой недоступен, а не «вне книги»)."""
    try:
        from backend.api_gateway import state

        return bool((state.knowledge_base or {}).get("openings"))
    except Exception:
        return False


def _soft_error(message: str) -> dict[str, Any]:
    return {
        "available": False,
        "opening": None,
        "theory_plies": 0,
        "in_book": False,
        "deviation": None,
        "plies": [],
        "summary": "",
        "source": None,
        "error": message,
        "notice": None,
    }


def _parse_start_board(start_fen: str | None) -> chess.Board:
    if not start_fen:
        return chess.Board()
    try:
        return chess.Board(start_fen)
    except ValueError as exc:
        raise ValueError(f"Некорректный начальный FEN: {exc}") from exc


def _is_standard_start(board: chess.Board) -> bool:
    """Стандартная расстановка с обычными правами рокировки и без en passant.

    Номер хода и счётчик полуходов не сравниваем: на дебют они не влияют,
    а загруженный FEN может начинать нумерацию с другого числа.
    """
    standard = chess.Board()
    return (
        board.board_fen() == standard.board_fen()
        and board.turn == chess.WHITE
        and board.castling_rights == standard.castling_rights
        and board.ep_square is None
    )


def _move_token(board: chess.Board, token: str, index: int) -> chess.Move:
    """UCI-ход из запроса; понятная ошибка вместо тихого пропуска."""
    try:
        move = chess.Move.from_uci(str(token))
    except ValueError as exc:
        raise ValueError(f"Недопустимый ход на позиции {index}: {token}") from exc
    if move not in board.legal_moves:
        raise ValueError(f"Недопустимый ход на позиции {index}: {token}")
    return move


def _validate_history(board: chess.Board, moves: list[str] | tuple[str, ...]) -> list[str]:
    """Проверяет всю историю ходов и возвращает нормализованные UCI-строки."""
    replay = board.copy()
    normalized: list[str] = []
    for index, token in enumerate(moves, start=1):
        move = _move_token(replay, token, index)
        normalized.append(move.uci())
        replay.push(move)
    return normalized


def _move_prefix(move_no: int, side: str) -> str:
    return f"{move_no}.{'' if side == 'w' else '..'}"


def _percent(part: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(part * 100.0 / total, 1)


def _continuations(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Нормализует продолжения позиции для фронтенда и комментария."""
    moves = payload.get("moves") or []
    total = sum(int(item.get("games") or 0) for item in moves if isinstance(item, dict))
    result: list[dict[str, Any]] = []
    for item in moves[:CONTINUATIONS_LIMIT]:
        if not isinstance(item, dict) or not item.get("uci"):
            continue
        games = int(item.get("games") or 0)
        result.append(
            {
                "uci": item.get("uci"),
                "san": item.get("san") or "",
                "games": games,
                "share": _percent(games, total),
                "white_percent": _percent(int(item.get("white") or 0), games),
                "draw_percent": _percent(int(item.get("draws") or 0), games),
                "black_percent": _percent(int(item.get("black") or 0), games),
                "eco": item.get("eco") or "",
                "name_ru": item.get("name_ru") or "",
            }
        )
    if total > 0:
        result.sort(key=lambda row: -row["games"])
    return result


def _deviation_payload(
    entry: dict[str, Any],
    continuations: list[dict[str, Any]],
    stats_source: str | None,
) -> dict[str, Any]:
    top = continuations[0] if continuations else None
    payload: dict[str, Any] = {
        "ply": entry["ply"],
        "move_no": entry["move_no"],
        "side": entry["side"],
        "san": entry["san"],
        "uci": entry["uci"],
        "fen_before": entry["fen_before"],
        "expected_san": entry.get("expected_san") or "",
        "expected_uci": entry.get("expected_uci") or "",
        "alternatives": continuations,
        "stats_source": stats_source,
    }
    if top is not None:
        payload["expected_share"] = top.get("share")
        payload["expected_games"] = top.get("games")
    return payload


def _summary(
    opening: dict[str, Any] | None,
    theory_plies: int,
    deviation: dict[str, Any] | None,
    *,
    left_book: bool = False,
) -> str:
    name = ""
    if opening:
        name = opening.get("name_ru") or opening.get("name") or ""
        if opening.get("eco"):
            name = f"{name} ({opening['eco']})" if name else str(opening["eco"])

    if deviation:
        prefix = f"{deviation['move_no']}{'.' if deviation['side'] == 'w' else '...'}"
        played = f"{prefix} {deviation['san']}"
        expected = deviation.get("expected_san")
        text = (
            f"Отклонение от теории на {deviation['move_no']}-м ходу: "
            f"сыграно {played}, теория предлагает {expected}."
            if expected
            else f"Отклонение от теории на {deviation['move_no']}-м ходу: сыграно {played}."
        )
        if theory_plies:
            word = _half_moves_word(theory_plies)
            return (
                f"{name}. Партия шла по теории {theory_plies} {word}. {text}"
                if name
                else text
            )
        return f"{name}. {text}" if name else text

    if not theory_plies:
        return "Партия не попала в книгу дебютов с первого хода."

    word = _half_moves_word(theory_plies)
    if left_book:
        core = (
            f"Партия прошла по теории {theory_plies} {word}, "
            "затем вышла за пределы книги дебютов."
        )
    else:
        core = f"Партия прошла по теории: {theory_plies} {word}."
    return f"{name}. {core}" if name else core


def analyze_opening(
    moves: list[str] | tuple[str, ...],
    start_fen: str | None = None,
    *,
    online: bool = True,
    max_plies: int = MAX_BOOK_PLIES,
    limit: int = CONTINUATIONS_LIMIT,
) -> dict[str, Any]:
    """Разбирает дебютную фазу партии по книге и статистике мастеров.

    Args:
        moves: История партии в UCI от начальной позиции.
        start_fen: Начальная позиция, если партия шла не со стандартной.
        online: Спрашивать ли Lichess за статистикой продолжений. При
            ``False`` (офлайн, тесты) работает только локальная книга.
        max_plies: Сколько первых полуходов проверять по книге.
        limit: Сколько продолжений показывать в альтернативах.

    Returns:
        Словарь с полями ``available``, ``opening``, ``theory_plies``,
        ``in_book``, ``deviation``, ``plies``, ``summary``, ``source``,
        ``error``, ``notice``.

    Raises:
        ValueError: Некорректный FEN или недопустимый ход в истории.
    """
    if not _knowledge_ready():
        return _soft_error("База знаний не загружена")

    board = _parse_start_board(start_fen)
    # Валидируем всю историю, а не только проверяемый по книге префикс:
    # кривой ход в конце партии должен честно давать 422.
    normalized_moves = _validate_history(board, moves)

    if not _is_standard_start(board):
        return {
            "available": False,
            "opening": None,
            "theory_plies": 0,
            "in_book": False,
            "deviation": None,
            "plies": [],
            "summary": "",
            "source": None,
            "error": None,
            "notice": "Партия начата не со стандартной позиции — дебютный слой недоступен.",
        }

    played: list[str] = []
    entries: list[dict[str, Any]] = []
    deviation_payload_data: dict[str, Any] | None = None
    opening: dict[str, Any] | None = None
    theory_plies = 0
    left_book = False
    stats_source: str | None = None
    stats_enabled = bool(online)
    checked_moves = normalized_moves[: max(0, int(max_plies))]

    for index, token in enumerate(checked_moves, start=1):
        move = _move_token(board, token, index)
        fen_before = board.fen()
        san = board.san(move)
        side = SIDE_LABELS[board.turn]
        move_no = board.fullmove_number

        entry: dict[str, Any] = {
            "ply": index,
            "move_no": move_no,
            "side": side,
            "san": san,
            "uci": move.uci(),
            "fen_before": fen_before,
            "fen_after": "",
            "in_book": False,
            "is_deviation": False,
            "is_main_line": False,
            "expected_san": "",
            "expected_uci": "",
            "comment": "",
        }

        book = book_moves(fen_before)

        if book:
            top = book[0]
            played_in_book = any(item.get("uci") == move.uci() for item in book)
            board.push(move)
            entry["fen_after"] = board.fen()

            if played_in_book:
                is_main = top.get("uci") == move.uci()
                entry.update(
                    in_book=True,
                    is_main_line=is_main,
                    expected_san=top.get("san") or "",
                    expected_uci=top.get("uci") or "",
                )
                prefix = _move_prefix(move_no, side)
                if is_main:
                    entry["comment"] = f"{prefix} {san} — основной ход теории."
                else:
                    entry["comment"] = (
                        f"{prefix} {san} — допустимое продолжение теории; "
                        f"чаще играют {top.get('san') or '—'}."
                    )
                entries.append(entry)
                played.append(move.uci())
                theory_plies = index
                resolved = resolve_opening(board.fen(), played)
                if resolved:
                    opening = {
                        "eco": resolved.get("eco") or "",
                        "name": resolved.get("name") or "",
                        "name_ru": resolved.get("name_ru") or "",
                    }
                continue

            # Первое отклонение: спрашиваем продолжения (с мастерами, если
            # разрешено) и мягко подсказываем, какой ход ожидался.
            payload = explore(
                fen_before,
                limit=LOOKUP_LIMIT,
                online=stats_enabled,
                history=played,
            )
            continuations = _continuations(payload)
            stats_source = payload.get("source")
            expected_uci = continuations[0]["uci"] if continuations else (top.get("uci") or "")
            expected_san = continuations[0]["san"] if continuations else (top.get("san") or "")

            entry.update(
                is_deviation=True,
                expected_san=expected_san,
                expected_uci=expected_uci,
                alternatives=continuations,
            )
            prefix = _move_prefix(move_no, side)
            if expected_san:
                extra = ""
                share = continuations[0].get("share") if continuations else None
                if share is not None and (continuations[0].get("games") or 0) > 0:
                    extra = f" ({share}% партий мастеров)"
                entry["comment"] = (
                    f"{prefix} {san} — отклонение от теории. "
                    f"Ожидался ход: {expected_san}{extra}."
                )
            else:
                entry["comment"] = f"{prefix} {san} — отклонение от теории."
            entries.append(entry)
            deviation_payload_data = _deviation_payload(entry, continuations, stats_source)
            break

        # Позиция уже вне книги: это не отклонение с ожидаемым ходом, а
        # просто конец теории. Дальше не проверяем.
        board.push(move)
        entry["fen_after"] = board.fen()
        prefix = _move_prefix(move_no, side)
        entry["comment"] = f"{prefix} {san} — позиция уже вне книги дебютов."
        entries.append(entry)
        played.append(move.uci())
        left_book = True
        break

    if opening is None and theory_plies:
        resolved = resolve_opening(board.fen(), played)
        if resolved:
            opening = {
                "eco": resolved.get("eco") or "",
                "name": resolved.get("name") or "",
                "name_ru": resolved.get("name_ru") or "",
            }

    if opening is not None:
        main_line = _curated_main_line(opening, normalized_moves)
        if main_line is not None:
            opening = {**opening, "main_line": main_line}

    if not entries:
        return {
            "available": True,
            "opening": opening,
            "theory_plies": 0,
            "in_book": True,
            "deviation": None,
            "plies": [],
            "summary": "В партии нет ходов — дебютному слою нечего разбирать.",
            "source": "book",
            "error": None,
            "notice": None,
        }

    deviation = deviation_payload_data
    if deviation is not None:
        # Единый вид для фронтенда: альтернативы и в верхнем уровне, и в ply.
        deviation["alternatives"] = deviation.get("alternatives") or []

    has_stats = any(
        (item.get("games") or 0) > 0
        for item in (deviation.get("alternatives") if deviation else []) or []
    )
    source = "book+lichess" if has_stats else "book"
    # «Партия в книге» только если все разобранные ходы в книге: выход за
    # книгу без ожидаемого хода (left_book) тоже делает флаг ложным.
    in_book = deviation is None and all(entry["in_book"] for entry in entries)

    return {
        "available": True,
        "opening": opening,
        "theory_plies": theory_plies,
        "in_book": in_book,
        "deviation": deviation,
        "plies": entries,
        "summary": _summary(opening, theory_plies, deviation, left_book=left_book),
        "source": source,
        "error": None,
        "notice": None,
    }
