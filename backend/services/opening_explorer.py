"""Дерево дебютных линий: локальная база ECO + статистика Lichess.

Идея взята у Opening Explorer на Lichess: из любой позиции видно, какие
продолжения встречались в партиях, как часто и с каким результатом.
Свою статистику мы не придумываем, а берём готовую:

* ``backend/knowledge/openings.json`` - открытая база
  ``lichess-org/chess-openings`` (3810 линий A00-E99). Она даёт полное
  дерево продолжений, включая редкие линии, и работает без сети.
* ``https://explorer.lichess.ovh/masters`` - реальная популярность ходов
  в партиях мастеров. Если сервис недоступен, остаются линии базы.

Индекс строится по готовым полям ``fens``/``moves``, без переигрывания
всей базы: 3810 линий индексируются примерно за 0.1 с и кэшируются до
перезагрузки базы знаний.
"""

from __future__ import annotations

import threading
import time
from functools import lru_cache
from typing import Any

import chess
import httpx

LICHESS_MASTERS_URL = "https://explorer.lichess.ovh/masters"
USER_AGENT = "SFEDUCASTLING/1.0 (opening explorer)"
DEFAULT_LIMIT = 12
MAX_LIMIT = 20
NETWORK_TIMEOUT = 3.0
CACHE_TTL = 600.0
FAILED_CACHE_TTL = 60.0
CACHE_MAX = 512


class _Index:
    """Плоский индекс позиций: раскладка -> продолжения и названия."""

    __slots__ = ("continuations", "names", "openings")

    def __init__(
        self,
        continuations: dict[str, list[tuple[str | None, str, int, int]]],
        names: dict[str, tuple[str, str, str, int]],
        openings: list[dict],
    ) -> None:
        self.continuations = continuations
        # Точные названия: только концы линий базы.
        self.names = names
        self.openings = openings


_index_lock = threading.Lock()
_index: _Index | None = None
_index_token: int | None = None
_index_generation = 0

_cache_lock = threading.Lock()
_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}


def _split_key(fen: str) -> tuple[str, str | None]:
    """Раскладка фигур и (если есть) сторона хода.

    В ``openings.json`` FEN полные, но тесты и старые записи могут хранить
    только расстановку. Тогда сторона хода неизвестна и при сравнении
    считается wildcard-ом.
    """
    parts = (fen or "").strip().split()
    if not parts:
        return "", None
    turn = parts[1] if len(parts) > 1 and parts[1] in {"w", "b"} else None
    return parts[0], turn


def _position_key(fen: str) -> str:
    return _split_key(fen)[0]


@lru_cache(maxsize=1024)
def _translate(name: str) -> str:
    if not name:
        return ""
    try:
        from backend.knowledge.openings_ru import translate_opening_name

        return translate_opening_name(name) or ""
    except Exception:
        return ""


def _knowledge_openings() -> list[dict] | None:
    """Записи базы знаний (с уже посчитанным ``name_ru``)."""
    try:
        from backend.api_gateway import state

        base = state.knowledge_base or {}
        openings = base.get("openings")
    except Exception:
        return None
    if not openings:
        return None
    return openings


def _build_index(openings: list[dict]) -> _Index:
    continuations: dict[str, list[tuple[str | None, str, int, int]]] = {}
    names: dict[str, tuple[str, str, str, int]] = {}

    for order, entry in enumerate(openings):
        fens = entry.get("fens") or []
        moves = entry.get("moves") or []
        if len(fens) < 2 or not moves:
            continue

        eco = entry.get("eco") or ""
        name = entry.get("name") or ""
        name_ru = entry.get("name_ru") or ""
        total = len(moves)

        for index, fen in enumerate(fens):
            board_key, turn = _split_key(fen)
            if not board_key:
                continue

            if index < total and index + 1 < len(fens):
                continuations.setdefault(board_key, []).append(
                    (turn, moves[index], order, index)
                )

            # Название позиции - только для конца линии: иначе позиция
            # получала бы имя более длинного дебюта, который через неё
            # проходит, а стартовая - имя самого длинного дебюта базы.
            # Для промежуточных позиций дебют восстанавливается по истории
            # ходов (см. resolve_opening).
            if index == len(fens) - 1:
                previous = names.get(board_key)
                if previous is None or total > previous[3]:
                    names[board_key] = (eco, name, name_ru, total)

    return _Index(continuations, names, openings)


def _get_index() -> _Index | None:
    global _index, _index_token, _index_generation

    openings = _knowledge_openings()
    if not openings:
        return None

    token = id(openings)
    if _index is not None and _index_token == token:
        return _index

    with _index_lock:
        if _index is not None and _index_token == token:
            return _index
        _index = _build_index(openings)
        _index_token = token
        _index_generation += 1
        return _index


def _board_at(entry: dict, position: int) -> chess.Board:
    """Позиция линии после ``position`` полуходов (с правами рокировки)."""
    board = chess.Board()
    for uci in (entry.get("moves") or [])[:position]:
        board.push(chess.Move.from_uci(uci))
    return board


def _local_moves(index: _Index, fen: str) -> list[dict[str, Any]]:
    """Продолжения из локальной базы, отсортированные по популярности.

    Популярность - число линий базы, которые продолжают позицию этим ходом:
    на старте ``e4`` встречается в большинстве линий, а редкое ``Nh3`` -
    в одной. Раньше порядок задавала база (ECO по алфавиту), и топовым
    продолжением стартовой позиции оказывался дебют Амара.
    """
    board_key, turn = _split_key(fen)
    refs = index.continuations.get(board_key) or []

    best: dict[str, tuple[int, str, str]] = {}
    weight: dict[str, int] = {}
    sequence: list[str] = []
    for ref_turn, uci, order, position in refs:
        if ref_turn and turn and ref_turn != turn:
            continue
        entry = index.openings[order]
        fens = entry.get("fens") or []
        if position + 1 >= len(fens):
            continue

        weight[uci] = weight.get(uci, 0) + 1
        if uci not in best:
            sequence.append(uci)

        result_key = _position_key(fens[position + 1])
        meta = index.names.get(result_key)
        depth = meta[3] if meta else 0

        previous = best.get(uci)
        if previous is None or depth > previous[0]:
            best[uci] = (depth, order, position)

    position_in_base = {uci: index for index, uci in enumerate(sequence)}
    ordered = sorted(
        best.items(),
        key=lambda item: (
            -weight.get(item[0], 0),
            -item[1][0],
            position_in_base[item[0]],
        ),
    )

    moves: list[dict[str, Any]] = []
    for uci, (_depth, order, position) in ordered:
        entry = index.openings[order]
        try:
            board = _board_at(entry, position)
            move = chess.Move.from_uci(uci)
            san = board.san(move)
            board.push(move)
            result_fen = board.fen()
        except (ValueError, AssertionError, IndexError):
            continue

        meta = index.names.get(_position_key(result_fen))
        moves.append(
            {
                "uci": uci,
                "san": san,
                "fen": result_fen,
                "games": 0,
                "white": 0,
                "draws": 0,
                "black": 0,
                "average_rating": None,
                "eco": meta[0] if meta else "",
                "name": meta[1] if meta else "",
                "name_ru": meta[2] if meta else "",
            }
        )

    return moves


def _continuation_line(
    index: _Index | None,
    fen: str,
    first_uci: str,
    max_plies: int = 8,
) -> list[str]:
    """SAN-линия от ``fen``: топовое продолжение и дальше по книге.

    Первый ход задан явно (это ``top_move``), дальнейшие берутся как первое
    (самое популярное) продолжение ``_local_moves``. Останавливаемся на
    нелегальном ходе, конце книги или ``max_plies`` полуходах.
    """
    if index is None or not first_uci or max_plies <= 0:
        return []
    try:
        board = chess.Board(fen)
    except ValueError:
        return []

    line: list[str] = []
    uci = first_uci
    while len(line) < max_plies:
        try:
            move = chess.Move.from_uci(uci)
            san = board.san(move)
        except (ValueError, AssertionError):
            break
        board.push(move)
        line.append(san)

        if len(line) >= max_plies:
            break
        continuations = _local_moves(index, board.fen())
        if not continuations:
            break
        uci = continuations[0]["uci"]

    return line


def book_moves(fen: str, *, limit: int = MAX_LIMIT) -> list[dict[str, Any]]:
    """Ходы теории из локальной книги для позиции ``fen``.

    В отличие от :func:`explore` не ходит в сеть и не трогает кэш Lichess:
    нужен дебютному слою разбора, чтобы проверять каждый полуход партии
    по книге без задержек. Список отсортирован по популярности в книге
    (первый ход — основной), пустой список — позиция вне книги или база
    знаний не загружена.
    """
    index = _get_index()
    if index is None:
        return []
    try:
        board = chess.Board(fen)
    except ValueError:
        return []
    return _local_moves(index, board.fen())[: max(1, min(int(limit), MAX_LIMIT))]


def resolve_opening(
    fen: str,
    moves: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
    """Дебют для позиции: точное совпадение, иначе история ходов.

    Порядок такой:

    1. Позиция есть в книге - ответ точный.
    2. Есть история ходов - берём самую глубокую книжную позицию из неё:
       так дебют остаётся определённым, даже когда последний ход вывел
       партию из теории.

    Подбор «похожей» позиции без истории намеренно не делается: соседние
    расстановки отличаются одной-двумя фигурами, и эвристика уверенно
    выдавала чужие дебюты (например, ферзевый гамбит для 1.d4 Nf6 2.Nc3 e6
    3.e4). Лучше честно сказать, что позиция вне книги, чем назвать
    неверный дебют.
    """
    index = _get_index()
    if index is None:
        return None
    try:
        board = chess.Board(fen)
    except ValueError:
        return None

    placement = _position_key(board.fen())
    if not placement or placement == chess.Board().board_fen():
        # Начальная позиция есть в каждой линии базы, но дебюта ещё нет.
        return None

    meta = index.names.get(placement)
    if meta and meta[1]:
        return {
            "eco": meta[0],
            "name": meta[1],
            "name_ru": meta[2] or _translate(meta[1]),
            "ply": None,
            "off_book": False,
            "approximate": False,
        }

    if moves:
        replay = chess.Board()
        best: tuple[int, tuple[str, str, str, int]] | None = None
        for ply, uci in enumerate(moves, start=1):
            try:
                replay.push_uci(str(uci))
            except ValueError:
                break
            found = index.names.get(_position_key(replay.fen()))
            if found and found[1]:
                best = (ply, found)
        if best is not None:
            ply, found = best
            return {
                "eco": found[0],
                "name": found[1],
                "name_ru": found[2] or _translate(found[1]),
                "ply": ply,
                "off_book": True,
                "approximate": False,
            }

    return None


def fetch_masters(fen: str, *, limit: int = DEFAULT_LIMIT) -> dict[str, Any] | None:
    """Ответ Opening Explorer Lichess (только мастера). ``None`` - недоступен."""
    try:
        response = httpx.get(
            LICHESS_MASTERS_URL,
            params={"fen": fen, "moves": limit, "topGames": 0},
            headers={"User-Agent": USER_AGENT},
            timeout=NETWORK_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _masters_move(move: dict[str, Any], fen: str) -> dict[str, Any] | None:
    uci = move.get("uci")
    if not isinstance(uci, str) or not uci:
        return None

    san = move.get("san") or ""
    result_fen = ""
    try:
        board = chess.Board(fen)
        parsed = chess.Move.from_uci(uci)
        if not san:
            san = board.san(parsed)
        board.push(parsed)
        result_fen = board.fen()
    except (ValueError, AssertionError):
        return None

    opening = move.get("opening") or {}
    name = opening.get("name") or ""
    return {
        "uci": uci,
        "san": san,
        "fen": result_fen,
        "games": int(move.get("white") or 0)
        + int(move.get("draws") or 0)
        + int(move.get("black") or 0),
        "white": int(move.get("white") or 0),
        "draws": int(move.get("draws") or 0),
        "black": int(move.get("black") or 0),
        "average_rating": move.get("averageRating"),
        "eco": opening.get("eco") or "",
        "name": name,
        "name_ru": _translate(name),
    }


def _merge_moves(
    local: list[dict[str, Any]], masters: dict[str, Any] | None, fen: str
) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    if masters:
        for move in masters.get("moves") or []:
            if isinstance(move, dict) and move.get("uci"):
                stats[str(move["uci"])] = move

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()

    for move in local:
        item = dict(move)
        stat = stats.get(item["uci"])
        if stat:
            normalised = _masters_move(stat, fen)
            if normalised:
                # Название из Lichess точнее: оно относится именно к
                # позиции после хода, а не к концу всей линии.
                item.update(
                    {
                        "fen": normalised["fen"],
                        "games": normalised["games"],
                        "white": normalised["white"],
                        "draws": normalised["draws"],
                        "black": normalised["black"],
                        "average_rating": normalised["average_rating"],
                        "eco": normalised["eco"] or item["eco"],
                        "name": normalised["name"] or item["name"],
                        "name_ru": normalised["name_ru"] or item["name_ru"],
                    }
                )
        merged.append(item)
        seen.add(item["uci"])

    for uci, stat in stats.items():
        if uci in seen:
            continue
        normalised = _masters_move(stat, fen)
        if normalised:
            merged.append(normalised)

    # Сначала популярные ходы Lichess, затем редкие линии базы в её порядке.
    merged.sort(key=lambda item: -int(item.get("games") or 0))
    return merged


def _explorer_message(opening: dict | None, error: str | None) -> str | None:
    """Текст для чата вместо ложного «Дебют не найден».

    Если название определено - сообщение не нужно. Если позиции нет в базе
    совсем - отдаём причину из ``error``. Остаётся третий случай: продолжения
    в статистике есть, а точной линии ECO для позиции нет. Раньше здесь был
    ``None``, и фронтенд подставлял «Дебют не найден в базе», хотя позиция
    просто вышла из книги.
    """
    if opening is not None:
        return None
    if error:
        return error
    return (
        "Позиция вне книги дебютов: точного названия линии нет, "
        "а продолжения ниже взяты из статистики партий."
    )


def explore(
    fen: str,
    *,
    limit: int = DEFAULT_LIMIT,
    online: bool = True,
    history: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Продолжения из позиции ``fen``.

    ``online=False`` нужен для офлайн-режима и тестов: остаётся только
    локальная база ECO.

    ``history`` - сыгранные ходы (UCI). Если позиция уже вышла из книги,
    по истории видно, из какого дебюта партия пришла.
    """
    limit = max(1, min(int(limit), MAX_LIMIT))
    history_key = tuple(str(move) for move in (history or ()))
    try:
        board = chess.Board(fen)
    except ValueError:
        return {
            "fen": fen,
            "opening": None,
            "moves": [],
            "top_move": None,
            "top_line": [],
            "source": "empty",
            "stats_available": False,
            "total_games": 0,
            "error": "Некорректный FEN",
            "message": "Некорректный FEN",
        }

    normalised_fen = board.fen()
    index = _get_index()
    generation = _index_generation
    cache_key = (generation, _position_key(normalised_fen), limit, online, history_key)

    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached and cached[0] > now:
            return dict(cached[1])

    local = _local_moves(index, normalised_fen) if index else []
    masters = fetch_masters(normalised_fen, limit=limit) if online else None
    moves = _merge_moves(local, masters, normalised_fen)[:limit]
    # В чате и панели линий используется один источник и одинаковый
    # порядок: первое продолжение - самое популярное у мастеров Lichess.
    if moves and any(int(move.get("games") or 0) > 0 for move in moves):
        moves.sort(key=lambda item: -int(item.get("games") or 0))

    # Топовое продолжение - первое в уже отсортированном списке. Линия по
    # книге нужна чату («Определить дебют»): она показывает, что играть
    # дальше, не выдумывая ходы.
    top_move = moves[0] if moves else None
    top_line = (
        _continuation_line(index, normalised_fen, top_move["uci"])
        if (top_move and index)
        else []
    )

    opening = resolve_opening(normalised_fen, history)
    if opening is None and masters:
        master_opening = masters.get("opening") or {}
        if master_opening.get("name"):
            opening = {
                "eco": master_opening.get("eco") or "",
                "name": master_opening["name"],
                "name_ru": _translate(master_opening["name"]),
                "ply": None,
                "off_book": False,
                "approximate": False,
            }

    stats_available = bool(masters and (masters.get("moves") or []))
    total_games = sum(int(move.get("games") or 0) for move in moves)

    if moves:
        source = "lichess" if stats_available else "local"
        error = None
    elif online:
        source = "empty"
        error = (
            "Lichess недоступен, а в локальной базе нет продолжений "
            "для этой позиции."
            if masters is None
            else "Для этой позиции нет продолжений в базе."
        )
    else:
        source = "local"
        error = "В локальной базе нет продолжений для этой позиции."

    result = {
        "fen": normalised_fen,
        "opening": opening,
        "moves": moves,
        "top_move": top_move,
        "top_line": top_line,
        "source": source,
        "stats_available": stats_available,
        "total_games": total_games,
        "error": error,
        # Фронтенд показывает в чате именно ``message``, а сервис исторически
        # возвращал ``error``: из-за этого на любой позиции вне книги в чат
        # попадало «Дебют не найден», даже когда дебют определён выше.
        "message": _explorer_message(opening, error),
    }

    ttl = CACHE_TTL if stats_available else FAILED_CACHE_TTL
    with _cache_lock:
        if len(_cache) >= CACHE_MAX:
            _cache.clear()
        _cache[cache_key] = (time.monotonic() + ttl, result)

    return result


def _line_for(entry: dict) -> tuple[list[str], list[str]]:
    """SAN-ходы и FEN после каждого хода для карточки поиска."""
    moves = entry.get("moves") or []
    line: list[str] = []
    positions: list[str] = []

    board = chess.Board()
    for uci in moves:
        try:
            move = chess.Move.from_uci(uci)
            san = board.san(move)
        except (ValueError, AssertionError):
            break
        board.push(move)
        line.append(san)
        positions.append(board.fen())

    return line, positions


def search_openings(query: str, *, limit: int = 20) -> dict[str, Any]:
    """Поиск по названию, ECO и PGN среди всех линий базы."""
    index = _get_index()
    if index is None:
        return {"openings": [], "total": 0, "error": "База знаний не загружена"}

    needle = (query or "").strip().lower()
    if not needle:
        return {"openings": [], "total": 0, "error": None}

    matches: list[dict[str, Any]] = []
    for entry in index.openings:
        name = entry.get("name") or ""
        name_ru = entry.get("name_ru") or ""
        eco = entry.get("eco") or ""
        pgn = entry.get("pgn") or ""
        haystack = f"{eco} {name} {name_ru} {pgn}".lower()
        if needle not in haystack:
            continue

        line, positions = _line_for(entry)
        matches.append(
            {
                "eco": eco,
                "name": name,
                "name_ru": name_ru or _translate(name),
                "pgn": pgn,
                "fen": positions[-1] if positions else (entry.get("fen") or ""),
                "line": line,
                "fens": positions,
            }
        )

    matches.sort(
        key=lambda item: (
            0 if (item["name"] or "").lower().startswith(needle) else 1,
            0 if (item["name_ru"] or "").lower().startswith(needle) else 1,
            len(item["name"]),
            item["name"],
        )
    )
    total = len(matches)
    limit = max(1, min(int(limit), 50))
    return {"openings": matches[:limit], "total": total, "error": None}


def reset_cache() -> None:
    """Сброс кэшей (тесты и перезагрузка базы знаний)."""
    global _index, _index_token, _index_generation
    with _index_lock:
        _index = None
        _index_token = None
        _index_generation += 1
    with _cache_lock:
        _cache.clear()
