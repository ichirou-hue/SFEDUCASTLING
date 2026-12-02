"""Endpoint'ы базы знаний: дебюты, проверка теории."""

import random
import re

import chess
from fastapi import APIRouter, HTTPException, Query

from backend.api_gateway import state
from backend.api_gateway.models import FenRequest
from backend.services.opening_explorer import explore, resolve_opening, search_openings

router = APIRouter(tags=["knowledge"])

# Стартовая раскладка фигур: в базе она есть у каждого дебюта (fens[0]),
# поэтому без отдельной проверки на старте возвращался бы самый длинный дебют.
STARTING_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/pppppppp/rnbqkbnr"

NOT_STARTED_MESSAGE = (
    "Партия ещё не начата. Сделайте первый ход — и я определю дебют."
)


def _pieces(fen: str) -> str:
    return fen.strip().lower().split()[0]


def _parse_moves(raw: str) -> list[str]:
    """Разбирает список ходов из query-параметра в UCI-последовательность.

    Принимает и UCI (e2e4), и SAN (e4, Nf3+). SAN разворачивается переигровкой
    от начальной позиции; первый неразборчивый ход обрывает разбор, потому что
    дальше позиция уже не та.
    """
    tokens = [token for token in re.split(r"[,\s]+", raw or "") if token]
    if not tokens:
        return []

    board = chess.Board()
    result: list[str] = []
    for token in tokens:
        move = None
        try:
            candidate = chess.Move.from_uci(token)
            if candidate in board.legal_moves:
                move = candidate
        except ValueError:
            move = None
        if move is None:
            try:
                move = board.parse_san(token)
            except ValueError:
                break
        result.append(move.uci())
        board.push(move)
    return result


def _covering_openings(current: str) -> list[dict]:
    """Дебюты, внутри которых встречается текущая раскладка фигур."""
    result = []
    for opening in state.knowledge_base.get("openings", []):
        fens_low = {f.lower() for f in opening.get("fens", [])}
        if fens_low and current in fens_low:
            result.append(opening)
        elif not fens_low and opening.get("fen", "").split()[0].lower() == current:
            result.append(opening)
    result.sort(key=lambda o: len(o.get("moves", [])))
    return result


def _book_move(opening: dict, current: str) -> str | None:
    fens = opening.get("fens")
    moves = opening.get("moves")
    if not fens or not moves:
        return None
    fen_index = {f.lower(): i for i, f in enumerate(fens)}.get(current)
    if fen_index is None:
        return None
    if fen_index < len(moves):
        return moves[fen_index]
    return None


@router.get("/api/knowledge/openings")
def get_openings():
    """Возвращает список всех дебютов в базе знаний."""
    if not state.knowledge_base:
        return {"openings": [], "error": "База знаний не загружена"}
    return {"openings": state.knowledge_base.get("openings", [])}


@router.get("/api/knowledge/opening")
def get_opening_by_fen(fen: str = "", moves: str = ""):
    """Ищет дебют для позиции.

    ``moves`` - необязательный список сыгранных ходов через запятую
    (UCI или SAN). Он нужен, когда партия уже вышла из книги: по истории
    видно, из какого дебюта пришла позиция, и ответ остаётся осмысленным
    вместо «Дебют не найден в базе».

    Порядок поиска:

    1. Точное название линии базы (конец линии).
    2. Самая глубокая книжная позиция из истории ходов.
    3. Самое короткое открытие, внутри которого встречается позиция:
       промежуточные позиции линии получают имя семейства, а не случайной
       длинной вариации.
    """
    if not state.knowledge_base:
        return {"error": "База знаний не загружена"}

    current = _pieces(fen)
    if current == STARTING_PLACEMENT:
        return {"opening": None, "message": NOT_STARTED_MESSAGE}

    history = _parse_moves(moves)
    resolved = resolve_opening(fen, history)
    if resolved is not None:
        return {
            "opening": resolved,
            "off_book": bool(resolved.get("off_book")),
            "approximate": bool(resolved.get("approximate")),
            **(
                {
                    "message": (
                        "Позиция уже вне книги дебютов, но партия шла по "
                        f"дебюту «{resolved['name_ru'] or resolved['name']}»"
                        + (
                            f" (до {resolved['ply']}-го полухода)."
                            if resolved.get("ply")
                            else "."
                        )
                    )
                }
                if resolved.get("off_book")
                else {}
            ),
        }

    covering = _covering_openings(current)
    if covering:
        return {
            "opening": covering[0],
            "off_book": True,
            "approximate": True,
            "message": (
                "Точной линии в базе нет, но позиция встречается в дебюте "
                f"«{covering[0].get('name_ru') or covering[0].get('name')}»."
            ),
        }

    return {
        "opening": None,
        "message": (
            "Позиция вне книги дебютов. Определить дебют можно по истории "
            "ходов - передайте её в параметре moves."
        ),
    }


@router.get("/api/knowledge/openings/search")
def search_opening_lines(
    q: str = "",
    limit: int = Query(20, ge=1, le=50),
):
    """Поиск по всем линиям базы: название, ECO или ходы PGN."""
    return search_openings(q, limit=limit)


@router.get("/api/knowledge/explorer")
def get_opening_explorer(
    fen: str = "",
    limit: int = Query(12, ge=1, le=20),
    online: bool = True,
    moves: str = "",
):
    """Продолжения из позиции: линии базы + статистика Lichess.

    ``online=false`` оставляет только локальную базу ECO (офлайн-режим).
    ``moves`` - история ходов (UCI или SAN через запятую): по ней дебют
    определяется и тогда, когда позиция уже вышла из книги.
    """
    if not fen.strip():
        raise HTTPException(status_code=422, detail="FEN не указан")

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Некорректный FEN") from exc

    if not board.is_valid():
        raise HTTPException(status_code=422, detail="Некорректный FEN")

    return explore(
        board.fen(),
        limit=limit,
        online=online,
        history=_parse_moves(moves),
    )


@router.get("/api/knowledge/random-opening")
def get_random_opening():
    """Возвращает случайный дебют из базы знаний."""
    if not state.knowledge_base:
        return {"error": "База знаний не загружена"}

    openings = state.knowledge_base.get("openings", [])
    if not openings:
        return {"error": "База знаний пуста"}

    opening = random.choice(openings)
    return {"opening": opening}


@router.post("/api/knowledge/check-move")
def check_move(req: FenRequest):
    """Проверяет, соответствует ли текущая позиция известному дебюту."""
    if not state.knowledge_base:
        return {"error": "База знаний не загружена"}

    board = chess.Board(req.fen)
    current = board.fen().split()[0].lower()
    covering = _covering_openings(current)
    if not covering:
        return {"in_theory": False, "message": "Позиция не найдена в базе теории"}

    opening = covering[-1]
    book = []
    for candidate in covering:
        move = _book_move(candidate, current)
        if move and move not in book:
            book.append(move)

    return {
        "in_theory": True,
        "opening": opening.get("name"),
        "opening_ru": opening.get("name_ru"),
        "eco": opening.get("eco"),
        "pgn": opening.get("pgn"),
        "next_moves": book,
    }
