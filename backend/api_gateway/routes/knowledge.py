"""Endpoint'ы базы знаний: дебюты, проверка теории."""

import random

import chess
from fastapi import APIRouter, HTTPException, Query

from backend.api_gateway import state
from backend.api_gateway.models import FenRequest
from backend.services.opening_explorer import explore, search_openings

router = APIRouter(tags=["knowledge"])

# Стартовая раскладка фигур: в базе она есть у каждого дебюта (fens[0]),
# поэтому без отдельной проверки на старте возвращался бы самый длинный дебют.
STARTING_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/pppppppp/rnbqkbnr"

NOT_STARTED_MESSAGE = (
    "Партия ещё не начата. Сделайте первый ход — и я определю дебют."
)


def _pieces(fen: str) -> str:
    return fen.strip().lower().split()[0]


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
def get_opening_by_fen(fen: str = ""):
    """Ищет самый глубокий дебют, покрывающий заданную позицию."""
    if not state.knowledge_base:
        return {"error": "База знаний не загружена"}

    current = _pieces(fen)
    if current == STARTING_PLACEMENT:
        return {"opening": None, "message": NOT_STARTED_MESSAGE}

    covering = _covering_openings(current)
    if not covering:
        return {"opening": None, "message": "Дебют не найден в базе"}

    return {"opening": covering[-1]}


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
):
    """Продолжения из позиции: линии базы + статистика Lichess.

    ``online=false`` оставляет только локальную базу ECO (офлайн-режим).
    """
    if not fen.strip():
        raise HTTPException(status_code=422, detail="FEN не указан")

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Некорректный FEN") from exc

    if not board.is_valid():
        raise HTTPException(status_code=422, detail="Некорректный FEN")

    return explore(board.fen(), limit=limit, online=online)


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
