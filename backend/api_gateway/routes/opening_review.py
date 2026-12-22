"""Дебютный слой разбора партии: теория, отклонения, статистика позиции.

Контракт основного разбора (``POST /api/game/review``) не меняется: этот
роутер добавляет к нему отдельный необязательный слой, который можно
запросить для сохранённой партии или для произвольной истории ходов.
Если книга дебютов не загружена или позиция вне книги, эндпоинт отвечает
HTTP 200 с полем ``error`` / ``available=false`` - страница разбора
продолжает работать без дебютного слоя.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.user import User
from backend.services.opening_theory_review import analyze_opening

router = APIRouter(tags=["review"])


class OpeningReviewRequest(BaseModel):
    """История партии для дебютного слоя разбора.

    ``moves`` - UCI-ходы от начальной позиции (как в основном разборе).
    ``start_fen`` - нестандартная начальная позиция, если партия шла не
    со стандартной расстановки.
    """

    moves: list[str] = Field(default_factory=list, max_length=600)
    start_fen: str | None = None
    online: bool = True


@router.post("/api/review/opening")
def review_opening(req: OpeningReviewRequest):
    """Дебютный слой для произвольной истории ходов (без сохранения)."""
    try:
        return analyze_opening(req.moves, req.start_fen, online=req.online)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/review/{game_id}/opening")
async def review_saved_game_opening(
    game_id: int,
    online: bool = Query(True),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Дебютный слой для сохранённой партии пользователя (бот или PvP)."""
    is_pvp_participant = or_(
        Game.meta["white_user_id"].as_integer() == user.id,
        Game.meta["black_user_id"].as_integer() == user.id,
    )
    game = await db.scalar(
        select(Game)
        .options(selectinload(Game.moves))
        .where(
            Game.id == game_id,
            or_(
                and_(Game.user_id == user.id, Game.engine == "maia3"),
                and_(Game.engine == "pvp", is_pvp_participant),
            ),
        )
    )
    if game is None:
        raise HTTPException(status_code=404, detail="Партия не найдена")

    meta = game.meta or {}
    try:
        # analyze_opening синхронный и при online=True ходит в Lichess через
        # httpx: уносим его в threadpool, чтобы не блокировать event loop.
        result = await run_in_threadpool(
            analyze_opening,
            [move.uci for move in game.moves],
            meta.get("start_fen"),
            online=online,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"game_id": game.id, **result}
