"""Личный профиль. Движок запускается только по явной команде пользователя."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.user import User
from backend.services.game_review import EngineUnavailable, review_both_sides
from backend.services.profile_statistics import Mode, Period, find_match, reports_for, side_report, statistics
from backend.services.review_cache import compute_cache_key, store_review

router = APIRouter(prefix="/api/profile/statistics", tags=["profile"])


@router.get("")
async def profile_statistics(
    mode: Mode = "all", period: Period = "all",
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
):
    return await statistics(db, user, mode, period)


@router.post("/analyze/{mode}/{number}")
async def analyze(
    mode: Literal["maia3", "pvp", "tournament"], number: int,
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
):
    match = await find_match(db, user.id, mode, number)
    if not match or not match.moves:
        raise HTTPException(404, "Партия не найдена")
    if side_report(match, await reports_for(db, [match])):
        return {"analyzed": True}
    # Не занимаем соединение БД во время поиска. Один отчёт для обеих сторон.
    await db.rollback()
    try:
        report = await run_in_threadpool(review_both_sides, match.moves, start_fen=match.start)
    except ValueError as exc:
        raise HTTPException(422, "Не удалось воспроизвести партию") from exc
    except (EngineUnavailable, OSError, RuntimeError) as exc:
        raise HTTPException(503, "Stockfish недоступен. Готовые разборы сохранены.") from exc
    key = compute_cache_key("w", match.start, match.moves, True)
    await store_review(db, key, "w", match.start, report)
    return {"analyzed": True}
