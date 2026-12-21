"""Router for week plan endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.models.user import User
from backend.models.game import Game
from backend.db.session import get_db
from backend.services.phase_accuracy import load_user_phase_accuracy
from backend.services.opening_stats import build_opening_stats
from backend.services.adaptive_training import build_weakness_profile
from backend.services.week_plan import build_week_plan

router = APIRouter(tags=["learning"])


@router.get("/api/learning/week-plan")
async def learning_week_plan(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Возвращает недельный план обучения на основе отчётов о фазах, дебютах и слабых темах."""
    # 1. Загружаем точность по этапам
    phase_report = await load_user_phase_accuracy(db, user_id=user.id)

    # 2. Загружаем статистику дебютов (теми же функциями, что и в learning.py)
    result = await db.execute(
        select(Game)
        .where(
            Game.user_id == user.id,
            Game.result.in_({"1-0", "0-1", "1/2-1/2"}),
            Game.engine != "pvp",
        )
        .order_by(Game.created_at, Game.id)
    )
    games = result.scalars().all()
    opening_report = await build_opening_stats(games)

    # 3. Загружаем профиль слабых тем
    weakness_profile = await build_weakness_profile(
        db,
        user_id=user.id,
        puzzle_base={},
    )

    # 4. Формируем недельный план
    weak_topics = weakness_profile.get("weak_topics", [])

    plan = build_week_plan(
        phase_report=phase_report,
        opening_report=opening_report,
        weak_topics=weak_topics,
        today=str(getattr(user, "last_login", None) and user.last_login.date()) or "2026-12-21",
    )

    return {
        "user_id": user.id,
        "plan": plan,
    }