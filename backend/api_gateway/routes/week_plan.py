"""Router for week plan endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependencies import get_async_session, get_current_user
from backend.api_gateway.models import User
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

    # 2. Загружаем статистику дебютов
    opening_report = await build_opening_stats(user.games) if hasattr(user, 'games') else await build_opening_stats([])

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