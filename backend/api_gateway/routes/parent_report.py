"""Роутер для получения отчёта родителя."""
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import AsyncSession
from backend.api_gateway.dependencies import get_current_user, get_db
from backend.services.parent_report import build_report
from backend.services.phase_accuracy import load_user_phase_accuracy
from backend.services.learning import learning_weaknesses
from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user_activity_day import UserActivityDay
from datetime import datetime, timedelta


router = APIRouter(tags=["profile"])


@router.get("/api/profile/parent-report")
async def parent_report(
    days: int = Query(7, ge=7, le=30),
    user: object = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Возвращает отчёт о результатах родителя за выбранный период (7 или 30 дней)."""
    # Определяем границы периода
    now = datetime.utcnow()
    today = now.date()
    if now.day >= 25:
        period_start = today - timedelta(days=29)
    else:
        period_start = today - timedelta(days=6)

    # Загружаем данные за период
    games = await db.scalars(
        select(Game)
        .where(
            Game.user_id == user.id,
            Game.engine != "pvp",
            Game.created_at.date() >= period_start,
            Game.created_at.date() <= today,
        )
        .order_by(Game.created_at, Game.id)
    )
    attempts = await db.scalars(
        select(PuzzleAttempt)
        .where(
            PuzzleAttempt.user_id == user.id,
            PuzzleAttempt.created_at.date() >= period_start,
            PuzzleAttempt.created_at.date() <= today,
        )
        .order_by(PuzzleAttempt.created_at, PuzzleAttempt.id)
    )
    activity_days = await db.scalars(
        select(UserActivityDay)
        .where(
            UserActivityDay.user_id == user.id,
            UserActivityDay.activity_date >= period_start,
            UserActivityDay.activity_date <= today,
        )
        .order_by(UserActivityDay.activity_date, UserActivityDay.id)
    )

    # Получаем фазу точности и слабые темы
    phase_report = await load_user_phase_accuracy(db, user_id=user.id)
    weak_topics = await learning_weaknesses(db, user_id=user.id)

    # Формируем отчёт
    report = build_report(
        games=games,
        attempts=attempts,
        activity_days=activity_days,
        phase_report=phase_report,
        weak_topics=weak_topics,
        now=now,
    )
    return report