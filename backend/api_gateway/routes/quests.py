"""API роут для ежедневных квестов.

GET /api/quests/today — возвращает текущие квесты и streak.
Авторизация через общий токен (requestPvpApi).
Никаких записей в БД при формировании ответа.
"""

from fastapi import APIRouter, Depends
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user, get_db
from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.user_activity_day import UserActivityDay
from backend.services.quests import build_quests
from backend.services.local_time import LOCAL_TZ, local_today

router = APIRouter(prefix="/api/quests", tags=["quests"])


@router.get("/today", response_model=dict)
async def get_quests_today(
    db: AsyncSession = Depends(get_db),
    current_user: object = Depends(get_current_user),
):
    """Вернуть квесты на сегодня и текущую серию дней.

    Считает:
      • games_today    — партии, созданные сегодня
      • puzzles_today  — пазлы, решенные без подсказки сегодня
      • lessons_today  — задания уроков, решенные сегодня
      • activity_days  — дней активности в последнюю неделю
      • streak         — текущая серия дней (по UserActivityDay)

    Возвращает {date, quests, streak}.
    """
    from datetime import UTC, datetime, time, timedelta

    today = local_today()
    # created_at хранится в UTC, а «сегодня» - местный календарный день:
    # сравниваем с UTC-границами этого дня, а не с date(created_at).
    day_start_utc = (
        datetime.combine(today, time.min, tzinfo=LOCAL_TZ)
        .astimezone(UTC)
        .replace(tzinfo=None)
    )
    day_end_utc = day_start_utc + timedelta(days=1)

    # Считаем игры за сегодня
    games_today = int(
        await db.scalar(
            select(func.count(Game.id))
            .where(Game.user_id == current_user.id)
            .where(Game.created_at >= day_start_utc)
            .where(Game.created_at < day_end_utc)
        )
        or 0
    )

    # Считаем пазлы, решенные без подсказки сегодня
    puzzles_today = int(
        await db.scalar(
            select(func.count(PuzzleAttempt.id))
            .where(PuzzleAttempt.user_id == current_user.id)
            .where(PuzzleAttempt.correct == True)
            .where(PuzzleAttempt.hint_used == False)
            .where(PuzzleAttempt.created_at >= day_start_utc)
            .where(PuzzleAttempt.created_at < day_end_utc)
        )
        or 0
    )

    # Считаем задания уроков, решенные сегодня
    lessons_today = int(
        await db.scalar(
            select(func.count(TrainingAttempt.id))
            .where(TrainingAttempt.user_id == current_user.id)
            .where(TrainingAttempt.correct == True)
            .where(TrainingAttempt.created_at >= day_start_utc)
            .where(TrainingAttempt.created_at < day_end_utc)
        )
        or 0
    )

    # Дни активности за последние 7 дней (включая сегодня)
    activity_days = int(
        await db.scalar(
            select(func.count(func.distinct(UserActivityDay.activity_date)))
            .where(UserActivityDay.user_id == current_user.id)
            .where(UserActivityDay.activity_date >= today - timedelta(days=6))
            .where(UserActivityDay.activity_date <= today)
        )
        or 0
    )

    # Текущая серия дней (streak) — считаем по UserActivityDay
    streak = 0
    result = await db.scalars(
        select(UserActivityDay.activity_date)
        .where(UserActivityDay.user_id == current_user.id)
        .order_by(UserActivityDay.activity_date.desc())
    )
    activity_dates = sorted([r.isoformat() for r in result], reverse=True)

    if activity_dates and activity_dates[0] == today.isoformat():
        streak = 0
        date_set = set(activity_dates)
        current_date = today
        while current_date.isoformat() in date_set:
            streak += 1
            from datetime import timedelta as _td
            current_date = current_date - _td(days=1)

    # Собираем квесты
    quests = build_quests(
        games_today=games_today,
        puzzles_today=puzzles_today,
        lessons_today=lessons_today,
        activity_days=activity_days,
        streak=streak,
    )

    return {
        "date": today.isoformat(),
        "quests": quests,
        "streak": streak,
    }
