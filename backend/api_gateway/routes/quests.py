"""API роут для ежедневных квестов.

GET  /api/quests/today — возвращает текущие квесты, streak и признак
                         получения награды (claimed).
POST /api/quests/claim — начисляет GigaCoin за выполненный квест.
Авторизация через общий токен (requestPvpApi).
GET ничего не пишет в БД; POST идемпотентен: повторный claim не даёт дубль,
а награда за недельный квест выдаётся один раз за ISO-неделю.
"""

from datetime import UTC, date, datetime, time, timedelta

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user, get_db
from backend.models.game import Game
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.user import User
from backend.models.user_activity_day import UserActivityDay
from backend.services.gigacoin_service import award_gigacoins
from backend.services.local_time import LOCAL_TZ, local_today
from backend.services.quests import (
    ALL_QUEST_CODES,
    build_quests,
    quest_claim_ref,
    quest_reason,
)

router = APIRouter(prefix="/api/quests", tags=["quests"])


class QuestClaimRequest(BaseModel):
    code: str = Field(max_length=64)


async def _collect_stats(db: AsyncSession, user_id: int, today: date) -> dict:
    """Посчитать прогресс квестов и серию дней пользователя.

    Возвращает словарь, который можно передать в ``build_quests``:
    games_today, puzzles_today, lessons_today, activity_days, streak.
    """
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
            .where(Game.user_id == user_id)
            .where(Game.created_at >= day_start_utc)
            .where(Game.created_at < day_end_utc)
        )
        or 0
    )

    # Считаем пазлы, решенные без подсказки сегодня
    puzzles_today = int(
        await db.scalar(
            select(func.count(PuzzleAttempt.id))
            .where(PuzzleAttempt.user_id == user_id)
            .where(PuzzleAttempt.correct == True)  # noqa: E712
            .where(PuzzleAttempt.hint_used == False)  # noqa: E712
            .where(PuzzleAttempt.created_at >= day_start_utc)
            .where(PuzzleAttempt.created_at < day_end_utc)
        )
        or 0
    )

    # Считаем задания уроков, решенные сегодня
    lessons_today = int(
        await db.scalar(
            select(func.count(TrainingAttempt.id))
            .where(TrainingAttempt.user_id == user_id)
            .where(TrainingAttempt.correct == True)  # noqa: E712
            .where(TrainingAttempt.created_at >= day_start_utc)
            .where(TrainingAttempt.created_at < day_end_utc)
        )
        or 0
    )

    # Дни активности за последние 7 дней (включая сегодня)
    activity_days = int(
        await db.scalar(
            select(func.count(func.distinct(UserActivityDay.activity_date)))
            .where(UserActivityDay.user_id == user_id)
            .where(UserActivityDay.activity_date >= today - timedelta(days=6))
            .where(UserActivityDay.activity_date <= today)
        )
        or 0
    )

    # Текущая серия дней (streak) — считаем по UserActivityDay
    streak = 0
    result = await db.scalars(
        select(UserActivityDay.activity_date)
        .where(UserActivityDay.user_id == user_id)
        .order_by(UserActivityDay.activity_date.desc())
    )
    date_set = {row.isoformat() for row in result}

    if today.isoformat() in date_set:
        current_date = today
        while current_date.isoformat() in date_set:
            streak += 1
            current_date = current_date - timedelta(days=1)

    return {
        "games_today": games_today,
        "puzzles_today": puzzles_today,
        "lessons_today": lessons_today,
        "activity_days": activity_days,
        "streak": streak,
    }


async def _claimed_codes(db: AsyncSession, user_id: int, today: date) -> set[str]:
    """Коды квестов, награда за которые уже получена в текущем периоде."""
    ref_by_code = {code: quest_claim_ref(code, today) for code in ALL_QUEST_CODES}
    code_by_reason = {quest_reason(code): code for code in ALL_QUEST_CODES}

    rows = await db.execute(
        select(GigacoinEvent.reason, GigacoinEvent.ref).where(
            GigacoinEvent.user_id == user_id,
            GigacoinEvent.reason.in_(tuple(code_by_reason)),
            GigacoinEvent.ref.in_(tuple(ref_by_code.values())),
        )
    )
    claimed: set[str] = set()
    for reason, ref in rows.all():
        code = code_by_reason.get(reason)
        if code is not None and ref == ref_by_code[code]:
            claimed.add(code)
    return claimed


@router.get("/today", response_model=dict)
async def get_quests_today(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Вернуть квесты на сегодня и текущую серию дней.

    Считает:
      • games_today    — партии, созданные сегодня
      • puzzles_today  — пазлы, решенные без подсказки сегодня
      • lessons_today  — задания уроков, решенные сегодня
      • activity_days  — дней активности в последнюю неделю
      • streak         — текущая серия дней (по UserActivityDay)

    Возвращает {date, quests, streak}. У каждого квеста есть reward (сколько
    GigaCoin дадут за claim) и claimed (награда за период уже получена).
    """
    today = local_today()
    stats = await _collect_stats(db, current_user.id, today)
    claimed = await _claimed_codes(db, current_user.id, today)
    quests = build_quests(**stats, claimed_codes=claimed)

    return {
        "date": today.isoformat(),
        "quests": quests,
        "streak": stats["streak"],
    }


@router.post("/claim", response_model=dict)
async def claim_quest_reward(
    payload: QuestClaimRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Начислить GigaCoin за выполненный квест.

    Идемпотентно: повторный claim возвращает claimed=true (награда за период
    уже получена), credited=false, already_claimed=true и 0 монет.
    Награда за квест идёт поверх дневного лимита (exempt_daily_cap), как
    бонус за серию: иначе выполненный квест мог бы остаться без награды.

    Поле claimed здесь значит то же, что и в GET /today — «награда за период
    получена»; credited — «начислено именно этим запросом».
    """
    code = payload.code.strip()
    if code not in ALL_QUEST_CODES:
        raise HTTPException(status_code=404, detail="Неизвестный квест")

    today = local_today()
    stats = await _collect_stats(db, current_user.id, today)
    claimed = await _claimed_codes(db, current_user.id, today)
    quests = build_quests(**stats, claimed_codes=claimed)
    quest = next(q for q in quests if q["code"] == code)

    if quest["claimed"]:
        return {
            "ok": True,
            "code": code,
            "claimed": True,
            "credited": False,
            "already_claimed": True,
            "amount": 0,
            "streak_bonus": 0,
            "gigacoins_earned": 0,
            "gigacoins_balance": int(current_user.gigacoins or 0),
            "streak": stats["streak"],
        }

    if not quest["done"]:
        raise HTTPException(status_code=409, detail="Квест ещё не выполнен")

    reason = quest_reason(code)
    ref = quest_claim_ref(code, today)
    total_earned = await award_gigacoins(
        db,
        current_user,
        reason,
        ref,
        int(quest["reward"]),
        exempt_daily_cap=True,
    )

    # award_gigacoins возвращает credited + streak_bonus одной суммой.
    # Свою запись читаем из журнала. Если параллельный claim успел раньше
    # (на PostgreSQL его сериализует FOR UPDATE, дубль гасит уникальный
    # индекс), total_earned == 0 и начислять нечего.
    credited = 0
    if total_earned > 0:
        credited = int(
            await db.scalar(
                select(GigacoinEvent.amount).where(
                    GigacoinEvent.user_id == current_user.id,
                    GigacoinEvent.reason == reason,
                    GigacoinEvent.ref == ref,
                )
            )
            or 0
        )
    await db.commit()

    return {
        "ok": True,
        "code": code,
        "claimed": True,
        "credited": credited > 0,
        "already_claimed": credited == 0,
        "amount": credited,
        "streak_bonus": max(0, total_earned - credited),
        "gigacoins_earned": total_earned,
        "gigacoins_balance": int(current_user.gigacoins or 0),
        "streak": stats["streak"],
    }
