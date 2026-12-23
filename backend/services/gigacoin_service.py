"""Серверные награды GigaChess: дневные лимиты, баланс и серии активности."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.gigacoin_event import GigacoinEvent
from backend.models.user import User
from backend.services.quests import QUEST_REASONS

MOSCOW_TZ = timezone(timedelta(hours=3), name="MSK")
DAILY_CAP = 50
PUZZLE_DAILY_CAP = 30
PUZZLE_COINS = ((1200, 1), (1800, 2), (10_001, 3))
TRAINING_FIRST_CORRECT = 3
TRAINING_REPEAT = 1
ONBOARDING_REWARD = 5
LEVEL_TEST_REWARD = 10
# Уровни Maia3, которые предлагает интерфейс: 800, 900, ..., 2600
# (frontend/src/components/MaiaLevelProgress.jsx, MAIA_LEVELS). Таблицы
# наград и штрафов должны покрывать ВСЕ эти уровни: раньше в них были
# только значения от 1100 до 2600 с шагом 200, поэтому победа на 800, 900,
# 1000, 1200, 1400, 1600, 1800, 2000, 2100, 2300, 2400 и 2500 не приносила
# ничего, а поражение на этих уровнях не списывало монеты.
MAIA_WIN_COINS = {
    800: 1,
    900: 1,
    1000: 2,
    1100: 2,
    1200: 3,
    1300: 3,
    1400: 4,
    1500: 4,
    1600: 5,
    1700: 5,
    1800: 6,
    1900: 7,
    2000: 8,
    2100: 9,
    2200: 10,
    2300: 11,
    2400: 12,
    2500: 13,
    2600: 14,
}
MAIA_DRAW_COINS = 1
MAIA_LOSS_COINS = {
    800: 4,
    900: 4,
    1000: 3,
    1100: 3,
    1200: 3,
    1300: 3,
    1400: 2,
    1500: 2,
    1600: 2,
    1700: 2,
    1800: 1,
    1900: 1,
    2000: 1,
    2100: 1,
    2200: 1,
    2300: 1,
    2400: 1,
    2500: 1,
    2600: 1,
}
MAIA_DAILY_LOSS_CAP = 10
MAIA_FAIR_GAP = 100
ACTIVE_STREAK_BONUS = 10
STREAK_CAP_EXEMPT = True
PUZZLE_STREAK_REWARDS = {5: 3, 10: 5, 20: 10, 30: 15}

# Ежедневная цель: либо одно правильно выполненное задание курса,
# либо три РАЗНЫХ правильно решённых пазла за местный календарный день.
DAILY_GOAL_REWARD = 5
DAILY_GOAL_PUZZLES = 3

# Полный учебный модуль оплачивается один раз благодаря уникальному
# (user_id, reason, ref) в gigacoin_events.
MODULE_COMPLETE_REWARD = 10

# Первое прохождение каждого уровня Maia 800..2600 даёт отдельный
# одноразовый бонус. Обычная награда за отдельные честные победы
# MAIA_WIN_COINS остаётся без изменений.
MAIA_LEVEL_CLEAR_REWARD = 5
MAIA_LEVEL_MIN = 800
MAIA_LEVEL_MAX = 2600
MAIA_LEVEL_STEP = 100


def maia_level_clear_reward(rating: int | None) -> int:
    value = int(rating or 0)
    if (
        MAIA_LEVEL_MIN <= value <= MAIA_LEVEL_MAX
        and (value - MAIA_LEVEL_MIN) % MAIA_LEVEL_STEP == 0
    ):
        return MAIA_LEVEL_CLEAR_REWARD
    return 0


def puzzle_reward(rating: int | None) -> int:
    value = max(0, int(rating or 0))
    if value < PUZZLE_COINS[0][0]:
        return 1
    if value < PUZZLE_COINS[1][0]:
        return 2
    return 3


def maia_win_reward(rating: int | None) -> int:
    """Reward for a configured Maia level; Stockfish's 3600 is excluded."""
    return MAIA_WIN_COINS.get(int(rating or 0), 0)


def maia_loss_penalty(rating: int | None) -> int:
    """Сколько монет списывается за поражение на уровне Maia.

    Ноль означает, что уровень не из набора Maia: такой результат не
    наказывается (и не награждается).
    """
    return MAIA_LOSS_COINS.get(int(rating or 0), 0)


def training_solve_reward(
    solved_dates: list[date] | tuple[date, ...],
    today: date,
) -> tuple[str, int] | None:
    """Причина и сумма награды за верное решение задания курса.

    Первое решение задачи даёт ``TRAINING_FIRST_CORRECT``. Возврат к уже
    решённой задаче оплачивается только если прошлое решение было в другой
    день: иначе достаточно решить задачу, уйти на следующую и вернуться,
    чтобы получать монеты повторно (``TRAINING_REPEAT`` раз в день).

    ``None`` - награда не положена.
    """
    if not solved_dates:
        return "training_first", TRAINING_FIRST_CORRECT
    if max(solved_dates) < today:
        return "training_repeat", TRAINING_REPEAT
    return None


def moscow_today(now: datetime | None = None) -> date:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(MOSCOW_TZ).date()


def _utc_bounds(now: datetime) -> tuple[datetime, datetime, date]:
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    today = now.astimezone(MOSCOW_TZ).date()
    start_local = datetime.combine(today, time.min, tzinfo=MOSCOW_TZ)
    start = start_local.astimezone(timezone.utc)
    return start, start + timedelta(days=1), today


async def _earned_between(db: AsyncSession, user_id: int, start: datetime, end: datetime) -> int:
    # Обычные награды пазлов идут отдельным дневным бюджетом
    # (PUZZLE_DAILY_CAP), поэтому общий лимит их не учитывает.
    # Награды за квесты выдаются поверх дневного лимита — они тоже
    # не должны уменьшать, сколько ещё можно заработать за день.
    return int(await db.scalar(
        select(func.coalesce(func.sum(GigacoinEvent.amount), 0)).where(
            GigacoinEvent.user_id == user_id,
            GigacoinEvent.created_at >= start,
            GigacoinEvent.created_at < end,
            GigacoinEvent.amount > 0,
            GigacoinEvent.reason.not_in(("active_streak", "shop_purchase", "puzzle", *QUEST_REASONS)),
        )
    ) or 0)


async def _active_streak(db: AsyncSession, user_id: int, today: date) -> int:
    start = datetime.combine(today - timedelta(days=370), time.min, tzinfo=MOSCOW_TZ).astimezone(timezone.utc)
    end = datetime.combine(today, time.min, tzinfo=MOSCOW_TZ).astimezone(timezone.utc)
    timestamps = (await db.scalars(
        select(GigacoinEvent.created_at).where(
            GigacoinEvent.user_id == user_id,
            GigacoinEvent.created_at >= start,
            GigacoinEvent.created_at < end,
            or_(GigacoinEvent.amount > 0, GigacoinEvent.reason == "activity_day"),
        )
    )).all()
    active_days = {value.replace(tzinfo=timezone.utc).astimezone(MOSCOW_TZ).date() for value in timestamps}
    streak = 0
    cursor = today - timedelta(days=1)
    while cursor in active_days:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


async def active_day_streak(
    db: AsyncSession, user_id: int, now: datetime | None = None,
) -> int:
    """Current daily activity chain, including today when already active."""
    now = now or datetime.now(timezone.utc)
    start, end, today = _utc_bounds(now)
    previous = await _active_streak(db, user_id, today)
    today_active = await db.scalar(select(GigacoinEvent.id).where(
        GigacoinEvent.user_id == user_id,
        GigacoinEvent.created_at >= start,
        GigacoinEvent.created_at < end,
        or_(GigacoinEvent.amount > 0, GigacoinEvent.reason == "activity_day"),
    ).limit(1))
    return previous + 1 if today_active is not None else previous


async def _record_activity_day(
    db: AsyncSession, user_id: int, today: date, now: datetime,
) -> bool:
    """Persist meaningful learning activity once per Moscow calendar day."""
    ref = today.isoformat()
    exists = await db.scalar(select(GigacoinEvent.id).where(
        GigacoinEvent.user_id == user_id,
        GigacoinEvent.reason == "activity_day",
        GigacoinEvent.ref == ref,
    ).limit(1))
    if exists is not None:
        return False
    db.add(GigacoinEvent(
        user_id=user_id, reason="activity_day", ref=ref, amount=0, created_at=now,
    ))
    await db.flush()
    return True


async def charge_maia_loss(db: AsyncSession, user: User, ref: str, amount: int) -> int:
    """Charge a verified Maia loss once, limited by today's losses and balance."""
    now = datetime.now(timezone.utc)
    start, end, _ = _utc_bounds(now)
    await db.scalar(select(User.id).where(User.id == user.id).with_for_update())
    existing = await db.scalar(select(GigacoinEvent.id).where(
        GigacoinEvent.user_id == user.id,
        GigacoinEvent.reason == "maia_loss",
        GigacoinEvent.ref == ref,
    ).limit(1))
    if existing is not None:
        return 0
    lost_today = int(await db.scalar(select(func.coalesce(func.sum(-GigacoinEvent.amount), 0)).where(
        GigacoinEvent.user_id == user.id,
        GigacoinEvent.reason == "maia_loss",
        GigacoinEvent.created_at >= start,
        GigacoinEvent.created_at < end,
    )) or 0)
    charged = min(max(0, int(amount)), max(0, MAIA_DAILY_LOSS_CAP - lost_today), max(0, int(user.gigacoins or 0)))
    db.add(GigacoinEvent(user_id=user.id, reason="maia_loss", ref=ref[:128], amount=-charged, created_at=now))
    user.gigacoins = max(0, int(user.gigacoins or 0) - charged)
    await db.flush()
    return charged

async def daily_learning_goal_status(
    db: AsyncSession,
    user_id: int,
    *,
    now: datetime | None = None,
) -> dict:
    """Статус учебного дейлика на текущий местный день.

    Выполнение:
    - хотя бы одно ПРАВИЛЬНО выполненное задание курса; ИЛИ
    - не меньше DAILY_GOAL_PUZZLES разных правильно решённых пазлов.

    Простой вход, неверное задание и повторы одного пазла цель не закрывают.
    """
    from backend.models.puzzle_attempt import PuzzleAttempt
    from backend.models.training_attempt import TrainingAttempt

    now = now or datetime.now(timezone.utc)
    start, end, today = _utc_bounds(now)

    # training_attempts/puzzle_attempts исторически созданы как
    # TIMESTAMP WITHOUT TIME ZONE. asyncpg не позволяет сравнивать их
    # с aware datetime, поэтому границы UTC переводим в naive-форму
    # только для этих двух старых таблиц.
    activity_start = start.replace(tzinfo=None)
    activity_end = end.replace(tzinfo=None)

    training_done = await db.scalar(
        select(TrainingAttempt.id)
        .where(
            TrainingAttempt.user_id == user_id,
            TrainingAttempt.correct.is_(True),
            TrainingAttempt.created_at >= activity_start,
            TrainingAttempt.created_at < activity_end,
        )
        .limit(1)
    ) is not None

    solved_puzzles = int(
        await db.scalar(
            select(func.count(func.distinct(PuzzleAttempt.puzzle_id))).where(
                PuzzleAttempt.user_id == user_id,
                PuzzleAttempt.correct.is_(True),
                PuzzleAttempt.created_at >= activity_start,
                PuzzleAttempt.created_at < activity_end,
            )
        )
        or 0
    )

    claimed = await db.scalar(
        select(GigacoinEvent.id)
        .where(
            GigacoinEvent.user_id == user_id,
            GigacoinEvent.reason == "daily_goal",
            GigacoinEvent.ref == today.isoformat(),
        )
        .limit(1)
    ) is not None

    return {
        "date": today.isoformat(),
        "reward": DAILY_GOAL_REWARD,
        "required_puzzles": DAILY_GOAL_PUZZLES,
        "solved_puzzles": solved_puzzles,
        "training_completed": training_done,
        "completed": training_done or solved_puzzles >= DAILY_GOAL_PUZZLES,
        "claimed": claimed,
    }


async def award_daily_learning_goal(
    db: AsyncSession,
    user: User,
    *,
    now: datetime | None = None,
) -> int:
    """Начислить награду за дейлик, если его условие уже выполнено."""
    status = await daily_learning_goal_status(db, user.id, now=now)
    if not status["completed"]:
        return 0
    return await award_gigacoins(
        db,
        user,
        "daily_goal",
        status["date"],
        DAILY_GOAL_REWARD,
        now=now,
    )


async def award_gigacoins(
    db: AsyncSession,
    user: User,
    reason: str,
    ref: str,
    amount: int,
    *,
    now: datetime | None = None,
    exempt_daily_cap: bool = False,
    check_streak: bool = True,
) -> int:
    """Award once per (user, reason, ref); returns the actual credited amount."""
    now = now or datetime.now(timezone.utc)
    await db.scalar(select(User.id).where(User.id == user.id).with_for_update())
    start, end, today = _utc_bounds(now)
    is_new_activity_day = await _record_activity_day(db, user.id, today, now)
    existing = await db.scalar(select(GigacoinEvent.id).where(
        GigacoinEvent.user_id == user.id,
        GigacoinEvent.reason == reason,
        GigacoinEvent.ref == ref,
    ).limit(1))
    requested = max(0, int(amount))
    credited = 0 if existing is not None else requested
    if credited and not exempt_daily_cap:
        if reason == "puzzle":
            # У обычных наград за пазлы свой дневной лимит. Общий лимит
            # на них не распространяется: иначе после курса или партий
            # пазлы переставали бы приносить монеты задолго до своего
            # собственного потолка.
            puzzle_earned = int(await db.scalar(select(func.coalesce(func.sum(GigacoinEvent.amount), 0)).where(
                GigacoinEvent.user_id == user.id,
                GigacoinEvent.reason == "puzzle",
                GigacoinEvent.created_at >= start,
                GigacoinEvent.created_at < end,
                GigacoinEvent.amount > 0,
            )) or 0)
            credited = min(requested, max(0, PUZZLE_DAILY_CAP - puzzle_earned))
        else:
            credited = min(requested, max(0, DAILY_CAP - await _earned_between(db, user.id, start, end)))

    if existing is None:
        db.add(GigacoinEvent(user_id=user.id, reason=reason, ref=str(ref)[:128], amount=credited, created_at=now))
        user.gigacoins = max(0, int(user.gigacoins or 0)) + credited
        await db.flush()

    # Бонус за каждые 7 подряд активных дней. Учебное действие засчитывается,
    # даже если дневной лимит обычных монет уже достигнут.
    streak_bonus = 0
    if is_new_activity_day and check_streak:
        streak = await _active_streak(db, user.id, today)
        if streak and streak % 7 == 6:
            streak_bonus = await award_gigacoins(
                db, user, "active_streak", today.isoformat(), ACTIVE_STREAK_BONUS,
                now=now, exempt_daily_cap=STREAK_CAP_EXEMPT, check_streak=False,
            )
    return credited + streak_bonus
