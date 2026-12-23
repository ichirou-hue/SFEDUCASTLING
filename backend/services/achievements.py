"""Система достижений — декларативный каталог и оценка прогресса.

ACHIEVEMENTS — список словарей {code, title, description, category, tier,
icon, progress_key, target}. У каждого достижения есть счётчик прогресса
(``progress_key`` — ключ из ``collect_stats``) и цель ``target``:
достижение открыто, когда счётчик >= цели.

evaluate(stats) -> list[str] возвращает коды newly-earned achievements
без обращения к БД.
collect_stats(db, user_id) -> dict считает статистику из БД через select/count.
"""

from datetime import date, timedelta
from typing import Any, Dict, Iterable, List

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.game import Game
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.user_activity_day import UserActivityDay

# Категории каталога (порядок важен для отображения на фронтенде).
CATEGORIES = ("games", "puzzles", "learning", "activity")
# Тиры (редкость) достижений.
TIERS = ("bronze", "silver", "gold")

# Числовые счётчики, которые умеет считать collect_stats.
MAIA_MILESTONES = {
    "first_game": ("Первая партия", "Завершите партию с Maia до мата или ничьей", "flag", 10),
    "first_mate": ("Первый мат", "Поставьте мат Maia без лишних подсказок", "crown", 25),
    "first_loss": ("Первое поражение", "Получите мат от Maia и попробуйте ещё раз", "knight", 5),
}


STAT_KEYS = (
    *MAIA_MILESTONES,
    "wins",
    "games",
    "maia_best",
    "solved_puzzles",
    "training_solved",
    "days_active",
    "activity_streak",
)


# ── Декларативный каталог достижений ──────────────────────────────────────
ACHIEVEMENTS: List[Dict[str, Any]] = [
    # --- Партии ---
    *(
        dict(code=code, title=title, description=description, category="games",
             tier="silver" if code == "first_mate" else "bronze", icon=icon,
             progress_key=code, target=1, reward=reward)
        for code, (title, description, icon, reward) in MAIA_MILESTONES.items()
    ),
    {
        "code": "first_win",
        "title": "Первая победа",
        "description": "Одержать первую победу в партии",
        "category": "games",
        "tier": "bronze",
        "icon": "flag",
        "progress_key": "wins",
        "target": 1,
    },
    {
        "code": "ten_wins",
        "title": "Десятка",
        "description": "Одержать 10 побед",
        "category": "games",
        "tier": "silver",
        "icon": "medal",
        "progress_key": "wins",
        "target": 10,
    },
    {
        "code": "fifty_wins",
        "title": "Полсотни",
        "description": "Одержать 50 побед",
        "category": "games",
        "tier": "gold",
        "icon": "trophy",
        "progress_key": "wins",
        "target": 50,
    },
    {
        "code": "hundred_wins",
        "title": "Центурион",
        "description": "Одержать 100 побед",
        "category": "games",
        "tier": "gold",
        "icon": "crown",
        "progress_key": "wins",
        "target": 100,
    },
    {
        "code": "hundred_games",
        "title": "Сотня партий",
        "description": "Сыграть 100 партий",
        "category": "games",
        "tier": "silver",
        "icon": "knight",
        "progress_key": "games",
        "target": 100,
    },
    {
        "code": "marathon",
        "title": "Марафонец",
        "description": "Сыграть 500 партий",
        "category": "games",
        "tier": "gold",
        "icon": "hourglass",
        "progress_key": "games",
        "target": 500,
    },
    {
        "code": "clean_maia_1200",
        "title": "Чистая победа над Maia 1200",
        "description": "Победить Maia 1200, использовав не более 3 подсказок",
        "category": "games",
        "tier": "gold",
        "icon": "shield",
        "progress_key": "maia_best",
        "target": 1200,
    },
    # --- Тактика ---
    {
        "code": "puzzle_10",
        "title": "Новичок тактики",
        "description": "Решить 10 тактических пазлов",
        "category": "puzzles",
        "tier": "bronze",
        "icon": "target",
        "progress_key": "solved_puzzles",
        "target": 10,
    },
    {
        "code": "puzzle_50",
        "title": "Тактик",
        "description": "Решить 50 тактических пазлов",
        "category": "puzzles",
        "tier": "silver",
        "icon": "bolt",
        "progress_key": "solved_puzzles",
        "target": 50,
    },
    {
        "code": "puzzle_100",
        "title": "Гроссмейстер тактики",
        "description": "Решить 100 тактических пазлов",
        "category": "puzzles",
        "tier": "gold",
        "icon": "star",
        "progress_key": "solved_puzzles",
        "target": 100,
    },
    # --- Обучение ---
    {
        "code": "training_10",
        "title": "Первые шаги",
        "description": "Выполнить 10 учебных заданий",
        "category": "learning",
        "tier": "bronze",
        "icon": "book",
        "progress_key": "training_solved",
        "target": 10,
    },
    {
        "code": "module_master",
        "title": "Мастер модуля",
        "description": "Выполнить 50 учебных заданий",
        "category": "learning",
        "tier": "silver",
        "icon": "graduation",
        "progress_key": "training_solved",
        "target": 50,
    },
    {
        "code": "training_100",
        "title": "Знаток курса",
        "description": "Выполнить 100 учебных заданий",
        "category": "learning",
        "tier": "gold",
        "icon": "scroll",
        "progress_key": "training_solved",
        "target": 100,
    },
    # --- Постоянство ---
    {
        "code": "veteran",
        "title": "Ветеран",
        "description": "Заходить в приложение 7 разных дней",
        "category": "activity",
        "tier": "bronze",
        "icon": "calendar",
        "progress_key": "days_active",
        "target": 7,
    },
    {
        "code": "days_active_30",
        "title": "Постоянство",
        "description": "Заходить в приложение 30 разных дней",
        "category": "activity",
        "tier": "silver",
        "icon": "calendar",
        "progress_key": "days_active",
        "target": 30,
    },
    {
        "code": "puzzle_streak_7",
        "title": "Неделя без пропусков",
        "description": "Заходить в приложение 7 дней подряд",
        "category": "activity",
        "tier": "silver",
        "icon": "flame",
        "progress_key": "activity_streak",
        "target": 7,
    },
    {
        "code": "streak_30",
        "title": "Месяц без пропусков",
        "description": "Заходить в приложение 30 дней подряд",
        "category": "activity",
        "tier": "gold",
        "icon": "flame",
        "progress_key": "activity_streak",
        "target": 30,
    },
]


def _parse_stats(raw: Dict[str, Any]) -> Dict[str, int]:
    """Normalize raw counters into a flat numeric stats dict."""
    return {key: int(raw.get(key, 0) or 0) for key in STAT_KEYS}


def achievement_progress(ach: Dict[str, Any], stats: Dict[str, Any]) -> int:
    """Текущий прогресс по достижению, ограниченный целью."""
    value = int(stats.get(ach["progress_key"], 0) or 0)
    target = int(ach["target"])
    return max(0, min(value, target))


def evaluate(stats: Dict[str, Any]) -> List[str]:
    """Return codes of newly-earned achievements for the given stats.

    Does NOT touch the DB. Called each request; the router will filter
    out codes already stored for the user.
    """
    norm = _parse_stats(stats)
    return [
        ach["code"]
        for ach in ACHIEVEMENTS
        if norm[ach["progress_key"]] >= int(ach["target"])
    ]


# ── Чистые помощники ──────────────────────────────────────────────────────


def longest_consecutive_streak(dates: Iterable[date]) -> int:
    """Самая длинная серия идущих подряд календарных дней.

    Даты могут повторяться и идти в любом порядке — дубли и порядок
    нормализуются. Пустой ввод даёт 0.
    """
    ordered = sorted(set(dates))
    best = 0
    current = 0
    previous: date | None = None
    for day in ordered:
        if previous is not None and (day - previous) == timedelta(days=1):
            current += 1
        else:
            current = 1
        best = max(best, current)
        previous = day
    return best


# ── SQL-предикаты ─────────────────────────────────────────────────────────


def _bot_games(user_id: int):
    """Партии пользователя против бота (не PvP)."""
    return and_(Game.user_id == user_id, Game.engine != "pvp")


def _bot_win():
    """Партия против бота, где игрок («player») победил."""
    return or_(
        and_(Game.white == "player", Game.result == "1-0"),
        and_(Game.black == "player", Game.result == "0-1"),
    )


def _pvp_side(user_id: int, side: str):
    return Game.meta[f"{side}_user_id"].as_integer() == user_id


def _pvp_participant(user_id: int):
    return and_(
        Game.engine == "pvp",
        or_(_pvp_side(user_id, "white"), _pvp_side(user_id, "black")),
    )


def _pvp_win(user_id: int):
    return and_(
        Game.engine == "pvp",
        or_(
            and_(_pvp_side(user_id, "white"), Game.result == "1-0"),
            and_(_pvp_side(user_id, "black"), Game.result == "0-1"),
        ),
    )


def _all_games(user_id: int):
    """Все завершённые партии пользователя: с ботом и PvP."""
    return or_(_bot_games(user_id), _pvp_participant(user_id))


def _all_wins(user_id: int):
    """Все победы пользователя: с ботом и PvP."""
    return or_(and_(_bot_games(user_id), _bot_win()), _pvp_win(user_id))


def played_game(user_id: int, *, wins: bool = False):
    """Завершённые партии пользователя (с Maia и PvP), с любой стороны.

    Используется статистикой профиля и метриками навыков: учитываются
    только партии с результатом и только «свои» движки (maia3, pvp);
    импортированные архивы и незавершённые партии в статистику не идут.
    """
    sides = []
    for side, result in (("white", "1-0"), ("black", "0-1")):
        participant = or_(
            and_(Game.engine == "maia3", Game.user_id == user_id, getattr(Game, side) == "player"),
            and_(Game.engine == "pvp", Game.meta[f"{side}_user_id"].as_integer() == user_id),
        )
        sides.append(and_(participant, Game.result == result) if wins else participant)
    return and_(Game.result.in_(("1-0", "0-1", "1/2-1/2")), or_(*sides))


# ── Сбор статистики из БД ─────────────────────────────────────────────────


async def _count_games_user(db: AsyncSession, user_id: int) -> int:
    result = await db.scalar(select(func.count(Game.id)).where(_all_games(user_id)))
    return int(result or 0)


async def _count_wins_user(db: AsyncSession, user_id: int) -> int:
    result = await db.scalar(select(func.count(Game.id)).where(_all_wins(user_id)))
    return int(result or 0)


async def _max_clean_maia_elo(db: AsyncSession, user_id: int) -> int:
    """Максимальный Elo соперника среди чистых побед (0, если побед нет)."""
    result = await db.scalar(
        select(func.max(Game.elo)).where(
            _bot_games(user_id),
            _bot_win(),
            Game.hints_used <= 3,
        )
    )
    return int(result or 0)


async def _count_puzzles_solved(db: AsyncSession, user_id: int) -> int:
    """Число уникальных пазлов, решённых верно (повторы не считаются)."""
    result = await db.scalar(
        select(func.count(func.distinct(PuzzleAttempt.puzzle_id))).where(
            PuzzleAttempt.user_id == user_id,
            PuzzleAttempt.correct == True,  # noqa: E712
        )
    )
    return int(result or 0)


async def _count_training_solved(db: AsyncSession, user_id: int) -> int:
    """Число уникальных учебных заданий, решённых верно."""
    result = await db.scalar(
        select(func.count(func.distinct(TrainingAttempt.task_id))).where(
            TrainingAttempt.user_id == user_id,
            TrainingAttempt.correct == True,  # noqa: E712
        )
    )
    return int(result or 0)


async def _activity_dates(db: AsyncSession, user_id: int) -> List[date]:
    result = await db.scalars(
        select(UserActivityDay.activity_date).where(
            UserActivityDay.user_id == user_id
        )
    )
    return list(result.all())


async def collect_stats(db: AsyncSession, user_id: int) -> Dict[str, Any]:
    """Compute all counters for a user via select/count and return dict.

    Ключи совпадают с ``progress_key`` в каталоге ACHIEVEMENTS.
    """
    milestones = set((await db.scalars(select(GigacoinEvent.ref).where(
        GigacoinEvent.user_id == user_id, GigacoinEvent.reason == "achievement",
        GigacoinEvent.ref.in_(tuple(MAIA_MILESTONES)),
    ))).all())
    wins = await _count_wins_user(db, user_id)
    games = await _count_games_user(db, user_id)
    maia_best = await _max_clean_maia_elo(db, user_id)
    solved_puzzles = await _count_puzzles_solved(db, user_id)
    training_solved = await _count_training_solved(db, user_id)
    activity_dates = await _activity_dates(db, user_id)

    return {
        **{code: int(code in milestones) for code in MAIA_MILESTONES},
        "wins": wins,
        "games": games,
        "maia_best": maia_best,
        "solved_puzzles": solved_puzzles,
        "training_solved": training_solved,
        "days_active": len(set(activity_dates)),
        "activity_streak": longest_consecutive_streak(activity_dates),
    }
