"""Система достижений — декларативный каталог и оценка прогресса.

ACHIEVEMENTS — список словарей {code, title, description, check}.
evaluate(stats) -> list[str] возвращает коды newly-earned achievements
без обращения к БД.
collect_stats(db, user_id) -> dict считает статистику из БД через select/count.
"""

from typing import Any, Dict, List

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.user_activity_day import UserActivityDay


# ── Декларативный каталог достижений ──────────────────────────────────────
ACHIEVEMENTS: List[Dict[str, Any]] = [
    {
        "code": "first_win",
        "title": "First Win",
        "description": "Ваша первая победа в любой партии",
        "check": lambda s: s["wins"] >= 1,
    },
    {
        "code": "ten_wins",
        "title": "Ten Wins",
        "description": "10 побед в партиях",
        "check": lambda s: s["wins"] >= 10,
    },
    {
        "code": "hundred_games",
        "title": "Hundred Games",
        "description": "100 сыгранных партий",
        "check": lambda s: s["games"] >= 100,
    },
    {
        "code": "puzzle_10",
        "title": "Puzzle Rookie",
        "description": "10 решённых тактических пазлов",
        "check": lambda s: s["solved_puzzles"] >= 10,
    },
    {
        "code": "puzzle_streak_7",
        "title": "Seven-Day Streak",
        "description": "Серия из 7 дней подряд заходили в приложение",
        "check": lambda s: s["puzzle_streak"] >= 7,
    },
    {
        "code": "clean_maia_1200",
        "title": "Clean 1200",
        "description": "Чистая победа над Maia (hints_used <= 3) и Elo >= 1200",
        "check": lambda s: s["clean_maia_wins"] >= 1 and s.get("maia_best", 0) >= 1200,
    },
    {
        "code": "module_master",
        "title": "Module Master",
        "description": "Решено >= 50 учебных заданий",
        "check": lambda s: s["training_solved"] >= 50,
    },
    {
        "code": "veteran",
        "title": "Veteran",
        "description": "7 дней активности в приложении",
        "check": lambda s: s["days_active"] >= 7,
    },
]


def _parse_stats(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize raw counters from DB into flat numeric stats dict."""
    out: Dict[str, Any] = {
        "wins": int(raw.get("wins", 0) or 0),
        "games": int(raw.get("games", 0) or 0),
        "solved_puzzles": int(raw.get("solved_puzzles", 0) or 0),
        "puzzle_streak": int(raw.get("puzzle_streak", 0) or 0),
        "clean_maia_wins": int(raw.get("clean_maia_wins", 0) or 0),
        "training_solved": int(raw.get("training_solved", 0) or 0),
        "days_active": int(raw.get("days_active", 0) or 0),
    }
    out["maia_best"] = int(raw.get("maia_best", 0) or 0)
    return out


def evaluate(stats: Dict[str, Any]) -> List[str]:
    """Return codes of newly-earned achievements for the given stats.

    Does NOT touch the DB. Called each request; the router will filter
    out codes already stored for the user.
    """
    norm = _parse_stats(stats)
    newly: List[str] = []
    seen: set = set()
    for ach in ACHIEVEMENTS:
        code = ach["code"]
        if code in seen:
            continue
        seen.add(code)
        if ach["check"](norm):
            newly.append(code)
    return newly


# ── Сбор статистики из БД ─────────────────────────────────────────────────


async def _count_games_user(db: AsyncSession, user_id: int) -> int:
    """Total games for user. PvP games (engine='pvp') count as games,
    but not toward clean_maia_wins."""
    result = await db.scalar(
        select(func.count(Game.id)).where(Game.user_id == user_id)
    )
    return int(result or 0)


async def _count_wins_user(db: AsyncSession, user_id: int) -> int:
    """User wins. PvP games count toward wins but NOT toward clean_maia_wins."""
    result = await db.scalar(
        select(func.count(Game.id)).where(
            Game.user_id == user_id,
            Game.result == "win",
        )
    )
    return int(result or 0)


async def _count_clean_maia_wins(db: AsyncSession, user_id: int) -> int:
    """Wins over Maia with hints_used <= 3.

    engine='pvp' goes into games but NOT into clean_maia_wins.
    """
    result = await db.scalar(
        select(func.count(Game.id))
        .where(
            Game.user_id == user_id,
            Game.result == "win",
            Game.engine != "pvp",
            Game.hints_used <= 3,
        )
    )
    return int(result or 0)


async def _count_clean_maia_wins_1200(db: AsyncSession, user_id: int) -> int:
    """Wins over Maia with hints_used <= 3 and elo >= 1200."""
    result = await db.scalar(
        select(func.count(Game.id))
        .where(
            Game.user_id == user_id,
            Game.result == "win",
            Game.engine != "pvp",
            Game.hints_used <= 3,
            Game.elo >= 1200,
        )
    )
    return int(result or 0)


async def _count_puzzle_attempts_solved(db: AsyncSession, user_id: int) -> int:
    result = await db.scalar(
        select(func.count(PuzzleAttempt.id)).where(
            PuzzleAttempt.user_id == user_id,
            PuzzleAttempt.correct == True,
        )
    )
    return int(result or 0)


async def _count_puzzle_streak(db: AsyncSession, user_id: int) -> int:
    """Count of activity days used for the streak metric."""
    result = await db.scalar(
        select(func.count(UserActivityDay.activity_date))
        .where(UserActivityDay.user_id == user_id)
    )
    return int(result or 0)


async def _count_training_solved(db: AsyncSession, user_id: int) -> int:
    result = await db.scalar(
        select(func.count(TrainingAttempt.id)).where(
            TrainingAttempt.user_id == user_id,
            TrainingAttempt.correct == True,
        )
    )
    return int(result or 0)


async def collect_stats(db: AsyncSession, user_id: int) -> Dict[str, Any]:
    """Compute all counters for a user via select/count and return dict.

    Stats keys match the lambda args used in ACHIEVEMENTS checks.
    """
    wins = await _count_wins_user(db, user_id)
    games = await _count_games_user(db, user_id)
    solved_puzzles = await _count_puzzle_attempts_solved(db, user_id)
    puzzle_streak = await _count_puzzle_streak(db, user_id)
    clean_maia_wins = await _count_clean_maia_wins(db, user_id)
    training_solved = await _count_training_solved(db, user_id)

    # days_active: count distinct activity dates
    result = await db.scalar(
        select(func.count(func.distinct(UserActivityDay.activity_date)))
        .where(UserActivityDay.user_id == user_id)
    )
    days_active = int(result or 0)

    # best Maia elo among clean wins (used by clean_maia_1200 check)
    maia_best = await _count_clean_maia_wins_1200(db, user_id)
    maia_best = 1200 if maia_best > 0 else 0

    return {
        "wins": wins,
        "games": games,
        "solved_puzzles": solved_puzzles,
        "puzzle_streak": puzzle_streak,
        "clean_maia_wins": clean_maia_wins,
        "training_solved": training_solved,
        "days_active": days_active,
        "maia_best": maia_best,
    }
