"""Pure quest builder — независимый от БД расчёт прогресса квестов.

Формат записи: {code, title, description, period, target, progress, done,
reward, reward_hint, claimed}.
Прогресс никогда не превышает target, done = progress >= target.
reward — сколько GigaCoin начислит POST /api/quests/claim за выполненный
квест; сам builder монеты не начисляет. reward_hint — та же награда
строкой для совместимости со старыми клиентами.
claimed — награда за текущий период (день или ISO-неделя) уже получена.

Доступные ежедневные квесты:
  • play_game      — сыграть 1 партию (+2 GigaCoin)
  • solve_puzzles  — решить 3 пазла без подсказки (+3 GigaCoin)
  • do_lesson      — решить 1 задание урока (+2 GigaCoin)

Недельный квест:
  • active_week    — 7 дней активности за последнюю неделю (+10 GigaCoin)
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import date

# (code, title, description, target, reward)
_DAILY_QUESTS: list[tuple[str, str, str, int, int]] = [
    (
        "play_game",
        "Сыграть партию",
        "Одна партия с ботом или соперником",
        1,
        2,
    ),
    (
        "solve_puzzles",
        "Решить 3 пазла без подсказок",
        "Три тактические задачи без подсказки",
        3,
        3,
    ),
    (
        "do_lesson",
        "Задание урока",
        "Одно верное решение в задании курса",
        1,
        2,
    ),
]

WEEKLY_QUEST = (
    "active_week",
    "Активная неделя",
    "Заниматься 7 дней из 7",
    7,
    10,
)

DAILY_QUEST_CODES = frozenset(code for code, *_ in _DAILY_QUESTS)
WEEKLY_QUEST_CODES = frozenset({WEEKLY_QUEST[0]})
ALL_QUEST_CODES = DAILY_QUEST_CODES | WEEKLY_QUEST_CODES


def quest_reason(code: str) -> str:
    """Причина начисления в журнале GigaCoin."""
    return f"quest_{code}"


QUEST_REASONS = tuple(quest_reason(code) for code in sorted(ALL_QUEST_CODES))


def quest_claim_ref(code: str, today: date) -> str:
    """Ключ идемпотентности награды.

    Дневные квесты сгорают вместе с днём — ключ это дата. Недельный квест
    остаётся выполненным несколько дней подряд, поэтому его награда
    привязана к ISO-неделе.
    """
    if code in WEEKLY_QUEST_CODES:
        iso = today.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"
    return today.isoformat()


def _entry(
    *,
    code: str,
    title: str,
    description: str,
    period: str,
    target: int,
    reward: int,
    count: int,
    claimed_codes: Collection[str],
) -> dict:
    progress = min(max(0, int(count)), target)
    return {
        "code": code,
        "title": title,
        "description": description,
        "period": period,
        "target": target,
        "progress": progress,
        "done": progress >= target,
        "reward": reward,
        "reward_hint": f"+{reward} GigaCoin",
        "claimed": code in claimed_codes,
    }


def build_quests(
    *,
    games_today: int,
    puzzles_today: int,
    lessons_today: int,
    activity_days: int,
    streak: int,
    claimed_codes: Collection[str] = frozenset(),
) -> list[dict]:
    """Собрать список квестов на сегодня.

    Параметры приходят уже посчитанными снаружи (без обращений к БД).
    Возвращает список словарей {code, title, description, period, target,
    progress, done, reward, reward_hint, claimed}.

    Правила расчёта progress:
      • play_game      — progress = min(games_today, target)
      • solve_puzzles  — progress = min(puzzles_today, target)
      • do_lesson      — progress = min(lessons_today, target)
      • active_week    — progress = min(activity_days, target=7)

    Streak (серия дней) передаётся отдельно; active_week считается
    по количеству дней из activity_days (последние N дней активности).
    claimed_codes — коды квестов, награда за которые уже получена.
    """
    counters = {
        "play_game": games_today,
        "solve_puzzles": puzzles_today,
        "do_lesson": lessons_today,
        "active_week": activity_days,
    }

    results: list[dict] = []

    for code, title, description, target, reward in _DAILY_QUESTS:
        results.append(
            _entry(
                code=code,
                title=title,
                description=description,
                period="daily",
                target=target,
                reward=reward,
                count=counters[code],
                claimed_codes=claimed_codes,
            )
        )

    # Недельный квест: progress = min(activity_days, target=7)
    code, title, description, week_target, week_reward = WEEKLY_QUEST
    results.append(
        _entry(
            code=code,
            title=title,
            description=description,
            period="weekly",
            target=week_target,
            reward=week_reward,
            count=counters[code],
            claimed_codes=claimed_codes,
        )
    )

    return results
