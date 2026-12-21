"""Pure quest builder — независимый от БД расчёт прогресса квестов.

Формат записи: {code, title, target, progress, done, reward_hint}.
Прогресс никогда не превышает target, done = progress >= target.
reward_hint — строка-подсказка («+2 GigaCoin»), монеты здесь НЕ начисляются.

Доступные ежедневные квесты:
  • play_game      — сыграть 1 партию
  • solve_puzzles  — решить 3 пазла без подсказки
  • do_lesson      — решить 1 задание урока

Недельный квест:
  • active_week    — 7 дней подряд активности (UserActivityDay)
"""

from __future__ import annotations

from typing import List


_DAILY_QUESTS = [
    ("play_game", "Сыграть партию", 1),
    ("solve_puzzles", "Решить пазлы", 3),
    ("do_lesson", "Урок", 1),
]

WEEKLY_QUEST = ("active_week", "Активная неделя", 7)


def build_quests(
    *,
    games_today: int,
    puzzles_today: int,
    lessons_today: int,
    activity_days: int,
    streak: int,
) -> List[dict]:
    """Собрать список квестов на сегодня.

    Параметры приходят уже посчитанными снаружи (без обращений к БД).
    Возвращает список словарей {code, title, target, progress, done, reward_hint}.

    Правила расчёта progress:
      • play_game      — progress = min(games_today, target)
      • solve_puzzles  — progress = min(puzzles_today, target)
      • do_lesson      — progress = min(lessons_today, target)
      • active_week    — progress = min(activity_days, target=7)

    Streak (серия дней) передаётся отдельно; active_week считается
    по количеству дней из activity_days (последние N дней активности).
    """
    counters = {
        "play_game": games_today,
        "solve_puzzles": puzzles_today,
        "do_lesson": lessons_today,
        "active_week": activity_days,
    }

    results: List[dict] = []

    for code, title, target in _DAILY_QUESTS:
        count = counters[code]
        progress = min(count, target)
        results.append(
            {
                "code": code,
                "title": title,
                "target": target,
                "progress": progress,
                "done": progress >= target,
                "reward_hint": "+2 GigaCoin",
            }
        )

    # Недельный квест: progress = min(activity_days, target=7)
    code, title, week_target = WEEKLY_QUEST
    progress = min(counters[code], week_target)
    results.append(
        {
            "code": code,
            "title": title,
            "target": week_target,
            "progress": progress,
            "done": progress >= week_target,
            "reward_hint": "+2 GigaCoin",
        }
    )

    return results
