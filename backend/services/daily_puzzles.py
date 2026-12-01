"""Ежедневный набор задач: у всех один и тот же, новый каждый день.

Как «Puzzle of the Day» на Lichess: набор определяется календарным днём,
поэтому при повторном открытии вкладки задачи не меняются, а на следующий
день приходят другие. Выбор не зависит от пользователя - иначе «задача дня»
перестаёт быть общей и её нельзя обсудить.

Рейтинг задач ограничен рабочим диапазоном: совсем детские задачи и
композиции на 2400+ не годятся на роль ежедневной тренировки. Если база
паззлов целиком лежит вне диапазона, берём её как есть - набор не должен
пропадать.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from datetime import date

# Сколько задач в ежедневном наборе.
DAILY_PUZZLE_COUNT = 3

# Рабочий диапазон рейтинга ежедневных задач.
DAILY_MIN_RATING = 800
DAILY_MAX_RATING = 2200


def _rating(puzzle: dict) -> int:
    try:
        return int(puzzle.get("rating") or 0)
    except (TypeError, ValueError):
        return 0


def daily_puzzles(
    puzzles: Iterable[dict],
    day: date,
    count: int = DAILY_PUZZLE_COUNT,
) -> list[dict]:
    """Задачи дня: детерминированный набор из ``count`` штук.

    Порядок входа сортируется по id, поэтому результат не зависит от порядка
    загрузки базы паззлов: в понедельник и в среду одна и та же дата даёт один
    и тот же набор, даже если файл паззлов пересобрали.
    """
    if count <= 0:
        return []

    pool = [
        puzzle
        for puzzle in puzzles
        if DAILY_MIN_RATING <= _rating(puzzle) <= DAILY_MAX_RATING
    ]
    if not pool:
        pool = list(puzzles)

    ordered = sorted(pool, key=lambda puzzle: str(puzzle.get("id") or ""))
    rng = random.Random(f"daily:{day.isoformat()}")
    rng.shuffle(ordered)
    return ordered[:count]
