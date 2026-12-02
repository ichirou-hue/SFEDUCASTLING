"""Ежедневный набор задач: у всех один, меняется раз в день.

Как «Puzzle of the Day» на Lichess: набор определяется календарным днём,
поэтому при повторном открытии вкладки задачи не меняются, а на следующий
день приходят другие.
"""

from datetime import date, timedelta

from backend.services.daily_puzzles import (
    DAILY_MAX_RATING,
    DAILY_MIN_RATING,
    DAILY_PUZZLE_COUNT,
    daily_puzzles,
)


def _puzzle(pid: str, rating: int) -> dict:
    return {
        "id": pid,
        "fen": "8/8/8/8/8/8/8/K6k w - - 0 1",
        "moves": "a1a2",
        "themes": ["mateIn1"],
        "rating": rating,
    }


POOL = [_puzzle(f"p{index:03d}", 1000 + index) for index in range(40)]


def test_daily_set_is_stable_within_a_day():
    day = date(2026, 11, 25)

    first = daily_puzzles(POOL, day)
    second = daily_puzzles(POOL, day)

    assert [p["id"] for p in first] == [p["id"] for p in second]
    assert len(first) == DAILY_PUZZLE_COUNT


def test_daily_set_changes_between_days():
    ids = {
        tuple(
            p["id"]
            for p in daily_puzzles(POOL, date(2026, 11, 25) + timedelta(days=offset))
        )
        for offset in range(7)
    }

    # Семь дней подряд не должны давать один и тот же набор.
    assert len(ids) > 1


def test_daily_set_does_not_depend_on_input_order():
    day = date(2026, 11, 25)

    straight = daily_puzzles(POOL, day)
    reversed_pool = daily_puzzles(list(reversed(POOL)), day)

    assert [p["id"] for p in straight] == [p["id"] for p in reversed_pool]


def test_daily_set_uses_working_rating_range():
    pool = [_puzzle("easy", 100), _puzzle("work1", DAILY_MIN_RATING),
            _puzzle("work2", DAILY_MAX_RATING), _puzzle("hard", 2900)]

    picked = {p["id"] for p in daily_puzzles(pool, date(2026, 11, 25), count=10)}

    assert picked == {"work1", "work2"}


def test_daily_set_falls_back_when_range_is_empty():
    pool = [_puzzle("easy", 100), _puzzle("hard", 2900)]

    picked = {p["id"] for p in daily_puzzles(pool, date(2026, 11, 25), count=10)}

    assert picked == {"easy", "hard"}


def test_daily_set_respects_count():
    day = date(2026, 11, 25)

    assert len(daily_puzzles(POOL, day, count=1)) == 1
    assert len(daily_puzzles(POOL, day, count=5)) == 5
    assert daily_puzzles(POOL, day, count=0) == []
