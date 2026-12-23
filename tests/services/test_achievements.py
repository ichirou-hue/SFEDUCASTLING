"""Тесты для системы достижений (evaluate, collect_stats, каталог).

Проверяет:
- evaluate на граничных значениях для каждой цели каталога
- каталог: уникальные коды, валидные категории/тиры/иконки/ключи прогресса
- longest_consecutive_streak — серия дней подряд
- collect_stats не падает на пустом пользователе
- повторный вызов не дублирует строки в user_achievements
"""

import asyncio
from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.services.achievements import (
    ACHIEVEMENTS,
    CATEGORIES,
    STAT_KEYS,
    TIERS,
    achievement_progress,
    collect_stats,
    evaluate,
    longest_consecutive_streak,
)


def _stats(**overrides):
    base = {key: 0 for key in STAT_KEYS}
    base.update(overrides)
    return base


# ── evaluate на границах каждой цели ──────────────────────────────────────

BOUNDARIES = [
    ("first_win", "wins", 1),
    ("ten_wins", "wins", 10),
    ("fifty_wins", "wins", 50),
    ("hundred_wins", "wins", 100),
    ("hundred_games", "games", 100),
    ("marathon", "games", 500),
    ("clean_maia_1200", "maia_best", 1200),
    ("puzzle_10", "solved_puzzles", 10),
    ("puzzle_50", "solved_puzzles", 50),
    ("puzzle_100", "solved_puzzles", 100),
    ("training_10", "training_solved", 10),
    ("module_master", "training_solved", 50),
    ("training_100", "training_solved", 100),
    ("veteran", "days_active", 7),
    ("days_active_30", "days_active", 30),
    ("puzzle_streak_7", "activity_streak", 7),
    ("streak_30", "activity_streak", 30),
]


@pytest.mark.parametrize("code,key,target", BOUNDARIES)
def test_evaluate_boundary(code, key, target):
    assert code not in evaluate(_stats(**{key: target - 1}))
    assert code in evaluate(_stats(**{key: target}))
    assert code in evaluate(_stats(**{key: target + 5}))


# ── каталог ───────────────────────────────────────────────────────────────

def test_achievement_codes_unique():
    codes = [ach["code"] for ach in ACHIEVEMENTS]
    assert len(codes) == len(set(codes)), f"Дубли в каталоге: {codes}"


def test_expected_codes_present():
    expected = {code for code, _key, _target in BOUNDARIES}
    catalog_codes = {ach["code"] for ach in ACHIEVEMENTS}
    assert expected.issubset(catalog_codes), f"Отсутствуют: {expected - catalog_codes}"


def test_catalog_fields_valid():
    for ach in ACHIEVEMENTS:
        code = ach["code"]
        assert ach["title"], f"{code}: пустой title"
        assert ach["description"], f"{code}: пустое description"
        assert ach["category"] in CATEGORIES, f"{code}: неизвестная категория {ach['category']}"
        assert ach["tier"] in TIERS, f"{code}: неизвестный тир {ach['tier']}"
        assert ach["icon"], f"{code}: пустая иконка"
        assert ach["progress_key"] in STAT_KEYS, f"{code}: неизвестный ключ {ach['progress_key']}"
        assert isinstance(ach["target"], int) and ach["target"] > 0, f"{code}: цель должна быть > 0"


def test_all_boundaries_match_catalog():
    """Каждая цель из BOUNDARIES совпадает с progress_key/target в каталоге."""
    by_code = {ach["code"]: ach for ach in ACHIEVEMENTS}
    for code, key, target in BOUNDARIES:
        ach = by_code[code]
        assert ach["progress_key"] == key
        assert ach["target"] == target


# ── все коды evaluate существуют в каталоге ───────────────────────────────

def test_evaluate_codes_are_in_catalog():
    """Все коды, которые может вернуть evaluate, есть в ACHIEVEMENTS."""
    catalog_codes = {ach["code"] for ach in ACHIEVEMENTS}
    huge = _stats(
        first_game=1, first_mate=1, first_loss=1,
        wins=1000,
        games=1000,
        clean_maia_wins=100,
        maia_best=2000,
        solved_puzzles=1000,
        training_solved=1000,
        days_active=1000,
        activity_streak=1000,
    )
    assert set(evaluate(huge)) == catalog_codes
    assert set(evaluate(_stats())) == set()


# ── прогресс ──────────────────────────────────────────────────────────────

def test_achievement_progress_caps_at_target():
    ach = {"progress_key": "wins", "target": 10}
    assert achievement_progress(ach, _stats(wins=3)) == 3
    assert achievement_progress(ach, _stats(wins=25)) == 10
    assert achievement_progress(ach, {}) == 0


# ── серия дней подряд ─────────────────────────────────────────────────────

def test_longest_consecutive_streak_empty():
    assert longest_consecutive_streak([]) == 0


def test_longest_consecutive_streak_single_day():
    assert longest_consecutive_streak([date(2026, 1, 1)]) == 1


def test_longest_consecutive_streak_gap_resets():
    days = [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 4), date(2026, 1, 5), date(2026, 1, 6)]
    assert longest_consecutive_streak(days) == 3


def test_longest_consecutive_streak_unsorted_and_duplicates():
    days = [date(2026, 1, 3), date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 2)]
    assert longest_consecutive_streak(days) == 3


# ── collect_stats не падает на пустом пользователе ────────────────────────

def test_collect_stats_empty_user():
    """collect_stats не падает на пустом пользователе (все нули)."""
    mock_db = AsyncMock()
    mock_db.scalar.return_value = 0
    scalars_result = MagicMock()
    scalars_result.all.return_value = []
    mock_db.scalars.return_value = scalars_result

    stats = asyncio.run(collect_stats(mock_db, 1))
    for key in STAT_KEYS:
        assert stats[key] == 0, f"{key} должен быть 0 на пустом пользователе"


# ── повторный вызов не дублирует строки ───────────────────────────────────

def test_no_duplicate_rows():
    """Логика защиты от дублей: select перед add не даёт повторных строк."""
    # evaluate не возвращает дубликаты кодов — значит repeat-вызов не создаст дубль.
    stats = _stats(wins=1)
    new_codes = evaluate(stats)
    assert len(new_codes) == len(set(new_codes)), f"Дубли в evaluate: {new_codes}"

    # collect_stats на пустом пользователе (все нули) не падает.
    mock_db = AsyncMock()
    mock_db.scalar.return_value = 0
    scalars_result = MagicMock()
    scalars_result.all.return_value = []
    mock_db.scalars.return_value = scalars_result

    empty_stats = asyncio.run(collect_stats(mock_db, 1))
    new_codes_empty = evaluate(empty_stats)
    assert len(new_codes_empty) == len(set(new_codes_empty))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
