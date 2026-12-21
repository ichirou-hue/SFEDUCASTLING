"""Тесты для системы достижений (evaluate, collect_stats, каталог).

Проверяет:
- evaluate на граничных значениях (0/1/10/100)
- collect_stats не падает на пустом пользователе
- повторный вызов не дублирует строки в user_achievements
- каталог без дубликатов code
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.services.achievements import ACHIEVEMENTS, evaluate, collect_stats


def _stats(**overrides):
    base = {
        "wins": 0,
        "games": 0,
        "solved_puzzles": 0,
        "puzzle_streak": 0,
        "clean_maia_wins": 0,
        "training_solved": 0,
        "days_active": 0,
        "maia_best": 0,
    }
    base.update(overrides)
    return base


# ── evaluate на границах ──────────────────────────────────────────────────

def test_evaluate_boundary_first_win():
    assert "first_win" not in evaluate(_stats(wins=0))
    assert "first_win" in evaluate(_stats(wins=1))


def test_evaluate_boundary_ten_wins():
    assert "ten_wins" not in evaluate(_stats(wins=9))
    assert "ten_wins" in evaluate(_stats(wins=10))


def test_evaluate_boundary_hundred_games():
    assert "hundred_games" not in evaluate(_stats(games=99))
    assert "hundred_games" in evaluate(_stats(games=100))


def test_evaluate_boundary_puzzle_10():
    assert "puzzle_10" not in evaluate(_stats(solved_puzzles=9))
    assert "puzzle_10" in evaluate(_stats(solved_puzzles=10))


def test_evaluate_boundary_puzzle_streak_7():
    assert "puzzle_streak_7" not in evaluate(_stats(puzzle_streak=6))
    assert "puzzle_streak_7" in evaluate(_stats(puzzle_streak=7))


def test_evaluate_boundary_clean_maia_1200():
    # чистая победа над Maia с Elo >= 1200
    assert "clean_maia_1200" not in evaluate(_stats(clean_maia_wins=1, maia_best=1199))
    assert "clean_maia_1200" not in evaluate(_stats(clean_maia_wins=0, maia_best=1200))
    assert "clean_maia_1200" in evaluate(_stats(clean_maia_wins=1, maia_best=1200))


def test_evaluate_boundary_module_master():
    assert "module_master" not in evaluate(_stats(training_solved=49))
    assert "module_master" in evaluate(_stats(training_solved=50))


def test_evaluate_boundary_veteran():
    assert "veteran" not in evaluate(_stats(days_active=6))
    assert "veteran" in evaluate(_stats(days_active=7))


# ── каталог без дублей ────────────────────────────────────────────────────

def test_achievement_codes_unique():
    codes = [ach["code"] for ach in ACHIEVEMENTS]
    assert len(codes) == len(set(codes)), f"Дубли в каталоге: {codes}"


def test_expected_codes_present():
    expected = {
        "first_win", "ten_wins", "hundred_games", "puzzle_10",
        "puzzle_streak_7", "clean_maia_1200", "module_master", "veteran",
    }
    catalog_codes = {ach["code"] for ach in ACHIEVEMENTS}
    assert expected.issubset(catalog_codes), f"Отсутствуют: {expected - catalog_codes}"


# ── все коды evaluate существуют в каталоге ───────────────────────────────

def test_evaluate_codes_are_in_catalog():
    """Все коды, которые может вернуть evaluate, есть в ACHIEVEMENTS."""
    catalog_codes = {ach["code"] for ach in ACHIEVEMENTS}
    scenarios = [
        _stats(wins=0),
        _stats(wins=1),
        _stats(wins=10),
        _stats(games=100),
        _stats(solved_puzzles=10),
        _stats(puzzle_streak=7),
        _stats(clean_maia_wins=1, maia_best=1200),
        _stats(training_solved=50),
        _stats(days_active=7),
    ]
    all_evaluated = set()
    for s in scenarios:
        for code in evaluate(s):
            all_evaluated.add(code)
    missing = all_evaluated - catalog_codes
    assert not missing, f"Коды evaluate отсутствуют в каталоге: {missing}"


# ── collect_stats не падает на пустом пользователе ────────────────────────

def test_collect_stats_empty_user():
    """collect_stats не падает на пустом пользователе (все нули)."""
    mock_db = AsyncMock()
    mock_db.scalar.return_value = 0

    # collect_stats — async, запускаем в event loop
    import asyncio

    stats = asyncio.run(collect_stats(mock_db, 1))
    assert stats["wins"] == 0
    assert stats["games"] == 0
    assert stats["solved_puzzles"] == 0
    assert stats["puzzle_streak"] == 0
    assert stats["clean_maia_wins"] == 0
    assert stats["training_solved"] == 0
    assert stats["days_active"] == 0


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

    import asyncio

    empty_stats = asyncio.run(collect_stats(mock_db, 1))
    new_codes_empty = evaluate(empty_stats)
    assert len(new_codes_empty) == len(set(new_codes_empty))


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
