"""Тесты для сервиса puzzle_review."""

import pytest
from datetime import datetime, UTC, timedelta
import backend.models  # noqa: F401 - register all tables in metadata

from backend.services.puzzle_review import schedule_next, record_attempt, is_due
from backend.models.puzzle_attempt import PuzzleAttempt


def test_schedule_next_correct_no_hint():
    now = datetime.now(UTC)
    result = schedule_next(True, False, 1)
    assert result > now
    assert (result - now).days == 1


def test_schedule_next_correct_with_hint():
    now = datetime.now(UTC)
    result = schedule_next(True, True, 1)
    assert result > now
    assert (result - now).days == 1


def test_schedule_next_error():
    now = datetime.now(UTC)
    result = schedule_next(False, False, 1)
    # Небольшой допуск: schedule_next берёт свой datetime.now() уже после now.
    assert (result - now).total_seconds() <= 601  # 10 minutes


def test_is_due_before_due():
    now = datetime.now(UTC)
    attempt = PuzzleAttempt(id=1, user_id=1, puzzle_id="p1", correct=False)
    attempt.next_review_at = now + timedelta(days=1)
    assert is_due(attempt, now) is False


def test_is_due_at_due():
    now = datetime.now(UTC)
    attempt = PuzzleAttempt(id=1, user_id=1, puzzle_id="p1", correct=False)
    attempt.next_review_at = now
    assert is_due(attempt, now) is True


def test_is_due_after_due():
    now = datetime.now(UTC)
    attempt = PuzzleAttempt(id=1, user_id=1, puzzle_id="p1", correct=False)
    attempt.next_review_at = now - timedelta(days=1)
    assert is_due(attempt, now) is True


def test_is_due_none():
    now = datetime.now(UTC)
    attempt = PuzzleAttempt(id=1, user_id=1, puzzle_id="p1", correct=False)
    attempt.next_review_at = None
    assert is_due(attempt, now) is True


def test_schedule_next_step_5_days_30():
    now = datetime.now(UTC)
    result = schedule_next(True, False, 5)
    assert result > now
    assert (result - now).days >= 30


def test_schedule_next_step_1_day():
    now = datetime.now(UTC)
    result = schedule_next(True, False, 0)
    assert result > now
    assert (result - now).days == 1

