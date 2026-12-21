"""Tests for puzzle_rush.py session logic."""

import asyncio
import time
import pytest
from backend.services.puzzle_rush import (
    start_session,
    apply_answer,
    finish,
    best_score,
    SessionState,
)


def test_start_session():
    """Test that start_session creates a valid state."""
    state = start_session(user_id=1, duration=180)
    assert isinstance(state, SessionState)
    assert state.user_id == 1
    assert state.duration == 180
    assert state.ended is False
    assert state.score == 0
    assert len(state.puzzles_seen) == 0
    assert len(state.puzzles_answered) == 0


def test_start_session_default_duration():
    """Test start_session with default duration 180."""
    state = start_session(user_id=1)
    assert state.duration == 180


def test_apply_answer_correct():
    """Test that correct answer increments score."""
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=True, elapsed=5.0)
    assert state.score == 1
    assert state.ended is False


def test_apply_answer_correct_multiple():
    """Test multiple correct answers increment score."""
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=True, elapsed=5.0)
    assert state.score == 1
    state = apply_answer(state, correct=True, elapsed=5.0)
    assert state.score == 2
    state = apply_answer(state, correct=True, elapsed=5.0)
    assert state.score == 3


def test_apply_answer_wrong_ends_session():
    """Test that wrong answer immediately ends session."""
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=False, elapsed=5.0)
    assert state.ended is True
    assert state.ended_reason == "mistake"
    assert state.score == 0


def test_apply_answer_already_ended():
    """Test that apply_answer on ended session returns None."""
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=False, elapsed=5.0)
    assert state.ended is True
    result = apply_answer(state, correct=True, elapsed=5.0)
    assert result is None


def test_finish_returns_dict():
    """Test that finish returns dict with required fields."""
    state = start_session(user_id=1, duration=180)
    state.score = 5
    result = finish(state)
    assert "solved" in result
    assert "duration" in result
    assert "ended_reason" in result
    assert "personal_best" in result
    assert result["solved"] == 5


def test_finish_ends_by_time():
    """Test that finish sets ended_reason to time if not already ended."""
    state = start_session(user_id=1, duration=180)
    result = finish(state)
    assert result["ended_reason"] == "time"


def test_finish_ends_by_mistake():
    """Test that finish preserves mistake ended_reason."""
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=False, elapsed=5.0)
    result = finish(state)
    assert result["ended_reason"] == "mistake"


def test_best_score_empty():
    """Test best_score with empty history."""
    result = best_score([])
    assert result == 0


def test_best_score_with_states():
    """Test best_score with SessionState objects."""
    s1 = start_session(user_id=1, duration=180)
    s1.score = 3
    s2 = start_session(user_id=1, duration=180)
    s2.score = 7
    s3 = start_session(user_id=1, duration=180)
    s3.score = 2
    result = best_score([s1, s2, s3])
    assert result == 7


def test_best_score_with_dicts():
    """Test best_score with dict objects."""
    result = best_score([
        {"score": 3},
        {"score": 7},
        {"score": 2},
    ])
    assert result == 7


def test_best_score_mixed():
    """Test best_score with mixed list."""
    s1 = start_session(user_id=1, duration=180)
    s1.score = 5
    result = best_score([s1, {"score": 3}, {"score": 10}])
    assert result == 10
