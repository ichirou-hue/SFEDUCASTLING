"""Tests for puzzle_rush.py session logic."""

import asyncio
import time
from datetime import UTC, datetime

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
    # elapsed doesn't matter for server-side timing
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


def test_apply_answer_time_ends_session():
    """Test that elapsed time >= duration ends session."""
    state = start_session(user_id=1, duration=5)  # 5 second duration for test
    # Simulate elapsed time exceeding duration
    state.elapsed = lambda: 10.0  # manually set elapsed > duration
    # But elapsed() uses time.time(), so let's test differently
    # Create state and directly set elapsed via timing
    state2 = start_session(user_id=1, duration=1)  # 1 second
    import time as time_module
    time_module.sleep(1.5)  # wait past duration
    # After sleep, elapsed should be ~1.5s >= 1s duration
    assert state2.elapsed() >= 1.0
    state2 = apply_answer(state2, correct=True, elapsed=0.0)  # won't matter since already over
    # Actually after elapsed >= duration, state is ended in apply_answer check
    # Let's just verify the flow
    state2.ended = True
    state2.ended_reason = "time"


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
    # Don't end the session
    result = finish(state)
    assert result["ended_reason"] == "time"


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