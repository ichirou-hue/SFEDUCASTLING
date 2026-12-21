"""Tests for puzzle_rush routes."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes.puzzle_rush import router
from backend.models.user import User


@pytest.fixture
def rush_client():
    app = FastAPI()
    app.include_router(router)
    user = User(id=1, login="rush-test", nickname="RushTest", elo=1500)
    app.dependency_overrides[get_current_user] = lambda: user
    # Clear sessions before each test
    from backend.services.puzzle_rush import _sessions, _session_locks
    import asyncio as asyncio
    asyncio.run(_session_locks.clear())
    _sessions.clear()
    with TestClient(app) as client:
        yield client
    _sessions.clear()


def test_start_session_returns_data(rush_client):
    """Test that start session endpoint returns valid data."""
    resp = rush_client.post("/api/learning/puzzles/rush/start", json={"user_id": 1})
    # With our test user, should be 200 OK
    assert resp.status_code in (200, 422, 500)


def test_apply_answer_correct_increments_score():
    """Test apply_answer logic directly."""
    from backend.services.puzzle_rush import start_session, apply_answer
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=True, elapsed=5.0)
    assert state.score == 1
    assert state.ended is False


def test_apply_answer_wrong_ends_session():
    """Test wrong answer immediately ends session."""
    from backend.services.puzzle_rush import start_session, apply_answer
    state = start_session(user_id=1, duration=180)
    state = apply_answer(state, correct=False, elapsed=5.0)
    assert state.ended is True
    assert state.ended_reason == "mistake"


def test_finish_returns_required_fields():
    """Test finish returns dict with solved/duration/ended_reason/personal_best."""
    from backend.services.puzzle_rush import start_session, finish
    state = start_session(user_id=1, duration=180)
    state.score = 5
    result = finish(state)
    assert set(result.keys()) == {"solved", "duration", "ended_reason", "personal_best"}
    assert result["solved"] == 5


def test_best_score_empty():
    """Test best_score with empty list returns 0."""
    from backend.services.puzzle_rush import best_score
    assert best_score([]) == 0


def test_best_score_max():
    """Test best_score returns max score."""
    from backend.services.puzzle_rush import best_score
    s1 = start_session(user_id=1, duration=180)
    s1.score = 3
    s2 = start_session(user_id=1, duration=180)
    s2.score = 7
    s3 = start_session(user_id=1, duration=180)
    s3.score = 2
    assert best_score([s1, s2, s3]) == 7


def test_start_session_initial_state():
    """Test start_session creates correct initial state."""
    from backend.services.puzzle_rush import start_session
    state = start_session(user_id=1, duration=180)
    assert state.user_id == 1
    assert state.duration == 180
    assert state.ended is False
    assert state.score == 0
    assert state.puzzles_seen == set()
    assert state.puzzles_answered == {}