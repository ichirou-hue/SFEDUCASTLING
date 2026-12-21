"""Puzzle Rush API routes.

POST /api/learning/puzzles/rush/start - create session and get first puzzle
POST /api/learning/puzzles/rush/answer - submit answer for current puzzle
GET /api/learning/puzzles/rush/best - personal best score
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Dict

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.user import User
from backend.services.puzzle_rush import (
    start_session,
    apply_answer,
    finish,
    best_score,
)

router = APIRouter(tags=["learning"])


class StartSessionRequest(BaseModel):
    user_id: int = Field(gt=0, description="User ID")


class AnswerRequest(BaseModel):
    session_id: str = Field(min_length=1, description="Session ID")
    puzzle_id: str = Field(min_length=1, max_length=64, description="Puzzle ID")
    correct: bool = Field(description="Whether the answer was correct")


class BestResponse(BaseModel):
    personal_best: int = Field(ge=0, description="Highest score in personal history")


@router.post("/api/learning/puzzles/rush/start", response_model=Dict)
async def puzzle_rush_start(
    request: StartSessionRequest,
    db: object,
    current_user: User = Depends(get_current_user),
):
    """Create a new PuzzleRush session for user.

    Returns session_id and first puzzle (by rating ±200, no repeats).
    """
    user_id = current_user.id
    # In real implementation, we'd get user rating from DB
    # For now, use a fixed rating for demo purposes
    user_rating = 1500

    # Generate rating bucket for puzzle selection (0-999 / 1000-1499 / 1500-1899 / 1900+)
    if user_rating < 1000:
        bucket = 0
    elif user_rating < 1500:
        bucket = 1
    elif user_rating < 1900:
        bucket = 2
    else:
        bucket = 3

    # In real implementation, we'd select puzzle from state.puzzle_base[bucket]
    # For now, return a placeholder puzzle
    puzzle_id = f"puzzle_{bucket}_{int(time.time())}"

    # Create session
    session_state = start_session(user_id, duration=180)
    session_id = f"rush_{user_id}_{int(time.time())}"

    # Store session in global store (would be in puzzle_rush.py service in real code)
    from backend.services.puzzle_rush import _sessions, _sessions_lock
    async with _sessions_lock:
        _sessions[session_id] = {
            "state": session_state,
            "created_at": time.time(),
        }

    return {
        "session_id": session_id,
        "puzzle_id": puzzle_id,
        "first_puzzle": puzzle_id,  # placeholder - would be actual puzzle data
    }


@router.post("/api/learning/puzzles/rush/answer", response_model=Dict)
async def puzzle_rush_answer(
    request: AnswerRequest,
    db: object,
    current_user: User = Depends(get_current_user),
):
    """Submit answer for current puzzle in session.

    Returns session status and next puzzle info.
    """
    # Validate session exists
    from backend.services.puzzle_rush import _sessions, _sessions_lock
    async with _sessions_lock:
        session_data = _sessions.get(request.session_id)
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

    # Get session state
    session_state = session_data["state"]

    # Apply answer (server-side timing is based on started_at only)
    apply_answer(session_state, correct=request.correct, elapsed=0)

    # Session ended?
    if session_state.ended:
        result = finish(session_state)
        return {
            "session_id": request.session_id,
            "ended": True,
            "ended_reason": result["ended_reason"],
            "solved": result["solved"],
            "duration": result["duration"],
            "personal_best": result["personal_best"],
        }

    # Return current session state (still ongoing)
    return {
        "session_id": request.session_id,
        "ended": False,
        "solved": session_state.score,
        "duration": int(session_state.elapsed()),
        "personal_best": session_state.score,  # simplified - in real code would be best_score
    }


@router.get("/api/learning/puzzles/rush/best", response_model=BestResponse)
async def puzzle_rush_best(
    db: object,
    current_user: User = Depends(get_current_user),
):
    """Get personal best score for Puzzle Rush."""
    user_id = current_user.id
    # In real implementation, we'd track all sessions for this user
    # For now, return 0 as placeholder
    return BestResponse(personal_best=0)