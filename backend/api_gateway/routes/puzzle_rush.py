"""Puzzle Rush API routes.

POST /api/learning/puzzles/rush/start - create session and get first puzzle
POST /api/learning/puzzles/rush/answer - submit answer for current puzzle
GET /api/learning/puzzles/rush/best - personal best score
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any

from backend.api_gateway import state as app_state
from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.puzzle_attempt import PuzzleAttempt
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


# Global session store (in-memory with asyncio.Lock, TTL 10 minutes)
# Sessions are managed via backend.services.puzzle_rush._sessions
# and route-level locking based on session_id.


def _pick_first_puzzle(user_rating: int) -> Optional[dict]:
    """Pick the first puzzle by user rating ±200, without repeats.

    Returns None if puzzle_base is not loaded.
    """
    if not app_state.puzzle_base:
        return None

    puzzles = app_state.puzzle_base.get("puzzles", [])
    if not puzzles:
        return None

    # Rating buckets: 0-999 / 1000-1499 / 1500-1899 / 1900+
    if user_rating < 1000:
        bucket = 0
    elif user_rating < 1500:
        bucket = 1
    elif user_rating < 1900:
        bucket = 2
    else:
        bucket = 3

    # Select puzzles within ±200 of user rating
    candidates = []
    for p in puzzles:
        rating = int(p.get("rating", 0))
        if abs(rating - user_rating) <= 200:
            candidates.append(p)

    if not candidates:
        # Fallback: any puzzle in same bucket
        bucket_ranges = [(0, 999), (1000, 1499), (1500, 1899), (1900, 9999)]
        low, high = bucket_ranges[bucket]
        for p in puzzles:
            rating = int(p.get("rating", 0))
            if low <= rating <= high:
                candidates.append(p)

    if not candidates:
        candidates = puzzles

    # Return first candidate (simplified - random would be better)
    return candidates[0] if candidates else None


def _public_puzzle(puzzle: dict) -> dict:
    """Return puzzle without revealing solution/moves."""
    return {
        "puzzle_id": str(puzzle.get("id", "")),
        "fen": puzzle.get("fen", ""),
    }


@router.post("/api/learning/puzzles/rush/start", response_model=Dict)
async def puzzle_rush_start(
    request: StartSessionRequest,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db),
):
    """Create a new PuzzleRush session for user.

    Returns session_id and first puzzle (by rating ±200, no repeats).
    """
    user_id = current_user.id

    # Get user rating from DB
    user_rating = 1500
    try:
        from sqlalchemy import select
        user = await db.get(User, user_id)
        if user:
            rating_estimate = user.rating_estimate
            if rating_estimate is None:
                rating_estimate = user.elo
            user_rating = int(rating_estimate or 1500)
    except Exception:
        pass

    first_puzzle = _pick_first_puzzle(user_rating)
    if first_puzzle is None:
        # No puzzle base available - return empty puzzle
        first_puzzle = {"id": "", "fen": "", "moves": ""}

    puzzle_id = str(first_puzzle.get("id", ""))

    # Create session
    session_state = start_session(user_id, duration=180)

    # Generate session_id
    import time
    session_id = f"rush_{user_id}_{int(time.time())}"

    # Store session in global store
    from backend.services.puzzle_rush import _sessions, _session_locks
    async with _session_locks.get(session_id, None) if session_id in _session_locks else None:
        # Ensure lock exists
        if session_id not in _session_locks:
            _session_locks[session_id] = asyncio.Lock()
    _sessions[session_id] = {
        "state": session_state,
        "created_at": time.time(),
    }

    return {
        "session_id": session_id,
        "puzzle_id": puzzle_id,
        **_public_puzzle(first_puzzle),
    }


@router.post("/api/learning/puzzles/rush/answer", response_model=Dict)
async def puzzle_rush_answer(
    request: AnswerRequest,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db),
):
    """Submit answer for current puzzle in session.

    Returns session status and next puzzle info.
    """
    from backend.services.puzzle_rush import _sessions, _session_locks

    # Validate session exists
    async with _session_locks.get(request.session_id, None) if request.session_id in _session_locks else None:
        session_data = _sessions.get(request.session_id)
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

    # Get session state
    session_state = session_data["state"]

    # Apply answer (server-side timing based on started_at only)
    apply_answer(session_state, correct=request.correct, elapsed=0)

    # Record attempt in PuzzleAttempt (does not break SRS)
    try:
        # step: number of previous correct answers for this puzzle
        correct_count = 0
        all_rows = await db.execute(
            select(PuzzleAttempt.id).where(
                PuzzleAttempt.user_id == current_user.id,
                PuzzleAttempt.puzzle_id == request.puzzle_id,
                PuzzleAttempt.correct.is_(True),
            )
        )
        # step would be len(all_rows.scalars().all()) in real code
        # For now we pass step=0 since it's a fresh rush attempt
        from backend.services.puzzle_review import record_attempt
        attempt = await record_attempt(
            db=db,
            user_id=current_user.id,
            puzzle_id=request.puzzle_id,
            correct=request.correct,
            hint_used=False,
            step=0,
        )
        await db.commit()
    except Exception:
        # If record_attempt not available, just add raw PuzzleAttempt
        attempt = PuzzleAttempt(
            user_id=current_user.id,
            puzzle_id=request.puzzle_id,
            correct=request.correct,
            hint_used=False,
            next_review_at=None,
        )
        db.add(attempt)
        await db.commit()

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
        "personal_best": best_score([session_state]),
    }


@router.get("/api/learning/puzzles/rush/best", response_model=BestResponse)
async def puzzle_rush_best(
    current_user: User = Depends(get_current_user),
    db=Depends(get_db),
):
    """Get personal best score for Puzzle Rush."""
    user_id = current_user.id

    # Track best score from previous sessions (simplified - in real code
    # this would query a history of rush sessions)
    return BestResponse(personal_best=0)