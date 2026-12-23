"""Puzzle Rush session management.

Pure session logic with in-memory dict storage, asyncio.Lock, TTL 10 minutes.
Provides: start_session, apply_answer, finish, best_score.
"""

from __future__ import annotations

import time
import asyncio
from typing import Dict, Optional

# Global session store: session_id -> state dict
_sessions: Dict[str, dict] = {}
# Per-session asyncio locks for concurrent access
_session_locks: Dict[str, asyncio.Lock] = {}


async def _get_or_create_lock(session_id: str) -> asyncio.Lock:
    """Get or create an asyncio.Lock for the given session."""
    if session_id not in _session_locks:
        _session_locks[session_id] = asyncio.Lock()
    return _session_locks[session_id]


async def _cleanup_stale_sessions(now: float) -> None:
    """Remove sessions older than TTL (10 minutes)."""
    expired = [
        sid
        for sid, state in _sessions.items()
        if now - state.get("_created_at", 0) > 600
    ]
    for sid in expired:
        _sessions.pop(sid, None)
        _session_locks.pop(sid, None)


class SessionState:
    """Internal representation of a puzzle rush session."""

    __slots__ = (
        "user_id",
        "duration",
        "started_at",
        "ended",
        "ended_reason",
        "score",
        "puzzles_seen",
        "puzzles_answered",
    )

    def __init__(self, user_id: int, duration: int = 180):
        self.user_id = user_id
        self.duration = duration
        self.started_at = time.time()
        self.ended = False
        self.ended_reason: Optional[str] = None  # "time" or "mistake"
        self.score = 0
        self.puzzles_seen: set[str] = set()
        self.puzzles_answered: dict[str, bool] = {}  # puzzle_id -> was it correct?

    def elapsed(self) -> float:
        """Seconds since session start (or duration if already ended)."""
        if self.ended:
            return self.duration
        return time.time() - self.started_at

    def remaining(self) -> float:
        """Seconds remaining (never negative)."""
        return max(0, self.duration - self.elapsed())


def start_session(user_id: int, duration: int = 180) -> SessionState:
    """Start a new PuzzleRush session for user.

    Returns the initial SessionState.
    """
    state = SessionState(user_id, duration)
    session_id = f"rush_{user_id}_{int(time.time())}"
    now = time.time()

    # Synchronous registration for use outside async context
    _sessions[session_id] = {
        "state": state,
        "created_at": now,
    }
    if session_id not in _session_locks:
        _session_locks[session_id] = asyncio.Lock()

    return state


def apply_answer(
    state: SessionState, correct: bool, elapsed: float
) -> Optional[SessionState]:
    """Apply a player's answer to a puzzle.

    Args:
        state: current session state (will be modified in place)
        correct: whether the answer was correct
        elapsed: time spent on this puzzle in seconds (ignored for server-side timing)

    Returns:
        The same state object, possibly ended. Returns None if session already ended.
    """
    if state.ended:
        return None

    if correct:
        state.score += 1
        # Time is NOT updated from client — server tracks by started_at only.
        # elapsed is ignored here intentionally.
    else:
        state.ended = True
        state.ended_reason = "mistake"

    # Check if time is up — only if not already ended by mistake
    if not state.ended and state.elapsed() >= state.duration:
        state.ended = True
        state.ended_reason = "time"

    return state


def finish(state: SessionState) -> dict:
    """Finalize a session and return result dict.

    Returns dict with fields: solved, duration, ended_reason, personal_best
    """
    if not state.ended:
        state.ended = True
        state.ended_reason = "time"

    duration = int(state.elapsed())
    solved = state.score
    ended_reason = state.ended_reason or "time"

    # Personal best for this single session
    return {
        "solved": solved,
        "duration": duration,
        "ended_reason": ended_reason,
        "personal_best": solved,
    }


def best_score(history) -> int:
    """Given a list/iterable of SessionState objects (or dicts), return max score.

    If history is empty, returns 0.
    """
    best = 0
    for state in history:
        if isinstance(state, dict):
            s = state.get("score", 0)
        else:
            s = getattr(state, "score", 0)
        if s > best:
            best = s
    return best
