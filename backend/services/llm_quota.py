"""LLM usage quota service with in-process counter.

Usage:
- check_and_consume(user_id, kind, limit) -> bool
  - Returns True if quota available (consume happens internally)
  - Returns False if quota exhausted
  - Different kinds (chat, explain, vision) are tracked separately
  - Counter is NOT shared across workers - each worker has its own in-memory state
  - Counter is reset daily based on local_today() from backend.services.local_time

This is a simple in-memory implementation that does not use database.
It's designed to work in multi-worker environments where each worker
has its own process memory (e.g., Uvicorn workers). For distributed systems,
a proper shared storage would be needed, but that's out of scope for this
assignment.
"""

import datetime
from typing import Dict, Tuple

from backend.services.local_time import local_today

# Global in-memory storage for LLM usage quotas
# Key: (user_id, date, kind) -> count
_usage_counter: Dict[Tuple[int, datetime.date, str], int] = {}

# Daily limits for LLM usage - can be overridden via settings if needed
# Currently hardcoded since no settings namespace exists for LLM quotas
DAILY_LIMITS = {
    "chat": 30,
    "explain": 60,
    "vision": 10,
}


def check_and_consume(user_id: int, kind: str, limit: int) -> bool:
    """
    Check if LLM usage quota is available and consume it if possible.

    Args:
        user_id: User identifier
        kind: Type of usage - "chat", "explain", or "vision"
        limit: Daily limit for this kind (should match DAILY_LIMITS[kind])

    Returns:
        True if quota was available and consumed, False if quota exhausted
    """
    # Validate kind
    if kind not in DAILY_LIMITS:
        # Unknown kind - treat as exhausted to avoid accidental usage
        return False

    today = local_today()
    key = (user_id, today, kind)

    current_count = _usage_counter.get(key, 0)

    # If already at or above limit, deny access
    if current_count >= limit:
        return False

    # Consume the quota
    _usage_counter[key] = current_count + 1
    return True
