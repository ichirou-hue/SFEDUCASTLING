"""Stable deduplication key for game-finish retries.

Identical games played independently are different events. A caller-provided
client_game_id identifies a SINGLE match, while legacy clients fall back to
its full move list. The unique DB index also includes user_id.
"""

from __future__ import annotations

import hashlib
import json


def game_fingerprint(
    *, engine: str, elo: int | None, result: str, status: str,
    white: str, black: str, moves: list[str], client_game_id: str | None,
) -> str:
    match = {"client_game_id": client_game_id} if client_game_id else {"moves": moves}
    payload = json.dumps(
        [engine, elo, result, status, white, black, match],
        separators=(",", ":"), ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
