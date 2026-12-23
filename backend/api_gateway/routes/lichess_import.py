"""Lichess import router."""

import hashlib
from typing import Literal
from backend.services import chesscom_import

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.api_gateway.dependecies import get_current_user
from backend.models.user import User
from backend.services import lichess_import
from backend.services.game_recorder import record_game

router = APIRouter(tags=["integrations"])

MAX_IMPORT_GAMES = 20


class LichessImportRequest(BaseModel):
    platform: Literal["lichess","chesscom"] = "lichess"
    username: str = Field(min_length=1, max_length=64)
    limit: int = Field(default=20, ge=1, le=MAX_IMPORT_GAMES)


@router.get("/api/integrations/lichess/preview", summary="Preview Lichess games import")
async def lichess_preview(
    platform: Literal["lichess","chesscom"] = "lichess",
    username: str = Query(min_length=1, max_length=64, description="Lichess username"),
    limit: int = Query(default=20, ge=1, le=MAX_IMPORT_GAMES, description="Max games to import"),
    user: User = Depends(get_current_user),
):
    """Only network and parsing: shows summary before saving. Nothing is written."""
    limit = min(limit, MAX_IMPORT_GAMES)
    # Mockable: fetch_recent_pgns called via service
    pgns = await run_in_threadpool(
        (chesscom_import if platform == "chesscom" else lichess_import).fetch_recent_pgns, username, limit
    )
    parsed = lichess_import.parse_pgns(pgns)
    summary = lichess_import.summarize_import(parsed, username)
    games_summary = {
        "games": summary.get("games", 0),
        "as_white": summary.get("as_white", 0),
        "as_black": summary.get("as_black", 0),
        "wins": summary.get("wins", 0),
        "losses": summary.get("losses", 0),
        "draws": summary.get("draws", 0),
        "first_date": summary.get("first_date"),
        "last_date": summary.get("last_date"),
    }
    return {"summary": summary, "games": games_summary}


@router.post("/api/integrations/lichess/import", summary="Import Lichess games")
async def lichess_import_games(
    req: LichessImportRequest,
    user: User = Depends(get_current_user),
):
    """Save parsed Lichess games to the user's game history.

    - Player is determined by nickname match (case-insensitive).
    - If no game matches the nickname -> 400.
    - Max 20 games per request.
    - Duplicate protection via finish_ref = sha256(user_id | moves).
      record_game already checks this and skips re-imports.
    - Response: {imported, skipped, summary}.
    """
    limit = min(req.limit, MAX_IMPORT_GAMES)
    pgns = await run_in_threadpool(
        (chesscom_import if req.platform == "chesscom" else lichess_import).fetch_recent_pgns, req.username, limit
    )
    parsed = lichess_import.parse_pgns(pgns)

    # Check if any game matches the username (case-insensitive)
    username_lower = req.username.lower()
    any_match = False
    for game in parsed:
        white_lower = game.get("white", "").lower()
        black_lower = game.get("black", "").lower()
        if white_lower == username_lower or black_lower == username_lower:
            any_match = True
            break

    if not parsed or not any_match:
        raise HTTPException(status_code=400, detail="Username not found in fetched games")

    imported = 0
    skipped = 0

    for game in parsed:
        color = None
        if game.get("white", "").lower() == username_lower:
            color = "white"
        elif game.get("black", "").lower() == username_lower:
            color = "black"

        if color is None:
            skipped += 1
            continue

        moves = game["moves_uci"]
        if game["result"] == "*":
            skipped += 1
            continue
        identity = f"{user.id}|{req.platform}|{color}|{game['start_fen']}|{','.join(moves)}"
        saved = await record_game(
            moves=moves, user_id=user.id, elo=None, engine="import",
            result=game["result"], status="imported",
            white="player" if color == "white" else game["white"],
            black="player" if color == "black" else game["black"],
            start_fen=game["start_fen"],
            finish_ref=hashlib.sha256(identity.encode()).hexdigest(),
        )
        if saved:
            imported += 1
        else:
            skipped += 1

    # Compute summary for response
    summary_data = lichess_import.summarize_import(parsed, req.username)
    return {
        "imported": imported,
        "skipped": skipped,
        "summary": {
            "games": summary_data.get("games", 0),
            "as_white": summary_data.get("as_white", 0),
            "as_black": summary_data.get("as_black", 0),
            "wins": summary_data.get("wins", 0),
            "losses": summary_data.get("losses", 0),
            "draws": summary_data.get("draws", 0),
            "first_date": summary_data.get("first_date"),
            "last_date": summary_data.get("last_date"),
        },
    }
