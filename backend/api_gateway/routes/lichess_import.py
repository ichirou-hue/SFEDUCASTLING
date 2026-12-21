"""Lichess import router."""

import hashlib

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.user import User
from backend.services import lichess_import
from backend.services.game_recorder import record_game

router = APIRouter(tags=["integrations"])

MAX_IMPORT_GAMES = 20


class LichessImportRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    limit: int = Field(default=20, ge=1, le=MAX_IMPORT_GAMES)


@router.get("/api/integrations/lichess/preview", summary="Preview Lichess games import")
async def lichess_preview(
    username: str = Query(min_length=1, max_length=64, description="Lichess username"),
    limit: int = Query(default=20, ge=1, le=MAX_IMPORT_GAMES, description="Max games to import"),
    user: User = Depends(get_current_user),
):
    """Only network and parsing: shows summary before saving. Nothing is written."""
    limit = min(limit, MAX_IMPORT_GAMES)
    # Mockable: fetch_recent_pgns called via service
    pgns = await run_in_threadpool(
        lichess_import.fetch_recent_pgns, username, limit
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
    db: AsyncSession = Depends(get_db),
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
        lichess_import.fetch_recent_pgns, req.username, limit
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

        # Generate finish_ref for duplicate protection
        moves_str = ",".join(m.lower() for m in game.get("moves_uci", []))
        finish_ref = hashlib.sha256(
            (str(user.id) + "|" + moves_str).encode("utf-8")
        ).hexdigest()[:64]

        # Повторный импорт той же партии: record_game сам пропустит дубль
        # по finish_ref, но счётчик в ответе должен быть честным.
        duplicate = await db.scalar(
            select(Game.id)
            .where(Game.user_id == user.id, Game.finish_ref == finish_ref)
            .limit(1)
        )
        if duplicate is not None:
            skipped += 1
            continue

        result = game.get("result") or "*"

        await record_game(
            moves=game.get("moves_uci", []),
            user_id=user.id,
            elo=None,
            engine="import",
            result=result,
            status="imported",
            white=game.get("white", ""),
            black=game.get("black", ""),
            start_fen=game.get("start_fen"),
            finish_ref=finish_ref,
        )
        imported += 1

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