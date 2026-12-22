from datetime import datetime, timedelta, UTC, time
from types import SimpleNamespace
from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.rating_history import RatingHistory
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user_activity_day import UserActivityDay
from backend.services.local_time import LOCAL_TZ, to_local_date
from backend.services.parent_report import build_report
from backend.services.phase_accuracy import PHASES
from backend.services.skill_metrics import compare_periods, player_history
from backend.services.skill_levels import WEAK

router = APIRouter()


@router.get("/api/rating/current")
async def current(user=Depends(get_current_user), db=Depends(get_db)):
    point = await db.scalar(
        select(RatingHistory).where(RatingHistory.user_id == user.id).order_by(RatingHistory.id.desc()).limit(1)
    )
    return {"rating": user.elo, "rd": point.rd if point else None}


@router.get("/api/rating/history")
async def history(
    limit: int = Query(60, ge=1, le=500),
    period: Literal["week", "month", "all"] = "all",
    user=Depends(get_current_user),
    db=Depends(get_db),
):
    query = select(RatingHistory).where(RatingHistory.user_id == user.id)
    if period != "all":
        cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=7 if period == "week" else 30)
        query = query.where(RatingHistory.created_at >= cutoff)
    points = list(await db.scalars(query.order_by(RatingHistory.id.desc()).limit(limit)))
    return {
        "rating": user.elo,
        "items": [
            {
                "rating": p.rating,
                "rd": p.rd,
                "game_id": p.game_id,
                "source": p.source,
                "created_at": p.created_at.replace(tzinfo=UTC),
            }
            for p in reversed(points)
        ],
    }


@router.get("/api/profile/parent-report")
async def report(days: Literal["7", "30"] = "7", user=Depends(get_current_user), db=Depends(get_db)):
    now = datetime.now(LOCAL_TZ)
    start = now.date() - timedelta(days=int(days) - 1)
    since = datetime.combine(start, time.min, LOCAL_TZ).astimezone(UTC).replace(tzinfo=None)
    history = await player_history(db, user.id)
    period = compare_periods(history, int(days), now.date())
    labels = dict(PHASES)
    phase_report = {
        labels[p["key"]]: p["current"] for p in period["phases"] if p["current"] is not None
    }

    def local(dt):
        return datetime.combine(to_local_date(dt), time.min)

    rows = []
    for match, _ in history:
        if match.created is None or match.created < since:
            continue
        white = match.color == "w"
        rows.append(
            SimpleNamespace(
                id=match.number,
                result=match.outcome,
                created_at=local(match.created),
                white="player" if white else "other",
                black="other" if white else "player",
            )
        )
    attempts = [
        SimpleNamespace(correct=a.correct, hint_used=a.hint_used, created_at=local(a.created_at))
        for a in await db.scalars(
            select(PuzzleAttempt).where(PuzzleAttempt.user_id == user.id, PuzzleAttempt.created_at >= since)
        )
    ]
    activity = list(
        await db.scalars(
            select(UserActivityDay).where(UserActivityDay.user_id == user.id, UserActivityDay.activity_date >= start)
        )
    )
    result = build_report(rows, attempts, activity, phase_report, {}, now=now, days=int(days))
    weak_phases = [p for p in period["phases"] if p["current_level"] in WEAK]
    result["weakest_phase"] = (
        labels[min(weak_phases, key=lambda p: p["current"])["key"]] if weak_phases else None
    )
    return result
