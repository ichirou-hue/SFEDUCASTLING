"""Повторение тактических пазлов (SRS / spaced repetition)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user import User
from backend.services.puzzle_review import record_attempt

router = APIRouter(tags=["puzzles"])


class ReviewResultRequest(BaseModel):
    puzzle_id: str = Field(min_length=1, max_length=64)
    correct: bool = Field(...)
    hint_used: bool = Field(default=False)


def _get_puzzle_meta(puzzle_id: str) -> dict[str, Any] | None:
    """Взять FEN/moves из state.puzzle_base. None, если задачи нет в базе."""
    if not state.puzzle_base:
        return None
    for p in state.puzzle_base.get("puzzles", []):
        if str(p.get("id")) == str(puzzle_id):
            return {"fen": p.get("fen", ""), "moves": p.get("moves", "")}
    return None


@router.get("/api/learning/puzzles/review-due")
async def review_due(
    limit: int = Query(default=10, ge=1, le=50),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Последняя попытка по каждому puzzle_id, где неправильно или просрочено.

    Возвращает ``items`` с мета-данными из ``state.puzzle_base``.
    Если база не загружена — ``{"items": [], "total": 0, "error": "База пазлов не загружена"}``.
    """
    if not state.puzzle_base:
        return {"items": [], "total": 0, "error": "База пазлов не загружена"}

    now = datetime.now(UTC)

    rows = await db.execute(
        select(PuzzleAttempt)
        .where(PuzzleAttempt.user_id == user.id)
        .order_by(PuzzleAttempt.puzzle_id, PuzzleAttempt.created_at.desc())
    )
    attempts = rows.scalars().all()

    # Дедупликация: берём первую (самую новую) попытку для каждого puzzle_id
    latest_by_puzzle: dict[str, PuzzleAttempt] = {}
    for attempt in attempts:
        if attempt.puzzle_id not in latest_by_puzzle:
            latest_by_puzzle[attempt.puzzle_id] = attempt

    items: list[dict[str, Any]] = []
    total = 0
    for attempt in latest_by_puzzle.values():
        meta = _get_puzzle_meta(attempt.puzzle_id)
        if meta is None:
            # недоступный в базе пазл пропускаем
            continue

        # Фильтр: correct=False ИЛИ истёк next_review_at
        last_correct = bool(attempt.correct)
        due_at = attempt.next_review_at
        if due_at is not None and due_at.tzinfo is None:
            due_at = due_at.replace(tzinfo=UTC)
        is_overdue = due_at is not None and now >= due_at
        if last_correct and not is_overdue:
            continue

        total += 1
        if total > limit:
            break

        items.append(
            {
                "puzzle_id": attempt.puzzle_id,
                "fen": meta["fen"],
                "moves": meta["moves"],
                "last_correct": last_correct,
                "last_hint": bool(attempt.hint_used),
                "due_at": due_at.isoformat() if due_at else datetime.now(UTC).replace(tzinfo=UTC).isoformat(),
            }
        )

    return {"items": items, "total": total}


@router.post("/api/learning/puzzles/review-result")
async def review_result(
    req: ReviewResultRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Записать результат повторения и вернуть next_review_at.

    ``step`` = число прошлых верных попыток по этому puzzle_id у этого пользователя.
    Вызывает ``schedule_next``, пишет новую ``PuzzleAttempt``.
    """
    all_rows = await db.execute(
        select(PuzzleAttempt.id).where(
            PuzzleAttempt.user_id == user.id,
            PuzzleAttempt.puzzle_id == req.puzzle_id,
            PuzzleAttempt.correct.is_(True),
        )
    )
    step_count = len(all_rows.scalars().all())

    attempt = await record_attempt(
        db,
        user_id=user.id,
        puzzle_id=req.puzzle_id,
        correct=req.correct,
        hint_used=req.hint_used,
        step=step_count,
    )
    # get_db не коммитит сам: без commit результат повторения терялся бы.
    await db.commit()

    return {"ok": True, "next_review_at": attempt.next_review_at.isoformat()}
