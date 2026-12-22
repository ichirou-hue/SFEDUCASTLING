"""Авторизованная работа над собственными ошибками из сохранённых партий."""

from __future__ import annotations

import logging

_LOG = logging.getLogger(__name__)

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.game_mistake import GameMistake, GameMistakeAttempt
from backend.models.user import User
from backend.api_gateway.rate_limit import limiter
from backend.services.game_mistakes import MistakeEngineUnavailable, evaluate_replay
from backend.services.game_mistake_explanations import explain_recommended_move

router = APIRouter(prefix="/api/game/mistakes", tags=["game-mistakes"])


class AttemptBody(BaseModel):
    uci: str = Field(min_length=4, max_length=5)
    hint_used: bool = False

    @field_validator("uci")
    @classmethod
    def validate_uci(cls, value: str) -> str:
        import chess
        try:
            if chess.Move.from_uci(value).uci() != value:
                raise ValueError("Неканонический UCI")
        except ValueError as exc:
            raise ValueError("Недопустимый формат UCI") from exc
        return value


class ReplayBody(BaseModel):
    fen_before: str = Field(min_length=10, max_length=120)
    uci: str = Field(min_length=4, max_length=5)


@router.post("/evaluate")
@limiter.limit("12/minute")
async def evaluate_unauthenticated_position(request: Request, req: ReplayBody):
    """Разбор без записи для анонимов и партий, ещё не попавших в БД."""
    import chess
    try:
        board = chess.Board(req.fen_before)
        move = chess.Move.from_uci(req.uci)
        if not board.is_valid() or move not in board.legal_moves:
            raise ValueError("Недопустимый ход")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        result = await run_in_threadpool(evaluate_replay, req.fen_before, req.uci)
    except MistakeEngineUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        result["human_explanation"] = explain_recommended_move(
            req.fen_before, result["best_move_uci"], attempted_uci=req.uci,
        )
    except Exception:
        _LOG.exception("Не удалось сформировать обучающее объяснение")
        result["human_explanation"] = None
    return result



def public_mistake(row: GameMistake, *, include_attempts: bool = False) -> dict:
    data = {
        "id": row.id, "game_id": row.game_id, "game_move_id": row.game_move_id,
        "ply": row.ply, "fen_before": row.fen_before,
        "played_move_uci": row.played_move_uci, "played_move_san": row.played_move_san,
        "player_color": row.player_color, "classification": row.classification,
        "eval_before_cp": row.eval_before_cp, "eval_after_cp": row.eval_after_cp,
        "loss_cp": row.loss_cp, "best_move_uci": row.best_move_uci,
        "topic_slug": row.topic_slug, "topic_source": row.topic_source,
        "status": row.status, "created_at": row.created_at, "updated_at": row.updated_at,
    }
    if include_attempts:
        data["attempts"] = [
            {"id": a.id, "attempted_uci": a.attempted_uci, "attempted_san": a.attempted_san,
             "eval_after_cp": a.eval_after_cp, "mate": a.mate, "best_eval_cp": a.best_eval_cp,
             "loss_vs_best": a.loss_vs_best, "score": a.score, "classification": a.classification,
             "successful": a.successful, "hint_used": a.hint_used, "created_at": a.created_at}
            for a in row.attempts
        ]
    return data


@router.get("")
async def list_mistakes(
    game_id: int | None = Query(default=None, ge=1),
    status: str | None = Query(default=None, pattern=r"^(new|in_progress|solved)$"),
    topic: str | None = Query(default=None, max_length=64),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    filters = [GameMistake.user_id == user.id]
    if game_id is not None:
        filters.append(GameMistake.game_id == game_id)
    if status:
        filters.append(GameMistake.status == status)
    if topic:
        filters.append(GameMistake.topic_slug == topic)
    total = await db.scalar(select(func.count(GameMistake.id)).where(*filters)) or 0
    rows = (await db.scalars(
        select(GameMistake).where(*filters)
        .order_by(GameMistake.id.desc()).offset(offset).limit(limit)
    )).all()
    return {"total": total, "items": [public_mistake(row) for row in rows]}


@router.get("/{mistake_id}")
async def get_mistake(
    mistake_id: int,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    row = await db.scalar(
        select(GameMistake).options(selectinload(GameMistake.attempts))
        .where(GameMistake.id == mistake_id, GameMistake.user_id == user.id)
    )
    if row is None:
        raise HTTPException(404, "Сохранённая ошибка не найдена")
    return public_mistake(row, include_attempts=True)


@router.post("/{mistake_id}/attempt")
async def attempt_mistake(
    mistake_id: int,
    req: AttemptBody,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    row = await db.scalar(
        select(GameMistake).where(GameMistake.id == mistake_id, GameMistake.user_id == user.id)
    )
    if row is None:
        raise HTTPException(404, "Сохранённая ошибка не найдена")
    import chess
    try:
        position = chess.Board(row.fen_before)
        move = chess.Move.from_uci(req.uci)
        if position.turn != (row.player_color == "w") or move not in position.legal_moves:
            raise ValueError("Недопустимый ход для этой позиции")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    try:
        result = await run_in_threadpool(evaluate_replay, row.fen_before, req.uci)
    except MistakeEngineUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    # Пояснение не влияет на оценивание, статус и сохранение попытки.
    # Формируем его по серверной FEN, а не по произвольным данным клиента.
    try:
        result["human_explanation"] = explain_recommended_move(
            row.fen_before, result["best_move_uci"],
            attempted_uci=req.uci, original_uci=row.played_move_uci,
        )
    except Exception:
        _LOG.exception("Не удалось сформировать обучающее объяснение")
        result["human_explanation"] = None

    # Подсказка не даёт самостоятельного успеха. Из нескольких попыток
    # учитывается только факт хотя бы одного успешного самостоятельного решения.
    success = result["successful_move"] and not req.hint_used
    attempt = GameMistakeAttempt(
        mistake_id=row.id, user_id=user.id,
        attempted_uci=result["attempted_uci"], attempted_san=result["attempted_san"],
        eval_after_cp=result["eval_after_cp"], mate=result["mate"],
        best_eval_cp=result["best_eval_cp"], loss_vs_best=result["loss_vs_best"],
        classification=result["classification"], score=result["score"],
        successful=success, hint_used=req.hint_used,
    )
    db.add(attempt)
    # Atomic monotonic update: parallel replay requests cannot regress solved
    # to in_progress, nor multiply the per-position positive contribution.
    await db.execute(
        update(GameMistake)
        .where(GameMistake.id == row.id, GameMistake.user_id == user.id)
        .values(
            status=case(
                (GameMistake.status == "solved", "solved"),
                else_="solved" if success else "in_progress",
            ),
            best_move_uci=func.coalesce(GameMistake.best_move_uci, result["best_move_uci"]),
            updated_at=func.now(),
        )
    )
    await db.commit()
    final_status = await db.scalar(
        select(GameMistake.status).where(GameMistake.id == row.id, GameMistake.user_id == user.id)
    )
    return {**result, "successful": success, "hint_used": req.hint_used, "status": final_status}
