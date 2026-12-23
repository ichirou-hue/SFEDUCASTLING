"""Self-service recovery of errors from previously played chess games."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.rate_limit import limiter
from backend.db.session import get_db
from backend.models.user import User
from backend.services.game_mistake_recovery import (
    acquire_recovery, import_local_games, recover_persisted_games, recovery_overview,
)

router = APIRouter(prefix='/api/game/mistakes', tags=['game-mistakes'])


class LocalGame(BaseModel):
    client_game_id: str = Field(min_length=4, max_length=128)
    moves: list[str] = Field(min_length=2, max_length=240)
    player_color: Literal['w', 'b']
    elo: int | None = Field(default=None, ge=0, le=4000)
    result: Literal['1-0', '0-1', '1/2-1/2', '*']
    played_at: datetime | None = None


class LocalImport(BaseModel):
    games: list[LocalGame] = Field(min_length=1, max_length=30)


@router.get('/recovery')
async def recovery_status(db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    return await recovery_overview(db, user.id)


@router.post('/recovery')
@limiter.limit('3/minute')
async def start_recovery(request: Request, background_tasks: BackgroundTasks,
                         response: Response,
                         user: User = Depends(get_current_user)):
    if not acquire_recovery(user.id, 'server'):
        return {'status': 'already_running', 'message': 'Анализ уже выполняется'}
    background_tasks.add_task(recover_persisted_games, user.id)
    return {'status': 'scheduled', 'message': 'Проверка старых серверных партий запущена'}


@router.post('/import-local')
@limiter.limit('2/minute')
async def start_local_import(request: Request, body: LocalImport,
                             background_tasks: BackgroundTasks,
                             response: Response,
                             user: User = Depends(get_current_user)):
    if not acquire_recovery(user.id, 'import'):
        return {'status': 'already_running', 'message': 'Сначала дождитесь текущей проверки'}
    # Pydantic types and chess legality are validated before DB writes;
    # the background job is idempotent and uses the authenticated owner.
    background_tasks.add_task(import_local_games, user.id,
                              [game.model_dump() for game in body.games])
    return {'status': 'scheduled', 'received': len(body.games),
            'message': 'Импорт партий из этого браузера запущен'}
