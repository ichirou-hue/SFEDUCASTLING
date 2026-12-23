"""Матчи за повышение. Клиент передаёт один ход, сервер ведёт всю партию."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.exc import StaleDataError

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.band_tournament import BandTournament
from backend.models.rating_history import RatingHistory
from backend.models.tournament_match import TournamentMatch
from backend.models.user import User
from backend.services.assessment import RATING_GROUPS
from backend.services.band_tournament import (
    CUPS, MAX_BAND, START_RATING, BotUnavailable, InvalidMove, advance, band_index, play_turn,
)
from backend.services.rating import INITIAL_RD
from backend.services.tournament_training import final_access

router = APIRouter(prefix="/api/band-tournament", tags=["band-tournament"])


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=0, strict=True)


class Play(Action):
    uci: str = Field(pattern=r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def empty(user_id: int) -> BandTournament:
    return BandTournament(user_id=user_id, stage=0, active=False, version=0, moves=[])


def check_final(access: dict) -> None:
    if access["wins"] == access["wins_required"] and not access["unlocked"]:
        raise HTTPException(403, "Заверши учебные модули текущей корзины, чтобы сыграть финал.")


def snapshot(row: BandTournament, user: User, access: dict | None) -> dict:
    i = band_index(user.elo)
    levels = CUPS[i] if i < MAX_BAND else ()
    return {
        "band": RATING_GROUPS[i]["id"], "name": RATING_GROUPS[i]["title"],
        "next_name": RATING_GROUPS[i + 1]["title"] if levels else None,
        "stage": row.stage, "version": row.version, "active": row.active,
        "moves": row.moves, "levels": levels, "final_access": access,
        "opponent_elo": levels[row.stage] if levels else None,
        "last_result": row.last_result, "last_level": row.last_level,
        "rating": user.elo or START_RATING, "complete": not levels,
        "thresholds": [START_RATING, *(cup[-1] for cup in CUPS)],
    }


def stale():
    return HTTPException(409, "Партия изменилась. Обновите турнир.")


async def locked(db: AsyncSession, user_id: int, version: int, active: bool):
    # Сначала берём блокировку игрока, как при пересчёте рейтинга PvP.
    user = await db.scalar(
        select(User).where(User.id == user_id).with_for_update().execution_options(populate_existing=True)
    )
    if user is None:
        raise HTTPException(401, "Войдите в аккаунт.")
    if band_index(user.elo) >= MAX_BAND:
        raise HTTPException(409, "Вы уже на высшем уровне.")
    row = await db.scalar(
        select(BandTournament).where(BandTournament.user_id == user_id)
        .with_for_update().execution_options(populate_existing=True)
    )
    if row is None:
        if active or version:
            raise stale()
        row = empty(user_id)
        db.add(row)
    if row.version != version or row.active != active:
        raise stale()
    return row, user


async def save(db: AsyncSession, row: BandTournament, user: User, access: dict | None = None):
    uid, is_new = row.user_id, row.version == 0
    row.version += 1
    try:
        if access is None:
            with db.no_autoflush:
                access = await final_access(db, user.id, band_index(user.elo), row.stage)
        response = snapshot(row, user, access)
        await db.commit()
    except StaleDataError as exc:
        await db.rollback()
        raise stale() from exc
    except IntegrityError as exc:
        await db.rollback()
        if is_new and await db.get(BandTournament, uid) is not None:
            raise stale() from exc
        raise
    return response


async def finish(db: AsyncSession, row: BandTournament, user: User, result: str):
    old = band_index(user.elo)
    row.last_level = CUPS[old][row.stage]
    new, row.stage = advance(old, row.stage, result)
    row.active = False
    row.last_result = result
    if row.moves:
        # Сохранение партии и изменение версии проходят в одной транзакции.
        db.add(TournamentMatch(
            user_id=user.id, version=row.version + 1, elo=row.last_level, moves=list(row.moves),
            result={"win": "1-0", "draw": "1/2-1/2", "loss": "0-1", "resigned": "0-1"}[result],
        ))
    if new != old:
        rd = await db.scalar(
            select(RatingHistory.rd).where(RatingHistory.user_id == user.id)
            .order_by(RatingHistory.id.desc()).limit(1)
        )
        user.elo = RATING_GROUPS[new]["min"]
        user.skill_band = RATING_GROUPS[new]["id"]
        row.last_result = "promoted"
        db.add(RatingHistory(user_id=user.id, rating=user.elo, rd=rd or INITIAL_RD, source="tournament"))


@router.get("")
async def status(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    # Единый снимок позиции и рейтинга, в том числе при повышении в другой вкладке.
    player, row = (await db.execute(
        select(User, BandTournament)
        .outerjoin(BandTournament, BandTournament.user_id == User.id)
        .where(User.id == user.id).execution_options(populate_existing=True)
    )).one()
    row = row or empty(player.id)
    access = await final_access(db, player.id, band_index(player.elo), row.stage)
    return snapshot(row, player, access)


@router.post("/start")
async def start(req: Action, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    row, player = await locked(db, user.id, req.version, False)
    with db.no_autoflush:
        access = await final_access(db, player.id, band_index(player.elo), row.stage)
    check_final(access)
    row.active, row.moves, row.last_result, row.last_level = True, [], None, None
    if player.elo is None:
        player.elo = START_RATING
    player.skill_band = RATING_GROUPS[band_index(player.elo)]["id"]
    return await save(db, row, player, access)


@router.post("/resign")
async def resign(req: Action, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    row, player = await locked(db, user.id, req.version, True)
    await finish(db, row, player, "resigned")
    return await save(db, row, player)


@router.post("/move")
async def move(req: Play, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    uid, band = user.id, band_index(user.elo)
    current = await db.get(BandTournament, uid)
    if not current or not current.active or current.version != req.version or band >= MAX_BAND:
        raise stale()
    # Проверяем также финалы, начатые до обновления. Позиция сохраняется.
    if current.stage == len(CUPS[band]) - 1:
        check_final(await final_access(db, uid, band, current.stage))
    moves, level = list(current.moves), CUPS[band][current.stage]
    # Освобождаем подключение во время расчёта. Ответ применяем только к исходной позиции.
    await db.rollback()
    try:
        turn = await run_in_threadpool(play_turn, moves, req.uci, level)
    except InvalidMove as exc:
        raise HTTPException(422, str(exc)) from exc
    except BotUnavailable as exc:
        raise HTTPException(503, "Maia недоступна. Позиция сохранена, повторите ход.") from exc
    row, player = await locked(db, uid, req.version, True)
    if band_index(player.elo) != band:
        raise stale()
    # При расчёте хода транзакция отпускалась. Сверяем допуск перед записью
    # под блокировкой игрока, до начисления рейтинга.
    access = await final_access(db, uid, band, row.stage)
    check_final(access)
    row.moves = turn.moves
    if turn.result is not None:
        await finish(db, row, player, turn.result)
        if turn.result == "win":
            access = None  # Для нового этапа или корзины нужен новый снимок.
    return await save(db, row, player, access)
