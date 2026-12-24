"""REST and WebSocket endpoints for PvP puzzle duels."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from backend.api_gateway import state
from backend.api_gateway.usage import allow_social
from backend.api_gateway.ws_auth import authenticate_socket
from backend.db.session import async_session_factory as get_db_session
from backend.models.user import User
from backend.services.puzzle_duel import (
    DuelError,
    DuelOutcome,
    PuzzleDuelRoom,
    puzzle_duel_manager,
)
from backend.services.puzzle_review import record_attempt

router = APIRouter(tags=["PuzzleDuel"])
logger = logging.getLogger(__name__)

DuelFormat = Literal["series", "penalty"]


class DuelFormatRequest(BaseModel):
    format: DuelFormat = "series"


async def _authenticate_socket(token: str | None) -> tuple[User | None, str]:
    return await authenticate_socket(token)


def _puzzle_pool() -> list:
    base = state.puzzle_base
    if isinstance(base, dict):
        puzzles = base.get("puzzles")
        if isinstance(puzzles, list):
            return puzzles
        return list(puzzles or [])
    if isinstance(base, list):
        return base
    return []


def _require_pool() -> list[dict]:
    pool = _puzzle_pool()
    if not pool:
        raise HTTPException(503, "База паззлов не загружена")
    return pool


async def _save_attempts(attempts) -> None:
    if not attempts:
        return
    try:
        async with get_db_session() as db:
            for item in attempts:
                await record_attempt(
                    db,
                    user_id=item.user_id,
                    puzzle_id=item.puzzle_id,
                    correct=item.correct,
                    hint_used=False,
                    step=1,
                )
            await db.commit()
    except Exception:
        logger.exception("Unable to persist puzzle duel attempts")


async def _dispatch(room: PuzzleDuelRoom, outcome: DuelOutcome, now: float) -> None:
    await _save_attempts(outcome.attempts)
    snapshots: dict[str, dict] = {}
    for event in outcome.events:
        recipients = event.get("to", ("host", "guest"))
        payload = {key: value for key, value in event.items() if key != "to"}
        for role in recipients:
            if role not in snapshots:
                snapshots[role] = room.public_for_role(role, now)
            player = room.player(role)
            socket = player.websocket
            if socket is None:
                continue
            try:
                await socket.send_json({**payload, "data": snapshots[role]})
            except Exception:
                player.websocket = None


async def _send_error(
    socket: WebSocket, error: dict, room: PuzzleDuelRoom | None = None, role: str | None = None,
    now: float | None = None,
) -> None:
    payload = {
        "type": "error",
        "status": error.get("status", 400),
        "code": error.get("code", "error"),
        "message": error.get("message", "Ошибка"),
    }
    if room is not None and role is not None and now is not None:
        payload["data"] = room.public_for_role(role, now)
    try:
        await socket.send_json(payload)
    except Exception:
        logger.debug("Could not send duel update")


async def _notify_room_closed(room: PuzzleDuelRoom) -> None:
    for role in ("host", "guest"):
        player = room.player(role)
        socket = player.websocket
        if socket is None:
            continue
        try:
            await socket.send_json({"type": "room_closed", "reason": "cancelled"})
        except Exception:
            player.websocket = None


@router.post("/api/pvp/puzzle-duels/rooms")
async def create_duel_room(payload: DuelFormatRequest, user: User = Depends(allow_social)):
    pool = _require_pool()
    async with puzzle_duel_manager.lock:
        try:
            room = puzzle_duel_manager.create(
                user.id, user.nickname or user.login, user.elo, payload.format, pool,
            )
        except DuelError as error:
            raise HTTPException(error.status, error.message) from error
        return {
            "game_id": room.game_id,
            "room_code": room.game_id,
            "format": room.format,
            "host_id": room.host_id,
        }


@router.get("/api/pvp/puzzle-duels/lobby")
async def duel_lobby(
    duel_format: DuelFormat = Query(..., alias="format"),
    _user: User = Depends(allow_social),
):
    async with puzzle_duel_manager.lock:
        puzzle_duel_manager.cleanup()
        return {"rooms": puzzle_duel_manager.list_open(duel_format)}


@router.post("/api/pvp/puzzle-duels/quick")
async def duel_quick(payload: DuelFormatRequest, user: User = Depends(allow_social)):
    pool = _require_pool()
    async with puzzle_duel_manager.lock:
        now = time.monotonic()
        room = puzzle_duel_manager.join_open(
            user.id, user.nickname or user.login, user.elo, payload.format,
        )
        joined = room is not None
        if room is None:
            try:
                room = puzzle_duel_manager.create(
                    user.id, user.nickname or user.login, user.elo, payload.format, pool, matchmaking=True,
                )
            except DuelError as error:
                raise HTTPException(error.status, error.message) from error
        else:
            outcome = room.maybe_start(now)
            await _dispatch(room, outcome, now)
        return {
            "game_id": room.game_id,
            "room_code": room.game_id,
            "format": room.format,
            "joined": joined,
        }


@router.post("/api/pvp/puzzle-duels/rooms/{code}/join")
async def join_duel_room(code: str, user: User = Depends(allow_social)):
    async with puzzle_duel_manager.lock:
        room = puzzle_duel_manager.rooms.get(code.upper())
        if room is None:
            raise HTTPException(404, "Комната не найдена или уже закрыта")
        now = time.monotonic()
        outcome = room.update_timers(now)
        role = room.role_of(user.id)
        if role is None:
            if room.open_seat == "guest" and room.phase == "waiting":
                puzzle_duel_manager.claim(room, user.id, user.nickname or user.login, user.elo)
                role = "guest"
            else:
                raise HTTPException(409, "Дуэль недоступна")
        started = room.maybe_start(now)
        outcome.events.extend(started.events)
        outcome.attempts.extend(started.attempts)
        await _dispatch(room, outcome, now)
        return room.public_for_role(role, now)


@router.get("/api/pvp/puzzle-duels/rooms/{code}")
async def get_duel_room(code: str, user: User = Depends(allow_social)):
    async with puzzle_duel_manager.lock:
        room = puzzle_duel_manager.rooms.get(code.upper())
        if room is None:
            raise HTTPException(404, "Комната не найдена или уже закрыта")
        role = room.role_of(user.id)
        if role is None:
            raise HTTPException(404, "Комната не найдена или уже закрыта")
        now = time.monotonic()
        outcome = room.update_timers(now)
        if outcome.events or outcome.attempts:
            await _dispatch(room, outcome, now)
        return room.public_for_role(role, now)


@router.delete("/api/pvp/puzzle-duels/rooms/{code}", status_code=204)
async def delete_duel_room(code: str, user: User = Depends(allow_social)):
    async with puzzle_duel_manager.lock:
        room = puzzle_duel_manager.rooms.get(code.upper())
        if room is None:
            return
        if room.host_id != user.id or room.phase != "waiting" or room.open_seat != "guest":
            raise HTTPException(
                403,
                "Отменить комнату может только её создатель до подключения соперника",
            )
        puzzle_duel_manager.rooms.pop(room.game_id, None)
        await _notify_room_closed(room)


@router.websocket("/ws/pvp/puzzle-duels/{code}")
async def puzzle_duel_socket(websocket: WebSocket, code: str):
    offered_protocols = websocket.headers.get("sec-websocket-protocol", "").split(",")
    token = next(
        (protocol.strip()[7:] for protocol in offered_protocols if protocol.strip().startswith("access.")),
        None,
    )
    await websocket.accept(subprotocol="gigachess")
    user, auth_error = await _authenticate_socket(token)
    if user is None:
        await websocket.close(code=4401, reason=auth_error[:120])
        return
    role: str | None = None
    previous = None
    room = None
    try:
        async with puzzle_duel_manager.lock:
            room = puzzle_duel_manager.rooms.get(code.upper())
            if room is None:
                await websocket.close(code=4404, reason="Комната не найдена")
                return
            now = time.monotonic()
            role = room.role_of(user.id)
            if role is None:
                if room.phase == "waiting" and room.open_seat == "guest":
                    puzzle_duel_manager.claim(room, user.id, user.nickname or user.login, user.elo)
                    role = "guest"
                else:
                    await websocket.close(code=4403, reason="Комната уже занята")
                    return
            outcome = room.update_timers(now)
            player = room.player(role)
            previous = player.websocket
            player.websocket = websocket
            room.accepted.add(user.id)
            room.touch()
            started = room.maybe_start(now)
            outcome.events.extend(started.events)
            outcome.attempts.extend(started.attempts)
            await websocket.send_json({"type": "state", "data": room.public_for_role(role, now)})
            other_role = room.other_role(role)
            other_player = room.player(other_role)
            other_socket = other_player.websocket
            if other_socket is not None:
                try:
                    await other_socket.send_json({
                        "type": "player_status",
                        "user_id": user.id,
                        "connected": True,
                        "data": room.public_for_role(other_role, now),
                    })
                except Exception:
                    other_player.websocket = None
            if outcome.events or outcome.attempts:
                await _dispatch(room, outcome, now)

        if previous is not None:
            try:
                await previous.close(code=4409, reason="Дуэль открыта в другой вкладке")
            except (RuntimeError, WebSocketDisconnect, OSError):
                logger.debug("Previous duel connection already closed")

        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_json(), timeout=1.0)
            except TimeoutError:
                async with puzzle_duel_manager.lock:
                    current = room.player(role)
                    if current.websocket is not websocket:
                        break
                    now = time.monotonic()
                    outcome = room.update_timers(now)
                    if outcome.events or outcome.attempts:
                        await _dispatch(room, outcome, now)
                    puzzle_duel_manager.cleanup()
                continue
            except (ValueError, TypeError):
                continue
            if not isinstance(raw, dict):
                continue
            action = raw.get("action")
            async with puzzle_duel_manager.lock:
                current = room.player(role)
                if current.websocket is not websocket:
                    continue
                room.touch()
                now = time.monotonic()
                if action == "sync":
                    outcome = room.update_timers(now)
                    if outcome.events or outcome.attempts:
                        await _dispatch(room, outcome, now)
                    try:
                        await websocket.send_json({"type": "state", "data": room.public_for_role(role, now)})
                    except Exception:
                        break
                    continue
                if action == "move":
                    outcome = room.apply_move(
                        role, str(raw.get("puzzle_id", "")), str(raw.get("move", "")), now,
                    )
                elif action == "resign":
                    outcome = room.resign(role, now)
                elif action in ("rematch", "rematch_decline", "rematch_cancel"):
                    outcome = puzzle_duel_manager.rematch_action(
                        room, user.id, action, now, _puzzle_pool(),
                    )
                else:
                    await _send_error(
                        websocket,
                        {"status": 400, "code": "invalid_action", "message": "Неизвестное действие"},
                        room, role, now,
                    )
                    continue
                if outcome.events or outcome.attempts:
                    await _dispatch(room, outcome, now)
                if outcome.error:
                    await _send_error(websocket, outcome.error, room, role, now)
    except WebSocketDisconnect:
        logger.debug("Duel client disconnected")
    finally:
        if role is not None and room is not None:
            async with puzzle_duel_manager.lock:
                player = room.player(role)
                if player.websocket is websocket:
                    player.websocket = None
                    room.touch()
                    other_role = room.other_role(role)
                    other_player = room.player(other_role)
                    other_socket = other_player.websocket
                    if other_socket is not None:
                        try:
                            await other_socket.send_json({
                                "type": "player_status",
                                "user_id": user.id,
                                "connected": False,
                                "data": room.public_for_role(other_role, time.monotonic()),
                            })
                        except Exception:
                            other_player.websocket = None
                puzzle_duel_manager.cleanup()
