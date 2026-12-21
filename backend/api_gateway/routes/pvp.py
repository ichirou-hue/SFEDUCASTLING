"""Private player-vs-player rooms and their authenticated WebSocket channel."""

from __future__ import annotations

import asyncio
import logging

import jwt
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.security import decode_access_token
from backend.db.session import async_session_factory as get_db_session
from backend.models.user import AuthSession, User
from backend.services.auth_sessions import session_is_idle
from backend.services.pvp import PvpPlayer, PvpRoom, pvp_manager
from backend.services.pvp_history import record_pvp_game

router = APIRouter(tags=["PvP"])
logger = logging.getLogger(__name__)


async def _save_finished_room(room: PvpRoom) -> None:
    if not room.game_over or room.history_saved:
        return
    try:
        saved = await record_pvp_game(room)
    except Exception:
        logger.exception("Unable to persist finished PvP game %s", room.game_id)
        return
    if saved or not room.board.move_stack:
        room.history_saved = True


class CreateRoomRequest(BaseModel):
    color: str = Field(default="white", pattern="^(white|black|random)$")
    time_control: int = Field(default=180, ge=60, le=3600)
    increment: int = Field(default=2, ge=0, le=60)


@router.post("/api/pvp/rooms")
async def create_room(payload: CreateRoomRequest, user: User = Depends(get_current_user)):
    room, color = pvp_manager.create(
        user.id, user.nickname or user.login, user.elo,
        payload.color, payload.time_control, payload.increment,
    )
    return {"game_id": room.game_id, "room_code": room.game_id, "color": color,
            "time_control": room.base_time, "increment": room.increment}


@router.get("/api/pvp/lobby", response_model=dict)
async def pvp_lobby(user: User = Depends(get_current_user), time_control: int | None = None):
    """GET /api/pvp/lobby - список открытых комнат (авторизация)."""
    rooms = await pvp_manager.list_open(time_control=time_control)
    return {"rooms": rooms}


class JoinRequest(BaseModel):
    name: str | None = Field(default=None, max_length=64)
    time_control: int | None = None


@router.post("/api/pvp/quick", response_model=dict)
async def pvp_quick(user: User = Depends(get_current_user), payload: JoinRequest = Depends()):
    """POST /api/pvp/quick - присоединиться в очередь или создать комнату."""
    # Try to join an existing open room
    room_color_tuple = await pvp_manager.join_open(
        user.id, user.nickname or user.login, user.elo,
        time_control=payload.time_control,
    )
    if room_color_tuple is not None:
        room, color = room_color_tuple
        return {
            "game_id": room.game_id,
            "room_code": room.game_id,
            "color": color,
            "time_control": room.base_time,
            "increment": room.increment,
            "joined": True,
        }
    # No suitable room: create a new one with default time control 300+2
    default_tc = 300
    default_inc = 2
    room, color = pvp_manager.create(
        user.id, user.nickname or user.login, user.elo,
        "random", default_tc, default_inc,
    )
    return {
        "game_id": room.game_id,
        "room_code": room.game_id,
        "color": color,
        "time_control": room.base_time,
        "increment": room.increment,
        "joined": False,
    }


async def _authenticate_socket(token: str | None) -> tuple[User | None, str]:
    if not token:
        return None, "Требуется авторизация"
    try:
        payload = decode_access_token(token)
        user_id = int(payload["sub"])
        session_id = payload.get("sid")
        if not isinstance(session_id, str) or len(session_id) != 32:
            return None, "Сессия завершена"
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        return None, "Токен недействителен или истёк"
    async with get_db_session() as db:
        user = await db.get(User, user_id)
        session = await db.get(AuthSession, session_id)
        if (user is None or session is None or session.user_id != user_id or session.revoked
                or payload.get("tv") != user.token_version):
            return None, "Сессия завершена"
        if session_is_idle(session.last_activity_at, user.effective_role):
            return None, "Сессия истекла из-за неактивности"
        return user, ""


@router.get("/api/pvp/rooms/{game_id}")
async def get_room(game_id: str, _user: User = Depends(get_current_user)):
    room = pvp_manager.rooms.get(game_id.upper())
    if room is None:
        raise HTTPException(status_code=404, detail="Комната не найдена или уже закрыта")
    async with pvp_manager.lock:
        snapshot = room.public()
        await _save_finished_room(room)
    return snapshot


@router.delete("/api/pvp/rooms/{game_id}", status_code=204)
async def delete_room(game_id: str, user: User = Depends(get_current_user)):
    room = pvp_manager.rooms.get(game_id.upper())
    if room is None:
        return
    if room.host_id != user.id or room.open_seat is None or room.game_over:
        raise HTTPException(
            status_code=403,
            detail=(
                "Отменить комнату может только её создатель "
                "до подключения соперника"
            ),
        )
    pvp_manager.rooms.pop(room.game_id, None)
    await pvp_manager.send_room(room, {"type": "room_closed", "reason": "cancelled"})
    return


@router.websocket("/ws/pvp/{game_id}")
async def pvp_socket(websocket: WebSocket, game_id: str):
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
    room = pvp_manager.rooms.get(game_id.upper())
    if room is None:
        await websocket.close(code=4404, reason="Комната не найдена")
        return

    async with pvp_manager.lock:
        if room.open_seat and room.color_of(user.id) is None:
            pvp_manager.claim(room, user.id, user.nickname or user.login, user.elo)
        player = room.white if room.white.user_id == user.id else room.black if room.black.user_id == user.id else None
        if player:
            previous = player.websocket
            player.websocket = websocket
            room.accepted.add(user.id)
        else:
            previous = room.spectators.get(user.id)
            room.spectators[user.id] = websocket
        room.touch()
        await websocket.send_json({"type": "game_state", "data": room.public()})
        await pvp_manager.send_room(room, {"type": "player_status", "user_id": user.id,
                                           "connected": True, "data": room.public()}, exclude=websocket)

    try:
        if previous is not None:
            try:
                await previous.close(code=4409, reason="Игра открыта в другой вкладке.")
            except (RuntimeError, WebSocketDisconnect, OSError):
                pass
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_json(), timeout=1.0)
            except TimeoutError:
                async with pvp_manager.lock:
                    timeout = room.update_clock(asyncio.get_running_loop().time())
                    if timeout:
                        await pvp_manager.send_room(room, {"type": "game_over", "result": room.result,
                                                           "reason": room.reason, "data": room.public()})
                        await _save_finished_room(room)
                    pvp_manager.cleanup()
                continue
            if not isinstance(raw, dict):
                continue
            action = raw.get("action")
            async with pvp_manager.lock:
                color = room.color_of(user.id)
                if color is None or player is None or player.websocket is not websocket:
                    continue
                room.touch()
                now = asyncio.get_running_loop().time()
                if room.update_clock(now):
                    await pvp_manager.send_room(room, {"type": "game_over", "result": room.result,
                                                       "reason": room.reason, "data": room.public()})
                    await _save_finished_room(room)
                    continue
                if action == "move":
                    if room.waiting or room.game_over or room.board.turn != (color == "white"):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Сейчас нельзя сделать ход.",
                        })
                        continue
                    error = room.make_move(str(raw.get("move", "")), now)
                    if error:
                        await websocket.send_json({"type": "error", "message": error})
                        continue
                    event = "game_over" if room.game_over else "move_made"
                    await pvp_manager.send_room(room, {"type": event, "move": raw.get("move"),
                                                       "result": room.result, "reason": room.reason,
                                                       "data": room.public()})
                    await _save_finished_room(room)
                elif action == "resign" and not room.waiting and not room.game_over:
                    room.end("0-1" if color == "white" else "1-0", "resignation")
                    await pvp_manager.send_room(room, {"type": "game_over", "result": room.result,
                                                       "reason": room.reason, "data": room.public()})
                    await _save_finished_room(room)
                elif action in ("takeback_offer", "takeback_accept", "takeback_decline", "takeback_cancel"):
                    if room.takeback(action, user.id, raw.get("revision"), now):
                        await pvp_manager.send_room(room, {"type": action, "by": user.id, "data": room.public()})
                    else:
                        await websocket.send_json({"type": "error", "message": "Отмена хода уже недоступна.",
                                                   "data": room.public()})
                elif (action == "draw_offer" and not room.waiting and not room.game_over
                      and room.draw_offered_by is None and room.takeback_by is None):
                    room.draw_offered_by = user.id
                    await pvp_manager.send_room(room, {"type": "draw_offered", "by": user.id, "data": room.public()})
                elif action == "draw_decline" and room.draw_offered_by not in (None, user.id):
                    room.draw_offered_by = None
                    await pvp_manager.send_room(room, {"type": "draw_declined", "by": user.id, "data": room.public()})
                elif action == "draw_accept" and room.draw_offered_by not in (None, user.id) and not room.game_over:
                    room.end("1/2-1/2", "draw_agreement")
                    await pvp_manager.send_room(room, {"type": "game_over", "result": room.result,
                                                       "reason": room.reason, "data": room.public()})
                    await _save_finished_room(room)
                elif action == "rematch_decline" and room.rematch_offered_by not in (None, user.id):
                    room.rematch_offered_by = None
                    await pvp_manager.send_room(room, {"type": "rematch_declined", "by": user.id, "data": room.public()})
                elif action == "rematch" and room.game_over and room.open_seat is None:
                    if room.rematch_id or room.rematch_offered_by == user.id:
                        continue
                    if room.rematch_offered_by is None:
                        room.rematch_offered_by = user.id
                        await pvp_manager.send_room(room, {"type": "rematch_offered", "by": user.id,
                                                           "data": room.public()})
                        continue
                    code = pvp_manager.new_code()
                    white = PvpPlayer(room.black.user_id, room.black.name, room.black.elo)
                    black = PvpPlayer(room.white.user_id, room.white.name, room.white.elo)
                    pvp_manager.rooms[code] = PvpRoom(code, white, black, user.id, room.base_time, room.increment, True)
                    room.rematch_id = code
                    room.rematch_offered_by = None
                    await pvp_manager.send_room(room, {"type": "rematch", "game_id": code,
                                                       "by": user.id, "data": room.public()})
    except WebSocketDisconnect:
        pass
    finally:
        async with pvp_manager.lock:
            if room.white.websocket is websocket:
                room.white.websocket = None
            if room.black.websocket is websocket:
                room.black.websocket = None
            if room.spectators.get(user.id) is websocket:
                room.spectators.pop(user.id, None)
            if (player and player.websocket is None) or (not player and user.id not in room.spectators):
                room.touch()
                await pvp_manager.send_room(room, {"type": "player_status", "user_id": user.id,
                                               "connected": False, "data": room.public()})
