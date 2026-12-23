from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field

import chess
from fastapi import WebSocket


ROOM_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


@dataclass
class PvpPlayer:
    user_id: int | None
    name: str
    elo: int | None
    websocket: WebSocket | None = None

    def public(self) -> dict:
        return {"user_id": self.user_id, "display_name": self.name,
                "elo": self.elo if self.user_id is not None else None,
                "connected": self.websocket is not None}


@dataclass
class PvpRoom:
    game_id: str
    white: PvpPlayer
    black: PvpPlayer
    host_id: int
    base_time: int
    increment: int
    requires_acceptance: bool = False
    accepted: set[int] = field(default_factory=set)
    board: chess.Board = field(default_factory=chess.Board)
    white_time: float = 0
    black_time: float = 0
    last_move_at: float | None = None
    game_over: bool = False
    history_saved: bool = False
    result: str | None = None
    reason: str | None = None
    draw_offered_by: int | None = None
    revision: int = 0
    takeback_by: int | None = None
    rematch_offered_by: int | None = None
    rematch_id: str | None = None
    spectators: dict[int, WebSocket] = field(default_factory=dict)
    matchmaking: bool = False
    created_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.white_time = float(self.base_time)
        self.black_time = float(self.base_time)

    @property
    def open_seat(self) -> str | None:
        if self.white.user_id is None:
            return "white"
        if self.black.user_id is None:
            return "black"
        return None

    @property
    def waiting(self) -> bool:
        if self.open_seat:
            return True
        return self.requires_acceptance and not {self.white.user_id, self.black.user_id}.issubset(self.accepted)

    def color_of(self, user_id: int) -> str | None:
        if self.white.user_id == user_id:
            return "white"
        if self.black.user_id == user_id:
            return "black"
        return None

    def touch(self) -> None:
        self.last_activity_at = time.monotonic()

    def update_clock(self, now: float) -> str | None:
        if self.game_over or self.last_move_at is None:
            return None
        elapsed = max(0.0, now - self.last_move_at)
        self.last_move_at = now
        if self.board.turn == chess.WHITE:
            self.white_time -= elapsed
            if self.white_time <= 0:
                self.white_time = 0
                self.end("0-1", "timeout")
                return "timeout_white"
        else:
            self.black_time -= elapsed
            if self.black_time <= 0:
                self.black_time = 0
                self.end("1-0", "timeout")
                return "timeout_black"
        return None

    def make_move(self, uci: str, now: float) -> str | None:
        if self.game_over:
            return "Партия уже завершена"
        if self.update_clock(now):
            return "Время вышло"
        try:
            move = chess.Move.from_uci(uci)
        except (ValueError, TypeError):
            return "Некорректный ход"
        if move not in self.board.legal_moves:
            return "Недопустимый ход"
        mover = self.board.turn
        self.board.push(move)
        self.touch()
        if mover == chess.WHITE:
            self.white_time += self.increment
        else:
            self.black_time += self.increment
        self.last_move_at = now
        self.draw_offered_by = None
        self.takeback_by = None
        self.revision += 1
        if self.board.is_checkmate():
            self.end("1-0" if self.board.turn == chess.BLACK else "0-1", "checkmate")
        elif self.board.is_stalemate():
            self.end("1/2-1/2", "stalemate")
        elif self.board.is_insufficient_material():
            self.end("1/2-1/2", "insufficient_material")
        elif self.board.can_claim_fifty_moves():
            self.end("1/2-1/2", "fifty_moves")
        elif self.board.can_claim_threefold_repetition():
            self.end("1/2-1/2", "threefold_repetition")
        return None

    def takeback(self, action: str, user_id: int, revision: int, now: float) -> bool:
        """Only the last mover can ask. Time spent deciding is never refunded."""
        color = self.color_of(user_id)
        if (not color or self.game_over or self.waiting or not self.board.move_stack
                or revision != self.revision or self.draw_offered_by is not None):
            return False
        if action == "takeback_offer":
            if self.takeback_by is not None or self.board.turn == (color == "white"):
                return False
            self.takeback_by = user_id
        elif self.takeback_by is None:
            return False
        elif action == "takeback_cancel" and user_id == self.takeback_by:
            self.takeback_by = None
        elif action == "takeback_decline" and user_id != self.takeback_by:
            self.takeback_by = None
        elif action == "takeback_accept" and user_id != self.takeback_by:
            self.board.pop()
            if self.board.turn == chess.WHITE:
                self.white_time -= self.increment
            else:
                self.black_time -= self.increment
            self.takeback_by = None
            self.last_move_at = now
        else:
            return False
        self.revision += 1
        self.touch()
        return True

    def end(self, result: str, reason: str) -> None:
        self.draw_offered_by = None
        self.takeback_by = None
        self.game_over, self.result, self.reason = True, result, reason
        self.last_move_at = None
        self.touch()

    def san_moves(self) -> list[str]:
        replay = chess.Board()
        result = []
        for move in self.board.move_stack:
            result.append(replay.san(move))
            replay.push(move)
        return result

    def public(self) -> dict:
        now = time.monotonic()
        self.update_clock(now)
        return {
            "game_id": self.game_id, "fen": self.board.fen(),
            "revision": self.revision, "takeback_by": self.takeback_by,
            "turn": "white" if self.board.turn else "black", "is_check": self.board.is_check(),
            "white_time": round(self.white_time, 1), "black_time": round(self.black_time, 1),
            "game_over": self.game_over, "result": self.result, "reason": self.reason,
            "waiting_opponent": self.waiting, "open_seat": self.open_seat,
            "white_player": self.white.public(), "black_player": self.black.public(),
            "time_control": self.base_time, "increment": self.increment,
            "host_id": self.host_id, "moves": self.san_moves(),
            "last_move": self.board.peek().uci() if self.board.move_stack else None,
            "clock_running": self.last_move_at is not None and not self.game_over,
            "rematch_offered_by": self.rematch_offered_by,
            "draw_offered_by": self.draw_offered_by, "rematch_id": self.rematch_id,
        }


class PvpManager:
    """In-memory room manager; deploy this API with a single worker."""

    def __init__(self) -> None:
        self.rooms: dict[str, PvpRoom] = {}
        self.lock = asyncio.Lock()

    def new_code(self) -> str:
        while True:
            code = "".join(secrets.choice(ROOM_CODE_ALPHABET) for _ in range(5))
            if code not in self.rooms:
                return code

    def create(
        self,
        user_id: int,
        name: str,
        elo: int | None,
        color: str,
        base_time: int,
        increment: int,
        *, matchmaking: bool = False,
    ) -> tuple[PvpRoom, str]:
        self.cleanup()
        if color == "random":
            color = secrets.choice(("white", "black"))
        room_id = self.new_code()
        host = PvpPlayer(user_id, name, elo)
        vacant = PvpPlayer(None, "", None)
        white, black = (host, vacant) if color == "white" else (vacant, host)
        room = PvpRoom(room_id, white, black, user_id, base_time, increment)
        room.matchmaking = matchmaking
        self.rooms[room_id] = room
        return room, color

    def claim(self, room: PvpRoom, user_id: int, name: str, elo: int | None) -> bool:
        if room.open_seat is None or room.color_of(user_id):
            return False
        seat = room.white if room.open_seat == "white" else room.black
        seat.user_id, seat.name, seat.elo = user_id, name, elo
        room.touch()
        return True

    async def send_room(self, room: PvpRoom, event: dict, exclude: WebSocket | None = None) -> None:
        for player in (room.white, room.black):
            socket = player.websocket
            if socket is not None and socket is not exclude:
                try:
                    await socket.send_json(event)
                except Exception:
                    player.websocket = None
        for socket in list(room.spectators.values()):
            if socket is exclude:
                continue
            try:
                await socket.send_json(event)
            except Exception:
                for user_id, candidate in list(room.spectators.items()):
                    if candidate is socket:
                        room.spectators.pop(user_id, None)

    def cleanup(self) -> None:
        now = time.monotonic()
        for code, room in list(self.rooms.items()):
            ttl = 900 if room.game_over else 1800
            no_connections = (
                room.white.websocket is None
                and room.black.websocket is None
                and not room.spectators
            )
            if now - room.last_activity_at > ttl and no_connections:
                self.rooms.pop(code, None)

    async def list_open(self, *, time_control: int | None = None) -> list[dict]:
        """Return list of open rooms (free seat, not finished), sorted by creation time.

        Rooms waiting for a second player older than 30 minutes are excluded.
        Read-only snapshot under the lock, no mutations.
        """
        async with self.lock:
            now = time.monotonic()
            rooms = []
            for room in self.rooms.values():
                if not room.matchmaking or room.game_over:
                    continue
                if room.open_seat is None:
                    continue
                if now - room.created_at > 1800:
                    continue
                if time_control is not None and room.base_time != time_control:
                    continue
                # host is the creator of the room
                host = room.white if room.white.user_id == room.host_id else room.black
                # created_at - монотонное время процесса, наружу его не отдаём:
                # клиенту нужны только код комнаты и сколько она уже ждёт.
                rooms.append((room.created_at, {
                    "game_id": room.game_id,
                    "host_name": host.name,
                    "host_elo": host.elo,
                    "time_control": room.base_time,
                    "increment": room.increment,
                    "waiting_seconds": int(now - room.created_at),
                }))
            # sort by created_at ascending (oldest first)
            rooms.sort(key=lambda entry: entry[0])
            return [room for _, room in rooms]

    async def join_open(self, user_id: int, name: str, elo: int | None, *, time_control: int | None = None) -> tuple[PvpRoom, str] | None:
        """Find first suitable open room and seat the user as second player."""
        async with self.lock:
            for room in self.rooms.values():
                if not room.matchmaking or room.game_over or time.monotonic() - room.created_at > 1800:
                    continue
                if room.open_seat is None:
                    continue
                if time_control is not None and room.base_time != time_control:
                    continue
                if room.color_of(user_id) is not None:
                    continue
                if room.host_id == user_id:
                    continue
                # capture the free seat before claiming (claim clears open_seat)
                color = room.open_seat
                if not self.claim(room, user_id, name, elo):
                    continue
                return room, color
            return None


pvp_manager = PvpManager()
