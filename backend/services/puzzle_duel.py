"""In-memory puzzle duel rooms: format A (series) and format B (penalty).

The engine is synchronous and takes a monotonic timestamp via ``now``.
The FastAPI router owns WebSocket delivery and attempt persistence. Rooms
live in this process only, so the API must run with a single worker.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field

import chess
from fastapi import WebSocket

from backend.services.pvp import ROOM_CODE_ALPHABET

SERIES_LENGTH = 10
SERIES_DURATION = 600.0
SERIES_TARGETS = tuple(800 + index * 100 for index in range(SERIES_LENGTH))
SERIES_RATING_WINDOW = 150
PENALTY_ROUNDS = 5
PENALTY_ROUND_CAP = 1700
PENALTY_RATING_WINDOW = 150
PENALTY_WIDE_WINDOW = 300
ATTEMPT_SECONDS = 60.0
ROOM_TTL_OVER = 900
ROOM_TTL_ACTIVE = 1800
OPEN_ROOM_MAX_AGE = 1800
MAX_ROOMS = 5000
FORMATS = ("series", "penalty")


class DuelError(Exception):
    """Request-level failure that the router maps to an HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class AttemptRecord:
    user_id: int
    puzzle_id: str
    correct: bool


@dataclass
class DuelOutcome:
    events: list[dict] = field(default_factory=list)
    attempts: list[AttemptRecord] = field(default_factory=list)
    error: dict | None = None


@dataclass
class DuelPlayer:
    user_id: int | None
    name: str
    elo: int | None
    websocket: WebSocket | None = None
    index: int = 0
    results: list[bool] = field(default_factory=list)
    finished: bool = False
    board: chess.Board | None = None
    player_plies: int = 0

    def public(self, fmt: str, score: int) -> dict:
        data = {
            "user_id": self.user_id,
            "display_name": self.name if self.user_id is not None else "",
            "elo": self.elo if self.user_id is not None else None,
            "connected": self.websocket is not None,
            "score": score,
        }
        if fmt == "series":
            results = list(self.results)
            results.extend([None] * (SERIES_LENGTH - len(results)))
            data["index"] = self.index
            data["finished"] = self.finished
            data["results"] = results[:SERIES_LENGTH]
        return data


@dataclass
class PenaltyAttempt:
    role: str
    board: chess.Board
    deadline: float
    player_plies: int = 0


@dataclass
class MoveStep:
    kind: str  # solved | wrong | continue
    board: chess.Board
    reply: str | None = None


def _rating(puzzle: dict) -> int:
    try:
        return int(puzzle.get("rating") or 0)
    except (TypeError, ValueError):
        return 0


def _puzzle_id(puzzle: dict) -> str:
    return str(puzzle.get("id", ""))


def _has_solution(puzzle: dict) -> bool:
    return bool(str(puzzle.get("moves", "")).strip())


def valid_puzzles(puzzles: list[dict]) -> list[dict]:
    """Keep valid puzzles that have a non-empty solution line."""
    from backend.api_gateway.routes.learning import _is_puzzle_valid

    result: list[dict] = []
    for puzzle in puzzles or []:
        if not isinstance(puzzle, dict):
            continue
        if not _puzzle_id(puzzle) or not _has_solution(puzzle):
            continue
        if _is_puzzle_valid(puzzle):
            result.append(puzzle)
    return result


_valid_cache: dict[int, tuple[list[dict], list[dict]]] = {}


def validated_pool(puzzles: list[dict]) -> list[dict]:
    """Validate the catalog once per loaded puzzle list (identity-keyed cache)."""
    key = id(puzzles)
    cached = _valid_cache.get(key)
    if cached is not None and cached[0] is puzzles:
        return cached[1]
    if len(_valid_cache) > 16:
        _valid_cache.clear()
    valid = valid_puzzles(puzzles)
    _valid_cache[key] = (puzzles, valid)
    return valid


def _assemble_series(pool: list[dict]) -> list[dict]:
    if len(pool) < SERIES_LENGTH:
        return []
    used: set[str] = set()
    picked: list[dict] = []
    for target in SERIES_TARGETS:
        available = [puzzle for puzzle in pool if _puzzle_id(puzzle) not in used]
        if not available:
            return []
        window = [puzzle for puzzle in available if abs(_rating(puzzle) - target) <= SERIES_RATING_WINDOW]
        if window:
            choice = secrets.choice(window)
        else:
            closest = min(abs(_rating(puzzle) - target) for puzzle in available)
            ties = sorted(
                (puzzle for puzzle in available if abs(_rating(puzzle) - target) == closest),
                key=_puzzle_id,
            )
            choice = ties[0]
        used.add(_puzzle_id(choice))
        picked.append(choice)
    picked.sort(key=lambda puzzle: (_rating(puzzle), _puzzle_id(puzzle)))
    return picked


def build_series(puzzles: list[dict]) -> list[dict]:
    """Pick ten unique valid puzzles with non-decreasing difficulty."""
    return _assemble_series(valid_puzzles(puzzles))


def penalty_base(host_elo: int | None, guest_elo: int | None) -> int:
    values = [elo for elo in (host_elo, guest_elo) if elo is not None]
    average = sum(values) / len(values) if values else 1200
    base = int(average / 100 + 0.5) * 100
    return max(800, min(PENALTY_ROUND_CAP, base))


def penalty_target(base: int, round_number: int) -> int:
    return min(PENALTY_ROUND_CAP, base + (round_number - 1) * 100)


def pick_penalty_puzzle(pool: list[dict], base: int, round_number: int, used: set[str]) -> dict | None:
    """Pick the puzzle for a penalty round from unused validated puzzles."""
    available = [puzzle for puzzle in pool if _puzzle_id(puzzle) not in used]
    if not available:
        return None
    target = penalty_target(base, round_number)
    for window in (PENALTY_RATING_WINDOW, PENALTY_WIDE_WINDOW):
        candidates = [puzzle for puzzle in available if abs(_rating(puzzle) - target) <= window]
        if candidates:
            return secrets.choice(candidates)
    closest = min(abs(_rating(puzzle) - target) for puzzle in available)
    ties = sorted(
        (puzzle for puzzle in available if abs(_rating(puzzle) - target) == closest),
        key=_puzzle_id,
    )
    return ties[0]


def _step_move(puzzle: dict, board: chess.Board, player_plies: int, uci: str) -> MoveStep | None:
    """Apply a player's move along the solution line; None means illegal move."""
    try:
        move = chess.Move.from_uci(uci)
    except (ValueError, TypeError):
        return None
    if move not in board.legal_moves:
        return None
    line = [token.lower() for token in str(puzzle.get("moves", "")).split()]
    index = 2 * player_plies
    expected = line[index] if index < len(line) else None
    next_board = board.copy(stack=False)
    next_board.push(move)
    if expected is None or (uci != expected and not next_board.is_checkmate()):
        return MoveStep("wrong", next_board)
    if next_board.is_checkmate():
        return MoveStep("solved", next_board)
    reply: str | None = None
    if index + 1 < len(line):
        reply = line[index + 1]
        try:
            next_board.push_uci(reply)
        except ValueError:
            return MoveStep("wrong", next_board)
    if 2 * (player_plies + 1) < len(line) and not next_board.is_checkmate():
        return MoveStep("continue", next_board, reply)
    return MoveStep("solved", next_board, reply)


def _public_puzzle(puzzle: dict, fen: str | None = None) -> dict:
    return {
        "id": _puzzle_id(puzzle),
        "fen": fen or str(puzzle.get("fen", "")),
        "rating": _rating(puzzle),
        "themes": list(puzzle.get("themes") or []),
    }


@dataclass
class PuzzleDuelRoom:
    game_id: str
    format: str
    host: DuelPlayer
    guest: DuelPlayer
    host_id: int
    puzzle_pool: list[dict]
    matchmaking: bool = False
    requires_acceptance: bool = False
    accepted: set[int] = field(default_factory=set)
    phase: str = "waiting"  # waiting | playing | over
    started_at: float | None = None
    revision: int = 0
    scores: dict[str, int] = field(default_factory=lambda: {"host": 0, "guest": 0})
    result: dict | None = None
    rematch_offered_by: int | None = None
    rematch_id: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)
    used_puzzle_ids: set[str] = field(default_factory=set)
    series_puzzles: list[dict] = field(default_factory=list)
    series_deadline: float | None = None
    round_number: int = 0
    round_sudden_death: bool = False
    round_outcomes: dict[str, bool | None] = field(default_factory=lambda: {"host": None, "guest": None})
    round_first_mover: str | None = None
    round_active_role: str | None = None
    round_puzzle: dict | None = None
    attempt: PenaltyAttempt | None = None
    round_history: list[dict] = field(default_factory=list)

    @property
    def open_seat(self) -> str | None:
        return "guest" if self.guest.user_id is None else None

    @property
    def waiting_opponent(self) -> bool:
        return self.phase == "waiting"

    def role_of(self, user_id: int) -> str | None:
        if self.host.user_id == user_id:
            return "host"
        if self.guest.user_id == user_id:
            return "guest"
        return None

    def player(self, role: str) -> DuelPlayer:
        return self.host if role == "host" else self.guest

    @staticmethod
    def other_role(role: str) -> str:
        return "guest" if role == "host" else "host"

    def touch(self) -> None:
        self.last_activity_at = time.monotonic()

    @staticmethod
    def _event(event_type: str, to: tuple[str, ...], **fields) -> dict:
        return {"type": event_type, "to": to, **fields}

    @staticmethod
    def _error(status: int, code: str, message: str) -> dict:
        return {"status": status, "code": code, "message": message}

    def _start_penalty_round(self, now: float, number: int) -> bool:
        base = penalty_base(self.host.elo, self.guest.elo)
        puzzle = pick_penalty_puzzle(self.puzzle_pool, base, number, self.used_puzzle_ids)
        if puzzle is None:
            return False
        self.round_number = number
        self.round_sudden_death = number > PENALTY_ROUNDS
        self.round_outcomes = {"host": None, "guest": None}
        self.round_puzzle = puzzle
        self.used_puzzle_ids.add(_puzzle_id(puzzle))
        self.round_first_mover = "host" if number % 2 == 1 else "guest"
        self.round_active_role = self.round_first_mover
        self.attempt = PenaltyAttempt(
            role=self.round_first_mover,
            board=chess.Board(str(puzzle.get("fen", ""))),
            deadline=now + ATTEMPT_SECONDS,
        )
        return True

    def _new_penalty_attempt(self, role: str, now: float) -> None:
        self.round_active_role = role
        self.attempt = PenaltyAttempt(
            role=role,
            board=chess.Board(str(self.round_puzzle.get("fen", ""))) if self.round_puzzle else chess.Board(),
            deadline=now + ATTEMPT_SECONDS,
        )

    def maybe_start(self, now: float) -> DuelOutcome:
        outcome = DuelOutcome()
        if self.phase != "waiting":
            return outcome
        if self.host.user_id is None or self.guest.user_id is None:
            return outcome
        participants = {self.host.user_id, self.guest.user_id}
        if self.requires_acceptance and not participants.issubset(self.accepted):
            return outcome
        self.phase = "playing"
        self.started_at = now
        self.revision += 1
        self.touch()
        if self.format == "series":
            self.series_deadline = now + SERIES_DURATION
            for role in ("host", "guest"):
                player = self.player(role)
                player.index = 0
                player.results = []
                player.finished = False
                player.board = None
                player.player_plies = 0
        elif not self._start_penalty_round(now, 1):
            self.finish(None, "puzzles_exhausted")
            outcome.events.append(self._event("game_over", ("host", "guest"), result=self.result))
            return outcome
        outcome.events.append(self._event("match_started", ("host", "guest")))
        return outcome

    def finish(self, winner_role: str | None, reason: str, by_user_id: int | None = None) -> None:
        self.phase = "over"
        winner_user_id = None if winner_role is None else self.player(winner_role).user_id
        self.result = {
            "winner_role": winner_role,
            "winner_user_id": winner_user_id,
            "reason": reason,
            "score": {"host": self.scores["host"], "guest": self.scores["guest"]},
            "by_user_id": by_user_id,
        }
        self.attempt = None
        self.round_active_role = None
        self.revision += 1
        self.touch()

    def _score_winner(self) -> str | None:
        if self.scores["host"] > self.scores["guest"]:
            return "host"
        if self.scores["guest"] > self.scores["host"]:
            return "guest"
        return None

    def update_timers(self, now: float) -> DuelOutcome:
        outcome = DuelOutcome()
        if self.phase != "playing":
            return outcome
        if self.format == "series":
            if self.series_deadline is not None and now >= self.series_deadline:
                self.finish(self._score_winner(), "time")
                outcome.events.append(self._event("game_over", ("host", "guest"), result=self.result))
            return outcome
        if self.attempt is not None and now >= self.attempt.deadline:
            self._complete_penalty_attempt(self.attempt.role, False, "timeout", now, outcome)
        return outcome

    def apply_move(self, role: str, puzzle_id: str, uci: str, now: float) -> DuelOutcome:
        outcome = self.update_timers(now)
        if self.phase == "waiting":
            outcome.error = self._error(409, "waiting_opponent", "Матч ещё не начался")
            return outcome
        if self.phase == "over":
            outcome.error = self._error(409, "match_over", "Матч уже завершён")
            return outcome
        player = self.player(role)
        uci = uci.strip().lower()
        if self.format == "series":
            if player.finished or player.index >= len(self.series_puzzles):
                outcome.error = self._error(409, "stale_puzzle", "Задача уже сменилась")
                return outcome
            puzzle = self.series_puzzles[player.index]
            if _puzzle_id(puzzle) != str(puzzle_id):
                outcome.error = self._error(409, "stale_puzzle", "Задача уже сменилась")
                return outcome
            board = player.board if player.board is not None else chess.Board(str(puzzle.get("fen", "")))
            step = _step_move(puzzle, board, player.player_plies, uci)
            if step is None:
                outcome.error = self._error(422, "illegal_move", "Недопустимый ход")
                return outcome
            if step.kind == "continue":
                player.board = step.board
                player.player_plies += 1
                self.revision += 1
                self.touch()
                outcome.events.append(self._event(
                    "move_accepted", (role,), puzzle_id=_puzzle_id(puzzle), move=uci, reply=step.reply,
                ))
                return outcome
            correct = step.kind == "solved"
            player.results.append(correct)
            player.index += 1
            player.board = None
            player.player_plies = 0
            if player.index >= len(self.series_puzzles):
                player.finished = True
            if correct:
                self.scores[role] += 1
            self.revision += 1
            self.touch()
            outcome.attempts.append(AttemptRecord(player.user_id, _puzzle_id(puzzle), correct))
            outcome.events.append(self._event(
                "answer_result", ("host", "guest"), user_id=player.user_id,
                correct=correct, reason="solved" if correct else "wrong_move",
            ))
            if self.host.finished and self.guest.finished:
                self.finish(self._score_winner(), "series_complete")
                outcome.events.append(self._event("game_over", ("host", "guest"), result=self.result))
            return outcome
        if role != self.round_active_role or self.attempt is None or self.round_puzzle is None:
            outcome.error = self._error(409, "not_your_turn", "Сейчас ход соперника")
            return outcome
        puzzle = self.round_puzzle
        if _puzzle_id(puzzle) != str(puzzle_id):
            outcome.error = self._error(409, "stale_puzzle", "Задача уже сменилась")
            return outcome
        step = _step_move(puzzle, self.attempt.board, self.attempt.player_plies, uci)
        if step is None:
            outcome.error = self._error(422, "illegal_move", "Недопустимый ход")
            return outcome
        if step.kind == "continue":
            self.attempt.board = step.board
            self.attempt.player_plies += 1
            self.revision += 1
            self.touch()
            outcome.events.append(self._event(
                "move_accepted", (role,), puzzle_id=_puzzle_id(puzzle), move=uci, reply=step.reply,
            ))
            return outcome
        correct = step.kind == "solved"
        self._complete_penalty_attempt(role, correct, "solved" if correct else "wrong_move", now, outcome)
        return outcome

    def _complete_penalty_attempt(
        self, role: str, correct: bool, reason: str, now: float, outcome: DuelOutcome,
    ) -> None:
        puzzle = self.round_puzzle
        if puzzle is None:
            return
        player = self.player(role)
        other = self.other_role(role)
        self.round_outcomes[role] = bool(correct)
        if correct:
            self.scores[role] += 1
        self.attempt = None
        self.revision += 1
        self.touch()
        outcome.attempts.append(AttemptRecord(player.user_id, _puzzle_id(puzzle), bool(correct)))
        outcome.events.append(self._event(
            "answer_result", ("host", "guest"), user_id=player.user_id,
            correct=bool(correct), reason=reason,
        ))
        if self.round_outcomes[other] is None:
            self._new_penalty_attempt(other, now)
            outcome.events.append(self._event(
                "turn_started", ("host", "guest"), round=self.round_number, user_id=self.player(other).user_id,
            ))
            return
        self.round_history.append({
            "round": self.round_number,
            "sudden_death": self.round_sudden_death,
            "host": bool(self.round_outcomes["host"]),
            "guest": bool(self.round_outcomes["guest"]),
        })
        outcome.events.append(self._event(
            "round_finished", ("host", "guest"), round=self.round_number, sudden_death=self.round_sudden_death,
            outcomes={"host": bool(self.round_outcomes["host"]), "guest": bool(self.round_outcomes["guest"])},
            scores=dict(self.scores),
        ))
        if self.round_number >= PENALTY_ROUNDS and self.scores["host"] != self.scores["guest"]:
            end_reason = "rounds" if self.round_number == PENALTY_ROUNDS else "sudden_death"
            self.finish(self._score_winner(), end_reason)
            outcome.events.append(self._event("game_over", ("host", "guest"), result=self.result))
            return
        next_round = self.round_number + 1
        if not self._start_penalty_round(now, next_round):
            self.finish(None, "puzzles_exhausted")
            outcome.events.append(self._event("game_over", ("host", "guest"), result=self.result))
            return
        outcome.events.append(self._event(
            "round_started", ("host", "guest"), round=self.round_number, first_mover=self.round_first_mover,
        ))

    def resign(self, role: str, now: float) -> DuelOutcome:
        outcome = self.update_timers(now)
        if self.phase == "waiting":
            outcome.error = self._error(409, "waiting_opponent", "Матч ещё не начался")
            return outcome
        if self.phase == "over":
            outcome.error = self._error(409, "match_over", "Матч уже завершён")
            return outcome
        self.finish(self.other_role(role), "resignation", by_user_id=self.player(role).user_id)
        outcome.events.append(self._event("game_over", ("host", "guest"), result=self.result))
        return outcome

    def public_for_role(self, role: str, now: float) -> dict:
        viewer = self.player(role)
        players = {
            name: self.player(name).public(self.format, self.scores[name])
            for name in ("host", "guest")
        }
        snapshot = {
            "game_id": self.game_id,
            "format": self.format,
            "phase": self.phase,
            "revision": self.revision,
            "host_id": self.host_id,
            "you_role": role,
            "open_seat": self.open_seat,
            "waiting_opponent": self.waiting_opponent,
            "players": players,
            "series": None,
            "round": None,
            "puzzle": None,
            "result": self.result,
            "rematch_offered_by": self.rematch_offered_by,
            "rematch_id": self.rematch_id,
        }
        if self.format == "series":
            remaining = SERIES_DURATION
            if self.series_deadline is not None:
                remaining = max(0.0, self.series_deadline - now)
            snapshot["series"] = {
                "length": SERIES_LENGTH,
                "duration_seconds": int(SERIES_DURATION),
                "remaining": round(remaining, 1),
                "timer_running": self.phase == "playing" and self.series_deadline is not None,
                "puzzle_index": viewer.index,
                "finished": viewer.finished,
            }
            if self.phase == "playing" and not viewer.finished and viewer.index < len(self.series_puzzles):
                puzzle = self.series_puzzles[viewer.index]
                fen = viewer.board.fen() if viewer.board is not None else str(puzzle.get("fen", ""))
                snapshot["puzzle"] = _public_puzzle(puzzle, fen)
            return snapshot
        if self.round_puzzle is not None:
            attempt_remaining = 0.0
            if self.attempt is not None:
                attempt_remaining = max(0.0, self.attempt.deadline - now)
            snapshot["round"] = {
                "number": self.round_number,
                "regular_rounds": PENALTY_ROUNDS,
                "sudden_death": self.round_sudden_death,
                "first_mover": self.round_first_mover,
                "active_role": self.round_active_role,
                "outcomes": dict(self.round_outcomes),
                "attempt_remaining": round(attempt_remaining, 1),
                "attempt_running": self.phase == "playing" and self.attempt is not None,
                "history": [dict(item) for item in self.round_history],
            }
            if self.phase == "playing" and self.round_active_role == role and self.attempt is not None:
                snapshot["puzzle"] = _public_puzzle(self.round_puzzle, self.attempt.board.fen())
        return snapshot

    def public_for_user(self, user_id: int, now: float) -> dict:
        role = self.role_of(user_id)
        if role is None:
            raise DuelError(404, "Комната не найдена или уже закрыта")
        return self.public_for_role(role, now)


class PuzzleDuelManager:
    """In-memory duel rooms; the API must run with a single worker."""

    def __init__(self) -> None:
        self.rooms: dict[str, PuzzleDuelRoom] = {}
        self.lock = asyncio.Lock()

    def new_code(self) -> str:
        while True:
            code = "".join(secrets.choice(ROOM_CODE_ALPHABET) for _ in range(5))
            if code not in self.rooms:
                return code

    def cleanup(self) -> None:
        now = time.monotonic()
        for code, room in list(self.rooms.items()):
            if room.host.websocket is not None or room.guest.websocket is not None:
                continue
            ttl = ROOM_TTL_OVER if room.phase == "over" else ROOM_TTL_ACTIVE
            if now - room.last_activity_at > ttl:
                self.rooms.pop(code, None)

    def _check_room_limit(self) -> None:
        if len(self.rooms) >= MAX_ROOMS:
            raise DuelError(503, "Слишком много игр")

    def create(
        self,
        user_id: int,
        name: str,
        elo: int | None,
        fmt: str,
        puzzles: list[dict],
        *,
        matchmaking: bool = False,
    ) -> PuzzleDuelRoom:
        if fmt not in FORMATS:
            raise DuelError(422, "Неизвестный формат дуэли")
        self.cleanup()
        self._check_room_limit()
        valid = validated_pool(puzzles)
        series = _assemble_series(valid) if fmt == "series" else []
        if fmt == "series" and len(series) < SERIES_LENGTH:
            raise DuelError(503, "Недостаточно задач для дуэли")
        if fmt == "penalty" and not valid:
            raise DuelError(503, "Недостаточно задач для дуэли")
        code = self.new_code()
        host = DuelPlayer(user_id, name, elo)
        guest = DuelPlayer(None, "", None)
        room = PuzzleDuelRoom(code, fmt, host, guest, user_id, valid, matchmaking=matchmaking)
        room.series_puzzles = series
        self.rooms[code] = room
        return room

    def create_rematch(self, room: PuzzleDuelRoom, puzzles: list[dict]) -> PuzzleDuelRoom:
        self.cleanup()
        self._check_room_limit()
        valid = validated_pool(puzzles)
        series = _assemble_series(valid) if room.format == "series" else []
        if room.format == "series" and len(series) < SERIES_LENGTH:
            raise DuelError(503, "Недостаточно задач для дуэли")
        if room.format == "penalty" and not valid:
            raise DuelError(503, "Недостаточно задач для дуэли")
        if room.host.user_id is None or room.guest.user_id is None:
            raise DuelError(409, "Соперник недоступен")
        code = self.new_code()
        host = DuelPlayer(room.guest.user_id, room.guest.name, room.guest.elo)
        guest = DuelPlayer(room.host.user_id, room.host.name, room.host.elo)
        new_room = PuzzleDuelRoom(
            code, room.format, host, guest, host.user_id or 0, valid, requires_acceptance=True,
        )
        new_room.series_puzzles = series
        self.rooms[code] = new_room
        return new_room

    def claim(self, room: PuzzleDuelRoom, user_id: int, name: str, elo: int | None) -> bool:
        if room.open_seat != "guest" or room.role_of(user_id) is not None:
            return False
        room.guest.user_id = user_id
        room.guest.name = name
        room.guest.elo = elo
        room.touch()
        return True

    def list_open(self, fmt: str) -> list[dict]:
        now = time.monotonic()
        rooms: list[tuple[float, dict]] = []
        for room in self.rooms.values():
            if room.format != fmt or not room.matchmaking:
                continue
            if room.phase != "waiting" or room.open_seat is None:
                continue
            if now - room.created_at > OPEN_ROOM_MAX_AGE:
                continue
            rooms.append((room.created_at, {
                "game_id": room.game_id,
                "format": room.format,
                "host_name": room.host.name,
                "host_elo": room.host.elo,
                "waiting_seconds": int(now - room.created_at),
            }))
        rooms.sort(key=lambda item: item[0])
        return [item for _, item in rooms]

    def join_open(self, user_id: int, name: str, elo: int | None, fmt: str) -> PuzzleDuelRoom | None:
        self.cleanup()
        now = time.monotonic()
        for room in list(self.rooms.values()):
            if room.format != fmt or not room.matchmaking:
                continue
            if room.phase != "waiting" or room.open_seat is None:
                continue
            if now - room.created_at > OPEN_ROOM_MAX_AGE:
                continue
            if room.role_of(user_id) is not None or room.host_id == user_id:
                continue
            if self.claim(room, user_id, name, elo):
                return room
        return None

    def rematch_action(
        self, room: PuzzleDuelRoom, user_id: int, action: str, now: float, puzzles: list[dict],
    ) -> DuelOutcome:
        outcome = room.update_timers(now)
        if room.role_of(user_id) is None:
            outcome.error = {"status": 403, "code": "not_participant", "message": "Вы не участник дуэли"}
            return outcome
        if room.phase != "over":
            outcome.error = {
                "status": 409, "code": "invalid_action", "message": "Реванш доступен только после окончания дуэли",
            }
            return outcome
        if room.rematch_id is not None:
            outcome.error = {"status": 409, "code": "invalid_action", "message": "Реванш уже начат"}
            return outcome
        if room.host.user_id is None or room.guest.user_id is None:
            outcome.error = {"status": 409, "code": "invalid_action", "message": "Соперник недоступен"}
            return outcome
        if action == "rematch":
            if room.rematch_offered_by is None:
                room.rematch_offered_by = user_id
                room.revision += 1
                room.touch()
                outcome.events.append({"type": "rematch_offered", "to": ("host", "guest"), "by": user_id})
                return outcome
            if room.rematch_offered_by == user_id:
                outcome.error = {"status": 409, "code": "invalid_action", "message": "Вы уже предложили реванш"}
                return outcome
            try:
                new_room = self.create_rematch(room, puzzles)
            except DuelError as error:
                outcome.error = {"status": error.status, "code": "rematch_unavailable", "message": error.message}
                return outcome
            room.rematch_id = new_room.game_id
            room.rematch_offered_by = None
            room.revision += 1
            room.touch()
            outcome.events.append({
                "type": "rematch", "to": ("host", "guest"), "game_id": new_room.game_id, "by": user_id,
            })
            return outcome
        if action == "rematch_decline":
            if room.rematch_offered_by in (None, user_id):
                outcome.error = {"status": 409, "code": "invalid_action", "message": "Нет предложения реванша"}
                return outcome
            room.rematch_offered_by = None
            room.revision += 1
            room.touch()
            outcome.events.append({"type": "rematch_declined", "to": ("host", "guest"), "by": user_id})
            return outcome
        if action == "rematch_cancel":
            if room.rematch_offered_by != user_id:
                outcome.error = {"status": 409, "code": "invalid_action", "message": "Вы не предлагали реванш"}
                return outcome
            room.rematch_offered_by = None
            room.revision += 1
            room.touch()
            outcome.events.append({"type": "rematch_cancelled", "to": ("host", "guest"), "by": user_id})
            return outcome
        outcome.error = {"status": 400, "code": "invalid_action", "message": "Неизвестное действие"}
        return outcome


puzzle_duel_manager = PuzzleDuelManager()
