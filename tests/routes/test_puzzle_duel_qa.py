"""QA route/WS checks for puzzle duels: auth, reconnect, timers, edge cases.

These tests complement tests/routes/test_puzzle_duel.py. They exercise the
real ``ws_auth.authenticate_socket`` helper, old-socket replacement (4409),
timers driven by the 1s loop, attempt persistence on timeouts, room deletion
notifications, rematch failures and isolation from chess PvP rooms.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import chess
import pytest
from fastapi import Depends, FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway import state, ws_auth
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import progress, pvp as pvp_routes, puzzle_duel as duel_routes
from backend.api_gateway.security import create_access_token
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.rating_history import RatingHistory
from backend.models.user import AuthSession, User
from backend.services import puzzle_duel as duel_service
from backend.services.puzzle_duel import puzzle_duel_manager
from backend.services.pvp import pvp_manager

WS_PATH = "/ws/pvp/puzzle-duels"


def series_pool() -> list[dict]:
    return [
        {
            "id": f"S{i:02d}",
            "rating": 800 + i * 100,
            "fen": chess.STARTING_FEN,
            "moves": "e2e4 e7e5 g1f3",
            "themes": ["tactics"],
        }
        for i in range(12)
    ]


def penalty_pool(moves: str = "e2e4") -> list[dict]:
    return [
        {
            "id": f"P{i:02d}",
            "rating": 1500,
            "fen": chess.STARTING_FEN,
            "moves": moves,
            "themes": ["mateIn1"],
        }
        for i in range(12)
    ]


@pytest.fixture
def qa_env(tmp_path, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp_path / "duel_qa.db"), poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime.now(UTC)

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with factory() as db:
            db.add_all([
                User(id=1, login="host", nickname="Хост", password_hash="local", elo=1500, gigacoins=50),
                User(id=2, login="guest", nickname="Гость", password_hash="local", elo=1500, gigacoins=50),
                User(id=3, login="third", nickname="Третий", password_hash="local", elo=1200, gigacoins=50),
                User(
                    id=4, login="kid", nickname="Кид", password_hash="local", elo=1200, gigacoins=50,
                    onboarding={"answers": {"q7": "age10_16"}}, parental_consent=False,
                ),
                AuthSession(id="a" * 32, user_id=1, last_activity_at=now, revoked=False),
                AuthSession(id="b" * 32, user_id=2, last_activity_at=now, revoked=False),
                AuthSession(id="c" * 32, user_id=3, last_activity_at=now, revoked=False),
                AuthSession(id="k" * 32, user_id=4, last_activity_at=now, revoked=False),
                AuthSession(id="r" * 32, user_id=1, last_activity_at=now, revoked=True),
                AuthSession(
                    id="i" * 32, user_id=1,
                    last_activity_at=now - timedelta(days=30), revoked=False,
                ),
            ])
            await db.commit()

    asyncio.run(setup())

    host = User(id=1, login="host", nickname="Хост", elo=1500, onboarding={})
    guest = User(id=2, login="guest", nickname="Гость", elo=1500, onboarding={})
    third = User(id=3, login="third", nickname="Третий", elo=1200, onboarding={})
    users = {"host": host, "guest": guest, "third": third}

    async def authenticate(token):
        return users.get(token), ""

    monkeypatch.setattr(duel_routes, "_authenticate_socket", authenticate)
    monkeypatch.setattr(duel_routes, "get_db_session", factory)
    monkeypatch.setattr(ws_auth, "get_db_session", factory)

    app = FastAPI()
    app.include_router(duel_routes.router)
    app.include_router(progress.router)
    app.include_router(pvp_routes.router)

    current = {"id": 1}

    async def session():
        async with factory() as db:
            yield db

    async def who(db=Depends(get_db)):
        user = await db.get(User, current["id"]) if current["id"] else None
        if user is None:
            raise HTTPException(401, "Требуется авторизация")
        return user

    app.dependency_overrides.update({get_db: session, get_current_user: who})

    def set_pool(puzzles):
        monkeypatch.setattr(state, "puzzle_base", {"puzzles": puzzles} if puzzles is not None else None)

    puzzle_duel_manager.rooms.clear()
    pvp_manager.rooms.clear()
    set_pool(series_pool())
    with TestClient(app) as client:
        env = SimpleNamespace(
            client=client, current=current, factory=factory, users=users, set_pool=set_pool,
            app=app, monkeypatch=monkeypatch,
        )
        yield env
    puzzle_duel_manager.rooms.clear()
    pvp_manager.rooms.clear()
    asyncio.run(engine.dispose())


def read_db(env):
    async def query():
        async with env.factory() as db:
            attempts = (await db.execute(select(PuzzleAttempt).order_by(PuzzleAttempt.id))).scalars().all()
            users = {user.id: user for user in await db.scalars(select(User).where(User.id.in_([1, 2])))}
            games = await db.scalar(select(func.count(Game.id)))
            ratings = await db.scalar(select(func.count(RatingHistory.id)))
            return [
                (row.user_id, row.puzzle_id, row.correct, row.hint_used) for row in attempts
            ], users, games, ratings

    return asyncio.run(query())


def test_real_socket_auth_guest_restricted_revoked_idle_and_valid(qa_env):
    monkeypatch = qa_env.monkeypatch
    # Use the real authenticate_socket helper instead of the fake token map.
    monkeypatch.setattr(duel_routes, "_authenticate_socket", duel_routes.authenticate_socket)
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    def connect(protocols):
        return client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=protocols)

    # No token in the subprotocols.
    with connect(["gigachess"]) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4401
    assert closed.value.reason == "Требуется авторизация"

    # Malformed token.
    with connect(["gigachess", "access.not-a-jwt"]) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4401
    assert closed.value.reason == "Токен недействителен или истёк"

    # Restricted user (q7 age10_16, no parental consent) -> 4401.
    kid_token = create_access_token(4, "kid", session_id="k" * 32)
    with connect(["gigachess", f"access.{kid_token}"]) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4401
    assert closed.value.reason == "Нужно согласие родителя"

    # Revoked session.
    revoked_token = create_access_token(1, "host", session_id="r" * 32)
    with connect(["gigachess", f"access.{revoked_token}"]) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4401
    assert closed.value.reason == "Сессия завершена"

    # token_version mismatch.
    stale_token = create_access_token(1, "host", token_version=7, session_id="a" * 32)
    with connect(["gigachess", f"access.{stale_token}"]) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4401
    assert closed.value.reason == "Сессия завершена"

    # Idle session.
    idle_token = create_access_token(1, "host", session_id="i" * 32)
    with connect(["gigachess", f"access.{idle_token}"]) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4401
    assert closed.value.reason == "Сессия истекла из-за неактивности"

    # Valid adult token still connects and receives the waiting snapshot.
    valid_token = create_access_token(1, "host", session_id="a" * 32)
    with connect(["gigachess", f"access.{valid_token}"]) as ws:
        message = ws.receive_json()
        assert message["type"] == "state" and message["data"]["phase"] == "waiting"


def test_restricted_user_gets_403_on_every_duel_endpoint(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    qa_env.current["id"] = 4
    responses = [
        client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}),
        client.get("/api/pvp/puzzle-duels/lobby?format=series"),
        client.post("/api/pvp/puzzle-duels/quick", json={"format": "series"}),
        client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join"),
        client.get(f"/api/pvp/puzzle-duels/rooms/{code}"),
        client.delete(f"/api/pvp/puzzle-duels/rooms/{code}"),
    ]
    for response in responses:
        assert response.status_code == 403
        assert response.json()["detail"] == "Нужно согласие родителя"


def test_ws_reconnect_closes_old_socket_4409_and_keeps_progress(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_a:
        assert host_a.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["data"]["phase"] == "playing"
            assert host_a.receive_json()["type"] == "player_status"
            assert host_a.receive_json()["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"

            room = puzzle_duel_manager.rooms[code]
            first = room.series_puzzles[0]["id"]
            host_a.send_json({"action": "move", "puzzle_id": first, "move": "e2e4"})
            accepted = host_a.receive_json()
            assert accepted["type"] == "move_accepted"
            assert accepted["data"]["puzzle"]["fen"] != chess.STARTING_FEN

            with client.websocket_connect(
                f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"],
            ) as host_b:
                state = host_b.receive_json()
                assert state["type"] == "state"
                assert state["data"]["phase"] == "playing"
                assert state["data"]["puzzle"]["fen"] == accepted["data"]["puzzle"]["fen"]
                connected = guest_ws.receive_json()
                assert connected["type"] == "player_status" and connected["connected"] is True
                with pytest.raises(WebSocketDisconnect) as closed:
                    host_a.receive_json()
                assert closed.value.code == 4409
                assert closed.value.reason == "Дуэль открыта в другой вкладке"

                # The replacement socket is authoritative and can finish the task.
                host_b.send_json({"action": "move", "puzzle_id": first, "move": "g1f3"})
                host_result = host_b.receive_json()
                guest_result = guest_ws.receive_json()
                assert host_result["type"] == "answer_result" and host_result["correct"] is True
                assert guest_result["type"] == "answer_result" and guest_result["user_id"] == 1
                assert host_result["data"]["players"]["host"]["score"] == 1


def test_disconnect_does_not_end_match_and_loop_times_out_penalty_attempt(qa_env):
    qa_env.set_pool(penalty_pool())
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "penalty"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        guest_ctx = client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"])
        guest_ws = guest_ctx.__enter__()
        try:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            started = host_ws.receive_json()
            assert started["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"
            puzzle_id = started["data"]["puzzle"]["id"]

            # Host misses -> guest becomes active.
            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "d2d4"})
            assert host_ws.receive_json()["type"] == "answer_result"
            assert host_ws.receive_json()["type"] == "turn_started"
            assert guest_ws.receive_json()["type"] == "answer_result"
            turn = guest_ws.receive_json()
            assert turn["type"] == "turn_started" and turn["data"]["puzzle"]["id"] == puzzle_id
        finally:
            guest_ctx.__exit__(None, None, None)

        offline = host_ws.receive_json()
        assert offline["type"] == "player_status"
        assert offline["user_id"] == 2 and offline["connected"] is False
        assert offline["data"]["players"]["guest"]["connected"] is False

        # Opponent is offline; the active attempt still times out via the loop
        # of the connected host socket, without any client action.
        room = puzzle_duel_manager.rooms[code]
        room.attempt.deadline = time.monotonic() - 1
        timed_out = host_ws.receive_json()
        finished = host_ws.receive_json()
        next_round = host_ws.receive_json()
        assert timed_out["type"] == "answer_result"
        assert timed_out["reason"] == "timeout" and timed_out["correct"] is False
        assert timed_out["user_id"] == 2
        assert "puzzle_id" not in timed_out
        assert finished["type"] == "round_finished"
        assert finished["outcomes"] == {"host": False, "guest": False}
        assert next_round["type"] == "round_started" and next_round["round"] == 2
        assert next_round["first_mover"] == "guest"

        attempts, users, games, ratings = read_db(qa_env)
        assert [(user_id, correct) for user_id, _, correct, _ in attempts] == [(1, False), (2, False)]
        assert all(hint is False for *_, hint in attempts)
        assert games == 0 and ratings == 0
        for user in users.values():
            assert user.elo == 1500 and user.gigacoins == 50 and user.puzzle_streak == 0

        # The disconnected player reconnects and sees round 2 with the puzzle.
        with client.websocket_connect(
            f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
        ) as guest_again:
            state = guest_again.receive_json()
            assert state["type"] == "state"
            data = state["data"]
            assert data["phase"] == "playing"
            assert data["round"]["number"] == 2
            assert data["round"]["active_role"] == "guest"
            assert data["round"]["history"] == [
                {"round": 1, "sudden_death": False, "host": False, "guest": False}
            ]
            assert data["puzzle"] is not None and data["puzzle"]["id"] != puzzle_id
            connected = host_ws.receive_json()
            assert connected["type"] == "player_status" and connected["connected"] is True

            second_puzzle = data["puzzle"]["id"]
            guest_again.send_json({"action": "move", "puzzle_id": second_puzzle, "move": "e2e4"})
            solved = guest_again.receive_json()
            host_answered = host_ws.receive_json()
            assert solved["type"] == "answer_result" and solved["correct"] is True
            assert host_answered["type"] == "answer_result" and host_answered["correct"] is True
            assert solved["data"]["players"]["guest"]["score"] == 1


def test_delete_waiting_room_notifies_connected_host_and_removes_room(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        response = client.delete(f"/api/pvp/puzzle-duels/rooms/{code}")
        assert response.status_code == 204
        assert host_ws.receive_json() == {"type": "room_closed", "reason": "cancelled"}
        assert code not in puzzle_duel_manager.rooms
        assert client.get(f"/api/pvp/puzzle-duels/rooms/{code}").status_code == 404
        deleted = client.delete(f"/api/pvp/puzzle-duels/rooms/{code}")
        assert deleted.status_code == 204


def test_series_late_move_rejected_after_deadline_without_attempt(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            assert host_ws.receive_json()["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"

            room = puzzle_duel_manager.rooms[code]
            first = room.series_puzzles[0]["id"]
            host_ws.send_json({"action": "move", "puzzle_id": first, "move": "e2e4"})
            assert host_ws.receive_json()["type"] == "move_accepted"
            host_ws.send_json({"action": "move", "puzzle_id": first, "move": "g1f3"})
            assert host_ws.receive_json()["type"] == "answer_result"
            assert guest_ws.receive_json()["type"] == "answer_result"

            room.series_deadline = time.monotonic() - 1
            second = room.series_puzzles[1]["id"]
            host_ws.send_json({"action": "move", "puzzle_id": second, "move": "e2e4"})
            host_over = host_ws.receive_json()
            guest_over = guest_ws.receive_json()
            late_error = host_ws.receive_json()
            assert host_over["type"] == "game_over" and guest_over["type"] == "game_over"
            assert host_over["result"]["reason"] == "time"
            assert host_over["result"]["winner_role"] == "host"
            assert host_over["result"]["score"] == {"host": 1, "guest": 0}
            assert late_error["type"] == "error"
            assert late_error["status"] == 409 and late_error["code"] == "match_over"
            assert late_error["data"]["phase"] == "over"
            assert late_error["data"]["players"]["host"]["score"] == 1

    attempts, _, games, ratings = read_db(qa_env)
    assert [(user_id, puzzle_id, correct) for user_id, puzzle_id, correct, _ in attempts] == [
        (1, first, True),
    ]
    assert games == 0 and ratings == 0


def test_penalty_intermediate_move_is_private_and_not_recorded(qa_env):
    qa_env.set_pool(penalty_pool("e2e4 e7e5 g1f3"))
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "penalty"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            guest_state = guest_ws.receive_json()
            assert guest_state["type"] == "state" and guest_state["data"]["puzzle"] is None
            assert host_ws.receive_json()["type"] == "player_status"
            started_host = host_ws.receive_json()
            started_guest = guest_ws.receive_json()
            assert started_host["type"] == "match_started" and started_guest["type"] == "match_started"
            puzzle_id = started_host["data"]["puzzle"]["id"]

            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "e2e4"})
            accepted = host_ws.receive_json()
            assert accepted["type"] == "move_accepted"
            assert accepted["reply"] == "e7e5"
            assert accepted["data"]["puzzle"]["fen"] != chess.STARTING_FEN
            assert "moves" not in json.dumps(accepted)

            # The waiting player must not have received the host's move event:
            # the very next frame after sync is the plain state.
            guest_ws.send_json({"action": "sync"})
            guest_only = guest_ws.receive_json()
            assert guest_only["type"] == "state"
            assert guest_only["data"]["puzzle"] is None
            assert guest_only["data"]["round"]["active_role"] == "host"
            assert "e2e4" not in json.dumps(guest_only)
            assert "moves" not in json.dumps(guest_only)

            attempts, _, _, _ = read_db(qa_env)
            assert attempts == []

            # Finish the task: the attempt is recorded once, turn passes to guest.
            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "g1f3"})
            host_events = [host_ws.receive_json() for _ in range(2)]
            guest_events = [guest_ws.receive_json() for _ in range(2)]
            assert [event["type"] for event in host_events] == ["answer_result", "turn_started"]
            assert [event["type"] for event in guest_events] == ["answer_result", "turn_started"]
            assert host_events[0]["correct"] is True and host_events[0]["reason"] == "solved"
            assert "puzzle_id" not in host_events[0] and "puzzle_id" not in guest_events[0]
            assert guest_events[1]["user_id"] == 2
            assert guest_events[1]["data"]["round"]["active_role"] == "guest"
            assert guest_events[1]["data"]["puzzle"]["id"] == puzzle_id
            assert guest_events[1]["data"]["puzzle"]["fen"] == chess.STARTING_FEN
            assert host_events[1]["data"]["puzzle"] is None

            attempts, _, _, _ = read_db(qa_env)
            assert [(user_id, puzzle_id, correct) for user_id, puzzle_id, correct, _ in attempts] == [
                (1, puzzle_id, True),
            ]

            # Guest solves the same puzzle and closes the round.
            guest_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "e2e4"})
            assert guest_ws.receive_json()["type"] == "move_accepted"
            guest_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "g1f3"})
            host_round = [host_ws.receive_json() for _ in range(3)]
            guest_round = [guest_ws.receive_json() for _ in range(3)]
            assert [event["type"] for event in host_round] == [
                "answer_result", "round_finished", "round_started",
            ]
            assert [event["type"] for event in guest_round] == [
                "answer_result", "round_finished", "round_started",
            ]
            assert host_round[0]["correct"] is True and host_round[0]["user_id"] == 2
            assert host_round[1]["outcomes"] == {"host": True, "guest": True}
            assert host_round[2]["round"] == 2 and host_round[2]["first_mover"] == "guest"
            assert guest_round[2]["data"]["round"]["active_role"] == "guest"
            assert guest_round[2]["data"]["puzzle"] is not None
            assert host_round[2]["data"]["puzzle"] is None

    attempts, _, games, ratings = read_db(qa_env)
    assert [(user_id, puzzle_id, correct) for user_id, puzzle_id, correct, _ in attempts] == [
        (1, puzzle_id, True),
        (2, puzzle_id, True),
    ]
    assert games == 0 and ratings == 0


def test_penalty_waiting_player_frames_never_leak_puzzle_id_or_solution(qa_env):
    qa_env.set_pool(penalty_pool("e2e4 e7e5 g1f3"))
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "penalty"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            guest_state = guest_ws.receive_json()
            assert host_ws.receive_json()["type"] == "player_status"
            started_host = host_ws.receive_json()
            started_guest = guest_ws.receive_json()
            assert started_host["type"] == "match_started" and started_guest["type"] == "match_started"
            puzzle_id = started_host["data"]["puzzle"]["id"]

            def assert_hidden(frame):
                text = json.dumps(frame)
                assert puzzle_id not in text
                assert "puzzle_id" not in frame
                assert "moves" not in text
                assert "fen" not in text

            assert_hidden(guest_state)
            assert_hidden(started_guest)

            intermediate_fen = None
            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "e2e4"})
            accepted = host_ws.receive_json()
            assert accepted["type"] == "move_accepted"
            intermediate_fen = accepted["data"]["puzzle"]["fen"]
            guest_ws.send_json({"action": "sync"})
            guest_sync = guest_ws.receive_json()
            assert guest_sync["type"] == "state" and guest_sync["data"]["puzzle"] is None
            assert_hidden(guest_sync)

            # Attempt ends; the guest becomes active and only now receives the
            # puzzle. Event envelopes must not carry puzzle_id either.
            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "g1f3"})
            host_answer = host_ws.receive_json()
            guest_answer = guest_ws.receive_json()
            guest_turn = guest_ws.receive_json()
            host_turn = host_ws.receive_json()
            assert host_answer["type"] == "answer_result"
            assert guest_answer["type"] == "answer_result" and guest_turn["type"] == "turn_started"
            assert host_turn["type"] == "turn_started"
            assert "puzzle_id" not in host_answer and "puzzle_id" not in guest_answer
            assert "puzzle_id" not in guest_turn and "puzzle_id" not in host_turn
            assert guest_turn["data"]["puzzle"]["id"] == puzzle_id
            assert guest_turn["data"]["puzzle"]["fen"] == chess.STARTING_FEN
            assert host_turn["data"]["puzzle"] is None
            assert intermediate_fen not in json.dumps(guest_turn)


def test_series_answer_result_does_not_leak_opponent_puzzle_id(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            started_host = host_ws.receive_json()
            assert started_host["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"

            room = puzzle_duel_manager.rooms[code]
            first = room.series_puzzles[0]["id"]
            host_next = room.series_puzzles[1]["id"]
            assert first == started_host["data"]["puzzle"]["id"]
            host_ws.send_json({"action": "move", "puzzle_id": first, "move": "e2e4"})
            assert host_ws.receive_json()["type"] == "move_accepted"
            host_ws.send_json({"action": "move", "puzzle_id": first, "move": "g1f3"})
            host_answer = host_ws.receive_json()
            guest_answer = guest_ws.receive_json()
            assert host_answer["type"] == "answer_result" and guest_answer["type"] == "answer_result"
            for frame in (host_answer, guest_answer):
                assert "puzzle_id" not in frame
                assert "moves" not in json.dumps(frame)
            guest_text = json.dumps(guest_answer)
            assert host_next not in guest_text
            assert guest_answer["data"]["puzzle"]["id"] == first
            assert host_answer["data"]["puzzle"]["id"] == host_next


def test_third_player_connect_does_not_swallow_expired_timer_game_over(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            assert host_ws.receive_json()["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"

            room = puzzle_duel_manager.rooms[code]
            room.series_deadline = time.monotonic() - 1
            with client.websocket_connect(
                f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.third"],
            ) as third_ws, pytest.raises(WebSocketDisconnect) as closed:
                third_ws.receive_json()
            assert closed.value.code == 4403

            # Either the 1s loop or this sync must deliver game_over; the third
            # player's rejected connection must not have consumed it.
            host_ws.send_json({"action": "sync"})
            host_first = host_ws.receive_json()
            assert host_first["type"] == "game_over"
            assert host_first["result"]["reason"] == "time"
            guest_over = guest_ws.receive_json()
            assert guest_over["type"] == "game_over" and guest_over["result"]["reason"] == "time"


def test_hint_unknown_action_and_client_score_are_rejected(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            started = host_ws.receive_json()
            assert started["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"
            puzzle_id = started["data"]["puzzle"]["id"]

            host_ws.send_json({"action": "hint", "puzzle_id": puzzle_id})
            hint_error = host_ws.receive_json()
            assert hint_error["type"] == "error"
            assert hint_error["status"] == 400 and hint_error["code"] == "invalid_action"
            assert "hint" in hint_error["message"].lower() or hint_error["message"] == "Неизвестное действие"

            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "e2e5"})
            illegal = host_ws.receive_json()
            assert illegal["type"] == "error" and illegal["status"] == 422
            assert illegal["code"] == "illegal_move"
            assert illegal["data"]["puzzle"]["fen"] == chess.STARTING_FEN
            assert illegal["data"]["series"]["puzzle_index"] == 0

            host_ws.send_json({"action": "move", "puzzle_id": "OTHER", "move": "e2e4"})
            stale = host_ws.receive_json()
            assert stale["type"] == "error" and stale["status"] == 409
            assert stale["code"] == "stale_puzzle"
            assert stale["data"]["series"]["puzzle_index"] == 0

            host_ws.send_json({
                "action": "move", "puzzle_id": puzzle_id, "move": "e2e4", "score": 99, "now": 0,
            })
            accepted = host_ws.receive_json()
            assert accepted["type"] == "move_accepted"
            assert accepted["data"]["players"]["host"]["score"] == 0

    attempts, _, _, _ = read_db(qa_env)
    assert attempts == []


def test_finished_room_allows_participant_reentry_and_rejects_outsiders(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            assert host_ws.receive_json()["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"

            guest_ws.send_json({"action": "resign"})
            assert guest_ws.receive_json()["type"] == "game_over"
            assert host_ws.receive_json()["type"] == "game_over"

    # Participants can still join/read the finished room (reconnect / result).
    qa_env.current["id"] = 2
    rejoin = client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join")
    assert rejoin.status_code == 200
    assert rejoin.json()["phase"] == "over"
    assert rejoin.json()["result"]["winner_role"] == "host"
    assert client.get(f"/api/pvp/puzzle-duels/rooms/{code}").status_code == 200
    deleted = client.delete(f"/api/pvp/puzzle-duels/rooms/{code}")
    assert deleted.status_code == 403

    # Outsiders are rejected everywhere.
    qa_env.current["id"] = 3
    assert client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join").status_code == 409
    assert client.get(f"/api/pvp/puzzle-duels/rooms/{code}").status_code == 404
    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.third"],
    ) as third_ws, pytest.raises(WebSocketDisconnect) as closed:
        third_ws.receive_json()
    assert closed.value.code == 4403

    # Reconnecting participant receives the final state; late actions rejected.
    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
    ) as guest_again:
        state = guest_again.receive_json()
        assert state["type"] == "state"
        assert state["data"]["phase"] == "over"
        assert state["data"]["result"]["reason"] == "resignation"
        assert state["data"]["puzzle"] is None
        guest_again.send_json({"action": "move", "puzzle_id": "S00", "move": "e2e4"})
        move_error = guest_again.receive_json()
        assert move_error["type"] == "error" and move_error["code"] == "match_over"
        assert move_error["status"] == 409
        guest_again.send_json({"action": "resign"})
        resign_error = guest_again.receive_json()
        assert resign_error["type"] == "error" and resign_error["code"] == "match_over"


def test_rematch_limit_and_missing_pool_fail_cleanly_then_succeed(qa_env):
    monkeypatch = qa_env.monkeypatch
    client = qa_env.client
    qa_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"]) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"]) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"
            assert host_ws.receive_json()["type"] == "match_started"
            assert guest_ws.receive_json()["type"] == "match_started"

            host_ws.send_json({"action": "resign"})
            assert host_ws.receive_json()["type"] == "game_over"
            assert guest_ws.receive_json()["type"] == "game_over"

            host_ws.send_json({"action": "rematch"})
            assert host_ws.receive_json()["type"] == "rematch_offered"
            assert guest_ws.receive_json()["type"] == "rematch_offered"

            room = puzzle_duel_manager.rooms[code]
            # Room limit is enforced before a new room is created.
            monkeypatch.setattr(duel_service, "MAX_ROOMS", 1)
            guest_ws.send_json({"action": "rematch"})
            limit_error = guest_ws.receive_json()
            assert limit_error["type"] == "error"
            assert limit_error["status"] == 503
            assert limit_error["code"] == "rematch_unavailable"
            assert limit_error["message"] == "Слишком много игр"
            assert len(puzzle_duel_manager.rooms) == 1
            assert room.rematch_id is None
            assert room.rematch_offered_by == 1
            monkeypatch.setattr(duel_service, "MAX_ROOMS", 5000)

            # Missing puzzle catalog also fails cleanly.
            qa_env.set_pool(None)
            guest_ws.send_json({"action": "rematch"})
            pool_error = guest_ws.receive_json()
            assert pool_error["type"] == "error"
            assert pool_error["status"] == 503
            assert pool_error["code"] == "rematch_unavailable"
            assert puzzle_duel_manager.rooms[code].rematch_id is None
            qa_env.set_pool(series_pool())

            # Retry after the failure still works.
            guest_ws.send_json({"action": "rematch"})
            rematch_host = host_ws.receive_json()
            rematch_guest = guest_ws.receive_json()
            assert rematch_host["type"] == "rematch" and rematch_guest["type"] == "rematch"
            new_code = rematch_host["game_id"]
            assert new_code != code and new_code in puzzle_duel_manager.rooms
            assert puzzle_duel_manager.rooms[code].rematch_id == new_code
            new_room = puzzle_duel_manager.rooms[new_code]
            assert new_room.host.user_id == 2 and new_room.guest.user_id == 1
            assert new_room.matchmaking is False and new_room.requires_acceptance is True


def test_pvp_and_duel_lobbies_do_not_leak_into_each_other(qa_env):
    client = qa_env.client
    qa_env.current["id"] = 1
    # Private chess rooms are not in the lobby; quick creates a matchmaking room.
    client.post("/api/pvp/rooms", json={"color": "white", "time_control": 300})
    chess_quick = client.post("/api/pvp/quick?time_control=300").json()
    duel_quick = client.post("/api/pvp/puzzle-duels/quick", json={"format": "series"}).json()

    pvp_rooms = client.get("/api/pvp/lobby").json()["rooms"]
    duel_rooms = client.get("/api/pvp/puzzle-duels/lobby?format=series").json()["rooms"]
    assert [room["game_id"] for room in pvp_rooms] == [chess_quick["game_id"]]
    assert [room["game_id"] for room in duel_rooms] == [duel_quick["game_id"]]
    assert chess_quick["game_id"] not in {room["game_id"] for room in duel_rooms}
    assert duel_quick["game_id"] not in {room["game_id"] for room in pvp_rooms}
    assert client.get("/api/pvp/puzzle-duels/lobby?format=penalty").json()["rooms"] == []


def test_room_limit_missing_format_default_and_invalid_body(qa_env):
    monkeypatch = qa_env.monkeypatch
    client = qa_env.client
    qa_env.current["id"] = 1

    # Default format is series when the body omits "format".
    created = client.post("/api/pvp/puzzle-duels/rooms", json={})
    assert created.status_code == 200
    assert created.json()["format"] == "series"

    assert client.get("/api/pvp/puzzle-duels/lobby").status_code == 422
    invalid = client.post(
        "/api/pvp/puzzle-duels/rooms",
        content="{not json",
        headers={"Content-Type": "application/json"},
    )
    assert invalid.status_code == 422

    puzzle_duel_manager.rooms.clear()
    monkeypatch.setattr(duel_service, "MAX_ROOMS", 0)
    for response in (
        client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}),
        client.post("/api/pvp/puzzle-duels/quick", json={"format": "penalty"}),
    ):
        assert response.status_code == 503
        assert response.json()["detail"] == "Слишком много игр"
