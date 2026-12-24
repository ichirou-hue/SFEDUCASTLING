"""REST, WebSocket and persistence tests for puzzle duel routes."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import chess
import pytest
from fastapi import Depends, FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import progress, pvp as pvp_routes, puzzle_duel as duel_routes
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.rating_history import RatingHistory
from backend.models.user import User
from backend.services.puzzle_duel import puzzle_duel_manager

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


def penalty_pool() -> list[dict]:
    return [
        {
            "id": f"P{i:02d}",
            "rating": 1500,
            "fen": chess.STARTING_FEN,
            "moves": "e2e4",
            "themes": ["mateIn1"],
        }
        for i in range(12)
    ]


@pytest.fixture
def duel_env(tmp_path, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp_path / "duel.db"), poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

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
    set_pool(series_pool())
    with TestClient(app) as client:
        env = SimpleNamespace(
            client=client, current=current, factory=factory, users=users, set_pool=set_pool,
            app=app, monkeypatch=monkeypatch,
        )
        yield env
    puzzle_duel_manager.rooms.clear()
    asyncio.run(engine.dispose())


def test_guest_and_restricted_are_rejected(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 0
    assert client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).status_code == 401
    assert client.get("/api/pvp/puzzle-duels/lobby?format=series").status_code == 401
    assert client.post("/api/pvp/puzzle-duels/quick", json={"format": "series"}).status_code == 401
    assert client.post("/api/pvp/puzzle-duels/rooms/ABCDE/join").status_code == 401
    assert client.get("/api/pvp/puzzle-duels/rooms/ABCDE").status_code == 401
    deleted = client.delete("/api/pvp/puzzle-duels/rooms/ABCDE")
    assert deleted.status_code == 401

    duel_env.current["id"] = 4
    response = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"})
    assert response.status_code == 403
    assert response.json()["detail"] == "Нужно согласие родителя"
    assert client.get("/api/pvp/puzzle-duels/lobby?format=series").status_code == 403


def test_pool_errors_and_format_validation(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    assert client.post("/api/pvp/puzzle-duels/rooms", json={"format": "bullet"}).status_code == 422
    assert client.get("/api/pvp/puzzle-duels/lobby?format=bullet").status_code == 422

    duel_env.set_pool(None)
    response = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"})
    assert response.status_code == 503
    assert response.json()["detail"] == "База паззлов не загружена"

    duel_env.set_pool(series_pool()[:9])
    response = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"})
    assert response.status_code == 503
    assert response.json()["detail"] == "Недостаточно задач для дуэли"

    duel_env.set_pool([])
    response = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "penalty"})
    assert response.status_code == 503


def test_rest_room_lifecycle_join_delete_and_lobby_filters(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    created = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"})
    assert created.status_code == 200
    data = created.json()
    code = data["game_id"]
    assert data["room_code"] == code and len(code) == 5 and data["format"] == "series"
    assert data["host_id"] == 1

    # Ручная комната приватна и не попадает в лобби.
    assert client.get("/api/pvp/puzzle-duels/lobby?format=series").json()["rooms"] == []
    assert client.get(f"/api/pvp/puzzle-duels/rooms/{code}").json()["waiting_opponent"] is True

    duel_env.current["id"] = 2
    joined = client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join")
    assert joined.status_code == 200
    snapshot = joined.json()
    assert snapshot["phase"] == "playing"
    assert snapshot["you_role"] == "guest"
    assert snapshot["waiting_opponent"] is False
    assert snapshot["players"]["guest"]["display_name"] == "Гость"
    assert "moves" not in json.dumps(snapshot)
    shared = puzzle_duel_manager.rooms[code].series_puzzles[0]["id"]
    assert snapshot["puzzle"]["id"] == shared
    # Повторный join участника идемпотентен.
    assert client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join").status_code == 200

    duel_env.current["id"] = 3
    assert client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join").status_code == 409
    assert client.get(f"/api/pvp/puzzle-duels/rooms/{code}").status_code == 404
    assert client.get("/api/pvp/puzzle-duels/rooms/NOPE9").status_code == 404
    deleted = client.delete(f"/api/pvp/puzzle-duels/rooms/{code}")
    assert deleted.status_code == 403

    duel_env.current["id"] = 1
    deleted = client.delete(f"/api/pvp/puzzle-duels/rooms/{code}")
    assert deleted.status_code == 403  # матч уже идёт
    deleted = client.delete("/api/pvp/puzzle-duels/rooms/NOPE9")
    assert deleted.status_code == 204

    waiting = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "penalty"}).json()["game_id"]
    duel_env.current["id"] = 2
    deleted = client.delete(f"/api/pvp/puzzle-duels/rooms/{waiting}")
    assert deleted.status_code == 403
    duel_env.current["id"] = 1
    deleted = client.delete(f"/api/pvp/puzzle-duels/rooms/{waiting}")
    assert deleted.status_code == 204
    assert client.get(f"/api/pvp/puzzle-duels/rooms/{waiting}").status_code == 404


def test_quick_match_joins_same_format_only(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 3
    first = client.post("/api/pvp/puzzle-duels/quick", json={"format": "series"}).json()
    assert first["joined"] is False and first["format"] == "series"

    duel_env.current["id"] = 1
    penalty = client.post("/api/pvp/puzzle-duels/quick", json={"format": "penalty"}).json()
    assert penalty["joined"] is False and penalty["game_id"] != first["game_id"]
    assert client.get("/api/pvp/lobby").json()["rooms"] == []

    duel_env.current["id"] = 2
    second = client.post("/api/pvp/puzzle-duels/quick", json={"format": "series"}).json()
    assert second["joined"] is True and second["game_id"] == first["game_id"]

    # Заполненная серия больше не видна; penalty остаётся открытой.
    assert client.get("/api/pvp/puzzle-duels/lobby?format=series").json()["rooms"] == []
    rooms = client.get("/api/pvp/puzzle-duels/lobby?format=penalty").json()["rooms"]
    assert [room["game_id"] for room in rooms] == [penalty["game_id"]]
    assert rooms[0]["host_name"] == "Хост" and rooms[0]["format"] == "penalty"
    assert client.get("/api/pvp/lobby").json()["rooms"] == []


def test_ws_series_flow_hidden_solution_attempts_and_resign(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]

    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"],
    ) as host_ws:
        waiting = host_ws.receive_json()
        assert waiting["type"] == "state" and waiting["data"]["phase"] == "waiting"

        with client.websocket_connect(
            f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
        ) as guest_ws:
            guest_state = guest_ws.receive_json()
            assert guest_state["type"] == "state"
            assert guest_state["data"]["phase"] == "playing"
            assert guest_state["data"]["you_role"] == "guest"
            assert "moves" not in json.dumps(guest_state)

            connected = host_ws.receive_json()
            assert connected["type"] == "player_status" and connected["connected"] is True
            started = host_ws.receive_json()
            assert started["type"] == "match_started"
            started_guest = guest_ws.receive_json()
            assert started_guest["type"] == "match_started"

            room = puzzle_duel_manager.rooms[code]
            first_puzzle = room.series_puzzles[0]["id"]
            assert started["data"]["puzzle"]["id"] == first_puzzle
            assert "moves" not in started["data"]["puzzle"]

            host_ws.send_json({"action": "move", "puzzle_id": first_puzzle, "move": "e2e4"})
            intermediate = host_ws.receive_json()
            assert intermediate["type"] == "move_accepted"
            assert intermediate["reply"] == "e7e5"
            assert intermediate["data"]["puzzle"]["fen"] != chess.STARTING_FEN

            host_ws.send_json({"action": "move", "puzzle_id": first_puzzle, "move": "g1f3"})
            solved_host = host_ws.receive_json()
            solved_guest = guest_ws.receive_json()
            assert solved_host["type"] == "answer_result" and solved_host["correct"] is True
            assert solved_host["reason"] == "solved" and solved_host["user_id"] == 1
            assert "puzzle_id" not in solved_host and "puzzle_id" not in solved_guest
            assert solved_guest["type"] == "answer_result"
            assert solved_host["data"]["players"]["host"]["score"] == 1
            assert solved_guest["data"]["players"]["host"]["score"] == 1
            assert solved_host["data"]["puzzle"]["id"] == room.series_puzzles[1]["id"]

            host_ws.send_json({"action": "move", "puzzle_id": first_puzzle, "move": "e2e4"})
            stale = host_ws.receive_json()
            assert stale["type"] == "error" and stale["status"] == 409
            assert stale["code"] == "stale_puzzle"

            second_puzzle = room.series_puzzles[1]["id"]
            host_ws.send_json({"action": "move", "puzzle_id": second_puzzle, "move": "d2d4"})
            wrong_host = host_ws.receive_json()
            wrong_guest = guest_ws.receive_json()
            assert wrong_host["type"] == "answer_result" and wrong_host["correct"] is False
            assert wrong_host["reason"] == "wrong_move"
            assert "puzzle_id" not in wrong_host and "puzzle_id" not in wrong_guest
            assert wrong_guest["data"]["players"]["host"]["results"][:2] == [True, False]

            guest_ws.send_json({"action": "move", "puzzle_id": first_puzzle, "move": "e2e4"})
            assert guest_ws.receive_json()["type"] == "move_accepted"
            guest_ws.send_json({"action": "move", "puzzle_id": first_puzzle, "move": "g1f3"})
            guest_solved = guest_ws.receive_json()
            host_solved = host_ws.receive_json()
            assert guest_solved["type"] == "answer_result"
            assert guest_solved["data"]["players"]["guest"]["score"] == 1
            assert host_solved["user_id"] == 2 and host_solved["correct"] is True

            guest_ws.send_json({"action": "resign"})
            over_guest = guest_ws.receive_json()
            over_host = host_ws.receive_json()
            assert over_guest["type"] == "game_over" and over_host["type"] == "game_over"
            assert over_guest["result"]["reason"] == "resignation"
            assert over_guest["result"]["winner_role"] == "host"
            assert over_guest["result"]["by_user_id"] == 2
            assert over_guest["result"]["score"] == {"host": 1, "guest": 1}

    duel_env.current["id"] = 1
    report = client.get("/api/profile/parent-report?days=30").json()
    assert report["puzzles_total"] == 2

    async def read_db():
        async with duel_env.factory() as db:
            attempts = (await db.execute(select(PuzzleAttempt).order_by(PuzzleAttempt.id))).scalars().all()
            hosts = await db.scalars(select(User).where(User.id.in_([1, 2])))
            games = await db.scalar(select(func.count(Game.id)))
            ratings = await db.scalar(select(func.count(RatingHistory.id)))
            return (
                [(row.user_id, row.puzzle_id, row.correct, row.hint_used) for row in attempts],
                {user.id: user for user in hosts},
                games,
                ratings,
            )

    attempts, users, games, ratings = asyncio.run(read_db())
    assert [(user_id, correct, hint) for user_id, _, correct, hint in attempts] == [
        (1, True, False),
        (1, False, False),
        (2, True, False),
    ]
    assert attempts[0][1] == attempts[2][1] == first_puzzle
    assert attempts[1][1] == second_puzzle
    assert games == 0 and ratings == 0
    for user in users.values():
        assert user.elo == 1500 and user.gigacoins == 50 and user.puzzle_streak == 0


def test_ws_penalty_hidden_puzzle_turn_timeout_and_attempts(duel_env):
    duel_env.set_pool(penalty_pool())
    client = duel_env.client
    duel_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "penalty"}).json()["game_id"]

    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"],
    ) as host_ws:
        assert host_ws.receive_json()["data"]["phase"] == "waiting"
        with client.websocket_connect(
            f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
        ) as guest_ws:
            guest_state = guest_ws.receive_json()
            assert guest_state["type"] == "state"
            assert guest_state["data"]["phase"] == "playing"
            assert guest_state["data"]["round"]["active_role"] == "host"
            assert guest_state["data"]["puzzle"] is None
            assert "moves" not in json.dumps(guest_state)
            assert host_ws.receive_json()["type"] == "player_status"
            started_host = host_ws.receive_json()
            started_guest = guest_ws.receive_json()
            assert started_host["type"] == "match_started" and started_guest["type"] == "match_started"
            puzzle_id = started_host["data"]["puzzle"]["id"]
            assert started_guest["data"]["puzzle"] is None
            assert "fen" not in json.dumps(started_guest["data"])
            assert "moves" not in json.dumps(started_guest["data"])

            # Хозяин промахивается -> ход переходит гостю с той же задачей.
            host_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "d2d4"})
            host_answer = host_ws.receive_json()
            guest_answer = guest_ws.receive_json()
            assert host_answer["type"] == "answer_result" and host_answer["correct"] is False
            assert host_answer["reason"] == "wrong_move"
            assert "puzzle_id" not in host_answer and "puzzle_id" not in guest_answer
            assert "fen" not in json.dumps(host_answer["data"])
            assert "moves" not in json.dumps(host_answer["data"])
            assert "moves" not in json.dumps(guest_answer["data"])
            host_turn = host_ws.receive_json()
            guest_turn = guest_ws.receive_json()
            assert host_turn["type"] == "turn_started" and guest_turn["type"] == "turn_started"
            assert host_turn["data"]["puzzle"] is None
            assert guest_turn["data"]["puzzle"]["id"] == puzzle_id
            assert "moves" not in json.dumps(guest_turn)

            # Гость решает задачу -> счёт 0:1, раунд 2, первым ходит гость.
            guest_ws.send_json({"action": "move", "puzzle_id": puzzle_id, "move": "e2e4"})
            for socket in (guest_ws, host_ws):
                answered = socket.receive_json()
                finished = socket.receive_json()
                next_round = socket.receive_json()
                assert answered["type"] == "answer_result" and answered["correct"] is True
                assert finished["type"] == "round_finished"
                assert finished["outcomes"] == {"host": False, "guest": True}
                assert next_round["type"] == "round_started" and next_round["round"] == 2

            room = puzzle_duel_manager.rooms[code]
            guest_view = room.public_for_role("guest", time.monotonic())
            assert guest_view["round"]["number"] == 2
            assert guest_view["round"]["active_role"] == "guest"
            assert guest_view["players"]["guest"]["score"] == 1
            assert guest_view["puzzle"] is not None
            assert room.public_for_role("host", time.monotonic())["puzzle"] is None

            # Таймаут активной попытки через sync: промах, запись попытки, ход хосту.
            room.attempt.deadline = time.monotonic() - 1
            guest_ws.send_json({"action": "sync"})
            host_events = [host_ws.receive_json() for _ in range(2)]
            assert [event["type"] for event in host_events] == ["answer_result", "turn_started"]
            assert host_events[0]["reason"] == "timeout"
            assert host_events[0]["correct"] is False
            guest_events = [guest_ws.receive_json() for _ in range(3)]
            assert [event["type"] for event in guest_events] == ["answer_result", "turn_started", "state"]
            assert guest_events[0]["reason"] == "timeout"
            assert guest_events[1]["user_id"] == 1
            assert host_events[1]["data"]["puzzle"] is not None
            assert guest_events[1]["data"]["puzzle"] is None
            assert guest_events[2]["data"]["round"]["active_role"] == "host"
            assert guest_events[2]["data"]["puzzle"] is None

            # Гость больше не может ходить, пока активен хозяин.
            guest_ws.send_json({
                "action": "move", "puzzle_id": host_events[1]["data"]["puzzle"]["id"], "move": "e2e4",
            })
            not_turn = guest_ws.receive_json()
            assert not_turn["type"] == "error" and not_turn["code"] == "not_your_turn"

            host_ws.send_json({"action": "resign"})
            host_over = host_ws.receive_json()
            guest_over = guest_ws.receive_json()
            assert host_over["type"] == "game_over" and guest_over["type"] == "game_over"
            assert host_over["result"]["reason"] == "resignation"
            assert host_over["result"]["winner_role"] == "guest"
            assert host_over["result"]["by_user_id"] == 1

    async def read_db():
        async with duel_env.factory() as db:
            attempts = (await db.execute(select(PuzzleAttempt).order_by(PuzzleAttempt.id))).scalars().all()
            users = {user.id: user for user in await db.scalars(select(User).where(User.id.in_([1, 2])))}
            games = await db.scalar(select(func.count(Game.id)))
            ratings = await db.scalar(select(func.count(RatingHistory.id)))
            return [(row.user_id, row.puzzle_id, row.correct) for row in attempts], users, games, ratings

    attempts, users, games, ratings = asyncio.run(read_db())
    assert [(user_id, correct) for user_id, _, correct in attempts] == [(1, False), (2, True), (2, False)]
    assert attempts[0][1] == attempts[1][1] == puzzle_id
    assert attempts[2][1] != puzzle_id
    assert games == 0 and ratings == 0
    for user in users.values():
        assert user.elo == 1500 and user.gigacoins == 50 and user.puzzle_streak == 0


def test_ws_series_deadline_ends_game(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]
    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"],
    ) as host_ws:
        host_ws.receive_json()
        with client.websocket_connect(
            f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
        ) as guest_ws:
            guest_ws.receive_json()
            host_ws.receive_json()
            host_ws.receive_json()
            guest_ws.receive_json()
            room = puzzle_duel_manager.rooms[code]
            room.series_deadline = time.monotonic() - 1
            host_ws.send_json({"action": "sync"})
            host_over = host_ws.receive_json()
            guest_over = guest_ws.receive_json()
            assert host_over["type"] == "game_over" and guest_over["type"] == "game_over"
            assert host_over["result"]["reason"] == "time"
            assert host_over["result"]["winner_role"] is None
            assert host_over["result"]["score"] == {"host": 0, "guest": 0}
            state_msg = host_ws.receive_json()
            assert state_msg["type"] == "state" and state_msg["data"]["phase"] == "over"


def test_ws_third_player_auth_error_and_missing_room(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]
    duel_env.current["id"] = 2
    assert client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join").status_code == 200

    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.third"],
    ) as third_ws, pytest.raises(WebSocketDisconnect) as closed:
        third_ws.receive_json()
    assert closed.value.code == 4403

    async def reject(_token):
        return None, "Сессия истекла из-за неактивности"

    duel_env.monkeypatch.setattr(duel_routes, "_authenticate_socket", reject)
    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.bad"],
    ) as rejected, pytest.raises(WebSocketDisconnect) as auth_closed:
        rejected.receive_json()
    assert auth_closed.value.code == 4401
    assert auth_closed.value.reason == "Сессия истекла из-за неактивности"

    async def accept(_token):
        return duel_env.users["third"], ""

    duel_env.monkeypatch.setattr(duel_routes, "_authenticate_socket", accept)
    with client.websocket_connect(
        f"{WS_PATH}/NOPE9", subprotocols=["gigachess", "access.third"],
    ) as missing, pytest.raises(WebSocketDisconnect) as missing_closed:
        missing.receive_json()
    assert missing_closed.value.code == 4404


def test_third_player_does_not_swallow_timeout_events(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]
    duel_env.current["id"] = 2
    assert client.post(f"/api/pvp/puzzle-duels/rooms/{code}/join").status_code == 200

    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"],
    ) as host_ws:
        assert host_ws.receive_json()["type"] == "state"
        with client.websocket_connect(
            f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
        ) as guest_ws:
            assert guest_ws.receive_json()["type"] == "state"
            assert host_ws.receive_json()["type"] == "player_status"

            puzzle_duel_manager.rooms[code].series_deadline = time.monotonic() - 1
            with client.websocket_connect(
                f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.third"],
            ) as third_ws, pytest.raises(WebSocketDisconnect) as closed:
                third_ws.receive_json()
            assert closed.value.code == 4403

            host_ws.send_json({"action": "sync"})
            host_over = host_ws.receive_json()
            guest_over = guest_ws.receive_json()
            assert host_over["type"] == "game_over" and guest_over["type"] == "game_over"
            assert host_over["result"]["reason"] == "time"
            host_state = host_ws.receive_json()
            assert host_state["type"] == "state" and host_state["data"]["phase"] == "over"


def test_ws_rematch_creates_new_room_and_starts_after_both_connect(duel_env):
    client = duel_env.client
    duel_env.current["id"] = 1
    code = client.post("/api/pvp/puzzle-duels/rooms", json={"format": "series"}).json()["game_id"]
    with client.websocket_connect(
        f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.host"],
    ) as host_ws:
        host_ws.receive_json()
        with client.websocket_connect(
            f"{WS_PATH}/{code}", subprotocols=["gigachess", "access.guest"],
        ) as guest_ws:
            guest_ws.receive_json()
            host_ws.receive_json()
            host_ws.receive_json()
            guest_ws.receive_json()

            host_ws.send_json({"action": "resign"})
            host_ws.receive_json()
            guest_ws.receive_json()

            host_ws.send_json({"action": "rematch"})
            assert host_ws.receive_json()["type"] == "rematch_offered"
            assert guest_ws.receive_json()["type"] == "rematch_offered"
            guest_ws.send_json({"action": "rematch_decline"})
            assert host_ws.receive_json()["type"] == "rematch_declined"
            assert guest_ws.receive_json()["type"] == "rematch_declined"

            host_ws.send_json({"action": "rematch"})
            host_ws.receive_json()
            guest_ws.receive_json()
            guest_ws.send_json({"action": "rematch"})
            rematch_host = host_ws.receive_json()
            rematch_guest = guest_ws.receive_json()
            assert rematch_host["type"] == "rematch" and rematch_guest["type"] == "rematch"
            new_code = rematch_host["game_id"]
            assert new_code and new_code != code
            new_room = puzzle_duel_manager.rooms[new_code]
            assert new_room.host.user_id == 2 and new_room.guest.user_id == 1
            assert new_room.requires_acceptance is True
            assert new_room.phase == "waiting"

            # Реванш-комната стартует, только когда оба подключились по WS.
            with client.websocket_connect(
                f"{WS_PATH}/{new_code}", subprotocols=["gigachess", "access.guest"],
            ) as new_host_ws:
                waiting = new_host_ws.receive_json()
                assert waiting["type"] == "state" and waiting["data"]["phase"] == "waiting"
                assert new_room.phase == "waiting"
                with client.websocket_connect(
                    f"{WS_PATH}/{new_code}", subprotocols=["gigachess", "access.host"],
                ) as new_guest_ws:
                    joined = new_guest_ws.receive_json()
                    assert joined["type"] == "state" and joined["data"]["phase"] == "playing"
                    assert new_host_ws.receive_json()["type"] == "player_status"
                    started_host = new_host_ws.receive_json()
                    started_guest = new_guest_ws.receive_json()
                    assert started_host["type"] == "match_started"
                    assert started_guest["type"] == "match_started"
                    assert new_room.phase == "playing"
                    assert new_room.host.user_id == 2 and new_room.guest.user_id == 1
                    assert len(new_room.series_puzzles) == 10
