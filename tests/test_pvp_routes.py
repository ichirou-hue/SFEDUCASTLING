"""HTTP contract checks for the PvP router, independent of the full app stack."""

import pytest
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import pvp as pvp_routes
from backend.api_gateway.routes.pvp import router
from backend.models.user import User
from backend.services.pvp import pvp_manager


@pytest.fixture
def pvp_client():
    app = FastAPI()
    app.include_router(router)
    user = User(id=9182, login="pvp-test", nickname="PvpTester", elo=1250)
    app.dependency_overrides[get_current_user] = lambda: user
    pvp_manager.rooms.clear()
    with TestClient(app) as client:
        yield client
    pvp_manager.rooms.clear()


def test_create_and_read_private_room_contract(pvp_client):
    created = pvp_client.post(
        "/api/pvp/rooms",
        json={"color": "black", "time_control": 300, "increment": 3},
    )

    assert created.status_code == 200
    data = created.json()
    assert data["game_id"] == data["room_code"]
    assert len(data["game_id"]) == 5
    assert data["color"] == "black"

    snapshot = pvp_client.get(f"/api/pvp/rooms/{data['game_id']}")
    assert snapshot.status_code == 200
    assert snapshot.json()["black_player"]["display_name"] == "PvpTester"
    assert snapshot.json()["waiting_opponent"] is True


def test_room_settings_are_bounded_by_api_contract(pvp_client):
    response = pvp_client.post(
        "/api/pvp/rooms",
        json={"color": "white", "time_control": 5, "increment": 100},
    )

    assert response.status_code == 422


def test_host_can_cancel_only_their_open_room(pvp_client):
    created = pvp_client.post("/api/pvp/rooms", json={"color": "white"}).json()

    response = pvp_client.delete(f"/api/pvp/rooms/{created['game_id']}")

    assert response.status_code == 204
    assert pvp_client.get(f"/api/pvp/rooms/{created['game_id']}").status_code == 404


def test_two_players_receive_live_moves_and_illegal_move_does_not_change_position(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    white = User(id=9183, login="white-test", nickname="WhiteTester", elo=1300)
    black = User(id=9184, login="black-test", nickname="BlackTester", elo=1200)
    room, _ = pvp_manager.create(white.id, white.nickname, white.elo, "white", 180, 2)

    async def authenticate(token):
        return ({"white": white, "black": black}.get(token), "")

    monkeypatch.setattr(pvp_routes, "_authenticate_socket", authenticate)

    with TestClient(app) as client:
        with client.websocket_connect(
            f"/ws/pvp/{room.game_id}", subprotocols=["gigachess", "access.white"],
        ) as white_socket:
            assert white_socket.receive_json()["type"] == "game_state"
            with client.websocket_connect(
                f"/ws/pvp/{room.game_id}", subprotocols=["gigachess", "access.black"],
            ) as black_socket:
                assert black_socket.receive_json()["type"] == "game_state"
                connected = white_socket.receive_json()
                assert connected["type"] == "player_status"
                assert connected["data"]["waiting_opponent"] is False

                white_socket.send_json({"action": "move", "move": "e2e4"})
                white_update = white_socket.receive_json()
                black_update = black_socket.receive_json()
                assert white_update["type"] == black_update["type"] == "move_made"
                assert white_update["data"]["fen"] == black_update["data"]["fen"]
                assert white_update["data"]["moves"] == ["e4"]

                before_illegal_move = white_update["data"]["fen"]
                white_socket.send_json({"action": "move", "move": "e2e5"})
                rejection = white_socket.receive_json()
                assert rejection["type"] == "error"
                assert room.board.fen() == before_illegal_move

    pvp_manager.rooms.pop(room.game_id, None)


def test_socket_reports_auth_failure_after_websocket_handshake(monkeypatch):
    app = FastAPI()
    app.include_router(router)

    async def reject(_token):
        return None, "Сессия истекла из-за неактивности"

    monkeypatch.setattr(pvp_routes, "_authenticate_socket", reject)

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/pvp/ABCDE", subprotocols=["gigachess", "access.invalid"],
        ) as socket, pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()

    assert closed.value.code == 4401
    assert closed.value.reason == "Сессия истекла из-за неактивности"


def test_socket_reports_missing_room_after_websocket_handshake(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    user = User(id=9185, login="socket-test", nickname="SocketTester", elo=None)

    async def authenticate(_token):
        return user, ""

    monkeypatch.setattr(pvp_routes, "_authenticate_socket", authenticate)
    pvp_manager.rooms.pop("NOPE2", None)

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/pvp/NOPE2", subprotocols=["gigachess", "access.valid"],
        ) as socket, pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()

    assert closed.value.code == 4404
    assert closed.value.reason == "Комната не найдена"
