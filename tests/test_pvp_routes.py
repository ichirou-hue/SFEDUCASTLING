"""HTTP contract checks for the PvP router, independent of the full app stack."""

from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient
import pytest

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


@pytest.fixture
def connected_pair(monkeypatch):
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

                yield room, white_socket, black_socket
    pvp_manager.rooms.pop(room.game_id, None)
    pvp_manager.rooms.pop(room.rematch_id, None)


def test_draw_and_mutual_rematch_are_distinct_transitions(connected_pair):
    room, white, black = connected_pair

    def exchange(sender, action, expected):
        sender.send_json({"action": action})
        event = white.receive_json()
        assert event == black.receive_json()
        assert event["type"] == expected
        assert event["data"]["game_id"] == room.game_id
        return event

    exchange(white, "draw_offer", "draw_offered")
    exchange(black, "draw_decline", "draw_declined")
    exchange(black, "draw_offer", "draw_offered")
    draw = exchange(white, "draw_accept", "game_over")["data"]
    assert draw["result"] == "1/2-1/2" and draw["draw_offered_by"] is None
    assert draw["rematch_id"] is None and not draw["clock_running"]
    exchange(white, "rematch", "rematch_offered")
    white.send_json({"action": "rematch"})
    exchange(black, "rematch_decline", "rematch_declined")
    assert room.rematch_id is None
    exchange(black, "rematch", "rematch_offered")
    event = exchange(white, "rematch", "rematch")
    new = pvp_manager.rooms[event["game_id"]]
    assert new.white.user_id == room.black.user_id
    assert new.black.user_id == room.white.user_id
    assert new.game_id != room.game_id and not new.game_over and room.game_over


def test_expired_clock_precedes_draw_acceptance(connected_pair, monkeypatch):
    room, white, black = connected_pair

    async def save(_room):
        return True

    monkeypatch.setattr(pvp_routes, "record_pvp_game", save)
    white.send_json({"action": "move", "move": "e2e4"})
    assert white.receive_json() == black.receive_json()
    white.send_json({"action": "draw_offer"})
    assert white.receive_json() == black.receive_json()
    room.last_move_at -= 300
    black.send_json({"action": "draw_accept"})
    event = white.receive_json()
    assert event == black.receive_json()
    assert event["reason"] == "timeout" and event["result"] == "1-0"


def test_two_players_receive_live_moves_and_illegal_move_does_not_change_position(connected_pair):
    room, white_socket, black_socket = connected_pair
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


def test_reconnect_replaces_old_socket_without_false_offline_status(connected_pair):
    room, old, opponent = connected_pair
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client, client.websocket_connect(
        f"/ws/pvp/{room.game_id}", subprotocols=["gigachess", "access.white"],
    ) as replacement:
        assert replacement.receive_json()["type"] == "game_state"
        assert opponent.receive_json()["connected"] is True
        with pytest.raises(WebSocketDisconnect) as closed:
            old.receive_json()
        assert closed.value.code == 4409
        replacement.send_json({"action": "move", "move": "e2e4"})
        assert opponent.receive_json()["type"] == "move_made"


def test_pvp_uvicorn_websocket_transport():
    import asyncio
    import socket

    import uvicorn
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosedError

    app = FastAPI()
    app.include_router(router)

    async def probe():
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, log_config=None, lifespan="off"))
            task = asyncio.create_task(server.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(10):
                    while not server.started:
                        if task.done():
                            await task
                            pytest.fail("Uvicorn stopped before startup")
                        await asyncio.sleep(0.01)
                    async with connect(
                        f"ws://127.0.0.1:{port}/ws/pvp/ABCDE", subprotocols=["gigachess"]
                    ) as ws:
                        assert ws.subprotocol == "gigachess"
                        with pytest.raises(ConnectionClosedError):
                            await ws.recv()
                        assert ws.close_code == 4401
            finally:
                server.should_exit = True
                await task

    asyncio.run(probe())


def test_socket_reports_auth_failure_after_websocket_handshake(monkeypatch):
    app = FastAPI()
    app.include_router(router)

    async def reject(_token):
        return None, "Сессия истекла из-за неактивности"

    monkeypatch.setattr(pvp_routes, "_authenticate_socket", reject)

    with TestClient(app) as client, client.websocket_connect(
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

    with TestClient(app) as client, client.websocket_connect(
        "/ws/pvp/NOPE2", subprotocols=["gigachess", "access.valid"],
    ) as socket, pytest.raises(WebSocketDisconnect) as closed:
        socket.receive_json()

    assert closed.value.code == 4404
    assert closed.value.reason == "Комната не найдена"


def test_both_clients_receive_same_position_after_takeback(connected_pair):
    room, white, black = connected_pair

    def send(socket, action, **data):
        socket.send_json({"action": action, "revision": room.revision, **data})
        event = white.receive_json()
        assert event == black.receive_json()
        return event["data"]

    send(white, "move", move="e2e4")
    before = send(black, "move", move="d7d5")
    send(white, "move", move="e4d5")
    offer = send(white, "takeback_offer")
    assert offer["takeback_by"] == room.white.user_id
    white.send_json({"action": "takeback_accept", "revision": offer["revision"]})
    assert white.receive_json()["type"] == "error"
    declined = send(black, "takeback_decline")
    assert declined["takeback_by"] is None and declined["moves"][-1] == "exd5"
    send(white, "takeback_offer")
    after = send(black, "takeback_accept")
    assert after["fen"] == before["fen"]
    assert after["moves"] == before["moves"]
    assert after["turn"] == "white" and after["last_move"] == "d7d5"
    assert after["takeback_by"] is None
    assert send(white, "move", move="g1f3")["moves"] == ["e4", "d5", "Nf3"]
