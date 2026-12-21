"""Lobby endpoint tests for /api/pvp/lobby and /api/pvp/quick."""

import asyncio
import time

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes.pvp import router
from backend.models.user import User
from backend.services.pvp import pvp_manager


@pytest.fixture
def pvp_client():
    app = FastAPI()
    app.include_router(router)
    user = User(id=9182, login="pvp-lobby", nickname="PvpLobby", elo=1250)
    app.dependency_overrides[get_current_user] = lambda: user
    pvp_manager.rooms.clear()
    with TestClient(app) as client:
        yield client
    pvp_manager.rooms.clear()


def test_list_open_empty_no_user_rooms(pvp_client):
    """GET /api/pvp/lobby with no rooms returns empty list."""
    resp = pvp_client.get("/api/pvp/lobby")
    assert resp.status_code == 200
    data = resp.json()
    assert data["rooms"] == []


def test_list_open_shows_rooms_with_free_seat(pvp_client):
    """Rooms with open seat appear; finished rooms do not."""
    pvp_manager.rooms.clear()
    room, _ = pvp_manager.create(1, "Host", 1500, "white", 180, 2, matchmaking=True)
    resp = pvp_client.get("/api/pvp/lobby")
    assert resp.status_code == 200
    data = resp.json()
    room_ids = [r["game_id"] for r in data["rooms"]]
    # Room should appear
    assert room.game_id in room_ids


def test_list_open_sorted_by_creation_time(pvp_client):
    """Rooms returned sorted by created_at ascending (oldest first)."""
    pvp_manager.rooms.clear()
    room1, _ = pvp_manager.create(1, "Host1", 1500, "white", 180, 2, matchmaking=True)
    room2, _ = pvp_manager.create(2, "Host2", 1500, "white", 180, 2, matchmaking=True)
    room3, _ = pvp_manager.create(3, "Host3", 1500, "white", 180, 2, matchmaking=True)
    resp = pvp_client.get("/api/pvp/lobby")
    assert resp.status_code == 200
    data = resp.json()
    room_ids = [r["game_id"] for r in data["rooms"]]
    # Oldest first
    assert room_ids[0] == room1.game_id


def test_list_open_filters_old_rooms_over_30_minutes(pvp_client):
    """Rooms older than 30 min are excluded from lobby list."""
    pvp_manager.rooms.clear()
    room, _ = pvp_manager.create(1, "OldHost", 1500, "white", 180, 2, matchmaking=True)
    import time
    room.created_at = time.monotonic() - 31 * 60
    resp = pvp_client.get("/api/pvp/lobby")
    assert resp.status_code == 200
    data = resp.json()
    room_ids = [r["game_id"] for r in data["rooms"]]
    # Old room should not appear
    assert room.game_id not in room_ids


def test_join_open_sits_second_player_changes_color(pvp_client):
    """join_open seats second player and returns correct color."""
    pvp_manager.rooms.clear()
    room, _ = pvp_manager.create(1, "Host", 1500, "white", 180, 2, matchmaking=True)
    result = asyncio.run(pvp_manager.join_open(2, "Guest", 1400))
    assert result is not None, "join_open should find a room"
    joined_room, color = result
    # The guest should have taken the open seat
    assert joined_room.color_of(2) is not None
    # Color should be "black" since host is white
    assert color == "black"
    # Second join should fail (no open seat)
    result2 = asyncio.run(pvp_manager.join_open(3, "Late", 1300))
    assert result2 is None, "join_open should return None when no open seat"


def test_join_open_skips_hosts_room(pvp_client):
    """join_open does not seat user in their own room."""
    pvp_manager.rooms.clear()
    room, _ = pvp_manager.create(1, "Host", 1500, "white", 180, 2, matchmaking=True)
    # Host trying to join should get None
    result = asyncio.run(pvp_manager.join_open(1, "HostAgain", 1500))
    assert result is None, "Host should not get own room"


def test_quick_creates_room_when_lobby_empty(pvp_client):
    """POST /api/pvp/quick creates room when no suitable open room exists."""
    pvp_manager.rooms.clear()
    # No rooms at all — should create new one with default 300+2
    resp = pvp_client.post("/api/pvp/quick", json={})
    assert resp.status_code == 200
    data = resp.json()
    assert data["joined"] is False
    assert data["time_control"] == 300  # default
    assert data["increment"] == 2  # default
    # Room should exist in manager
    assert pvp_manager.rooms.get(data["game_id"]) is not None


def test_quick_joins_existing_room_when_suitable(pvp_client):
    """POST /api/pvp/quick joins existing suitable room."""
    pvp_manager.rooms.clear()
    # First create a room and manually leave it open
    room, _ = pvp_manager.create(1, "Host", 1500, "white", 180, 2, matchmaking=True)
    # quick should join it
    resp = pvp_client.post("/api/pvp/quick", json={})
    assert resp.status_code == 200
    data = resp.json()
    assert data["joined"] is True
    assert data["game_id"] == room.game_id
    assert data["color"] == "black"


def test_quick_default_time_control_300_2(pvp_client):
    """quick creates room with default time control 300+2 when no suitable room."""
    pvp_manager.rooms.clear()
    resp = pvp_client.post("/api/pvp/quick", json={})
    data = resp.json()
    assert data["time_control"] == 300
    assert data["increment"] == 2

def test_private_invitation_stays_private(pvp_client):
    room, _ = pvp_manager.create(99, "Private", 1500, "white", 180, 2)
    assert pvp_client.get("/api/pvp/lobby").json()["rooms"] == []
    assert pvp_client.post("/api/pvp/quick").json()["game_id"] != room.game_id
