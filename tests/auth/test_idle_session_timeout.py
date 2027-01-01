"""Per-role inactivity: tests use disposable users only.

Run against a migrated *test* database: python -m pytest -q tests/auth/test_idle_session_timeout.py
"""

from tests.registration_data import register_and_login
import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.app import app
from backend.api_gateway.security import decode_access_token
from backend.db.session import async_session_factory
from backend.models.user import AuthSession, ROLE_ADMIN, ROLE_LEARNER, User
from backend.services.auth_sessions import idle_timeout_seconds, session_is_idle

client = TestClient(app)


@pytest.fixture
def disposable_users():
    logins = []
    yield logins

    async def clean():
        async with async_session_factory() as db:
            if logins:
                await db.execute(delete(User).where(User.login.in_(logins)))
                await db.commit()

    asyncio.run(clean())


def register(logins):
    login = f"idle_{uuid.uuid4().hex[:12]}"
    logins.append(login)
    response = register_and_login(client, {"login": login, "password": "CorrectPass123!"})
    assert response.status_code == 200, response.text
    return login, response.json()


def _sid(access_token):
    return decode_access_token(access_token)["sid"]


def modify_session(access_token, *, minutes_ago, role=None):
    sid = _sid(access_token)

    async def modify():
        async with async_session_factory() as db:
            session = await db.get(AuthSession, sid)
            assert session is not None
            session.last_activity_at = datetime.now(UTC) - timedelta(minutes=minutes_ago)
            if role:
                user = await db.get(User, session.user_id)
                user.role = role
            await db.commit()

    asyncio.run(modify())


def session_last_activity(access_token):
    async def load():
        async with async_session_factory() as db:
            session = await db.get(AuthSession, _sid(access_token))
            return session.last_activity_at
    return asyncio.run(load())


def test_idle_boundaries_unit():
    now = datetime.now(UTC)
    assert idle_timeout_seconds(ROLE_ADMIN) == 15 * 60
    assert idle_timeout_seconds(ROLE_LEARNER) == 60 * 60
    assert not session_is_idle(now - timedelta(minutes=14), ROLE_ADMIN, now)
    assert session_is_idle(now - timedelta(minutes=16), ROLE_ADMIN, now)
    assert not session_is_idle(now - timedelta(minutes=16), ROLE_LEARNER, now)
    assert session_is_idle(now - timedelta(minutes=61), ROLE_LEARNER, now)


def test_admin_expires_while_learner_remains_active(disposable_users):
    _, body = register(disposable_users)
    access = body["access_token"]
    modify_session(access, minutes_ago=16, role=ROLE_ADMIN)
    resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {access}"})
    assert resp.status_code == 401, resp.text

    _, body2 = register(disposable_users)
    access2 = body2["access_token"]
    modify_session(access2, minutes_ago=16, role=ROLE_LEARNER)
    resp2 = client.get("/api/auth/me", headers={"Authorization": f"Bearer {access2}"})
    assert resp2.status_code == 200, resp2.text
    assert resp2.json()["user"]["idle_timeout_seconds"] == 3600


def test_refresh_does_not_count_as_activity(disposable_users):
    _, body = register(disposable_users)
    access = body["access_token"]
    modify_session(access, minutes_ago=10, role=ROLE_ADMIN)
    before = session_last_activity(access)
    response = client.post("/api/auth/refresh", json={"refresh_token": body["refresh_token"]})
    assert response.status_code == 200, response.text
    rotated = response.json()
    assert _sid(rotated["access_token"]) == _sid(access)
    assert session_last_activity(access) == before
    modify_session(rotated["access_token"], minutes_ago=16)
    assert client.post(
        "/api/auth/refresh", json={"refresh_token": rotated["refresh_token"]}
    ).status_code == 401


def test_heartbeat_renews_only_nonexpired_session(disposable_users):
    _, body = register(disposable_users)
    access = body["access_token"]
    modify_session(access, minutes_ago=14, role=ROLE_ADMIN)
    headers = {"Authorization": f"Bearer {access}"}
    response = client.post("/api/auth/activity", json={}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["idle_timeout_seconds"] == 900
    assert client.get("/api/auth/me", headers=headers).status_code == 200
    modify_session(access, minutes_ago=16)
    assert client.post("/api/auth/activity", json={}, headers=headers).status_code == 401


def test_sessions_of_same_user_expire_independently(disposable_users):
    login, first = register(disposable_users)
    second_response = client.post(
        "/api/auth/login", json={"login": login, "password": "CorrectPass123!"}
    )
    assert second_response.status_code == 200, second_response.text
    second = second_response.json()
    assert _sid(first["access_token"]) != _sid(second["access_token"])
    modify_session(first["access_token"], minutes_ago=61)
    old = client.get("/api/auth/me", headers={"Authorization": f"Bearer {first['access_token']}"})
    current = client.get("/api/auth/me", headers={"Authorization": f"Bearer {second['access_token']}"})
    assert old.status_code == 401
    assert current.status_code == 200
