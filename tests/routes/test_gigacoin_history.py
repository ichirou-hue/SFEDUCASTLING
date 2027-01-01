"""Тесты для GET /api/gigacoins/history"""

from tests.registration_data import register_and_login
import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.user import User
from backend.models.user_cosmetic import UserCosmetic

client = TestClient(app)

PASSWORD = "Sup3rSecret!"


@pytest.fixture()
def cleanup():
    """Удаляет созданных пользователей вместе с их косметикой и событиями."""
    logins: list[str] = []

    def track(login: str) -> str:
        logins.append(login)
        return login

    yield track

    async def _clean():
        if not logins:
            return
        async with async_session_factory() as db:
            user_ids = list(
                (await db.scalars(select(User.id).where(User.login.in_(logins)))).all()
            )
            if user_ids:
                await db.execute(
                    delete(GigacoinEvent).where(GigacoinEvent.user_id.in_(user_ids))
                )
                await db.execute(
                    delete(UserCosmetic).where(UserCosmetic.user_id.in_(user_ids))
                )
            await db.execute(delete(User).where(User.login.in_(logins)))
            await db.commit()

    asyncio.run(_clean())


def _register(cleanup) -> tuple[str, int]:
    login = f"history_{uuid.uuid4().hex[:8]}"
    r = register_and_login(client, {"login": login, "password": PASSWORD})
    assert r.status_code == 200, r.text
    body = r.json()
    return body["access_token"], body["user"]["id"]


def _make_events(user_id: int, events: list[tuple[str, int, str]]) -> None:
    async def _make_all():
        async with async_session_factory() as db:
            for reason, amount, ref in events:
                db.add(GigacoinEvent(user_id=user_id, reason=reason, ref=ref, amount=amount))
            await db.commit()

    asyncio.run(_make_all())


def _set_balance(user_id: int, amount: int) -> None:
    async def _set():
        async with async_session_factory() as db:
            user = await db.scalar(select(User).where(User.id == user_id))
            user.gigacoins = amount
            db.add(user)
            await db.commit()

    asyncio.run(_set())


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_history_new_first_and_balance(cleanup):
    """Новые события сначала; баланс в ответе совпадает с балансом пользователя."""
    token, user_id = _register(cleanup)
    _set_balance(user_id, 500)
    headers = _headers(token)

    # Insert events with increasing IDs so newest has largest id
    _make_events(user_id, [
        ("shop_purchase", -100, "ref1"),
        ("daily", 50, "ref2"),
        ("puzzle", 200, "ref3"),
    ])

    r = client.get("/api/gigacoins/history?limit=3", headers=headers)
    assert r.status_code == 200, r.text
    data = r.json()

    assert data["balance"] == 500, f"Expected balance 500, got {data['balance']}"
    items = data["items"]
    assert len(items) == 3
    # Newest first: puzzle(200) -> daily(50) -> shop_purchase(-100)
    assert items[0]["reason"] == "puzzle"
    assert items[0]["amount"] == 200
    assert items[1]["reason"] == "daily"
    assert items[1]["amount"] == 50
    assert items[2]["reason"] == "shop_purchase"
    assert items[2]["amount"] == -100


def test_history_pagination(cleanup):
    """Пагинация: limit=2 -> 2 элемента + next_cursor, второй запрос -> остаток + None."""
    token, user_id = _register(cleanup)
    headers = _headers(token)

    _make_events(user_id, [
        ("shop_purchase", -10, "a"),
        ("daily", 5, "b"),
        ("puzzle", 20, "c"),
    ])

    # First page: limit=2
    r1 = client.get("/api/gigacoins/history?limit=2", headers=headers)
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert len(d1["items"]) == 2
    assert d1["next_cursor"] is not None

    # Second page with cursor = last id from first page
    last_id = d1["items"][1]["id"]
    r2 = client.get(f"/api/gigacoins/history?limit=2&cursor={last_id}", headers=headers)
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert len(d2["items"]) == 1
    assert d2["next_cursor"] is None


def test_history_other_users_events_ignored(cleanup):
    """Чужие события не попадают в ответ."""
    token, user_id = _register(cleanup)
    headers = _headers(token)

    # Register a second user and create events for them
    import uuid as _uuid
    other_login = f"other_{_uuid.uuid4().hex[:8]}"
    r = register_and_login(client, {"login": other_login, "password": PASSWORD})
    assert r.status_code == 200, r.text
    other_user_id = r.json()["user"]["id"]

    async def _add_other_events():
        async with async_session_factory() as db:
            db.add(GigacoinEvent(user_id=other_user_id, reason="shop_purchase", ref="x", amount=-50))
            db.add(GigacoinEvent(user_id=other_user_id, reason="daily", ref="y", amount=20))
            await db.commit()

    asyncio.run(_add_other_events())

    # Query as first user - should see only their own events (none here)
    r = client.get("/api/gigacoins/history?limit=10", headers=headers)
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["items"]) == 0


def test_history_unknown_reason_returns_as_is(cleanup):
    """Неизвестный reason отдаётся как есть и не падает."""
    token, user_id = _register(cleanup)
    headers = _headers(token)

    async def _add_event():
        async with async_session_factory() as db:
            db.add(GigacoinEvent(user_id=user_id, reason="some_unknown_reason", ref="x", amount=42))
            await db.commit()

    asyncio.run(_add_event())

    r = client.get("/api/gigacoins/history?limit=1", headers=headers)
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["items"]) == 1
    assert data["items"][0]["title"] == "some_unknown_reason"
    assert data["items"][0]["amount"] == 42


def test_history_limit_validation(cleanup):
    """limit=0 и limit=1000 -> 422."""
    token, user_id = _register(cleanup)
    headers = _headers(token)

    r0 = client.get("/api/gigacoins/history?limit=0", headers=headers)
    assert r0.status_code == 422, f"Expected 422 for limit=0, got {r0.status_code}"

    r1000 = client.get("/api/gigacoins/history?limit=1000", headers=headers)
    assert r1000.status_code == 422, f"Expected 422 for limit=1000, got {r1000.status_code}"
