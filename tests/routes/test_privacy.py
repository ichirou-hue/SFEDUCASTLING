"""Живые маршруты, изолированное хранилище, без отправки писем наружу."""
from tests.registration_data import adult, register_and_login
import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway.routes import auth
from backend.app import app
from backend.db import session
from backend.db.base import Base
from backend.models import (ChatMessage, DatasetMove, Game, GameMove, GigacoinEvent,
                            PrivacyCode, User, UserCosmetic)
from backend.models.user import AuthSession, RefreshToken
from backend.services import avatar_service, privacy, privacy_mail

DELETE = "delete-account"
WITHDRAW = "withdraw-consent"
RESTORE = "restore-account"
LINK = "link-email"
PASSWORD = "SampleOnly123!"


@pytest.fixture
def case(tmp_path, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///" + (tmp_path / "test.sqlite").as_posix(), poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create())
    monkeypatch.setattr(privacy, "async_session_factory", factory)
    monkeypatch.setattr(session, "async_session_factory", factory)
    monkeypatch.setattr(auth, "record_audit_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(auth.registration, "record_audit_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(avatar_service, "AVATAR_DIR", tmp_path / "avatars")
    monkeypatch.setattr(privacy_mail, "configured", lambda: True)
    monkeypatch.setattr(privacy_mail, "send_message", lambda *args: None)
    client = TestClient(app)
    c = SimpleNamespace(client=client, db=factory, mail=[], now=datetime(2027, 1, 1, 12, 0, tzinfo=UTC))
    monkeypatch.setattr(privacy, "now_utc", lambda: c.now)
    monkeypatch.setattr(privacy_mail, "send_code", lambda *args: c.mail.append(args))

    def register(email=True):
        login = "privacy_" + uuid4().hex[:12]
        c.email = login + "@example.org"
        c.login = {"login": login, "password": PASSWORD}
        r = register_and_login(client, {**c.login, "email": c.email})
        assert r.status_code == 200, r.text
        c.uid = r.json()["user"]["id"]
        if not email:
            # Старый аккаунт до введения обязательной почты.
            async def legacy():
                async with c.db() as db:
                    u = await db.get(User, c.uid)
                    u.email = u.registration_age = None
                    await db.commit()
            asyncio.run(legacy())
        c.headers = {"Authorization": "Bearer " + r.json()["access_token"]}
        c.refresh = r.json()["refresh_token"]

    def post(action, code=None, email=None, **extra):
        return client.post("/api/privacy/" + action, headers=c.headers if action == LINK else {},
                           json={"email": email or c.email, "code": code, **extra})

    def start(action, **kw):
        n = len(c.mail)
        r = post(action, **kw)
        assert r.status_code == 202, r.text
        assert len(c.mail) == n + 1 and c.mail[-1][:2] == (c.email, action)
        assert c.mail[-1][2] not in r.text
        return c.mail[-1][2]

    def rows(model):
        async def fetch():
            async with factory() as db:
                return list(await db.scalars(select(model)))
        return asyncio.run(fetch())

    c.rows, c.register, c.post, c.start = rows, register, post, start
    yield c
    client.close()
    asyncio.run(engine.dispose())


async def assets(c):
    async with c.db() as db:
        u = await db.get(User, c.uid)
        u.gigacoins = 92
        u.equipped_profile_accent = "green"
        u.equipped_avatar_frame = "gold"
        u.avatar_filename = avatar_service.store_avatar(u.id, b"avatar")
        db.add_all([
            UserCosmetic(user_id=u.id, cosmetic_id="gold", is_equipped=True),
            GigacoinEvent(user_id=u.id, ref="r", reason="win", amount=92),
            ChatMessage(user_id=u.id, text="private"),
            DatasetMove(user_id=u.id, fen="fen", user_move="e2e4"),
        ])
        game = Game(user_id=u.id)
        db.add(game)
        await db.flush()
        db.add(GameMove(game_id=game.id, move_no=1, fen="fen", uci="e2e4", turn="w"))
        await db.commit()
        return avatar_service.avatar_path(u.avatar_filename)


def assert_erased(c):
    for model in (User, UserCosmetic, GigacoinEvent, ChatMessage, DatasetMove,
                  Game, GameMove, RefreshToken, AuthSession):
        assert c.rows(model) == [], model
    assert all(r.user_id is None and r.completed_at for r in c.rows(PrivacyCode))


def test_address_proof_and_limits(case):
    c = case
    c.register()
    outsider = "different@example.org"
    assert c.post(DELETE, email=outsider).status_code == 202 and not c.mail
    code = c.start(DELETE)
    assert c.post(DELETE).status_code == 202 and len(c.mail) == 1
    assert c.post(DELETE, code, email=outsider).status_code == 400
    assert c.post(WITHDRAW, code).status_code == 400
    assert c.post(DELETE, "x" * 24).status_code == 400
    assert c.post(DELETE, email="a@b.io,attacker@example.com").status_code == 422
    c.now += timedelta(minutes=15)
    assert c.post(DELETE, code).status_code == 400
    assert c.client.get("/api/auth/me", headers=c.headers).status_code == 200
    assert asyncio.run(privacy.purge_due()) == 0 and not c.rows(PrivacyCode)


def test_delete_restore_and_session_invalidation(case):
    c = case
    c.register()
    path = asyncio.run(assets(c))
    code = c.start(DELETE)
    response = c.post(DELETE, code)
    assert response.status_code == 200, response.text
    due = c.now + timedelta(days=30)
    assert datetime.fromisoformat(response.json()["delete_at"]) == due
    c.now += timedelta(days=29, hours=23, minutes=59)
    assert c.post(DELETE, code).json() == response.json()
    assert c.post(DELETE).status_code == 202 and len(c.mail) == 1
    assert asyncio.run(privacy.purge_due()) == 0
    assert c.client.get("/api/auth/me", headers=c.headers).status_code == 401
    assert c.client.post("/api/auth/refresh", json={"refresh_token": c.refresh}).status_code == 401
    assert c.client.post("/api/auth/login", json=c.login).status_code == 401
    assert c.client.get(f"/api/users/{c.uid}/public").status_code == 404
    assert c.client.get(f"/api/avatars/{c.uid}/{path.name}").status_code == 404
    assert c.login["login"] not in c.client.get("/api/leaderboard").text
    assert c.client.post("/api/auth/register", json=adult(c.login)).status_code == 409
    restore = c.start(RESTORE)
    assert c.post(RESTORE, restore).json()["status"] == "restored"
    assert c.post(RESTORE, restore).json()["status"] == "restored"
    assert c.client.get("/api/auth/me", headers=c.headers).status_code == 401
    assert c.post(DELETE, code).json() == response.json()
    c.now += timedelta(days=2)
    assert asyncio.run(privacy.purge_due()) == 0
    r = c.client.post("/api/auth/login", json=c.login)
    assert r.status_code == 200, r.text
    user = r.json()["user"]
    assert (user["gigacoins"], user["equipped_avatar_frame"], user["equipped_profile_accent"]) == (92, "gold", "green")
    assert c.rows(UserCosmetic)[0].is_equipped and path.exists()


def test_expiry_irreversible_and_purge_is_idempotent(case):
    c = case
    c.register()
    path = asyncio.run(assets(c))
    c.post(DELETE, c.start(DELETE))
    c.now += timedelta(days=30) - timedelta(seconds=1)
    restore = c.start(RESTORE)
    assert asyncio.run(privacy.purge_due()) == 0
    c.now += timedelta(seconds=1)
    assert c.post(RESTORE, restore).status_code == 400
    assert asyncio.run(privacy.purge_due()) == 1
    assert asyncio.run(privacy.purge_due()) == 0
    assert_erased(c)
    assert not path.exists()


def test_withdraw_is_immediate_and_replay_cannot_touch_new_user(case):
    c = case
    c.register()
    path = asyncio.run(assets(c))
    code = c.start(WITHDRAW)
    first = c.post(WITHDRAW, code)
    assert first.json()["status"] == "erased"
    assert_erased(c)
    assert not path.exists()
    assert c.post(WITHDRAW, code).json() == first.json()
    assert c.post(RESTORE).status_code == 202 and len(c.mail) == 1
    assert register_and_login(c.client, {**c.login, "email": c.email}).status_code == 200
    assert c.post(WITHDRAW, code).json() == first.json()
    assert len(c.rows(User)) == 1


def test_withdraw_overrides_pending_deletion(case):
    c = case
    c.register()
    assert c.post(DELETE, c.start(DELETE)).status_code == 200
    restore = c.start(RESTORE)
    assert c.post(WITHDRAW, c.start(WITHDRAW)).status_code == 200
    assert c.post(RESTORE, restore).status_code == 400
    assert_erased(c)


def test_first_link_only(case):
    c = case
    c.register(False)
    assert c.post(LINK, password="wrong").status_code == 403
    code = c.start(LINK, password=PASSWORD)
    assert c.post(LINK, code, password=PASSWORD).json()["status"] == "linked"
    assert c.rows(User)[0].email == c.email
    assert c.post(LINK, email="other@example.org", password=PASSWORD).status_code == 409
    assert c.post(DELETE, c.start(DELETE)).json()["status"] == "scheduled"


def test_mail_disabled_fails_closed(case, monkeypatch):
    c = case
    c.register()
    monkeypatch.setattr(privacy_mail, "configured", lambda: False)
    assert c.post(WITHDRAW).status_code == 503
    assert not c.rows(PrivacyCode) and len(c.rows(User)) == 1


def test_shared_game_preserves_opponent(case):
    c = case
    c.register()
    async def seed():
        async with c.db() as db:
            other = User(login="other", password_hash="hash")
            db.add(other)
            await db.flush()
            db.add(Game(user_id=c.uid, engine="pvp", white="personal", black="other",
                        meta={"white_user_id": c.uid, "white_name": "personal", "black_user_id": other.id}))
            await db.commit()
            return other.id
    other_id = asyncio.run(seed())
    assert c.post(WITHDRAW, c.start(WITHDRAW)).status_code == 200
    game, = c.rows(Game)
    assert game.user_id == other_id and game.black == "other"
    assert "white_user_id" not in game.meta and "personal" not in str(game.meta)
    assert game.white == "Удалённый игрок"


def test_two_parallel_confirmations_have_one_receipt(case):
    from concurrent.futures import ThreadPoolExecutor
    c = case
    c.register()
    code = c.start(DELETE)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: c.post(DELETE, code), range(2)))
    assert [r.status_code for r in results] == [200, 200]
    assert results[0].json() == results[1].json()
    assert len(c.rows(PrivacyCode)) == 1
    assert len(c.rows(User)) == 1 and not c.rows(AuthSession)


def test_mail_failure_can_retry_and_no_plaintext_code(case, monkeypatch):
    c = case
    c.register()
    def fail(*args):
        raise OSError("mail delivery failed")
    with monkeypatch.context() as m:
        m.setattr(privacy_mail, "send_code", fail)
        assert c.post(DELETE).status_code == 202
    assert not c.rows(PrivacyCode)
    code = c.start(DELETE)
    row, = c.rows(PrivacyCode)
    assert code not in str(vars(row)) and c.email not in str(vars(row))


def test_avatar_failure_is_retried_after_commit(case, monkeypatch):
    c = case
    c.register()
    path = asyncio.run(assets(c))
    code = c.start(WITHDRAW)
    def denied(*args, **kwargs):
        raise PermissionError()
    with monkeypatch.context() as m:
        m.setattr(type(path), "unlink", denied)
        assert c.post(WITHDRAW, code).json()["status"] == "erased"
    assert path.is_file() and not c.rows(User)
    asyncio.run(privacy.purge_due())
    assert not path.exists()


def test_mail_delivery_destination_and_tls(monkeypatch):
    from unittest.mock import patch
    monkeypatch.setenv("PRIVACY_SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("PRIVACY_SMTP_FROM", "site@example.org")
    monkeypatch.setenv("PRIVACY_SMTP_PORT", "587")
    monkeypatch.setenv("PRIVACY_SMTP_USER", "")
    with patch.object(privacy_mail.smtplib, "SMTP") as transport:
        privacy_mail.send_code("registered@example.org", WITHDRAW, "sample-verification-code")
        smtp = transport.return_value
        smtp.starttls.assert_called_once()
        mail = smtp.send_message.call_args
        assert mail.kwargs["to_addrs"] == ["registered@example.org"]
        assert "sample-verification-code" in mail.args[0].get_content()
        assert "sample-verification-code" not in mail.args[0]["Subject"]
