"""Локальная регистрация без реальных писем и персональных данных."""
import asyncio
import re
from datetime import date, datetime, timedelta, UTC

import pytest
from sqlalchemy import update

from backend.api_gateway.routes import registration
from backend.models import PendingRegistration, RegistrationConsent, User, UserChessAccount
from backend.models.user import AuthSession, RefreshToken
from backend.services import account_mail, privacy_mail, privacy
from backend.services.local_time import to_local_date
from tests.registration_data import VERSION, adult
from tests.routes.test_privacy import case, PASSWORD, WITHDRAW, DELETE, RESTORE  # noqa: F401

REGISTER = "/api/auth/register"
CONFIRM = "/api/auth/confirm-registration"
LOGIN = "/api/auth/login"
EMAIL = "learner@school.example"
GUARDIAN = "guardian@school.example"
ACCOUNT = {"login": "rook_student", "password": PASSWORD}
MINOR = {**ACCOUNT, "age": 14, "email": EMAIL, "guardian_email": GUARDIAN, "child_mailbox": True,
         "personal": True, "document_version": VERSION}


@pytest.fixture
def env(case, monkeypatch):
    case.messages = []
    monkeypatch.setenv("REGISTRATION_PUBLIC_URL", "https://chess.example")
    monkeypatch.setattr(privacy_mail, "send_message", lambda *args: case.messages.append(args))
    monkeypatch.setattr(registration, "record_audit_event", lambda *args, **kwargs: None)
    return case


def stage(c, fields=MINOR, **changes):
    response = c.client.post(REGISTER, json={**fields, **changes})
    assert response.status_code == 202, response.text
    assert "access_token" not in response.json()
    assert c.messages[-1][0] == EMAIL
    token = re.search(r"https://chess.example/confirm-registration#([\w-]{43})", c.messages[-1][2])[1]
    assert token not in response.text
    return {"token": token}


@pytest.mark.parametrize("changes", [
    {"age": -1}, {"age": 14.5}, {"age": True}, {"age": "14"}, {"age": None},
    {"age": 13}, {"age": 13, "representative": True},
    {"guardian_email": None}, {"guardian_email": EMAIL.upper()}, {"child_mailbox": False},
    {"child_mailbox": "true"}, {"personal": False, "representative": True},
    {"email": ""}, {"age": 18}, {"age": 18, "child_mailbox": False, "guardian_email": None,
                               "representative": True},
])
def test_invalid_fields(env, changes):
    r = env.client.post(REGISTER, json={**MINOR, **changes})
    assert r.status_code == 422
    assert PASSWORD not in r.text and not env.messages
    assert not env.rows(User) and not env.rows(PendingRegistration)


@pytest.mark.parametrize("age,personal,representative", [(13, False, True), (14, True, False),
                                                         (14, True, True), (17, True, True)])
def test_age_roles_and_single_use_activation(env, age, personal, representative):
    c = env
    assert c.client.get("/api/auth/consent-version").json()["version"] == VERSION
    body = stage(c, age=age, personal=personal, representative=representative)
    assert not c.rows(User) and len(c.messages) == 1
    pending = c.rows(PendingRegistration)[0]
    assert pending.digest != body["token"] and pending.password_hash != PASSWORD
    assert c.client.post(LOGIN, json=ACCOUNT).status_code == 401
    assert c.client.post(CONFIRM, json=body).status_code == 200
    assert c.client.post(CONFIRM, json=body).status_code == 400
    assert not c.rows(PendingRegistration)
    user = c.rows(User)[0]
    assert user.registration_age == age
    assert user.majority_on == account_mail.majority_date(to_local_date(user.created_at), age)
    assert [r[0] for r in c.messages] == [EMAIL, EMAIL, GUARDIAN]
    assert body["token"] not in c.messages[-1][2]
    entry, = c.rows(RegistrationConsent)
    assert entry.personal is personal and entry.representative is representative
    assert entry.document_version == VERSION and entry.child_mailbox and entry.accepted_at
    c.headers = {"Authorization": "Bearer " + c.client.post(LOGIN, json=ACCOUNT).json()["access_token"]}
    assert c.client.get("/api/admin/consents", headers=c.headers).status_code == 403
    from tests.test_auth_api import ONBOARDING
    answer = {**ONBOARDING, "q7": "age17plus", "parental_consent": {"granted": False}}
    result = c.client.post("/api/auth/onboarding", json=answer, headers=c.headers)
    assert result.status_code == 200, result.text
    assert "q7" not in result.json()["user"]["onboarding"]["answers"]
    assert c.rows(User)[0].parental_contact == GUARDIAN
    assert c.rows(User)[0].parental_consent is representative


def test_adult(env):
    for missing in ("email", "age", "personal", "document_version"):
        fields = adult(ACCOUNT)
        fields.pop(missing)
        assert env.client.post(REGISTER, json=fields).status_code == 422
    assert not env.messages


@pytest.mark.parametrize("age", [18, 30, 120])
def test_adult_must_confirm_before_login(env, age):
    fields = adult({**ACCOUNT, "age": age, "email": EMAIL})
    code = stage(env, fields)
    assert not env.rows(User) and not env.rows(RegistrationConsent)
    assert not env.rows(RefreshToken) and not env.rows(AuthSession)
    pending, = env.rows(PendingRegistration)
    assert pending.guardian_email is None and code["token"] != pending.digest
    assert env.client.post(LOGIN, json=ACCOUNT).status_code == 401
    assert env.client.post(LOGIN, json={**ACCOUNT, "login": EMAIL}).status_code == 401
    assert env.client.post(REGISTER, json=fields).status_code == 429
    assert len(env.messages) == 1
    assert env.client.post(CONFIRM, json=code).json() == {"status": "activated"}
    assert env.client.post(CONFIRM, json=code).status_code == 400
    assert [m[0] for m in env.messages] == [EMAIL, EMAIL]
    user, = env.rows(User)
    assert user.registration_age == age and user.majority_on is None
    assert user.parental_contact is None and user.parental_consent is None
    entry, = env.rows(RegistrationConsent)
    assert entry.personal and not entry.representative and not entry.child_mailbox
    assert entry.user_id == user.id and entry.document_version == VERSION
    assert not env.rows(PendingRegistration) and not env.rows(AuthSession)
    assert env.client.post(LOGIN, json=ACCOUNT).json()["access_token"]
    assert env.client.post(REGISTER, json=fields).status_code == 409


@pytest.mark.parametrize("available", [True, False])
def test_adult_chess_profile_after_activation(env, monkeypatch, available):
    from backend.api_gateway.routes import chess_profile

    calls = []

    def fetch(platform, username):
        calls.append((platform, username))
        if not available:
            return {"error": "temporarily unavailable"}, 503
        return {"platform": platform, "username": username, "perfs": {}}, 200

    monkeypatch.setattr(chess_profile, "_fetch_profile", fetch)
    profile = {"platform": "lichess", "username": "chess_rook"}
    code = stage(env, adult({**ACCOUNT, "email": EMAIL, "chess_profile": profile}))
    assert not calls and not env.rows(UserChessAccount)
    result = env.client.post(CONFIRM, json=code)
    assert result.json() == {"status": "activated", "profile_linked": available}
    assert calls == [("lichess", "chess_rook")]
    accounts = env.rows(UserChessAccount)
    assert len(accounts) == int(available)
    if available:
        assert accounts[0].username == "chess_rook" and not accounts[0].verified
    assert env.client.post(LOGIN, json=ACCOUNT).status_code == 200


@pytest.mark.parametrize("fields", [MINOR, adult({**ACCOUNT, "email": EMAIL})])
def test_delivery_failure_and_expiry(env, monkeypatch, fields):
    with monkeypatch.context() as m:
        m.setattr(privacy_mail, "configured", lambda: False)
        assert env.client.post(REGISTER, json=fields).status_code == 503
    with monkeypatch.context() as m:
        def fail(*args):
            raise OSError()
        m.setattr(privacy_mail, "send_message", fail)
        assert env.client.post(REGISTER, json=fields).status_code == 503
        assert not env.rows(PendingRegistration)
    body = stage(env, fields)
    async def expire():
        async with env.db() as db:
            await db.execute(update(PendingRegistration).values(expires_at=datetime(2020, 1, 1, tzinfo=UTC)))
            await db.commit()
    asyncio.run(expire())
    assert env.client.post(CONFIRM, json=body).status_code == 400
    asyncio.run(privacy.purge_due())
    assert not env.rows(User) and not env.rows(PendingRegistration)


def test_changed_document_requires_new_decision(env, monkeypatch):
    assert env.client.post(REGISTER, json={**MINOR, "document_version": "1" * 64}).status_code == 409
    body = stage(env)
    async def updated(db):
        return "2" * 64
    monkeypatch.setattr(registration, "consent_version", updated)
    assert env.client.post(CONFIRM, json=body).status_code == 409
    assert not env.rows(User)


def test_admin_incident_privacy_and_majority(env, monkeypatch):
    c = env
    body = stage(c)
    assert c.client.post(CONFIRM, json=body).status_code == 200
    u = c.rows(User)[0]
    c.email = EMAIL
    c.headers = {}
    async def admin():
        return User(login="test-admin", role="admin", id=800)
    monkeypatch.setitem(c.client.app.dependency_overrides, registration.get_current_admin, admin)
    item, = c.client.get("/api/admin/consents").json()["items"]
    assert item["actor"] == "personal" and item["document_version"] == VERSION
    endpoint = f"/api/admin/users/{u.id}/notify-incident"
    info = {"details": "Тестовое оповещение об инциденте"}
    monkeypatch.setattr(account_mail, "local_today", lambda: u.majority_on - timedelta(days=1))
    assert c.client.post(endpoint, json=info).json()["sent"] == 2
    assert [msg[0] for msg in c.messages[-2:]] == [EMAIL, GUARDIAN]
    with monkeypatch.context() as m:
        def partial(address, *args):
            if address == GUARDIAN:
                raise OSError()
        m.setattr(privacy_mail, "send_message", partial)
        assert c.client.post(endpoint, json=info).json() == {"sent": 1, "expected": 2}
    for event in (DELETE, RESTORE):
        code = c.start(event)
        assert c.post(event, code).status_code == 200
        assert [msg[0] for msg in c.messages[-2:]] == [EMAIL, GUARDIAN]
        assert code not in c.messages[-1][2]
    monkeypatch.setattr(account_mail, "local_today", lambda: u.majority_on)
    assert c.client.post(endpoint, json=info).json()["sent"] == 1
    assert c.messages[-1][0] == EMAIL
    before = len(c.messages)
    code = c.start(WITHDRAW)
    assert c.post(WITHDRAW, code).status_code == 200
    assert c.post(WITHDRAW, code).status_code == 200
    assert len(c.messages) == before + 1 and c.messages[-1][0] == EMAIL
    assert not c.rows(RegistrationConsent)


def test_leap_year():
    assert account_mail.majority_date(date(2024, 2, 29), 17) == date(2025, 2, 28)
    assert account_mail.majority_date(date(2024, 2, 29), 14) == date(2028, 2, 29)


def test_password_recovery_only_by_owner(env):
    c = env
    assert c.client.post(CONFIRM, json=stage(c)).status_code == 200
    c.email = EMAIL
    token = c.client.post(LOGIN, json=ACCOUNT).json()["access_token"]
    reset = "reset-password"
    assert c.post(reset, email=GUARDIAN).status_code == 202 and not c.mail
    code = c.start(reset)
    new = "KnightAndRook29"
    assert c.post(reset, code, new_password="short").status_code == 422
    assert c.post(reset, code, new_password=new).json()["status"] == "password_changed"
    assert [msg[0] for msg in c.messages[-2:]] == [EMAIL, GUARDIAN]
    assert code not in c.messages[-1][2] and new not in c.messages[-1][2]
    assert c.post(reset, code, new_password=PASSWORD).status_code == 400
    assert c.client.get("/api/auth/me", headers={"Authorization": "Bearer " + token}).status_code == 401
    assert c.client.post(LOGIN, json=ACCOUNT).status_code == 401
    assert c.client.post(LOGIN, json={**ACCOUNT, "password": new}).status_code == 200
