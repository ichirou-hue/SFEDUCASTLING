"""Проверки на локальном ASGI-приложении с управляемым временем."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from limits import parse
from limits.storage import memory

from backend.api_gateway import rate_limit as policy
from tests.registration_data import adult
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import auth
from backend.app import app
from backend.db.session import get_db
from backend.models.user import ROLE_ADMIN

LOGIN = "/api/auth/login"
REGISTER = "/api/auth/register"
START = "/api/level-test/start"
SUBMIT = "/api/level-test/submit"
OLD_START = "/api/learning/level-test/start"
OLD_SUBMIT = "/api/learning/level-test/submit"
CLIENT = TestClient(app, client=("192.0.2.1", 5001))
OTHER = TestClient(app, client=("192.0.2.2", 5001))
FORM = {"login": "fixture-user", "password": "TestPass123!"}


@pytest.fixture
def clock(monkeypatch):
    # Изменяем время только в хранилище квот и в двух счётчиках ошибок.
    now = SimpleNamespace(value=1_900_000_000.0)
    fake_time = SimpleNamespace(time=lambda: now.value)
    monkeypatch.setattr(memory, "time", fake_time)
    monkeypatch.setattr(policy, "time", fake_time)
    for throttle in (policy.source_throttle, auth._login_throttle):
        monkeypatch.setattr(throttle, "_clock", fake_time.time)
    for key, value in dict(after_failures=3, base_delay=20, max_delay=20, ttl=10).items():
        monkeypatch.setattr(policy.source_throttle, key, value)
    monkeypatch.setattr(auth._login_throttle, "after_failures", 10)
    for key in policy.QUOTAS:
        monkeypatch.setitem(policy.QUOTAS, key, parse("50/minute"))
    return now


@pytest.fixture
def db(monkeypatch):
    # В этих тестах не создаются пользователи, сессии и записи аудита.
    session = AsyncMock()
    session.scalar.return_value = None
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: session)
    monkeypatch.setattr(auth, "record_audit_event", lambda *args, **kwargs: None)
    return session


@pytest.mark.parametrize("operation,path,alias,initial", [
    ("login", LOGIN, LOGIN, 422),
    ("register", REGISTER, REGISTER, 422),
    ("level_test_start", START, OLD_START, 401),
    ("level_test_submit", SUBMIT, OLD_SUBMIT, 401),
])
def test_quota_before_validation_and_auth(clock, db, monkeypatch, operation, path, alias, initial):
    monkeypatch.setattr(policy.source_throttle, "after_failures", 20)
    monkeypatch.setitem(policy.QUOTAS, operation, parse("2/minute"))
    assert CLIENT.post(path, json={}).status_code == initial
    assert CLIENT.post(alias, json={}).status_code == initial
    denied = CLIENT.post(path, content=b"{", headers={"Content-Type": "application/json"})
    assert denied.status_code == 429
    assert denied.headers["Retry-After"] == "60"
    assert denied.headers["X-RateLimit-Remaining"] == "0"
    assert denied.json()["detail"]
    assert OTHER.post(alias, json={}).status_code == initial
    clock.value += 59.5
    assert CLIENT.post(alias, json={}).headers["Retry-After"] == "1"
    clock.value += 0.5
    assert CLIENT.post(path, json={}).status_code == initial


def test_source_block_includes_aliases_and_expires(clock, db):
    for name in ("fixture-a", "fixture-b"):
        assert CLIENT.post(LOGIN, json={**FORM, "login": name}).status_code == 401
    clock.value += 9
    blocked = CLIENT.post(LOGIN, json=FORM)
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == "20"
    clock.value += 19.5
    for path in (LOGIN, REGISTER, START, SUBMIT, OLD_START, OLD_SUBMIT):
        response = CLIENT.post(path, json=FORM, headers={"X-Forwarded-For": "192.0.2.2"})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "1"
    assert db.scalar.await_count == 3
    assert OTHER.post(LOGIN, json=FORM).status_code == 401
    clock.value += 0.5
    assert CLIENT.post(LOGIN, json=FORM).status_code == 401
    assert policy.source_throttle.failures("ip:192.0.2.1") == 1


def test_expired_failures_and_registration_conflict(clock, db):
    db.scalar.return_value = object()
    for _ in range(2):
        assert CLIENT.post(REGISTER, json=adult(FORM)).status_code == 409
    clock.value += 10
    assert CLIENT.post(REGISTER, json=adult(FORM)).status_code == 409
    assert CLIENT.post(OLD_START).status_code == 401
    assert CLIENT.post(REGISTER, json=adult(FORM)).status_code == 429
    assert CLIENT.post(LOGIN, json=FORM).status_code == 429
    assert db.scalar.await_count == 4


def test_login_is_scoped_to_source(clock, db, monkeypatch):
    monkeypatch.setattr(auth._login_throttle, "after_failures", 2)
    assert CLIENT.post(LOGIN, json=FORM).status_code == 401
    assert CLIENT.post(LOGIN, json={**FORM, "login": FORM["login"].upper()}).status_code == 429
    assert OTHER.post(LOGIN, json=FORM).status_code == 401
    assert CLIENT.post(START).status_code == 429  # Третья ошибка включает общий запрет.


def test_level_test_business_errors_use_only_endpoint_quota(clock, db, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: SimpleNamespace(effective_role=ROLE_ADMIN))
    monkeypatch.setitem(policy.QUOTAS, "level_test_start", parse("3/minute"))
    for _ in range(3):
        assert CLIENT.post(OLD_START).status_code == 403
    assert CLIENT.post(START).status_code == 429
    assert CLIENT.post(SUBMIT, json={}).status_code == 422
    assert CLIENT.post(LOGIN, json={}).status_code == 422
    assert policy.source_throttle.failures("ip:192.0.2.1") == 0


def test_simultaneous_failures_do_not_extend_block(clock):
    throttle = policy.source_throttle
    key = "ip:192.0.2.5"
    with ThreadPoolExecutor(max_workers=4) as pool:
        delays = list(pool.map(throttle.record_failure, [key] * 8))
    assert sorted(delays) == [0, 0] + [20] * 6
    clock.value += 16
    assert throttle.record_failure(key) == 4
    clock.value += 4
    assert throttle.retry_after(key) == 0
