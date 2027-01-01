"""Тесты вкладки «Логи»: файловый журнал сервера и журнал действий."""

from tests.registration_data import activate_adult
import asyncio
import logging
import uuid
from datetime import UTC, datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool, StaticPool

from backend.api_gateway import app_logging
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.log_redaction import install_safe_log_redaction
from backend.api_gateway.routes.admin_logs import (
    build_admin_audit_overview,
    router,
)
from backend.api_gateway.security import hash_password
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.audit_event import AuditEvent
from backend.models.user import User
from backend.services import audit_log
from backend.services.app_log_reader import read_app_logs

LOG_SAMPLE = """\
2026-12-21T11:00:00.000Z INFO app.main: Server started
2026-12-21T11:05:00.000Z WARNING uvicorn.error: Slow request
2026-12-21T11:10:00.000Z ERROR app.chat: Request failed
Traceback (most recent call last):
  File "app.py", line 1, in <module>
ValueError: boom
"""


class AsyncFromSync:
    """Тонкий адаптер синхронной сессии SQLAlchemy под async-интерфейс."""

    def __init__(self, session):
        self.session = session

    async def scalar(self, stmt):
        return self.session.scalar(stmt)

    async def execute(self, stmt):
        return self.session.execute(stmt)

    async def scalars(self, stmt):
        return self.session.scalars(stmt)


def _write_logs(tmp_path):
    log_file = tmp_path / "app.log"
    log_file.write_text(
        "2026-12-20T10:00:00.000Z INFO app.old: Old record\n" + LOG_SAMPLE,
        encoding="utf-8",
    )
    # Ротация старше текущего файла: сначала совсем старое, затем 19 декабря.
    (tmp_path / "app.log.1").write_text(
        "2026-12-01T10:00:00.000Z INFO app.older: Too old\n"
        "2026-12-19T09:00:00.000Z INFO app.legacy: From rotation\n",
        encoding="utf-8",
    )
    return log_file


def test_read_app_logs_filters_orders_and_paginates(tmp_path):
    log_file = _write_logs(tmp_path)
    now = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)

    page = read_app_logs(log_file, days=7, limit=2, offset=0, now=now)
    assert page["available"] is True
    assert page["total"] == 5
    assert [item["level"] for item in page["items"]] == ["ERROR", "WARNING"]
    assert page["items"][0]["details"].startswith("Traceback")
    assert "ValueError: boom" in page["items"][0]["details"]
    assert page["pagination"] == {
        "total": 5,
        "limit": 2,
        "offset": 0,
        "has_more": True,
    }
    # Сводка по уровням считается по периоду и не зависит от limit/offset.
    assert page["summary"]["by_level"] == {
        "DEBUG": 0, "INFO": 3, "WARNING": 1, "ERROR": 1, "CRITICAL": 0,
    }
    assert page["summary"]["total"] == 5
    assert page["summary"]["http"] == {
        "requests": 0,
        "by_class": {"4xx": 0, "5xx": 0},
        "by_status": {},
        "endpoints": [],
        "pairs": 0,
    }

    rest = read_app_logs(log_file, days=7, limit=50, offset=4, now=now)
    assert [item["message"] for item in rest["items"]] == ["From rotation"]
    assert rest["pagination"]["has_more"] is False

    warnings = read_app_logs(log_file, days=7, level="WARNING", now=now)
    assert [item["level"] for item in warnings["items"]] == ["ERROR", "WARNING"]
    # Фильтр уровня сужает список, но не сводку по уровням.
    assert warnings["summary"] == page["summary"]

    errors = read_app_logs(log_file, days=7, level="ERROR", now=now)
    assert [item["message"] for item in errors["items"]] == ["Request failed"]

    search = read_app_logs(log_file, days=7, query="SLOW REQUEST", now=now)
    assert [item["logger"] for item in search["items"]] == ["uvicorn.error"]
    assert search["summary"]["by_level"] == {
        "DEBUG": 0, "INFO": 0, "WARNING": 1, "ERROR": 0, "CRITICAL": 0,
    }
    assert search["summary"]["total"] == 1

    search_details = read_app_logs(log_file, days=7, query="traceback", now=now)
    assert [item["level"] for item in search_details["items"]] == ["ERROR"]

    search_rotation = read_app_logs(log_file, days=7, query="app.legacy", now=now)
    assert [item["message"] for item in search_rotation["items"]] == ["From rotation"]

    recent = read_app_logs(log_file, days=1, now=now)
    assert recent["total"] == 3
    assert recent["summary"]["total"] == 3
    assert recent["summary"]["by_level"] == {
        "DEBUG": 0,
        "INFO": 1,
        "WARNING": 1,
        "ERROR": 1,
        "CRITICAL": 0,
    }
    assert all(item["created_at"].startswith("2026-12-21") for item in recent["items"])

    with pytest.raises(ValueError):
        read_app_logs(log_file, level="TRACE", now=now)
    with pytest.raises(ValueError):
        read_app_logs(log_file, days=0, now=now)
    with pytest.raises(ValueError):
        read_app_logs(log_file, limit=500, now=now)
    with pytest.raises(ValueError):
        read_app_logs(log_file, offset=-1, now=now)


def test_read_app_logs_missing_file(tmp_path):
    result = read_app_logs(tmp_path / "missing.log")
    assert result["available"] is False
    assert result["items"] == []
    assert result["total"] == 0
    assert result["summary"]["total"] == 0
    assert result["summary"]["by_level"]["ERROR"] == 0
    assert result["summary"]["http"] == {
        "requests": 0,
        "by_class": {"4xx": 0, "5xx": 0},
        "by_status": {},
        "endpoints": [],
        "pairs": 0,
    }


def test_read_app_logs_http_summary_by_class_endpoints_and_search(tmp_path):
    log_file = tmp_path / "app.log"
    log_file.write_text(
        '2026-12-21T11:00:00.000Z INFO uvicorn.access: 127.0.0.1:1 - "GET /api/users?x=1 HTTP/1.1" 200\n'
        '2026-12-21T11:01:00.000Z INFO uvicorn.access: 127.0.0.1:2 - "GET /api/admin/users HTTP/1.1" 403\n'
        '2026-12-21T11:02:00.000Z INFO uvicorn.access: 127.0.0.1:3 - "GET /api/admin/users?page=2 HTTP/1.1" 403\n'
        '2026-12-21T11:03:00.000Z INFO uvicorn.access: 127.0.0.1:4 - "POST /api/auth/login HTTP/1.1" 429\n'
        '2026-12-21T11:04:00.000Z INFO uvicorn.access: 127.0.0.1:5 - "POST /api/maia-move HTTP/1.1" 503\n'
        "2026-12-21T10:00:00.000Z INFO app.main: normal message\n",
        encoding="utf-8",
    )
    now = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)

    page = read_app_logs(log_file, days=1, now=now)
    http = page["summary"]["http"]
    assert http["requests"] == 5
    assert http["by_class"] == {"4xx": 3, "5xx": 1}
    assert http["by_status"] == {"200": 1, "403": 2, "429": 1, "503": 1}
    assert http["pairs"] == 3
    assert [
        (item["status"], item["method"], item["path"], item["count"])
        for item in http["endpoints"]
    ] == [
        (403, "GET", "/api/admin/users", 2),
        (503, "POST", "/api/maia-move", 1),
        (429, "POST", "/api/auth/login", 1),
    ]
    assert http["endpoints"][0]["last_at"] == "2026-12-21T11:02:00+00:00"

    # Фильтр уровня сужает список, но HTTP-сводка остаётся по периоду.
    filtered = read_app_logs(log_file, days=1, level="ERROR", now=now)
    assert filtered["items"] == []
    assert filtered["summary"]["http"] == http

    searched = read_app_logs(log_file, days=1, query="admin/users", now=now)
    search_http = searched["summary"]["http"]
    assert search_http["requests"] == 2
    assert search_http["by_class"] == {"4xx": 2, "5xx": 0}
    assert search_http["by_status"] == {"403": 2}
    assert search_http["pairs"] == 1
    assert search_http["endpoints"][0]["path"] == "/api/admin/users"
    assert search_http["endpoints"][0]["count"] == 2


def test_read_app_logs_http_summary_caps_endpoints(tmp_path):
    log_file = tmp_path / "app.log"
    lines = []
    for index in range(12):
        lines.append(
            f"2026-12-21T11:{index:02d}:00.000Z INFO uvicorn.access: 127.0.0.1:{index} - "
            f'"GET /api/endpoint-{index} HTTP/1.1" 500\n'
        )
    log_file.write_text("".join(lines), encoding="utf-8")

    page = read_app_logs(
        log_file,
        days=1,
        now=datetime(2026, 12, 21, 12, 0, tzinfo=UTC),
    )
    http = page["summary"]["http"]
    assert http["requests"] == 12
    assert http["pairs"] == 12
    assert len(http["endpoints"]) == 10
    assert http["endpoints"][0]["path"] == "/api/endpoint-11"


def test_app_logging_writes_redacted_single_entries(tmp_path):
    install_safe_log_redaction()
    log_file = tmp_path / "logs" / "app.log"
    app_logging.close_app_logging()
    try:
        handler = app_logging.configure_app_logging(log_file, max_bytes=1024, backups=2)
        assert handler is not None
        # Повторная настройка идемпотентна.
        assert app_logging.configure_app_logging(log_file) is handler
        app_handlers = [
            item for item in logging.getLogger().handlers
            if getattr(item, "_gigachess_app_handler", False)
        ]
        assert len(app_handlers) == 1

        logger = logging.getLogger("backend.test_app_logging")
        logger.setLevel(logging.INFO)
        logger.info("password=supersecret Bearer abc.def.ghi")
        uvicorn_logger = logging.getLogger("uvicorn.error")
        uvicorn_logger.setLevel(logging.INFO)
        uvicorn_logger.error("uvicorn problem")
        try:
            raise RuntimeError("password=hunter2")
        except RuntimeError:
            logger.exception("failed with api_key=topsecret")
        handler.flush()
    finally:
        app_logging.close_app_logging()
        app_logging.configure_app_logging()

    text = log_file.read_text(encoding="utf-8")
    assert "supersecret" not in text
    assert "abc.def.ghi" not in text
    assert "hunter2" not in text
    assert "topsecret" not in text
    assert "[REDACTED]" in text
    assert text.count("uvicorn problem") == 1
    records = read_app_logs(log_file, days=7)
    assert records["total"] >= 3
    assert any(item["level"] == "ERROR" and item["details"] for item in records["items"])

    install_safe_log_redaction()
    blocked = tmp_path / "blocked"
    blocked.write_text("file", encoding="utf-8")
    assert app_logging.configure_app_logging(blocked / "app.log") is None
    app_logging.close_app_logging()
    app_logging.configure_app_logging()


def test_build_audit_payload_redacts_and_truncates():
    actor = SimpleNamespace(id=7, login="alice")
    payload = audit_log.build_audit_payload(
        event_type="admin.role_changed",
        actor=actor,
        target_user_id=9,
        target_login="bob",
        summary="password=abc " + ("x" * 700),
        meta={
            "password": "hunter2",
            "old_role": "learner",
            "new_role": "admin",
            "nested": None,
        },
    )
    assert payload["category"] == "admin"
    assert payload["actor_user_id"] == 7
    assert payload["actor_login"] == "alice"
    assert payload["target_user_id"] == 9
    assert payload["target_login"] == "bob"
    assert "abc" not in payload["summary"]
    assert len(payload["summary"]) <= audit_log.MAX_SUMMARY_LENGTH
    assert payload["summary"].endswith("…")
    assert payload["meta"]["password"] == "[REDACTED]"
    assert payload["meta"]["new_role"] == "admin"
    assert "nested" not in payload["meta"]

    assert audit_log.event_category("auth.login") == "auth"
    assert audit_log.event_category("unknown.event") == "other"
    assert audit_log.event_label("auth.login") == "Вход в аккаунт"
    assert audit_log.event_label("custom.event") == "custom.event"
    with pytest.raises(ValueError):
        audit_log.build_audit_payload(event_type="  ")


def test_record_audit_event_writes_via_worker_and_never_raises(monkeypatch):
    captured = []

    async def fake_write(rows):
        captured.extend(rows)

    async def fake_purge(*args, **kwargs):
        return 0

    audit_log.shutdown_audit_writer()
    monkeypatch.setattr(audit_log, "_write_batch", fake_write)
    monkeypatch.setattr(audit_log, "purge_expired_audit_events", fake_purge)

    audit_log.record_audit_event(
        "auth.login",
        actor_user_id=1,
        actor_login="alice",
        summary="Выполнен вход: alice",
    )
    audit_log.shutdown_audit_writer(timeout=3.0)

    assert len(captured) == 1
    assert captured[0]["event_type"] == "auth.login"
    assert captured[0]["category"] == "auth"
    assert captured[0]["actor_login"] == "alice"

    def explode(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(audit_log, "build_audit_payload", explode)
    audit_log.record_audit_event("auth.login", summary="x")


def test_purge_expired_audit_events(monkeypatch, tmp_path):
    db_path = (tmp_path / "audit.db").as_posix()
    engine = create_async_engine("sqlite+aiosqlite:///" + db_path, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(
                Base.metadata.create_all,
                tables=[User.__table__, AuditEvent.__table__],
            )
        async with factory() as session:
            session.add_all([
                AuditEvent(
                    created_at=datetime(2026, 1, 1, 12, 0),
                    category="auth",
                    event_type="auth.login",
                    summary="old",
                ),
                AuditEvent(
                    created_at=datetime(2026, 2, 15, 12, 0),
                    category="auth",
                    event_type="auth.login",
                    summary="fresh",
                ),
            ])
            await session.commit()

    asyncio.run(setup())
    monkeypatch.setattr(audit_log, "async_session_factory", factory)
    deleted = asyncio.run(
        audit_log.purge_expired_audit_events(
            days=30, now=datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
        )
    )
    assert deleted == 1
    asyncio.run(engine.dispose())


def _make_audit_db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        engine, tables=[User.__table__, AuditEvent.__table__]
    )
    return engine, Session(engine)


def test_audit_overview_filters_and_paginates():
    engine, session = _make_audit_db()
    try:
        admin = User(login="admin1", password_hash="fake", role="admin")
        learner = User(login="learner1", password_hash="fake", role="learner")
        session.add_all([admin, learner])
        session.flush()
        now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
        session.add_all([
            AuditEvent(
                created_at=datetime(2026, 12, 21, 11, 0),
                category="admin",
                event_type="admin.role_changed",
                actor_user_id=admin.id,
                actor_login="admin1",
                target_user_id=learner.id,
                target_login="learner1",
                summary="Роль пользователя learner1: learner → admin",
                meta={"old_role": "learner", "new_role": "admin"},
            ),
            AuditEvent(
                created_at=datetime(2026, 12, 20, 10, 0),
                category="auth",
                event_type="auth.login_failed",
                actor_login="hacker",
                target_user_id=learner.id,
                target_login="learner1",
                summary="Неудачная попытка входа",
                meta={"throttled": True},
            ),
            AuditEvent(
                created_at=datetime(2026, 12, 1, 10, 0),
                category="admin",
                event_type="admin.document_uploaded",
                actor_user_id=admin.id,
                actor_login="admin1",
                summary="Загружен внутренний документ: plan.pdf",
            ),
            AuditEvent(
                created_at=datetime(2026, 11, 1, 10, 0),
                category="auth",
                event_type="auth.login",
                actor_user_id=admin.id,
                actor_login="admin1",
                summary="Выполнен вход: admin1",
            ),
        ])
        session.commit()

        result = asyncio.run(
            build_admin_audit_overview(AsyncFromSync(session), days=7, now=now)
        )
        assert result["total"] == 2
        assert [item["event_type"] for item in result["items"]] == [
            "admin.role_changed",
            "auth.login_failed",
        ]
        assert result["items"][0]["category_label"]
        assert result["items"][0]["event_label"] == "Смена роли пользователя"
        assert result["items"][0]["meta"] == {"old_role": "learner", "new_role": "admin"}
        assert result["filters"]["categories"]
        assert any(
            item["key"] == "admin.role_changed" and item["category"] == "admin"
            for item in result["filters"]["event_types"]
        )
        assert result["retention_days"] >= 1
        assert result["pagination"]["has_more"] is False

        admin_only = asyncio.run(
            build_admin_audit_overview(
                AsyncFromSync(session), days=7, category=" ADMIN ", now=now
            )
        )
        assert admin_only["total"] == 1
        assert admin_only["items"][0]["event_type"] == "admin.role_changed"

        failed = asyncio.run(
            build_admin_audit_overview(
                AsyncFromSync(session),
                days=7,
                event_type="auth.login_failed",
                now=now,
            )
        )
        assert failed["total"] == 1

        by_actor = asyncio.run(
            build_admin_audit_overview(
                AsyncFromSync(session), days=7, query="HACKER", now=now
            )
        )
        assert by_actor["total"] == 1
        assert by_actor["items"][0]["actor_login"] == "hacker"

        by_summary = asyncio.run(
            build_admin_audit_overview(
                AsyncFromSync(session), days=7, query="пользователя", now=now
            )
        )
        assert by_summary["total"] == 1

        page = asyncio.run(
            build_admin_audit_overview(
                AsyncFromSync(session), days=7, limit=1, offset=0, now=now
            )
        )
        assert len(page["items"]) == 1
        assert page["pagination"]["has_more"] is True
        assert page["pagination"]["total"] == 2

        month = asyncio.run(
            build_admin_audit_overview(AsyncFromSync(session), days=30, now=now)
        )
        assert month["total"] == 3

        with pytest.raises(ValueError):
            asyncio.run(
                build_admin_audit_overview(AsyncFromSync(session), days=0, now=now)
            )
        with pytest.raises(ValueError):
            asyncio.run(
                build_admin_audit_overview(AsyncFromSync(session), limit=1000, now=now)
            )
    finally:
        session.close()
        engine.dispose()


def test_admin_logs_api_requires_admin(monkeypatch, tmp_path):
    log_file = tmp_path / "app.log"
    now_stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    log_file.write_text(
        f"{now_stamp} INFO app.main: Server started\n",
        encoding="utf-8",
    )
    from backend.config.settings import settings

    monkeypatch.setattr(settings, "app_log_file", log_file)
    engine, session = _make_audit_db()
    app = FastAPI()
    app.include_router(router)

    async def fake_db():
        yield AsyncFromSync(session)

    app.dependency_overrides[get_db] = fake_db
    try:
        with TestClient(app) as client:
            assert client.get("/api/admin/logs/app").status_code == 401
            assert client.get("/api/admin/logs/audit").status_code == 401
            app.dependency_overrides[get_current_user] = lambda: User(
                login="learner", password_hash="fake", role="learner",
            )
            assert client.get("/api/admin/logs/app").status_code == 403
            assert client.get("/api/admin/logs/audit").status_code == 403
            app.dependency_overrides[get_current_user] = lambda: User(
                login="admin", password_hash="fake", role="admin",
            )
            response = client.get("/api/admin/logs/app?days=7&limit=50&offset=0")
            assert response.status_code == 200
            body = response.json()
            assert body["available"] is True
            assert body["total"] == 1
            assert body["summary"]["total"] == 1
            assert body["summary"]["by_level"]["INFO"] == 1
            assert client.get("/api/admin/logs/app?days=0").status_code == 422
            assert client.get("/api/admin/logs/app?limit=201").status_code == 422
            assert client.get("/api/admin/logs/app?level=TRACE").status_code == 422

            audit = client.get("/api/admin/logs/audit?days=7&limit=25&offset=0")
            assert audit.status_code == 200
            assert audit.json()["items"] == []
            assert client.get("/api/admin/logs/audit?days=0").status_code == 422
            assert client.get("/api/admin/logs/audit?limit=101").status_code == 422
    finally:
        session.close()
        engine.dispose()


def test_auth_routes_record_audit_events(monkeypatch):
    from backend.api_gateway.routes import auth as auth_routes
    from backend.app import app
    from backend.db.session import async_session_factory

    login = f"audit_{uuid.uuid4().hex[:8]}"
    captured = []

    def fake_record(event_type, **kwargs):
        captured.append((event_type, kwargs))

    monkeypatch.setattr(auth_routes, "record_audit_event", fake_record)
    monkeypatch.setattr(auth_routes.registration, "record_audit_event", fake_record)
    client = TestClient(app)
    try:
        response = activate_adult(client, {"login": login, "password": "Sup3rSecret!"})
        assert response.status_code == 200, response.text
        assert captured[-1][0] == "auth.register"
        assert captured[-1][1]["actor"].login == login

        response = client.post(
            "/api/auth/login", json={"login": login, "password": "wrong-password"}
        )
        assert response.status_code == 401
        assert captured[-1][0] == "auth.login_failed"
        assert captured[-1][1]["actor_login"] == login
        assert captured[-1][1]["target"].login == login

        response = client.post(
            "/api/auth/login", json={"login": login, "password": "Sup3rSecret!"}
        )
        assert response.status_code == 200
        refresh_token = response.json()["refresh_token"]
        assert captured[-1][0] == "auth.login"

        response = client.post(
            "/api/auth/logout", json={"refresh_token": refresh_token}
        )
        assert response.status_code == 200
        assert captured[-1][0] == "auth.logout"
        assert captured[-1][1]["actor_login"] == login
    finally:
        async def cleanup():
            async with async_session_factory() as db:
                await db.execute(User.__table__.delete().where(User.login == login))
                await db.commit()

        asyncio.run(cleanup())


def test_admin_role_change_records_audit_event(monkeypatch):
    from backend.api_gateway.routes import auth as auth_routes
    from backend.app import app
    from backend.db.session import async_session_factory

    suffix = uuid.uuid4().hex[:8]
    admin_login = f"adm_{suffix}"
    target_login = f"usr_{suffix}"
    captured = []

    def fake_record(event_type, **kwargs):
        captured.append((event_type, kwargs))

    async def seed():
        async with async_session_factory() as db:
            admin = User(
                login=admin_login,
                nickname=admin_login,
                password_hash=hash_password("Sup3rSecret!"),
                role="admin",
            )
            target = User(
                login=target_login,
                nickname=target_login,
                password_hash=hash_password("Sup3rSecret!"),
                role="learner",
            )
            db.add_all([admin, target])
            await db.commit()
            await db.refresh(target)
            return target.id

    target_id = asyncio.run(seed())
    monkeypatch.setattr(auth_routes, "record_audit_event", fake_record)
    monkeypatch.setattr(auth_routes.registration, "record_audit_event", fake_record)
    client = TestClient(app)
    try:
        response = client.post(
            "/api/auth/login", json={"login": admin_login, "password": "Sup3rSecret!"}
        )
        assert response.status_code == 200, response.text
        token = response.json()["access_token"]
        response = client.patch(
            f"/api/auth/admin/users/{target_id}/role",
            json={"role": "admin"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, response.text
        event_type, kwargs = captured[-1]
        assert event_type == "admin.role_changed"
        assert kwargs["actor_user_id"] != target_id
        assert kwargs["actor_login"] == admin_login
        assert kwargs["target_user_id"] == target_id
        assert kwargs["target_login"] == target_login
        assert kwargs["meta"] == {"old_role": "learner", "new_role": "admin"}
    finally:
        async def cleanup():
            async with async_session_factory() as db:
                await db.execute(
                    User.__table__.delete().where(
                        User.login.in_([admin_login, target_login])
                    )
                )
                await db.commit()

        asyncio.run(cleanup())


def test_audit_model_imported_in_metadata():
    assert "audit_events" in Base.metadata.tables
    assert select(AuditEvent).column_descriptions
