"""Тесты журнала ошибок ИИ: нормализация, запись, агрегация и доступ."""

import asyncio
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool, StaticPool

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes.admin_ai import build_admin_ai_overview, router
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.ai_error import AiErrorEvent
from backend.models.user import User
from backend.services import ai_error_log


class AsyncFromSync:
    """Тонкий адаптер синхронной сессии SQLAlchemy под async-интерфейс."""

    def __init__(self, session):
        self.session = session

    async def scalar(self, stmt):
        return self.session.scalar(stmt)

    async def execute(self, stmt):
        return self.session.execute(stmt)


def make_session():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=[User.__table__, AiErrorEvent.__table__])
    return engine, Session(engine)


def test_ai_overview_counts_and_filters():
    engine, session = make_session()
    try:
        admin = User(login="admin1", password_hash="fake", role="admin")
        learner = User(login="learner1", password_hash="fake", role="learner")
        session.add_all([admin, learner])
        session.flush()
        now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
        session.add_all([
            AiErrorEvent(
                created_at=datetime(2026, 12, 21, 11, 0),
                component="chat", provider="gigachess", category="timeout",
                error_type="GigachessError", message="Read timed out",
                endpoint="/api/chat/ask", user_id=learner.id, request_id="req-1",
            ),
            AiErrorEvent(
                created_at=datetime(2026, 12, 21, 10, 0),
                component="chat", provider="chat_fallback", category="connection",
                error_type="OpenAICompatError", message="Connection refused",
                endpoint="/api/chat/ask", user_id=learner.id, request_id="req-1",
            ),
            AiErrorEvent(
                created_at=datetime(2026, 12, 18, 9, 0),
                component="explain", provider="gigachess", category="http_error",
                error_type="GigachessError", message="HTTP 502 Bad Gateway",
                endpoint="/api/explain-move", user_id=None, http_status=502,
            ),
            AiErrorEvent(
                created_at=datetime(2026, 11, 1, 9, 0),
                component="maia3", provider="maia3", category="model_unavailable",
                error_type=None, message="Maia3 недоступна",
                endpoint="/api/maia-move", user_id=admin.id,
            ),
        ])
        session.commit()

        result = asyncio.run(build_admin_ai_overview(
            AsyncFromSync(session), days=7, now=now,
        ))
        summary = result["summary"]
        assert result["period"]["days"] == 7
        assert summary["total"] == 3
        assert summary["last_24h"] == 2
        assert summary["components_with_errors"] == 2
        assert summary["last_error_at"].startswith("2026-12-21T11:00:00")
        assert summary["by_component"][0] == {
            "component": "chat", "label": "Чат-ассистент", "count": 2,
            "last_error_at": "2026-12-21T11:00:00+00:00",
        }
        assert {item["component"]: item["count"] for item in summary["by_component"]} == {
            "chat": 2, "explain": 1,
        }
        assert {item["category"]: item["count"] for item in summary["by_category"]} == {
            "timeout": 1, "connection": 1, "http_error": 1,
        }
        assert {item["provider"]: item["count"] for item in summary["by_provider"]} == {
            "gigachess": 2, "chat_fallback": 1,
        }
        assert {item["http_status"]: item["count"] for item in summary["by_http_status"]} == {
            502: 1, None: 2,
        }
        assert summary["by_http_status"][0] == {
            "http_status": 502, "label": "HTTP 502 · Ошибка сервера",
            "count": 1, "last_error_at": "2026-12-18T09:00:00+00:00",
        }
        assert [e["provider"] for e in result["errors"]] == [
            "gigachess", "chat_fallback", "gigachess",
        ]
        first = result["errors"][0]
        assert first["user_login"] == "learner1"
        assert first["component_label"] == "Чат-ассистент"
        assert first["category_label"] == "Таймаут"
        assert first["http_status"] is None
        assert first["http_status_label"] == "Без HTTP-статуса"
        assert result["errors"][2]["http_status"] == 502
        assert result["errors"][2]["http_status_label"] == "HTTP 502 · Ошибка сервера"
        assert result["pagination"] == {
            "limit": 25, "offset": 0, "total": 3, "has_more": False,
        }
        assert any(module["key"] == "gigachess" for module in result["modules"])

        filtered = asyncio.run(build_admin_ai_overview(
            AsyncFromSync(session), days=7, component="chat", provider="gigachess",
            now=now,
        ))
        assert filtered["pagination"]["total"] == 1
        assert [e["request_id"] for e in filtered["errors"]] == ["req-1"]

        page = asyncio.run(build_admin_ai_overview(
            AsyncFromSync(session), days=7, limit=1, offset=1, now=now,
        ))
        assert page["pagination"] == {
            "limit": 1, "offset": 1, "total": 3, "has_more": True,
        }
        assert [e["provider"] for e in page["errors"]] == ["chat_fallback"]

        by_status = asyncio.run(build_admin_ai_overview(
            AsyncFromSync(session), days=7, http_status=502, now=now,
        ))
        assert by_status["pagination"]["total"] == 1
        assert [e["http_status"] for e in by_status["errors"]] == [502]
    finally:
        session.close()
        engine.dispose()


def test_http_status_extraction_and_payload():
    class StatusError(RuntimeError):
        status_code = 429

    assert ai_error_log.extract_http_status(StatusError("limit")) == 429

    inner = RuntimeError("upstream failed")
    inner.response = type("Response", (), {"status_code": 503})()
    outer = RuntimeError("wrapped")
    outer.__cause__ = inner
    assert ai_error_log.extract_http_status(outer) == 503

    assert ai_error_log.extract_http_status(message="HTTP 400 Bad Request") == 400
    assert ai_error_log.extract_http_status(message="400 Client Error: Bad Request") == 400
    assert ai_error_log.extract_http_status(
        message="Резервная LLM вернула ошибку 401: unauthorized"
    ) == 401
    assert ai_error_log.extract_http_status(
        message="Gigachess вернул HTTP 200 с ошибкой"
    ) == 200
    assert ai_error_log.extract_http_status(message="На сервере 500 игроков") is None
    assert ai_error_log.extract_http_status(message="HTTP 999 weird") is None
    assert ai_error_log.extract_http_status(http_status=999, message="HTTP 400") == 400

    invalid_200 = ai_error_log.build_ai_error_payload(
        component="chat",
        provider="gigachess",
        message="Некорректный ответ Gigachess: не JSON",
        http_status=200,
    )
    assert invalid_200["http_status"] == 200
    assert invalid_200["category"] == "invalid_response"

    meta_status = ai_error_log.build_ai_error_payload(
        component="chat", provider="chat_fallback", message="сбой",
        meta={"http_status": 418},
    )
    assert meta_status["http_status"] == 418

    explicit = ai_error_log.build_ai_error_payload(
        component="chat", provider="gigachess", message="HTTP 500",
        http_status=400,
    )
    assert explicit["http_status"] == 400


def test_http_clients_attach_status_code(monkeypatch):
    from backend.llm.gigachess import GigachessClient, GigachessError
    from backend.llm.openai_compat import OpenAICompatClient, OpenAICompatError

    class FakeResponse:
        def __init__(self, status_code, text="bad json"):
            self.status_code = status_code
            self.text = text

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("http fail")

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(
        "backend.llm.gigachess.requests.post",
        lambda *args, **kwargs: FakeResponse(200),
    )
    try:
        GigachessClient("http://gigachess.test").chat(
            [{"role": "user", "content": "hi"}]
        )
    except GigachessError as exc:
        assert exc.status_code == 200
        payload = ai_error_log.build_ai_error_payload(
            component="chat", provider="gigachess", exc=exc,
        )
        assert payload["http_status"] == 200
        assert payload["category"] == "invalid_response"
    else:
        raise AssertionError("GigachessError expected")

    monkeypatch.setattr(
        "backend.llm.openai_compat.requests.post",
        lambda *args, **kwargs: FakeResponse(429, "rate limited"),
    )
    try:
        OpenAICompatClient("http://fallback.test", "key", "model").chat(
            [{"role": "user", "content": "hi"}]
        )
    except OpenAICompatError as exc:
        assert exc.status_code == 429
        payload = ai_error_log.build_ai_error_payload(
            component="chat", provider="chat_fallback", exc=exc,
        )
        assert payload["http_status"] == 429
        assert payload["category"] == "http_error"
    else:
        raise AssertionError("OpenAICompatError expected")


def test_payload_normalizes_redacts_and_classifies():
    exc = RuntimeError("Authorization: Bearer super-secret-token failed")
    payload = ai_error_log.build_ai_error_payload(
        component=" CHAT ",
        provider="Gigachess",
        exc=exc,
        user_id=7,
        endpoint="/api/chat/ask",
        request_id="r1",
        meta={
            "attempt": 2,
            "model": "Bearer abc123",
            "secret": "must-not-be-stored",
            "duration_ms": 150,
        },
    )
    assert payload["component"] == "chat"
    assert payload["provider"] == "gigachess"
    assert payload["user_id"] == 7
    assert "super-secret-token" not in payload["message"]
    assert "[REDACTED]" in payload["message"]
    assert payload["error_type"] == "RuntimeError"
    assert payload["meta"] == {"attempt": 2, "model": "Bearer [REDACTED]", "duration_ms": 150}

    long_message = "x" * 2000
    long_payload = ai_error_log.build_ai_error_payload(
        component="chat", provider="gigachess", message=long_message,
    )
    assert len(long_payload["message"]) == ai_error_log.MAX_MESSAGE_LENGTH
    assert long_payload["message"].endswith("…")

    cases = [
        ("Read timed out", "timeout"),
        ("Connection refused by peer", "connection"),
        ("HTTP 502 Bad Gateway", "http_error"),
        ("Gigachess вернул пустой ответ", "empty_response"),
        ("Некорректный ответ резервной LLM", "invalid_response"),
        ("AI не подключён: не задан ключ", "not_configured"),
        ("Ошибка загрузки Maia3: CUDA out of memory", "model_load"),
        ("Maia3 недоступна; ход не выполнен", "model_unavailable"),
        ("Maia3 вернула нелегальный ход: e2e5", "illegal_move"),
        ("Странная ошибка без категории", "unknown"),
    ]
    for message, expected in cases:
        assert ai_error_log.classify_ai_error(message=message) == expected, message


def test_record_ai_error_writes_via_worker_and_never_raises(monkeypatch):
    captured = []

    async def fake_write(rows):
        captured.extend(rows)

    async def fake_purge(*args, **kwargs):
        return 0

    ai_error_log.shutdown_ai_error_writer()
    monkeypatch.setattr(ai_error_log, "_write_batch", fake_write)
    monkeypatch.setattr(ai_error_log, "purge_expired_ai_errors", fake_purge)

    ai_error_log.record_ai_error(
        component="chat",
        provider="chat_fallback",
        exc=TimeoutError("timed out"),
        endpoint="/api/chat/ask",
    )
    ai_error_log.shutdown_ai_error_writer(timeout=3.0)

    assert len(captured) == 1
    assert captured[0]["component"] == "chat"
    assert captured[0]["category"] == "timeout"

    def explode(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ai_error_log, "build_ai_error_payload", explode)
    ai_error_log.record_ai_error(component="chat", provider="gigachess", message="x")


def test_purge_expired_ai_errors(monkeypatch, tmp_path):
    db_path = (tmp_path / "ai-errors.db").as_posix()
    engine = create_async_engine("sqlite+aiosqlite:///" + db_path, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=[AiErrorEvent.__table__])
        async with factory() as session:
            session.add_all([
                AiErrorEvent(
                    created_at=datetime(2026, 1, 1, 12, 0),
                    component="chat", provider="gigachess", category="timeout",
                    message="old",
                ),
                AiErrorEvent(
                    created_at=datetime(2026, 2, 15, 12, 0),
                    component="chat", provider="gigachess", category="timeout",
                    message="fresh",
                ),
            ])
            await session.commit()

    asyncio.run(setup())
    monkeypatch.setattr(ai_error_log, "async_session_factory", factory)
    deleted = asyncio.run(ai_error_log.purge_expired_ai_errors(
        days=30, now=datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc),
    ))
    assert deleted == 1
    asyncio.run(engine.dispose())


def test_ai_api_requires_admin():
    engine, session = make_session()
    app = FastAPI()
    app.include_router(router)

    async def fake_db():
        yield AsyncFromSync(session)

    app.dependency_overrides[get_db] = fake_db
    try:
        with TestClient(app) as client:
            assert client.get("/api/admin/ai").status_code == 401
            app.dependency_overrides[get_current_user] = lambda: User(
                login="learner", password_hash="fake", role="learner",
            )
            assert client.get("/api/admin/ai").status_code == 403
            app.dependency_overrides[get_current_user] = lambda: User(
                login="admin", password_hash="fake", role="admin",
            )
            response = client.get("/api/admin/ai?days=7&limit=25&offset=0")
            assert response.status_code == 200
            body = response.json()
            assert body["summary"]["total"] == 0
            assert body["errors"] == []
            assert client.get("/api/admin/ai?days=0").status_code == 422
            assert client.get("/api/admin/ai?limit=101").status_code == 422
            assert client.get("/api/admin/ai?http_status=99").status_code == 422
            assert client.get("/api/admin/ai?http_status=400").status_code == 200
    finally:
        session.close()
        engine.dispose()


def test_model_imported_in_metadata():
    # Модель должна быть зарегистрирована в общем Base для Alembic/тестов.
    assert "ai_error_events" in Base.metadata.tables
    assert select(AiErrorEvent).column_descriptions
