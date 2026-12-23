"""Тесты истории общения пользователей с ИИ в админке (/api/admin/chat*)."""

import asyncio
import csv
import io
from datetime import datetime

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes.admin_chat import (
    CSV_BOM,
    _csv_response,
    build_chat_export_rows,
    build_chat_page,
    build_chat_users_overview,
    router,
)
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.chat_message import ChatMessage
from backend.models.user import User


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

    async def get(self, entity, ident):
        return self.session.get(entity, ident)


def _make_db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=[User.__table__, ChatMessage.__table__])
    return engine, Session(engine)


def _seed(session):
    admin = User(login="admin1", password_hash="fake", role="admin")
    alice = User(login="alice", password_hash="fake", role="learner")
    bob = User(login="bob", password_hash="fake", role="learner")
    carol = User(login="carol", password_hash="fake", role="learner")
    session.add_all([admin, alice, bob, carol])
    session.flush()

    session.add_all(
        [
            # alice: 4 сообщения 20 декабря
            ChatMessage(
                role="user",
                text="Привет, как играть в шахматы?",
                user_id=alice.id,
                created_at=datetime(2026, 12, 20, 10, 0),
            ),
            ChatMessage(
                role="assistant",
                text="Начни с контроля центра.",
                user_id=alice.id,
                created_at=datetime(2026, 12, 20, 10, 1),
            ),
            ChatMessage(
                role="user",
                text="У меня 100% точность?",
                user_id=alice.id,
                created_at=datetime(2026, 12, 20, 10, 2),
            ),
            ChatMessage(
                role="assistant",
                text="Попробуй 100x задач.",
                user_id=alice.id,
                created_at=datetime(2026, 12, 20, 10, 3),
            ),
            # bob: 2 сообщения 21 декабря
            ChatMessage(
                role="user",
                text="Hello chess assistant",
                user_id=bob.id,
                created_at=datetime(2026, 12, 21, 9, 0),
            ),
            ChatMessage(
                role="assistant",
                text="Hello! Let's play.",
                user_id=bob.id,
                created_at=datetime(2026, 12, 21, 9, 1),
            ),
            # Анонимные (гости / удалённые аккаунты): 3 сообщения
            ChatMessage(
                role="user",
                text="Guest question about opening",
                user_id=None,
                created_at=datetime(2026, 12, 19, 8, 0),
            ),
            ChatMessage(
                role="assistant",
                text="Guest answer",
                user_id=None,
                created_at=datetime(2026, 12, 19, 8, 1),
            ),
            ChatMessage(
                role="user",
                text="Another guest",
                user_id=None,
                created_at=datetime(2026, 12, 22, 8, 0),
            ),
        ]
    )
    session.commit()
    return {"admin": admin, "alice": alice, "bob": bob, "carol": carol}


def test_chat_users_overview_orders_by_last_message_and_counts_anonymous():
    engine, session = _make_db()
    try:
        users = _seed(session)
        result = asyncio.run(build_chat_users_overview(AsyncFromSync(session)))

        assert [item["login"] for item in result["users"]] == ["bob", "alice"]
        bob_item, alice_item = result["users"]
        assert bob_item == {
            "id": users["bob"].id,
            "login": "bob",
            "nickname": "bob",
            "role": "learner",
            "is_admin": False,
            "messages": 2,
            "last_message_at": "2026-12-21T09:01:00+00:00",
        }
        assert alice_item["messages"] == 4
        assert alice_item["last_message_at"] == "2026-12-20T10:03:00+00:00"
        # Пользователь без сообщений в список не попадает.
        assert "carol" not in {item["login"] for item in result["users"]}
        assert result["anonymous"] == {
            "messages": 3,
            "last_message_at": "2026-12-22T08:00:00+00:00",
        }
    finally:
        session.close()
        engine.dispose()


def test_chat_page_isolates_users_and_returns_latest_page_chronologically():
    engine, session = _make_db()
    try:
        users = _seed(session)
        db = AsyncFromSync(session)

        alice_page = asyncio.run(build_chat_page(db, user_id=users["alice"].id))
        assert [m["text"] for m in alice_page["messages"]] == [
            "Привет, как играть в шахматы?",
            "Начни с контроля центра.",
            "У меня 100% точность?",
            "Попробуй 100x задач.",
        ]
        first = alice_page["messages"][0]
        assert first["role"] == "user"
        assert first["role_label"] == "Пользователь"
        assert first["created_at"] == "2026-12-20T10:00:00+00:00"
        assert alice_page["messages"][1]["role_label"] == "Ассистент"
        assert alice_page["summary"] == {
            "total": 4,
            "first_at": "2026-12-20T10:00:00+00:00",
            "last_at": "2026-12-20T10:03:00+00:00",
        }
        assert alice_page["pagination"] == {
            "limit": 50,
            "offset": 0,
            "total": 4,
            "has_more": False,
        }

        bob_page = asyncio.run(build_chat_page(db, user_id=users["bob"].id))
        assert [m["text"] for m in bob_page["messages"]] == [
            "Hello chess assistant",
            "Hello! Let's play.",
        ]
        assert bob_page["summary"]["total"] == 2

        guest_page = asyncio.run(build_chat_page(db, user_id=None))
        assert [m["text"] for m in guest_page["messages"]] == [
            "Guest question about opening",
            "Guest answer",
            "Another guest",
        ]
        assert guest_page["summary"]["total"] == 3

        # Пользователь без сообщений: пустая страница, нулевая сводка.
        empty_page = asyncio.run(build_chat_page(db, user_id=users["carol"].id))
        assert empty_page["messages"] == []
        assert empty_page["summary"] == {"total": 0, "first_at": None, "last_at": None}
        assert empty_page["pagination"]["has_more"] is False
    finally:
        session.close()
        engine.dispose()


def test_chat_page_pagination_loads_older_messages():
    engine, session = _make_db()
    try:
        users = _seed(session)
        db = AsyncFromSync(session)

        # offset=0 - последние 2 сообщения, внутри страницы хронологически.
        newest = asyncio.run(
            build_chat_page(db, user_id=users["alice"].id, limit=2, offset=0)
        )
        assert [m["text"] for m in newest["messages"]] == [
            "У меня 100% точность?",
            "Попробуй 100x задач.",
        ]
        assert newest["pagination"] == {
            "limit": 2,
            "offset": 0,
            "total": 4,
            "has_more": True,
        }

        older = asyncio.run(
            build_chat_page(db, user_id=users["alice"].id, limit=2, offset=2)
        )
        assert [m["text"] for m in older["messages"]] == [
            "Привет, как играть в шахматы?",
            "Начни с контроля центра.",
        ]
        assert older["pagination"]["has_more"] is False
        # Сводка не зависит от страницы.
        assert older["summary"] == newest["summary"]
    finally:
        session.close()
        engine.dispose()


def test_chat_page_search_filters_and_escapes_wildcards():
    engine, session = _make_db()
    try:
        users = _seed(session)
        db = AsyncFromSync(session)
        alice_id = users["alice"].id

        # Регистронезависимый поиск (латиница) + сводка по всей истории.
        hello = asyncio.run(build_chat_page(db, user_id=users["bob"].id, search="HELLO"))
        assert [m["text"] for m in hello["messages"]] == [
            "Hello chess assistant",
            "Hello! Let's play.",
        ]
        assert hello["pagination"]["total"] == 2
        assert hello["summary"]["total"] == 2

        none_found = asyncio.run(build_chat_page(db, user_id=alice_id, search="hello"))
        assert none_found["messages"] == []
        assert none_found["pagination"] == {
            "limit": 50,
            "offset": 0,
            "total": 0,
            "has_more": False,
        }
        # Сводка остаётся по всей истории пользователя.
        assert none_found["summary"]["total"] == 4

        # «%» и «_» экранируются: ищем буквальный символ, а не шаблон LIKE.
        percent = asyncio.run(build_chat_page(db, user_id=alice_id, search="100%"))
        assert [m["text"] for m in percent["messages"]] == ["У меня 100% точность?"]
        underscore = asyncio.run(build_chat_page(db, user_id=alice_id, search="_"))
        assert underscore["messages"] == []
        assert underscore["pagination"]["total"] == 0

        # Поиск по кириллице (точное совпадение регистра в SQLite).
        cyrillic = asyncio.run(build_chat_page(db, user_id=alice_id, search="Привет"))
        assert [m["text"] for m in cyrillic["messages"]] == [
            "Привет, как играть в шахматы?"
        ]

        guest = asyncio.run(build_chat_page(db, user_id=None, search="ANOTHER"))
        assert [m["text"] for m in guest["messages"]] == ["Another guest"]
        assert guest["summary"]["total"] == 3
    finally:
        session.close()
        engine.dispose()


def test_chat_page_validates_pagination():
    engine, session = _make_db()
    try:
        _seed(session)
        db = AsyncFromSync(session)
        for kwargs in (
            {"limit": 0},
            {"limit": 201},
            {"offset": -1},
        ):
            try:
                asyncio.run(build_chat_page(db, user_id=1, **kwargs))
            except ValueError:
                pass
            else:
                raise AssertionError(f"Ожидался ValueError для {kwargs}")
    finally:
        session.close()
        engine.dispose()


def test_chat_export_rows_and_csv_response():
    engine, session = _make_db()
    try:
        users = _seed(session)
        db = AsyncFromSync(session)

        rows = asyncio.run(build_chat_export_rows(db, user_id=users["alice"].id))
        assert rows[0] == ["ID", "Время (UTC)", "Роль", "Сообщение"]
        assert len(rows) == 5
        assert [row[3] for row in rows[1:]] == [
            "Привет, как играть в шахматы?",
            "Начни с контроля центра.",
            "У меня 100% точность?",
            "Попробуй 100x задач.",
        ]
        assert rows[1][1] == "2026-12-20T10:00:00+00:00"
        assert rows[1][2] == "Пользователь"
        assert rows[2][2] == "Ассистент"
        assert int(rows[1][0]) < int(rows[2][0])

        filtered = asyncio.run(
            build_chat_export_rows(db, user_id=users["alice"].id, search="100%")
        )
        assert [row[3] for row in filtered[1:]] == ["У меня 100% точность?"]
        assert len(filtered) == 2

        guest_rows = asyncio.run(build_chat_export_rows(db, user_id=None))
        assert [row[3] for row in guest_rows[1:]] == [
            "Guest question about opening",
            "Guest answer",
            "Another guest",
        ]
    finally:
        session.close()
        engine.dispose()


def test_csv_response_bom_delimiter_and_quoting_roundtrip():
    tricky = 'Привет; "мир"\nновая строка'
    response = _csv_response(
        [["ID", "Текст"], ["1", tricky]],
        "chat-user-2026-12-22.csv",
    )
    assert response.media_type == "text/csv; charset=utf-8"
    disposition = response.headers["content-disposition"]
    assert disposition.startswith('attachment; filename="chat-user-2026-12-22.csv"')
    assert "filename*=UTF-8''chat-user-2026-12-22.csv" in disposition
    body = response.body.decode("utf-8")
    assert body.startswith(CSV_BOM)
    parsed = list(csv.reader(io.StringIO(body[len(CSV_BOM):]), delimiter=";"))
    assert parsed == [["ID", "Текст"], ["1", tricky]]
    assert "\r\n" in body


def test_admin_chat_api_access_and_endpoints():
    engine, session = _make_db()
    try:
        users = _seed(session)
        app = FastAPI()
        app.include_router(router)

        async def fake_db():
            yield AsyncFromSync(session)

        app.dependency_overrides[get_db] = fake_db
        with TestClient(app) as client:
            # Гость: 401 на все эндпоинты истории чатов.
            for path in (
                "/api/admin/chat/users",
                f"/api/admin/users/{users['alice'].id}/chat",
                "/api/admin/chat/anonymous",
                f"/api/admin/users/{users['alice'].id}/chat/export",
                "/api/admin/chat/anonymous/export",
            ):
                assert client.get(path).status_code == 401, path

            # Ученик: 403.
            app.dependency_overrides[get_current_user] = lambda: User(
                login="learner", password_hash="fake", role="learner"
            )
            for path in (
                "/api/admin/chat/users",
                f"/api/admin/users/{users['alice'].id}/chat",
                "/api/admin/chat/anonymous",
                f"/api/admin/users/{users['alice'].id}/chat/export",
                "/api/admin/chat/anonymous/export",
            ):
                assert client.get(path).status_code == 403, path

            # Администратор.
            app.dependency_overrides[get_current_user] = lambda: User(
                login="admin", password_hash="fake", role="admin"
            )

            overview = client.get("/api/admin/chat/users")
            assert overview.status_code == 200
            body = overview.json()
            assert [item["login"] for item in body["users"]] == ["bob", "alice"]
            assert body["anonymous"]["messages"] == 3

            chat = client.get(
                f"/api/admin/users/{users['alice'].id}/chat?limit=2&offset=0"
            )
            assert chat.status_code == 200, chat.text
            chat_body = chat.json()
            assert chat_body["user"]["login"] == "alice"
            assert chat_body["user"]["is_admin"] is False
            assert len(chat_body["messages"]) == 2
            assert chat_body["pagination"]["has_more"] is True
            assert chat_body["summary"]["total"] == 4

            search = client.get(
                f"/api/admin/users/{users['alice'].id}/chat?search=100%25"
            )
            assert search.status_code == 200
            assert [m["text"] for m in search.json()["messages"]] == [
                "У меня 100% точность?"
            ]

            guest = client.get("/api/admin/chat/anonymous?search=another")
            assert guest.status_code == 200
            guest_body = guest.json()
            assert guest_body["user"] is None
            assert [m["text"] for m in guest_body["messages"]] == ["Another guest"]

            # Ошибки и валидация.
            missing = client.get("/api/admin/users/999999/chat")
            assert missing.status_code == 404
            assert missing.json()["detail"] == "Пользователь не найден"
            assert client.get("/api/admin/users/999999/chat/export").status_code == 404
            assert (
                client.get(
                    f"/api/admin/users/{users['alice'].id}/chat?limit=0"
                ).status_code
                == 422
            )
            assert (
                client.get(
                    f"/api/admin/users/{users['alice'].id}/chat?limit=201"
                ).status_code
                == 422
            )
            assert (
                client.get(
                    f"/api/admin/users/{users['alice'].id}/chat?offset=-1"
                ).status_code
                == 422
            )
            assert (
                client.get(
                    f"/api/admin/users/{users['alice'].id}/chat?search={'x' * 201}"
                ).status_code
                == 422
            )

            # Экспорт пользователя (с поиском).
            export = client.get(
                f"/api/admin/users/{users['alice'].id}/chat/export?search=100%25"
            )
            assert export.status_code == 200
            assert export.headers["content-type"].startswith("text/csv")
            assert "attachment" in export.headers["content-disposition"]
            assert f"chat-alice-" in export.headers["content-disposition"]
            csv_text = export.content.decode("utf-8")
            assert csv_text.startswith(CSV_BOM)
            csv_rows = list(
                csv.reader(io.StringIO(csv_text[len(CSV_BOM):]), delimiter=";")
            )
            assert csv_rows[0] == ["ID", "Время (UTC)", "Роль", "Сообщение"]
            assert [row[3] for row in csv_rows[1:]] == ["У меня 100% точность?"]

            # Экспорт анонимных.
            guest_export = client.get("/api/admin/chat/anonymous/export")
            assert guest_export.status_code == 200
            assert "chat-anonymous-" in guest_export.headers["content-disposition"]
            guest_csv = guest_export.content.decode("utf-8")
            guest_rows = list(
                csv.reader(io.StringIO(guest_csv[len(CSV_BOM):]), delimiter=";")
            )
            assert len(guest_rows) == 4  # шапка + 3 сообщения
    finally:
        session.close()
        engine.dispose()


def test_admin_chat_router_mounted_in_app():
    from backend.app import app as real_app

    client = TestClient(real_app)
    for path in (
        "/api/admin/chat/users",
        "/api/admin/users/1/chat",
        "/api/admin/chat/anonymous",
        "/api/admin/users/1/chat/export",
        "/api/admin/chat/anonymous/export",
    ):
        assert client.get(path).status_code == 401, path
