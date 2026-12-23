"""Тесты обзора базы данных для администратора.

SQLite в памяти используется как изолированное хранилище; PostgreSQL не трогаем.
"""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import admin_database
from backend.api_gateway.routes.admin_database import (
    build_admin_database_overview,
    router,
)
from backend.db.base import Base
from backend.db.session import get_db
from backend.models import (
    DatasetMove,
    Game,
    GameMove,
    PuzzleAttempt,
    TrainingAttempt,
    TrainingLesson,
    TrainingModule,
    TrainingTask,
    User,
)


class AsyncFromSync:
    """Тонкий тестовый адаптер SQLAlchemy Session без внешней БД/aiosqlite."""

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
    Base.metadata.create_all(engine)
    return engine, Session(engine)


def test_database_overview_counts_groups_and_dynamics(monkeypatch):
    engine, session = make_session()
    try:
        monkeypatch.setattr(state, "puzzle_base", {"puzzles": [{"id": "p1"}, {"id": "p2"}]})
        monkeypatch.setattr(state, "knowledge_base", {"openings": [{"eco": "C20"}]})

        admin = User(
            login="admin1", password_hash="fake", role="admin",
            created_at=datetime(2026, 4, 18, 10, 0),
        )
        learner = User(
            login="learner1", password_hash="fake", role="learner",
            created_at=datetime(2026, 4, 19, 11, 0),
        )
        session.add_all([admin, learner])
        session.flush()

        game = Game(
            user_id=learner.id, engine="maia3", result="1-0", status="checkmate",
            created_at=datetime(2026, 4, 19, 12, 0),
        )
        pvp_game = Game(
            user_id=learner.id, engine="pvp", result="*", status="playing",
            meta={"white_user_id": learner.id, "black_user_id": admin.id},
            created_at=datetime(2026, 4, 20, 9, 0),
        )
        module = TrainingModule(slug="pieces", title="Фигуры")
        session.add_all([game, pvp_game, module])
        session.flush()

        lesson = TrainingLesson(module_id=module.id, slug="knight", title="Конь")
        session.add(lesson)
        session.flush()

        enabled_task = TrainingTask(
            lesson_id=lesson.id, task_type="select_squares", title="Ходы коня",
            instruction="Отметьте клетки", fen="8/8/8/8/8/8/8/8 w - - 0 1",
            enabled=True,
        )
        disabled_task = TrainingTask(
            lesson_id=lesson.id, task_type="make_move", title="Ход конём",
            instruction="Сделайте ход", fen="8/8/8/8/8/8/8/8 w - - 0 1",
            enabled=False,
        )
        session.add_all([enabled_task, disabled_task])
        session.flush()

        session.add_all([
            GameMove(game_id=game.id, move_no=1, fen="start", uci="e2e4", san="e4", turn="w",
                     created_at=datetime(2026, 4, 19, 12, 1)),
            PuzzleAttempt(user_id=learner.id, puzzle_id="p1", correct=True,
                          created_at=datetime(2026, 4, 20, 10, 0)),
            TrainingAttempt(user_id=learner.id, task_id=enabled_task.id, answer={}, correct=True,
                            created_at=datetime(2026, 4, 20, 10, 5)),
            DatasetMove(fen="start", user_move="e2e4", user_id=learner.id, game_id="g1",
                        timestamp=datetime(2026, 4, 20, 10, 10)),
        ])
        session.commit()

        result = asyncio.run(build_admin_database_overview(
            AsyncFromSync(session), now=datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc),
        ))

        assert result["storage"]["engine"] == "sqlite"
        assert result["postgres"] is None
        assert result["totals"]["users"] == 2
        assert result["totals"]["games"] == 2
        assert result["totals"]["puzzles"] == 2
        assert result["totals"]["openings"] == 1
        assert result["totals"]["training_tasks"] == 2
        assert result["totals"]["tables"] == 23

        catalog = {item["key"]: item for item in result["catalog"]}
        assert catalog["puzzles"]["count"] == 2
        assert catalog["puzzles"]["loaded"] is True
        assert catalog["openings"]["count"] == 1

        groups = {group["key"]: group for group in result["groups"]}
        assert [group["key"] for group in result["groups"]] == ["content", "activity", "service"]
        content_tables = {item["key"]: item for item in groups["content"]["tables"]}
        assert content_tables["training_tasks"]["count"] == 2
        activity_tables = {item["key"]: item for item in groups["activity"]["tables"]}
        assert activity_tables["games"]["count"] == 2
        assert activity_tables["games"]["last_record_at"].startswith("2026-04-20")
        assert activity_tables["games"]["size_bytes"] is None
        assert activity_tables["games"]["index_size_bytes"] is None
        assert activity_tables["game_moves"]["count"] == 1
        assert activity_tables["puzzle_attempts"]["count"] == 1
        assert activity_tables["training_attempts"]["count"] == 1
        assert activity_tables["dataset_moves"]["count"] == 1

        breakdowns = result["breakdowns"]
        roles = {item["key"]: item for item in breakdowns["users_by_role"]}
        assert roles["admin"]["count"] == 1
        assert roles["learner"]["count"] == 1
        engines = {item["key"]: item for item in breakdowns["games_by_engine"]}
        assert engines["maia3"]["label"] == "Против Maia3"
        assert engines["maia3"]["count"] == 1
        tasks_by_type = {item["key"]: item for item in breakdowns["tasks_by_type"]}
        assert tasks_by_type["select_squares"]["count"] == 1

        dynamics = result["dynamics"]
        assert dynamics["days"] == 30
        assert len(dates := dynamics["dates"]) == 30
        assert dates[-1] == "2026-04-20"
        assert dates[-3] == "2026-04-18"
        metrics = {item["key"]: item for item in dynamics["metrics"]}
        assert metrics["new_users"]["values"][-3:] == [1, 1, 0]
        assert metrics["new_users"]["total"] == 2
        assert metrics["games"]["values"][-2:] == [1, 1]
        assert metrics["puzzle_attempts"]["total"] == 1
        assert metrics["dataset_moves"]["total"] == 1

        checks = {item["key"]: item for item in result["checks"]}
        assert checks["dataset_moves"]["severity"] == "ok"
        assert checks["tasks_without_attempts"]["value"] == 1
        assert checks["games_without_moves"]["value"] == 1
        assert checks["disabled_tasks"]["value"] == 1
    finally:
        session.close()
        engine.dispose()


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class _FakePgSession:
    def get_bind(self):
        return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    async def scalar(self, stmt):
        sql = str(stmt)
        if "server_version" in sql:
            return "16.4"
        if "pg_postmaster_start_time" in sql:
            return datetime(2026, 4, 1, 9, 0, tzinfo=timezone.utc)
        if "max_connections" in sql:
            return "100"
        if "pg_stat_activity" in sql:
            return 3
        if "n_dead_tup" in sql:
            return 42
        if "current_database" in sql:
            return "gigachess"
        raise AssertionError(sql)

    async def execute(self, stmt):
        sql = str(stmt)
        if "pg_relation_size" in sql:
            return _Rows([
                ("users", 8192, 16384, 24576),
                ("games", 65536, 32768, 98304),
            ])
        raise AssertionError(sql)


def test_postgres_overview_reads_version_connections_and_sizes():
    overview = asyncio.run(admin_database._postgres_overview(_FakePgSession()))
    assert overview["version"] == "16.4"
    assert overview["database"] == "gigachess"
    assert overview["started_at"] == "2026-04-01T09:00:00+00:00"
    assert overview["connections"] == 3
    assert overview["max_connections"] == 100
    assert overview["table_bytes"] == 8192 + 65536
    assert overview["index_bytes"] == 16384 + 32768
    assert overview["dead_tuples"] == 42
    assert overview["tables"]["users"] == {
        "size_bytes": 8192,
        "index_bytes": 16384,
        "total_bytes": 24576,
    }

    sqlite_db = SimpleNamespace(
        get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))
    )
    assert asyncio.run(admin_database._postgres_overview(sqlite_db)) is None

    class _BrokenPgSession:
        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        async def scalar(self, stmt):
            raise RuntimeError("permission denied")

    assert asyncio.run(admin_database._postgres_overview(_BrokenPgSession())) is None


def test_database_overview_includes_postgres_block_sizes_and_vacuum_check(monkeypatch):
    engine, session = make_session()
    try:
        async def fake_storage(db):
            return {"engine": "postgresql", "size_bytes": 524288, "note": ""}

        async def fake_overview(db):
            return {
                "version": "16.4",
                "database": "gigachess",
                "started_at": "2026-04-01T09:00:00+00:00",
                "connections": 3,
                "max_connections": 100,
                "table_bytes": 73728,
                "index_bytes": 49152,
                "dead_tuples": 5,
                "tables": {
                    "games": {
                        "size_bytes": 65536,
                        "index_bytes": 32768,
                        "total_bytes": 98304,
                    },
                },
            }

        monkeypatch.setattr(admin_database, "_storage_info", fake_storage)
        monkeypatch.setattr(admin_database, "_postgres_overview", fake_overview)
        monkeypatch.setattr(state, "puzzle_base", {"puzzles": []})
        monkeypatch.setattr(state, "knowledge_base", {"openings": []})

        result = asyncio.run(build_admin_database_overview(AsyncFromSync(session)))
        postgres = result["postgres"]
        assert postgres["version"] == "16.4"
        assert postgres["connections"] == 3
        assert postgres["max_connections"] == 100
        assert "tables" not in postgres

        tables = {
            item["key"]: item
            for group in result["groups"]
            for item in group["tables"]
        }
        assert tables["games"]["size_bytes"] == 65536
        assert tables["games"]["index_size_bytes"] == 32768
        assert tables["users"]["size_bytes"] is None

        checks = {item["key"]: item for item in result["checks"]}
        assert checks["dead_tuples"]["value"] == 5
        assert checks["dead_tuples"]["severity"] == "info"
    finally:
        session.close()
        engine.dispose()


def test_database_api_requires_admin():
    engine, session = make_session()
    app = FastAPI()
    app.include_router(router)

    async def fake_db():
        yield AsyncFromSync(session)

    app.dependency_overrides[get_db] = fake_db
    try:
        with TestClient(app) as client:
            assert client.get("/api/admin/database").status_code == 401
            app.dependency_overrides[get_current_user] = lambda: User(
                login="learner", password_hash="fake", role="learner"
            )
            assert client.get("/api/admin/database").status_code == 403
            app.dependency_overrides[get_current_user] = lambda: User(
                login="admin", password_hash="fake", role="admin"
            )
            response = client.get("/api/admin/database")
            assert response.status_code == 200
            body = response.json()
            assert "totals" in body and "groups" in body
            assert client.get("/api/admin/database?days=3").status_code == 422
            assert client.get("/api/admin/database?days=91").status_code == 422
    finally:
        session.close()
        engine.dispose()
