"""Тесты реальной SQL-агрегации и разграничения ролей API.

SQLite используется только как изолированное тестовое хранилище; PostgreSQL не трогаем.
"""

import asyncio
from datetime import date, datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes.admin_analytics import build_admin_analytics, router
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.user import User
from backend.models.user_activity_day import UserActivityDay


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
    Base.metadata.create_all(
        engine, tables=[User.__table__, UserActivityDay.__table__, Game.__table__]
    )
    return engine, Session(engine)


def test_analytics_grouping_unique_activity_and_zero_months():
    engine, session = make_session()
    try:
        admin = User(login="admin1", password_hash="fake", role="admin", created_at=datetime(2026, 1, 3))
        learner = User(login="learner1", password_hash="fake", role="learner", created_at=datetime(2026, 3, 10))
        learner2 = User(login="learner2", password_hash="fake", role="learner", created_at=datetime(2026, 3, 20))
        session.add_all([admin, learner, learner2])
        session.flush()
        session.add_all([
            UserActivityDay(user_id=admin.id, activity_date=date(2026, 3, 1)),
            UserActivityDay(user_id=admin.id, activity_date=date(2026, 3, 2)),
            UserActivityDay(user_id=learner.id, activity_date=date(2026, 3, 2)),
            UserActivityDay(user_id=learner.id, activity_date=date(2026, 4, 9)),
            Game(user_id=learner.id, engine="maia3", result="1-0", status="checkmate", created_at=datetime(2026, 3, 18)),
            Game(user_id=learner.id, engine="stockfish", result="0-1", status="resigned", created_at=datetime(2026, 3, 20)),
            Game(
                user_id=learner.id, engine="pvp", result="1-0", status="resignation",
                meta={"pvp_game_id": "ABCDE", "white_user_id": learner.id, "black_user_id": learner2.id},
                created_at=datetime(2026, 3, 24),
            ),
            Game(user_id=learner.id, engine="maia3", result="0-1", status="resigned", created_at=datetime(2026, 4, 5)),
        ])
        session.commit()
        result = asyncio.run(build_admin_analytics(
            AsyncFromSync(session), 3, now=datetime(2026, 4, 20, tzinfo=timezone.utc)
        ))
        feb, mar, apr = result["months"]
        assert [r["month"] for r in result["months"]] == ["2026-02", "2026-03", "2026-04"]
        assert [r["active_users"] for r in result["months"]] == [0, 2, 1]
        assert [r["players_with_games"] for r in result["months"]] == [0, 2, 1]
        assert [r["new_users"] for r in result["months"]] == [0, 2, 0]
        assert [r["total_users"] for r in result["months"]] == [1, 3, 3]
        assert [r["saved_games"] for r in result["months"]] == [0, 3, 1]
        assert result["totals"] == {"users": 3, "new_users": 2, "active_users_this_month": 1, "players_this_month": 1, "saved_games": 4}
        assert result["game_modes"] == [
            {"name": "Против Maia3", "count": 2},
            {"name": "PvP — игрок против игрока", "count": 1},
            {"name": "Против Stockfish", "count": 1},
        ]
    finally:
        session.close()
        engine.dispose()


def test_analytics_pvp_block():
    """PvP-блок: помесячная динамика, ничьи, участники и топ игроков."""
    engine, session = make_session()
    try:
        admin = User(login="admin1", password_hash="fake", role="admin", created_at=datetime(2026, 1, 3))
        anna = User(login="anna", password_hash="fake", role="learner", created_at=datetime(2026, 2, 1))
        boris = User(login="boris", password_hash="fake", role="learner", created_at=datetime(2026, 2, 1))
        cedric = User(login="cedric", password_hash="fake", role="learner", created_at=datetime(2026, 2, 1))
        session.add_all([admin, anna, boris, cedric])
        session.flush()

        def pvp(white, black, result, when):
            return Game(
                user_id=white.id,
                engine="pvp",
                result=result,
                status="resignation",
                meta={"white_user_id": white.id, "black_user_id": black.id},
                created_at=when,
            )

        session.add_all([
            pvp(anna, boris, "1-0", datetime(2026, 3, 5)),
            pvp(boris, anna, "1-0", datetime(2026, 3, 6)),
            pvp(anna, cedric, "1/2-1/2", datetime(2026, 4, 7)),
            # Незавершённая партия: считается в общем числе, но не в ничьих.
            pvp(cedric, anna, "*", datetime(2026, 4, 8)),
        ])
        session.commit()
        result = asyncio.run(build_admin_analytics(
            AsyncFromSync(session), 3, now=datetime(2026, 4, 30, tzinfo=timezone.utc)
        ))
        pvp_block = result["pvp"]
        assert pvp_block["games"] == 4
        assert pvp_block["players"] == 3
        assert pvp_block["draws"] == 1
        by_month = {row["month"]: row["pvp_games"] for row in result["months"]}
        assert by_month["2026-02"] == 0
        assert by_month["2026-03"] == 2
        assert by_month["2026-04"] == 2
        top = pvp_block["top_players"]
        assert len(top) == 3
        # Анна участвовала во всех четырёх партиях - уверенное первое место.
        assert top[0] == {"user_id": anna.id, "login": "anna", "games": 4}
        assert {player["login"] for player in top[1:]} == {"boris", "cedric"}
    finally:
        session.close()
        engine.dispose()


def test_analytics_api_requires_admin():
    engine, session = make_session()
    app = FastAPI()
    app.include_router(router)

    async def fake_db():
        yield AsyncFromSync(session)

    app.dependency_overrides[get_db] = fake_db
    try:
        with TestClient(app) as client:
            assert client.get("/api/admin/analytics").status_code == 401
            app.dependency_overrides[get_current_user] = lambda: User(login="learner", password_hash="fake", role="learner")
            assert client.get("/api/admin/analytics").status_code == 403
            app.dependency_overrides[get_current_user] = lambda: User(login="admin", password_hash="fake", role="admin")
            response = client.get("/api/admin/analytics?months=3")
            assert response.status_code == 200
            assert len(response.json()["months"]) == 3
            assert client.get("/api/admin/analytics?months=25").status_code == 422
    finally:
        session.close()
        engine.dispose()
