"""PvP archive integration with the shared game history and review APIs."""

import asyncio

import chess
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import game as game_routes
from backend.models.rating_history import RatingHistory
from backend.models.game_review import GameReview
from backend.services import review_cache
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.game import Game, GameMove
from backend.models.user import User
from backend.services import pvp_history
from backend.services.pvp import PvpPlayer, PvpRoom


@pytest.fixture
def pvp_database(tmp_path, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp_path / "pvp-history.db"), poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def setup():
        async with engine.begin() as connection:
            await connection.run_sync(
                lambda sync: Base.metadata.create_all(
                    sync, tables=[User.__table__, Game.__table__, GameMove.__table__, GameReview.__table__, RatingHistory.__table__]
                )
            )
        async with factory() as db:
            db.add_all([
                User(id=9183, login="pvp-white", password_hash="test"),
                User(id=9184, login="pvp-black", password_hash="test"),
            ])
            await db.commit()

    asyncio.run(setup())
    monkeypatch.setattr(pvp_history, "async_session_factory", factory)
    yield factory
    asyncio.run(engine.dispose())


def finished_scholar_mate() -> PvpRoom:
    room = PvpRoom(
        "H7K2Q", PvpPlayer(9183, "WhitePlayer", 1320), PvpPlayer(9184, "BlackPlayer", None),
        9183, 180, 2,
    )
    for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
        parsed = chess.Move.from_uci(move)
        room.board.push(parsed)
    room.end("0-1", "checkmate")
    return room


def test_pvp_does_not_replace_promotion_tournament(pvp_database):
    async def verify():
        async with pvp_database() as db:
            white, black = (await db.scalars(select(User).order_by(User.id))).all()
            white.elo, white.skill_band = 1000, 2
            black.elo, black.skill_band = 999, 1
            await db.commit()
        assert await pvp_history.record_pvp_game(finished_scholar_mate())
        async with pvp_database() as db:
            users = (await db.scalars(select(User).order_by(User.id))).all()
            assert [(u.elo, u.skill_band) for u in users] == [(1000, 2), (999, 1)]
            history = await db.scalars(select(RatingHistory).order_by(RatingHistory.user_id))
            assert [point.rating for point in history] == [1000, 999]

    asyncio.run(verify())


def test_finished_pvp_is_saved_once_for_both_players_and_reviewable(pvp_database, monkeypatch):
    room = finished_scholar_mate()

    assert asyncio.run(pvp_history.record_pvp_game(room)) is True
    assert asyncio.run(pvp_history.record_pvp_game(room)) is True

    async def verify_archive():
        async with pvp_database() as db:
            game = await db.scalar(select(Game).where(Game.engine == "pvp"))
            points = (await db.scalars(select(RatingHistory).order_by(RatingHistory.user_id))).all()
            assert len(points) == 2 and points[0].rating < points[1].rating
            count = await db.scalar(select(func.count(GameMove.id)).where(GameMove.game_id == game.id))
            return game, count

    game, move_count = asyncio.run(verify_archive())
    assert game.result == "0-1"
    assert game.status == "checkmate"
    assert game.meta["pvp_game_id"] == room.game_id
    assert game.meta["white_elo"] == game.meta["black_elo"] == 500
    assert move_count == 4

    async def override_db():
        async with pvp_database() as db:
            yield db

    current_user = {"value": User(id=9183, login="pvp-white", password_hash="test")}
    app = FastAPI()
    app.include_router(game_routes.router)
    app.dependency_overrides[get_current_user] = lambda: current_user["value"]
    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as client:
        white_history = client.get("/api/game/local-history").json()
        assert len(white_history) == 1
        game_url = f"/api/game/{white_history[0]['id']}"
        assert client.get(game_url).json()["moves"][0]["uci"] == "f2f3"
        assert client.get("/api/game/local-history?limit=20").json()["items"] == white_history
        original = current_user["value"]
        current_user["value"] = User(id=9185)
        assert client.get("/api/game/local-history").json() == []
        assert client.get(game_url).status_code == 404
        current_user["value"] = original
        assert white_history[0]["moves"] == ["f2f3", "e7e5", "g2g4", "d8h4"]
        assert white_history[0]["player_color"] == "w"
        assert white_history[0]["engine"] == "pvp"
        assert white_history[0]["opponent"] == "BlackPlayer"

        current_user["value"] = User(id=9184, login="pvp-black", password_hash="test")
        black_history = client.get("/api/game/local-history").json()
        assert len(black_history) == 1
        assert black_history[0]["player_color"] == "b"
        assert black_history[0]["opponent"] == "WhitePlayer"

        monkeypatch.setattr(review_cache, "review_both_sides", lambda moves, **_kwargs: {
            "moves": moves, "white": {"accuracy": 100}, "black": {"accuracy": 100},
        })
        reviewed = client.post("/api/game/review", json={
            "moves": black_history[0]["moves"], "player_color": "b", "both_sides": True,
        })
        assert reviewed.status_code == 200
        assert reviewed.json()["moves"] == black_history[0]["moves"]
        monkeypatch.setattr(review_cache, "review_both_sides", lambda *a, **k: pytest.fail("cache miss"))
        repeated = client.post("/api/game/review", json={
            "moves": black_history[0]["moves"], "player_color": "b", "both_sides": True,
        })
        assert repeated.json() == reviewed.json()
