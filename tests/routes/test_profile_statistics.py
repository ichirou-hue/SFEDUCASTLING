"""Проверки статистики на отдельной базе с настоящими партиями."""
import asyncio
from datetime import UTC, datetime, timedelta

import chess
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import profile_statistics as routes
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.game import Game, GameMove
from backend.models.rating_history import RatingHistory
from backend.models.tournament_match import TournamentMatch
from backend.models.user import User
from backend.services import game_review
from backend.services.profile_statistics import Match, Statistics

URL = "/api/profile/statistics"
MATE = "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7".split()
LEGAL = "e2e4 e7e5 g1f3 b8c6 f1c4 d7d6 b1c3 c8g4 f3e5 g4d1 c4f7 e8e7 c3d5".split()


def make_game(moves, scored=True, **kwargs):
    game = Game(**kwargs)
    board = chess.Board()
    for i, uci in enumerate(moves, 1):
        cp = 0 if scored else None
        game.moves.append(GameMove(move_no=i, fen=board.fen(), uci=uci,
                                   turn="w" if board.turn else "b", ev_before=cp, ev_after=cp,
                                   eval_raw={"model": "win_probability"}))
        board.push_uci(uci)
    return game


@pytest.fixture
def profile(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'statistics.db'}", poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    users = [User(id=n, login=f"player{n}", password_hash="x", elo=720) for n in (1, 2, 3)]
    now = datetime.now(UTC).replace(tzinfo=None)

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with factory() as db:
            db.add_all(users)
            await db.flush()
            db.add_all([
                make_game(LEGAL, id=1, user_id=1, result="1-0", engine="maia3", elo=900,
                          created_at=now-timedelta(days=35)),
                make_game(MATE, id=2, user_id=2, result="1-0", engine="pvp", scored=False,
                          white="first", black="host", meta={"white_user_id": 1, "black_user_id": 2,
                                                           "white_elo": 790, "black_elo": 810}),
                make_game(MATE, id=3, user_id=1, result="*", engine="maia3"),
                make_game(MATE, id=4, user_id=1, result="1-0", engine="import"),
                make_game(MATE, id=5, user_id=2, result="1-0", engine="maia3", white="AI", black="player"),
                TournamentMatch(user_id=1, version=17, result="1/2-1/2", elo=1200,
                                moves=["e2e4", "e7e5"]),
                RatingHistory(user_id=1, rating=943, rd=20, source="pvp"),
            ])
            await db.commit()

    async def session():
        async with factory() as db:
            yield db

    asyncio.run(setup())
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_db] = session
    with TestClient(app) as client:
        def login(index):
            app.dependency_overrides[get_current_user] = lambda: users[index-1]
        yield client, login
    asyncio.run(engine.dispose())


def test_overview_and_filters(profile):
    client, login = profile
    assert client.get(URL).status_code == 401
    login(1)
    result = client.get(URL).json()
    assert result["games"] == 3 and result["wins"] == 2 and result["draws"] == 1
    assert result["win_percent"] == 66.7 and result["moves"] == 12
    assert result["rating"] == 720 and result["peak"] == 943
    assert result["by_mode"] == {"maia3": 1, "pvp": 1, "tournament": 1}
    assert result["analyzed"] == 1 and len(result["pending"]) == 2
    assert result["brilliant"] == result["records"]["most_brilliant"] == 1
    assert result["records"]["fastest_mate"] == 4
    assert result["records"]["best_player"] == 810
    assert result["records"]["best_bot"] == 900
    assert result["accuracy"][-1]["percent"] == 100
    assert all(row["best"] is None for row in result["accuracy"])
    assert client.get(URL+"?period=30").json()["games"] == 2
    assert client.get(URL+"?period=90&mode=maia3").json()["brilliant"] == 1
    assert client.get(URL+"?mode=tournament").json()["draws"] == 1
    assert client.get(URL+"?mode=xyz").status_code == 422
    assert client.get(URL+"?period=0").status_code == 422
    login(2)
    result = client.get(URL).json()
    assert result["losses"] == 2 and result["moves"] == 6 and result["wins"] == 0
    assert result["records"]["best_player"] is None
    login(3)
    result = client.get(URL).json()
    assert result["games"] == 0 and result["win_percent"] is None
    assert result["accuracy"][-1]["percent"] is None
    assert client.post(URL+"/analyze/pvp/2").status_code == 404
    assert client.post(URL+"/analyze/tournament/17").status_code == 404


def test_reanalysis_is_shared_without_duplicates(profile, monkeypatch):
    client, login = profile
    login(2)
    calls = []
    monkeypatch.setattr(game_review, "ensure_stockfish", lambda: None)
    assert client.post(URL+"/analyze/pvp/2").status_code == 503
    monkeypatch.setattr(game_review, "ensure_stockfish", lambda: object())
    monkeypatch.setattr(game_review, "_ensure_single_line", lambda engine: None)
    monkeypatch.setattr(game_review, "_position_eval", lambda engine, board, ms: (calls.append(1) or 0, None))
    assert client.post(URL+"/analyze/pvp/2").is_success
    assert client.get(URL+"?mode=pvp").json()["accuracy"][-1]["moves"] == 3
    login(1)
    assert client.post(URL+"/analyze/pvp/2").is_success
    assert len(calls) == len(MATE)+1
    assert client.get(URL+"?mode=pvp").json()["accuracy"][-1]["moves"] == 4
    assert client.post(URL+"/analyze/tournament/17").is_success
    result = client.get(URL).json()
    assert result["games"] == result["analyzed"] == 3
    assert result["accuracy"][-1]["moves"] == 12
    assert result["pending"] == [] and result["brilliant"] == 1


def test_records_require_minimum_and_completed_report(monkeypatch):
    monkeypatch.setattr("backend.services.phase_accuracy._in_opening_book", lambda fen: False)
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 10
    game = make_game(moves, id=1, user_id=1, engine="maia3", white="player", result="1/2-1/2")
    stats = Statistics()
    stats.add_batch([Match.from_row(game, 1)], {})
    assert stats.best == {"overall": 100, "opening": 100, "middlegame": 100, "endgame": None}
    game.moves[-1].ev_after = None
    stats = Statistics()
    stats.add_batch([Match.from_row(game, 1)], {})
    assert stats.best["overall"] is None
    assert stats.summary()["pending"] == [{"mode": "maia3", "number": 1}]


def test_endgame_from_fen_and_undated_archive():
    fen = "8/8/8/8/8/4k3/7R/K7 b - - 0 42"
    start = chess.Board(fen)
    game = Game(id=23, engine="maia3", white="AI", black="player", result="1/2-1/2",
                meta={"start_fen": fen}, created_at=datetime.now(UTC).replace(tzinfo=None))
    for i, uci in enumerate(["e3d3", "h2h3", "d3d4", "h3h2", "d4d3", "h2h3",
                             "d3d4", "h3h2", "d4d3"], 1):
        game.moves.append(GameMove(move_no=i, fen=start.fen(), uci=uci,
                                   turn="w" if start.turn else "b", ev_before=0, ev_after=0,
                                   eval_raw={"model": "win_probability"}))
        start.push_uci(uci)
    stats = Statistics()
    stats.add_batch([Match.from_row(game, 1), Match("tournament", 4, None, "1-0", 700, "w", MATE)], {})
    assert stats.best["endgame"] == 100
    assert len(stats.values["endgame"]) == 5
    assert stats.undated == 1 and stats.summary()["records"]["streak"] == 0
    assert stats.summary()["win_percent"] == 50
