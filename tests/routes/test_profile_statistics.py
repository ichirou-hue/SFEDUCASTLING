"""Проверки статистики на отдельной базе с настоящими партиями."""
import asyncio
from datetime import UTC, datetime, timedelta

import chess
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm.attributes import flag_modified
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import profile_statistics as routes, learning, progress
from backend.api_gateway import state
from backend.models.skill_metrics import UserPhaseHistory, UserPhaseMetric, UserTopicMetric
from backend.models.puzzle_attempt import PuzzleAttempt
from sqlalchemy import select
from backend.services.skill_metrics import compare_periods
from backend.services.skill_levels import strength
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
    app.include_router(learning.router)
    app.include_router(progress.router)
    app.state.factory = factory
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


def test_phase_history_is_idempotent_and_user_scoped(profile, monkeypatch):
    client, login = profile
    login(1)
    phases = "/api/learning/phase-accuracy"
    # До разбора есть 7 ходов в одной партии, остальные пока не оценены.
    first = client.get(phases).json()
    opening = first["phases"][0]
    assert opening["moves_scored"] == 7 and opening["moves_without_eval"] == 5
    assert opening["strength_level"] == "insufficient"
    assert client.get(phases).json() == first

    monkeypatch.setattr(game_review, "ensure_stockfish", lambda: object())
    monkeypatch.setattr(game_review, "_ensure_single_line", lambda engine: None)
    monkeypatch.setattr(game_review, "_position_eval", lambda *args: (0, None))
    assert client.post(URL+"/analyze/pvp/2").is_success
    assert client.post(URL+"/analyze/tournament/17").is_success
    after = client.get(phases).json()
    assert after["phases"][0]["moves_scored"] == 12
    assert after["strong_phases"] == ["opening"]
    assert after["weak_phases"] == []
    assert after["phases"][0]["accuracy_percent"] == client.get(URL).json()["accuracy"][0]["percent"]
    parent = client.get("/api/profile/parent-report?days=30").json()
    assert (parent["games"], parent["wins"], parent["draws"]) == (2, 1, 1)
    assert parent["accuracy_by_phase"] == {"Дебют": 100}
    assert parent["weakest_phase"] is None
    months = after["comparisons"][1]["phases"][0]
    assert (months["previous_moves"], months["current_moves"], months["delta"]) == (7, 5, 0)
    assert client.get(URL+"?period=7&mode=tournament").json()["games"] == 1
    login(2)
    assert client.get(phases).json()["phases"][0]["moves_scored"] == 6

    async def verify():
        async with client.app.state.factory() as db:
            rows = list(await db.scalars(select(UserPhaseHistory)))
            assert len(rows) == 5
            assert (await db.get(UserPhaseMetric, (1, "opening"))).moves_count == 12
            assert (await db.get(UserPhaseMetric, (2, "opening"))).moves_count == 6
            assert not await db.get(UserPhaseMetric, (3, "opening"))
            await db.delete(await db.get(TournamentMatch, (1, 17)))
            await db.commit()
    asyncio.run(verify())
    login(1)
    assert client.get(phases).json()["phases"][0]["moves_scored"] == 11


def test_skill_levels_and_observations(profile, monkeypatch):
    assert [strength(p, True) for p in (None, 49.9, 50, 64.9, 65, 79.9, 80, 89.9, 90, 100)] == [
        "insufficient", "very_weak", "weak", "weak", "average", "average", "strong", "strong",
        "very_strong", "very_strong"]
    assert strength(100, False) == "insufficient"
    client, login = profile
    login(3)
    monkeypatch.setattr(state, "puzzle_base", {"puzzles": [
        {"id": "p", "themes": ["fork"]}, {"id": "o", "themes": ["opening"]},
    ]})

    async def seed():
        async with client.app.state.factory() as db:
            for i in range(5):
                db.add(PuzzleAttempt(user_id=3, puzzle_id="p", correct=True))
                db.add(PuzzleAttempt(user_id=3, puzzle_id="o", correct=i == 0))
            await db.commit()
    asyncio.run(seed())
    data = client.get("/api/learning/weaknesses").json()
    assert [x["slug"] for x in data["strong_topics"]] == ["tactics"]
    assert [x["slug"] for x in data["weak_topics"]] == ["openings"]
    assert client.get("/api/learning/weaknesses").json() == data

    async def check():
        async with client.app.state.factory() as db:
            assert (await db.get(UserTopicMetric, (3, "tactics"))).strength_level == "very_strong"
            assert (await db.get(UserTopicMetric, (3, "openings"))).attempts == 5
    asyncio.run(check())


def test_changes_use_play_dates_and_keep_empty_periods_unknown():
    now = datetime(2026, 12, 22, 12)
    def row(offset, values):
        match = Match("maia3", 1, now-timedelta(days=offset) if offset is not None else None, "1-0", 700, "w", MATE)
        return match, {"phases": {"opening": dict(total=len(values), decided=0, values=values, errors={}, topics={})}}
    samples = [row(6, [90]*3), row(7, [70]*4), row(13, [70]*3), row(14, [100]*5), row(None, [1]*50)]
    comparison = compare_periods(samples, 7, now.date())["phases"]
    assert comparison[0]["delta"] == 20
    assert comparison[0]["previous_moves"] == 7
    assert comparison[1]["delta"] is None


def test_new_report_replaces_topic_evidence_and_does_not_duplicate_saved_mistakes(profile, monkeypatch):
    from backend.models.game_mistake import GameMistake
    from backend.models.game_review import GameReview

    client, login = profile
    login(1)
    monkeypatch.setattr(state, "puzzle_base", {"puzzles": []})
    monkeypatch.setattr(game_review, "ensure_stockfish", lambda: object())
    monkeypatch.setattr(game_review, "_ensure_single_line", lambda engine: None)
    monkeypatch.setattr(game_review, "_position_eval", lambda *args: (0, None))
    for mode in ("pvp/2", "tournament/17"):
        assert client.post(URL + "/analyze/" + mode).is_success

    def king_safety():
        topics = client.get("/api/learning/weaknesses").json()["topics"]
        return next(t for t in topics if t["slug"] == "king-safety")

    assert king_safety()["attempts"] == 0

    async def revise():
        async with client.app.state.factory() as db:
            for review in await db.scalars(select(GameReview)):
                payload = review.payload
                ply = payload["white"]["plies"][0]
                ply.update(accuracy=10, classification="blunder", eval_cp=-9999, mate=-1)
                review.created_at += timedelta(seconds=1)
                flag_modified(review, "payload")
            await db.commit()
    asyncio.run(revise())
    assert king_safety()["review_mistakes"] == 2
    assert king_safety()["attempts"] == 2
    opening = client.get("/api/learning/phase-accuracy").json()["phases"][0]
    assert opening["moves_scored"] == 12
    assert opening["errors"]["blunder"] == 2
    assert opening["topic_evidence"][0]["errors"] == 2

    async def record():
        async with client.app.state.factory() as db:
            move = await db.scalar(select(GameMove).where(GameMove.game_id == 2, GameMove.move_no == 1))
            db.add(GameMistake(user_id=1, game_id=2, game_move_id=move.id, ply=1, fen_before=move.fen,
                               played_move_uci=move.uci, player_color="w", classification="blunder",
                               eval_before_cp=0, eval_after_cp=-9999, loss_cp=9999, topic_slug="king-safety"))
            await db.commit()
    asyncio.run(record())
    assert king_safety()["review_mistakes"] == 1
    assert king_safety()["attempts"] == 2
    login(2)
    assert king_safety()["attempts"] == 0
