import asyncio
from types import SimpleNamespace
import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user, get_optional_current_user
from backend.api_gateway.routes import arena, progress, gigacoins, lichess_import
from backend.api_gateway.usage import quota
from backend.db.base import Base
from backend.db.session import get_db
from backend.models.user import User
from backend.services import llm_quota, chesscom_import


@pytest.fixture
def players(tmp_path, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp_path / "arena.db"), poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with factory() as db:
            db.add_all(User(id=i, login=f"test{i}", password_hash="local", gigacoins=100) for i in range(1, 4))
            await db.commit()

    asyncio.run(setup())
    app = FastAPI()
    for module in (arena, progress, gigacoins, lichess_import):
        app.include_router(module.router)
    uid = [1]

    async def session():
        async with factory() as db:
            yield db

    async def who(db=Depends(get_db)):
        return await db.get(User, uid[0]) if uid[0] else None

    app.dependency_overrides.update({get_db: session, get_current_user: who, get_optional_current_user: who})

    @app.get("/ask", dependencies=[Depends(quota("chat"))])
    async def ask():
        return True

    @app.get("/explain", dependencies=[Depends(quota("explain"))])
    async def explain():
        return True

    @app.post("/restrict")
    async def restrict(user=Depends(who), db=Depends(get_db)):
        user.onboarding = {"answers": {"q7": "age10_16"}}
        user.parental_consent = False
        await db.commit()

    monkeypatch.setattr(arena, "matches", {})
    monkeypatch.setattr(llm_quota, "_usage_counter", {})
    monkeypatch.setattr(
        state,
        "puzzle_base",
        {
            "puzzles": [
                dict(id=str(i), rating=800 + i * 100, moves="e2e4 e7e5 g1f3", fen=arena.chess.STARTING_FEN)
                for i in range(12)
            ]
        },
    )
    monkeypatch.setattr(arena.secrets, "choice", lambda pool: pool[0])
    with TestClient(app) as client:
        yield client, uid
    asyncio.run(engine.dispose())


def test_duel(players):
    c, uid = players
    base = arena.DUEL + "/" + c.post(arena.DUEL).json()["session_id"]
    uid[0] = 2
    assert c.post(base + "/join").status_code == 200
    uid[0] = 3
    assert c.get(base).status_code == 404
    assert c.post(base + "/join").status_code == 409
    for i in range(5):
        for player in (1, 2):
            uid[0] = player
            view = c.get(base).json()
            assert view["level"] == i and "moves" not in view["puzzle"]
            body = {"puzzle_id": view["puzzle"]["id"], "moves": ["e2e4", "g1f3"]}
            data = c.post(base + "/answer", json=body).json()
            assert data["score"] == i + 1
            assert c.post(base + "/answer", json=body).status_code == 409
            if i == 4:
                assert data["won"]
                uid[0] = 2
                assert not c.get(base).json()["won"]
                return


def test_rush_inventory_and_report(players):
    c, uid = players
    base = arena.RUSH
    item = "/api/gigacoins/consumables"
    assert c.post(item + "/purchase", json={"consumable_id": "missing"}).status_code == 404
    assert c.post(item + "/purchase", json={"consumable_id": "puzzle_hint"}).json()["balance"] == 90
    code = c.post(base + "/start").json()["session_id"]
    body = {"session_id": code, "moves": ["e2e4"], "puzzle_id": "0"}
    for _ in range(2):
        assert c.post(base + "/" + code + "/hint?puzzle_id=0").json()["hint"] == "e2"
    assert c.get(item).json()["counts"]["puzzle_hint"] == 0
    assert c.post(base + "/answer", json=body).json()["reply"] == "e7e5"
    body["moves"].append("g1f3")
    assert c.post(base + "/answer", json=body).json()["score"] == 1
    assert c.get(base + "/best").json()["personal_best"] == 1
    body.update(moves=["d2d4"], puzzle_id="1")
    assert c.post(base + "/answer", json=body).json()["ended"] == "mistake"
    assert c.get("/api/profile/parent-report?days=30").json()["puzzles_total"] == 2
    assert c.get("/api/rating/history").json()["items"] == []
    uid[0] = 2
    assert c.get("/api/profile/parent-report").json()["puzzles_total"] == 0
    assert c.get(base + "/" + code).status_code == 404


def test_quotas(players):
    c, uid = players
    for _ in range(30):
        assert c.get("/ask").status_code == 200
    denied = c.get("/ask")
    assert denied.status_code == 429 and int(denied.headers["Retry-After"]) > 0
    uid[0] = 0
    assert [c.get("/ask").status_code for _ in range(6)] == [200] * 5 + [429]


def test_pool():
    pool = state.EnginePool(lambda: SimpleNamespace(get_stockfish=object, reset_stockfish=lambda: None), 2)
    with pool.acquire() as a, pool.acquire() as b:
        assert a is not b
    pool.close()
    pool = state.EnginePool(lambda: SimpleNamespace(get_stockfish=lambda: None, reset_stockfish=lambda: None))
    with pytest.raises(RuntimeError), pool.acquire():
        pass


def test_chesscom(monkeypatch):
    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url):
            payload = (
                {"archives": ["/2026/01", "/2026/02"]} if url.endswith("/archives") else {"games": [{"pgn": url[-2:]}]}
            )
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr(chesscom_import.httpx, "Client", lambda **kw: Client())
    assert chesscom_import.fetch_recent_pgns("alice") == ["02", "01"]


def test_social_consent(players):
    c, _ = players
    assert c.post("/restrict").is_success
    assert c.get("/ask").status_code == 403
    assert c.post(arena.DUEL).status_code == 403
    assert c.post(arena.RUSH + "/start").status_code == 200


def test_explanation_credit(players, monkeypatch):
    c, _ = players
    monkeypatch.setitem(llm_quota.DAILY_LIMITS, "explain", 1)
    item = "/api/gigacoins/consumables"
    for i in range(6):
        assert c.post(item + "/purchase", json={"consumable_id": "review_credit"}).is_success
    assert c.post(item + "/purchase", json={"consumable_id": "review_credit"}).status_code == 409
    assert [c.get("/explain").status_code for _ in range(8)] == [200] * 7 + [429]
    assert c.get(item).json()["counts"]["review_credit"] == 0


def test_expired_rush_and_duel_exit(players):
    c, uid = players
    code = c.post(arena.RUSH + "/start").json()["session_id"]
    arena.matches[code].deadline = 0
    body = {"session_id": code, "moves": ["e2e4", "g1f3"], "puzzle_id": "0"}
    assert c.post(arena.RUSH + "/answer", json=body).status_code == 409
    base = arena.DUEL + "/" + c.post(arena.DUEL).json()["session_id"]
    uid[0] = 2
    assert c.post(base + "/join").is_success
    assert not c.post(base + "/leave").json()["won"]
    uid[0] = 1
    assert c.get(base).json()["won"]


def test_real_pool_concurrency():
    from threading import Barrier
    from concurrent.futures import ThreadPoolExecutor

    barrier = Barrier(2)
    pool = state.EnginePool(lambda: SimpleNamespace(get_stockfish=object, reset_stockfish=lambda: None), 2)

    def use(_):
        with pool.acquire() as engine:
            barrier.wait(timeout=5)
            return engine

    with ThreadPoolExecutor(2) as workers:
        a, b = workers.map(use, range(2))
    assert a is not b
    pool.close()


def test_chesscom_preview(players, monkeypatch):
    c, _ = players
    pgn = '[Event "Match"]\n[White "Alice"]\n[Black "Bob"]\n[Result "1-0"]\n\n1. e4 e5 2. Bc4 Nc6 1-0'
    monkeypatch.setattr(chesscom_import, "fetch_recent_pgns", lambda *_: [pgn])
    url = "/api/integrations/lichess/preview?username=Alice&platform="
    assert c.get(url + "chesscom").json()["summary"]["wins"] == 1
    assert c.get(url + "other").status_code == 422
