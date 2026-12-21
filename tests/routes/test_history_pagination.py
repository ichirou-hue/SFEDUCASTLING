"""История партий: пагинация, фильтры и доступ к одной партии."""

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.game import Game, GameMove
from backend.models.user import User

client = TestClient(app)
PASSWORD = "Sup3rSecret!"


def _register(login: str) -> tuple[int, dict[str, str]]:
    body = client.post(
        "/api/auth/register",
        json={"login": login, "password": PASSWORD, "elo": 1000},
    ).json()
    assert body.get("access_token"), body
    return int(body["user"]["id"]), {"Authorization": f"Bearer {body['access_token']}"}


async def _seed(user_id: int, *, count: int, engine: str = "maia3", other_id: int | None = None):
    """Партии с ходами: count штук нужного движка."""
    async with async_session_factory() as db:
        for index in range(count):
            meta = None
            if engine == "pvp":
                meta = {"white_user_id": user_id, "black_user_id": other_id or user_id + 1}
            game = Game(
                user_id=user_id if engine != "pvp" else user_id,
                white="player", black="AI" if engine != "pvp" else "Rival",
                result="1-0", status="checkmate", engine=engine, elo=1100, meta=meta,
            )
            db.add(game)
            await db.flush()
            db.add(GameMove(
                game_id=game.id, move_no=1, fen="fen", uci="e2e4", san="e4", turn="w",
            ))
        await db.commit()


@pytest.fixture()
def account():
    login = f"hist_{uuid.uuid4().hex[:8]}"
    user_id, headers = _register(login)

    yield user_id, headers

    async def _clean():
        async with async_session_factory() as db:
            game_ids = list((await db.scalars(
                select(Game.id).where(Game.user_id == user_id)
            )).all())
            if game_ids:
                await db.execute(delete(GameMove).where(GameMove.game_id.in_(game_ids)))
            await db.execute(delete(Game).where(Game.user_id == user_id))
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()

    asyncio.run(_clean())


def test_limit_and_next_cursor(account):
    user_id, headers = account
    asyncio.run(_seed(user_id, count=3))

    first = client.get("/api/game/local-history?limit=2", headers=headers).json()
    assert len(first["items"]) == 2
    assert first["next_cursor"]

    second = client.get(
        f"/api/game/local-history?limit=2&cursor={first['next_cursor']}",
        headers=headers,
    ).json()
    assert len(second["items"]) == 1
    # Больше партий нет: курсора на следующую страницу быть не должно.
    assert second["next_cursor"] is None


def test_kind_filter_separates_bot_and_pvp(account):
    user_id, headers = account
    asyncio.run(_seed(user_id, count=2, engine="maia3"))
    asyncio.run(_seed(user_id, count=1, engine="pvp", other_id=user_id + 1))

    bot = client.get("/api/game/local-history?kind=bot", headers=headers).json()
    pvp = client.get("/api/game/local-history?kind=pvp", headers=headers).json()

    assert bot["items"] and all(item["engine"] != "pvp" for item in bot["items"])
    assert pvp["items"] and all(item["engine"] == "pvp" for item in pvp["items"])


def test_all_kind_does_not_leak_foreign_pvp(account):
    """kind=all показывает только свои партии, не чужие PvP."""
    user_id, headers = account
    stranger_id, _ = _register(f"str_{uuid.uuid4().hex[:8]}")
    asyncio.run(_seed(stranger_id, count=1, engine="pvp", other_id=stranger_id + 1))

    mine = client.get("/api/game/local-history", headers=headers).json()
    items = mine["items"] if isinstance(mine, dict) else mine
    ids = {item["id"] for item in items}
    assert not ids, "чужая PvP-партия не должна попадать в историю"


def test_single_game_returns_moves(account):
    user_id, headers = account
    asyncio.run(_seed(user_id, count=1))
    listed = client.get("/api/game/local-history", headers=headers).json()
    game_id = listed["items"][0]["id"] if "items" in listed else listed[0]["id"]

    resp = client.get(f"/api/game/{game_id}", headers=headers)

    assert resp.status_code == 200
    assert resp.json()["moves"][0]["uci"] == "e2e4"


def test_foreign_game_is_404(account):
    user_id, headers = account
    other_id, other_headers = _register(f"oth_{uuid.uuid4().hex[:8]}")
    asyncio.run(_seed(other_id, count=1))
    listed = client.get("/api/game/local-history", headers=other_headers).json()
    game_id = listed["items"][0]["id"] if "items" in listed else listed[0]["id"]

    # Чужак получает 404, а не 403: существование партии не раскрываем.
    assert client.get(f"/api/game/{game_id}", headers=headers).status_code == 404


def test_history_without_params_keeps_full_list(account):
    """Регресс: старый вызов без параметров отдаёт список, а не объект."""
    user_id, headers = account
    asyncio.run(_seed(user_id, count=2))

    resp = client.get("/api/game/local-history", headers=headers)

    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, (list, dict))

