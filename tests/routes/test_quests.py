"""Тесты роутов квестов: /api/quests/today и /api/quests/claim.

Проверяет:
- GET /today отдаёт 4 квеста с разными наградами и признаком claimed,
  ничего не пишет в журнал GigaCoin;
- POST /claim начисляет награду один раз (повторный вызов — 0 монет),
  контракт ответа одинаков в обеих ветках;
- невыполненный квест нельзя забрать (409), неизвестный код — 404,
  отклонённый claim не оставляет записей;
- награда за квест приходит и при исчерпанном дневном лимите;
- недельный квест «Активная неделя» даёт +10 и забирается один раз
  за ISO-неделю, даже если квест остаётся выполненным на следующий день.
"""

from tests.registration_data import register_and_login
import asyncio
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.api_gateway.routes import quests as quests_route
from backend.app import app
from backend.db.session import async_session_factory
from backend.models.game import Game
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user import User
from backend.models.user_activity_day import UserActivityDay
from backend.services.gigacoin_service import DAILY_CAP
from backend.services.local_time import local_today

client = TestClient(app)

PASSWORD = "Sup3rSecret!"


def _register(login: str) -> tuple[int, dict[str, str]]:
    body = register_and_login(client, {"login": login, "password": PASSWORD}).json()
    assert body.get("access_token"), body
    return int(body["user"]["id"]), {"Authorization": f"Bearer {body['access_token']}"}


@pytest.fixture()
def user_account():
    login = f"quest_{uuid.uuid4().hex[:8]}"
    user_id, headers = _register(login)

    yield user_id, headers

    async def _clean():
        async with async_session_factory() as db:
            await db.execute(delete(GigacoinEvent).where(GigacoinEvent.user_id == user_id))
            await db.execute(delete(Game).where(Game.user_id == user_id))
            await db.execute(delete(PuzzleAttempt).where(PuzzleAttempt.user_id == user_id))
            await db.execute(delete(UserActivityDay).where(UserActivityDay.user_id == user_id))
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()

    asyncio.run(_clean())


def _seed_today_game(user_id: int) -> None:
    async def _run():
        async with async_session_factory() as db:
            db.add(Game(user_id=user_id, white="player", black="AI", result="*", status="playing"))
            await db.commit()

    asyncio.run(_run())


def _seed_activity_days(user_id: int, end_day: date, days: int) -> None:
    async def _run():
        async with async_session_factory() as db:
            existing = set(
                (await db.scalars(
                    select(UserActivityDay.activity_date).where(
                        UserActivityDay.user_id == user_id
                    )
                )).all()
            )
            for offset in range(days):
                day = end_day - timedelta(days=offset)
                if day not in existing:
                    db.add(UserActivityDay(user_id=user_id, activity_date=day))
            await db.commit()

    asyncio.run(_run())


def _quest_event_count(user_id: int) -> int:
    async def _run():
        async with async_session_factory() as db:
            rows = (await db.scalars(
                select(GigacoinEvent.id).where(
                    GigacoinEvent.user_id == user_id,
                    GigacoinEvent.reason.like("quest_%"),
                )
            )).all()
            return len(rows)

    return asyncio.run(_run())


def _today(headers: dict[str, str]) -> dict:
    resp = client.get("/api/quests/today", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _claim(headers: dict[str, str], code: str):
    return client.post("/api/quests/claim", headers=headers, json={"code": code})


def test_today_returns_quests_with_distinct_rewards(user_account):
    _user_id, headers = user_account

    payload = _today(headers)

    assert payload["date"] == local_today().isoformat()
    quests = {q["code"]: q for q in payload["quests"]}
    assert set(quests) == {"play_game", "solve_puzzles", "do_lesson", "active_week"}
    assert {code: q["reward"] for code, q in quests.items()} == {
        "play_game": 2,
        "solve_puzzles": 3,
        "do_lesson": 2,
        "active_week": 10,
    }
    for quest in quests.values():
        assert quest["claimed"] is False
        assert quest["reward_hint"] == f"+{quest['reward']} GigaCoin"
        assert quest["title"] and quest["description"]
    # Регистрация отмечает сегодняшний день визита, поэтому серия уже 1.
    assert payload["streak"] >= 1


def test_today_does_not_write_to_gigacoin_journal(user_account):
    user_id, headers = user_account

    async def _total_events():
        async with async_session_factory() as db:
            rows = (await db.scalars(
                select(GigacoinEvent.id).where(GigacoinEvent.user_id == user_id)
            )).all()
            return len(rows)

    before = asyncio.run(_total_events())
    _today(headers)
    _today(headers)
    assert asyncio.run(_total_events()) == before


def test_claim_completed_quest_credits_once(user_account):
    user_id, headers = user_account
    _seed_today_game(user_id)

    first = _claim(headers, "play_game")
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["claimed"] is True
    assert body["credited"] is True
    assert body["already_claimed"] is False
    assert body["amount"] == 2
    assert body["gigacoins_balance"] == 2

    second = _claim(headers, "play_game")
    assert second.status_code == 200, second.text
    again = second.json()
    # claimed означает «награда за период получена» и в GET, и в POST.
    assert again["claimed"] is True
    assert again["credited"] is False
    assert again["already_claimed"] is True
    assert again["amount"] == 0
    assert again["gigacoins_balance"] == 2
    assert set(body) == set(again)

    quests = {q["code"]: q for q in _today(headers)["quests"]}
    assert quests["play_game"]["done"] is True
    assert quests["play_game"]["claimed"] is True

    async def _count_events():
        async with async_session_factory() as db:
            rows = (await db.scalars(
                select(GigacoinEvent.id).where(
                    GigacoinEvent.user_id == user_id,
                    GigacoinEvent.reason == "quest_play_game",
                )
            )).all()
            return len(rows)

    assert asyncio.run(_count_events()) == 1


def test_claim_incomplete_quest_is_rejected(user_account):
    user_id, headers = user_account

    resp = _claim(headers, "solve_puzzles")
    assert resp.status_code == 409
    assert _quest_event_count(user_id) == 0

    quests = {q["code"]: q for q in _today(headers)["quests"]}
    assert quests["solve_puzzles"]["claimed"] is False


def test_claim_unknown_quest_returns_404(user_account):
    _user_id, headers = user_account

    resp = _claim(headers, "free_money")
    assert resp.status_code == 404


def test_claim_works_when_daily_cap_is_exhausted(user_account):
    user_id, headers = user_account
    _seed_today_game(user_id)

    async def _seed_cap():
        async with async_session_factory() as db:
            db.add(GigacoinEvent(
                user_id=user_id,
                reason="training_first",
                ref="cap-seed",
                amount=DAILY_CAP,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            ))
            await db.commit()

    asyncio.run(_seed_cap())

    resp = _claim(headers, "play_game")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["credited"] is True
    assert body["amount"] == 2
    assert body["gigacoins_balance"] == 2


def test_weekly_quest_reward_credits_once(user_account):
    user_id, headers = user_account
    _seed_activity_days(user_id, local_today(), days=7)

    quests = {q["code"]: q for q in _today(headers)["quests"]}
    assert quests["active_week"]["done"] is True
    assert quests["active_week"]["target"] == 7

    first = _claim(headers, "active_week")
    assert first.status_code == 200, first.text
    assert first.json()["credited"] is True
    assert first.json()["amount"] == 10
    assert first.json()["streak_bonus"] == 0
    assert first.json()["gigacoins_earned"] == 10
    assert first.json()["gigacoins_balance"] == 10

    second = _claim(headers, "active_week")
    assert second.status_code == 200, second.text
    assert second.json()["claimed"] is True
    assert second.json()["credited"] is False
    assert second.json()["already_claimed"] is True
    assert second.json()["amount"] == 0
    assert second.json()["streak_bonus"] == 0
    assert second.json()["gigacoins_earned"] == 0


def test_weekly_reward_is_not_credited_twice_within_iso_week(user_account, monkeypatch):
    user_id, headers = user_account
    wednesday = date(2026, 12, 23)
    thursday = wednesday + timedelta(days=1)

    monkeypatch.setattr(quests_route, "local_today", lambda: wednesday)
    _seed_activity_days(user_id, wednesday, days=7)

    first = _claim(headers, "active_week")
    assert first.status_code == 200, first.text
    assert first.json()["credited"] is True
    assert first.json()["amount"] == 10

    # На следующий день той же ISO-недели квест снова выполнен,
    # но награда за неделю уже получена.
    monkeypatch.setattr(quests_route, "local_today", lambda: thursday)
    _seed_activity_days(user_id, thursday, days=1)

    quests = {q["code"]: q for q in _today(headers)["quests"]}
    assert quests["active_week"]["done"] is True
    assert quests["active_week"]["claimed"] is True

    second = _claim(headers, "active_week")
    assert second.status_code == 200, second.text
    body = second.json()
    assert body["claimed"] is True
    assert body["credited"] is False
    assert body["already_claimed"] is True
    assert body["amount"] == 0
    assert _quest_event_count(user_id) == 1
