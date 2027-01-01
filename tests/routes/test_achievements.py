"""Тесты роута достижений: каталог, разблокировка и прогресс.

Проверяет:
- GET /api/achievements отдаёт весь каталог с полями иконки/категории/тира
- реальные результаты партий («1-0»/«0-1»), а не «win», засчитываются
- PvP-победа чёрными считается победой пользователя
- прогресс ограничен целью, повторный вызов не дублирует unlocked-строки
"""

from tests.registration_data import register_and_login
import asyncio
import uuid
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user import User
from backend.models.user_achievement import UserAchievement
from backend.models.user_activity_day import UserActivityDay
from backend.services.achievements import ACHIEVEMENTS
from backend.services.local_time import local_today

client = TestClient(app)

PASSWORD = "Sup3rSecret!"


def _register(login: str) -> tuple[int, dict[str, str]]:
    body = register_and_login(client, {"login": login, "password": PASSWORD}).json()
    assert body.get("access_token"), body
    return int(body["user"]["id"]), {"Authorization": f"Bearer {body['access_token']}"}


@pytest.fixture()
def user_account():
    login = f"ach_{uuid.uuid4().hex[:8]}"
    user_id, headers = _register(login)

    yield user_id, headers

    async def _clean():
        async with async_session_factory() as db:
            await db.execute(delete(UserAchievement).where(UserAchievement.user_id == user_id))
            await db.execute(delete(Game).where(Game.user_id == user_id))
            await db.execute(delete(PuzzleAttempt).where(PuzzleAttempt.user_id == user_id))
            await db.execute(delete(UserActivityDay).where(UserActivityDay.user_id == user_id))
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()

    asyncio.run(_clean())


def _seed(user_id: int) -> None:
    async def _run():
        async with async_session_factory() as db:
            # Победа над ботом без подсказок на Elo 1200.
            db.add(Game(
                user_id=user_id, white="player", black="AI",
                result="1-0", status="checkmate", elo=1200,
                engine="maia3", hints_used=0,
            ))
            # Поражение белыми — не победа и не чистая победа.
            db.add(Game(
                user_id=user_id, white="player", black="AI",
                result="0-1", status="checkmate", elo=1200,
                engine="maia3", hints_used=0,
            ))
            # PvP-партия: пользователь играет чёрными и побеждает.
            db.add(Game(
                user_id=user_id, white="Alice", black="Bob",
                result="0-1", status="checkmate", elo=None,
                engine="pvp",
                meta={"white_user_id": 999_999, "black_user_id": user_id},
            ))
            # 10 разных решённых пазлов + повтор того же пазла (не должен считаться).
            for i in range(10):
                db.add(PuzzleAttempt(
                    user_id=user_id, puzzle_id=f"puz_{i}", correct=True, hint_used=False,
                ))
            db.add(PuzzleAttempt(
                user_id=user_id, puzzle_id="puz_0", correct=True, hint_used=False,
            ))
            # 8 дней подряд: регистрация уже могла отметить сегодняшний день.
            existing = set(
                (await db.scalars(
                    select(UserActivityDay.activity_date).where(
                        UserActivityDay.user_id == user_id
                    )
                )).all()
            )
            today = local_today()
            for offset in range(8):
                day = today - timedelta(days=offset)
                if day not in existing:
                    db.add(UserActivityDay(user_id=user_id, activity_date=day))
            await db.commit()

    asyncio.run(_run())


def _get(headers: dict[str, str]) -> list[dict]:
    resp = client.get("/api/achievements", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_catalog_shape_and_empty_state(user_account):
    _user_id, headers = user_account
    items = _get(headers)

    assert len(items) == len(ACHIEVEMENTS)
    by_code = {item["code"]: item for item in items}
    assert set(by_code) == {ach["code"] for ach in ACHIEVEMENTS}

    for item in items:
        assert item["title"]
        assert item["description"]
        assert item["category"] in {"games", "puzzles", "learning", "activity"}
        assert item["tier"] in {"bronze", "silver", "gold"}
        assert item["icon"]
        assert item["target"] > 0
        assert 0 <= item["progress"] <= item["target"]
        assert 0 <= item["percent"] <= 100
        if not item["unlocked"]:
            assert item["unlocked_at"] is None

    # У только что зарегистрированного пользователя нет достижений
    # (кроме возможного дня активности — achievement-цели на него нет).
    assert not any(item["unlocked"] for item in items)


def test_unlocks_real_results_and_progress(user_account):
    user_id, headers = user_account
    _seed(user_id)

    items = {item["code"]: item for item in _get(headers)}

    # Победы: бот белыми 1-0 + PvP чёрными 0-1 = 2 победы, 3 партии.
    assert items["first_win"]["unlocked"] is True
    assert items["first_win"]["unlocked_at"] is not None
    assert items["ten_wins"]["unlocked"] is False
    assert items["ten_wins"]["progress"] == 2
    assert items["ten_wins"]["percent"] == 20
    assert items["hundred_games"]["progress"] == 3

    # Чистая победа над Maia 1200.
    assert items["clean_maia_1200"]["unlocked"] is True

    # 10 уникальных пазлов (повтор не считается).
    assert items["puzzle_10"]["unlocked"] is True
    assert items["puzzle_50"]["progress"] == 10

    # 8 дней подряд: ветеран и неделя без пропусков открыты, месяц — нет.
    assert items["veteran"]["unlocked"] is True
    assert items["puzzle_streak_7"]["unlocked"] is True
    assert items["streak_30"]["unlocked"] is False
    assert items["streak_30"]["progress"] == 8
    assert items["days_active_30"]["progress"] == 8


def test_repeat_call_does_not_duplicate_rows(user_account):
    user_id, headers = user_account
    _seed(user_id)

    first = _get(headers)
    second = _get(headers)

    assert [i["unlocked"] for i in first] == [i["unlocked"] for i in second]
    assert [i["unlocked_at"] for i in first] == [i["unlocked_at"] for i in second]

    async def _count_rows():
        async with async_session_factory() as db:
            rows = (await db.scalars(
                select(UserAchievement.id).where(UserAchievement.user_id == user_id)
            )).all()
            return len(rows)

    unlocked_count = sum(1 for item in second if item["unlocked"])
    assert asyncio.run(_count_rows()) == unlocked_count
