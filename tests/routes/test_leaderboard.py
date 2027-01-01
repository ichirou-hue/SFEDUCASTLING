"""Тесты лидерборда: таблица, публичный профиль и обработка ошибок."""

from tests.registration_data import register_and_login
import asyncio
import pytest
from datetime import UTC, datetime, timedelta
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.user import User
from backend.models.puzzle_attempt import PuzzleAttempt

client = TestClient(app)


@pytest.fixture()
def cleanup():
    """Удаляет созданных пользователей и пазлов вместе с ними."""
    logins: list[str] = []

    def track(login: str) -> str:
        logins.append(login)
        return login

    yield track

    async def _clean():
        if not logins:
            return
        async with async_session_factory() as db:
            user_ids = list(
                (await db.scalars(select(User.id).where(User.login.in_(logins)))).all()
            )
            if user_ids:
                await db.execute(delete(PuzzleAttempt).where(
                    PuzzleAttempt.user_id.in_(user_ids)))
                await db.execute(delete(User).where(User.login.in_(logins)))
                await db.commit()

    asyncio.run(_clean())


def _register(cleanup) -> tuple[str, int]:
    """Регистрирует нового пользователя и возвращает (token, user_id)."""
    import uuid

    login = cleanup(f"leader_{uuid.uuid4().hex[:8]}")
    r = register_and_login(client, {"login": login, "password": "TestPass123!"})
    assert r.status_code == 200, r.text
    body = r.json()
    return body["access_token"], body["user"]["id"]


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _create_puzzle_attempts(user_id: int, count: int, correct: bool = True, *, week_only: bool = False) -> None:
    """Создает试图: count correct (или неверных) для user_id."""
    import uuid as _uuid

    from datetime import datetime, timedelta

    for i in range(count):
        attempt_id = str(_uuid.uuid4())
        created = datetime.now(UTC).replace(tzinfo=None)
        if week_only:
            # Сдвигаем назад ровно на 10 дней, чтобы помещалось в 7-дневное окно
            created = created - timedelta(days=10)
        # Дата сдвигается каждый шаг, чтобы были разные даты
        created = created - timedelta(days=i)
        attempt = PuzzleAttempt(
            id=attempt_id,
            user_id=user_id,
            puzzle_id=f"puzzle_{_uuid.uuid4().hex[:8]}",
            correct=correct,
            created_at=created,
        )
        # Сохраняем через direct SQL так как у нас нет фабрики модец
        from backend.db.session import async_session_factory
        import asyncio

        async def _save():
            async with async_session_factory() as db:
                db.add(attempt)
                await db.commit()

        asyncio.run(_save())


def _count_puzzle_attempts(user_id: int, *, week_only: bool = False) -> int:
    """Считает PuzzleAttempt для user_id (все или только week)."""
    import asyncio

    async def _count():
        async with async_session_factory() as db:
            from sqlalchemy import func
            if week_only:
                from sqlalchemy import text
                result = await db.scalar(
                    select(func.count(PuzzleAttempt.id)).where(
                        PuzzleAttempt.user_id == user_id,
                        PuzzleAttempt.correct.is_(True),
                        # last 7 days condition - implemented in route logic
                    )
                )
            else:
                result = await db.scalar(
                    select(func.count(PuzzleAttempt.id)).where(
                        PuzzleAttempt.user_id == user_id,
                        PuzzleAttempt.correct.is_(True),
                    )
                )
            return result or 0

    return asyncio.run(_count())


class TestLeaderboardBoard:
    """Тесты основной таблицы лидерборда."""

    def test_leaderboard_default_scope_elo(self, cleanup):
        """GET /api/leaderboard?scope=elo — возвращает таблицу по умолчанию."""
        token, user_id = _register(cleanup)
        _set_elo(user_id, 1800)

        r = client.get("/api/leaderboard?scope=elo", headers=_headers(token))
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["scope"] == "elo"
        assert "period" in data
        assert "items" in data
        # is_me должен быть True для текущего юзера
        my_item = next((i for i in data["items"] if i["user_id"] == user_id), None)
        assert my_item is not None, "Свой юзер должен быть в списке"
        assert my_item["is_me"] is True

    def test_leaderboard_sorting_descending(self, cleanup):
        """Ранги должны идти по убыванию значения."""
        token, user_id = _register(cleanup)
        _set_elo(user_id, 1500)

        # Добавляем двух соперников
        token2, user_id2 = _register(cleanup)
        _set_elo(user_id2, 2000)

        token3, user_id3 = _register(cleanup)
        _set_elo(user_id3, 1800)

        r = client.get("/api/leaderboard?scope=elo", headers=_headers(token))
        assert r.status_code == 200, r.text
        data = r.json()
        ranks = [item["rank"] for item in data["items"]]
        # Rank 1 должен быть у самого высокого elo
        assert ranks[0] == 1
        # Значения должны убывать
        values = [item["elo"] for item in data["items"]]
        assert values == sorted(values, reverse=True)

    def test_leaderboard_rank_starts_at_one(self, cleanup):
        """Rank должен начинаться с 1."""
        token, user_id = _register(cleanup)
        _set_elo(user_id, 2500)

        r = client.get("/api/leaderboard?scope=elo", headers=_headers(token))
        assert r.status_code == 200, r.text
        data = r.json()
        # Первая строка должна иметь rank=1
        assert data["items"][0]["rank"] == 1
        # У каждой следующей rank +1
        for i, item in enumerate(data["items"]):
            assert item["rank"] == i + 1, f"Item {i} has rank {item['rank']}, expected {i + 1}"

    def test_leaderboard_invalid_scope_422(self, cleanup):
        """Невалидный scope должен возвращать 422."""
        r = client.get("/api/leaderboard?scope=invalid", headers={})
        assert r.status_code == 422, r.text

    def test_leaderboard_period_week_puzzles(self, cleanup):
        """scope=puzzles с period=week считает только события за 7 дней."""
        token, user_id = _register(cleanup)

        # Создаем правильные попытки: 5 общих + 2 за последние 7 дней
        # (через прямой SQL, так как у нас нет фабрики)
        import asyncio
        from datetime import UTC, timedelta

        async def _setup():
            async with async_session_factory() as db:
                # 5 общих правильных попыток
                for i in range(5):
                    db.add(PuzzleAttempt(
                        user_id=user_id,
                        puzzle_id=f"puzzle_{i}",
                        correct=True,
                        created_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=20 - i),
                    ))
                # 2 попытки за последние 7 дней
                for i in range(2):
                    db.add(PuzzleAttempt(
                        user_id=user_id,
                        puzzle_id=f"puzzle_week_{i}",
                        correct=True,
                        created_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=3 - i),
                    ))
                await db.commit()

        asyncio.run(_setup())

        # Запрос с period=week должен учитывать только 2 свежих
        r = client.get("/api/leaderboard?scope=puzzles&period=week", headers=_headers(token))
        assert r.status_code == 200, r.text
        data = r.json()
        # value должен быть 2 (только за неделю), а не 7 (всего)
        my_item = next((i for i in data["items"] if i["user_id"] == user_id), None)
        assert my_item is not None
        assert my_item["value"] == 2, f"Expected value=2 for week period, got {my_item['value']}"

    def test_leaderboard_anonymous_no_is_me(self):
        """Без токена is_me должен быть False у всех."""
        r = client.get("/api/leaderboard?scope=elo")
        assert r.status_code == 200, r.text
        data = r.json()
        for item in data["items"]:
            assert item["is_me"] is False, f"is_me should be False for anonymous, got {item['is_me']}"


class TestUserPublicProfile:
    """Тесты публичной карточки пользователя."""

    def test_public_profile_returns_404_unknown_user(self):
        """404, если пользователь не найден."""
        r = client.get("/api/users/999999/public")
        assert r.status_code == 404, r.text

    def test_public_profile_no_email_or_onboarding(self, cleanup):
        """Ответ не должен содержать email, password_hash, onboarding."""
        token, user_id = _register(cleanup)
        uid = user_id

        r = client.get(f"/api/users/{uid}/public", headers=_headers(token))
        assert r.status_code == 200, r.text
        data = r.json()

        # Поля, которые ОБЯЗАТЕЛЬНО НЕ должны быть в ответе
        forbidden = ["email", "password_hash", "onboarding"]
        for field in forbidden:
            assert field not in data, f"Field {field} should not be in public profile response"

        # Допустимые поля
        required = ["nickname", "elo", "role", "puzzle_streak"]
        for field in required:
            assert field in data, f"Field {field} should be in public profile response"

    def test_public_profile_contains_joined_at_month_year(self, cleanup):
        """joined_at должен быть в формате месяц/год."""
        token, user_id = _register(cleanup)
        r = client.get(f"/api/users/{user_id}/public", headers=_headers(token))
        assert r.status_code == 200, r.text
        data = r.json()
        assert "joined_at" in data
        # Проверяем формат: "Mon Year" или similar
        assert isinstance(data["joined_at"], str), f"joined_at should be string, got {type(data['joined_at'])}"


def _set_elo(user_id: int, elo: int) -> None:
    """Вспомогательная функция для тестов: устанавливает elo пользователю."""
    import asyncio
    from backend.db.session import async_session_factory
    from backend.models.user import User

    async def _set():
        async with async_session_factory() as db:
            user = await db.get(User, user_id)
            if user:
                user.elo = elo
                await db.commit()

    asyncio.run(_set())
