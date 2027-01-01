"""Тесты регистрации/авторизации (задача 64).

Используют реальную локальную БД (как остальные интеграционные тесты):
каждый тест создаёт пользователя с уникальным логином и подчищает за собой
(refresh_tokens удаляются каскадом по FK ON DELETE CASCADE).
"""

from tests.registration_data import adult, register_and_login
import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.user import User
from backend.models.user_chess_account import UserChessAccount, VERIFICATION_LINKED

client = TestClient(app)

PASSWORD = "Sup3rSecret!"

# Минимальная валидная анкета Q1-Q8 (q2 опционален).
ONBOARDING = {
    "q1": "sometimes",
    "q3": ["family", "online_rating"],
    "q4": "lt1",
    "q5": ["puzzles", "games", "lessons"],
    "q6": "stuck",
    "q8": "internet",
}


def _unique(base: str) -> str:
    return f"{base}_{uuid.uuid4().hex[:8]}"


def set_gigacoins(login: str, amount: int) -> None:
    async def _set():
        async with async_session_factory() as db:
            u = await db.scalar(select(User).where(User.login == login))
            assert u is not None
            u.gigacoins = amount
            await db.commit()

    asyncio.run(_set())


def set_nickname_only(login: str, nickname: str) -> None:
    """Имитирует данные старой версии смены: никнейм новый, логин прежний."""

    async def _set():
        async with async_session_factory() as db:
            u = await db.scalar(select(User).where(User.login == login))
            assert u is not None
            u.nickname = nickname
            await db.commit()

    asyncio.run(_set())


def get_hash_from_db(login: str) -> str:
    async def _get():
        async with async_session_factory() as db:
            u = await db.scalar(select(User).where(User.login == login))
            return u.password_hash

    return asyncio.run(_get())


@pytest.fixture()
def cleanup():
    """Трекает логины и удаляет пользователей после теста."""
    logins: list[str] = []

    def track(login: str) -> str:
        logins.append(login)
        return login

    yield track

    async def _clean():
        if not logins:
            return
        async with async_session_factory() as db:
            await db.execute(delete(User).where(User.login.in_(logins)))
            await db.commit()

    asyncio.run(_clean())


class TestRegister:
    def test_register_ok_and_duplicate(self, cleanup):
        login = cleanup(_unique("user"))
        r = register_and_login(client, {"login": login, "password": PASSWORD})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["user"]["login"] == login
        assert body["user"]["is_admin"] is False
        assert body["access_token"] and body["refresh_token"]
        assert body["token_type"] == "bearer"

        r2 = client.post(
            "/api/auth/register", json=adult({"login": login, "password": PASSWORD})
        )
        assert r2.status_code == 409

    def test_register_short_password(self, cleanup):
        r = client.post(
            "/api/auth/register",
            json=adult({"login": cleanup(_unique("u")), "password": "short"}),
        )
        assert r.status_code == 422

    def test_register_bad_login_chars(self):
        r = client.post(
            "/api/auth/register",
            json=adult({"login": "bad login!", "password": PASSWORD}),
        )
        assert r.status_code == 422

    def test_register_cyrillic_login_rejected(self, cleanup):
        """Кириллица в логине не принимается."""
        r = client.post(
            "/api/auth/register",
            json=adult({"login": "игрокваня", "password": PASSWORD}),
        )
        assert r.status_code == 422
        assert "латинск" in r.json()["detail"][0]["msg"]

    def test_register_special_symbols_login_allowed(self, cleanup):
        """Спецсимволы из безопасного набора принимаются."""
        login = cleanup(f"u.{uuid.uuid4().hex[:8]}@!")
        r = register_and_login(client, {"login": login, "password": PASSWORD})
        assert r.status_code == 200, r.text
        assert r.json()["user"]["login"] == login

    def test_register_unsafe_login_chars_rejected(self):
        """Пробелы, кавычки и национальная пунктуация не принимаются."""
        for bad in ['bad"login', "bad'login", "bad login", "bad«login"]:
            r = client.post(
                "/api/auth/register", json=adult({"login": bad, "password": PASSWORD})
            )
            assert r.status_code == 422, f"{bad!r} -> {r.status_code}"

    def test_register_password_letters_only_rejected(self, cleanup):
        """Пароль без цифр не проходит."""
        r = client.post(
            "/api/auth/register",
            json=adult({"login": cleanup(_unique("u")), "password": "OnlyLetters"}),
        )
        assert r.status_code == 422

    def test_register_password_digits_only_rejected(self, cleanup):
        """Пароль без букв не проходит."""
        r = client.post(
            "/api/auth/register",
            json=adult({"login": cleanup(_unique("u")), "password": "12345678"}),
        )
        assert r.status_code == 422

    def test_password_hashed_bcrypt(self, cleanup):
        login = cleanup(_unique("user"))
        register_and_login(client, {"login": login, "password": PASSWORD})
        stored = get_hash_from_db(login)
        assert stored.startswith("$2b$12$")
        assert PASSWORD not in stored


class TestLogin:
    def _register(self, cleanup):
        login = cleanup(_unique("user"))
        email = f"{login}@test.io"
        r = register_and_login(client, {"login": login, "password": PASSWORD, "email": email})
        assert r.status_code == 200, r.text
        return login, email

    def test_login_by_login(self, cleanup):
        login, _ = self._register(cleanup)
        r = client.post("/api/auth/login", json={"login": login, "password": PASSWORD})
        assert r.status_code == 200, r.text
        assert r.json()["access_token"]

    def test_login_by_email(self, cleanup):
        _, email = self._register(cleanup)
        r = client.post("/api/auth/login", json={"login": email, "password": PASSWORD})
        assert r.status_code == 200, r.text

    def test_login_wrong_password(self, cleanup):
        login, _ = self._register(cleanup)
        r = client.post("/api/auth/login", json={"login": login, "password": "WrongPass1"})
        assert r.status_code == 401

    def test_login_unknown_user(self):
        r = client.post(
            "/api/auth/login", json={"login": _unique("ghost"), "password": PASSWORD}
        )
        assert r.status_code == 401


class TestMeAndTokens:
    def _tokens(self, cleanup):
        login = cleanup(_unique("user"))
        r = register_and_login(client, {"login": login, "password": PASSWORD})
        body = r.json()
        return login, body["access_token"], body["refresh_token"]

    def test_me_with_valid_token(self, cleanup):
        login, access, _ = self._tokens(cleanup)
        r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {access}"})
        assert r.status_code == 200
        assert r.json()["user"]["login"] == login

    def test_new_user_has_learner_role(self, cleanup):
        login, access, _ = self._tokens(cleanup)
        r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {access}"})
        body = r.json()["user"]
        assert body["role"] == "learner"
        assert body["is_admin"] is False
        assert "skill_band" in body

    def test_me_without_token(self):
        assert client.get("/api/auth/me").status_code == 401

    def test_me_with_garbage_token(self):
        r = client.get(
            "/api/auth/me", headers={"Authorization": "Bearer garbage.token.here"}
        )
        assert r.status_code == 401

    def test_refresh_rotation_rejects_old_token(self, cleanup):
        _, _, refresh_tok = self._tokens(cleanup)
        r1 = client.post("/api/auth/refresh", json={"refresh_token": refresh_tok})
        assert r1.status_code == 200, r1.text
        new_refresh = r1.json()["refresh_token"]
        assert new_refresh != refresh_tok

        # старый refresh отозван ротацией
        r2 = client.post("/api/auth/refresh", json={"refresh_token": refresh_tok})
        assert r2.status_code == 401
        # новый работает
        r3 = client.post("/api/auth/refresh", json={"refresh_token": new_refresh})
        assert r3.status_code == 200

    def test_logout_revokes_refresh(self, cleanup):
        _, access, refresh_tok = self._tokens(cleanup)
        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {access}"})
        assert me.status_code == 200
        r = client.post("/api/auth/logout", json={"refresh_token": refresh_tok})
        assert r.status_code == 200
        assert (
            client.post("/api/auth/refresh", json={"refresh_token": refresh_tok}).status_code
            == 401
        )

    def test_logout_invalidates_access_token(self, cleanup):
        """logout отзывает и access-токен: доступ с прежним JWT сразу закрыт."""
        login, access, refresh_tok = self._tokens(cleanup)
        h = {"Authorization": f"Bearer {access}"}
        assert client.get("/api/auth/me", headers=h).status_code == 200
        assert client.get("/api/training/modules", headers=h).status_code == 200

        assert (
            client.post("/api/auth/logout", json={"refresh_token": refresh_tok}).status_code
            == 200
        )

        # Старый access больше не действует ни на один защищённый эндпоинт.
        assert client.get("/api/auth/me", headers=h).status_code == 401
        assert client.get("/api/training/modules", headers=h).status_code == 401

        # Но логин с теми же креденшалами снова работает (новая сессия).
        r = client.post("/api/auth/login", json={"login": login, "password": PASSWORD})
        assert r.status_code == 200
        new_access = r.json()["access_token"]
        assert (
            client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_access}"}).status_code
            == 200
        )

    def test_logout_unknown_refresh_is_ok(self):
        """logout с неизвестным refresh-токеном отвечает 200 (идемпотентно)."""
        r = client.post("/api/auth/logout", json={"refresh_token": "x" * 64})
        assert r.status_code == 200
        assert r.json() == {"ok": True}

    def test_refresh_garbage(self):
        assert (
            client.post("/api/auth/refresh", json={"refresh_token": "x" * 64}).status_code
            == 401
        )


class TestOnboarding:
    def test_persists_rating_columns(self, cleanup):
        login = cleanup(_unique("onb"))
        token = register_and_login(client, {"login": login, "password": PASSWORD}).json()["access_token"]
        r = client.post(
            "/api/auth/onboarding",
            json=ONBOARDING,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200, r.text
        user = r.json()["user"]
        # q1="sometimes" без привязки -> самооценка ограничена 800 (группа 1),
        # шкала самооценки, prior_band сохраняет заявленный уровень (2).
        assert user["rating_estimate"] == 800
        assert user["rating_scale"] == "self_report"
        assert user["prior_band"] == 2
        assert user["onboarding_completed"] is True
        assert user["assessment_completed"] is False

    def test_persists_knows_rules_answer(self, cleanup):
        login = cleanup(_unique("onb_rules"))
        token = register_and_login(client, {"login": login, "password": PASSWORD}).json()["access_token"]
        r = client.post(
            "/api/auth/onboarding",
            json={**ONBOARDING, "knows_rules": "no"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200, r.text
        user = r.json()["user"]
        assert user["onboarding"]["answers"]["knows_rules"] == "no"
        # Новичку без знания правил сразу назначается минимум, тест не нужен.
        assert user["elo"] == 500
        assert user["skill_band"] == 1
        assert user["rating_estimate"] == 500
        assert user["prior_band"] == 1
        assert user["assessment_completed"] is True
        assert user["onboarding"]["placement"] == "minimum"

    def test_answering_rules_yes_after_minimum_unlocks_test(self, cleanup):
        login = cleanup(_unique("onb_rules_retry"))
        token = register_and_login(client, {"login": login, "password": PASSWORD}).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        first = client.post(
            "/api/auth/onboarding",
            json={**ONBOARDING, "knows_rules": "no"},
            headers=headers,
        )
        assert first.status_code == 200, first.text

        second = client.post(
            "/api/auth/onboarding",
            json={**ONBOARDING, "knows_rules": "yes"},
            headers=headers,
        )
        assert second.status_code == 200, second.text
        user = second.json()["user"]
        # Снова доступна диагностика, но начальный рейтинг и корзина сохраняются.
        assert user["assessment_completed"] is False
        assert user["elo"] == 500
        assert user["skill_band"] == 1
        assert user["rating_estimate"] == 800
        assert user["prior_band"] == 2
        assert "placement" not in user["onboarding"]

    def test_shows_linked_account_before_oauth(self, cleanup):
        """Привязанный аккаунт виден в анкете даже без подтверждения владения."""
        login = cleanup(_unique("onb_linked"))
        body = register_and_login(client, {"login": login, "password": PASSWORD}).json()
        token = body["access_token"]
        user_id = body["user"]["id"]

        async def _link():
            async with async_session_factory() as db:
                db.add(
                    UserChessAccount(
                        user_id=user_id,
                        platform="chesscom",
                        username="linked-user",
                        rating_type="rapid",
                        rating=1450,
                        rating_scale="chesscom_rapid",
                        games=120,
                        rating_usable=True,
                        verified=False,
                        verification_status=VERIFICATION_LINKED,
                    )
                )
                await db.commit()

        asyncio.run(_link())
        r = client.post(
            "/api/auth/onboarding",
            json=ONBOARDING,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200, r.text
        payload = r.json()
        assert payload["linked_account"] == {
            "platform": "chesscom",
            "username": "linked-user",
            "rating": 1450,
            "rating_type": "rapid",
            "rating_scale": "chesscom_rapid",
            "verified": False,
            "verification_status": VERIFICATION_LINKED,
        }
        # Анкета хранит привязку для показа, но стартовая оценка по-прежнему
        # из самооценки: неподтверждённый рейтинг её не заменяет.
        assert payload["user"]["onboarding"]["linked_account"]["platform"] == "chesscom"
        assert payload["user"]["rating_estimate"] == 800
        assert payload["user"]["rating_scale"] == "self_report"

    def test_rejects_unknown_knows_rules_answer(self, cleanup):
        login = cleanup(_unique("onb_rules_bad"))
        token = register_and_login(client, {"login": login, "password": PASSWORD}).json()["access_token"]
        r = client.post(
            "/api/auth/onboarding",
            json={**ONBOARDING, "knows_rules": "maybe"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 422


class TestNickname:
    def _register(self, cleanup):
        login = cleanup(_unique("nick"))
        r = register_and_login(client, {"login": login, "password": PASSWORD})
        assert r.status_code == 200, r.text
        body = r.json()
        return login, body["access_token"], body["user"]

    def test_register_sets_nickname_and_initial_price(self, cleanup):
        login, _, user = self._register(cleanup)
        assert user["nickname"] == login
        assert user["nickname_changes"] == 0
        assert user["nickname_change_price"] == 10

    def test_syncs_login_for_legacy_nickname_without_charge(self, cleanup):
        """Никнейм, изменённый старой версией, бесплатно становится логином."""
        login, token, _ = self._register(cleanup)
        set_gigacoins(login, 0)
        new_login = cleanup(_unique("sync"))
        set_nickname_only(login, new_login)

        r = client.patch(
            "/api/auth/nickname",
            json={"nickname": new_login},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["price_paid"] == 0
        assert body["user"]["login"] == new_login
        assert body["user"]["nickname"] == new_login
        assert body["user"]["nickname_changes"] == 0
        assert body["user"]["gigacoins"] == 0

        by_new = client.post(
            "/api/auth/login", json={"login": new_login, "password": PASSWORD}
        )
        assert by_new.status_code == 200, by_new.text
        by_old = client.post(
            "/api/auth/login", json={"login": login, "password": PASSWORD}
        )
        assert by_old.status_code == 401

    def test_each_change_costs_twice_as_much(self, cleanup):
        login, token, _ = self._register(cleanup)
        set_gigacoins(login, 100)
        headers = {"Authorization": f"Bearer {token}"}
        expected = [(10, 20), (20, 40), (40, 80)]

        for index, (price, next_price) in enumerate(expected, start=1):
            nickname = f"login_{uuid.uuid4().hex[:8]}"
            cleanup(nickname)
            r = client.patch(
                "/api/auth/nickname",
                json={"nickname": nickname},
                headers=headers,
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["price_paid"] == price
            assert body["next_price"] == next_price
            assert body["user"]["nickname"] == nickname
            assert body["user"]["nickname_changes"] == index
            assert body["user"]["login"] == nickname
            assert body["user"]["gigacoins"] == 100 - sum(
                paid for paid, _ in expected[:index]
            )
            token = body["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

        # Баланс 30, следующая смена стоит 80.
        r = client.patch(
            "/api/auth/nickname",
            json={"nickname": f"login_{uuid.uuid4().hex[:8]}"},
            headers=headers,
        )
        assert r.status_code == 409
        assert "Недостаточно GigaCoin" in r.json()["detail"]

        # После смены старый логин снова доступен для регистрации.
        old_login = cleanup(_unique("released"))
        old_body = register_and_login(client, {"login": old_login, "password": PASSWORD}).json()
        set_gigacoins(old_login, 10)
        old_token = old_body["access_token"]
        fresh_login = f"new_{uuid.uuid4().hex[:8]}"
        cleanup(fresh_login)
        changed = client.patch(
            "/api/auth/nickname",
            json={"nickname": fresh_login},
            headers={"Authorization": f"Bearer {old_token}"},
        )
        assert changed.status_code == 200
        released = register_and_login(client, {"login": old_login, "password": PASSWORD})
        assert released.status_code == 200, released.text

    def test_login_by_new_login_and_old_login_released(self, cleanup):
        login, token, _ = self._register(cleanup)
        set_gigacoins(login, 10)
        new_login = f"login_{uuid.uuid4().hex[:8]}"
        cleanup(new_login)
        r = client.patch(
            "/api/auth/nickname",
            json={"nickname": new_login},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["user"]["login"] == new_login
        assert body["access_token"] and body["refresh_token"]

        # Вход по новому логину и новому access-токену работает.
        old_login_attempt = client.post(
            "/api/auth/login", json={"login": login, "password": PASSWORD}
        )
        assert old_login_attempt.status_code == 401
        new_login_attempt = client.post(
            "/api/auth/login", json={"login": new_login, "password": PASSWORD}
        )
        assert new_login_attempt.status_code == 200, new_login_attempt.text
        me = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {body['access_token']}"},
        )
        assert me.status_code == 200
        assert me.json()["user"]["login"] == new_login

        # Старый логин освободился для регистрации.
        released = register_and_login(client, {"login": login, "password": PASSWORD})
        assert released.status_code == 200, released.text

    def test_same_nickname_rejected(self, cleanup):
        login, token, _ = self._register(cleanup)
        set_gigacoins(login, 100)
        r = client.patch(
            "/api/auth/nickname",
            json={"nickname": login},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 400

    def test_duplicate_nickname_rejected(self, cleanup):
        first_login, _, _ = self._register(cleanup)
        second_login, second_token, _ = self._register(cleanup)
        set_gigacoins(second_login, 100)
        r = client.patch(
            "/api/auth/nickname",
            json={"nickname": first_login},
            headers={"Authorization": f"Bearer {second_token}"},
        )
        assert r.status_code == 409

    def test_invalid_nickname_rejected(self, cleanup):
        login, token, _ = self._register(cleanup)
        set_gigacoins(login, 100)
        r = client.patch(
            "/api/auth/nickname",
            json={"nickname": "bad<script>"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 422


class TestAdmin:
    def test_admin_only_forbidden_for_regular_user(self, cleanup):
        login = cleanup(_unique("user"))
        body = register_and_login(client, {"login": login, "password": PASSWORD}).json()
        r = client.get(
            "/api/auth/admin-only",
            headers={"Authorization": f"Bearer {body['access_token']}"},
        )
        assert r.status_code == 403

    def test_admin_account_exists_and_can_login(self, cleanup):
        """В CI проверяем подготовленный аккаунт, локально используем свой."""
        import os
        import secrets

        from backend.api_gateway.security import hash_password
        from backend.models.user import ROLE_ADMIN

        if os.environ.get("CI", "").lower() == "true":
            # Логин и пароль задаёт ensure_ci_admin_account в tests/conftest.py.
            credentials = {"login": "admin", "password": "GigaChess2026!"}
        else:
            login = "test_admin_" + uuid.uuid4().hex[:16]
            password = secrets.token_urlsafe(24)

            async def create_admin():
                async with async_session_factory() as db:
                    db.add(User(login=login, role=ROLE_ADMIN, password_hash=hash_password(password)))
                    await db.commit()

            asyncio.run(create_admin())
            cleanup(login)
            credentials = {"login": login, "password": password}

        r = client.post("/api/auth/login", json=credentials)
        assert r.status_code == 200
        assert r.json()["user"]["is_admin"] is True
        assert r.json()["user"]["login"] == credentials["login"]
        access = client.get(
            "/api/auth/admin-only",
            headers={"Authorization": f"Bearer {r.json()['access_token']}"},
        )
        assert access.status_code == 200
        assert access.json()["role"] == ROLE_ADMIN


@pytest.fixture()
def tournament_db(tmp_path, monkeypatch):
    """Отдельная база для полного курса, не трогаем прогресс локальных игроков."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from backend.db.base import Base
    from backend.db.session import get_db
    from backend.services import training_seed

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'cup.db'}", poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def session():
        async with factory() as db:
            yield db

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await training_seed.seed_training()

    monkeypatch.setattr(training_seed, "async_session_factory", factory)
    monkeypatch.setitem(app.dependency_overrides, get_db, session)
    asyncio.run(setup())
    yield factory
    asyncio.run(engine.dispose())


def test_tournament_progress_and_promotion(tournament_db, monkeypatch):
    from types import SimpleNamespace

    import chess

    from backend.api_gateway.routes import game
    from backend.models.training_attempt import TrainingAttempt
    from backend.models.training_lesson import TrainingLesson
    from backend.models.training_module import TrainingModule
    from backend.models.training_task import TrainingTask

    def register():
        reply = register_and_login(client, {
            "login": _unique("cup"), "password": PASSWORD, "elo": 2500,
        })
        assert reply.status_code == 200, reply.text
        assert reply.json()["user"]["elo"] == 500
        return {"Authorization": "Bearer " + reply.json()["access_token"]}

    async def solve(user_id, slugs, *, skip_last=False):
        async with tournament_db() as db:
            tasks = list(await db.scalars(
                select(TrainingTask.id).join(TrainingLesson).join(TrainingModule)
                .where(TrainingModule.slug.in_(slugs)).order_by(TrainingTask.id)
            ))
            assert tasks
            for task_id in (tasks[:-1] if skip_last else tasks):
                db.add(TrainingAttempt(user_id=user_id, task_id=task_id, answer={}, correct=True))
            if skip_last:
                db.add(TrainingAttempt(user_id=user_id, task_id=tasks[0], answer={}, correct=True))
                db.add(TrainingAttempt(user_id=user_id, task_id=tasks[-1], answer={}, correct=False))
            await db.commit()

    path = "/api/band-tournament"
    headers, other = register(), register()
    assert client.get(path).status_code == 401

    def get():
        response = client.get(path, headers=headers)
        assert response.status_code == 200, response.text
        return response.json()

    def post(action, current, expected=200, **extra):
        response = client.post(path + "/" + action, headers=headers,
                               json={"version": current["version"], **extra})
        assert response.status_code == expected, response.text
        return response.json()

    initial = get()
    assert initial["levels"] == [500, 700, 900, 1000]
    assert initial["opponent_elo"] == 500
    post("start", initial, 422, stage=3)
    post("start", initial, 422, elo=1000)
    current = post("start", initial)
    post("start", initial, 409)
    post("move", current, 422, uci="e2e5")
    post("move", current, 422, uci="e2e4", opponent_elo=500)
    monkeypatch.setattr(game, "get_maia3", lambda: None)
    post("move", current, 503, uci="e2e4")
    assert get() == current
    assert client.get(path, headers=other).json() == initial

    # Оставляем весь путь до UCI, подменяем только процесс движка.
    options = []

    class Engine:
        def configure(self, config):
            options.append(config.copy())

        def play(self, board, limit):
            uci = {1: "e7e5", 3: "b8c6", 5: "g8f6"}[len(board.move_stack)]
            return SimpleNamespace(move=chess.Move.from_uci(uci))

    monkeypatch.setattr(game, "get_maia3", Engine)
    uid = client.get("/api/auth/me", headers=headers).json()["user"]["id"]
    peer = client.get("/api/auth/me", headers=other).json()["user"]["id"]
    groups = [["pieces", "king-safety", "tactics"], ["endgames", "openings", "middlegame"], []]
    expected = [500, 700, 900, 1000, 1000, 1200, 1400, 1500, 1500, 1600, 1800, 1900]
    for index in range(12):
        gate = current["final_access"]
        slugs = groups[index // 4]
        assert [m["slug"] for m in gate["modules"]] == slugs
        assert gate["wins"] == index % 4
        if index in (3, 7):
            assert not gate["unlocked"] and gate["completed"] == 0
            post("start", current, 403)
            post("start", current, 422, unlocked=True)
            assert get() == current
            asyncio.run(solve(uid, slugs, skip_last=True))
            if index == 3:
                asyncio.run(solve(peer, slugs))
                peer_status = client.get(path, headers=other).json()["final_access"]
                assert peer_status["completed"] == 3 and not peer_status["unlocked"]
                assert peer_status["wins"] == 0
            assert get()["final_access"]["completed"] == 2
            post("start", current, 403)
            asyncio.run(solve(uid, slugs))
            assert get()["final_access"]["unlocked"]
        elif index == 11:
            assert gate["total"] == 0 and gate["unlocked"]
        else:
            assert not gate["unlocked"]
        if index:
            current = post("start", current)
        if index == 3:
            current = post("resign", current)
            assert current["stage"] == 3 and current["rating"] == 500
            current = post("start", current)
        elo = expected[index]
        assert current["opponent_elo"] == current["levels"][current["stage"]] == elo
        progress = client.get("/api/learning/level-progress", headers=headers).json()
        assert progress["final_access"] == current["final_access"]
        assert progress["tournament"] == {"wins": index % 4, "total": 4, "active": True}
        options.clear()
        for uci in ("e2e4", "f1c4", "d1h5", "h5f7"):
            prev = current
            current = post("move", current, uci=uci)
            if uci == "e2e4":
                assert get() == current
                assert current["moves"] == ["e2e4", "e7e5"]
        assert current["last_level"] == elo
        assert options == [{
            "Elo": elo, "SelfElo": elo, "OppoElo": elo,
            "Temperature": game.elo_to_temperature(elo),
        }] * 3
        post("move", prev, 409, uci="h5f7")
        assert not current["active"]
        assert current["stage"] == (index + 1) % 4
        assert current["band"] == 1 + (index + 1) // 4
        assert current["rating"] == [500, 1000, 1500, 1900][(index + 1) // 4]
        assert current["last_result"] == ("win" if current["stage"] else "promoted")
    assert current["complete"] and current["opponent_elo"] is None
    assert current["final_access"] is None
    me = client.get("/api/auth/me", headers=headers).json()["user"]
    assert (me["elo"], me["skill_band"]) == (1900, 4)
    assert client.get("/api/learning/level-progress", headers=headers).json()["tournament"] == {
        "wins": 0, "total": 0, "active": False,
    }
    post("start", current, 409)
    assert client.get(path, headers=other).json()["rating"] == 500
    history = client.get("/api/rating/history", headers=headers).json()["items"]
    assert [point["rating"] for point in history if point["source"] == "tournament"] == [1000, 1500, 1900]
    stats = client.get("/api/profile/statistics?mode=tournament", headers=headers).json()
    # Сдача до первого хода и повторная отправка хода не создают партий.
    assert stats["games"] == stats["wins"] == stats["records"]["streak"] == 12
    assert stats["records"]["best_bot"] == stats["peak"] == 1900
    assert stats["records"]["fastest_mate"] == 4
    assert stats["analyzed"] == 0 and len(stats["pending"]) == 12
    assert client.get("/api/profile/statistics", headers=other).json()["games"] == 0
    revised = client.post("/api/auth/onboarding", json=ONBOARDING, headers=headers)
    assert revised.status_code == 200
    assert get()["rating"] == 1900


def test_old_final_pauses_until_training_is_complete(tournament_db, monkeypatch):
    """Финал, начатый до обновления, сохраняется до завершения курса."""

    from backend.api_gateway.routes import game
    from backend.models.band_tournament import BandTournament
    from backend.models.training_attempt import TrainingAttempt
    from backend.models.training_lesson import TrainingLesson
    from backend.models.training_module import TrainingModule
    from backend.models.training_task import TrainingTask

    auth = register_and_login(client, {"login": _unique("oldcup"), "password": PASSWORD}).json()
    uid = auth["user"]["id"]
    headers = {"Authorization": "Bearer " + auth["access_token"]}
    path = "/api/band-tournament"
    moves = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"]

    async def prepare():
        async with tournament_db() as db:
            db.add(BandTournament(user_id=uid, stage=3, active=True, version=9, moves=moves))
            modules = {m.slug: m for m in await db.scalars(select(TrainingModule))}
            modules["king-safety"].enabled = False
            lessons = list(await db.scalars(select(TrainingLesson).where(
                TrainingLesson.module_id == modules["pieces"].id)))
            lessons[0].enabled = False
            tasks = list(await db.scalars(select(TrainingTask).where(
                TrainingTask.lesson_id.in_([item.id for item in lessons[1:]]))))
            tasks[0].enabled = False
            for task in tasks[1:]:
                db.add(TrainingAttempt(user_id=uid, task_id=task.id, answer={}, correct=True))
            await db.commit()

    asyncio.run(prepare())
    monkeypatch.setattr(game, "get_maia3", lambda: pytest.fail("Бот вызван до допуска"))
    status = client.get(path, headers=headers).json()
    gate = status["final_access"]
    assert gate["total"] == 2 and gate["completed"] == 1 and not gate["unlocked"]
    for move in ("h5f7", "a2a3"):
        blocked = client.post(path + "/move", headers=headers, json={"version": 9, "uci": move})
        assert blocked.status_code == 403
    assert client.get(path, headers=headers).json() == status
    assert client.get("/api/rating/history", headers=headers).json()["items"] == []

    async def complete():
        async with tournament_db() as db:
            tasks = await db.scalars(select(TrainingTask.id).join(TrainingLesson).join(TrainingModule)
                                     .where(TrainingModule.slug == "tactics"))
            for task in tasks:
                db.add(TrainingAttempt(user_id=uid, task_id=task, answer={}, correct=True))
            await db.commit()

    asyncio.run(complete())
    restored = client.get(path, headers=headers).json()
    assert restored["moves"] == moves and restored["final_access"]["unlocked"]
    win = client.post(path + "/move", headers=headers, json={"version": 9, "uci": "h5f7"})
    assert win.status_code == 200 and win.json()["rating"] == 1000
    assert win.json()["final_access"]["completed"] == 0


def test_tournament_oauth_rating_is_only_an_estimate():
    from fastapi import HTTPException
    from backend.api_gateway.routes.chess_oauth import (
        _login_or_create_from_oauth, _verified_link, apply_trusted_rating_to_user,
    )

    async def verify():
        uid = _unique("cup")
        profile = {
            "platform": "lichess", "username": uid,
            "perfs": {"blitz": {"games": 200, "rating": 2100, "rd": 55}},
        }
        async with async_session_factory() as db:
            with pytest.raises(HTTPException) as exc:
                await _login_or_create_from_oauth(db, "lichess", profile, uid)
            assert exc.value.status_code == 409
            user = User(login=uid, elo=500, skill_band=1, password_hash="disabled")
            db.add(user)
            await db.flush()
            account = await _verified_link(db, user, "lichess", profile, uid)
            apply_trusted_rating_to_user(user, account)
            assert account.rating_trusted
            assert user.rating_estimate == 2100
            assert (user.elo, user.skill_band) == (500, 1)
            user.elo, user.skill_band = 1200, 2
            await db.flush()
            existing, _ = await _login_or_create_from_oauth(db, "lichess", profile, uid)
            assert (existing.elo, existing.skill_band) == (1200, 2)
            await db.rollback()

    asyncio.run(verify())
