"""Тесты регистрации/авторизации (задача 64).

Используют реальную локальную БД (как остальные интеграционные тесты):
каждый тест создаёт пользователя с уникальным логином и подчищает за собой
(refresh_tokens удаляются каскадом по FK ON DELETE CASCADE).
"""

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
    "q7": "age10_16",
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
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["user"]["login"] == login
        assert body["user"]["is_admin"] is False
        assert body["access_token"] and body["refresh_token"]
        assert body["token_type"] == "bearer"

        r2 = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r2.status_code == 409

    def test_register_short_password(self, cleanup):
        r = client.post(
            "/api/auth/register",
            json={"login": cleanup(_unique("u")), "password": "short"},
        )
        assert r.status_code == 422

    def test_register_bad_login_chars(self):
        r = client.post(
            "/api/auth/register",
            json={"login": "bad login!", "password": PASSWORD},
        )
        assert r.status_code == 422

    def test_register_cyrillic_login_rejected(self, cleanup):
        """Кириллица в логине не принимается."""
        r = client.post(
            "/api/auth/register",
            json={"login": "игрокваня", "password": PASSWORD},
        )
        assert r.status_code == 422
        assert "латинск" in r.json()["detail"][0]["msg"]

    def test_register_special_symbols_login_allowed(self, cleanup):
        """Спецсимволы из безопасного набора принимаются."""
        login = cleanup(f"u.{uuid.uuid4().hex[:8]}@!")
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
        assert r.json()["user"]["login"] == login

    def test_register_unsafe_login_chars_rejected(self):
        """Пробелы, кавычки и национальная пунктуация не принимаются."""
        for bad in ['bad"login', "bad'login", "bad login", "bad«login"]:
            r = client.post(
                "/api/auth/register", json={"login": bad, "password": PASSWORD}
            )
            assert r.status_code == 422, f"{bad!r} -> {r.status_code}"

    def test_register_password_letters_only_rejected(self, cleanup):
        """Пароль без цифр не проходит."""
        r = client.post(
            "/api/auth/register",
            json={"login": cleanup(_unique("u")), "password": "OnlyLetters"},
        )
        assert r.status_code == 422

    def test_register_password_digits_only_rejected(self, cleanup):
        """Пароль без букв не проходит."""
        r = client.post(
            "/api/auth/register",
            json={"login": cleanup(_unique("u")), "password": "12345678"},
        )
        assert r.status_code == 422

    def test_password_hashed_bcrypt(self, cleanup):
        login = cleanup(_unique("user"))
        client.post("/api/auth/register", json={"login": login, "password": PASSWORD})
        stored = get_hash_from_db(login)
        assert stored.startswith("$2b$12$")
        assert PASSWORD not in stored


class TestLogin:
    def _register(self, cleanup):
        login = cleanup(_unique("user"))
        email = f"{login}@test.io"
        r = client.post(
            "/api/auth/register",
            json={"login": login, "password": PASSWORD, "email": email},
        )
        assert r.status_code == 201, r.text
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
        r = client.post("/api/auth/register", json={"login": login, "password": PASSWORD})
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
        token = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()["access_token"]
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
        token = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()["access_token"]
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
        token = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()["access_token"]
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
        # Минимум снят: оценка снова считается непройденной, колонки очищены.
        assert user["assessment_completed"] is False
        assert user["elo"] is None
        assert user["skill_band"] is None
        assert user["rating_estimate"] == 800
        assert user["prior_band"] == 2
        assert "placement" not in user["onboarding"]

    def test_shows_linked_account_before_oauth(self, cleanup):
        """Привязанный аккаунт виден в анкете даже без подтверждения владения."""
        login = cleanup(_unique("onb_linked"))
        body = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()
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
        token = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()["access_token"]
        r = client.post(
            "/api/auth/onboarding",
            json={**ONBOARDING, "knows_rules": "maybe"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 422


class TestNickname:
    def _register(self, cleanup):
        login = cleanup(_unique("nick"))
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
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
        old_body = client.post(
            "/api/auth/register", json={"login": old_login, "password": PASSWORD}
        ).json()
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
        released = client.post(
            "/api/auth/register", json={"login": old_login, "password": PASSWORD}
        )
        assert released.status_code == 201, released.text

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
        released = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert released.status_code == 201, released.text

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
        body = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()
        r = client.get(
            "/api/auth/admin-only",
            headers={"Authorization": f"Bearer {body['access_token']}"},
        )
        assert r.status_code == 403

    def test_admin_account_exists_and_can_login(self):
        """Аккаунт admin существует (создан скриптом) и входит с правами админа."""
        r = client.post(
            "/api/auth/login", json={"login": "admin", "password": "GigaChess2026!"}
        )
        assert r.status_code == 200
        assert r.json()["user"]["is_admin"] is True
