"""Доступ к учебным модулям только для зарегистрированных пользователей.

Таска «в модуль можно зайти только зарегистрированным»: эндпоинты
/api/training/* требуют access-токен, гость получает 401.
"""

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.services.training_seed import seed_training

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def seeded_course():
    """Наполняет курс так же, как это делает run.bat и sync_training_course.

    В CI база создаётся с нуля одними миграциями, а ``scripts.sync_training_course``
    запускается уже после pytest. Без сида модулей нет, и проверка «до анкеты
    закрыты все модули» падала на ``assert []``: не правило нарушалось, а
    данных не было. Сид идемпотентный, поэтому в локальной базе он ничего
    не меняет.
    """
    asyncio.run(seed_training())


def _unique(base: str) -> str:
    return f"{base}_{uuid.uuid4().hex[:8]}"


def test_training_modules_requires_auth():
    r = client.get("/api/training/modules")
    assert r.status_code == 401


def test_training_lesson_requires_auth():
    r = client.get("/api/training/lessons/1")
    assert r.status_code == 401


def test_training_task_check_requires_auth():
    r = client.post("/api/training/tasks/1/check", json={"answer": {}})
    assert r.status_code == 401


def test_training_modules_ok_with_token():
    login = _unique("learner")
    reg = client.post(
        "/api/auth/register",
        json={"login": login, "password": "Sup3rSecret!"},
    )
    assert reg.status_code == 201, reg.text
    access = reg.json()["access_token"]
    r = client.get(
        "/api/training/modules",
        headers={"Authorization": f"Bearer {access}"},
    )
    assert r.status_code == 200
    assert "modules" in r.json()


def test_training_modules_are_locked_before_onboarding():
    """Без анкеты закрыты все модули, включая базовые с порогом Elo 0."""
    login = _unique("noonboarding")
    reg = client.post(
        "/api/auth/register",
        json={"login": login, "password": "Sup3rSecret!"},
    )
    assert reg.status_code == 201, reg.text
    access = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {access}"}

    modules = client.get("/api/training/modules", headers=headers).json()["modules"]
    assert modules
    assert all(module["locked"] for module in modules)

    r = client.get("/api/training/modules/pieces", headers=headers)
    assert r.status_code == 403, r.text
    assert "анкеты" in r.json()["detail"]


def test_progress_streak_ignores_registration_and_gigacoins():
    """Серия дней в ответе API - правило курса, а не дни визитов.

    Регистрация начисляет GigaCoin и создаёт событие активности, но занятием
    не является: /api/training/progress не должен подменять серию счётчиком
    GigaCoin (иначе новичок видит «1 день» без единого задания).
    """
    login = _unique("streakonly")
    reg = client.post(
        "/api/auth/register",
        json={"login": login, "password": "Sup3rSecret!"},
    )
    assert reg.status_code == 201, reg.text
    access = reg.json()["access_token"]
    r = client.get(
        "/api/training/progress",
        headers={"Authorization": f"Bearer {access}"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["streak"] == 0