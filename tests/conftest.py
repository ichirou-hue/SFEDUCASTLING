"""Test-only setup shared by the backend test suite."""

import asyncio
import os

import pytest
from sqlalchemy import select

# Стартовый прогрев Maia3 поднимает настоящий UCI-процесс (torch,
# чекпоинт). Тестам он не нужен и только замедляет прогон.
os.environ.setdefault("MAIA3_PRELOAD", "0")
# Тесты не должны падать на startup-проверке небезопасного JWT-дефолта.
os.environ.setdefault("ALLOW_INSECURE_JWT", "1")


@pytest.fixture(scope="session", autouse=True)
def ensure_ci_admin_account():
    """Seed the admin expected by API tests in the disposable CI database."""
    if os.environ.get("CI", "").lower() != "true":
        return

    from backend.api_gateway.security import hash_password
    from backend.db.session import async_session_factory
    from backend.models.user import ROLE_ADMIN, User

    async def seed_admin():
        async with async_session_factory() as db:
            admin = await db.scalar(select(User).where(User.login == "admin"))
            if admin is None:
                admin = User(login="admin", role=ROLE_ADMIN)
                db.add(admin)
            admin.role = ROLE_ADMIN
            admin.password_hash = hash_password("GigaChess2026!")
            await db.commit()

    asyncio.run(seed_admin())


import pytest as _pytest


@_pytest.fixture(autouse=True)
def reset_guest_usage():
    """Each test gets its own request window, as for independent clients."""
    from backend.api_gateway.rate_limit import limiter, login_throttle, source_throttle
    limiter.reset()
    source_throttle.reset()
    login_throttle.reset()


@pytest.fixture
def vision_db(tmp_path, monkeypatch):
    """Изолированная БД для HTTP-клиента и фонового обработчика из разных циклов."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    from backend.db.session import get_db
    from backend.models.vision_job import VisionJob
    from backend.services import vision_jobs

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.db'}", poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(VisionJob.__table__.create)

    async def session():
        async with sessions() as db:
            yield db

    asyncio.run(create())
    monkeypatch.setattr(vision_jobs, "record_ai_error", lambda **kwargs: None)

    def mount(app):
        monkeypatch.setitem(app.dependency_overrides, get_db, session)
        return sessions

    yield mount
    asyncio.run(engine.dispose())
