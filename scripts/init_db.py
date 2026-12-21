"""Инициализация базы данных (кросс-платформенная: Windows/Linux/macOS).

Применяет все миграции Alembic к БД из DATABASE_URL и при желании
создаёт администратора.

Использование (из корня проекта, с активированным venv):

    python -m scripts.init_db                         # только схема
    python -m scripts.init_db --admin LOGIN PASSWORD  # + админ
    python -m scripts.init_db --check                 # показать текущую ревизию

Без .env используется локальный SQLite (см. .env.example).
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from dotenv import set_key
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_URL_ENV_AT_START = os.environ.get("DATABASE_URL")


def _safe_database_url(url: str) -> str:
    """Показывает адрес базы, скрывая пароль и не печатая исходный URL."""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return "<некорректный DATABASE_URL>"


def _repair_postgres_password(cfg: Config, url: str) -> bool:
    """Локально обновляет сохранённый пароль после отказа PostgreSQL."""
    if not sys.stdin.isatty():
        print(
            "PostgreSQL отклонил пароль. Запусти run.bat из окна PowerShell, "
            "чтобы безопасно обновить пароль локально.",
            file=sys.stderr,
        )
        return False

    password = getpass.getpass("Актуальный пароль PostgreSQL (ввод скрыт): ")
    if not password:
        print("Пароль не введён. Настройки не изменены.", file=sys.stderr)
        return False

    updated_url = make_url(url).set(password=password).render_as_string(hide_password=False)
    if DATABASE_URL_ENV_AT_START is None:
        set_key(BASE_DIR / ".env", "DATABASE_URL", updated_url, quote_mode="always")
        print("Локальный .env обновлён. Повторяю миграции...")
    else:
        print(
            "DATABASE_URL задана переменной среды и перекрывает .env. "
            "Пароль обновится только для этого запуска.",
            file=sys.stderr,
        )

    os.environ["DATABASE_URL"] = updated_url
    from backend.config.settings import settings

    settings.database.url = updated_url
    try:
        command.upgrade(cfg, "head")
    except DBAPIError:
        print(
            "PostgreSQL снова отклонил подключение. Проверь пароль, пользователя и базу.",
            file=sys.stderr,
        )
        return False
    return True


def _alembic_config() -> Config:
    cfg = Config(str(BASE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BASE_DIR / "alembic"))
    return cfg


async def _fetch_revisions(url: str) -> list[str]:
    """Читаем alembic_version напрямую - работает и для aiosqlite, и для asyncpg."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            rows = await conn.execute(text("SELECT version_num FROM alembic_version"))
            return [row[0] for row in rows]
    except Exception:
        return []
    finally:
        await engine.dispose()


def current_revisions() -> list[str]:
    """Текущие ревизии (пусто - таблицы alembic_version нет или она пуста)."""
    from backend.config.settings import settings

    return asyncio.run(_fetch_revisions(settings.database.url))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Создать/обновить схему БД")
    parser.add_argument(
        "--admin",
        nargs=2,
        metavar=("LOGIN", "PASSWORD"),
        help="создать администратора после миграций",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="только показать текущую ревизию и выйти",
    )
    args = parser.parse_args(argv)

    # Гарантируем, что backend.* импортируется из корня проекта.
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    cfg = _alembic_config()
    script = ScriptDirectory.from_config(cfg)
    head = script.get_current_head()

    if args.check:
        current = current_revisions()
        up_to_date = current == [head]
        print(f"Текущая ревизия: {', '.join(current) if current else 'нет данных'}")
        print(f"Head:            {head}")
        print("Схема актуальна." if up_to_date else "Требуется: python -m scripts.init_db")
        return 0 if up_to_date else 1

    from backend.config.settings import settings

    safe_url = _safe_database_url(settings.database.url)
    print(f"База: {safe_url}")
    try:
        command.upgrade(cfg, "head")
    except CommandError as error:
        message = str(error)
        if "Can't locate revision identified by" not in message:
            raise
        current = ", ".join(current_revisions()) or "неизвестно"
        print(
            f"В alembic_version записана ревизия, которой нет в текущей ветке ({current}).\n"
            "Похоже, база мигрировалась на другой ветке проекта. Сделай резервную копию базы, "
            "переключись на нужную ветку либо приведи ревизию к общему предку веток "
            "и повтори запуск.",
            file=sys.stderr,
        )
        return 1
    except DBAPIError as error:
        message = str(error.orig).lower()
        if "password authentication failed" in message:
            if not _repair_postgres_password(cfg, settings.database.url):
                return 1
        else:
            print(
                f"Не удалось подключиться к базе {safe_url}. Проверь доступность БД и настройки .env.",
                file=sys.stderr,
            )
        return 1
    print(f"Схема обновлена до ревизии {head}.")

    # Синхронизируем декларативный курс обучения с БД (идемпотентно):
    # старые уроки/задания, которых больше нет в данных, скрываются,
    # а новые - создаются. Без этого в уже созданной базе оставались бы
    # устаревшие уроки (например, «сделай любой ход фигурой»).
    from backend.services.training_seed import seed_training

    asyncio.run(seed_training())

    if args.admin:
        from scripts.create_admin import create_admin

        login, password = args.admin
        if len(login) < 3 or len(login) > 32:
            print("Ошибка: логин должен быть 3-32 символа", file=sys.stderr)
            return 1
        if len(password) < 8:
            print("Ошибка: пароль минимум 8 символов", file=sys.stderr)
            return 1
        asyncio.run(create_admin(login, password, None, set_password=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
