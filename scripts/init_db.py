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
import ast
import asyncio
import getpass
import os
import sqlite3
import subprocess
import sys
from datetime import datetime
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

# Пустые merge-ревизии, которые когда-то были в других ветках и потом исчезли
# при перестройке истории. Такая ревизия не меняет схему, поэтому её можно
# безопасно заменить родителями — тогда база, мигрированная на старой ветке,
# сама догонит текущую.
LEGACY_MERGE_REVISIONS: dict[str, tuple[str, ...]] = {
    "d5d6b8fe58a5": ("692b7c88708e", "dd44ee55ff66"),
    "11aa22bb33cc": ("ee77ff88aa99", "ff88aa99bb00"),
}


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


async def _replace_revisions(url: str, obsolete: list[str], replacements: list[str]) -> None:
    """Заменяет устаревшие ревизии в alembic_version их известными предками."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            for revision in obsolete:
                await conn.execute(
                    text("DELETE FROM alembic_version WHERE version_num = :rev"),
                    {"rev": revision},
                )
            result = await conn.execute(text("SELECT version_num FROM alembic_version"))
            existing = {row[0] for row in result}
            for revision in replacements:
                if revision in existing:
                    continue
                await conn.execute(
                    text("INSERT INTO alembic_version (version_num) VALUES (:rev)"),
                    {"rev": revision},
                )
    finally:
        await engine.dispose()


def _parse_migration_source(source: str) -> tuple[str, tuple[str, ...], bool] | None:
    """Разбирает исходник миграции: (revision, родители, upgrade/downgrade пустые)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    revision: str | None = None
    down_revision = None
    branch_labels = None
    depends_on = None
    functions: dict[str, ast.FunctionDef] = {}
    fields = {"revision", "down_revision", "branch_labels", "depends_on"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [target for target in node.targets if isinstance(target, ast.Name) and target.id in fields]
            if not targets:
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                return None
            for target in targets:
                if target.id == "revision":
                    revision = value
                elif target.id == "down_revision":
                    down_revision = value
                elif target.id == "branch_labels":
                    branch_labels = value
                else:
                    depends_on = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if node.target.id not in fields:
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                return None
            if node.target.id == "revision":
                revision = value
            elif node.target.id == "down_revision":
                down_revision = value
            elif node.target.id == "branch_labels":
                branch_labels = value
            else:
                depends_on = value
        elif isinstance(node, ast.FunctionDef) and node.name in {"upgrade", "downgrade"}:
            functions[node.name] = node

    if not isinstance(revision, str) or branch_labels is not None or depends_on is not None:
        return None
    if isinstance(down_revision, str):
        parents = (down_revision,)
    elif isinstance(down_revision, (tuple, list)) and all(isinstance(item, str) for item in down_revision):
        parents = tuple(down_revision)
    else:
        return None

    for name in ("upgrade", "downgrade"):
        node = functions.get(name)
        if node is None:
            return None
        for statement in node.body:
            if isinstance(statement, ast.Pass):
                continue
            if (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                continue
            return None

    return revision, parents, True


def _git_run(args: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return None


def _find_migration_source_in_git(revision: str) -> str | None:
    """Ищет исходник миграции с данным revision в объектах git (старые ветки)."""
    toplevel = _git_run(["rev-parse", "--show-toplevel"], BASE_DIR, 15)
    if toplevel is None or toplevel.returncode != 0:
        return None
    repo_root = Path(toplevel.stdout.strip()).resolve()
    try:
        migrations_prefix = (BASE_DIR / "alembic" / "versions").resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return None

    listed = _git_run(["rev-list", "--all", "--objects"], repo_root, 30)
    if listed is None or listed.returncode != 0:
        return None

    prefix = f"{migrations_prefix}/"
    for line in listed.stdout.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        sha, path = parts
        name = Path(path).name
        if not (path.startswith(prefix) and name.endswith(".py") and revision in name):
            continue
        content = _git_run(["cat-file", "-p", sha], repo_root, 15)
        if content is None or content.returncode != 0:
            continue
        parsed = _parse_migration_source(content.stdout)
        if parsed is not None and parsed[0] == revision:
            return content.stdout
    return None


def _known_revisions(script: ScriptDirectory) -> set[str]:
    """Ревизии, достижимые от текущей головы (без файлов посторонних веток)."""
    try:
        head = script.get_current_head()
    except Exception:
        return {item.revision for item in script.walk_revisions()}
    reachable: set[str] = set()
    stack = [head]
    while stack:
        revision = stack.pop()
        if revision in reachable:
            continue
        reachable.add(revision)
        item = script.get_revision(revision)
        if item is None:
            continue
        down = item.down_revision
        if isinstance(down, str):
            stack.append(down)
        elif isinstance(down, (tuple, list)):
            stack.extend(down)
    return reachable


def _legacy_parents(revision: str) -> tuple[str, ...] | None:
    """Родители исчезнувшей пустой merge-ревизии либо None."""
    if revision in LEGACY_MERGE_REVISIONS:
        parents = LEGACY_MERGE_REVISIONS[revision]
        return parents if len(parents) > 1 else None
    source = _find_migration_source_in_git(revision)
    if source is None:
        return None
    parsed = _parse_migration_source(source)
    if parsed is None:
        return None
    found, parents, is_noop = parsed
    if found != revision or not is_noop or len(parents) < 2:
        return None
    return parents


def _expand_legacy_revision(
    revision: str,
    known: set[str],
    seen: frozenset[str] = frozenset(),
) -> list[str] | None:
    """Раскручивает устаревшую ревизию до набора известных ревизий."""
    if revision in known:
        return [revision]
    if revision in seen:
        return None
    parents = _legacy_parents(revision)
    if not parents:
        return None
    expanded: list[str] = []
    for parent in parents:
        branch = _expand_legacy_revision(parent, known, seen | {revision})
        if branch is None:
            return None
        for item in branch:
            if item not in expanded:
                expanded.append(item)
    return expanded


def _drop_ancestors(script: ScriptDirectory, revisions: list[str]) -> list[str]:
    """Убирает ревизии, которые являются предками других в том же списке."""
    if len(revisions) < 2:
        return revisions
    down_map: dict[str, tuple[str, ...]] = {}
    for item in script.walk_revisions():
        down = item.down_revision
        if isinstance(down, str):
            down_map[item.revision] = (down,)
        elif isinstance(down, (tuple, list)):
            down_map[item.revision] = tuple(down)

    def ancestors_of(revision: str) -> set[str]:
        result: set[str] = set()
        stack = list(down_map.get(revision, ()))
        while stack:
            current = stack.pop()
            if current in result:
                continue
            result.add(current)
            stack.extend(down_map.get(current, ()))
        return result

    redundant: set[str] = set()
    for revision in revisions:
        redundant.update(ancestors_of(revision))
    return [revision for revision in revisions if revision not in redundant]


def _backup_sqlite(url: str) -> Path | None:
    """Делает консистентную резервную копию SQLite перед правкой alembic_version."""
    try:
        parsed = make_url(url)
    except Exception:
        return None
    if parsed.get_backend_name() != "sqlite":
        return None
    database = parsed.database
    if not database or database == ":memory:":
        return None
    path = Path(database).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.bak-alembic-{stamp}")
    suffix = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.bak-alembic-{stamp}-{suffix}")
        suffix += 1
    source = sqlite3.connect(str(path))
    try:
        destination = sqlite3.connect(str(backup))
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()
    return backup


def _recover_stale_revision(script: ScriptDirectory, url: str) -> bool:
    """Чинит alembic_version с исчезнувшей merge-ревизией; True, если помогло."""
    known = _known_revisions(script)
    current = asyncio.run(_fetch_revisions(url))
    unknown = [revision for revision in current if revision not in known]
    if not unknown:
        print(
            "В alembic_version нет неизвестных ревизий — автоматически чинить нечего "
            "(возможно, сломана цепочка down_revision в файлах миграций).",
            file=sys.stderr,
        )
        return False

    mapping: dict[str, list[str]] = {}
    discovered: list[str] = []
    for revision in unknown:
        expanded = _expand_legacy_revision(revision, known)
        if expanded is None:
            print(
                f"Ревизия {revision} отсутствует в текущей ветке и не является пустой "
                "merge-ревизией (или её родителей нет в текущей истории) — "
                "автоматически восстановить базу нельзя.",
                file=sys.stderr,
            )
            return False
        mapping[revision] = _drop_ancestors(script, expanded) or expanded
        for item in expanded:
            if item not in discovered:
                discovered.append(item)

    # Учитываем ревизии, которые уже есть в alembic_version: если устаревшая
    # merge-ревизия раскрутилась в предка существующей ревизии, добавлять её
    # не нужно — иначе Alembic получит пересекающиеся ревизии.
    existing_known = [revision for revision in current if revision in known]
    combined: list[str] = []
    for revision in [*existing_known, *discovered]:
        if revision not in combined:
            combined.append(revision)
    final_revisions = _drop_ancestors(script, combined)
    removed_known = [revision for revision in existing_known if revision not in final_revisions]
    added = [revision for revision in final_revisions if revision not in existing_known]
    obsolete = [*unknown, *removed_known]

    backup = _backup_sqlite(url)
    if backup is not None:
        print(f"Резервная копия базы: {backup}")

    asyncio.run(_replace_revisions(url, obsolete, added))
    details = "; ".join(f"{old} → {', '.join(parents)}" for old, parents in mapping.items())
    print(f"Устаревшие ревизии заменены на родителей: {details}")
    if removed_known:
        print(f"Убраны ревизии-предки: {', '.join(removed_known)}")
    if final_revisions:
        print(f"Ревизии в alembic_version: {', '.join(final_revisions)}")
    return True


def _handle_dbapi_error(cfg: Config, url: str, safe_url: str, error: DBAPIError) -> None:
    orig = getattr(error, "orig", error)
    message = str(orig).lower()
    if "password authentication failed" in message:
        _repair_postgres_password(cfg, url)
        return
    print(
        f"Не удалось подключиться к базе {safe_url}. Проверь доступность БД и настройки .env.",
        file=sys.stderr,
    )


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
        known = _known_revisions(script)
        stale = [revision for revision in current if revision not in known]
        up_to_date = current == [head]
        print(f"Текущая ревизия: {', '.join(current) if current else 'нет данных'}")
        print(f"Head:            {head}")
        if stale:
            print(
                f"В alembic_version записана устаревшая ревизия: {', '.join(stale)}. "
                "Запусти python -m scripts.init_db — пустые merge-ревизии восстанавливаются автоматически."
            )
            return 1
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
        try:
            recovered = _recover_stale_revision(script, settings.database.url)
        except (OSError, sqlite3.Error, DBAPIError) as recovery_error:
            print(
                f"Автоматически восстановить схему не удалось: {recovery_error}",
                file=sys.stderr,
            )
            return 1
        if not recovered:
            current = ", ".join(current_revisions()) or "неизвестно"
            print(
                f"Автоматически восстановить схему не удалось (текущая ревизия в alembic_version: {current}).\n"
                "Сделай резервную копию базы, переключись на нужную ветку либо приведи ревизию "
                "к общему предку веток и повтори запуск.",
                file=sys.stderr,
            )
            return 1
        try:
            command.upgrade(cfg, "head")
        except CommandError as retry_error:
            print(
                f"Миграции не применились после восстановления ревизии: {retry_error}",
                file=sys.stderr,
            )
            return 1
        except DBAPIError as retry_error:
            _handle_dbapi_error(cfg, settings.database.url, safe_url, retry_error)
            return 1
    except DBAPIError as error:
        _handle_dbapi_error(cfg, settings.database.url, safe_url, error)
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
