"""Обзор базы данных проекта для администратора.

GET /api/admin/database

Возвращает снимок хранилища: точное число строк по таблицам (с разбивкой
по смысловым группам), размер БД, содержимое JSON-справочников (паззлы,
дебюты), динамику ключевых таблиц за 30 дней и проверки целостности.

Только чтение агрегатов: тексты чата, хеши паролей и токены не отдаются.
Доступ только для роли admin.
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import exists, extract, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway import state
from backend.api_gateway.dependecies import require_roles
from backend.db.session import get_db
from backend.models.admin_document import AdminDocument
from backend.models.ai_error import AiErrorEvent
from backend.models.audit_event import AuditEvent
from backend.models.chat_message import ChatMessage
from backend.models.dataset_move import DatasetMove
from backend.models.game import Game, GameMove
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.level_test import LevelTest
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_review import TrainingReview
from backend.models.training_task import TrainingTask
from backend.models.user import AuthSession, RefreshToken, User
from backend.models.user_activity_day import UserActivityDay
from backend.models.user_chess_account import (
    ChessAccountVerification,
    UserChessAccount,
)
from backend.models.user_cosmetic import UserCosmetic
from backend.models.user_theme_difficulty import UserThemeDifficulty

router = APIRouter(prefix="/api/admin", tags=["admin"])

# Группы таблиц: ключ, заголовок, пояснение и состав.
_GROUP_DEFS = (
    (
        "content",
        "Контент и справочники",
        "Учебный курс и загруженные документы.",
    ),
    (
        "activity",
        "Пользователи и активность",
        "Аккаунты, партии, попытки заданий и собранные данные.",
    ),
    (
        "service",
        "Служебное и безопасность",
        "Сессии, журналы, ошибки ИИ и привязка внешних аккаунтов.",
    ),
)

# (ключ таблицы, русская подпись, ORM-таблица, колонка времени последней записи)
_TABLE_SPECS: tuple[tuple[str, str, Any, Any | None], ...] = (
    # Контент и справочники
    ("training_modules", "Учебные модули", TrainingModule.__table__, None),
    ("training_lessons", "Уроки курса", TrainingLesson.__table__, None),
    ("training_tasks", "Учебные задачи", TrainingTask.__table__, None),
    ("admin_documents", "Внутренние документы", AdminDocument.__table__, AdminDocument.created_at),
    # Пользователи и активность
    ("users", "Пользователи", User.__table__, User.created_at),
    (
        "user_chess_accounts",
        "Привязанные шахматные аккаунты",
        UserChessAccount.__table__,
        UserChessAccount.updated_at,
    ),
    ("user_activity_days", "Дни активности", UserActivityDay.__table__, UserActivityDay.created_at),
    ("user_theme_difficulties", "Сложности по темам", UserThemeDifficulty.__table__, UserThemeDifficulty.updated_at),
    ("user_cosmetics", "Купленная косметика", UserCosmetic.__table__, UserCosmetic.purchased_at),
    ("games", "Партии", Game.__table__, Game.created_at),
    ("game_moves", "Ходы в партиях", GameMove.__table__, GameMove.created_at),
    ("puzzle_attempts", "Попытки паззлов", PuzzleAttempt.__table__, PuzzleAttempt.created_at),
    ("training_attempts", "Попытки учебных задач", TrainingAttempt.__table__, TrainingAttempt.created_at),
    ("training_reviews", "Интервальные повторы", TrainingReview.__table__, TrainingReview.updated_at),
    ("level_tests", "Тесты уровня", LevelTest.__table__, LevelTest.created_at),
    ("chat_messages", "Сообщения чата", ChatMessage.__table__, ChatMessage.created_at),
    ("dataset_moves", "Ходы в датасете", DatasetMove.__table__, DatasetMove.timestamp),
    ("gigacoin_events", "Начисления гигакоинов", GigacoinEvent.__table__, GigacoinEvent.created_at),
    # Служебное и безопасность
    ("auth_sessions", "Сессии входа", AuthSession.__table__, AuthSession.last_activity_at),
    ("refresh_tokens", "Refresh-токены", RefreshToken.__table__, RefreshToken.created_at),
    (
        "chess_account_verifications",
        "Проверки владения аккаунтами",
        ChessAccountVerification.__table__,
        ChessAccountVerification.started_at,
    ),
    ("audit_events", "Журнал действий", AuditEvent.__table__, AuditEvent.created_at),
    ("ai_error_events", "Ошибки ИИ-модулей", AiErrorEvent.__table__, AiErrorEvent.created_at),
)

_GROUP_TABLES = {
    "content": ("training_modules", "training_lessons", "training_tasks", "admin_documents"),
    "activity": (
        "users",
        "user_chess_accounts",
        "user_activity_days",
        "user_theme_difficulties",
        "user_cosmetics",
        "games",
        "game_moves",
        "puzzle_attempts",
        "training_attempts",
        "training_reviews",
        "level_tests",
        "chat_messages",
        "dataset_moves",
        "gigacoin_events",
    ),
    "service": (
        "auth_sessions",
        "refresh_tokens",
        "chess_account_verifications",
        "audit_events",
        "ai_error_events",
    ),
}

_ROLE_LABELS = {
    "admin": "Администраторы",
    "learner": "Ученики",
    "guest": "Гости",
}

_TASK_TYPE_LABELS = {
    "select_squares": "Выбор клеток",
    "make_move": "Сделать ход",
    "choose_option": "Выбор варианта",
}


def _iso(value: Any) -> str | None:
    """Приводит datetime/строку из БД к UTC ISO; неподходящее значение - None."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, time.min)
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _engine_label(engine: str | None) -> str:
    key = str(engine or "").strip().lower()
    if key in {"maia3", "maia", "maia-3"}:
        return "Против Maia3"
    if key in {"stockfish", "stockfish16", "stockfish17", "stockfish18"}:
        return "Против Stockfish"
    if key == "pvp":
        return "PvP — игрок против игрока"
    if not key:
        return "Не указан"
    return f"Другой движок: {key[:48]}"


def _file_size(path: str | None) -> int | None:
    if not path:
        return None
    try:
        return os.path.getsize(path) if os.path.exists(path) else None
    except OSError:
        return None


async def _storage_info(db: AsyncSession) -> dict[str, Any]:
    """Движок БД и её размер (SQLite-файл или pg_database_size)."""
    engine_name = "sqlite"
    size_bytes: int | None = None
    note = ""
    try:
        bind = db.get_bind()  # type: ignore[attr-defined]
        dialect = getattr(getattr(bind, "dialect", None), "name", "sqlite")
        engine_name = dialect
        if dialect == "postgresql":
            size_bytes = int(await db.scalar(text("SELECT pg_database_size(current_database())")) or 0)
        elif dialect == "sqlite":
            database = getattr(getattr(bind, "url", None), "database", None)
            if database and database != ":memory:":
                size_bytes = _file_size(database)
            else:
                note = "База в памяти"
    except Exception:
        # Тестовые/нестандартные сессии без bind: показываем движок без размера.
        note = "Размер недоступен"
    return {"engine": engine_name, "size_bytes": size_bytes, "note": note}


async def _postgres_table_sizes(db: AsyncSession) -> dict[str, dict[str, int]]:
    """Размеры таблиц и индексов в текущей схеме PostgreSQL (только при PG)."""
    result = await db.execute(text(
        """
        SELECT c.relname,
               pg_relation_size(c.oid) AS table_bytes,
               pg_indexes_size(c.oid) AS index_bytes,
               pg_total_relation_size(c.oid) AS total_bytes
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'p')
          AND n.nspname = current_schema()
        """
    ))
    sizes: dict[str, dict[str, int]] = {}
    for name, table_bytes, index_bytes, total_bytes in result:
        sizes[str(name)] = {
            "size_bytes": int(table_bytes or 0),
            "index_bytes": int(index_bytes or 0),
            "total_bytes": int(total_bytes or 0),
        }
    return sizes


async def _postgres_overview(db: AsyncSession) -> dict[str, Any] | None:
    """PostgreSQL-метрики для панели БД (None на других движках и при сбое)."""
    try:
        bind = db.get_bind()  # type: ignore[attr-defined]
        dialect = getattr(getattr(bind, "dialect", None), "name", "")
    except Exception:
        return None
    if dialect != "postgresql":
        return None
    try:
        version = await db.scalar(text("SHOW server_version"))
        database = await db.scalar(text("SELECT current_database()"))
        started_at = await db.scalar(text("SELECT pg_postmaster_start_time()"))
        raw_max = await db.scalar(text("SHOW max_connections"))
        try:
            max_connections: int | None = int(str(raw_max))
        except (TypeError, ValueError):
            max_connections = None
        connections = await db.scalar(text(
            """
            SELECT count(*)
            FROM pg_stat_activity
            WHERE datname = current_database() AND pid <> pg_backend_pid()
            """
        ))
        dead_tuples = await db.scalar(text(
            "SELECT COALESCE(sum(n_dead_tup), 0) FROM pg_stat_user_tables"
        ))
        sizes = await _postgres_table_sizes(db)
    except Exception:
        # Статистика PostgreSQL - вспомогательная: сбой прав/версии не должен
        # ломать всю панель «База данных».
        return None
    table_bytes = sum(item["size_bytes"] for item in sizes.values())
    index_bytes = sum(item["index_bytes"] for item in sizes.values())
    return {
        "version": str(version) if version else None,
        "database": str(database) if database else None,
        "started_at": _iso(started_at),
        "connections": int(connections or 0),
        "max_connections": max_connections,
        "table_bytes": table_bytes,
        "index_bytes": index_bytes,
        "dead_tuples": int(dead_tuples or 0),
        "tables": sizes,
    }


def _catalog() -> list[dict[str, Any]]:
    """Справочники, которые живут в JSON-файлах, а не в таблицах БД."""
    puzzle_base = state.puzzle_base or {}
    puzzles = puzzle_base.get("puzzles", []) if isinstance(puzzle_base, dict) else []
    knowledge_base = state.knowledge_base or {}
    openings = knowledge_base.get("openings", []) if isinstance(knowledge_base, dict) else []
    return [
        {
            "key": "puzzles",
            "label": "Паззлы (тактика)",
            "count": len(puzzles),
            "loaded": bool(puzzle_base),
            "size_bytes": _file_size(getattr(state, "PUZZLES_PATH", None)),
            "storage": "json",
            "hint": "Загружаются из JSON-файла при старте сервера и не хранятся в таблицах БД.",
        },
        {
            "key": "openings",
            "label": "Дебюты",
            "count": len(openings),
            "loaded": bool(knowledge_base),
            "size_bytes": _file_size(getattr(state, "KNOWLEDGE_PATH", None)),
            "storage": "json",
            "hint": "База знаний дебютов в JSON; используется для определения дебюта и теории.",
        },
    ]


async def _breakdown(db: AsyncSession, column: Any, labels: dict[str, str] | None = None) -> list[dict[str, Any]]:
    rows = await db.execute(select(column, func.count()).group_by(column))
    items = []
    for key, count in rows:
        raw = str(key or "")
        items.append({
            "key": raw,
            "label": (labels or {}).get(raw.lower(), raw or "Не указано"),
            "count": int(count or 0),
        })
    items.sort(key=lambda item: (-item["count"], item["label"]))
    return items


async def _dynamics(db: AsyncSession, today: date, days: int) -> dict[str, Any]:
    """Посуточная динамика ключевых таблиц (SQLite и PostgreSQL)."""
    start_date = today - timedelta(days=days - 1)
    dates = [start_date + timedelta(days=offset) for offset in range(days)]
    since = datetime.combine(start_date, time.min)
    metrics_def = (
        ("new_users", "Новые пользователи", User.created_at),
        ("games", "Сохранённые партии", Game.created_at),
        ("puzzle_attempts", "Попытки паззлов", PuzzleAttempt.created_at),
        ("training_attempts", "Попытки учебных задач", TrainingAttempt.created_at),
        ("dataset_moves", "Ходы в датасете", DatasetMove.timestamp),
    )
    metrics = []
    for key, label, column in metrics_def:
        year = extract("year", column)
        month = extract("month", column)
        day = extract("day", column)
        rows = await db.execute(
            select(year, month, day, func.count())
            .where(column >= since)
            .group_by(year, month, day)
        )
        by_day: dict[date, int] = {}
        for y, m, d, count in rows:
            by_day[date(int(y), int(m), int(d))] = int(count or 0)
        values = [by_day.get(day_value, 0) for day_value in dates]
        metrics.append({
            "key": key,
            "label": label,
            "total": sum(values),
            "values": values,
        })
    return {
        "from": start_date.isoformat(),
        "to": today.isoformat(),
        "days": days,
        "dates": [value.isoformat() for value in dates],
        "metrics": metrics,
    }


async def build_admin_database_overview(
    db: AsyncSession,
    *,
    days: int = 30,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Снимок БД для вкладки «База данных» админки."""
    if not 7 <= days <= 90:
        raise ValueError("days должен быть от 7 до 90")
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    today = current.astimezone(UTC).date()

    storage = await _storage_info(db)
    postgres = await _postgres_overview(db) if storage.get("engine") == "postgresql" else None
    table_sizes = (postgres or {}).get("tables") or {}
    if postgres is not None:
        # Размеры таблиц уже разложены по группам ниже - второй копией не шлём.
        postgres = {key: value for key, value in postgres.items() if key != "tables"}

    tables: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for key, label, table, timestamp_column in _TABLE_SPECS:
        count = int(await db.scalar(select(func.count()).select_from(table)) or 0)
        last_record_at = None
        if timestamp_column is not None:
            last_value = await db.scalar(select(func.max(timestamp_column)))
            last_record_at = _iso(last_value)
        size_info = table_sizes.get(table.name)
        tables[key] = {
            "key": key,
            "label": label,
            "table": table.name,
            "count": count,
            "last_record_at": last_record_at,
            "size_bytes": size_info["size_bytes"] if size_info else None,
            "index_size_bytes": size_info["index_bytes"] if size_info else None,
        }
        total_rows += count

    groups = []
    for group_key, title, description in _GROUP_DEFS:
        groups.append({
            "key": group_key,
            "title": title,
            "description": description,
            "tables": [tables[key] for key in _GROUP_TABLES[group_key]],
        })

    catalog = _catalog()
    puzzles_count = next(item["count"] for item in catalog if item["key"] == "puzzles")
    openings_count = next(item["count"] for item in catalog if item["key"] == "openings")

    users_by_role = await _breakdown(db, User.role, _ROLE_LABELS)
    games_by_engine = await _breakdown(db, Game.engine, None)
    for item in games_by_engine:
        item["label"] = _engine_label(item["key"])
    tasks_by_type = await _breakdown(db, TrainingTask.task_type, _TASK_TYPE_LABELS)

    tasks_without_attempts = int(await db.scalar(
        select(func.count(TrainingTask.id)).where(
            ~exists(select(TrainingAttempt.id).where(TrainingAttempt.task_id == TrainingTask.id))
        )
    ) or 0)
    games_without_moves = int(await db.scalar(
        select(func.count(Game.id)).where(
            ~exists(select(GameMove.id).where(GameMove.game_id == Game.id))
        )
    ) or 0)
    disabled_tasks = int(await db.scalar(
        select(func.count(TrainingTask.id)).where(TrainingTask.enabled.is_(False))
    ) or 0)
    dataset_count = tables["dataset_moves"]["count"]

    checks = [
        {
            "key": "dataset_moves",
            "label": "Датасет ходов",
            "value": dataset_count,
            "severity": "ok" if dataset_count > 0 else "warn",
            "hint": (
                "Ходы игроков с оценкой Stockfish собираются для ML-датасета."
                if dataset_count > 0
                else "Датасет пуст: пока ни один ход не сохранён через /api/save-move-to-dataset."
            ),
        },
        {
            "key": "tasks_without_attempts",
            "label": "Учебные задачи без попыток",
            "value": tasks_without_attempts,
            "severity": "ok" if tasks_without_attempts == 0 else "info",
            "hint": (
                "У всех задач есть хотя бы одна попытка ученика."
                if tasks_without_attempts == 0
                else "Такие задачи ещё ни разу не встречались ученикам."
            ),
        },
        {
            "key": "games_without_moves",
            "label": "Партии без сохранённых ходов",
            "value": games_without_moves,
            "severity": "ok" if games_without_moves == 0 else "info",
            "hint": (
                "У всех партий есть записи в game_moves."
                if games_without_moves == 0
                else "Ходы могли не сохраниться или партия создана без них."
            ),
        },
        {
            "key": "disabled_tasks",
            "label": "Отключённые учебные задачи",
            "value": disabled_tasks,
            "severity": "ok" if disabled_tasks == 0 else "info",
            "hint": (
                "Все задачи курса включены."
                if disabled_tasks == 0
                else "Задачи с enabled=false не показываются ученикам."
            ),
        },
    ]
    if postgres is not None:
        dead_tuples = int(postgres.get("dead_tuples") or 0)
        checks.append({
            "key": "dead_tuples",
            "label": "Мёртвые строки (VACUUM)",
            "value": dead_tuples,
            "severity": "ok" if dead_tuples == 0 else "info",
            "hint": (
                "Мёртвых строк нет."
                if dead_tuples == 0
                else "PostgreSQL накопил мёртвые строки после UPDATE/DELETE — поможет VACUUM ANALYZE."
            ),
        })

    return {
        "generated_at": current.astimezone(UTC).isoformat(),
        "storage": storage,
        "postgres": postgres,
        "totals": {
            "table_rows": total_rows,
            "tables": len(tables),
            "users": tables["users"]["count"],
            "games": tables["games"]["count"],
            "puzzles": puzzles_count,
            "openings": openings_count,
            "training_tasks": tables["training_tasks"]["count"],
        },
        "catalog": catalog,
        "breakdowns": {
            "users_by_role": users_by_role,
            "games_by_engine": games_by_engine,
            "tasks_by_type": tasks_by_type,
        },
        "dynamics": await _dynamics(db, today, days),
        "checks": checks,
        "groups": groups,
    }


@router.get("/database")
async def admin_database(
    days: int = Query(default=30, ge=7, le=90),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """Обзор базы данных: счётчики, размер, динамика и проверки."""
    return await build_admin_database_overview(db, days=days)
