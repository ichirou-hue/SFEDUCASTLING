"""Просмотр логов для администратора: журнал сервера и действия пользователей.

GET /api/admin/logs/app?level=&days=&q=&limit=&offset=
    Файловый журнал приложения и uvicorn (logs/app.log + ротации).

GET /api/admin/logs/audit?days=&category=&event_type=&q=&limit=&offset=
    Журнал действий пользователей из таблицы audit_events.

Доступ только для роли admin (как и остальные эндпоинты /api/admin/*).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from backend.api_gateway.dependecies import require_roles
from backend.config.settings import settings
from backend.db.session import get_db
from backend.models.audit_event import AuditEvent
from backend.models.user import User
from backend.services.app_log_reader import read_app_logs
from backend.services.audit_log import (
    CATEGORY_LABELS,
    EVENT_LABELS,
    category_label,
    event_category,
    event_label,
)

router = APIRouter(prefix="/api/admin", tags=["admin"])


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _normalize_filter(value: str | None) -> str | None:
    text = str(value or "").strip().lower()
    return text or None


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _public_audit_event(event: AuditEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "created_at": _iso(event.created_at),
        "category": event.category,
        "category_label": category_label(event.category),
        "event_type": event.event_type,
        "event_label": event_label(event.event_type),
        "actor_user_id": event.actor_user_id,
        "actor_login": event.actor_login,
        "target_user_id": event.target_user_id,
        "target_login": event.target_login,
        "summary": event.summary,
        "meta": event.meta or {},
    }


async def build_admin_audit_overview(
    db: AsyncSession,
    *,
    days: int = 7,
    category: str | None = None,
    event_type: str | None = None,
    query: str | None = None,
    limit: int = 25,
    offset: int = 0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Страница журнала действий пользователей с фильтрами и пагинацией."""
    if not 1 <= days <= 365:
        raise ValueError("days должен быть от 1 до 365")
    if not 1 <= limit <= 100:
        raise ValueError("limit должен быть от 1 до 100")
    if offset < 0:
        raise ValueError("offset не может быть отрицательным")

    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    since = current - timedelta(days=days)

    category_filter = _normalize_filter(category)
    event_type_filter = _normalize_filter(event_type)
    search = str(query or "").strip()

    conditions: list[Any] = [AuditEvent.created_at >= since]
    if category_filter:
        conditions.append(AuditEvent.category == category_filter)
    if event_type_filter:
        conditions.append(AuditEvent.event_type == event_type_filter)
    if search:
        pattern = f"%{_escape_like(search)}%"
        conditions.append(
            or_(
                AuditEvent.summary.ilike(pattern, escape="\\"),
                AuditEvent.actor_login.ilike(pattern, escape="\\"),
                AuditEvent.target_login.ilike(pattern, escape="\\"),
                AuditEvent.event_type.ilike(pattern, escape="\\"),
                AuditEvent.category.ilike(pattern, escape="\\"),
            )
        )

    total = int(
        await db.scalar(select(func.count(AuditEvent.id)).where(*conditions)) or 0
    )
    rows = (
        await db.scalars(
            select(AuditEvent)
            .where(*conditions)
            .order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    items = [_public_audit_event(event) for event in rows]
    return {
        "items": items,
        "total": total,
        "pagination": {
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(items) < total,
        },
        "filters": {
            "categories": [
                {"key": key, "label": label} for key, label in CATEGORY_LABELS.items()
            ],
            "event_types": [
                {
                    "key": key,
                    "label": label,
                    "category": event_category(key),
                }
                for key, label in EVENT_LABELS.items()
            ],
        },
        "retention_days": settings.audit_log_retention_days,
    }


@router.get("/logs/app")
async def admin_app_logs(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] | None = Query(
        default=None
    ),
    days: int = Query(default=7, ge=1, le=90),
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin: User = Depends(require_roles("admin")),
):
    """Файловый журнал сервера (только администратор)."""
    return await run_in_threadpool(
        read_app_logs,
        settings.app_log_file,
        level=level,
        days=days,
        query=q,
        limit=limit,
        offset=offset,
    )


@router.get("/logs/audit")
async def admin_audit_logs(
    days: int = Query(default=7, ge=1, le=365),
    category: str | None = Query(default=None, max_length=32),
    event_type: str | None = Query(default=None, max_length=64),
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """Журнал действий пользователей (только администратор)."""
    return await build_admin_audit_overview(
        db,
        days=days,
        category=category,
        event_type=event_type,
        query=q,
        limit=limit,
        offset=offset,
    )
