"""Журнал ошибок AI-модулей для администратора.

GET /api/admin/ai?days=7&component=&provider=&category=&http_status=&limit=25&offset=0

Возвращает сводку (сколько ошибок за период и за 24 часа, разбивка по
компонентам/провайдерам/типам/HTTP-статусам), статус настроенных AI-модулей
и список последних ошибок с пагинацией. Только роль admin.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway import state
from backend.api_gateway.dependecies import require_roles
from backend.config.settings import settings
from backend.db.session import get_db
from backend.models.ai_error import AiErrorEvent
from backend.models.user import User
from backend.services.ai_error_log import (
    category_label,
    component_label,
    provider_label,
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


def http_status_label(status: int | None) -> str:
    """Человекочитаемая подпись HTTP-статуса для сводки и деталей."""
    if status is None:
        return "Без HTTP-статуса"
    if 200 <= status < 300:
        return f"HTTP {status} · Ответ с ошибкой"
    if 300 <= status < 400:
        return f"HTTP {status} · Перенаправление"
    if 400 <= status < 500:
        return f"HTTP {status} · Ошибка клиента"
    if 500 <= status < 600:
        return f"HTTP {status} · Ошибка сервера"
    return f"HTTP {status}"


def _ai_modules() -> list[dict[str, Any]]:
    """Статус AI-модулей по настройкам, без запуска/прогрева моделей."""
    fallback_configured = bool(
        settings.chat_fallback.base_url
        and settings.chat_fallback.api_key.get_secret_value()
    )
    llava_loaded = state.llava_model is not None
    llava_dir = settings.models.llava_model_path
    return [
        {
            "key": "gigachess",
            "label": "Gigachess LLM",
            "kind": "llm",
            "configured": bool(settings.gigachess.base_url),
            "loaded": False,
            "model": settings.gigachess.model,
            "note": "Основная модель для чата и объяснения ходов.",
        },
        {
            "key": "chat_fallback",
            "label": "Резервная LLM",
            "kind": "llm",
            "configured": fallback_configured,
            "loaded": False,
            "model": settings.chat_fallback.model,
            "note": "Резервный провайдер для чата, если основная модель недоступна.",
        },
        {
            "key": "maia3",
            "label": "Maia3",
            "kind": "engine",
            "configured": bool(settings.maia3.model_id),
            "loaded": state.is_maia3_loaded(),
            "model": settings.maia3.model_id,
            "note": f"Человекоподобные ходы, устройство {settings.maia3.device}.",
        },
        {
            "key": "stockfish",
            "label": "Stockfish",
            "kind": "engine",
            "configured": state.stockfish_binary_exists(),
            "loaded": state.is_stockfish_loaded(),
            "model": None,
            "note": "Анализ позиций и ходы сильного уровня.",
        },
        {
            "key": "llava",
            "label": "LLaVA",
            "kind": "vision",
            "configured": llava_loaded or bool(llava_dir and llava_dir.is_dir()),
            "loaded": llava_loaded,
            "model": settings.models.llava_model_id,
            "note": "Распознавание шахматной доски по изображению.",
        },
    ]


async def _breakdown(
    db: AsyncSession,
    column: Any,
    since: datetime,
    label_fn: Any,
    field_name: str,
) -> list[dict[str, Any]]:
    count_expr = func.count(AiErrorEvent.id)
    rows = (
        await db.execute(
            select(column, count_expr, func.max(AiErrorEvent.created_at))
            .where(AiErrorEvent.created_at >= since)
            .group_by(column)
            .order_by(count_expr.desc(), column.asc())
        )
    ).all()
    return [
        {
            field_name: str(key),
            "label": label_fn(key),
            "count": int(count),
            "last_error_at": _iso(last_at),
        }
        for key, count, last_at in rows
    ]


def _public_error(
    event: AiErrorEvent,
    login: str | None,
    nickname: str | None,
) -> dict[str, Any]:
    return {
        "id": event.id,
        "created_at": _iso(event.created_at),
        "component": event.component,
        "component_label": component_label(event.component),
        "provider": event.provider,
        "provider_label": provider_label(event.provider),
        "category": event.category,
        "category_label": category_label(event.category),
        "http_status": event.http_status,
        "http_status_label": http_status_label(event.http_status),
        "error_type": event.error_type,
        "message": event.message,
        "endpoint": event.endpoint,
        "user_id": event.user_id,
        "user_login": login,
        "user_nickname": nickname,
        "request_id": event.request_id,
        "meta": event.meta or {},
    }


async def _http_status_breakdown(
    db: AsyncSession,
    since: datetime,
) -> list[dict[str, Any]]:
    count_expr = func.count(AiErrorEvent.id)
    rows = (
        await db.execute(
            select(
                AiErrorEvent.http_status,
                count_expr,
                func.max(AiErrorEvent.created_at),
            )
            .where(AiErrorEvent.created_at >= since)
            .group_by(AiErrorEvent.http_status)
        )
    ).all()
    items = [
        {
            "http_status": int(status) if status is not None else None,
            "label": http_status_label(status),
            "count": int(count),
            "last_error_at": _iso(last_at),
        }
        for status, count, last_at in rows
    ]
    items.sort(
        key=lambda item: (
            item["http_status"] is None,
            -item["count"],
            item["http_status"] or 0,
        )
    )
    return items


async def build_admin_ai_overview(
    db: AsyncSession,
    *,
    days: int = 7,
    component: str | None = None,
    provider: str | None = None,
    category: str | None = None,
    http_status: int | None = None,
    limit: int = 25,
    offset: int = 0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Сводка по ошибкам ИИ и страница последних событий."""
    if not 1 <= days <= 90:
        raise ValueError("days должен быть от 1 до 90")
    if http_status is not None and not 100 <= http_status <= 599:
        raise ValueError("http_status должен быть от 100 до 599")
    if not 1 <= limit <= 100:
        raise ValueError("limit должен быть от 1 до 100")
    if offset < 0:
        raise ValueError("offset не может быть отрицательным")

    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    since = current - timedelta(days=days)
    last_day = current - timedelta(hours=24)

    component_filter = _normalize_filter(component)
    provider_filter = _normalize_filter(provider)
    category_filter = _normalize_filter(category)

    period_condition = AiErrorEvent.created_at >= since

    total = int(
        await db.scalar(
            select(func.count(AiErrorEvent.id)).where(period_condition)
        )
        or 0
    )
    last_24h = int(
        await db.scalar(
            select(func.count(AiErrorEvent.id)).where(
                AiErrorEvent.created_at >= last_day
            )
        )
        or 0
    )
    last_error_raw = await db.scalar(select(func.max(AiErrorEvent.created_at)))

    by_component = await _breakdown(
        db, AiErrorEvent.component, since, component_label, "component"
    )
    by_provider = await _breakdown(
        db, AiErrorEvent.provider, since, provider_label, "provider"
    )
    by_category = await _breakdown(
        db, AiErrorEvent.category, since, category_label, "category"
    )
    by_http_status = await _http_status_breakdown(db, since)

    conditions = [period_condition]
    if component_filter:
        conditions.append(AiErrorEvent.component == component_filter)
    if provider_filter:
        conditions.append(AiErrorEvent.provider == provider_filter)
    if category_filter:
        conditions.append(AiErrorEvent.category == category_filter)
    if http_status is not None:
        conditions.append(AiErrorEvent.http_status == http_status)

    filtered_total = int(
        await db.scalar(
            select(func.count(AiErrorEvent.id)).where(*conditions)
        )
        or 0
    )
    rows = (
        await db.execute(
            select(AiErrorEvent, User.login, User.nickname)
            .outerjoin(User, User.id == AiErrorEvent.user_id)
            .where(*conditions)
            .order_by(AiErrorEvent.created_at.desc(), AiErrorEvent.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    errors = [
        _public_error(event, login, nickname)
        for event, login, nickname in rows
    ]

    return {
        "period": {
            "days": days,
            "from": _iso(since),
            "to": _iso(current),
        },
        "summary": {
            "total": total,
            "last_24h": last_24h,
            "components_with_errors": len(by_component),
            "last_error_at": _iso(last_error_raw),
            "by_component": by_component,
            "by_provider": by_provider,
            "by_category": by_category,
            "by_http_status": by_http_status,
        },
        "modules": _ai_modules(),
        "errors": errors,
        "pagination": {
            "limit": limit,
            "offset": offset,
            "total": filtered_total,
            "has_more": offset + len(errors) < filtered_total,
        },
        "retention_days": settings.ai_error_retention_days,
    }


@router.get("/ai")
async def admin_ai_overview(
    days: int = Query(default=7, ge=1, le=90),
    component: str | None = Query(default=None, max_length=32),
    provider: str | None = Query(default=None, max_length=32),
    category: str | None = Query(default=None, max_length=32),
    http_status: int | None = Query(default=None, ge=100, le=599),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """Ошибки AI-модулей для вкладки «ИИ» (только администратор)."""
    return await build_admin_ai_overview(
        db,
        days=days,
        component=component,
        provider=provider,
        category=category,
        http_status=http_status,
        limit=limit,
        offset=offset,
    )
