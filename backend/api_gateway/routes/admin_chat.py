"""История общения пользователей с LLM для администратора.

GET /api/admin/chat/users
    Пользователи с сохранённой историей чата и сводка по анонимным.
GET /api/admin/users/{user_id}/chat?limit=&offset=&search=
    Страница истории выбранного пользователя (хронологический порядок).
GET /api/admin/chat/anonymous?limit=&offset=&search=
    То же для сообщений без привязки к аккаунту (гости/удалённые).
GET /api/admin/users/{user_id}/chat/export?search=
GET /api/admin/chat/anonymous/export?search=
    Выгрузка истории в CSV (BOM + «;» для Excel, как экспорт пользователей).

Источник данных - таблица chat_messages (backend/models/chat_message.py):
role = user|assistant, user_id NULL у гостевых сообщений.
Доступ только для роли admin.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import require_roles
from backend.db.session import get_db
from backend.models.chat_message import ChatMessage
from backend.models.user import User

router = APIRouter(prefix="/api/admin", tags=["admin"])

PAGE_LIMIT_DEFAULT = 50
PAGE_LIMIT_MAX = 200
SEARCH_MAX_LENGTH = 200
CSV_BOM = "\ufeff"
CSV_DELIMITER = ";"
ROLE_LABELS = {"user": "Пользователь", "assistant": "Ассистент"}
CSV_HEADER = ("ID", "Время (UTC)", "Роль", "Сообщение")


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _normalize_search(value: str | None) -> str | None:
    text = str(value or "").strip()[:SEARCH_MAX_LENGTH]
    return text or None


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _search_condition(search: str | None) -> Any | None:
    """ILIKE-условие по тексту сообщения; % и _ экранируются."""
    if not search:
        return None
    pattern = f"%{_escape_like(search)}%"
    return ChatMessage.text.ilike(pattern, escape="\\")


def _validate_page(limit: int, offset: int) -> None:
    if not 1 <= limit <= PAGE_LIMIT_MAX:
        raise ValueError(f"limit должен быть от 1 до {PAGE_LIMIT_MAX}")
    if offset < 0:
        raise ValueError("offset не может быть отрицательным")


def _public_message(message: ChatMessage) -> dict[str, Any]:
    return {
        "id": message.id,
        "role": message.role,
        "role_label": ROLE_LABELS.get(message.role, message.role),
        "text": message.text,
        "created_at": _iso(message.created_at),
    }


def _public_user(user: User) -> dict[str, Any]:
    role = user.effective_role
    return {
        "id": user.id,
        "login": user.login,
        "nickname": user.nickname or user.login,
        "role": role,
        "is_admin": role == "admin",
    }


async def build_chat_users_overview(db: AsyncSession) -> dict[str, Any]:
    """Пользователи с историей чата (свежие сверху) + счётчик анонимных."""
    count_expr = func.count(ChatMessage.id)
    last_expr = func.max(ChatMessage.created_at)
    rows = (
        await db.execute(
            select(
                ChatMessage.user_id,
                User.login,
                User.nickname,
                User.role,
                count_expr,
                last_expr,
            )
            .join(User, User.id == ChatMessage.user_id)
            .where(ChatMessage.user_id.is_not(None))
            .group_by(ChatMessage.user_id, User.login, User.nickname, User.role)
            .order_by(last_expr.desc(), ChatMessage.user_id.asc())
        )
    ).all()
    users = [
        {
            "id": int(user_id),
            "login": login,
            "nickname": nickname or login,
            "role": role,
            "is_admin": role == "admin",
            "messages": int(total),
            "last_message_at": _iso(last_at),
        }
        for user_id, login, nickname, role, total, last_at in rows
    ]
    anonymous_total, anonymous_last = (
        await db.execute(
            select(count_expr, last_expr).where(ChatMessage.user_id.is_(None))
        )
    ).one()
    return {
        "users": users,
        "anonymous": {
            "messages": int(anonymous_total or 0),
            "last_message_at": _iso(anonymous_last),
        },
    }


async def build_chat_page(
    db: AsyncSession,
    *,
    user_id: int | None,
    limit: int = PAGE_LIMIT_DEFAULT,
    offset: int = 0,
    search: str | None = None,
) -> dict[str, Any]:
    """Страница истории чата пользователя (user_id=None - анонимные).

    Внутри страницы сообщения идут хронологически (id по возрастанию),
    но страницы отсчитываются от свежих: offset=0 - последние limit
    сообщений, offset=limit - следующие более старые. Так первая выдача
    показывает конец переписки, а «Показать ещё» догружает историю вверх.
    Сводка summary всегда считается по всей истории, без учёта поиска.
    """
    _validate_page(limit, offset)

    owner_condition = (
        ChatMessage.user_id.is_(None)
        if user_id is None
        else ChatMessage.user_id == user_id
    )
    total_all, first_at, last_at = (
        await db.execute(
            select(
                func.count(ChatMessage.id),
                func.min(ChatMessage.created_at),
                func.max(ChatMessage.created_at),
            ).where(owner_condition)
        )
    ).one()

    conditions = [owner_condition]
    search_condition = _search_condition(_normalize_search(search))
    if search_condition is not None:
        conditions.append(search_condition)

    filtered_total = int(
        await db.scalar(select(func.count(ChatMessage.id)).where(*conditions)) or 0
    )
    newest_first = (
        await db.scalars(
            select(ChatMessage)
            .where(*conditions)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    messages = [_public_message(message) for message in reversed(newest_first)]
    return {
        "messages": messages,
        "summary": {
            "total": int(total_all or 0),
            "first_at": _iso(first_at),
            "last_at": _iso(last_at),
        },
        "pagination": {
            "limit": limit,
            "offset": offset,
            "total": filtered_total,
            "has_more": offset + len(messages) < filtered_total,
        },
    }


async def build_chat_export_rows(
    db: AsyncSession,
    *,
    user_id: int | None,
    search: str | None = None,
) -> list[list[str]]:
    """Строки CSV-выгрузки истории (шапка + сообщения по возрастанию id)."""
    owner_condition = (
        ChatMessage.user_id.is_(None)
        if user_id is None
        else ChatMessage.user_id == user_id
    )
    conditions = [owner_condition]
    search_condition = _search_condition(_normalize_search(search))
    if search_condition is not None:
        conditions.append(search_condition)
    messages = (
        await db.scalars(
            select(ChatMessage).where(*conditions).order_by(ChatMessage.id.asc())
        )
    ).all()
    rows: list[list[str]] = [list(CSV_HEADER)]
    for message in messages:
        rows.append(
            [
                str(message.id),
                _iso(message.created_at) or "",
                ROLE_LABELS.get(message.role, message.role),
                message.text or "",
            ]
        )
    return rows


def _safe_filename_part(value: str) -> str:
    cleaned = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "-_.")) else "_"
        for ch in value
    )
    return cleaned.strip("._")[:64] or "user"


def _csv_response(rows: list[list[str]], filename: str) -> Response:
    buffer = io.StringIO()
    writer = csv.writer(
        buffer,
        delimiter=CSV_DELIMITER,
        lineterminator="\r\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    writer.writerows(rows)
    content = (CSV_BOM + buffer.getvalue()).encode("utf-8")
    ascii_name = filename.encode("ascii", "ignore").decode("ascii") or "chat-export.csv"
    encoded_name = quote(filename, safe="")
    headers = {
        "Content-Disposition": (
            f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded_name}'
        ),
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers=headers,
    )


async def _get_target_or_404(db: AsyncSession, user_id: int) -> User:
    target = await db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Пользователь не найден")
    return target


@router.get("/chat/users")
async def admin_chat_users(
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """Пользователи с историей чата и счётчик анонимных сообщений."""
    return await build_chat_users_overview(db)


@router.get("/users/{user_id}/chat")
async def admin_user_chat(
    user_id: int,
    limit: int = Query(default=PAGE_LIMIT_DEFAULT, ge=1, le=PAGE_LIMIT_MAX),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=SEARCH_MAX_LENGTH),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """Страница истории чата выбранного пользователя (только admin)."""
    target = await _get_target_or_404(db, user_id)
    page = await build_chat_page(
        db, user_id=target.id, limit=limit, offset=offset, search=search
    )
    return {"user": _public_user(target), **page}


@router.get("/chat/anonymous")
async def admin_anonymous_chat(
    limit: int = Query(default=PAGE_LIMIT_DEFAULT, ge=1, le=PAGE_LIMIT_MAX),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=SEARCH_MAX_LENGTH),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """Страница сообщений чата без привязки к аккаунту (гости/удалённые)."""
    page = await build_chat_page(
        db, user_id=None, limit=limit, offset=offset, search=search
    )
    return {"user": None, **page}


@router.get("/users/{user_id}/chat/export")
async def admin_user_chat_export(
    user_id: int,
    search: str | None = Query(default=None, max_length=SEARCH_MAX_LENGTH),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """CSV-выгрузка истории чата пользователя."""
    target = await _get_target_or_404(db, user_id)
    rows = await build_chat_export_rows(db, user_id=target.id, search=search)
    today = datetime.now(UTC).date().isoformat()
    filename = f"chat-{_safe_filename_part(target.login)}-{today}.csv"
    return _csv_response(rows, filename)


@router.get("/chat/anonymous/export")
async def admin_anonymous_chat_export(
    search: str | None = Query(default=None, max_length=SEARCH_MAX_LENGTH),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    """CSV-выгрузка анонимных сообщений чата."""
    rows = await build_chat_export_rows(db, user_id=None, search=search)
    today = datetime.now(UTC).date().isoformat()
    return _csv_response(rows, f"chat-anonymous-{today}.csv")
