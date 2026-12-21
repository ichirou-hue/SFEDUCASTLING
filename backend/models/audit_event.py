"""Журнал действий пользователей для раздела «Логи» в админке.

Пишется фоновым воркером ``backend.services.audit_log`` (best-effort, не
ломает основной запрос). Секреты и чувствительные поля сюда не попадают.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, BigIntPK, JsonType


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
    )
    # Группа события: auth / profile / admin.
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    # Машинный ключ события, например admin.role_changed.
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # Кто выполнил действие. NULL для неудачного входа в несуществующий аккаунт.
    actor_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    # Снимок логина на момент события: не зависит от последующей смены ника.
    actor_login: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Над кем выполнено действие (например, смена роли пользователя).
    target_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    target_login: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary: Mapped[str] = mapped_column(String(500), nullable=False)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
