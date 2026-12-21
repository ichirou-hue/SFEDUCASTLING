"""Журнал ошибок AI-модулей для раздела «ИИ» в админке."""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, BigIntPK, JsonType


class AiErrorEvent(Base):
    __tablename__ = "ai_error_events"

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
    )
    # Где произошёл сбой: chat / explain / maia3 / stockfish / vision.
    component: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    # Конкретный провайдер/модель: gigachess / chat_fallback / maia3 / stockfish / llava / ...
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    # Нормализованный тип для группировки в админке.
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    error_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    # Текст ошибки уже без секретов; не храним промпты и ответы модели.
    message: Mapped[str] = mapped_column(Text, nullable=False)
    endpoint: Mapped[str | None] = mapped_column(String(200), nullable=True)
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # HTTP-статус ответа провайдера, если ошибка связана с HTTP-запросом
    # (включая 200 с невалидным/пустым телом). NULL для локальных движков.
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
