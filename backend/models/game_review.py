"""Кэш разбора партии движком.

Разбор идёт по каждому полуходу и обычно укладывается в общий бюджет
~24 секунды (время на ход зависит от длины партии; очень длинные партии
считаются дольше). Страница разбора запрашивает его при каждом открытии
партии, поэтому готовый отчёт сохраняется здесь и отдаётся повторно.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, BigIntPK, JsonType


class GameReview(Base):
    """Готовый отчёт разбора для набора ходов."""

    __tablename__ = "game_reviews"

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    # sha256 от стороны, стартовой позиции и ходов.
    cache_key: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    player_color: Mapped[str] = mapped_column(String(1), default="w")
    start_fen: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JsonType)

    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)
