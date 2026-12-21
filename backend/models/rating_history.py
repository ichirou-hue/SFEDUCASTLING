"""Rating history model.

Represents the rating history of users.
"""

from __future__ import annotations

from datetime import datetime
from typing import NamedTuple

from sqlalchemy import BigInteger, Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, BigIntPK


class Rating(NamedTuple):
    """Named tuple for rating data."""
    rating: int
    rd: float


class RatingHistory(Base):
    """Rating history model."""
    
    __tablename__ = "rating_history"

    id: Mapped[BigIntPK] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    rd: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    game_id: Mapped[int | None] = mapped_column(ForeignKey("games.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=__import__("sqlalchemy").func.now(), nullable=False)

    # Обратной связи в User нет: одной стороны достаточно, а back_populates
    # без парного атрибута ломал инициализацию всех мапперов.
    user = relationship("User")


__all__ = ["RatingHistory"]
