"""Архив сыгранных этапов, независимый от текущего состояния турнира."""
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, JsonType


class TournamentMatch(Base):
    __tablename__ = "tournament_matches"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    elo: Mapped[int] = mapped_column(Integer)
    result: Mapped[str] = mapped_column(String(8))
    moves: Mapped[list[str]] = mapped_column(JsonType)
    # У последнего матча, перенесённого при миграции, нет даты.
    created_at: Mapped[datetime | None] = mapped_column(DateTime, server_default=func.now())
