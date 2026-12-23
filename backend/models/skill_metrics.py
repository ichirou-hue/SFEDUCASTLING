"""Итоги по этапам, вклады сыгранных партий и текущие показатели учебных тем."""
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, BigIntPK, JsonType


class UserPhaseHistory(Base):
    __tablename__ = "user_phase_history"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    mode: Mapped[str] = mapped_column(String(16), primary_key=True)
    match_number: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=False)
    played_at: Mapped[datetime | None] = mapped_column(DateTime)
    payload: Mapped[dict] = mapped_column(JsonType)
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class UserPhaseMetric(Base):
    __tablename__ = "user_phase_metrics"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    phase: Mapped[str] = mapped_column(String(16), primary_key=True)
    games_count: Mapped[int] = mapped_column(Integer)
    moves_count: Mapped[int] = mapped_column(Integer)
    accuracy: Mapped[float | None] = mapped_column(Float)
    inaccuracies: Mapped[int] = mapped_column(Integer)
    mistakes: Mapped[int] = mapped_column(Integer)
    blunders: Mapped[int] = mapped_column(Integer)
    errors_per_100_moves: Mapped[float | None] = mapped_column(Float)
    strength_level: Mapped[str] = mapped_column(String(20))
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class UserTopicMetric(Base):
    __tablename__ = "user_topic_metrics"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), primary_key=True)
    attempts: Mapped[int] = mapped_column(Integer)
    correct: Mapped[int] = mapped_column(Integer)
    accuracy: Mapped[float | None] = mapped_column(Float)
    strength_level: Mapped[str] = mapped_column(String(20))
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
