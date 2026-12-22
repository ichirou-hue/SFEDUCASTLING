"""Сохранённые ошибки из собственных партий и историю их переигрываний."""

from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, BigIntPK


class GameMistake(Base):
    __tablename__ = "game_mistakes"
    __table_args__ = (
        UniqueConstraint("user_id", "game_move_id", name="uq_game_mistake_user_move"),
        Index("ix_game_mistakes_user_status", "user_id", "status"),
        Index("ix_game_mistakes_user_topic", "user_id", "topic_slug"),
        CheckConstraint("status IN ('new', 'in_progress', 'solved')", name="ck_game_mistake_status"),
        CheckConstraint("classification IN ('mistake', 'blunder')", name="ck_game_mistake_class"),
        CheckConstraint("player_color IN ('w', 'b')", name="ck_game_mistake_color"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    game_id: Mapped[int] = mapped_column(ForeignKey("games.id", ondelete="CASCADE"), nullable=False, index=True)
    game_move_id: Mapped[int] = mapped_column(ForeignKey("game_moves.id", ondelete="CASCADE"), nullable=False)
    ply: Mapped[int] = mapped_column(Integer, nullable=False)
    fen_before: Mapped[str] = mapped_column(Text, nullable=False)
    played_move_uci: Mapped[str] = mapped_column(String(8), nullable=False)
    played_move_san: Mapped[str | None] = mapped_column(String(16))
    player_color: Mapped[str] = mapped_column(String(1), nullable=False)
    classification: Mapped[str] = mapped_column(String(16), nullable=False)
    eval_before_cp: Mapped[float] = mapped_column(Float, nullable=False)
    eval_after_cp: Mapped[float] = mapped_column(Float, nullable=False)
    loss_cp: Mapped[float] = mapped_column(Float, nullable=False)
    best_move_uci: Mapped[str | None] = mapped_column(String(8))
    topic_slug: Mapped[str | None] = mapped_column(String(64))
    topic_source: Mapped[str] = mapped_column(String(64), nullable=False, default="unclassified")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="new", server_default="new")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    attempts: Mapped[list["GameMistakeAttempt"]] = relationship(back_populates="mistake", cascade="all, delete-orphan", order_by="GameMistakeAttempt.id")


class GameMistakeAttempt(Base):
    __tablename__ = "game_mistake_attempts"
    __table_args__ = (
        Index("ix_game_mistake_attempts_mistake_created", "mistake_id", "created_at"),
        CheckConstraint("score >= 0 AND score <= 100", name="ck_game_mistake_attempt_score"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    mistake_id: Mapped[int] = mapped_column(ForeignKey("game_mistakes.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    attempted_uci: Mapped[str] = mapped_column(String(8), nullable=False)
    attempted_san: Mapped[str] = mapped_column(String(16), nullable=False)
    eval_after_cp: Mapped[float] = mapped_column(Float, nullable=False)
    mate: Mapped[int | None] = mapped_column(Integer)
    best_eval_cp: Mapped[float] = mapped_column(Float, nullable=False)
    loss_vs_best: Mapped[float] = mapped_column(Float, nullable=False)
    classification: Mapped[str] = mapped_column(String(16), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    successful: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    hint_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    mistake: Mapped[GameMistake] = relationship(back_populates="attempts")
