"""Временные задания распознавания. Время в секундах Unix (UTC)."""

from sqlalchemy import BigInteger, ForeignKey, Index, Integer, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base


class VisionJob(Base):
    __tablename__ = "vision_jobs"
    __table_args__ = (Index("ix_vision_ready", "status", "ready_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16))
    attempts: Mapped[int] = mapped_column(Integer)
    # Отложенная загрузка: опрос статуса никогда не читает изображение.
    image: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    ready_at: Mapped[int] = mapped_column(BigInteger)
    expires_at: Mapped[int] = mapped_column(BigInteger, index=True)
    lease: Mapped[str | None] = mapped_column(String(32))
    error_code: Mapped[str | None] = mapped_column(String(32))
    fen: Mapped[str | None] = mapped_column(String(128))
