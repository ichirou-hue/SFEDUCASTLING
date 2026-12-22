"""Состояние турнира конкретного игрока. Содержит и незавершённую партию."""
from sqlalchemy import Boolean, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, JsonType


class BandTournament(Base):
    __tablename__ = "band_tournaments"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    stage: Mapped[int] = mapped_column(Integer, default=0)
    version: Mapped[int] = mapped_column(Integer, default=0)
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    moves: Mapped[list[str]] = mapped_column(JsonType, default=list)
    last_result: Mapped[str | None] = mapped_column(String(16))
    last_level: Mapped[int | None] = mapped_column(Integer)

    # Проверка версии действует и в SQLite, где FOR UPDATE игнорируется.
    __mapper_args__ = {"version_id_col": version, "version_id_generator": False}
