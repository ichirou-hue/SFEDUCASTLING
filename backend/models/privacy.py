"""Доказательство владения почтой и обезличенная квитанция повтора."""
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base


class PrivacyCode(Base):
    __tablename__ = "privacy_codes"

    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    action: Mapped[str] = mapped_column(String(24))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    # После исполнения связь с пользователем стирается. Повтор возвращает прежний результат.
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delete_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AvatarCleanup(Base):
    """Файлы удаляем после коммита, с повтором в случае сбоя диска."""
    __tablename__ = "privacy_avatar_cleanup"

    filename: Mapped[str] = mapped_column(String(80), primary_key=True)
