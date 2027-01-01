"""До перехода по ссылке существует только временная заявка, без User и сессий."""
from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base


class ConsentFields:
    personal: Mapped[bool] = mapped_column(Boolean)
    representative: Mapped[bool] = mapped_column(Boolean)
    child_mailbox: Mapped[bool] = mapped_column(Boolean)
    document_version: Mapped[str] = mapped_column(String(64))
    accepted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PendingRegistration(ConsentFields, Base):
    __tablename__ = "pending_registrations"

    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    login: Mapped[str] = mapped_column(String(32), index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    age: Mapped[int] = mapped_column(Integer)
    email: Mapped[str] = mapped_column(String(255), index=True)
    guardian_email: Mapped[str | None] = mapped_column(String(255))
    chess_platform: Mapped[str | None] = mapped_column(String(16))
    chess_username: Mapped[str | None] = mapped_column(String(64))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class RegistrationConsent(ConsentFields, Base):
    __tablename__ = "registration_consents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
