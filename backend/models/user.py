"""Модели пользователей и refresh-токенов.

`role` - единственный источник прав пользователя в БД: learner или admin.
Поле `is_admin` в API вычисляется из role только для совместимости со старым frontend.
"""

from datetime import date, datetime
from typing import Any

from sqlalchemy import Boolean, Date, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, JsonType
from backend.services.nickname import nickname_change_price
from backend.services.auth_sessions import idle_timeout_seconds

ROLE_LEARNER = "learner"
ROLE_ADMIN = "admin"
VALID_USER_ROLES = {ROLE_LEARNER, ROLE_ADMIN}


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # login - идентификатор для входа, не меняется при смене никнейма.
    login: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    # nickname - отображаемое имя. NULL допустим только у старых записей,
    # API всегда заполняет его логином при регистрации (public() делает
    # fallback на login).
    nickname: Mapped[str | None] = mapped_column(
        String(32), unique=True, index=True, nullable=True
    )
    # Сколько платных смен никнейма уже сделано. От этой величины зависит
    # цена следующей смены (10, 20, 40, 80, ...).
    nickname_changes: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    nickname_changed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    deletion_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    password_hash: Mapped[str] = mapped_column(String(128))
    rush_best: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # Рейтинг внутри открытой корзины. Переход открывает победа в финале.
    elo: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Внутренняя валюта GigaChess; пополняется только серверными наградами.
    gigacoins: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    puzzle_streak: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    equipped_avatar_frame: Mapped[str | None] = mapped_column(String(64), nullable=True)
    equipped_profile_accent: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Только серверное случайное имя перекодированного WebP, не исходное имя upload.
    avatar_filename: Mapped[str | None] = mapped_column(String(80), nullable=True)
    # Сырые ответы онбординг-анкеты Q1-Q8. None - анкета ещё не заполнена
    # (по этому признаку фронтенд показывает плашку «Заполните анкету»).
    #
    # TODO(BACKEND): временный «мешок» для ответов. По методике нужны
    # отдельные колонки - prior_band (1..4), rating_estimate (шкала Lichess
    # blitz), rating_scale (напр. "lichess_blitz"), pedagogy (ответ Q6).
    # skill_band (1..4) соответствует границам RATING_GROUPS.
    # Подробности - блок TODO в backend/api_gateway/routes/auth.py.

    # Поля стартовой оценки. Часть из них уже могла быть создана старой
    # миграцией методики; новая миграция добавляет только отсутствующие.
    skill_band: Mapped[int | None] = mapped_column(Integer, nullable=True)
    prior_band: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rating_estimate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rating_scale: Mapped[str | None] = mapped_column(String(64), nullable=True)
    onboarding: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    assessment_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Заявленный возраст при регистрации. Для прежних аккаунтов остаётся NULL.
    registration_age: Mapped[int | None] = mapped_column(Integer)
    majority_on: Mapped[date | None] = mapped_column(Date)
    parental_consent: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # Почта представителя. Старые записи могут содержать телефон.
    parental_contact: Mapped[str | None] = mapped_column(String(255), nullable=True)

    role: Mapped[str] = mapped_column(
        String(32), default=ROLE_LEARNER, server_default=ROLE_LEARNER, nullable=False
    )
    # Версия сессии. Инкрементируется при logout: все ранее выданные JWT
    # access-токены становятся недействительными мгновенно (см. security.py,
    # dependecies.py). Ротация refresh сама по себе версию не трогает.
    token_version: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)

    refresh_tokens: Mapped[list["RefreshToken"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    auth_sessions: Mapped[list["AuthSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )

    @property
    def effective_role(self) -> str:
        return self.role or ROLE_LEARNER

    @property
    def onboarding_completed(self) -> bool:
        """Анкета заполнена: до этого доступ к обучению закрыт.

        Анкета считается пройденной только после отправки: ``submitted_at``
        пишется при сохранении ответов (см. /api/onboarding). Одного
        непустого ``onboarding`` недостаточно - черновик её не закрывает.
        """
        return isinstance(self.onboarding, dict) and bool(
            self.onboarding.get("submitted_at")
        )

    def set_role(self, role: str) -> None:
        if role not in VALID_USER_ROLES:
            raise ValueError(f"Неизвестная роль: {role}")
        self.role = role

    def public(self) -> dict[str, Any]:
        """Данные пользователя для API без хеша пароля.

        `is_admin` оставлен только как вычисляемое поле ответа API,
        отдельной колонки users.is_admin в БД больше нет.
        """
        role = self.effective_role
        changes = int(self.nickname_changes or 0)
        return {
            "id": self.id,
            "login": self.login,
            "nickname": self.nickname or self.login,
            "nickname_changes": changes,
            "nickname_change_price": nickname_change_price(changes),
            "email": self.email,
            "elo": self.elo,
            "gigacoins": int(self.gigacoins or 0),
            "puzzle_streak": int(self.puzzle_streak or 0),
            "equipped_avatar_frame": self.equipped_avatar_frame,
            "equipped_profile_accent": self.equipped_profile_accent,
            "avatar_url": (
                f"/api/avatars/{self.id}/{self.avatar_filename}"
                if self.avatar_filename else None
            ),
            # Наша анкета: сырой ответ (TopBar-плашка «Заполните анкету»
            # и OnboardingModal проверяют user.onboarding !== null).
            "onboarding": self.onboarding,
            "skill_band": self.skill_band,
            "prior_band": self.prior_band,
            "rating_estimate": self.rating_estimate,
            "rating_scale": self.rating_scale,
            "onboarding_completed": self.onboarding_completed,
            "assessment_completed": self.assessment_completed_at is not None,
            "role": role,
            "is_admin": role == ROLE_ADMIN,
            "idle_timeout_seconds": idle_timeout_seconds(role),
            "nickname_changed_at": (
                self.nickname_changed_at.isoformat() if self.nickname_changed_at else None
            ),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class AuthSession(Base):
    """Independent login session, shared by rotating refresh tokens."""

    __tablename__ = "auth_sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_activity_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    revoked: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false", nullable=False
    )

    user: Mapped[User] = relationship(back_populates="auth_sessions")


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    # NULL for pre-migration tokens, which must sign in again.
    session_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("auth_sessions.id", ondelete="CASCADE"),
        index=True, nullable=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)

    user: Mapped[User] = relationship(back_populates="refresh_tokens")
