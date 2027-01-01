"""Пароли, JWT access-токены и refresh-токены."""

import hashlib
import re
import secrets
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt

from backend.config.settings import settings
from backend.models.user import ROLE_ADMIN, ROLE_LEARNER

_BCRYPT_ROUNDS = 12


def validate_password(v: str) -> str:
    if len(v) < 8:
        raise ValueError("Пароль: минимум 8 символов")
    if len(v) > 72:
        raise ValueError("Пароль: максимум 72 символа")
    if not re.fullmatch(r"[\x21-\x7E]+", v):
        raise ValueError("Пароль: только латинские буквы, цифры и спецсимволы")
    if not re.search(r"[A-Za-z]", v):
        raise ValueError("Пароль: нужна хотя бы одна латинская буква")
    if not re.search(r"\d", v):
        raise ValueError("Пароль: нужна хотя бы одна цифра")
    return v


def hash_password(password: str) -> str:
    return bcrypt.hashpw(
        password.encode("utf-8"), bcrypt.gensalt(rounds=_BCRYPT_ROUNDS)
    ).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except ValueError:
        return False


def create_access_token(
    user_id: int, login: str, role: str = ROLE_LEARNER, token_version: int = 0,
    session_id: str | None = None,
) -> str:
    now = datetime.now(UTC)
    normalized_role = ROLE_ADMIN if role == ROLE_ADMIN else ROLE_LEARNER
    payload = {
        "sub": str(user_id),
        "login": login,
        "role": normalized_role,
        # Старый claim оставляем, чтобы старый код не сломался мгновенно.
        "admin": normalized_role == ROLE_ADMIN,
        # Версия сессии пользователя: при logout инкрементируется, и все
        # прежние access-токены перестают приниматься (см. dependecies.py).
        "tv": token_version,
        "sid": session_id,  # stable across refresh rotation
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=settings.auth.access_token_ttl_min),
    }
    return jwt.encode(payload, settings.auth.jwt_secret, algorithm="HS256")


def decode_access_token(token: str) -> dict:
    """Бросает jwt.PyJWTError, если токен невалиден/просрочен."""
    payload = jwt.decode(token, settings.auth.jwt_secret, algorithms=["HS256"])
    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("not an access token")
    return payload


def generate_refresh_token() -> tuple[str, str]:
    """Возвращает (сырой токен, sha256-хеш для БД)."""
    raw = secrets.token_urlsafe(48)
    return raw, hash_refresh_token(raw)


def hash_refresh_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def refresh_expiry() -> datetime:
    return datetime.now(UTC) + timedelta(days=settings.auth.refresh_token_ttl_days)
