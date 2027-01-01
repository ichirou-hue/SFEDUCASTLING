"""WebSocket authentication shared by PvP and puzzle-duel sockets."""

from __future__ import annotations

import jwt

from backend.api_gateway.security import decode_access_token
from backend.db.session import async_session_factory as get_db_session
from backend.models.user import AuthSession, User
from backend.services.auth_sessions import session_is_idle
from backend.services.parental_consent import is_restricted


async def authenticate_socket(token: str | None) -> tuple[User | None, str]:
    """Validate the access token and its session for a WebSocket connection."""
    if not token:
        return None, "Требуется авторизация"
    try:
        payload = decode_access_token(token)
        user_id = int(payload["sub"])
        session_id = payload.get("sid")
        if not isinstance(session_id, str) or len(session_id) != 32:
            return None, "Сессия завершена"
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        return None, "Токен недействителен или истёк"
    async with get_db_session() as db:
        user = await db.get(User, user_id)
        session = await db.get(AuthSession, session_id)
        if (user is None or user.deletion_due_at is not None or session is None or session.user_id != user_id or session.revoked
                or payload.get("tv") != user.token_version):
            return None, "Сессия завершена"
        if session_is_idle(session.last_activity_at, user.effective_role):
            return None, "Сессия истекла из-за неактивности"
        if is_restricted(user):
            return None, "Нужно согласие родителя"
        return user, ""
