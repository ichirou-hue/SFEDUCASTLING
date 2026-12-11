"""Per-login idle session helpers; automatic token refresh is not user activity."""

from datetime import UTC, datetime

from backend.config.settings import settings


def idle_timeout_seconds(role: str) -> int:
    """Use the *current database role*, not the untrusted JWT role claim."""
    minutes = (
        settings.auth.admin_idle_timeout_min
        if role == "admin"
        else settings.auth.learner_idle_timeout_min
    )
    return minutes * 60


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def session_is_idle(last_activity: datetime, role: str, now: datetime | None = None) -> bool:
    now = now or datetime.now(UTC)
    return (as_utc(now) - as_utc(last_activity)).total_seconds() >= idle_timeout_seconds(role)
