"""Фоновая запись журнала действий пользователей для админки.

Устроено как ``ai_error_log``: события складываются в потокобезопасную
очередь, отдельный daemon-поток пишет батчи в ``audit_events`` через свою
сессию БД. Запись best-effort — сбой журналирования не должен ломать
основной запрос пользователя. Текст события и meta редактируются от
секретов и обрезаются по длине.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete

from backend.api_gateway.log_redaction import redact_sensitive
from backend.config.settings import settings
from backend.db.session import async_session_factory
from backend.models.audit_event import AuditEvent

logger = logging.getLogger(__name__)

CATEGORY_LABELS: dict[str, str] = {
    "auth": "Вход и регистрация",
    "profile": "Профиль",
    "admin": "Администрирование",
}

EVENT_LABELS: dict[str, str] = {
    "auth.register": "Регистрация аккаунта",
    "auth.login": "Вход в аккаунт",
    "auth.login_failed": "Неудачная попытка входа",
    "auth.login_blocked": "Вход заблокирован лимитом",
    "auth.logout": "Выход из аккаунта",
    "profile.nickname_changed": "Смена логина",
    "profile.onboarding_completed": "Заполнена анкета",
    "admin.role_changed": "Смена роли пользователя",
    "admin.document_uploaded": "Загружен внутренний документ",
    "admin.document_deleted": "Удалён внутренний документ",
    "admin.site_document_uploaded": "Обновлён документ сайта",
    "admin.site_document_reset": "Сброшен документ сайта",
    "admin.catalog_uploaded": "Загружен справочник (паззлы/дебюты)",
}

MAX_SUMMARY_LENGTH = 500
MAX_LOGIN_LENGTH = 64
MAX_META_STRING_LENGTH = 200
MAX_META_KEYS = 12

_QUEUE_MAXSIZE = 1000
_BATCH_SIZE = 100
_IDLE_TIMEOUT_SECONDS = 1.0
_CLEANUP_INTERVAL_SECONDS = 6 * 60 * 60

_SENTINEL = object()
_queue: queue.Queue[Any] = queue.Queue(maxsize=_QUEUE_MAXSIZE)
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()
_stop_event = threading.Event()


def category_label(key: str | None) -> str:
    return CATEGORY_LABELS.get(str(key or ""), "Другое")


def event_label(key: str | None) -> str:
    text = str(key or "").strip()
    if not text:
        return "Неизвестное событие"
    return EVENT_LABELS.get(text, text)


def event_category(event_type: str) -> str:
    prefix = str(event_type or "").split(".", 1)[0].strip().lower()
    return prefix if prefix in CATEGORY_LABELS else "other"


def _clip(value: Any, limit: int, *, ellipsis: bool = False) -> str | None:
    if value is None:
        return None
    text = redact_sensitive(str(value)).strip()
    if not text:
        return None
    if len(text) > limit:
        text = text[: max(1, limit - 1)].rstrip() + "…" if ellipsis else text[:limit]
    return text


def _clean_meta(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(meta, dict):
        return None
    cleaned: dict[str, Any] = {}
    for raw_key, value in meta.items():
        key = redact_sensitive(str(raw_key))[:32]
        if not key or value is None:
            continue
        lowered = key.lower()
        if (
            lowered in {"password", "passwd", "secret", "token", "api_key", "authorization", "cookie"}
            or lowered.endswith(("_token", "_secret", "_password"))
        ):
            cleaned[key] = "[REDACTED]"
        elif isinstance(value, bool):
            cleaned[key] = value
        elif isinstance(value, (int, float)):
            cleaned[key] = value
        else:
            text = _clip(value, MAX_META_STRING_LENGTH)
            if text is not None:
                cleaned[key] = text
        if len(cleaned) >= MAX_META_KEYS:
            break
    return cleaned or None


def _identity(subject: Any) -> tuple[int | None, str | None]:
    """Достаёт (user_id, login) из ORM-пользователя или готовых значений."""
    if subject is None or isinstance(subject, (int, str)):
        return None, None
    raw_id = getattr(subject, "id", None)
    user_id = raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
    login = getattr(subject, "login", None) or getattr(subject, "nickname", None)
    return user_id, login


def build_audit_payload(
    *,
    event_type: str,
    category: str | None = None,
    actor: Any = None,
    actor_user_id: int | None = None,
    actor_login: str | None = None,
    target: Any = None,
    target_user_id: int | None = None,
    target_login: str | None = None,
    summary: str | None = None,
    meta: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Готовит безопасную запись события: редактирует секреты и режет длину."""
    clean_event = str(event_type or "").strip().lower()[:64]
    if not clean_event:
        raise ValueError("event_type обязателен")
    clean_category = str(category or event_category(clean_event)).strip().lower()[:32] or "other"

    extracted_actor_id, extracted_actor_login = _identity(actor)
    extracted_target_id, extracted_target_login = _identity(target)
    resolved_actor_id = actor_user_id if isinstance(actor_user_id, int) else extracted_actor_id
    resolved_target_id = target_user_id if isinstance(target_user_id, int) else extracted_target_id
    resolved_actor_login = actor_login if actor_login is not None else extracted_actor_login
    resolved_target_login = target_login if target_login is not None else extracted_target_login

    clean_summary = _clip(summary, MAX_SUMMARY_LENGTH, ellipsis=True) or event_label(clean_event)

    return {
        "created_at": created_at or datetime.now(UTC),
        "category": clean_category,
        "event_type": clean_event,
        "actor_user_id": resolved_actor_id,
        "actor_login": _clip(resolved_actor_login, MAX_LOGIN_LENGTH),
        "target_user_id": resolved_target_id,
        "target_login": _clip(resolved_target_login, MAX_LOGIN_LENGTH),
        "summary": clean_summary,
        "meta": _clean_meta(meta),
    }


def _ensure_worker_locked() -> None:
    global _worker
    if _worker is not None and _worker.is_alive():
        return
    _stop_event.clear()
    _worker = threading.Thread(target=_writer_loop, name="audit-log-writer", daemon=True)
    _worker.start()


def _enqueue(payload: dict[str, Any]) -> None:
    with _worker_lock:
        _ensure_worker_locked()
    try:
        _queue.put_nowait(payload)
    except queue.Full:
        try:
            _queue.get_nowait()
            _queue.put_nowait(payload)
        except (queue.Empty, queue.Full):
            logger.warning("Очередь журнала действий переполнена, событие пропущено")


def record_audit_event(
    event_type: str,
    *,
    category: str | None = None,
    actor: Any = None,
    actor_user_id: int | None = None,
    actor_login: str | None = None,
    target: Any = None,
    target_user_id: int | None = None,
    target_login: str | None = None,
    summary: str | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Ставит событие в очередь на запись. Никогда не бросает исключений."""
    try:
        payload = build_audit_payload(
            event_type=event_type,
            category=category,
            actor=actor,
            actor_user_id=actor_user_id,
            actor_login=actor_login,
            target=target,
            target_user_id=target_user_id,
            target_login=target_login,
            summary=summary,
            meta=meta,
        )
        _enqueue(payload)
    except Exception:
        logger.warning("Не удалось поставить событие аудита в очередь", exc_info=True)


async def _write_batch(rows: list[dict[str, Any]]) -> None:
    async with async_session_factory() as session:
        for row in rows:
            session.add(AuditEvent(**row))
        await session.commit()


async def purge_expired_audit_events(
    days: int | None = None,
    now: datetime | None = None,
) -> int:
    """Удаляет события старше срока хранения; возвращает число удалённых."""
    retention_days = max(1, int(days if days is not None else settings.audit_log_retention_days))
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    cutoff = current - timedelta(days=retention_days)
    async with async_session_factory() as session:
        result = await session.execute(delete(AuditEvent).where(AuditEvent.created_at < cutoff))
        await session.commit()
        return int(result.rowcount or 0)


def _writer_loop() -> None:
    last_cleanup = 0.0
    while True:
        try:
            item = _queue.get(timeout=_IDLE_TIMEOUT_SECONDS)
        except queue.Empty:
            if _stop_event.is_set():
                break
            continue

        batch: list[dict[str, Any]] = []
        stop = False
        if item is _SENTINEL:
            stop = True
        else:
            batch.append(item)
            while len(batch) < _BATCH_SIZE:
                try:
                    nxt = _queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is _SENTINEL:
                    stop = True
                    break
                batch.append(nxt)

        if batch:
            try:
                asyncio.run(_write_batch(batch))
            except Exception:
                logger.warning("Не удалось сохранить события аудита в БД", exc_info=True)

            current_mono = time.monotonic()
            if current_mono - last_cleanup >= _CLEANUP_INTERVAL_SECONDS:
                last_cleanup = current_mono
                try:
                    asyncio.run(purge_expired_audit_events())
                except Exception:
                    logger.warning("Не удалось очистить старые события аудита", exc_info=True)

        if stop:
            break


def shutdown_audit_writer(timeout: float = 3.0) -> None:
    """Дожидается записи очереди при остановке приложения."""
    global _worker
    with _worker_lock:
        worker = _worker
        if worker is None or not worker.is_alive():
            _worker = None
            _stop_event.clear()
            return
        _stop_event.set()
        try:
            _queue.put_nowait(_SENTINEL)
        except queue.Full:
            pass
    worker.join(timeout=timeout)
    with _worker_lock:
        if _worker is worker and not worker.is_alive():
            _worker = None
            _stop_event.clear()
