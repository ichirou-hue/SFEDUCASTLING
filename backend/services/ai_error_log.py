"""Сбор и хранение ошибок AI-модулей для вкладки «ИИ» в админке.

Раньше ошибки моделей и внешних LLM печатались только в консоль. Этот модуль
принимает события из синхронного и асинхронного кода (включая threadpool
FastAPI), складывает их в потокобезопасную очередь и фоновым потоком пишет в
таблицу ``ai_error_events``. Запись best-effort: сбой журналирования никогда
не должен ломать основной AI-запрос.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import delete

from backend.api_gateway.log_redaction import redact_sensitive
from backend.config.settings import settings
from backend.db.session import async_session_factory
from backend.models.ai_error import AiErrorEvent

logger = logging.getLogger(__name__)

COMPONENT_LABELS: dict[str, str] = {
    "chat": "Чат-ассистент",
    "explain": "Объяснение ходов",
    "maia3": "Движок Maia3",
    "stockfish": "Движок Stockfish",
    "vision": "Распознавание доски",
}

PROVIDER_LABELS: dict[str, str] = {
    "gigachess": "Gigachess LLM",
    "chat_fallback": "Резервная LLM",
    "config": "Конфигурация AI",
    "maia3": "Maia3",
    "stockfish": "Stockfish",
    "llava": "LLaVA",
    "hybrid": "Hybrid-анализ",
}

CATEGORY_LABELS: dict[str, str] = {
    "timeout": "Таймаут",
    "connection": "Нет соединения",
    "http_error": "Ошибка HTTP провайдера",
    "invalid_response": "Некорректный ответ",
    "empty_response": "Пустой ответ",
    "not_configured": "Провайдер не настроен",
    "model_load": "Ошибка загрузки модели",
    "model_unavailable": "Модель недоступна",
    "illegal_move": "Некорректный ход модели",
    "unknown": "Другая ошибка",
}

MAX_MESSAGE_LENGTH = 1200
MAX_ERROR_TYPE_LENGTH = 120
MAX_META_STRING_LENGTH = 300
MAX_META_KEYS = 8
_SAFE_META_KEYS = frozenset({
    "http_status",
    "status_code",
    "attempt",
    "transport_attempt",
    "semantic_attempt",
    "duration_ms",
    "model",
    "elo",
})
_HTTP_STATUS = re.compile(r"\b[45]\d{2}\b")
_HTTP_STATUS_PATTERNS = (
    re.compile(r"\bhttp(?:\s+status(?:\s+code)?)?\s*[:=-]?\s*([1-5]\d{2})\b", re.IGNORECASE),
    re.compile(r"\bhttp[- ]?(?:статус\w*|status(?:\s+code)?)\s*[:=-]?\s*([1-5]\d{2})\b", re.IGNORECASE),
    re.compile(r"\bstatus(?:\s+code)?\s*[:=-]?\s*([1-5]\d{2})\b", re.IGNORECASE),
    re.compile(r"\bстатус\w*\s*[:=-]?\s*([1-5]\d{2})\b", re.IGNORECASE),
    re.compile(r"\b([45]\d{2})\s+(?:client|server)\s+error\b", re.IGNORECASE),
    re.compile(r"\bошибк\w*\s+(?:http\s+|статус\w*\s+)?([1-5]\d{2})\b", re.IGNORECASE),
)

_QUEUE_MAXSIZE = 1000
_BATCH_SIZE = 100
_IDLE_TIMEOUT_SECONDS = 1.0
_CLEANUP_INTERVAL_SECONDS = 6 * 60 * 60

_SENTINEL = object()
_queue: queue.Queue[Any] = queue.Queue(maxsize=_QUEUE_MAXSIZE)
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()
_stop_event = threading.Event()


def component_label(key: str | None) -> str:
    return COMPONENT_LABELS.get(str(key or ""), "Другой компонент")


def provider_label(key: str | None) -> str:
    return PROVIDER_LABELS.get(str(key or ""), "Другой провайдер")


def category_label(key: str | None) -> str:
    return CATEGORY_LABELS.get(str(key or ""), "Другая ошибка")


def new_ai_request_id() -> str:
    """Идентификатор запроса для связки нескольких ошибок одного вызова."""
    return uuid4().hex


def classify_ai_error(
    *,
    exc: BaseException | None = None,
    message: str | None = None,
    category: str | None = None,
) -> str:
    """Сводит исключение/текст к одной из категорий для группировки в админке."""
    if category and category in CATEGORY_LABELS:
        return category

    text = f"{message or ''} {exc or ''}".lower()
    exc_name = type(exc).__name__.lower() if exc is not None else ""

    if (
        "ошибка загрузки" in text
        or "error loading" in text
        or "failed to load" in text
        or "load model" in text
    ):
        return "model_load"
    if "не задан" in text or "не подключ" in text or "не настроен" in text or "not configured" in text:
        return "not_configured"
    if "timeout" in exc_name or "timed out" in text or "timeout" in text or "таймаут" in text:
        return "timeout"
    if (
        "connectionerror" in exc_name
        or "connection" in text
        or "max retries exceeded" in text
        or "failed to establish" in text
    ):
        return "connection"
    if (
        "пустой ответ" in text
        or "вернул пустой" in text
        or "empty response" in text
        or "empty reply" in text
    ):
        return "empty_response"
    if (
        "некорректный ответ" in text
        or "неожиданный ответ" in text
        or "invalid response" in text
        or "jsondecode" in exc_name
        or "keyerror" in exc_name
        or "indexerror" in exc_name
    ):
        return "invalid_response"
    if _HTTP_STATUS.search(text) and any(
        token in text for token in ("http", "status", "error", "ошибк", "server", "client")
    ):
        return "http_error"
    if (
        "не легал" in text
        or "нелегал" in text
        or "not legal" in text
        or "illegal" in text
        or "недопустим" in text
    ):
        return "illegal_move"
    if (
        "недоступ" in text
        or "не загружен" in text
        or "не активн" in text
        or "unavailable" in text
        or "не вернул" in text
    ):
        return "model_unavailable"
    return "unknown"


def _clean_meta(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(meta, dict):
        return None
    cleaned: dict[str, Any] = {}
    for raw_key, value in meta.items():
        key = str(raw_key)
        if key not in _SAFE_META_KEYS or value is None:
            continue
        if isinstance(value, bool):
            cleaned[key] = value
        elif isinstance(value, (int, float)):
            cleaned[key] = value
        else:
            cleaned[key] = redact_sensitive(str(value))[:MAX_META_STRING_LENGTH]
        if len(cleaned) >= MAX_META_KEYS:
            break
    return cleaned or None


def _coerce_http_status(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        status = int(value)
    except (TypeError, ValueError):
        return None
    return status if 100 <= status <= 599 else None


def extract_http_status(
    exc: BaseException | None = None,
    message: str | None = None,
    http_status: Any = None,
) -> int | None:
    """Извлекает HTTP-статус из исключения (цепочки cause) или текста ошибки.

    Учитывает как явный ``http_status``/``status_code``/``response.status_code``,
    так и сообщения вида ``HTTP 400``, ``400 Client Error``, «ошибку 401».
    """
    explicit = _coerce_http_status(http_status)
    if explicit is not None:
        return explicit

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        for attr in ("status_code", "http_status", "status"):
            status = _coerce_http_status(getattr(current, attr, None))
            if status is not None:
                return status
        response = getattr(current, "response", None)
        if response is not None:
            for attr in ("status_code", "status"):
                status = _coerce_http_status(getattr(response, attr, None))
                if status is not None:
                    return status
        code = _coerce_http_status(getattr(current, "code", None))
        if code is not None:
            return code
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)

    text = str(message or "")
    for pattern in _HTTP_STATUS_PATTERNS:
        match = pattern.search(text)
        if match:
            status = _coerce_http_status(match.group(1))
            if status is not None:
                return status
    return None


def build_ai_error_payload(
    *,
    component: str,
    provider: str,
    message: str | None = None,
    exc: BaseException | None = None,
    category: str | None = None,
    error_type: str | None = None,
    user_id: int | None = None,
    endpoint: str | None = None,
    request_id: str | None = None,
    http_status: int | None = None,
    meta: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Готовит безопасную запись для БД: редактирует секреты, режет длину."""
    raw_message = message
    if raw_message is None and exc is not None:
        raw_message = str(exc) or repr(exc)
    raw_message = (raw_message or "").strip() or "Неизвестная ошибка"
    clean_message = redact_sensitive(raw_message).strip()
    if len(clean_message) > MAX_MESSAGE_LENGTH:
        clean_message = clean_message[: MAX_MESSAGE_LENGTH - 1].rstrip() + "…"

    resolved_type = (
        error_type or (type(exc).__name__ if exc is not None else "")
    ).strip()[:MAX_ERROR_TYPE_LENGTH] or None
    clean_component = str(component or "").strip().lower()[:32] or "unknown"
    clean_provider = str(provider or "").strip().lower()[:32] or "unknown"
    clean_endpoint = str(endpoint).strip()[:200] if endpoint else None
    clean_request_id = str(request_id).strip()[:64] if request_id else None
    resolved_status = extract_http_status(
        exc=exc,
        message=clean_message,
        http_status=http_status,
    )
    if resolved_status is None and isinstance(meta, dict):
        resolved_status = _coerce_http_status(
            meta.get("http_status", meta.get("status_code"))
        )

    return {
        "created_at": created_at or datetime.now(UTC),
        "component": clean_component,
        "provider": clean_provider,
        "category": classify_ai_error(exc=exc, message=clean_message, category=category),
        "error_type": resolved_type,
        "message": clean_message,
        "endpoint": clean_endpoint,
        "user_id": user_id if isinstance(user_id, int) else None,
        "request_id": clean_request_id,
        "http_status": resolved_status,
        "meta": _clean_meta(meta),
    }


def _ensure_worker_locked() -> None:
    global _worker
    if _worker is not None and _worker.is_alive():
        return
    _stop_event.clear()
    _worker = threading.Thread(target=_writer_loop, name="ai-error-writer", daemon=True)
    _worker.start()


def _enqueue(payload: dict[str, Any]) -> None:
    with _worker_lock:
        _ensure_worker_locked()
    try:
        _queue.put_nowait(payload)
    except queue.Full:
        # Очередь переполнена (например, провайдер лежит и сыплет ошибками):
        # выбрасываем самую старую запись, чтобы сохранить свежие.
        try:
            _queue.get_nowait()
            _queue.put_nowait(payload)
        except (queue.Empty, queue.Full):
            logger.warning("Очередь ошибок ИИ переполнена, запись пропущена")


def record_ai_error(
    *,
    component: str,
    provider: str,
    message: str | None = None,
    exc: BaseException | None = None,
    category: str | None = None,
    error_type: str | None = None,
    user_id: int | None = None,
    endpoint: str | None = None,
    request_id: str | None = None,
    http_status: int | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Ставит ошибку AI в очередь на запись в БД. Никогда не бросает исключений."""
    try:
        payload = build_ai_error_payload(
            component=component,
            provider=provider,
            message=message,
            exc=exc,
            category=category,
            error_type=error_type,
            user_id=user_id,
            endpoint=endpoint,
            request_id=request_id,
            http_status=http_status,
            meta=meta,
        )
        _enqueue(payload)
    except Exception:
        logger.warning("Не удалось поставить ошибку ИИ в очередь", exc_info=True)


async def _write_batch(rows: list[dict[str, Any]]) -> None:
    async with async_session_factory() as session:
        for row in rows:
            session.add(AiErrorEvent(**row))
        await session.commit()


async def purge_expired_ai_errors(
    days: int | None = None,
    now: datetime | None = None,
) -> int:
    """Удаляет записи старше срока хранения; возвращает число удалённых."""
    retention_days = max(1, int(days if days is not None else settings.ai_error_retention_days))
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    cutoff = current - timedelta(days=retention_days)
    async with async_session_factory() as session:
        result = await session.execute(
            delete(AiErrorEvent).where(AiErrorEvent.created_at < cutoff)
        )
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
                logger.warning("Не удалось сохранить ошибки ИИ в БД", exc_info=True)

            current_mono = time.monotonic()
            if current_mono - last_cleanup >= _CLEANUP_INTERVAL_SECONDS:
                last_cleanup = current_mono
                try:
                    asyncio.run(purge_expired_ai_errors())
                except Exception:
                    logger.warning("Не удалось очистить старые ошибки ИИ", exc_info=True)

        if stop:
            break


def shutdown_ai_error_writer(timeout: float = 3.0) -> None:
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
