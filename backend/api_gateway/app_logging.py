"""Файловый журнал приложения и uvicorn для вкладки «Логи» в админке.

Настройка идемпотентна и безопасна: если каталог/файл недоступен для записи,
приложение продолжает работать, просто без файлового журнала. Секреты
редактируются общим механизмом ``log_redaction`` (он ставится глобально
фабрикой LogRecord, а наш handler дополнительно получает SensitiveDataFilter).

Журнал рассчитан на однопроцессный запуск (текущий ``python -m backend.app``):
несколько процессов с общим RotatingFileHandler небезопасно ротируют файл.
"""

from __future__ import annotations

import logging
import logging.handlers
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from backend.api_gateway.log_redaction import (
    SensitiveDataFilter,
    install_safe_log_redaction,
)
from backend.config.settings import settings

logger = logging.getLogger(__name__)

# Логгеры, куда пишет приложение и uvicorn. Записи дедуплицируются на уровне
# handler'а: один и тот же LogRecord может прийти и через дочерний логгер, и
# через propagate в родительский.
_TARGET_LOGGERS = ("", "uvicorn", "uvicorn.error", "uvicorn.access")

# Технические библиотеки, чьи INFO-записи только засоряют журнал приложения.
_QUIET_LOGGER_PREFIXES = (
    "asyncio",
    "httpx",
    "httpcore",
    "urllib3",
    "charset_normalizer",
    "filelock",
    "huggingface_hub",
    "matplotlib",
    "PIL",
    "torch",
    "transformers",
)

STATE_LOCK = threading.Lock()
_handler: logging.Handler | None = None
_handler_path: str | None = None
_previous_root_level: int | None = None


class UtcLogFormatter(logging.Formatter):
    """Одна строка на запись с UTC-временем в ISO-формате."""

    converter = time.gmtime

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        moment = datetime.fromtimestamp(record.created, UTC)
        return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


class _NoisyLoggerFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name or ""
        return not any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in _QUIET_LOGGER_PREFIXES
        )


class _AppRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler, который пропускает уже записанный LogRecord.

    Handler — один экземпляр на несколько логгеров (root + uvicorn), поэтому
    без пометки запись из ``uvicorn.error`` попала бы в файл дважды.
    """

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "_gigachess_app_logged", False):
            return
        record._gigachess_app_logged = True  # type: ignore[attr-defined]
        super().emit(record)


def create_app_file_handler(
    log_file: Path | str,
    *,
    max_bytes: int | None = None,
    backups: int | None = None,
    level: int = logging.INFO,
) -> logging.Handler:
    """Создаёт файловый handler (без глобальной установки). Может бросить OSError."""
    install_safe_log_redaction()
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = _AppRotatingFileHandler(
        path,
        maxBytes=max_bytes if max_bytes is not None else settings.app_log_max_bytes,
        backupCount=backups if backups is not None else settings.app_log_backups,
        encoding="utf-8",
        errors="backslashreplace",
    )
    handler.setLevel(level)
    handler.setFormatter(
        UtcLogFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    # Секреты из extra-полей и текста записи, включая traceback.
    handler.addFilter(SensitiveDataFilter())
    handler.addFilter(_NoisyLoggerFilter())
    handler._gigachess_app_handler = True  # type: ignore[attr-defined]
    return handler


def configure_app_logging(
    log_file: Path | str | None = None,
    *,
    max_bytes: int | None = None,
    backups: int | None = None,
    level: int = logging.INFO,
) -> logging.Handler | None:
    """Идемпотентно подключает файловый журнал к root и логгерам uvicorn.

    Вызывается после настройки logging в uvicorn (на startup приложения):
    ``uvicorn.run`` пересоздаёт handler'ы своих логгеров, поэтому просто
    настроить их при импорте недостаточно. При повторном вызове существующий
    handler переиспользуется и переподключается к недостающим логгерам.
    """
    global _handler, _handler_path, _previous_root_level

    install_safe_log_redaction()
    path = Path(log_file if log_file is not None else settings.app_log_file)
    with STATE_LOCK:
        if _handler is not None and _handler_path != str(path):
            _detach_locked()
        if _handler is None:
            try:
                _handler = create_app_file_handler(
                    path, max_bytes=max_bytes, backups=backups, level=level
                )
            except OSError as exc:
                logger.warning("Не удалось открыть журнал приложения %s: %s", path, exc)
                return None
            _handler_path = str(path)

        for name in _TARGET_LOGGERS:
            target = logging.getLogger(name)
            if _handler not in target.handlers:
                target.addHandler(_handler)

        root = logging.getLogger()
        if _previous_root_level is None:
            _previous_root_level = root.level
        if root.level == logging.NOTSET or root.level > level:
            root.setLevel(level)
        return _handler


def _detach_locked() -> None:
    global _handler, _handler_path, _previous_root_level
    handler = _handler
    if handler is not None:
        for name in _TARGET_LOGGERS:
            target = logging.getLogger(name)
            if handler in target.handlers:
                target.removeHandler(handler)
        try:
            handler.close()
        except Exception:  # pragma: no cover - закрытие не должно ронять shutdown
            pass
    _handler = None
    _handler_path = None
    if _previous_root_level is not None:
        logging.getLogger().setLevel(_previous_root_level)
        _previous_root_level = None


def close_app_logging() -> None:
    """Отключает файловый handler (graceful shutdown и тесты)."""
    with STATE_LOCK:
        _detach_locked()
