"""Defense-in-depth against leaking credentials through Python console logs.

We never log incoming HTTP headers intentionally.  This module redacts common
secret representations in standard logging records (including traceback text)
and console print() output.  It cannot intercept native writes to file
handles, bytes written directly via os.write, or logs emitted by an external
reverse proxy: audit those separately.
"""

from __future__ import annotations

import builtins
import logging
import re
import sys
import traceback
from typing import Any

# A token following a Bearer scheme is always a credential, wherever it occurs.
_BEARER = re.compile(r"(?i)\b(Bearer)[ \t]+[A-Za-z0-9._~+/%=\-]+")
# HTTP header lines, dictionaries and diagnostic reprs.  Header names may be
# quoted or prefixed by a b (bytes repr).
_HEADER = re.compile(
    r"(?i)((?:b?['\"])?(?:authorization|proxy-authorization|cookie|set-cookie|x-api-key)"
    r"(?:['\"])?\s*[:=]\s*)(?:b?['\"][^'\"\r\n]*['\"]|[^,\r\n}\]]+)"
)
# Also guard OAuth codes and tokens which might appear in an access-log URL.
_QUERY = re.compile(r"(?i)([?&](?:access_token|refresh_token|id_token|token|code|state)=)[^&\s\"']+")
# Do not print sensitive JSON request/response fields in debug messages.
_FIELDS = re.compile(
    r"(?i)((?:b?['\"])?(?:access_token|refresh_token|id_token|jwt|password|client_secret|api_key)"
    r"(?:['\"])?\s*[:=]\s*)(?:b?['\"][^'\"\r\n]*['\"]|[^,\s\r\n}\]]+)"
)
# JWTs themselves, even if an accidental log omitted the word 'Bearer'.
_JWT = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])")

class SensitiveDataFilter(logging.Filter):
    """Redact structured `extra` fields added after LogRecordFactory runs.

    Attach to any custom file/network handler that is installed after startup.
    Existing root/uvicorn handlers are attached automatically at install.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        for name, value in tuple(record.__dict__.items()):
            if name.lower() in {
                "headers", "request_headers", "authorization", "cookie", "cookies",
                "set_cookie", "proxy_authorization", "x_api_key",
            }:
                record.__dict__[name] = "[REDACTED]"
            elif name.lower().endswith("token") and value is not None:
                record.__dict__[name] = "[REDACTED]"
            elif isinstance(value, str):
                clean = redact_sensitive(value)
                if clean != value:
                    record.__dict__[name] = clean
        return True


def protect_current_handlers() -> None:
    """Protect Uvicorn, root, and library log handlers already configured."""
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "fastapi", "httpx", "httpcore"):
        for handler in logging.getLogger(name).handlers:
            if not any(isinstance(item, SensitiveDataFilter) for item in handler.filters):
                handler.addFilter(SensitiveDataFilter())
    if logging.lastResort and not any(isinstance(f, SensitiveDataFilter) for f in logging.lastResort.filters):
        logging.lastResort.addFilter(SensitiveDataFilter())


_INSTALLED = False
_ORIGINAL_FACTORY: Any = None
_ORIGINAL_PRINT: Any = None


def redact_sensitive(value: Any) -> str:
    text = str(value)
    text = _BEARER.sub(r"\1 [REDACTED]", text)
    text = _HEADER.sub(r"\1[REDACTED]", text)
    text = _FIELDS.sub(r"\1[REDACTED]", text)
    text = _QUERY.sub(r"\1[REDACTED]", text)
    return _JWT.sub("[REDACTED-JWT]", text)


def install_safe_log_redaction() -> None:
    """Idempotently protect new Python logging records and console print().

    LogRecordFactory covers uvicorn logging and newly-created log handlers,
    unlike a Filter only installed on the current root handler.  Exception
    details are serialized and redacted before any formatter/handler sees them.
    """
    global _INSTALLED, _ORIGINAL_FACTORY, _ORIGINAL_PRINT
    if _INSTALLED:
        return
    _ORIGINAL_FACTORY = logging.getLogRecordFactory()
    _ORIGINAL_PRINT = builtins.print

    def safe_record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = _ORIGINAL_FACTORY(*args, **kwargs)
        # Uvicorn's AccessFormatter UNPACKS the original five positional
        # arguments; replacing record.args=() would crash access logging.
        if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
            record.args = tuple(
                redact_sensitive(value) if isinstance(value, str) else value
                for value in record.args
            )
        else:
            try:
                message = record.getMessage()
            except Exception:
                message = str(record.msg)
            cleaned = redact_sensitive(message)
            # Keep original msg/args for third-party formatters unless there
            # is actually sensitive content.  Avoid unnecessary changes.
            if cleaned != message:
                record.msg = cleaned
                record.args = ()
        if record.stack_info:
            cleaned_stack = redact_sensitive(record.stack_info)
            if cleaned_stack != record.stack_info:
                record.stack_info = cleaned_stack
        if record.exc_info:
            exc_type, exc_value, exc_tb = record.exc_info
            rendered = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            sanitized = redact_sensitive(rendered)
            if sanitized != rendered:
                # Standard formatters will append the redacted traceback. Do
                # not let them regenerate the original unredacted exception.
                record.exc_text = sanitized
                record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_sensitive(record.exc_text)
        return record

    def safe_console_print(*values: Any, **kwargs: Any) -> None:
        # Avoid altering deliberate writes to data files; redact only console
        # printing.  This covers the project's many print(...) diagnostics.
        target = kwargs.get("file", None)
        if target is not None and target not in (sys.stdout, sys.stderr):
            return _ORIGINAL_PRINT(*values, **kwargs)
        separator = kwargs.get("sep", " ")
        if separator is None:
            separator = " "
        try:
            rendered = str(separator).join(str(value) for value in values)
        except Exception:
            rendered = "[unprintable diagnostic]"
        kwargs.pop("sep", None)
        return _ORIGINAL_PRINT(redact_sensitive(rendered), **kwargs)

    logging.setLogRecordFactory(safe_record_factory)
    builtins.print = safe_console_print
    protect_current_handlers()
    _INSTALLED = True
