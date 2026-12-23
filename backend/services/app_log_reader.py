"""Чтение и фильтрация файлового журнала приложения для админки.

Файл пишет ``backend.api_gateway.app_logging`` (RotatingFileHandler:
``app.log``, ``app.log.1``, ...). Здесь он разбирается обратно в записи:
многострочные сообщения и traceback склеиваются с первой строкой записи.
Чтение идёт от новых записей к старым, поэтому период можно обрезать, не
дочитывая старые ротации.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.config.settings import settings

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_LEVEL_VALUES = {name: index for index, name in enumerate(LEVELS, start=1)}

_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z) "
    r"(DEBUG|INFO|WARNING|ERROR|CRITICAL) ([^:]+): ?(.*)$"
)
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

# Строка access-лога uvicorn: '127.0.0.1:123 - "GET /api/x?y=1 HTTP/1.1" 403'.
_ACCESS_LINE_RE = re.compile(
    r'^[^\s]+ - "(?P<method>[A-Z]+) (?P<target>\S+) HTTP/[0-9.]+" '
    r'(?P<status>[1-5][0-9]{2})(?:\s+.*)?$'
)
MAX_HTTP_ENDPOINTS = 10


def _parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, _TIMESTAMP_FORMAT).replace(tzinfo=UTC)


def _access_request(record: dict[str, Any]) -> tuple[str, str, int] | None:
    """Метод, путь (без query-строки) и HTTP-код из записи uvicorn.access."""
    if record.get("logger") != "uvicorn.access":
        return None
    match = _ACCESS_LINE_RE.match(str(record.get("message") or ""))
    if match is None:
        return None
    target = match.group("target")
    return match.group("method"), target.split("?", 1)[0], int(match.group("status"))


def _log_files(log_file: Path) -> list[Path]:
    """Существующие файлы журнала от новых к старым (текущий, .1, .2, ...)."""
    files: list[Path] = []
    if log_file.is_file():
        files.append(log_file)
    index = 1
    while True:
        backup = log_file.with_name(f"{log_file.name}.{index}")
        if not backup.is_file():
            break
        files.append(backup)
        index += 1
    return files


def _parse_file(path: Path) -> list[dict[str, Any]]:
    """Разбирает один файл в хронологическом порядке."""
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    continuation: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as source:
            for raw_line in source:
                line = raw_line.rstrip("\r\n")
                match = _LINE_RE.match(line)
                if match:
                    if current is not None:
                        details = "\n".join(continuation).strip("\n")
                        current["details"] = details or None
                        records.append(current)
                    timestamp, level, logger_name, message = match.groups()
                    try:
                        created_at = _parse_timestamp(timestamp)
                    except ValueError:
                        created_at = None
                    current = {
                        "created_at": created_at,
                        "level": level,
                        "logger": logger_name.strip(),
                        "message": message,
                        "details": None,
                    }
                    continuation = []
                elif current is not None:
                    continuation.append(line)
    except OSError:
        return []
    if current is not None:
        details = "\n".join(continuation).strip("\n")
        current["details"] = details or None
        records.append(current)
    # Записи с нечитаемым временем не показываем: фильтр по периоду и
    # сортировка по времени иначе были бы недостоверны.
    return [record for record in records if record["created_at"] is not None]


def read_app_logs(
    log_file: Path | str | None = None,
    *,
    level: str | None = None,
    days: int = 7,
    query: str | None = None,
    limit: int = 50,
    offset: int = 0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Возвращает отфильтрованную страницу записей журнала (новые сверху)."""
    if not 1 <= days <= 90:
        raise ValueError("days должен быть от 1 до 90")
    if limit < 1 or limit > 200:
        raise ValueError("limit должен быть от 1 до 200")
    if offset < 0:
        raise ValueError("offset не может быть отрицательным")

    min_level: int | None = None
    if level is not None:
        normalized_level = str(level).strip().upper()
        if normalized_level not in _LEVEL_VALUES:
            raise ValueError("Недопустимый уровень логирования")
        min_level = _LEVEL_VALUES[normalized_level]

    path = Path(log_file if log_file is not None else settings.app_log_file)
    files = _log_files(path)
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    else:
        current = current.astimezone(UTC)
    cutoff = current - timedelta(days=days)

    needle = (query or "").strip().casefold()
    matched: list[dict[str, Any]] = []
    total = 0
    stop = False
    # Сводка по уровням: период + поиск, но без фильтра min_level - клик по
    # блоку уровня не должен обнулять счётчики соседних блоков.
    by_level: dict[str, int] = {name: 0 for name in LEVELS}
    summary_total = 0
    # HTTP-сводка по тем же правилам (период + поиск, без level-фильтра).
    http_requests = 0
    http_by_status: dict[int, int] = {}
    http_by_class = {"4xx": 0, "5xx": 0}
    http_pairs: dict[tuple[int, str, str], dict[str, Any]] = {}

    for file_path in files:
        for record in reversed(_parse_file(file_path)):
            created_at: datetime = record["created_at"]
            if created_at < cutoff:
                stop = True
                break
            if needle:
                haystack = "\n".join(
                    part for part in (record["message"], record["details"] or "", record["logger"]) if part
                ).casefold()
                if needle not in haystack:
                    continue
            level_name = record["level"]
            if level_name in by_level:
                by_level[level_name] += 1
            summary_total += 1
            access = _access_request(record)
            if access is not None:
                method, path, status = access
                http_requests += 1
                http_by_status[status] = http_by_status.get(status, 0) + 1
                if 500 <= status <= 599:
                    http_by_class["5xx"] += 1
                elif 400 <= status <= 499:
                    http_by_class["4xx"] += 1
                if status >= 400:
                    pair_key = (status, method, path)
                    pair = http_pairs.get(pair_key)
                    if pair is None:
                        pair = {
                            "status": status,
                            "method": method,
                            "path": path,
                            "count": 0,
                            "last_at": created_at,
                        }
                        http_pairs[pair_key] = pair
                    pair["count"] += 1
                    if created_at > pair["last_at"]:
                        pair["last_at"] = created_at
            if min_level is not None and _LEVEL_VALUES[level_name] < min_level:
                continue
            if offset <= total < offset + limit:
                matched.append({
                    "created_at": created_at.isoformat(),
                    "level": record["level"],
                    "logger": record["logger"],
                    "message": record["message"],
                    "details": record["details"],
                })
            total += 1
        if stop:
            break

    ordered_pairs = sorted(
        http_pairs.values(),
        key=lambda pair: (-pair["count"], -pair["last_at"].timestamp()),
    )
    http_summary = {
        "requests": http_requests,
        "by_class": http_by_class,
        "by_status": {str(code): count for code, count in sorted(http_by_status.items())},
        "endpoints": [
            {
                "status": pair["status"],
                "method": pair["method"],
                "path": pair["path"],
                "count": pair["count"],
                "last_at": pair["last_at"].isoformat(),
            }
            for pair in ordered_pairs[:MAX_HTTP_ENDPOINTS]
        ],
        "pairs": len(ordered_pairs),
    }

    return {
        "items": matched,
        "total": total,
        "available": bool(files),
        "pagination": {
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(matched) < total,
        },
        "filters": {"levels": list(LEVELS)},
        "retention_days": days,
        "summary": {"by_level": by_level, "total": summary_total, "http": http_summary},
    }
