"""Загрузка справочников паззлов и дебютов из админки.

Справочники живут в JSON-файлах (`backend/knowledge/puzzles.json` и
`openings.json`) и загружаются в `state` при старте сервера. Здесь админ может:

- посмотреть текущее состояние справочников, размеры и бэкапы;
- проверить загружаемый JSON без применения (отчёт об ошибках и статистика);
- применить файл: валидация, бэкап текущей версии (последние 5), атомарная
  замена и hot-reload через `state.load_puzzles()` / `state.load_knowledge()`.

Доступ только для роли admin.
"""

from __future__ import annotations

import os
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.api_gateway import state
from backend.api_gateway.dependecies import require_roles
from backend.api_gateway.upload_security import CATALOG_MAX_BYTES, stream_upload_to_temp
from backend.models.user import User
from backend.services.audit_log import record_audit_event
from backend.services.catalog_validation import validate_catalog_file

router = APIRouter(prefix="/api/admin/catalogs", tags=["admin-catalogs"])

MAX_BACKUPS = 5

CATALOGS: dict[str, dict[str, str]] = {
    "puzzles": {
        "label": "Паззлы (тактика)",
        "filename": "puzzles.json",
        "key": "puzzles",
        "hint": (
            "Массив «puzzles»: id, fen, moves (UCI через пробел), rating, themes. "
            "Каждый паззл проверяется на легальность ходов и отсутствие мата игроку."
        ),
    },
    "openings": {
        "label": "Дебюты",
        "filename": "openings.json",
        "key": "openings",
        "hint": (
            "Массив «openings»: eco, name, pgn, moves (UCI), fens. Каждая линия "
            "проигрывается с начальной позиции и сверяется с fens/fen."
        ),
    },
}

# Применение файлов разных справочников сериализуем: замена и hot-reload
# не должны пересекаться, пока предыдущая загрузка ещё перечитывает файл.
_apply_lock = threading.Lock()


def _kind_spec(kind: str) -> dict[str, str]:
    spec = CATALOGS.get(kind)
    if spec is None:
        raise HTTPException(status_code=404, detail="Справочник не найден")
    return spec


def _catalog_path(kind: str) -> Path:
    if kind == "puzzles":
        return Path(state.PUZZLES_PATH)
    return Path(state.KNOWLEDGE_PATH)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _backup_dir(target: Path) -> Path:
    return target.parent / "backups"


def _backup_files(target: Path) -> list[Path]:
    directory = _backup_dir(target)
    if not directory.is_dir():
        return []
    prefix = f"{target.stem}-"
    return sorted(
        (
            item
            for item in directory.iterdir()
            if item.is_file() and item.name.startswith(prefix) and item.suffix == ".json"
        ),
        key=lambda item: (item.stat().st_mtime, item.name),
        reverse=True,
    )


def _backup_catalog_file(target: Path, now: datetime) -> str | None:
    """Копирует текущий справочник в backups/ и ротирует старые копии."""
    if not target.is_file():
        return None
    directory = _backup_dir(target)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    backup_path = directory / f"{target.stem}-{stamp}.json"
    counter = 1
    while backup_path.exists():
        backup_path = directory / f"{target.stem}-{stamp}-{counter}.json"
        counter += 1
    # copyfile, а не copy2: у копии должно быть своё время создания.
    # mtime ставим по переданному now (сортировка, ротация и дата в списке копий).
    shutil.copyfile(target, backup_path)
    timestamp = now.timestamp()
    os.utime(backup_path, (timestamp, timestamp))
    for old in _backup_files(target)[MAX_BACKUPS:]:
        old.unlink(missing_ok=True)
    return backup_path.name


def _restore_backup(target: Path, backup_path: Path | None) -> None:
    """Возвращает прежний файл на место (или убирает новый, если бэкапа не было)."""
    if backup_path is not None and backup_path.is_file():
        temp_restore = target.with_name(target.name + ".restore")
        shutil.copyfile(backup_path, temp_restore)
        temp_restore.replace(target)
    else:
        target.unlink(missing_ok=True)


def _reload_catalog(kind: str) -> bool:
    if kind == "puzzles":
        return bool(state.load_puzzles())
    return bool(state.load_knowledge())


def _apply_catalog(kind: str, temp_path: Path, now: datetime) -> str | None:
    """Атомарно заменяет файл справочника и перечитывает его в память.

    При неудачной перезагрузке возвращает прежний файл и бросает HTTPException.
    """
    target = _catalog_path(kind)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _apply_lock:
        backup_name = _backup_catalog_file(target, now)
        backup_path = _backup_dir(target) / backup_name if backup_name else None
        temp_path.replace(target)
        if not _reload_catalog(kind):
            _restore_backup(target, backup_path)
            _reload_catalog(kind)
            raise HTTPException(
                status_code=500,
                detail="Справочник не загрузился после замены; восстановлена предыдущая версия.",
            )
        return backup_name


def _catalog_status(kind: str) -> dict[str, Any]:
    spec = CATALOGS[kind]
    path = _catalog_path(kind)
    base = state.puzzle_base if kind == "puzzles" else state.knowledge_base
    loaded = bool(base)
    items = base.get(spec["key"]) if isinstance(base, dict) else None
    source = base.get("source") if isinstance(base, dict) else None
    stat = path.stat() if path.is_file() else None
    backups = [
        {
            "filename": item.name,
            "size_bytes": item.stat().st_size,
            "modified_at": _iso(datetime.fromtimestamp(item.stat().st_mtime, UTC)),
        }
        for item in _backup_files(path)[:MAX_BACKUPS]
    ]
    return {
        "kind": kind,
        "label": spec["label"],
        "filename": path.name,
        "hint": spec["hint"],
        "loaded": loaded,
        "count": len(items) if isinstance(items, list) else 0,
        "source": source if isinstance(source, str) else None,
        "file_exists": stat is not None,
        "size_bytes": stat.st_size if stat else None,
        "modified_at": _iso(datetime.fromtimestamp(stat.st_mtime, UTC)) if stat else None,
        "backups": backups,
        "limits": {"max_bytes": CATALOG_MAX_BYTES, "accepted": "JSON (.json)"},
    }


def _checked_upload(file: UploadFile) -> str:
    name = (file.filename or "").replace("\\", "/").split("/")[-1].strip()
    if not name:
        raise HTTPException(status_code=400, detail="Некорректное имя файла")
    if not name.lower().endswith(".json"):
        raise HTTPException(status_code=415, detail="Разрешены только JSON-файлы (.json)")
    return name


@router.get("")
async def list_catalogs(_: User = Depends(require_roles("admin"))):
    """Состояние справочников паззлов и дебютов для администратора."""
    return {"catalogs": [_catalog_status(kind) for kind in CATALOGS]}


@router.post("/{kind}/validate")
async def validate_catalog(
    kind: str,
    file: UploadFile = File(...),
    _: User = Depends(require_roles("admin")),
):
    """Проверка загружаемого JSON без применения файла."""
    spec = _kind_spec(kind)
    _checked_upload(file)
    target = _catalog_path(kind)
    temp_path, _, _ = await stream_upload_to_temp(
        file,
        max_bytes=CATALOG_MAX_BYTES,
        suffix=".json",
        directory=target.parent,
    )
    try:
        report = await run_in_threadpool(validate_catalog_file, kind, temp_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return {"kind": kind, "label": spec["label"], "report": report}


@router.post("/{kind}")
async def upload_catalog(
    kind: str,
    file: UploadFile = File(...),
    admin: User = Depends(require_roles("admin")),
):
    """Валидация, бэкап и атомарная замена справочника с hot-reload."""
    spec = _kind_spec(kind)
    uploaded_filename = _checked_upload(file)
    target = _catalog_path(kind)
    temp_path, size, _ = await stream_upload_to_temp(
        file,
        max_bytes=CATALOG_MAX_BYTES,
        suffix=".json",
        directory=target.parent,
    )
    try:
        report = await run_in_threadpool(validate_catalog_file, kind, temp_path)
        if not report["valid"]:
            first_error = report["errors"][0] if report["errors"] else "неизвестная ошибка"
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Справочник не применён: ошибок {report['error_count']}. "
                    f"{first_error}"
                ),
            )
        backup_name = await run_in_threadpool(
            _apply_catalog, kind, temp_path, datetime.now(UTC)
        )
    finally:
        temp_path.unlink(missing_ok=True)

    count = int(report["stats"].get("count", 0))
    record_audit_event(
        "admin.catalog_uploaded",
        actor_user_id=getattr(admin, "id", None),
        actor_login=getattr(admin, "login", None),
        summary=f"Загружен справочник «{spec['label']}»: {count} записей",
        meta={
            "kind": kind,
            "filename": uploaded_filename,
            "count": count,
            "size_bytes": size,
            "backup": backup_name,
        },
    )
    return {
        "catalog": _catalog_status(kind),
        "report": report,
        "backup": backup_name,
        "uploaded_filename": uploaded_filename,
    }


@router.get("/{kind}/download")
async def download_catalog(
    kind: str,
    _: User = Depends(require_roles("admin")),
):
    """Скачивание текущего файла справочника."""
    _kind_spec(kind)
    target = _catalog_path(kind)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Файл справочника не найден")
    response = FileResponse(target, media_type="application/json", filename=target.name)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response
