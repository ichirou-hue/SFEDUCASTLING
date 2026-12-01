"""Private administrator document library; never exposed through static files."""

from __future__ import annotations

import io
import os
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_admin
from backend.config.settings import BASE_DIR
from backend.db.session import get_db
from backend.models.admin_document import AdminDocument
from backend.models.user import User

router = APIRouter(prefix="/api/admin/internal-documents", tags=["admin-documents"])
MAX_DOCUMENT_BYTES = 20 * 1024 * 1024
STORAGE_DIR = Path(os.environ.get("ADMIN_DOCUMENTS_DIR") or BASE_DIR / "data" / "admin_documents")
TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".txt": "text/plain",
}
REQUIRED_OFFICE_PART = {
    ".docx": "word/document.xml",
    ".xlsx": "xl/workbook.xml",
    ".pptx": "ppt/presentation.xml",
}


def _checked_filename(name: str | None) -> tuple[str, str]:
    safe = (name or "").replace("\\", "/").split("/")[-1].strip()
    if not safe or len(safe) > 200 or safe in (".", "..") or any(ord(c) < 32 for c in safe):
        raise HTTPException(status_code=400, detail="Некорректное имя файла")
    ext = Path(safe).suffix.lower()
    if ext not in TYPES:
        raise HTTPException(status_code=415, detail="Разрешены только PDF, DOCX, XLSX, PPTX и TXT")
    return safe, ext


def _validate_bytes(data: bytes, ext: str) -> None:
    if not data:
        raise HTTPException(status_code=400, detail="Пустой файл")
    if len(data) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="Размер файла превышает 20 МБ")
    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="Файл не является PDF")
    elif ext == ".txt":
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="TXT должен быть в UTF-8") from exc
    else:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                files = set(archive.namelist())
                if "[Content_Types].xml" not in files or REQUIRED_OFFICE_PART[ext] not in files:
                    raise HTTPException(status_code=415, detail="Некорректный формат Office")
                if any(part.lower().endswith("vbaproject.bin") for part in files):
                    raise HTTPException(status_code=415, detail="Документы с макросами запрещены")
        except (zipfile.BadZipFile, ValueError, OSError) as exc:
            raise HTTPException(status_code=415, detail="Некорректный формат Office") from exc


def _public(doc: AdminDocument) -> dict:
    date = doc.created_at
    if date is not None and date.tzinfo is None:
        date = date.replace(tzinfo=UTC)
    return {
        "id": doc.id,
        "filename": doc.filename,
        "size_bytes": doc.size_bytes,
        "content_type": doc.content_type,
        "uploaded_by_id": doc.uploaded_by_id,
        "created_at": date.isoformat() if date else None,
    }


@router.get("")
async def list_internal_documents(
    _: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    items = (
        await db.scalars(select(AdminDocument).order_by(AdminDocument.created_at.desc(), AdminDocument.id.desc()))
    ).all()
    return {"documents": [_public(item) for item in items]}


@router.post("", status_code=201)
async def upload_internal_document(
    file: UploadFile = File(...),
    admin: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    filename, ext = _checked_filename(file.filename)
    try:
        data = await file.read(MAX_DOCUMENT_BYTES + 1)
    finally:
        await file.close()
    _validate_bytes(data, ext)

    document_id = uuid.uuid4().hex
    storage_key = document_id + ext
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = STORAGE_DIR / storage_key
    with path.open("xb") as output:
        output.write(data)
    doc = AdminDocument(
        id=document_id,
        filename=filename,
        storage_key=storage_key,
        content_type=TYPES[ext],
        size_bytes=len(data),
        uploaded_by_id=admin.id,
        created_at=datetime.now(UTC),
    )
    db.add(doc)
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        path.unlink(missing_ok=True)
        raise
    return {"document": _public(doc)}


@router.get("/{document_id}/download")
async def download_internal_document(
    document_id: str,
    _: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    doc = await db.get(AdminDocument, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    path = STORAGE_DIR / doc.storage_key
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Файл документа не найден")
    return FileResponse(
        path,
        filename=doc.filename,
        media_type="application/octet-stream",
        content_disposition_type="attachment",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.delete("/{document_id}")
async def delete_internal_document(
    document_id: str,
    _: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    doc = await db.get(AdminDocument, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    path = STORAGE_DIR / doc.storage_key
    await db.delete(doc)
    await db.commit()
    path.unlink(missing_ok=True)
    return {"ok": True}
