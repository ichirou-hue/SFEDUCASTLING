"""Private administrator document library; never exposed through static files.

Also manages replacements for the three public legal documents linked from the
site footer (terms, privacy, consent).  Public files are served only through
the dedicated public endpoint, which falls back to the bundled PDFs.
"""

from __future__ import annotations

import io
import os
import re
import uuid
import zipfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.upload_security import stream_upload_to_temp, looks_like_svg
from backend.api_gateway.dependecies import get_current_admin
from backend.config.settings import BASE_DIR
from backend.db.session import get_db
from backend.models.admin_document import AdminDocument
from backend.models.user import User
from backend.services.audit_log import record_audit_event

router = APIRouter(prefix="/api/admin/internal-documents", tags=["admin-documents"])
site_router = APIRouter(prefix="/api/admin/site-documents", tags=["admin-documents"])
public_router = APIRouter(prefix="/api/legal-documents", tags=["legal-documents"])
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
# Слоты публичных документов футера. Ключи совпадают с frontend/src/legalDocs.js.
SITE_DOCUMENTS = {
    "terms": {
        "label": "Условия использования",
        "default_filename": "03_Uslovia_ispolzovania.pdf",
    },
    "privacy": {
        "label": "Политика конфиденциальности",
        "default_filename": "01_Politika_konfidentsialnosti.pdf",
    },
    "consent": {
        "label": "Согласие на обработку персональных данных",
        "default_filename": "02_Soglasie_na_obrabotku_PD.pdf",
    },
}
DEFAULT_DOCUMENTS_DIRS = (
    BASE_DIR / "frontend" / "dist" / "documents",
    BASE_DIR / "frontend" / "public" / "documents",
)
PREVIEW_TEXT_LIMIT = 60_000
PREVIEW_XML_LIMIT = 8 * 1024 * 1024


def _slot_spec(slot: str) -> dict[str, str]:
    spec = SITE_DOCUMENTS.get(slot)
    if spec is None:
        raise HTTPException(status_code=404, detail="Документ сайта не найден")
    return spec


def _default_document_path(filename: str) -> Path | None:
    for directory in DEFAULT_DOCUMENTS_DIRS:
        path = directory / filename
        if path.is_file():
            return path
    return None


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


def _validate_document_on_disk(path: Path, ext: str, prefix: bytes) -> None:
    """Validate allowed formats without materializing a 20 MiB file in RAM."""
    import codecs
    if looks_like_svg(prefix):
        raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
    if ext == ".pdf":
        if not prefix.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="Файл не является PDF")
    elif ext == ".txt":
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        try:
            with path.open("rb") as src:
                while chunk := src.read(65536):
                    decoder.decode(chunk, final=False)
                decoder.decode(b"", final=True)
        except UnicodeError as exc:
            raise HTTPException(status_code=415, detail="TXT должен быть в UTF-8") from exc
    else:
        if not prefix.startswith(b"PK"):
            raise HTTPException(status_code=415, detail="Некорректная сигнатура Office-файла")
        try:
            with zipfile.ZipFile(path) as archive:
                parts = set(archive.namelist())
                if "[Content_Types].xml" not in parts or REQUIRED_OFFICE_PART[ext] not in parts:
                    raise HTTPException(status_code=415, detail="Некорректный формат Office")
                if any(name.lower().endswith(".svg") for name in parts):
                    raise HTTPException(status_code=415, detail="Вложенные SVG запрещены")
                if any(name.lower().endswith("vbaproject.bin") for name in parts):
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
        "slot": doc.slot,
        "uploaded_by_id": doc.uploaded_by_id,
        "created_at": date.isoformat() if date else None,
    }


def _site_document_public(slot: str, spec: dict[str, str], doc: AdminDocument | None) -> dict:
    return {
        "slot": slot,
        "label": spec["label"],
        "default_filename": spec["default_filename"],
        "url": f"/api/legal-documents/{slot}",
        "is_custom": doc is not None,
        "document": _public(doc) if doc is not None else None,
    }


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _read_zip_xml(archive: zipfile.ZipFile, member: str) -> ET.Element:
    with archive.open(member) as src:
        data = src.read(PREVIEW_XML_LIMIT + 1)
    if len(data) > PREVIEW_XML_LIMIT:
        raise HTTPException(status_code=422, detail="Документ слишком большой для предпросмотра")
    return ET.fromstring(data)


def _extract_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        root = _read_zip_xml(archive, "word/document.xml")
    lines = []
    total = 0
    for paragraph in root.iter():
        if _local_name(paragraph.tag) != "p":
            continue
        parts = []
        for node in paragraph.iter():
            tag = _local_name(node.tag)
            if tag == "t" and node.text:
                parts.append(node.text)
            elif tag == "tab":
                parts.append("\t")
            elif tag in {"br", "cr"}:
                parts.append("\n")
        line = "".join(parts).strip()
        if line:
            lines.append(line)
            total += len(line)
            if total > PREVIEW_TEXT_LIMIT:
                break
    return "\n".join(lines)


def _extract_pptx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        slides = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),
        )
        chunks = []
        total = 0
        for index, member in enumerate(slides, start=1):
            root = _read_zip_xml(archive, member)
            lines = []
            for paragraph in root.iter():
                if _local_name(paragraph.tag) != "p":
                    continue
                text = "".join(
                    node.text or "" for node in paragraph.iter() if _local_name(node.tag) == "t"
                ).strip()
                if text:
                    lines.append(text)
            block = f"Слайд {index}\n" + "\n".join(lines)
            chunks.append(block)
            total += len(block)
            if total > PREVIEW_TEXT_LIMIT:
                break
    return "\n\n".join(chunks)


def _extract_xlsx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = _read_zip_xml(archive, "xl/sharedStrings.xml")
            for item in root:
                if _local_name(item.tag) != "si":
                    continue
                shared.append(
                    "".join(node.text or "" for node in item.iter() if _local_name(node.tag) == "t")
                )
        sheet_names = []
        if "xl/workbook.xml" in names:
            root = _read_zip_xml(archive, "xl/workbook.xml")
            for node in root.iter():
                if _local_name(node.tag) == "sheet":
                    sheet_names.append(node.attrib.get("name") or f"Лист {len(sheet_names) + 1}")
        sheets = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),
        )
        chunks = []
        total = 0
        for index, member in enumerate(sheets):
            root = _read_zip_xml(archive, member)
            rows = []
            rows_total = 0
            for row in root.iter():
                if _local_name(row.tag) != "row":
                    continue
                cells = []
                for cell in row:
                    if _local_name(cell.tag) != "c":
                        continue
                    cell_type = cell.attrib.get("t")
                    if cell_type == "inlineStr":
                        value = "".join(
                            node.text or "" for node in cell.iter() if _local_name(node.tag) == "t"
                        )
                    else:
                        raw = ""
                        for child in cell:
                            if _local_name(child.tag) == "v":
                                raw = child.text or ""
                                break
                        if cell_type == "s":
                            try:
                                value = shared[int(raw)]
                            except (ValueError, IndexError):
                                value = raw
                        elif cell_type == "b":
                            value = "TRUE" if raw == "1" else "FALSE"
                        else:
                            value = raw
                    if value:
                        cells.append(value)
                if cells:
                    line = "\t".join(cells)
                    rows.append(line)
                    rows_total += len(line)
                    if rows_total > PREVIEW_TEXT_LIMIT:
                        break
            title = sheet_names[index] if index < len(sheet_names) else f"Лист {index + 1}"
            block = f"Лист: {title}\n" + "\n".join(rows)
            chunks.append(block)
            total += len(block)
            if total > PREVIEW_TEXT_LIMIT:
                break
    return "\n\n".join(chunks)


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
    admin_id, admin_login = getattr(admin, "id", None), getattr(admin, "login", None)
    temp_path, size, prefix = await stream_upload_to_temp(
        file, max_bytes=MAX_DOCUMENT_BYTES, suffix=ext, directory=STORAGE_DIR,
    )
    final_path = None
    try:
        if looks_like_svg(prefix):
            raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
        _validate_document_on_disk(temp_path, ext, prefix)
        document_id = uuid.uuid4().hex
        storage_key = document_id + ext
        final_path = STORAGE_DIR / storage_key
        temp_path.replace(final_path)
        doc = AdminDocument(
            id=document_id, filename=filename, storage_key=storage_key,
            content_type=TYPES[ext], size_bytes=size,
            uploaded_by_id=admin.id, created_at=datetime.now(UTC),
        )
        db.add(doc)
        try:
            await db.commit()
        except Exception:
            await db.rollback()
            final_path.unlink(missing_ok=True)
            raise
        record_audit_event(
            "admin.document_uploaded",
            actor_user_id=admin_id,
            actor_login=admin_login,
            summary=f"Загружен внутренний документ: {filename}",
            meta={
                "document_id": document_id,
                "filename": filename,
                "size_bytes": size,
            },
        )
        return {"document": _public(doc)}
    finally:
        temp_path.unlink(missing_ok=True)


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


@router.get("/{document_id}/preview")
async def preview_internal_document(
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
    ext = Path(doc.filename).suffix.lower()
    if ext == ".pdf":
        return FileResponse(
            path,
            filename=doc.filename,
            media_type="application/pdf",
            content_disposition_type="inline",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    try:
        if ext == ".txt":
            with path.open("r", encoding="utf-8", errors="replace") as src:
                content = src.read(PREVIEW_TEXT_LIMIT + 1)
        elif ext == ".docx":
            content = _extract_docx_text(path)
        elif ext == ".xlsx":
            content = _extract_xlsx_text(path)
        elif ext == ".pptx":
            content = _extract_pptx_text(path)
        else:
            raise HTTPException(status_code=415, detail="Предпросмотр этого формата недоступен")
    except HTTPException:
        raise
    except (zipfile.BadZipFile, ET.ParseError, KeyError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Не удалось подготовить предпросмотр документа") from exc
    truncated = len(content) > PREVIEW_TEXT_LIMIT
    if truncated:
        content = content[:PREVIEW_TEXT_LIMIT]
    return {
        "preview_type": "text",
        "content": content,
        "truncated": truncated,
        "filename": doc.filename,
    }


@router.delete("/{document_id}")
async def delete_internal_document(
    document_id: str,
    admin: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    doc = await db.get(AdminDocument, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    path = STORAGE_DIR / doc.storage_key
    filename = doc.filename
    admin_id, admin_login = getattr(admin, "id", None), getattr(admin, "login", None)
    await db.delete(doc)
    await db.commit()
    path.unlink(missing_ok=True)
    record_audit_event(
        "admin.document_deleted",
        actor_user_id=admin_id,
        actor_login=admin_login,
        summary=f"Удалён внутренний документ: {filename}",
        meta={"document_id": document_id, "filename": filename},
    )
    return {"ok": True}


@site_router.get("")
async def list_site_documents(
    _: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    items = (
        await db.scalars(select(AdminDocument).where(AdminDocument.slot.is_not(None)))
    ).all()
    by_slot = {item.slot: item for item in items}
    return {
        "documents": [
            _site_document_public(slot, spec, by_slot.get(slot))
            for slot, spec in SITE_DOCUMENTS.items()
        ]
    }


@site_router.post("/{slot}", status_code=201)
async def upload_site_document(
    slot: str,
    file: UploadFile = File(...),
    admin: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    _slot_spec(slot)
    filename, ext = _checked_filename(file.filename)
    admin_id, admin_login = getattr(admin, "id", None), getattr(admin, "login", None)
    if ext != ".pdf":
        await file.close()
        raise HTTPException(status_code=415, detail="Для документа сайта разрешён только PDF")
    temp_path, size, prefix = await stream_upload_to_temp(
        file, max_bytes=MAX_DOCUMENT_BYTES, suffix=ext, directory=STORAGE_DIR,
    )
    final_path = None
    old_path = None
    try:
        if looks_like_svg(prefix):
            raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
        _validate_document_on_disk(temp_path, ext, prefix)
        document_id = uuid.uuid4().hex
        storage_key = document_id + ext
        final_path = STORAGE_DIR / storage_key
        temp_path.replace(final_path)
        existing = await db.scalar(select(AdminDocument).where(AdminDocument.slot == slot))
        if existing is not None:
            old_path = STORAGE_DIR / existing.storage_key
            await db.delete(existing)
            await db.flush()
        doc = AdminDocument(
            id=document_id, filename=filename, storage_key=storage_key, slot=slot,
            content_type="application/pdf", size_bytes=size,
            uploaded_by_id=admin.id, created_at=datetime.now(UTC),
        )
        db.add(doc)
        try:
            await db.commit()
        except Exception:
            await db.rollback()
            final_path.unlink(missing_ok=True)
            raise
        if old_path is not None:
            old_path.unlink(missing_ok=True)
        record_audit_event(
            "admin.site_document_uploaded",
            actor_user_id=admin_id,
            actor_login=admin_login,
            summary=f"Обновлён документ сайта «{SITE_DOCUMENTS[slot]['label']}»: {filename}",
            meta={
                "slot": slot,
                "document_id": document_id,
                "filename": filename,
                "size_bytes": size,
            },
        )
        return {"document": _public(doc), "slot": slot}
    finally:
        temp_path.unlink(missing_ok=True)


@site_router.delete("/{slot}")
async def reset_site_document(
    slot: str,
    admin: User = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
):
    _slot_spec(slot)
    existing = await db.scalar(select(AdminDocument).where(AdminDocument.slot == slot))
    if existing is None:
        return {"ok": True, "slot": slot}
    path = STORAGE_DIR / existing.storage_key
    filename = existing.filename
    admin_id, admin_login = getattr(admin, "id", None), getattr(admin, "login", None)
    await db.delete(existing)
    await db.commit()
    path.unlink(missing_ok=True)
    record_audit_event(
        "admin.site_document_reset",
        actor_user_id=admin_id,
        actor_login=admin_login,
        summary=f"Сброшен документ сайта «{SITE_DOCUMENTS[slot]['label']}»: {filename}",
        meta={"slot": slot, "filename": filename},
    )
    return {"ok": True, "slot": slot}


@public_router.get("/{slot}")
async def public_legal_document(
    slot: str,
    db: AsyncSession = Depends(get_db),
):
    spec = _slot_spec(slot)
    doc = await db.scalar(select(AdminDocument).where(AdminDocument.slot == slot))
    if doc is not None:
        path = STORAGE_DIR / doc.storage_key
        if path.is_file():
            return FileResponse(
                path,
                filename=doc.filename,
                media_type="application/pdf",
                content_disposition_type="inline",
                headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
            )
    default_path = _default_document_path(spec["default_filename"])
    if default_path is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    return FileResponse(
        default_path,
        filename=spec["default_filename"],
        media_type="application/pdf",
        content_disposition_type="inline",
        headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
    )
