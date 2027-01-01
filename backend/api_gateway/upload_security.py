"""Bounded multipart upload parsing and server-side file content validation.

The ASGI guard rejects oversized bodies *before* FastAPI parses the multipart
payload.  A 1 MiB SpooledTemporaryFile bounds in-memory buffering and spills
larger accepted bodies to disk.  Endpoint checks then enforce the actual file
size independently of multipart overhead, and validate bytes on disk.
"""

from __future__ import annotations

import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any, BinaryIO

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.responses import JSONResponse

PGN_MAX_BYTES = 5 * 1024 * 1024
IMAGE_MAX_BYTES = 10 * 1024 * 1024
DOCUMENT_MAX_BYTES = 20 * 1024 * 1024
CATALOG_MAX_BYTES = 32 * 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 256 * 1024
CHUNK_BYTES = 64 * 1024
MEMORY_SPOOL_BYTES = 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

# POST only: never interfere with downloads or other API endpoints.
_BODY_LIMITS = {
    "/api/avatars/me": 5 * 1024 * 1024 + MULTIPART_OVERHEAD_BYTES,
    "/api/parse-pgn": PGN_MAX_BYTES + MULTIPART_OVERHEAD_BYTES,
    "/api/analyze-image": IMAGE_MAX_BYTES + MULTIPART_OVERHEAD_BYTES,
    "/api/admin/internal-documents": DOCUMENT_MAX_BYTES + MULTIPART_OVERHEAD_BYTES,
}
_SITE_DOCUMENT_PREFIX = "/api/admin/site-documents/"
_CATALOG_PREFIX = "/api/admin/catalogs/"

# An SVG document is executable XML in many contexts; never accept it in
# any file upload, even renamed as *.txt, *.pgn, or *.png.
_SVG_RE = re.compile(rb"<\s*(?:[\w.-]+:)?svg(?:\s|/|>)", re.IGNORECASE)


def looks_like_svg(prefix: bytes) -> bool:
    return bool(_SVG_RE.search(prefix[:16384]))


async def stream_upload_to_temp(
    file: UploadFile,
    *,
    max_bytes: int,
    suffix: str = "",
    directory: Path | None = None,
) -> tuple[Path, int, bytes]:
    """Stream a file in bounded chunks; clean up on every error.

    Return (temporary path, byte count, first 16 KiB). Caller *must* unlink
    the returned path in a finally block after reading or moving it.
    """
    path: Path | None = None
    succeeded = False
    total = 0
    prefix = bytearray()
    try:
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=suffix, prefix="gigachess-upload-",
            dir=directory, delete=False,
        ) as out:
            path = Path(out.name)
            while True:
                # Never call read() without a size; no large in-memory bytes.
                chunk = await file.read(min(CHUNK_BYTES, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail="Файл превышает допустимый размер")
                if len(prefix) < 16384:
                    prefix.extend(chunk[:16384 - len(prefix)])
                out.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Пустой файл")
        if looks_like_svg(bytes(prefix)):
            raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
        succeeded = True
        return path, total, bytes(prefix)
    finally:
        await file.close()
        if not succeeded and path is not None:
            path.unlink(missing_ok=True)


def check_pgn_prefix(prefix: bytes) -> None:
    """PGN has no magic bytes: reject binary content before syntax parsing."""
    if looks_like_svg(prefix):
        raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
    # Reject known non-text file signatures and control bytes. Latin1 and
    # Windows-1251 human names remain possible in the rest of the text.
    signatures = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM", b"%PDF-", b"PK\x03\x04", b"RIFF", b"GIF8")
    if prefix.startswith(signatures) or prefix.startswith((b"\xef\xbb\xbf<?xml", b"<?xml", b"<!DOCTYPE", b"<html", b"<script")):
        raise HTTPException(status_code=415, detail="Это не PGN-файл")
    if any((byte < 32 and byte not in (9, 10, 13)) or byte == 127 for byte in prefix):
        raise HTTPException(status_code=415, detail="PGN должен содержать текст, а не двоичные данные")


def detect_image_type(prefix: bytes) -> str | None:
    if prefix.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if prefix.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if prefix.startswith(b"BM"):
        return ".bmp"
    if len(prefix) >= 12 and prefix[:4] == b"RIFF" and prefix[8:12] == b"WEBP":
        return ".webp"
    return None


_IMAGE_TYPES = {
    ".png": ("PNG", {"image/png"}),
    ".jpg": ("JPEG", {"image/jpeg", "image/jpg"}),
    ".bmp": ("BMP", {"image/bmp", "image/x-ms-bmp"}),
    ".webp": ("WEBP", {"image/webp"}),
}


def validate_image_upload(source: BinaryIO, filename: str | None, content_type: str | None) -> None:
    """Сверяем реальный размер multipart-файла, заявленный MIME и сами данные."""
    size = source.seek(0, os.SEEK_END)
    if size > IMAGE_MAX_BYTES:
        raise HTTPException(413, "Файл превышает 10 МиБ")
    if not size:
        raise HTTPException(400, "Пустой файл")
    source.seek(0)
    prefix = source.read(16384)
    source.seek(0)
    actual = detect_image_type(prefix)
    mime = (content_type or "").partition(";")[0].strip().lower()
    if actual and mime not in _IMAGE_TYPES[actual][1]:
        raise HTTPException(415, "MIME-тип файла не соответствует содержимому изображения")
    validate_image_file(source, filename=filename, prefix=prefix)


def validate_image_file(path: Path | BinaryIO, *, filename: str | None, prefix: bytes) -> str:
    """Require extension/signature/Pillow format match and safe dimensions."""
    extension = Path((filename or "").replace("\\", "/").split("/")[-1]).suffix.lower()
    if extension not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        raise HTTPException(status_code=415, detail="Разрешены только PNG, JPEG, BMP и WebP")
    if looks_like_svg(prefix):
        raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
    actual = detect_image_type(prefix)
    expected = ".jpg" if extension == ".jpeg" else extension
    if actual is None or actual != expected:
        raise HTTPException(status_code=415, detail="Содержимое изображения не соответствует расширению файла")
    expected_format = _IMAGE_TYPES[actual][0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path, formats=[expected_format]) as img:
                if img.format != expected_format:
                    raise HTTPException(status_code=415, detail="Некорректный формат изображения")
                if img.width * img.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Слишком большое разрешение изображения")
                img.verify()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(413, "Слишком большое разрешение изображения") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise HTTPException(status_code=415, detail="Изображение повреждено или не поддерживается") from exc
    return actual


class UploadBodyLimitMiddleware:
    """Early cap for multipart HTTP bodies, including chunked requests.

    Capture <= 1 MiB RAM; spool the remainder to disk. The cap applies
    before form parsing, even if Content-Length is absent or misleading.
    """

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope.get("method", "").upper() != "POST":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        limit = _BODY_LIMITS.get(path)
        if limit is None and path.startswith(_SITE_DOCUMENT_PREFIX):
            limit = DOCUMENT_MAX_BYTES + MULTIPART_OVERHEAD_BYTES
        if limit is None and path.startswith(_CATALOG_PREFIX):
            limit = CATALOG_MAX_BYTES + MULTIPART_OVERHEAD_BYTES
        if limit is None:
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", [])
        content_lengths = [v for k, v in raw_headers if k.lower() == b"content-length"]
        if content_lengths:
            try:
                declared = int(content_lengths[-1])
            except (TypeError, ValueError):
                declared = -1
            if declared < 0:
                await JSONResponse({"detail": "Некорректный Content-Length"}, status_code=400)(scope, receive, send)
                return
            if declared > limit:
                await JSONResponse({"detail": "Размер загрузки превышает лимит"}, status_code=413)(scope, receive, send)
                return

        with tempfile.SpooledTemporaryFile(max_size=MEMORY_SPOOL_BYTES, mode="w+b") as spool:
            total = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] != "http.request":
                    continue
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > limit:
                    await JSONResponse({"detail": "Размер загрузки превышает лимит"}, status_code=413)(scope, receive, send)
                    return
                spool.write(chunk)
                if not message.get("more_body", False):
                    break

            spool.seek(0)
            replay_finished = False

            async def replay_receive() -> dict:
                nonlocal replay_finished
                if replay_finished:
                    return await receive()
                part = spool.read(CHUNK_BYTES)
                if part:
                    return {"type": "http.request", "body": part, "more_body": True}
                replay_finished = True
                return {"type": "http.request", "body": b"", "more_body": False}

            await self.app(scope, replay_receive, send)
