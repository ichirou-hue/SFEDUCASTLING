"""Upload safety regression tests. Run: pytest -q -o addopts= tests/security/test_upload_limits.py"""

import io
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from backend.api_gateway.upload_security import (
    IMAGE_MAX_BYTES,
    PGN_MAX_BYTES,
    UploadBodyLimitMiddleware,
    check_pgn_prefix,
    detect_image_type,
    looks_like_svg,
    stream_upload_to_temp,
    validate_image_file,
)


class FakeUpload:
    def __init__(self, chunks: bytes, filename='sample.pgn'):
        self._file = io.BytesIO(chunks)
        self.filename = filename
        self.closed = False
        self.max_read_requested = 0
        self.total_read = 0

    async def read(self, n: int) -> bytes:
        assert n > 0, 'unbounded read() is forbidden'
        self.max_read_requested = max(self.max_read_requested, n)
        data = self._file.read(n)
        self.total_read += len(data)
        return data

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_file_bounded_read_rejects_100mb_without_loading_it(tmp_path):
    # Reads only until PGN_MAX_BYTES+1; the 100 MiB file is never materialized
    # by stream_upload_to_temp, and partial temp files are deleted.
    class VirtualHundredMegUpload(FakeUpload):
        def __init__(self):
            super().__init__(b'')
            self.remaining = 100 * 1024 * 1024

        async def read(self, n: int) -> bytes:
            assert n > 0
            self.max_read_requested = max(self.max_read_requested, n)
            count = min(n, self.remaining)
            self.remaining -= count
            self.total_read += count
            return b'A' * count

    source = VirtualHundredMegUpload()
    with pytest.raises(HTTPException) as exc:
        await stream_upload_to_temp(source, max_bytes=PGN_MAX_BYTES, directory=tmp_path)
    assert exc.value.status_code == 413
    assert source.total_read == PGN_MAX_BYTES + 1
    assert source.max_read_requested <= 65536
    assert source.closed
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_valid_file_streams_and_closes(tmp_path):
    data = b'[Event "test"]\n\n1. e4 e5 2. Nf3 Nc6 *\n'
    source = FakeUpload(data)
    path, size, prefix = await stream_upload_to_temp(source, max_bytes=PGN_MAX_BYTES, directory=tmp_path)
    try:
        assert size == len(data)
        assert prefix == data
        assert path.read_bytes() == data
        check_pgn_prefix(prefix)
        assert source.closed
    finally:
        path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_svg_renamed_to_txt_rejected_before_save(tmp_path):
    source = FakeUpload(b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"/>', filename='document.txt')
    with pytest.raises(HTTPException) as exc:
        await stream_upload_to_temp(source, max_bytes=20 * 1024 * 1024, directory=tmp_path)
    assert exc.value.status_code == 415
    assert not list(tmp_path.iterdir())


def test_signature_and_svg_rejection(tmp_path):
    assert looks_like_svg(b'<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"/>')
    with pytest.raises(HTTPException) as e:
        check_pgn_prefix(b'\x89PNG\r\n\x1a\nrandom')
    assert e.value.status_code == 415
    with pytest.raises(HTTPException):
        check_pgn_prefix(b'<?xml version="1.0"?>\n<svg/>')
    assert detect_image_type(b'RIFFabcdefghWEBP') is None  # RIFF length must put WEBP at bytes 8..11
    assert detect_image_type(b'RIFF\x00\x00\x00\x00WEBP') == '.webp'


def test_fake_png_rejected_even_when_filename_png(tmp_path):
    p = tmp_path / 'fake.png'
    p.write_bytes(b'Not a PNG, only the file extension is PNG')
    with pytest.raises(HTTPException) as exc:
        validate_image_file(p, filename='image.png', prefix=p.read_bytes())
    assert exc.value.status_code == 415


def test_corrupt_png_magic_bytes_not_enough(tmp_path):
    p = tmp_path / 'fake.png'
    p.write_bytes(b'\x89PNG\r\n\x1a\n' + b'garbage')
    with pytest.raises(HTTPException) as exc:
        validate_image_file(p, filename='image.png', prefix=p.read_bytes())
    assert exc.value.status_code == 415


def test_real_png_allowed_and_extension_mismatch_rejected(tmp_path):
    p = tmp_path / 'real.png'
    Image.new('RGB', (12, 12), 'white').save(p, format='PNG')
    assert validate_image_file(p, filename='board.png', prefix=p.read_bytes()[:64]) == '.png'
    with pytest.raises(HTTPException) as exc:
        validate_image_file(p, filename='board.jpg', prefix=p.read_bytes()[:64])
    assert exc.value.status_code == 415


@pytest.mark.asyncio
async def test_http_content_length_100mb_rejected_before_body_is_read():
    app = FastAPI()
    app.add_middleware(UploadBodyLimitMiddleware)
    invoked = False

    @app.post('/api/analyze-image')
    async def endpoint():
        nonlocal invoked
        invoked = True
        return {'ok': True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        r = await client.post('/api/analyze-image', content=b'x', headers={'Content-Length': str(100 * 1024 * 1024)})
    assert r.status_code == 413
    assert not invoked


@pytest.mark.asyncio
async def test_http_chunked_over_limit_is_rejected_without_processing():
    app = FastAPI()
    app.add_middleware(UploadBodyLimitMiddleware)
    invoked = False

    @app.post('/api/parse-pgn')
    async def endpoint():
        nonlocal invoked
        invoked = True
        return {'ok': True}

    async def huge_stream():
        for _ in range(7):
            yield b'x' * 1024 * 1024

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        r = await client.post('/api/parse-pgn', content=huge_stream())
    assert r.status_code == 413
    assert not invoked


@pytest.mark.asyncio
async def test_http_small_multipart_body_replayed_exactly():
    app = FastAPI()
    app.add_middleware(UploadBodyLimitMiddleware)

    @app.post('/api/parse-pgn')
    async def endpoint(file: UploadFile):
        content = await file.read()
        return {'length': len(content), 'value': content.decode()}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        r = await client.post('/api/parse-pgn', files={'file': ('game.pgn', b'1. e4 e5 *', 'text/plain')})
    assert r.status_code == 200
    assert r.json()['value'] == '1. e4 e5 *'


@pytest.mark.asyncio
async def test_site_document_upload_has_same_body_limit():
    app = FastAPI()
    app.add_middleware(UploadBodyLimitMiddleware)
    invoked = False

    @app.post('/api/admin/site-documents/{slot}')
    async def endpoint(slot: str):
        nonlocal invoked
        invoked = True
        return {'ok': True, 'slot': slot}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        r = await client.post(
            '/api/admin/site-documents/terms',
            content=b'x',
            headers={'Content-Length': str(100 * 1024 * 1024)},
        )
    assert r.status_code == 413
    assert not invoked
