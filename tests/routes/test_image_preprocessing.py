"""Проверка содержимого файлов, поиска поля и данных, доступных очереди."""

import asyncio
import tempfile
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import numpy as np
import pytest
from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, PngImagePlugin
from sqlalchemy import select

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import vision
from backend.api_gateway.upload_security import validate_image_upload
from backend.models.vision_job import VisionJob
from backend.services import vision_jobs
from backend.services.board_crop import MAX_SIDE, prepare_board
from tests.vision_data import board_image, board_png, encode


@pytest.fixture
def api(vision_db, monkeypatch):
    app = FastAPI()
    app.include_router(vision.router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, effective_role="admin")
    sessions = vision_db(app)
    model = Mock(return_value=[{"generated_text": chess.STARTING_FEN}])
    monkeypatch.setattr(state, "llava_model", model)
    with TestClient(app) as client:
        yield client, sessions, model


def post(api, data, name="board.png", mime="image/png"):
    return api[0].post(vision.PATH, files={"file": (name, data, mime)})


async def queued_image(sessions):
    async with sessions() as db:
        return await db.scalar(select(VisionJob.image))


def screenshot():
    picture = Image.new("RGB", (911, 578), "#152c28")
    draw = ImageDraw.Draw(picture)
    for i in range(20):
        draw.rectangle((50, 20 * i + 30, 210, 20 * i + 38), fill="#596762")
    picture.paste(board_image(cell=50), (341, 103))
    return picture


@pytest.mark.parametrize("orientation,transform", [
    (1, None), (2, Image.Transpose.FLIP_LEFT_RIGHT), (3, Image.Transpose.ROTATE_180),
    (4, Image.Transpose.FLIP_TOP_BOTTOM), (5, Image.Transpose.TRANSPOSE),
    (6, Image.Transpose.ROTATE_90), (7, Image.Transpose.TRANSVERSE), (8, Image.Transpose.ROTATE_270),
])
def test_exif_crop_strip_and_worker_input(api, orientation, transform):
    original = screenshot()
    exif = Image.Exif()
    exif[274] = orientation
    exif[270] = "private EXIF marker"
    raw = original.transpose(transform) if transform is not None else original
    response = post(api, encode(raw, "JPEG", exif=exif, quality=95), "a.JPEG", "image/jpeg")
    assert response.status_code == 202, response.text
    client, sessions, model = api
    assert not model.called
    data = asyncio.run(queued_image(sessions))
    assert b"private EXIF marker" not in data
    with Image.open(BytesIO(data)) as board:
        assert board.format == "PNG" and board.mode == "RGB"
        assert not board.getexif()
        assert board.width == board.height and abs(board.width - 400) <= 2
        assert board.getpixel((25, 25))[0] > 170 and board.getpixel((25, 25))[1] < 80
    assert asyncio.run(vision_jobs.run_one(sessions))
    assert model.call_args.args[0].size == board.size
    assert client.get(response.headers["location"]).json()["status"] == "succeeded"


@pytest.mark.parametrize("fmt,extension,mime", [
    ("PNG", "png", "Image/PNG; charset=binary"),
    ("BMP", "bmp", "image/bmp"),
    ("WEBP", "webp", "image/webp"),
    ("JPEG", "jpg", "image/jpeg"),
])
def test_supported_formats(api, fmt, extension, mime):
    assert post(api, encode(board_image(), fmt), "board." + extension, mime).status_code == 202


@pytest.mark.parametrize("mime", ["image/jpeg", "application/octet-stream", "text/plain", None])
def test_reject_wrong_or_missing_mime(api, mime):
    if mime is None:
        # httpx сам добавляет image/png по имени при files=, поэтому шлём сырое тело.
        body = (b'--sample\r\nContent-Disposition: form-data; name="file"; filename="board.png"\r\n\r\n'
                + board_png() + b'\r\n--sample--\r\n')
        response = api[0].post(vision.PATH, content=body,
                               headers={"Content-Type": "multipart/form-data; boundary=sample"})
    else:
        response = post(api, board_png(), mime=mime)
    assert response.status_code == 415
    assert asyncio.run(queued_image(api[1])) is None


def test_reject_renamed_corrupt_and_animated(api):
    assert post(api, encode(board_image(), "JPEG")).status_code == 415
    assert post(api, b"\x89PNG\r\n\x1a\n" + b"bad").status_code == 415
    assert post(api, b"").status_code == 400
    animated = encode(board_image(), save_all=True, append_images=[Image.new("RGB", (256, 256))])
    assert post(api, animated).status_code == 415
    assert asyncio.run(queued_image(api[1])) is None


def test_reject_oversized_before_decode(api, monkeypatch):
    # Однобитное изображение 5001 × 5000 помещается в лимит файла, но превышает 25 Мп.
    data = encode(Image.new("1", (5001, 5000)))
    monkeypatch.setattr(vision, "prepare_board", Mock(side_effect=AssertionError("unexpected decode")))
    assert post(api, data).status_code == 413
    assert asyncio.run(queued_image(api[1])) is None


@pytest.mark.parametrize("kind", ["blank", "noise", "stripes", "small", "6x6", "10x10", "partial"])
def test_not_a_board(api, kind):
    if kind == "blank":
        image = Image.new("RGB", (500, 300), "green")
    elif kind == "noise":
        image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (360, 500, 3), dtype=np.uint8))
    elif kind == "stripes":
        image = board_image().crop((0, 1, 256, 2)).resize((256, 256))
    elif kind == "small":
        image = board_image(cell=8)
    elif kind == "partial":
        image = board_image().crop((32, 0, 256, 256))
    else:
        image = board_image(count=int(kind.split("x")[0]))
    response = post(api, encode(image))
    assert response.status_code == 422, response.text
    assert "8×8" in response.json()["detail"]
    assert asyncio.run(queued_image(api[1])) is None
    assert not api[2].called


def test_resize_metadata_and_transparency():
    image = board_image(cell=200).convert("RGBA")
    image.putpixel((0, 0), (0, 0, 0, 0))
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "private text")
    with BytesIO(encode(image, pnginfo=info)) as source:
        validate_image_upload(source, "large.png", "image/png")
        result = prepare_board(source)
    with Image.open(BytesIO(result)) as board:
        assert board.size == (MAX_SIDE, MAX_SIDE)
        assert board.mode == "RGB" and not board.info
        assert b"private text" not in result


@pytest.mark.parametrize("valid", [True, False])
def test_temp_file_closed_on_both_paths(api, monkeypatch, tmp_path, valid):
    # Принудительно выгружаем multipart на диск даже при маленьком PNG.
    original = vision._preprocess
    files = []

    def spy(upload: UploadFile):
        source = upload.file
        source.rollover()
        files.append(source)
        return original(upload)

    spool_dir = tmp_path / "uploads"
    spool_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spool_dir))
    monkeypatch.setattr(vision, "_preprocess", spy)
    response = post(api, board_png() if valid else encode(Image.new("L", (256, 256))))
    assert response.status_code == (202 if valid else 422)
    assert files and all(f.closed for f in files)
    assert not list(spool_dir.iterdir())
