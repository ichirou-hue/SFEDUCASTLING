"""API и обработчик используют одну очередь, без реальных весов и сетевых вызовов."""

import asyncio
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.app import app
from backend.models.vision_job import VisionJob
from backend.services import vision_jobs as jobs
from tests.vision_data import board_png

PATH = "/api/analyze-image"
client = TestClient(app)


@pytest.fixture()
def queue(vision_db, monkeypatch):
    actor = SimpleNamespace(id=1, token_version=0, effective_role="admin")
    monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: actor)
    clock = [1700000000]
    monkeypatch.setattr(jobs, "now", lambda: clock[0])
    model = Mock(return_value=[{"generated_text": chess.STARTING_FEN}])
    monkeypatch.setattr(state, "llava_model", model)
    return SimpleNamespace(sessions=vision_db(app), actor=actor, clock=clock, model=model)


def upload():
    return client.post(PATH, files={"file": ("board.png", board_png(), "image/png")})


def submit():
    response = upload()
    assert response.status_code == 202, response.text
    data = response.json()
    assert data["status"] == "queued" and data["attempts"] == 0 and not data["fen"]
    assert response.headers["location"] == PATH + "/" + data["job_id"]
    return response.headers["location"]


async def read_image(queue):
    async with queue.sessions() as db:
        return await db.scalar(select(VisionJob.image))


def test_accepted_before_inference_and_expiry(queue):
    url = submit()
    assert not queue.model.called
    assert client.get(url).json()["status"] == "queued"
    assert asyncio.run(jobs.run_one(queue.sessions))
    result = client.get(url)
    assert result.headers["cache-control"] == "no-store"
    assert result.json()["status"] == "succeeded"
    assert result.json()["fen"] == chess.STARTING_BOARD_FEN
    assert asyncio.run(read_image(queue)) is None
    assert client.delete(url).status_code == 409
    queue.clock[0] += jobs.TTL
    assert client.get(url).status_code == 404


def test_bad_files_never_enter_queue(queue):
    assert client.post(PATH).status_code == 422
    for name in ("board.txt", "board.png"):
        assert client.post(PATH, files={"file": (name, b"bad", "text/plain")}).status_code == 415
    assert not asyncio.run(jobs.run_one(queue.sessions))
    assert not queue.model.called


def test_model_missing_and_manual_retry(queue, monkeypatch):
    monkeypatch.setattr(state, "llava_model", None)
    monkeypatch.setattr(state, "load_llava", lambda: False)
    url = submit()
    assert asyncio.run(jobs.run_one(queue.sessions))
    result = client.get(url).json()
    assert result["status"] == "failed" and result["error_code"] == "model_unavailable"
    monkeypatch.setattr(state, "llava_model", queue.model)
    retry = client.post(url + "/retry")
    assert retry.status_code == 202 and retry.headers["location"] == url
    assert client.post(url + "/retry").status_code == 409
    assert asyncio.run(jobs.run_one(queue.sessions))
    assert client.get(url).json()["status"] == "succeeded"


def test_owner_role_cancel_and_capacity(queue, monkeypatch):
    monkeypatch.setattr(jobs, "CAPACITY", 1)
    url = submit()
    assert upload().status_code == 429
    for uid, role, expected in [(2, "admin", 404), (1, "learner", 403)]:
        queue.actor.id, queue.actor.effective_role = uid, role
        assert client.get(url).status_code == expected
        assert client.delete(url).status_code == expected
        assert client.post(url + "/retry").status_code == expected
    queue.actor.id, queue.actor.effective_role = 1, "admin"
    for _ in range(2):
        assert client.delete(url).json()["status"] == "cancelled"
    assert client.post(url + "/retry").status_code == 409
    assert not asyncio.run(jobs.run_one(queue.sessions))
    assert asyncio.run(read_image(queue)) is None
    assert not queue.model.called


def test_transient_backoff_and_exhaustion(queue):
    queue.model.side_effect = RuntimeError("private data")
    url = submit()
    for attempt in range(1, 4):
        assert asyncio.run(jobs.run_one(queue.sessions))
        result = client.get(url)
        assert "private data" not in result.text
        data = result.json()
        assert data["attempts"] == attempt
        if attempt < 3:
            assert data["status"] == "retrying"
            assert not asyncio.run(jobs.run_one(queue.sessions))
            queue.clock[0] += data["retry_in"]
    assert data["status"] == "failed"
    assert queue.model.call_count == 3
    assert asyncio.run(read_image(queue))
    queue.clock[0] += jobs.TTL
    assert not asyncio.run(jobs.run_one(queue.sessions))
    assert asyncio.run(read_image(queue)) is None


@pytest.mark.asyncio
async def test_cancel_running_while_worker_is_busy(queue, monkeypatch):
    monkeypatch.setattr(jobs, "HEARTBEAT", 0.02)
    started, cancelled = threading.Event(), threading.Event()

    def slow(*args, stop, **kwargs):
        started.set()
        if stop.wait(4):
            cancelled.set()
        return [{"generated_text": chess.STARTING_FEN}]

    queue.model.side_effect = slow
    url = submit()
    task = asyncio.create_task(jobs.run_one(queue.sessions))
    assert await asyncio.to_thread(started.wait, 2)
    assert client.get(url).json()["status"] == "running"
    assert client.delete(url).json()["status"] == "cancelled"
    assert await task
    assert cancelled.is_set()
    assert client.get(url).json()["fen"] is None
    assert await read_image(queue) is None


@pytest.mark.asyncio
async def test_crash_recovery_and_stale_worker(queue):
    url = submit()
    claims = await asyncio.gather(jobs.claim(queue.sessions), jobs.claim(queue.sessions))
    assert claims.count(None) == 1
    old = next(item for item in claims if item is not None)
    queue.clock[0] += jobs.LEASE
    current = await jobs.claim(queue.sessions)
    assert current.attempts == 2 and current.lease != old.lease
    await jobs.finish(queue.sessions, old, chess.STARTING_BOARD_FEN, None)
    assert client.get(url).json()["status"] == "running"
    await jobs.finish(queue.sessions, current, None, "unrecognized")
    assert client.get(url).json()["status"] == "failed"


def test_invalid_placement_rejected(queue):
    queue.model.return_value = [{"generated_text": "8/8/8/8/8/8/8/8"}]
    url = submit()
    assert asyncio.run(jobs.run_one(queue.sessions))
    result = client.get(url).json()
    assert result["status"] == "failed"
    assert result["error_code"] == "unrecognized"
    assert result["fen"] is None
    assert client.delete(url).status_code == 200
    assert asyncio.run(read_image(queue)) is None


def test_retry_succeeds_without_upload(queue):
    queue.model.side_effect = [RuntimeError(), [{"generated_text": chess.STARTING_FEN}]]
    url = submit()
    assert asyncio.run(jobs.run_one(queue.sessions))
    assert client.get(url).json()["status"] == "retrying"
    queue.clock[0] += jobs.BACKOFF[0]
    assert asyncio.run(jobs.run_one(queue.sessions))
    data = client.get(url).json()
    assert data["status"] == "succeeded" and data["attempts"] == 2


def test_cancel_backoff(queue):
    queue.model.side_effect = RuntimeError()
    url = submit()
    assert asyncio.run(jobs.run_one(queue.sessions))
    assert client.delete(url).json()["status"] == "cancelled"
    queue.clock[0] += 60
    assert not asyncio.run(jobs.run_one(queue.sessions))
    assert queue.model.call_count == 1


@pytest.mark.skipif(not os.getenv("TEST_VISION_PNG"), reason="Нужны локальные веса и PNG начальной позиции")
def test_local_start_position(queue, monkeypatch):
    """Проверка с реальной LLaVA и изображением начальной позиции (белые снизу)."""
    monkeypatch.setattr(state, "llava_model", None)
    png = Path(os.environ["TEST_VISION_PNG"])
    with png.open("rb") as source:
        response = client.post(PATH, files={"file": (png.name, source, "image/png")})
    assert response.status_code == 202
    assert asyncio.run(jobs.run_one(queue.sessions))
    data = client.get(response.headers["location"]).json()
    assert data["fen"] == chess.STARTING_BOARD_FEN, data
