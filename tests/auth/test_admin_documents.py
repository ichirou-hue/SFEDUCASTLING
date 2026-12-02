"""Private document API: tested with disposable SQLite and temporary storage.

Does not connect to the configured PostgreSQL database.
"""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.api_gateway.dependecies import get_current_admin, get_current_user
from backend.api_gateway.routes import admin_documents as document_routes
from backend.db.session import get_db
from backend.models.admin_document import AdminDocument
from backend.models.user import User


@pytest.fixture
def isolated_client(tmp_path, monkeypatch):
    monkeypatch.setattr(document_routes, "STORAGE_DIR", tmp_path / "private")
    db_path = (tmp_path / "test.db").as_posix()
    engine = create_async_engine("sqlite+aiosqlite:///" + db_path, poolclass=NullPool)

    async def create_tables():
        async with engine.begin() as conn:
            await conn.run_sync(User.__table__.create)
            await conn.run_sync(AdminDocument.__table__.create)
            await conn.execute(User.__table__.insert().values(id=42, login="test_admin", password_hash="x", role="admin"))

    asyncio.run(create_tables())
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    app = FastAPI()
    app.include_router(document_routes.router)

    async def fake_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_admin] = lambda: SimpleNamespace(id=42)
    with TestClient(app) as client:
        yield client, app
    asyncio.run(engine.dispose())


def test_upload_list_download_delete(isolated_client):
    client, _ = isolated_client
    uploaded = client.post("/api/admin/internal-documents", files={"file": ("Регламент.txt", b"Hello!", "text/plain")})
    assert uploaded.status_code == 201, uploaded.text
    doc = uploaded.json()["document"]
    assert doc["filename"] == "Регламент.txt"
    assert doc["size_bytes"] == 6
    listed = client.get("/api/admin/internal-documents")
    assert listed.status_code == 200
    assert [d["id"] for d in listed.json()["documents"]] == [doc["id"]]
    downloaded = client.get(f"/api/admin/internal-documents/{doc['id']}/download")
    assert downloaded.status_code == 200
    assert downloaded.content == b"Hello!"
    assert downloaded.headers["content-type"] == "application/octet-stream"
    assert downloaded.headers["cache-control"] == "no-store"
    assert client.delete(f"/api/admin/internal-documents/{doc['id']}").status_code == 200
    assert client.get(f"/api/admin/internal-documents/{doc['id']}/download").status_code == 404


def test_rejects_bad_formats(isolated_client):
    client, _ = isolated_client
    for name, raw in [
        ("exec.exe", b"test"),
        ("fake.pdf", b"not pdf"),
        ("fake.docx", b"not word"),
        ("bad.txt", b"\xff\xfe"),
    ]:
        resp = client.post("/api/admin/internal-documents", files={"file": (name, raw)})
        assert resp.status_code == 415, (name, resp.text)
    assert client.get("/api/admin/internal-documents").json()["documents"] == []


def test_nonadmins_cannot_list_or_upload(isolated_client):
    client, app = isolated_client
    del app.dependency_overrides[get_current_admin]
    assert client.get("/api/admin/internal-documents").status_code == 401
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(effective_role="learner")
    assert client.get("/api/admin/internal-documents").status_code == 403
    assert client.post(
        "/api/admin/internal-documents", files={"file": ("test.txt", b"abc")}
    ).status_code == 403
