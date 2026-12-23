"""Private document API: tested with disposable SQLite and temporary storage.

Does not connect to the configured PostgreSQL database.
"""

import asyncio
import io
import zipfile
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
    default_dir = tmp_path / "defaults"
    default_dir.mkdir()
    for slot, spec in document_routes.SITE_DOCUMENTS.items():
        (default_dir / spec["default_filename"]).write_bytes(f"%PDF-1.4 default {slot}".encode())
    monkeypatch.setattr(document_routes, "DEFAULT_DOCUMENTS_DIRS", (default_dir,))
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
    app.include_router(document_routes.site_router)
    app.include_router(document_routes.public_router)

    async def fake_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_admin] = lambda: SimpleNamespace(id=42)
    with TestClient(app) as client:
        yield client, app
    asyncio.run(engine.dispose())


def _make_docx() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Привет</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Мир</w:t></w:r></w:p></w:body></w:document>",
        )
    return buffer.getvalue()


def test_upload_list_download_delete(isolated_client):
    client, _ = isolated_client
    uploaded = client.post("/api/admin/internal-documents", files={"file": ("Регламент.txt", b"Hello!", "text/plain")})
    assert uploaded.status_code == 201, uploaded.text
    doc = uploaded.json()["document"]
    assert doc["filename"] == "Регламент.txt"
    assert doc["size_bytes"] == 6
    assert doc["slot"] is None
    listed = client.get("/api/admin/internal-documents")
    assert listed.status_code == 200
    assert [d["id"] for d in listed.json()["documents"]] == [doc["id"]]
    downloaded = client.get(f"/api/admin/internal-documents/{doc['id']}/download")
    assert downloaded.status_code == 200
    assert downloaded.content == b"Hello!"
    assert downloaded.headers["content-type"] == "application/octet-stream"
    assert downloaded.headers["cache-control"] == "no-store"
    response = client.delete(f"/api/admin/internal-documents/{doc['id']}")
    assert response.status_code == 200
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


def test_preview_pdf_txt_and_docx(isolated_client):
    client, _ = isolated_client
    txt = client.post(
        "/api/admin/internal-documents", files={"file": ("План.txt", b"Hello preview", "text/plain")}
    ).json()["document"]
    preview = client.get(f"/api/admin/internal-documents/{txt['id']}/preview")
    assert preview.status_code == 200, preview.text
    assert preview.json()["preview_type"] == "text"
    assert preview.json()["content"] == "Hello preview"
    assert preview.json()["truncated"] is False

    pdf = client.post(
        "/api/admin/internal-documents",
        files={"file": ("Файл.pdf", b"%PDF-1.4 preview pdf", "application/pdf")},
    ).json()["document"]
    pdf_preview = client.get(f"/api/admin/internal-documents/{pdf['id']}/preview")
    assert pdf_preview.status_code == 200
    assert pdf_preview.content == b"%PDF-1.4 preview pdf"
    assert pdf_preview.headers["content-type"] == "application/pdf"
    assert pdf_preview.headers["content-disposition"].startswith("inline")

    docx = client.post(
        "/api/admin/internal-documents",
        files={"file": ("Договор.docx", _make_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    ).json()["document"]
    docx_preview = client.get(f"/api/admin/internal-documents/{docx['id']}/preview")
    assert docx_preview.status_code == 200, docx_preview.text
    assert docx_preview.json()["content"] == "Привет\nМир"


def test_site_document_replace_public_and_reset(isolated_client):
    client, _ = isolated_client
    site = client.get("/api/admin/site-documents")
    assert site.status_code == 200
    slots = site.json()["documents"]
    assert [item["slot"] for item in slots] == ["terms", "privacy", "consent"]
    assert all(not item["is_custom"] for item in slots)

    default_pdf = client.get("/api/legal-documents/terms")
    assert default_pdf.status_code == 200
    assert default_pdf.content == b"%PDF-1.4 default terms"
    assert default_pdf.headers["content-type"] == "application/pdf"
    assert default_pdf.headers["content-disposition"].startswith("inline")

    first = client.post(
        "/api/admin/site-documents/terms",
        files={"file": ("Новые условия.pdf", b"%PDF-1.4 terms v1", "application/pdf")},
    )
    assert first.status_code == 201, first.text
    doc = first.json()["document"]
    assert doc["slot"] == "terms"

    library = client.get("/api/admin/internal-documents").json()["documents"]
    assert [item["slot"] for item in library] == ["terms"]
    terms = next(item for item in client.get("/api/admin/site-documents").json()["documents"] if item["slot"] == "terms")
    assert terms["is_custom"] is True
    assert terms["document"]["filename"] == "Новые условия.pdf"
    assert client.get("/api/legal-documents/terms").content == b"%PDF-1.4 terms v1"

    second = client.post(
        "/api/admin/site-documents/terms",
        files={"file": ("Условия v2.pdf", b"%PDF-1.4 terms v2", "application/pdf")},
    )
    assert second.status_code == 201
    assert client.get("/api/legal-documents/terms").content == b"%PDF-1.4 terms v2"
    library = client.get("/api/admin/internal-documents").json()["documents"]
    assert len([item for item in library if item["slot"] == "terms"]) == 1

    reset = client.delete("/api/admin/site-documents/terms")
    assert reset.status_code == 200
    assert client.get("/api/legal-documents/terms").content == b"%PDF-1.4 default terms"
    assert all(
        not item["is_custom"] for item in client.get("/api/admin/site-documents").json()["documents"]
    )
    # Удаление файла из общей библиотеки тоже возвращает встроенный документ.
    third = client.post(
        "/api/admin/site-documents/privacy",
        files={"file": ("Политика.pdf", b"%PDF-1.4 privacy", "application/pdf")},
    ).json()["document"]
    assert client.get("/api/legal-documents/privacy").content == b"%PDF-1.4 privacy"
    response = client.delete(f"/api/admin/internal-documents/{third['id']}")
    assert response.status_code == 200
    assert client.get("/api/legal-documents/privacy").content == b"%PDF-1.4 default privacy"


def test_site_document_accepts_only_pdf_and_known_slots(isolated_client):
    client, _ = isolated_client
    txt = client.post("/api/admin/site-documents/terms", files={"file": ("terms.txt", b"plain text")})
    assert txt.status_code == 415
    assert client.post("/api/admin/site-documents/unknown", files={"file": ("x.pdf", b"%PDF-1.4 x")}).status_code == 404
    assert client.get("/api/legal-documents/unknown").status_code == 404
    # Неудачная загрузка не подменяет встроенный документ.
    assert client.get("/api/legal-documents/terms").content == b"%PDF-1.4 default terms"


def test_nonadmins_cannot_list_or_upload(isolated_client):
    client, app = isolated_client
    del app.dependency_overrides[get_current_admin]
    assert client.get("/api/admin/internal-documents").status_code == 401
    assert client.get("/api/admin/site-documents").status_code == 401
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(effective_role="learner")
    assert client.get("/api/admin/internal-documents").status_code == 403
    assert client.get("/api/admin/site-documents").status_code == 403
    assert client.post(
        "/api/admin/internal-documents", files={"file": ("test.txt", b"abc")}
    ).status_code == 403
    assert client.post(
        "/api/admin/site-documents/terms", files={"file": ("test.pdf", b"%PDF-1.4 x")}
    ).status_code == 403
    response = client.delete("/api/admin/site-documents/terms")
    assert response.status_code == 403
    # Публичный документ доступен без авторизации.
    assert client.get("/api/legal-documents/terms").status_code == 200
