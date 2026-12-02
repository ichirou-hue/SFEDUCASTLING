"""Тесты endpoint'ов компьютерного зрения: /api/analyze-image."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.api_gateway.dependecies import get_current_user
from backend.app import app

client = TestClient(app)


@pytest.fixture()
def admin_override():
    """Подменяет get_current_user админом: analyze-image требует роль admin."""
    fake = SimpleNamespace(id=1, token_version=0, effective_role="admin")
    app.dependency_overrides[get_current_user] = lambda: fake
    yield fake
    app.dependency_overrides.pop(get_current_user, None)


# --- /api/analyze-image ---

class TestAnalyzeImage:
    def test_without_llava(self, admin_override):
        # Проверку содержимого подменяем: тест про отсутствие модели, а не
        # про разбор байтов картинки.
        with patch("backend.api_gateway.routes.vision.validate_image_file", return_value=".png"):
            with patch("backend.api_gateway.state.llava_model", None):
                with patch("backend.api_gateway.state.load_llava", return_value=False):
                    resp = client.post(
                        "/api/analyze-image",
                        files={"file": ("board.png", b"fake-image-data", "image/png")}
                    )
        assert resp.status_code == 200
        data = resp.json()
        assert "error" in data
        assert "LLaVA не загружена" in data["error"]

    def test_no_file(self, admin_override):
        resp = client.post("/api/analyze-image")
        assert resp.status_code == 422

    def test_wrong_extension(self, admin_override):
        resp = client.post(
            "/api/analyze-image",
            files={"file": ("board.txt", b"data", "text/plain")}
        )
        # Годятся только PNG/JPG/BMP/WEBP: содержимое проверяется до модели.
        assert resp.status_code == 415
        assert "PNG" in resp.json()["detail"]
