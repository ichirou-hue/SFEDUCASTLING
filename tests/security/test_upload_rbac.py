"""Regression tests for upload authentication and image-analysis RBAC.

Run: python -m pytest -q -o addopts= tests/security/test_upload_rbac.py
"""

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import data as data_routes
from backend.api_gateway.routes import vision as vision_routes
from backend.db.session import get_db


SAMPLE_PGN = b'[Event "test"]\n\n1. e4 e5 2. Nf3 Nc6 *\n'


def sample_png():
    out = io.BytesIO()
    Image.new("RGB", (12, 12), color="white").save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def app():
    instance = FastAPI()
    instance.include_router(data_routes.router)
    instance.include_router(vision_routes.router)
    # Anonymous / bad-token paths never need an actual database connection.
    instance.dependency_overrides[get_db] = lambda: None
    yield instance
    instance.dependency_overrides.clear()


def upload(client, route):
    if route == "/api/parse-pgn":
        return client.post(route, files={"file": ("game.pgn", SAMPLE_PGN, "application/x-chess-pgn")})
    return client.post(route, files={"file": ("board.png", sample_png(), "image/png")})


@pytest.mark.parametrize("route", ["/api/parse-pgn", "/api/analyze-image"])
def test_anonymous_upload_returns_401(app, route):
    with patch.object(vision_routes.state, "llava_model", None), \
         patch.object(vision_routes.state, "load_llava", side_effect=AssertionError("LLaVA must not start")):
        with TestClient(app) as client:
            response = upload(client, route)
    assert response.status_code == 401, response.text


@pytest.mark.parametrize("route", ["/api/parse-pgn", "/api/analyze-image"])
def test_invalid_token_upload_returns_401(app, route):
    with patch.object(vision_routes.state, "llava_model", None), \
         patch.object(vision_routes.state, "load_llava", side_effect=AssertionError("LLaVA must not start")):
        with TestClient(app) as client:
            response = client.post(route, headers={"Authorization": "Bearer definitely-not-a-jwt"},
                                   files={"file": ("board.png", sample_png(), "image/png")})
    assert response.status_code == 401, response.text


def test_learner_may_parse_pgn(app):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(effective_role="learner")
    with TestClient(app) as client:
        response = upload(client, "/api/parse-pgn")
    assert response.status_code == 200, response.text
    assert response.json()["games_count"] == 1


def test_learner_cannot_analyze_image_or_initialize_llava(app):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(effective_role="learner")
    with patch.object(vision_routes.state, "load_llava", side_effect=AssertionError("LLaVA must not start")):
        with TestClient(app) as client:
            response = upload(client, "/api/analyze-image")
    assert response.status_code == 403, response.text


def test_admin_may_analyze_image(app):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(effective_role="admin")
    with patch.object(vision_routes.state, "llava_model", object()), \
         patch.object(vision_routes.state, "extract_fen_from_image", return_value="valid-fen"):
        with TestClient(app) as client:
            response = upload(client, "/api/analyze-image")
    assert response.status_code == 200, response.text
    assert response.json()["fen"] == "valid-fen"


@pytest.mark.parametrize("route", ["/api/parse-pgn", "/api/analyze-image"])
def test_anonymous_post_without_file_is_also_401(app, route):
    with TestClient(app) as client:
        response = client.post(route)
    assert response.status_code == 401, response.text
