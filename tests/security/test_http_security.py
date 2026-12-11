"""Focused security regression tests independent of the app's database/engines.

Run: python -m pytest -q -o addopts= tests/security/test_http_security.py
"""

from __future__ import annotations

import os
import subprocess
import sys

from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from backend.api_gateway.security_headers import (
    CONTENT_SECURITY_POLICY,
    SecurityHeadersMiddleware,
)


async def home(_request):
    return HTMLResponse("<html><body>GigaChess</body></html>")


async def login(_request):
    return JSONResponse({"access_token": "SENTINEL_TOKEN", "refresh_token": "SENTINEL_REFRESH"})


async def me(_request):
    return JSONResponse({"login": "some_user", "email": "private@example.org"})


async def assets(_request):
    return PlainTextResponse("console.log('hello')", media_type="application/javascript")


async def boom(_request):
    raise RuntimeError("Simulated HTTP 500")


def make_client():
    app = Starlette(routes=[
        Route("/", home),
        Route("/api/auth/login", login, methods=["POST"]),
        Route("/api/auth/me", me),
        Route("/assets/app.js", assets),
        Route("/api/auth/boom", boom),
    ])
    app.add_middleware(SecurityHeadersMiddleware)
    return TestClient(app, raise_server_exceptions=False)


def test_csp_disallows_inline_script_and_external_script_domains():
    with make_client() as client:
        response = client.get("/")
    assert response.status_code == 200
    csp = response.headers["content-security-policy"]
    assert csp == CONTENT_SECURITY_POLICY
    assert "script-src 'self'" in csp
    script_policy = csp.split("script-src ")[1].split(";", 1)[0]
    assert "unsafe-inline" not in script_policy
    assert "unsafe-eval" not in script_policy
    assert "https:" not in script_policy
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"


def test_auth_and_private_api_are_never_cacheable():
    with make_client() as client:
        responses = [
            client.post("/api/auth/login"),
            client.get("/api/auth/me"),
        ]
    for response in responses:
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["Pragma"] == "no-cache"
        assert response.headers["Expires"] == "0"
        assert "Authorization" in response.headers["Vary"]


def test_static_javascript_does_not_get_no_store_but_gets_policy():
    with make_client() as client:
        response = client.get("/assets/app.js")
    assert response.status_code == 200
    assert "no-store" not in response.headers.get("cache-control", "")
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "script-src 'self'" in response.headers["content-security-policy"]


def test_preflight_cors_keeps_security_headers():
    from starlette.middleware.cors import CORSMiddleware

    app = Starlette(routes=[Route("/api/auth/login", login, methods=["POST"])])
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(SecurityHeadersMiddleware)
    with TestClient(app) as client:
        response = client.options(
            "/api/auth/login",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_unhandled_error_does_not_reflect_exception_and_is_not_cacheable(caplog):
    from backend.api_gateway.log_redaction import redact_sensitive
    with make_client() as client:
        response = client.get("/api/auth/boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "Внутренняя ошибка сервера"}
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "SENTINEL_BACKEND_SECRET" not in response.text


def test_log_filter_redacts_headers_cookies_jwts_and_tracebacks():
    # Use subprocess: install_safe_log_redaction() intentionally replaces the
    # process-wide logging factory and print; avoid leaking state to other tests.
    script = r'''
import logging
import sys
from backend.api_gateway.log_redaction import install_safe_log_redaction
install_safe_log_redaction()
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
logger = logging.getLogger("security_test")
logger.error("Authorization: Bearer SECRET_ACCESS_ONE Cookie: session=SECRET_COOKIE_ONE")
logger.error({"Authorization": "Bearer SECRET_ACCESS_TWO", "Cookie": "session=SECRET_COOKIE_TWO"})
logger.error("request ?code=SECRET_CODE_ONE&state=normal")
from uvicorn.logging import AccessFormatter
access_logger = logging.getLogger("uvicorn.access")
access_logger.propagate = False
access_logger.setLevel(logging.INFO)
access_handler = logging.StreamHandler(sys.stdout)
access_handler.setFormatter(AccessFormatter(fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False))
access_logger.addHandler(access_handler)
access_logger.info('%s - "%s %s HTTP/%s" %d', '127.0.0.1:123', 'GET', '/api/auth/callback?code=SECRET_UVICORN_CODE', '1.1', 200)
from backend.api_gateway.log_redaction import SensitiveDataFilter
extra_handler = logging.StreamHandler(sys.stdout)
extra_handler.setFormatter(logging.Formatter("%(message)s %(Authorization)s %(Cookie)s"))
extra_handler.addFilter(SensitiveDataFilter())
structured = logging.getLogger("security_extra")
structured.addHandler(extra_handler)
structured.propagate = False
structured.error("Request dump", extra={"Authorization": "Bearer SECRET_EXTRA_TOKEN", "Cookie": "x=SECRET_EXTRA_COOKIE"})
logger.error("request access_token: SECRET_ACCESS_THREE")
print("Authorization: Bearer", "SECRET_PRINT_ONE")
print("Cookie: session=SECRET_PRINT_COOKIE")
try:
    raise RuntimeError("Bad auth: Authorization: Bearer SECRET_TRACEBACK")
except RuntimeError:
    logger.exception("login failed")
'''
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    output = result.stdout + result.stderr
    for secret in [
        "SECRET_ACCESS_ONE", "SECRET_COOKIE_ONE", "SECRET_ACCESS_TWO",
        "SECRET_COOKIE_TWO", "SECRET_CODE_ONE", "SECRET_ACCESS_THREE",
        "SECRET_PRINT_ONE", "SECRET_PRINT_COOKIE", "SECRET_TRACEBACK",
        "SECRET_EXTRA_TOKEN", "SECRET_EXTRA_COOKIE", "SECRET_UVICORN_CODE",
    ]:
        assert secret not in output, f"Log leak: {secret}"
    assert "[REDACTED]" in output
    assert "login failed" in output


def test_oauth_popup_does_not_have_executable_inline_js():
    import ast
    import base64
    import html
    import json
    import re
    from pathlib import Path
    from typing import Any
    from urllib.parse import urlsplit

    from starlette.responses import HTMLResponse

    filename = Path(__file__).resolve().parents[2] / "backend/api_gateway/routes/chess_oauth.py"
    parsed = ast.parse(filename.read_text(encoding="utf-8-sig"))
    fn = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "_popup_html")
    isolated = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(isolated)
    ns = {"Any": Any, "base64": base64, "html": html, "json": json, "urlsplit": urlsplit, "HTMLResponse": HTMLResponse}
    exec(compile(isolated, str(filename), "exec"), ns)
    payload = {"message": "OAuth завершён", "type": "gigachess-oauth"}
    response = ns["_popup_html"](payload, "https://example.test")
    markup = response.body.decode("utf-8")
    assert '<script src="/oauth-popup.js"></script>' in markup
    assert not re.search(r"<script>(.*?)</script>", markup, flags=re.IGNORECASE | re.DOTALL)
    assert 'data-target-origin="https://example.test"' in markup
    encoded = re.search(r'data-payload="([A-Za-z0-9+/=]+)"', markup).group(1)
    assert json.loads(base64.b64decode(encoded)) == payload
