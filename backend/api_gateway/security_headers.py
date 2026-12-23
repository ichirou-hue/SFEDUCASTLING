"""Security headers for the GigaChess FastAPI/SPA application.

CSP applies to the actual HTML document, not only to API JSON.  Do not
allow inline JavaScript: themes and OAuth popup logic use local JS files.

Sensitive JSON/HTML responses must not be stored in HTTP caches.  All API
responses are conservatively treated as sensitive, including OAuth redirects
and error responses.  This does not control localStorage or application caches.
"""

from __future__ import annotations

import logging
from typing import Any

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LOG = logging.getLogger(__name__)

# Scripts may only come from the serving origin.  NO unsafe-inline, unsafe-eval,
# data: scripts or remote CDNs.  React's existing dynamic style={{...}} requires
# inline styles, so the narrow exception is deliberately ONLY for style-src.
CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self'",
        "media-src 'self' blob:",
        "frame-src 'self' blob:",
        "worker-src 'self' blob:",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )
)


def apply_security_headers(path: str, headers: MutableHeaders) -> None:
    """Set headers without wiping unrelated headers such as CORS / Retry-After."""
    headers["X-Frame-Options"] = "DENY"
    headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    headers["Referrer-Policy"] = "no-referrer"
    headers["X-Content-Type-Options"] = "nosniff"
    headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY

    content_type = headers.get("content-type", "").lower()
    # All API routes may return PII and/or tokens.  Do not rely on an incomplete
    # hand-maintained list of API paths.  HTML may also contain OAuth results.
    if path == "/api" or path.startswith("/api/") or content_type.startswith("text/html"):
        headers["Cache-Control"] = "no-store"
        headers["Pragma"] = "no-cache"
        headers["Expires"] = "0"
        current_vary = headers.get("Vary", "")
        vary_parts = [value.strip() for value in current_vary.split(",") if value.strip()]
        vary_lower = {value.lower() for value in vary_parts}
        for value in ("Authorization", "Cookie"):
            if value.lower() not in vary_lower and "*" not in vary_lower:
                vary_parts.append(value)
        if vary_parts:
            headers["Vary"] = ", ".join(vary_parts)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware: includes static SPA responses and API failures.

    This is outermost of user-installed middleware (added after CORS).  It
    handles unhandled exceptions before headers are sent so that even 500
    responses get no-store and do not expose internal exception messages.
    Exceptions after the response has started must be re-raised.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        started = False

        async def security_send(message: dict[str, Any]) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                apply_security_headers(path, headers)
                if scope.get("scheme") == "https":
                    headers["Strict-Transport-Security"] = "max-age=31536000"
            await send(message)

        try:
            await self.app(scope, receive, security_send)
        except Exception:
            if started:
                raise
            # Never include query_string or request headers in logging: OAuth
            # queries may contain authorization codes and headers contain JWTs.
            LOG.exception("Unhandled HTTP error on path %s", path)
            response = JSONResponse({"detail": "Внутренняя ошибка сервера"}, status_code=500)
            await response(scope, receive, security_send)
