from types import SimpleNamespace

import pytest

from backend.api_gateway.config_guard import (
    SecurityConfigError,
    collect_security_issues,
    validate_runtime_settings,
)


def _fake_settings(
    *,
    production: bool,
    jwt_secret: str = "dev-key-change-me",
    cookie_secret: str = "",
    public_base_url: str = "",
    frontend_base_url: str = "",
    trusted_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
    cookie_secure: bool = True,
    rate_limit_enabled: bool = True,
    debug: bool = False,
):
    return SimpleNamespace(
        auth=SimpleNamespace(
            jwt_secret=jwt_secret,
            uses_default_secret=jwt_secret.strip() in {"", "dev-key-change-me"},
        ),
        chess_oauth=SimpleNamespace(
            cookie_secret=cookie_secret,
            uses_default_cookie_secret=not cookie_secret.strip(),
            public_base_url=public_base_url,
            frontend_base_url=frontend_base_url,
            cookie_secure=cookie_secure,
        ),
        security=SimpleNamespace(trusted_hosts=trusted_hosts or []),
        cors=SimpleNamespace(allowed_origins=allowed_origins or ["*"]),
        rate_limit=SimpleNamespace(enabled=rate_limit_enabled),
        debug=debug,
        is_production=production,
    )


class TestConfigGuard:
    def test_production_with_defaults_refuses_to_start(self):
        with pytest.raises(SecurityConfigError):
            validate_runtime_settings(_fake_settings(production=True))

    def test_production_with_hardened_config_passes(self):
        issues = validate_runtime_settings(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="c" * 64,
                public_base_url="https://gigachess.ru",
                frontend_base_url="https://gigachess.ru",
                trusted_hosts=["gigachess.ru"],
                allowed_origins=["https://gigachess.ru"],
            )
        )
        assert issues == []

    def test_production_rejects_local_cors_insecure_cookie_and_wildcard_host(self):
        issues = collect_security_issues(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="c" * 64,
                public_base_url="https://gigachess.ru",
                frontend_base_url="https://gigachess.ru",
                trusted_hosts=["*"],
                allowed_origins=["http://localhost:5173"],
                cookie_secure=False,
            )
        )
        assert any("TRUSTED_HOSTS" in issue and "*" in issue for issue in issues)
        assert any("ALLOWED_ORIGINS" in issue and "локальные" in issue for issue in issues)
        assert any("OAUTH_COOKIE_SECURE" in issue for issue in issues)

    def test_cookie_secret_must_differ_from_jwt_secret(self):
        issues = collect_security_issues(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="x" * 64,
                public_base_url="https://gigachess.ru",
                frontend_base_url="https://gigachess.ru",
                trusted_hosts=["gigachess.ru"],
                allowed_origins=["https://gigachess.ru"],
            )
        )
        assert any(
            "OAUTH_COOKIE_SECRET" in issue and "JWT_SECRET_KEY" in issue
            for issue in issues
        )

    def test_production_rejects_short_cookie_insecure_urls_and_disabled_rate_limit(self):
        issues = collect_security_issues(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="c" * 31,
                public_base_url="http://gigachess.ru",
                frontend_base_url="http://gigachess.ru",
                trusted_hosts=["gigachess.ru"],
                allowed_origins=["https://gigachess.ru"],
                rate_limit_enabled=False,
            )
        )
        assert any(
            "OAUTH_COOKIE_SECRET" in issue and "32" in issue for issue in issues
        )
        assert any(
            "OAUTH_PUBLIC_BASE_URL" in issue and "https" in issue for issue in issues
        )
        assert any(
            "FRONTEND_BASE_URL" in issue and "https" in issue for issue in issues
        )
        assert any("RATE_LIMIT_ENABLED" in issue for issue in issues)

    def test_whitespace_wildcard_host_is_rejected(self):
        issues = collect_security_issues(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="c" * 64,
                public_base_url="https://gigachess.ru",
                frontend_base_url="https://gigachess.ru",
                trusted_hosts=[" * "],
                allowed_origins=["https://gigachess.ru"],
            )
        )
        assert any("TRUSTED_HOSTS" in issue and "*" in issue for issue in issues)

    def test_local_origin_check_is_case_insensitive_without_false_positives(self):
        local_issues = collect_security_issues(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="c" * 64,
                public_base_url="https://gigachess.ru",
                frontend_base_url="https://gigachess.ru",
                trusted_hosts=["gigachess.ru"],
                allowed_origins=["HTTP://LOCALHOST:5173"],
            )
        )
        assert any(
            "ALLOWED_ORIGINS" in issue and "локальные" in issue
            for issue in local_issues
        )

        safe_issues = collect_security_issues(
            _fake_settings(
                production=True,
                jwt_secret="x" * 64,
                cookie_secret="c" * 64,
                public_base_url="https://gigachess.ru",
                frontend_base_url="https://gigachess.ru",
                trusted_hosts=["gigachess.ru"],
                allowed_origins=["https://localhost.evil.com"],
            )
        )
        assert not any("локальные" in issue for issue in safe_issues)

    def test_development_returns_warnings_instead_of_raising(self):
        issues = collect_security_issues(_fake_settings(production=False))
        assert any("JWT_SECRET_KEY" in issue for issue in issues)
        assert any("Host" in issue or "OAUTH_PUBLIC_BASE_URL" in issue for issue in issues)
        assert any("ALLOWED_ORIGINS" in issue for issue in issues)


def test_cookie_secret_is_independent(monkeypatch):
    from backend.api_gateway.routes.chess_oauth import _cookie_secret
    from backend.config.settings import settings

    monkeypatch.setattr(settings.chess_oauth, "cookie_secret", "cookie-key")
    assert _cookie_secret() == "cookie-key"


def test_hsts_only_for_https():
    from fastapi.testclient import TestClient
    from backend.app import app

    for scheme in ("http", "https"):
        response = TestClient(app, base_url=f"{scheme}://testserver").get("/api/health")
        assert ("strict-transport-security" in response.headers) == (scheme == "https")
