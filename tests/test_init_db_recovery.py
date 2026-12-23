"""Восстановление alembic_version с исчезнувшей merge-ревизией."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from alembic import command
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from sqlalchemy.exc import DBAPIError

from backend.config.settings import settings
from scripts import init_db

ROOT = Path(__file__).resolve().parent.parent

MERGE_SOURCE = '''"""Merge backend and rewards heads

Revision ID: d5d6b8fe58a5
Revises: 692b7c88708e, dd44ee55ff66
"""

from collections.abc import Sequence

revision: str = "d5d6b8fe58a5"
down_revision: str | Sequence[str] | None = ("692b7c88708e", "dd44ee55ff66")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Ничего не делает."""


def downgrade() -> None:
    pass
'''

DATA_SOURCE = '''revision = "abc123"
down_revision = "def456"


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN x INTEGER")


def downgrade() -> None:
    pass
'''

LINEAR_NOOP_SOURCE = '''revision = "a1b2c3d4e5f6"
down_revision = "dd44ee55ff66"


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
'''


def test_parse_migration_source_accepts_noop_merge():
    parsed = init_db._parse_migration_source(MERGE_SOURCE)
    assert parsed == ("d5d6b8fe58a5", ("692b7c88708e", "dd44ee55ff66"), True)


def test_parse_migration_source_rejects_data_migration():
    assert init_db._parse_migration_source(DATA_SOURCE) is None


def test_legacy_merge_registry_has_known_parents():
    script = ScriptDirectory.from_config(init_db._alembic_config())
    known = init_db._known_revisions(script)
    assert script.get_current_head() in known
    for parents in init_db.LEGACY_MERGE_REVISIONS.values():
        assert len(parents) > 1
        assert all(parent in known for parent in parents)
        assert init_db._drop_ancestors(script, list(parents))


def test_parse_migration_source_rejects_branch_labels_and_depends_on():
    with_labels = MERGE_SOURCE.replace("branch_labels: str | Sequence[str] | None = None", 'branch_labels = ("x",)')
    assert init_db._parse_migration_source(with_labels) is None
    with_depends = MERGE_SOURCE.replace("depends_on: str | Sequence[str] | None = None", 'depends_on = ("y",)')
    assert init_db._parse_migration_source(with_depends) is None


def test_backup_sqlite_skips_postgres():
    assert init_db._backup_sqlite("postgresql+asyncpg://user:pass@localhost:5432/db") is None


def test_main_handles_retry_upgrade_error(monkeypatch, capsys):
    calls = 0

    def fake_upgrade(cfg, revision):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise CommandError("Can't locate revision identified by 'd5d6b8fe58a5'")
        raise CommandError("boom")

    monkeypatch.setattr(init_db.command, "upgrade", fake_upgrade)
    monkeypatch.setattr(init_db, "_recover_stale_revision", lambda script, url: True)

    assert init_db.main([]) == 1
    assert "Миграции не применились после восстановления ревизии" in capsys.readouterr().err


def test_main_handles_retry_dbapi_error(monkeypatch, capsys):
    calls = 0

    def fake_upgrade(cfg, revision):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise CommandError("Can't locate revision identified by 'd5d6b8fe58a5'")
        raise DBAPIError("SELECT 1", {}, RuntimeError("connection lost"))

    monkeypatch.setattr(init_db.command, "upgrade", fake_upgrade)
    monkeypatch.setattr(init_db, "_recover_stale_revision", lambda script, url: True)

    assert init_db.main([]) == 1
    assert "Не удалось подключиться к базе" in capsys.readouterr().err


def test_main_handles_recovery_error(monkeypatch, capsys):
    def fake_upgrade(cfg, revision):
        raise CommandError("Can't locate revision identified by 'd5d6b8fe58a5'")

    def broken_recovery(script, url):
        raise OSError("disk full")

    monkeypatch.setattr(init_db.command, "upgrade", fake_upgrade)
    monkeypatch.setattr(init_db, "_recover_stale_revision", broken_recovery)

    assert init_db.main([]) == 1
    assert "Автоматически восстановить схему не удалось: disk full" in capsys.readouterr().err


def test_legacy_parents_rejects_linear_noop(monkeypatch):
    monkeypatch.setattr(init_db, "_find_migration_source_in_git", lambda revision: LINEAR_NOOP_SOURCE)
    assert init_db._legacy_parents("a1b2c3d4e5f6") is None


def test_expand_legacy_revision_recurses(monkeypatch):
    monkeypatch.setattr(
        init_db,
        "_legacy_parents",
        lambda revision: {
            "old": ("mid",),
            "mid": ("known-a", "known-b"),
        }.get(revision),
    )
    assert init_db._expand_legacy_revision("old", {"known-a", "known-b"}) == ["known-a", "known-b"]
    assert init_db._expand_legacy_revision("missing", {"known-a"}) is None


def test_recover_stale_revision_upgrades_database(tmp_path, monkeypatch):
    db_path = tmp_path / "stale.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setattr(settings.database, "url", url)
    cfg = init_db._alembic_config()
    script = ScriptDirectory.from_config(cfg)
    head = script.get_current_head()

    # Состояние схемы старой ветки: ревизия d5d6b8fe58a5 была merge-точкой
    # с родителями 692b7c88708e и dd44ee55ff66 (dd44 — потомок 692).
    command.upgrade(cfg, "dd44ee55ff66")

    con = sqlite3.connect(db_path)
    con.execute("UPDATE alembic_version SET version_num = 'd5d6b8fe58a5'")
    con.commit()
    con.close()

    assert init_db._recover_stale_revision(script, url) is True

    con = sqlite3.connect(db_path)
    versions = [row[0] for row in con.execute("SELECT version_num FROM alembic_version")]
    con.close()
    assert versions == ["dd44ee55ff66"]
    assert list(tmp_path.glob("stale.db.bak-alembic-*"))

    command.upgrade(cfg, "head")
    assert asyncio.run(init_db._fetch_revisions(url)) == [head]


def test_recover_stale_revision_rejects_unknown_revision(tmp_path):
    db_path = tmp_path / "unknown.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)")
    con.execute("INSERT INTO alembic_version (version_num) VALUES ('deadbeefcafe')")
    con.commit()
    con.close()

    url = f"sqlite+aiosqlite:///{db_path}"
    script = ScriptDirectory.from_config(init_db._alembic_config())
    assert init_db._recover_stale_revision(script, url) is False

    con = sqlite3.connect(db_path)
    versions = [row[0] for row in con.execute("SELECT version_num FROM alembic_version")]
    con.close()
    assert versions == ["deadbeefcafe"]
    assert not list(tmp_path.glob("unknown.db.bak-alembic-*"))


def _run_init_db(db_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    url = f"sqlite+aiosqlite:///{db_path}"
    env = os.environ.copy()
    env["DATABASE_URL"] = url
    return subprocess.run(
        [sys.executable, "-m", "scripts.init_db", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_init_db_cli_recovers_stale_merge_and_preserves_data(tmp_path, monkeypatch):
    db_path = tmp_path / "stale.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setattr(settings.database, "url", url)
    cfg = init_db._alembic_config()
    script = ScriptDirectory.from_config(cfg)
    head = script.get_current_head()

    # Состояние схемы старой ветки: ревизия d5d6b8fe58a5 была merge-точкой
    # с родителями 692b7c88708e и dd44ee55ff66 (dd44 — потомок 692).
    command.upgrade(cfg, "dd44ee55ff66")
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE qa_keep (id INTEGER PRIMARY KEY, note TEXT)")
    con.execute("INSERT INTO qa_keep (id, note) VALUES (1, 'keep-me')")
    con.execute("INSERT INTO users (login, password_hash, role) VALUES ('qa_keep', 'hash', 'learner')")
    con.execute("UPDATE alembic_version SET version_num = 'd5d6b8fe58a5'")
    con.commit()
    con.close()

    result = _run_init_db(db_path)

    assert result.returncode == 0, result.stderr
    assert "Резервная копия базы:" in result.stdout
    assert "d5d6b8fe58a5 → dd44ee55ff66" in result.stdout

    con = sqlite3.connect(db_path)
    assert [row[0] for row in con.execute("SELECT version_num FROM alembic_version")] == [head]
    assert con.execute("SELECT note FROM qa_keep WHERE id = 1").fetchone() == ("keep-me",)
    assert con.execute("SELECT role FROM users WHERE login = 'qa_keep'").fetchone() == ("learner",)
    con.close()

    backups = list(tmp_path.glob("stale.db.bak-alembic-*"))
    assert len(backups) == 1
    con = sqlite3.connect(backups[0])
    assert [row[0] for row in con.execute("SELECT version_num FROM alembic_version")] == ["d5d6b8fe58a5"]
    assert con.execute("SELECT note FROM qa_keep WHERE id = 1").fetchone() == ("keep-me",)
    con.close()


def test_init_db_cli_rejects_unknown_non_merge_revision_without_changes(tmp_path):
    db_path = tmp_path / "unknown.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)")
    con.execute("INSERT INTO alembic_version (version_num) VALUES ('deadbeefcafe')")
    con.execute("CREATE TABLE qa_keep (id INTEGER PRIMARY KEY, note TEXT)")
    con.execute("INSERT INTO qa_keep (id, note) VALUES (1, 'keep-me')")
    con.commit()
    con.close()
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    result = _run_init_db(db_path)

    assert result.returncode == 1
    assert "не является пустой merge-ревизией" in result.stderr
    assert "Автоматически восстановить схему не удалось" in result.stderr
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert not list(tmp_path.glob("unknown.db.bak-alembic-*"))
    con = sqlite3.connect(db_path)
    assert [row[0] for row in con.execute("SELECT version_num FROM alembic_version")] == ["deadbeefcafe"]
    assert con.execute("SELECT note FROM qa_keep WHERE id = 1").fetchone() == ("keep-me",)
    con.close()


def test_check_reports_stale_merge_revision(tmp_path, monkeypatch):
    db_path = tmp_path / "check_stale.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setattr(settings.database, "url", url)
    command.upgrade(init_db._alembic_config(), "dd44ee55ff66")
    con = sqlite3.connect(db_path)
    con.execute("UPDATE alembic_version SET version_num = 'd5d6b8fe58a5'")
    con.commit()
    con.close()
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    result = _run_init_db(db_path, "--check")

    assert result.returncode == 1
    assert "устаревшая ревизия: d5d6b8fe58a5" in result.stdout
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert not list(tmp_path.glob("check_stale.db.bak-alembic-*"))


def test_repeated_init_on_actual_db_changes_nothing(tmp_path):
    db_path = tmp_path / "actual.db"
    first = _run_init_db(db_path)
    assert first.returncode == 0, first.stderr
    con = sqlite3.connect(db_path)
    dump = list(con.iterdump())
    versions = [row[0] for row in con.execute("SELECT version_num FROM alembic_version")]
    con.close()
    assert not list(tmp_path.glob("*.bak-alembic-*"))

    second = _run_init_db(db_path)
    assert second.returncode == 0, second.stderr
    con = sqlite3.connect(db_path)
    assert list(con.iterdump()) == dump
    assert [row[0] for row in con.execute("SELECT version_num FROM alembic_version")] == versions
    con.close()
    assert not list(tmp_path.glob("*.bak-alembic-*"))

    check = _run_init_db(db_path, "--check")
    assert check.returncode == 0
    assert "Схема актуальна." in check.stdout


def test_git_fallback_finds_deleted_merge_revision_without_registry(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    versions_dir = repo / "alembic" / "versions"
    versions_dir.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "qa@example.com")
    _git(repo, "config", "user.name", "QA")

    merge_file = versions_dir / "d5d6b8fe58a5_merge_backend_and_rewards_heads.py"
    merge_file.write_text(MERGE_SOURCE, encoding="utf-8")
    data_file = versions_dir / "cafebabecafe_data_migration.py"
    data_file.write_text(DATA_SOURCE.replace("abc123", "cafebabecafe"), encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add deleted migrations")
    merge_file.unlink()
    data_file.unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "delete migrations")

    cfg = init_db._alembic_config()
    script = ScriptDirectory.from_config(cfg)
    db_path = tmp_path / "git_stale.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setattr(settings.database, "url", url)
    command.upgrade(cfg, "dd44ee55ff66")
    con = sqlite3.connect(db_path)
    con.execute("UPDATE alembic_version SET version_num = 'd5d6b8fe58a5'")
    con.commit()
    con.close()

    monkeypatch.setattr(init_db, "BASE_DIR", repo)
    monkeypatch.delitem(init_db.LEGACY_MERGE_REVISIONS, "d5d6b8fe58a5")

    assert init_db._legacy_parents("d5d6b8fe58a5") == ("692b7c88708e", "dd44ee55ff66")
    assert init_db._legacy_parents("cafebabecafe") is None
    assert init_db._legacy_parents("deadbeefcafe") is None

    assert init_db._recover_stale_revision(script, url) is True
    con = sqlite3.connect(db_path)
    assert [row[0] for row in con.execute("SELECT version_num FROM alembic_version")] == ["dd44ee55ff66"]
    con.close()


def test_recover_stale_revision_with_existing_head_keeps_single_head(tmp_path, monkeypatch):
    db_path = tmp_path / "multi.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setattr(settings.database, "url", url)
    cfg = init_db._alembic_config()
    script = ScriptDirectory.from_config(cfg)
    head = script.get_current_head()
    command.upgrade(cfg, "head")
    con = sqlite3.connect(db_path)
    con.execute("INSERT INTO alembic_version (version_num) VALUES ('d5d6b8fe58a5')")
    con.commit()
    con.close()

    assert init_db._recover_stale_revision(script, url) is True

    con = sqlite3.connect(db_path)
    versions = [row[0] for row in con.execute("SELECT version_num FROM alembic_version")]
    con.close()
    assert versions == [head]
    command.upgrade(cfg, "head")
    assert asyncio.run(init_db._fetch_revisions(url)) == [head]
