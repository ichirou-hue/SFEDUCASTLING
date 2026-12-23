"""Восстановление alembic_version с исчезнувшей merge-ревизией."""

from __future__ import annotations

import asyncio
import sqlite3

from alembic import command
from alembic.script import ScriptDirectory

from backend.config.settings import settings
from scripts import init_db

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


def test_parse_migration_source_accepts_noop_merge():
    parsed = init_db._parse_migration_source(MERGE_SOURCE)
    assert parsed == ("d5d6b8fe58a5", ("692b7c88708e", "dd44ee55ff66"), True)


def test_parse_migration_source_rejects_data_migration():
    assert init_db._parse_migration_source(DATA_SOURCE) is None


def test_legacy_merge_registry_has_known_parents():
    script = ScriptDirectory.from_config(init_db._alembic_config())
    known = {item.revision for item in script.walk_revisions()}
    for parents in init_db.LEGACY_MERGE_REVISIONS.values():
        assert parents
        assert all(parent in known for parent in parents)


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
