"""Merge backend and rewards heads (achievements, puzzle review)

Revision ID: d5d6b8fe58a5
Revises: 692b7c88708e, dd44ee55ff66
Create Date: 2026-12-21 18:55:11.545189
"""

from collections.abc import Sequence

revision: str = "d5d6b8fe58a5"
down_revision: str | Sequence[str] | None = ("692b7c88708e", "dd44ee55ff66")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
