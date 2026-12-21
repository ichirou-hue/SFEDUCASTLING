"""Добавление next_review_at для повторов пазлов

Revision ID: dd44ee55ff66
Revises: aa11bb22cc33
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "dd44ee55ff66"
down_revision: str | None = "aa11bb22cc33"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Дата следующего повторения пазла (SRS). Ничего не заполняем historically.
    op.add_column(
        "puzzle_attempts",
        sa.Column("next_review_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_puzzle_attempts_next_review_at",
        "puzzle_attempts",
        ["next_review_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_puzzle_attempts_next_review_at", table_name="puzzle_attempts")
    op.drop_column("puzzle_attempts", "next_review_at")
