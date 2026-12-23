"""Add HTTP status column to AI error journal.

Revision ID: f7c1d94a2b60
Revises: e3b7c9a14d52
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f7c1d94a2b60"
down_revision: str | None = "e3b7c9a14d52"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "ai_error_events",
        sa.Column("http_status", sa.Integer(), nullable=True),
    )
    op.create_index(
        "ix_ai_error_events_http_status",
        "ai_error_events",
        ["http_status"],
    )


def downgrade() -> None:
    op.drop_index("ix_ai_error_events_http_status", table_name="ai_error_events")
    op.drop_column("ai_error_events", "http_status")
