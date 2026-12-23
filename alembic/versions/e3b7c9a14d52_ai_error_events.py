"""Create AI error journal table for the administration panel.

Revision ID: e3b7c9a14d52
Revises: d14c8e0925bb
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e3b7c9a14d52"
down_revision: str | None = "d14c8e0925bb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
_JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "ai_error_events",
        sa.Column("id", _ID, autoincrement=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("component", sa.String(length=32), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("error_type", sa.String(length=120), nullable=True),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("endpoint", sa.String(length=200), nullable=True),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column("meta", _JSON, nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_ai_error_events_created_at", "ai_error_events", ["created_at"])
    op.create_index("ix_ai_error_events_component", "ai_error_events", ["component"])
    op.create_index("ix_ai_error_events_user_id", "ai_error_events", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_ai_error_events_user_id", table_name="ai_error_events")
    op.drop_index("ix_ai_error_events_component", table_name="ai_error_events")
    op.drop_index("ix_ai_error_events_created_at", table_name="ai_error_events")
    op.drop_table("ai_error_events")
