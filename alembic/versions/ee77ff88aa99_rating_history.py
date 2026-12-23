"""Rating history migration

Revision ID: ee77ff88aa99
Revises: dd44ee55ff66
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "ee77ff88aa99"
down_revision: str | None = "dd44ee55ff66"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Create rating_history table
    op.create_table(
        "rating_history",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("rd", sa.Float(), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("game_id", sa.BigInteger(), sa.ForeignKey("games.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rating_history_user_id", "rating_history", ["user_id"], unique=False)
    op.create_index("ix_rating_history_created_at", "rating_history", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_rating_history_created_at", table_name="rating_history")
    op.drop_index("ix_rating_history_user_id", table_name="rating_history")
    op.drop_table("rating_history")
