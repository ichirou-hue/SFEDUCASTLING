"""Очередь распознавания изображений шахматной доски."""

import sqlalchemy as sa
from alembic import op

revision = "a6c21db530ef"
down_revision = "fd983b17a2e4"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "vision_jobs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("image", sa.LargeBinary),
        sa.Column("ready_at", sa.BigInteger, nullable=False),
        sa.Column("expires_at", sa.BigInteger, nullable=False),
        sa.Column("lease", sa.String(32)),
        sa.Column("error_code", sa.String(32)),
        sa.Column("fen", sa.String(128)),
    )
    op.create_index("ix_vision_ready", "vision_jobs", ["status", "ready_at"])
    op.create_index("ix_vision_jobs_user_id", "vision_jobs", ["user_id"])
    op.create_index("ix_vision_jobs_expires_at", "vision_jobs", ["expires_at"])


def downgrade():
    op.drop_table("vision_jobs")
