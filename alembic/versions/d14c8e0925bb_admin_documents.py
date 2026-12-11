"""Create private administrator document metadata table.

Revision ID: d14c8e0925bb
Revises: a92f5d01c6e7
"""

from alembic import op
import sqlalchemy as sa

revision = "d14c8e0925bb"
down_revision = "a92f5d01c6e7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "admin_documents",
        sa.Column("id", sa.String(length=32), primary_key=True),
        sa.Column("filename", sa.String(length=200), nullable=False),
        sa.Column("storage_key", sa.String(length=64), nullable=False, unique=True),
        sa.Column("content_type", sa.String(length=100), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("uploaded_by_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("admin_documents")
