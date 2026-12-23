"""Привязка загруженного документа к слоту документа сайта (футер).

Revision ID: b6a1d4f8c2e7
Revises: f7c1d94a2b60
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b6a1d4f8c2e7"
down_revision: str | None = "f7c1d94a2b60"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("admin_documents", sa.Column("slot", sa.String(length=32), nullable=True))
    op.create_index("uq_admin_documents_slot", "admin_documents", ["slot"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_admin_documents_slot", table_name="admin_documents")
    op.drop_column("admin_documents", "slot")
