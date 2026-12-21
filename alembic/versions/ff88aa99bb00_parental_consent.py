"""Add parental_consent and parental_contact columns to users

Revision ID: ff88aa99bb00
Revises: dd44ee55ff66
Create Date: 2026-12-21

- users.parental_consent: Boolean nullable — флаг согласия родителя
- users.parental_contact: String(255) nullable — контакт родителя
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "ff88aa99bb00"
down_revision: str | Sequence[str] | None = "dd44ee55ff66"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("parental_consent", sa.Boolean(), nullable=True),
    )
    op.add_column(
        "users",
        sa.Column("parental_contact", sa.String(length=255), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("users", "parental_contact")
    op.drop_column("users", "parental_consent")
