"""Merge game-mistake and admin-document migration branches.

Revision ID: f77d12f34aac
Revises: f1a2b3c4d5e6, d14c8e0925bb

This intentionally changes no tables; both ancestors are required.
"""

revision = "f77d12f34aac"
down_revision = ("f1a2b3c4d5e6", "d14c8e0925bb")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
