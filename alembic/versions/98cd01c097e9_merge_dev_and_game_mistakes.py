"""merge dev and game mistakes

Revision ID: 98cd01c097e9
Revises: ba78052d31f4, f77d12f34aac
Create Date: 2026-12-22 11:24:24.640222
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '98cd01c097e9'
down_revision: Union[str, None] = ('ba78052d31f4', 'f77d12f34aac')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass