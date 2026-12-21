"""cache разбора партии

Готовый отчёт разбора хранится в game_reviews и переиспользуется:
страница разбора запрашивает его при каждом открытии партии.

Revision ID: c4d19f7a2b55
Revises: d14c8e0925bb
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4d19f7a2b55"
down_revision: str | None = "d14c8e0925bb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
_JSON = sa.JSON().with_variant(sa.dialects.postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "game_reviews",
        sa.Column("id", _ID, autoincrement=True, nullable=False),
        sa.Column("cache_key", sa.String(length=80), nullable=False),
        sa.Column("player_color", sa.String(length=1), nullable=True),
        sa.Column("start_fen", sa.Text(), nullable=True),
        sa.Column("payload", _JSON, nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_game_reviews_cache_key", "game_reviews", ["cache_key"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_game_reviews_cache_key", table_name="game_reviews")
    op.drop_table("game_reviews")
