"""game hints, games.hints_used and games.finish_ref

Учёт подсказок движка: строка на каждый запрос сравнения ходов вместе с
историей партии на тот момент, плюс счётчик подсказок в самой партии.
Партия с числом подсказок больше лимита считается assisted.

Ключ учёта - история ходов, а не позиция на доске: позицию клиент
присылает сам и подделывает без труда (поле рокировки, счётчик хода).

finish_ref - отпечаток отправленной партии: повторная отправка той же
партии (в том числе с другим game_uid) не начисляет монеты второй раз.

Revision ID: b3f7c2a91d40
Revises: d14c8e0925bb
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b3f7c2a91d40"
down_revision: str | None = "d14c8e0925bb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# SQLite автоинкрементит только INTEGER PRIMARY KEY, PostgreSQL - BIGSERIAL.
_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def upgrade() -> None:
    op.add_column(
        "games",
        sa.Column("hints_used", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column("games", sa.Column("finish_ref", sa.String(length=64), nullable=True))
    # Одна и та же партия одного пользователя засчитывается один раз,
    # сколько бы раз клиент её ни отправил.
    op.create_index(
        "uq_games_user_finish_ref",
        "games",
        ["user_id", "finish_ref"],
        unique=True,
    )

    op.create_table(
        "game_hints",
        sa.Column("id", _ID, autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("game_uid", sa.String(length=64), nullable=False),
        sa.Column("moves_prefix", sa.Text(), nullable=False),
        sa.Column("consumed_ref", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_game_hints_user_id", "game_hints", ["user_id"])
    op.create_index("ix_game_hints_game_uid", "game_hints", ["game_uid"])
    # Одна подсказка на состояние партии: повторный запрос той же позиции
    # не увеличивает счётчик и не завышает его при гонке двух запросов.
    op.create_index(
        "uq_game_hints_user_prefix",
        "game_hints",
        ["user_id", "game_uid", "moves_prefix"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_game_hints_user_prefix", table_name="game_hints")
    op.drop_index("ix_game_hints_game_uid", table_name="game_hints")
    op.drop_index("ix_game_hints_user_id", table_name="game_hints")
    op.drop_table("game_hints")
    op.drop_index("uq_games_user_finish_ref", table_name="games")
    op.drop_column("games", "finish_ref")
    op.drop_column("games", "hints_used")
