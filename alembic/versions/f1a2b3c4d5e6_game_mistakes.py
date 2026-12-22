"""Persist game mistakes and independent replays.

Revision ID: f1a2b3c4d5e6
Revises: fc20095be1de
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "f1a2b3c4d5e6"
down_revision: str | Sequence[str] | None = "fc20095be1de"
branch_labels = None
depends_on = None

_PK = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def upgrade() -> None:
    # Existing rows have NULL fingerprint, so the unique index does not
    # merge/alter any old games. NULLs remain allowed for anonymous games.
    op.add_column("games", sa.Column("game_fingerprint", sa.String(64), nullable=True))
    op.create_index("uq_games_user_fingerprint", "games", ["user_id", "game_fingerprint"], unique=True)
    op.create_table(
        "game_mistakes",
        sa.Column("id", _PK, primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("game_id", _PK, sa.ForeignKey("games.id", ondelete="CASCADE"), nullable=False),
        sa.Column("game_move_id", _PK, sa.ForeignKey("game_moves.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ply", sa.Integer, nullable=False),
        sa.Column("fen_before", sa.Text, nullable=False),
        sa.Column("played_move_uci", sa.String(8), nullable=False),
        sa.Column("played_move_san", sa.String(16), nullable=True),
        sa.Column("player_color", sa.String(1), nullable=False),
        sa.Column("classification", sa.String(16), nullable=False),
        sa.Column("eval_before_cp", sa.Float, nullable=False),
        sa.Column("eval_after_cp", sa.Float, nullable=False),
        sa.Column("loss_cp", sa.Float, nullable=False),
        sa.Column("best_move_uci", sa.String(8), nullable=True),
        sa.Column("topic_slug", sa.String(64), nullable=True),
        sa.Column("topic_source", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="new"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("user_id", "game_move_id", name="uq_game_mistake_user_move"),
        sa.CheckConstraint("status IN ('new', 'in_progress', 'solved')", name="ck_game_mistake_status"),
        sa.CheckConstraint("classification IN ('mistake', 'blunder')", name="ck_game_mistake_class"),
        sa.CheckConstraint("player_color IN ('w', 'b')", name="ck_game_mistake_color"),
    )
    op.create_index("ix_game_mistakes_user_id", "game_mistakes", ["user_id"])
    op.create_index("ix_game_mistakes_game_id", "game_mistakes", ["game_id"])
    op.create_index("ix_game_mistakes_user_status", "game_mistakes", ["user_id", "status"])
    op.create_index("ix_game_mistakes_user_topic", "game_mistakes", ["user_id", "topic_slug"])
    op.create_table(
        "game_mistake_attempts",
        sa.Column("id", _PK, primary_key=True, autoincrement=True),
        sa.Column("mistake_id", _PK, sa.ForeignKey("game_mistakes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("attempted_uci", sa.String(8), nullable=False),
        sa.Column("attempted_san", sa.String(16), nullable=False),
        sa.Column("eval_after_cp", sa.Float, nullable=False),
        sa.Column("mate", sa.Integer, nullable=True),
        sa.Column("best_eval_cp", sa.Float, nullable=False),
        sa.Column("loss_vs_best", sa.Float, nullable=False),
        sa.Column("classification", sa.String(16), nullable=False),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("successful", sa.Boolean, nullable=False),
        sa.Column("hint_used", sa.Boolean, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("score >= 0 AND score <= 100", name="ck_game_mistake_attempt_score"),
    )
    op.create_index("ix_game_mistake_attempts_user_id", "game_mistake_attempts", ["user_id"])
    op.create_index("ix_game_mistake_attempts_mistake_created", "game_mistake_attempts", ["mistake_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_game_mistake_attempts_mistake_created", table_name="game_mistake_attempts")
    op.drop_index("ix_game_mistake_attempts_user_id", table_name="game_mistake_attempts")
    op.drop_table("game_mistake_attempts")
    op.drop_index("ix_game_mistakes_user_topic", table_name="game_mistakes")
    op.drop_index("ix_game_mistakes_user_status", table_name="game_mistakes")
    op.drop_index("ix_game_mistakes_game_id", table_name="game_mistakes")
    op.drop_index("ix_game_mistakes_user_id", table_name="game_mistakes")
    op.drop_table("game_mistakes")
    op.drop_index("uq_games_user_fingerprint", table_name="games")
    op.drop_column("games", "game_fingerprint")
