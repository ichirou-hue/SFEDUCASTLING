"""Метрики этапов партии и учебных тем."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "b7a210df93e6"
down_revision = "d7b13af610ae"
branch_labels = None
depends_on = None


def _user():
    return sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)


def _updated():
    return sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now())


def upgrade():
    op.create_table(
        "user_phase_history", _user(),
        sa.Column("mode", sa.String(16), primary_key=True),
        sa.Column("match_number", sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                  primary_key=True, autoincrement=False),
        sa.Column("played_at", sa.DateTime(), nullable=True),
        sa.Column("payload", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=False),
        _updated(),
    )
    op.create_table(
        "user_phase_metrics", _user(),
        sa.Column("phase", sa.String(16), primary_key=True),
        sa.Column("games_count", sa.Integer(), nullable=False),
        sa.Column("moves_count", sa.Integer(), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=True),
        sa.Column("inaccuracies", sa.Integer(), nullable=False),
        sa.Column("mistakes", sa.Integer(), nullable=False),
        sa.Column("blunders", sa.Integer(), nullable=False),
        sa.Column("errors_per_100_moves", sa.Float(), nullable=True),
        sa.Column("strength_level", sa.String(20), nullable=False),
        _updated(),
    )
    op.create_table(
        "user_topic_metrics", _user(),
        sa.Column("slug", sa.String(64), primary_key=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("correct", sa.Integer(), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=True),
        sa.Column("strength_level", sa.String(20), nullable=False),
        _updated(),
    )


def downgrade():
    op.drop_table("user_topic_metrics")
    op.drop_table("user_phase_metrics")
    op.drop_table("user_phase_history")
