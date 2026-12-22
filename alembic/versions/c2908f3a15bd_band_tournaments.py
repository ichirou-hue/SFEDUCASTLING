"""Турниры за переход между рейтинговыми корзинами."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "c2908f3a15bd"
down_revision = "98cd01c097e9"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "band_tournaments",
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("stage", sa.Integer(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("moves", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=False),
        sa.Column("last_result", sa.String(16), nullable=True),
        sa.Column("last_level", sa.Integer(), nullable=True),
    )


def downgrade():
    op.drop_table("band_tournaments")
