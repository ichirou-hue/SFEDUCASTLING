"""Rush records and per-game rating idempotency."""

from alembic import op
import sqlalchemy as sa

revision = "ba78052d31f4"
down_revision = "ff88aa99bb00"


def upgrade():
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("rating_history") as batch:
            batch.alter_column("id", existing_type=sa.BigInteger(), type_=sa.Integer())
    op.create_index("uq_rating_game_user", "rating_history", ["game_id", "user_id"], unique=True)
    op.add_column("users", sa.Column("rush_best", sa.Integer(), nullable=False, server_default="0"))


def downgrade():
    op.drop_column("users", "rush_best")
    op.drop_index("uq_rating_game_user", table_name="rating_history")
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("rating_history") as batch:
            batch.alter_column("id", existing_type=sa.Integer(), type_=sa.BigInteger())
