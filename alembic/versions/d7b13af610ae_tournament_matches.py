"""Архив завершённых матчей турнира для статистики профиля."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d7b13af610ae"
down_revision = "c2908f3a15bd"
branch_labels = None
depends_on = None


def upgrade():
    moves_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
    matches = op.create_table(
        "tournament_matches",
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("elo", sa.Integer(), nullable=False),
        sa.Column("result", sa.String(8), nullable=False),
        sa.Column("moves", moves_type, nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=True, server_default=sa.func.now()),
    )
    old = sa.table("band_tournaments", sa.column("user_id"), sa.column("version"),
                   sa.column("last_level"), sa.column("last_result"), sa.column("moves", moves_type),
                   sa.column("active", sa.Boolean()))
    results = {"promoted": "1-0", "win": "1-0", "loss": "0-1", "resigned": "0-1", "draw": "1/2-1/2"}
    # У старой таблицы нет времени окончания. Не приписываем матчи дню обновления.
    rows = sa.select(
        old.c.user_id, old.c.version, old.c.last_level,
        sa.case(results, value=old.c.last_result), old.c.moves, sa.null(),
    ).where(old.c.active.is_(False), old.c.last_level.is_not(None),
            old.c.last_result.in_(list(results)), sa.cast(old.c.moves, sa.Text()) != "[]")
    op.execute(matches.insert().from_select(["user_id", "version", "elo", "result", "moves", "created_at"], rows))


def downgrade():
    op.drop_table("tournament_matches")
