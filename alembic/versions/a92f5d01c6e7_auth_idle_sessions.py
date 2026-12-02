"""Store last real UI activity per login session.

Revision ID: a92f5d01c6e7
Revises: fc20095be1de
"""
from alembic import op
import sqlalchemy as sa

revision = "a92f5d01c6e7"
down_revision = "fc20095be1de"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "auth_sessions",
        sa.Column("id", sa.String(length=32), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("last_activity_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"])
    with op.batch_alter_table("refresh_tokens") as batch:
        batch.add_column(sa.Column("session_id", sa.String(length=32), nullable=True))
        batch.create_foreign_key(
            "fk_refresh_tokens_session_id", "auth_sessions", ["session_id"], ["id"], ondelete="CASCADE"
        )
        batch.create_index("ix_refresh_tokens_session_id", ["session_id"])


def downgrade():
    with op.batch_alter_table("refresh_tokens") as batch:
        batch.drop_index("ix_refresh_tokens_session_id")
        batch.drop_constraint("fk_refresh_tokens_session_id", type_="foreignkey")
        batch.drop_column("session_id")
    op.drop_index("ix_auth_sessions_user_id", table_name="auth_sessions")
    op.drop_table("auth_sessions")
