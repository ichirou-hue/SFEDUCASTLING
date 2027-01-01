"""Подтверждение требований по почте и срок восстановления учётной записи."""
from alembic import op
import sqlalchemy as sa

revision = "a28dc615ee40"
down_revision = "b6e2c9f4a1d7"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("deletion_due_at", sa.DateTime(timezone=True)))
    op.create_index("ix_users_deletion_due_at", "users", ["deletion_due_at"])
    op.create_table(
        "privacy_codes",
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE")),
        sa.Column("action", sa.String(24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("delete_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_privacy_codes_user_id", "privacy_codes", ["user_id"])
    op.create_index("ix_privacy_codes_expires_at", "privacy_codes", ["expires_at"])
    op.create_table("privacy_avatar_cleanup", sa.Column("filename", sa.String(80), primary_key=True))


def downgrade():
    connection = op.get_bind()
    if connection.scalar(sa.text("SELECT count(*) FROM users WHERE deletion_due_at IS NOT NULL")) or (
        connection.scalar(sa.text("SELECT count(*) FROM privacy_avatar_cleanup"))
    ):
        raise RuntimeError("Есть незавершённые удаления. Откат отменён.")
    op.drop_table("privacy_avatar_cleanup")
    op.drop_table("privacy_codes")
    op.drop_index("ix_users_deletion_due_at", table_name="users")
    op.drop_column("users", "deletion_due_at")
