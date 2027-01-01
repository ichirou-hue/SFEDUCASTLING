"""Возраст при регистрации, отложенная активация и журнал согласий."""
from alembic import op
import sqlalchemy as sa

revision = "f42b618ec901"
down_revision = "a28dc615ee40"
branch_labels = None
depends_on = None


def consent_fields():
    return (
        sa.Column("personal", sa.Boolean(), nullable=False),
        sa.Column("representative", sa.Boolean(), nullable=False),
        sa.Column("child_mailbox", sa.Boolean(), nullable=False),
        sa.Column("document_version", sa.String(64), nullable=False),
        sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=False),
    )


def upgrade():
    op.add_column("users", sa.Column("registration_age", sa.Integer(), nullable=True))
    op.add_column("users", sa.Column("majority_on", sa.Date(), nullable=True))
    op.create_table(
        "pending_registrations",
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("login", sa.String(32), nullable=False, index=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(255), nullable=False, index=True),
        sa.Column("guardian_email", sa.String(255), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False, index=True),
        *consent_fields(),
    )
    op.create_table(
        "registration_consents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
        *consent_fields(),
    )


def downgrade():
    op.drop_table("registration_consents")
    op.drop_table("pending_registrations")
    op.drop_column("users", "majority_on")
    op.drop_column("users", "registration_age")
