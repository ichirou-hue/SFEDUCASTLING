"""Подтверждение почты для совершеннолетних и отложенная привязка профиля."""
from alembic import op
import sqlalchemy as sa

revision = "fd983b17a2e4"
down_revision = "f42b618ec901"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("pending_registrations") as batch:
        batch.alter_column("guardian_email", existing_type=sa.String(255), nullable=True)
        batch.add_column(sa.Column("chess_platform", sa.String(16), nullable=True))
        batch.add_column(sa.Column("chess_username", sa.String(64), nullable=True))
    op.execute("UPDATE pending_registrations SET guardian_email = NULL WHERE age >= 18 AND guardian_email = ''")


def downgrade():
    # Сохраняем ещё действующие ссылки при возврате к прежней схеме.
    op.execute("UPDATE pending_registrations SET guardian_email = '' WHERE guardian_email IS NULL")
    with op.batch_alter_table("pending_registrations") as batch:
        batch.drop_column("chess_username")
        batch.drop_column("chess_platform")
        batch.alter_column("guardian_email", existing_type=sa.String(255), nullable=False)
