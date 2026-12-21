"""merge rating history and parental consent heads

Обе ветки добавились параллельно от dd44ee55ff66: рейтинг и согласие
родителя. Мерж-ревизия сводит цепочку к одной голове.

Revision ID: 11aa22bb33cc
Revises: ee77ff88aa99, ff88aa99bb00
"""

from collections.abc import Sequence

revision: str = "11aa22bb33cc"
down_revision: str | Sequence[str] | None = ("ee77ff88aa99", "ff88aa99bb00")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Ничего не делает: обе ветки уже применили свои DDL."""


def downgrade() -> None:
    """Ничего не делает: откат идёт по веткам ниже."""
