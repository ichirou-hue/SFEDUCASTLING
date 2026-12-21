"""Использованные подсказки движка (сравнение ходов Stockfish и Maia3)."""

from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import ForeignKey, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base, BigIntPK

# Сколько подсказок партия ещё считается честной. Больше - партия
# «assisted»: монеты за победу над Maia3 не начисляются и уровень не
# засчитывается.
HINT_LIMIT = 3


class GameHint(Base):
    """Подсказка на конкретном состоянии партии.

    Ключ учёта - история ходов, а не позиция на доске: FEN присылает
    клиент, и его легко подделать (убрать поле рокировки или счётчик
    хода). История же входит в саму партию, поэтому подсказка
    принадлежит партии тогда и только тогда, когда её префикс совпадает
    с началом этой партии.
    """

    __tablename__ = "game_hints"
    __table_args__ = (
        Index("ix_game_hints_user_game_uid", "user_id", "game_uid"),
        Index("uq_game_hints_user_prefix", "user_id", "game_uid", "moves_prefix", unique=True),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Идентификатор партии с клиента: связывает подсказки одной партии,
    # даже если игрок отменил ход и история вернулась назад.
    game_uid: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # История партии на момент запроса: UCI-ходы через запятую.
    moves_prefix: Mapped[str] = mapped_column(Text, nullable=False)
    # Отпечаток партии, к которой отнесена подсказка. Заполняется при
    # завершении: засчитанная подсказка больше не может достаться другой
    # партии, поэтому брошенная партия не портит следующую честную.
    consumed_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)


def normalize_moves(moves: list[str] | None) -> list[str]:
    """Ходы в каноническом виде: нижний регистр, без пустых."""
    return [str(move).strip().lower() for move in (moves or []) if str(move).strip()]


def moves_key(moves: list[str] | None) -> str:
    """Ключ истории: строка для сравнения префиксов."""
    return ",".join(normalize_moves(moves))


def is_prefix_of(prefix: str, moves: list[str]) -> bool:
    """История подсказки - начало этой партии."""
    tokens = [token for token in prefix.split(",") if token]
    game = normalize_moves(moves)
    return len(tokens) <= len(game) and game[: len(tokens)] == tokens


def count_hints_in_game(prefixes: Iterable[str], moves: list[str]) -> int:
    """Сколько подсказок относятся к этой партии по истории ходов."""
    return sum(1 for prefix in prefixes if is_prefix_of(prefix, moves))
