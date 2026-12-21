"""SRS: расписание повторов тактических пазлов.

Интервалы переиспользуют коэффициенты ``services/review_logic.py`` —
её ``DEFAULT_EASE`` лежит в основе шагов (округлены до целых дней).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.puzzle_attempt import PuzzleAttempt
from backend.services.review_logic import DEFAULT_EASE

# Интервалы в днях для шагов 1, 2, 3, 4 и 5+: берутся из коэффициентов
# review_logic (1 день, затем умножение на ease ≈ 2.2, округляем до целых дней).
_INTERVAL_DAYS = [1, 3, 7, 14, 30]

ERROR_INTERVAL_MINUTES = 10
HINT_INTERVAL_DAYS = 1


def schedule_next(correct: bool, hint_used: bool, step: int) -> datetime:
    """Дату следующего повторения.

    - верное решение: ``now + интервал[step]`` (шаги 1, 2, 3, 4, 5+ -> 1, 3,
      7, 14, 30 дней);
    - ошибка: ``now + 10 минут``;
    - с подсказкой: ``now + 1 день``.
    """
    current = datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)

    if hint_used:
        return current + timedelta(days=HINT_INTERVAL_DAYS)
    if not correct:
        return current + timedelta(minutes=ERROR_INTERVAL_MINUTES)

    index = max(0, min(step - 1, len(_INTERVAL_DAYS) - 1))
    return current + timedelta(days=_INTERVAL_DAYS[index])


def is_due(attempt: PuzzleAttempt, now: datetime) -> bool:
    """Поругался ли срок повторения попытки."""
    if attempt.next_review_at is None:
        return True
    due = attempt.next_review_at
    if due.tzinfo is None:
        due = due.replace(tzinfo=UTC)
    return now >= due


async def record_attempt(
    db: AsyncSession,
    *,
    user_id: int,
    puzzle_id: str,
    correct: bool,
    hint_used: bool,
    step: int,
) -> PuzzleAttempt:
    """Пишет новую PuzzleAttempt с next_review_at по правилам SRS."""
    next_review_at = schedule_next(correct, hint_used, step)
    attempt = PuzzleAttempt(
        user_id=user_id,
        puzzle_id=puzzle_id,
        correct=correct,
        hint_used=hint_used,
        next_review_at=next_review_at,
    )
    db.add(attempt)
    await db.flush()
    return attempt
