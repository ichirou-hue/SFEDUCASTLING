"""Лидерборд: чистая сборка строк рейтинга из подготовленных данных.

Функция не ходит в БД: маршруты заранее готовят строки (aggregation-запросы
в routes/leaderboard.py) и передают их сюда. Так логика ранжирования
тестируется без базы, а запросы остаются в одном месте - в роутере.

Периоды:
- ``all``  - все события без ограничения по времени;
- ``week`` - только события за последние 7 дней.

Для scope ``elo`` период игнорируется: рейтинг Elo не историчен, у него
нет даты события, поэтому отфильтровать "Elo за неделю" невозможно.
Факт игнорирования отдаём наружу полем ``period_applied: false``,
чтобы фронт и тесты могли это заметить.
"""

from __future__ import annotations

SCOPES = ("elo", "puzzles", "streak")
PERIODS = ("all", "week")

# Число дней, попадающих в недельный период.
WEEK_DAYS = 7


def _safe_int(value, default=0) -> int:
    """Безопасное приведение к int: None -> default, строки -> int(str)."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_leaderboard(
    rows: list[dict],
    scope: str,
    period: str = "all",
    limit: int = 20,
    current_user_id: int | None = None,
) -> dict:
    """Собирает лидерборд из подготовленных строк.

    Args:
        rows: строки вида ``{user_id, nickname, elo, value}``, где ``value`` -
            агрегат по scope (рейтинг, число верных пазлов или серия).
            Для scope ``week`` маршруты уже должны отфильтровать события
            по 7 дням и положить в ``value`` только свежий агрегат.
        scope: ``elo`` | ``puzzles`` | ``streak``.
        period: ``all`` | ``week``; для ``elo`` игнорируется
            (рейтинг не историчен), ответ помечается ``period_applied: false``.
        limit: сколько строк оставить (маршрут уже валидирует 1..100).
        current_user_id: id авторизованного пользователя для метки ``is_me``;
            None - запрос анонимный, ``is_me`` False у всех.

    Returns:
        ``{"scope", "period", "period_applied", "items": [...]}``, где каждая
        строка - ``{rank, user_id, nickname, elo, value, is_me}``.

    Raises:
        ValueError: неизвестный scope или period.
    """
    if scope not in SCOPES:
        raise ValueError(f"Неизвестный scope: {scope!r}")
    if period not in PERIODS:
        raise ValueError(f"Неизвестный period: {period!r}")

    # elo не историчен: период всегда считается неприменённым.
    period_applied = period == "week" and scope != "elo"

    # Сортировка по убыванию значения; при равных значениях выше
    # тот, у кого меньше user_id (стабильный, детерминированный порядок).
    ordered = sorted(
        rows,
        key=lambda row: (
            -_safe_int(row.get("value")),  # отрицательное для убывания
            _safe_int(row.get("user_id")),  # fallback to 0 if None
        ),
    )

    items = []
    for position, row in enumerate(ordered[: max(0, limit)], start=1):
        user_id = row.get("user_id")
        items.append(
            {
                "rank": position,
                "user_id": user_id,
                "nickname": row.get("nickname"),
                "elo": _safe_int(row.get("elo")),
                "value": _safe_int(row.get("value")),
                "is_me": current_user_id is not None and _safe_int(user_id) == _safe_int(current_user_id),
            }
        )

    return {
        "scope": scope,
        "period": period,
        "period_applied": period_applied,
        "items": items,
    }


def _as_number(value) -> int:
    """Приводит значение к int; None считается нулём (пустые агрегаты)."""
    if value is None:
        return 0
    return int(value)
