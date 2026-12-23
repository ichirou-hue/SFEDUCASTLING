"""Учёт дней, когда пользователь заходил в приложение.

Визит фиксируется при регистрации, входе, открытии
профиля (/api/auth/me). Серия дней строится по объединению этих дат с
днями учебной активности - см. ``training_service._current_streak``.
"""

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.user_activity_day import UserActivityDay
from backend.services.local_time import local_today


async def record_user_visit(db: AsyncSession, user_id: int) -> None:
    """Отмечает сегодняшний день как день визита (идемпотентно).

    День регистрации должен совпадать с днём квестов, даже если база живёт в UTC.
    Уникальный индекс исключает дубли при параллельных запросах.
    """
    today = local_today()

    values = {"user_id": user_id, "activity_date": today}
    if db.get_bind().dialect.name == "sqlite":
        stmt = sqlite_insert(UserActivityDay).values(**values)
    else:
        stmt = pg_insert(UserActivityDay).values(**values)
    await db.execute(
        stmt.on_conflict_do_nothing(index_elements=["user_id", "activity_date"])
    )
    await db.commit()
