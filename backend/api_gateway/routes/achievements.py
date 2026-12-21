"""API роут для достижений.

GET /api/achievements — авторизованный роут, возвращает каталог с
признаком unlocked и временем. При каждом вызове пересчитывает и сохраняет
новые строки (insert с защитой от гонки через select перед add).
"""

from datetime import UTC, datetime
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.user_achievement import UserAchievement
from backend.models.user import User
from backend.services.achievements import ACHIEVEMENTS, evaluate, collect_stats


router = APIRouter(prefix="/api/achievements", tags=["achievements"])


@router.get("", response_model=list[dict])
async def get_achievements(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Возвращает каталог достижений с признаком unlocked и временем.

    При каждом вызове:
    1. Собираем статистику пользователя.
    2. Оцениваем, какие достижения новые.
    3. Сохраняем их в БД (insert с защитой от гонки).
    4. Возвращаем список словарей:
        {
            "code": "...",
            "title": "...",
            "description": "...",
            "unlocked": true|false,
            "unlocked_at": "2026-12-21T10:30:00.123Z" | null,
        }
    """
    # 1. Сбор статистики
    stats = await collect_stats(db, current_user.id)

    # 2. Оценка новых достижений
    new_codes = evaluate(stats)

    # 3. Сохранение новых строк с защитой от гонки
    for code in new_codes:
        # Проверяем, не существует ли уже
        existing = await db.scalar(
            select(UserAchievement.id)
            .where(
                UserAchievement.user_id == current_user.id,
                UserAchievement.code == code,
            )
        )
        if existing is None:
            # Добавляем новую строку
            new_row = UserAchievement(
                user_id=current_user.id,
                code=code,
                # Колонка naive (timestamp without time zone), храним UTC.
                unlocked_at=datetime.now(UTC).replace(tzinfo=None),
            )
            db.add(new_row)
            await db.commit()
            await db.refresh(new_row)

    # 4. Формируем ответ
    result: list[dict] = []
    for ach in ACHIEVEMENTS:
        code = ach["code"]
        unlocked_row = await db.scalar(
            select(UserAchievement.id)
            .where(
                UserAchievement.user_id == current_user.id,
                UserAchievement.code == code,
            )
        )
        unlocked = unlocked_row is not None
        unlocked_at = None
        if unlocked:
            row = await db.scalar(
                select(UserAchievement.unlocked_at)
                .where(
                    UserAchievement.user_id == current_user.id,
                    UserAchievement.code == code,
                )
            )
            unlocked_at = row.isoformat() if row else None

        result.append(
            {
                "code": code,
                "title": ach["title"],
                "description": ach["description"],
                "unlocked": unlocked,
                "unlocked_at": unlocked_at,
            }
        )
    return result
