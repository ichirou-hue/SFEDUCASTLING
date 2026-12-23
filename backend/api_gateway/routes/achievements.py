"""API роут для достижений.

GET /api/achievements — авторизованный роут, возвращает каталог с
признаком unlocked, временем открытия и прогрессом. При каждом вызове
пересчитывает и сохраняет новые строки (insert с защитой от гонки
через уникальный индекс и обработку IntegrityError).
"""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.user import User
from backend.models.user_achievement import UserAchievement
from backend.services.achievements import (
    ACHIEVEMENTS,
    achievement_progress,
    collect_stats,
    evaluate,
)

router = APIRouter(prefix="/api/achievements", tags=["achievements"])


async def _unlocked_map(db: AsyncSession, user_id: int) -> dict[str, datetime]:
    rows = await db.execute(
        select(UserAchievement.code, UserAchievement.unlocked_at).where(
            UserAchievement.user_id == user_id
        )
    )
    return {code: unlocked_at for code, unlocked_at in rows.all()}


@router.get("", response_model=list[dict])
async def get_achievements(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Возвращает каталог достижений с признаком unlocked и временем.

    При каждом вызове:
    1. Собираем статистику пользователя.
    2. Оцениваем, какие достижения новые.
    3. Сохраняем их в БД (один commit, гонка гасится уникальным индексом).
    4. Возвращаем список словарей:
        {
            "code": "...",
            "title": "...",
            "description": "...",
            "category": "games|puzzles|learning|activity",
            "tier": "bronze|silver|gold",
            "icon": "...",
            "unlocked": true|false,
            "unlocked_at": "2026-12-21T10:30:00" | null,
            "progress": 3,
            "target": 10,
            "percent": 30,
        }
    """
    # 1. Сбор статистики
    stats = await collect_stats(db, current_user.id)

    # 2. Оценка новых достижений
    new_codes = evaluate(stats)

    # 3. Сохранение новых строк
    unlocked = await _unlocked_map(db, current_user.id)
    pending = [code for code in new_codes if code not in unlocked]
    if pending:
        now = datetime.now(UTC).replace(tzinfo=None)
        for code in pending:
            db.add(
                UserAchievement(
                    user_id=current_user.id,
                    code=code,
                    # Колонка naive (timestamp without time zone), храним UTC.
                    unlocked_at=now,
                )
            )
        try:
            await db.commit()
        except IntegrityError:
            # Параллельный запрос успел записать те же достижения —
            # уникальный индекс не дал дублей, просто перечитываем.
            await db.rollback()
        unlocked = await _unlocked_map(db, current_user.id)

    # 4. Формируем ответ
    result: list[dict] = []
    for ach in ACHIEVEMENTS:
        code = ach["code"]
        target = int(ach["target"])
        progress = achievement_progress(ach, stats)
        unlocked_at = unlocked.get(code)
        result.append(
            {
                "code": code,
                "title": ach["title"],
                "reward": ach.get("reward", 0),
                "description": ach["description"],
                "category": ach["category"],
                "tier": ach["tier"],
                "icon": ach["icon"],
                "unlocked": unlocked_at is not None,
                "unlocked_at": unlocked_at.isoformat() if unlocked_at else None,
                "progress": progress,
                "target": target,
                "percent": round(progress / target * 100) if target else 0,
            }
        )
    return result
