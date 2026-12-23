"""Лидерборд API: таблица лидерборда и публичная карточка пользователя."""

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_optional_current_user
from backend.db.session import get_db
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user import User
from backend.services.leaderboard import build_leaderboard

router = APIRouter(tags=["leaderboard"])


@router.get("/api/leaderboard")
async def leaderboard_board(
    scope: str = Query("elo", pattern="^(elo|puzzles|streak)$"),
    period: str = Query("all", pattern="^(all|week)$"),
    limit: int = Query(20, ge=1, le=100),
    current_user: User | None = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
):
    """GET /api/leaderboard?scope=elo&period=week&limit=20

    *scope*  — ``elo`` | ``puzzles`` | ``streak``
    *period* — ``all`` | ``week`` (только события за 7 дней)
    *limit*  — 1..100, по умолчанию 20
    Авторизация необязательна: если токен передан — ``is_me`` будет
    работать для текущего юзера, иначе False.
    """
    week_cutoff = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=7)

    if scope == "elo":
        # Elo не историчен: период игнорируется.
        result = await db.execute(
            select(User.id, User.nickname, User.elo, User.elo.label("value"))
            .where(User.elo.is_not(None))
            .order_by(User.elo.desc())
        )
        rows = [
            {"user_id": row.id, "nickname": row.nickname or "", "elo": row.elo, "value": row.value or 0}
            for row in result.mappings().all()
        ]
    elif scope == "puzzles":
        # Число верных попыток за период.
        if period == "week":
            result = await db.execute(
                select(User.id, User.nickname, func.count(PuzzleAttempt.id).label("value"))
                .join(PuzzleAttempt, User.id == PuzzleAttempt.user_id)
                .where(
                    PuzzleAttempt.correct.is_(True),
                    PuzzleAttempt.created_at >= week_cutoff,
                )
                .group_by(User.id, User.nickname)
            )
        else:
            result = await db.execute(
                select(User.id, User.nickname, func.count(PuzzleAttempt.id).label("value"))
                .join(PuzzleAttempt, User.id == PuzzleAttempt.user_id)
                .where(PuzzleAttempt.correct.is_(True))
                .group_by(User.id, User.nickname)
            )
        rows = [
            {"user_id": row.id, "nickname": row.nickname or "", "elo": None, "value": row.value}
            for row in result.mappings().all()
        ]
    else:  # scope == "streak" validated by Query
        result = await db.execute(
            select(User.id, User.nickname, User.puzzle_streak, User.puzzle_streak.label("value"))
            .order_by(User.puzzle_streak.desc().nullslast())
        )
        rows = [
            {"user_id": row.id, "nickname": row.nickname or "", "elo": row.puzzle_streak, "value": row.value or 0}
            for row in result.mappings().all()
        ]

    # 2. Сборка ответного объекта через чистый сервис.
    response = build_leaderboard(
        rows=rows,
        scope=scope,
        period=period,
        limit=limit,
        current_user_id=current_user.id if current_user else None,
    )

    # 3. Headers: Cache-Control только для этого эндпоинта.
    # private, а не public: is_me зависит от токена, и общий кэш не должен
    # отдавать чужую пометку другому пользователю.
    return JSONResponse(
        content=response,
        headers={"Cache-Control": "private, max-age=60"},
    )


@router.get("/api/users/{user_id}/public")
async def user_public_profile(
    user_id: int,
    current_user: User | None = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
):
    """GET /api/users/{user_id}/public — публичная карточка пользователя.

    Возвращает открытые данные без email, password_hash, onboarding и токенов.
    404 — если пользователь не найден.
    """
    user = await db.get(User, user_id)
    if not user:
        return JSONResponse(
            status_code=404,
            content={"detail": "Пользователь не найден"},
            headers={"Cache-Control": "public, max-age=60"},
        )

    joined_at = user.created_at
    if isinstance(joined_at, datetime):
        joined_at = joined_at.strftime("%b %Y")

    return JSONResponse(
        content={
            "id": user.id,
            "login": user.login,
            "nickname": user.nickname or user.login,
            "elo": user.elo,
            "role": user.effective_role,
            "puzzle_streak": int(user.puzzle_streak or 0),
            "equipped_avatar_frame": user.equipped_avatar_frame,
            "equipped_profile_accent": user.equipped_profile_accent,
            "joined_at": joined_at,
        },
        headers={"Cache-Control": "public, max-age=60"},
    )
