"""Кэш разбора партии: ключ, чтение, запись и обёртка над движком.

Разбор партии детерминирован для одного и того же набора ходов, поэтому
повторный запрос не должен снова гонять Stockfish по всем полуходах.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.game_review import GameReview
from backend.services.game_review import review_both_sides, review_game

# Сколько хранится готовый отчёт. Разбор зависит только от ходов, но
# старые строки всё равно убираем: таблица иначе растёт без предела.
TTL = timedelta(days=30)


def compute_cache_key(
    player_color: str,
    start_fen: str | None,
    moves: list[str],
    both_sides: bool = False,
) -> str:
    """Ключ разбора: сторона, стартовая позиция, ходы и режим."""
    raw = "|".join(
        (
            "w" if player_color == "w" else "b",
            "both" if both_sides else "",
            start_fen or "",
            ",".join(moves),
        )
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]


async def get_cached_review(db: AsyncSession, key: str) -> dict[str, Any] | None:
    """Готовый отчёт по ключу или ``None``, если его нет или он устарел."""
    row = await db.scalar(select(GameReview).where(GameReview.cache_key == key))
    if row is None:
        return None
    created = row.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    if datetime.now(UTC) - created > TTL:
        return None
    return row.payload


async def store_review(
    db: AsyncSession,
    key: str,
    player_color: str,
    start_fen: str | None,
    payload: dict[str, Any],
) -> None:
    """Сохраняет отчёт: вставка или обновление по ключу.

    ``ON CONFLICT`` не используется: он различается по диалектам, а
    проверка перед вставкой обходится одним запросом и работает и на
    SQLite, и на PostgreSQL.

    Параллельные разборы одного ключа могут вызвать ``IntegrityError``:
    после ошибок транзакции сбрасываем сессию и читаем существующую
    строку, обновляем её payload и ``created_at``.
    """
    try:
        row = await db.scalar(select(GameReview).where(GameReview.cache_key == key))
        if row is None:
            db.add(
                GameReview(
                    cache_key=key,
                    player_color="w" if player_color == "w" else "b",
                    start_fen=start_fen,
                    payload=payload,
                )
            )
        else:
            row.payload = payload
            row.created_at = datetime.now(UTC).replace(tzinfo=None)
        await db.commit()
    except IntegrityError:
        await db.rollback()
        row = await db.scalar(
            select(GameReview).where(GameReview.cache_key == key)
        )
        if row is None:
            raise
        row.payload = payload
        row.created_at = datetime.now(UTC).replace(tzinfo=None)
        await db.commit()


async def review_game_cached(
    db: AsyncSession,
    *,
    moves: list[str],
    player_color: str = "w",
    start_fen: str | None = None,
    both_sides: bool = False,
) -> dict[str, Any]:
    """Разбор партии с кэшем в БД.

    Движок работает в пуле потоков: сама оценка синхронная и надолго
    занимает поток, но event loop при этом свободен.
    """
    key = compute_cache_key(player_color, start_fen, moves, both_sides)
    cached = await get_cached_review(db, key)
    if cached is not None:
        return cached

    if both_sides:
        report = await run_in_threadpool(
            review_both_sides, moves, start_fen=start_fen
        )
    else:
        report = await run_in_threadpool(
            review_game, moves, player_color=player_color, start_fen=start_fen
        )

    await store_review(db, key, player_color, start_fen, report)
    return report