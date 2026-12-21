"""Тесты кэша разбора партии: ключ, чтение, запись, устаревание."""

from datetime import UTC, datetime, timedelta

import pytest
from asyncio import gather
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.db.base import Base
from backend.models.game_review import GameReview
from backend.services.review_cache import (
    TTL,
    compute_cache_key,
    get_cached_review,
    store_review,
)


def _session(tmp_path):
    """Сессия на отдельной временной базе: тесты не мешают друг другу."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/cache.db")
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def test_cache_key_is_stable_and_separates_inputs():
    first = compute_cache_key("w", None, ["e2e4", "e7e5"])
    assert first == compute_cache_key("w", None, ["e2e4", "e7e5"])
    # Сторона, стартовая позиция и ходы дают разные ключи: иначе отчёт
    # за белых отдавался бы за чёрных.
    assert first != compute_cache_key("b", None, ["e2e4", "e7e5"])
    assert first != compute_cache_key(
        "w", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", ["e2e4"]
    )
    assert first != compute_cache_key("w", None, ["d2d4", "d7d5"])
    assert len(first) == 40


@pytest.mark.asyncio
async def test_store_then_get_returns_payload(tmp_path):
    engine, factory = _session(tmp_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = factory()
    key = compute_cache_key("w", None, ["e2e4"])
    payload = {"player_color": "w", "accuracy": 87.5}

    await store_review(db, key, "w", None, payload)

    assert await get_cached_review(db, key) == payload
    await db.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_repeated_store_updates_payload(tmp_path):
    engine, factory = _session(tmp_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = factory()
    key = compute_cache_key("w", None, ["e2e4"])
    await store_review(db, key, "w", None, {"accuracy": 1})
    await store_review(db, key, "w", None, {"accuracy": 2})

    assert await get_cached_review(db, key) == {"accuracy": 2}
    await db.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_expired_review_is_a_miss(tmp_path):
    engine, factory = _session(tmp_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = factory()
    key = compute_cache_key("w", None, ["e2e4"])
    await store_review(db, key, "w", None, {"accuracy": 50.0})

    row = await db.get(GameReview, 1)
    row.created_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=31)
    await db.commit()

    assert await get_cached_review(db, key) is None
    await db.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_both_sides_key_differentiation(tmp_path):
    engine, factory = _session(tmp_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = factory()
    
    # Same FEN and moves, different both_sides values
    key_same = compute_cache_key("w", None, ["e2e4", "e7e5"], both_sides=False)
    key_diff = compute_cache_key("w", None, ["e2e4", "e7e5"], both_sides=True)
    
    assert key_same != key_diff
    assert len(key_same) == 40
    assert len(key_diff) == 40
    
    await db.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_store_same_key(tmp_path):
    engine, factory = _session(tmp_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = factory()
    
    key = compute_cache_key("w", None, ["e2e4"])
    payload = {"player_color": "w", "accuracy": 87.5}
    
    # Run two concurrent store operations using two separate sessions
    async def store1():
        db1 = factory()
        await store_review(db1, key, "w", None, payload)
        await db1.close()
    
    async def store2():
        db2 = factory()
        await store_review(db2, key, "w", None, {"player_color": "w", "accuracy": 95.0})
        await db2.close()
    
    await gather(store1(), store2())
    
    # Ровно одна строка, запись любого из конкурентов выжила.
    result = await db.scalars(select(GameReview).where(GameReview.cache_key == key))
    rows = result.all()
    assert len(rows) == 1
    assert rows[0].payload in (
        {"player_color": "w", "accuracy": 87.5},
        {"player_color": "w", "accuracy": 95.0},
    )
    assert rows[0].created_at is not None
    
    await db.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_store_refreshes_expired_row(tmp_path):
    engine, factory = _session(tmp_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = factory()
    key = compute_cache_key("w", None, ["e2e4"])
    await store_review(db, key, "w", None, {"accuracy": 50.0})

    # Прокидываем created_at строки в прошлое.
    row = await db.scalar(select(GameReview).where(GameReview.cache_key == key))
    row.created_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=31)
    await db.commit()

    # Записываем повторно: существующая строка обновляется,
    # created_at переводится в будущее.
    await store_review(db, key, "w", None, {"accuracy": 77.0})

    updated = await db.scalar(select(GameReview).where(GameReview.cache_key == key))
    assert updated.payload == {"accuracy": 77.0}
    assert updated.created_at is not None
    created = updated.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    assert datetime.now(UTC) - created <= TTL

    # Из-за обновлённого created_at просроченной строки нет: payload доступен.
    assert await get_cached_review(db, key) == {"accuracy": 77.0}
    await db.close()
    await engine.dispose()