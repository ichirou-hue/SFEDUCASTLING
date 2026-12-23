"""GigaCoin balance, reward limits, deduplication and active-day streaks."""

from datetime import date, datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import backend.models  # noqa: F401 - register all tables in metadata
from backend.api_gateway.models import FinishGameRequest
from backend.api_gateway.routes.game import _verified_maia_result, _verified_maia_loss
from backend.db.base import Base
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user import User
from backend.services.gigacoin_service import (
    DAILY_CAP,
    DAILY_GOAL_PUZZLES,
    DAILY_GOAL_REWARD,
    MAIA_LEVEL_CLEAR_REWARD,
    MAIA_WIN_COINS,
    MAIA_DAILY_LOSS_CAP,
    MAIA_LOSS_COINS,
    PUZZLE_DAILY_CAP,
    TRAINING_FIRST_CORRECT,
    TRAINING_REPEAT,
    award_gigacoins,
    charge_maia_loss,
    maia_loss_penalty,
    MODULE_COMPLETE_REWARD,
    award_daily_learning_goal,
    daily_learning_goal_status,
    maia_level_clear_reward,
    maia_win_reward,
    puzzle_reward,
    training_solve_reward,
)
from backend.services.quests import quest_reason


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        user = User(
            login="test-user",
            email=None,
            password_hash="test",
        )
        session.add(user)
        await session.flush()
        yield session, user
    await engine.dispose()


def test_reward_tables_match_the_proposed_difficulty_curve():
    assert [puzzle_reward(rating) for rating in (700, 1199, 1200, 1799, 1800, 2400)] == [1, 1, 2, 2, 3, 3]
    levels = tuple(range(800, 2601, 100))
    # Интерфейс предлагает ровно эти уровни Maia3, значит награда и штраф
    # должны быть определены на каждом из них.
    assert tuple(MAIA_WIN_COINS) == levels
    assert tuple(MAIA_LOSS_COINS) == levels
    wins = [MAIA_WIN_COINS[level] for level in levels]
    losses = [MAIA_LOSS_COINS[level] for level in levels]
    assert wins == sorted(wins)
    assert losses == sorted(losses, reverse=True)
    assert maia_win_reward(800) == 1
    assert maia_win_reward(1100) == 2
    assert maia_win_reward(2600) == 14
    assert maia_win_reward(3600) == 0  # Stockfish isn't one of Maia's levels.
    assert maia_loss_penalty(800) == 4
    assert maia_loss_penalty(2600) == 1
    assert maia_loss_penalty(3600) == 0


def test_training_reward_is_paid_once_per_day():
    """Повтор задачи в тот же день не приносит монет: только первое решение
    и возврат на следующий день (иначе серия «уйти-вернуться» фармит валюту)."""
    today = date(2026, 5, 20)
    yesterday = date(2026, 5, 19)
    assert training_solve_reward([], today) == ("training_first", TRAINING_FIRST_CORRECT)
    assert training_solve_reward([yesterday], today) == ("training_repeat", TRAINING_REPEAT)
    assert training_solve_reward([today], today) is None
    assert training_solve_reward([yesterday, today], today) is None

    assert DAILY_GOAL_REWARD == 5
    assert DAILY_GOAL_PUZZLES == 3
    assert MODULE_COMPLETE_REWARD == 10
    assert MAIA_LEVEL_CLEAR_REWARD == 5
    assert maia_level_clear_reward(800) == 5
    assert maia_level_clear_reward(1200) == 5
    assert maia_level_clear_reward(2600) == 5
    assert maia_level_clear_reward(2700) == 0
    assert maia_level_clear_reward(850) == 0


def test_game_reward_requires_a_replayed_terminal_result():
    # Fool's Mate is real, but too short to count as a rated/rewarded game.
    request = FinishGameRequest(
        moves=["f2f3", "e7e5", "g2g4", "d8h4"],
        elo=1100,
        engine="maia3",
        result="0-1",
        status="checkmate",
        player_color="b",
    )
    assert _verified_maia_result(request) is None


def test_resignation_loss_requires_legal_moves_and_player_move():
    request = FinishGameRequest(moves=["e2e4"], elo=1100, engine="maia3",
                                result="0-1", status="resigned", player_color="w")
    assert _verified_maia_loss(request)
    assert not _verified_maia_loss(request.model_copy(update={"moves": ["e2e5"]}))
    assert not _verified_maia_loss(request.model_copy(update={"result": "1-0"}))
    assert not _verified_maia_loss(request.model_copy(update={"moves": []}))


@pytest.mark.asyncio
async def test_maia_loss_is_idempotent_capped_and_cannot_overdraw(db):
    session, user = db
    user.gigacoins = 20
    assert await charge_maia_loss(session, user, "loss-1", 3) == 3
    assert await charge_maia_loss(session, user, "loss-1", 3) == 0
    for index in range(2, 8):
        await charge_maia_loss(session, user, f"loss-{index}", 3)
    assert user.gigacoins == 20 - MAIA_DAILY_LOSS_CAP
    user.gigacoins = 1
    assert await charge_maia_loss(session, user, "loss-after-cap", 3) == 0
    assert user.gigacoins == 1


@pytest.mark.asyncio
async def test_maia_loss_stops_at_zero_balance(db):
    session, user = db
    user.gigacoins = 1
    assert await charge_maia_loss(session, user, "low-balance", 3) == 1
    assert user.gigacoins == 0


@pytest.mark.asyncio
async def test_award_is_idempotent_and_puzzle_rewards_have_their_own_cap(db):
    session, user = db
    now = datetime(2026, 10, 21, 9, tzinfo=timezone.utc)

    assert await award_gigacoins(session, user, "puzzle", "puzzle-1", 3, now=now) == 3
    assert await award_gigacoins(session, user, "puzzle", "puzzle-1", 3, now=now) == 0
    puzzle_total = 3
    for index in range(2, 20):
        puzzle_total += await award_gigacoins(
            session, user, "puzzle", f"puzzle-{index}", 3, now=now
        )
    assert puzzle_total == PUZZLE_DAILY_CAP

    # Puzzles have a separate daily budget: their coins do not eat into
    # the 50-coin cap for other activities, and other activities do not
    # block puzzle rewards before their own 30-coin cap is reached.
    assert await award_gigacoins(session, user, "maia_game", "game-1", 60, now=now) == DAILY_CAP
    assert await award_gigacoins(session, user, "maia_game", "game-2", 3, now=now) == 0
    assert user.gigacoins == PUZZLE_DAILY_CAP + DAILY_CAP
    event_count = await session.scalar(select(func.count(GigacoinEvent.id)))
    assert event_count == 22  # 21 reward ledger rows + one daily activity marker.


@pytest.mark.asyncio
async def test_puzzles_keep_rewarding_after_other_daily_cap(db):
    """Puzzles have their own 30-coin budget, independent of the 50 cap."""
    session, user = db
    now = datetime(2026, 10, 21, 9, tzinfo=timezone.utc)

    assert await award_gigacoins(
        session, user, "training_first", "task-1", DAILY_CAP, now=now
    ) == DAILY_CAP
    assert await award_gigacoins(
        session, user, "puzzle", "puzzle-after-cap", 3, now=now
    ) == 3
    assert user.gigacoins == DAILY_CAP + 3


@pytest.mark.asyncio
async def test_quest_rewards_do_not_consume_daily_cap(db):
    """Награды за квесты выдаются поверх дневного лимита.

    Они не должны уменьшать остаток обычных наград за день: иначе
    выполненный квест «съедал» бы лимит партий и заданий.
    """
    session, user = db
    now = datetime(2026, 10, 21, 9, tzinfo=timezone.utc)

    assert await award_gigacoins(
        session, user, quest_reason("active_week"), "2026-W43", 10, now=now, exempt_daily_cap=True
    ) == 10
    assert await award_gigacoins(
        session, user, "training_first", "task-1", DAILY_CAP, now=now
    ) == DAILY_CAP
    assert user.gigacoins == DAILY_CAP + 10


@pytest.mark.asyncio
async def test_each_seventh_active_day_adds_a_streak_bonus(db):
    session, user = db
    first_day = datetime(2026, 10, 15, 9, tzinfo=timezone.utc)

    rewards = [
        await award_gigacoins(
            session,
            user,
            "training_first",
            f"task-{day}",
            2,
            now=first_day + timedelta(days=day),
        )
        for day in range(7)
    ]

    assert rewards[:6] == [2] * 6
    assert rewards[6] == 12  # 2 for the activity and 10 for the seven-day streak.
    assert user.gigacoins == 24


@pytest.mark.asyncio
async def test_daily_goal_requires_three_distinct_solved_puzzles_and_pays_once(db):
    session, user = db
    now = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)

    for puzzle_id in ("daily-a", "daily-b"):
        session.add(PuzzleAttempt(
            user_id=user.id,
            puzzle_id=puzzle_id,
            correct=True,
            created_at=now,
        ))
    await session.flush()

    status = await daily_learning_goal_status(session, user.id, now=now)
    assert status["completed"] is False
    assert status["solved_puzzles"] == 2
    assert await award_daily_learning_goal(session, user, now=now) == 0

    session.add(PuzzleAttempt(
        user_id=user.id,
        puzzle_id="daily-c",
        correct=True,
        created_at=now,
    ))
    await session.flush()

    status = await daily_learning_goal_status(session, user.id, now=now)
    assert status["completed"] is True
    assert status["solved_puzzles"] == 3

    assert await award_daily_learning_goal(session, user, now=now) == DAILY_GOAL_REWARD
    assert await award_daily_learning_goal(session, user, now=now) == 0

    status = await daily_learning_goal_status(session, user.id, now=now)
    assert status["claimed"] is True
    assert user.gigacoins == DAILY_GOAL_REWARD


@pytest.mark.asyncio
async def test_repeating_same_puzzle_does_not_complete_daily_goal(db):
    session, user = db
    now = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)

    for _ in range(3):
        session.add(PuzzleAttempt(
            user_id=user.id,
            puzzle_id="same-puzzle",
            correct=True,
            created_at=now,
        ))
    await session.flush()

    status = await daily_learning_goal_status(session, user.id, now=now)
    assert status["solved_puzzles"] == 1
    assert status["completed"] is False
    assert await award_daily_learning_goal(session, user, now=now) == 0


@pytest.mark.asyncio
async def test_maia_level_completion_reward_is_once_per_level(db):
    session, user = db
    now = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)

    assert await award_gigacoins(
        session,
        user,
        "maia_level_complete",
        "1200",
        maia_level_clear_reward(1200),
        now=now,
    ) == MAIA_LEVEL_CLEAR_REWARD

    assert await award_gigacoins(
        session,
        user,
        "maia_level_complete",
        "1200",
        maia_level_clear_reward(1200),
        now=now,
    ) == 0

    assert await award_gigacoins(
        session,
        user,
        "maia_level_complete",
        "1300",
        maia_level_clear_reward(1300),
        now=now,
    ) == MAIA_LEVEL_CLEAR_REWARD

    assert user.gigacoins == MAIA_LEVEL_CLEAR_REWARD * 2
