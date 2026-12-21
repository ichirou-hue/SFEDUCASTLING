"""Квесты дня: расчёт прогресса без обращений к БД.

Ежедневные квесты — это {code, title, target, progress, done, reward_hint}.
Прогресс не превышает target, done = progress >= target. Награда здесь
только подсказкой: сами монеты начисляются в отдельной ветке.
"""

from datetime import date, timedelta

from backend.services.quests import build_quests


def test_all_zeroes_give_zero_progress_and_not_done():
    quests = build_quests(
        games_today=0,
        puzzles_today=0,
        lessons_today=0,
        activity_days=0,
        streak=0,
    )

    assert len(quests) == 4

    by_code = {q["code"]: q for q in quests}
    assert by_code["play_game"]["progress"] == 0
    assert by_code["play_game"]["done"] is False
    assert by_code["solve_puzzles"]["progress"] == 0
    assert by_code["solve_puzzles"]["target"] == 3
    assert by_code["solve_puzzles"]["done"] is False
    assert by_code["do_lesson"]["progress"] == 0
    assert by_code["do_lesson"]["done"] is False
    assert by_code["active_week"]["progress"] == 0
    assert by_code["active_week"]["done"] is False


def test_one_game_completes_play_game_quest():
    quests = build_quests(
        games_today=1,
        puzzles_today=0,
        lessons_today=0,
        activity_days=1,
        streak=1,
    )

    play_game = next(q for q in quests if q["code"] == "play_game")

    assert play_game["target"] == 1
    assert play_game["progress"] == 1
    assert play_game["done"] is True
    # Остальные квесты не выполнены
    other = {q["code"]: q for q in quests if q["code"] != "play_game"}
    assert all(q["done"] is False for q in other.values())


def test_progress_never_exceeds_target():
    # 10 решённых пазлов при target=3: прогресс должен быть ровно 3.
    quests = build_quests(
        games_today=2,
        puzzles_today=10,
        lessons_today=4,
        activity_days=10,
        streak=7,
    )

    for quest in quests:
        assert quest["progress"] <= quest["target"]

    solve_puzzles = next(q for q in quests if q["code"] == "solve_puzzles")
    assert solve_puzzles["target"] == 3
    assert solve_puzzles["progress"] == 3
    assert solve_puzzles["done"] is True


def test_streak_counts_from_activity_days():
    # activity_days — это количество дней с активностью
    quests = build_quests(
        games_today=0,
        puzzles_today=0,
        lessons_today=0,
        activity_days=3,
        streak=3,
    )

    active_week = next(q for q in quests if q["code"] == "active_week")

    assert active_week["target"] == 7
    assert active_week["progress"] == 3
    assert active_week["done"] is False


def test_empty_activity_days_does_not_crash():
    quests = build_quests(
        games_today=0,
        puzzles_today=0,
        lessons_today=0,
        activity_days=0,
        streak=0,
    )

    active_week = next(q for q in quests if q["code"] == "active_week")

    assert active_week["progress"] == 0
    assert active_week["done"] is False


def test_quest_format_has_required_keys():
    quests = build_quests(
        games_today=1,
        puzzles_today=1,
        lessons_today=1,
        activity_days=1,
        streak=1,
    )

    required = {"code", "title", "target", "progress", "done", "reward_hint"}

    for quest in quests:
        assert required.issubset(quest.keys())
        assert isinstance(quest["reward_hint"], str)
        assert quest["reward_hint"].startswith("+2 GigaCoin")


def test_active_week_done_at_seven_days():
    quests = build_quests(
        games_today=0,
        puzzles_today=0,
        lessons_today=0,
        activity_days=7,
        streak=7,
    )

    active_week = next(q for q in quests if q["code"] == "active_week")

    assert active_week["progress"] == 7
    assert active_week["done"] is True


def test_progress_is_scoped_to_the_current_player(tmp_path):
    import asyncio
    from datetime import UTC, datetime

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.api_gateway.routes.quests import get_quests_today
    from backend.db.base import Base
    from backend.models.game import Game
    from backend.models.puzzle_attempt import PuzzleAttempt
    from backend.models.user import User
    from backend.services.achievements import collect_stats

    async def check():
        engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp_path / "daily.db"))
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            async with async_sessionmaker(engine)() as db:
                a = User(id=1, login="alice", password_hash="local")
                b = User(id=2, login="bob", password_hash="local")
                db.add_all([a, b])
                await db.flush()
                db.add(Game(user_id=1, white="AI", black="player", engine="maia3",
                            result="0-1", status="checkmate", elo=1300,
                            created_at=datetime.now(UTC).replace(tzinfo=None)))
                db.add(PuzzleAttempt(user_id=1, puzzle_id="p", correct=True))
                await db.flush()
                for user, expected in ((a, 1), (b, 0)):
                    response = await get_quests_today(current_user=user, db=db)
                    progress = {q["code"]: q["progress"] for q in response["quests"]}
                    assert progress["play_game"] == progress["solve_puzzles"] == expected
                    stats = await collect_stats(db, user.id)
                    assert stats["wins"] == stats["clean_maia_wins"] == expected
        finally:
            await engine.dispose()

    asyncio.run(check())
