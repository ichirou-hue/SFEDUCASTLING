"""Квесты дня: расчёт прогресса без обращений к БД.

Ежедневные квесты — это {code, title, description, period, target, progress,
done, reward, reward_hint, claimed}. Прогресс не превышает target,
done = progress >= target. Награда здесь только числом и подсказкой:
сами монеты начисляет POST /api/quests/claim.
"""

from datetime import date, timedelta

from backend.services.quests import build_quests, quest_claim_ref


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

    required = {
        "code",
        "title",
        "description",
        "period",
        "target",
        "progress",
        "done",
        "reward",
        "reward_hint",
        "claimed",
    }
    rewards = {
        "play_game": 2,
        "solve_puzzles": 3,
        "do_lesson": 2,
        "active_week": 10,
    }

    for quest in quests:
        assert required.issubset(quest.keys())
        assert quest["title"]
        assert quest["description"]
        assert quest["reward"] == rewards[quest["code"]]
        assert quest["reward_hint"] == f"+{quest['reward']} GigaCoin"
        assert quest["claimed"] is False
        assert quest["period"] == ("weekly" if quest["code"] == "active_week" else "daily")


def test_claimed_codes_are_marked_without_changing_progress():
    quests = build_quests(
        games_today=1,
        puzzles_today=0,
        lessons_today=0,
        activity_days=1,
        streak=1,
        claimed_codes={"play_game"},
    )

    by_code = {q["code"]: q for q in quests}
    assert by_code["play_game"]["claimed"] is True
    assert by_code["play_game"]["done"] is True
    assert by_code["solve_puzzles"]["claimed"] is False
    assert by_code["active_week"]["claimed"] is False


def test_claim_ref_is_daily_for_daily_quests_and_weekly_for_active_week():
    monday = date(2026, 12, 21)
    sunday = monday + timedelta(days=6)
    next_monday = monday + timedelta(days=7)

    assert quest_claim_ref("play_game", monday) == "2026-12-21"
    assert quest_claim_ref("solve_puzzles", sunday) == "2026-12-27"

    # Недельный квест — один ключ на ISO-неделю, чтобы награда не
    # выдавалась повторно каждый день, пока квест остаётся выполненным.
    week_ref = quest_claim_ref("active_week", monday)
    assert week_ref == quest_claim_ref("active_week", sunday)
    assert quest_claim_ref("active_week", next_monday) != week_ref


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
