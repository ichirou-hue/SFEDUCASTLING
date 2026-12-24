"""Unit tests for the in-memory puzzle duel engine."""

from __future__ import annotations

import time

import chess
import pytest

from backend.services import puzzle_duel as duel
from backend.services.puzzle_duel import (
    DuelError,
    PuzzleDuelManager,
    build_series,
    penalty_base,
    pick_penalty_puzzle,
    valid_puzzles,
)

START = 1000.0


def make_puzzle(pid: str, rating: int = 1000, moves: str = "e2e4 e7e5 g1f3") -> dict:
    return {"id": pid, "rating": rating, "fen": chess.STARTING_FEN, "moves": moves, "themes": ["tactics"]}


def series_pool() -> list[dict]:
    return [make_puzzle(f"P{i:02d}", 800 + i * 100) for i in range(12)]


def started_room(fmt: str = "series", puzzles: list[dict] | None = None, host_elo: int = 1500, guest_elo: int = 1500):
    manager = PuzzleDuelManager()
    pool = puzzles if puzzles is not None else series_pool()
    room = manager.create(1, "Host", host_elo, fmt, pool)
    assert manager.claim(room, 2, "Guest", guest_elo)
    outcome = room.maybe_start(START)
    return manager, room, outcome


def solve_series(room, role: str, now: float):
    snapshot = room.public_for_role(role, now)
    puzzle_id = snapshot["puzzle"]["id"]
    first = room.apply_move(role, puzzle_id, "e2e4", now)
    assert first.error is None
    assert [event["type"] for event in first.events] == ["move_accepted"]
    second = room.apply_move(role, puzzle_id, "g1f3", now)
    assert second.error is None
    return second


def wrong_move(room, role: str, now: float):
    snapshot = room.public_for_role(role, now)
    outcome = room.apply_move(role, snapshot["puzzle"]["id"], "d2d4", now)
    assert outcome.error is None
    return outcome


def test_build_series_picks_ten_unique_sorted_valid_puzzles():
    puzzles = series_pool()
    puzzles.append({"id": "BAD", "rating": 1200, "fen": "not-a-fen", "moves": "e2e4"})
    puzzles.append({"id": "EMPTY", "rating": 1200, "fen": chess.STARTING_FEN, "moves": "  "})

    series = build_series(puzzles)

    assert len(series) == 10
    ids = [str(puzzle["id"]) for puzzle in series]
    assert len(set(ids)) == 10
    assert not {"BAD", "EMPTY", "BAD", "EMPTY"} & set(ids)
    ratings = [int(puzzle["rating"]) for puzzle in series]
    assert ratings == sorted(ratings)
    assert all(puzzle["moves"].strip() for puzzle in series)


def test_build_series_requires_ten_valid_puzzles():
    assert build_series(series_pool()[:9]) == []


def test_build_series_falls_back_to_closest_rating_when_window_is_empty():
    puzzles = [make_puzzle(f"Q{i:02d}", 2500) for i in range(10)]
    series = build_series(puzzles)
    assert len(series) == 10
    assert [puzzle["id"] for puzzle in series] == [f"Q{i:02d}" for i in range(10)]


def test_valid_puzzles_filters_invalid_entries():
    puzzles = [
        make_puzzle("OK"),
        {"id": "NO_MOVES", "rating": 1000, "fen": chess.STARTING_FEN, "moves": ""},
        {"rating": 1000, "fen": chess.STARTING_FEN, "moves": "e2e4"},
        {"id": "BROKEN", "rating": 1000, "fen": "bad", "moves": "e2e4"},
    ]
    assert [puzzle["id"] for puzzle in valid_puzzles(puzzles)] == ["OK"]


def test_penalty_base_clamps_and_rounds():
    assert penalty_base(1480, 1520) == 1500
    assert penalty_base(1250, None) == 1300
    assert penalty_base(None, None) == 1200
    assert penalty_base(400, 500) == 800
    assert penalty_base(2500, 2600) == 1700


def test_pick_penalty_puzzle_respects_target_and_used_ids():
    pool = [make_puzzle("A", 1000), make_puzzle("B", 1300), make_puzzle("C", 2000)]
    picked = pick_penalty_puzzle(pool, 1000, 1, set())
    assert picked["id"] == "A"
    # Окно ±150 от цели 1200 пусто -> расширение ±300 подхватывает B (1300).
    picked = pick_penalty_puzzle(pool, 1000, 2, {"A"})
    assert picked["id"] == "B"
    # Окно вокруг 1400 расширяется до ±300 и находит A, но A уже занят -> C.
    picked = pick_penalty_puzzle(pool, 1000, 3, {"A", "B"})
    assert picked["id"] == "C"
    assert pick_penalty_puzzle(pool, 1000, 4, {"A", "B", "C"}) is None


def test_series_room_waits_and_does_not_tick_before_second_player():
    manager = PuzzleDuelManager()
    room = manager.create(1, "Host", 1500, "series", series_pool())
    waiting = room.public_for_role("host", START)
    assert waiting["phase"] == "waiting"
    assert waiting["waiting_opponent"] is True
    assert waiting["open_seat"] == "guest"
    assert waiting["series"]["remaining"] == 600.0
    assert waiting["series"]["timer_running"] is False
    assert waiting["puzzle"] is None
    assert room.maybe_start(START).events == []

    assert manager.claim(room, 2, "Guest", 1400)
    assert [event["type"] for event in room.maybe_start(START).events] == ["match_started"]
    host_view = room.public_for_role("host", START)
    guest_view = room.public_for_role("guest", START)
    assert host_view["phase"] == "playing"
    assert host_view["series"]["timer_running"] is True
    assert host_view["series"]["remaining"] == 600.0
    assert host_view["puzzle"]["id"] == guest_view["puzzle"]["id"]
    assert host_view["puzzle"]["id"] == room.series_puzzles[0]["id"]
    assert "moves" not in host_view["puzzle"]


def test_series_moves_scoring_errors_and_stale_puzzle():
    _, room, _ = started_room()
    puzzle_id = room.series_puzzles[0]["id"]

    illegal = room.apply_move("host", puzzle_id, "e2e5", START)
    assert illegal.error == {"status": 422, "code": "illegal_move", "message": "Недопустимый ход"}
    assert illegal.attempts == []
    assert room.public_for_role("host", START)["series"]["puzzle_index"] == 0

    intermediate = room.apply_move("host", puzzle_id, "e2e4", START)
    assert intermediate.error is None
    assert [event["type"] for event in intermediate.events] == ["move_accepted"]
    assert intermediate.events[0]["to"] == ("host",)
    assert intermediate.events[0]["reply"] == "e7e5"
    assert intermediate.attempts == []
    moved_view = room.public_for_role("host", START)
    assert moved_view["puzzle"]["fen"] != chess.STARTING_FEN
    assert moved_view["series"]["puzzle_index"] == 0
    assert moved_view["players"]["host"]["score"] == 0

    solved = room.apply_move("host", puzzle_id, "g1f3", START)
    assert solved.error is None
    types = [event["type"] for event in solved.events]
    assert types == ["answer_result"]
    assert solved.events[0]["to"] == ("host", "guest")
    assert solved.events[0]["correct"] is True
    assert "puzzle_id" not in solved.events[0]
    assert [(item.user_id, item.puzzle_id, item.correct) for item in solved.attempts] == [(1, puzzle_id, True)]
    view = room.public_for_role("host", START)
    assert view["players"]["host"]["score"] == 1
    assert view["series"]["puzzle_index"] == 1
    assert view["players"]["host"]["results"][:2] == [True, None]
    assert view["puzzle"]["id"] == room.series_puzzles[1]["id"]

    stale = room.apply_move("host", puzzle_id, "d2d4", START)
    assert stale.error["status"] == 409
    assert stale.error["code"] == "stale_puzzle"

    wrong = wrong_move(room, "host", START)
    assert wrong.error is None
    assert wrong.events[0]["correct"] is False
    assert wrong.events[0]["reason"] == "wrong_move"
    assert "puzzle_id" not in wrong.events[0]
    assert [(item.puzzle_id, item.correct) for item in wrong.attempts] == [(room.series_puzzles[1]["id"], False)]
    after_wrong = room.public_for_role("host", START)
    assert after_wrong["players"]["host"]["score"] == 1
    assert after_wrong["series"]["puzzle_index"] == 2
    assert after_wrong["players"]["host"]["results"][1] is False


def test_series_both_players_finish_early_draw_and_win():
    _, room, _ = started_room()
    for _ in range(10):
        host_result = solve_series(room, "host", START)
        assert host_result.error is None
        assert room.phase == "playing"
        solve_series(room, "guest", START)
    assert room.phase == "over"
    result = room.result
    assert result["reason"] == "series_complete"
    assert result["winner_role"] is None
    assert result["score"] == {"host": 10, "guest": 10}
    assert room.public_for_role("host", START)["puzzle"] is None

    _, room2, _ = started_room()
    for _ in range(10):
        solve_series(room2, "host", START)
        wrong_move(room2, "guest", START)
    assert room2.phase == "over"
    assert room2.result["winner_role"] == "host"
    assert room2.result["winner_user_id"] == 1
    assert room2.result["score"] == {"host": 10, "guest": 0}


def test_series_one_finished_waits_then_deadline_ends_by_score():
    _, room, _ = started_room()
    for _ in range(10):
        solve_series(room, "host", START)
    assert room.phase == "playing"
    host_view = room.public_for_role("host", START)
    assert host_view["series"]["finished"] is True
    assert host_view["puzzle"] is None

    assert room.update_timers(START + 599).events == []
    deadline = START + 600
    outcome = room.update_timers(deadline)
    assert [event["type"] for event in outcome.events] == ["game_over"]
    assert outcome.attempts == []
    assert room.result["reason"] == "time"
    assert room.result["winner_role"] == "host"
    late = room.apply_move("guest", room.series_puzzles[0]["id"], "e2e4", deadline + 1)
    assert late.error["status"] == 409
    assert late.error["code"] == "match_over"


def test_series_resign_awards_opponent():
    _, room, _ = started_room()
    solve_series(room, "host", START)
    outcome = room.resign("host", START + 5)
    assert outcome.error is None
    assert outcome.events[-1]["type"] == "game_over"
    assert room.result["reason"] == "resignation"
    assert room.result["winner_role"] == "guest"
    assert room.result["winner_user_id"] == 2
    assert room.result["by_user_id"] == 1
    assert room.result["score"] == {"host": 1, "guest": 0}


def test_penalty_round_turns_and_hidden_puzzle():
    _, room, start = started_room("penalty")
    assert [event["type"] for event in start.events] == ["match_started"]
    host_view = room.public_for_role("host", START)
    guest_view = room.public_for_role("guest", START)
    assert host_view["round"]["number"] == 1
    assert host_view["round"]["first_mover"] == "host"
    assert host_view["round"]["active_role"] == "host"
    assert host_view["round"]["attempt_remaining"] == 60.0
    assert host_view["round"]["attempt_running"] is True
    assert host_view["puzzle"] is not None and "moves" not in host_view["puzzle"]
    assert guest_view["puzzle"] is None
    assert host_view["series"] is None
    assert guest_view["round"]["active_role"] == "host"
    puzzle_id = host_view["puzzle"]["id"]

    early = room.apply_move("guest", puzzle_id, "e2e4", START)
    assert early.error["status"] == 409
    assert early.error["code"] == "not_your_turn"

    move = room.apply_move("host", puzzle_id, "e2e4", START)
    assert move.error is None
    assert move.events[0]["type"] == "move_accepted"
    assert move.events[0]["to"] == ("host",)
    assert room.public_for_role("guest", START)["puzzle"] is None
    assert room.public_for_role("host", START)["puzzle"]["fen"] != chess.STARTING_FEN

    illegal = room.apply_move("host", puzzle_id, "e2e5", START)
    assert illegal.error["code"] == "illegal_move"
    wrong = room.apply_move("host", puzzle_id, "g1e2", START)
    assert wrong.error is None
    event_types = [event["type"] for event in wrong.events]
    assert event_types == ["answer_result", "turn_started"]
    assert wrong.events[0]["correct"] is False
    assert wrong.events[0]["reason"] == "wrong_move"
    assert "puzzle_id" not in wrong.events[0]
    assert [(item.user_id, item.correct) for item in wrong.attempts] == [(1, False)]
    after = room.public_for_role("guest", START)
    assert after["round"]["active_role"] == "guest"
    assert after["round"]["outcomes"] == {"host": False, "guest": None}
    assert after["puzzle"] is not None
    assert room.public_for_role("host", START)["puzzle"] is None
    assert room.scores == {"host": 0, "guest": 0}

    stale = room.apply_move("guest", "OTHER", "e2e4", START)
    assert stale.error["code"] == "stale_puzzle"


def test_penalty_solved_round_and_timeout_records():
    _, room, _ = started_room("penalty")
    host_puzzle = room.public_for_role("host", START)["puzzle"]["id"]
    wrong_move(room, "host", START)
    guest_puzzle = room.public_for_role("guest", START)["puzzle"]["id"]
    assert guest_puzzle == host_puzzle
    first = room.apply_move("guest", guest_puzzle, "e2e4", START + 5)
    assert first.events[0]["type"] == "move_accepted"
    solved = room.apply_move("guest", guest_puzzle, "g1f3", START + 6)
    assert solved.error is None
    types = [event["type"] for event in solved.events]
    assert types == ["answer_result", "round_finished", "round_started"]
    assert solved.events[0]["correct"] is True
    assert solved.events[0]["reason"] == "solved"
    assert "puzzle_id" not in solved.events[0]
    assert solved.events[1]["outcomes"] == {"host": False, "guest": True}
    assert solved.events[2]["round"] == 2
    assert solved.events[2]["first_mover"] == "guest"
    assert room.scores == {"host": 0, "guest": 1}
    assert room.round_history == [{"round": 1, "sudden_death": False, "host": False, "guest": True}]
    round2 = room.public_for_role("guest", START + 6)
    assert round2["round"]["number"] == 2
    assert round2["round"]["active_role"] == "guest"
    assert round2["puzzle"] is not None
    assert round2["puzzle"]["id"] not in {host_puzzle}

    # Таймаут активной попытки: промах, запись попытки, ход переходит сопернику.
    room.attempt.deadline = START + 70
    timeout = room.update_timers(START + 71)
    assert [event["type"] for event in timeout.events] == ["answer_result", "turn_started"]
    assert timeout.events[0]["reason"] == "timeout"
    assert timeout.events[0]["correct"] is False
    assert [(item.user_id, item.correct) for item in timeout.attempts] == [(2, False)]
    assert timeout.events[1]["user_id"] == 1
    assert room.public_for_role("host", START + 71)["puzzle"] is not None
    assert room.public_for_role("guest", START + 71)["puzzle"] is None


def test_penalty_rounds_finish_and_sudden_death():
    puzzles = [make_puzzle(f"S{i:02d}", 1500, moves="e2e4") for i in range(20)]
    _, room, _ = started_room("penalty", puzzles)
    now = START
    for _ in range(5):
        # Оба промахиваются в каждом из пяти раундов -> счёт 0:0 -> sudden death.
        wrong_move(room, room.round_active_role, now)
        wrong_move(room, room.round_active_role, now)
        now += 1
    assert room.round_number == 6
    assert room.round_sudden_death is True
    assert len(room.round_history) == 5
    assert room.public_for_role("host", now)["round"]["sudden_death"] is True
    assert room.round_first_mover == "guest"  # раунд 6 чётный -> первым ходит гость

    guest = room.round_active_role
    host = room.other_role(guest)
    room.apply_move(guest, room.round_puzzle["id"], "e2e4", now)
    wrong_move(room, host, now)
    assert room.phase == "over"
    assert room.result["reason"] == "sudden_death"
    assert room.result["winner_role"] == guest
    assert room.result["score"] == {"host": 0, "guest": 1}


def test_penalty_sudden_death_repeats_when_outcomes_are_equal():
    puzzles = [make_puzzle(f"T{i:02d}", 1500, moves="e2e4") for i in range(20)]
    _, room, _ = started_room("penalty", puzzles)
    now = START
    for _ in range(5):
        wrong_move(room, room.round_active_role, now)
        wrong_move(room, room.round_active_role, now)
        now += 1
    assert room.round_number == 6 and room.round_sudden_death
    for _ in range(2):
        room.apply_move(room.round_active_role, room.round_puzzle["id"], "e2e4", now)
        now += 1
    assert room.phase == "playing"
    # Оба решили раунд 6 -> счёт равный, новый раунд 7.
    assert room.scores == {"host": 1, "guest": 1}
    assert room.round_number == 7
    assert room.round_sudden_death is True
    assert room.round_history[-1] == {"round": 6, "sudden_death": True, "host": True, "guest": True}


def test_penalty_puzzles_exhausted_is_a_draw():
    _, room, _ = started_room("penalty", [make_puzzle("ONLY", 1500, moves="e2e4")])
    now = START
    wrong_move(room, room.round_active_role, now)
    finish = wrong_move(room, room.round_active_role, now)
    assert [event["type"] for event in finish.events] == ["answer_result", "round_finished", "game_over"]
    assert room.phase == "over"
    assert room.result["winner_role"] is None
    assert room.result["reason"] == "puzzles_exhausted"
    assert room.result["score"] == {"host": 0, "guest": 0}


def test_penalty_resign_any_time_and_waiting_errors():
    manager = PuzzleDuelManager()
    room = manager.create(1, "Host", 1500, "penalty", [make_puzzle("X", 1500)])
    waiting_move = room.apply_move("host", "X", "e2e4", START)
    assert waiting_move.error["code"] == "waiting_opponent"
    assert room.public_for_role("host", START)["round"] is None

    manager.claim(room, 2, "Guest", 1500)
    room.maybe_start(START)
    assert room.round_active_role == "host"
    outcome = room.resign("guest", START + 1)
    assert outcome.error is None
    assert room.result["reason"] == "resignation"
    assert room.result["winner_role"] == "host"
    assert room.result["by_user_id"] == 2
    assert room.public_for_role("host", START + 1)["puzzle"] is None


def test_manager_lobby_quick_filtering_and_cleanup(monkeypatch):
    manager = PuzzleDuelManager()
    pool = [make_puzzle(f"P{i:02d}", 1500) for i in range(12)]
    manual = manager.create(1, "Manual", 1500, "series", pool)
    quick_series = manager.create(2, "Quick", 1500, "series", pool, matchmaking=True)
    quick_penalty = manager.create(3, "QuickP", 1500, "penalty", pool, matchmaking=True)

    assert [item["game_id"] for item in manager.list_open("series")] == [quick_series.game_id]
    assert [item["game_id"] for item in manager.list_open("penalty")] == [quick_penalty.game_id]
    assert manual.game_id not in {item["game_id"] for item in manager.list_open("series")}

    # Разные форматы не сводятся друг с другом: подбор series не трогает penalty-комнату.
    assert manager.list_open("series") == [{
        "game_id": quick_series.game_id,
        "format": "series",
        "host_name": "Quick",
        "host_elo": 1500,
        "waiting_seconds": manager.list_open("series")[0]["waiting_seconds"],
    }]
    joined = manager.join_open(4, "P4", 1500, "series")
    assert joined is quick_series
    assert joined.guest.user_id == 4
    assert manager.join_open(5, "P5", 1500, "series") is None
    assert manager.join_open(2, "Host", 1500, "series") is None

    quick_penalty.created_at = time.monotonic() - 1900
    assert manager.list_open("penalty") == []

    over = manager.create(6, "Over", 1500, "series", pool)
    over.phase = "over"
    over.last_activity_at = time.monotonic() - 901
    active = manager.create(7, "Active", 1500, "series", pool)
    active.last_activity_at = time.monotonic() - 901
    connected = manager.create(8, "Connected", 1500, "series", pool)
    connected.last_activity_at = time.monotonic() - 5000
    connected.host.websocket = object()
    manager.cleanup()
    assert over.game_id not in manager.rooms
    assert active.game_id in manager.rooms
    assert connected.game_id in manager.rooms

    monkeypatch.setattr(duel, "MAX_ROOMS", 0)
    with pytest.raises(DuelError) as error:
        manager.create(9, "Limit", 1500, "series", pool)
    assert error.value.status == 503


def test_manager_create_rejects_bad_format_and_small_pool():
    manager = PuzzleDuelManager()
    with pytest.raises(DuelError) as error:
        manager.create(1, "Host", 1500, "blitz", series_pool())
    assert error.value.status == 422
    with pytest.raises(DuelError) as error:
        manager.create(1, "Host", 1500, "series", series_pool()[:9])
    assert error.value.status == 503
    with pytest.raises(DuelError) as error:
        manager.create(1, "Host", 1500, "penalty", [])
    assert error.value.status == 503


def test_rematch_offer_cancel_decline_and_accept_creates_swapped_room():
    manager, room, _ = started_room()
    play_only = manager.rematch_action(room, 1, "rematch", START, series_pool())
    assert play_only.error["code"] == "invalid_action"

    room.resign("host", START + 1)
    offered = manager.rematch_action(room, 1, "rematch", START + 2, series_pool())
    assert offered.error is None
    assert [event["type"] for event in offered.events] == ["rematch_offered"]
    assert room.rematch_offered_by == 1
    assert manager.rematch_action(room, 1, "rematch", START + 3, series_pool()).error["code"] == "invalid_action"
    cancelled = manager.rematch_action(room, 1, "rematch_cancel", START + 4, series_pool())
    assert [event["type"] for event in cancelled.events] == ["rematch_cancelled"]
    assert room.rematch_offered_by is None

    manager.rematch_action(room, 2, "rematch", START + 5, series_pool())
    declined = manager.rematch_action(room, 1, "rematch_decline", START + 6, series_pool())
    assert [event["type"] for event in declined.events] == ["rematch_declined"]
    assert room.rematch_offered_by is None

    manager.rematch_action(room, 1, "rematch", START + 7, series_pool())
    accepted = manager.rematch_action(room, 2, "rematch", START + 8, series_pool())
    assert accepted.error is None
    assert [event["type"] for event in accepted.events] == ["rematch"]
    new_code = accepted.events[0]["game_id"]
    assert room.rematch_id == new_code
    new_room = manager.rooms[new_code]
    assert new_room.host.user_id == 2 and new_room.guest.user_id == 1
    assert new_room.requires_acceptance is True
    assert new_room.phase == "waiting"
    assert len(new_room.series_puzzles) == 10
    assert new_room.game_id != room.game_id
    assert new_room.maybe_start(START + 9).events == []
    new_room.accepted.update({1, 2})
    assert [event["type"] for event in new_room.maybe_start(START + 10).events] == ["match_started"]
