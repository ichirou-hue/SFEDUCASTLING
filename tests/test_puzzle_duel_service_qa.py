"""QA edge-case tests for the in-memory puzzle duel engine."""

from __future__ import annotations

import json
from pathlib import Path

import chess

from backend.services.puzzle_duel import (
    PuzzleDuelManager,
    _step_move,
    build_series,
    valid_puzzles,
)

START = 1000.0
START_FEN = chess.STARTING_FEN


def make_puzzle(pid: str, rating: int = 1500, moves: str = "e2e4", fen: str = START_FEN) -> dict:
    return {"id": pid, "rating": rating, "fen": fen, "moves": moves, "themes": ["tactics"]}


def started_room(fmt: str, puzzles: list[dict], host_elo: int = 1500, guest_elo: int = 1500):
    manager = PuzzleDuelManager()
    room = manager.create(1, "Host", host_elo, fmt, puzzles)
    assert manager.claim(room, 2, "Guest", guest_elo)
    outcome = room.maybe_start(START)
    return manager, room, outcome


def test_real_catalog_series_is_valid_sorted_and_unique():
    catalog = json.loads((Path(__file__).resolve().parents[1] / "backend/knowledge/puzzles.json").read_text("utf-8"))
    puzzles = catalog["puzzles"]
    assert len(valid_puzzles(puzzles)) > 1000
    series = build_series(puzzles)
    assert len(series) == 10
    ids = [str(puzzle["id"]) for puzzle in series]
    assert len(set(ids)) == 10
    ratings = [int(puzzle["rating"]) for puzzle in series]
    assert ratings == sorted(ratings)
    assert all(str(puzzle.get("moves", "")).strip() for puzzle in series)


def test_real_catalog_long_promotion_and_multi_move_lines_are_walked_correctly():
    catalog = json.loads((Path(__file__).resolve().parents[1] / "backend/knowledge/puzzles.json").read_text("utf-8"))
    by_id = {str(puzzle["id"]): puzzle for puzzle in catalog["puzzles"]}

    promotion = by_id["04c4b"]
    line = promotion["moves"].split()
    assert len(line) == 7 and line[-1] == "c7c8q"
    board = chess.Board(promotion["fen"])
    plies = 0
    replies = []
    while True:
        step = _step_move(promotion, board, plies, line[2 * plies])
        assert step is not None
        if step.kind == "continue":
            replies.append(step.reply)
            board = step.board
            plies += 1
            continue
        assert step.kind == "solved"
        break
    assert plies == 3
    assert replies == ["g4h4", "g5g4", "g4g3"]

    multi = by_id["1mtZh"]
    board = chess.Board(multi["fen"])
    first = _step_move(multi, board, 0, "f6e6")
    assert first.kind == "continue" and first.reply == "e2e6"
    second = _step_move(multi, first.board, 1, "f5e6")
    assert second.kind == "solved"


def test_off_line_checkmate_counts_as_solved_like_arena():
    # White rook a1 -> a8 is a back-rank mate although the stored line differs.
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    mate = make_puzzle("MATE", 800, moves="a1a2", fen=fen)
    assert valid_puzzles([mate]) == [mate]
    # build_series requires 10 unique valid puzzles; fill the rest.
    pool = [make_puzzle(f"S{i:02d}", 800 + i * 100, "e2e4") for i in range(9)] + [mate]
    _, room, outcome = started_room("series", pool)
    assert outcome.error is None
    index = next(i for i, p in enumerate(room.series_puzzles) if str(p["id"]) == "MATE")
    # Solve every puzzle before MATE so the mate puzzle becomes current.
    for i in range(index):
        pid = room.series_puzzles[i]["id"]
        room.apply_move("host", pid, "e2e4", START)
    pid = room.series_puzzles[index]["id"]
    solved = room.apply_move("host", pid, "a1a8", START)
    assert solved.error is None
    assert solved.events[-1]["type"] == "answer_result"
    assert solved.events[-1]["correct"] is True
    assert room.scores["host"] == index + 1


def test_penalty_sudden_death_exhausts_pool_and_finishes_draw():
    puzzles = [make_puzzle(f"P{i:02d}", 1500, "e2e4") for i in range(5)]
    _, room, start = started_room("penalty", puzzles)
    assert [event["type"] for event in start.events] == ["match_started"]
    used_ids = []
    now = START
    for _ in range(5):
        current_id = room.round_puzzle["id"]
        used_ids.append(current_id)
        first = room.round_active_role
        assert room.apply_move(first, current_id, "d2d4", now).error is None
        second = room.round_active_role
        assert room.other_role(first) == second
        outcome = room.apply_move(second, current_id, "d2d4", now)
        assert outcome.error is None
        now += 1
        assert [event["type"] for event in outcome.events][:2] == ["answer_result", "round_finished"]
    # Round 5 finished with a tie; the next round cannot be started.
    assert room.phase == "over"
    assert room.result["reason"] == "puzzles_exhausted"
    assert room.result["winner_role"] is None
    assert room.result["score"] == {"host": 0, "guest": 0}
    assert len(room.round_history) == 5
    assert len(set(used_ids)) == 5  # no puzzle repeated across the regular rounds
    snapshot = room.public_for_role("host", now)
    assert snapshot["phase"] == "over" and snapshot["puzzle"] is None
    assert snapshot["round"]["history"][-1]["round"] == 5


def test_uppercase_moves_line_is_matched_case_insensitively():
    # valid_puzzles() currently rejects uppercase UCI, but the move matcher
    # itself normalizes the stored line defensively.
    puzzle = make_puzzle("U", 1500, "E2E4 E7E5 G1F3")
    board = chess.Board(START_FEN)
    first = _step_move(puzzle, board, 0, "e2e4")
    assert first.kind == "continue" and first.reply == "e7e5"
    second = _step_move(puzzle, first.board, 1, "g1f3")
    assert second.kind == "solved"


def test_penalty_intermediate_then_wrong_move_is_miss_and_resets_for_opponent():
    puzzles = [make_puzzle(f"P{i:02d}", 1500, "e2e4 e7e5 g1f3") for i in range(12)]
    _, room, _ = started_room("penalty", puzzles)
    puzzle_id = room.round_puzzle["id"]
    accepted = room.apply_move("host", puzzle_id, "e2e4", START)
    assert accepted.error is None
    assert [event["type"] for event in accepted.events] == ["move_accepted"]
    assert accepted.attempts == []
    host_view = room.public_for_role("host", START)
    assert host_view["puzzle"]["fen"] != START_FEN

    wrong = room.apply_move("host", puzzle_id, "d2d4", START)
    assert wrong.error is None
    assert [event["type"] for event in wrong.events] == ["answer_result", "turn_started"]
    assert wrong.events[0]["correct"] is False and wrong.events[0]["reason"] == "wrong_move"
    assert [(item.user_id, item.correct) for item in wrong.attempts] == [(1, False)]
    guest_view = room.public_for_role("guest", START)
    # Opponent starts a fresh attempt from the initial fen and does not see host moves.
    assert guest_view["puzzle"]["id"] == puzzle_id
    assert guest_view["puzzle"]["fen"] == START_FEN
    assert room.public_for_role("host", START)["puzzle"] is None


def test_rematch_error_paths_preserve_room_state():
    manager, room, _ = started_room("series", [make_puzzle(f"S{i:02d}", 800 + i * 100, "e2e4") for i in range(10)])
    # Not over yet.
    assert manager.rematch_action(room, 1, "rematch", START, []).error["code"] == "invalid_action"
    room.resign("host", START + 1)
    # Nothing offered yet.
    assert manager.rematch_action(room, 2, "rematch_decline", START + 2, []).error["code"] == "invalid_action"
    assert manager.rematch_action(room, 2, "rematch_cancel", START + 3, []).error["code"] == "invalid_action"
    # Offer/accept twice.
    assert manager.rematch_action(room, 1, "rematch", START + 4, []).error is None
    assert manager.rematch_action(room, 1, "rematch", START + 5, []).error["code"] == "invalid_action"
    assert manager.rematch_action(room, 1, "rematch_cancel", START + 6, []).error is None
    assert manager.rematch_action(room, 1, "rematch", START + 7, []).error is None
    assert manager.rematch_action(room, 2, "rematch", START + 8, []).error["code"] == "rematch_unavailable"
    assert room.rematch_id is None and room.rematch_offered_by == 1
    # Missing opponent.
    manager.rematch_action(room, 2, "rematch_decline", START + 9, [])
    room.guest.user_id = None
    assert manager.rematch_action(room, 1, "rematch", START + 10, []).error["code"] == "invalid_action"
    assert manager.rematch_action(room, 1, "rematch_cancel", START + 11, []).error["code"] == "invalid_action"
