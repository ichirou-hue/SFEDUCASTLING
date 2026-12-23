"""Проверки валидатора контента и инвариантов курса и базы пазлов."""

import json
from pathlib import Path

import chess

from backend.services.course_topics import (
    COURSE_TOPIC_META,
    _theme_piece_ok,
    puzzle_matches_course_topic,
)
from backend.services.puzzle_validation import (
    PIECE_THEMES,
    pieces_used_in_solution,
    puzzle_themes_piece_ok,
    validate_puzzle,
    validate_training_task,
)
from backend.services.training_course_data import LESSONS_BY_MODULE

PUZZLES_PATH = Path(__file__).resolve().parents[2] / "backend" / "knowledge" / "puzzles.json"


def _all_puzzles():
    with open(PUZZLES_PATH, encoding="utf-8") as fh:
        return json.load(fh)["puzzles"]


def test_pieces_used_in_solution_handles_promotion():
    used = pieces_used_in_solution(
        "8/P7/8/8/8/8/7k/7K w - - 0 1", "a7a8q"
    )
    assert used == {chess.PAWN}


def test_piece_theme_mismatch_is_detected():
    rook_theme_king_moves = {
        "id": "mismatch",
        "themes": ["rookEndgame", "endgame"],
        "fen": "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
        "moves": "e1e2",
    }
    assert not puzzle_themes_piece_ok(rook_theme_king_moves)
    assert validate_puzzle(rook_theme_king_moves, check_piece=True)
    assert validate_puzzle(rook_theme_king_moves, check_piece=False) == []


def test_piece_theme_match_is_accepted():
    rook_moves = {
        "themes": ["rookEndgame", "endgame"],
        "fen": "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
        "moves": "a1a2",
    }
    assert puzzle_themes_piece_ok(rook_moves)


def test_non_piece_themes_are_not_restricted():
    assert puzzle_themes_piece_ok(
        {"themes": ["fork"], "fen": "4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "moves": "a1a2"}
    )


def test_validate_puzzle_rejects_illegal_sequence():
    bad = {
        "id": "x",
        "fen": "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
        "moves": "a1a7 e8e7",  # второй ход нелегален
        "themes": [],
    }
    assert validate_puzzle(bad, check_piece=False)


def test_validate_puzzle_accepts_mate_in_one():
    good = {
        "id": "m1",
        "fen": "6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1",
        "moves": "e1e8",
        "themes": ["mateIn1"],
    }
    assert validate_puzzle(good) == []


def test_validate_training_task_rejects_wrong_target_piece():
    task = {
        "task_type": "make_move",
        "fen": "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "source_square": "e1",
        "payload": {"piece": "N", "mode": "all_legal_moves"},
    }
    assert validate_training_task(task)


def test_validate_training_task_accepts_collect_stars():
    task = {
        "task_type": "collect_stars",
        "fen": "7k/8/8/8/8/2N5/8/K7 w - - 0 1",
        "source_square": None,
        "payload": {"apples": ["e4", "d6"], "nb_moves": 2, "piece": "N"},
    }
    assert validate_training_task(task) == []


def test_validate_training_task_rejects_broken_collect_stars():
    broken = {
        "task_type": "collect_stars",
        "fen": "7k/8/8/8/8/2N5/8/K7 w - - 0 1",
        "source_square": "c3",
        "payload": {"apples": ["c3", "zz"], "nb_moves": 0, "piece": "N"},
    }
    errors = validate_training_task(broken)
    assert any("source_square" in error for error in errors)
    assert any("занятой" in error for error in errors)
    assert any("некорректная клетка" in error for error in errors)
    assert any("nb_moves" in error for error in errors)


def test_validate_training_task_rejects_star_on_edge_rank():
    bad = {
        "task_type": "collect_stars",
        "fen": "7k/8/8/8/8/2N5/8/K7 w - - 0 1",
        "source_square": None,
        "payload": {"apples": ["a8"], "nb_moves": 1, "piece": "N"},
    }
    errors = validate_training_task(bad)
    assert any("крайней горизонтали" in error for error in errors), errors


def test_validate_training_task_rejects_nb_moves_less_than_apples():
    bad = {
        "task_type": "collect_stars",
        "fen": "7k/8/8/8/8/2N5/8/K7 w - - 0 1",
        "source_square": None,
        "payload": {"apples": ["f6", "g4", "h2"], "nb_moves": 2, "piece": "N"},
    }
    errors = validate_training_task(bad)
    assert any("nb_moves" in error for error in errors), errors


def test_all_course_tasks_are_chess_correct():
    for module_slug, lessons in LESSONS_BY_MODULE.items():
        for lesson in lessons:
            for task in lesson["tasks"]:
                errors = validate_training_task(task)
                assert not errors, (
                    f"{module_slug}/{lesson['slug']}/{task['title']}: {errors}"
                )


def test_course_move_tasks_declare_target_piece_on_source():
    for lessons in LESSONS_BY_MODULE.values():
        for lesson in lessons:
            for task in lesson["tasks"]:
                if task["task_type"] not in {"select_squares", "make_move"}:
                    continue
                board = chess.Board(task["fen"])
                source = chess.parse_square(task["source_square"])
                piece = board.piece_at(source)
                assert piece is not None
                expected = task["payload"].get("piece")
                if expected:
                    assert piece.symbol().upper() == expected, task["title"]


def test_all_puzzles_are_legal():
    for puzzle in _all_puzzles():
        errors = validate_puzzle(puzzle, check_piece=False)
        assert not errors, f"{puzzle.get('id')}: {errors}"


def test_served_puzzles_respect_target_piece():
    for puzzle in _all_puzzles():
        for topic, meta in COURSE_TOPIC_META.items():
            if not puzzle_matches_course_topic(puzzle, topic):
                continue
            matched = set(puzzle.get("themes") or []) & set(meta["themes"])
            piece_themes = {theme for theme in matched if theme in PIECE_THEMES}
            if not piece_themes:
                continue
            assert _theme_piece_ok(puzzle, piece_themes), (
                f"{puzzle['id']} подаётся в {topic}, но фигура темы не ходит"
            )


def test_no_puzzle_keeps_a_piece_theme_whose_piece_does_not_move():
    for puzzle in _all_puzzles():
        assert puzzle_themes_piece_ok(puzzle), (
            f"{puzzle['id']}: тема называет фигуру, которая не ходит в решении"
        )
