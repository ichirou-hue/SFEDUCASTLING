"""Tests for lichess_import service and router."""

import hashlib
from typing import Any

import chess

from backend.services import lichess_import as lichess_import


def _fake_finish_ref(user_id: int, moves: list[str]) -> str:
    """Helper to generate finish_ref like record_game does."""
    raw = "|".join([str(user_id), ",".join(m.lower() for m in moves)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:64]


def _fake_parsed_game(
    white: str,
    black: str,
    result: str,
    moves_uci: list[str],
    start_fen: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    return {
        "white": white,
        "black": black,
        "result": result,
        "moves_uci": moves_uci,
        "start_fen": start_fen,
        "created_at": created_at,
    }


def test_parse_pgns_parses_valid_game():
    """Parse valid PGN - should return game dict."""
    pgn_text = """
[Event "Test Game"]
[Site "https://lichess.org"]
[Date "2024.01.01"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0
"""
    from io import StringIO
    game = chess.pgn.read_game(StringIO(pgn_text))
    assert game is not None
    moves = [m.uci() for m in game.mainline_moves()]
    parsed = lichess_import.parse_pgns([pgn_text])
    assert len(parsed) == 1
    assert parsed[0]["white"] == "Alice"
    assert parsed[0]["black"] == "Bob"
    assert parsed[0]["result"] == "1-0"
    assert parsed[0]["moves_uci"] == moves
    assert parsed[0]["start_fen"] is None
    assert parsed[0]["created_at"] is None


def test_parse_pgns_skips_invalid_game():
    """Parse invalid PGN - should return empty list."""
    pgn_text = "invalid pgn content"
    parsed = lichess_import.parse_pgns([pgn_text])
    assert parsed == []


def test_parse_pgns_skips_game_with_no_moves():
    """Parse PGN with no moves - should skip game."""
    pgn_text_no_moves = """
[Event "Test"]
[Site "lichess"]
[White "A"]
[Black "B"]
[Result "1-0"]
"""
    from io import StringIO
    game = chess.pgn.read_game(StringIO(pgn_text_no_moves))
    assert game is not None
    parsed = lichess_import.parse_pgns([pgn_text_no_moves])
    assert parsed == []


def test_summarize_import_counts():
    """Summarize import counts games, sides, wins/losses/draws."""
    games = [
        _fake_parsed_game("Alice", "Bob", "1-0", ["e4", "e5"], None, "2024.01.01"),
        _fake_parsed_game("Alice", "Bob", "0-1", ["e4", "e5"], None, "2024.01.02"),
        _fake_parsed_game("Alice", "Bob", "1/2-1/2", ["e4", "e5"], None, "2024.01.03"),
    ]
    summary = lichess_import.summarize_import(games, "Alice")
    assert summary["games"] == 3
    assert summary["as_white"] == 3
    assert summary["as_black"] == 0
    assert summary["wins"] == 1  # First game: Alice won as White
    assert summary["losses"] == 1  # Second game: Alice lost as White
    assert summary["draws"] == 1  # Third game: draw
    assert summary["first_date"] == "2024.01.01"
    assert summary["last_date"] == "2024.01.03"


def test_summarize_import_empty():
    """Summarize empty list."""
    summary = lichess_import.summarize_import([], "Alice")
    assert summary["games"] == 0
    assert summary["as_white"] == 0
    assert summary["as_black"] == 0
    assert summary["wins"] == 0
    assert summary["losses"] == 0
    assert summary["draws"] == 0
    assert summary["first_date"] is None
    assert summary["last_date"] is None


def test_summarize_import_user_color():
    """User appears on either side."""
    games = [
        _fake_parsed_game("Alice", "Bob", "1-0", ["e4", "e5"], None, "2024.01.01"),
        _fake_parsed_game("Bob", "Alice", "0-1", ["e4", "e5"], None, "2024.01.02"),
        _fake_parsed_game("Charlie", "Alice", "1-0", ["e4", "e5"], None, "2024.01.03"),
    ]
    summary = lichess_import.summarize_import(games, "Alice")
    assert summary["games"] == 3
    # Белыми Alice только в первой партии: во второй и третьей она за
    # чёрных, поэтому счётчики сторон именно такие.
    assert summary["as_white"] == 1
    assert summary["as_black"] == 2
    assert summary["wins"] == 2  # 1-0 белыми и 0-1 чёрными
    assert summary["losses"] == 1  # 1-0 в пользу соперника, Alice за чёрных
    assert summary["draws"] == 0


def test_summarize_import_case_insensitive():
    """Username comparison is case-insensitive."""
    games = [
        _fake_parsed_game("alice", "Bob", "1-0", ["e4", "e5"], None, "2024.01.01"),
    ]
    summary = lichess_import.summarize_import(games, "ALICE")
    assert summary["games"] == 1
    assert summary["as_white"] == 1
    assert summary["as_black"] == 0


def test_finish_ref_generation():
    """finish_ref should be deterministic for same user+moves."""
    user_id = 100
    moves = ["e4", "e5"]
    ref1 = _fake_finish_ref(user_id, moves)
    ref2 = _fake_finish_ref(user_id, moves)
    assert ref1 == ref2

    # Different moves => different ref
    ref3 = _fake_finish_ref(user_id, ["e4", "d5"])
    assert ref1 != ref3

    # Different user => different ref
    ref4 = _fake_finish_ref(200, moves)
    assert ref1 != ref4
