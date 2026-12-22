import os

import chess
import pytest

from backend.services.band_tournament import (
    CUPS, MAX_BAND, BotUnavailable, InvalidMove, advance, band_index, play_turn, pvp_rating,
)


def test_first_cup():
    assert CUPS[0] == (500, 700, 900, 1000)
    band, stage = 0, 0
    for i, levels in enumerate(CUPS):
        for j, _ in enumerate(levels):
            assert (band, stage) == (i, j)
            band, stage = advance(band, stage, "win")
        assert (band, stage) == (i + 1, 0)
    with pytest.raises(ValueError):
        advance(MAX_BAND, 0, "win")


@pytest.mark.parametrize("outcome", ["loss", "draw", "resigned"])
def test_retry_keeps_progress(outcome):
    assert advance(0, 3, outcome) == (0, 3)


def test_win_by_checkmate_without_extra_ai_move():
    moves = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"]
    turn = play_turn(moves, "h5f7", 1000, lambda *_: pytest.fail("unexpected bot reply"))
    assert turn.result == "win"
    assert turn.moves == moves + ["h5f7"]


def test_bot_win_and_level():
    def reply(board, level):
        assert level == 700 and board.turn == chess.BLACK
        assert len(board.move_stack) == 3
        return chess.Move.from_uci("d8h4")
    assert play_turn(["f2f3", "e7e5"], "g2g4", 700, reply).result == "loss"


def test_repetition_is_draw():
    moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"]
    result = play_turn(moves, "f3g1", 500, lambda *_: chess.Move.from_uci("f6g8"))
    assert result.result == "draw"


@pytest.mark.parametrize("uci", ["e2e5", "e7e5", "0000", "bogus"])
def test_illegal_move(uci):
    with pytest.raises(InvalidMove):
        play_turn([], uci, 500, lambda *_: pytest.fail("illegal move reached engine"))


def test_unavailable_bot_leaves_board_alone():
    moves = ["e2e4", "e7e5"]
    with pytest.raises(BotUnavailable):
        play_turn(moves, "g1f3", 500, lambda *_: None)
    assert moves == ["e2e4", "e7e5"]


@pytest.mark.parametrize("old, proposed, expected", [
    (500, 300, 500), (780, 840, 840), (999, 1120, 999), (1000, 945, 1000),
    (1499, 1700, 1499), (1500, 1400, 1500), (1800, 1910, 1899),
    (1900, 1899, 1900), (2050, 2143, 2143), (420, 425, 425),
])
def test_pvp_stays_in_unlocked_band(old, proposed, expected):
    assert pvp_rating(old, proposed) == expected
    assert band_index(expected) == band_index(old)


def test_tournaments_align_with_bands():
    assert band_index(None) == 0
    for i, levels in enumerate(CUPS):
        assert band_index(levels[0]) == i
        assert band_index(levels[-1] - 1) == i
        assert band_index(levels[-1]) == i + 1


@pytest.mark.skipif(
    os.getenv("TEST_TOURNAMENT_MAIA3") != "1",
    reason="Для проверки локальных весов Maia3 задайте TEST_TOURNAMENT_MAIA3=1",
)
def test_real_tournament_engine():
    """Проверка установленного UCI на всех уровнях. Не измеряет игровую силу."""
    from backend.api_gateway.state import get_maia3, shutdown_maia3
    from backend.services.band_tournament import choose_reply

    try:
        engine = get_maia3()
        assert engine is not None, "Не удалось запустить Maia3"
        board = chess.Board()
        board.push_uci("e2e4")
        for level in sorted({elo for cup in CUPS for elo in cup}):
            move = choose_reply(board.copy(), level)
            assert move in board.legal_moves
            print(f"Maia3 · {level} · 1. e4 {board.san(move)}")
    finally:
        shutdown_maia3()
