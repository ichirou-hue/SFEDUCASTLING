"""Проверяем объяснения на известных позициях, без реального движка и LLM."""

import chess
import pytest

from backend.services.game_mistake_explanations import explain_recommended_move


def test_pawn_center_move_uses_real_controlled_squares():
    info = explain_recommended_move(chess.STARTING_FEN, "d2d4", attempted_uci="g2g3")
    rendered = " ".join([info["summary"], *info["facts"]])
    assert "d4" in rendered
    assert "c5" in rendered and "e5" in rendered
    assert "центр" in rendered.lower() or "центральн" in rendered.lower()
    assert "g3" in info["comparison"]
    assert "мат" not in info["summary"]


def test_capture_describes_the_captured_piece():
    fen = "4k3/8/8/8/8/8/3p4/3RK3 w - - 0 1"
    info = explain_recommended_move(fen, "d1d2")
    assert "пешку" in info["summary"]
    assert "d2" in info["summary"]


def test_immediate_checkmate_is_not_called_merely_check():
    game = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        game.push_uci(uci)
    info = explain_recommended_move(game.fen(), "d8h4")
    assert "мат" in info["summary"]
    assert "нет ни одного" in info["summary"]


def test_original_error_is_explained_when_attempt_was_best():
    info = explain_recommended_move(
        chess.STARTING_FEN, "d2d4", original_uci="g2g3", attempted_uci="d2d4"
    )
    assert "g3" in info["comparison"]


def test_invalid_recommendation_is_rejected():
    with pytest.raises(ValueError):
        explain_recommended_move(chess.STARTING_FEN, "e2e5")
