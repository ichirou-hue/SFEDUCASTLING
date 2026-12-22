"""Deterministic tests of game mistake topic, replay scoring and bounded aggregates."""

from types import SimpleNamespace
from unittest.mock import patch
from threading import RLock

import chess
import pytest

from backend.services.game_mistakes import (
    MistakeEngineUnavailable,
    classify_game_mistake_topic,
    evaluate_replay,
    topic_game_totals,
)


class FakeEngine:
    def __init__(self, best):
        self.best = best
        self.fen = None

    def update_engine_parameters(self, params):
        pass

    def set_fen_position(self, fen):
        self.fen = fen

    def get_best_move_time(self, ms):
        return self.best


def fake_position_eval(engine, board, ms):
    move = board.peek().uci()
    scores = {"e2e4": (25., None), "d2d4": (20., None), "f2f3": (-450., None),
              "e7e5": (-25., None), "f7f6": (450., None)}
    return scores[move]


def test_equal_strength_alternative_accepted(monkeypatch):
    import backend.services.game_mistakes as svc
    engine = FakeEngine("e2e4")
    monkeypatch.setattr(svc, "ensure_stockfish", lambda: engine)
    monkeypatch.setattr(svc, "ensure_single_line", lambda *a: None)
    monkeypatch.setattr(svc, "position_eval", fake_position_eval)
    monkeypatch.setattr(svc, "stockfish_lock", RLock())
    result = evaluate_replay(chess.STARTING_FEN, "d2d4")
    assert result["best_move_uci"] == "e2e4"
    assert result["attempted_uci"] == "d2d4"
    assert result["successful_move"]
    assert result["classification"] in ("best", "excellent", "good")


def test_bad_replay_rejected(monkeypatch):
    import backend.services.game_mistakes as svc
    monkeypatch.setattr(svc, "ensure_stockfish", lambda: FakeEngine("e2e4"))
    monkeypatch.setattr(svc, "ensure_single_line", lambda *a: None)
    monkeypatch.setattr(svc, "position_eval", fake_position_eval)
    monkeypatch.setattr(svc, "stockfish_lock", RLock())
    result = evaluate_replay(chess.STARTING_FEN, "f2f3")
    assert not result["successful_move"]
    assert result["classification"] == "blunder"
    assert result["loss_vs_best"] > 0


def test_black_perspective(monkeypatch):
    import backend.services.game_mistakes as svc
    monkeypatch.setattr(svc, "ensure_stockfish", lambda: FakeEngine("e7e5"))
    monkeypatch.setattr(svc, "ensure_single_line", lambda *a: None)
    monkeypatch.setattr(svc, "position_eval", fake_position_eval)
    monkeypatch.setattr(svc, "stockfish_lock", RLock())
    board = chess.Board()
    board.turn = chess.BLACK
    best = evaluate_replay(board.fen(), "e7e5")
    bad = evaluate_replay(board.fen(), "f7f6")
    assert best["eval_player_cp"] == 25
    assert bad["eval_player_cp"] == -450
    assert not bad["successful_move"]


def test_invalid_move_and_unavailable_engine(monkeypatch):
    import backend.services.game_mistakes as svc
    with pytest.raises(ValueError):
        evaluate_replay(chess.STARTING_FEN, "e7e5")  # wrong turn
    with pytest.raises(ValueError):
        evaluate_replay(chess.STARTING_FEN, "e2e8q")
    monkeypatch.setattr(svc, "ensure_stockfish", lambda: None)
    with pytest.raises(MistakeEngineUnavailable):
        evaluate_replay(chess.STARTING_FEN, "e2e4")


def test_forced_mate_recognition_conservative():
    # The classifier must not infer the theme merely from a large cp loss.
    slug, source = classify_game_mistake_topic(chess.STARTING_FEN, "f2f3", -600.0, None)
    assert (slug, source) == (None, "unclassified")
    slug, source = classify_game_mistake_topic(chess.STARTING_FEN, "f2f3", -1000.0, -2)
    assert (slug, source) == ("king-safety", "forced_mate_against_player")


def test_aggregates_account_for_original_once():
    rows = [
        SimpleNamespace(classification="blunder", topic_slug="tactics", status="solved"),
        SimpleNamespace(classification="mistake", topic_slug="tactics", status="in_progress"),
        SimpleNamespace(classification="blunder", topic_slug=None, status="new"),
    ]
    by_topic, summary = topic_game_totals(rows)
    assert summary == {"total": 3, "blunders": 2, "practiced": 2, "solved": 1,
                       "unclassified": 1, "remaining": 2}
    assert by_topic["tactics"] == {"mistakes": 2, "blunders": 1,
                                   "practiced": 2, "solved": 1}
