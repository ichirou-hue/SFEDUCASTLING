"""Unit/API tests for the separate mate-distance endpoint.

These tests don't start the heavyweight main app or load real Maia/Stockfish.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api_gateway.routes import mate_in as mate_module

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
BLACK_TO_MOVE = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
MATED_BLACK = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
DRAWN = "7k/8/6K1/8/8/8/8/8 b - - 0 1"


class FakeStockfish:
    def __init__(self, value):
        self.value = value
        self.fen = None
        self.calls = 0

    def get_engine_parameters(self):
        return {"MultiPV": 1}

    def set_fen_position(self, fen):
        self.fen = fen

    def get_evaluation(self, searchtime):
        assert 0 < searchtime <= 5000
        self.calls += 1
        return self.value


app = FastAPI()
app.include_router(mate_module.router)
client = TestClient(app)


def test_white_to_move_mates_as_white(monkeypatch):
    fake = FakeStockfish({"type": "mate", "value": 3})
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: fake)
    response = client.post("/api/mate-in", json={"fen": START})
    assert response.status_code == 200
    assert response.json()["mate_in"] == 3
    assert response.json()["mating_side"] == "white"
    assert response.json()["status"] == "mate_found"
    assert fake.calls == 1


def test_black_to_move_mates_as_black(monkeypatch):
    fake = FakeStockfish({"type": "mate", "value": 2})
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: fake)
    response = client.post("/api/mate-in", json={"fen": BLACK_TO_MOVE})
    assert response.status_code == 200
    assert response.json()["mating_side"] == "black"
    assert response.json()["mate_in"] == 2


def test_negative_score_means_opponent_mates(monkeypatch):
    fake = FakeStockfish({"type": "mate", "value": -4})
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: fake)
    response = client.post("/api/mate-in", json={"fen": BLACK_TO_MOVE})
    assert response.status_code == 200
    assert response.json()["mating_side"] == "white"
    assert response.json()["mate_in"] == 4


def test_centipawn_eval_is_not_a_proof_of_no_mate(monkeypatch):
    fake = FakeStockfish({"type": "cp", "value": 200})
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: fake)
    response = client.post("/api/mate-in", json={"fen": START})
    assert response.status_code == 200
    assert response.json()["mate_in"] is None
    assert response.json()["status"] == "not_found"


def test_already_checkmated_position_skips_engine(monkeypatch):
    def no_engine():
        raise AssertionError("Engine should not be called for terminal position")

    monkeypatch.setattr(mate_module, "ensure_stockfish", no_engine)
    response = client.post("/api/mate-in", json={"fen": MATED_BLACK})
    assert response.status_code == 200
    assert response.json()["status"] == "checkmate"
    assert response.json()["mate_in"] == 0
    assert response.json()["mating_side"] == "white"


def test_drawn_position_returns_no_mate(monkeypatch):
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: None)
    response = client.post("/api/mate-in", json={"fen": DRAWN})
    assert response.status_code == 200
    assert response.json()["mate_in"] is None
    assert response.json()["status"] == "game_over"


def test_invalid_fen_is_rejected(monkeypatch):
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: None)
    response = client.post("/api/mate-in", json={"fen": "8/8/8/8/8/8/8/8 w - - 0 1"})
    assert response.status_code == 422


def test_missing_stockfish_reports_error(monkeypatch):
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: None)
    response = client.post("/api/mate-in", json={"fen": START})
    assert response.status_code == 503


def test_zero_mate_score_without_actual_mate_does_not_claim_checkmate(monkeypatch):
    monkeypatch.setattr(mate_module, "ensure_stockfish", lambda: FakeStockfish({"type": "mate", "value": 0}))
    response = client.post("/api/mate-in", json={"fen": START})
    assert response.status_code == 200
    assert response.json()["mate_in"] is None
    assert response.json()["status"] == "not_found"
