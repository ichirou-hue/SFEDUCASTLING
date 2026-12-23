"""Объясняется именно тот ход, который показан стрелкой на доске.

Раньше /api/explain-move делал собственный поиск Stockfish и мог выбрать
другой ход, чем /api/compare-moves: на доске рисовалась рокировка, а в чате
появлялось «Лучший ход: Bxe4». Теперь переданный ход - источник правды,
а собственный поиск нужен только как запасной вариант и для оценки.
"""

import chess

from backend.api_gateway.models import ExplainMoveRequest
from backend.llm.explainer import service


START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _best_move_info(fen: str, uci: str) -> dict:
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    return {
        "uci": move.uci(),
        "san": board.san(move),
        "from": chess.square_name(move.from_square),
        "to": chess.square_name(move.to_square),
        "piece": "Пешка",
    }


def _stub_engine(monkeypatch, best_uci: str):
    """Stockfish «находит» best_uci, GigaChess выключен."""

    def fake_analysis(board):
        return {
            "available": True,
            "best_move": _best_move_info(board.fen(), best_uci),
            "evaluation": {"type": "cp", "value": 30},
            "top_moves": [],
        }

    monkeypatch.setattr(service, "_stockfish_analysis", fake_analysis)
    monkeypatch.setattr(service, "_maia3_move_strict", lambda req, board: None)
    monkeypatch.setattr(service, "get_gigachess", lambda: None)
    monkeypatch.setattr(service, "get_chat_fallback", lambda: None)


def test_explains_passed_move_not_own_best_move(monkeypatch):
    # Собственный поиск дал бы e2e4, но доска просит объяснить d2d4.
    _stub_engine(monkeypatch, "e2e4")

    result = service.explain_move(
        ExplainMoveRequest(fen=START_FEN, move="d2d4", elo=1500),
        played_move="d2d4",
    )

    assert result["ok"] is True
    assert result["explained_move"]["uci"] == "d2d4"
    assert result["explained_move"]["san"] == "d4"
    assert "d4" in result["explanation"]
    assert "e4" not in result["explanation"]


def test_non_best_move_does_not_claim_stockfish_recommends_it(monkeypatch):
    # В детерминированном фоллбэке объясняется сыгранный ход, но нельзя
    # выдавать его за рекомендацию Stockfish, если движок нашёл другой лучший.
    _stub_engine(monkeypatch, "e2e4")

    result = service.explain_move(
        ExplainMoveRequest(fen=START_FEN, move="d2d4", elo=1500),
        played_move="d2d4",
    )

    assert result["ok"] is True
    explanation = result["explanation"]
    assert "Stockfish рекомендует ход d4" not in explanation
    assert "не считает ход d4 лучшим" in explanation


def test_explains_castling_like_the_board_arrow(monkeypatch):
    # Позиция из баг-репорта: доска рисует рокировку, а не Bxe4.
    fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 6"
    _stub_engine(monkeypatch, "c4f7")

    result = service.explain_move(
        ExplainMoveRequest(fen=fen, move="e1g1", elo=1500),
        played_move="e1g1",
    )

    assert result["ok"] is True
    assert result["explained_move"]["uci"] == "e1g1"
    assert "рокировка" in result["explanation"].lower()


def test_illegal_move_is_rejected(monkeypatch):
    _stub_engine(monkeypatch, "e2e4")

    result = service.explain_move(
        ExplainMoveRequest(fen=START_FEN, move="e2e5", elo=1500),
        played_move="e2e5",
    )

    assert result["ok"] is False
    assert "нелегален" in result["error"]


def test_provider_failure_does_not_expose_exception(monkeypatch):
    from backend.config.settings import settings

    class Offline:
        def chat(self, *args, **kwargs):
            raise service.OpenAICompatError("private-provider-details")

    _stub_engine(monkeypatch, "e2e4")
    monkeypatch.setattr(settings.chat_fallback, "use_for_explanations", True)
    monkeypatch.setattr(service, "get_chat_fallback", Offline)
    recorded = []
    monkeypatch.setattr(service, "record_ai_error", lambda **event: recorded.append(event))
    result = service.explain_move(ExplainMoveRequest(fen=START_FEN, move="e2e4"), played_move="e2e4")
    assert recorded and recorded[0]["message"] == "private-provider-details"
    assert result["explanation"]
    assert "private-provider-details" not in str(result)
