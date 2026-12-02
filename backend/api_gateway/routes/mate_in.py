"""Count moves until a Stockfish-detected forced mate in a given FEN position.

This endpoint is deliberately separate from /api/eval. The chessboard continues
using the existing /api/eval response, so it does not trigger a second engine
search on every move.
"""

from __future__ import annotations

import chess
from fastapi import APIRouter, HTTPException

from backend.analysis.engine_eval import ensure_single_line
from backend.api_gateway.models import FenRequest
from backend.api_gateway.state import ensure_stockfish, stockfish_lock

router = APIRouter(tags=["analysis"])

# Bounded fixed budget; prevents clients from requesting arbitrarily long jobs.
MATE_SEARCH_MS = 1500


def _result(fen: str, *, mate_in: int | None, mating_side: str | None, status: str) -> dict:
    return {
        "fen": fen,
        "mate_in": mate_in,
        "mating_side": mating_side,
        "status": status,
    }


@router.post("/api/mate-in")
def mate_in(req: FenRequest):
    """Return the number of FULL moves until mate predicted by Stockfish.

    ``mate_in=None`` means the engine has not found a forced mate within its
    search budget; it does not prove that the position contains no mate.
    ``mating_side`` is ``white``, ``black``, or None. A mate already on the
    board is represented by ``mate_in=0`` and ``status=checkmate``.

    Invalid FENs are rejected as 422. When Stockfish is unavailable, the
    endpoint returns 503 rather than silently reporting "no mate".
    """
    board = chess.Board(req.fen)
    if not board.is_valid():
        raise HTTPException(status_code=422, detail="Недопустимая шахматная позиция FEN")

    if board.is_checkmate():
        winner = "black" if board.turn == chess.WHITE else "white"
        return _result(req.fen, mate_in=0, mating_side=winner, status="checkmate")

    if board.is_game_over(claim_draw=False):
        return _result(req.fen, mate_in=None, mating_side=None, status="game_over")

    stockfish = ensure_stockfish()
    if stockfish is None:
        raise HTTPException(status_code=503, detail="Stockfish недоступен")

    try:
        with stockfish_lock:
            ensure_single_line(stockfish)
            stockfish.set_fen_position(req.fen)
            evaluation = stockfish.get_evaluation(searchtime=MATE_SEARCH_MS)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Не удалось получить анализ Stockfish") from exc

    if not isinstance(evaluation, dict) or evaluation.get("type") != "mate":
        return _result(req.fen, mate_in=None, mating_side=None, status="not_found")

    try:
        score = int(evaluation["value"])
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Stockfish вернул некорректную оценку") from exc

    # A zero mate score on a non-checkmated board must not be interpreted as
    # an already completed checkmate. Only board.is_checkmate() establishes it.
    if score == 0:
        return _result(req.fen, mate_in=None, mating_side=None, status="not_found")

    # python-stockfish's score is relative to the side TO MOVE, not white.
    # Positive => side to move mates; negative => opponent mates.
    winning_color = board.turn if score > 0 else not board.turn
    side = "white" if winning_color == chess.WHITE else "black"
    return _result(req.fen, mate_in=abs(score), mating_side=side, status="mate_found")
