"""Persist completed PvP games in GigaChess' shared game archive."""

from __future__ import annotations

import chess
from sqlalchemy import select

from backend.db.session import async_session_factory
from backend.models.user import User
from backend.models.rating_history import RatingHistory
from backend.services.rating import Rating, update, INITIAL_RD
from backend.services.band_tournament import START_RATING, band_index, pvp_rating
from backend.models.game import Game, GameMove
from backend.services.pvp import PvpRoom


RESULT_STATUS = {
    "checkmate": "checkmate",
    "resignation": "resignation",
    "timeout": "timeout",
    "stalemate": "stalemate",
    "insufficient_material": "draw",
    "fifty_moves": "draw",
    "threefold_repetition": "draw",
    "draw_agreement": "draw",
}


async def record_pvp_game(room: PvpRoom) -> bool:
    """Store a completed room once in ``games`` and its UCI/SAN plies in ``game_moves``.

    The single row is visible to both players through participant IDs in its
    metadata. Move evaluations stay empty until either player opens the shared
    Stockfish review, so finishing a game does not block on engine analysis.
    """
    if not room.game_over or not room.board.move_stack:
        return False
    if room.white.user_id is None or room.black.user_id is None:
        return False

    board = chess.Board()
    moves: list[dict[str, str]] = []
    for move in room.board.move_stack:
        moves.append({
            "fen": board.fen(),
            "uci": move.uci(),
            "san": board.san(move),
            "turn": "w" if board.turn == chess.WHITE else "b",
        })
        board.push(move)

    game = Game(
        user_id=room.host_id,
        white=room.white.name[:64],
        black=room.black.name[:64],
        result=room.result or "*",
        status=RESULT_STATUS.get(room.reason or "", "draw"),
        elo=None,
        engine="pvp",
        meta={
            "pvp_game_id": room.game_id,
            "white_user_id": room.white.user_id,
            "black_user_id": room.black.user_id,
            "white_name": room.white.name[:64],
            "black_name": room.black.name[:64],
            "reason": room.reason,
            "time_control": room.base_time,
            "increment": room.increment,
        },
    )

    async with async_session_factory() as db:
        ids = [room.white.user_id, room.black.user_id]
        players = {u.id: u for u in await db.scalars(
            select(User).where(User.id.in_(ids)).order_by(User.id).with_for_update()
        )}
        if len(players) != 2 or any(u.deletion_due_at is not None for u in players.values()):
            return False
        existing = await db.scalar(
            select(Game.id).where(Game.engine == "pvp", Game.meta["pvp_game_id"].as_string() == room.game_id)
        )
        if existing is not None:
            return True
        db.add(game)
        await db.flush()
        db.add_all([
            GameMove(
                game_id=game.id,
                move_no=index,
                fen=move["fen"],
                uci=move["uci"],
                san=move["san"],
                turn=move["turn"],
            )
            for index, move in enumerate(moves, start=1)
        ])
        if len(players) == 2 and game.result in {"1-0", "0-1", "1/2-1/2"}:
            ratings = []
            for uid in ids:
                rd = await db.scalar(select(RatingHistory.rd).where(
                    RatingHistory.user_id == uid
                ).order_by(RatingHistory.id.desc()).limit(1))
                ratings.append(Rating(players[uid].elo or START_RATING, rd or INITIAL_RD))
            game.meta = {**game.meta, "white_elo": ratings[0].rating, "black_elo": ratings[1].rating}
            score = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[game.result]
            for i, uid in enumerate(ids):
                point = update(ratings[i], [ratings[1-i]], [score if i == 0 else 1-score])
                players[uid].elo = pvp_rating(ratings[i].rating, point.rating)
                players[uid].skill_band = band_index(players[uid].elo) + 1
                db.add(RatingHistory(user_id=uid, game_id=game.id, source="pvp",
                                     rating=players[uid].elo, rd=point.rd))
        await db.commit()
    return True
