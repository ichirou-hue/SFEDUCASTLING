"""Lichess import service: fetch, parse and summarize chess games."""

from typing import Any, Dict, List

import chess
import chess.pgn

USER_AGENT = "SFEDUCASTLING/1.0 (lichess import)"


def fetch_recent_pgns(username: str, max_games: int = 20) -> List[str]:
    """
    Fetch recent PGN strings from Lichess API for a user.

    GET https://lichess.org/api/games/user/{username}?max={max}&pgnInJson=false&clocks=false&evals=false
    Headers: Accept: application/x-chess-pgn, User-Agent: {USER_AGENT}
    Timeout: 10 s. Any error / timeout -> empty list, no exception raised.
    """
    import httpx

    url = "https://lichess.org/api/games/user/{username}".format(username=username)
    params = {
        "max": max_games,
        "pgnInJson": "false",
        "clocks": "false",
        "evals": "false",
    }
    headers = {
        "Accept": "application/x-chess-pgn",
        "User-Agent": USER_AGENT,
    }

    try:
        response = httpx.get(url, params=params, headers=headers, timeout=10.0)
        if response.status_code != 200:
            return []
        text = response.text.strip()
        if not text:
            return []
        # Один ответ Lichess - поток из нескольких PGN: разбирает их
        # parse_pgns, поэтому не режем текст по пустым строкам (внутри
        # одной партии они тоже есть - получились бы обрывки и дубли).
        return [text]
    except Exception:
        return []


def parse_pgns(pgns: List[str]) -> List[Dict[str, Any]]:
    """
    Parse PGN strings into structured format.

    For each game: {white, black, result, moves_uci, start_fen, created_at}
    Games with illegal moves or no moves are skipped.
    Result normalized to 1-0 / 0-1 / 1 / 2-1 / 2, otherwise "*".

    Uses chess.pgn.read_game (same pattern as routes/data.py).
    """
    from io import StringIO

    parsed: List[Dict[str, Any]] = []

    for pgn_text in pgns:
        stream = StringIO(pgn_text)
        while True:
            try:
                game = chess.pgn.read_game(stream)
            except Exception:
                # Skip any malformed PGN and continue with the next one.
                break
            if game is None:
                break

            try:
                # Headers
                white = game.headers.get("White", "") or ""
                black = game.headers.get("Black", "") or ""
                result_header = game.headers.get("Result", "*") or "*"
                created_at = game.headers.get("UTCDate") or game.headers.get("CreatedAt")

                # Move collection: mainline_moves() gives all moves from start
                moves_uci: List[str] = []
                board = chess.Board(game.headers.get("FEN", chess.STARTING_FEN))
                valid = True
                for move in game.mainline_moves():
                    try:
                        board.push(move)
                        moves_uci.append(move.uci())
                    except (ValueError, chess.InvalidMoveError):
                        # Illegal move encountered - skip this entire game
                        valid = False
                        break

                if not valid:
                    # Games with illegal moves are skipped entirely
                    continue
                if len(moves_uci) == 0:
                    # Games with no moves are skipped entirely
                    continue

                # Normalize result
                result = normalize_result(result_header)

                # start_fen: None if standard position, else the FEN string
                start_fen_raw = game.headers.get("FEN", "") or ""
                start_fen = None if not start_fen_raw or start_fen_raw == chess.STARTING_FEN else start_fen_raw

                parsed.append({
                    "white": white,
                    "black": black,
                    "result": result,
                    "moves_uci": moves_uci,
                    "start_fen": start_fen,
                    "created_at": created_at,
                })
            except Exception:
                # Skip any malformed game
                continue

    return parsed


def normalize_result(result_header: str) -> str:
    """Normalize PGN result header to 1-0 / 0-1 / 1 / 2-1 / 2 / *."""
    if not result_header:
        return "*"
    h = result_header.strip()
    if h in ("1-0", "0-1", "1/2-1/2"):
        return h
    if h == "1":
        return "1-0"
    if h == "0":
        return "0-1"
    return h


def summarize_import(parsed: List[Dict[str, Any]], username: str) -> Dict[str, Any]:
    """
    Summarize import statistics.

    Returns dict with:
      games: total parsed
      as_white: games played with white
      as_black: games played with black
      wins: wins
      losses: losses
      draws: draws (1/2-1/2)
      first_date: earliest date string or None
      last_date: latest date string or None

    Side is determined by comparing the nick with username (case-insensitive).
    Games without a nickname match count into "games" but not into
    as_white / as_black / wins / losses / draws.
    """
    if not parsed:
        return {
            "games": 0,
            "as_white": 0,
            "as_black": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "first_date": None,
            "last_date": None,
        }

    as_white = 0
    as_black = 0
    wins = 0
    losses = 0
    draws = 0
    dates: List[str] = []

    for game in parsed:
        white_key = (game.get("white") or "").casefold()
        black_key = (game.get("black") or "").casefold()
        un = username.casefold()

        if white_key == un:
            as_white += 1
        if black_key == un:
            as_black += 1

        result = game.get("result", "*")
        user_result = determine_user_result(result, white_key, black_key, un)

        if user_result == "win":
            wins += 1
        elif user_result == "loss":
            losses += 1
        elif user_result == "draw":
            draws += 1

        # Collect dates
        created = game.get("created_at")
        if created:
            dates.append(str(created))

    # Determine date range
    first_date = None
    last_date = None
    if dates:
        date_parts = []
        for d in dates:
            part = d.split()[0] if " " in d else d
            date_parts.append(part)
        try:
            sorted_dates = sorted(set(date_parts))
            first_date = sorted_dates[0] if sorted_dates else None
            last_date = sorted_dates[-1] if sorted_dates else None
        except Exception:
            first_date = dates[0] if dates else None
            last_date = dates[-1] if dates else None

    return {
        "games": len(parsed),
        "as_white": as_white,
        "as_black": as_black,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "first_date": first_date,
        "last_date": last_date,
    }


def determine_user_result(
    result: str,
    white_key: str,
    black_key: str,
    un: str,
) -> str:
    """Determine win/loss/draw from the user's perspective."""
    if result in ("1-0", "1", "0-1", "0", "1/2-1/2", "*"):
        if white_key == un:
            if result in ("1-0", "1"):
                return "win"
            if result in ("0-1", "0"):
                return "loss"
            if result == "1/2-1/2":
                return "draw"
        elif black_key == un:
            if result in ("0-1", "0"):
                return "win"
            if result in ("1-0", "1"):
                return "loss"
            if result == "1/2-1/2":
                return "draw"
    return "*"
