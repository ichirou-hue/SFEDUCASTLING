"""Read the latest games from monthly public archives."""

import re
import httpx


def fetch_recent_pgns(username, max_games=20):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", username):
        return []
    base = f"https://api.chess.com/pub/player/{username.lower()}/games"
    headers = {"User-Agent": "GigaChess/1.0 (https://gigachess.ru)"}
    result = []
    try:
        with httpx.Client(timeout=8, headers=headers) as client:
            response = client.get(base + "/archives")
            response.raise_for_status()
            for archive in reversed(response.json().get("archives", [])[-12:]):
                month = re.search(r"/(\d{4}/\d{2})$", archive)
                if not month:
                    continue
                response = client.get(base + "/" + month[1])
                response.raise_for_status()
                for game in reversed(response.json().get("games", [])):
                    if game.get("pgn") and game.get("rules", "chess") == "chess":
                        result.append(game["pgn"])
                        if len(result) >= max_games:
                            return result
    except httpx.HTTPError, ValueError:
        return result
    return result
