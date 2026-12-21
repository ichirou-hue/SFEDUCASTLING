"""Статистика дебютов игрока по завершённым партиям.

build_opening_stats(games) -> dict:

* games — итератор Game-объектов завершённых партий игрока
  (result ∈ {"1-0", "0-1", "1/2-1/2"}, engine != "pvp", уже отфильтровано
  вызывающим кодом; PvP не попадает, у него elo=None и engine='pvp').
* Для каждой партии с непустым opening:
  - семейство = часть до ":" с обрезанными пробелами;
  - eco = первые 3 символа строки opening;
  - сторона игрока — тот же признак, что в user_records._player_outcome
    (имена player/AI); выигрыш/проигрыш/ничья по result.
* По каждому семейству: games, wins, draws, losses, win_percent (round 1),
  as_white, as_black, last_played (max created_at).
* Сортировка: games desc, потом win_percent desc; лимит 10.
* Итого: total_games, without_opening (партий без opening), families.
"""

from __future__ import annotations

from typing import Iterable

VALID_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})


def _player_side(game) -> str:
    """Сторона игрока: «w» — белые, «b» — чёрные (аналогично user_records).

    PvP-партии вызывающий код уже отфильтровал (engine != "pvp"), поэтому здесь
    достаточно привычных имён white/black = player/AI.
    """
    white = str(game.white or "player").casefold()
    black = str(game.black or "ai").casefold()
    player_is_black = black in {"player", "user"} and white not in {"player", "user"}
    player_is_white = white in {"player", "user"} or not player_is_black
    return "w" if player_is_white else "b"


def _outcome(game) -> str | None:
    if game.result not in VALID_RESULTS:
        return None
    if game.result == "1/2-1/2":
        return "draw"
    side = _player_side(game)
    player_won = game.result == ("0-1" if side == "b" else "1-0")
    return "win" if player_won else "loss"


def build_opening_stats(games: Iterable) -> dict:
    """Агрегирует статистику дебютов по завершённым партиям."""
    family_rows: dict[str, dict] = {}
    total_games = 0
    without_opening = 0

    for game in games:
        total_games += 1
        opening = getattr(game, "opening", None) or ""
        opening = opening.strip()
        if not opening:
            without_opening += 1
            continue

        family = opening.split(":", 1)[0].strip()
        eco = opening[:3]
        outcome = _outcome(game)
        side = _player_side(game)
        row = family_rows.setdefault(
            family,
            {
                "family": family,
                "eco": eco,
                "games": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "win_percent": 0.0,
                "as_white": 0,
                "as_black": 0,
                "last_played": game.created_at,
            },
        )
        row["games"] += 1
        if outcome == "win":
            row["wins"] += 1
        elif outcome == "draw":
            row["draws"] += 1
        elif outcome == "loss":
            row["losses"] += 1
        if side == "w":
            row["as_white"] += 1
        else:
            row["as_black"] += 1
        if row["last_played"] is None or game.created_at > row["last_played"]:
            row["last_played"] = game.created_at

    families = []
    for row in family_rows.values():
        if row["games"]:
            row["win_percent"] = round(row["wins"] / row["games"] * 100, 1)
        families.append(row)

    families.sort(key=lambda r: (r["games"], r["win_percent"]), reverse=True)
    families = families[:10]

    return {
        "total_games": total_games,
        "without_opening": without_opening,
        "families": families,
    }
