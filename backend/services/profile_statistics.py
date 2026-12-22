"""Статистика сыгранных на сайте партий. Не обновляет ошибки, обучение или Elo."""
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import Literal

import chess
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.analysis.win_probability import win_percent
from backend.models.game import Game
from backend.models.game_review import GameReview
from backend.models.rating_history import RatingHistory
from backend.models.tournament_match import TournamentMatch
from backend.services.achievements import played_game
from backend.services.game_review import _is_brilliant_sacrifice, game_accuracy
from backend.services.local_time import LOCAL_TZ, local_today
from backend.services.phase_accuracy import PHASES, _move_measure, _phase_accuracy, _phase_for_position
from backend.services.review_cache import compute_cache_key

Mode = Literal["all", "maia3", "pvp", "tournament"]
Period = Literal["all", "7", "30", "90"]
MINIMUM = {"opening": 8, "middlegame": 10, "endgame": 5, "overall": 20}


@dataclass
class Match:
    mode: str
    number: int
    created: datetime | None
    outcome: str
    elo: int | None
    color: str
    moves: list[str]
    start: str | None = None
    saved: tuple = ()

    @classmethod
    def from_row(cls, row, uid):
        if isinstance(row, TournamentMatch):
            return cls("tournament", row.version, row.created_at, row.result, row.elo, "w", row.moves)
        meta = row.meta or {}
        if row.engine == "pvp":
            white = meta["white_user_id"] == uid
            elo = meta.get("black_elo" if white else "white_elo")
        else:
            white, elo = row.white == "player", row.elo
        start = meta.get("start_fen")
        return cls(row.engine, row.id, row.created_at, row.result, elo, "w" if white else "b",
                   [m.uci for m in row.moves], start if start != chess.STARTING_FEN else None, tuple(row.moves))

    def keys(self):
        # Двусторонний отчёт доступен обоим игрокам независимо от заказавшей стороны.
        for color in ("w", "b"):
            yield compute_cache_key(color, self.start, self.moves, True)
        yield compute_cache_key(self.color, self.start, self.moves)

    @property
    def result(self):
        if self.outcome == "1/2-1/2":
            return "draws"
        return "wins" if self.outcome == ("1-0" if self.color == "w" else "0-1") else "losses"


def source_query(uid, tournament):
    if tournament:
        return select(TournamentMatch).where(TournamentMatch.user_id == uid)
    return select(Game).options(selectinload(Game.moves)).where(played_game(uid))


async def find_match(db, uid, mode, number):
    tournament = mode == "tournament"
    stmt = source_query(uid, tournament)
    if tournament:
        stmt = stmt.where(TournamentMatch.version == number)
    else:
        stmt = stmt.where(Game.id == number, Game.engine == mode)
    row = await db.scalar(stmt)
    return Match.from_row(row, uid) if row else None


async def reports_for(db, matches):
    # Один и тот же разбор может подходить нескольким сыгранным партиям.
    # Читаем по содержимому только после отбора принадлежащих игроку партий.
    keys = {key for match in matches for key in match.keys()}
    if not keys:
        return {}
    rows = await db.execute(select(GameReview.cache_key, GameReview.payload).where(GameReview.cache_key.in_(keys)))
    return dict(rows.all())


def side_report(match, reports):
    side = "white" if match.color == "w" else "black"
    for key in match.keys():
        payload = reports.get(key)
        if not payload:
            continue
        report = payload.get(side, payload)
        plies = report.get("plies", [])
        if (report.get("player_color") == match.color and not report.get("truncated")
                and [p.get("uci") for p in plies] == match.moves
                and all(p.get("accuracy") is not None for p in plies if p["by_player"])):
            return report
    return None


def saved_scores(match, board):
    """Тот же детектор жертв, что в разборе, по уже сохранённым оценкам Maia."""
    plies, probabilities = [], []
    own = match.color == "w"
    for m in match.saved:
        measure = _move_measure(m)
        board.push_uci(m.uci)
        if not probabilities:
            probabilities.append(win_percent(m.ev_before) if measure else 50.0)
        probabilities.append(win_percent(m.ev_after) if measure else 50.0)
        accuracy, grade, decided = measure or (None, None, False)
        plies.append(dict(fen=m.fen, fen_after=board.fen(), by_player=(m.turn == match.color),
                          eval_cp=m.ev_after if measure else None, accuracy=accuracy,
                          classification=grade, decided=decided))
    for i, p in enumerate(plies):
        if _is_brilliant_sacrifice(plies, i, probabilities, own):
            p["classification"] = "brilliant"
    complete = plies and all(p["accuracy"] is not None for p in plies)
    starts_white = not match.start or chess.Board(match.start).turn == chess.WHITE
    accuracy = game_accuracy(probabilities, own if starts_white else not own) if complete else None
    return plies, accuracy


def score(match, reports):
    board = chess.Board(match.start) if match.start else chess.Board()
    own_first = board.turn == (match.color == "w")
    moves = (len(match.moves) + int(own_first)) // 2
    report = side_report(match, reports)
    if report:
        plies, accuracy = report["plies"], report.get("accuracy")
        board = chess.Board(plies[-1]["fen_after"])
    elif match.saved:
        plies, accuracy = saved_scores(match, board)
    else:
        plies, accuracy = [], None
        for uci in match.moves:
            board.push_uci(uci)
    values = {key: [] for key in MINIMUM}
    brilliant = 0
    for i, p in enumerate(plies, 1):
        if not p["by_player"] or p["accuracy"] is None:
            continue
        phase = _phase_for_position(p["fen"], i)
        values[phase].append(p["accuracy"])
        values["overall"].append(p["accuracy"])
        brilliant += int(p["classification"] == "brilliant")
    mate = match.result == "wins" and not match.start and board.is_checkmate() and board.turn != (match.color == "w")
    return moves, mate, values, accuracy, brilliant


class Statistics:
    def __init__(self):
        self.results = Counter()
        self.modes = Counter()
        self.moves = self.brilliant = self.analyzed = 0
        self.values = {k: [] for k in MINIMUM}
        self.best = {k: None for k in MINIMUM}
        self.records = dict(best_bot=None, best_player=None, fastest_mate=None, most_brilliant=None)
        self.pending = []
        self.chronology = []
        self.undated = self.invalid = 0

    def add_batch(self, matches, reports):
        for match in matches:
            self.results[match.result] += 1
            self.modes[match.mode] += 1
            won = match.result == "wins"
            if match.created is None:
                self.undated += 1
            else:
                self.chronology.append((match.created, match.number, match.mode, won))
            if won and match.elo:
                key = "best_player" if match.mode == "pvp" else "best_bot"
                self.records[key] = max(self.records[key] or 0, match.elo)
            if not match.moves:
                self.invalid += 1
                continue
            try:
                moves, mate, values, accuracy, brilliant = score(match, reports)
            except (ValueError, KeyError, IndexError):
                self.invalid += 1
                continue
            self.moves += moves
            if mate:
                self.records["fastest_mate"] = min(self.records["fastest_mate"] or moves, moves)
            self.brilliant += brilliant
            for key, scores in values.items():
                self.values[key].extend(scores)
            if not moves:
                continue
            if len(values["overall"]) < moves or accuracy is None:
                self.pending.append({"mode": match.mode, "number": match.number})
                continue
            self.analyzed += 1
            self.records["most_brilliant"] = max(self.records["most_brilliant"] or 0, brilliant)
            for key, threshold in MINIMUM.items():
                if len(values[key]) >= threshold:
                    value = accuracy if key == "overall" else _phase_accuracy(values[key])
                    self.best[key] = max(self.best[key] or 0, value)

    def summary(self):
        total = sum(self.results.values())
        longest = streak = 0
        for *_, won in sorted(self.chronology):
            streak = streak + 1 if won else 0
            longest = max(longest, streak)
        return {
            "games": total, "wins": self.results["wins"], "losses": self.results["losses"],
            "draws": self.results["draws"], "by_mode": dict(self.modes),
            "win_percent": round(100 * self.results["wins"] / total, 1) if total else None,
            "moves": self.moves, "analyzed": self.analyzed, "brilliant": self.brilliant,
            "pending": self.pending, "undated": self.undated, "invalid": self.invalid,
            "records": {**self.records, "streak": longest},
            "accuracy": [{
                "key": key, "title": title, "moves": len(self.values[key]),
                "percent": _phase_accuracy(self.values[key]), "best": self.best[key],
                "minimum": MINIMUM[key],
            } for key, title in (*PHASES, ("overall", "Вся партия"))],
        }


async def statistics(db: AsyncSession, user, mode: Mode, period: Period):
    since = None
    if period != "all":
        day = local_today() - timedelta(days=int(period) - 1)
        since = datetime.combine(day, time.min, LOCAL_TZ).astimezone(UTC).replace(tzinfo=None)
    summary = Statistics()
    for tournament in (False, True):
        if mode != "all" and (mode == "tournament") != tournament:
            continue
        model = TournamentMatch if tournament else Game
        pk = TournamentMatch.version if tournament else Game.id
        stmt = source_query(user.id, tournament)
        if mode not in ("all", "tournament"):
            stmt = stmt.where(Game.engine == mode)
        if since:
            stmt = stmt.where(model.created_at >= since)
        cursor = -1
        while True:
            rows = list(await db.scalars(stmt.where(pk > cursor).order_by(pk).limit(64)))
            if not rows:
                break
            matches = [Match.from_row(row, user.id) for row in rows]
            reports = await reports_for(db, matches)
            await run_in_threadpool(summary.add_batch, matches, reports)
            cursor = matches[-1].number
            if len(rows) < 64:
                break
    peak = await db.scalar(select(func.max(RatingHistory.rating)).where(RatingHistory.user_id == user.id))
    return {**summary.summary(), "rating": user.elo,
            "peak": max((v for v in (peak, user.elo) if v is not None), default=None)}
