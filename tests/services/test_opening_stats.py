"""Тесты статистики дебютов и заполнения opening в record_game."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import chess
import pytest

from backend.db.session import async_session_factory
from backend.models.game import Game
from backend.services import game_recorder
from backend.services.opening_stats import build_opening_stats


def _game(result="1-0", opening=None, engine="maia3", white="player", black="AI",
          created_at=None):
    g = Game(result=result, opening=opening, engine=engine, white=white, black=black)
    if created_at is not None:
        g.created_at = created_at
    return g


# -------------------------------------------------
# Тест билдера
# -------------------------------------------------


def test_build_opening_stats_empty():
    res = build_opening_stats([])
    assert res["total_games"] == 0
    assert res["without_opening"] == 0
    assert res["families"] == []


def test_build_opening_stats_without_opening():
    games = [_game(opening=None), _game(opening="")]
    res = build_opening_stats(games)
    assert res["total_games"] == 2
    assert res["without_opening"] == 2
    assert res["families"] == []


def test_build_opening_stats_with_opening():
    g1 = _game(result="1-0", opening="B00: Smith Gambit", engine="maia3")
    g2 = _game(result="0-1", opening="B00: Center Counter", engine="maia3")
    g3 = _game(result="1/2-1/2", opening="C45: French Defense", engine="maia3")
    g4 = _game(result="1-0", opening=None)  # без opening — count in without_opening
    res = build_opening_stats([g1, g2, g3, g4])
    assert res["total_games"] == 4
    assert res["without_opening"] == 1
    assert len(res["families"]) == 2
    # Проверка: B00 family
    b00_family = [f for f in res["families"] if f["family"] == "B00"][0]
    assert b00_family["games"] == 2
    # C45 family
    c45_family = [f for f in res["families"] if f["family"] == "C45"][0]
    assert c45_family["games"] == 1


def test_build_opening_stats_family_parsing():
    """ Семейство режется по ':' и обрезаются пробелы."""
    g = _game(result="1-0", opening="B00: Some Opening  Bla  ", engine="maia3")
    res = build_opening_stats([g])
    assert len(res["families"]) == 1
    f = res["families"][0]
    assert f["family"] == "B00"
    assert f["eco"] == "B00"


def test_build_opening_stats_sorting():
    """ Сортировка: games desc, потом win_percent desc."""
    tz = UTC
    g1 = _game(result="1-0", opening="A00: Polish Opening", engine="maia3",
               white="player", black="AI", created_at=datetime(2024, 1, 1, tzinfo=tz))
    g2 = _game(result="1-0", opening="A00: Polish Opening", engine="maia3",
               white="player", black="AI", created_at=datetime(2024, 1, 2, tzinfo=tz))

    g3 = _game(result="1-0", opening="B00: Another Opening", engine="maia3",
               white="player", black="AI", created_at=datetime(2024, 1, 3, tzinfo=tz))
    g4 = _game(result="1-0", opening="B00: Another Opening", engine="maia3",
               white="player", black="AI", created_at=datetime(2024, 1, 4, tzinfo=tz))
    g5 = _game(result="1-0", opening="B00: Another Opening", engine="maia3",
               white="player", black="AI", created_at=datetime(2024, 1, 5, tzinfo=tz))

    res = build_opening_stats([g1, g2, g3, g4, g5])
    assert len(res["families"]) == 2
    # games desc: B00 (3) first, then A00 (2)
    assert res["families"][0]["family"] == "B00"
    assert res["families"][0]["games"] == 3
    assert res["families"][1]["family"] == "A00"
    assert res["families"][1]["games"] == 2


def test_build_opening_stats_limit_10():
    """ Лимит 10 семейств."""
    families = []
    for i in range(15):
        opening = f"E{i % 100:03d}: Opening {i}"
        g = _game(result="1-0", opening=opening, engine="maia3",
                  white="player", black="AI")
        families.append(g)

    res = build_opening_stats(families)
    assert res["total_games"] == 15
    assert len(res["families"]) <= 10


# -------------------------------------------------
# Тесты integration-like: record_game
# -------------------------------------------------


async def _run_record_game(**kwargs):
    """Запускает record_game в своей асинхронной сессии.

    Партия помечается уникальным finish_ref и удаляется после проверки:
    тест не должен оставлять мусор в общей backend.db (иначе битые FEN из
    фейкового классификатора ломают реальные запросы, например подбор).
    """
    import uuid

    from sqlalchemy import delete, select
    from backend.models.game import GameMove

    finish_ref = uuid.uuid4().hex
    async with async_session_factory() as db:
        await game_recorder.record_game(finish_ref=finish_ref, **kwargs)
        game = await db.scalar(select(Game).where(Game.finish_ref == finish_ref))
        opening = game.opening if game else None
        if game is not None:
            await db.execute(delete(GameMove).where(GameMove.game_id == game.id))
            await db.execute(delete(Game).where(Game.id == game.id))
            await db.commit()
        return opening


def test_record_game_writes_opening_when_resolve_succeeds(monkeypatch):
    """record_game пишет opening в колонку БД."""

    def mock_classify(moves, start_fen=None):
        return [{"fen": "start", "uci": m, "san": m, "turn": "w",
                 "classification": None, "ev_before": None, "ev_after": None,
                 "diff_cp": None, "mate": None} for m in moves]

    monkeypatch.setattr(game_recorder, "_classify_game", mock_classify)
    monkeypatch.setattr("backend.services.opening_explorer.resolve_opening",
                        lambda fen, moves=None: {
                            "eco": "B00",
                            "name": "King's Pawn Game",
                            "name_ru": "Королевская пешка",
                        })

    opening = asyncio_run(
        _run_record_game(moves=["e2e4"], user_id=1, elo=1100, engine="maia3",
                         result="1-0", status="checkmate")
    )
    assert opening == "B00: Королевская пешка"


def test_record_game_opening_none_when_resolve_fails(monkeypatch):
    """Падение resolve_opening не ломает запись: opening=None."""

    def mock_classify(moves, start_fen=None):
        return [{"fen": "start", "uci": m, "san": m, "turn": "w",
                 "classification": None, "ev_before": None, "ev_after": None,
                 "diff_cp": None, "mate": None} for m in moves]

    monkeypatch.setattr(game_recorder, "_classify_game", mock_classify)
    monkeypatch.setattr("backend.services.opening_explorer.resolve_opening",
                        lambda fen, moves=None: (_ for _ in ()).throw(
                            RuntimeError("explorer down")))

    opening = asyncio_run(
        _run_record_game(moves=["e2e4"], user_id=1, elo=1100, engine="maia3",
                         result="1-0", status="checkmate")
    )
    assert opening is None


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)
