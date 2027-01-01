"""Тесты дебютного слоя разбора: /api/review/opening и /api/review/{id}/opening."""

from __future__ import annotations

from tests.registration_data import register_and_login
import asyncio
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import delete

from backend.api_gateway import state
from backend.app import app
from backend.db.session import async_session_factory
from backend.models.game import Game, GameMove
from backend.models.user import User

client = TestClient(app)

PASSWORD = "Review-opening-pass1"
ITALIAN = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6"]
RUY_LOPEZ_DEVIATION = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "d8f6"]


def _register(login: str) -> tuple[int, dict[str, str]]:
    body = register_and_login(client, {"login": login, "password": PASSWORD, "elo": 1000}).json()
    assert body.get("access_token"), body
    return int(body["user"]["id"]), {"Authorization": f"Bearer {body['access_token']}"}


class TestReviewOpeningByMoves:
    def test_book_line_is_fully_in_book(self):
        resp = client.post("/api/review/opening", json={"moves": ITALIAN, "online": False})
        assert resp.status_code == 200
        data = resp.json()

        assert data["available"] is True
        assert data["error"] is None
        assert data["in_book"] is True
        assert data["deviation"] is None
        assert data["theory_plies"] == len(ITALIAN)
        assert data["opening"]["eco"] == "C54"
        assert "Итальянская партия" in data["opening"]["name_ru"]
        assert data["source"] == "book"
        assert len(data["plies"]) == len(ITALIAN)
        assert all(ply["in_book"] for ply in data["plies"])
        assert all(ply["comment"] for ply in data["plies"])
        assert data["plies"][0]["comment"].startswith("1. e4")

    def test_first_deviation_reports_expected_move(self):
        resp = client.post(
            "/api/review/opening",
            json={"moves": RUY_LOPEZ_DEVIATION, "online": False},
        )
        assert resp.status_code == 200
        data = resp.json()

        assert data["available"] is True
        assert data["in_book"] is False
        assert data["theory_plies"] == 5
        deviation = data["deviation"]
        assert deviation is not None
        assert deviation["ply"] == 6
        assert deviation["san"] == "Qf6"
        assert deviation["expected_san"] == "a6"
        assert deviation["expected_uci"] == "a7a6"
        assert deviation["alternatives"]
        assert deviation["alternatives"][0]["san"] == "a6"

        deviation_ply = data["plies"][-1]
        assert deviation_ply["is_deviation"] is True
        assert deviation_ply["in_book"] is False
        assert "Ожидался ход: a6" in deviation_ply["comment"]
        assert "Испанская партия" in data["summary"]
        assert "Отклонение" in data["summary"]

    def test_online_stats_enrich_deviation(self, monkeypatch):
        from backend.services import opening_explorer

        def fake_fetch_masters(fen, *, limit=12):
            return {
                "moves": [
                    {
                        "uci": "a7a6",
                        "san": "a6",
                        "white": 100,
                        "draws": 80,
                        "black": 20,
                        "averageRating": 2500,
                        "opening": {"eco": "C70", "name": "Ruy Lopez: Morphy Defense"},
                    },
                    {
                        "uci": "g8f6",
                        "san": "Nf6",
                        "white": 50,
                        "draws": 50,
                        "black": 0,
                        "averageRating": 2500,
                        "opening": {"eco": "C65", "name": "Ruy Lopez: Berlin Defense"},
                    },
                ]
            }

        monkeypatch.setattr(opening_explorer, "fetch_masters", fake_fetch_masters)
        opening_explorer.reset_cache()
        try:
            resp = client.post(
                "/api/review/opening",
                json={"moves": RUY_LOPEZ_DEVIATION, "online": True},
            )
        finally:
            opening_explorer.reset_cache()

        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "book+lichess"
        deviation = data["deviation"]
        assert deviation["expected_san"] == "a6"
        assert deviation["stats_source"] == "lichess"
        top = deviation["alternatives"][0]
        assert top["games"] == 200
        assert top["share"] == 66.7
        assert top["white_percent"] == 50.0
        assert data["plies"][-1]["comment"].find("66.7% партий мастеров") != -1

    def test_main_line_from_curated_base_is_attached(self):
        resp = client.post("/api/review/opening", json={"moves": ITALIAN, "online": False})
        assert resp.status_code == 200
        opening = resp.json()["opening"]
        main_line = opening.get("main_line")
        assert main_line is not None
        assert main_line["eco"] == opening["eco"]
        assert main_line["pgn"]
        assert main_line["matched_plies"] >= 1
        assert main_line["masters_games"] > 0
        assert main_line["eval_cp"] is not None

    def test_main_line_is_not_attached_for_unrelated_eco_family(self):
        # A00 объединяет десятки разных дебютов: чужую «основную линию»
        # из того же ECO показывать нельзя.
        resp = client.post(
            "/api/review/opening",
            json={"moves": ["g2g4", "f7f5"], "online": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        opening = data["opening"] or {}
        assert opening.get("main_line") is None

    def test_out_of_book_move_after_book_end(self):
        resp = client.post(
            "/api/review/opening",
            json={"moves": ["g2g4", "f7f5", "g1f3"], "online": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["deviation"] is None
        assert data["in_book"] is False
        assert data["theory_plies"] == 2
        assert data["plies"][-1]["in_book"] is False
        assert "вышла за пределы книги" in data["summary"]

    def test_long_book_line_is_checked_to_the_end(self):
        # Самая длинная линия openings.json - 36 полуходов (Маршалл, C89).
        moves = [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
            "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "e8g8", "c2c3", "d7d5",
            "e4d5", "f6d5", "f3e5", "c6e5", "e1e5", "c7c6", "d2d4", "e7d6",
            "e5e1", "d8h4", "g2g3", "h4h3", "c1e3", "c8g4", "d1d3", "a8e8",
            "b1d2", "e8e6", "a2a4", "h3h5",
        ]
        resp = client.post("/api/review/opening", json={"moves": moves, "online": False})
        assert resp.status_code == 200
        data = resp.json()
        assert data["theory_plies"] == len(moves)
        assert data["in_book"] is True
        assert data["deviation"] is None

    def test_invalid_move_near_end_of_history_returns_422(self):
        # 28 легальных полуходов (возврат коней на место) + нелегальный ход.
        moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 7 + ["e2e5"]
        resp = client.post("/api/review/opening", json={"moves": moves, "online": False})
        assert resp.status_code == 422

    def test_invalid_move_with_non_standard_start_returns_422(self):
        start_fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        resp = client.post(
            "/api/review/opening",
            json={"moves": ["zzzz"], "start_fen": start_fen, "online": False},
        )
        assert resp.status_code == 422

    def test_invalid_move_returns_422(self):
        resp = client.post(
            "/api/review/opening",
            json={"moves": ["e2e4", "e2e4"], "online": False},
        )
        assert resp.status_code == 422

    def test_invalid_start_fen_returns_422(self):
        resp = client.post(
            "/api/review/opening",
            json={"moves": ["e2e4"], "start_fen": "не позиция", "online": False},
        )
        assert resp.status_code == 422

    def test_non_standard_start_position_disables_layer(self):
        start_fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        resp = client.post(
            "/api/review/opening",
            json={"moves": ["g1f3"], "start_fen": start_fen, "online": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert data["plies"] == []
        assert "стандартной позиции" in data["notice"]

    def test_empty_history_is_not_an_error(self):
        resp = client.post("/api/review/opening", json={"moves": [], "online": False})
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["plies"] == []
        assert data["in_book"] is True

    def test_missing_knowledge_base_is_soft_error(self, monkeypatch):
        monkeypatch.setattr(state, "knowledge_base", None)
        resp = client.post("/api/review/opening", json={"moves": ITALIAN, "online": False})
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert data["error"] == "База знаний не загружена"


class TestReviewSavedGameOpening:
    def test_requires_auth(self):
        resp = client.get("/api/review/1/opening", params={"online": False})
        assert resp.status_code == 401

    def test_returns_opening_layer_for_own_game(self):
        login = f"rev_open_{uuid.uuid4().hex[:8]}"
        user_id, headers = _register(login)

        async def _create_game() -> int:
            async with async_session_factory() as db:
                game = Game(
                    user_id=user_id,
                    white="player",
                    black="AI",
                    engine="maia3",
                    status="finished",
                    result="1-0",
                )
                db.add(game)
                await db.flush()
                board_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                for move_no, uci in enumerate(ITALIAN, start=1):
                    db.add(
                        GameMove(
                            game_id=game.id,
                            move_no=move_no,
                            fen=board_fen,
                            uci=uci,
                            san=None,
                            turn="w" if move_no % 2 else "b",
                        )
                    )
                await db.commit()
                return int(game.id)

        game_id = asyncio.run(_create_game())
        other_user_id = None
        try:
            resp = client.get(
                f"/api/review/{game_id}/opening",
                params={"online": False},
                headers=headers,
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["game_id"] == game_id
            assert data["available"] is True
            assert data["in_book"] is True
            assert data["opening"]["eco"] == "C54"

            # Чужая партия не отдаётся.
            other_login = f"rev_open_{uuid.uuid4().hex[:8]}"
            other_user_id, other_headers = _register(other_login)
            foreign = client.get(
                f"/api/review/{game_id}/opening",
                params={"online": False},
                headers=other_headers,
            )
            assert foreign.status_code == 404
        finally:
            async def _clean() -> None:
                async with async_session_factory() as db:
                    await db.execute(delete(GameMove).where(GameMove.game_id == game_id))
                    await db.execute(delete(Game).where(Game.id == game_id))
                    await db.execute(delete(User).where(User.login == login))
                    if other_user_id is not None:
                        await db.execute(delete(User).where(User.id == other_user_id))
                    await db.commit()

            asyncio.run(_clean())

    def test_pvp_participant_can_access(self):
        login_a = f"rev_pvp_{uuid.uuid4().hex[:8]}"
        login_b = f"rev_pvp_{uuid.uuid4().hex[:8]}"
        login_c = f"rev_pvp_{uuid.uuid4().hex[:8]}"
        user_a, headers_a = _register(login_a)
        user_b, _ = _register(login_b)
        user_c, headers_c = _register(login_c)

        async def _create_game() -> int:
            async with async_session_factory() as db:
                game = Game(
                    user_id=None,
                    white="Белый игрок",
                    black="Чёрный игрок",
                    engine="pvp",
                    status="finished",
                    result="1-0",
                    meta={
                        "white_user_id": user_a,
                        "black_user_id": user_b,
                        "white_name": "Белый игрок",
                        "black_name": "Чёрный игрок",
                    },
                )
                db.add(game)
                await db.flush()
                for move_no, uci in enumerate(ITALIAN, start=1):
                    db.add(
                        GameMove(
                            game_id=game.id,
                            move_no=move_no,
                            fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                            uci=uci,
                            san=None,
                            turn="w" if move_no % 2 else "b",
                        )
                    )
                await db.commit()
                return int(game.id)

        game_id = asyncio.run(_create_game())
        try:
            participant = client.get(
                f"/api/review/{game_id}/opening",
                params={"online": False},
                headers=headers_a,
            )
            assert participant.status_code == 200
            assert participant.json()["available"] is True

            stranger = client.get(
                f"/api/review/{game_id}/opening",
                params={"online": False},
                headers=headers_c,
            )
            assert stranger.status_code == 404
        finally:
            async def _clean() -> None:
                async with async_session_factory() as db:
                    await db.execute(delete(GameMove).where(GameMove.game_id == game_id))
                    await db.execute(delete(Game).where(Game.id == game_id))
                    for login in (login_a, login_b, login_c):
                        await db.execute(delete(User).where(User.login == login))
                    await db.commit()

            asyncio.run(_clean())

    def test_unknown_game_returns_404(self):
        login = f"rev_open_{uuid.uuid4().hex[:8]}"
        user_id, headers = _register(login)
        try:
            resp = client.get(
                "/api/review/99999999/opening",
                params={"online": False},
                headers=headers,
            )
            assert resp.status_code == 404
        finally:
            async def _clean() -> None:
                async with async_session_factory() as db:
                    await db.execute(delete(User).where(User.id == user_id))
                    await db.commit()

            asyncio.run(_clean())
