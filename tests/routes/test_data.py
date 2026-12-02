"""Тесты endpoint'ов данных: /api/save-move-to-dataset, /api/parse-pgn-text, /api/parse-pgn."""

from unittest.mock import patch
import asyncio
import io
import json
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.dataset_move import DatasetMove
from backend.models.user import User

client = TestClient(app)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
SAMPLE_PGN = (
    '1. e4 e5 2. Nf3 Nc6 3. Bb5 a6\n'
    '4. Ba4 Nf6 5. O-O Be7 6. Re1 b5\n'
    '7. Bb3 d6 8. c3 O-O'
)

PASSWORD = "Sup3rSecret!"


@pytest.fixture()
def cleanup():
    """Трекает логины и удаляет пользователей после теста."""

    logins: list[str] = []

    def track(login: str) -> str:
        logins.append(login)
        return login

    yield track

    async def _clean():
        if not logins:
            return
        async with async_session_factory() as db:
            await db.execute(delete(User).where(User.login.in_(logins)))
            await db.commit()

    asyncio.run(_clean())


@pytest.fixture()
def auth_headers(cleanup):
    """Регистрирует пользователя и возвращает заголовок Authorization."""

    login = cleanup(f"data_{uuid.uuid4().hex[:8]}")
    body = client.post(
        "/api/auth/register", json={"login": login, "password": PASSWORD}
    ).json()
    assert body.get("access_token"), body
    return {"Authorization": f"Bearer {body['access_token']}"}


# --- /api/save-move-to-dataset ---

class TestSaveMoveToDataset:
    def test_without_stockfish(self, auth_headers):
        with patch("backend.api_gateway.routes.data.ensure_stockfish", return_value=None):
            resp = client.post("/api/save-move-to-dataset", json={
                "fen": START_FEN, "move": "e2e4", "user_id": 999, "game_id": "g1"
            }, headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("error") == "Stockfish не загружен"

    def test_invalid_fen(self, auth_headers):
        resp = client.post("/api/save-move-to-dataset", json={
            "fen": "bad", "move": "e2e4"
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_empty_move(self, auth_headers):
        resp = client.post("/api/save-move-to-dataset", json={
            "fen": START_FEN, "move": ""
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_invalid_move_for_fen(self, auth_headers):
        """Нелегальный на позиции ход отклоняется (422)."""
        resp = client.post("/api/save-move-to-dataset", json={
            "fen": START_FEN, "move": "e7e5"
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_position_after_the_move_is_rejected(self, auth_headers):
        """FEN после хода вместо позиции до него - 422.

        Фронтенд раньше присылал именно такой FEN, и каждый ход игрока
        получал 422, а датасет не пополнялся. Тест фиксирует, что
        сервер ждёт позицию до хода и не молчит про несовпадение.
        """
        after = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        resp = client.post("/api/save-move-to-dataset", json={
            "fen": after, "move": "e2e4"
        }, headers=auth_headers)
        assert resp.status_code == 422

    def test_promotion_without_piece_is_completed(self, auth_headers):
        """Ход-превращение без фигуры (e7e8) сохраняется как e7e8q."""
        promotion_fen = "8/4P3/8/8/8/8/8/K6k w - - 0 1"
        game_id = f"g_{uuid.uuid4().hex[:8]}"
        fake = ("e7e8q", {"type": "cp", "value": 900})
        try:
            with patch(
                "backend.api_gateway.routes.data._analyse_move_with_stockfish",
                return_value=fake,
            ):
                resp = client.post("/api/save-move-to-dataset", json={
                    "fen": promotion_fen, "move": "e7e8", "game_id": game_id
                }, headers=auth_headers)
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["status"] == "saved"
            assert data["data"]["user_move"] == "e7e8q"
        finally:
            async def _purge():
                async with async_session_factory() as db:
                    await db.execute(
                        delete(DatasetMove).where(DatasetMove.game_id == game_id)
                    )
                    await db.commit()

            asyncio.run(_purge())

    def test_client_user_id_ignored(self, cleanup):
        """IDOR: переданный user_id игнорируется, берётся id из токена."""
        login = cleanup(f"data_{uuid.uuid4().hex[:8]}")
        access = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        ).json()["access_token"]
        game_id = f"g_{uuid.uuid4().hex[:8]}"
        fake = ("e2e4", {"type": "cp", "value": 30})
        try:
            with patch("backend.api_gateway.routes.data._analyse_move_with_stockfish", return_value=fake):
                resp = client.post("/api/save-move-to-dataset", json={
                    "fen": START_FEN, "move": "e2e4", "user_id": 99999, "game_id": game_id
                }, headers={"Authorization": f"Bearer {access}"})
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["status"] == "saved"
            assert data["data"]["user_id"] != 99999
        finally:
            async def _purge():
                async with async_session_factory() as db:
                    await db.execute(delete(DatasetMove).where(DatasetMove.game_id == game_id))
                    await db.commit()

            asyncio.run(_purge())

    def test_default_ids(self, auth_headers):
        resp = client.post("/api/save-move-to-dataset", json={
            "fen": START_FEN, "move": "e2e4"
        }, headers=auth_headers)
        assert resp.status_code == 200


# --- /api/parse-pgn-text ---

class TestParsePgnText:
    def test_valid_pgn(self):
        resp = client.post("/api/parse-pgn-text", json={"pgn": SAMPLE_PGN})
        assert resp.status_code == 200
        data = resp.json()
        assert data["games_count"] == 1
        game = data["games"][0]
        assert "white" in game
        assert "black" in game
        assert len(game["moves"]) > 0
        assert game["moves"][0]["move"] == "start"
        assert game["moves"][-1]["move"] == "end"

    def test_garbage_pgn(self):
        resp = client.post("/api/parse-pgn-text", json={"pgn": "this is not pgn"})
        assert resp.status_code == 200
        data = resp.json()
        # python-chess парсит любой текст как партию без ходов (имена ?)
        assert data["games_count"] == 1
        assert data["games"][0]["white"] == "?"

    def test_empty_pgn(self):
        resp = client.post("/api/parse-pgn-text", json={"pgn": ""})
        assert resp.status_code == 422

    def test_whitespace_only(self):
        resp = client.post("/api/parse-pgn-text", json={"pgn": "   "})
        assert resp.status_code == 422


# --- /api/parse-pgn ---

class TestParsePgn:
    def test_valid_pgn_file(self, auth_headers):
        resp = client.post(
            "/api/parse-pgn",
            files={"file": ("game.pgn", SAMPLE_PGN, "text/plain")},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["games_count"] >= 1
        assert len(data["games"]) > 0
        assert data["games"][0]["moves"][0]["move"] == "start"

    def test_empty_file_is_rejected(self, auth_headers):
        resp = client.post(
            "/api/parse-pgn",
            files={"file": ("empty.pgn", "", "text/plain")},
            headers=auth_headers,
        )
        # stream_upload_to_temp отклоняет пустое тело до разбора PGN.
        assert resp.status_code == 400
        assert "Пустой" in resp.json()["detail"]

    def test_no_file(self, auth_headers):
        resp = client.post("/api/parse-pgn", headers=auth_headers)
        assert resp.status_code == 422
