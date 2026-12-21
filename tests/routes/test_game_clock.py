import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

from backend.api_gateway.models import NewGameRequest
from backend.app import app

client = TestClient(app)

# --- /api/game/new ---

class TestNewGameClock:
    def test_default_has_no_clock(self):
        resp = client.post("/api/game/new", json={"player_color": "w"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["time_control"] == 0
        assert data["increment"] == 0
        assert data["clock_enabled"] is False

    def test_with_clock_returns_clock_enabled_true(self):
        resp = client.post(
            "/api/game/new",
            json={"player_color": "w", "time_control": 300, "increment": 2},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["time_control"] == 300
        assert data["increment"] == 2
        assert data["clock_enabled"] is True

    def test_negative_time_control_422(self):
        resp = client.post(
            "/api/game/new", json={"player_color": "w", "time_control": -1}
        )
        assert resp.status_code == 422

    def test_increment_without_time_control_422(self):
        resp = client.post(
            "/api/game/new", json={"player_color": "w", "time_control": 0, "increment": 5}
        )
        assert resp.status_code == 422

    def test_increment_too_big_422(self):
        resp = client.post(
            "/api/game/new",
            json={"player_color": "w", "time_control": 300, "increment": 61},
        )
        assert resp.status_code == 422

    def test_time_control_too_big_422(self):
        resp = client.post(
            "/api/game/new",
            json={"player_color": "w", "time_control": 10801},
        )
        assert resp.status_code == 422

# --- FinishGameRequest ---

class TestFinishGameRequestClock:
    def test_accepts_timeout_status(self):
        req = NewGameRequest(player_color="w")
        from backend.api_gateway.models import FinishGameRequest
        fr = FinishGameRequest(moves=["e2e4"], status="timeout", player_color="w")
        assert fr.status == "timeout"

# --- _verified_maia_loss ---

class TestVerifiedMaiaLossTimeout:
    def _req(self, moves, result, status):
        from backend.api_gateway.models import FinishGameRequest
        return FinishGameRequest(
            moves=moves, engine="maia3", elo=1100, player_color="w",
            result=result, status=status,
        )

    def test_timeout_legal_replay_true(self):
        from backend.api_gateway.routes.game import _verified_maia_loss
        req = self._req(["e2e4", "e7e5"], "0-1", "timeout")
        assert _verified_maia_loss(req) is True

    def test_timeout_illegal_replay_false(self):
        from backend.api_gateway.routes.game import _verified_maia_loss
        req = self._req(["e2e4", "e7e6", "a1a2"], "0-1", "timeout")
        assert _verified_maia_loss(req) is False

    def test_timeout_no_player_moves_false(self):
        from backend.api_gateway.routes.game import _verified_maia_loss
        req = self._req(["e2e4"], "1-0", "timeout")
        assert _verified_maia_loss(req) is False

    def test_timeout_win_is_not_loss(self):
        from backend.api_gateway.routes.game import _verified_maia_loss
        req = self._req(["e2e4", "e7e5"], "1-0", "timeout")
        assert _verified_maia_loss(req) is False

# --- finish_game awarding maia_game coins on timeout win ---

class TestFinishGameTimeoutCoins:
    @pytest.mark.asyncio
    async def test_timeout_win_gives_no_maia_game_coins(self):
        import backend.api_gateway.routes.game as game_routes
        from backend.api_gateway.models import FinishGameRequest

        tasks = BackgroundTasks()
        # Белые (игрок) выигрывают по таймауту: result=1-0, status=timeout.
        # Маршрут асинхронный (в нём же считается подсказки), поэтому
        # вызываем его через await, иначе получаем корутину.
        req = FinishGameRequest(
            moves=["e2e4", "e7e5"], engine="maia3", elo=1100,
            player_color="w", result="1-0", status="timeout",
        )
        resp = await game_routes.finish_game(
            req, background_tasks=tasks, user=None, db=None,
        )
        assert resp["gigacoins_earned"] == 0
