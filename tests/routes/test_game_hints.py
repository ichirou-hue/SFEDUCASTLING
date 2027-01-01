"""Серверный учёт подсказок: /api/compare-moves и /api/game/finish.

Подсказка - запрос сравнения ходов на позиции партии. Считается только
на сервере; партия с числом подсказок больше лимита считается assisted
и не приносит монет за игру с Maia3.
"""

from tests.registration_data import register_and_login
import asyncio
import uuid
from datetime import date

import chess
import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

import backend.api_gateway.routes.game as game_routes
from backend.api_gateway.models import FinishGameRequest
from backend.app import app
from backend.db.session import async_session_factory
from backend.models.game import Game, GameMove
from backend.models.game_mistake import GameMistake
from backend.models.user_achievement import UserAchievement
from backend.models.game_hint import HINT_LIMIT, GameHint
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.user import User
from backend.models.user_activity_day import UserActivityDay
from backend.services import game_recorder

client = TestClient(app)

PASSWORD = "Sup3rSecret!"

# Мат в 7 ходов белыми: 1.e4 e5 2.Nf3 Nc6 3.Bc4 d6 4.Nc3 Bg4 5.Nxe5 Bxd1
# 6.Bxf7+ Ke7 7.Nd5#. Позиции перед ходами белых годятся для подсказок,
# а результат проверяется сервером по реплею (1-0, мат).
WIN_LINE = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "d7d6",
    "b1c3", "c8g4", "f3e5", "g4d1", "c4f7", "e8e7", "c3d5",
]


def _player_fens(moves: list[str], count: int) -> list[str]:
    """FEN-ключи первых ``count`` позиций перед ходами белых."""
    board = chess.Board()
    fens: list[str] = []
    for token in moves:
        if board.turn == chess.WHITE and len(fens) < count:
            fens.append(board.fen())
        board.push_uci(token)
    return fens


def _register(login: str) -> tuple[int, dict[str, str]]:
    body = register_and_login(client, {"login": login, "password": PASSWORD, "elo": 1000}).json()
    assert body.get("access_token"), body
    return int(body["user"]["id"]), {"Authorization": f"Bearer {body['access_token']}"}


@pytest.fixture()
def user_account():
    """Регистрирует пользователя и удаляет его данные после теста."""
    login = f"hint_{uuid.uuid4().hex[:8]}"
    user_id, headers = _register(login)

    yield user_id, headers

    async def _clean():
        async with async_session_factory() as db:
            # SQLite в тестах не включает PRAGMA foreign_keys, поэтому
            # связанные строки удаляем явно, а не надеемся на каскад.
            game_ids = select(Game.id).where(Game.user_id == user_id)
            await db.execute(delete(UserAchievement).where(UserAchievement.user_id == user_id))
            await db.execute(delete(GameMistake).where(GameMistake.user_id == user_id))
            await db.execute(delete(GameMove).where(GameMove.game_id.in_(game_ids)))
            await db.execute(delete(GameHint).where(GameHint.user_id == user_id))
            await db.execute(delete(Game).where(Game.user_id == user_id))
            await db.execute(delete(GigacoinEvent).where(GigacoinEvent.user_id == user_id))
            await db.execute(delete(UserActivityDay).where(UserActivityDay.user_id == user_id))
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()

    asyncio.run(_clean())


@pytest.fixture(autouse=True)
def no_engines(monkeypatch):
    """Сравнение ходов без настоящих движков: важна только запись подсказки."""
    monkeypatch.setattr(game_routes, "_stockfish_move", lambda *_a, **_k: None)
    monkeypatch.setattr(game_routes, "_maia3_move", lambda *_a, **_k: None)


@pytest.fixture()
def captured_record(monkeypatch):
    """Не запускает фоновый record_game, но запоминает его аргументы."""
    captured: list[dict] = []

    def fake_record_game(**kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(game_routes, "record_game", fake_record_game)
    return captured


def _ask_hint(
    fen: str,
    game_uid: str | None,
    headers: dict[str, str],
    moves: list[str] | None = None,
) -> dict:
    """Запрос подсказки на позиции с историей ходов партии."""
    payload: dict = {"fen": fen, "elo": 1100, "moves": moves or []}
    if game_uid is not None:
        payload["game_uid"] = game_uid
    resp = client.post("/api/compare-moves", json=payload, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _hint_states(moves: list[str], count: int) -> list[tuple[str, list[str]]]:
    """Первые ``count`` состояний партии перед ходами белых: (fen, история)."""
    board = chess.Board()
    states: list[tuple[str, list[str]]] = []
    history: list[str] = []
    for token in moves:
        if board.turn == chess.WHITE and len(states) < count:
            states.append((board.fen(), list(history)))
        board.push_uci(token)
        history.append(token)
    return states


def _gigacoin_amounts(user_id: int) -> dict[str, int]:
    async def _load():
        async with async_session_factory() as db:
            rows = await db.scalars(
                select(GigacoinEvent).where(GigacoinEvent.user_id == user_id)
            )
            return {row.reason: int(row.amount) for row in rows}

    return asyncio.run(_load())


def _store_win(monkeypatch, user_id: int, hints_used: int) -> None:
    """Сохраняет проверяемую партию-мат белыми без запуска Stockfish."""
    def fake_classify(moves: list[str]) -> list[dict]:
        return [{
            "fen": "fen",
            "uci": uci, "san": None, "turn": "w",
            "classification": None, "ev_before": None, "ev_after": None,
            "mate": None, "diff_cp": None,
        } for uci in moves]

    monkeypatch.setattr(game_recorder, "_classify_game", fake_classify)
    asyncio.run(game_recorder.record_game(
        moves=WIN_LINE,
        user_id=user_id,
        elo=1100,
        engine="maia3",
        result="1-0",
        status="checkmate",
        hints_used=hints_used,
    ))


def _finish(moves: list[str], game_uid: str | None, headers: dict[str, str]) -> dict:
    payload: dict = {
        "moves": moves,
        "elo": 1100,
        "engine": "maia3",
        "result": "1-0",
        "status": "checkmate",
        "player_color": "w",
    }
    if game_uid is not None:
        payload["game_uid"] = game_uid
    resp = client.post("/api/game/finish", json=payload, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestCompareMovesHints:
    def test_anonymous_request_has_no_hint_counter(self):
        data = _ask_hint(_player_fens(WIN_LINE, 1)[0], "anonGame", {})
        assert data["hints_used"] is None
        assert data["hint_limit"] == HINT_LIMIT

    def test_repeated_state_is_counted_once(self, user_account):
        _user_id, headers = user_account
        fen, moves = _hint_states(WIN_LINE, 1)[0]

        first = _ask_hint(fen, "repeatGame", headers, moves)
        second = _ask_hint(fen, "repeatGame", headers, moves)

        assert first["hints_used"] == 1
        assert second["hints_used"] == 1
        assert first["hint_limit"] == HINT_LIMIT

    def test_same_opening_in_another_game_gets_its_own_counter(self, user_account, captured_record):
        _, headers = user_account
        fen, moves = _hint_states(WIN_LINE, 1)[0]
        assert _ask_hint(fen, "first", headers, moves)["hints_used"] == 1
        assert _finish(WIN_LINE, "first", headers)["hints_used"] == 1
        assert _ask_hint(fen, "second", headers, moves)["hints_used"] == 1

    def test_hint_counter_grows_with_new_states(self, user_account):
        _user_id, headers = user_account
        counters = [
            _ask_hint(fen, "growingGame", headers, moves)["hints_used"]
            for fen, moves in _hint_states(WIN_LINE, 4)
        ]
        assert counters == [1, 2, 3, 4]

    def test_invalid_game_uid_is_rejected(self, user_account):
        _user_id, headers = user_account
        resp = client.post(
            "/api/compare-moves",
            json={"fen": _player_fens(WIN_LINE, 1)[0], "game_uid": "bad uid!/../"},
            headers=headers,
        )
        assert resp.status_code == 422


class TestFinishHints:
    def test_too_many_hints_blocks_maia_coins(self, user_account, captured_record):
        user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, HINT_LIMIT + 1):
            _ask_hint(fen, "assistedGame", headers, moves)

        data = _finish(WIN_LINE, "assistedGame", headers)

        assert data["hints_used"] == HINT_LIMIT + 1
        assert data["assisted"] is True
        assert captured_record[0]["hints_used"] == HINT_LIMIT + 1
        amounts = _gigacoin_amounts(user_id)
        assert "game_activity" in amounts
        assert "maia_game" not in amounts
        assert data["achievements"] == []

    def test_hints_within_limit_keep_maia_coins(self, user_account, captured_record):
        user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, HINT_LIMIT):
            _ask_hint(fen, "fairGame", headers, moves)

        data = _finish(WIN_LINE, "fairGame", headers)

        assert data["hints_used"] == HINT_LIMIT
        assert data["assisted"] is False
        assert captured_record[0]["hints_used"] == HINT_LIMIT
        assert _gigacoin_amounts(user_id)["maia_game"] > 0

    def test_first_mate_awards_once_and_appears_in_catalog(self, user_account, captured_record):
        _, headers = user_account
        first = _finish(WIN_LINE, "firstMate", headers)
        assert {item["code"]: item["reward"] for item in first["achievements"]} == {
            "first_game": 10, "first_mate": 25,
        }
        assert _finish(WIN_LINE, "firstMate", headers)["achievements"] == []
        catalog = client.get("/api/game/achievements", headers=headers).json()["achievements"]
        assert {item["code"] for item in catalog if item["unlocked"]} == {"first_game", "first_mate"}

    def test_same_game_uid_hints_are_counted(self, user_account):
        _user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, 3):
            _ask_hint(fen, "uidA", headers, moves)

        data = _finish(WIN_LINE, "uidA", headers)

        assert data["hints_used"] == 3
        assert data["assisted"] is False

    def test_changed_game_uid_does_not_hide_hints(self, user_account):
        _user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, 4):
            _ask_hint(fen, "uidA", headers, moves)

        # Клиент сменил идентификатор: подсказки находятся по незасчитанным
        # строкам, чьи позиции встречаются в партии.
        by_other_uid = _finish(WIN_LINE, "uidB", headers)

        assert by_other_uid["hints_used"] == 4
        assert by_other_uid["assisted"] is True

    def test_unconsumed_hints_survive_a_missing_game_uid(self, user_account, captured_record):
        _user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, 4):
            _ask_hint(fen, "uidA", headers, moves)

        data = _finish(WIN_LINE, None, headers)

        assert data["hints_used"] == 4
        assert data["assisted"] is True
        # В фоновую запись уходят именно найденные префиксы партии:
        # по ним подсказки засчитываются и помечаются отпечатком.
        assert captured_record[0]["finish_ref"]

    def test_anonymous_finish_reports_no_hints(self):
        tasks = BackgroundTasks()
        response = asyncio.run(game_routes.finish_game(
            FinishGameRequest(moves=WIN_LINE, elo=1100, result="1-0", status="checkmate"),
            background_tasks=tasks, user=None, db=None,
        ))
        assert response["hints_used"] == 0
        assert response["assisted"] is False


class TestHintConsumption:
    def test_finish_marks_hints_consumed(self, user_account, monkeypatch):
        """Подсказки засчитываются сразу при завершении партии.

        Если отложить это в фоновую запись, повторная отправка той же
        партии успела бы забрать подсказки себе и обнулить счётчик.
        """
        user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, 2):
            _ask_hint(fen, "consumeGame", headers, moves)

        monkeypatch.setattr(game_routes, "record_game", lambda **kwargs: None)

        data = _finish(WIN_LINE, "consumeGame", headers)
        assert data["hints_used"] == 2

        async def _load():
            async with async_session_factory() as db:
                return list(await db.scalars(
                    select(GameHint).where(GameHint.user_id == user_id)
                ))

        hints = asyncio.run(_load())
        assert len(hints) == 2
        assert all(hint.consumed_ref for hint in hints)
        # Отпечаток один на партию: две подсказки относятся к одной игре.
        assert len({hint.consumed_ref for hint in hints}) == 1


class TestGateBypass:
    """Обходы гейта, найденные на ревью, не должны проходить."""

    def test_retry_before_background_record_does_not_unlock_reward(self, user_account, captured_record):
        _, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, HINT_LIMIT + 1):
            _ask_hint(fen, "pending", headers, moves)
        for _ in range(2):
            data = _finish(WIN_LINE, "pending", headers)
            assert data["assisted"] is True
            assert data["gigacoins_earned"] == 0

    def test_repeated_finish_keeps_hints_and_coins(self, user_account, monkeypatch):
        """Повторная отправка той же партии не обнуляет подсказки."""
        user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, HINT_LIMIT + 1):
            _ask_hint(fen, "bypassGame", headers, moves)

        # Партия сохраняется по-настоящему: именно её отпечаток закрывает
        # повторное начисление. Классификация ходов не нужна.
        monkeypatch.setattr(game_recorder, "_classify_game", lambda *_a, **_k: [])

        first = _finish(WIN_LINE, "bypassGame", headers)
        second = _finish(WIN_LINE, "bypassGame", headers)

        assert first["hints_used"] == HINT_LIMIT + 1
        assert first["assisted"] is True
        # Вторая отправка видит уже засчитанные подсказки, а не ноль.
        assert second["hints_used"] == HINT_LIMIT + 1
        assert second["assisted"] is True
        assert second["gigacoins_earned"] == 0
        amounts = _gigacoin_amounts(user_id)
        assert amounts.get("maia_game", 0) == 0

    def test_abandoned_game_hints_do_not_flag_the_next_one(
        self, user_account, monkeypatch,
    ):
        """Подсказки брошенной партии не портят следующую честную."""
        _user_id, headers = user_account
        for fen, moves in _hint_states(WIN_LINE, HINT_LIMIT + 1):
            _ask_hint(fen, "abandonedGame", headers, moves)

        # Первую партию бросили: её завершение не отправлялось, но
        # подсказки не должны достаться следующей партии.
        monkeypatch.setattr(game_routes, "record_game", lambda **kwargs: None)

        async def _expire():
            async with async_session_factory() as db:
                rows = list(await db.scalars(
                    select(GameHint).where(GameHint.game_uid == "abandonedGame")
                ))
                for row in rows:
                    row.created_at = date(2020, 1, 1)
                await db.commit()

        asyncio.run(_expire())

        clean = _finish(WIN_LINE, "freshGame", headers)
        assert clean["hints_used"] == 0
        assert clean["assisted"] is False

    def test_fake_castling_field_does_not_hide_hints(self, user_account, monkeypatch):
        """Подделка FEN не обходит учёт: ключ - история ходов."""
        _user_id, headers = user_account
        fen, moves = _hint_states(WIN_LINE, 1)[0]
        # Та же позиция, но без поля рокировки: FEN присылает клиент.
        tampered = " ".join([fen.split()[0], fen.split()[1], "-", "-", "0", "1"])
        _ask_hint(tampered, "fakeFenGame", headers, moves)

        monkeypatch.setattr(game_routes, "record_game", lambda **kwargs: None)

        data = _finish(WIN_LINE, "fakeFenGame", headers)
        assert data["hints_used"] == 1


class TestAchievementGate:
    """Уровень Maia подтверждает только партия в пределах лимита подсказок."""

    def test_assisted_checkmate_win_gives_no_level(self, user_account, monkeypatch):
        user_id, headers = user_account
        _store_win(monkeypatch, user_id, hints_used=HINT_LIMIT + 1)

        resp = client.get("/api/game/maia-achievements", headers=headers)

        assert resp.status_code == 200
        assert 1100 not in resp.json()["levels"]

    def test_clean_checkmate_win_gives_level(self, user_account, monkeypatch):
        user_id, headers = user_account
        _store_win(monkeypatch, user_id, hints_used=HINT_LIMIT)

        resp = client.get("/api/game/maia-achievements", headers=headers)

        assert resp.status_code == 200
        assert 1100 in resp.json()["levels"]
