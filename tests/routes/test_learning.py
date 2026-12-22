"""Тесты обучающих endpoint'ов: /api/learning/level-test/*, /api/learning/puzzle/check."""

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from sqlalchemy import delete, select

from backend.app import app
from backend.db.session import async_session_factory
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.level_test import LevelTest
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user import User
from backend.models.user_activity_day import UserActivityDay
from backend.models.user_cosmetic import UserCosmetic
from backend.models.user_chess_account import (
    ChessAccountVerification,
    UserChessAccount,
    VERIFICATION_VERIFIED,
)
from backend.services.assessment import SELF_REPORT_CAP, rating_group_for
from backend.services.local_time import local_today

client = TestClient(app)

NO_STOCKFISH = patch("backend.api_gateway.state.ensure_stockfish", return_value=None)

NEW_PUZZLES = {
    "puzzles": [
        # корзина 500-900 (уровень 1)
        {"id": "a1", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 600, "themes": ["mate", "mateIn2"]},
        {"id": "a2", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 700, "themes": ["mate", "mateIn2"]},
        {"id": "a3", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 800, "themes": ["mate", "mateIn2"]},
        {"id": "a4", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 850, "themes": ["fork"]},
        {"id": "a5", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 890, "themes": ["fork"]},
        # корзина 900-1300 (уровень 2)
        {"id": "b1", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 950, "themes": ["fork"]},
        {"id": "b2", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 1050, "themes": ["fork"]},
        {"id": "b3", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 1150, "themes": ["pin"]},
        {"id": "b4", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8 a8a7 b8b7 a7a8 b7b1", "rating": 1250, "themes": ["pin"]},
        {"id": "b5", "fen": "k7/8/8/8/8/8/8/1R4K1 w - - 0 1", "moves": "b1b8", "rating": 1290, "themes": ["hangingPiece"]},
    ]
}

MATCH_ANCHOR = "backend.api_gateway.state.puzzle_base"
PASSWORD = "Sup3rSecret!"

# Валидная позиция и решение для проверки отбора по рейтингу.
RATING_FEN = "k7/8/8/8/8/8/8/1R4K1 w - - 0 1"
RATING_MOVES = "b1b8 a8a7 b8b7 a7a8 b7b1"
RATING_PUZZLES = {
    "puzzles": [
        # группа 1 (0-999)
        {"id": "low1", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 500, "themes": ["fork"]},
        {"id": "low2", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 900, "themes": ["fork"]},
        # группа 2 (1000-1499) - своя для рейтинга 1200
        {"id": "mid1", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1200, "themes": ["pin"]},
        {"id": "mid2", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1350, "themes": ["pin"]},
        {"id": "mid3", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1400, "themes": ["fork"]},
        # группа 3 (1500-1899) - соседняя, но выше потолка 1200+200=1400
        {"id": "high1", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1600, "themes": ["sacrifice"]},
        {"id": "high2", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1800, "themes": ["sacrifice"]},
        # группа 4 (1900+) - отсекается и диапазоном, и потолком
        {"id": "top1", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 2100, "themes": ["sacrifice"]},
    ]
}

# Пазлы модуля «Фигуры» (pieces): тема rookEndgame входит в этот модуль,
# поэтому они проходят проверку темы курса.
TOPIC_PUZZLES = {
    "puzzles": [
        {"id": "rook_low", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 500, "themes": ["rookEndgame"]},
        {"id": "rook_mid", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1200, "themes": ["rookEndgame"]},
        {"id": "rook_high", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1600, "themes": ["rookEndgame"]},
        {"id": "rook_top", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 2100, "themes": ["rookEndgame"]},
    ]
}

# Пробный режим до анкеты: пять задач с рейтингом до 700 и две выше границы.
PREVIEW_PUZZLES = {
    "puzzles": [
        {"id": "p1", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 400, "themes": ["fork"]},
        {"id": "p2", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 500, "themes": ["fork"]},
        {"id": "p3", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 600, "themes": ["fork"]},
        {"id": "p4", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 650, "themes": ["fork"]},
        {"id": "p5", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 700, "themes": ["fork"]},
        {"id": "p_high1", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1200, "themes": ["fork"]},
        {"id": "p_high2", "fen": RATING_FEN, "moves": RATING_MOVES, "rating": 1500, "themes": ["fork"]},
    ]
}


def _level_test_pool() -> dict:
    """20 задач: ровно столько, сколько нужно входному тесту.

    Раскладка повторяет GROUP_ALLOCATION для стартовой оценки 800
    (12 задач первой группы, 5 второй, 2 третьей, 1 четвёртой), поэтому
    набор заполняется целиком и без fallback.
    """
    puzzles: list[dict] = []
    plan = [(1, 12), (2, 5), (3, 2), (4, 1)]
    bounds = {1: (500, 999), 2: (1000, 1499), 3: (1500, 1899), 4: (1900, 2000)}
    for group, count in plan:
        low, high = bounds[group]
        step = max(1, (high - low) // max(1, count))
        for index in range(count):
            puzzles.append(
                {
                    "id": f"lt{group}_{index}",
                    "fen": RATING_FEN,
                    "moves": RATING_MOVES,
                    "rating": min(high, low + index * step),
                    "themes": ["fork"],
                }
            )
    return {"puzzles": puzzles}


LEVEL_TEST_PUZZLES = _level_test_pool()

# Минимальная валидная анкета Q1-Q8: без неё /level-test/start отвечает 409.
ONBOARDING = {
    "q1": "sometimes",
    "q3": ["family", "online_rating"],
    "q4": "lt1",
    "q5": ["puzzles", "games", "lessons"],
    "q6": "stuck",
    "q7": "age10_16",
    "q8": "internet",
}


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def cleanup():
    """Удаляет созданных в тесте пользователей вместе с их level-test'ами."""
    logins: list[str] = []

    def track(login: str) -> str:
        logins.append(login)
        return login

    yield track

    async def _clean():
        if not logins:
            return
        async with async_session_factory() as db:
            user_ids = list(
                (
                    await db.scalars(select(User.id).where(User.login.in_(logins)))
                ).all()
            )
            if user_ids:
                # Explicitly clear user-owned rows so the fixture stays isolated
                # on SQLite, where foreign-key cascades are disabled by default.
                await db.execute(delete(GigacoinEvent).where(GigacoinEvent.user_id.in_(user_ids)))
                await db.execute(delete(UserCosmetic).where(UserCosmetic.user_id.in_(user_ids)))
                await db.execute(delete(UserActivityDay).where(UserActivityDay.user_id.in_(user_ids)))
                await db.execute(
                    delete(ChessAccountVerification).where(
                        ChessAccountVerification.user_id.in_(user_ids)
                    )
                )
                await db.execute(
                    delete(LevelTest).where(LevelTest.user_id.in_(user_ids))
                )
                await db.execute(
                    delete(PuzzleAttempt).where(
                        PuzzleAttempt.user_id.in_(user_ids)
                    )
                )
                await db.execute(
                    delete(UserChessAccount).where(
                        UserChessAccount.user_id.in_(user_ids)
                    )
                )
            await db.execute(delete(User).where(User.login.in_(logins)))
            await db.commit()

    asyncio.run(_clean())


def _authed_user(cleanup) -> str:
    """Регистрирует пользователя и проходит анкету - условие /level-test/start."""
    login = cleanup(f"lvltest_{uuid.uuid4().hex[:8]}")
    r = client.post(
        "/api/auth/register", json={"login": login, "password": PASSWORD}
    )
    assert r.status_code == 201, r.text
    token = r.json()["access_token"]
    r = client.post(
        "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
    )
    assert r.status_code == 200, r.text
    return token


def _authed_user_with_rating(cleanup, rating: int, *, earned=True) -> str:
    """У существующего игрока есть игровой рейтинг и привязанный профиль."""
    login = cleanup(f"lvlrated_{uuid.uuid4().hex[:8]}")
    r = client.post(
        "/api/auth/register", json={"login": login, "password": PASSWORD}
    )
    assert r.status_code == 201, r.text
    token = r.json()["access_token"]
    user_id = r.json()["user"]["id"]

    async def _link():
        async with async_session_factory() as db:
            player = await db.get(User, user_id)
            if earned:
                player.elo = rating
                player.skill_band = rating_group_for(rating)["id"]
            db.add(
                UserChessAccount(
                    user_id=user_id,
                    platform="lichess",
                    username="rated",
                    rating_type="blitz",
                    rating=rating,
                    rating_scale="lichess_blitz",
                    games=200,
                    rating_usable=True,
                    verified=True,
                    verification_status=VERIFICATION_VERIFIED,
                )
            )
            await db.commit()

    asyncio.run(_link())
    r = client.post(
        "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
    )
    assert r.status_code == 200, r.text
    return token


def _registered_user(cleanup) -> tuple[str, int]:
    """Регистрирует пользователя, но НЕ проходит анкету (пробный режим)."""
    login = cleanup(f"lvlnonboard_{uuid.uuid4().hex[:8]}")
    r = client.post(
        "/api/auth/register", json={"login": login, "password": PASSWORD}
    )
    assert r.status_code == 201, r.text
    body = r.json()
    return body["access_token"], body["user"]["id"]


def _add_puzzle_attempts(
    user_id: int,
    puzzle_ids: list[str],
    *,
    days_ago: int = 0,
    correct: bool = True,
) -> None:
    async def _run() -> None:
        async with async_session_factory() as db:
            created_at = None
            if days_ago:
                # naive-UTC «сейчас» - так же, как пишет приложение
                # (created_at - timestamp без tz, серверный CURRENT_TIMESTAMP).
                # Считаем в Python, а не SQL: CAST(CURRENT_TIMESTAMP AS DATETIME)
                # в SQLite даёт 0 (NUMERIC-аффинитет), и драйвер падает.
                created_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(
                    days=days_ago
                )
            for pid in puzzle_ids:
                values: dict = {
                "user_id": user_id,
                "puzzle_id": pid,
                "correct": correct,
            }
                if created_at is not None:
                    values["created_at"] = created_at
                db.add(PuzzleAttempt(**values))
            await db.commit()

    asyncio.run(_run())


def _start_test(token: str) -> tuple[int, list[str]]:
    with patch(MATCH_ANCHOR, NEW_PUZZLES):
        resp = client.post("/api/learning/level-test/start", headers=_headers(token))
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return data["test_id"], [q["id"] for q in data["questions"]]


class TestGigaCoinLearningRewards:
    def test_puzzle_reward_is_added_once(self, cleanup):
        token, _ = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            first = client.post(
                "/api/learning/puzzle/attempt",
                json={"puzzle_id": "b5", "correct": True, "player_moves": ["b1b8"]},
                headers=_headers(token),
            )
            second = client.post(
                "/api/learning/puzzle/attempt",
                json={"puzzle_id": "b5", "correct": True, "player_moves": ["b1b8"]},
                headers=_headers(token),
            )
        assert first.status_code == second.status_code == 200
        assert first.json()["gigacoins_earned"] == 2  # rating 1290
        assert first.json()["gigacoins_balance"] == 2
        assert second.json()["gigacoins_earned"] == 0
        assert second.json()["gigacoins_balance"] == 2

    def test_onboarding_rewards_once_even_when_resubmitted(self, cleanup):
        token, _ = _registered_user(cleanup)
        first = client.post(
            "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
        )
        second = client.post(
            "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
        )
        assert first.status_code == second.status_code == 200
        assert first.json()["gigacoins_earned"] == 5
        assert first.json()["gigacoins_balance"] == 5
        assert second.json()["gigacoins_earned"] == 0
        assert second.json()["gigacoins_balance"] == 5

    def test_initial_level_test_rewards_once(self, cleanup):
        token, _ = _registered_user(cleanup)
        onboarding = client.post(
            "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
        )
        assert onboarding.status_code == 200

        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            test_id, question_ids = _start_test(token)
            payload = {
                "test_id": test_id,
                "answers": [
                    {"puzzle_id": puzzle_id, "correct": False}
                    for puzzle_id in question_ids
                ],
            }
            first = client.post(
                "/api/learning/level-test/submit",
                json=payload,
                headers=_headers(token),
            )
            second = client.post(
                "/api/learning/level-test/submit",
                json=payload,
                headers=_headers(token),
            )
        assert first.status_code == second.status_code == 200
        assert first.json()["gigacoins_earned"] == 10
        assert first.json()["gigacoins_balance"] == 15
        assert second.json()["gigacoins_earned"] == 0
        assert second.json()["gigacoins_balance"] == 15


class TestPuzzleStreakWithHint:
    """Решение пазла с подсказкой сбрасывает серию (стрик) в 0."""

    def test_hint_solve_resets_streak(self, cleanup):
        token, _ = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            # Без подсказки: первый пазл поднимает серию до 1.
            first = client.post(
                "/api/learning/puzzle/attempt",
                json={
                    "puzzle_id": "a1",
                    "correct": True,
                    "player_moves": ["b1b8", "b8b7", "b7b1"],
                },
                headers=_headers(token),
            )
            assert first.status_code == 200, first.text
            assert first.json()["puzzle_streak"] == 1

            # С подсказкой: задача засчитана как решённая, но серия обнуляется,
            # а GigaCoin не начисляется - награда только за самостоятельный ответ.
            hinted = client.post(
                "/api/learning/puzzle/attempt",
                json={
                    "puzzle_id": "a2",
                    "correct": True,
                    "player_moves": ["b1b8", "b8b7", "b7b1"],
                    "used_hint": True,
                },
                headers=_headers(token),
            )
            assert hinted.status_code == 200, hinted.text
            assert hinted.json()["puzzle_streak"] == 0
            assert hinted.json()["gigacoins_earned"] == 0
            assert hinted.json()["gigacoins_balance"] == 1

            # Снова без подсказки: серия растёт с нуля.
            third = client.post(
                "/api/learning/puzzle/attempt",
                json={
                    "puzzle_id": "a3",
                    "correct": True,
                    "player_moves": ["b1b8", "b8b7", "b7b1"],
                },
                headers=_headers(token),
            )
            assert third.status_code == 200, third.text
            assert third.json()["puzzle_streak"] == 1


class TestPuzzleStreakRetryAfterError:
    """Пазл, на котором была ошибка, больше не может расти серию."""

    def test_retry_after_error_does_not_grow_streak(self, cleanup):
        token, _ = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            # Ошибка на a1 обнуляет серию.
            failed = client.post(
                "/api/learning/puzzle/attempt",
                json={"puzzle_id": "a1", "correct": False, "player_moves": []},
                headers=_headers(token),
            )
            assert failed.status_code == 200, failed.text
            assert failed.json()["puzzle_streak"] == 0

            # Повторное верное решение того же a1 серию не поднимает.
            retry = client.post(
                "/api/learning/puzzle/attempt",
                json={
                    "puzzle_id": "a1",
                    "correct": True,
                    "player_moves": ["b1b8", "b8b7", "b7b1"],
                },
                headers=_headers(token),
            )
            assert retry.status_code == 200, retry.text
            assert retry.json()["puzzle_streak"] == 0

            # Новый пазл a2 уже поднимает серию до 1.
            fresh = client.post(
                "/api/learning/puzzle/attempt",
                json={
                    "puzzle_id": "a2",
                    "correct": True,
                    "player_moves": ["b1b8", "b8b7", "b7b1"],
                },
                headers=_headers(token),
            )
            assert fresh.status_code == 200, fresh.text
            assert fresh.json()["puzzle_streak"] == 1


class TestLevelTestStart:
    def test_without_puzzle_base(self, cleanup):
        token = _authed_user(cleanup)
        with patch(MATCH_ANCHOR, None):
            resp = client.post(
                "/api/learning/level-test/start", headers=_headers(token)
            )
        assert resp.status_code == 503
        assert resp.json()["detail"] == "База паззлов не загружена"

    def test_requires_onboarding(self, cleanup):
        login = cleanup(f"lvltest_{uuid.uuid4().hex[:8]}")
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
        token = r.json()["access_token"]
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post(
                "/api/learning/level-test/start", headers=_headers(token)
            )
        assert resp.status_code == 409
        assert "анкет" in resp.json()["detail"].lower()

    def test_returns_questions_without_solutions(self, cleanup):
        token = _authed_user(cleanup)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post(
                "/api/learning/level-test/start", headers=_headers(token)
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["resumed"] is False
        assert data["total"] == len(data["questions"]) == 10
        ids = [q["id"] for q in data["questions"]]
        assert len(set(ids)) == 10
        assert all("fen" in q and "id" in q for q in data["questions"])
        assert all(
            "moves" not in q and "solution" not in q and "themes" not in q
            for q in data["questions"]
        )
        assert data["personalization"]["target_allocation"]


class TestLevelTestCheck:
    def test_puzzle_base_gone_after_start(self, cleanup):
        token = _authed_user(cleanup)
        test_id, question_ids = _start_test(token)
        with patch(MATCH_ANCHOR, None):
            resp = client.post(
                "/api/learning/level-test/check",
                json={"test_id": test_id, "puzzle_id": question_ids[0], "move": "b1b8"},
                headers=_headers(token),
            )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Задача не найдена"

    def test_correct_answer(self, cleanup):
        token = _authed_user(cleanup)
        test_id, question_ids = _start_test(token)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post(
                "/api/learning/level-test/check",
                json={"test_id": test_id, "puzzle_id": question_ids[0], "move": "b1b8"},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["correct"] is True
        assert data["recorded"] is True
        # Эталон не выдаётся до submit.
        assert "solution" not in data

    def test_wrong_answer(self, cleanup):
        token = _authed_user(cleanup)
        test_id, question_ids = _start_test(token)
        with NO_STOCKFISH:
            with patch(MATCH_ANCHOR, NEW_PUZZLES):
                resp = client.post(
                    "/api/learning/level-test/check",
                    json={"test_id": test_id, "puzzle_id": question_ids[0], "move": "b1b1"},
                    headers=_headers(token),
                )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["correct"] is False
        assert data["recorded"] is True

    def test_unknown_puzzle(self, cleanup):
        token = _authed_user(cleanup)
        test_id, _ = _start_test(token)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post(
                "/api/learning/level-test/check",
                json={"test_id": test_id, "puzzle_id": "zzz", "move": "b1b8"},
                headers=_headers(token),
            )
        assert resp.status_code == 422
        assert resp.json()["detail"] == "Эта задача не относится к тесту"


class TestLevelTestResult:
    def test_without_puzzle_base(self):
        with patch(MATCH_ANCHOR, None):
            resp = client.post("/api/learning/level-test/result", json=[])
        assert resp.status_code == 200
        assert resp.json().get("error") == "База паззлов не загружена"

    def test_all_correct_gives_club_level(self):
        answers = []
        ids = ["a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "b5"]
        for pid in ids:
            answers.append({"puzzle_id": pid, "correct": True})
        # Детерминированная шкала: 10/10 верных = полный прирост +680
        # от стартовых 1000, итог 1680 -> группа 3 «Клубный».
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post("/api/learning/level-test/result", json=answers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["rating"] == 1680
        assert data["result"]["level"] == 3
        assert data["level"] == 3


class TestLevelTestSubmitDeterminism:
    """Итог входного теста не зависит от того, какие задачи выпали."""

    def test_zero_of_twenty_always_gives_same_rating(self, cleanup):
        """Сквозной сценарий из багрепорта: 0/20 всегда даёт одно число.

        Раньше при 0 из 20 рейтинг гулял в диапазоне ~425–580, потому что
        считался Elo-ом по рейтингам случайно выбранных задач.
        """
        token = _authed_user(cleanup)

        with patch(MATCH_ANCHOR, LEVEL_TEST_PUZZLES):
            started = client.post(
                "/api/learning/level-test/start", headers=_headers(token)
            )
            assert started.status_code == 200, started.text
            body = started.json()
            test_id = body["test_id"]
            assert body["total"] == 20

            # «Пропустить» каждую задачу = ответить неверно.
            for question in body["questions"]:
                skipped = client.post(
                    "/api/learning/level-test/skip",
                    json={"test_id": test_id, "puzzle_id": question["id"]},
                    headers=_headers(token),
                )
                assert skipped.status_code == 200, skipped.text

            submitted = client.post(
                "/api/learning/level-test/submit",
                json={"test_id": test_id},
                headers=_headers(token),
            )

        assert submitted.status_code == 200, submitted.text
        result = submitted.json()
        assert result["score"]["correct"] == 0
        assert result["score"]["total"] == 20
        # Стартовая оценка без привязки аккаунта — 800, промах по всем
        # задачам опускает её на 300 до нижней границы «Начального».
        assert result["rating"] == 500
        assert result["band"] == 1

        # Реальный тест помечает placement: повторная анкета не должна
        # принять это за автоматически назначенный минимум и всё сбросить.
        me = client.get("/api/auth/me", headers=_headers(token))
        assert me.status_code == 200, me.text
        assert me.json()["user"]["onboarding"]["placement"] == "level_test"
        # Профиль показывает не число 500, а звание этого рейтинга.
        assert me.json()["user"]["rating_band"]["current_band"]["title"] == "Начальный"

    @pytest.mark.parametrize("linked", [False, True])
    def test_perfect_diagnostic_does_not_promote(self, cleanup, linked):
        """Привязка влияет на оценку теста, но не открывает следующую корзину."""
        token = _authed_user_with_rating(cleanup, 2200, earned=False) if linked else _authed_user(cleanup)

        with patch(MATCH_ANCHOR, LEVEL_TEST_PUZZLES):
            started = client.post(
                "/api/learning/level-test/start", headers=_headers(token)
            )
            assert started.status_code == 200, started.text
            body = started.json()
            test_id = body["test_id"]

            # Отвечаем верно на все задачи: решение у всех задач одинаковое.
            for question in body["questions"]:
                checked = client.post(
                    "/api/learning/level-test/check",
                    json={
                        "test_id": test_id,
                        "puzzle_id": question["id"],
                        "move": "b1b8",
                    },
                    headers=_headers(token),
                )
                assert checked.status_code == 200, checked.text

            submitted = client.post(
                "/api/learning/level-test/submit",
                json={"test_id": test_id},
                headers=_headers(token),
            )

        assert submitted.status_code == 200, submitted.text
        result = submitted.json()
        # 20/20 дал бы 800 + 680 = 1480, но без привязки аккаунта потолок 800.
        assert result["score"]["correct"] == 20
        if linked:
            assert result["rating"] >= 1000
        else:
            assert result["rating"] == SELF_REPORT_CAP
        me = client.get("/api/auth/me", headers=_headers(token)).json()["user"]
        assert me["elo"] == 500
        assert me["rating_band"]["current_band"]["id"] == 1


class TestPuzzleCheck:
    def test_correct(self, cleanup):
        token = _authed_user(cleanup)
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post(
                "/api/learning/puzzle/check",
                json={"puzzle_id": "b5", "move": "b1b8"},
                headers=_headers(token),
            )
        assert resp.status_code == 200
        assert resp.json()["correct"] is True

    def test_requires_auth(self):
        with patch(MATCH_ANCHOR, NEW_PUZZLES):
            resp = client.post(
                "/api/learning/puzzle/check",
                json={"puzzle_id": "b5", "move": "b1b8"},
            )
        assert resp.status_code == 401


class TestPuzzleSelectionByRating:
    def test_guest_is_rejected(self):
        with patch(MATCH_ANCHOR, RATING_PUZZLES):
            resp = client.get("/api/learning/puzzles", params={"count": 8})
        assert resp.status_code == 401

    def test_rated_user_gets_only_own_group(self, cleanup):
        token = _authed_user_with_rating(cleanup, 1200)
        with patch(MATCH_ANCHOR, RATING_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 5},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        # Игровой рейтинг 1200 -> группа 2, потолок 1400.
        # Только своя корзина: соседняя (low) и выше потолка (high) не выдаются.
        assert data["personalization"] == {
            "source": "game_rating",
            "group": 2,
            "max_rating": 1400,
        }
        ids = {p["id"] for p in data["puzzles"]}
        assert ids == {"mid1", "mid2", "mid3"}
        assert "low1" not in ids and "low2" not in ids
        assert data["total"] == len(ids) == 3

    def test_puzzles_above_rating_plus_200_are_never_offered(self, cleanup):
        token = _authed_user_with_rating(cleanup, 1200)
        # Просим заведомо больше, чем есть: потолок должен держать список.
        with patch(MATCH_ANCHOR, RATING_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 50},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["personalization"]["max_rating"] == 1400
        assert all(p["rating"] <= 1400 for p in data["puzzles"])
        ids = {p["id"] for p in data["puzzles"]}
        # Ни выше потолка, ни из чужой (нижней) корзины.
        assert "high1" not in ids and "high2" not in ids and "top1" not in ids
        assert "low1" not in ids and "low2" not in ids

    def test_topic_practice_respects_rating_bracket(self, cleanup):
        # Практика по теме модуля подчиняется тому же правилу, что и обычная:
        # только своя корзина с потолком «рейтинг + 200» (1200 -> 1400).
        token = _authed_user_with_rating(cleanup, 1200)
        with patch(MATCH_ANCHOR, TOPIC_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20, "topic": "pieces"},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["personalization"] == {
            "source": "game_rating",
            "group": 2,
            "max_rating": 1400,
        }
        ids = {p["id"] for p in data["puzzles"]}
        assert ids == {"rook_mid"}
        assert all(p["rating"] <= 1400 for p in data["puzzles"])

    def test_topic_practice_never_exceeds_ceiling(self, cleanup):
        # Если в своей корзине темы задач нет, потолок всё равно соблюдается:
        # задачи сильно выше рейтинга игрока не подставляются.
        token = _authed_user_with_rating(cleanup, 1200)
        with patch(MATCH_ANCHOR, {"puzzles": TOPIC_PUZZLES["puzzles"][3:]}):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20, "topic": "pieces"},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["puzzles"] == []
        assert data["personalization"]["max_rating"] == 1400

    def test_topic_practice_on_real_base_respects_ceiling(self, cleanup):
        # Живая база пазлов: у игрока 550 по теме «Мат - как цель игры»
        # не должно быть задач сложнее 750.
        puzzle_file = (
            Path(__file__).resolve().parents[2]
            / "backend"
            / "knowledge"
            / "puzzles.json"
        )
        with puzzle_file.open(encoding="utf-8") as f:
            real_base = json.load(f)

        token = _authed_user_with_rating(cleanup, 550)
        with patch(MATCH_ANCHOR, real_base):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20, "topic": "king-safety"},
                headers=_headers(token),
            )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["puzzles"], "по теме мата должен быть хотя бы один пазл"
        assert all(p["rating"] <= 750 for p in data["puzzles"])
        assert data["personalization"] == {
            "source": "game_rating",
            "group": 1,
            "max_rating": 750,
        }


class TestAdaptivePuzzleSelectionByRating:
    def test_adaptive_caps_to_own_group(self, cleanup):
        # Персональная тренировка тоже ограничена текущей корзиной (+200).
        token = _authed_user_with_rating(cleanup, 1200)
        with patch(MATCH_ANCHOR, RATING_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles/adaptive",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["max_puzzle_rating"] == 1400
        assert data["total"] > 0
        for p in data["puzzles"]:
            assert 1001 <= p["rating"] <= 1400
        ids = {p["id"] for p in data["puzzles"]}
        assert "low1" not in ids and "low2" not in ids
        assert "high1" not in ids and "top1" not in ids


class TestPuzzlePreviewBeforeOnboarding:
    def test_preview_limits_to_three_low_puzzles(self, cleanup):
        # Зарегистрирован, но анкету не прошёл: не больше 3 задач до 700.
        token, _uid = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["preview"] is True
        assert data["preview_limit"] == 3
        assert data["preview_remaining"] == 3
        assert data["preview_locked"] is False
        assert data["total"] == 3
        assert len(data["puzzles"]) == 3
        assert all(p["rating"] <= 700 for p in data["puzzles"])

    def test_preview_locks_after_three_solved(self, cleanup):
        token, user_id = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            first = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        ids = [p["id"] for p in first.json()["puzzles"]]
        assert len(ids) == 3
        _add_puzzle_attempts(user_id, ids)

        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["preview"] is True
        assert data["preview_remaining"] == 0
        assert data["preview_locked"] is True
        assert data["puzzles"] == []
        assert data["total"] == 0

    def test_preview_wrong_attempts_do_not_consume_limit(self, cleanup):
        # Неверные ходы не тратят дневной запас: та же задача остаётся доступной.
        token, user_id = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            first = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        ids = [p["id"] for p in first.json()["puzzles"]]
        assert len(ids) == 3
        _add_puzzle_attempts(user_id, ids[:2], correct=False)

        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["preview_remaining"] == 3
        assert {p["id"] for p in data["puzzles"]} == set(ids)

    def test_preview_resets_next_day(self, cleanup):
        # Лимит - на сутки: вчерашние попытки не тратят сегодняшний запас.
        token, user_id = _registered_user(cleanup)
        _add_puzzle_attempts(user_id, ["old1", "old2", "old3"], days_ago=1)
        _add_puzzle_attempts(user_id, ["old4"], days_ago=2)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["preview"] is True
        assert data["preview_remaining"] == 3
        assert data["preview_locked"] is False
        assert data["total"] == 3

    def test_preview_partial_day_usage(self, cleanup):
        # Одна задача сегодня → остаётся две.
        token, user_id = _registered_user(cleanup)
        _add_puzzle_attempts(user_id, ["today1"])
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["preview_remaining"] == 2
        assert data["preview_locked"] is False
        assert data["total"] == 2

    def test_preview_assignment_is_stable_across_reloads(self, cleanup):
        # Повторное открытие вкладки «Шахматные задачи» не меняет набор.
        token, _uid = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            first = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            ).json()
            second = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            ).json()
        assert len(first["puzzles"]) == 3
        assert [p["id"] for p in first["puzzles"]] == [
            p["id"] for p in second["puzzles"]
        ]

    def test_preview_last_puzzle_stays_fixed(self, cleanup):
        # Решив две задачи, при перезапуске вкладки получаем ту же третью задачу.
        token, user_id = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            batch = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            ).json()
        ids = [p["id"] for p in batch["puzzles"]]
        assert len(ids) == 3
        _add_puzzle_attempts(user_id, ids[:2])

        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            after = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            ).json()
        assert after["preview_remaining"] == 1
        assert after["total"] == 1
        assert after["puzzles"][0]["id"] == ids[2]

        # И ещё один перезапуск отдаёт ровно ту же (последнюю) задачу.
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            again = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            ).json()
        assert [p["id"] for p in again["puzzles"]] == [ids[2]]

    def test_preview_adaptive_caps_to_three(self, cleanup):
        token, _uid = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles/adaptive",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["preview"] is True
        assert data["preview_limit"] == 3
        assert data["total"] <= 3
        assert all(p["rating"] <= 700 for p in data["puzzles"])

    def test_onboarded_user_is_not_preview(self, cleanup):
        # Прошедший анкету получает обычную персональную выборку.
        token = _authed_user_with_rating(cleanup, 1200)
        with patch(MATCH_ANCHOR, PREVIEW_PUZZLES):
            resp = client.get(
                "/api/learning/puzzles",
                params={"count": 20},
                headers=_headers(token),
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data.get("preview") is None
        assert data["personalization"]["group"] == 2


class TestLearningProgressAccuracy:
    """`accuracy` - solve rate (решённые/взятые по уникальным puzzle_id)."""

    def _register(self) -> tuple[str, int]:
        login = f"lvlacc_{uuid.uuid4().hex[:8]}"
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
        body = r.json()
        return body["access_token"], body["user"]["id"]

    def _cleanup(self, user_id: int) -> None:
        async def _clean():
            async with async_session_factory() as db:
                await db.execute(
                    delete(PuzzleAttempt).where(PuzzleAttempt.user_id == user_id)
                )
                await db.execute(delete(User).where(User.id == user_id))
                await db.commit()

        asyncio.run(_clean())

    def test_accuracy_is_solve_rate_not_move_ratio(self):
        token, user_id = self._register()

        async def _seed():
            async with async_session_factory() as db:
                db.add_all(
                    [
                        # p1: два неверных хода, затем решение.
                        PuzzleAttempt(user_id=user_id, puzzle_id="p1", correct=False),
                        PuzzleAttempt(user_id=user_id, puzzle_id="p1", correct=False),
                        PuzzleAttempt(user_id=user_id, puzzle_id="p1", correct=True),
                        # p2 решён с первого хода.
                        PuzzleAttempt(user_id=user_id, puzzle_id="p2", correct=True),
                    ]
                )
                await db.commit()

        try:
            asyncio.run(_seed())
            resp = client.get("/api/learning/progress", headers=_headers(token))
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["attempted"] == 2
            assert data["solved"] == 2
            assert data["attempts"] == 4
            assert data["correct_attempts"] == 2
            # Обе задачи решены -> 100%, а не 2/4 по ходам.
            assert data["accuracy"] == 100.0
        finally:
            self._cleanup(user_id)

    def test_accuracy_is_none_without_attempts(self):
        token, user_id = self._register()
        try:
            resp = client.get("/api/learning/progress", headers=_headers(token))
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["attempted"] == 0
            assert data["solved"] == 0
            assert data["accuracy"] is None
        finally:
            self._cleanup(user_id)


def _daily_pool(count: int = 6) -> dict:
    """Свежие id на каждый тест: чужие попытки не помечают задачи решёнными."""
    suffix = uuid.uuid4().hex[:6]
    return {
        "puzzles": [
            {
                "id": f"daily_{suffix}_{index}",
                "fen": RATING_FEN,
                "moves": RATING_MOVES,
                "rating": 900 + index * 100,
                "themes": ["fork"],
            }
            for index in range(count)
        ]
    }


class TestDailyPuzzles:
    def test_daily_set_is_stable_across_reloads(self, cleanup):
        token = _authed_user(cleanup)
        pool = _daily_pool()
        with patch(MATCH_ANCHOR, pool):
            first = client.get(
                "/api/learning/puzzles/daily", headers=_headers(token)
            )
            second = client.get(
                "/api/learning/puzzles/daily", headers=_headers(token)
            )

        assert first.status_code == 200, first.text
        data = first.json()
        assert data["total"] == 3
        assert len(data["puzzles"]) == 3
        assert [p["id"] for p in data["puzzles"]] == [
            p["id"] for p in second.json()["puzzles"]
        ]
        assert data["solved"] == 0
        assert all(p["solved_today"] is False for p in data["puzzles"])
        assert data["date"] == local_today().isoformat()
        assert all("moves" in p and "fen" in p for p in data["puzzles"])

    def test_daily_set_marks_today_solutions(self, cleanup):
        login = cleanup(f"dailysolved_{uuid.uuid4().hex[:8]}")
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
        token = r.json()["access_token"]
        user_id = r.json()["user"]["id"]
        r = client.post(
            "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
        )
        assert r.status_code == 200, r.text

        pool = _daily_pool()
        with patch(MATCH_ANCHOR, pool):
            ids = [
                p["id"]
                for p in client.get(
                    "/api/learning/puzzles/daily", headers=_headers(token)
                ).json()["puzzles"]
            ]
        _add_puzzle_attempts(user_id, ids[:1])

        with patch(MATCH_ANCHOR, pool):
            data = client.get(
                "/api/learning/puzzles/daily", headers=_headers(token)
            ).json()

        assert data["solved"] == 1
        solved_flags = {p["id"]: p["solved_today"] for p in data["puzzles"]}
        assert solved_flags[ids[0]] is True
        assert all(
            flag is False for pid, flag in solved_flags.items() if pid != ids[0]
        )

    def test_yesterday_solutions_do_not_count(self, cleanup):
        login = cleanup(f"dailyold_{uuid.uuid4().hex[:8]}")
        r = client.post(
            "/api/auth/register", json={"login": login, "password": PASSWORD}
        )
        assert r.status_code == 201, r.text
        token = r.json()["access_token"]
        user_id = r.json()["user"]["id"]
        r = client.post(
            "/api/auth/onboarding", json=ONBOARDING, headers=_headers(token)
        )
        assert r.status_code == 200, r.text

        pool = _daily_pool()
        with patch(MATCH_ANCHOR, pool):
            ids = [
                p["id"]
                for p in client.get(
                    "/api/learning/puzzles/daily", headers=_headers(token)
                ).json()["puzzles"]
            ]
        _add_puzzle_attempts(user_id, ids, days_ago=1)

        with patch(MATCH_ANCHOR, pool):
            data = client.get(
                "/api/learning/puzzles/daily", headers=_headers(token)
            ).json()

        assert data["solved"] == 0
        assert all(p["solved_today"] is False for p in data["puzzles"])

    def test_preview_user_gets_no_daily_set(self, cleanup):
        # До анкеты есть только три лёгкие задачи - ежедневный набор не выдаём.
        token, _uid = _registered_user(cleanup)
        with patch(MATCH_ANCHOR, _daily_pool()):
            resp = client.get(
                "/api/learning/puzzles/daily", headers=_headers(token)
            )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["puzzles"] == []
        assert data["total"] == 0
        assert data["preview_locked"] is True

    def test_without_puzzle_base(self, cleanup):
        token = _authed_user(cleanup)
        with patch(MATCH_ANCHOR, None):
            resp = client.get(
                "/api/learning/puzzles/daily", headers=_headers(token)
            )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["puzzles"] == []
        assert data["error"] == "База паззлов не загружена"
