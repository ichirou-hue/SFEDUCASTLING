"""Тесты чата: маркер доски [ДОСКА: FEN] и endpoint /api/chat/ask."""

from unittest.mock import MagicMock, patch

import chess
import pytest
from fastapi.testclient import TestClient

from backend.api_gateway.routes.chat import _mentions_position, extract_board_fen
from backend.app import app
from backend.services import opening_explorer

client = TestClient(app)


@pytest.fixture(autouse=True)
def _disable_real_chat_fallback():
    """Изолирует тесты от реального резервного провайдера из .env."""

    with patch(
        "backend.api_gateway.routes.chat.get_chat_fallback",
        return_value=None,
    ):
        yield


START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ITALIAN_FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK1NR b KQkq - 3 3"


def _opening_entry(eco: str, name: str, sans: list[str], name_ru: str = "") -> dict:
    board = chess.Board()
    fens = [board.fen()]
    moves = []
    for san in sans:
        move = board.parse_san(san)
        moves.append(move.uci())
        board.push(move)
        fens.append(board.fen())
    return {
        "eco": eco,
        "name": name,
        "name_ru": name_ru,
        "pgn": "",
        "moves": moves,
        "fens": fens,
        "fen": fens[-1],
    }


CHAT_OPENINGS = {
    "openings": [
        _opening_entry("B00", "King's Pawn Game", ["e4"], "Дебют королевской пешки"),
        _opening_entry("B20", "Sicilian Defense", ["e4", "c5"], "Сицилианская защита"),
        _opening_entry(
            "B50",
            "Sicilian Defense: Modern Variations",
            ["e4", "c5", "Nf3"],
            "Сицилианская защита: современные варианты",
        ),
    ]
}


# --- extract_board_fen ---

class TestExtractBoardFen:
    def test_incomplete_markers_before_valid_position(self):
        prefix = "[ДОСКА:" * 500
        assert extract_board_fen(f"{prefix}[доска: {START_FEN}]") == (prefix, START_FEN)

    def test_no_marker(self):
        text, fen = extract_board_fen("Просто текстовый ответ без доски.")
        assert text == "Просто текстовый ответ без доски."
        assert fen is None

    def test_valid_marker(self):
        raw = f"Итальянская партия.\n[ДОСКА: {ITALIAN_FEN}]"
        text, fen = extract_board_fen(raw)
        assert fen == ITALIAN_FEN
        assert "ДОСКА" not in text
        assert text == "Итальянская партия."

    def test_invalid_marker_kept_in_text(self):
        raw = "Что-то там\n[ДОСКА: это не fen]"
        text, fen = extract_board_fen(raw)
        assert fen is None
        assert "ДОСКА" in text

    def test_marker_in_middle(self):
        raw = f"Сначала позиция [ДОСКА: {START_FEN}] и продолжение."
        text, fen = extract_board_fen(raw)
        assert fen == START_FEN
        assert "Сначала позиция" in text
        assert "и продолжение." in text

    def test_only_marker(self):
        text, fen = extract_board_fen(f"[ДОСКА: {ITALIAN_FEN}]")
        assert fen == ITALIAN_FEN
        assert text == ""


# --- _mentions_position ---

class TestMentionsPosition:
    def test_position_keywords(self):
        assert _mentions_position("Какой лучший ход сейчас?")
        assert _mentions_position("Что делать в этой позиции?")
        assert _mentions_position("Куда ходить ферзём?")
        assert _mentions_position("Оцени мат в этой позиции")

    def test_non_position_keywords(self):
        assert not _mentions_position("Привет! Как дела?")
        assert not _mentions_position("Какая сегодня погода?")
        assert not _mentions_position("Спасибо за помощь!")
        assert not _mentions_position("Расскажи что-нибудь про музыку")

    def test_empty_message_is_non_position(self):
        assert not _mentions_position("")


# --- /api/chat/ask ---

class TestChatAsk:
    def test_ask_with_board_marker(self):
        engine = MagicMock()
        engine.chat.return_value = f"Конечно, вот позиция.\n[ДОСКА: {ITALIAN_FEN}]"
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine):
            resp = client.post("/api/chat/ask", json={
                "message": "Покажи позицию после итальянской.",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["reply"] == "Конечно, вот позиция."
        assert data["fen"] == ITALIAN_FEN

    def test_ask_without_marker(self):
        engine = MagicMock()
        engine.chat.return_value = "Простой текстовый ответ."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine):
            resp = client.post("/api/chat/ask", json={"message": "Как ходит конь?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["reply"] == "Простой текстовый ответ."
        assert data["fen"] is None

    def test_ask_attaches_current_position_when_no_marker(self):
        engine = MagicMock()
        engine.chat.return_value = "Совет по позиции: развивай фигуры."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine):
            resp = client.post("/api/chat/ask", json={
                "message": "Что делать в этой позиции?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["fen"] == START_FEN

    def test_ask_non_chess_question_attaches_no_board(self):
        engine = MagicMock()
        engine.chat.return_value = "Сегодня хорошая погода."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine):
            resp = client.post("/api/chat/ask", json={
                "message": "Какая сегодня погода?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["reply"] == "Сегодня хорошая погода."
        assert data["fen"] is None

    def test_ask_position_question_attaches_board(self):
        engine = MagicMock()
        engine.chat.return_value = "Развивайте коня."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine):
            resp = client.post("/api/chat/ask", json={
                "message": "Что делать в этой позиции?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["fen"] == START_FEN

    def test_no_engine(self):
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=None):
            resp = client.post("/api/chat/ask", json={"message": "Вопрос"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["fen"] is None
        assert "не подключён" in data["reply"]

    def test_ask_prefers_fallback_when_configured(self):
        primary = MagicMock()
        primary.chat.return_value = "Ответ основной модели."
        fallback = MagicMock()
        fallback.chat.return_value = "Ответ резервной модели."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=primary), \
                patch("backend.api_gateway.routes.chat.get_chat_fallback", return_value=fallback), \
                patch("backend.api_gateway.routes.chat.settings.chat_fallback.prefer", True):
            resp = client.post("/api/chat/ask", json={"message": "Привет", "is_greeting": True})
        assert resp.status_code == 200
        assert resp.json()["reply"] == "Ответ резервной модели."
        fallback.chat.assert_called_once()
        primary.chat.assert_not_called()

    def test_ask_falls_back_when_primary_fails(self):
        primary = MagicMock()
        primary.chat.side_effect = RuntimeError("primary is down")
        fallback = MagicMock()
        fallback.chat.return_value = "Ответ резервной модели."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=primary), \
                patch("backend.api_gateway.routes.chat.get_chat_fallback", return_value=fallback), \
                patch("backend.api_gateway.routes.chat.settings.chat_fallback.prefer", False):
            resp = client.post("/api/chat/ask", json={"message": "Привет", "is_greeting": True})
        assert resp.status_code == 200
        assert resp.json()["reply"] == "Ответ резервной модели."
        primary.chat.assert_called_once()
        fallback.chat.assert_called_once()

    def test_ask_reports_unavailable_when_all_engines_fail(self):
        primary = MagicMock()
        primary.chat.side_effect = RuntimeError("primary is down")
        fallback = MagicMock()
        fallback.chat.side_effect = RuntimeError("fallback is down")
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=primary), \
                patch("backend.api_gateway.routes.chat.get_chat_fallback", return_value=fallback), \
                patch("backend.api_gateway.routes.chat.settings.chat_fallback.prefer", False):
            resp = client.post("/api/chat/ask", json={"message": "Привет", "is_greeting": True})
        assert resp.status_code == 200
        assert "временно недоступен" in resp.json()["reply"]

    def test_invalid_fen_in_marker_does_not_crash(self):
        engine = MagicMock()
        engine.chat.return_value = "Позиция не распознана [ДОСКА: abc123]."
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine):
            resp = client.post("/api/chat/ask", json={"message": "Хм"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["fen"] is None
        assert "abc123" in data["reply"]

    def test_ask_returns_deterministic_stockfish_arrow(self):
        engine = MagicMock()
        engine.chat.return_value = "Развивай фигуры в центре."
        fake_sf = MagicMock()
        fake_sf.get_best_move.return_value = "e2e4"
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine), \
                patch("backend.api_gateway.routes.chat.ensure_stockfish", return_value=fake_sf), \
                patch("backend.api_gateway.routes.chat.stockfish_lock"):
            resp = client.post("/api/chat/ask", json={
                "message": "Какой лучший ход?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["fen"] == START_FEN
        assert data["arrow"] == {
            "uci": "e2e4",
            "san": "e4",
            "from": "e2",
            "to": "e4",
        }

    def test_ask_gives_model_the_same_move_as_the_arrow(self):
        """Подсказка в чате и стрелка под доской должны называть один ход."""
        engine = MagicMock()
        engine.chat.return_value = "Играйте ход из контекста."
        fake_sf = MagicMock()
        fake_sf.get_best_move.return_value = "e2e4"
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine), \
                patch("backend.api_gateway.routes.chat.ensure_stockfish", return_value=fake_sf), \
                patch("backend.api_gateway.routes.chat.stockfish_lock"):
            resp = client.post("/api/chat/ask", json={
                "message": "Какой лучший ход?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["arrow"]["san"] == "e4"
        prompt = engine.chat.call_args.args[0]
        user_content = prompt[-1]["content"]
        assert "Лучший ход Stockfish: e4 (e2e4)" in user_content

    def test_ask_greeting_has_no_arrow(self):
        engine = MagicMock()
        engine.chat.return_value = "Привет!"
        fake_sf = MagicMock()
        fake_sf.get_best_move.return_value = "e2e4"
        with patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine), \
                patch("backend.api_gateway.routes.chat.ensure_stockfish", return_value=fake_sf):
            resp = client.post("/api/chat/ask", json={
                "message": "Привет",
                "fen": START_FEN,
                "is_greeting": True,
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["fen"] is None
        assert data["arrow"] is None


class TestChatAskOpeningTip:
    """Кнопка «Определить дебют»: в промпт идёт топовое продолжение книги."""

    @pytest.fixture(autouse=True)
    def _reset_opening_explorer(self):
        opening_explorer.reset_cache()
        yield
        opening_explorer.reset_cache()

    def _user_content(self, engine: MagicMock) -> str:
        prompt = engine.chat.call_args.args[0]
        return prompt[-1]["content"]

    def test_opening_question_includes_top_continuation(self):
        engine = MagicMock()
        engine.chat.return_value = "Играйте e4."
        with (
            patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine),
            patch("backend.api_gateway.state.knowledge_base", CHAT_OPENINGS),
        ):
            resp = client.post("/api/chat/ask", json={
                "message": "Какой это дебют и что играть дальше?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        user_content = self._user_content(engine)
        assert "Топовое продолжение дебюта" in user_content
        assert "Топовое продолжение дебюта: e4" in user_content

    def test_position_question_has_no_top_continuation(self):
        engine = MagicMock()
        engine.chat.return_value = "Развивайте фигуры."
        with (
            patch("backend.api_gateway.routes.chat.get_gigachess", return_value=engine),
            patch("backend.api_gateway.state.knowledge_base", CHAT_OPENINGS),
        ):
            resp = client.post("/api/chat/ask", json={
                "message": "Что делать в этой позиции?",
                "fen": START_FEN,
                "is_greeting": False,
            })
        assert resp.status_code == 200
        user_content = self._user_content(engine)
        assert "Топовое продолжение дебюта" not in user_content



def test_qwen_board_and_general_questions():
    engine = MagicMock(model="qwen3-1.7b-chess")
    engine.chat.return_value = "Начните с коротких партий."
    with (
        patch("backend.api_gateway.routes.chat._chat_engines", return_value=[("fallback", engine)]),
        patch("backend.api_gateway.routes.chat._best_move_arrow") as best,
    ):
        def ask(message):
            return client.post("/api/chat/ask", json={"message": message, "fen": START_FEN}).json()

        assert ask("Поле c5 свободно?")["arrow"] is None
        assert "двойное нападение" in ask("Что такое вилка в шахматах?")["reply"]
        best.assert_not_called()
        best.return_value = {"uci": "e2e4", "san": "e4", "from": "e2", "to": "e4"}
        response = ask("Какой ход за белых?")
        assert response["arrow"]["san"] in response["reply"]
        engine.chat.assert_not_called()
        assert "партий" in ask("Как тренироваться?")["reply"]
        engine.chat.assert_called_once()
