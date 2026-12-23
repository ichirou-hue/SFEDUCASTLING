"""Тесты endpoint'ов базы знаний.

Проверяются /api/knowledge/openings, /api/knowledge/opening,
/api/knowledge/random-opening, /api/knowledge/check-move,
/api/knowledge/explorer и /api/knowledge/openings/search.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


# --- /api/knowledge/openings ---

class TestGetOpenings:
    def test_without_knowledge_base(self):
        with patch("backend.api_gateway.state.knowledge_base", None):
            resp = client.get("/api/knowledge/openings")
        assert resp.status_code == 200
        data = resp.json()
        assert "error" in data
        assert data["error"] == "База знаний не загружена"


# --- /api/knowledge/opening ---

class TestGetOpeningByFen:
    def test_without_knowledge_base(self):
        with patch("backend.api_gateway.state.knowledge_base", None):
            resp = client.get("/api/knowledge/opening", params={"fen": START_FEN})
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("error") == "База знаний не загружена"

    def test_empty_fen(self):
        with patch("backend.api_gateway.state.knowledge_base", None):
            resp = client.get("/api/knowledge/opening", params={"fen": ""})
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("error") == "База знаний не загружена" or data.get("opening") is None


# --- /api/knowledge/random-opening ---

class TestGetRandomOpening:
    def test_without_knowledge_base(self):
        with patch("backend.api_gateway.state.knowledge_base", None):
            resp = client.get("/api/knowledge/random-opening")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("error") == "База знаний не загружена"


# --- /api/knowledge/check-move ---

class TestCheckMove:
    def test_without_knowledge_base(self):
        with patch("backend.api_gateway.state.knowledge_base", None):
            resp = client.post("/api/knowledge/check-move", json={"fen": START_FEN})
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("error") == "База знаний не загружена"

    def test_invalid_fen(self):
        resp = client.post("/api/knowledge/check-move", json={"fen": "bad"})
        assert resp.status_code == 422


NEW_OPENINGS = {
    "openings": [
        {
            "eco": "B20", "name": "Sicilian Deep", "pgn": "1. e4 c5 2. Nf3 d6 3. d4",
            "moves": ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"],
            "fens": [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR",
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R",
                "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R",
                "rnbqkbnr/pp2pppp/3p4/2p5/3PP3/5N2/PPP2PPP/RNBQKB1R",
            ],
            "fen": "rnbqkbnr/pp2pppp/3p4/2p5/3PP3/5N2/PPP2PPP/RNBQKB1R",
        },
        {
            "eco": "B20", "name": "Sicilian Shallow", "pgn": "1. e4 c5",
            "moves": ["e2e4", "c7c5"],
            "fens": [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR",
            ],
            "fen": "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR",
        },
    ]
}

AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
AFTER_D4 = "rnbqkbnr/pp2pppp/3p4/2p5/3PP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 2 4"
MATCH_ANCHOR = "backend.api_gateway.state.knowledge_base"


class TestOpeningExplorer:
    def test_lists_continuations_without_network(self):
        with (
            patch(MATCH_ANCHOR, NEW_OPENINGS),
            patch("backend.services.opening_explorer.fetch_masters", return_value=None),
        ):
            resp = client.get("/api/knowledge/explorer", params={"fen": START_FEN})
        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "local"
        assert data["stats_available"] is False
        assert [move["san"] for move in data["moves"]] == ["e4"]

    def test_explorer_after_e4_returns_sicilian(self):
        with (
            patch(MATCH_ANCHOR, NEW_OPENINGS),
            patch("backend.services.opening_explorer.fetch_masters", return_value=None),
        ):
            resp = client.get("/api/knowledge/explorer", params={"fen": AFTER_E4})
        assert resp.status_code == 200
        data = resp.json()
        assert [move["san"] for move in data["moves"]] == ["c5"]

    def test_explorer_exposes_top_move_and_line(self):
        with (
            patch(MATCH_ANCHOR, NEW_OPENINGS),
            patch("backend.services.opening_explorer.fetch_masters", return_value=None),
        ):
            resp = client.get("/api/knowledge/explorer", params={"fen": START_FEN})
        assert resp.status_code == 200
        data = resp.json()
        assert data["top_move"]["san"] == "e4"
        assert data["top_move"] == data["moves"][0]
        assert data["top_line"][0] == data["top_move"]["san"]
        assert data["top_line"] == ["e4", "c5", "Nf3", "d6", "d4"]

    def test_invalid_fen_returns_422(self):
        resp = client.get("/api/knowledge/explorer", params={"fen": "bad"})
        assert resp.status_code == 422

    def test_blank_fen_returns_422(self):
        resp = client.get("/api/knowledge/explorer", params={"fen": ""})
        assert resp.status_code == 422

    def test_search_returns_matching_lines(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get("/api/knowledge/openings/search", params={"q": "sicilian"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert {item["name"] for item in data["openings"]} == {
            "Sicilian Deep",
            "Sicilian Shallow",
        }
        deep = next(item for item in data["openings"] if item["name"] == "Sicilian Deep")
        assert deep["line"] == ["e4", "c5", "Nf3", "d6", "d4"]
        assert deep["fens"][-1] == deep["fen"]

    def test_search_without_query_is_empty(self):
        resp = client.get("/api/knowledge/openings/search", params={"q": ""})
        assert resp.status_code == 200
        assert resp.json()["openings"] == []


class TestDeepMatch:
    def test_start_position_is_not_an_opening(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get("/api/knowledge/opening", params={"fen": START_FEN})
        assert resp.status_code == 200
        data = resp.json()
        assert data["opening"] is None
        assert data["message"] == (
            "Партия ещё не начата. Сделайте первый ход — и я определю дебют."
        )

    def test_returns_deepest_opening(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get("/api/knowledge/opening", params={"fen": AFTER_D4})
        assert resp.status_code == 200
        assert resp.json()["opening"]["name"] == "Sicilian Deep"

    def test_intermediate_position_gets_family_root(self):
        # 1.e4 встречается внутри обеих линий, но концом линии не является:
        # ответом должно быть семейство, а не случайная длинная вариация.
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get("/api/knowledge/opening", params={"fen": AFTER_E4})
        assert resp.status_code == 200
        assert resp.json()["opening"]["name"] == "Sicilian Shallow"

    def test_check_move_book_next(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.post("/api/knowledge/check-move", json={"fen": AFTER_E4})
        assert resp.status_code == 200
        data = resp.json()
        assert data["in_theory"] is True
        assert data["opening"] == "Sicilian Deep"
        assert data["next_moves"] == ["c7c5"]

    def test_check_move_midline_next(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.post("/api/knowledge/check-move", json={"fen": AFTER_D4})
        assert resp.status_code == 200
        data = resp.json()
        assert data["in_theory"] is True
        assert data["eco"] == "B20"
        assert data["next_moves"] == []

    def test_check_move_shallow_final(self):
        shallow_final = "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.post("/api/knowledge/check-move", json={"fen": shallow_final})
        assert resp.status_code == 200
        data = resp.json()
        assert data["in_theory"] is True
        assert data["next_moves"] == ["g1f3"]


# Позиция уже вне книги (после 3.d4 сыгран a3), но история ходов известна.
OFF_BOOK_FEN = "rnbqkbnr/pp2pppp/3p4/2p5/3PP3/P4N2/1PP2PPP/RNBQKB1R b KQkq - 0 4"
OFF_BOOK_MOVES = "e2e4,c7c5,g1f3,d7d6,d2d4,a2a3"


class TestOffBookOpening:
    def test_history_resolves_opening_outside_book(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get(
                "/api/knowledge/opening",
                params={"fen": OFF_BOOK_FEN, "moves": OFF_BOOK_MOVES},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["opening"]["name"] == "Sicilian Deep"
        assert data["off_book"] is True
        assert data["opening"]["ply"] == 5

    def test_san_history_is_accepted(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get(
                "/api/knowledge/opening",
                params={"fen": OFF_BOOK_FEN, "moves": "e4 c5 Nf3 d6 d4 a3"},
            )
        assert resp.status_code == 200
        assert resp.json()["opening"]["name"] == "Sicilian Deep"

    def test_without_history_reports_position_outside_book(self):
        with patch(MATCH_ANCHOR, NEW_OPENINGS):
            resp = client.get("/api/knowledge/opening", params={"fen": OFF_BOOK_FEN})
        assert resp.status_code == 200
        data = resp.json()
        assert data["opening"] is None
        assert "вне книги дебютов" in data["message"]

    def test_explorer_accepts_move_history(self):
        with (
            patch(MATCH_ANCHOR, NEW_OPENINGS),
            patch("backend.services.opening_explorer.fetch_masters", return_value=None),
        ):
            resp = client.get(
                "/api/knowledge/explorer",
                params={"fen": OFF_BOOK_FEN, "moves": OFF_BOOK_MOVES},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["opening"]["name"] == "Sicilian Deep"
        assert data["opening"]["off_book"] is True


# --- сжатие базы дебютов ---

class TestOpeningsTransport:
    def test_gzip_reduces_payload_and_keeps_json(self):
        """База дебютов сжимается, но разворачивается в тот же JSON."""
        import json

        plain = client.get("/api/knowledge/openings", headers={"Accept-Encoding": "identity"})
        packed = client.get(
            "/api/knowledge/openings",
            headers={"Accept-Encoding": "gzip"},
        )

        assert plain.status_code == packed.status_code == 200
        assert packed.headers.get("content-encoding") == "gzip"
        packed_size = int(packed.headers["content-length"])
        assert packed_size < len(plain.content) // 2
        assert json.loads(packed.text)["openings"]
        assert packed.content == plain.content


# --- ETag базы дебютов ---

class TestOpeningsEtag:
    def test_etag_gives_304_on_repeat(self):
        first = client.get("/api/knowledge/openings")
        etag = first.headers.get("etag")
        assert etag

        second = client.get(
            "/api/knowledge/openings",
            headers={"If-None-Match": etag},
        )

        assert second.status_code == 304
        assert second.headers["etag"] == etag
        assert not second.content
