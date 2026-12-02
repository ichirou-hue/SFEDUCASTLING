"""Тесты дерева дебютных линий: локальная база + слияние с Lichess."""

from unittest.mock import patch

import chess
import pytest

from backend.services import opening_explorer

START_FEN = chess.Board().fen()


def _entry(eco: str, name: str, sans: list[str], name_ru: str = "") -> dict:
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


SMALL_BASE = {
    "openings": [
        _entry("B00", "King's Pawn Game", ["e4"], "Дебют королевской пешки"),
        _entry("B20", "Sicilian Defense", ["e4", "c5"], "Сицилианская защита"),
        _entry(
            "B50",
            "Sicilian Defense: Modern Variations",
            ["e4", "c5", "Nf3", "d6", "d4"],
            "Сицилианская защита: современные варианты",
        ),
        _entry("A40", "Queen's Pawn Game", ["d4"], "Дебют ферзевой пешки"),
        _entry("C00", "French Defense", ["e4", "e6"], "Французская защита"),
    ]
}


# Редкий первый ход стоит в базе раньше e4: порядок продолжений должен
# задавать не порядок базы, а число линий с этим ходом.
RARE_FIRST_BASE = {
    "openings": [
        _entry("A00", "Amar Opening", ["Nh3"], "Дебют Амара"),
        _entry("A40", "Queen's Pawn Game", ["d4"], "Дебют ферзевой пешки"),
        _entry("B00", "King's Pawn Game", ["e4"], "Дебют королевской пешки"),
        _entry("B20", "Sicilian Defense", ["e4", "c5"], "Сицилианская защита"),
        _entry("C20", "King's Pawn Game: Open Game", ["e4", "e5"], "Открытая игра"),
    ]
}


@pytest.fixture(autouse=True)
def _reset():
    opening_explorer.reset_cache()
    yield
    opening_explorer.reset_cache()


@pytest.fixture
def base():
    with patch("backend.api_gateway.state.knowledge_base", SMALL_BASE):
        yield SMALL_BASE


def test_start_position_lists_all_first_moves(base):
    data = opening_explorer.explore(START_FEN, online=False)

    assert data["source"] == "local"
    assert data["stats_available"] is False
    assert [move["san"] for move in data["moves"]] == ["e4", "d4"]
    assert data["moves"][0]["name"] == "King's Pawn Game"
    assert data["opening"] is None


def test_local_moves_are_ordered_by_popularity_not_base_order():
    """Редкий ход из начала базы не должен становиться топовым продолжением."""
    with patch("backend.api_gateway.state.knowledge_base", RARE_FIRST_BASE):
        data = opening_explorer.explore(START_FEN, online=False)

    assert [move["san"] for move in data["moves"]] == ["e4", "Nh3", "d4"]
    assert data["top_move"]["san"] == "e4"


def test_top_move_and_top_line_follow_the_book(base):
    data = opening_explorer.explore(START_FEN, online=False)

    top_move = data["top_move"]
    assert top_move is not None
    assert top_move == data["moves"][0]
    assert top_move["san"] == "e4"
    assert data["top_line"][0] == top_move["san"]
    assert data["top_line"] == ["e4", "c5", "Nf3", "d6", "d4"]


def test_continuations_are_named_for_resulting_position(base):
    after_e4 = chess.Board()
    after_e4.push_san("e4")

    data = opening_explorer.explore(after_e4.fen(), online=False)

    assert [move["san"] for move in data["moves"]] == ["c5", "e6"]
    assert data["opening"]["name"] == "King's Pawn Game"
    assert data["opening"]["name_ru"] == "Дебют королевской пешки"
    assert data["moves"][0]["name"] == "Sicilian Defense"
    assert data["fen"] == after_e4.fen()
    after_c5 = after_e4.copy()
    after_c5.push_san("c5")
    assert data["moves"][0]["fen"] == after_c5.fen()


def test_deeper_line_is_not_used_as_name_for_its_start(base):
    after_e4 = chess.Board()
    after_e4.push_san("e4")
    after_c5 = after_e4.copy()
    after_c5.push_san("c5")

    data = opening_explorer.explore(after_c5.fen(), online=False)

    assert [move["san"] for move in data["moves"]] == ["Nf3"]
    assert data["opening"]["name"] == "Sicilian Defense"


def test_masters_stats_are_merged_and_sorted(base):
    masters = {
        "white": 30,
        "draws": 15,
        "black": 5,
        "opening": None,
        "moves": [
            {
                "uci": "e2e4",
                "san": "e4",
                "white": 20,
                "draws": 10,
                "black": 5,
                "averageRating": 2400,
                "opening": {"eco": "B00", "name": "King's Pawn Game"},
            },
            {
                "uci": "d2d4",
                "san": "d4",
                "white": 10,
                "draws": 5,
                "black": 0,
                "averageRating": 2380,
                "opening": {"eco": "A40", "name": "Queen's Pawn Game"},
            },
        ],
    }

    with patch.object(opening_explorer, "fetch_masters", return_value=masters):
        data = opening_explorer.explore(START_FEN, online=True)

    assert data["source"] == "lichess"
    assert data["stats_available"] is True
    assert data["total_games"] == 50
    assert data["moves"][0]["san"] == "e4"
    assert data["moves"][0]["games"] == 35
    assert data["moves"][0]["white"] == 20
    assert data["moves"][0]["average_rating"] == 2400
    assert data["moves"][1]["games"] == 15


def test_masters_only_works_without_local_base():
    masters = {
        "white": 5,
        "draws": 3,
        "black": 2,
        "opening": {"eco": "B00", "name": "King's Pawn Game"},
        "moves": [
            {
                "uci": "e2e4",
                "san": "e4",
                "white": 5,
                "draws": 3,
                "black": 2,
                "averageRating": 2500,
                "opening": {"eco": "B00", "name": "King's Pawn Game"},
            }
        ],
    }

    with (
        patch("backend.api_gateway.state.knowledge_base", None),
        patch.object(opening_explorer, "fetch_masters", return_value=masters),
    ):
        data = opening_explorer.explore(START_FEN, online=True)

    assert data["source"] == "lichess"
    assert data["opening"]["name"] == "King's Pawn Game"
    assert [move["san"] for move in data["moves"]] == ["e4"]
    assert data["moves"][0]["fen"] != ""


def test_offline_without_base_returns_soft_error():
    with patch("backend.api_gateway.state.knowledge_base", None):
        data = opening_explorer.explore(START_FEN, online=False)

    assert data["moves"] == []
    assert data["source"] == "local"
    assert data["error"]


def test_masters_failure_falls_back_to_local(base):
    with patch.object(opening_explorer, "fetch_masters", return_value=None):
        data = opening_explorer.explore(START_FEN, online=True)

    assert data["source"] == "local"
    assert data["stats_available"] is False
    assert [move["san"] for move in data["moves"]] == ["e4", "d4"]
    assert data["error"] is None


def test_masters_response_is_cached(base):
    masters = {"white": 1, "draws": 0, "black": 0, "opening": None, "moves": []}

    with patch.object(opening_explorer, "fetch_masters", return_value=masters) as fetch:
        opening_explorer.explore(START_FEN, online=True)
        opening_explorer.explore(START_FEN, online=True)

    assert fetch.call_count == 1


def test_search_finds_lines_by_name_and_returns_moves(base):
    data = opening_explorer.search_openings("sicilian")

    assert data["total"] == 2
    names = {item["name"] for item in data["openings"]}
    assert names == {"Sicilian Defense", "Sicilian Defense: Modern Variations"}
    deep = next(item for item in data["openings"] if item["name"].endswith("Modern Variations"))
    assert deep["line"] == ["e4", "c5", "Nf3", "d6", "d4"]
    assert len(deep["fens"]) == 5
    assert deep["fens"][-1] == deep["fen"]


def test_search_requires_base():
    with patch("backend.api_gateway.state.knowledge_base", None):
        data = opening_explorer.search_openings("sicilian")

    assert data["openings"] == []
    assert data["error"] == "База знаний не загружена"


def test_message_explains_position_outside_the_book():
    """Позиция с продолжениями, но без линии ECO, не должна молчать.

    Раньше ``message`` оставался None, и фронтенд подставлял «Дебют не
    найден в базе», хотя дебют просто вышел из книги.
    """
    assert opening_explorer._explorer_message({"name": "x"}, None) is None
    assert (
        opening_explorer._explorer_message(None, "нет продолжений")
        == "нет продолжений"
    )
    message = opening_explorer._explorer_message(None, None)
    assert "вне книги" in message
    assert "не найден" not in message.lower()


def test_invalid_fen_is_reported():
    data = opening_explorer.explore("not-a-fen", online=False)

    assert data["moves"] == []
    assert data["error"] == "Некорректный FEN"
