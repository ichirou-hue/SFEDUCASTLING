"""Тесты базы теоретических линий для дебютного слоя разбора."""

from __future__ import annotations

import json
from pathlib import Path

import chess

from scripts.build_opening_lines import SCHEMA_VERSION, build_lines

ROOT = Path(__file__).resolve().parents[2]
LINES_PATH = ROOT / "backend" / "knowledge" / "opening_lines.json"
OPENINGS_PATH = ROOT / "backend" / "knowledge" / "openings.json"
CORE_KEYS = ("id", "eco", "name", "moves", "san", "fens", "pgn", "plies")


def test_committed_lines_are_legal_and_consistent():
    payload = json.loads(LINES_PATH.read_text(encoding="utf-8"))

    assert payload["schema_version"] == SCHEMA_VERSION
    lines = payload["lines"]
    assert lines, "База линий не должна быть пустой"

    for line in lines:
        assert line["eco"]
        assert line["name"]
        assert line["plies"] == len(line["moves"]) == len(line["san"]) == len(line["fens"])

        board = chess.Board()
        for index, uci in enumerate(line["moves"]):
            move = chess.Move.from_uci(uci)
            assert move in board.legal_moves, (line["name"], uci)
            assert board.san(move) == line["san"][index]
            board.push(move)
            assert board.fen() == line["fens"][index]
        assert line["final_fen"] == line["fens"][-1]

    ids = [line["id"] for line in lines]
    assert len(ids) == len(set(ids))


def test_committed_lines_match_regeneration_from_openings():
    committed = json.loads(LINES_PATH.read_text(encoding="utf-8"))["lines"]
    openings = json.loads(OPENINGS_PATH.read_text(encoding="utf-8"))["openings"]
    generated = build_lines(openings, limit=len(committed), online=False, validate=False)

    def core(items):
        return [{key: line.get(key) for key in CORE_KEYS} for line in items]

    assert core(committed) == core(generated)


def test_build_lines_picks_deepest_variants_and_sorts_families():
    openings = [
        {
            "eco": "C50",
            "name": "Italian Game",
            "pgn": "1. e4 e5 2. Nf3 Nc6 3. Bc4",
            "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"],
        },
        {
            "eco": "C55",
            "name": "Italian Game: Two Knights Defense",
            "pgn": "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6",
            "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"],
        },
        {
            "eco": "C20",
            "name": "King's Pawn Game",
            "pgn": "1. e4 e5 2. d4 exd4",
            "moves": ["e2e4", "e7e5", "d2d4", "e5d4"],
        },
    ]

    lines = build_lines(openings, limit=10, min_plies=4, online=False, validate=False)
    by_family = {line["id"]: line for line in lines}

    # Одно семейство -> одна самая глубокая линия (Two Knights, 6 полуходов).
    italian = [line for line in lines if line["name"].startswith("Italian Game")]
    assert len(italian) == 1
    assert italian[0]["eco"] == "C55"
    assert italian[0]["plies"] == 6

    # Семейство сценарных линий сортируется по ECO в итоговом файле.
    assert [line["eco"] for line in lines] == sorted(line["eco"] for line in lines)
    assert all(set(line) >= {"id", "pgn", "moves", "san", "fens", "final_fen"} for line in by_family.values())


def test_build_lines_skips_illegal_moves():
    openings = [
        {
            "eco": "A00",
            "name": "Broken Line",
            "pgn": "1. e4 e5",
            "moves": ["e2e4", "e2e4", "d1h5", "e8f7"],
        }
    ]
    assert build_lines(openings, limit=5, min_plies=2, online=False, validate=False) == []
