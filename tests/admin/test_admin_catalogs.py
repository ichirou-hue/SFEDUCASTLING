"""Тесты загрузки справочников (паззлы и дебюты) через админку."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import chess
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.routes import admin_catalogs as catalog_routes
from backend.models.user import User
from backend.services.catalog_validation import (
    validate_catalog_file,
    validate_catalog_payload,
)

START_PLACEMENT = chess.Board().board_fen()
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"


def _puzzle(puzzle_id: str, rating: int = 800) -> dict:
    return {
        "id": puzzle_id,
        "fen": "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
        "moves": "f7f8",
        "rating": rating,
        "themes": ["mate", "mateIn1"],
    }


def _opening(eco: str = "A00", name: str = "Test Opening", pgn: str = "1. e4") -> dict:
    return {
        "eco": eco,
        "name": name,
        "pgn": pgn,
        "moves": ["e2e4"],
        "fens": [START_PLACEMENT, AFTER_E4],
        "fen": AFTER_E4,
    }


def _payload(kind: str, items: list[dict]) -> dict:
    return {
        "source": "test-source",
        "puzzles" if kind == "puzzles" else "openings": items,
    }


def test_validate_puzzles_payload_accepts_valid_and_reports_errors():
    valid = validate_catalog_payload(
        "puzzles",
        json.dumps(_payload("puzzles", [_puzzle("p1"), _puzzle("p2", 1500)])),
    )
    assert valid["valid"] is True
    assert valid["error_count"] == 0
    assert valid["stats"] == {
        "count": 2,
        "min_rating": 800,
        "max_rating": 1500,
        "themes": 2,
    }
    assert [item["id"] for item in valid["examples"]] == ["p1", "p2"]

    bad_json = validate_catalog_payload("puzzles", "{not json")
    assert bad_json["valid"] is False
    assert "Некорректный JSON" in bad_json["errors"][0]

    duplicate_and_bad_move = validate_catalog_payload(
        "puzzles",
        json.dumps(
            _payload(
                "puzzles",
                [
                    _puzzle("p1"),
                    _puzzle("p1"),
                    {**_puzzle("p2"), "moves": "f7f9"},
                ],
            )
        ),
    )
    assert duplicate_and_bad_move["valid"] is False
    assert duplicate_and_bad_move["error_count"] >= 2
    assert any("повторяющийся id" in message for message in duplicate_and_bad_move["errors"])
    assert any("некорректная последовательность ходов" in message for message in duplicate_and_bad_move["errors"])

    no_list = validate_catalog_payload("puzzles", json.dumps({"puzzles": []}))
    assert no_list["valid"] is False


def test_validate_openings_payload_accepts_valid_and_reports_errors():
    valid = validate_catalog_payload("openings", json.dumps(_payload("openings", [_opening()])))
    assert valid["valid"] is True, valid["errors"]
    assert valid["stats"] == {"count": 1, "eco_codes": 1, "longest_line": 1}
    assert valid["examples"][0]["name"] == "Test Opening"

    cases = [
        (_opening(eco="Z99"), "некорректный код ECO"),
        (_opening(name=""), "не заполнено название"),
        ({**_opening(), "moves": ["e2e5"]}, "нелегален"),
        ({**_opening(), "fens": [START_PLACEMENT, START_PLACEMENT]}, "не совпадает"),
        ({**_opening(), "fen": START_PLACEMENT}, "поле fen не совпадает"),
    ]
    for opening, expected in cases:
        report = validate_catalog_payload(
            "openings", json.dumps(_payload("openings", [opening]))
        )
        assert report["valid"] is False, expected
        assert any(expected in message for message in report["errors"]), report["errors"]

    duplicate = validate_catalog_payload(
        "openings", json.dumps(_payload("openings", [_opening(), _opening()]))
    )
    assert duplicate["valid"] is False
    assert any("повторяющаяся линия" in message for message in duplicate["errors"])


def test_repository_catalogs_pass_validation():
    root = Path(__file__).resolve().parents[2]
    puzzles = validate_catalog_file("puzzles", root / "backend/knowledge/puzzles.json")
    openings = validate_catalog_file("openings", root / "backend/knowledge/openings.json")
    assert puzzles["valid"] is True, puzzles["errors"][:3]
    assert puzzles["stats"]["count"] > 2000
    assert openings["valid"] is True, openings["errors"][:3]
    assert openings["stats"]["count"] > 3000


@pytest.fixture
def isolated_catalogs(tmp_path, monkeypatch):
    puzzles_path = tmp_path / "puzzles.json"
    openings_path = tmp_path / "openings.json"
    puzzles_path.write_text(
        json.dumps(_payload("puzzles", [_puzzle("p1"), _puzzle("p2")])),
        encoding="utf-8",
    )
    openings_path.write_text(
        json.dumps(_payload("openings", [_opening()])),
        encoding="utf-8",
    )

    monkeypatch.setattr(state, "PUZZLES_PATH", str(puzzles_path))
    monkeypatch.setattr(state, "KNOWLEDGE_PATH", str(openings_path))
    monkeypatch.setattr(state, "puzzle_base", state.puzzle_base)
    monkeypatch.setattr(state, "knowledge_base", state.knowledge_base)
    assert state.load_puzzles() is True
    assert state.load_knowledge() is True

    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        catalog_routes,
        "record_audit_event",
        lambda event_type, **kwargs: events.append((event_type, kwargs)),
    )

    app = FastAPI()
    app.include_router(catalog_routes.router)
    admin = User(id=1, login="admin", role="admin")
    app.dependency_overrides[get_current_user] = lambda: admin
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client,
            app=app,
            puzzles_path=puzzles_path,
            openings_path=openings_path,
            events=events,
        )


def test_list_validate_and_download_catalogs(isolated_catalogs):
    client = isolated_catalogs.client
    listed = client.get("/api/admin/catalogs")
    assert listed.status_code == 200, listed.text
    catalogs = {item["kind"]: item for item in listed.json()["catalogs"]}
    assert set(catalogs) == {"puzzles", "openings"}
    assert catalogs["puzzles"]["loaded"] is True
    assert catalogs["puzzles"]["count"] == 2
    assert catalogs["puzzles"]["source"] == "test-source"
    assert catalogs["puzzles"]["file_exists"] is True
    assert catalogs["puzzles"]["backups"] == []
    assert catalogs["openings"]["count"] == 1

    new_payload = _payload("puzzles", [_puzzle("n1")])
    validated = client.post(
        "/api/admin/catalogs/puzzles/validate",
        files={"file": ("puzzles.json", json.dumps(new_payload).encode(), "application/json")},
    )
    assert validated.status_code == 200, validated.text
    report = validated.json()["report"]
    assert report["valid"] is True
    assert report["stats"]["count"] == 1
    # Проверка ничего не меняет на диске и в памяти.
    assert json.loads(isolated_catalogs.puzzles_path.read_text(encoding="utf-8"))["puzzles"][0]["id"] == "p1"
    assert len(state.puzzle_base["puzzles"]) == 2

    invalid = client.post(
        "/api/admin/catalogs/puzzles/validate",
        files={"file": ("bad.json", b"{oops", "application/json")},
    )
    assert invalid.status_code == 200
    assert invalid.json()["report"]["valid"] is False

    not_json = client.post(
        "/api/admin/catalogs/puzzles/validate",
        files={"file": ("puzzles.txt", b"{}", "text/plain")},
    )
    assert not_json.status_code == 415

    download = client.get("/api/admin/catalogs/puzzles/download")
    assert download.status_code == 200
    assert download.json()["puzzles"][0]["id"] == "p1"
    assert download.headers["cache-control"] == "no-store"

    assert client.get("/api/admin/catalogs/unknown/download").status_code == 404
    unknown_upload = client.post(
        "/api/admin/catalogs/unknown",
        files={"file": ("puzzles.json", b"{}", "application/json")},
    )
    assert unknown_upload.status_code == 404


def test_apply_catalog_backs_up_reloads_and_audits(isolated_catalogs, monkeypatch):
    client = isolated_catalogs.client
    old_text = isolated_catalogs.puzzles_path.read_text(encoding="utf-8")
    new_payload = _payload("puzzles", [_puzzle("n1"), _puzzle("n2"), _puzzle("n3")])

    applied = client.post(
        "/api/admin/catalogs/puzzles",
        files={"file": ("puzzles.json", json.dumps(new_payload).encode(), "application/json")},
    )
    assert applied.status_code == 200, applied.text
    body = applied.json()
    assert body["catalog"]["count"] == 3
    assert body["report"]["valid"] is True
    assert body["backup"].startswith("puzzles-")
    assert [item["id"] for item in json.loads(isolated_catalogs.puzzles_path.read_text(encoding="utf-8"))["puzzles"]] == [
        "n1",
        "n2",
        "n3",
    ]
    # Hot-reload: state сразу видит новые данные.
    assert len(state.puzzle_base["puzzles"]) == 3

    backups_dir = isolated_catalogs.puzzles_path.parent / "backups"
    backup = backups_dir / body["backup"]
    assert backup.read_text(encoding="utf-8") == old_text
    assert body["catalog"]["backups"][0]["filename"] == body["backup"]

    assert len(isolated_catalogs.events) == 1
    event_type, kwargs = isolated_catalogs.events[0]
    assert event_type == "admin.catalog_uploaded"
    assert kwargs["meta"]["kind"] == "puzzles"
    assert kwargs["meta"]["count"] == 3

    # Невалидный файл не применяется и не плодит бэкапы.
    invalid = client.post(
        "/api/admin/catalogs/puzzles",
        files={"file": ("puzzles.json", json.dumps(_payload("puzzles", [{"id": "x"}])).encode(), "application/json")},
    )
    assert invalid.status_code == 422
    assert "не применён" in invalid.json()["detail"]
    assert len(state.puzzle_base["puzzles"]) == 3
    assert len(list((isolated_catalogs.puzzles_path.parent / "backups").iterdir())) == 1

    # Дебюты применяются тем же путём.
    openings = client.post(
        "/api/admin/catalogs/openings",
        files={
            "file": (
                "openings.json",
                json.dumps(_payload("openings", [_opening()])).encode(),
                "application/json",
            )
        },
    )
    assert openings.status_code == 200, openings.text
    assert openings.json()["catalog"]["count"] == 1
    assert len(state.knowledge_base["openings"]) == 1


def test_backup_rotation_keeps_last_five(tmp_path):
    target = tmp_path / "puzzles.json"
    target.write_text("{}", encoding="utf-8")
    base = datetime(2026, 3, 1, 10, 0, 0, tzinfo=UTC)
    names = []
    for index in range(7):
        target.write_text(json.dumps({"version": index}), encoding="utf-8")
        names.append(catalog_routes._backup_catalog_file(target, base + timedelta(seconds=index)))
    backups = catalog_routes._backup_files(target)
    assert len(backups) == 5
    assert [item.name for item in backups] == list(reversed(names[-5:]))
    # Самая старая из сохранённых копий актуальна на момент 3-го бэкапа.
    assert json.loads(backups[-1].read_text(encoding="utf-8"))["version"] == 2


def test_apply_rolls_back_when_reload_fails(isolated_catalogs, monkeypatch):
    client = isolated_catalogs.client
    old_text = isolated_catalogs.puzzles_path.read_text(encoding="utf-8")
    monkeypatch.setattr(state, "load_puzzles", lambda: False)

    failed = client.post(
        "/api/admin/catalogs/puzzles",
        files={"file": ("puzzles.json", json.dumps(_payload("puzzles", [_puzzle("n1")])).encode(), "application/json")},
    )
    assert failed.status_code == 500
    assert "восстановлена предыдущая версия" in failed.json()["detail"]
    assert isolated_catalogs.puzzles_path.read_text(encoding="utf-8") == old_text


def test_catalog_upload_requires_admin(isolated_catalogs):
    app = isolated_catalogs.app
    app.dependency_overrides[get_current_user] = lambda: User(id=2, login="learner", role="learner")
    response = isolated_catalogs.client.post(
        "/api/admin/catalogs/puzzles/validate",
        files={"file": ("puzzles.json", b"{}", "application/json")},
    )
    assert response.status_code == 403
