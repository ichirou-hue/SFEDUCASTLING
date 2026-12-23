"""Regression tests for the Windows launcher without changing local services."""

from unittest.mock import MagicMock, patch

import pytest

from scripts import check_running_server, ensure_local_postgres


@pytest.mark.parametrize("url", ["sqlite:///test.db", "postgresql://db.example/test"])
def test_skip_nonlocal_cluster(monkeypatch, url):
    monkeypatch.setenv("DATABASE_URL", url)
    with patch.object(ensure_local_postgres.subprocess, "run") as run:
        assert ensure_local_postgres.main() == 0
        run.assert_not_called()


@pytest.mark.parametrize("port, expected", [("5432", 1), ("5433", 0)])
def test_start_only_matching_cluster(monkeypatch, port, expected):
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost:5433/test")
    monkeypatch.setenv("ProgramFiles", "programs")
    with (
        patch.object(ensure_local_postgres.Path, "is_file", return_value=True),
        patch.object(ensure_local_postgres.subprocess, "check_output", return_value=port),
        patch.object(ensure_local_postgres.subprocess, "run") as run,
    ):
        run.side_effect = [MagicMock(returncode=code) for code in (2, 3, 0, 0)]
        assert ensure_local_postgres.main() == expected
        starts = [call for call in run.call_args_list if call.args[0][1] == "start"]
        assert len(starts) == int(port == "5433")


def test_reuse_ready_cluster(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost:5433/test")
    monkeypatch.setenv("ProgramFiles", "programs")
    with (
        patch.object(ensure_local_postgres.Path, "is_file", return_value=True),
        patch.object(ensure_local_postgres.subprocess, "run") as run,
    ):
        run.return_value.returncode = 0
        assert ensure_local_postgres.main() == 0
        run.assert_called_once()
        assert "5433" in run.call_args.args[0]


@pytest.mark.parametrize("title, expected", [(b"GIGACHESS", 0), (b"SFEDUCASTLING", 0), (b"Other", 2)])
def test_identify_server(title, expected):
    with patch.object(check_running_server.socket, "create_connection"), patch.object(check_running_server, "urlopen") as get:
        get.return_value.__enter__.return_value.read.return_value = b"<title>" + title + b"</title>"
        assert check_running_server.main() == expected
