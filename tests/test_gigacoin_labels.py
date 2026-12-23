"""Русские заголовки журнала GigaCoin."""

from backend.services.gigacoin_labels import REASON_TITLES, describe


def test_reasons_written_by_backend_have_readable_titles():
    for reason in (
        "training_first",
        "training_repeat",
        "active_streak",
        "puzzle_streak",
    ):
        assert reason in REASON_TITLES
        assert describe(reason) != reason


def test_unknown_reason_is_returned_as_is():
    assert describe("some_unknown_reason") == "some_unknown_reason"
