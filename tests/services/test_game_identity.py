"""Game-finish deduplication without the external chess engine dependency."""

from backend.services.game_identity import game_fingerprint


SAMPLE = dict(
    engine="maia3", elo=1500, result="0-1", status="resigned",
    white="player", black="AI", moves=["e2e4", "e7e5"],
)


def test_retry_of_same_game_uses_one_key():
    a = game_fingerprint(**SAMPLE, client_game_id="game_1")
    b = game_fingerprint(**SAMPLE, client_game_id="game_1")
    assert a == b
    assert len(a) == 64


def test_two_actual_games_with_identical_moves_are_not_merged():
    a = game_fingerprint(**SAMPLE, client_game_id="game_1")
    b = game_fingerprint(**SAMPLE, client_game_id="game_2")
    assert a != b


def test_legacy_client_remains_idempotent():
    a = game_fingerprint(**SAMPLE, client_game_id=None)
    b = game_fingerprint(**SAMPLE, client_game_id=None)
    assert a == b
    assert a != game_fingerprint(**{**SAMPLE, "moves": ["d2d4", "d7d5"]}, client_game_id=None)


def test_player_color_changes_identity():
    a = game_fingerprint(**SAMPLE, client_game_id="game_1")
    b = game_fingerprint(**{**SAMPLE, "white": "AI", "black": "player"}, client_game_id="game_1")
    assert a != b
