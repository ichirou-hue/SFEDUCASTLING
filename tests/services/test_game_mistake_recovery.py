"""Regression tests for legacy error recovery (no Stockfish subprocess needed)."""

from types import SimpleNamespace

import chess

from backend.services.game_mistake_recovery import (
    _needs_evaluation,
    _validate_import,
    player_color,
    rows_to_create,
)


def make_game(white='player', black='AI', first_before=0., first_after=-550.):
    board = chess.Board()
    m1 = SimpleNamespace(
        id=11, move_no=1, fen=board.fen(), uci='f2f3', san='f3', turn='w',
        ev_before=first_before, ev_after=first_after, eval_raw={'mate': None},
    )
    board.push_uci('f2f3')
    m2 = SimpleNamespace(
        id=12, move_no=2, fen=board.fen(), uci='e7e5', san='e5', turn='b',
        ev_before=-550., ev_after=-400., eval_raw={'mate': None},
    )
    return SimpleNamespace(id=42, user_id=7, white=white, black=black, moves=[m1, m2])


def test_old_scored_white_blunder_is_recovered_once():
    game = make_game()
    rows = rows_to_create(game)
    assert len(rows) == 1
    assert rows[0]['game_move_id'] == 11
    assert rows[0]['game_id'] == 42
    assert rows[0]['fen_before'] == chess.STARTING_FEN
    assert rows[0]['played_move_uci'] == 'f2f3'
    assert rows[0]['player_color'] == 'w'
    assert rows[0]['classification'] == 'blunder'
    assert rows_to_create(game, {11}) == []


def test_own_moves_only_and_unscored_games_remain_unclassified():
    game = make_game(white='AI', black='player')
    # The first move is a huge white mistake, but doesn't belong to the user.
    game.moves[1].ev_before = 0
    game.moves[1].ev_after = 500
    rows = rows_to_create(game)
    assert len(rows) == 1
    assert rows[0]['game_move_id'] == 12
    assert rows[0]['player_color'] == 'b'
    assert rows[0]['loss_cp'] == 500
    game.moves[1].ev_after = None
    assert _needs_evaluation(game)
    assert rows_to_create(game) == []


def test_recovery_refuses_anonymous_and_invalid_legacy_positions():
    game = make_game()
    game.user_id = None
    assert rows_to_create(game) == []
    game.user_id = 7
    game.moves[0].fen = 'bad FEN'
    assert rows_to_create(game) == []
    game.moves[0].fen = chess.STARTING_FEN
    game.moves[0].uci = 'e7e5'
    assert rows_to_create(game) == []


def test_local_game_import_checks_sequence_legality_and_limits():
    assert _validate_import({'moves': ['e2e4', 'e7e5', 'g1f3']})
    assert not _validate_import({'moves': ['e7e5', 'e2e4']})
    assert not _validate_import({'moves': ['e2e4']})
    assert not _validate_import({'moves': ['e2e4', 'nope']})
    assert not _validate_import({'moves': ['e2e4', 'e7e5'] * 125})


def test_role_detection():
    game = make_game(white='AI', black='player')
    assert player_color(game) == 'b'
    game.white, game.black = 'player', 'AI'
    assert player_color(game) == 'w'
    game.white, game.black = 'maia', 'stockfish'
    assert player_color(game) is None
