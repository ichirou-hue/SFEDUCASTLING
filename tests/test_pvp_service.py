"""Independent rules and clock checks for the PvP room state machine."""

import time

from backend.services.pvp import PvpPlayer, PvpRoom


def make_room(base_time: int = 60, increment: int = 2) -> PvpRoom:
    return PvpRoom(
        game_id="ABCDE",
        white=PvpPlayer(1, "White", 1200),
        black=PvpPlayer(2, "Black", 1100),
        host_id=1,
        base_time=base_time,
        increment=increment,
    )


def test_room_starts_with_full_control_and_no_running_clock():
    room = make_room()
    state = room.public()

    assert state["fen"].startswith("rnbqkbnr/pppppppp")
    assert state["waiting_opponent"] is False
    assert state["white_time"] == 60
    assert state["clock_running"] is False


def test_random_side_is_only_a_supported_selection():
    from backend.services.pvp import PvpManager

    manager = PvpManager()
    room, color = manager.create(1, "Player", 1000, "random", 180, 2)

    assert color in {"white", "black"}
    assert room.color_of(1) == color
    assert len(room.game_id) == 5


def test_only_one_opponent_can_claim_the_open_seat():
    from backend.services.pvp import PvpManager

    manager = PvpManager()
    room, _ = manager.create(1, "Host", 1200, "white", 180, 2)

    assert room.waiting is True
    assert manager.claim(room, 2, "Guest", 1100) is True
    assert room.waiting is False
    assert manager.claim(room, 3, "Late guest", 1000) is False


def test_open_seat_does_not_publish_a_placeholder_rating():
    from backend.services.pvp import PvpManager

    manager = PvpManager()
    room, _ = manager.create(1, "Host", 1200, "white", 180, 2)

    assert room.public()["black_player"]["user_id"] is None
    assert room.public()["black_player"]["elo"] is None


def test_api_time_and_color_settings_are_validated():
    from pydantic import ValidationError

    from backend.api_gateway.routes.pvp import CreateRoomRequest

    assert CreateRoomRequest(color="random", time_control=600, increment=5).time_control == 600
    for payload in (
        {"color": "spectator", "time_control": 180, "increment": 2},
        {"color": "white", "time_control": 5, "increment": 2},
        {"color": "black", "time_control": 180, "increment": 100},
    ):
        try:
            CreateRoomRequest(**payload)
        except ValidationError:
            continue
        raise AssertionError(f"Invalid PvP settings were accepted: {payload}")


def test_legal_move_updates_position_history_and_increment():
    room = make_room()

    assert room.make_move("e2e4", time.monotonic()) is None
    state = room.public()

    assert state["turn"] == "black"
    assert state["moves"] == ["e4"]
    assert state["last_move"] == "e2e4"
    assert state["white_time"] > 61.9
    assert state["clock_running"] is True


def test_illegal_move_does_not_change_position():
    room = make_room()
    before = room.board.fen()

    assert room.make_move("e2e5", time.monotonic()) == "Недопустимый ход"
    assert room.board.fen() == before
    assert room.san_moves() == []


def test_checkmate_and_timeout_set_result():
    room = make_room()
    now = time.monotonic()
    for move in ("f2f3", "e7e5", "g2g4"):
        now += 1
        assert room.make_move(move, now) is None

    now += 1
    assert room.make_move("d8h4", now) is None
    assert room.game_over is True
    assert (room.result, room.reason) == ("0-1", "checkmate")

    timed = make_room(base_time=5, increment=0)
    timed.last_move_at = time.monotonic() - 6
    assert timed.update_clock(time.monotonic()) == "timeout_white"
    assert (timed.result, timed.reason) == ("0-1", "timeout")


def test_takeback_restores_position_without_refunding_thinking_time_or_bonus():
    room = make_room()
    start = room.board.fen()
    assert not room.takeback("takeback_offer", 1, 0, 100)
    assert room.make_move("e2e4", 100) is None
    assert not room.takeback("takeback_offer", 2, 1, 101)
    assert not room.takeback("takeback_offer", 3, 1, 101)
    assert room.takeback("takeback_offer", 1, 1, 101)
    assert not room.takeback("takeback_accept", 1, 2, 102)
    assert not room.takeback("takeback_accept", 2, 1, 102)
    assert room.takeback("takeback_cancel", 1, 2, 103)
    assert room.takeback("takeback_offer", 1, 3, 104)
    assert not room.takeback("takeback_accept", 2, 2, 105)
    room.update_clock(105)
    assert room.takeback("takeback_accept", 2, 4, 105)
    assert room.board.fen() == start and room.takeback_by is None
    room.update_clock(107)
    assert room.white_time == 58 and room.black_time == 55
    assert not room.takeback("takeback_accept", 2, 4, 108)


def test_reply_and_game_end_invalidate_takeback():
    room = make_room()
    room.make_move("e2e4", 100)
    assert room.takeback("takeback_offer", 1, room.revision, 100)
    room.make_move("d7d5", 102)
    assert room.takeback_by is None
    assert not room.takeback("takeback_accept", 2, room.revision, 102)
    room.draw_offered_by = 1
    assert not room.takeback("takeback_offer", 2, room.revision, 102)
    room.draw_offered_by = None
    assert room.takeback("takeback_offer", 2, room.revision, 102)
    room.end("1-0", "resignation")
    assert room.takeback_by is None
    assert not room.takeback("takeback_offer", 2, room.revision, 103)
