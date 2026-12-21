"""Tests for parent_report service and router."""

from datetime import UTC, datetime, timedelta

from backend.services.parent_report import build_report
from backend.services.phase_accuracy import _player_outcome
from backend.models.game import Game
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.user_activity_day import UserActivityDay


def _make_game(
    result="1-0",
    white="player",
    black="AI",
    created_at=None,
):
    g = Game(
        result=result,
        white=white,
        black=black,
    )
    if created_at is not None:
        from sqlalchemy import func
        g.created_at = created_at
    return g


def _make_attempt(
    correct=True,
    hint_used=False,
    created_at=None,
):
    a = PuzzleAttempt(
        correct=correct,
        hint_used=hint_used,
    )
    if created_at is not None:
        a.created_at = created_at
    return a


def _make_activity_day(
    activity_date=None,
):
    a = UserActivityDay(
        activity_date=activity_date or date.today(),
    )
    return a


def test_build_report_empty():
    """Empty data -> нули и нейтральный summary без падений."""
    report = build_report(
        games=[],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=datetime.now(UTC),
    )
    assert report["period_days"] == 7
    assert report["games"] == 0
    assert report["wins"] == 0
    assert report["losses"] == 0
    assert report["draws"] == 0
    assert report["puzzles_solved"] == 0
    assert report["puzzles_total"] == 0
    assert report["accuracy_by_phase"] == {}
    assert report["weakest_phase"] is None
    assert report["weakest_topic"] is None
    assert report["active_days"] == 0
    assert report["streak"] == 0
    # Нейтральный summary без выдуманных оценок
    assert "побед" not in report["summary"]
    assert "поражений" not in report["summary"]
    assert "задач" not in report["summary"]


def test_build_report_with_games():
    """Games are counted with wins/losses/draws based on player outcome."""
    from sqlalchemy import func
    from backend.services.local_time import LOCAL_TZ, to_local_date

    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
    game_win = _make_game(result="1-0", white="player", black="AI", created_at=now)
    game_loss = _make_game(result="0-1", white="player", black="AI", created_at=now)
    game_draw = _make_game(result="1/2-1/2", white="player", black="AI", created_at=now)
    game_unknown = _make_game(result="*", white="player", black="AI", created_at=now)

    report = build_report(
        games=[game_win, game_loss, game_draw, game_unknown],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=now,
    )

    # Игрок как white -> result 1-0 = win, 0-1 = loss
    assert report["games"] == 3  # only games with valid results
    assert report["wins"] == 1
    assert report["losses"] == 1
    assert report["draws"] == 1


def test_build_report_player_is_black():
    """When player is black, outcomes invert."""
    from sqlalchemy import func

    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
    game_win_black = _make_game(result="0-1", white="AI", black="player", created_at=now)
    game_loss_black = _make_game(result="1-0", white="AI", black="player", created_at=now)

    report = build_report(
        games=[game_win_black, game_loss_black],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=now,
    )

    # player_is_black: white="AI" (not user), black="player" -> player is black
    # result 0-1 when player is black -> player won
    # result 1-0 when player is black -> player lost
    assert report["wins"] == 1
    assert report["losses"] == 1


def test_build_report_weakest_phase_by_min_accuracy():
    """weakest_phase выбрать по минимальной accuracy_percent среди этапов с moves_scored >= 3."""
    from sqlalchemy import func

    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)

    # Создаем игры с разной точностью по этапам
    game_opening = _make_game()
    # manually set phase report values
    report = build_report(
        games=[game_opening],
        attempts=[],
        activity_days=[],
        phase_report={"debut": 0.85, "middlegame": 0.65, "endgame": 0.90},
        weak_topics={},
        now=now,
    )

    # weakest_phase should be middlegame (lowest accuracy 0.65)
    assert report["weakest_phase"] == "middlegame"


def test_build_report_weakest_topic():
    """weakest_topic выбрать с минимальной точностью среди тем."""
    report = build_report(
        games=[],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={"opening": 0.70, "middlegame": 0.55, "endgame": 0.80},
        now=datetime.now(UTC),
    )

    # weakest_topic should be middlegame (0.55)
    assert report["weakest_topic"] == "middlegame"


def test_build_report_active_days():
    """active_days считать по дням UserActivityDay."""
    from datetime import date

    today = date(2026, 12, 21)

    # 5 дней активности
    activity_days = [
        _make_activity_day(activity_date=today - timedelta(days=i))
        for i in range(5)
    ]

    report = build_report(
        games=[],
        attempts=[],
        activity_days=activity_days,
        phase_report={},
        weak_topics={},
        now=datetime.now(UTC),
    )

    assert report["active_days"] == 5


def test_build_report_streak():
    """streak считать текущую серию побед."""
    now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)

    # Три победы подряд
    game1 = _make_game(result="1-0", white="player", black="AI", created_at=now)
    game2 = _make_game(result="1-0", white="player", black="AI", created_at=now)
    game3 = _make_game(result="1-0", white="player", black="AI", created_at=now)
    # Поражение прерывает серию
    game4 = _make_game(result="0-1", white="player", black="AI", created_at=now)

    report = build_report(
        games=[game1, game2, game3, game4],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=now,
    )

    # Текущая серия прервалась на поражении = 3
    assert report["streak"] == 3


def test_build_report_summary_no_data():
    """Empty data summary is neutral."""
    report = build_report(
        games=[],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=datetime.now(UTC),
    )
    # Summary should not contain fabricated evaluations
    # Only mentions real counts, not "слабый", "сильный" и т.д.
    assert "слабее всего" not in report["summary"]
    assert "найлучший" not in report["summary"]


def test_build_report_30_days_period():
    """Period of 30 days when day >= 25."""
    # When day >= 25, period should be 30
    from datetime import datetime

    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)  # 25th day
    game = _make_game(result="1-0", white="player", black="AI", created_at=now)

    report = build_report(
        games=[game],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=now,
    )

    # Since day=25 >= 25, period should be 30
    assert report["period_days"] == 30


def test_build_report_7_days_period():
    """Period of 7 days when day < 25."""
    from datetime import datetime

    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)  # 20th day
    game = _make_game(result="1-0", white="player", black="AI", created_at=now)

    report = build_report(
        games=[game],
        attempts=[],
        activity_days=[],
        phase_report={},
        weak_topics={},
        now=now,
    )

    # Since day=20 < 25, period should be 7
    assert report["period_days"] == 7