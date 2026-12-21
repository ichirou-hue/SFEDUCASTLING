from types import SimpleNamespace

import pytest

from backend.services.training_checker import TrainingCheckError, check_training_task


def make_task(**overrides):
    data = {
        "id": 1,
        "task_type": "select_squares",
        "fen": "7k/8/8/8/4N3/8/8/K7 w - - 0 1",
        "source_square": "e4",
        "payload": {"mode": "all_legal_moves"},
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_knight_center_all_squares():
    task = make_task()
    result = check_training_task(
        task,
        {
            "selected_squares": [
                "c3",
                "c5",
                "d2",
                "d6",
                "f2",
                "f6",
                "g3",
                "g5",
            ]
        },
    )
    assert result.correct is True
    assert result.score == 1.0


def test_knight_center_partial_answer():
    task = make_task()
    result = check_training_task(task, {"selected_squares": ["c3", "c5"]})
    assert result.correct is False
    assert 0 < result.score < 1


def test_knight_capture_mode():
    task = make_task(
        fen="7k/8/8/2r3b1/4N3/8/8/K7 w - - 0 1",
        payload={"mode": "capture_squares"},
    )
    result = check_training_task(task, {"selected_squares": ["c5", "g5"]})
    assert result.correct is True


def test_make_move_rejects_any_legal_move():
    """make_move не должен принимать «любой ход»: это бессмысленная проверка."""
    import pytest

    from backend.services.training_checker import TrainingCheckError

    task = make_task(
        task_type="make_move",
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        source_square="g1",
        payload={"mode": "any_legal_move"},
    )
    with pytest.raises(TrainingCheckError):
        check_training_task(task, {"move": "g1f3"})


def test_make_move_accepted_moves_rejects_other_legal_move():
    task = make_task(
        task_type="make_move",
        fen="7k/8/8/8/8/8/8/R6K w - - 0 1",
        source_square="a1",
        payload={"mode": "accepted_moves", "accepted_moves": ["a1a8"]},
    )

    wrong = check_training_task(task, {"move": "a1a2"})
    right = check_training_task(task, {"move": "a1a8"})

    assert wrong.correct is False
    assert right.correct is True


def _stars_task(**overrides):
    """Задание сбора звёзд: конь e4, звёзды f6 и g4, кругом свои пешки."""
    data = {
        "id": 2,
        "task_type": "collect_stars",
        "fen": "7k/8/8/4PP2/4N3/8/8/K7 w - - 0 1",
        "source_square": None,
        "payload": {"apples": ["f6", "g4"], "nb_moves": 2, "piece": "N"},
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_collect_stars_knight_jumps_blockers():
    task = _stars_task()
    result = check_training_task(task, {"moves": ["e4f6", "f6g4"]})
    assert result.correct is True
    assert result.score == 1.0
    assert result.details["stars"] == 3
    assert result.details["collected"] == ["f6", "g4"]
    assert result.details["moves_used"] == 2
    assert result.expected == {"nb_moves": 2}


def test_collect_stars_extra_move_collects_nothing():
    task = _stars_task()
    result = check_training_task(task, {"moves": ["e4f6", "f6g4", "g4f2"]})
    assert result.correct is False
    assert result.score == 0.0
    assert result.feedback == "Ход 3 не собирает звезду"


def test_collect_stars_too_few_moves_raises():
    """nb_moves меньше числа звёзд - ошибка в данных, а не «2 звезды»."""
    task = _stars_task(
        payload={"apples": ["f6", "g4", "h2"], "nb_moves": 2, "piece": "N"},
    )
    with pytest.raises(TrainingCheckError, match="nb_moves"):
        check_training_task(task, {"moves": ["e4f6", "f6g4", "g4h2"]})


def test_collect_stars_star_on_edge_rank_raises():
    """Звезда на 1-й или 8-й горизонтали ломает FEN в UI (chess.js)."""
    task = _stars_task(
        payload={"apples": ["a8", "g4"], "nb_moves": 2, "piece": "N"},
    )
    with pytest.raises(TrainingCheckError, match="крайней горизонтали"):
        check_training_task(task, {"moves": ["e4g4", "g4f6"]})


def test_collect_stars_good_task_still_gets_three_stars():
    task = _stars_task()
    result = check_training_task(task, {"moves": ["e4f6", "f6g4"]})
    assert result.correct is True
    assert result.details["stars"] == 3
    assert result.score == 1.0


def test_collect_stars_illegal_move_raises():
    task = _stars_task()
    with pytest.raises(TrainingCheckError):
        check_training_task(task, {"moves": ["e4h8"]})


def test_collect_stars_star_on_occupied_square_raises():
    task = _stars_task(
        payload={"apples": ["e5", "f6"], "nb_moves": 2, "piece": "N"},
    )
    with pytest.raises(TrainingCheckError):
        check_training_task(task, {"moves": ["e4f6", "f6e4"]})


def test_choose_option():
    task = make_task(
        task_type="choose_option",
        source_square=None,
        payload={
            "options": [
                {"id": "mate", "label": "Мат"},
                {"id": "stalemate", "label": "Пат"},
            ],
            "correct_option": "mate",
        },
    )

    wrong = check_training_task(task, {"option": "stalemate"})
    right = check_training_task(task, {"option": "mate"})

    assert wrong.correct is False
    assert wrong.score == 0.0
    assert right.correct is True
    assert right.score == 1.0


@pytest.mark.parametrize(("moves", "expected", "complete"), [
    (["e4c3"], 0, False),
    (["e4f6"], 2, False),
    (["e4c3", "c3e4", "e4f6", "f6g4"], 2, True),
    (["e4f6", "f6g4"], 3, True),
])
def test_star_tiers(moves, expected, complete):
    result = check_training_task(_stars_task(), {"moves": moves})
    assert result.details["stars"] == expected
    assert result.correct is complete
    assert result.score == round(expected / 3, 2)


def test_one_star_for_less_than_half():
    task = _stars_task(payload={"apples": ["f6", "g4", "e3"], "nb_moves": 3, "piece": "N"})
    result = check_training_task(task, {"moves": ["e4f6"]})
    assert result.details["stars"] == 1
    assert result.correct is False


def test_star_task_requires_the_requested_piece():
    with pytest.raises(TrainingCheckError, match="фигуру задания"):
        check_training_task(_stars_task(), {"moves": ["a1a2"]})
