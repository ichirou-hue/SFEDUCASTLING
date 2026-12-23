"""Тесты формирования недельного плана обучения (week_plan)."""

from backend.services.week_plan import build_week_plan


def _phase_report(**overrides):
    """Отчёт по этапам с нулевыми данными по умолчанию."""
    report = {
        "phases": [
            {
                "key": "opening",
                "label": "Дебют",
                "moves_scored": 0,
                "accuracy_percent": None,
                "errors_per_100_moves": None,
                "counts": {"inaccuracy": 0, "mistake": 0, "blunder": 0},
            },
            {
                "key": "middlegame",
                "label": "Миттельшпиль",
                "moves_scored": 0,
                "accuracy_percent": None,
                "errors_per_100_moves": None,
                "counts": {"inaccuracy": 0, "mistake": 0, "blunder": 0},
            },
            {
                "key": "endgame",
                "label": "Эндшпиль",
                "moves_scored": 0,
                "accuracy_percent": None,
                "errors_per_100_moves": None,
                "counts": {"inaccuracy": 0, "mistake": 0, "blunder": 0},
            },
        ],
        "games_analyzed": 0,
    }
    for key, value in overrides.items():
        phase = next(p for p in report["phases"] if p["key"] == key)
        phase.update(value)
    return report


def _opening_report(families=None):
    """Отчёт по дебютам (пустой по умолчанию)."""
    return {
        "total_games": 0,
        "without_opening": 0,
        "families": families or [],
    }


def _weak_topics(topics=None):
    return topics or []


TODAY = "2026-12-21"


def test_empty_plan_contains_fallback_task():
    # Данных нет (все нули): план должен содержать fallback-задачу про
    # партии с часами и не содержать задач про этапы/дебюты/темы.
    plan = build_week_plan(
        _phase_report(), _opening_report(), _weak_topics(), today=TODAY
    )
    assert len(plan) == 1
    task = plan[0]
    assert task["code"] == "clock_games"
    assert "3" in task["target"]
    assert task["target"].startswith("3 партии")


def test_worst_phase_selected_by_errors_per_100_moves():
    # Миттельшпиль 25 ошибок/100 ходов > эндшпиль 40: выбирать должен
    # этап с максимальным errors_per_100_moves, то есть эндшпиль.
    plan = build_week_plan(
        _phase_report(
            middlegame={"errors_per_100_moves": 25.0},
            endgame={"errors_per_100_moves": 40.0},
        ),
        _opening_report(),
        _weak_topics(),
        today=TODAY,
    )
    phase_tasks = [t for t in plan if t["code"].startswith("phase_")]
    assert len(phase_tasks) == 1
    assert phase_tasks[0]["code"] == "phase_endgame"
    assert "40" in phase_tasks[0]["why"]
    assert phase_tasks[0]["target"] == "5 задач на этот этап"


def test_phase_below_threshold_not_included():
    # 15 ошибок/100 ходов < порога 20: задачи про этап быть не должно.
    plan = build_week_plan(
        _phase_report(middlegame={"errors_per_100_moves": 15.0}),
        _opening_report(),
        _weak_topics(),
        today=TODAY,
    )
    assert not [t for t in plan if t["code"].startswith("phase_")]


def test_opening_requires_three_games():
    # Дебют с games < 3 не должен попадать в план, даже при 0% побед.
    families = [
        {"family": "B00", "games": 2, "win_percent": 0.0},
        {"family": "C50", "games": 5, "win_percent": 20.0},
    ]
    plan = build_week_plan(
        _phase_report(), _opening_report(families), _weak_topics(), today=TODAY
    )
    opening_tasks = [t for t in plan if t["code"].startswith("opening_")]
    assert len(opening_tasks) == 1
    assert opening_tasks[0]["code"] == "opening_C50"
    assert "20" in opening_tasks[0]["why"]
    assert opening_tasks[0]["target"] == "повторить линию в тренажёре"


def test_opening_below_three_games_skipped():
    # Только дебют с games < 3: в плане остаётся лишь fallback-задача.
    families = [{"family": "B00", "games": 2, "win_percent": 0.0}]
    plan = build_week_plan(
        _phase_report(), _opening_report(families), _weak_topics(), today=TODAY
    )
    assert not [t for t in plan if t["code"].startswith("opening_")]
    assert plan[0]["code"] == "clock_games"


def test_weak_topic_first_by_priority():
    # Первая слабая тема попадает в план как «10 задач темы».
    topics = [
        {"slug": "pins", "title": "Связки", "accuracy": 30.0},
        {"slug": "forks", "title": "Вилки", "accuracy": 35.0},
    ]
    plan = build_week_plan(
        _phase_report(), _opening_report(), _weak_topics(topics), today=TODAY
    )
    topic_tasks = [t for t in plan if t["code"].startswith("topic_")]
    assert len(topic_tasks) == 1
    assert topic_tasks[0]["code"] == "topic_pins"
    assert topic_tasks[0]["target"] == "10 задач темы"
    assert "30" in topic_tasks[0]["why"]


def test_task_order_stable_for_same_input():
    # Порядок задач должен быть одинаковым при повторном вызове.
    phases = _phase_report(
        middlegame={"errors_per_100_moves": 30.0},
        endgame={"errors_per_100_moves": 40.0},
    )
    families = [
        {"family": "C50", "games": 5, "win_percent": 20.0},
        {"family": "B00", "games": 4, "win_percent": 50.0},
    ]
    topics = [{"slug": "pins", "title": "Связки", "accuracy": 30.0}]

    first = build_week_plan(phases, _opening_report(families), topics, today=TODAY)
    second = build_week_plan(phases, _opening_report(families), topics, today=TODAY)

    assert [t["code"] for t in first] == [t["code"] for t in second]
    assert [t["code"] for t in first] == [
        "phase_endgame",
        "opening_C50",
        "topic_pins",
    ]


def test_plan_capped_at_five_tasks():
    # Максимум 5 задач: даже если вход даёт больше, план не превышает лимит.
    topics = [
        {"slug": "pins", "title": "Связки", "accuracy": 30.0},
        {"slug": "forks", "title": "Вилки", "accuracy": 35.0},
    ]
    plan = build_week_plan(
        _phase_report(),
        _opening_report([{"family": "C50", "games": 5, "win_percent": 20.0}]),
        topics,
        today=TODAY,
    )
    assert len(plan) <= 5
