"""Формирование недельного плана обучения на основе отчётов.

Вход: ответы /api/learning/phase-accuracy, /api/learning/opening-stats,
/api/learning/weaknesses (передаются как dict) плюс текущая дата.
Выход: 3-5 задач на неделю, каждая {code, title, why, target, action}:

1. Худший этап по errors_per_100_moves (если >= 20) -> «5 задач на этот этап»;
2. Худший дебют по win_percent при games >= 3 -> «повторить линию в тренажёре»;
3. Слабая тема из weak_topics (первая по приоритету) -> «10 задач темы»;
4. Если всё хорошо -> «сыграть 3 партии с часами».

Задачи детерминированы для одного дня (порядок фиксирован).
"""

from typing import Dict, List, Any


def build_week_plan(
    phase_report: Dict[str, Any],
    opening_report: Dict[str, Any],
    weak_topics: List[Dict[str, Any]],
    *,
    today: str = "2026-12-21",
) -> List[Dict[str, Any]]:
    """Формирует недельный план обучения на основе отчётов."""
    tasks: List[Dict[str, Any]] = []

    phases = phase_report.get("phases") or []

    # 1. Худший этап по errors_per_100_moves (если >= 20)
    worst_phase_name = None
    worst_label = ""
    worst_errors = 0.0
    for phase_data in phases:
        if phase_data.get("strength_level") == "insufficient":
            continue
        phase_name = phase_data.get("key") or phase_data.get("name") or ""
        errors = phase_data.get("errors_per_100_moves")
        if isinstance(errors, (int, float)) and errors >= 20 and errors > worst_errors:
            worst_errors = errors
            worst_phase_name = phase_name
            worst_label = phase_data.get("label") or phase_name

    if worst_phase_name:
        errors_int = int(round(worst_errors))
        tasks.append(
            {
                "code": f"phase_{worst_phase_name}",
                "title": f"Тренировка этапа «{worst_label}»",
                "why": f"На 100 оценённых ходов приходится примерно {errors_int} ошибок",
                "target": "5 задач на этот этап",
                "action": "Разбор типичных ошибок и решение типовых позиций",
            }
        )

    # 2. Худший дебют по win_percent при games >= 3
    worst_opening = None
    worst_percent = 101.0
    worst_games = 0

    for opening in opening_report.get("families") or []:
        games = opening.get("games", 0)
        percent = opening.get("win_percent")
        if games >= 3 and isinstance(percent, (int, float)) and percent < worst_percent:
            worst_percent = percent
            worst_opening = opening
            worst_games = games

    if worst_opening:
        opening_key = worst_opening.get("slug") or worst_opening.get("family") or "unknown"
        title = worst_opening.get("title") or worst_opening.get("slug") or worst_opening.get("family") or "дебют"
        tasks.append(
            {
                "code": f"opening_{opening_key}",
                "title": "Повторить линию в тренажёре",
                "why": f"win_percent = {worst_percent}%, games = {worst_games} в дебюте '{title}'",
                "target": "повторить линию в тренажёре",
                "action": "Тренировка по слабой линии дебюта",
            }
        )

    # 3. Слабая тема из weak_topics (первая по приоритету)
    if weak_topics:
        weak_topic = weak_topics[0]
        topic_title = weak_topic.get("title") or weak_topic.get("slug") or "тема"
        topic_accuracy = weak_topic.get("accuracy")
        accuracy_str = (
            f"{topic_accuracy}" if isinstance(topic_accuracy, (int, float)) else "нет данных"
        )
        tasks.append(
            {
                "code": f"topic_{weak_topic.get('slug', 'unknown')}",
                "title": f"Работа над темой «{topic_title}»",
                "why": f"Точность по теме «{topic_title}» — {accuracy_str}%" if isinstance(topic_accuracy, (int, float)) else "Пока мало данных",
                "target": "10 задач темы",
                "action": "Решение задач по слабой теме",
            }
        )

    # 4. Если всё хорошо -> 3 партии с часами
    if not tasks:
        tasks.append(
            {
                "code": "clock_games",
                "title": "Играть 3 партии с часами",
                "why": "Новые партии помогут точнее оценить ваши навыки",
                "target": "3 партии с часами",
                "action": "Поиграть 3 партии с использованием часов",
            }
        )

    # Оставляем максимум 5 задач
    return tasks[:5]
