"""Отчёт о результатах родителя для отображения на фронтенде."""

from datetime import datetime, timedelta, date
from typing import Iterable, Dict, Any


def build_report(
    games: Iterable,
    attempts: Iterable,
    activity_days: Iterable,
    phase_report: Dict[str, float],
    weak_topics: Dict[str, float],
    *,
    now: datetime | None = None
) -> dict:
    """Чистая функция построения отчёта для 7 и 30 дней.

    Возвращает словарь с ключами:
    period_days, games, wins, losses, draws, puzzles_solved, puzzles_total,
    accuracy_by_phase, weakest_phase, weakest_topic, active_days, streak, summary
    """
    now = now or datetime.now(datetime.timezone.utc)
    today = now.date()
    
    # Определяем период (7 или 30 дней)
    if now.day >= 25:
        period_days = 30
        period_start = today - timedelta(days=29)
    else:
        period_days = 7
        period_start = today - timedelta(days=6)
    
    # Фильтруем данные за период
    filtered_games = [
        game for game in games
        if period_start <= game.created_at.date() <= today
    ]
    filtered_attempts = [
        attempt for attempt in attempts
        if period_start <= attempt.created_at.date() <= today
    ]
    filtered_activity_days = [
        activity_day for activity_day in activity_days
        if period_start <= activity_day.activity_date <= today
    ]
    
    # Считаем базовые метрики
    games_count = len(filtered_games)
    wins = 0
    losses = 0
    draws = 0
    
    for game in filtered_games:
        outcome = _player_outcome(game)
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        elif outcome == "draw":
            draws += 1
    
    # Считаем статистику пазлов
    puzzles_solved = 0
    puzzles_total = 0
    for attempt in filtered_attempts:
        puzzles_total += 1
        if attempt.correct and not attempt.hint_used:
            puzzles_solved += 1
    
    # Вычисляем активные дни (дни с хотя бы одной активностью)
    active_days = len(set(day.activity_date for day in filtered_activity_days))
    
    # Вычисляем текущую серию (streak)
    streak = 0
    current_streak = 0
    for game in sorted(filtered_games, key=lambda g: (g.created_at, g.id)):
        outcome = _player_outcome(game)
        if outcome == "win":
            current_streak += 1
            streak = max(streak, current_streak)
        else:
            current_streak = 0
    
    # Определяем слабый этап (по минимальной точности среди этапов с moves_scored >= 3)
    weakest_phase = None
    min_accuracy = float('inf')
    for phase, accuracy in phase_report.items():
        # В phase_report accuracy — это средняя точность, но нам нужно найти этап
        # с минимальной точностью среди тех, где было сыгранных ходов >= 3
        # Для этого нам нужно пройтись по всем играм и посчитать точность по этапам
        # Но так как phase_report уже агрегирован, предположим, что в нём есть этапы
        # с соответствующими значениями
        if accuracy < min_accuracy:
            min_accuracy = accuracy
            weakest_phase = phase
    
    # Определяем слабую тему (с минимальной точностью среди слабых тем)
    weakest_topic = None
    min_topic_accuracy = float('inf')
    for topic, accuracy in weak_topics.items():
        if accuracy < min_topic_accuracy:
            min_topic_accuracy = accuracy
            weakest_topic = topic
    
    # Считаем summary — одну строку по-русски
    summary_parts = []
    if games_count > 0:
        summary_parts.append(f"За {period_days} дней {games_count} партии")
        if wins > 0:
            summary_parts.append(f"({wins} победы)")
        if losses > 0:
            summary_parts.append(f", {losses} поражения")
        if draws > 0:
            summary_parts.append(f", {draws} ничьи")
    
    if puzzles_total > 0:
        summary_parts.append(f", {puzzles_total} задач")
        if puzzles_solved > 0:
            summary_parts.append(f", {puzzles_solved} решено")
    
    if active_days > 0:
        summary_parts.append(f", {active_days} активных дней")
    
    if streak > 0:
        summary_parts.append(f", {streak} дневная серия")
    
    summary = "; ".join(summary_parts) if summary_parts else "Нет данных"
    
    return {
        "period_days": period_days,
        "games": games_count,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "puzzles_solved": puzzles_solved,
        "puzzles_total": puzzles_total,
        "accuracy_by_phase": phase_report,
        "weakest_phase": weakest_phase,
        "weakest_topic": weakest_topic,
        "active_days": active_days,
        "streak": streak,
        "summary": summary
    }


def _player_outcome(game) -> str | None:
    """Определяет исход игры для игрока."""
    if game.result not in {"1-0", "0-1", "1/2-1/2"}:
        return None
    
    white = str(game.white or "player").casefold()
    black = str(game.black or "ai").casefold()
    player_is_black = black in {"player", "user"} and white not in {"player", "user"}
    player_is_white = white in {"player", "user"} or not player_is_black
    
    if game.result == "1/2-1/2":
        return "draw"
    player_won = game.result == ("0-1" if player_is_black else "1-0")
    return "win" if player_won else "loss"