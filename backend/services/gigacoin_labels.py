"""Русские заголовки для записей журнала GigaCoin.

Словарь reason -> читаемый заголовок.
Неизвестный reason возвращается без изменений.
"""

# Коды отсюда сверены с фактическими значениями gigacoin_events в базе:
# неизвестный код в истории выглядел бы сырым идентификатором.
REASON_TITLES: dict[str, str] = {
    "puzzle": "Решение задачи",
    "puzzle_activity": "Занятие с задачами",
    "game_activity": "Партия с ботом",
    "maia_game": "Победа над Maia",
    "maia_loss": "Поражение от Maia",
    "shop_purchase": "Покупка в магазине",
    "module_complete": "Модуль пройден",
    "training_first": "Первое решение задания",
    "achievement": "Достижение в партии с Maia",
    "daily_goal": "Учебная цель дня",
    "maia_level_complete": "Первая победа на уровне Maia",
    "training_repeat": "Повторное решение задания",
    "training_activity": "Занятие в курсе",
    "active_streak": "Серия активных дней",
    "puzzle_streak": "Серия решённых задач",
    "level_test": "Входной тест",
    "onboarding": "Анкета",
    "onboarding_completed": "Анкета заполнена",
    "nickname_change": "Смена ника",
    "activity_day": "Активный день",
    "consumable_purchase": "Покупка в магазине",
    "consumable_use": "Использован предмет",
    "daily": "Награда дня",
    "quest_play_game": "Квест: сыграть партию",
    "quest_solve_puzzles": "Квест: решить пазлы",
    "quest_do_lesson": "Квест: задание урока",
    "quest_active_week": "Квест: активная неделя",
}


def describe(reason: str) -> str:
    """Читаемый заголовок записи журнала.

    Неизвестный код возвращается как есть: лучше показать его, чем
    спрятать начисление из истории.
    """
    return REASON_TITLES.get(reason, reason)
