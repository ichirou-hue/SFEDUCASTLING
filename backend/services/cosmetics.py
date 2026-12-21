"""Fixed cosmetic catalog. Items are permanent and never affect chess play."""

CONSUMABLES = {
    "streak_freeze": {
        "title": "Заморозка серии", "slot": "consumable", "price": 20,
        "description": "сохраняет серию при пропуске дня",
    },
    "puzzle_hint": {
        "title": "Подсказка в задаче", "slot": "consumable", "price": 10,
        "description": "открывает подсказку без потери серии",
    },
    "review_credit": {
        "title": "Кредит разбора", "slot": "consumable", "price": 15,
        "description": "один разбор партии без ожидания",
    },
}

COSMETICS = {
    "frame_bronze": {
        "title": "Тёплая бронза", "slot": "avatar_frame", "price": 25,
        "description": "Спокойная бронзовая рамка для аватара.",
    },
    "frame_sapphire": {
        "title": "Сапфир", "slot": "avatar_frame", "price": 45,
        "description": "Холодное синее свечение вокруг аватара.",
    },
    "frame_emerald": {
        "title": "Изумруд", "slot": "avatar_frame", "price": 70,
        "description": "Зелёная рамка с мягким акцентом.",
    },
    "accent_aurora": {
        "title": "Полярное сияние", "slot": "profile_accent", "price": 90,
        "description": "Бирюзовый акцент рамок в профиле.",
    },
    "accent_ruby": {
        "title": "Рубин", "slot": "profile_accent", "price": 110,
        "description": "Глубокий красный акцент для карточек профиля.",
    },
    "accent_amethyst": {
        "title": "Аметист", "slot": "profile_accent", "price": 130,
        "description": "Сдержанный фиолетовый акцент профиля.",
    },
}
