"""Утилиты санитизации пользовательского ввода."""

MAX_TEXT_LENGTH = 4000


def sanitize_text(text: str, max_length: int = MAX_TEXT_LENGTH) -> str:
    """Убирает HTML-теги и экранирует спецсимволы.

    Args:
        text: Исходный текст.
        max_length: Максимальная длина результата.

    Returns:
        Очищенный и экранированный текст.
    """
    visible = []
    in_tag = False
    tag_start = 0
    for index, character in enumerate(text):
        if in_tag:
            if character == ">":
                in_tag = False
        elif character == "<":
            in_tag = True
            tag_start = index
        else:
            visible.append(character)

    if in_tag:
        visible.append(text[tag_start:])

    text = "".join(visible)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text[:max_length]
