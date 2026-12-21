"""Родительское согласие (методика, раздел 8).

Функции проверок:
- needs_consent(user) -> bool: True, если возраст u10 или age10_16
  и parental_consent не задан.
- is_restricted(user) -> bool: True, если needs_consent True.
- apply_onboarding(user, payload): пишет parental_consent и
  parental_contact в профиль пользователя.
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.user import User


def _get_q7(user: User) -> str | None:
    """Получить значение Q7 из user.

    Поддерживает два формата:
    1. user.q7 — для тестов (SimpleNamespace).
    2. user.onboarding["answers"]["q7"] — для реальных пользователей из БД.
    """
    # Сначала пробуем прямое атрибут (для тестов)
    if hasattr(user, "q7") and user.q7 is not None:
        return str(user.q7)
    # Затем пытаемся из onboarding (для реальных пользователей)
    if hasattr(user, "onboarding") and user.onboarding:
        answers = user.onboarding.get("answers")
        if answers and answers.get("q7") is not None:
            return str(answers["q7"])
    return None


def needs_consent(user: User) -> bool:
    """Возвращает True, если для возрастных групп 'u10' или 'age10_16'
    parental_consent не задан.

    Q7 = u10  OR  (Q7 = age10_16 AND consent not given).
    Age 17plus всегда False.
    """
    q7 = _get_q7(user)
    if q7 == "u10":
        return user.parental_consent is None
    if q7 == "age10_16":
        return user.parental_consent is None
    # age17plus — всегда False, а также неизвестный возраст
    return False


def is_restricted(user: User) -> bool:
    """True, если needs_consent True — доступ к чату и PvP ограничен."""
    return needs_consent(user)


async def apply_onboarding(user: User, payload: dict[str, Any], db: AsyncSession) -> None:
    """Сохраняет parental_consent и parental_contact из payload в user.

    Вызывается после успешного сохранения онбординга (save_onboarding).
    payload ожидается с ключом parental_consent (объект ParentalConsent
    из OnboardingRequest) и optionally parental_contact.

    Не падает, если parental_consent отсутствует в payload — оставляет
    колонки NULL.
    """
    pc = payload.get("parental_consent")
    if pc is not None:
        # pc может быть ParentalConsent Pydantic объектом или dict
        if hasattr(pc, "granted"):
            user.parental_consent = bool(pc.granted)
            contact = getattr(pc, "contact", None)
        elif isinstance(pc, dict):
            user.parental_consent = pc.get("granted", None)
            contact = pc.get("contact", None)
        else:
            user.parental_consent = bool(pc)
            contact = None

        # parental_contact — строка длиной до 255, берём из parental_consent в payload
        if contact is not None:
            user.parental_contact = str(contact)[:255]
        else:
            user.parental_contact = None
    else:
        user.parental_consent = None
        user.parental_contact = None

    await db.commit()
