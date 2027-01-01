"""Проверки согласия представителя для чата и PvP.

При регистрации до 14 лет отметка представителя обязательна. Старые
аккаунты сохраняют прежние ограничения по ответам на анкету.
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
    """An explicit refusal overrides older questionnaire data."""
    age = getattr(user, "registration_age", None)
    if age is not None:
        # Для новых аккаунтов отметки проверены при регистрации, анкета их не меняет.
        return age < 14 and getattr(user, "parental_consent", None) is not True
    if _get_q7(user) not in {"u10", "age10_16"}:
        return False
    granted = getattr(user, "parental_consent", None)
    if granted is None:
        answers = (getattr(user, "onboarding", None) or {}).get("answers") or {}
        saved = answers.get("parental_consent")
        granted = saved.get("granted") if isinstance(saved, dict) else None
    return granted is not True


def is_restricted(user: User) -> bool:
    """True, если needs_consent True — доступ к чату и PvP ограничен."""
    return needs_consent(user)


async def apply_onboarding(user: User, payload: dict[str, Any], db: AsyncSession, *, commit: bool = True) -> None:
    """Сохраняет parental_consent и parental_contact из payload в user.

    Вызывается после успешного сохранения онбординга (save_onboarding).
    payload ожидается с ключом parental_consent (объект ParentalConsent
    из OnboardingRequest) и optionally parental_contact.

    Не падает, если parental_consent отсутствует в payload — оставляет
    колонки NULL.
    """
    if getattr(user, "registration_age", None) is not None:
        return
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

    if commit:
        await db.commit()
