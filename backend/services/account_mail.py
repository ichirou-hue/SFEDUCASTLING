"""Адресаты сервисных уведомлений. Секреты никогда не попадают в копию."""
import asyncio
import calendar
import logging
import os
from datetime import date
from urllib.parse import urlsplit

from fastapi import HTTPException

from backend.services import privacy_mail
from backend.services.local_time import local_today

logger = logging.getLogger(__name__)


def majority_date(registered: date, age: int) -> date | None:
    if age >= 18:
        return None
    year = registered.year + 18 - age
    return registered.replace(year=year, day=min(registered.day, calendar.monthrange(year, registered.month)[1]))


def recipients(user):
    # Старые parental_contact могут содержать телефон. Рассылку для них не включаем.
    return user.email, user.parental_contact, user.majority_on


def activation_url(token: str) -> str:
    origin = os.getenv("REGISTRATION_PUBLIC_URL", "").strip().rstrip("/")
    url = urlsplit(origin)
    local = url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")
    if (not url.hostname or url.username or url.password or url.query or url.fragment or url.path
            or (url.scheme != "https" and not local) or not privacy_mail.configured()):
        raise HTTPException(503, "Подтверждение регистрации по почте пока не настроено.")
    return f"{origin}/confirm-registration#{token}"


async def send_activation(address, link):
    await asyncio.to_thread(
        privacy_mail.send_message, address, "GigaChess — подтверждение регистрации",
        "Чтобы завершить регистрацию, откройте ссылку и нажмите «Подтвердить регистрацию». "
        "Ссылка действует 24 часа. Никому её не передавайте.\n\n"
        f"{link}\n\nЕсли вы не создавали аккаунт, проигнорируйте это письмо.",
    )


NOTICES = {
    "reset-password": ("Пароль изменён", "Пароль изменён. Все прежние сеансы завершены."),
    "activated": ("Регистрация подтверждена", "Регистрация в GigaChess завершена."),
    "delete-account": ("Удаление аккаунта", "Доступ закрыт. Восстановление возможно в течение 30 календарных дней."),
    "restore-account": ("Восстановление доступа", "Аккаунт восстановлен. Войдите заново с прежним паролем."),
    "withdraw-consent": ("Отзыв согласия", "Согласие отозвано. Данные аккаунта удалены."),
    "incident": ("Уведомление об инциденте", "Произошёл инцидент, затронувший ваши персональные данные."),
}


async def notify(target, event, details=""):
    email, guardian, until = target
    if not email or not privacy_mail.configured():
        return {"sent": 0, "expected": 0}
    subject, body = NOTICES[event]
    if details:
        body += "\n\n" + details
    delivered = expected = 0
    for copy, address in [(False, email), (True, guardian)]:
        if copy and (not address or not until or local_today() >= until):
            continue
        expected += 1
        try:
            prefix = "Уведомление законному представителю.\n\n" if copy else ""
            await asyncio.to_thread(privacy_mail.send_message, address, f"GigaChess — {subject}", prefix + body)
            delivered += 1
        except Exception as exc:
            logger.warning("account_mail_failed event=%s copy=%s error=%s", event, copy, type(exc).__name__)
    return {"sent": delivered, "expected": expected}
