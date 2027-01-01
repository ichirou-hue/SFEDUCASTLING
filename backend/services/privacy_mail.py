"""Доставка кода только на адрес владельца. Тесты подменяют send_code."""
import os
import smtplib
import ssl
from email.message import EmailMessage

SUBJECTS = {
    "reset-password": "Сменить забытый пароль",
    "withdraw-consent": "Отозвать согласие и уничтожить данные без восстановления",
    "delete-account": "Закрыть аккаунт и удалить его через 30 дней",
    "restore-account": "Восстановить доступ к аккаунту",
    "link-email": "Привязать почту к аккаунту без адреса",
}


def configured() -> bool:
    return bool(os.getenv("PRIVACY_SMTP_HOST") and os.getenv("PRIVACY_SMTP_FROM"))


def send_code(email: str, action: str, code: str) -> None:
    msg = EmailMessage()
    msg["From"] = os.environ["PRIVACY_SMTP_FROM"]
    msg["To"] = email
    msg["Subject"] = f"GigaChess — {SUBJECTS[action]}"
    msg.set_content(
        f"{SUBJECTS[action]}.\n\nКод подтверждения для GigaChess\n{code}\n\n"
        "Код действует 15 минут. Введите его только на сайте GigaChess. "
        "Если вы не отправляли запрос, проигнорируйте это письмо. Никому не передавайте код."
    )
    _send(email, msg)


def send_message(email: str, subject: str, body: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.environ["PRIVACY_SMTP_FROM"]
    msg["To"] = validate_email(email)
    msg.set_content(body)
    _send(email, msg)


def _send(email: str, msg: EmailMessage) -> None:
    host = os.environ["PRIVACY_SMTP_HOST"]
    port = int(os.getenv("PRIVACY_SMTP_PORT", "465"))
    context = ssl.create_default_context()
    if port == 465:
        smtp = smtplib.SMTP_SSL(host, port, timeout=10, context=context)
    else:
        smtp = smtplib.SMTP(host, port, timeout=10)
    with smtp:
        if port != 465:
            smtp.starttls(context=context)
        if login := os.getenv("PRIVACY_SMTP_USER"):
            smtp.login(login, os.environ["PRIVACY_SMTP_PASSWORD"])
        smtp.send_message(msg, to_addrs=[email])


def validate_email(value: str) -> str:
    """Один SMTP-адрес. Не принимаем списки адресов и заголовки."""
    import re
    value = value.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_+.%'-]{1,64}@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,63}", value):
        raise ValueError("Укажите один адрес электронной почты")
    return value
