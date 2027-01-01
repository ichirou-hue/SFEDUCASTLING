"""Ограничение частоты запросов и временная блокировка источника."""

import math
import time

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from fastapi.exceptions import RequestValidationError
from limits import parse
from slowapi import Limiter
from slowapi.util import get_remote_address

from backend.config.settings import settings
from backend.services.login_throttle import LoginThrottle

limiter = Limiter(key_func=get_remote_address, headers_enabled=True)

# Защита входа. Ключ «IP + логин» не даёт заблокировать чужой аккаунт с
# другого адреса (обычная проблема глобального локаута по логину), а
# отдельный ключ на IP мешает перебирать разные логины с одного места.
login_throttle = LoginThrottle(
    after_failures=settings.auth.login_backoff_after,
    base_delay=settings.auth.login_backoff_base_sec,
    max_delay=settings.auth.login_backoff_max_sec,
    ttl=settings.auth.login_failure_ttl_sec,
)
source_throttle = LoginThrottle(
    after_failures=settings.auth.login_ip_backoff_after,
    base_delay=settings.auth.source_block_sec,
    max_delay=settings.auth.source_block_sec,
    ttl=settings.auth.source_failure_window_sec,
    fixed_window=True,
)

# Ключом служит операция, поэтому старый и короткий пути делят одну квоту.
QUOTAS = {
    "login": parse(settings.auth.login_rate_limit),
    "register": parse(settings.auth.register_rate_limit),
    "level_test_start": parse(settings.auth.level_test_start_rate_limit),
    "level_test_submit": parse(settings.auth.level_test_submit_rate_limit),
}


def source_key(request: Request) -> str:
    # Адрес определяет ASGI-сервер с учётом доверенных прокси.
    return f"ip:{get_remote_address(request)}"


def _limited(wait: float, **headers: str) -> HTTPException:
    seconds = max(1, math.ceil(wait))
    return HTTPException(
        status_code=429,
        detail=f"Слишком много запросов. Повторите через {seconds} с.",
        headers={**headers, "Retry-After": str(seconds), "Cache-Control": "no-store"},
    )


class GuardedRoute(APIRoute):
    """Проверка до чтения тела, валидации, авторизации и обращений к БД."""

    def get_route_handler(self):
        handler = super().get_route_handler()
        operation = self.name
        if operation not in QUOTAS or "POST" not in self.methods:
            return handler

        async def guarded(request: Request) -> Response:
            source = source_key(request)
            delay = source_throttle.retry_after(source)
            if delay > 0:
                raise _limited(delay)

            quota = QUOTAS[operation]
            counter = limiter.limiter
            allowed = counter.hit(quota, source, operation)
            reset, remaining = counter.get_window_stats(quota, source, operation)
            headers = {
                "X-RateLimit-Limit": str(quota.amount),
                "X-RateLimit-Remaining": str(remaining),
                "X-RateLimit-Reset": str(math.ceil(reset)),
            }
            if not allowed:
                raise _limited(reset - time.time(), **headers)

            try:
                response = await handler(request)
            except RequestValidationError as exc:
                if operation != "register":
                    raise
                # Проверки возраста охватывают всю модель. Не возвращаем введённые
                # адреса и пароль в поле input стандартного ответа 422.
                errors = [{k: err[k] for k in ("type", "loc", "msg") if k in err}
                          for err in exc.errors()]
                raise RequestValidationError(errors) from exc
            except HTTPException as exc:
                # Вход сам регистрирует ошибку вместе со счётчиком IP + логин.
                # Неудачная регистрация и отказ авторизации на тесте также
                # учитываются. Ошибки в шахматах, 422 и сбои сервера — нет.
                if (operation == "register" and exc.status_code == 409) or (
                    operation.startswith("level_test_") and exc.status_code == 401
                ):
                    delay = source_throttle.record_failure(source)
                    if delay > 0:
                        raise _limited(delay, **headers) from exc
                raise
            response.headers.update(headers)
            return response

        return guarded
