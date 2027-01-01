"""SFEDUCASTLING API - точка входа в приложение.

Инициализирует общее состояние (ML-модели, движки) и подключает
все модули маршрутов (routes).
"""

import os
import asyncio
from contextlib import suppress
from backend.api_gateway.upload_security import UploadBodyLimitMiddleware
from backend.api_gateway.app_logging import configure_app_logging
from backend.api_gateway.log_redaction import install_safe_log_redaction
install_safe_log_redaction()  # Avoid leaking secrets during engine setup
configure_app_logging()  # File journal for admin Logs tab; reattached on startup
from backend.api_gateway.security_headers import SecurityHeadersMiddleware
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from backend.api_gateway.config_guard import validate_runtime_settings
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException
from starlette.requests import Request

from backend.api_gateway import windows_accept
from backend.api_gateway.rate_limit import limiter
from backend.config.settings import INSECURE_JWT_SECRET, settings

# Windows: клиент, оборвавший соединение во время accept (закрытая
# вкладка, отменённый запрос), на Python 3.14 закрывал слушающий сокет,
# и сервер переставал принимать новые подключения до перезапуска.
# Патч должен стоять до того, как uvicorn создаст сервер.
windows_accept.install()


from backend.api_gateway.state import (
    load_stockfish,
    load_knowledge,
    load_puzzles,
    preload_maia3,
    shutdown_maia3,
)
from backend.services.ai_error_log import shutdown_ai_error_writer
from backend.services.audit_log import shutdown_audit_writer

from backend.api_gateway.routes.game import router as game_router
from backend.api_gateway.routes.band_tournament import router as band_tournament_router
from backend.api_gateway.routes.game_mistake_recovery import router as game_mistake_recovery_router
from backend.api_gateway.routes.game_mistakes import router as game_mistakes_router
from backend.api_gateway.routes.avatar import router as avatar_router
from backend.api_gateway.routes.analysis import router as analysis_router
from backend.api_gateway.routes.mate_in import router as mate_in_router
from backend.api_gateway.routes.knowledge import router as knowledge_router
from backend.api_gateway.routes.data import router as data_router
from backend.api_gateway.routes.chat import router as chat_router
from backend.services.vision_jobs import worker as vision_worker
from backend.api_gateway.routes.vision import router as vision_router
from backend.api_gateway.routes.analyze import router as analyze_router
from backend.api_gateway.routes.chess_profile import router as chess_profile_router
from backend.api_gateway.routes.explanation import router as explanation_router
from backend.api_gateway.routes.auth import router as auth_router
from backend.api_gateway.routes.registration import router as registration_router
from backend.api_gateway.routes.privacy import router as privacy_router
from backend.services.privacy import worker as privacy_worker
from backend.api_gateway.routes.chess_oauth import router as chess_oauth_router
from backend.api_gateway.routes.learning import router as learning_router
from backend.api_gateway.routes.training import router as training_router
from backend.api_gateway.routes.admin_documents import (
    public_router as legal_documents_router,
    router as admin_documents_router,
    site_router as admin_site_documents_router,
)
from backend.api_gateway.routes.admin_analytics import router as admin_analytics_router
from backend.api_gateway.routes.admin_database import router as admin_database_router
from backend.api_gateway.routes.admin_catalogs import router as admin_catalogs_router
from backend.api_gateway.routes.admin_ai import router as admin_ai_router
from backend.api_gateway.routes.admin_chat import router as admin_chat_router
from backend.api_gateway.routes.admin_logs import router as admin_logs_router
from backend.api_gateway.routes.admin import router as admin_router
from backend.api_gateway.routes.health import router as health_router
from backend.api_gateway.routes.gigacoins import router as gigacoins_router
from backend.api_gateway.routes.leaderboard import router as leaderboard_router
from backend.api_gateway.routes.arena import router as arena_router
from backend.api_gateway.routes.progress import router as progress_router
from backend.api_gateway.routes.profile_statistics import router as statistics_router
from backend.api_gateway.routes.week_plan import router as week_plan_router
from backend.api_gateway.routes.achievements import router as achievements_router
from backend.api_gateway.routes.quests import router as quests_router
from backend.api_gateway.routes.puzzle_review import router as puzzle_review_router
from backend.api_gateway.routes.lichess_import import router as lichess_import_router
from backend.api_gateway.routes.pvp import router as pvp_router
from backend.api_gateway.routes.puzzle_duel import router as puzzle_duel_router
from backend.api_gateway.routes.opening_review import router as opening_review_router

if settings.is_production:
    validate_runtime_settings(settings)
app = FastAPI(
    title="SFEDUCASTLING API",
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)
# Early multipart body guard: before FastAPI parses UploadFile.
app.add_middleware(UploadBodyLimitMiddleware)

# slowapi: жёсткий лимит частоты запросов (см. backend/api_gateway/rate_limit.py).
# Ключ — IP клиента; 429 уже содержит Retry-After благодаря headers_enabled.
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    """Единый формат ошибки с Retry-After.

    Тело в стиле остального API — {"detail": ...}, а не slowapi-шный
    {"error": ...}: фронтенд показывает именно detail. Заголовки (Retry-After,
    X-RateLimit-*) забираем у штатного обработчика slowapi.
    """
    default_response = _rate_limit_exceeded_handler(request, exc)
    headers = {
        name: value
        for name, value in default_response.headers.items()
        if name.lower() == "retry-after" or name.lower().startswith("x-ratelimit")
    }
    try:
        # slowapi может отдать "0", если окно закрывается в эту же секунду.
        # Клиенту всё равно нужно подождать хотя бы секунду.
        retry_after = max(1, int(float(headers.get("Retry-After", "1"))))
    except (TypeError, ValueError):
        retry_after = 1
    headers["Retry-After"] = str(retry_after)
    return JSONResponse(
        status_code=429,
        content={
            "detail": (
                "Слишком много попыток входа. "
                f"Повторите через {retry_after} с."
            )
        },
        headers=headers,
    )


# Разрешаем только настроенные источники интерфейса.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors.allowed_origins,
    allow_credentials=settings.cors.allow_credentials,
    allow_methods=settings.cors.allow_methods,
    allow_headers=settings.cors.allow_headers,
    # Без этого браузер скрывает Retry-After от JS на другом origin,
    # и форма входа не сможет показать обратный отсчёт.
    expose_headers=["Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
)

# Apply to every HTTP response (including CORS preflight and SPA files).
if settings.security.trusted_hosts:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.security.trusted_hosts)
app.add_middleware(SecurityHeadersMiddleware)

# Сжатие ответов. База дебютов отдаётся одним JSON на 3.5 МБ, а
# разбор партии на 60 ходов легко переходит 100 КБ: без gzip страница
# ждёт сеть, а не расчёт. Мелкие ответы (health, ошибки) не сжимаются
# из-за порога, потоковые ответы (SSE) middleware пропускает.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)

# Подключаем маршруты, разбитые по доменам
app.include_router(game_router)
app.include_router(band_tournament_router)
app.include_router(game_mistake_recovery_router)
app.include_router(game_mistakes_router)
app.include_router(avatar_router)
app.include_router(analysis_router)
app.include_router(mate_in_router)
app.include_router(knowledge_router)
app.include_router(data_router)
app.include_router(chat_router)
app.include_router(vision_router)
app.include_router(analyze_router)
app.include_router(chess_profile_router)
app.include_router(explanation_router)
app.include_router(auth_router)
app.include_router(registration_router)
app.include_router(privacy_router)
app.include_router(chess_oauth_router)
app.include_router(learning_router)
app.include_router(training_router)
app.include_router(admin_router)
app.include_router(admin_analytics_router)
app.include_router(admin_database_router)
app.include_router(admin_catalogs_router)
app.include_router(admin_ai_router)
app.include_router(admin_chat_router)
app.include_router(admin_logs_router)
app.include_router(admin_documents_router)
app.include_router(admin_site_documents_router)
app.include_router(legal_documents_router)
app.include_router(health_router)
app.include_router(gigacoins_router)
app.include_router(pvp_router)
app.include_router(puzzle_duel_router)
app.include_router(arena_router)
app.include_router(progress_router)
app.include_router(statistics_router)
app.include_router(week_plan_router)                       # /api/learning/week-plan
app.include_router(leaderboard_router)                       # /api/leaderboard, /api/users/{id}/public
app.include_router(achievements_router)                      # /api/achievements
app.include_router(quests_router)                            # /api/quests
app.include_router(puzzle_review_router)                     # /api/learning/puzzles/review-*
app.include_router(lichess_import_router)                    # /api/integrations/lichess
app.include_router(opening_review_router)                    # /api/analysis/opening-review


class SPAStaticFiles(StaticFiles):
    """StaticFiles с SPA-fallback: при 404 отдаёт index.html.

    Без этого клиентские маршруты SPA (/profile, /training, /puzzles)
    после перезагрузки или кнопки «назад» падают с 404. Пути /api/*,
    не найденные роутерами, по-прежнему дают 404 (а не index.html).

    StaticFiles.get_response отсутствующий файл не возвращает, а ПОДНИМАЕТ
    HTTPException(404) - поэтому fallback обязан ловить исключение.
    Отсекаем /api/* по scope["path"]: аргумент `path` внутри StaticFiles
    на Windows может содержать обратные слэши.
    """

    async def get_response(self, path: str, scope):
        is_api = scope["path"].startswith("/api")
        try:
            response = await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or is_api:
                raise
            return await super().get_response("index.html", scope)
        if response.status_code == 404 and not is_api:
            return await super().get_response("index.html", scope)
        return response


# Раздаём статику фронтенда (собранный React в frontend/dist/)
frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
frontend_dist = (
    os.path.join(frontend_dir, "node_modules", ".cache", "gigachess-dev")
    if os.getenv("GIGACHESS_LOCAL_BUILD") == "1"
    else os.path.join(frontend_dir, "dist")
)
app.mount(
    "/",
    SPAStaticFiles(directory=frontend_dist, html=True),
    name="frontend",
)

load_stockfish()
load_knowledge()
load_puzzles()


@app.on_event("startup")
async def startup_event():
    if (
        settings.auth.jwt_secret == INSECURE_JWT_SECRET
        and os.getenv("ALLOW_INSECURE_JWT", "").strip() != "1"
    ):
        raise RuntimeError(
            "JWT_SECRET_KEY не задан или равен небезопасному дефолту "
            f"({INSECURE_JWT_SECRET!r}). Задайте случайный JWT_SECRET_KEY в .env. "
            "Для локальной разработки можно временно разрешить ALLOW_INSECURE_JWT=1."
        )

    # Глушим трейсбеки от оборванных клиентов (WinError 64 при accept).
    windows_accept.quiet_loop_noise()
    # uvicorn.run пересоздаёт handler'ы своих логгеров, поэтому файловый
    # журнал переподключаем уже после его настройки logging.
    configure_app_logging()

    app.state.vision_wakeup = asyncio.Event()
    app.state.vision_worker = asyncio.create_task(vision_worker(app.state.vision_wakeup))
    app.state.privacy_worker = asyncio.create_task(privacy_worker())

    # Maia3 стартует долго (импорт torch + загрузка чекпоинта), поэтому
    # греем её заранее и в фоне: иначе эту задержку оплачивает первый ход
    # после запуска сервера. MAIA3_PRELOAD=0 отключает прогрев (тесты).
    if os.getenv("MAIA3_PRELOAD", "1").strip().lower() not in {"0", "false", "no", "off"}:
        preload_maia3()


@app.on_event("shutdown")
async def shutdown_event():
    for name in ("vision_worker", "privacy_worker"):
        task = getattr(app.state, name, None)
        if task:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
    from backend.api_gateway.state import engine_pool
    engine_pool.close()
    shutdown_maia3()
    shutdown_ai_error_writer()
    shutdown_audit_writer()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8005)
