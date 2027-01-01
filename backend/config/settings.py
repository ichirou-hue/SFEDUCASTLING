# backend/config/settings.py
from pathlib import Path
import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Теперь загружаем .env из правильной папки
load_dotenv(dotenv_path=BASE_DIR / ".env")

print(
    "[Config] ENV GIGACHESS_BASE_URL:",
    repr(os.getenv("GIGACHESS_BASE_URL")),
)


class ServerSettings(BaseSettings):
    host: str = Field("127.0.0.1", alias="SERVER_HOST")
    port: int = Field(8005, alias="SERVER_PORT")


DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8005",
    "http://127.0.0.1:8005",
)


class CorsSettings(BaseSettings):
    """CORS. По умолчанию разрешены только локальные адреса разработки.

    ``ALLOWED_ORIGINS`` принимает JSON-массив, например:
    ``ALLOWED_ORIGINS=["https://gigachess.ru"]``.
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    allowed_origins: list[str] = Field(
        default_factory=lambda: list(DEFAULT_CORS_ORIGINS),
        alias="ALLOWED_ORIGINS",
    )
    allow_methods: list[str] = Field(["*"], alias="ALLOW_METHODS")
    allow_headers: list[str] = Field(["*"], alias="ALLOW_HEADERS")
    allow_credentials: bool = Field(False, alias="ALLOW_CREDENTIALS")


class SecuritySettings(BaseSettings):
    trusted_hosts: list[str] = Field(default_factory=list, alias="TRUSTED_HOSTS")


class ModelsSettings(BaseSettings):
    # Read documented flat variables as well as MODELS__... overrides.
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore",
    )

    stockfish_path: Path | None = Field(None, alias="STOCKFISH_PATH")
    stockfish_depth: int = Field(20, alias="STOCKFISH_DEPTH")
    stockfish_top_moves: int = Field(5, alias="STOCKFISH_TOP_MOVES")
    # Сила оценки за отведённое время. Поиск по времени (go movetime) идёт
    # ровно столько, сколько задано, поэтому Threads и Hash не удлиняют
    # разбор, а дают за те же миллисекунды большую глубину. Это компенсирует
    # сокращённое время на позицию у длинных партий (search_time_for_game).
    stockfish_threads: int = Field(4, alias="STOCKFISH_THREADS", ge=1, le=64)
    stockfish_hash: int = Field(256, alias="STOCKFISH_HASH", ge=16, le=4096)
    knowledge_path: Path | None = Field(None, alias="KNOWLEDGE_PATH")
    llava_model_path: Path | None = Field(None, alias="LLAVA_MODEL_PATH")
    llava_model_id: str = Field("llava-hf/llava-1.5-7b-hf", alias="LLAVA_MODEL_ID")


class Maia3Settings(BaseModel):
    """Настройки движка Maia3 (человекоподобная игра по уровням)."""

    model_id: str = Field("maia3-5m", alias="MAIA3_MODEL_ID")
    device: str = Field("cpu", alias="MAIA3_DEVICE")
    default_elo: int = Field(1500, alias="MAIA3_DEFAULT_ELO")
    history: int = Field(8, alias="MAIA3_HISTORY")
    max_elo: int = Field(2600, alias="MAIA3_MAX_ELO")


class DataSettings(BaseModel):
    dataset_jsonl_path: Path = Field(BASE_DIR / "dataset.jsonl", alias="DATASET_JSONL_PATH")
    dataset_readable_path: Path = Field(BASE_DIR / "dataset_readable.json", alias="DATASET_READABLE_PATH")
    max_games_to_parse: int = Field(10, alias="MAX_GAMES_TO_PARSE")


class GigachessSettings(BaseModel):
    base_url: str = ""
    model: str = "gigachess"
    connect_timeout: float = 15.0
    read_timeout: float = 900.0
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 700


class ChatFallbackSettings(BaseModel):
    """Резервная LLM с Chat Completions API для чата.

    Пока заданы ``base_url`` и ``api_key``, чат может работать через
    этого провайдера, если основная модель (Gigachess) недоступна.
    ``prefer`` ставит резервную модель первой в очереди: удобно, когда
    основная временно не отвечает, но её конфигурация сохраняется.
    """

    base_url: str = ""
    api_key: SecretStr = SecretStr("")
    model: str = "gpt-6-luna"
    prefer: bool = True
    use_for_explanations: bool = False
    connect_timeout: float = 15.0
    read_timeout: float = 60.0
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 700


class DatabaseSettings(BaseSettings):
    """Настройки подключения к базе данных (async SQLAlchemy).

    URL задаётся через переменную окружения DATABASE_URL (или .env).
    По умолчанию - локальный SQLite в корне проекта, чтобы приложение
    запускалось «из коробки» и на Windows, и на Linux, без PostgreSQL.
    Для PostgreSQL используйте:
        postgresql+asyncpg://user:password@127.0.0.1:5432/dbname
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    url: str = Field(
        default=f"sqlite+aiosqlite:///{BASE_DIR / 'backend.db'}",
        alias="DATABASE_URL",
    )
    echo: bool = Field(False, alias="DATABASE_ECHO")
    # Часовой пояс сессии БД. Зафиксирован в UTC: все naive-отметки времени
    # (timestamp without time zone) пишутся в UTC, а местный день считается
    # в приложении (см. backend/services/local_time.py). Иначе now() в БД
    # зависит от настроек сервера и «сегодня» в базе расходится с приложением.
    timezone: str = Field("UTC", alias="DATABASE_TIMEZONE")
    pool_size: int = Field(5, alias="DATABASE_POOL_SIZE")
    max_overflow: int = Field(10, alias="DATABASE_MAX_OVERFLOW")


class AuthSettings(BaseSettings):
    """JWT and per-role idle sessions.

    Токены могут иметь долгий технический TTL, но сессия прекращается
    после 15/60 минут без подтверждённых действий в UI. Фоновое обновление
    access/refresh не продлевает пользовательскую активность.
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def uses_default_secret(self) -> bool:
        return self.jwt_secret.strip() in {"", "dev-key-change-me"}

    jwt_secret: str = Field("dev-key-change-me", alias="JWT_SECRET_KEY")
    access_token_ttl_min: int = Field(60 * 24 * 7, alias="ACCESS_TOKEN_TTL_MIN")  # 7 суток
    refresh_token_ttl_days: int = Field(90, alias="REFRESH_TOKEN_TTL_DAYS")
    # Без реальных действий на сайте; refresh JWT и фоновые GET не продлевают сессию.
    admin_idle_timeout_min: int = Field(15, alias="ADMIN_IDLE_TIMEOUT_MIN", ge=1)
    learner_idle_timeout_min: int = Field(60, alias="LEARNER_IDLE_TIMEOUT_MIN", ge=1)

    # --- Защита входа от перебора пароля ---
    # Жёсткий предел частоты запросов к /api/auth/login (slowapi): после
    # 10 запросов в секунду с одного IP сервер отвечает 429, не тратя время
    # на проверку пароля и обращение к БД.
    login_rate_limit: str = Field("10/second", alias="LOGIN_RATE_LIMIT")
    # После скольких НЕУДАЧНЫХ паролей включается экспоненциальная задержка.
    login_backoff_after: int = Field(10, alias="LOGIN_BACKOFF_AFTER")
    # Первая задержка и предел роста: 1, 2, 4, 8, ... секунд.
    login_backoff_base_sec: float = Field(1.0, alias="LOGIN_BACKOFF_BASE_SEC")
    login_backoff_max_sec: float = Field(300.0, alias="LOGIN_BACKOFF_MAX_SEC")
    # Через сколько секунд без промахов счётчик попыток обнуляется.
    login_failure_ttl_sec: float = Field(900.0, alias="LOGIN_FAILURE_TTL_SEC")
    # Лимиты на IP действуют и для запросов без авторизации или с неверным JSON.
    register_rate_limit: str = Field("20/minute", alias="REGISTER_RATE_LIMIT")
    level_test_start_rate_limit: str = Field("10/minute", alias="LEVEL_TEST_START_RATE_LIMIT")
    level_test_submit_rate_limit: str = Field("10/minute", alias="LEVEL_TEST_SUBMIT_RATE_LIMIT")
    login_ip_backoff_after: int = Field(10, alias="LOGIN_IP_BACKOFF_AFTER", ge=1)
    source_failure_window_sec: int = Field(60, alias="SOURCE_FAILURE_WINDOW_SEC", ge=1)
    source_block_sec: int = Field(60, alias="SOURCE_BLOCK_SEC", ge=1)


class ChessOAuthSettings(BaseSettings):
    """OAuth для Lichess/Chess.com и возврат в SPA.

    Lichess работает как public PKCE client и не требует client_secret.
    Chess.com OAuth включается только после заполнения выданных Chess.com
    реквизитов и URL; до этого доступна публичная привязка по username.
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    cookie_secret: str = Field("", alias="OAUTH_COOKIE_SECRET")

    @property
    def uses_default_cookie_secret(self) -> bool:
        return not self.cookie_secret.strip()

    public_base_url: str = Field("", alias="OAUTH_PUBLIC_BASE_URL")
    frontend_base_url: str = Field("", alias="FRONTEND_BASE_URL")
    cookie_secure: bool = Field(False, alias="OAUTH_COOKIE_SECURE")
    flow_ttl_sec: int = Field(600, alias="OAUTH_FLOW_TTL_SEC")
    http_timeout: float = Field(10.0, alias="OAUTH_HTTP_TIMEOUT")
    user_agent: str = Field(
        "GigaChess/0.3 (OAuth linked chess account)",
        alias="CHESS_API_USER_AGENT",
    )

    lichess_client_id: str = Field("gigachess", alias="LICHESS_OAUTH_CLIENT_ID")

    # Chess.com выдаёт эти параметры после одобрения OAuth-доступа.
    chesscom_client_id: str = Field("", alias="CHESSCOM_OAUTH_CLIENT_ID")
    chesscom_client_secret: str = Field("", alias="CHESSCOM_OAUTH_CLIENT_SECRET")
    chesscom_authorize_url: str = Field("", alias="CHESSCOM_OAUTH_AUTHORIZE_URL")
    chesscom_token_url: str = Field("", alias="CHESSCOM_OAUTH_TOKEN_URL")
    chesscom_userinfo_url: str = Field("", alias="CHESSCOM_OAUTH_USERINFO_URL")
    chesscom_scope: str = Field("", alias="CHESSCOM_OAUTH_SCOPE")
    chesscom_use_pkce: bool = Field(True, alias="CHESSCOM_OAUTH_USE_PKCE")
    chesscom_token_auth_method: str = Field(
        "client_secret_post", alias="CHESSCOM_OAUTH_TOKEN_AUTH_METHOD"
    )


class Settings(BaseSettings):
    app_env: str = Field("development", alias="APP_ENV")
    security: SecuritySettings = Field(default_factory=SecuritySettings)

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in {"production", "prod"}

    app_name: str = Field("SFEDUCASTLING API", alias="APP_NAME")
    debug: bool = Field(False, alias="DEBUG")
    secret_key: str = Field("dev-key", alias="SECRET_KEY")
    # Сколько дней хранить журнал ошибок ИИ (вкладка «ИИ» в админке).
    ai_error_retention_days: int = Field(30, alias="AI_ERROR_RETENTION_DAYS", ge=1)
    # Журнал действий пользователей (вкладка «Логи» в админке).
    audit_log_retention_days: int = Field(90, alias="AUDIT_LOG_RETENTION_DAYS", ge=1)
    # Файл логов приложения и uvicorn (вкладка «Логи» -> «Сервер»).
    app_log_file: Path = Field(BASE_DIR / "logs" / "app.log", alias="APP_LOG_FILE")
    app_log_max_bytes: int = Field(5 * 1024 * 1024, alias="APP_LOG_MAX_BYTES", ge=1024)
    app_log_backups: int = Field(5, alias="APP_LOG_BACKUPS", ge=0, le=50)
    frontend_dir: Path = Field(BASE_DIR / "frontend", alias="FRONTEND_DIR")
    # Местный календарный день приложения: серия дней, дневные лимиты.
    timezone: str = Field("Europe/Moscow", alias="TIMEZONE")

    server: ServerSettings = ServerSettings()
    cors: CorsSettings = CorsSettings()
    models: ModelsSettings = ModelsSettings()
    maia3: Maia3Settings = Maia3Settings()
    data: DataSettings = DataSettings()

    gigachess: GigachessSettings = GigachessSettings()
    chat_fallback: ChatFallbackSettings = ChatFallbackSettings()
    database: DatabaseSettings = DatabaseSettings()
    auth: AuthSettings = AuthSettings()
    chess_oauth: ChessOAuthSettings = ChessOAuthSettings()

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_nested_delimiter="__",
    )


env_path = BASE_DIR / ".env"
settings = Settings()

# Публично известный дефолт JWT-секрета. Сервер отказывается стартовать,
# если подпись идёт этим значением (кроме явного ALLOW_INSECURE_JWT=1).
INSECURE_JWT_SECRET = "dev-key-change-me"

print("[Config] BASE_DIR:", BASE_DIR)
print("[Config] .env exists:", (BASE_DIR / ".env").exists())
print("[Config] Gigachess URL:", repr(settings.gigachess.base_url))
print("[Config] GIGACHESS_BASE_URL from env:", repr(os.getenv("GIGACHESS_BASE_URL")))
print(
    "[Config] Chat fallback URL:",
    repr(settings.chat_fallback.base_url),
    "enabled:",
    bool(
        settings.chat_fallback.base_url
        and settings.chat_fallback.api_key.get_secret_value()
    ),
)
