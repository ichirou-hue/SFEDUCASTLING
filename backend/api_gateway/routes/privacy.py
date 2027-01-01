"""Два шага по тому же адресу API. Код передаётся только в теле POST."""
from fastapi.concurrency import run_in_threadpool
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.rate_limit import limiter
from backend.api_gateway.security import validate_password, verify_password
from backend.db.session import get_db
from backend.models.user import User
from backend.services import privacy
from backend.services.privacy_mail import validate_email

router = APIRouter(prefix="/api/privacy", tags=["privacy"])


class MailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(max_length=255)
    code: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{24}$")

    @field_validator("email")
    @classmethod
    def check_email(cls, value):
        return validate_email(value)


class LinkRequest(MailRequest):
    password: str = Field(min_length=1, max_length=128)


async def handle(action, req, response, db, background, owner_id=None):
    response.headers["Cache-Control"] = "no-store"
    if not req.code:
        response.status_code = 202
        return await privacy.issue(db, action, req.email, background, owner_id)
    return await privacy.confirm(db, action, req.email, req.code, owner_id, background)


@router.post("/withdraw-consent")
@limiter.limit("12/minute")
async def withdraw_consent(request: Request, response: Response, req: MailRequest,
                           background: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    """Полный отзыв согласия. Подтверждение необратимо уничтожает данные."""
    return await handle("withdraw-consent", req, response, db, background)


@router.post("/delete-account")
@limiter.limit("12/minute")
async def delete_account(request: Request, response: Response, req: MailRequest,
                         background: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    """Закрытие доступа с восстановлением в течение 30 календарных дней."""
    return await handle("delete-account", req, response, db, background)


@router.post("/restore-account")
@limiter.limit("12/minute")
async def restore_account(request: Request, response: Response, req: MailRequest,
                          background: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    """До срока уничтожения. Новый вход обязателен."""
    return await handle("restore-account", req, response, db, background)


class ResetRequest(MailRequest):
    new_password: str | None = Field(default=None, max_length=72)


@router.post("/reset-password")
@limiter.limit("5/minute")
async def reset_password(request: Request, response: Response, req: ResetRequest,
                         background: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    if req.code is None and req.new_password is None:
        return await handle("reset-password", req, response, db, background)
    if not req.code or not req.new_password:
        raise HTTPException(422, "Для смены пароля нужны код и новый пароль.")
    try:
        validate_password(req.new_password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    response.headers["Cache-Control"] = "no-store"
    return await privacy.confirm(db, "reset-password", req.email, req.code,
                                 background=background, new_password=req.new_password)


@router.post("/link-email")
@limiter.limit("5/minute")
async def link_email(request: Request, response: Response, req: LinkRequest,
                     background: BackgroundTasks, db: AsyncSession = Depends(get_db),
                     user: User = Depends(get_current_user)):
    """Первичная привязка для локальных аккаунтов, созданных без email."""
    if not await run_in_threadpool(verify_password, req.password, user.password_hash):
        raise HTTPException(403, "Проверьте пароль.")
    if user.email and (not req.code or user.email != req.email):
        raise HTTPException(409, "Почта уже привязана.")
    try:
        return await handle("link-email", req, response, db, background, user.id)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, "Не удалось привязать адрес.") from None
