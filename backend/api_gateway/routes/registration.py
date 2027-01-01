"""Подтверждение регистрации, журнал отметок и уведомления об инцидентах."""
import asyncio
import hashlib
import logging
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_admin
from backend.api_gateway.rate_limit import limiter
from backend.api_gateway.routes.admin_documents import public_legal_document
from backend.api_gateway.routes.chess_profile import LinkChessAccountRequest, link_chess_account
from backend.db.session import get_db
from backend.models import PendingRegistration, RegistrationConsent, User
from backend.models.user import ROLE_LEARNER
from backend.services import account_mail
from backend.services.assessment import RATING_FLOOR, rating_group_for
from backend.services.audit_log import record_audit_event
from backend.services.local_time import to_local_date
from backend.services.privacy import serialize_sqlite
from backend.services.user_activity import record_user_visit

router = APIRouter(tags=["registration"])


async def consent_version(db):
    # Ровно тот же PDF, который отдаёт ссылка в форме, включая замены через админку.
    document = await public_legal_document("consent", db)

    def checksum():
        with Path(document.path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    try:
        return await asyncio.to_thread(checksum)
    except OSError as exc:
        raise HTTPException(503, "Документ согласия временно недоступен.") from exc


@router.get("/api/auth/consent-version")
async def version(response: Response, db: AsyncSession = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    return {"version": await consent_version(db)}


async def ensure_available(db, login, email):
    existing = await db.scalar(select(User.id).execution_options(include_pending=True).where(or_(
        func.lower(User.login) == login.lower(), func.lower(User.nickname) == login.lower(),
    )))
    if existing is not None:
        raise HTTPException(409, "Логин уже занят")
    if await db.scalar(select(User.id).execution_options(include_pending=True).where(
            func.lower(User.email) == email.lower())) is not None:
        raise HTTPException(409, "Email уже занят")


def consent_fields(data):
    return dict(personal=data.personal, representative=data.representative,
                child_mailbox=data.child_mailbox, document_version=data.document_version)


async def stage_registration(db, req, password_hash, now):
    token = secrets.token_urlsafe(32)
    link = account_mail.activation_url(token)
    key = hashlib.sha256(token.encode()).hexdigest()
    recent = await db.scalar(select(PendingRegistration.digest).where(
        func.lower(PendingRegistration.email) == req.email.lower(),
        PendingRegistration.accepted_at > now - timedelta(minutes=1),
    ))
    if recent:
        raise HTTPException(429, "Запросите письмо повторно через минуту.", headers={"Retry-After": "60"})
    db.add(PendingRegistration(
        digest=key, email=req.email, guardian_email=req.guardian_email, login=req.login,
        password_hash=password_hash, age=req.age, accepted_at=now,
        chess_platform=req.chess_profile.platform if req.chess_profile else None,
        chess_username=req.chess_profile.username.strip() if req.chess_profile else None,
        expires_at=now + timedelta(hours=24), **consent_fields(req),
    ))
    await db.commit()
    try:
        await account_mail.send_activation(req.email, link)
    except Exception:
        await db.execute(delete(PendingRegistration).where(PendingRegistration.digest == key))
        await db.commit()
        raise HTTPException(503, "Не удалось отправить письмо. Повторите регистрацию позже.") from None


async def create_account(db, data):
    accepted_at = data.accepted_at.replace(tzinfo=UTC)
    user = User(
        login=data.login, nickname=data.login, email=data.email, password_hash=data.password_hash,
        role=ROLE_LEARNER, elo=RATING_FLOOR, skill_band=rating_group_for(RATING_FLOOR)["id"],
        registration_age=data.age, parental_contact=data.guardian_email,
        parental_consent=data.representative if data.age < 18 else None,
        created_at=accepted_at.astimezone(UTC).replace(tzinfo=None),
        majority_on=account_mail.majority_date(to_local_date(accepted_at), data.age),
    )
    db.add(user)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(409, "Логин или почта уже заняты.") from exc
    db.add(RegistrationConsent(user_id=user.id, accepted_at=accepted_at, **consent_fields(data)))
    await db.execute(delete(PendingRegistration).where(or_(
        func.lower(PendingRegistration.email) == user.email.lower(),
        func.lower(PendingRegistration.login) == user.login.lower(),
    )))
    await record_user_visit(db, user.id)
    return user


class Confirmation(BaseModel):
    token: str = Field(pattern=r"^[a-zA-Z0-9_-]{43}$")


@router.post("/api/auth/confirm-registration")
@limiter.limit("20/minute")
async def confirm_registration(request: Request, response: Response, req: Confirmation,
                               background: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    await serialize_sqlite(db)
    digest = hashlib.sha256(req.token.encode()).hexdigest()
    row = await db.scalar(select(PendingRegistration).where(
        PendingRegistration.digest == digest, PendingRegistration.expires_at > datetime.now(UTC)
    ).with_for_update())
    if not row:
        raise HTTPException(400, "Ссылка недействительна или истекла. Если вы уже подтвердили почту, войдите.")
    if row.document_version != await consent_version(db):
        raise HTTPException(409, "Согласие изменилось. Пройдите регистрацию заново.")
    await ensure_available(db, row.login, row.email)
    platform, username = row.chess_platform, row.chess_username
    user = await create_account(db, row)
    await db.commit()
    record_audit_event("auth.register", actor=user, summary="Регистрация подтверждена по почте")
    background.add_task(account_mail.notify, account_mail.recipients(user), "activated")
    result = {"status": "activated"}
    if platform and username:
        # Внешний сервис может быть недоступен. Активация уже завершена.
        try:
            profile = LinkChessAccountRequest(platform=platform, username=username)
            await link_chess_account(profile, user=user, db=db)
            result["profile_linked"] = True
        except Exception as exc:
            await db.rollback()
            logging.getLogger(__name__).warning("registration_profile_link_failed error=%s", type(exc).__name__)
            result["profile_linked"] = False
    return result


@router.get("/api/admin/consents")
async def consents(response: Response, before: int | None = Query(None, gt=0),
                   admin: User = Depends(get_current_admin), db: AsyncSession = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    stmt = select(RegistrationConsent).order_by(RegistrationConsent.id.desc()).limit(51)
    if before:
        stmt = stmt.where(RegistrationConsent.id < before)
    rows = (await db.scalars(stmt)).all()
    return {"items": [
        {"id": item.id, "user_id": item.user_id, **consent_fields(item),
         "accepted_at": item.accepted_at.replace(tzinfo=UTC),
         "actor": ("both" if item.representative else "personal") if item.personal else "representative"}
        for item in rows[:50]
    ], "next": rows[49].id if len(rows) > 50 else None}


class Incident(BaseModel):
    details: str = Field(min_length=10, max_length=3000, pattern=r"\S")


@router.post("/api/admin/users/{user_id}/notify-incident")
@limiter.limit("20/minute")
async def incident(request: Request, response: Response, user_id: int, req: Incident,
                   admin: User = Depends(get_current_admin), db: AsyncSession = Depends(get_db)):
    user = await db.scalar(select(User).where(User.id == user_id).execution_options(include_pending=True))
    if user is None or not user.email:
        raise HTTPException(404, "Пользователь с почтой не найден.")
    target = account_mail.recipients(user)
    delivery = await account_mail.notify(target, "incident", req.details.strip())
    record_audit_event("admin.incident_notice", actor=admin, target=user,
                       summary="Уведомление об инциденте", meta=delivery)
    if not delivery["sent"]:
        raise HTTPException(503, "Не удалось отправить уведомление.")
    return delivery
