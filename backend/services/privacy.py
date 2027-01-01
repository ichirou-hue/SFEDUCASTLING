"""Жизненный цикл подтверждённых обращений. UTC в БД, полночь срок не сдвигает."""
import asyncio
import hashlib
import logging
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException
from sqlalchemy import delete, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.security import hash_password
from backend.db.base import Base
from backend.db.session import async_session_factory
from backend.models import AdminDocument, AuditEvent, AvatarCleanup, Game, GameMove, PrivacyCode, User
from backend.models.user import AuthSession, RefreshToken, ROLE_LEARNER
from backend.services import account_mail, avatar_service, privacy_mail
from backend.models.registration import PendingRegistration

logger = logging.getLogger(__name__)
CODE_TTL = timedelta(minutes=15)
RESTORE_WINDOW = timedelta(days=30)
PENDING = {"status": "confirmation_required"}
STATUSES = {
    "withdraw-consent": "erased",
    "delete-account": "scheduled",
    "restore-account": "restored",
    "reset-password": "password_changed",
    "link-email": "linked",
}


def now_utc():
    return datetime.now(UTC)


def utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def digest(action: str, email: str, code: str) -> str:
    return hashlib.sha256(f"{action}\0{email}\0{code}".encode()).hexdigest()


def locked_users():
    return select(User).execution_options(include_pending=True, populate_existing=True).with_for_update()


async def serialize_sqlite(db):
    # SQLite игнорирует FOR UPDATE. До первого чтения резервируем запись,
    # чтобы таймер и восстановление не приняли решение на разных снимках.
    if db.get_bind().dialect.name == "sqlite":
        connection = await db.connection()
        if not (await connection.get_raw_connection()).driver_connection.in_transaction:
            await db.execute(text("BEGIN IMMEDIATE"))


def can_reset(user):
    # Не открываем парольный вход для OAuth и не меняем порядок доступа администраторов.
    return (user.role == ROLE_LEARNER and not user.deletion_due_at
            and user.password_hash.startswith(("$2b$", "$2a$", "$2y$")))


async def issue(db, action, email, background, owner_id=None):
    if not privacy_mail.configured():
        raise HTTPException(503, "Доставка писем не настроена. Обратитесь к оператору.")
    await serialize_sqlite(db)
    query = locked_users()
    if action == "link-email":
        # Только для авторизованных старых аккаунтов без почты. Перепривязки нет.
        query = query.where(User.id == owner_id, User.email.is_(None))
        taken = await db.scalar(select(User.id).where(User.email == email).execution_options(include_pending=True))
        if taken:
            return PENDING
    else:
        query = query.where(User.email == email)
    user = await db.scalar(query)
    if user is None or (action == "reset-password" and not can_reset(user)):
        return PENDING
    now = now_utc()
    due = utc(user.deletion_due_at) if user.deletion_due_at else None
    if (due and due <= now) or (action == "restore-account" and not due):
        return PENDING
    if due and action == "delete-account":
        return PENDING  # повтор не переносит дату уничтожения
    # Не даём посторонним инвалидировать уже доставленное письмо повторными запросами.
    live = (await db.scalars(select(PrivacyCode.created_at).where(
        PrivacyCode.user_id == user.id, PrivacyCode.action == action, PrivacyCode.expires_at > now
    ))).all()
    if len(live) >= 3 or any(now - utc(t) < timedelta(minutes=1) for t in live):
        return PENDING
    code = secrets.token_urlsafe(18)
    key = digest(action, email, code)
    db.add(PrivacyCode(digest=key, action=action, user_id=user.id,
                       created_at=now, expires_at=now + CODE_TTL))
    await db.commit()
    background.add_task(deliver, email, action, code)
    return PENDING


async def deliver(email, action, code):
    try:
        await asyncio.to_thread(privacy_mail.send_code, email, action, code)
    except Exception as exc:
        # SMTP-исключения могут содержать адрес, не пишем их текст в журналы.
        logger.error("privacy_mail_failure %s", type(exc).__name__)
        async with async_session_factory() as db:
            await db.execute(delete(PrivacyCode).where(
                PrivacyCode.digest == digest(action, email, code), PrivacyCode.completed_at.is_(None)))
            await db.commit()


async def invalidate(db, user):
    user.token_version += 1
    for model in (RefreshToken, AuthSession):
        await db.execute(delete(model).where(model.user_id == user.id))


async def erase_games(db, uid):
    # PvP хранится одной строкой на двоих. Сохраняем партию второго игрока
    # без имени, id, рейтинга удалённого и идентификатора комнаты.
    matches = await db.scalars(select(Game).where(Game.engine == "pvp", or_(
        Game.user_id == uid, Game.meta["white_user_id"].as_integer() == uid,
        Game.meta["black_user_id"].as_integer() == uid,
    )).order_by(Game.id).with_for_update())
    for game in matches:
        meta = dict(game.meta or {})
        for side in ("white", "black"):
            if meta.get(side + "_user_id") == uid:
                setattr(game, side, "Удалённый игрок")
                for suffix in ("_user_id", "_name", "_elo"):
                    meta.pop(side + suffix, None)
        meta.pop("pvp_game_id", None)
        other = meta.get("white_user_id") or meta.get("black_user_id")
        game.user_id = other if other and other != uid else uid
        game.meta = meta
    await db.flush()
    owned = select(Game.id).where(Game.user_id == uid)
    await db.execute(delete(GameMove).where(GameMove.game_id.in_(owned)))
    await db.execute(delete(Game).where(Game.user_id == uid))


async def erase(db: AsyncSession, user: User):
    uid = user.id
    if user.avatar_filename:
        db.add(AvatarCleanup(filename=user.avatar_filename))
    await db.execute(update(AdminDocument).where(AdminDocument.uploaded_by_id == uid).values(uploaded_by_id=None))
    await db.execute(delete(AuditEvent).where(or_(
        AuditEvent.actor_user_id == uid, AuditEvent.target_user_id == uid,
        AuditEvent.actor_user_id.is_(None) & AuditEvent.actor_login.in_([user.login, user.email]),
        AuditEvent.target_user_id.is_(None) & (AuditEvent.target_login == user.login),
    )))
    # Явная очистка в обратном порядке зависимостей работает и на SQLite
    # без PRAGMA foreign_keys. Включает SET NULL (чат, датасет и попытки),
    # сессии, историю начислений, купленное оформление, привязки и метрики.
    for table in reversed(Base.metadata.sorted_tables):
        if table is Game.__table__ or "user_id" not in table.c:
            continue
        if any(f.target_fullname == "users.id" for f in table.c.user_id.foreign_keys):
            await db.execute(delete(table).where(table.c.user_id == uid))
    await erase_games(db, uid)
    # Вместе со строкой users исчезают баланс, активные рамка и цвет.
    await db.execute(delete(User).where(User.id == uid))


def receipt(row):
    return {"status": STATUSES[row.action], "processed_at": utc(row.completed_at),
            "delete_at": utc(row.delete_at) if row.delete_at else None}


async def confirm(db, action, email, code, owner_id=None, background=None, *, new_password=None):
    await serialize_sqlite(db)
    key = digest(action, email, code)
    invalid = HTTPException(400, "Код неверен или истёк. Запросите новый код.")
    row = await db.get(PrivacyCode, key)
    if row is None or utc(row.expires_at) <= now_utc():
        raise invalid
    if row.completed_at:
        return receipt(row)
    # Блокируем пользователя раньше кода, как при очистке. На SQLite
    # условный UPDATE также сериализует конкурирующие подтверждения.
    user = await db.scalar(locked_users().where(User.id == row.user_id))
    now = now_utc()
    claimed = await db.scalar(update(PrivacyCode).where(
        PrivacyCode.digest == key, PrivacyCode.user_id == row.user_id,
        PrivacyCode.completed_at.is_(None), PrivacyCode.expires_at > now,
    ).values(completed_at=now, user_id=None, expires_at=now + RESTORE_WINDOW)
        .returning(PrivacyCode.digest).execution_options(synchronize_session=False))
    if claimed:
        await db.refresh(row)
    if not claimed:
        previous = await db.get(PrivacyCode, key, populate_existing=True)
        if previous and previous.completed_at and utc(previous.expires_at) > now:
            return receipt(previous)
        raise invalid
    if not user:
        raise invalid
    target = account_mail.recipients(user)
    due = utc(user.deletion_due_at) if user.deletion_due_at else None
    if action == "link-email":
        if user.id != owner_id or user.email or due:
            raise invalid
        user.email = email
    elif email != user.email:
        raise invalid
    elif action == "reset-password":
        if not can_reset(user) or not new_password:
            raise invalid
        user.password_hash = await asyncio.to_thread(hash_password, new_password)
        await invalidate(db, user)
    elif action == "withdraw-consent":
        # Исполнение сразу укладывается в предел 10 рабочих дней даже в праздники.
        await erase(db, user)
    elif action == "delete-account":
        if not due:
            user.deletion_due_at = now + RESTORE_WINDOW
            await invalidate(db, user)
        row.delete_at = user.deletion_due_at
    elif action == "restore-account":
        if not due or now >= due:
            raise invalid
        user.deletion_due_at = None
        await invalidate(db, user)
    else:
        raise invalid
    # Запоздавшие письма не должны отменить восстановление или удалить новый аккаунт.
    obsolete = delete(PrivacyCode).where(PrivacyCode.user_id == user.id)
    if action == "delete-account":
        # Более строгий отзыв согласия остаётся доступен до конца срока кода.
        obsolete = obsolete.where(PrivacyCode.action != "withdraw-consent")
    if action == "reset-password":
        obsolete = obsolete.where(PrivacyCode.action == "reset-password")
        # Одноразовый сброс не выдаёт квитанцию при повторе с другим паролем.
        await db.delete(row)
    await db.execute(obsolete)
    result = receipt(row)
    uid = user.id
    await db.commit()
    if action in account_mail.NOTICES:
        if background is not None:
            background.add_task(account_mail.notify, target, action)
        else:
            await account_mail.notify(target, action)
    if action in ("withdraw-consent", "delete-account", "reset-password"):
        await close_rooms(uid)
    if action == "withdraw-consent":
        await clean_avatars()
    return result


async def clean_avatars():
    async with async_session_factory() as db:
        for item in (await db.scalars(select(AvatarCleanup).limit(100))).all():
            try:
                path = avatar_service.avatar_path(item.filename)
                if path:
                    path.unlink(missing_ok=True)
            except OSError:
                logger.warning("privacy_avatar_retry")
                continue
            await db.delete(item)
        await db.commit()


async def purge_due():
    now = now_utc()
    async with async_session_factory() as db:
        await db.execute(delete(PendingRegistration).where(PendingRegistration.expires_at <= now))
        await db.execute(delete(PrivacyCode).where(PrivacyCode.expires_at <= now))
        await db.commit()
        ids = (await db.scalars(select(User.id).execution_options(include_pending=True)
            .where(User.deletion_due_at <= now).order_by(User.deletion_due_at))).all()
    removed = 0
    failed = 0
    for uid in ids:
        try:
            async with async_session_factory() as db:
                await serialize_sqlite(db)
                user = await db.scalar(locked_users().where(User.id == uid, User.deletion_due_at <= now)
                                       .with_for_update(skip_locked=True))
                if user:
                    await erase(db, user)
                    await db.commit()
                    removed += 1
        except Exception as exc:
            logger.error("privacy_purge_retry %s", type(exc).__name__)
            failed += 1
    await clean_avatars()
    if failed:
        raise RuntimeError(f"Ошибка очистки для {failed} записей. Требуется повтор.")
    return removed


async def worker():
    while True:
        try:
            await purge_due()
        except Exception as exc:
            logger.error("privacy_cleanup_failure %s", type(exc).__name__)
        await asyncio.sleep(60)


async def close_rooms(uid):
    """Снять объявления и закрыть уже открытые сокеты в игровом процессе."""
    from backend.services.pvp import pvp_manager
    from backend.services.puzzle_duel import puzzle_duel_manager

    sockets = []
    for manager in (pvp_manager, puzzle_duel_manager):
        async with manager.lock:
            for key, room in list(manager.rooms.items()):
                if manager is pvp_manager:
                    players = (room.white, room.black)
                    spectator = room.spectators.pop(uid, None)
                    if spectator:
                        sockets.append(spectator)
                else:
                    players = (room.player("host"), room.player("guest"))
                if not any(player.user_id == uid for player in players):
                    continue
                manager.rooms.pop(key, None)
                if manager is pvp_manager:
                    sockets.extend(room.spectators.values())
                    room.spectators.clear()
                for player in players:
                    if player.websocket:
                        sockets.append(player.websocket)
                        player.websocket = None
    if sockets:
        await asyncio.gather(*(s.close(code=1000, reason="Комната закрыта") for s in sockets),
                             return_exceptions=True)
