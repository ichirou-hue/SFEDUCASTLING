"""Очередь в общей БД. Ни транзакция, ни соединение не удерживаются во время распознавания."""

import asyncio
import io
import logging
import threading
import time
from uuid import uuid4

import chess
from sqlalchemy import delete, func, select, update

from backend.api_gateway import state
from backend.db.session import async_session_factory
from backend.models.vision_job import VisionJob as Job
from backend.services.ai_error_log import record_ai_error

log = logging.getLogger(__name__)
BACKOFF = (2, 8)
MAX_ATTEMPTS = len(BACKOFF) + 1
CAPACITY = 32
TTL = 3600
LEASE = 60
HEARTBEAT = 2
ACTIVE = ("queued", "running", "retrying")
ERRORS = {
    "model_unavailable": "LLaVA не загружена. Проверьте LLAVA_MODEL_PATH и зависимости модели.",
    "unrecognized": "Не удалось распознать доску. Попробуйте другое изображение.",
    "inference_failed": "Ошибка распознавания. Попробуйте повторить задание.",
    "interrupted": "Обработка была прервана. Попробуйте повторить задание.",
}


def now():
    return int(time.time())


async def enqueue(db, user_id, image):
    # Сериализуем проверку вместимости с INSERT. В SQLite запись блокирует других писателей.
    if db.get_bind().dialect.name == "postgresql":
        await db.execute(select(func.pg_advisory_xact_lock(593086276)))
    t = now()
    await db.execute(delete(Job).where(Job.expires_at <= t))
    used = await db.scalar(select(func.count()).select_from(Job).where(Job.image.is_not(None)))
    if used >= CAPACITY:
        return None
    job = Job(id=uuid4().hex, user_id=user_id, status="queued", attempts=0,
              image=image, ready_at=t, expires_at=t + TTL)
    db.add(job)
    await db.commit()
    return job


async def claim(sessions):
    """SKIP LOCKED для PostgreSQL, атомарный UPDATE с повторной проверкой для SQLite."""
    t = now()
    # Для running поле ready_at хранит срок аренды. Забираем только просроченные.
    due = (Job.status.in_(ACTIVE), Job.ready_at <= t, Job.expires_at > t)
    async with sessions.begin() as db:
        await db.execute(delete(Job).where(Job.expires_at <= t))
        # Сбой процесса на последней попытке тоже должен дать конечное состояние.
        await db.execute(update(Job).where(*due, Job.attempts >= MAX_ATTEMPTS).values(
            status="failed", lease=None, error_code="interrupted"))
        candidate = (select(Job.id).where(*due, Job.attempts < MAX_ATTEMPTS)
                     .order_by(Job.ready_at, Job.id).limit(1).with_for_update(skip_locked=True))
        stmt = (update(Job).where(Job.id == candidate.scalar_subquery(), *due)
                .values(status="running", lease=uuid4().hex, attempts=Job.attempts + 1,
                        ready_at=t + LEASE, error_code=None)
                .returning(Job.id, Job.user_id, Job.lease, Job.attempts, Job.image)
                .execution_options(synchronize_session=False))
        return (await db.execute(stmt)).first()


def recognize(image, stop):
    """Блокирующая часть. Никогда не передаём текст исключения или ответ модели в HTTP."""
    try:
        if state.llava_model is None and not state.load_llava():
            return None, "model_unavailable"
        if stop.is_set():
            return None, "interrupted"
        with io.BytesIO(image) as stream:
            fen = state.extract_fen_from_image(stream, stop=stop)
    except Exception:
        return None, "inference_failed"
    try:
        if not isinstance(fen, str) or not fen or len(fen) > 128 or fen.count("/") != 7:
            return None, "unrecognized"
        board = chess.Board(fen)
        if not board.is_valid():
            board.turn = not board.turn
            if not board.is_valid():
                return None, "unrecognized"
        # Из картинки нельзя надёжно узнать очередь хода и права на рокировку.
        return board.board_fen(), None
    except ValueError:
        return None, "unrecognized"


def owned(item):
    return (Job.id == item.id, Job.status == "running", Job.lease == item.lease,
            Job.expires_at > now())


async def finish(sessions, item, fen, error):
    t = now()
    values = dict(lease=None, fen=fen, error_code=error, expires_at=t + TTL)
    if not error:
        values.update(status="succeeded", image=None)
    elif error == "inference_failed" and item.attempts < MAX_ATTEMPTS:
        values.update(status="retrying", ready_at=t + BACKOFF[item.attempts - 1])
    else:
        values.update(status="failed")
    async with sessions.begin() as db:
        result = await db.execute(update(Job).where(*owned(item)).values(**values))
    if result.rowcount and values["status"] == "failed":
        record_ai_error(component="vision", provider="llava", category=error,
                        message=ERRORS[error], endpoint="/api/analyze-image", user_id=item.user_id)


async def run_one(sessions=async_session_factory):
    item = await claim(sessions)
    if item is None:
        return False
    stop = threading.Event()
    work = asyncio.create_task(asyncio.to_thread(recognize, item.image, stop))
    try:
        while not work.done():
            done, _ = await asyncio.wait([work], timeout=HEARTBEAT)
            if done:
                break
            async with sessions.begin() as db:
                renewed = await db.execute(update(Job).where(*owned(item)).values(ready_at=now() + LEASE))
            if not renewed.rowcount:
                stop.set()
                await work
                return True
        await finish(sessions, item, *work.result())
        return True
    finally:
        stop.set()
        if not work.done():
            # Не запускаем следующую генерацию параллельно при сбое БД.
            await asyncio.shield(work)


async def worker(wakeup):
    while True:
        wakeup.clear()
        try:
            if await run_one():
                continue
        except Exception as exc:
            log.error("Сбой очереди распознавания (%s)", type(exc).__name__)
        try:
            await asyncio.wait_for(wakeup.wait(), timeout=3)
        except asyncio.TimeoutError:
            pass
