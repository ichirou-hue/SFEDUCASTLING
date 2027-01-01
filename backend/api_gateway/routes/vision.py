"""Приём изображений и управление заданиями распознавания."""

from anyio import CancelScope, CapacityLimiter, to_thread
from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_admin
from backend.api_gateway.rate_limit import limiter
from backend.api_gateway.upload_security import validate_image_upload
from backend.api_gateway.usage import quota
from backend.db.session import get_db
from backend.models.user import User
from backend.models.vision_job import VisionJob as Job
from backend.services import vision_jobs as jobs
from backend.services.board_crop import BoardNotFound, prepare_board

router = APIRouter(tags=["vision"])
PATH = "/api/analyze-image"
# Ограничиваем число одновременно декодированных изображений по 25 Мп.
_preprocess_slots = CapacityLimiter(2)


def _preprocess(file: UploadFile) -> bytes:
    validate_image_upload(file.file, file.filename, file.content_type)
    try:
        return prepare_board(file.file)
    except BoardNotFound as exc:
        raise HTTPException(422, "Шахматная доска 8×8 не найдена. Покажите всё поле без наклона.") from exc
    except (OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise HTTPException(415, "Изображение повреждено или содержит несколько кадров.") from exc


def view(job, response):
    response.headers["Cache-Control"] = "no-store"
    if job.status in jobs.ACTIVE:
        response.headers["Retry-After"] = "2"
    return {
        "job_id": job.id, "status": job.status, "attempts": job.attempts,
        "max_attempts": jobs.MAX_ATTEMPTS, "fen": job.fen,
        "error_code": job.error_code, "error": jobs.ERRORS.get(job.error_code),
        "retry_in": max(0, job.ready_at - jobs.now()) if job.status == "retrying" else None,
    }


def accepted(job, request, response):
    wakeup = getattr(request.app.state, "vision_wakeup", None)
    if wakeup is not None:
        wakeup.set()
    response.headers["Location"] = f"{PATH}/{job.id}"
    return view(job, response)


@router.post(PATH, status_code=202, dependencies=[Depends(quota("vision"))])
@limiter.limit("10/minute")
async def analyze_image(
    request: Request, response: Response, file: UploadFile = File(...),
    actor: User = Depends(get_current_admin), db: AsyncSession = Depends(get_db),
):
    """Проверить PNG/JPEG/BMP/WebP до 10 МиБ перед постановкой в очередь."""
    # Используем spool самого UploadFile. Не создаём именованную копию на диске.
    try:
        image = await to_thread.run_sync(_preprocess, file, limiter=_preprocess_slots)
    finally:
        with CancelScope(shield=True):
            await file.close()
    job = await jobs.enqueue(db, actor.id, image)
    if job is None:
        raise HTTPException(429, "Очередь заполнена. Попробуйте позже.", headers={"Retry-After": "30"})
    return accepted(job, request, response)


def visible(job_id, actor):
    return Job.id == job_id, Job.user_id == actor.id, Job.expires_at > jobs.now()


async def lookup(db, job_id, actor):
    job = await db.scalar(select(Job).where(*visible(job_id, actor)))
    if job is None:
        raise HTTPException(404, "Задание не найдено или срок хранения истёк.")
    return job


@router.get(PATH + "/{job_id}")
async def status(job_id: str, response: Response, actor: User = Depends(get_current_admin),
                 db: AsyncSession = Depends(get_db)):
    return view(await lookup(db, job_id, actor), response)


@router.delete(PATH + "/{job_id}")
async def cancel(job_id: str, response: Response, actor: User = Depends(get_current_admin),
                 db: AsyncSession = Depends(get_db)):
    """Снять задание с очереди либо удалить исходник после ошибки."""
    await db.execute(update(Job).where(*visible(job_id, actor), Job.status.in_((*jobs.ACTIVE, "failed")))
                     .values(status="cancelled", image=None, error_code=None, lease=None))
    job = await lookup(db, job_id, actor)
    if job.status != "cancelled":
        raise HTTPException(409, "Задание уже выполнено.")
    await db.commit()
    return view(job, response)


@router.post(PATH + "/{job_id}/retry", status_code=202, dependencies=[Depends(quota("vision"))])
@limiter.limit("10/minute")
async def retry(job_id: str, request: Request, response: Response,
                actor: User = Depends(get_current_admin), db: AsyncSession = Depends(get_db)):
    result = await db.execute(update(Job).where(*visible(job_id, actor), Job.status == "failed")
                              .values(status="queued", attempts=0, error_code=None, ready_at=jobs.now(),
                                      expires_at=jobs.now() + jobs.TTL))
    job = await lookup(db, job_id, actor)
    if not result.rowcount:
        raise HTTPException(409, "Повторить можно только задание со статусом failed.")
    await db.commit()
    return accepted(job, request, response)
