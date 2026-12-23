"""Допуск к финалу по заданиям текущей рейтинговой корзины."""
from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_task import TrainingTask
from backend.services.band_tournament import CUPS, MAX_BAND, band_index
from backend.services.training_course_data import LEVEL_LABELS, MODULES, module_required_elo


async def final_access(db: AsyncSession, user_id: int, band: int, stage: int) -> dict | None:
    if band >= MAX_BAND:
        return None

    # Открытые ранее модули остаются в обучении, но не входят в новый экзамен.
    syllabus = [
        item for item in MODULES
        if item["enabled"] and item["slug"] in LEVEL_LABELS
        and band_index(module_required_elo(item["slug"])) == band
    ]
    items = []
    if syllabus:
        # Как в get_training_progress: хотя бы один верный ответ на каждое
        # включённое задание. Повторы и задания других игроков не добавляют баллы.
        solved = (
            select(TrainingAttempt.task_id)
            .where(TrainingAttempt.user_id == user_id, TrainingAttempt.correct.is_(True))
            .distinct().subquery()
        )
        rows = await db.execute(
            select(TrainingModule.slug, TrainingModule.title, TrainingModule.enabled,
                   func.count(TrainingTask.id).label("total"),
                   func.count(solved.c.task_id).label("solved"))
            .select_from(TrainingModule)
            .outerjoin(TrainingLesson, and_(
                TrainingLesson.module_id == TrainingModule.id, TrainingLesson.enabled.is_(True),
            ))
            .outerjoin(TrainingTask, and_(
                TrainingTask.lesson_id == TrainingLesson.id, TrainingTask.enabled.is_(True),
            ))
            .outerjoin(solved, solved.c.task_id == TrainingTask.id)
            .where(TrainingModule.slug.in_([item["slug"] for item in syllabus]))
            .group_by(TrainingModule.slug, TrainingModule.title, TrainingModule.enabled)
        )
        counts = {row.slug: row for row in rows}
        for item in syllabus:
            row = counts.get(item["slug"])
            if row is not None and not row.enabled:
                continue
            # Если курс ещё не загружен, не засчитываем пустую базу как победу.
            total = row.total if row else 0
            done = row.solved if row else 0
            items.append({
                "slug": item["slug"], "title": row.title if row else item["title"],
                "tasks_total": total, "tasks_solved": done,
                "completed": total > 0 and done == total,
            })

    completed = sum(item["completed"] for item in items)
    required = len(CUPS[band]) - 1
    return {
        "elo": CUPS[band][-1], "wins": stage, "wins_required": required,
        "modules": items, "completed": completed, "total": len(items),
        "unlocked": stage == required and completed == len(items),
    }
