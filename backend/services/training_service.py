"""Сервисный слой учебной подсистемы."""

from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_task import TrainingTask
from backend.models.user import User
from backend.services.local_time import local_today, to_local_date
from backend.services.training_checker import TrainingCheckResult
from backend.services.training_course_data import (
    LEVEL_LABELS,
    MODULES,
    module_accessible,
    module_required_elo,
)

# Публичный список курса определяется декларативными данными.
# Старые строки БД остаются для истории попыток, но не появляются в API.
# Будущие модули можно показывать, объявив их в MODULES.
COURSE_MODULE_SLUGS = frozenset(module["slug"] for module in MODULES)

# Сколько РАЗНЫХ задач нужно решить за день, чтобы день считался занятием
# и продлевал серию дней. Повторное решение той же задачи не считается.
PUZZLES_PER_ACTIVE_DAY = 3


async def list_modules(
    db: AsyncSession, *, user_elo: int | None = None, onboarding_completed: bool = True
) -> list[dict]:
    """Список модулей с признаком доступности по Elo пользователя.

    ``locked`` и ``required_elo`` считаются здесь, чтобы интерфейс и API
    использовали одно правило. Без рейтинга закрыты модули выше базовой
    корзины (``required_elo > 0``).
    """
    modules = (
        await db.scalars(
            select(TrainingModule)
            .where(TrainingModule.slug.in_(COURSE_MODULE_SLUGS))
            .order_by(TrainingModule.sort_order, TrainingModule.id)
        )
    ).all()

    result: list[dict] = []
    for module in modules:
        lesson_count = await db.scalar(
            select(func.count(TrainingLesson.id)).where(
                TrainingLesson.module_id == module.id,
                TrainingLesson.enabled.is_(True),
            )
        )
        task_count = await db.scalar(
            select(func.count(TrainingTask.id))
            .join(TrainingLesson, TrainingTask.lesson_id == TrainingLesson.id)
            .where(
                TrainingLesson.module_id == module.id,
                TrainingLesson.enabled.is_(True),
                TrainingTask.enabled.is_(True),
            )
        )
        required_elo = module_required_elo(module.slug)
        result.append(
            {
                "id": module.id,
                "slug": module.slug,
                "title": module.title,
                "description": module.description,
                "sort_order": module.sort_order,
                "enabled": module.enabled,
                "level_label": LEVEL_LABELS.get(module.slug),
                "required_elo": required_elo,
                "locked": not module_accessible(module.slug, user_elo, onboarding_completed=onboarding_completed),
                "lesson_count": int(lesson_count or 0),
                "task_count": int(task_count or 0),
            }
        )
    return result


async def get_module_by_slug(db: AsyncSession, slug: str) -> TrainingModule | None:
    if slug not in COURSE_MODULE_SLUGS:
        return None
    return await db.scalar(select(TrainingModule).where(TrainingModule.slug == slug))


async def list_module_lessons(db: AsyncSession, module_id: int) -> list[dict]:
    lessons = (
        await db.scalars(
            select(TrainingLesson)
            .where(TrainingLesson.module_id == module_id, TrainingLesson.enabled.is_(True))
            .order_by(TrainingLesson.sort_order, TrainingLesson.id)
        )
    ).all()

    result: list[dict] = []
    for lesson in lessons:
        task_count = await db.scalar(
            select(func.count(TrainingTask.id)).where(
                TrainingTask.lesson_id == lesson.id,
                TrainingTask.enabled.is_(True),
            )
        )
        result.append(
            {
                "id": lesson.id,
                "slug": lesson.slug,
                "title": lesson.title,
                "section_title": lesson.section_title,
                "sort_order": lesson.sort_order,
                "task_count": int(task_count or 0),
            }
        )
    return result


async def get_lesson(db: AsyncSession, lesson_id: int) -> TrainingLesson | None:
    return await db.scalar(
        select(TrainingLesson)
        .join(TrainingModule, TrainingLesson.module_id == TrainingModule.id)
        .where(
            TrainingLesson.id == lesson_id,
            TrainingModule.slug.in_(COURSE_MODULE_SLUGS),
        )
    )


async def list_lesson_tasks(db: AsyncSession, lesson_id: int) -> list[TrainingTask]:
    return (
        await db.scalars(
            select(TrainingTask)
            .where(TrainingTask.lesson_id == lesson_id, TrainingTask.enabled.is_(True))
            .order_by(TrainingTask.sort_order, TrainingTask.id)
        )
    ).all()


async def get_task(db: AsyncSession, task_id: int) -> TrainingTask | None:
    return await db.scalar(
        select(TrainingTask)
        .join(TrainingLesson, TrainingTask.lesson_id == TrainingLesson.id)
        .join(TrainingModule, TrainingLesson.module_id == TrainingModule.id)
        .where(
            TrainingTask.id == task_id,
            TrainingModule.slug.in_(COURSE_MODULE_SLUGS),
        )
    )


async def save_attempt(
    db: AsyncSession,
    *,
    task: TrainingTask,
    user: User | None,
    answer: dict,
    result: TrainingCheckResult,
    hints_used: int,
    response_time_ms: int | None,
) -> TrainingAttempt:
    attempt_number = 1
    if user is not None:
        previous = await db.scalar(
            select(func.count(TrainingAttempt.id)).where(
                TrainingAttempt.user_id == user.id,
                TrainingAttempt.task_id == task.id,
            )
        )
        attempt_number = int(previous or 0) + 1

    attempt = TrainingAttempt(
        user_id=user.id if user else None,
        task_id=task.id,
        answer=answer,
        correct=result.correct,
        score=result.score,
        attempt_number=attempt_number,
        hints_used=hints_used,
        response_time_ms=response_time_ms,
    )
    db.add(attempt)
    await db.commit()
    await db.refresh(attempt)
    return attempt


def _current_streak(activity_dates: set, today=None) -> int:
    """Возвращает текущую серию дней занятий.

    ``activity_dates`` - только дни, которые считаются занятием: в них решено
    минимум ``PUZZLES_PER_ACTIVE_DAY`` разных задач или выполнено задание
    модуля курса (см. ``get_training_progress``). Простой заход на сайт
    серию не продлевает.

    Серия не обнуляется утром нового дня: если сегодня занятий ещё не было,
    но вчера были, отсчёт продолжается от вчерашней даты. Пропущенный
    полный день обнуляет серию.
    """
    if not activity_dates:
        return 0

    today = today or local_today()
    if today in activity_dates:
        cursor = today
    elif today - timedelta(days=1) in activity_dates:
        cursor = today - timedelta(days=1)
    else:
        return 0

    streak = 0
    while cursor in activity_dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


async def get_training_progress(
    db: AsyncSession, user_id: int, *, user_elo: int | None = None, onboarding_completed: bool = True
) -> dict:
    """Агрегирует прогресс пользователя по учебному курсу.

    Модуль считается пройденным, когда пользователь хотя бы один раз
    правильно выполнил каждое включённое задание этого модуля.
    Accuracy считается по всем строкам training_attempts, включая повторы.

    В цели курса входят только модули, доступные пользователю по Elo:
    закрытые модули из ``modules.total/percent/items`` исключены, иначе
    прогресс курса никогда не дошёл бы до 100%. История попыток и серия
    дней при этом не обрезаются - это статистика, а не доступ.

    Помимо итогов, ответ несёт разбивку ``modules.items``: по каждому
    модулю - счётчики заданий и список уроков. Она нужна фронту для
    прогресс-баров на карточках модулей и для отметки решённых заданий
    в списке уроков. Разбивка лежит внутри ``modules``, а не на верхнем
    уровне: контракт /api/training/progress включает четыре ключа
    (modules, attempts, streak, stars) - см. test_training_progress_contract.

    Точность по темам курса здесь НЕ считается: единственный источник
    совмещённого профиля (training + puzzles) - build_weakness_profile,
    который отдаётся `/api/learning/weaknesses`. Он же питает адаптивный
    подбор и B2, поэтому виджет показывает те же цифры, что используют
    алгоритмы, а не независимый расчёт по одному треку.
    """
    modules = (
        await db.scalars(
            select(TrainingModule)
            .where(
                TrainingModule.enabled.is_(True),
                TrainingModule.slug.in_(COURSE_MODULE_SLUGS),
            )
            .order_by(TrainingModule.sort_order, TrainingModule.id)
        )
    ).all()

    # Цель курса - только доступные модули, как и выключенные из неё.
    modules = [
        module
        for module in modules
        if module_accessible(module.slug, user_elo, onboarding_completed=onboarding_completed)
    ]

    module_ids = [module.id for module in modules]
    star_bests: dict[int, int] = {}
    star_tasks = []
    previous_by_lesson = {}
    tasks_by_module: dict[int, set[int]] = {module.id: set() for module in modules}
    tasks_by_lesson: dict[int, set[int]] = {}

    if module_ids:
        task_rows = (
            await db.execute(
                select(
                    TrainingTask.id,
                    TrainingTask.task_type,
                    TrainingTask.title,
                    TrainingTask.payload["piece"].as_string(),
                    TrainingLesson.id,
                    TrainingLesson.module_id,
                )
                .join(TrainingLesson, TrainingTask.lesson_id == TrainingLesson.id)
                .where(
                    TrainingLesson.module_id.in_(module_ids),
                    TrainingLesson.enabled.is_(True),
                    TrainingTask.enabled.is_(True),
                )
                .order_by(TrainingLesson.id, TrainingTask.sort_order, TrainingTask.id)
            )
        ).all()
        for task_id, kind, title, piece, lesson_id, module_id in task_rows:
            if kind == "collect_stars":
                star_bests[task_id] = 0
                star_tasks.append((task_id, title, piece, previous_by_lesson.get(lesson_id)))
            previous_by_lesson[lesson_id] = task_id
            tasks_by_module[module_id].add(task_id)
            tasks_by_lesson.setdefault(lesson_id, set()).add(task_id)

    lesson_ids_by_module: dict[int, list[int]] = {module.id: [] for module in modules}

    if module_ids:
        lesson_rows = (
            await db.execute(
                select(TrainingLesson.id, TrainingLesson.module_id)
                .where(
                    TrainingLesson.module_id.in_(module_ids),
                    TrainingLesson.enabled.is_(True),
                )
                .order_by(TrainingLesson.sort_order, TrainingLesson.id)
            )
        ).all()
        for lesson_id, module_id in lesson_rows:
            lesson_ids_by_module[module_id].append(lesson_id)

    attempt_rows = (
        await db.execute(
            select(
                TrainingAttempt.task_id,
                TrainingAttempt.correct,
                TrainingAttempt.created_at,
                TrainingAttempt.score,
            )
            .join(TrainingTask, TrainingAttempt.task_id == TrainingTask.id)
            .join(TrainingLesson, TrainingTask.lesson_id == TrainingLesson.id)
            .join(TrainingModule, TrainingLesson.module_id == TrainingModule.id)
            .where(
                TrainingAttempt.user_id == user_id,
                TrainingModule.enabled.is_(True),
                TrainingModule.slug.in_(COURSE_MODULE_SLUGS),
                TrainingLesson.enabled.is_(True),
                TrainingTask.enabled.is_(True),
            )
        )
    ).all()

    correct_task_ids: set[int] = set()
    # День засчитывается в серию, только если это был день занятий:
    # выполнено хотя бы одно задание модуля курса ИЛИ решено
    # PUZZLES_PER_ACTIVE_DAY разных задач. Простой заход на сайт
    # (регистрация/вход/открытие приложения) серию не продлевает.
    activity_dates: set[date] = set()

    total_attempts = 0
    total_correct = 0
    for task_id, correct, created_at, score in attempt_rows:
        if task_id in star_bests:
            star_bests[task_id] = max(star_bests[task_id], min(3, round(3 * (score or 0))))
        total_attempts += 1
        if correct:
            total_correct += 1
            correct_task_ids.add(task_id)

        if correct and created_at is not None:
            activity_dates.add(to_local_date(created_at))

    # Паззлы: день занятий - не меньше трёх РАЗНЫХ верно решённых задач.
    # Повторное решение той же задачи прогресс дня не увеличивает.
    # У паззлов нет флага enabled - берём все попытки пользователя.
    puzzle_rows = (
        await db.execute(
            select(
                PuzzleAttempt.puzzle_id,
                PuzzleAttempt.correct,
                PuzzleAttempt.created_at,
            ).where(
                PuzzleAttempt.user_id == user_id,
            )
        )
    ).all()
    solved_by_day: dict[date, set[str]] = {}
    for puzzle_id, correct, created_at in puzzle_rows:
        if not correct or created_at is None or puzzle_id is None:
            continue
        solved_by_day.setdefault(to_local_date(created_at), set()).add(str(puzzle_id))
    for day, puzzle_ids in solved_by_day.items():
        if len(puzzle_ids) >= PUZZLES_PER_ACTIVE_DAY:
            activity_dates.add(day)

    completed_modules = 0
    module_items = []

    for module in modules:
        task_ids = tasks_by_module.get(module.id, set())
        solved = len(task_ids & correct_task_ids)
        total = len(task_ids)
        completed = bool(task_ids) and task_ids.issubset(correct_task_ids)
        if completed:
            completed_modules += 1

        lessons = []
        for lesson_id in lesson_ids_by_module.get(module.id, []):
            lesson_tasks = tasks_by_lesson.get(lesson_id, set())
            lesson_total = len(lesson_tasks)
            solved_ids = lesson_tasks & correct_task_ids
            lesson_solved = len(solved_ids)
            lessons.append(
                {
                    "id": lesson_id,
                    "tasks_total": lesson_total,
                    "tasks_solved": lesson_solved,
                    "percent": (
                        round(lesson_solved * 100 / lesson_total, 1)
                        if lesson_total
                        else 0.0
                    ),
                    # ID решённых заданий - фронт по ним красит «прогресс-дотсы»
                    # в списке заданий урока и переживает перезаход.
                    "solved_task_ids": sorted(solved_ids),
                }
            )

        module_items.append(
            {
                "id": module.id,
                "slug": module.slug,
                "title": module.title,
                "tasks_total": total,
                "tasks_solved": solved,
                "percent": round(solved * 100 / total, 1) if total else 0.0,
                "completed": completed,
                "lessons": lessons,
            }
        )

    total_modules = len(modules)
    module_percent = round(completed_modules * 100 / total_modules, 1) if total_modules else 0.0
    overall_accuracy = round(total_correct * 100 / total_attempts, 1) if total_attempts else None

    return {
        "modules": {
            "completed": completed_modules,
            "total": total_modules,
            "percent": module_percent,
            "items": module_items,
        },
        "attempts": {
            "total": total_attempts,
            "correct": total_correct,
            "accuracy": overall_accuracy,
        },
        "stars": {
            "by_task": star_bests,
            "items": [
                {
                    "id": task_id,
                    "title": title,
                    "piece": piece,
                    "completed": task_id in correct_task_ids,
                    "unlocked": previous is None or previous in correct_task_ids or task_id in correct_task_ids,
                }
                for task_id, title, piece, previous in star_tasks
            ],
            "earned": sum(star_bests.values()),
            "possible": len(star_bests) * 3,
        },
        "streak": _current_streak(activity_dates, today=local_today()),
    }
