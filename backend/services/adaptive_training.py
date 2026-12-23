"""Агрегация учебных попыток для персонального подбора B1."""

from __future__ import annotations

from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.game_mistake import GameMistake
from backend.models.skill_metrics import UserPhaseHistory
from backend.services.game_mistakes import topic_game_totals
from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_task import TrainingTask
from backend.services.skill_levels import MIN_ATTEMPTS, strength
from backend.services.adaptive_logic import (
    TOPIC_HIGH_RELIABILITY_ATTEMPTS,
    TOPIC_MIN_RELIABLE_ATTEMPTS,
    TOPIC_PRIOR_ACCURACY,
    TOPIC_PRIOR_ATTEMPTS,
    TOPIC_STRONG_SCORE_FROM,
    TOPIC_WEAK_SCORE_BELOW,
    rank_topic_profile,
    score_topic_profile,
)
from backend.services.course_topics import (
    COURSE_TOPIC_META,
    primary_course_topic_for_puzzle,
)


async def build_weakness_profile(
    db: AsyncSession,
    *,
    user_id: int,
    puzzle_base: dict | None,
) -> dict:
    """Агрегирует training_attempts и puzzle_attempts по темам курса."""
    module_rows = (
        await db.execute(
            select(TrainingModule.slug, TrainingModule.title)
            .where(TrainingModule.enabled.is_(True))
            .order_by(TrainingModule.sort_order, TrainingModule.id)
        )
    ).all()

    ordered_slugs = [slug for slug, _title in module_rows if slug in COURSE_TOPIC_META]
    if not ordered_slugs:
        ordered_slugs = list(COURSE_TOPIC_META)

    module_titles = {slug: title for slug, title in module_rows}

    stats: dict[str, dict[str, int]] = {
        slug: {
            "training_attempts": 0,
            "training_correct": 0,
            "puzzle_attempts": 0,
            "puzzle_correct": 0,
        }
        for slug in ordered_slugs
    }

    training_rows = (
        await db.execute(
            select(TrainingModule.slug, TrainingAttempt.correct)
            .select_from(TrainingAttempt)
            .join(TrainingTask, TrainingAttempt.task_id == TrainingTask.id)
            .join(TrainingLesson, TrainingTask.lesson_id == TrainingLesson.id)
            .join(TrainingModule, TrainingLesson.module_id == TrainingModule.id)
            .where(
                TrainingAttempt.user_id == user_id,
                TrainingModule.enabled.is_(True),
                TrainingLesson.enabled.is_(True),
                TrainingTask.enabled.is_(True),
            )
        )
    ).all()

    for slug, correct in training_rows:
        if slug not in stats:
            continue
        stats[slug]["training_attempts"] += 1
        if correct:
            stats[slug]["training_correct"] += 1

    puzzle_lookup = {
        str(p.get("id", "")): p for p in (puzzle_base or {}).get("puzzles", [])
    }
    puzzle_rows = (
        await db.execute(
            select(PuzzleAttempt.puzzle_id, PuzzleAttempt.correct).where(
                PuzzleAttempt.user_id == user_id
            )
        )
    ).all()

    unmapped_puzzle_attempts = 0
    for puzzle_id, correct in puzzle_rows:
        slug = primary_course_topic_for_puzzle(puzzle_lookup.get(str(puzzle_id)))
        if not slug or slug not in stats:
            unmapped_puzzle_attempts += 1
            continue
        stats[slug]["puzzle_attempts"] += 1
        if correct:
            stats[slug]["puzzle_correct"] += 1

    game_rows = (await db.scalars(
        select(GameMistake).where(GameMistake.user_id == user_id)
    )).all()
    game_stats, games_summary = topic_game_totals(game_rows)

    # У турнирных партий своя нумерация. Для Maia и PvP по номеру
    # партии и полухода исключаем ошибки, уже сохранённые для переигрывания.
    saved = {(m.game_id, m.ply) for m in game_rows if m.topic_slug}
    review_counts = Counter()
    for mode, number, evidence in await db.execute(
        select(UserPhaseHistory.mode, UserPhaseHistory.match_number, UserPhaseHistory.payload["review_topics"])
        .where(UserPhaseHistory.user_id == user_id)
    ):
        for ply, slug in evidence or []:
            if mode == "tournament" or (number, ply) not in saved:
                review_counts[slug] += 1

    topics: list[dict] = []
    for slug in ordered_slugs:
        s = stats[slug]
        learning_attempts = s["training_attempts"] + s["puzzle_attempts"]
        learning_correct = s["training_correct"] + s["puzzle_correct"]
        game = game_stats.get(slug, {"mistakes": 0, "blunders": 0, "practiced": 0, "solved": 0})
        # Every game mistake adds one negative observation; a successful
        # independent correction adds ONE positive observation forever.
        attempts = learning_attempts + game["mistakes"] + game["solved"] + review_counts[slug]
        correct = learning_correct + game["solved"]
        accuracy = round(correct * 100 / attempts, 1) if attempts else None
        learning_accuracy = (round(learning_correct * 100 / learning_attempts, 1)
                             if learning_attempts else None)
        topics.append(
            {
                "slug": slug,
                "title": module_titles.get(slug) or COURSE_TOPIC_META[slug]["title"],
                "attempts": attempts,
                "correct": correct,
                "accuracy": accuracy,
                "strength_level": strength(accuracy, attempts >= MIN_ATTEMPTS),
                "learning_accuracy": learning_accuracy,
                "learning_attempts": learning_attempts,
                "review_mistakes": review_counts[slug],
                "games": {
                    "mistakes": game["mistakes"], "blunders": game["blunders"],
                    "practiced": game["practiced"], "solved": game["solved"],
                },
                "training": {
                    "attempts": s["training_attempts"],
                    "correct": s["training_correct"],
                },
                "puzzles": {
                    "attempts": s["puzzle_attempts"],
                    "correct": s["puzzle_correct"],
                },
            }
        )

    topics = score_topic_profile(topics)
    weak_topics, strong_topics = rank_topic_profile(topics)

    mapped_attempts = sum(int(topic.get("attempts") or 0) for topic in topics)
    mapped_correct = sum(int(topic.get("correct") or 0) for topic in topics)
    overall_accuracy = (
        round(mapped_correct * 100 / mapped_attempts, 1)
        if mapped_attempts else None
    )
    classifications = {
        key: sum(topic.get("classification") == key for topic in topics)
        for key in ("weak", "developing", "strong", "insufficient")
    }

    return {
        "topics": topics,
        "weak_topics": weak_topics,
        "strong_topics": strong_topics,
        "summary": {
            "mapped_attempts": mapped_attempts,
            "mapped_correct": mapped_correct,
            "overall_accuracy": overall_accuracy,
            "observed_topics": sum(bool(topic.get("observed")) for topic in topics),
            "reliable_topics": sum(bool(topic.get("reliable")) for topic in topics),
            "weak_topics": classifications["weak"],
            "developing_topics": classifications["developing"],
            "strong_topics": classifications["strong"],
            "insufficient_topics": classifications["insufficient"],
        },
        "calculation": {
            "accuracy_formula": "correct / attempts * 100",
            "rank_score_formula": "(correct + prior_correct) / (attempts + prior_attempts) * 100",
            "prior_attempts": TOPIC_PRIOR_ATTEMPTS,
            "prior_accuracy": TOPIC_PRIOR_ACCURACY,
            "min_reliable_attempts": TOPIC_MIN_RELIABLE_ATTEMPTS,
            "weak_accuracy_below": TOPIC_WEAK_SCORE_BELOW,
            "strong_accuracy_from": TOPIC_STRONG_SCORE_FROM,
            "high_reliability_attempts": TOPIC_HIGH_RELIABILITY_ATTEMPTS,
        },
        "unmapped_puzzle_attempts": unmapped_puzzle_attempts,
        "games": games_summary,
        "selection_rule": {
            "weak_share": 0.70,
            "strong_share": 0.30,
            "weak_topic_count": 3,
            "min_attempts": MIN_ATTEMPTS,
            "min_reliable_attempts": TOPIC_MIN_RELIABLE_ATTEMPTS,
        },
    }


async def compute_learning_progress(
    db: AsyncSession,
    *,
    user_id: int,
) -> dict:
    """Прогресс по тактическим паззлам для конкретного пользователя.

    Единый источник для /api/learning/progress и для админ-просмотра
    (GET /api/admin/users/{user_id}/stats).

    ``accuracy`` - это доля РЕШЁННЫХ задач от ВЗЯТЫХ (solve rate по уникальным
    ``puzzle_id``), а не доля верных строк-ходов. Так «Точность попыток» на
    витрине совпадает с показанными рядом «решено · N попробовано».
    Строки-попытки (``attempts``/``correct_attempts``) остаются отдельными
    счётчиками активности и включают неверные ходы.
    """
    total_attempts = int(
        await db.scalar(
            select(func.count(PuzzleAttempt.id)).where(PuzzleAttempt.user_id == user_id)
        )
        or 0
    )
    correct_attempts = int(
        await db.scalar(
            select(func.count(PuzzleAttempt.id)).where(
                PuzzleAttempt.user_id == user_id,
                PuzzleAttempt.correct.is_(True),
            )
        )
        or 0
    )
    attempted = int(
        await db.scalar(
            select(func.count(func.distinct(PuzzleAttempt.puzzle_id))).where(
                PuzzleAttempt.user_id == user_id
            )
        )
        or 0
    )
    solved = int(
        await db.scalar(
            select(func.count(func.distinct(PuzzleAttempt.puzzle_id))).where(
                PuzzleAttempt.user_id == user_id,
                PuzzleAttempt.correct.is_(True),
            )
        )
        or 0
    )

    accuracy = round(solved * 100 / attempted, 1) if attempted else None

    # Текущая серия подряд верно решённых пазлов. Серию растят только ПЕРВЫЕ
    # решения пазла (его ещё ни разу не пробовали). Ошибка или решение
    # с подсказкой обнуляют её, а повторное решение уже пробованного пазла
    # нейтрально: серию не растягивает и не обрывает (ошибка уже обнулила).
    attempt_rows = await db.scalars(
        select(PuzzleAttempt)
        .where(PuzzleAttempt.user_id == user_id)
        .order_by(PuzzleAttempt.id)
    )
    seen_puzzle_ids: set[str] = set()
    puzzle_streak = 0
    for row in attempt_rows:
        is_first_attempt = row.puzzle_id not in seen_puzzle_ids
        seen_puzzle_ids.add(row.puzzle_id)
        # Серию меняет только первая попытка; повторная - нейтральна.
        if is_first_attempt:
            if not row.correct or row.hint_used:
                puzzle_streak = 0
            else:
                puzzle_streak += 1

    return {
        "attempted": attempted,
        "solved": solved,
        "attempts": total_attempts,
        "correct_attempts": correct_attempts,
        "accuracy": accuracy,
        "puzzle_streak": puzzle_streak,
    }
