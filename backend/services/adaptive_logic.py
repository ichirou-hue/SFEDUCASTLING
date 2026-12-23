"""Чистая логика B1: ранжирование тем и подбор 70/30."""

from __future__ import annotations

import random

import chess

from backend.services.course_topics import primary_course_topic_for_puzzle
from backend.services.skill_levels import MIN_ATTEMPTS, MIN_PHASE_MOVES, MIN_PHASE_GAMES, STRONG, WEAK, strength
from backend.services.difficulty_logic import (
    DEFAULT_DIFFICULTY,
    puzzle_matches_difficulty,
)
from backend.services.puzzle_validation import player_pieces_used_in_solution


TOPIC_PRIOR_ATTEMPTS = 5
TOPIC_PRIOR_ACCURACY = 50.0
TOPIC_MIN_RELIABLE_ATTEMPTS = 5
TOPIC_WEAK_SCORE_BELOW = 65.0
TOPIC_STRONG_SCORE_FROM = 80.0
TOPIC_HIGH_RELIABILITY_ATTEMPTS = 15


def allocation_for_count(count: int) -> tuple[int, int]:
    """Возвращает квоты weak/strong с целевой пропорцией 70/30."""
    count = max(0, int(count))
    weak = int(round(count * 0.70))
    weak = min(count, max(0, weak))
    return weak, count - weak


def _phase_focus_puzzles(
    puzzles: list[dict],
    phase_stats: list[dict] | None,
    *,
    count: int,
    topic_difficulties: dict[str, int] | None,
) -> tuple[list[dict], dict]:
    """Reserve up to 20% of a set for well-observed weaker game phases."""
    count = max(0, int(count))
    phase_slots = int(round(count * 0.20))
    reliable = [
        phase for phase in (phase_stats or [])
        if phase.get("key") in {"opening", "middlegame", "endgame"}
        and phase.get("accuracy_percent") is not None
        and int(phase.get("moves_evaluated") or 0) >= MIN_PHASE_MOVES
        and int(phase.get("games_count") or 0) >= MIN_PHASE_GAMES
    ]
    reliable.sort(key=lambda phase: (float(phase["accuracy_percent"]), phase["key"]))
    metadata = {
        "enabled": False,
        "reason": "insufficient_history" if not reliable else "no_phase_slots",
        "min_evaluated_moves": MIN_PHASE_MOVES,
        "min_games": MIN_PHASE_GAMES,
        "max_share": 0.20,
        "explanation": (
            "Для учёта этапа нужно не менее 5 оценённых ходов в 2 партиях."
            if not reliable else
            "В этом наборе слишком мало мест, чтобы выделить отдельную квоту для этапа."
        ),
        "requested_slots": phase_slots,
        "selected": 0,
        "focus_phase": reliable[0]["key"] if reliable else None,
        "phases": [
            {
                "key": phase["key"],
                "accuracy_percent": phase["accuracy_percent"],
                "moves_evaluated": phase["moves_evaluated"],
                "available": 0,
                "selected": 0,
            }
            for phase in reliable
        ],
    }
    if not reliable or phase_slots == 0:
        return [], metadata

    weights = [max(1.0, 101.0 - float(phase["accuracy_percent"])) for phase in reliable]
    weight_sum = sum(weights)
    raw_quotas = [phase_slots * weight / weight_sum for weight in weights]
    quotas = [int(value) for value in raw_quotas]
    for index in sorted(
        range(len(reliable)),
        key=lambda i: (-(raw_quotas[i] - quotas[i]), i),
    )[: phase_slots - sum(quotas)]:
        quotas[index] += 1

    phase_pools: list[list[dict]] = []
    for index, phase in enumerate(reliable):
        metadata["phases"][index]["available"] = sum(
            phase["key"] in set(puzzle.get("themes") or [])
            and bool(puzzle.get("id"))
            for puzzle in puzzles
        )
    for phase in reliable:
        matching = [
            puzzle for puzzle in puzzles
            if phase["key"] in set(puzzle.get("themes") or [])
            and puzzle.get("id")
        ]
        preferred = []
        other = []
        for puzzle in matching:
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            (preferred if puzzle_matches_difficulty(puzzle, difficulty) else other).append(puzzle)
        random.shuffle(preferred)
        random.shuffle(other)
        # В рамках подходящей сложности отдаём приоритет причинам ошибок
        # именно этого этапа. Затем идут обычные упражнения по его теме.
        focus = phase.get("focus_topics") or []
        def priority(puzzle):
            slug = primary_course_topic_for_puzzle(puzzle)
            return len(focus) - focus.index(slug) if slug in focus else 0
        if focus:
            preferred.sort(key=priority)
            other.sort(key=priority)
        phase_pools.append(other + preferred)

    selected_ids: set[str] = set()
    selected_by_phase = [0] * len(reliable)
    picked: list[dict] = []

    def add_candidate(index: int) -> bool:
        pool = phase_pools[index]
        while pool:
            puzzle = pool.pop()
            puzzle_id = str(puzzle.get("id") or "")
            if not puzzle_id or puzzle_id in selected_ids:
                continue
            selected_ids.add(puzzle_id)
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            picked.append({
                **puzzle,
                "adaptive_group": "phase_focus",
                "adaptive_topic": slug,
                "adaptive_phase": reliable[index]["key"],
                "adaptive_difficulty": difficulty,
                "difficulty_match": puzzle_matches_difficulty(puzzle, difficulty),
            })
            selected_by_phase[index] += 1
            return True
        return False

    for index, quota in enumerate(quotas):
        for _ in range(quota):
            add_candidate(index)

    # If a phase pool is small, spend the unused phase slots on the next
    # weakest phase with available tasks; remaining slots use the normal selector.
    while len(picked) < phase_slots:
        progressed = False
        for index in range(len(reliable)):
            if add_candidate(index):
                progressed = True
                break
        if not progressed:
            break

    for index, phase in enumerate(reliable):
        metadata["phases"][index]["selected"] = selected_by_phase[index]
    metadata.update({
        "enabled": bool(picked),
        "reason": "applied" if picked else "no_matching_puzzles",
        "explanation": (
            "Этапы с более низкой точностью получают большую долю задач; остальные места распределяются по темам курса и сложности."
            if picked else
            "Для этапов с надёжной статистикой не нашлось подходящих задач; набор сформирован обычным способом."
        ),
        "selected": len(picked),
        "focus_phase": reliable[0]["key"],
    })
    return picked, metadata


PIECE_KEY_TO_TYPE = {
    "pawn": chess.PAWN,
    "knight": chess.KNIGHT,
    "bishop": chess.BISHOP,
    "rook": chess.ROOK,
    "queen": chess.QUEEN,
    "king": chess.KING,
}


def _piece_focus_puzzles(
    puzzles: list[dict],
    piece_stats: list[dict] | None,
    *,
    count: int,
    topic_difficulties: dict[str, int] | None,
) -> tuple[list[dict], dict]:
    """Reserve up to 15% of a set for reliably weak pieces from Maia games."""
    count = max(0, int(count))
    piece_slots = int(round(count * 0.15))
    reliable = [
        piece for piece in (piece_stats or [])
        if piece.get("key") in PIECE_KEY_TO_TYPE
        and piece.get("accuracy_percent") is not None
        and int(piece.get("moves_scored") or 0) >= 5
    ]
    reliable.sort(key=lambda piece: (
        float(piece["accuracy_percent"]),
        -int(piece.get("error_score") or 0),
        piece["key"],
    ))
    metadata = {
        "enabled": False,
        "reason": "insufficient_history" if not reliable else "no_piece_slots",
        "min_scored_moves": 5,
        "max_share": 0.15,
        "requested_slots": piece_slots,
        "selected": 0,
        "focus_piece": reliable[0]["key"] if reliable else None,
        "pieces": [
            {
                "key": piece["key"],
                "accuracy_percent": piece["accuracy_percent"],
                "moves_scored": piece["moves_scored"],
                "error_score": piece.get("error_score", 0),
                "available": 0,
                "selected": 0,
            }
            for piece in reliable
        ],
    }
    if not reliable or piece_slots == 0:
        return [], metadata

    weights = [max(1.0, 101.0 - float(piece["accuracy_percent"])) for piece in reliable]
    weight_sum = sum(weights)
    raw_quotas = [piece_slots * weight / weight_sum for weight in weights]
    quotas = [int(value) for value in raw_quotas]
    for index in sorted(
        range(len(reliable)),
        key=lambda i: (-(raw_quotas[i] - quotas[i]), i),
    )[: piece_slots - sum(quotas)]:
        quotas[index] += 1

    pools: list[list[dict]] = []
    # Decode each line only once even when several pieces need practice.
    by_piece = {PIECE_KEY_TO_TYPE[piece["key"]]: [] for piece in reliable}
    for puzzle in puzzles:
        if not puzzle.get("id"):
            continue
        used = player_pieces_used_in_solution(puzzle.get("fen"), puzzle.get("moves"))
        for piece_type in used or ():
            if piece_type in by_piece:
                by_piece[piece_type].append(puzzle)
    for index, piece in enumerate(reliable):
        piece_type = PIECE_KEY_TO_TYPE[piece["key"]]
        matching = by_piece[piece_type]
        metadata["pieces"][index]["available"] = len(matching)
        preferred, other = [], []
        for puzzle in matching:
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            (preferred if puzzle_matches_difficulty(puzzle, difficulty) else other).append(puzzle)
        random.shuffle(preferred)
        random.shuffle(other)
        pools.append(other + preferred)

    selected_ids: set[str] = set()
    selected_by_piece = [0] * len(reliable)
    picked: list[dict] = []

    def add_candidate(index: int) -> bool:
        pool = pools[index]
        while pool:
            puzzle = pool.pop()
            puzzle_id = str(puzzle.get("id") or "")
            if not puzzle_id or puzzle_id in selected_ids:
                continue
            selected_ids.add(puzzle_id)
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            picked.append({
                **puzzle,
                "adaptive_group": "piece_focus",
                "adaptive_topic": slug,
                "adaptive_piece": reliable[index]["key"],
                "adaptive_difficulty": difficulty,
                "difficulty_match": puzzle_matches_difficulty(puzzle, difficulty),
            })
            selected_by_piece[index] += 1
            return True
        return False

    for index, quota in enumerate(quotas):
        for _ in range(quota):
            add_candidate(index)

    while len(picked) < piece_slots:
        progressed = False
        for index in range(len(reliable)):
            if add_candidate(index):
                progressed = True
                break
        if not progressed:
            break

    for index in range(len(reliable)):
        metadata["pieces"][index]["selected"] = selected_by_piece[index]
    metadata.update({
        "enabled": bool(picked),
        "reason": "applied" if picked else "no_matching_puzzles",
        "selected": len(picked),
        "focus_piece": reliable[0]["key"],
        "explanation": (
            "Слабые по реальным партиям фигуры получают отдельную квоту задач."
            if picked else
            "Для надёжно слабых фигур не нашлось подходящих задач."
        ),
    })
    return picked, metadata


def score_topic_profile(topics: list[dict]) -> list[dict]:
    """Добавляет устойчивые и объяснимые метрики к каждой теме."""
    scored: list[dict] = []
    prior_correct = TOPIC_PRIOR_ATTEMPTS * TOPIC_PRIOR_ACCURACY / 100.0

    for topic in topics:
        item = dict(topic)
        attempts = max(0, int(item.get("attempts") or 0))
        correct = max(0, min(attempts, int(item.get("correct") or 0)))
        accuracy = item.get("accuracy")
        if attempts > 0 and accuracy is None:
            accuracy = round(correct * 100 / attempts, 1)

        observed = attempts > 0
        reliable = attempts >= TOPIC_MIN_RELIABLE_ATTEMPTS
        rank_accuracy = float(accuracy) if observed and accuracy is not None else 50.0
        rank_score = round(
            (correct + prior_correct) * 100 / (attempts + TOPIC_PRIOR_ATTEMPTS),
            1,
        )
        data_weight = (
            round(attempts * 100 / (attempts + TOPIC_PRIOR_ATTEMPTS), 1)
            if attempts
            else 0.0
        )

        if not reliable:
            classification = "insufficient"
            reliability = "insufficient"
        elif strength(accuracy, True) in WEAK:
            classification = "weak"
            reliability = "high" if attempts >= TOPIC_HIGH_RELIABILITY_ATTEMPTS else "medium"
        elif strength(accuracy, True) in STRONG:
            classification = "strong"
            reliability = "high" if attempts >= TOPIC_HIGH_RELIABILITY_ATTEMPTS else "medium"
        else:
            classification = "developing"
            reliability = "high" if attempts >= TOPIC_HIGH_RELIABILITY_ATTEMPTS else "medium"

        item.update({
            "accuracy": accuracy,
            "rank_accuracy": rank_accuracy,
            "rank_score": rank_score,
            "observed": observed,
            "reliable": reliable,
            "reliability": reliability,
            "data_weight_percent": data_weight,
            "classification": classification,
        })
        scored.append(item)

    return scored


def rank_topic_profile(topics: list[dict]) -> tuple[list[dict], list[dict]]:
    """Ранжируем только подтверждённые темы, нормальные результаты остаются нейтральными."""
    weak, strong = [], []
    for topic in topics:
        attempts = int(topic.get("attempts") or 0)
        accuracy = topic.get("accuracy")
        level = strength(accuracy, attempts >= MIN_ATTEMPTS)
        item = dict(topic, strength_level=level, rank_accuracy=accuracy, observed=attempts > 0)
        if level in WEAK:
            weak.append(item)
        elif level in STRONG:
            strong.append(item)
    weak.sort(key=lambda t: (t["rank_accuracy"], -t["attempts"]))
    strong.sort(key=lambda t: (-t["rank_accuracy"], -t["attempts"]))
    return weak[:3], strong[:3]


def _take_round_robin(
    puzzles: list[dict],
    *,
    topic_slugs: list[str],
    count: int,
    selected_ids: set[str],
    group: str,
    matching_difficulty: bool,
    topic_difficulties: dict[str, int] | None = None,
) -> list[dict]:
    pools: dict[str, list[dict]] = {}
    for slug in topic_slugs:
        # В адаптивном режиме пазл должен быть зачислен в ту же тему,
        # по которой он был выдан. Поэтому используем не широкое
        # пересечение Lichess themes, а единственную primary-тему.
        # Это замыкает обратную связь B1: selection -> attempt -> stats.
        pool = [
            p
            for p in puzzles
            if primary_course_topic_for_puzzle(p) == slug
        ]
        difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
        candidates = [p for p in pool if puzzle_matches_difficulty(p, difficulty) == matching_difficulty]
        random.shuffle(candidates)
        pools[slug] = candidates

    result: list[dict] = []
    while len(result) < count:
        progressed = False
        for slug in topic_slugs:
            pool = pools.get(slug) or []
            while pool and str(pool[-1].get("id", "")) in selected_ids:
                pool.pop()
            if not pool:
                continue
            puzzle = pool.pop()
            puzzle_id = str(puzzle.get("id", ""))
            if not puzzle_id or puzzle_id in selected_ids:
                continue
            selected_ids.add(puzzle_id)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            result.append(
                {
                    **puzzle,
                    "adaptive_group": group,
                    "adaptive_topic": slug,
                    "adaptive_difficulty": difficulty,
                    "difficulty_match": puzzle_matches_difficulty(puzzle, difficulty),
                }
            )
            progressed = True
            if len(result) >= count:
                break
        if not progressed:
            break
    return result


def select_adaptive_puzzles(
    puzzles: list[dict],
    *,
    weak_topics: list[dict],
    strong_topics: list[dict],
    count: int,
    topic_difficulties: dict[str, int] | None = None,
    phase_stats: list[dict] | None = None,
    piece_stats: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """Form the adaptive set with piece/phase focus before the normal 70/30 topics."""
    count = max(1, int(count))

    piece_picked, piece_meta = _piece_focus_puzzles(
        puzzles,
        piece_stats,
        count=count,
        topic_difficulties=topic_difficulties,
    )
    if piece_picked:
        selected_ids = {str(puzzle["id"]) for puzzle in piece_picked}
        remaining = [puzzle for puzzle in puzzles if str(puzzle.get("id") or "") not in selected_ids]
        rest_count = count - len(piece_picked)
        rest_picked, rest_meta = select_adaptive_puzzles(
            remaining,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            count=rest_count,
            topic_difficulties=topic_difficulties,
            phase_stats=phase_stats,
            piece_stats=None,
        ) if rest_count > 0 else ([], {
            "weak_quota": 0,
            "strong_quota": 0,
            "weak_selected": 0,
            "strong_selected": 0,
            "fallback_selected": 0,
            "difficulty_matched": 0,
            "difficulty_fallback": 0,
            "phase_adjustment": {
                "enabled": False, "reason": "no_phase_slots", "selected": 0,
                "requested_slots": 0, "focus_phase": None, "phases": [],
            },
        })
        picked = piece_picked + rest_picked
        random.shuffle(picked)
        picked.sort(key=lambda puzzle: puzzle.get("difficulty_match") is not True)
        return picked[:count], {
            **rest_meta,
            "requested": count,
            "piece_adjustment": piece_meta,
        }

    phase_picked, phase_meta = _phase_focus_puzzles(
        puzzles,
        phase_stats,
        count=count,
        topic_difficulties=topic_difficulties,
    )
    if phase_picked:
        selected_ids = {str(puzzle["id"]) for puzzle in phase_picked}
        remaining = [puzzle for puzzle in puzzles if str(puzzle.get("id") or "") not in selected_ids]
        topic_picked, topic_meta = select_adaptive_puzzles(
            remaining,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            count=count - len(phase_picked),
            topic_difficulties=topic_difficulties,
            phase_stats=None,
            piece_stats=None,
        ) if len(phase_picked) < count else ([], {
            "weak_quota": 0,
            "strong_quota": 0,
            "weak_selected": 0,
            "strong_selected": 0,
            "fallback_selected": 0,
            "difficulty_matched": 0,
            "difficulty_fallback": 0,
        })
        picked = phase_picked + topic_picked
        random.shuffle(picked)
        picked.sort(key=lambda puzzle: puzzle.get("difficulty_match") is not True)
        phase_meta["selected"] = len(phase_picked)
        return picked[:count], {
            **topic_meta,
            "requested": count,
            "topic_requested": count - len(phase_picked),
            "phase_adjustment": phase_meta,
            "piece_adjustment": piece_meta,
        }

    weak_quota, strong_quota = allocation_for_count(count)
    selected_ids: set[str] = set()
    weak_slugs = [item["slug"] for item in weak_topics]
    strong_slugs = [item["slug"] for item in strong_topics]

    weak = _take_round_robin(
        puzzles,
        topic_slugs=weak_slugs,
        count=weak_quota,
        selected_ids=selected_ids,
        group="weak",
        matching_difficulty=True,
        topic_difficulties=topic_difficulties,
    )
    strong = _take_round_robin(
        puzzles,
        topic_slugs=strong_slugs,
        count=strong_quota,
        selected_ids=selected_ids,
        group="strong",
        matching_difficulty=True,
        topic_difficulties=topic_difficulties,
    )

    picked = weak + strong
    fallback_count = 0
    if len(picked) < count:
        preferred = []
        for puzzle in puzzles:
            puzzle_id = str(puzzle.get("id", ""))
            if not puzzle_id or puzzle_id in selected_ids:
                continue
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            if puzzle_matches_difficulty(puzzle, difficulty):
                preferred.append(puzzle)
        random.shuffle(preferred)
        for puzzle in preferred[: count - len(picked)]:
            puzzle_id = str(puzzle["id"])
            selected_ids.add(puzzle_id)
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            picked.append({
                **puzzle,
                "adaptive_group": "fallback",
                "adaptive_topic": slug,
                "adaptive_difficulty": difficulty,
                "difficulty_match": True,
            })
            fallback_count += 1

    if len(weak) < weak_quota:
        extra = _take_round_robin(
            puzzles,
            topic_slugs=weak_slugs,
            count=min(weak_quota - len(weak), count - len(picked)),
            selected_ids=selected_ids,
            group="weak",
            matching_difficulty=False,
            topic_difficulties=topic_difficulties,
        )
        weak += extra
        picked += extra
    if len(strong) < strong_quota:
        extra = _take_round_robin(
            puzzles,
            topic_slugs=strong_slugs,
            count=min(strong_quota - len(strong), count - len(picked)),
            selected_ids=selected_ids,
            group="strong",
            matching_difficulty=False,
            topic_difficulties=topic_difficulties,
        )
        strong += extra
        picked += extra

    if len(picked) < count:
        remaining = [p for p in puzzles if str(p.get("id", "")) not in selected_ids]
        random.shuffle(remaining)
        for puzzle in remaining[: count - len(picked)]:
            puzzle_id = str(puzzle.get("id", ""))
            if not puzzle_id:
                continue
            selected_ids.add(puzzle_id)
            slug = primary_course_topic_for_puzzle(puzzle)
            difficulty = int((topic_difficulties or {}).get(slug, DEFAULT_DIFFICULTY))
            picked.append({
                **puzzle,
                "adaptive_group": "fallback",
                "adaptive_topic": slug,
                "adaptive_difficulty": difficulty,
                "difficulty_match": puzzle_matches_difficulty(puzzle, difficulty),
            })
            fallback_count += 1

    random.shuffle(picked)
    picked.sort(key=lambda puzzle: puzzle.get("difficulty_match") is not True)
    final = picked[:count]
    difficulty_matched = sum(1 for p in final if p.get("difficulty_match") is True)
    return final, {
        "requested": count,
        "weak_quota": weak_quota,
        "strong_quota": strong_quota,
        "weak_selected": len(weak),
        "strong_selected": len(strong),
        "fallback_selected": fallback_count,
        "difficulty_matched": difficulty_matched,
        "difficulty_fallback": len(final) - difficulty_matched,
        "phase_adjustment": phase_meta,
        "piece_adjustment": piece_meta,
    }
