"""Материализация статистики по сторонам. Дата истории — дата игры, не разбора."""
from collections import Counter
from datetime import timedelta

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import delete, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from backend.models.game import Game
from backend.models.game_review import GameReview
from backend.models.skill_metrics import UserPhaseHistory, UserPhaseMetric, UserTopicMetric
from backend.models.tournament_match import TournamentMatch
from backend.models.user import User
from backend.services.achievements import played_game
from backend.services.course_topics import COURSE_TOPIC_META
from backend.services.local_time import local_today, to_local_date
from backend.services.phase_accuracy import ERROR_CLASSES, PHASES, _phase_accuracy, build_phase_accuracy
from backend.services.profile_statistics import Match, evaluate, reports_for, source_query
from backend.services.skill_levels import MIN_PHASE_GAMES, MIN_PHASE_MOVES, WEAK, STRONG, strength

PHASE_TOPIC = {"opening": "openings", "middlegame": "middlegame", "endgame": "endgames"}


def aggregate(history):
    """Объединяем ходы, чтобы длинная и короткая партии не имели одинаковый вес."""
    result = []
    for key, label in PHASES:
        values, errors, topics = [], Counter(), Counter()
        games = total = decided = 0
        for _, payload in history:
            phase = payload["phases"].get(key)
            if not phase:
                continue
            total += phase["total"]
            decided += phase["decided"]
            games += int(bool(phase["values"]))
            values.extend(phase["values"])
            errors.update(phase["errors"])
            topics.update(phase["topics"])
        count = len(values)
        percent = _phase_accuracy(values)
        level = strength(percent, games >= MIN_PHASE_GAMES and count >= MIN_PHASE_MOVES)
        evidence = [{"slug": slug, "title": COURSE_TOPIC_META[slug]["title"], "errors": n}
                    for slug, n in sorted(topics.items(), key=lambda pair: (-pair[1], pair[0]))
                    if slug in COURSE_TOPIC_META]
        result.append({
            "key": key, "label": label, "accuracy_percent": percent, "games_count": games,
            "moves_total": total, "moves_scored": count, "moves_evaluated": count,
            "moves_without_eval": total - count, "moves_decided": decided,
            "errors": {name: errors[name] for name in ERROR_CLASSES},
            "errors_per_100_moves": round(100 * sum(errors.values()) / count, 1) if count else None,
            "strength_level": level, "topic_evidence": evidence,
            "course_topic": PHASE_TOPIC[key],
            "focus_topics": [item["slug"] for item in evidence] + [PHASE_TOPIC[key]] if level in WEAK else [],
        })
    return result


async def _write(db, model, rows):
    """Не трогаем время последнего изменения при повторном открытии профиля."""
    if not rows:
        return
    insert = sqlite_insert if db.get_bind().dialect.name == "sqlite" else pg_insert
    table = model.__table__
    keys = list(table.primary_key.columns.keys())
    for i in range(0, len(rows), 64):
        statement = insert(table).values(rows[i:i+64])
        updates = {k: statement.excluded[k] for k in rows[0] if k not in keys}
        await db.execute(statement.on_conflict_do_update(
            index_elements=keys, set_={**updates, "updated_at": func.now()},
        ))


async def save_topics(db, uid, topics):
    current = {row.slug: row for row in await db.scalars(
        select(UserTopicMetric).where(UserTopicMetric.user_id == uid))}
    changed = []
    for item in topics:
        old = current.pop(item["slug"], None)
        values = {k: item[k] for k in ("slug", "attempts", "correct", "accuracy", "strength_level")}
        if old is None or any(getattr(old, k) != v for k, v in values.items()):
            changed.append(dict(user_id=uid, **values))
    if current:
        await db.execute(delete(UserTopicMetric).where(
            UserTopicMetric.user_id == uid, UserTopicMetric.slug.in_(list(current))))
    if changed or current:
        await _write(db, UserTopicMetric, changed)
        await db.commit()


async def _sources(db, uid):
    games = await db.execute(select(Game.id, Game.engine, Game.created_at, Game.result, Game.elo,
                                    Game.white, Game.meta).where(played_game(uid)).order_by(Game.id))
    matches = []
    for row in games:
        matches.append(Match.from_row(row, uid, header_only=True))
    for row in await db.scalars(select(TournamentMatch).where(
            TournamentMatch.user_id == uid).order_by(TournamentMatch.version)):
        matches.append(Match.from_row(row, uid))
    return matches


async def _versions(db, keys):
    result = {}
    keys = sorted(keys)
    for i in range(0, len(keys), 500):
        rows = await db.execute(select(GameReview.cache_key, GameReview.created_at)
                                .where(GameReview.cache_key.in_(keys[i:i+500])))
        result.update({k: at.isoformat() for k, at in rows})
    return result


async def player_history(db, uid):
    """Синхронизация по запросу. Повторный разбор заменяет вклад партии, не прибавляет его."""
    # Профиль, график и план могут одновременно запрашивать одного игрока.
    await db.scalar(select(User.id).where(User.id == uid).with_for_update(key_share=True))
    sources = await _sources(db, uid)
    previous = {(r.mode, r.match_number): r for r in await db.scalars(
        select(UserPhaseHistory).where(UserPhaseHistory.user_id == uid))}
    versions = await _versions(db, {k for r in previous.values() for k in r.payload["keys"]})
    pending, results = [], {}
    for match in sources:
        key = (match.mode, match.number)
        old = previous.pop(key, None)
        if old is not None and old.played_at == match.created:
            data = old.payload
            # Завершённые партии неизменяемы. Обновляются только их оценки.
            changed = any(k in versions and versions[k] != data["versions"].get(k) for k in data["keys"])
            if not changed and (match.mode != "maia3" or data.get("accuracy") is not None):
                results[key] = data
                continue
        pending.append((match, old))
    updates = []
    for i in range(0, len(pending), 64):
        batch = pending[i:i+64]
        ids = [m.number for m, _ in batch if m.mode != "tournament"]
        detailed = {}
        if ids:
            detailed = {g.id: Match.from_row(g, uid) for g in await db.scalars(
                source_query(uid, False).where(Game.id.in_(ids)))}
        matches = [m if m.mode == "tournament" else detailed[m.number] for m, _ in batch]
        keys = {k for m in matches for k in m.keys()}
        versions.update(await _versions(db, keys))
        reports = await reports_for(db, matches)
        scored = await run_in_threadpool(lambda: [evaluate(m, reports) for m in matches])
        for (match, old), full, data in zip(batch, matches, scored):
            data["keys"] = list(full.keys())
            data["versions"] = {k: versions[k] for k in data["keys"] if k in versions}
            results[match.mode, match.number] = data
            if old is None or old.payload != data or old.played_at != match.created:
                updates.append(dict(user_id=uid, mode=match.mode, match_number=match.number,
                                    played_at=match.created, payload=data))
    history = [(m, results[m.mode, m.number]) for m in sources]
    if previous:
        for i in range(0, len(previous), 200):
            await db.execute(delete(UserPhaseHistory).where(
                UserPhaseHistory.user_id == uid,
                tuple_(UserPhaseHistory.mode, UserPhaseHistory.match_number).in_(list(previous)[i:i+200])))
    if updates or previous:
        await _write(db, UserPhaseHistory, updates)
        await _write(db, UserPhaseMetric, [
            dict(user_id=uid, phase=p["key"], games_count=p["games_count"], moves_count=p["moves_scored"],
                 accuracy=p["accuracy_percent"], inaccuracies=p["errors"]["inaccuracy"],
                 mistakes=p["errors"]["mistake"], blunders=p["errors"]["blunder"],
                 errors_per_100_moves=p["errors_per_100_moves"], strength_level=p["strength_level"])
            for p in aggregate(history)
        ])
    await db.commit()
    return history


def compare_periods(history, days, today):
    start = today - timedelta(days=days - 1)
    before = start - timedelta(days=days)
    dated = [(to_local_date(m.created), (m, data)) for m, data in history if m.created is not None]
    current = aggregate([row for day, row in dated if start <= day <= today])
    previous = aggregate([row for day, row in dated if before <= day < start])
    changes = []
    for old, new in zip(previous, current):
        a, b = old["accuracy_percent"], new["accuracy_percent"]
        changes.append(dict(key=new["key"], previous=a, current=b, previous_moves=old["moves_scored"],
                            current_moves=new["moves_scored"], current_level=new["strength_level"],
                            delta=round(b-a, 1) if a is not None and b is not None else None))
    return dict(days=days, previous_start=before.isoformat(), previous_end=(start-timedelta(days=1)).isoformat(),
                start=start.isoformat(), end=today.isoformat(), phases=changes)


async def phase_report(db, uid):
    history = await player_history(db, uid)
    phases = aggregate(history)
    today = local_today()
    return {
        "games_analyzed": len(history), "phases": phases,
        "method": {**build_phase_accuracy([])["method"], "min_moves": MIN_PHASE_MOVES, "min_games": MIN_PHASE_GAMES},
        "weak_phases": [p["key"] for p in phases if p["strength_level"] in WEAK],
        "strong_phases": [p["key"] for p in phases if p["strength_level"] in STRONG],
        "comparisons": [compare_periods(history, days, today) for days in (7, 30, 90)],
    }
