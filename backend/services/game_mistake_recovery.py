"""Backfill chess mistakes for older persisted games, and import local PGNs.

Jobs are opt-in and run in FastAPI BackgroundTasks. They never award coins,
never touch other users, and never manufacture evaluations without Stockfish.
Existing game rows/mistake attempts are retained; uniqueness lives in DB.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timedelta, timezone

import chess
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from backend.analysis.win_probability import classify_move, is_decided, player_win_percent
from backend.db.session import async_session_factory
from backend.models.game import Game, GameMove
from backend.models.game_mistake import GameMistake
from backend.services.game_identity import game_fingerprint
from backend.services.game_mistakes import classify_game_mistake_topic

log = logging.getLogger(__name__)
_lock = threading.Lock()
_jobs: dict[int, dict] = {}


def acquire_recovery(user_id: int, kind: str) -> bool:
    """One active job per user *per worker*. DB constraints handle other workers."""
    with _lock:
        if _jobs.get(user_id, {}).get('state') in ('scheduled', 'running'):
            return False
        _jobs[user_id] = {
            'state': 'scheduled', 'kind': kind, 'processed': 0, 'added': 0,
            'rescored': 0, 'errors': 0, 'message': '',
            'started_at': datetime.now(timezone.utc).isoformat(),
        }
        return True


def job_snapshot(user_id: int) -> dict:
    with _lock:
        return dict(_jobs.get(user_id, {'state': 'idle'}))


def _update(user_id: int, **fields):
    with _lock:
        _jobs.setdefault(user_id, {}).update(fields)


def player_color(game: Game) -> str | None:
    if str(game.white).lower() == 'player':
        return 'w'
    if str(game.black).lower() == 'player':
        return 'b'
    return None


def _player_moves(game: Game) -> list[GameMove]:
    color = player_color(game)
    return [m for m in game.moves if m.turn == color] if color else []


def _needs_evaluation(game: Game) -> bool:
    return any(m.ev_before is None or m.ev_after is None for m in _player_moves(game))


def rows_to_create(game: Game, existing_ids: set[int] | None = None) -> list[dict]:
    """Pure transformation: one candidate per own sufficiently scored bad move.

    This is also used in tests. It deliberately refuses to infer labels
    for older moves without paired engine evaluations.
    """
    if game.user_id is None or player_color(game) is None:
        return []
    color = player_color(game)
    result = []
    for move in game.moves:
        if move.turn != color or (existing_ids and move.id in existing_ids):
            continue
        if move.ev_before is None or move.ev_after is None:
            continue
        try:
            board = chess.Board(move.fen)
            chess_move = chess.Move.from_uci(move.uci)
            if not board.is_valid() or board.turn != (color == 'w') or chess_move not in board.legal_moves:
                continue
        except (ValueError, AssertionError, TypeError):
            continue
        if is_decided(player_win_percent(move.ev_before, color == 'w')):
            continue
        quality = classify_move(move.ev_before, move.ev_after, color == 'w')
        if quality not in ('mistake', 'blunder'):
            continue
        sign = 1 if color == 'w' else -1
        after = board.copy(stack=False)
        after.push(chess_move)
        mate = (move.eval_raw or {}).get('mate') if isinstance(move.eval_raw, dict) else None
        topic, source = classify_game_mistake_topic(move.fen, move.uci, move.ev_after, mate)
        result.append(dict(
            user_id=game.user_id, game_id=game.id, game_move_id=move.id,
            ply=move.move_no, fen_before=move.fen, played_move_uci=move.uci,
            played_move_san=move.san or board.san(chess_move), player_color=color,
            classification=quality, eval_before_cp=move.ev_before,
            eval_after_cp=move.ev_after,
            loss_cp=max(0.0, round((move.ev_before - move.ev_after) * sign, 1)),
            topic_slug=topic, topic_source=source,
        ))
    return result


async def recover_persisted_games(user_id: int, max_rescore: int = 12) -> dict:
    """Populate missing GameMistake rows from existing games; rescore unscored.

    Uses one transaction per game. If Stockfish is absent, source rows stay
    unscored and are retriable; no fake mistake scores/status are created.
    """
    from backend.services.game_recorder import _classify_game

    added = rescored = processed = errors = rescore_attempts = 0
    try:
        _update(user_id, state='running', message='Проверяем архив партий…')
        async with async_session_factory() as db:
            game_ids = (await db.scalars(
                select(Game.id).where(Game.user_id == user_id,
                    or_(Game.white == 'player', Game.black == 'player'))
                .order_by(Game.id.desc()).limit(2000)
            )).all()
        for game_id in game_ids:
            if rescore_attempts >= max_rescore:
                break
            try:
                async with async_session_factory() as db:
                    game = await db.scalar(select(Game).options(selectinload(Game.moves)).where(
                        Game.id == game_id, Game.user_id == user_id
                    ))
                    if game is None or not _player_moves(game):
                        continue
                    if _needs_evaluation(game):
                        rescore_attempts += 1
                        # Shorter searches for historical recovery, sufficient
                        # for detecting clear mistakes; normal games use 500ms.
                        evaluated = await run_in_threadpool(
                            _classify_game, [m.uci for m in game.moves], 200,
                        )
                        if len(evaluated) != len(game.moves) or any(
                            r['ev_before'] is None or r['ev_after'] is None
                            for r in evaluated if r['turn'] == player_color(game)
                        ):
                            # Unavailable engine / incomplete PGN. Leave game
                            # unchanged, report via unscored count on overview.
                            errors += 1
                            continue
                        for old, new in zip(game.moves, evaluated):
                            old.classification = new['classification']
                            old.ev_before = new['ev_before']
                            old.ev_after = new['ev_after']
                            old.diff_cp = new['diff_cp']
                            old.eval_raw = {'model': 'win_probability_recovery', 'mate': new['mate']}
                        rescored += 1
                    existing = set((await db.scalars(
                        select(GameMistake.game_move_id).where(
                            GameMistake.user_id == user_id, GameMistake.game_id == game.id
                        )
                    )).all())
                    candidates = rows_to_create(game, existing)
                    for data in candidates:
                        db.add(GameMistake(**data))
                    try:
                        await db.commit()
                        added += len(candidates)
                    except IntegrityError:
                        await db.rollback()  # second worker already inserted them
                    processed += 1
                    _update(user_id, processed=processed, added=added,
                            rescored=rescored, errors=errors)
            except Exception:
                errors += 1
                log.exception('Failed recovering game id %s (user=%s)', game_id, user_id)
                _update(user_id, errors=errors)
    finally:
        # Import run is disjoint; this call always owns the acquired job.
        _update(user_id, state='finished', processed=processed,
                added=added, rescored=rescored, errors=errors,
                message=('Часть партий не удалось оценить — проверьте Stockfish.'
                         if errors else 'История серверных партий проверена.'))
    return {'processed': processed, 'added': added, 'rescored': rescored, 'errors': errors}


def _validate_import(game: dict) -> bool:
    try:
        moves = game['moves']
        board = chess.Board()
        if not (2 <= len(moves) <= 240):
            return False
        for item in moves:
            move = chess.Move.from_uci(item)
            if move not in board.legal_moves:
                return False
            board.push(move)
        return True
    except (ValueError, TypeError, KeyError):
        return False


async def import_local_games(user_id: int, entries: list[dict]) -> None:
    """Accept only own authenticated import. No achievement or coin routes.

    Fingerprint uses original local game id, so re-sending a batch is safe.
    Matches identical old server archives before creating any new game.
    """
    from backend.services.game_recorder import record_game
    processed = added = errors = 0
    try:
        _update(user_id, state='running', kind='import', message='Импортируем партии с устройства…')
        async with async_session_factory() as db:
            prior = (await db.scalars(select(Game).options(selectinload(Game.moves)).where(
                Game.user_id == user_id, Game.engine == 'maia3'
            ))).all()
        # Do not merge two independently played games just because their
        # moves match. The local session ID and its played_at identify the
        # same event; old pre-fingerprint games need conservative matching.
        known = list(prior)
        for item in entries:
            try:
                if not await run_in_threadpool(_validate_import, item):
                    errors += 1
                    continue
                imported_at = item.get('played_at')
                if imported_at is not None:
                    if imported_at.tzinfo is not None:
                        imported_at = imported_at.astimezone(timezone.utc).replace(tzinfo=None)
                    # Reject implausible timestamps and don't let a client
                    # write future dates into the historical game log.
                    if not (datetime(2000, 1, 1) <= imported_at <= datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1)):
                        imported_at = None
                same_event = False
                for row in known:
                    if row.result != item['result'] or player_color(row) != item['player_color']:
                        continue
                    if tuple(m.uci for m in row.moves) != tuple(item['moves']):
                        continue
                    if row.game_fingerprint:
                        known_fp = game_fingerprint(
                            engine=row.engine, elo=row.elo, result=row.result, status=row.status,
                            white=row.white, black=row.black, moves=item['moves'],
                            client_game_id=item['client_game_id'],
                        )
                        if known_fp == row.game_fingerprint:
                            same_event = True
                            break
                    if imported_at is not None and row.created_at is not None:
                        recorded_at = row.created_at
                        if recorded_at.tzinfo is not None:
                            recorded_at = recorded_at.astimezone(timezone.utc).replace(tzinfo=None)
                        if abs((recorded_at - imported_at).total_seconds()) <= 1200:
                            same_event = True
                            break
                    elif row.game_fingerprint is None:
                        # Legacy games had no stable session identifier.
                        # A matching move list/result is safer than adding
                        # an obvious duplicate from a browser retry.
                        same_event = True
                        break
                if not same_event:
                    await record_game(
                        moves=item['moves'], user_id=user_id, elo=item.get('elo'),
                        engine='maia3', result=item['result'], status='imported',
                        white='player' if item['player_color'] == 'w' else 'AI',
                        black='player' if item['player_color'] == 'b' else 'AI',
                        client_game_id=item['client_game_id'], played_at=imported_at,
                    )
                    added += 1
                    # A second identical record from this same batch is
                    # handled by the record_game fingerprint unique index.
                processed += 1
                _update(user_id, processed=processed, added=added, errors=errors)
            except Exception:
                errors += 1
                log.exception('Failed importing one local game (user=%s)', user_id)
                _update(user_id, errors=errors)
    finally:
        _update(user_id, state='finished', processed=processed, added=added,
                errors=errors, message=('Импорт завершён. Некоторые партии не удалось обработать.'
                                         if errors else 'Импорт локальных партий завершён.'))


async def recovery_overview(db, user_id: int) -> dict:
    games_total = int(await db.scalar(select(func.count(Game.id)).where(
        Game.user_id == user_id, or_(Game.white == 'player', Game.black == 'player')
    )) or 0)
    # Count games which have any moves from the player's side, and games
    # whose saved own moves lack engine scores.
    own = or_(
        and_(Game.white == 'player', GameMove.turn == 'w'),
        and_(Game.black == 'player', GameMove.turn == 'b'),
    )
    with_moves = int(await db.scalar(
        select(func.count(func.distinct(Game.id))).select_from(Game)
        .join(GameMove, GameMove.game_id == Game.id)
        .where(Game.user_id == user_id, own)
    ) or 0)
    unscored = int(await db.scalar(
        select(func.count(func.distinct(Game.id))).select_from(Game)
        .join(GameMove, GameMove.game_id == Game.id)
        .where(Game.user_id == user_id, own,
               or_(GameMove.ev_before.is_(None), GameMove.ev_after.is_(None)))
    ) or 0)
    saved = int(await db.scalar(select(func.count(GameMistake.id)).where(
        GameMistake.user_id == user_id
    )) or 0)
    solved = int(await db.scalar(select(func.count(GameMistake.id)).where(
        GameMistake.user_id == user_id, GameMistake.status == 'solved'
    )) or 0)
    blunders = int(await db.scalar(select(func.count(GameMistake.id)).where(
        GameMistake.user_id == user_id, GameMistake.classification == 'blunder'
    )) or 0)
    return {
        'server_games': games_total,
        'games_with_player_moves': with_moves,
        'unscored_games': unscored,
        'saved_mistakes': saved,
        'solved_mistakes': solved,
        'remaining_mistakes': saved - solved,
        'blunders': blunders,
        'job': job_snapshot(user_id),
    }
