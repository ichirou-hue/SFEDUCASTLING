"""Short-lived, single-worker puzzle matches. Clients send moves, never scores."""

import asyncio
import secrets
import time
from dataclasses import dataclass, field

import chess
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import update

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_user
from backend.api_gateway.usage import allow_social
from backend.db.session import get_db
from backend.models.user import User
from backend.services.consumables import spend
from backend.services.puzzle_review import record_attempt

router = APIRouter()
RUSH = "/api/learning/puzzles/rush"
DUEL = "/api/pvp/puzzle-duel"


@dataclass
class Match:
    duel: bool
    code: str = field(default_factory=lambda: secrets.token_hex(4).upper())
    scores: dict = field(default_factory=dict)
    streaks: dict = field(default_factory=dict)
    answers: dict = field(default_factory=dict)
    used: set = field(default_factory=set)
    level: int = 0
    puzzle: dict | None = None
    hint: str | None = None
    deadline: float = field(default_factory=lambda: time.monotonic() + 600)
    end: str = ""
    winner: int | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def advance(self):
        target = min(2400, 800 + self.level * 100)
        pool = [
            p
            for p in (state.puzzle_base or {}).get("puzzles", [])
            if p["id"] not in self.used and abs(int(p["rating"]) - target) <= 150 and p.get("moves")
        ]
        if not pool:
            self.end = "complete"
            return
        self.puzzle = secrets.choice(pool)
        self.used.add(self.puzzle["id"])
        self.answers.clear()
        self.hint = None

    def snapshot(self, user):
        uid = user.id
        if uid not in self.scores:
            raise HTTPException(404, "Игра не найдена")
        left = max(0, self.deadline - time.monotonic())
        if not left and not self.end:
            self.end = "time"
            if self.duel and len(set(self.scores.values())) > 1:
                self.winner = max(self.scores, key=self.scores.get)
        puzzle = None
        if self.puzzle and not self.end and uid not in self.answers:
            puzzle = {key: self.puzzle[key] for key in ("id", "fen", "rating")}
        return dict(
            session_id=self.code,
            duel=self.duel,
            remaining=round(left, 2),
            score=self.scores[uid],
            streak=self.streaks.get(uid, 0),
            level=self.level,
            opponent=next((v for k, v in self.scores.items() if k != uid), None),
            puzzle=puzzle,
            hint=self.hint,
            ended=self.end,
            won=None if self.winner is None else self.winner == uid,
            personal_best=user.rush_best or 0,
            answered=uid in self.answers,
        )


matches: dict[str, Match] = {}


def lookup(code, duel):
    match = matches.get(code.upper())
    if not match or match.duel != duel:
        raise HTTPException(404, "Игра не найдена")
    return match


def create(user, duel):
    now = time.monotonic()
    for code, old in list(matches.items()):
        if not old.lock.locked() and old.deadline + 300 < now:
            del matches[code]
    if len(matches) >= 5000:
        raise HTTPException(503, "Слишком много игр")
    match = Match(duel, scores={user.id: 0})
    if not duel:
        match.deadline = now + 180
        match.advance()
    while match.code in matches:
        match.code = secrets.token_hex(4).upper()
    matches[match.code] = match
    return match.snapshot(user)


@router.post(RUSH + "/start")
async def start(user=Depends(get_current_user)):
    return create(user, False)


@router.get(RUSH + "/best")
async def best(user=Depends(get_current_user)):
    return {"personal_best": user.rush_best or 0}


@router.post(DUEL)
async def invite(user=Depends(allow_social)):
    return create(user, True)


@router.post(DUEL + "/{code}/join")
async def join(code: str, user=Depends(allow_social)):
    m = lookup(code, True)
    async with m.lock:
        if user.id not in m.scores:
            if len(m.scores) >= 2 or m.end or m.deadline <= time.monotonic():
                raise HTTPException(409, "Дуэль недоступна")
            m.scores[user.id] = 0
            m.deadline = time.monotonic() + 300
            m.advance()
        return m.snapshot(user)


@router.post(DUEL + "/{code}/leave")
async def leave(code: str, user=Depends(allow_social)):
    m = lookup(code, True)
    async with m.lock:
        if not m.snapshot(user)["ended"]:
            m.end = "left"
            m.winner = next((uid for uid in m.scores if uid != user.id), None)
        return m.snapshot(user)


@router.get(DUEL + "/{code}")
async def status(code: str, user=Depends(allow_social)):
    match = lookup(code, True)
    async with match.lock:
        return match.snapshot(user)


@router.get(RUSH + "/{code}")
async def rush_status(code: str, user=Depends(get_current_user)):
    match = lookup(code, False)
    async with match.lock:
        return match.snapshot(user)


class Answer(BaseModel):
    puzzle_id: str
    moves: list[str] = Field(min_length=1, max_length=32)


class RushAnswer(Answer):
    session_id: str


@router.post(RUSH + "/{code}/hint")
async def hint(code: str, puzzle_id: str, user=Depends(get_current_user), db=Depends(get_db)):
    m = lookup(code, False)
    async with m.lock:
        if m.snapshot(user)["ended"] or m.puzzle["id"] != puzzle_id:
            raise HTTPException(409, "Задача уже сменилась")
        if not m.hint:
            if not await spend(db, user.id, "puzzle_hint"):
                raise HTTPException(409, "Сначала купите подсказку в магазине")
            await db.commit()
            m.hint = m.puzzle["moves"].split()[0][:2]
        return m.snapshot(user)


async def answer(m, req, user, db):
    uid = user.id
    async with m.lock:
        view = m.snapshot(user)
        if not view["puzzle"] or m.puzzle["id"] != req.puzzle_id:
            raise HTTPException(409, "Ответ уже принят или время вышло")
        line = m.puzzle["moves"].split()
        board = chess.Board(m.puzzle["fen"])
        replies = []
        correct = True
        for i, move in enumerate(req.moves):
            if i * 2 >= len(line):
                raise HTTPException(422, "Лишний ход")
            try:
                board.push_uci(move)
            except ValueError:
                raise HTTPException(422, "Недопустимый ход")
            if move != line[2 * i] and not board.is_checkmate():
                correct = False
                break
            if board.is_checkmate():
                break
            if 2 * i + 1 < len(line):
                reply = line[2 * i + 1]
                board.push_uci(reply)
                replies.append(reply)
        if correct and len(req.moves) * 2 < len(line) and not board.is_checkmate():
            return {**view, "reply": replies[-1]}
        await record_attempt(db, user_id=uid, puzzle_id=req.puzzle_id, correct=correct, hint_used=bool(m.hint), step=1)
        score = m.scores[uid] + int(correct)
        if not m.duel and score > (user.rush_best or 0):
            await db.execute(update(User).where(User.id == uid, User.rush_best < score).values(rush_best=score))
        await db.commit()
        m.scores[uid] = score
        m.streaks[uid] = m.streaks.get(uid, 0) + 1 if correct else 0
        m.answers[uid] = correct
        if not m.duel and not correct:
            m.end = "mistake"
        elif m.duel and score >= 5:
            m.end, m.winner = "victory", uid
        elif len(m.answers) == len(m.scores):
            if all(m.answers.values()):
                m.level += 1
            m.advance()
        return {**m.snapshot(user), "correct": correct}


@router.post(DUEL + "/{code}/answer")
async def duel_answer(code: str, req: Answer, user=Depends(allow_social), db=Depends(get_db)):
    return await answer(lookup(code, True), req, user, db)


@router.post(RUSH + "/answer")
async def rush_answer(req: RushAnswer, user=Depends(get_current_user), db=Depends(get_db)):
    return await answer(lookup(req.session_id, False), req, user, db)
