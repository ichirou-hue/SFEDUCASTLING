"""Each purchase grants one item. The matching use event is unique."""

from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import select, update, exists
from sqlalchemy.orm import aliased

from backend.models.gigacoin_event import GigacoinEvent as Event
from backend.models.user import User

PRICES = {"streak_freeze": 20, "puzzle_hint": 10, "review_credit": 15}


def available(uid):
    used = aliased(Event)
    return select(Event.ref).where(
        Event.user_id == uid,
        Event.reason == "consumable_purchase",
        ~exists().where(used.user_id == uid, used.reason == "consumable_use", used.ref == Event.ref),
    )


async def inventory(db, uid):
    counts = dict.fromkeys(PRICES, 0)
    for ref in await db.scalars(available(uid)):
        counts[ref.split(":")[1]] += 1
    return {
        "counts": counts,
        "prices": PRICES,
        "balance": await db.scalar(select(User.gigacoins).where(User.id == uid)),
    }


async def purchase(db, uid, item):
    if item not in PRICES:
        raise HTTPException(404, "Предмет не найден")
    cost = PRICES[item]
    changed = await db.execute(
        update(User).where(User.id == uid, User.gigacoins >= cost).values(gigacoins=User.gigacoins - cost)
    )
    if not changed.rowcount:
        raise HTTPException(409, "Недостаточно GigaCoin")
    db.add(Event(user_id=uid, reason="consumable_purchase", ref=f"consumable:{item}:{uuid4().hex}", amount=-cost))
    await db.commit()
    return await inventory(db, uid)


async def spend(db, uid, item):
    await db.scalar(select(User.id).where(User.id == uid).with_for_update())
    ref = await db.scalar(available(uid).where(Event.ref.like(f"consumable:{item}:%")).limit(1))
    if not ref:
        return False
    db.add(Event(user_id=uid, reason="consumable_use", ref=ref, amount=0))
    await db.flush()
    return True
