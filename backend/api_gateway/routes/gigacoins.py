"""GigaCoin shop API: server-validated ownership, purchases and equipment."""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import get_current_user
from backend.db.session import get_db
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.user import User
from backend.models.user_cosmetic import UserCosmetic
from backend.services.cosmetics import CONSUMABLES, COSMETICS
from backend.services.gigacoin_labels import describe

router = APIRouter(prefix="/api/gigacoins", tags=["gigacoins"])


class PurchaseCosmeticRequest(BaseModel):
    cosmetic_id: str = Field(min_length=1, max_length=64)


class PurchaseConsumableRequest(BaseModel):
    consumable_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(default=1, ge=1, le=100)


class EquipRequest(BaseModel):
    cosmetic_id: str = Field(min_length=1, max_length=64)


class UnequipRequest(BaseModel):
    cosmetic_id: str = Field(min_length=1, max_length=64)


def _item_payload(item_id: str, user: User, owned: set[str]) -> dict:
    item = COSMETICS.get(item_id) or CONSUMABLES.get(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Предмет не найден")
    equipped_id = (
        user.equipped_avatar_frame if item["slot"] == "avatar_frame"
        else user.equipped_profile_accent
    )
    return {
        "id": item_id,
        **item,
        "owned": item_id in owned,
        "equipped": equipped_id == item_id,
    }


def consumable_counts(db: AsyncSession, user_id: int) -> dict[str, int]:
    """Count owned consumables per consumable_id from gigacoin_events with prefix consumable:."""
    rows = (await db.scalars(
        select(GigacoinEvent.ref, func.coalesce(func.sum(GigacoinEvent.amount), 0))
        .where(
            GigacoinEvent.user_id == user_id,
            GigacoinEvent.reason == "shop_purchase",
            GigacoinEvent.ref.op("~")("^consumable:"),
        )
        .group_by(GigacoinEvent.ref)
    )).all()
    counts: dict[str, int] = {}
    for ref, amount in rows:
        # ref format: consumable:{id}:{hex}
        parts = ref.split(":", 2)
        if len(parts) >= 2:
            cid = parts[1]
            counts[cid] = counts.get(cid, 0) + int(amount)
    return counts


@router.get("/shop")
async def shop_catalog(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
):
    rows = (await db.scalars(select(UserCosmetic).where(UserCosmetic.user_id == user.id))).all()
    owned = {row.cosmetic_id for row in rows}
    counts = consumable_counts(db, user.id)
    return {
        "balance": int(user.gigacoins or 0),
        "items": [_item_payload(item_id, user, owned) for item_id in (*COSMETICS, *CONSUMABLES)],
        "consumable_counts": counts,
    }


@router.post("/shop/purchase")
async def purchase_cosmetic(
    payload: PurchaseCosmeticRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    item = COSMETICS.get(payload.cosmetic_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Предмет не найден")

    locked_user = await db.scalar(select(User).where(User.id == user.id).with_for_update())
    if locked_user is None:
        raise HTTPException(status_code=401, detail="Пользователь не найден")
    already_owned = await db.scalar(select(UserCosmetic.id).where(
        UserCosmetic.user_id == user.id,
        UserCosmetic.cosmetic_id == payload.cosmetic_id,
    ).limit(1))
    if already_owned is not None:
        raise HTTPException(status_code=409, detail="Предмет уже куплен")
    if int(locked_user.gigacoins or 0) < item["price"]:
        raise HTTPException(status_code=409, detail="Недостаточно GigaCoin")

    locked_user.gigacoins -= item["price"]
    db.add(UserCosmetic(user_id=user.id, cosmetic_id=payload.cosmetic_id))
    db.add(GigacoinEvent(
        user_id=user.id,
        reason="shop_purchase",
        ref=payload.cosmetic_id,
        amount=-item["price"],
    ))
    await db.commit()
    return {
        "ok": True,
        "balance": int(locked_user.gigacoins or 0),
        "user": locked_user.public(),
        "item": _item_payload(payload.cosmetic_id, locked_user, {payload.cosmetic_id}),
    }


@router.post("/shop/purchase/consumable")
async def purchase_consumable(
    payload: PurchaseConsumableRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    consumable = CONSUMABLES.get(payload.consumable_id)
    if consumable is None:
        raise HTTPException(status_code=404, detail="Расходник не найден")

    locked_user = await db.scalar(select(User).where(User.id == user.id).with_for_update())
    if locked_user is None:
        raise HTTPException(status_code=401, detail="Пользователь не найден")

    total_price = consumable["price"] * payload.quantity
    if int(locked_user.gigacoins or 0) < total_price:
        raise HTTPException(status_code=409, detail="Недостаточно GigaCoin")

    # Write a single event with unique ref so repeat purchases are not blocked
    import uuid
    ref = f"consumable:{payload.consumable_id}:{uuid.uuid4().hex}"

    locked_user.gigacoins -= total_price
    db.add(GigacoinEvent(
        user_id=user.id,
        reason="shop_purchase",
        ref=ref,
        amount=-total_price,
    ))
    await db.commit()
    return {
        "ok": True,
        "balance": int(locked_user.gigacoins or 0),
        "user": locked_user.public(),
        "item": {
            "id": payload.consumable_id,
            **consumable,
            "owned": True,
            "equipped": False,
            "quantity": payload.quantity,
        },
    }


@router.post("/shop/equip")
async def equip_cosmetic(
    payload: EquipRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    item = COSMETICS.get(payload.cosmetic_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Предмет не найден")
    user = await db.scalar(select(User).where(User.id == user.id).with_for_update())
    if user is None:
        raise HTTPException(status_code=401, detail="Пользователь не найден")
    owned = await db.scalar(select(UserCosmetic.id).where(
        UserCosmetic.user_id == user.id,
        UserCosmetic.cosmetic_id == payload.cosmetic_id,
    ).limit(1))
    if owned is None:
        raise HTTPException(status_code=403, detail="Сначала купите предмет")

    slot = item["slot"]
    await db.execute(
        update(UserCosmetic)
        .where(UserCosmetic.user_id == user.id, UserCosmetic.cosmetic_id.in_(
            [key for key, value in COSMETICS.items() if value["slot"] == slot]
        ))
        .values(is_equipped=False)
    )
    row = await db.scalar(select(UserCosmetic).where(
        UserCosmetic.user_id == user.id,
        UserCosmetic.cosmetic_id == payload.cosmetic_id,
    ))
    row.is_equipped = True
    if slot == "avatar_frame":
        user.equipped_avatar_frame = payload.cosmetic_id
    else:
        user.equipped_profile_accent = payload.cosmetic_id
    await db.commit()
    return {"ok": True, "user": user.public(), "cosmetic_id": payload.cosmetic_id}


@router.post("/shop/unequip")
async def unequip_cosmetic(
    payload: UnequipRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    item = COSMETICS.get(payload.cosmetic_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Предмет не найден")
    user = await db.scalar(select(User).where(User.id == user.id).with_for_update())
    if user is None:
        raise HTTPException(status_code=401, detail="Пользователь не найден")

    slot = item["slot"]
    row = await db.scalar(select(UserCosmetic).where(
        UserCosmetic.user_id == user.id,
        UserCosmetic.cosmetic_id == payload.cosmetic_id,
    ))
    if row is not None:
        row.is_equipped = False

    equipped_field = (
        "equipped_avatar_frame" if slot == "avatar_frame"
        else "equipped_profile_accent"
    )
    if getattr(user, equipped_field) == payload.cosmetic_id:
        setattr(user, equipped_field, None)

    await db.commit()
    return {
        "ok": True,
        "user": user.public(),
        "cosmetic_id": payload.cosmetic_id,
        "slot": slot,
    }


@router.get("/history")
async def gigacoin_history(
    cursor: int | None = None,
    limit: int = 30,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Журнал начислений и списаний GigaCoin, новые записи первыми.

    Курсор - id последней выданной записи: страница листается по нему,
    поэтому новые события, появившиеся между запросами, не сдвигают
    уже показанные строки.
    """
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=422, detail="limit: 1..100")

    query = select(GigacoinEvent).where(GigacoinEvent.user_id == user.id)
    if cursor is not None:
        query = query.where(GigacoinEvent.id < cursor)
    rows = list(await db.scalars(
        query.order_by(GigacoinEvent.id.desc()).limit(limit)
    ))

    items = [
        {
            "id": row.id,
            "reason": row.reason,
            "title": describe(row.reason),
            "amount": int(row.amount),
            "created_at": row.created_at,
        }
        for row in rows
    ]
    return {
        "balance": int(user.gigacoins or 0),
        "items": items,
        "next_cursor": rows[-1].id if len(rows) == limit and rows else None,
    }