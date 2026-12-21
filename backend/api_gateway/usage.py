"""Per-worker LLM quotas. Guest limits use the application rate limiter."""

from datetime import datetime, time, timedelta
from fastapi import Depends, HTTPException, Request
from limits import parse
from backend.db.session import get_db
from backend.services.consumables import spend
from slowapi.util import get_remote_address

from backend.api_gateway.dependecies import get_current_user, get_optional_current_user
from backend.api_gateway.rate_limit import limiter
from backend.services.local_time import LOCAL_TZ
from backend.services.llm_quota import DAILY_LIMITS, check_and_consume
from backend.services.parental_consent import is_restricted


def allow_social(user=Depends(get_current_user)):
    if is_restricted(user):
        raise HTTPException(403, "Нужно согласие родителя")
    return user


def quota(kind):
    async def consume(request: Request, user=Depends(get_optional_current_user), db=Depends(get_db)):
        if user is None:
            if limiter.enabled and not limiter.limiter.hit(
                parse("5/minute"), "anon", kind, get_remote_address(request)
            ):
                raise HTTPException(429, "Попробуйте через минуту", headers={"Retry-After": "60"})
            return
        if kind == "chat":
            allow_social(user)
        if not check_and_consume(user.id, kind, DAILY_LIMITS[kind]):
            if kind == "explain" and await spend(db, user.id, "review_credit"):
                await db.commit()
                return
            now = datetime.now(LOCAL_TZ)
            midnight = datetime.combine(now.date() + timedelta(days=1), time.min, LOCAL_TZ)
            raise HTTPException(
                429, "Дневной лимит исчерпан", headers={"Retry-After": str(int((midnight - now).total_seconds()) + 1)}
            )

    return consume
