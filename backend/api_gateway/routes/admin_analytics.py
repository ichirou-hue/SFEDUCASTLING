"""Агрегированная аналитика для администратора.

GET /api/admin/analytics?months=12

MAU: уникальные user_id с записью в user_activity_days за календарный месяц.
Рост: регистрация пользователей и накопительное количество существующих учётных записей.
Партии: записи таблицы games по engine (не локальные партии из localStorage).

Вся агрегация выполняется в БД, без выгрузки личных данных в браузер.
"""

from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import extract, func, select, union
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api_gateway.dependecies import require_roles
from backend.db.session import get_db
from backend.models.game import Game
from backend.models.user import User
from backend.models.user_activity_day import UserActivityDay

router = APIRouter(prefix="/api/admin", tags=["admin"])


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    n = year * 12 + (month - 1) + delta
    return n // 12, n % 12 + 1


def _engine_label(engine: str | None) -> str:
    key = str(engine or "").strip().lower()
    if key in {"maia3", "maia", "maia-3"}:
        return "Против Maia3"
    if key in {"stockfish", "stockfish16", "stockfish17", "stockfish18"}:
        return "Против Stockfish"
    if key == "pvp":
        return "PvP — игрок против игрока"
    if not key:
        return "Не указан"
    return f"Другой движок: {key[:48]}"


def _month_key(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


async def build_admin_analytics(
    db: AsyncSession, months: int = 12, *, now: datetime | None = None
) -> dict:
    """Сводка с нулевыми месяцами, запросы совместимы с PostgreSQL и SQLite."""
    if not 3 <= months <= 24:
        raise ValueError("months должен быть от 3 до 24")
    now = now or datetime.now(timezone.utc)
    this_year, this_month = now.year, now.month
    start_year, start_month = _shift_month(this_year, this_month, -(months - 1))
    end_year, end_month = _shift_month(this_year, this_month, 1)
    start_dt = datetime(start_year, start_month, 1)
    end_dt = datetime(end_year, end_month, 1)
    start_date = date(start_year, start_month, 1)
    end_date = date(end_year, end_month, 1)

    series = []
    for i in range(months):
        y, m = _shift_month(start_year, start_month, i)
        series.append({
            "month": _month_key(y, m),
            "active_users": 0,
            "players_with_games": 0,
            "new_users": 0,
            "total_users": 0,
            "saved_games": 0,
            "pvp_games": 0,
        })
    by_month = {row["month"]: row for row in series}

    # Число существующих сегодня аккаунтов, созданных до начала периода.
    # При удалении аккаунта историческая накопительная метрика пересчитывается.
    baseline = int(await db.scalar(
        select(func.count(User.id)).where(User.created_at < start_dt)
    ) or 0)

    # EXTRACT компилируется SQLAlchemy и в PostgreSQL, и в SQLite.
    uyear, umonth = extract("year", User.created_at), extract("month", User.created_at)
    registrations = await db.execute(
        select(uyear, umonth, func.count(User.id))
        .where(User.created_at >= start_dt, User.created_at < end_dt)
        .group_by(uyear, umonth)
    )
    for y, m, count in registrations:
        row = by_month.get(_month_key(int(y), int(m)))
        if row is not None:
            row["new_users"] = int(count)

    running = baseline
    for row in series:
        running += row["new_users"]
        row["total_users"] = running

    ayear, amonth = extract("year", UserActivityDay.activity_date), extract("month", UserActivityDay.activity_date)
    active = await db.execute(
        select(ayear, amonth, func.count(func.distinct(UserActivityDay.user_id)))
        .where(UserActivityDay.activity_date >= start_date, UserActivityDay.activity_date < end_date)
        .group_by(ayear, amonth)
    )
    for y, m, count in active:
        row = by_month.get(_month_key(int(y), int(m)))
        if row is not None:
            row["active_users"] = int(count)

    gyear, gmonth = extract("year", Game.created_at), extract("month", Game.created_at)
    games_result = await db.execute(
        select(gyear, gmonth, Game.engine, func.count(Game.id))
        .where(Game.created_at >= start_dt, Game.created_at < end_dt)
        .group_by(gyear, gmonth, Game.engine)
    )
    modes: dict[str, int] = {}
    for y, m, engine, count in games_result:
        row = by_month.get(_month_key(int(y), int(m)))
        if row is None:
            continue
        n = int(count)
        row["saved_games"] += n
        label = _engine_label(engine)
        modes[label] = modes.get(label, 0) + n

    # Реально игравшие зарегистрированные пользователи (не просто посетители).
    played_users = union(
        select(
            gyear.label("year"), gmonth.label("month"), Game.user_id.label("user_id"),
        ).where(
            Game.created_at >= start_dt, Game.created_at < end_dt,
            Game.user_id.is_not(None), Game.engine != "pvp",
        ),
        select(
            gyear.label("year"), gmonth.label("month"),
            Game.meta["white_user_id"].as_integer().label("user_id"),
        ).where(
            Game.created_at >= start_dt, Game.created_at < end_dt, Game.engine == "pvp",
        ),
        select(
            gyear.label("year"), gmonth.label("month"),
            Game.meta["black_user_id"].as_integer().label("user_id"),
        ).where(
            Game.created_at >= start_dt, Game.created_at < end_dt, Game.engine == "pvp",
        ),
    ).subquery()
    played_result = await db.execute(
        select(played_users.c.year, played_users.c.month, func.count())
        .where(played_users.c.user_id.is_not(None))
        .group_by(played_users.c.year, played_users.c.month)
    )
    for y, m, count in played_result:
        row = by_month.get(_month_key(int(y), int(m)))
        if row is not None:
            row["players_with_games"] = int(count)

    # PvP: помесячная динамика, ничьи, участники и топ активных игроков.
    # Участники - по meta.white_user_id/black_user_id (как в local-history);
    # незавершённые партии считаются в общем числе, но не в ничьих.
    pvp_rows = (
        await db.execute(
            select(Game.result, Game.meta, Game.created_at).where(
                Game.created_at >= start_dt,
                Game.created_at < end_dt,
                Game.engine == "pvp",
            )
        )
    ).all()
    pvp_draws = 0
    pvp_participations: dict[int, int] = {}
    for result, meta, created_at in pvp_rows:
        row = by_month.get(_month_key(created_at.year, created_at.month))
        if row is not None:
            row["pvp_games"] += 1
        if result == "1/2-1/2":
            pvp_draws += 1
        if isinstance(meta, dict):
            for key in ("white_user_id", "black_user_id"):
                user_id = meta.get(key)
                if isinstance(user_id, int):
                    pvp_participations[user_id] = pvp_participations.get(user_id, 0) + 1

    top_pairs = sorted(pvp_participations.items(), key=lambda item: (-item[1], item[0]))[:5]
    top_login_rows = (
        (await db.execute(
            select(User.id, User.login).where(User.id.in_([uid for uid, _ in top_pairs]))
        )).all()
        if top_pairs
        else []
    )
    logins = {int(uid): login for uid, login in top_login_rows}
    pvp_top = [
        {"user_id": uid, "login": logins[uid], "games": count}
        for uid, count in top_pairs
        if uid in logins
    ]

    # За период, а не за всё время: значения согласованы с фильтром графиков.
    period_games = sum(row["saved_games"] for row in series)
    return {
        "period": {"from": series[0]["month"], "to": series[-1]["month"], "months": months},
        "totals": {
            "users": int(await db.scalar(select(func.count(User.id))) or 0),
            "new_users": sum(row["new_users"] for row in series),
            "active_users_this_month": series[-1]["active_users"],
            "players_this_month": series[-1]["players_with_games"],
            "saved_games": period_games,
        },
        "months": series,
        "game_modes": [
            {"name": label, "count": count}
            for label, count in sorted(modes.items(), key=lambda item: (-item[1], item[0]))
        ],
        "pvp": {
            "games": len(pvp_rows),
            "players": len(pvp_participations),
            "draws": pvp_draws,
            "top_players": pvp_top,
        },
        "definitions": {
            "active_users": "Уникальные зарегистрированные пользователи с отмеченным днём посещения за месяц. Посещения фиксируются при входе и некоторых запросах авторизации; это не количество сыгравших партии.",
            "players_with_games": "Уникальные зарегистрированные пользователи с сохранённой партией в месяце.",
            "new_users": "Количество существующих сейчас аккаунтов по дате регистрации.",
            "total_users": "Накопительное количество существующих сейчас аккаунтов на конец месяца. Удалённые аккаунты не учитываются.",
            "saved_games": "Только партии из таблицы games, сгруппированные по движку engine. Локальные партии браузера и несохранённые партии недоступны серверу.",
            "pvp_games": "Партии движка pvp за месяц; участники определяются по meta.white_user_id/black_user_id.",
        },
    }


@router.get("/analytics")
async def admin_analytics(
    months: int = Query(default=12, ge=3, le=24),
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_roles("admin")),
):
    return await build_admin_analytics(db, months=months)
