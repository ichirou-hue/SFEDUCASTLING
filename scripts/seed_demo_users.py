"""Наполнение локальной базы демо-аккаунтами для проверки статистики.

Запуск из корня проекта (с активированным venv):
    python -m scripts.seed_demo_users                # 30 аккаунтов за 12 месяцев
    python -m scripts.seed_demo_users --count 50 --months 24
    python -m scripts.seed_demo_users --seed 42       # воспроизводимые данные
    python -m scripts.seed_demo_users --clean         # удалить демо-данные

Демо-аккаунты узнаются по префиксу логина ``demo_``; пароль у всех
``demo12345``. Скрипт ничего не меняет в коде и схеме - только записи:
пользователи, дни визитов, партии (maia3/stockfish/pvp), попытки паззлов
и учебного курса, привязанные шахматные аккаунты. У каждого аккаунта есть
PvP-история (минимум 2 партии), а первые шесть образуют «PvP-лигу» с
плотной историей и разными профилями результатов.

Повторный запуск сначала удаляет прежние демо-данные (включая партии,
pvp-ссылки, попытки и визиты), затем создаёт заново. В целях безопасности
по умолчанию отказывается работать с нелокальной базой (переопределяется
--force).
"""

from __future__ import annotations

import argparse
import asyncio
import calendar
import random
import sys
from datetime import date, datetime, timedelta

from sqlalchemy import delete, select

from backend.api_gateway.security import hash_password
from backend.config.settings import settings
from backend.db.session import async_session_factory
from backend.models.chat_message import ChatMessage
from backend.models.game import Game, GameMove
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.level_test import LevelTest
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_review import TrainingReview
from backend.models.training_task import TrainingTask
from backend.models.user import AuthSession, RefreshToken, User
from backend.models.user_activity_day import UserActivityDay
from backend.models.user_chess_account import ChessAccountVerification, UserChessAccount
from backend.models.user_cosmetic import UserCosmetic
from backend.models.user_theme_difficulty import UserThemeDifficulty

DEMO_PREFIX = "demo_"
DEMO_PASSWORD = "demo12345"

NAMES = [
    "ivan", "anna", "petr", "olga", "sergey", "marina", "dmitry", "elena",
    "alexey", "katya", "nikita", "svetlana", "andrey", "julia", "maxim",
    "tanya", "pavel", "vera", "oleg", "lina", "boris", "nina", "igor",
    "zoya", "stepan", "roma", "misha", "dasha", "kostya", "nadya",
    "gleb", "polina", "kirill", "sonya", "artem", "vika", "timur",
    "alisa", "danila", "yana",
]

OPENINGS = [
    "Итальянская партия", "Сицилианская защита", "Ферзевый гамбит",
    "Защита Каро-Канн", "Испанская партия",
]


def _month_back(base: date, back: int) -> tuple[int, int]:
    """Год и месяц, отстоящий от base на back месяцев назад."""
    n = base.year * 12 + (base.month - 1) - back
    return n // 12, n % 12 + 1


def _random_day_in_month(rng: random.Random, year: int, month: int, today: date) -> date:
    """Случайный день месяца; в текущем месяце не заглядываем в будущее."""
    last = calendar.monthrange(year, month)[1]
    if (year, month) == (today.year, today.month):
        last = min(last, today.day)
    return date(year, month, rng.randint(1, max(1, last)))


def _random_dt(rng: random.Random, day: date) -> datetime:
    return datetime(day.year, day.month, day.day, rng.randint(8, 22), rng.randint(0, 59))


def _demo_login(index: int) -> str:
    if index < len(NAMES):
        return f"{DEMO_PREFIX}{NAMES[index]}"
    return f"{DEMO_PREFIX}user{index:02d}"


async def _find_demo_ids(db) -> list[int]:
    users = (await db.scalars(select(User))).all()
    return [u.id for u in users if u.login.startswith(DEMO_PREFIX)]


async def _clean_demo(db) -> dict[str, int]:
    """Полное удаление демо-данных: пользователи и всё, что на них ссылается."""
    ids = await _find_demo_ids(db)
    if not ids:
        return {"users": 0, "games": 0}

    # Партии: собственные + pvp, где демо-пользователи указаны в meta.
    own_game_ids = (
        await db.scalars(select(Game.id).where(Game.user_id.in_(ids)))
    ).all()
    pvp_games = (await db.scalars(select(Game).where(Game.engine == "pvp"))).all()
    pvp_ids = [
        game.id
        for game in pvp_games
        if isinstance(game.meta, dict)
        and any(game.meta.get(key) in ids for key in ("white_user_id", "black_user_id"))
    ]
    game_ids = list(dict.fromkeys([*own_game_ids, *pvp_ids]))
    if game_ids:
        await db.execute(delete(GameMove).where(GameMove.game_id.in_(game_ids)))
        await db.execute(delete(Game).where(Game.id.in_(game_ids)))

    await db.execute(delete(UserActivityDay).where(UserActivityDay.user_id.in_(ids)))
    await db.execute(delete(PuzzleAttempt).where(PuzzleAttempt.user_id.in_(ids)))
    await db.execute(delete(TrainingAttempt).where(TrainingAttempt.user_id.in_(ids)))
    await db.execute(delete(TrainingReview).where(TrainingReview.user_id.in_(ids)))
    await db.execute(delete(LevelTest).where(LevelTest.user_id.in_(ids)))
    await db.execute(delete(GigacoinEvent).where(GigacoinEvent.user_id.in_(ids)))
    await db.execute(delete(UserCosmetic).where(UserCosmetic.user_id.in_(ids)))
    await db.execute(delete(UserThemeDifficulty).where(UserThemeDifficulty.user_id.in_(ids)))
    await db.execute(delete(ChatMessage).where(ChatMessage.user_id.in_(ids)))
    await db.execute(delete(ChessAccountVerification).where(ChessAccountVerification.user_id.in_(ids)))
    await db.execute(delete(UserChessAccount).where(UserChessAccount.user_id.in_(ids)))
    await db.execute(delete(AuthSession).where(AuthSession.user_id.in_(ids)))
    await db.execute(delete(RefreshToken).where(RefreshToken.user_id.in_(ids)))
    await db.execute(delete(User).where(User.id.in_(ids)))
    await db.commit()
    return {"users": len(ids), "games": len(game_ids)}


async def _enabled_task_ids(db) -> list[int]:
    return list((
        await db.scalars(
            select(TrainingTask.id)
            .join(TrainingLesson, TrainingTask.lesson_id == TrainingLesson.id)
            .join(TrainingModule, TrainingLesson.module_id == TrainingModule.id)
            .where(
                TrainingTask.enabled.is_(True),
                TrainingLesson.enabled.is_(True),
                TrainingModule.enabled.is_(True),
            )
        )
    ).all())


async def seed(count: int, months: int, seed_value: int | None) -> int:
    rng = random.Random(seed_value)
    today = date.today()
    stats = {
        "activity_days": 0,
        "games": 0,
        "puzzle_attempts": 0,
        "training_attempts": 0,
        "chess_accounts": 0,
    }

    async with async_session_factory() as db:
        # Повторный запуск = пересоздание: старые демо-данные уходит в корзину.
        cleaned = await _clean_demo(db)
        task_ids = await _enabled_task_ids(db)
        if not task_ids:
            print(
                "Внимание: курс обучения пуст - попытки курса пропущены.\n"
                "Засейте его: python -m backend.services.training_seed",
            )

        password_hash = hash_password(DEMO_PASSWORD)
        users: list[User] = []

        for index in range(count):
            login = _demo_login(index)
            back = rng.randint(0, months - 1)
            year, month = _month_back(today, back)
            reg_day = _random_day_in_month(rng, year, month, today)
            created_at = _random_dt(rng, reg_day)
            skill_band = rng.choice([1, 1, 2, 2, 2, 3, 3, 4])
            prior_band = max(1, skill_band - 1) if rng.random() < 0.35 else None
            user = User(
                login=login,
                nickname=login,
                email=f"{login}@example.local",
                password_hash=password_hash,
                role="learner",
                elo=rng.randint(600, 1900),
                skill_band=skill_band,
                prior_band=prior_band,
                rating_estimate=rng.randint(600, 1900),
                rating_scale="elo",
                gigacoins=rng.randint(0, 900),
                puzzle_streak=rng.randint(0, 9),
                onboarding={"goal": "улучшить тактику", "submitted_at": created_at.isoformat()},
                assessment_completed_at=(
                    created_at + timedelta(days=rng.randint(0, 10))
                    if rng.random() < 0.7
                    else None
                ),
                created_at=created_at,
            )
            users.append(user)
            db.add(user)

        await db.flush()

        # Дни визитов: 1-6 дней в месяц, часть месяцев пропускаем -
        # график активности получается с живыми колебаниями.
        for user in users:
            reg_date = user.created_at.date()
            reg_back = (today.year * 12 + today.month - 1) - (
                user.created_at.year * 12 + user.created_at.month - 1
            )
            for back in range(0, min(reg_back, months - 1) + 1):
                if rng.random() < 0.22:
                    continue
                year, month = _month_back(today, back)
                # Дни должны быть уникальны (user_id + activity_date).
                seen_days: set[date] = set()
                for _ in range(rng.randint(1, 6)):
                    day = _random_day_in_month(rng, year, month, today)
                    if day in seen_days or day < reg_date:
                        continue
                    seen_days.add(day)
                    db.add(UserActivityDay(user_id=user.id, activity_date=day))
                    stats["activity_days"] += 1

        # Партии: maia3 / stockfish / pvp с датами от регистрации до сегодня.
        for user in users:
            reg_back = (today.year * 12 + today.month - 1) - (
                user.created_at.year * 12 + user.created_at.month - 1
            )
            for _ in range(rng.randint(2, 7)):
                back = rng.randint(0, max(0, min(reg_back, months - 1)))
                year, month = _month_back(today, back)
                roll = rng.random()
                if roll < 0.15 and len(users) >= 2:
                    opponent = rng.choice([u for u in users if u.id != user.id])
                    game = Game(
                        user_id=user.id,
                        white=user.login,
                        black=opponent.login,
                        result=rng.choice(["1-0", "0-1", "1/2-1/2"]),
                        opening=rng.choice(OPENINGS),
                        status="finished",
                        elo=user.elo,
                        engine="pvp",
                        meta={
                            "white_user_id": user.id,
                            "black_user_id": opponent.id,
                        },
                        created_at=_random_dt(
                            rng, _random_day_in_month(rng, year, month, today)
                        ),
                    )
                else:
                    engine = "stockfish" if roll > 0.8 else "maia3"
                    game = Game(
                        user_id=user.id,
                        white=user.login,
                        black="AI",
                        result=rng.choice(["1-0", "0-1", "1/2-1/2"]),
                        opening=rng.choice(OPENINGS),
                        status="finished",
                        elo=user.elo,
                        engine=engine,
                        meta={"level": rng.randint(1, 8)},
                        created_at=_random_dt(
                            rng, _random_day_in_month(rng, year, month, today)
                        ),
                    )
                db.add(game)
                stats["games"] += 1

        # «PvP-лига»: первые 6 аккаунтов получают плотную историю партий
        # между собой (у каждого свой «профиль результатов») - топ игроков
        # и динамика PvP в аналитике становятся выразительными.
        league = [u for u in users[:6]] if len(users) >= 2 else users[:]
        league_ids = {u.id for u in league}
        for member in league:
            reg_back = (today.year * 12 + today.month - 1) - (
                member.created_at.year * 12 + member.created_at.month - 1
            )
            opponents = [u for u in league if u.id != member.id] or [member]
            # Личный профиль силы: у кого-то победы доминируют, кто-то
            # чередует, кто-то «ничейный боец».
            win_bias = rng.uniform(0.3, 0.7)
            draw_bias = rng.uniform(0.1, 0.25)
            for _ in range(rng.randint(8, 15)):
                opponent = rng.choice(opponents)
                back = rng.randint(0, max(0, min(reg_back, months - 1)))
                year, month = _month_back(today, back)
                roll = rng.random()
                result = (
                    "1-0" if roll < win_bias
                    else "0-1" if roll < win_bias + (1 - win_bias) * (1 - draw_bias)
                    else "1/2-1/2"
                )
                db.add(Game(
                    user_id=member.id,
                    white=member.login,
                    black=opponent.login,
                    result=result,
                    opening=rng.choice(OPENINGS),
                    status="finished",
                    elo=member.elo,
                    engine="pvp",
                    meta={"white_user_id": member.id, "black_user_id": opponent.id},
                    created_at=_random_dt(rng, _random_day_in_month(rng, year, month, today)),
                ))
                stats["games"] += 1

        # Остальные аккаунты тоже должны иметь PvP-историю: у каждого
        # минимум 2 партии (соперники - любой демо-аккаунт), чтобы карточка
        # «PvP-статистика» в паспорте не была пустой ни у кого.
        for member in users:
            if member.id in league_ids:
                continue
            reg_back = (today.year * 12 + today.month - 1) - (
                member.created_at.year * 12 + member.created_at.month - 1
            )
            opponents = [u for u in users if u.id != member.id] or [member]
            for _ in range(rng.randint(2, 6)):
                opponent = rng.choice(opponents)
                back = rng.randint(0, max(0, min(reg_back, months - 1)))
                year, month = _month_back(today, back)
                db.add(Game(
                    user_id=member.id,
                    white=member.login,
                    black=opponent.login,
                    result=rng.choice(["1-0", "0-1", "0-1", "1/2-1/2"]),
                    opening=rng.choice(OPENINGS),
                    status="finished",
                    elo=member.elo,
                    engine="pvp",
                    meta={"white_user_id": member.id, "black_user_id": opponent.id},
                    created_at=_random_dt(rng, _random_day_in_month(rng, year, month, today)),
                ))
                stats["games"] += 1

        # Паззлы: часть пользователей «неактивна», у остальных 3-25 попыток.
        for user in users:
            for _ in range(rng.randint(0, 25)):
                back = rng.randint(0, min(months - 1, 6))
                year, month = _month_back(today, back)
                db.add(
                    PuzzleAttempt(
                        user_id=user.id,
                        puzzle_id=f"demo-p-{rng.randint(1, 400)}",
                        correct=rng.random() < 0.66,
                        hint_used=rng.random() < 0.15,
                        created_at=_random_dt(
                            rng, _random_day_in_month(rng, year, month, today)
                        ),
                    )
                )
                stats["puzzle_attempts"] += 1

        # Учебный курс: 0-15 попыток по реальным включённым заданиям.
        if task_ids:
            for user in users:
                for _ in range(rng.randint(0, 15)):
                    back = rng.randint(0, min(months - 1, 5))
                    year, month = _month_back(today, back)
                    db.add(
                        TrainingAttempt(
                            user_id=user.id,
                            task_id=rng.choice(task_ids),
                            answer={"move": "e2e4"},
                            correct=rng.random() < 0.72,
                            score=1.0 if rng.random() < 0.72 else 0.0,
                            attempt_number=rng.randint(1, 2),
                            hints_used=rng.randint(0, 2),
                            response_time_ms=rng.randint(2000, 40000),
                            created_at=_random_dt(
                                rng, _random_day_in_month(rng, year, month, today)
                            ),
                        )
                    )
                    stats["training_attempts"] += 1

        # Шахматные аккаунты у ~60% пользователей (1-2 платформы).
        for user in users:
            if rng.random() > 0.6:
                continue
            platforms = ["chesscom", "lichess"]
            rng.shuffle(platforms)
            for platform in platforms[: rng.randint(1, 2)]:
                db.add(
                    UserChessAccount(
                        user_id=user.id,
                        platform=platform,
                        username=f"{user.login.replace(DEMO_PREFIX, '')}_{platform}",
                        rating=rng.randint(800, 2000),
                        rating_type=rng.choice(["blitz", "rapid"]),
                        games=rng.randint(20, 900),
                        rating_usable=True,
                    )
                )
                stats["chess_accounts"] += 1

        await db.commit()

    cleaned_note = (
        f" (на месте прежних удалено: {cleaned['users']})"
        if cleaned["users"]
        else ""
    )
    print(f"Демо-данные готовы: пользователей {count}{cleaned_note}")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print(f"Вход в демо-аккаунты: {DEMO_PREFIX}<имя> / {DEMO_PASSWORD}")
    print("Удалить демо-данные: python -m scripts.seed_demo_users --clean")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Демо-аккаунты для проверки статистики")
    parser.add_argument("--count", type=int, default=30, help="сколько создать (по умолчанию 30)")
    parser.add_argument("--months", type=int, default=12, help="глубина истории в месяцах (по умолчанию 12)")
    parser.add_argument("--seed", type=int, default=None, help="зерно генератора для воспроизводимости")
    parser.add_argument("--clean", action="store_true", help="удалить демо-данные и выйти")
    parser.add_argument("--force", action="store_true", help="разрешить запуск на нелокальной базе")
    args = parser.parse_args()

    url = settings.database.url
    looks_local = url.startswith("sqlite") or "://localhost" in url or "://127.0.0.1" in url
    if not looks_local and not args.force:
        print(
            f"Отказ: DATABASE_URL выглядит как нелокальная база ({url[:60]}...).\n"
            "Для локальной разработки используйте SQLite по умолчанию либо --force.",
            file=sys.stderr,
        )
        return 1

    async def run() -> int:
        if args.clean:
            async with async_session_factory() as db:
                cleaned = await _clean_demo(db)
            print(f"Удалено: пользователей {cleaned['users']}, партий {cleaned['games']}.")
            return 0
        if args.count < 1:
            print("Ошибка: --count должен быть >= 1", file=sys.stderr)
            return 1
        if not 3 <= args.months <= 24:
            print("Ошибка: --months должен быть от 3 до 24", file=sys.stderr)
            return 1
        return await seed(args.count, args.months, args.seed)

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
