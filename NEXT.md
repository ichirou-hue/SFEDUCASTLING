# Что здесь не доделано

Ветка собрана по ходу работы: часть фич готова и проходит тесты, часть
оборвалась на середине. Ниже — точный список, за что браться, и как
проверить, что закончили. **Когда всё закрыто, этот файл удалить.**

## Проверки, которые должны быть зелёными

```
DATABASE_URL="sqlite+aiosqlite:///./local_test.db" MAIA3_PRELOAD=0 CI=false python -m pytest tests -q --no-cov
cd frontend && npm test && npm run build
DATABASE_URL="sqlite+aiosqlite:///./local_test.db" python -m alembic heads   # одна голова
python -c "import backend.app"
```

Внимание: в шелле может быть экспортирован чужой `DATABASE_URL` на
PostgreSQL — он перебивает `.env`, поэтому всегда указывай sqlite явно.
После `npm run build` верни `frontend/dist` к HEAD (`git show HEAD:frontend/dist/<путь> > <путь>`,
новые хеши удали).

## 1. Квоты на LLM (почти готово, нет тестов)

`backend/services/llm_quota.py` есть (63 строки), но:
- нет тестов `tests/services/test_llm_quota.py` и `tests/routes/test_llm_quota.py`;
- не проверено, применены ли квоты в `routes/chat.py` и `routes/analysis.py` (ищи `check_and_consume`).
Нужно: проверить `check_and_consume(user_id, kind, limit)` работает (чат 30/день, explain 60/день, vision 10/день),
применить в `/api/chat/ask` и `/api/explain-move` (429 с `detail` и `Retry-After` до полуночи),
анониму — `@limiter.limit("5/minute")` из `backend/api_gateway/rate_limit.py`.
Тесты по образцу `tests/routes/test_chat.py`. Счётчик in-process в dict с Lock —
ограничение честно описать в докстринге (при нескольких воркерах он не общий).

## 2. История рейтинга + Glicko-2 (модель есть, сервиса и роутов нет)

Есть: `backend/services/rating.py` (144 строки), `backend/models/rating_history.py`,
`alembic/versions/ee77ff88aa99_rating_history.py`.
Нет: `tests/services/test_rating.py`, `backend/api_gateway/routes/rating.py`,
`tests/routes/test_rating_history.py`, записи `RatingHistory` в `pvp_history.py`,
фронта `RatingHistory.jsx/.css`.
Нужно:
- тесты на Glicko-2 (`g`, `e`, `update`; победа повышает, поражение понижает, rd уменьшается, rd >= MIN_RD);
- роутер `GET /api/rating/history?limit=&period=` и `GET /api/rating/current` (авторизация);
- запись точки рейтинга в `pvp_history.record_pvp_game` для обоих игроков (`source="pvp"`) и обновление `users.elo`;
- компонент sparkline на профиле.
Подключение роутера — в `backend/app.py`.

## 3. Дуэль по пазлам (не начата)

Нужно с нуля: `backend/services/puzzle_duel.py`, `backend/api_gateway/routes/puzzle_duel.py`,
тесты, `frontend/src/components/PuzzleDuel.jsx/.css`.
Логика: дуэль на 2 игроков, оба решают одни и те же пазлы; правильный ответ повышает `solved`,
ошибка сбрасывает серию (уровень не понижается); если ОБА ответили верно подряд — `level += 1`
(сложность растёт у обоих: `rating = 800 + level*100`, кап 2400); кто первым решил 5 — победил.
Состояние — in-memory dict под `asyncio.Lock` (как `PvpManager` в `backend/services/pvp.py`).
Роуты: `POST /api/pvp/puzzle-duel`, `POST /api/pvp/puzzle-duel/{id}/join`,
`POST /api/pvp/puzzle-duel/{id}/answer`. Пул пазлов — `state.puzzle_base`, фильтр по рейтингу ±150, без повторов.

## 4. Puzzle Rush (сервис и роут есть, нет тестов и не подключено)

Есть: `backend/services/puzzle_rush.py` (187), `backend/api_gateway/routes/puzzle_rush.py` (142),
`frontend/src/components/PuzzleRush.jsx/.css`.
Нет: тестов `tests/services/test_puzzle_rush.py`, `tests/routes/test_puzzle_rush.py`,
подключения роутера в `backend/app.py`, ссылки на страницу.
Нужно: тесты на сессию (без повторов, ошибка = финиш, время истекло, рекорд, повторный ответ не удваивает),
проверить запись `PuzzleAttempt` через `puzzle_review.record_attempt` (или напрямую), подключить роутер.

## 5. План на неделю (сервис, роут и тесты есть)

Есть всё: `services/week_plan.py`, `routes/week_plan.py`, `tests/services/test_week_plan.py` (179 строк),
но нет `frontend/src/components/WeekPlan.jsx/.css` и подключения роутера в `backend/app.py`.
Доделать: компонент (список карточек «что и почему», ссылка на раздел), подключить в `app.py`.

## 6. Расходники в магазине (бэкенд есть, нет тестов и фронта)

Есть: `CONSUMABLES` в `backend/services/cosmetics.py` (streak_freeze 20, puzzle_hint 10, review_credit 15),
ручки в `routes/gigacoins.py` (`GET /api/gigacoins/consumables` и `POST .../consumables/purchase`),
подсчёт количества по `GigacoinEvent.ref.like("consumable:%")`.
Нет: `tests/routes/test_gigacoin_consumables.py`, секции «Расходники» в `frontend/src/components/GigacoinShop.jsx`.
Проверить, что фильтр по `ref` работает на SQLite (LIKE, не `~`).

## 7. Согласие родителя (модель, сервис и тесты есть, роутер не задействован)

Есть: колонки в `backend/models/user.py`, миграция `ff88aa99bb00`, `services/parental_consent.py`,
`tests/services/test_parental_consent.py`.
Нет: вызова `apply_onboarding` в `routes/auth.py:save_onboarding`,
запрета чата/PvP для `is_restricted(user)` (403 «Нужно согласие родителя») — для чата через `Depends`,
для PvP добавить проверку в `routes/pvp.py` или в новом зависимом модуле.

## 8. Родительский отчёт (сервис и роут есть, нет тестов и фронта)

Есть: `services/parent_report.py` (158), `routes/parent_report.py` (74).
Нет: `tests/services/test_parent_report.py`, `frontend/src/components/ParentReport.jsx/.css`,
подключения роутера.
Тесты: пустые данные -> нули и нейтральный summary; период 30 дней не включает старые события;
weakest_phase по минимальной accuracy у этапов с moves_scored >= 3.

## 9. Пул Stockfish (в работе, 3 падающих теста)

`EnginePool` в `backend/api_gateway/state.py`, тесты `tests/services/test_stockfish_pool.py` падают:
- `test_acquire_returns_different_fakes_on_concurrent_access`: два acquire дают один объект (в тесте
  фиктивные движки сравниваются по `id()` совпадающему — поправить создание fake-движков, чтобы были разными);
- `test_engine_pool_size_limited_by_cpu_count`: в тесте `threading.cpu_count()` вместо `os.cpu_count()`;
- `test_acquire_raises_runtime_error_when_no_stockfish`: нужно гарантировать RuntimeError при отсутствии движка.
После зелёных тестов: переключить `_stockfish_move` и `_evaluate_position` в `routes/game.py` на пул
(остальные места не трогать), проверить `tests/routes/test_game.py` и `tests/test_stockfish_integration.py`
(второй нужен `STOCKFISH_PATH='C:\\Users\\максим\\AppData\\Local\\Temp\\sfbin\\stockfish\\stockfish-windows-x86-64-universal.exe'`).

## 10. Пагинация истории партий (не начата)

Нужно: в `routes/game.py` — `GET /api/game/local-history?limit=&cursor=&kind=all|bot|pvp`
(без `limit` поведение прежнее — возвращать весь список, чтобы не сломать фронт/тесты; с limit —
`{items, next_cursor}`), `GET /api/game/{game_id}` (владелец или участник PvP, иначе 404),
фронт: кнопка «Показать ещё» и фильтр в `GameReviewPage.jsx`.

## 11. Импорт с Chess.com (не начат; файл-образец не трогать)

`backend/services/lichess_import.py` и `routes/lichess_import.py` сейчас в рабочем состоянии,
их не повреждать. Добавить `backend/services/chesscom_import.py` (архивы -> PGN -> тот же формат),
в существующий роутер — параметр `platform: literal["lichess","chesscom"]="lichess"` с обратной совместимостью.
Тесты без сети (monkeypatch httpx): 2 архива/3 игры, пустые архивы, ошибка сети, неизвестная платформа -> 422.

## Подключение роутеров (backend/app.py)

Регистрация роутеров — одна точка в `backend/app.py` (строки с `app.include_router`), импорты — рядом
с остальными `from backend.api_gateway.routes.<name> import router as <name>_router`. Новые модули,
которые надо подключить: rating, puzzle_duel, puzzle_rush, week_plan, parent_report (и проверить,
что `backend/app.py` не перезаписан).

## Что уже готово и не требует работы

Подсказки и гейт, стадии по книге, звёзды в курсе, кэш разбора, gzip, PGN, история GigaCoin,
статистика дебютов, часы у бота, лидерборд, достижения, квесты, повтор пазлов, лобби PvP, страница наград.
Они проверены: backend 951 passed, frontend 54 passed на ветке `feature/integration-all`.
