# ADR-0001: «Дуэль задач» в PvP — отдельный in-memory WS-движок с форматами A «серия» и B «пенальти»

Статус: Принято. Дата: 2026-12-23. Обновлено: 2026-12-24 по итогам ревью (`docs/reviews/2026-12-24-puzzle-duel-in-pvp.md`).

Срез: ветка `feature/branches`, коммит `167adb0` + реализация в рабочем дереве (backend: `backend/services/puzzle_duel.py`, `backend/api_gateway/routes/puzzle_duel.py`, `backend/api_gateway/ws_auth.py`, `app.py`, `routes/pvp.py`; frontend: `PvpPage.jsx`, `PvpParty.jsx`, `PuzzleDuel*`, `duelApi.js`, `duelRoute.js`, `PuzzleDuel.css`; тесты `tests/test_puzzle_duel_service*.py`, `tests/routes/test_puzzle_duel*.py`, `frontend/tests/duel_route.test.js`, `frontend/e2e/puzzle-duel*.spec.js`).

## Контекст

Нужно добавить в `/play?mode=human` подрежим «Дуэль задач» в двух форматах:

- **A «Серия по нарастающей»** — 10 одинаковых для обоих задач, 800…1700 (±150), общий лимит 600 с, +1 за верную, одна попытка, ошибка = 0 и переход дальше, при равенстве — ничья;
- **B «Пенальти по очереди»** — 5 раундов, 60 с на попытку, одна общая задача на раунд, первый ход чередуется (создатель в раундах 1/3/5), ожидающий не видит задачу/позицию/ходы, sudden death при равенстве, ничья при исчерпании задач.

Требования и критерии приёмки: `docs/requirements/2026-12-23-play-hub-puzzle-duel.md` (FR-1…FR-24, NFR-1…NFR-5). UI — вариант 2 «Арена-сцена» (`prototypes/play-puzzle-duel/README.md:17,58`, `variant-2.html`). Зафиксированные решения пользователя: in-memory без рейтинга/истории; только авторизованные с `allow_social` и проверками WS как в PvP; приглашение по коду/ссылке/QR + быстрый подбор внутри формата; реванш как в V2; транспорт WebSocket, сервер — источник истины, решения не утекают; старый `/arena` и турнир не трогаем; существующие тесты PvP/arena должны проходить без изменения ожиданий.

Что уже есть в коде (проверено по исходникам):

- **PvP**: `PvpRoom`/`PvpManager` в `backend/services/pvp.py:29-331`, код комнаты 5 знаков из `ROOM_CODE_ALPHABET` (`pvp.py:12`, `209-213`), WS `/ws/pvp/{game_id}` с токеном в `sec-websocket-protocol` `access.<token>` (`backend/api_gateway/routes/pvp.py:148-155`), авторизация с сессией/`token_version`/idle/parental consent и закрытием 4401 (`pvp.py:95-116,156-159`), замена старого сокета 4409 (`pvp.py:181-186`), цикл с получением сообщений по таймауту 1 с (`pvp.py:187-198`), реванш новой комнатой (`pvp.py:255-270`), `cleanup()` с TTL 900/1800 только без соединений (`backend/services/pvp.py:263-273`), ограничение списка/подбора 30 минутами (`pvp.py:275-328`). Завершённая шахматная партия сохраняется в `games`/`rating_history` через `record_pvp_game` (`pvp.py:25-34`, `backend/services/pvp_history.py:28-100`) — для дуэли это недопустимо.
- **Старая `/arena`**: отдельный модуль `backend/api_gateway/routes/arena.py` с `matches` в памяти, `Match`, код 8 hex (`arena.py:26-109`), лимит 5000 матчей и очистка (`arena.py:96-110`), проверка ходов по линии `moves` с авто-ответами (`arena.py:188-232`), запись попытки через `record_attempt` (`arena.py:216`). **Важно:** старые REST-пути уже занимают префикс `/api/pvp/puzzle-duel` (`arena.py:23,123-155,235-242`), поэтому новые пути нельзя класть в этот же префикс без риска перехвата/регрессии.
- **Задачи**: `state.puzzle_base` загружается из `backend/knowledge/puzzles.json` (`backend/api_gateway/state.py:1079-1123`), поля задачи: `id`, `fen`, `moves` (строка UCI через пробел), `rating`, `themes`, `primary_theme` и др. Валидность — `_is_puzzle_valid` (`backend/api_gateway/routes/learning.py:1310-1337`), публичные поля без решения — `_public_puzzle` (`learning.py:1017-1024`); `moves` отдаются только тренировочным эндпоинтам. Запись попытки — `record_attempt` (`backend/services/puzzle_review.py:56-76`), только добавляет `PuzzleAttempt`; `puzzle_streak`, GigaCoin и достижения меняются в других местах (`learning.py:678-701`), а не в `record_attempt`.
- **Доступ**: `allow_social` возвращает 403 «Нужно согласие родителя» при `is_restricted` (`backend/api_gateway/usage.py:17-20`), гости получают 401 от `get_current_user`.
- **Фронт**: `PvpPage.jsx` держит шапку с заголовком и `PlayModeSwitcher`, лобби/комнату/доску, хэш-приглашение `#pvp/<5>` (`PvpPage.jsx:111,146-221,454-460`), keep-alive в `frontend/src/app.jsx:685-710`, `PlayModeSwitcher` с тремя кнопками (`PlayModeSwitcher.jsx:88-139`), `pvpApi.js:10-20` (токен только в subprotocol), `PvpRooms.jsx` (опрос лобби раз в 5 с, пропуск запросов гостем, строки 6,24-43). Существующие e2e (`frontend/e2e/pvp.spec.js:60-66,253,236-237`) проверяют, что `h1` строго по центру, `PlayModeSwitcher` ниже заголовка, лобби помещается по высоте и URL возврата из партии равен `/play?mode=human`.

## Решение

### 1. Где живёт движок и как не смешивать с PvP и старой ареной

Создаём **отдельный** доменный модуль и отдельный роутер; `PvpManager`/`PvpRoom` и `arena.matches`/`Match` не расширяем и не переиспользуем для состояния дуэли:

- `backend/services/puzzle_duel.py` — чистый in-memory движок: `DuelPlayer`, `SeriesState`, `PenaltyState`, `PenaltyAttempt`, `PuzzleDuelRoom`, `PuzzleDuelManager`, синглтон `puzzle_duel_manager`, подбор задач (`build_series`, `pick_penalty_puzzle`, `valid_puzzles`). Без БД и без чтения `state` изнутри: каталог задач передаётся в `create(..., puzzles)` и хранится ссылкой в комнате (не копируется); для восстановления/рематча роутер передаёт актуальный список из `state.puzzle_base`. Из PvP импортируется только константа `ROOM_CODE_ALPHABET` (`backend/services/pvp.py:12`), чтобы код комнаты был из того же алфавита.
- `backend/api_gateway/routes/puzzle_duel.py` — REST + WS, доступ к `state.puzzle_base`, запись попыток через `record_attempt`.
- `backend/api_gateway/ws_auth.py` — вынесенная из `pvp.py:95-116` функция `authenticate_socket(token)`. В `pvp.py` оставить тонкую обёртку `async def _authenticate_socket(token): return await authenticate_socket(token)` — существующие тесты патчат `pvp_routes._authenticate_socket` (`tests/test_pvp_routes.py:70-73,210-246`) и продолжат работать без изменений. В `puzzle_duel.py` — такая же локальная обёртка `_authenticate_socket` для патча в новых тестах.
- `backend/app.py` — импорт и `app.include_router(puzzle_duel_router)` рядом с `pvp_router` (`backend/app.py:182-183`). Роутер `arena.py` и его пути не меняются.

**Неймспейс URL (важно из-за коллизии со старой дуэлью):**

- REST: `/api/pvp/puzzle-duels/...` (множественное число), чтобы не пересечься с `arena.DUEL = "/api/pvp/puzzle-duel"` (`arena.py:23`).
- WS: `/ws/pvp/puzzle-duels/{code}` (4 сегмента, не совпадает с `/ws/pvp/{game_id}` из 3 сегментов).
- Код комнаты: 5 знаков из `ROOM_CODE_ALPHABET` (как `PvpManager.new_code`, `pvp.py:209-213`), регистронезависимый ввод, наружу/в URL — верхний регистр. Кодовое пространство отдельное от `pvp_manager.rooms`; совпадение кода с шахматной комнатой безвредно, т.к. различаются эндпоинты и хэш `#duel/` vs `#pvp/`.
- Менеджер: `rooms: dict[str, PuzzleDuelRoom]`, один `asyncio.Lock` менеджера (как у PvP). Синглтон рассчитан на один процесс/воркер (NFR-5) — зафиксировать docstring-ом, как в `pvp.py:202-203`.

### 2. REST API

Все REST-эндпоинты — с зависимостью `allow_social` (`usage.py:17-20`): гость → 401 (через `get_current_user`), restricted → 403 `{"detail": "Нужно согласие родителя"}`. Ошибки — `HTTPException` (`{"detail": ...}`), как в PvP.

| Метод и путь | Тело / параметры | Ответ | Ошибки |
|---|---|---|---|
| `POST /api/pvp/puzzle-duels/rooms` | `{"format": "series" \| "penalty"}` (по умолчанию `series`) | `{"game_id", "room_code", "format", "host_id"}` | 422 неверный формат; 503 «База паззлов не загружена» / «Недостаточно задач для дуэли» / «Слишком много игр» |
| `GET /api/pvp/puzzle-duels/lobby?format=...` | `format` обязателен | `{"rooms": [{"game_id", "format", "host_name", "host_elo", "waiting_seconds"}]}` | 422 неверный формат |
| `POST /api/pvp/puzzle-duels/quick` | `{"format": "series" \| "penalty"}` | `{"game_id", "room_code", "format", "joined": true\|false}` | 422; 503 |
| `POST /api/pvp/puzzle-duels/rooms/{code}/join` | — | снимок комнаты для участника (`snapshot`) | 404 нет комнаты; 409 комната заполнена/завершена для НЕ-участника; 401/403 |
| `GET /api/pvp/puzzle-duels/rooms/{code}` | — | снимок комнаты (только для участника) | 404 нет или чужая комната |
| `DELETE /api/pvp/puzzle-duels/rooms/{code}` | — | 204 | 403 если не создатель, не ждёт соперника или матч уже идёт/завершён; отсутствие комнаты — 204 (как `pvp.py:130-145`) |

Правила:

- `lobby` и `quick` работают только с комнатами `matchmaking=True` (созданными через `quick`), с открытым местом, `phase == "waiting"` и моложе 30 минут — полный паритет с `PvpManager.list_open/join_open` (`pvp.py:275-328`, `tests/routes/test_pvp_lobby.py:63-99,138-141`). Ручные комнаты (создать/войти по коду/ссылке) приватны: в списке и быстром подборе не участвуют. Фильтр формата обязателен: комната `series` не матчится и не показывается для `penalty` и наоборот. Шахматные комнаты `pvp_manager` в выдачу не попадают по построению — разные менеджеры.
- `quick`: ищет первую подходящую комнату своего формата (не свою, не заполненную, не завершённую, моложе 30 мин), занимает место гостя и запускает матч (`maybe_start`); если нет — создаёт новую `matchmaking=True` комнату выбранного формата и возвращает `joined: false`.
- `join`: идемпотентен для уже сидящего участника (в том числе для завершённой комнаты — это нужно для реконнекта/просмотра итога по ссылке). Если пользователь не участник и есть свободное место у `waiting`-комнаты — занимает место гостя и вызывает `maybe_start`. Если мест нет или матч завершён — 409 `{"detail": "Дуэль недоступна"}`. Несуществующая/чужая (для `GET`) комната — 404.
- `DELETE`: только хост, только `phase == "waiting"` и `open_seat == "guest"`; удаляет комнату, шлёт по WS `{"type": "room_closed", "reason": "cancelled"}` (если сокет хоста подключён), 204.
- `POST .../rooms` для `series` сразу собирает серию из 10 задач (нужны ≥10 валидных задач в каталоге), для `penalty` проверяет, что есть хотя бы одна валидная задача; иначе 503. `puzzle_base` пустой/`None` → 503 «База паззлов не загружена».
- Лимит комнат: `MAX_ROOMS = 5000`; перед созданием — `cleanup()`, при `len(rooms) >= 5000` → 503 «Слишком много игр» (аналог `arena.py:96-110`).
- Хинты отсутствуют: нет ни REST-, ни WS-действия подсказки для этих комнат; старые пути `/api/learning/puzzles/rush/{code}/hint` (`arena.py:174-185`) и `/api/pvp/puzzle-duel` не используются.

### 3. WebSocket-канал

`GET /ws/pvp/puzzle-duels/{code}`:

1. Разобрать subprotocol `access.<token>` из `Sec-WebSocket-Protocol` (как `pvp.py:150-155`), `await websocket.accept(subprotocol="gigachess")`.
2. `user, auth_error = await _authenticate_socket(token)` (сессия, `token_version`, idle, parental consent). При отказе — `close(code=4401, reason=auth_error[:120])` (как `pvp.py:156-159`). Токен никогда не передаётся в query string (NFR-2, `frontend/src/pvpApi.js:13-15`).
3. Под локом менеджера найти комнату `puzzle_duel_manager.rooms.get(code.upper())`; нет — `close(4404, "Комната не найдена")` и выход. Там же определить роль пользователя:
   - если пользователь не участник и `phase == "waiting"`, `open_seat == "guest"` — `claim` + `maybe_start`;
   - если пользователь не участник, а свободного места нет/матч не ждёт — `close(code=4403, reason="Комната уже занята")` **до** `update_timers(now)` (важно: посторонний не должен «съедать» отложенные события таймера и запускать запись попыток/рассылку для чужой комнаты);
   - только после проверки участия/занятия места вызвать `update_timers(now)`; если пользователь уже был подключён другим сокетом — запомнить прежний и после выхода из лока закрыть его `close(4409, "Дуэль открыта в другой вкладке")` (как `pvp.py:170-186`);
   - установить `player.websocket = websocket`, добавить `user.id` в `accepted`, `touch()`, `update_timers(now)`;
   - отправить подключившемуся `{"type": "state", "data": room.public_for_role(role, now)}`; сопернику (если подключён) — `player_status` с подключением и его снимком; если старт матча произошёл при этом подключении — обоим события старта (см. §4).
4. Цикл: `await asyncio.wait_for(websocket.receive_json(), timeout=1.0)`; по `TimeoutError` — под локом `update_timers(now)`, запись попыток, рассылка событий таймеров и `cleanup()`, затем `continue` (как `pvp.py:187-198`). По сообщению — под локом: убедиться, что сокет всё ещё актуален для этого пользователя, `touch()`, сначала применить `update_timers(now)` (просроченные таймеры должны сработать раньше нового действия), затем обработать `action` (§4). Любое изменяющее состояние действие инкрементит `revision`.
5. В `finally` — снять сокет, если он всё ещё текущий, `touch()`, разослать `player_status` с `connected: false`. **Разрыв WS не завершает матч и не освобождает место** — комната и таймеры живут, клиент может переподключиться (FR-21).
6. `_save_attempts(attempts)`: перед рассылкой событий `answer_result` открыть `async with get_db_session() as db`, для каждой записи вызвать `record_attempt(db, user_id=..., puzzle_id=..., correct=..., hint_used=False, step=1)` и `db.commit()`. Ошибку логировать, матч не откатывать (результат in-memory). `get_db_session` импортируется в модуль роутера (`from backend.db.session import async_session_factory as get_db_session`), чтобы тесты могли его подменить. В текущей реализации и `_save_attempts`, и рассылка по сокетам выполняются под тем же локом менеджера (известный долг, см. «Известные компромиссы»).

### 4. Протокол сообщений WS

Общий конверт: `{"type": "<event>", "data": <снимок для получателя>, ...поля события}`. **В формате B снимки обоих игроков различаются** (ожидающий не видит задачу), поэтому рассылка всегда персонализирована: для каждого подключённого игрока строится свой `data = room.public_for_role(role, now)`. Никогда не отправлять обоим один общий снимок с задачей. Если одно действие порождает цепочку событий (например, `answer_result` → `round_finished` → `round_started`), они отправляются подряд в указанном порядке, и во всех `data` — состояние после всех переходов этого действия; клиент применяет последний снимок.

**Семантика `data` и скрытие задачи в B:** в B при завершении первой попытки раунда ожидавший получает `answer_result` уже с финальным снимком действия, в котором он стал активным игроком и его `data.puzzle` заполнен — это соответствует переходу хода в том же действии (сразу за `answer_result` идёт `turn_started` с тем же финальным снимком). Пока игрок именно ожидает (снимки ожидания в `state`/`match_started`/`round_started`/`turn_started`, где `active_role` — соперник), его `data.puzzle` всегда `null`. **`puzzle_id` полностью исключён из `answer_result`** (не отправляется ни актёру, ни второму игроку): id публичной задачи не должен попадать ожидающему в B и отстающему в A. `puzzle_id` присутствует только в `move_accepted` (только ходившему) и в `data.puzzle` у того, кому задача положена.

Клиент → сервер:

| Действие | Поля | Смысл |
|---|---|---|
| `move` | `puzzle_id`, `move` (UCI, например `e2e4`, `e7e8q`) | Ход в текущей задаче своей попытки. Для A — своя текущая задача, для B — только когда `round.active_role` совпадает с ролью игрока |
| `resign` | — | Только когда `phase == "playing"`: явная сдача, победа соперника, `reason: "resignation"` |
| `rematch` | — | После `phase == "over"` и при наличии обоих игроков: первый раз — предложение, второй (от другого игрока) — принятие и создание новой комнаты (как `pvp.py:255-270`) |
| `rematch_decline` | — | Отклонить входящее предложение реванша |
| `rematch_cancel` | — | Отозвать своё предложение реванша («Ждём ответа…» с возможностью отменить, как в прототипе V2) |
| `sync` | — | Без изменения логики: применить `update_timers(now)` и прислать `state` этому игроку (удобно для проверки таймеров и ручного обновления) |

Сервер → клиент:

| Тип | Кому | Поля | Когда |
|---|---|---|---|
| `state` | одному | `data` | Подключение/реконнект, ответ на `sync` |
| `player_status` | сопернику (с `data`) | `user_id`, `connected`, `data` | Вход/выход/замена сокета соперника |
| `match_started` | обоим | `data` | Оба места заняты (и для рематча оба accepted): в A у обоих первая задача и таймер 600 с; в B сразу раунд 1, первый ход — `host`, у `host` задача и 60 с, у `guest` `puzzle: null` |
| `round_started` | обоим | `round`, `first_mover`, `data` | B, начало раунда 2..5 и каждого sudden-death раунда (после `round_finished`) |
| `turn_started` | обоим | `round`, `user_id`, `data` | B, в том же раунде ход перешёл ко второму игроку (первому `puzzle: null`, второму — задача с 60 с) |
| `move_accepted` | только ходившему | `puzzle_id`, `move`, `reply`, `data` | Промежуточный верный ход многоходовой задачи: сервер уже сделал авто-ответ `reply` (UCI или `null`) и прислал обновлённый `puzzle.fen`; попытка ещё не завершена, `record_attempt` не пишется |
| `answer_result` | обоим | `user_id`, `correct`, `reason`, `data` (**без `puzzle_id`**) | Попытка оценена: `reason` ∈ `solved`, `wrong_move`, `timeout`. В A — задача засчитана/провалена и игрок перешёл к следующей (или закончил 10); в B — ход игрока завершён (решает/промах/таймаут); `data` — финальный снимок действия (в B при завершении первой попытки второй игрок уже активен и его `data.puzzle` заполнен, у первого — `null`) |
| `round_finished` | обоим | `round`, `sudden_death`, `outcomes` (`{"host": bool, "guest": bool}`), `scores`, `data` | B, обе попытки раунда завершены, до перехода к следующему раунду/концу |
| `game_over` | обоим | `result`, `data` | Матч завершён (см. `result.reason`) |
| `rematch_offered` | обоим | `by`, `data` | Игрок предложил реванш |
| `rematch_declined` | обоим | `by`, `data` | Соперник отклонил |
| `rematch_cancelled` | обоим | `by`, `data` | Автор отозвал предложение |
| `rematch` | обоим | `game_id` (код новой комнаты), `by`, `data` | Реванш принят; клиент обоих открывает новую комнату |
| `room_closed` | хосту/подключённым | `reason: "cancelled"` | Хост отменил ожидающую комнату через REST DELETE |
| `error` | одному | `status` (HTTP-подобный код), `code`, `message` (и, при желании, `data` — текущий снимок) | Отклонённое действие; состояние не меняется (кроме уже сработавших таймеров) |

Коды `error`: `stale_puzzle` (409 — задача уже сменена/отвечена/не совпал `puzzle_id`), `not_your_turn` (409 — B, ход соперника), `match_over` (409 — матч завершён/время вышло), `waiting_opponent` (409 — матч ещё не стартовал), `illegal_move` (422 — нелегальный/некорректный UCI, попытка не расходуется), `invalid_action` (400), `room_full`/`not_participant` (403/409 для WS-случаев). **Расхождение с текстом FR-11:** в требованиях повторный ответ описан как HTTP 409, но выбранный транспорт — WS; поэтому повторная/устаревшая попытка отклоняется событием `error` со `status: 409` и `code: "stale_puzzle"` (то же по смыслу; REST-эндпоинта ответа нет). Это надо явно проверить в новых тестах.

Снимок (`data`) — единая структура для REST `join`/`GET` и WS:

```json
{
  "game_id": "D7K2M",
  "format": "series",
  "phase": "waiting",
  "revision": 0,
  "host_id": 41,
  "you_role": "host",
  "open_seat": "guest",
  "waiting_opponent": true,
  "players": {
    "host": {
      "user_id": 41, "display_name": "Алексей", "elo": 1480, "connected": true,
      "score": 0, "index": 0, "finished": false,
      "results": [null, null, null, null, null, null, null, null, null, null]
    },
    "guest": {
      "user_id": null, "display_name": "", "elo": null, "connected": false,
      "score": 0, "index": 0, "finished": false,
      "results": [null, null, null, null, null, null, null, null, null, null]
    }
  },
  "series": {
    "length": 10, "duration_seconds": 600,
    "remaining": 600.0, "timer_running": false,
    "puzzle_index": 0, "finished": false
  },
  "round": null,
  "puzzle": null,
  "result": null,
  "rematch_offered_by": null,
  "rematch_id": null
}
```

- В A: `series` заполнен; `puzzle` — **только своя текущая задача** `{"id", "fen", "rating", "themes"}`, где `fen` — текущая позиция (стартовая или после уже сделанных ходов и авто-ответов сервера); у завершившего серию или в `waiting`/`over` — `null`. В `players.*.results` — `true/false/null` по 10 задачам (для дорожек-гонок), `index` — сколько задач пройдено, `score` — очки. Чужая задача/её `fen` в снимок не попадают.
- В B: `series: null`; `round`:
  ```json
  {
    "number": 3, "regular_rounds": 5, "sudden_death": false,
    "first_mover": "host", "active_role": "host",
    "outcomes": {"host": null, "guest": null},
    "attempt_remaining": 42.5, "attempt_running": true,
    "history": [
      {"round": 1, "sudden_death": false, "host": true, "guest": false},
      {"round": 2, "sudden_death": false, "host": false, "guest": true}
    ]
  }
  ```
  `puzzle` заполнен **только если `phase == "playing"` и `you_role == round.active_role`**; у ожидающего всегда `puzzle: null` (ключа с `fen`/`id`/`moves` нет). `players.*` в B содержат `user_id/display_name/elo/connected/score` (без `index/results`).
- В `result`: `{"winner_role": "host"|"guest"|null, "winner_user_id": 41|null, "reason": "...", "score": {"host": 7, "guest": 6}, "by_user_id": 41|null}`. `reason`: `series_complete` (A, оба прошли 10), `time` (A, дедлайн), `resignation`, `rounds` (B после 5 раундов), `sudden_death` (B в доп. раунде), `puzzles_exhausted` (B, задачи кончились — ничья). Для разбора A — `players.*.results`; для B — `round.history` (включая sudden-death раунды с `sudden_death: true` и номерами 6+).
- Инвариант: в любом снимке и событии **никогда** нет строки `moves` задачи и полной линии решения; `puzzle` содержит только `id`, `fen`, `rating`, `themes`. В B `puzzle` не попадает к ожидающему в снимках ожидания (`state`/`match_started`/`round_started`/`turn_started` при `active_role` соперника — `null`; персонализация обязательна); в `answer_result` после завершения первой попытки раунда второй игрок уже активен в финальном снимке действия, и `puzzle_id` в `answer_result` не передаётся вовсе.

### 5. Модель состояния матча и правила

Время — серверное монотонное (`time.monotonic()`), методы движка принимают `now: float` явным аргументом (для юнит-тестов без `sleep`); роутер передаёт `time.monotonic()`. Клиентские часы и присланные клиентом очки/время игнорируются. Клиент показывает отсчёт локально между снимками тем же приёмом, что PvP-часы (`PvpPage.jsx:405-409`): из снимка берётся `remaining`/`attempt_remaining` как база на момент получения, дальше вычитается `performance.now()`.

**Общие поля комнаты:** `game_id`, `format`, `host: DuelPlayer`, `guest: DuelPlayer` (пустое место — `user_id=None`), `host_id`, `matchmaking`, `requires_acceptance`, `accepted: set[int]`, `phase` (`waiting|playing|over`), `started_at: float|None`, `revision`, `scores: {"host": int, "guest": int}`, `result: dict|None`, `rematch_offered_by`, `rematch_id`, `created_at`, `last_activity_at`, `puzzle_pool` (ссылка на список задач, не сериализуется), `used_puzzle_ids: set[str]`.

**Старт (`maybe_start(now)`):** `phase == waiting`, оба места заняты (`host.user_id` и `guest.user_id` не `None`) и (если `requires_acceptance`, т.е. комната рематча — оба `user_id` в `accepted`). Тогда `phase = "playing"`, `started_at = now`, `revision += 1`; для A `series_deadline = now + 600`; для B выбирается задача раунда 1 (сложность по Elo пары) и создаётся первая попытка (`attempt_deadline = now + 60`) для `first_mover = "host"`. До старта таймеры не идут (`remaining = 600`, `timer_running = false`; `round.attempt_running = false`). Обычная комната (не рематч) стартует в момент занятия второго места (`join`/WS claim). Комната рематча создаётся с обоими занятыми местами и `requires_acceptance=True`, стартует, когда оба подключились по WS (`accepted` пополняется при подключении, как в `pvp.py:170-172`).

**Формат A — серия:**

- Серия собирается один раз при создании комнаты и хранится в `room.series_puzzles: list[dict]` (10 полных задач); порядок и `id` одинаковы для обоих. Снимок отдаёт только текущую задачу игрока.
- Состояние игрока на роль: `index` (0…10 — номер текущей задачи), `results: list[bool]` (уже отвеченные), `finished: bool`, приватно `board: chess.Board | None` (позиция после сделанных игроком ходов и авто-ответов) и `player_plies: int` (сколько валидных ходов игрока сделано в текущей задаче). `score` — общий `scores[role]`.
- Общий дедлайн: `series_deadline = started_at + 600`. `update_timers(now)`: если `playing` и `now >= series_deadline` — завершить матч `reason = "time"`, `winner_role` по большему `score`, при равенстве `null` (ничья). Ответ после дедлайна отклоняется (`match_over`/`time`): в `apply_move` сначала вызывается `update_timers`; очков не приносит, `record_attempt` не пишется.
- Ход (`apply_move(role, puzzle_id, uci, now)`):
  1. `phase == "playing"`, иначе `error(match_over/waiting_opponent)`; игрок не `finished`; `puzzle_id == current_puzzle["id"]`, иначе `error(409, stale_puzzle)`.
  2. Разобрать `chess.Move.from_uci(uci)` и проверить легальность на копии `board` (`trial.push_uci(uci)`); `uci` и токены линии решения приводятся к нижнему регистру (сравнение ходов регистронезависимо). `ValueError`/нелегальный ход → `error(422, illegal_move)`, **попытка не расходуется**, запись не пишется (как `arena.py:201-204`: синтаксически/шахматно недопустимый ход — 422, а не «неверное решение»).
  3. Линия `line = [token.lower() for token in puzzle["moves"].split()]`. Ожидаемый ход игрока — `line[2 * player_plies]`. Если ход не совпал с ожидаемым и `trial.is_checkmate()` ложно → **промах**: `correct = False`, задача завершается (0 очков, `results.append(False)`, `index += 1`), `AttemptRecord(correct=False)`.
  4. Если ход совпал (или не совпал, но поставил мат — как в `arena.py:205-209`): если `trial.is_checkmate()` — **решено** (`correct = True`). Иначе, если существует ответный ход `2*player_plies + 1 < len(line)`, сервер сам играет `line[2*player_plies + 1]` на `board`, `reply = этот UCI`. Если после этого есть ещё ход игрока (`2*(player_plies + 1) < len(line)`) — это **промежуточный** ход: `player_plies += 1`, сохранить `board`, вернуть `move_accepted` (с `reply` и новым `puzzle.fen`), без `record_attempt` и без смены задачи. Иначе (линия закончилась или мат) — **решено**: `correct = True`, `AttemptRecord(correct=True)`, `score += 1`, `results.append(True)`, `index += 1`.
  5. При завершении задачи сбросить `board`/`player_plies` и инициализировать следующую задачу из `series_puzzles[index]` (стартовый `fen`), если `index < 10`; если `index == 10` — `finished = True`.
  6. После любого оценённого ответа: `AttemptRecord` уходит в `_save_attempts` (ровно один на попытку, `step=1`, `hint_used=false`); `answer_result` обоим. Если после ответа оба игрока `finished` — досрочно завершить матч `reason = "series_complete"`, победитель по очкам, при равенстве ничья (FR-13), без ожидания дедлайна. Если один `finished`, второй продолжает — ждём до дедлайна. Неотвеченные при истечении времени задачи не пишутся (FR-19).
- Ошибка = 0 очков и переход к следующей: одна попытка на задачу; после промаха дальнейшие ходы по этой задаче получают `stale_puzzle` 409 (задача уже сменилась).

**Формат B — пенальти по очереди:**

- `round_number` с 1; `regular_rounds = 5`; `first_mover = "host" if round_number % 2 == 1 else "guest"` (чередование продолжается и в sudden death: раунд 6 — гость, 7 — хост, …). В раунде два хода: сначала `first_mover`, затем другой (`round.turn_role`); каждый получает **свежую** попытку с одним и тем же `puzzle` (общая задача раунда, стартовый `fen`). `round.outcomes: {"host": bool|None, "guest": bool|None}`; `round.history` — завершённые раунды `{round, sudden_death, host, guest}`.
- Попытка (`PenaltyAttempt`): `role`, приватно `board = chess.Board(puzzle["fen"])`, `player_plies = 0`, `started_at`, `deadline = started_at + 60`. Одна попытка на ход: неверный ход или таймаут завершают попытку промахом; повторные ходы после завершения — `stale_puzzle`/`not_your_turn`. Ход проверяется той же функцией разбора линии, что в A (см. шаги 2–4 выше), только вместо серии — одна задача; промежуточный верный ход шлёт `move_accepted` **только ходящему** (ожидающий не получает ни хода, ни `reply`, ни `fen`). Завершение попытки: `solved` → `scores[role] += 1`, `outcomes[role] = True`, `AttemptRecord(correct=True)`; `wrong_move` → `outcomes[role] = False`, `AttemptRecord(correct=False)`; `timeout` (в `update_timers`, когда `now >= deadline`) → `outcomes[role] = False`, `AttemptRecord(correct=False)` (FR-19: таймаут пишется как неверная попытка).
- Переходы после завершения попытки:
  - завершился первый ход раунда → `answer_result` обоим; `round.turn_role` = второй игрок; создать ему свежую попытку (`deadline = now + 60`); `turn_started` обоим (первому `puzzle: null`, второму — задача); `active_role` в снимке = второй.
  - завершился второй ход раунда → `answer_result` обоим; дописать раунд в `history`; `round_finished` обоим. Далее:
    - если `round_number >= 5` и `scores.host != scores.guest` → `game_over`: `winner_role` по большему счёту, `reason = "rounds"` если `round_number == 5`, иначе `"sudden_death"` (после 5 при равенстве раунд 6+ — sudden death; выход из равенства возможен только если один решил, другой промахнулся);
    - иначе (раунд < 5, либо >= 5 и счёт равен — sudden death продолжается) → попытаться выбрать новую задачу для `round_number + 1` из ещё не использованных (`used_puzzle_ids`, валидные, с `moves`); если не осталось ни одной валидной неиспользованной задачи — `game_over` с ничьей `winner_role = null`, `reason = "puzzles_exhausted"`; иначе `round_number += 1`, сбросить `outcomes`, выбрать задачу, создать попытку первому (`first_mover` по чётности), `round_started` обоим.
  - При равенстве после 5 раундов обе одинаковые попытки (оба решили / оба промахнулись) в sudden death оставляют счёт равным → следующий раунд; один решил, другой промахнулся → счёт разный → победа решившего. Это ровно FR-16.
- Глобального таймера матча в B нет; есть только 60-секундный таймер активной попытки. Таймаут обрабатывается лениво в `update_timers(now)` (из 1-секундного цикла любого подключённого сокета этой комнаты, из `sync`/действий и при реконнекте), поэтому матч корректен и при отключённом игроке.
- Явная сдача `resign` в `playing` (в любой момент, даже когда ходит соперник) завершает матч победой соперника, `reason = "resignation"`, `by_user_id`. В `waiting`/`over` — `error`.
- Снимок ожидающего в B: `round.active_role` = соперник, `attempt_remaining` и `attempt_running` заполнены (клиент показывает таймер соперника), но `puzzle = null`; никакие ходы/позиция не передаются.

### 6. Подбор задач

**Валидация и уникальность.** Кандидаты — задачи, для которых `_is_puzzle_valid(p)` истинно (переиспользуем `backend/api_gateway/routes/learning.py:1310-1337`, ленивый импорт внутри `valid_puzzles()`, чтобы не плодить копию проверки) и `str(p.get("moves", "")).strip()` непусто. `id` приводится к строке; уникальность в комнате по `id` (`used`/`used_puzzle_ids`). Выбор случайный серверный (`secrets.choice` из пула, как `arena.py:52`), поэтому последовательность нельзя предсказать заранее; в комнате она фиксируется один раз (одинакова для обоих и при реконнекте).

**Формат A (`build_series(puzzles)`):** для `i = 0…9`: `target = 800 + i * 100` (800, 900, …, 1700), окно `abs(int(p["rating"]) - target) <= 150`; из пула неиспользованных валидных задач случайно выбрать одну. Если окно пусто (например, маленькая тестовая база), деградация: выбрать случайную из неиспользованных валидных задач с минимальным `abs(rating - target)` (тай-брейк по `id`), чтобы не ломать комнату; если валидных неиспользованных задач вообще меньше 10 — создание комнаты падает 503 «Недостаточно задач для дуэли». Собранные 10 задач **сортировать по возрастанию `rating`** (ключ `(int(rating), str(id))`), чтобы сложность не убывала (FR-9). Результат — список полных словарей; в снимок попадают только `id`, `fen`, `rating`, `themes` текущей.

**Формат B (конкретика сложности):**

- `pair_avg = среднее(elo игроков, у которых elo не None)`, если оба `None` — `1200`.
- `base = clamp(round(pair_avg / 100) * 100, 800, 1700)` (округление к ближайшей сотне, зажим в рабочий диапазон A).
- Для раунда `n` (1-based, включая sudden death): `target = min(1700, base + (n - 1) * 100)` — рост как в A на +100 за раунд, с потолком 1700. То есть раунды 1–5: `base…min(1700, base+400)`; sudden death продолжает 1700 при потолке.
- Пул: валидные, с `moves`, `id` не в `used_puzzle_ids`, `abs(rating - target) <= 150`. Если пусто — расширить окно до ±300; если всё ещё пусто — выбрать случайную из неиспользованных валидных с минимальным `abs(rating - target)`; если неиспользованных валидных нет вовсе — `None` (в формате B это ничья `puzzles_exhausted` при переходе к следующему раунду; для раунда 1 при создании/старте — 503 «Недостаточно задач для дуэли» при создании комнаты, если в базе нет ни одной валидной задачи).
- Задача раунда выбирается один раз в начале раунда и используется обоими игроками по очереди с чистого `fen`; `id` сразу добавляется в `used_puzzle_ids`, поэтому в sudden death повторов нет.

### 7. Очистка, лимиты, защита, реконнект, реванш

- **Cleanup/TTL** (как `pvp.py:263-273`): `last_activity_at` обновляется на подключении/отключении/сообщениях/отмене/реванше; TTL 900 с для `phase == "over"`, 1800 с для `waiting`/`playing`, удаление только если ни у одного игрока нет активного сокета. Вызывается в `create`, `quick`, `list_open`, `join`, в 1-секундном таймауте WS-цикла и в `finally` WS. Список открытых/подбор дополнительно отсекает комнаты старше 30 минут (только `waiting`, как `pvp.py:289-291,313`).
- **Лимит:** `MAX_ROOMS = 5000`, при превышении — 503 «Слишком много игр» (как `arena.py:101-102`). Реванш проверяет лимит до создания новой комнаты; при отказе — `error(status=503)` инициатору, старая комната не меняется.
- **Третий игрок:** REST `join` → 409; WS → `error`/закрытие 4403 «Комната уже занята»; `GET` чужой комнаты → 404. После завершения комнаты новый игрок получает 409, участник может переподключиться и увидеть итог; повторно начать матч в завершённой комнате нельзя (`list_open`/`quick` её игнорируют).
- **Реконнект:** сокет переподключается по тому же коду; `join` идемпотентен для участника; при подключении сервер присылает актуальный `state` (после применения таймеров). Замена сокета той же вкладки/аккаунта закрывает старый с 4409 (как `pvp.py:181-186`). Закрытие вкладки/обрыв не сдаёт матч: таймеры идут, место сохраняется (FR-21). Сдача — только явное `resign`; отмена ожидания — `DELETE` хостом.
- **Реванш:** только при `phase == "over"`, оба места заняты, `rematch_id is None`, инициатор не может предлагать дважды; предложение хранится в `rematch_offered_by`; `rematch_decline` — только другим игроком; `rematch_cancel` — только автором предложения. При принятии (второй `rematch` от другого игрока): создать **новую комнату** с новым 5-значным кодом, тем же форматом, игроками, поменянными ролями (`новый host = старый guest`, `новый guest = старый host`), `matchmaking=False`, `requires_acceptance=True`, свежей серией/пулом задач; `old.rematch_id = new_code`, `old.rematch_offered_by = None`; обоим событие `rematch` с `game_id` новой комнаты (клиенты открывают её по `#duel/<new_code>`, как PvP `PvpPage.jsx:183-186`). Новая комната стартует, когда оба подключились по WS. Если один из игроков ушёл, старая комната живёт до TTL.
- **Безопасность:** сервер — единственный источник счёта/таймеров/переходов; поля `score`, `now`, `revision` от клиента игнорируются; `move` всегда идентифицирует игрока по токену/token-сессии, а не по телу; `puzzle_id` проверяется; для B ход принимается только от `round.active_role`; снимки персонализированы; решения (`moves`) не сериализуются нигде. Хинт-эндпоинта нет.
- **БД:** дуэль не пишет `games`, `game_moves`, `rating_history`, не меняет `users.elo`, `gigacoins`, `puzzle_streak`, не вызывает `record_pvp_game`/`_save_finished_room` и не трогает достижения/квесты. Единственная запись — `PuzzleAttempt` через `record_attempt(step=1, hint_used=False)` на каждый оценённый ответ (A: верно/неверно; B: верно/неверно/таймаут). `record_attempt` не меняет streak/монеты (`puzzle_review.py:56-76`), поэтому FR-19 выполняется автоматически; `parent-report` учитывает `puzzle_attempts` (как в `tests/routes/test_wave_complete.py:119`).

### 8. Фронтенд: URL, подрежимы, компоненты, поведение

**URL и состояние подрежима:**

- `/play?mode=human` без параметра `duel` — активна «Партия» (шахматный PvP, текущее поведение и все существующие ссылки `#pvp/<код>` сохраняются).
- `/play?mode=human&duel=series` или `&duel=penalty` — активна вкладка «Дуэль задач» с выбранным форматом; формат по умолчанию — `series` (A). При переключении вкладок/формата URL обновляется через `navigate(..., {replace: true})`; после `page.reload()` подрежим/формат восстанавливаются из query.
- Комната дуэли в URL: `/play?mode=human&duel=<format>#duel/<CODE>` (как в прототипе `prototype README:78`). Хэш `#pvp/<CODE>` — только для шахматной комнаты; хэши не смешиваются. Ссылка-приглашение и QR кодируют полный URL дуэли. При входе в лобби дуэли хэш сбрасывается; при возврате в «Партию» удаляется `duel` и восстанавливается последний `#pvp/<CODE>` (или пусто → ровно `/play?mode=human`, что требуется существующим e2e `frontend/e2e/pvp.spec.js:251-253`).
- Верхний `PlayModeSwitcher` не меняется: ровно три пункта (`PlayModeSwitcher.jsx:105-139`); `selectMode` уже сохраняет search/hash при смене режима (`PlayModeSwitcher.jsx:88-99`), поэтому при переходе «С человеком → С роботом → С человеком» URL дуэли и её состояние не теряются. При переключении вкладок «Партия ↔ Дуэль задач» серверные действия отмены/сдачи не отправляются, сокеты не переподключаются.

**Компоненты и файлы:**

- `frontend/src/components/PvpPage.jsx` — становится оболочкой страницы `human`: `main.pvp-page.pvp-page--unified` с `.pvp-topline` (`.pvp-heading` + `PlayModeSwitcher`) и двумя **одновременно смонтированными** детьми, переключаемыми через `display: none` + `inert` + `aria-hidden` (как keep-alive в `app.jsx:685-710`), чтобы сохранять комнату, доску и WS при переключении вкладок:
  - `frontend/src/components/PvpParty.jsx` — вынесенное текущее содержимое шахматной части `PvpPage.jsx` (лобби `PvpLobby`, `PvpRooms`, доска, `PvpResult`, существующие классы `.pvp-layout/.pvp-board-card/.pvp-panel/.pvp-player-bar/...` и логика `openRoom/resetToLobby` сохраняются дословно; пропсы `{user, onRegister, active, onRoomCodeChange}`). `PvpLobby`, `PvpRooms`, `PvpResult`, `pvpApi.js`, `PvpPage.css`, `PvpPlay.css`, `PvpRooms.css` для шахмат **не меняем** по смыслу; для дуэли их не переиспользуем (другие данные/структура/семантика, а `PvpResult` — оверлей-медаль поверх доски, а не карточка V2).
  - `frontend/src/components/PuzzleDuelPage.jsx` — подрежим «Дуэль задач»: парсинг `#duel/<code>` и `duel=<format>`, приглашение/гость, `join` + WS-подключение, выбор экрана (лобби / ожидание / игра / итог), ошибки/реконнект, синхронизация хэша/формата с оболочкой через `onRoomCodeChange`. При любом изменении кода комнаты (создание/вход/`room_closed`/реванш, в т.ч. случившиеся пока вкладка «Дуэль задач» неактивна) `PuzzleDuelPage` сообщает оболочке актуальный хэш `#duel/<code>` (или `""` в лобби), а `PvpPage` хранит его в `duelHashRef` и восстанавливает при возврате на вкладку — поэтому возврат не делает повторный `join` старых комнат. Ошибка WS `error` после уже завершённого матча (в `data.phase === "over"` или есть `result`) на экране итога не показывается.
  - `frontend/src/components/PuzzleDuelLobby.jsx` — V2-визард: шаг 1 карточки форматов A/B с правилами (по умолчанию A, явный выбор), шаг 2 «Создать комнату» / «Войти по коду» (5 знаков, кнопка активна после 5; можно вставить ссылку-приглашение — нормализация `normalizeDuelCode` из `duelRoute.js`) / «Быстрый подбор», шаг 3 список открытых комнат выбранного формата с опросом раз в 5 с (шаблон `PvpRooms.jsx:6,21-43`; гостю запросы не делать, показывать приглашение войти), гостевая заглушка с кнопками `onRegister`.
  - `frontend/src/components/PuzzleDuelWaiting.jsx` — карточка ожидания V2: места игроков, код в пяти ячейках, QR (`QRCodeSVG` из `qrcode.react`, как `PvpPage.jsx:521`), ссылка, кнопки копирования кода/ссылки, статус ожидания/подбора, «Отменить комнату» (DELETE). Выход хоста из ожидания через «Выйти в лобби» также отменяет комнату (DELETE), а не оставляет её висеть.
  - `frontend/src/components/PuzzleDuelGame.jsx` — сцена V2: HUD «игрок — таймер — игрок»; A: доска, мета задачи (номер/рейтинг/тема), дорожки-гонки из 10 клеток по `players.*.results/index`; B: доска, плашка «Ваш ход / Ход соперника», оверлей-заглушка на доске, когда `puzzle == null` (позиция скрыта), лента пенальти из `round.history`/`round.outcomes`; кнопка «Сдаться» (`resign`); таймеры — локальный отсчёт от серверного `remaining`/`attempt_remaining`. Доска — `Chessboard` из `react-chessboard` + `chess.js` по образцу `PvpPage.jsx:24-53,365-387,469-483`: ориентация по стороне хода из `fen`, разрешение ходов только при своём активном `puzzle` и открытом WS, отправка одного UCI (`from+to+promotion`) через `move`, блокировка ввода до ответа сервера (серверный `fen` авторитетен; локально линия решения не вычисляется).
  - `frontend/src/components/PuzzleDuelResult.jsx` — карточка итога V2 с `role="status"` и заголовком Победа/Поражение/Ничья, счётом, причиной (`series_complete`/`time`/`resignation`/`rounds`/`sudden_death`/`puzzles_exhausted`), разбором (A — 10 плиток по `results`, B — лента `history`), кнопками: «Реванш» (состояния: предложить / «Ждём ответа…» + «Отменить» / входящее «Принять» + «Отклонить»), «Новая дуэль» (возврат в лобби дуэли, хэш очищается, комната не переоткрывается) и «Выйти» (переключение на вкладку «Партия»).
  - `frontend/src/duelApi.js` — REST-обёртки через `requestPvpApi` (`api.js:28-35`, наследует refresh/ошибки) и `connectDuelRoom(code, onMessage, onError)` с WS `/ws/pvp/puzzle-duels/<code>` и subprotocol `["gigachess", "access.<token>"]` (токен только в subprotocol, как `pvpApi.js:10-20`; `getAccessToken` из `api.js:14-16`).
  - `frontend/src/duelRoute.js` — чистые функции для URL/формата/подписей/таймеров/нормализации кода (`normalizeDuelCode`, принимает код или ссылку-приглашение и выделяет 5 знаков) (тестируются `node --test`, как `routeKeepAlive.js`).
  - `frontend/src/components/PuzzleDuel.css` — стили V2 «Арена-сцена»: центрированная колонка ≤ ~920 px, HUD, карточки форматов, шаги, код/QR, дорожки, лента пенальти, карточка итога, адаптив `<760px` без горизонтального скролла; тёмные поверхности в палитре PvP (`PvpPage.css`/`theme.css`), чтобы не конфликтовать с общей подложкой `.pvp-page` и существующими e2e; при желании — тематические токены под `:root[data-theme]`.

**Заголовок и вкладки (совместимость с существующими тестами):**

- В `.pvp-heading` — заголовок `<h1>` и underline-вкладки «Партия» / «Дуэль задач» (`role="tablist"`, кнопки `role="tab"` + `aria-selected` + `aria-controls`, панели `role="tabpanel"`, roving `tabIndex` 0/-1; клавиатурная навигация стрелками ArrowLeft/ArrowRight по кругу, Home/End с переводом фокуса на выбранную вкладку; видимый `:focus-visible`; на узком экране вкладки переносятся под заголовок). Текст заголовка: «Партия с другом» в шахматном подрежиме, «Дуэль задач» в дуэли (FR-3).
- **Критично для старых тестов:** `frontend/e2e/pvp.spec.js:60-66` требует, чтобы `h1` был строго по центру страницы и `PlayModeSwitcher` находился ниже заголовка. Поэтому строку заголовка сделать трёхколоночной сеткой (`1fr auto 1fr`: пустой левый слот, `h1` в центре, вкладки прижаты вправо в той же строке; на `<760px` — заголовок по центру, вкладки строкой ниже по центру) и **не менять порядок** `.pvp-heading` → `PlayModeSwitcher` в `.pvp-topline`. Высоту шапки на desktop держать в пределах текущей строки заголовка, чтобы лобби PvP по-прежнему помещалось в экран (проверка `documentHeight <= viewportHeight` в `pvp.spec.js:76-86`).

**Гость, 403/4401, реконнект, приглашение:**

- Гость (`user == null`): вкладка «Дуэль задач» показывает правила, карточки форматов и лобби-витрину, но действия недоступны и ведут в `onRegister` (форма входа/регистрации из `app.jsx`); сетевые запросы лобби/комнаты при `!user` не выполняются (иначе общий перехватчик 401 в `api.js` ведёт себя как истёкшая сессия — см. комментарий `PvpRooms.jsx:22-24`). Ссылка-приглашение у гостя открывает нужную вкладку/формат и сохраняет URL; после входа `user` меняется, `PvpPage` перемонтируется по `key={playOwnerKey(user)}` (`app.jsx:707`), эффект видит `#duel/<code>` и выполняет `join` + WS (возврат в комнату, FR-6). Для гостя показывать предложение войти с сохранением ссылки.
- Ошибки закрытия WS: 4401 — «Сессия завершена. Войдите в аккаунт и подключитесь снова.» / причина из `event.reason` (в т.ч. «Нужно согласие родителя»); 4404 — «Комната не найдена»; 4403 — «Комната уже занята»; 4409 — «Дуэль открыта в другой вкладке»; прочие — «Соединение прервано» с кнопкой «Подключиться снова», вызывающей повторный `join` + WS (как `PvpPage.jsx:198-213,573`). REST 403 restricted показывать текстом ошибки сервера; матч не запускается.
- При подключении к комнате по коду/ссылке/списку/после реванша: `join` REST → применить снимок → открыть WS → применять события; при ошибке 404/409 — сообщение и возврат в лобби/формат.

### 9. Что НЕ делаем (границы)

- Нет рейтинга/ELO, истории матчей, записей в `games`/`game_moves`/`rating_history`, GigaCoin, достижений, квестов, изменения `puzzle_streak`; нет сохранения результатов в БД и новых миграций/таблиц.
- Нет подсказок в дуэли, чата, зрителей, турнирной сетки, матчмейкинга по ELO (быстрый подбор случайный, только внутри формата), гостевого участия, мультиворкерного/внешнего хранилища.
- Не меняем `BandTournament` и `/play?mode=tournament`, `PvpManager`/`PvpRoom` и шахматное поведение PvP, страницу `/arena`, rush «Три минуты» и старую дуэль `/api/pvp/puzzle-duel`, ссылку «На время или с другом» с `/puzzles`, правила/базу задач и `adaptive_logic.py`, эндпоинты `learning.py` (кроме безопасного выделения auth-хелпера в `ws_auth.py` с сохранением обёртки).
- Не добавляем новый пункт в `PlayModeSwitcher`; не переиспользуем `PvpResult`/`PvpLobby`/`PvpRooms` для дуэли; не добавляем polling для хода/раундов дуэли (опрос только списка открытых комнат лобби раз в 5 с, как в PvP).

### Последствия

**Проще:** дуэль изолирована в своём менеджере и роутере — старые PvP/arena тесты не затрагиваются; единый формат задач и `record_attempt`; протокол WS персонализирован и расширяем; фронт сохраняет шахматную комнату и WS при переключении вкладок за счёт уже существующего подхода keep-alive.

**Дороже/риски:** появляется второй WS-протокол и вторая копия логики цикла/авторизации; `record_attempt` вызывается из WS-цикла (нужен аккуратный commit до рассылки); тёмная тема дуэли наследует PvP-поверхности (светлая полноценная палитра прототипа сознательно не берётся в этой итерации — можно переключить токенами позже); ручные комнаты приватны (в списке/подборе только quick-комнаты) — если продукт захочет показывать ручные столы в лобби, это отдельное изменение флага `matchmaking`.

**Известные компромиссы и принятый долг:**

- **Единый `puzzle_duel_manager.lock` удерживается на время `_save_attempts` (запись `PuzzleAttempt` в БД) и отправки по сокетам** — осознанный компромисс ради простоты и паритета с `routes/pvp.py`; менеджер рассчитан на один воркер (NFR-5). Вынос сохранения/рассылки за лок с очередью per-room — отдельная задача, не блокирует текущую реализацию.
- Закрытая находка ревью: `puzzle_id` убран из события `answer_result` (не утекает ожидающему в B/отстающему в A); id задачи остаётся только в `move_accepted` (только актёр) и в `data.puzzle` у игрока, которому задача положена.
- Повторный ответ в WS — событие `error` со `status: 409` (`stale_puzzle`), а не HTTP 409 из текста FR-11; это следствие фиксированного выбора WS-транспорта.
- `REST join` занимает место и может запустить таймер до фактического открытия WS гостем (обычно задержка миллисекунды); если хост офлайн, комната с занятым местом всё равно стартует по правилу FR-8; при необходимости позже можно требовать оба сокета для старта.
- `_is_puzzle_valid` импортируется из роутера `learning.py` лениво; если появится желание убрать связь route→route, вынести в `backend/services/puzzle_validation.py` (поведение `learning.py` не менять).
- Светлая тема V2 vs тёмные панели PvP — оставлено как в PvP; при желании отдельная настройка токенов.
- Судьба старой дуэли `/api/pvp/puzzle-duel` после стабилизации (скрыть/редирект) — вне этой задачи, сейчас оставляем работать.
- Малый запас задач в тестовых базах: fallback выбора вне окна ±150 описан выше; в реальной базе 421–725 задач на окно, fallback не должен срабатывать.

## Альтернативы

- **Расширять `PvpManager`/`PvpRoom` или `arena.Match`.** Отклонено: разные жизненные циклы (нет шахматных часов/цветов/сдачи/ничьей по соглашению, другой протокол и персонализированные B-снимки), риск регрессии существующих PvP/arena тестов и смешение кодов/матчмейкинга. Новая пара `services/puzzle_duel.py` + `routes/puzzle_duel.py` дешевле в поддержке.
- **Новые пути под `/api/pvp/puzzle-duel/...` (в единственном числе).** Отклонено из-за коллизии с `arena.DUEL` (`arena.py:23,123-155`), в т.ч. перехвата `GET /{code}` для `rooms`. Берём `/api/pvp/puzzle-duels/...`.
- **Polling как в старой дуэли (`Arena.jsx:72-100`).** Отклонено: NFR-1 требует реального времени, решения не должны храниться/отдаваться клиенту, нужна серверная проверка и таймеры; WS по образцу PvP уже есть и проверен тестами (`tests/test_pvp_routes.py`).
- **Общий снимок для обоих в B с скрытием на клиенте.** Отклонено: ожидающий не должен получать `fen`/`id`/ходы (FR-14, NFR-2). Сервер строит снимок per-viewer; это единственный безопасный вариант.
- **Хранить дуэли в БД/через существующий `record_pvp_game`.** Отклонено: решение «для удовольствия», in-memory, без рейтинга/истории (FR-18, NFR-5), иначе нужны миграции/очистка и меняется профиль.
- **Переиспользовать `PvpResult`/`PvpLobby`/`PvpRooms` для дуэли.** Отклонено: `PvpResult` — оверлей-медаль с шахматными причинами, `PvpLobby` заточен под цвет/контроль времени, `PvpRooms` — под `/api/pvp/*`; V2 требует отдельную «сцену» и карточку итога. Общие у них только `QRCodeSVG`, стилевые токены и паттерн опроса/WS.
- **Ставить вкладки в шапку как в прототипе (заголовок слева, вкладки справа) или менять порядок с `PlayModeSwitcher`.** Отклонено: ломает существующие e2e PvP (`pvp.spec.js:60-66`, заголовок должен быть по центру, переключатель — ниже). Компромисс: `h1` по центру, вкладки в той же строке справа; на мобильном — под заголовком.

## План реализации по шагам

1. **Auth-хелпер:** вынести `authenticate_socket` в `backend/api_gateway/ws_auth.py`; в `pvp.py` оставить обёртку `_authenticate_socket`; прогнать `tests/test_pvp_routes.py`.
2. **Движок (`backend/services/puzzle_duel.py`):** датаклассы, менеджер, коды, cleanup/лимит, `build_series`, `pick_penalty_puzzle`, A/B состояния, таймеры, снимки, обработка move/resign/rematch; юнит-тесты с управляемым `now`.
3. **REST + WS (`backend/api_gateway/routes/puzzle_duel.py`, `app.py`):** эндпоинты из §2, WS из §3–4, персонализированная рассылка, `_save_attempts`, подключение роутера; route/WS-тесты с временной SQLite и патчем `state.puzzle_base`.
4. **Фронт-каркас:** `duelApi.js`, `duelRoute.js`, оболочка `PvpPage.jsx` + вынос `PvpParty.jsx`, вкладки/URL/keep-alive; `node --test`; сразу прогнать `pvp.spec.js` и старые e2e на регресс геометрии/поведения.
5. **Лобби и ожидание дуэли:** `PuzzleDuelLobby.jsx`, `PuzzleDuelWaiting.jsx`, `PuzzleDuelPage.jsx` (создать/код/quick/список/QR/копирование/гость/приглашение/отмена), `PuzzleDuel.css`.
6. **Игра A:** `PuzzleDuelGame.jsx` (HUD, таймер, доска, дорожки, отправка ходов, `answer_result`, `game_over`, сдача, реконнект).
7. **Игра B:** тот же компонент/ветка B (скрытая доска ожидающего, `round`/`turn_started`, лента пенальти, таймер попытки, sudden death).
8. **Итог и реванш:** `PuzzleDuelResult.jsx` (A/B разбор, причины, `role=status`, реванш offer/cancel/decline/accept с переходом в новую комнату, «Новая дуэль», «Выйти»).
9. **E2E и адаптив:** `frontend/e2e/puzzle-duel.spec.js` на desktop/mobile, клавиатура/aria, отсутствие горизонтального скролла, гость/после входа, разрыв/реконнект, 4401; прогон `pvp.spec.js`/`arena.spec.js`.
10. **Регресс и ручная проверка:** `pytest` (новые + `test_pvp_*`, `test_pvp_lobby`, `test_wave_complete`), `ruff` по изменённым Python-файлам, `cd frontend && npm test && npm run build`, Playwright; вручную `/arena` (rush + старая дуэль) и `/play?mode=tournament`.

## План тестирования

**Backend unit (`tests/test_puzzle_duel_service.py`, без БД и FastAPI):**

- `build_series`: 10 уникальных валидных задач с непустыми `moves`, рейтинги не убывают, невалидные задачи (например, мат против решающего/пустые `moves`) исключены, fallback/недостаточно задач; `pick_penalty_puzzle`: формула Elo (зажим 800…1700, округление до 100, +100 за раунд, потолок 1700), фильтр `used_puzzle_ids`, окно ±150 и расширение, исчерпание → `None`.
- A: старт не раньше второго места, `deadline = started + 600`; промежуточный ход с авто-ответом не пишет попытку; верный ответ +1 и следующий `puzzle`; неверный легальный ход = 0 и следующий; нелегальный ход — ошибка без расхода; повторная задача — `stale_puzzle`/409; оба прошли 10 — `series_complete` досрочно; один прошёл — ждём второго/дедлайн; истечение времени — `time` и отказ хода; сдача — победа соперника; неотвеченные не пишутся; одинаковые `id` серии.
- B: `first_mover` host/guest по нечётности 1..6+; снимок ожидающего `puzzle is None`, у активного нет `moves`; промежуточный `move_accepted` только активному; верный/промах/таймаут (в т.ч. `AttemptRecord(correct=False)` на таймауте); оба хода раунда, `round_finished`; 5 раундов разный счёт → `rounds`; равенство → раунд 6 с новой задачей; SD: один решил/другой промахнулся → `sudden_death`, оба решили/оба промахнулись → следующий; исчерпание → ничья `puzzles_exhausted`; сдача в любой момент.
- Менеджер: код 5 знаков из алфавита и уникальность; `claim` только один гость; `quick` только свой формат/не своя комната/только `matchmaking`; `list_open` не показывает ручные/другие форматы/старые >30 мин/завершённые; cleanup TTL 900/1800 только без сокетов; лимит 5000; рематч: предложение/отмена/отклонение/принятие, новая комната, смена ролей, `requires_acceptance`, свежая серия.

**Backend routes/WS (`tests/routes/test_puzzle_duel.py`):** по образцу `tests/test_pvp_routes.py`/`tests/routes/test_wave_complete.py` (FastAPI + `include_router`, override `get_current_user` для пользователя, monkeypatch `_authenticate_socket`, `state.puzzle_base` из валидных задач на `chess.STARTING_FEN`, временная SQLite через `Base.metadata.create_all` и `get_db_session`/`_save_attempts`; для parent-report можно подключить `progress.router`).

- Доступ: гость → 401 для create/lobby/quick/join/get/delete; restricted → 403 «Нужно согласие родителя»; WS с отвергнутой авторизацией → close 4401 (в т.ч. причина из `_authenticate_socket`).
- REST: форматы/валидация 422; создание/код 5 знаков; join вторым; третий join → 409; чужая/несуществующая → 404; delete хостом в ожидании → 204, не хостом/после старта → 403; quick создаёт/присоединяет только тот же формат; `/api/pvp/lobby` не содержит комнат дуэли, лобби дуэли не содержит шахматных и другого формата; лимит/TTL менеджера.
- WS: подключение хоста `state` waiting; гость join+WS → `match_started` обоим, одинаковый формат/счёт/таймер (A); A ответы/авто-ответы/`answer_result` (без `puzzle_id`)/очередность/повтор `stale_puzzle`; истечение дедлайна через мутацию `series_deadline` и `sync`/сообщение → `game_over` reason `time`; B: у ожидающего в снимках ожидания (`state`/`match_started`/`round_started`/`turn_started` при `active_role` соперника) нет `puzzle` и `moves`, у активного `puzzle` без `moves`, в `answer_result` нет `puzzle_id`, а после попытки первого второй получает задачу в финальном снимке действия; таймаут попытки (мутировать `attempt.deadline` + `sync`/ожидание) → `answer_result reason=timeout` и `AttemptRecord(false)`; раунды/sudden death/исчерпание; `resign`; реванш offer/cancel/decline/accept (`rematch` с новым `game_id`, у обоих); реконнект заменяет сокет (старый закрывается 4409), разрыв не завершает матч, третий WS → закрытие 4403 до `update_timers`, нет комнаты → 4404; `sync`.
- БД/побочные эффекты: после оценённых ответов в `puzzle_attempts` есть записи (`correct`, `hint_used=0`), `parent-report` считает `puzzles_total`, при этом `users.elo`, `gigacoins`, `puzzle_streak`, таблицы `games`/`game_moves`/`rating_history` не изменились; `record_attempt` вызывается один раз на попытку; при таймауте A/неотвеченных записей нет.

**Frontend unit (`frontend/tests/duel_route.test.js`, `node --test`):** разбор/сбор URL `duel=series|penalty` + `#duel/CODE`, дефолт «Партия», переключение формата, формирование invite URL, форматирование таймеров/причин/счёта, чистая функция модели ленты B/дорожек A.

**Frontend E2E (`frontend/e2e/puzzle-duel.spec.js`, Playwright desktop+mobile, моки как в `pvp.spec.js:19-51` через `page.route`/`page.routeWebSocket`):**

- `/play?mode=human`: 3 кнопки верхнего переключателя, активна «С человеком»; заголовок «Партия с другом»; видны вкладки «Партия»/«Дуэль задач» (`role=tab`, `aria-selected`); переключение меняет заголовок и URL (`duel=series`), `page.reload()` сохраняет вкладку/формат; переключение не рвёт шахматный WS (счётчик соединений как в `pvp.spec.js:236-237`), созданная шахматная комната видна после возврата.
- Лобби дуэли: оба формата с правилами, по умолчанию A; выбор B отражается в запросе create/quick; создание показывает 5-значный код (5 ячеек), кнопки копирования, ссылку и QR, статус ожидания; вход по коду; список комнат с опросом; быстрый подбор; разные форматы не матчатся (API-мок на два запроса).
- Приглашение: ссылка `?mode=human&duel=series#duel/CODE` во втором контексте открывает нужную вкладку/формат/комнату; гость видит предложение входа, после входа эффект подключает к комнате; 4401/ошибка показывается, кнопка «Подключиться снова» переподключает.
- A: мок WS отдаёт `match_started` с задачей; клик фигура→поле шлёт `{action:"move",puzzle_id,move}`; приходит `answer_result`/`move_accepted`, обновляются счёт, дорожки, следующая задача/позиция; ошибка показывает сообщение; `game_over` открывает карточку итога с `role=status`, счётом, причиной и кнопками.
- B: снимок ожидающего без доски (оверлей «Ход соперника», `puzzle=null`), при `turn_started` доска открывается; ход отправляется; лента пенальти обновляется; sudden death отражается; таймер тикает локально; итог.
- Итог: «Реванш» — предложение/«Ждём ответа»/отмена, входящее — принять/отклонить, после `rematch` открывается новая комната/новый URL; «Новая дуэль» возвращает в лобби и очищает хэш; «Выйти» — на вкладку «Партия»; возврат не переоткрывает завершённую комнату.
- Адаптив/a11y: на desktop и mobile (`<760px`) `document.documentElement.scrollWidth <= clientWidth` на лобби/ожидании/игре/итоге; вкладки/форматы/поля доступны с клавиатуры и имеют подписи/видимый фокус; старые `pvp.spec.js` и `arena.spec.js` проходят без изменений ожиданий.

**Команды проверки:** `python -m pytest` (новые тесты + `tests/test_pvp_routes.py tests/test_pvp_service.py tests/routes/test_pvp_lobby.py tests/routes/test_wave_complete.py`), `ruff check` по изменённым Python-файлам; `cd frontend && npm test && npm run build`; `npx playwright test e2e/puzzle-duel.spec.js e2e/pvp.spec.js e2e/arena.spec.js`.
