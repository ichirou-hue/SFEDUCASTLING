# Ревью: режим «Дуэль задач» в PvP (форматы A и B)

Ветка: `feature/branches`, HEAD `167adb0` + незакоммиченные изменения рабочего дерева. Дата: 2026-12-24.

## Контекст правки

Реализация подрежима «Дуэль задач» в `/play?mode=human` по `docs/requirements/2026-12-23-play-hub-puzzle-duel.md` и `docs/adr/0001-puzzle-duel-in-pvp.md` (UI — variant-2).

- **Бэкенд:** новый in-memory движок `backend/services/puzzle_duel.py` (форматы A «серия» и B «пенальти», подбор задач, таймеры на переданном `time.monotonic()`, реванш, cleanup/TTL/лимит), новый роутер `backend/api_gateway/routes/puzzle_duel.py` (REST `/api/pvp/puzzle-duels/...`, WS `/ws/pvp/puzzle-duels/{code}`, персонализированные снимки, `record_attempt` в `puzzle_attempts`), вынесенная авторизация сокета `backend/api_gateway/ws_auth.py` (в `pvp.py` осталась обёртка `_authenticate_socket`), подключение роутера в `backend/app.py`. `arena.py`, `BandTournament`, шахматный `pvp.py`/`services/pvp.py` по смыслу не менялись.
- **Фронтенд:** `PvpPage.jsx` стал оболочкой с вкладками «Партия / Дуэль задач» и keep-alive для обеих панелей; шахматная часть вынесена в `PvpParty.jsx` (diff — только обёртка/пропсы `active`, `onRoomCodeChange`); новые `PuzzleDuelPage.jsx`, `PuzzleDuelLobby.jsx`, `PuzzleDuelWaiting.jsx`, `PuzzleDuelGame.jsx`, `PuzzleDuelResult.jsx`, `PuzzleDuel.css`, `duelRoute.js`, `duelApi.js`.
- **Тесты:** `tests/test_puzzle_duel_service.py`, `tests/routes/test_puzzle_duel.py`, `frontend/tests/duel_route.test.js`, `frontend/e2e/puzzle-duel.spec.js`.
- `frontend/dist/*` пересобран (старые ассеты удалены, новые добавлены) — как исходник не ревьюился.
- Артефакты требований/ADR/прототипа в дереве использованы как контекст.

Во время ревью (около 00:26) в рабочем дереве появились не входившие в срез файлы `tests/routes/test_puzzle_duel_qa.py` и `tests/test_puzzle_duel_service_qa.py` (похоже, от параллельного qa). Продакшен-код и файлы из среза с 00:18 не менялись; новые QA-файлы в разбор не входили (см. «Ограничения ревью»).

## Как проверялось

- Прочитаны требования, ADR и `prototypes/play-puzzle-duel/README.md`; сверено поведение с FR-1…FR-24, NFR-1…NFR-5 и разделами ADR 1–9.
- По коду прочитаны полностью все новые/изменённые файлы бэкенда и фронтенда; `git diff` по `pvp.py`, `app.py`, `PvpPage.jsx` и `diff` старого `PvpPage.jsx` с `PvpParty.jsx` (вынос шахматной логики не изменил поведение, кроме нужных пропсов/навигации).
- `.venv/bin/python -m pytest tests/test_puzzle_duel_service.py tests/routes/test_puzzle_duel.py tests/test_pvp_routes.py tests/test_pvp_service.py tests/test_pvp_history.py tests/routes/test_pvp_lobby.py tests/routes/test_wave_complete.py -q` — **72 passed**.
- `cd frontend && npm test` — **146 passed** (включая `duel_route.test.js`).
- `cd frontend && npx playwright test` (весь набор, desktop+mobile) — **226 passed**, в т.ч. `puzzle-duel.spec.js`, `pvp.spec.js`, `arena.spec.js`, `pages.spec.js`, `puzzlesLayout.spec.js`.
- Скриптовая проверка движка: события/снимки B с многоходовой задачей — у ожидающего `puzzle is None`, `move_accepted` уходит только ходящему, в сериализованных снимках нет `moves`/`fen` чужой задачи (кроме отдельной находки про `puzzle_id`).
- Браузерные проверки в Chromium (preview из `dist`): (а) клавиатурное переключение вкладок `role=tab`; (б) вставка ссылки-приглашения в поле кода лобби дуэли.
- Не запускался `ruff`: в `.venv` его нет (`No module named ruff`); проверены длины строк новых Python-файлов (≤120) и отсутствие явно неиспользуемых импортов.

## Находки

### 🔴 1. Ожидающий игрок в B (и отстающий в A) получает `puzzle_id` задачи, по которому находится публичное решение

`backend/services/puzzle_duel.py:446-449,493-496`; `backend/knowledge/puzzles.json` (id задач — публичные Lichess-id вида `00XNY`, `1mtZh`); таблица событий `answer_result` в `docs/adr/0001-puzzle-duel-in-pvp.md:107`.

Событие `answer_result` рассылается `("host", "guest")` с полем `puzzle_id`. Условия проявления:
- формат B: активный игрок завершил попытку (решение/промах/таймаут), ожидающий ещё не начинал свою; в его фрейме приходит `{"type": "answer_result", "puzzle_id": "...", "data": {"puzzle": null, ...}}` — до `turn_started`. ID публичной задачи (Lichess) можно открыть во внешней базе и узнать решение/линию до собственной попытки;
- формат A: при ответе игрока 1 событие с `puzzle_id` его задачи получает игрок 2, который может быть на более ранней задаче и заранее узнавать id/решения ещё не пройденных задач серии.

Это расходится с FR-14/FR-16 («в ожидании своего хода игрок не видит задачу и ходы соперника — защита от подсматривания») и духом NFR-2; ADR-таблица сама содержит `puzzle_id` в broadcast-событии, её тоже надо поправить. При этом `data.puzzle` у ожидающего действительно `null` и `moves`/`fen` не утекают.

Предложение: не передавать `puzzle_id` не-актору — фронтенд поле не читает (`frontend/src/components/PuzzleDuelPage.jsx:97-116` использует только `type` и `data`), можно вообще убрать `puzzle_id` из `answer_result` (оставить только актору, если нужен для отладки) или собирать поля события под каждого получателя. Инвариант для теста: у ожидающего в B до его `turn_started` ни в одном полученном фрейме нет `puzzle_id`, `fen`, `moves` и id задачи; для A — у соперника нет `puzzle_id` задачи, которую он ещё не получил.

### 🟡 1. Переключатель подрежимов «Партия / Дуэль задач» недоступен с клавиатуры

`frontend/src/components/PvpPage.jsx:65-90` (`tabIndex={!duelActive ? 0 : -1}` на строках 72/84, у `role="tablist"` нет `onKeyDown`).

Активная вкладка в порядке Tab, неактивная — `tabIndex=-1`, но стрелки/Home/End не обрабатываются, других способов сфокусировать неактивную вкладку нет. Проверено в Chromium: с фокусом на `#pvp-tab-party` `ArrowRight` не меняет фокус, `Tab` уводит на кнопку `PlayModeSwitcher`, `#pvp-tab-duel` с клавиатуры недостижим — перейти в новый режим без мыши нельзя. Нарушает FR-3 («переключатель подрежимов доступен с клавиатуры») и NFR-3.

Предложение: для `role="tablist"` реализовать roving tabindex + обработку `ArrowLeft`/`ArrowRight`/`Home`/`End` (перемещение фокуса и активация вкладки) либо сделать обе вкладки `tabIndex=0`; добавить e2e-тест на переключение с клавиатуры и видимый `:focus-visible`.

### 🟡 2. Вставка ссылки-приглашения в поле «Войти по коду» ломается из-за `maxLength={5}`

`frontend/src/components/PuzzleDuelLobby.jsx:124-133` (`maxLength={5}`, строка 131) и `:12-16` (`normalizeCode` рассчитывает разобрать `#DUEL/`).

`normalizeCode` умеет вырезать код из вставленной ссылки, но браузер обрезает ввод по `maxLength={5}` до вызова `onChange`. Проверено в Chromium: ввод/вставка `https://gigachess.ru/play?mode=human&duel=series#duel/ABC12` даёт значение `HTTPS`; кнопка «Войти по коду» активна (5 символов), отправка даёт 404 «Комната не найдена». В шахматном `PvpLobby.jsx:54-58` `maxLength` нет, и вставка ссылки работает (e2e `pvp.spec.js:268-269`).

Предложение: убрать `maxLength={5}` (или поднять до длины URL), оставив обрезку до 5 символов в `normalizeCode`; вынести `normalizeCode` в `duelRoute.js`, покрыть `node --test` (ссылка, код в нижнем регистре, мусор) и добавить e2e на вставку ссылки.

### 🟡 3. Подключение постороннего по WS может «съесть» отложенные события таймера, включая `game_over`

`backend/api_gateway/routes/puzzle_duel.py:255-265`.

В WS-обработчике `outcome = room.update_timers(now)` (строка 257) вызывается до проверки роли; для не-участника при заполненной комнате выполняется `close(4403)` и `return`, а `outcome` никуда не рассылается. Условия: таймер истёк между 1-секундными тиками, и в этот момент к комнате подключается третий игрок (или участник из другой вкладки — нет, у него роль есть; именно посторонний). Тогда `update_timers` уже мутирует комнату (завершает попытку B / заканчивает A по времени) и возвращает `game_over`/`answer_result`/`turn_started`, которые никто не получит; последующие тики `update_timers` вернут пусто. Подключённые игроки остаются на игровом экране с 0:00, пока кто-то не отправит действие (тогда `error` принесёт `data` с результатом) или не переподключится.

Предложение: сначала определить роль и закрыть 4403 без `update_timers`, либо при `role is None` всё же выполнить `_dispatch(room, outcome, now)` перед закрытием. Тест: выставить истёкший дедлайн, подключить третьего WS → оба участника получают `game_over`.

### 🟡 4. Теряется хэш дуэльной комнаты, если код сменился, пока вкладка «Дуэль задач» неактивна

`frontend/src/components/PvpPage.jsx:21-34,118-132`; `frontend/src/components/PuzzleDuelPage.jsx:113-116,149-158,171-186`.

`duelHashRef` в `PvpPage` обновляется только эффектом от `location.hash`, а `PuzzleDuelPage` при `active=false` не навигирует и не сообщает родителю актуальный код (в отличие от `PvpParty` с `onRoomCodeChange`). Сценарий: экран итога дуэли → «Выйти»/вкладка «Партия» → соперник принимает реванш → событие `rematch` в фоне открывает новую комнату (`openRoom`, WS подключается, `accepted` пополняется) → возврат на «Дуэль задач»: `switchTab` восстанавливает старый `#duel/OLD`, invite-эффект видит `connectedRoom.current !== OLD` и заново делает `join` старой комнаты, закрывая сокет новой. Если соперник к этому моменту подключился к комнате реванша, `maybe_start` видит в `accepted` обоих (мой id остался после подключения/отключения) и стартует матч без меня; я вижу старый результат и попадаю в идущий матч только по «К реваншу». Похожий эффект после `room_closed`/`resetToLobby` в фоне: при возврате на вкладку invite-эффект джойнит старую комнату и показывает ошибку 404.

Предложение: передать в `PuzzleDuelPage` колбэк `onRoomCodeChange` (как у `PvpParty`) и обновлять `duelHashRef` при каждом `openRoom`/`resetToLobby` независимо от `active`; дополнительно не выполнять invite-эффект, если `connectedRoom.current` уже указывает на открытую комнату (комнату в памяти не перетирать хэшем). E2e-тест: реванш, принятый, пока открыта вкладка «Партия», затем возврат на «Дуэль задач».

### 🟡 5. Глобальный лок менеджера удерживается на время записи в БД и отправки по сокетам

`backend/api_gateway/routes/puzzle_duel.py:78-94` (`_dispatch`), вызовы под локом `puzzle_duel_manager.lock`: `130-179` (create/lobby/quick), `184-217` (join/get), `255-351` (WS connect/loop/finally).

`_save_attempts` (открытие сессии, `record_attempt`, `commit`) и `await socket.send_json(...)` выполняются, пока удерживается единый лок менеджера. Медленная БД (по умолчанию в проекте SQLite с блокировками) или медленный/нечитающий сокет клиента блокирует все комнаты дуэли, а также `GET /lobby`, `/quick`, `/join`, `/rooms/{code}` и WS-тик у всех. В `routes/pvp.py:154-155,172,204` аналогично, но здесь легко развести: под локом собирать снимки/события/`AttemptRecord`, а сохранение и рассылку выполнять после выхода из лока (порядок событий сохраняется) или использовать лок на комнату. Инвариант теста: зависший `send_json`/БД в одной комнате не задерживает `GET /api/pvp/puzzle-duels/lobby` и ходы в другой.

### 🟡 6. Комната ищется вне лока менеджера (гонка с `DELETE`)

`backend/api_gateway/routes/puzzle_duel.py:247`.

`room = puzzle_duel_manager.rooms.get(code.upper())` выполняется до захвата `puzzle_duel_manager.lock`; между этим и входом в лок хост может удалить комнату через `DELETE` (лок бывает занят `_dispatch` с await). Тогда WS-обработчик работает с объектом, которого уже нет в `rooms`: не-участник займёт место и `maybe_start` запустит матч в «призрачной» комнате, невидимой менеджеру; `cleanup()` её не удалит (не в словаре), сокеты будут жить до отключения. В REST-эндпоинтах поиск уже внутри лока.

Предложение: перенести `rooms.get` внутрь лока (после проверки auth). Тест: `DELETE` комнаты в момент ожидания лока + WS-подключение → 4404, комната не создаётся заново.

### ⚪ 1. На экране итога может остаться alert «Матч уже завершён»

`backend/services/puzzle_duel.py:402-409,528-535`, `backend/api_gateway/routes/puzzle_duel.py:348-351`, `frontend/src/components/PuzzleDuelPage.jsx:344-351`.

Если в A дедлайн истёк между тиками, а игрок в тот же момент отправил ход/«Сдаться», сервер сначала рассылает `game_over` (клиент открывает итог), затем шлёт `error` с `code: match_over`; `CLEAR_ERROR_EVENTS` включает `game_over`, но не подавляет последующий `error`, поэтому под карточкой итога появляется красный alert. В B `error` (`not_your_turn`/`stale_puzzle`/`match_over`) приходит вместе с `answer_result`/`turn_started`; на экране игры он исчезнет на следующем событии, но на итоге останется.

Предложение: не отправлять `error`, если `update_timers` уже завершил матч (или на фронте не показывать ошибки при `room.result`/`phase === "over"`).

### ⚪ 2. «Выйти в лобби» из ожидания не закрывает комнату

`frontend/src/components/PuzzleDuelPage.jsx:318`, `frontend/src/components/PuzzleDuelWaiting.jsx:77`.

`onLeave` только сбрасывает локальное состояние и закрывает WS; комната живёт в менеджере до TTL (1800 с). Для комнаты быстрого подбора она до 30 минут остаётся в лобби и может быть занята вторым игроком, который начнёт матч с отсутствующим хостом. Это паритет с PvP (там «Вернуться в лобби» ведёт себя так же), т.е. не регрессия; но хост в ожидании мог бы вызывать `DELETE` при выходе (для реванш-комнаты — отдельное решение).

### ⚪ 3. Тавтологичное утверждение в тесте

`tests/routes/test_puzzle_duel.py:366`.

`assert "fen" not in json.dumps(started_guest["data"]["puzzle"])` при `puzzle is None` проверяет `"fen" not in "null"` и всегда истинно. Смысл уже покрыт строкой 365 (`puzzle is None`); лучше проверять `"fen" not in json.dumps(started_guest)` или сравнивать `data` целиком, иначе проверка создаёт ложное ощущение защиты.

### ⚪ 4. Сравнение хода с линией чувствительно к регистру `moves`

`backend/services/puzzle_duel.py:216-221,411`.

Отправленный `uci` приводится к нижнему регистру (`uci.strip().lower()`), а `expected` из `puzzle["moves"]` сравнивается как есть. В текущей базе ходы в нижнем регистре, но при появлении задач с верхним регистром в `moves` верный ход будет считаться ошибкой. Достаточно `expected.lower()` при сравнении и для `push_uci(reply)`.

## Пробелы в тестах

В ревьюируемом срезе (`tests/routes/test_puzzle_duel.py`, `tests/test_puzzle_duel_service.py`, `frontend/tests/duel_route.test.js`, `frontend/e2e/puzzle-duel.spec.js`) не покрыты:

- замена сокета 4409, `player_status connected:false` при обрыве, сохранение комнаты/матча после разрыва и повторное подключение (на уровне БД/WS);
- `room_closed` при `DELETE` с подключённым сокетом;
- отсутствие записей `PuzzleAttempt` при истечении времени A / неотвеченных задачах (route-тест дедлайна БД не проверяет);
- ошибка реванша `rematch_unavailable` при лимите комнат или пустой базе (503), а также идемпотентный `join` участника в завершённую комнату;
- реальный `ws_auth.authenticate_socket` (restricted → 4401, revoked/token_version/idle) — все WS-тесты и PvP, и дуэли подменяют `_authenticate_socket`, поэтому перенос кода в `ws_auth.py` не закреплён тестом (сейчас код идентичен, но регрессия не будет поймана);
- приватность всех событий ожидающего в B: проверяется `puzzle is None` и `"moves" not in json`, но не отсутствие `puzzle_id` (см. 🔴 1);
- e2e: ввод кода в лобби дуэли и вставка ссылки (поймал бы 🟡 2), отображение и мобильная вёрстка списка открытых комнат, коды закрытия 4401/4403/4404/4409 в UI (есть только 1011), 403 restricted, превращение пешки (promotion-пикер), реванш при неактивной вкладке дуэли (поймал бы 🟡 4), клавиатурное переключение вкладок (поймал бы 🟡 1).

## Проверено, претензий нет

- **Доступ:** REST `allow_social` (гость 401, restricted 403 «Нужно согласие родителя»), WS `authenticate_socket` (токен/sid/token_version/idle/parental consent → 4401), 4404 для несуществующей комнаты, 4403 третьему, `GET` чужой комнаты 404, REST join третьего 409; вынос в `ws_auth.py` дословно сохранил логику, `pvp.py`-обёртка сохранена.
- **Серверная авторитетность:** роль всегда из токена/`role_of`, `puzzle_id` проверяется, в A у каждого свой `index/board/player_plies`, в B ход принимает только `round_active_role`; нелегальный ход 422 без расхода попытки, повторный/устаревший — 409 `stale_puzzle`, до дедлайна/после — `match_over`; поля `score/now/revision` от клиента игнорируются; таймеры на переданном `time.monotonic()`.
- **Правила A:** 10 уникальных валидных задач, рейтинги не убывают, порядок и `id` одинаковы; +1/0 очков, одна попытка, промежуточные ходы с авто-ответом без записи попытки; досрочное завершение `series_complete` при обоих `finished`; ожидание второго до дедлайна; при истечении — результат по очкам/ничья, неотвеченные не пишутся; сдача.
- **Правила B:** 5 раундов, чередование `first_mover` (host в 1/3/5, guest в 2/4 и в SD по чётности), одна задача на раунд с чистого `fen`, скрытая позиция у ожидающего во всех снимках и событиях (кроме `puzzle_id` — 🔴 1), лимит 60 с на всю многоходовую задачу, таймаут = промах с `AttemptRecord(correct=False)`, `round_finished`/`round_started`, sudden death без повторов, ничья `puzzles_exhausted`, сдача.
- **Снимки:** `public_for_role` персонализирован, чужая задача/`fen`/`moves` не попадают; `puzzle` — только `id/fen/rating/themes`; B: `puzzle` только у активного; ошибки содержат снимок только отправителя.
- **Побочные эффекты:** только `PuzzleAttempt` через `record_attempt(step=1, hint_used=False)`; `games/game_moves/rating_history/elo/gigacoins/puzzle_streak` не меняются, `record_pvp_game` не вызывается, миграций нет; `parent-report` учитывает попытки.
- **Жизненный цикл:** старт только при занятых местах (и обоих `accepted` для реванша), до старта таймеры стоят; cleanup TTL 900/1800 только без сокетов, лимит 5000, комнаты подбора только `matchmaking` и своего формата, фильтр 30 минут, изоляция от шахматных лобби; реванш — новая комната, смена ролей, `requires_acceptance`, свежая серия, `rematch_id` в старой; DELETE только хостом в ожидании.
- **Фронтенд:** 3 пункта `PlayModeSwitcher` не тронуты, «Партия» по умолчанию, формат/подрежим в URL и после reload, раздельные `#pvp/` и `#duel/`, keep-alive сохраняет шахматную комнату/WS и дуэльную комнату при переключении вкладок, гость не шлёт сетевые запросы в лобби и получает `onRegister`, авторитетный серверный `fen`, promotion-пикер, локальный отсчёт от серверного `remaining`/`attempt_remaining`, итог с `role="status"`, причиной и счётом, реванш offer/cancel/decline/accept, реконнект по кнопке, нет горизонтального скролла на desktop/mobile; старые `pvp.spec.js`/`arena.spec.js` и backend PvP/arena-тесты зелёные.

## Ограничения ревью

- `ruff` в окружении отсутствует — линт не прогонялся; проверены длина строк ≤120 в новых Python-файлах и неиспользуемые импорты вручную/скриптом.
- Реальный сервер с БД и двумя живыми браузерами вручную не поднимался: бэкенд проверен pytest (TestClient + SQLite) и скриптами движка, фронт — Playwright на `dist` с моками API/WS.
- Сгенерированные `frontend/dist/*` не ревьюились как исходники; проверено, что e2e на собранном `dist` проходят.
- Во время ревью в дереве появились не входившие в срез `tests/routes/test_puzzle_duel_qa.py` и `tests/test_puzzle_duel_service_qa.py`; при прогоне 16 из 18 проходят, 2 падают из-за собственных неверных ожиданий (`test_penalty_intermediate_move_is_private_and_not_recorded` ждёт `round_finished` после одной только попытки хоста; `test_pvp_and_duel_lobbies_do_not_leak_into_each_other` ждёт ручную шахматную комнату в `/api/pvp/lobby`, где показываются только `matchmaking`-комнаты — существующее поведение PvP). В это ревью они не входили.

## Вердикт

**Нужны правки.**

Обязательно закрыть:
1. 🔴 1 — не отдавать `puzzle_id` ожидающему/сопернику в `answer_result` (остальные снимки B персонализированы корректно).
2. 🟡 1 — клавиатурная доступность вкладок «Партия / Дуэль задач» (прямой критерий FR-3/NFR-3; сейчас вкладка недостижима без мыши).
3. 🟡 2 — вставка ссылки в поле «Войти по коду» (ломается `maxLength={5}`).

Желательно в этой же итерации: 🟡 3 (потеря событий таймера при WS-подключении третьего), 🟡 4 (потерянный хэш/повторный join старой комнаты при реванше в фоне). 🟡 5–6, ⚪ 1–4 и пробелы в тестах — по согласованию, не блокируют функциональность сценариев из критериев приёмки.

## Повторная проверка (2026-12-24)

Срез: ветка `feature/branches`, HEAD `167adb0` + рабочее дерево. Проверены исправления в `backend/services/puzzle_duel.py`, `backend/api_gateway/routes/puzzle_duel.py`, `frontend/src/components/PvpPage.jsx`, `PuzzleDuelPage.jsx`, `PuzzleDuelLobby.jsx`, `frontend/src/duelRoute.js`, тестах, `frontend/dist` и обновлённом ADR `docs/adr/0001-puzzle-duel-in-pvp.md`. Дополнительно прогнаны появившиеся QA-тесты (`tests/test_puzzle_duel_service_qa.py`, `tests/routes/test_puzzle_duel_qa.py`, `frontend/e2e/puzzle-duel-qa.spec.js`) — все проходят, регрессий не выявили.

### Статусы находок

- **🔴 1 — закрыто.** `backend/services/puzzle_duel.py:446-449,493-496`: событие `answer_result` больше не содержит `puzzle_id` (ни у актёра, ни у второго игрока); `move_accepted` (`:430-432,470-472`) по-прежнему уходит только ходившему и с `puzzle_id`; `data.puzzle` — только у того, кому задача положена. Фронтенд поле `puzzle_id` из событий не читает (`PuzzleDuelPage.jsx:99-119`). ADR обновлён согласованно с кодом: статус «Принято» (`:3`), таблица `answer_result` без `puzzle_id` (`:108`), семантика финального снимка в B и запрет `puzzle_id` (`:85,173,284,328`). Тесты: служба `tests/test_puzzle_duel_service.py:166,182,283,310`; роуты `tests/routes/test_puzzle_duel.py:275,292,377` и `367-369` (`puzzle is None`, нет `fen`/`moves` у ожидающего); QA-тесты. Замечаний нет.
- **🟡 1 — закрыто.** `frontend/src/components/PvpPage.jsx:62-78,87-120`: roving tabindex, `onTabKeyDown` на `ArrowLeft`/`ArrowRight`/`Home`/`End` с перемещением фокуса и активацией вкладки, `aria-orientation="horizontal"`. Проверено в Chromium: `ArrowRight` с «Партии» переключает на «Дуэль задач» (`aria-selected=true`, URL `?mode=human&duel=series`, фокус на `#pvp-tab-duel`), `Home`/`ArrowLeft` возвращают на «Партию», `End` работает. E2e `frontend/e2e/puzzle-duel-qa.spec.js:201`. Замечаний нет.
- **🟡 2 — закрыто.** `PuzzleDuelLobby.jsx:118-129`: `maxLength` убран, нормализация в `frontend/src/duelRoute.js:71-75` (`normalizeDuelCode`); юнит-тесты `frontend/tests/duel_route.test.js:42-54`; e2e `frontend/e2e/puzzle-duel.spec.js:320-323` и QA-тест с реальной вставкой через `insertText` (`puzzle-duel-qa.spec.js:229-245`). Вставка ссылки даёт `D7K2M` и открывает комнату. Замечаний нет.
- **🟡 3 — закрыто.** `backend/api_gateway/routes/puzzle_duel.py:251-265`: поиск комнаты внутри лока, затем определение роли/claim или закрытие 4403 — `update_timers(now)` вызывается только после проверки участия; подключение постороннего больше не мутирует комнату и не «съедает» `game_over`/события таймера. Тест `tests/routes/test_puzzle_duel.py:518`. Замечаний нет.
- **🟡 4 — закрыто.** `PuzzleDuelPage.jsx:31,76,125`: `onRoomCodeChange` вызывается в `resetToLobby` («») и `openRoom` (`#duel/<code>`) независимо от `active`; `PvpPage.jsx:40-42,161` обновляет `duelHashRef`. Invite-эффект по-прежнему пропускает уже подключённую комнату (`PuzzleDuelPage.jsx:185`). E2e `frontend/e2e/puzzle-duel.spec.js:543` (реванш, принятый при открытой вкладке «Партия»): после возврата URL `#duel/R5K2M`, повторного `join` старой комнаты нет. Дополнительно проверен сценарий `resetToLobby`/`room_closed` в фоне — возврат на вкладку не джойнит старую комнату и не показывает 404. Замечаний нет.
- **🟡 5 — принятый долг (отложено, не блокирует).** `_dispatch` по-прежнему выполняется под общим `puzzle_duel_manager.lock` (`routes/puzzle_duel.py:78-94`, вызовы `130-351`), включая `_save_attempts` и `send_json`. Это осознанное решение: паритет с `routes/pvp.py` (там та же модель), менеджер на один воркер (NFR-5); долг явно зафиксирован в ADR `:79,281,283` («Известные компромиссы и принятый долг», вынос за лок — отдельная задача). Корректность среза не блокирует, новых последствий нет.
- **🟡 6 — закрыто.** `backend/api_gateway/routes/puzzle_duel.py:249-255`: `rooms.get` перенесён внутрь `puzzle_duel_manager.lock`, при отсутствии комнаты — 4404; переменные `role`/`room` инициализированы (`:247-249`), `finally` проверяет оба (`:355`), поэтому обрыв до установки роли не падает. Гонка с `DELETE` закрыта. Отдельный детерминированный тест на гонку не добавлен (низкая ценность/сложно воспроизвести), но логика проверена чтением и существующими тестами.
- **⚪ 1 — закрыто.** `PuzzleDuelPage.jsx:103-107`: `error` с данными завершённого матча (`phase === "over"` или есть `result`) не выставляет текст ошибки, на экране итога alert не появляется. E2e `frontend/e2e/puzzle-duel-qa.spec.js:514`.
- **⚪ 2 — закрыто.** `PuzzleDuelPage.jsx:322-325`: «Выйти в лобби» хоста из ожидания с открытым местом вызывает `cancel()` (DELETE комнаты), гость/реванш-комната — локальный `resetToLobby`. E2e `frontend/e2e/puzzle-duel-qa.spec.js:497`.
- **⚪ 3 — закрыто.** `tests/routes/test_puzzle_duel.py:367-369,377-380`: тавтологичное assert'а про `"fen"` убрано; проверяются `puzzle is None`, отсутствие `fen`/`moves`/`puzzle_id` в событиях ожидающего/снимках; в service-тестах добавлены `"puzzle_id" not in` для `answer_result` (`:166,182,283,310`).
- **⚪ 4 — закрыто.** `backend/services/puzzle_duel.py:216-234`: `line` и авто-ответы нормализуются к нижнему регистру (`expected` и `reply`), `uci` уже понижается в `apply_move` (`:411`). Регрессий нет.

### Как проверялось после исправлений

- `.venv/bin/python -m pytest tests/test_puzzle_duel_service.py tests/routes/test_puzzle_duel.py tests/test_pvp_routes.py tests/test_pvp_service.py tests/test_pvp_history.py tests/routes/test_pvp_lobby.py tests/routes/test_wave_complete.py -q --no-cov` — **73 passed** (добавлен `test_third_player_does_not_swallow_timeout_events`).
- `.venv/bin/python -m pytest tests/test_puzzle_duel_service_qa.py tests/routes/test_puzzle_duel_qa.py -q --no-cov` — **22 passed** (включая реальный `ws_auth.authenticate_socket`, 4409, обрыв/таймаут, `room_closed`, лимиты/реванш-ошибки).
- `cd frontend && npm test` — **146 passed** (включая новые `normalizeDuelCode`).
- `cd frontend && npx playwright test` (весь набор, desktop+mobile, preview из пересобранного `dist`; из-за занятого другим процессом порта 4173 прогон шёл через временный конфиг в `/tmp/opencode` на порту 4175 с viewport Pixel 7 412×839) — **256 passed**, включая `puzzle-duel.spec.js`, `puzzle-duel-qa.spec.js`, `pvp.spec.js`, `arena.spec.js`.
- Ручная проверка в Chromium: клавиатурная навигация вкладок (`ArrowRight`/`ArrowLeft`/`Home`/`End`), фокус и `aria-selected`; вставка ссылки в поле кода (`insertText` → код из 5 знаков).
- Сверка ADR с реализацией: статус «Принято» (`docs/adr/0001-puzzle-duel-in-pvp.md:3`), порядок WS-подключения (`:71-74`), событие `answer_result` без `puzzle_id` (`:85,108,173,284,328`), долг по локу (`:79,283`).
- `ruff` по-прежнему недоступен в `.venv` — линт не прогонялся; новых Python-файлов/строк сверх 120 символов не появилось.

### Вывод повторной проверки

Все обязательные и желательные находки закрыты; 🟡 5 переведена в принятый долг и корректно описана в ADR. Правки не внесли регрессий: тесты бэкенда, юнит-тесты фронтенда и весь Playwright-набор зелёные; реализация соответствует обновлённому ADR. Новых находок нет.

## Вердикт (повторная проверка)

**Можно мержить.**

Закрыто: 🔴 1, 🟡 1, 🟡 2, 🟡 3, 🟡 4, 🟡 6, ⚪ 1, ⚪ 2, ⚪ 3, ⚪ 4. Принятый долг (не блокирует): 🟡 5 — вынос `_save_attempts`/рассылки из-под глобального лока, зафиксирован в ADR как отдельная задача.
