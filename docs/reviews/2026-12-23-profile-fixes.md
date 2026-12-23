# Ревью: доработки страницы профиля `/profile` — фильтры статистики, защита от неполных ответов API, темы и «Ваши дебюты»

Ветка: `feature/branches`, незакоммиченные изменения поверх `603bd4d` (рабочее дерево). Дата: 2026-12-23.

## Контекст правки

Доработка страницы `/profile`: починка фильтров `mode`/`period` в «Игровой статистике», защита виджетов от неполных ответов API, визуальные исправления (тёмная/светлая темы, мобильная ширина, единый ритм отступов, переделанный блок «Ваши дебюты»).

Изменены/добавлены:

- `frontend/src/profileStatisticsModel.js` (новый), `frontend/src/components/ProfileStatistics.jsx` / `.css`, `frontend/tests/profileStatistics.test.js` (новый), `frontend/e2e/profileStatistics.spec.js` (новый);
- `frontend/src/components/OpeningStats.jsx` / `.css` (переписаны, тема и новая раскладка карточек семейств);
- `frontend/src/components/Club.jsx` (`ProfileTrends` получил класс `club--profile`, вынесены классы SVG, добавлен блок побед/ничьих/поражений и guard `accuracy_by_phase || {}`), `frontend/src/components/Club.css` (светлая/тёмная тема профильного варианта);
- `frontend/src/components/UserRecordsWidget.jsx` (guard на `records`/`activity`, пустой период, `formatDay`/`formatRange`);
- `frontend/src/components/UserProfilePage.css` (ритм отступов, ширина `.club-grid`), `frontend/src/mobile.css` (ширина карточек профиля на ≤760px);
- `frontend/dist/*` (пересобран: `index-Dnf5d-hK.css` / `index-CePadJwg.js`).

Контракт API не менялся: `GET /api/profile/statistics?mode=all|maia3|pvp|tournament&period=all|7|30|90`, `POST /api/profile/statistics/analyze/{mode}/{number}` (`backend/api_gateway/routes/profile_statistics.py`, `backend/services/profile_statistics.py`), `GET /api/learning/opening-stats` (`backend/services/opening_stats.py`), `GET /api/learning/records` (`backend/services/user_records.py`), `GET /api/profile/parent-report` (`backend/services/parent_report.py`).

Срез зафиксирован по исходникам с mtime 18:51–18:56; во время ревью в дереве появились посторонние untracked `frontend/e2e/__explore*.spec.js` (18:59–19:05) — в срез не входят и не ревьюились.

## Как проверялось

- `git status --short`, `git diff` по всем изменённым исходникам, `git diff --check` — чисто; чтение новых и изменённых файлов целиком.
- Сверка с бэкендом: `backend/services/profile_statistics.py`, `backend/api_gateway/routes/profile_statistics.py`, `backend/services/opening_stats.py`, `backend/services/user_records.py`, `backend/services/parent_report.py`, `backend/api_gateway/routes/learning.py:741-781`.
- Каскад и темы: сверка специфичности/порядка правил в `UserProfilePage.css`, `Club.css`, `OpeningStats.css`, `ProfileStatistics.css`, `theme.css`, `light.css`, `mobile.css`, `PhaseAccuracyWidget.css`; проверка порядка CSS в собранном бандле `dist/assets/index-Dnf5d-hK.css` (позиции правил: `UserProfilePage.css` ~225–240 КБ, `Club.css` ~390–396 КБ, `mobile.css` ~454 КБ).
- Запуск в Chromium через Playwright против собранного `dist` (`vite preview`): десктоп 1440×900 (тёмная и светлая тема), мобильные 390×844, 360×780, 320×800, 375×800. Снимались `getBoundingClientRect`, `getComputedStyle` (фон полоски, тени, цвета тем, ширины/переполнения), скриншоты `.profile-stats`. Мок ответов `/api/profile/statistics`, `/api/learning/opening-stats`, `/api/profile/parent-report`, `/api/learning/records`, `/api/rating/history`.
- `cd frontend && npm test` — 128 pass, 0 fail (включая 4 новых теста `profileStatistics.test.js`).
- `cd frontend && npx playwright test e2e/profileStatistics.spec.js e2e/profileStats.spec.js --reporter=list` — 10 passed (desktop + mobile), включая прежний `profileStats.spec.js`.
- `cd frontend && npx vite build --outDir /tmp/opencode/frontend-build-check --emptyOutDir` — сборка совпала с `frontend/dist` (`index-CePadJwg.js`, `index-Dnf5d-hK.css`), `dist/index.html` ссылается на них.
- Точечные проверки `profileStatisticsModel.js` через `node --input-type=module` на неполных/мусорных входах (`accuracy: [null]`, `pending` с `null`/`""`/`true`/`1.5`/`-2`).

## Находки

### 🔴 1. Полоска распределения результатов `.ps-stripe` стала невидимой в обеих темах

`frontend/src/components/ProfileStatistics.css:224-226`, `frontend/src/components/ProfileStatistics.css:260-262`, разметка `frontend/src/components/ProfileStatistics.jsx:148-152`

`--dot` теперь объявлена только на `.ps-results .wins/.draws/.losses` (селектор с предком `.ps-results`), а полоска `.ps-stripe span` (классы `wins`/`draws`/`losses`) лежит вне `.ps-results`. Для её спанов `var(--dot)` не определена, `background: var(--dot)` становится невалидным, и полоска полностью прозрачна — в тёмной и светлой теме, на десктопе и мобильном. В прежней версии CSS правило было `.profile-stats .wins { --dot: ... }`, и полоска окрашивалась: это регрессия. В браузере подтверждено: `getComputedStyle(.ps-stripe span.wins).backgroundColor === "rgba(0, 0, 0, 0)"`, `--dot` пустая; при этом `.ps-results > span::before` (точки легенды) цветные.

Предложение: вернуть область действия переменной на весь компонент — `.profile-stats .wins { --dot: var(--ps-fill); }`, `.profile-stats .draws {...}`, `.profile-stats .losses {...}` (или добавить пары селекторов `.ps-results .wins, .ps-stripe .wins`). Инвариант для e2e: у `.ps-stripe span` вычисленный `backgroundColor` не `rgba(0, 0, 0, 0)` и совпадает с цветом соответствующей точки легенды (`.ps-results .wins::before`).

### 🔴 2. Блок «Рейтинг PvP» / «Отчёт для родителей» прижат к левому краю на десктопе

`frontend/src/components/Club.css:313-319` (`margin: 0` на строке 317), `frontend/src/components/UserProfilePage.css:674-677`

`UserProfilePage.css` пытается центрировать блок `.user-profile-page > .club-grid { width: min(1120px, calc(100% - 40px)); margin: 0 auto; }`, но `Club.css` подключается позже `UserProfilePage.css` (в бандле правило `UserProfilePage.css` на ~240 КБ, `.club.club--profile` — на ~395 КБ) и при равной специфичности `(0,2,0)` перебивает `margin` на `0`. В итоге на ширине >760px блок получает правильную ширину 1120px, но `margin-left/right: 0` и встаёт в `x=0`, тогда как все остальные карточки профиля центрированы. Проверено в браузере при 1440×900: `.user-profile-card`, `.profile-stats`, `.opening-stats`, `.user-records` — `left: 160`, а `.club-grid` — `left: 0, right: 1120`. На мобильном (≤760px) правило `mobile.css` с `margin-left/right: 0` и `width: 100%` маскирует проблему, поэтому e2e-тесты на Pixel 7 её не видят.

Предложение: в `.club.club--profile` не трогать горизонтальные поля — заменить `margin: 0` на `margin-top: 0` (вертикальный ритм уже задаёт `gap` у `.user-profile-page`), либо в `UserProfilePage.css` использовать более специфичный селектор `.user-profile-page > .club.club--profile { margin: 0 auto; }`. Инвариант для e2e (desktop): `Math.abs(clubGrid.getBoundingClientRect().left - profileStats.getBoundingClientRect().left) <= 1` и та же ширина, что у соседних карточек.

### 🟡 1. `OpeningStats.formatPercent` показывает `0%` вместо прочерка при отсутствии `win_percent` и `—%` при нечисловом значении

`frontend/src/components/OpeningStats.jsx:5-9`, `frontend/src/components/OpeningStats.jsx:132`, `frontend/src/components/OpeningStats.jsx:147`

`Number(null)` и `Number("")` дают `0`, поэтому для неполного ответа вида `{families:[{family:"X", games:2, win_percent:null}]}` карточка покажет «0%» — это читается как «0% побед», а не «нет данных». Для `win_percent: "n/a"` возвращается `"—"`, к которому в разметке безусловно дописывается `%` → «—%». У соседнего `ProfileStatistics.pct` (`ProfileStatistics.jsx:23-28`) проверка на `null`/`undefined` есть через `nullableNumber`; здесь её нет.

Предложение: обрабатывать `null`/`undefined`/`""` отдельно (возвращать `"—"` или `null`) и не дописывать `%` к прочерку; `bestResult` считать только по числовым `win_percent`. Заодно вынести `formatPercent`/`gamesLabel` в модель (как `gameClock`/`questModel` в проекте) и покрыть `node --test`: `formatPercent(null)`, `formatPercent("")`, `formatPercent("n/a")`, `formatPercent(0) → "0"`, `gamesLabel(1|2|5|11|21)`.

### 🟡 2. `normalizeAccuracy` возвращает пустой массив на непустом «мусорном» ответе и не достраивает пропущенные этапы

`frontend/src/profileStatisticsModel.js:66-91`, следствия в `frontend/src/components/ProfileStatistics.jsx:104`, `frontend/src/components/ProfileStatistics.jsx:330-332`

Ветка fallback срабатывает только при `!rows.length` до фильтрации. Если API вернул `accuracy: [null]` или массив не-объектов, `rows.length === 1`, после `.filter()` получается `[]`, и fallback не применяется: `normalizeStatistics({accuracy:[null]}).accuracy` равен `[]` (проверено запуском). Тогда в UI таблица «Точность игры» остаётся с пустым `<tbody>`, а в «Как считаем» выходит «минимум собственных ходов по этапам — .». Если же массив частичный (`[{key:"opening", moves:2}]`), возвращается только одна строка; `Overview` берёт `data.accuracy.find(key==="overall") || data.accuracy.at(-1)` — за «Вся партия» принимается «Дебют», и счётчик `scored`/бриллианты считаются по дебюту. Это расходится с заявленным контрактом `normalizeStatistics` («при неполном ответе показывает прочерки и нули»), который сейчас проверен только на `{accuracy:null}`/отсутствии поля (`tests/profileStatistics.test.js:11-27`).

Предложение: после фильтрации, если список пуст — отдавать `FALLBACK_ACCURACY`; для частичного списка дополнять отсутствующие ключи из `FALLBACK_ACCURACY` (сохраняя порядок и подставляя `title`/`minimum`, `moves: 0`, `percent: null`, `best: null`). Инвариант: `normalizeStatistics({accuracy:[null]}).accuracy.map(r => r.key)` = `["opening","middlegame","endgame","overall"]`; `normalizeStatistics({accuracy:[{key:"opening", moves:2}]}).accuracy` содержит все 4 ключа, у `overall` — `percent: null, moves: 0`.

### 🟡 3. Фильтр `pending` пропускает `null`/`""`/`true`/дробные/отрицательные `number`

`frontend/src/profileStatisticsModel.js:115-121`

`Number.isFinite(Number(item.number))` пропускает `null` (→ 0), `""` (→ 0), `true` (→ 1), `1.5`, `-2` (проверено запуском: `{mode:"pvp", number:null}` превращается в `{mode:"pvp", number:0}`). Тест `profileStatistics.test.js:40-45` отсеивает только `mode: ""` и `number: "oops"`, поэтому дыра не ловится. Последствия: в футере появится «Разобрать оставшиеся · N», а `POST /api/profile/statistics/analyze/pvp/0` или `/analyze/pvp/1.5` вернёт 404/422 (`backend/api_gateway/routes/profile_statistics.py:28` — `number: int`, `find_match`). Для функции, которая позиционируется как защита от неполного/битого ответа, это хрупко.

Предложение: требовать `item.number !== null && item.number !== "" && typeof item.number !== "boolean"`, преобразовывать и проверять `Number.isInteger(n) && n > 0`; сохранять `number: n`. Инвариант: `pending` с `number: null | "" | true | 1.5 | -2 | "12"` даёт только `[{mode:"pvp", number:12}]` (если `{mode:"pvp", number:"12"}` считается валидным) либо пусто для `null/""/true/1.5/-2`.

### 🟡 4. «Разобрать оставшиеся» можно запустить во время обновления фильтра — гонка со старым `data.pending`

`frontend/src/components/ProfileStatistics.jsx:220-241`, `frontend/src/components/ProfileStatistics.jsx:299-321`

Пока идёт рефетч после смены фильтра (`loading && data != null`, класс `is-updating`), старые данные остаются на экране и кнопка «Разобрать оставшиеся · N» остаётся активной (блокируются только кнопки режимов/периода и то лишь при `analyzing`). Клик в этот момент запускает `analyze()` по замыканию со старым `data.pending` (партии старого фильтра), а когда приходит новый ответ, `data` меняется: статус «Разбираем партию 1 из {data.pending.length}…» начинает брать знаменатель из нового `data.pending` (возможно `из 0`), а кнопка «Остановить после партии» скрывается условием `data.pending.length > 0` — остановить цикл из UI уже нельзя. Дополнительно `onClick={() => { running.current.stop = true; setProgress(-1); }}` без optional chaining упадёт, если кнопка на мгновение останется при `running.current === null`.

Предложение: блокировать кнопки футера (анализ/остановка) при `loading`/`updating`, либо снимать снимок `const pending = data.pending` и `job.total = pending.length` в `analyze()` и использовать `job.total` в прогрессе; для остановки — `if (running.current) running.current.stop = true`. Инвариант для e2e: при медленном ответе нового фильтра кнопка «Разобрать оставшиеся» недоступна (или запускает разбор только для пришедшего фильтра); в момент запуска при смене фильтра счётчик прогресса остаётся согласованным и кнопка остановки не исчезает.

### 🟡 5. Защита `ProfileTrends` от неполного ответа закрыта не до конца: `undefined` в тексте и потенциальное падение

`frontend/src/components/Club.jsx:41`, `frontend/src/components/Club.jsx:113-134`

В `ProfileTrends` добавлены `report.wins ?? 0` и `accuracy_by_phase || {}`, но остальные поля `parent-report` не защищены: при ответе `{period_days: 7}` (или без части полей) рендерится «Дней с занятиями  из 7» и «Без подсказки решено  из », а `progress value={report.active_days}` получает `undefined`. `report.weakest_phase.toLowerCase()` (строка 133) упадёт с `TypeError`, если поле пришло не строкой (число/объект). `rows = rating?.items || []` (строка 41) не проверяет массив: ответ `{items: {}}` даст `rows.map is not a function`. Для соседних виджетов в этом же диффе такие кейсы закрыты, а тест `profileStatistics.spec.js:138-144` проверяет только `{}` (где `period_days` отсутствует и ветка отчёта не раскрывается).

Предложение: нормализовать отчёт и историю рейтинга перед рендером: `Array.isArray(rating?.items) ? rating.items : []`, числовые поля `Number.isFinite(Number(...))`/`?? 0`, `typeof report.weakest_phase === "string"` перед `toLowerCase()`, `accuracy_by_phase` только объектом. Инвариант для e2e/unit: мок `parent-report: {period_days: 7}` и `{period_days: 7, weakest_phase: 123}` не роняет страницу и не выводит «undefined»/«NaN»; мок `rating/history: {items: {}}` показывает пустое состояние.

### 🟡 6. Новый e2e-тест с задержкой 250 мс проверяет устаревшие данные по таймеру — риск флейка в CI

`frontend/e2e/profileStatistics.spec.js:110-136` (задержка и проверки на строках 117-135)

В тесте «keeps layout while updating…» обработчик для `mode=maia3` ждёт `setTimeout(250)`, а тест после клика должен успеть выполнить три проверки подряд: `aria-busy="true"`, класс `is-updating` и `toHaveText('12')` (старые данные). Если на медленном CI/при четырёх воркерах ассерты начнутся позже 250 мс, ответ уже вернёт `games: 7`, и проверка `toHaveText('12')` будет падать стабильно до конца таймаута (retry не поможет, потому что старые данные уже не вернутся). Локально тест проходит (1.2–1.3 с), но это чистая гонка по времени.

Предложение: не использовать `setTimeout` как «ворота» — в обработчике `maia3` держать запрос до явного разрешения из теста (`let release; const gate = new Promise(r => { release = r; }); await gate; ...`), а после проверки `aria-busy`/`is-updating`/старых `12` вызывать `release()` и ждать `7`. Это убирает зависимость от скорости машины.

### 🟡 7. Новая логика и мобильные правки покрыты тестами наполовину

`frontend/e2e/profileStatistics.spec.js`, `frontend/tests/profileStatistics.test.js`

Покрыты только фильтры `mode`/`period`, ошибка + «Повторить» и `{}`-ответ статистики. Не покрыты:

- анализ партий (`Разобрать оставшиеся` → последовательные `POST /analyze/{mode}/{number}`, остановка «после партии», ошибка разбора с `analysisError` и повторный рефетч, `sfedu-reviews-updated`);
- состояния `OpeningStats` (загрузка/ошибка с кнопкой «Повторить»/пусто/частичный ответ с `null win_percent`) и `gamesLabel`/`formatPercent`;
- `UserRecordsWidget` после новых guard'ов (частичный `records`/`activity`, пустой период «За выбранный период нет записей», обновлённые `formatDay`/`formatRange`);
- мобильная ширина: `profileStats.spec.js` проверяет `scrollWidth` только у `.user-records`, `.phase-accuracy`, `.star-journey`, а новый мобильный блок правил и `.profile-stats`/`.opening-stats`/`.club-grid` на переполнение не проверяются (баг 🔴 2 тестами не ловится, т.к. на мобильном он замаскирован).

Предложение: добавить e2e-сценарий разбора с управляемым моком (2 партии в `pending`, проверка `POST`-путей, остановки и обновления счётчика), unit-тесты для новых чистых функций `OpeningStats`/`UserRecordsWidget` (лучше после выноса в модель) и проверку `scrollWidth - clientWidth <= 1` для новых секций на мобильном проекте; для 🔴 2 — проверку выравнивания `.club-grid` на десктопе.

### 🟡 8. `aria-label` на безымянном `div` в `OpeningStats` не даёт доступного имени, карточки семейств не подписаны

`frontend/src/components/OpeningStats.jsx:117-118`, `frontend/src/components/OpeningStats.jsx:126-139`

`<div className="opening-stats__families" aria-label="Статистика по семействам дебютов">` — `div` без роли имеет generic-роль, для которой ARIA запрещает имя; скринридер `aria-label` проигнорирует (в отличие от `<section>`/`<fieldset>`/`role="list"`). Внутри — `<article>` с `<strong>` вместо заголовка, поэтому список семейств не имеет ни названия, ни структуры списка. Для блока с несколькими карточками это заметный пробел доступности.

Предложение: обернуть список в `<ul role="list">`/`role="list"` с `aria-labelledby` на `h2` и карточки делать `<li>`/`role="listitem"`, либо оставить `div`, но повесить `aria-labelledby` на id заголовка и `role="region"`; заголовок семейства сделать `<h3>` (или `role="heading" aria-level="3"`). Инвариант: accessibility-снимок блока содержит группу/список с именем «Статистика по семействам дебютов» и N элементов.

### ⚪ 1. В светлой теме у `.profile-stats` нет тени, хотя `--ps-shadow` для неё объявлена

`frontend/src/components/ProfileStatistics.css:17`, `:19-27`, `:53`

В базовом правиле `.profile-stats` переменная `--ps-shadow: 0 10px 32px rgba(25, 52, 43, 0.07)` объявлена, но `box-shadow: var(--ps-shadow)` применяется только в тёмном блоке (`:53`). В светлой теме карточка «Игровой статистики» без тени (`box-shadow: none` в браузере), тогда как `OpeningStats`, `PhaseAccuracy` и карточки профиля имеют тень. Похожий намеренный ритм карточек в светлой теме теряется.

Предложение: добавить `box-shadow: var(--ps-shadow);` в базовое правило `.profile-stats`.

### ⚪ 2. Мелочи CSS `OpeningStats`: неиспользуемая `--os-gold` и дубль глобального `@keyframes phase-shimmer`

`frontend/src/components/OpeningStats.css:8`, `:35`, `:89-97`; `frontend/src/components/PhaseAccuracyWidget.css:45-50`

`--os-gold` объявлена в обеих темах, но нигде не используется. `@keyframes phase-shimmer` продублирован с тем же именем и тем же телом, что в `PhaseAccuracyWidget.css`; сейчас конфликта нет только потому, что определения совпадают, но при следующей правке анимации одного блока молча изменится другой (глобальная область имён keyframes). Предложение: удалить неиспользуемую переменную, переименовать анимацию в `opening-shimmer` или вынести общую в общий CSS.

### ⚪ 3. Ошибка обновления скрывает уже загруженные данные

`frontend/src/components/ProfileStatistics.jsx:288-298`

При ошибке рефетча (например, после смены фильтра или после завершения разбора) ветка `error ? <div className="ps-error">` заменяет весь контент, хотя прежние `data` остались в состоянии. Пользователь теряет с экрана последние данные (и `analysisError`) и видит только «Не удалось загрузить статистику»; для ошибки обновления обычно полезнее оставить последние данные с плашкой ошибки и кнопкой «Повторить».

Предложение: при `data != null` показывать ошибку поверх/над `ps-content` (не заменяя его), а полноэкранную ошибку оставлять только при `data == null`; покрыть сценарий в e2e.

### ⚪ 4. `UserRecordsWidget`: новые guard'ы проверяют только верхний уровень, строки активности могут дать `NaN`

`frontend/src/components/UserRecordsWidget.jsx:34-36`, `frontend/src/components/UserRecordsWidget.jsx:62-70`

После изменений верхний уровень (`activity` — объект, `games`/`puzzles` — массивы) защищён, но элементы массива не валидируются: `{activity:{games:[{}], puzzles:[]}}` пройдёт guard, далее `config.total(row)` даст `NaN`, `pluralize` → «NaN партий», `record-dial` → «NaN%», `dayNumber` → «NaN» в подписи дня, React выдаст предупреждение о дублирующихся ключах `undefined`. `dayNumber` (`:34-36`) вообще не имеет проверки на невалидную дату, в отличие от `formatDay`.

Предложение: нормализовать строки активности (проверять `date` и числовые поля, отбрасывать/занулять невалидные) или хотя бы `Number(row[field]) || 0` и guard в `dayNumber`; добавить unit-тест на `formatDay`/`formatRange`/`dayNumber` с `null`/`""`/`"bad"`/`"2026-12-01"`.

### ⚪ 5. Доступность состояний: `role="status"` внутри `aria-busy` и потеря фокуса при смене кнопки разбора

`frontend/src/components/ProfileStatistics.jsx:247-286`, `frontend/src/components/ProfileStatistics.jsx:309-321`; `frontend/src/components/OpeningStats.jsx:62-70`

`aria-busy={loading}` стоит на `<section>`, внутри которого находится live-регион `.ps-sr` с текстом «Загружаем статистику…». По ARIA `aria-busy=true` велит AT отложить объявления изменений внутри региона; при завершении загрузки `aria-busy` становится `false` одновременно с очисткой текста статуса, поэтому сообщение о загрузке/завершении может не озвучиться (аналогично в `OpeningStats` для `role="status"` внутри `aria-busy="true"`). Также при клике «Разобрать оставшиеся» кнопка размонтируется и заменяется на «Остановить после партии» — фокус уходит в `body`, клавиатурный пользователь теряет позицию.

Предложение: держать live-регион статуса вне `aria-busy`-контейнера (или оставлять в нём завершающий текст «Статистика обновлена») и сохранять фокус (например, `ref` + `focus()` на новую кнопку или не менять элемент, а менять label/disabled на одной кнопке, если это допустимо).

### ⚪ 6. `OpeningStats` больше не перезагружается при появлении токена без ремоунта

`frontend/src/components/OpeningStats.jsx:33-60`

Зависимость эффекта изменена с `[getAccessToken()]` на `[revision]`. На `/profile` гость видит заглушку входа и компонент монтируется только после входа, поэтому на практике регрессии обычно нет; но если `OpeningStats` переиспользовать на странице, остающейся смонтированной при логине, после входа останется «Войдите в аккаунт…» до ручной перезагрузки/ретрая (кнопки «Повторить» без токена нет). Для устойчивости можно подписаться на событие смены сессии или передавать токен/флаг пропом; иначе хотя бы задокументировать требование ремоунта.

## Проверено, претензий нет

- **Фильтры `mode`/`period` и контракт API.** `statisticsQuery` (`profileStatisticsModel.js:40-43`) формирует `?mode=...&period=...` из тех же значений, что принимает `Mode`/`Period` бэкенда (`backend/services/profile_statistics.py:25-26`); `MODE_OPTIONS`/`PERIOD_OPTIONS` совпадают с `Literal`-типами; `emptyFilterMessage` учитывает все четыре комбинации и согласован с окном `local_today() - (period - 1)` на бэкенде. `analyze` ходит на `POST /api/profile/statistics/analyze/{mode}/{number}` с валидированным `mode` из `maia3|pvp|tournament`, `number` — числом.
- **Гонки основного запроса.** `requestId` + `cancelled` в `ProfileStatistics.jsx:199-218` корректно отбрасывают устаревшие ответы и `finally` только последнего запроса снимает `loading`; при размонтировании `running.current = null` обрывает цикл разбора до следующего `setProgress`/`setState`; `analyze` не диспатчит событие и не обновляет состояние после размонтирования. Ответы при обновлении сохраняют старую разметку (`is-updating`, `opacity: 0.55`) и старые KPI до прихода новых, это же проверяет e2e.
- **Состояния loading/error/retry/empty.** Скелетон `aria-hidden`, ошибка — `role="alert"` с кнопкой «Повторить», пусто — `role="status"` с понятным текстом по фильтру; `aria-busy` переключается `true/false`; повторный клик по «Повторить» инкрементит `revision`; ошибка разбора — отдельный `role="alert"` с сохранением после рефетча. Событие `sfedu-reviews-updated` действительно слушают `PhaseAccuracyWidget.jsx:315` и `ProgressWidget.jsx:84`.
- **`normalizeStatistics` верхнего уровня.** Отсутствующие/битые поля дают `0`/`null`/`—`, `by_mode` всегда содержит три ключа, `records` — все пять ключей, `pending` не падает на не-массиве, пустая/отсутствующая `accuracy` даёт 4 fallback-строки с `minimum` из бэкенда (`8/10/5/20`); `nullableNumber` различает `null`/`undefined`/`""` и валидный `0`. 4 unit-теста проходят; e2e с `{}` подтверждает, что страница и `.phase-accuracy` живы (падение `ProfileStatistics` из старого `profileStats.spec.js` не воспроизводится).
- **Темы `OpeningStats`/`ProfileStatistics`/`ProfileTrends`.** Светлые и тёмные переменные заданы полностью; `:root[data-theme="dark"]` перекрывает базовые значения (проверено `getComputedStyle` в Chromium для обеих тем): фон, рамка, текст, карточки семейств/рекордов, SVG-линии и точки `ProfileTrends`, цвета `h2`/`p`/`a`/кнопок, `aria-pressed` кнопок выбора. В `light.css`/`theme.css` нет правил для `.opening-stats`, `.profile-stats`, `.ps-*`, `.club--profile`, `club-line__*`, которые бы конфликтовали с новыми стилями. `ProfileStatistics`/`OpeningStats` корректно выглядят в тёмной (основной) и светлой теме.
- **`Club.css` не ломает арену/магазин.** Все новые правила профиля ограничены `.club--profile` / `:root[data-theme="dark"] .club--profile`; базовые `.club`, `.club-grid`, `.club.arena`, `.goods`, `.archive-tools` не изменены. Классы `club-line__grid/plot/point` и `club-report__wins` используются только в `ProfileTrends` (`Club.jsx`), в `Arena.jsx`/`Supplies`/`ArchiveImport` их нет; `club-hero` в `Arena.jsx` получает прежний базовый стиль (профильный переопределён только внутри `.club--profile`).
- **Мобильная ширина и ритм.** Правило `mobile.css:1789-1804` идёт после `UserProfilePage.css` и `Club.css`, поэтому на ≤760px реально даёт `width: 100%; margin-left/right: 0`; замеры в Chromium на 390/360/320 показали одинаковую ширину и `left: 12` у `.user-profile-card`, `.profile-stats`, `.user-records`, `.opening-stats`, `.club-grid`, без горизонтального переполнения (`scrollWidth === clientWidth` у `.profile-stats`/`.opening-stats`, таблица вписывается даже на 320 с контейнерным запросом ≤330). Единый ритм `gap: 18px` + `margin-top: 0` работает: вертикальные промежутки между карточками одинаковые.
- **`OpeningStats`.** Не-массив `families`/`{}`/`null` дают пустое состояние, не-объекты отфильтрованы, отмена запроса и `finally` корректны, «Повторить» показывается только при наличии токена, `gamesLabel` правильно склоняет (`партия/партии/партий`, включая 11–14 и 21), `aria-busy` и `role=status/alert` на местах, `prefers-reduced-motion` отключает шиммер. Склонение проверено по коду на числах 0,1,2,5,11,12,14,21,22,25,101.
- **`UserRecordsWidget`.** Guard `!data.records || !data.activity` превращает неполный ответ в `role="alert"` вместо падения; `formatDay`/`formatRange` обрабатывают пустые/невалидные строки; `Array.isArray(source[mode])` защищает `activity`; пустой период теперь подписан нейтрально «За выбранный период нет записей»; существующие сценарии `profileStats.spec.js` (14 дней, 7 дней, переключение «Партии/Задачи», тултипы) проходят.
- **Сборка, тесты, артефакты.** `npm test` — 128/128; `npx playwright test e2e/profileStatistics.spec.js e2e/profileStats.spec.js` — 10/10 (desktop + mobile); `vite build` в отдельный каталог даёт те же хеши, что в `frontend/dist`; `git diff --check` чистый; `dist/index.html` ссылается только на новые ассеты.

## Ограничения ревью

- Браузерная проверка — только Chromium (Playwright), без Firefox/Safari и без скринридера; контраст цветов инструментально не измерялся (палитра повторяет соседние проверенные блоки, отличие — только отсутствие тени в светлой теме, ⚪ 1).
- Бэкенд не запускался: контракты и тексты проверены по коду сервисов/роутов и мокам; поведение с реальными часовыми поясами и локалями (в частности форматирование `Club.jsx:66` через `new Date(created_at).toLocaleDateString`) не проверялось. Unit-тесты не содержат проверок `formatDay`/`formatRange` на таймзоны/невалидные даты (сам приём `T12:00:00` в `UserRecordsWidget.formatDay` от сдвига дня защищает).
- Полный Playwright-прогон не делался, только два профильных spec-файла. В `frontend/e2e/` во время ревью появились untracked `__explore.spec.js`…`__explore7.spec.js` (не часть среза, не ревьюировались); если их оставить, полный `playwright test` подхватит их. Новые `frontend/src/profileStatisticsModel.js`, `frontend/tests/profileStatistics.test.js`, `frontend/e2e/profileStatistics.spec.js` и новые ассеты `frontend/dist/assets/*` сейчас untracked — при коммите их нужно добавить через `git add`, старые ассеты уже удалены.
- `frontend/dist/*` как код не ревьюился: проверены только воспроизводимость сборки и совпадение хешей.

## Вердикт

**Нужны правки.** Обязательно закрыть:

- 🔴 1 — полоска результатов `.ps-stripe` невидима в обеих темах (`ProfileStatistics.css:224-226,260-262`);
- 🔴 2 — блок `ProfileTrends` прижат к левому краю вместо центрирования (`Club.css:317`, `UserProfilePage.css:674-677`).

Желательно до выкладки закрыть 🟡 1–7 (особенно 🟡 4 — гонка разбора при обновлении фильтра, 🟡 1/2/3/5 — защита от неполных ответов и 🟡 6 — флейковый e2e) и рассмотреть 🟡 8; ⚪ 1–6 — необязательные улучшения.

---

## Повторная проверка (2026-12-23)

Срез: `feature/branches`, рабочее дерево (HEAD `603bd4d`) после исправлений. Изменения относительно первичного среза: `ProfileStatistics.css`, `ProfileStatistics.jsx`, `Club.css`, `Club.jsx`, `OpeningStats.jsx`, `OpeningStats.css`, `UserRecordsWidget.jsx`, `PhaseAccuracyWidget.jsx`, `UserProfilePage.css` (`min-width: 0`/`max-width: 100%` у `.user-profile-stat`), новый `frontend/src/openingStatsModel.js`, обновлённые `frontend/src/profileStatisticsModel.js`, `frontend/tests/profileStatistics.test.js`, новый `frontend/tests/openingStats.test.js`, `frontend/e2e/profileStatistics.spec.js`, новые `frontend/e2e/profileBlocks.spec.js` и `frontend/e2e/profileRegressions.spec.js`. Пересобран `frontend/dist` (`index-jOfIDQdt.css` / `index-DLc9NYU7.js`; старые ассеты предыдущего среза удалены).

### Как проверялось

- `git status --short`, `git diff --check` — чисто; чтение изменённых и новых файлов целиком, сверка правок с бэкендом (`backend/services/phase_accuracy.py:255-273`, `backend/services/skill_metrics.py:48-53`).
- `cd frontend && npm test` — **136 pass, 0 fail** (добавлены `openingStats.test.js` и расширенные `profileStatistics.test.js`).
- `cd frontend && npx playwright test e2e/profileStatistics.spec.js e2e/profileBlocks.spec.js e2e/profileRegressions.spec.js e2e/profileStats.spec.js --reporter=list` — **76 passed** (desktop + mobile, 25.3 с); полный прогон QA (156 pass) не перезапускался.
- `cd frontend && npx vite build --outDir /tmp/opencode/frontend-build-recheck --emptyOutDir` — успешно, хеши совпали с `frontend/dist` (`index-DLc9NYU7.js`, `index-jOfIDQdt.css`), `dist/index.html` ссылается на них.
- Браузерные замеры в Chromium против `vite preview` (1440×900 и 390×844/360×780, тёмная и светлая тема): вычисленные цвета полоски и легенды, `boxShadow`, геометрия `.profile-stats`/`.club--profile`/`.opening-stats`, `ariaSnapshot` списка семейств, отображение `win_percent: null` → «—» и лучшего результата.
- Точечная проверка дополнительной правки `PhaseAccuracyWidget` в Chromium тремя неполными payload'ами (`comparisons: {}`, `errors_per_100_moves: {}`, `topic_evidence: [null]`).

### Статусы находок первичного ревью

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🔴 1 | `.ps-stripe` невидима | **закрыто** | `ProfileStatistics.css:226-228`: `.profile-stats .wins/.draws/.losses { --dot: ... }` (область действия на весь компонент). В Chromium оба режима: `.ps-stripe span` — `rgb(118,207,169)` (dark) / `rgb(86,174,135)` (light), совпадает с `::before` легенды; e2e `profileBlocks.spec.js:620-668` явно проверяет «stripe matches legend» и не-прозрачность в обеих темах. |
| 🔴 2 | `.club-grid` прижат к левому краю | **закрыто** | `Club.css:313-319`: `margin-top: 0; margin-bottom: 0;` вместо `margin: 0`, горизонтальные `auto` больше не перебиваются. В Chromium 1440: `.profile-stats`, `.club--profile`, `.opening-stats` — `left: 160, width: 1120`; на 390/360 — `left: 12` и одинаковая ширина с соседними карточками; e2e `profileBlocks.spec.js:876-896` проверяет выравнивание и ширину на 1280. |
| 🟡 1 | `OpeningStats.formatPercent` (`0%` вместо «—», «—%») | **закрыто** | `openingStatsModel.js:3-9`: `null`/`undefined`/пустая строка/нечисло → «—», `%` только при числе; `OpeningStats.jsx:100-105,135,150` не дописывает `%` и считает лучший результат только по числовым `win_percent`. Unit-тесты `openingStats.test.js:5-14`; в браузере `win_percent: null` → «—», лучший результат `60%`; e2e `profileRegressions.spec.js:169-193`. |
| 🟡 2 | `normalizeAccuracy` на `[null]`/частичном списке | **закрыто** | `profileStatisticsModel.js:70-94`: фильтр до проверки длины, 4 этапа из fallback всегда, лишние этапы дописываются в конец (`phase-N`, `custom`). Тесты `profileStatistics.test.js:11-42,162-201` и e2e `profileStatistics.spec.js:756-809` (5 строк таблицы при `[null, 5, 'x', {}]`) проходят. |
| 🟡 3 | Слабый фильтр `pending` | **закрыто** | `profileStatisticsModel.js:118-126`: `mode` только из трёх, `number` — не `null`/пустое/boolean и `Number.isInteger && > 0`; `Infinity`, дроби, отрицательные, `0`, `""`, `null`, `true` отсеиваются. Тест `profileStatistics.test.js:203-226`; e2e с `pending: 'bad'` не падает. |
| 🟡 4 | Гонка «Разобрать оставшиеся» при обновлении фильтра | **закрыто** | `ProfileStatistics.jsx:221-246`: снимок `pending`, `job.total`/`progressTotal`, `analyze` не стартует при `loading`, кнопка одна и `disabled={loading || progress < 0}`, остановка проверяет `running.current`. E2e: разбор 3 партий по очереди (`:541-615`), остановка после текущей (`:617-657`), ошибка 503 и продолжение (`:659-699`), блокировка кнопки при `is-updating` (`:812-840`); фокус остаётся на кнопке «Остановить после партии» (`:586`). |
| 🟡 5 | Неполный `ProfileTrends` | **закрыто** | `Club.jsx:41-74`: `Array.isArray(rating?.items)`, фильтр нечисловых `rating`, проверка даты точки, `reportData` только объект, числовые поля через `Number(...) || 0`, `accuracy_by_phase` только объект, `weakest_phase` только строка; загрузка/ошибка/пусто получили `role=status`/`role=alert`, у секции рейтинга `aria-busy`, ссылка «Разобрать партию» скрывается без `game_id`. E2e `profileBlocks.spec.js:379-489,848-874` (частичный `{items:{}}`, `{period_days:7, weakest_phase:123}` — без `undefined`/`NaN`). |
| 🟡 6 | Таймерный e2e-флейк | **закрыто** | `profileStatistics.spec.js:117-146`: ожидание `maia3` управляется gate-промисом (`releaseMaia`), проверки старого `12` идут до `releaseMaia()`; аналогично gate-промисы в тестах гонок (`:373-456`), скелетона (`:458-501`), разбора (`:541-615`) и `profileBlocks`/`profileRegressions`. |
| 🟡 7 | Недостаток тестов | **закрыто** | Добавлены `profileBlocks.spec.js` (загрузка/ошибка/пусто/частичные ответы, темы, мобильные 390/360 в обеих темах, клавиатура/фокус, `aria-pressed`), `profileRegressions.spec.js` (длинный email, битые `phases`, `null`-строки активности, объявления состояний, отсутствие `%` у пустого `win_percent`), расширенный `profileStatistics.spec.js` (вся матрица 4×4 фильтров, гонки, разбор/остановка/ошибка) и unit-тесты `openingStats.test.js`; 136 unit + 76 профильных e2e проходят. Мобильное переполнение новых карточек теперь проверяется `profileBlocks.spec.js:672-754`. |
| 🟡 8 | `aria-label` на `div`, нет структуры списка | **закрыто** (с оговоркой) | `OpeningStats.jsx:116-145`: `<ul aria-label=...>` + `<li>`-карточки + `<h3><strong>…</strong></h3>`, у секций `aria-label="Ваши дебюты"`, loading — `aria-busy="true"`. В `ariaSnapshot` список и заголовки присутствуют (`list` → `listitem` → `heading` level 3), e2e `profileBlocks.spec.js:238-285,756-801` проходит. Нюанс с фактическим именем списка вынесен в новое ⚪ 1. |
| ⚪ 1 | Тень `.profile-stats` в светлой теме | **закрыто** | `ProfileStatistics.css:23`: `box-shadow: var(--ps-shadow)` в базовом правиле; в Chromium light — `rgba(25,52,43,0.07) 0px 10px 32px 0px`; e2e `profileBlocks.spec.js:619,641-649` проверяет различие тени тёмной/светлой тем. |
| ⚪ 2 | `--os-gold` и дубль `phase-shimmer` | **закрыто** | `grep`: `--os-gold` в `OpeningStats.css` удалён; анимация переименована в `opening-shimmer` (`OpeningStats.css:90,93`), в проекте она уникальна (`phase-shimmer` остался только в `PhaseAccuracyWidget.css:45-48`). |
| ⚪ 3 | Ошибка рефетча скрывает прежние данные | **принято** | Оставлено осознанным решением developer (детерминированный показ ошибки вместо устаревших данных под новым фильтром); `ProfileStatistics.jsx:289-298` без изменений, не является дефектом. |
| ⚪ 4 | Строки активности `UserRecordsWidget` | **закрыто** | `UserRecordsWidget.jsx:40-67`: `dayNumber`/`normalizeActivityRow` проверяют дату, `toCount` приводит счётчики к целому ≥0, строки с невалидной датой отбрасываются, `formatRange` защищён от пустых концов. E2e `profileRegressions.spec.js:87-101` (`games:[null]`, `puzzles:[null]`), `profileBlocks.spec.js:529-572` (нулевые дни/пустой массив). Остаточная мелочь — новое ⚪ 3. |
| ⚪ 5 | `role=status` внутри `aria-busy`, потеря фокуса | **частично закрыто** | Потеря фокуса устранена: кнопка разбора одна, при переходе в «Остановить после партии» фокус сохраняется (e2e `profileStatistics.spec.js:580-586`). `aria-busy` на секции вокруг `.ps-sr role="status"` оставлен осознанно «для совместимости с контрактом тестов» (`ProfileStatistics.jsx:252,285-287`) — тонкость озвучивания в части AT остаётся, но это не регрессия. |
| ⚪ 6 | Зависимость `OpeningStats` от токена | **закрыто** | `OpeningStats.jsx:11,44`: `const token = getAccessToken()`, эффект зависит от `[revision, token]` — при появлении/смене токена компонент перезапросит статистику. |

### Новые находки повторной проверки

#### 🟡 1. Нормализация `PhaseAccuracyWidget` неполная: часть битых вложенных полей всё ещё обнуляет страницу профиля

`frontend/src/components/PhaseAccuracyWidget.jsx:325-344` (новая нормализация), `:162,178` (`PhaseComparison`), `:191-199` (`PhasePractice`), `:456-466` (`errors`/`errors_per_100_moves`), `:69` (`scoredLabel`)

Дополнительная правка закрывает только `phases: {}` и `phases: [null]` (это закреплено `profileRegressions.spec.js:63-85`), но `data.comparisons`, значения `errors`, `errors_per_100_moves` и элементы `topic_evidence`/`focus_topics` не нормализуются. В Chromium проверено: при валидной фазе и

- `comparisons: {}` → `TypeError: t?.find is not a function` (`:162`);
- `errors_per_100_moves: {}` → React error #31 при рендере объекта (`:466`);
- `topic_evidence: [null]` → `TypeError: Cannot read properties of null (reading 'slug')` (`:197`)

во всех трёх случаях `#root` становится пустым — падает вся страница `/profile`, то есть тот же класс дефекта, что и в исходной задаче. Кроме того, `moves_scored: Number(phase.moves_scored) || 0` (`:334`) при неполном payload'е без `moves_scored`, но с `moves_evaluated`, обнуляет fallback `phase.moves_scored ?? phase.moves_evaluated` в `scoredLabel` (`:69`) — подпись станет «Нет оценок» вместо числа ходов. На нормальном ответе бэкенда (`backend/services/skill_metrics.py:48-53`, `backend/services/phase_accuracy.py:255-273`) поля присутствуют и регрессии нет — e2e `profileStats.spec.js` и `profileBlocks.spec.js` проходят.

Предложение: нормализовать `comparisons` (только массив, элементы с числовым `days` и массивом `phases`), `errors_per_100_moves` (конечное число или `null`), значения `errors` (числа ≥0), фильтровать `topic_evidence` по объекту со строковым `slug`/`title`, а для `moves_scored` сохранять `null`/исходное значение при отсутствии, чтобы fallback на `moves_evaluated` продолжал работать. Инвариант для `profileRegressions.spec.js`: каждый из трёх payload'ов выше не даёт `pageerror`, оставляет `.profile-stats` в DOM; `{phases:[{key:'opening', moves_evaluated:12}]}` показывает «12 ходов».

#### ⚪ 1. У списка семейств `OpeningStats` фактическое доступное имя — «Ваши дебюты», а не «Статистика по семействам дебютов»

`frontend/src/components/OpeningStats.jsx:116-120` (`aria-label` + `aria-labelledby`), также `:50-51`, `:85-89`, `:108`

По правилам ARIA `aria-labelledby` имеет приоритет над `aria-label`, поэтому у `<ul>` с обоими атрибутами доступное имя берётся из `h2#opening-stats-title` — «Ваши дебюты». В Chromium: `getByRole('list', { name: 'Статистика по семействам дебютов' })` — 0 элементов, `getByRole('list', { name: 'Ваши дебюты' })` — 1; `ariaSnapshot` списка: `list "Ваши дебюты"`. На `section` дублирование безвредно (оба указывают на тот же текст), но у `ul` задуманная подпись теряется; e2e `profileBlocks.spec.js:779-781` проверяет только наличие одного из атрибутов, а не итоговое имя.

Предложение: оставить у `ul` только один способ именования — либо `aria-labelledby="opening-stats-title"` (тогда убрать `aria-label`), либо `aria-label="Статистика по семействам дебютов"` без `aria-labelledby`; на `section` достаточно `aria-labelledby` (или `aria-label`). В e2e проверять `getByRole('list', { name: … })` с ожидаемым именем.

#### ⚪ 2. Мёртвый класс `.ps-content.is-stale`

`frontend/src/components/ProfileStatistics.css:154-156`

Правило `.ps-content.is-stale { opacity: 0.55; }` осталось от промежуточного варианта, но в `ProfileStatistics.jsx:299` используется только `is-updating`. Удалить класс или задействовать, если он планировался для отдельного состояния.

#### ⚪ 3. Мелкие остатки валидации в `ProfileTrends` и `UserRecordsWidget`

`frontend/src/components/Club.jsx:41-43`, `frontend/src/components/UserRecordsWidget.jsx:35-37,47-50`

- `Club.jsx:42`: `Number.isFinite(Number(item.rating))` пропускает `rating: null`/`""`/`true` (→ 0/0/1); частичный ответ `{items:[{rating:null, created_at:...}]}` покажет героя «0» вместо пустого состояния. Стоит явно отсекать `null`/`undefined`/пустую строку/boolean до `Number`.
- `UserRecordsWidget.formatRange("bad", "2026-12-14")` вернёт «С  по 14 дек», потому что `starts_on`/`ends_on` из `activity` не проверяются на валидность даты (проверяется только `!start || !end`); `toCount(true)` даёт 1. Мелочи для экстремально битых payload'ов, не блокируют.

### Проверено, регрессий не внесено

- **🔴 1 / 🔴 2 / ⚪ 1 / ⚪ 2**: значения и геометрия перепроверены в Chromium (см. таблицу статусов), темы и выравнивание дополнительно закреплены e2e `profileBlocks.spec.js:595-670,876-896`.
- **`ProfileStatistics`**: `normalizeAccuracy`/`pending` соответствуют тестам и контракту; кнопка разбора/остановки — один элемент, фокус не теряется, прогресс использует `progressTotal`, при `loading` кнопка заблокирована; гонки фильтров и разбора покрыты e2e; `sfedu-reviews-updated` по-прежнему диспатчится один раз после разбора и слушается `PhaseAccuracyWidget`/`ProgressWidget`.
- **`OpeningStats`**: модель `formatWinPercent`/`gamesLabel` вынесена и покрыта unit-тестами; `bestResult` только по числам; `null win_percent` → «—» без `%`; `opening-shimmer` уникален; тема и мобильная раскладка проверены в браузере и e2e. Структура `ul/li/h3` валидна, доступное имя списка — см. новое ⚪ 1.
- **`Club.jsx`**: нормализация `rating.items`, даты точки, `parent-report`, фильтрация `accuracy_by_phase`, `weakest_phase`-строка, `aria-busy`/`role=status`/`role=alert`, скрытие ссылки без `game_id`; e2e на переключение периодов, ошибки 500 и частичные payload'ы проходят. Скоростное переключение `week → month` с отложенным `week`-ответом не затирает `month` (e2e `profileBlocks.spec.js:444-455`).
- **`UserRecordsWidget`**: `normalizeActivityRow`/`toCount`/`dayNumber`, `aria-busy` + `role=status` у загрузки, `role=alert` у ошибки, пустой период, `null`-строки, длинный email в карточке профиля (`profileRegressions.spec.js:34-61`) — проходят; `profileStats.spec.js` (14/7 дней, «Партии/Задачи», тултипы) не сломан.
- **`PhaseAccuracyWidget` (дополнительная правка)**: на нормальном payload'е поведение не изменилось (136 unit + профильные e2e, включая `profileStats.spec.js`, проходят); `phases: {}` и `[null]` больше не роняют страницу; остаточные битые вложенные поля — новое 🟡 1.
- **`UserProfilePage.css`**: `min-width: 0` и `max-width: 100%` у `.user-profile-stat`, длинный email не выходит за вьюпорт на 390/360 (e2e `profileRegressions.spec.js:34-61`); мобильные правила `mobile.css` не конфликтуют с новыми правками.
- **Сборка/тесты**: `npm test` — 136/136; профильные Playwright-спеки — 76/76 (desktop + mobile); пересборка совпадает с `frontend/dist` (`index-jOfIDQdt.css` / `index-DLc9NYU7.js`); `git diff --check` чистый.

### Ограничения повторной проверки

- Браузерная проверка — только Chromium (Playwright), без Firefox/Safari и скринридера; контраст не измерялся. Полный набор e2e (156 pass по отчёту QA) не перезапускался — прогнаны только 4 профильных spec-файла (76 pass).
- Бэкенд не запускался; форма ответов сверена по коду `backend/services/phase_accuracy.py`, `skill_metrics.py`, `profile_statistics.py`, `opening_stats.py`, `user_records.py`, `parent_report.py` и мокам.
- В рабочем дереве появились untracked `docs/design-reviews/assets/profile-fixes/` (артефакты design-review, не из среза и не ревьюировались); `frontend/e2e/__explore*.spec.js` из первого прохода удалены. Новые исходники/тесты/e2e и новые ассеты `frontend/dist/assets/*` сейчас untracked — при коммите их нужно добавить через `git add`; `docs/reviews/2026-12-23-profile-fixes.md` также ещё не в индексе.
- `frontend/dist/*` как код не ревьюился: проверены воспроизводимость сборки и совпадение хешей.

### Новый вердикт

**Можно мержить.** Все 🔴 1–2 и 🟡 1–8 первичного ревью закрыты (🟡 8 — с оговоркой про имя списка, вынесенной в ⚪ 1), ⚪ 1–2, 4, 6 закрыты, ⚪ 3 принято как осознанное решение, ⚪ 5 закрыто по фокусу и оставлено по `aria-busy` осознанно. Регрессий от исправлений не найдено: сборка совпадает с `dist`, 136 unit- и 76 профильных e2e-тестов проходят. Новое 🟡 1 (неполная нормализация `PhaseAccuracyWidget` — битые `comparisons`/`errors_per_100_moves`/`topic_evidence` всё ещё могут обнулить страницу) и ⚪ 1–3 желательно закрыть отдельной правкой, но они не блокируют мерж: нормальный контракт бэкенда не затронут, а дефект существовал и до этого среза.

---

## Проверка после design review (2026-12-23)

Срез: `feature/branches`, рабочее дерево поверх `603bd4d` — финальный пакет правок по design review. Изменены `ChessAccountVerificationPanel.jsx/.css`, `ChessAccountsSection.jsx/.css`, `UserProfilePage.jsx/.css`, `PhaseAccuracyWidget.jsx/.css`, `ProgressWidget.jsx/.css`, `RatingBandProgress.css`, `Club.jsx/.css`, `UserRecordsWidget.jsx/.css`, `OpeningStats.jsx/.css`, `home.css`, `light.css`; расширен `frontend/e2e/profileRegressions.spec.js`. Пересобран `frontend/dist`: `index-Blcv5Jq6.css` / `index-2qfMVYIs.js` (старые ассеты предыдущего среза удалены). В дереве также лежат untracked `docs/design-reviews/2026-12-23-profile-fixes.md` и `docs/design-reviews/assets/profile-fixes/` — артефакты design review, в код-срез не входят и не ревьюировались.

### Как проверялось

- `git status --short`, `git diff --check` — чисто; чтение изменённых JSX/CSS целиком, сверка с `theme.css`/`light.css`/`mobile.css` и бэкендом (`backend/services/phase_accuracy.py:205-273`, `skill_metrics.py:40-70`); проверка баланса скобок `home.css` и порядка правил в собранном CSS.
- `cd frontend && npm test` — **136 pass, 0 fail**.
- `cd frontend && npx playwright test e2e/profileStatistics.spec.js e2e/profileBlocks.spec.js e2e/profileRegressions.spec.js e2e/profileStats.spec.js --reporter=list` — **86 passed** (desktop + mobile, 23.9 с); полный набор 156 тестов по отчёту QA не перезапускался.
- `cd frontend && npx vite build --outDir /tmp/opencode/frontend-build-final --emptyOutDir` — успешно, хеши совпали с `frontend/dist` (`index-Blcv5Jq6.css` / `index-2qfMVYIs.js`).
- Chromium против `vite preview`:
  - `/profile` в тёмной и светлой теме с моками weakness-топиков (`strength_level: "average"`), difficulty, phase-accuracy, records, opening-stats, parent-report — вычисленные цвета `ProgressWidget`/skill-tag, `OpeningStats`, ошибок страницы нет;
  - `/training` в тёмной и светлой теме с пользователем `elo: 2000` и моком `/api/learning/level-progress` (продвинутая стена `training-register-wall`) — вычисленные цвета `RatingBandProgress`;
  - шапка на `/` и `/profile` при ширинах 641, 700, 768, 820px — `top-bar.scrollWidth === clientWidth`, элементов за вьюпортом нет.

### Статусы находок предыдущих итераций

| Находка | Статус | Что проверено |
|---|---|---|
| 🔴 1–2, 🟡 1–8, ⚪ 1–2, ⚪ 4, ⚪ 6 первичного ревью | **закрыто** (подтверждено) | Код и тесты не откатились; e2e `profileBlocks.spec.js:595-670,876-896` и `profileRegressions.spec.js:63-250` проходят; сборка совпадает с `dist`. |
| 🟡 1 повторной проверки (`PhaseAccuracyWidget`: `comparisons`/`errors_per_100_moves`/`topic_evidence`, `moves_scored` fallback) | **закрыто** | Финальный `PhaseAccuracyWidget.jsx:335-419`: нормализуются `phases` (включая `errors` по трём ключам, `errors_per_100_moves`, `topic_evidence`, `focus_topics`), `moves_scored` с fallback на `moves_evaluated`, `comparisons` (массив, `phases`-массив, числовые поля), `PhaseComparison` использует нормализованный список и безопасные `date`/`fmt`. Тесты `profileRegressions.spec.js:206-250` (битые `comparisons`, `errors`, `errors_per_100_moves`, `topic_evidence`, `moves_scored: 0, moves_evaluated: 8` → «8 ходов») проходят; `profileStats.spec.js` не сломан. |
| ⚪ 1 повторной проверки (`OpeningStats` имя списка) | **закрыто** | В `OpeningStats.jsx` `aria-labelledby` убран; у `ul` только `aria-label="Статистика по семействам дебютов"`; в браузере `aria-label` списка равен ожидаемому, `ariaSnapshot` — `list "Статистика по семействам дебютов"`. |
| ⚪ 2 повторной проверки (`.ps-content.is-stale`) | **закрыто** | В `ProfileStatistics.css`/`.jsx` класса больше нет (`grep` пуст). |
| ⚪ 3 повторной проверки (`Club` `rating: null`, `formatRange("bad", ...)`) | **закрыто** | `Club.jsx:41-51` явно отсекает `null`/`undefined`/`""`/boolean у `rating`; `UserRecordsWidget.jsx:35-40` проверяет оба конца через `formatDay` и возвращает `""`, если дата невалидна. |

### Новые находки проверки после design review

#### 🔴 1. Хардкод `#526b61` в `RatingBandProgress.css` ломает контраст в тёмной теме на `/training` (продвинутая стена)

`frontend/src/components/RatingBandProgress.css:26-31,43-47,67-72`; тёмные переопределения есть только для `.training-hero` (`theme.css:1327-1362`) и `.user-profile-page` (`UserProfilePage.css:610-630`)

В финальном пакете вторичный текст карточки рейтинга получил базовый `color: #526b61` (вместо наследуемого цвета с `opacity`). Для профиля и для `.training-hero` тёмные цвета заданы, но `RatingBandProgress` используется ещё и на стене продвинутого уровня `/training` (`TrainingPage.jsx:1547-1549`, `training-register-wall`, вне `.training-hero`) — там остаётся только общее тёмное правило `theme.css:1867` (`color: var(--sf-ink)` на контейнере), которое перебивается явным цветом на дочерних элементах. В браузере при `data-theme="dark"` на `/training` с `elo: 2000`: `.rating-band-progress__title > span`, `.rating-band-progress__rating small`, `.rating-band-progress__caption` вычисляются как `rgb(82, 107, 97)` на тёмной поверхности панели (текст панели — `rgb(246, 244, 239)`), т.е. контраст ≈3:1 для кегля 10–12px (раньше эти элементы наследовали светлый `--sf-ink` с `opacity` и читались). Тёмная тема — тема по умолчанию (`theme.js:8-9`), так что регрессия видна обычным пользователям с рейтингом ≥2000 без специальных условий.

Предложение: не хардкодить цвет в базе или добавить общие тёмные правила в `theme.css` рядом с `:root[data-theme="dark"] .rating-band-progress` (например, `__title > span`, `__rating small`, `__caption` → `var(--sf-muted)` / `var(--sf-muted-2)`), либо перевести эти цвета на CSS-переменные карточки с тёмными значениями. Инвариант для e2e: при `elo: 2000`, `data-theme="dark"` и моке `/api/learning/level-progress` вычисленный `color` у `.training-register-wall .rating-band-progress__caption` (и `__title > span`, `__rating small`) не равен `rgb(82, 107, 97)` и совпадает с ожидаемым светлым muted-цветом.

#### 🔴 2. `.progress-topic small { color: #526b61 }` перебивает `.skill-tag` и оставляет тёмный текст в тёмной теме профиля

`frontend/src/components/ProgressWidget.css:316`, `frontend/src/components/PhaseAccuracyWidget.css:393-395`, `frontend/src/components/UserProfilePage.css:622`

Правило `.progress-topic small` (специфичность `(0,1,1)`) сильнее базового `.skill-tag` (`(0,1,0)`), поэтому для тегов с `data-level="average"`/`"insufficient"` (уровни `strong`/`very_strong`/`weak`/`very_weak` перебивают его через `.skill-tag:is(...)` `(0,2,0)`) цвет `.skill-tag` теперь `#526b61`. Тёмное переопределение в `UserProfilePage.css:622` покрывает только `.progress-topic > small` (прямой потомок — это подсказка об ошибках в партиях, `ProgressWidget.jsx:237`), а вложенный в `.progress-topic__name` `<small className="skill-tag">` (`ProgressWidget.jsx:219-221`) под него не попадает. В Chromium на `/profile` в тёмной теме с темой `strength_level: "average"`: `.progress-topic .skill-tag` — `rgb(82, 107, 97)` на тёмной поверхности виджета при `.progress-topic__name` — `rgba(246, 244, 239, 0.62)`; тот же ≈3:1 контраст для 11–12px. В светлой теме цвет стал более приглушённым (`#526b61` вместо наследуемого тёмного), но остаётся читаемым; в тёмной — регрессия относительно прежнего наследования от `.progress-topic__name` (раньше у `.progress-topic small` не было `color`, и `.skill-tag` наследовал светлый muted).

Предложение: сузить селектор до прямого потомка — `.progress-topic > small { color: #526b61; ... }` (это совпадёт и с существующим правилом `.progress-topic-list .progress-topic > small` в `ProgressWidget.css:323`, и с тёмным переопределением `.progress-topic > small` в `UserProfilePage.css:622`; тёмный список тогда сам заработает), либо исключить тег: `:not(.skill-tag)`. Инвариант для e2e: в тёмной теме `/profile` с топиком `strength_level: "average"` вычисленный `color` у `.progress-topic .skill-tag` светлый (совпадает с `.progress-topic__name` / `var(--profile-muted)`), а для `strong`/`weak` сохраняются `--skill-up`/`--skill-down`.

### Проверено, регрессий не внесено (кроме найденных выше)

- **`home.css` (641–820px).** Баланс скобок файла проверен (глубина 0, отрицательных нет); новый `@media (min-width: 641px) and (max-width: 820px)` идёт после существующего `@media(max-width:820px)` и до `@media(max-width:640px)`, меняет только размеры/отступы `.top-bar`, логотипа, `.top-nav`, `.topbar-gigacoins`, `.user-name`, `.theme-toggle`; цвета не трогает. В Chromium на `/` и `/profile` при 641, 700, 768, 820px `top-bar.scrollWidth === clientWidth`, элементов за вьюпортом нет; на ≤760px более поздний `mobile.css` перекрывает правила как раньше; e2e `profileRegressions.spec.js:321-362` (768px) проходит. Базовые классы `.top-bar`/`.top-nav`/`.gigachess-logo` не переписаны — регрессий на других страницах не найдено.
- **Общие CSS-файлы.** `Club.css` — только добавленный блок `.club--profile` в конце (базовые `.club`, `.club-grid`, `.club.arena`, `.goods`, `.archive-tools` не изменены); кастомный range/track/thumb и `club-hero-row` ограничены `.club--profile`; арена/магазин не затронуты. `UserRecordsWidget.css` — только focus-ring колонки (светлый `#8a5f16`, тёмный `#ca9845`); `light.css` — только `:root[data-theme="light"]` (тёмные цвета записей не тронуты). `ProgressWidget`/`PhaseAccuracyWidget`/`ChessAccountsSection` используются только на `/profile`; `RatingBandProgress` — на `/profile` и `/training` (найден 🔴 1).
- **`ChessAccountsSection`/`ChessAccountVerificationPanel`.** Скелетон с `aria-busy` и `role="status"` до завершения `Promise.allSettled`, без ложных карточек «Не подключён»; `identity-text` с `min-width: 0`/`flex`/`overflow`, `username max-width: 100%`, `grid-template-columns: minmax(0, 1fr)`; мобильные кнопки/поля 40px, focus-visible кольца, `chess-account-shimmer` уникален и отключается `prefers-reduced-motion`. В собранном CSS `.chess-account-skeleton` идёт после `.chess-account-card--profile` (позиции 186525 > 176131), поэтому светлый фон скелетона не перебивается; тёмное правило `:root[data-theme="dark"] .chess-account-card.chess-account-skeleton` специфичнее базового; тёмные цвета account-карточек/бейджей/trust/meta/placeholder уже есть в `theme.css:2377-2444,2516-2528`. E2e: длинный ник (390/360) и состояние загрузки аккаунтов проходят (`profileRegressions.spec.js:254-320`).
- **`UserProfilePage.jsx/.css`.** 2 колонки статов на 761–980px и 1 колонка ≤760px (не пересекаются); `min-width: 0`/`max-width: 100%` у статов; новые цвета вторичного текста в светлой теме и общий тёмный `:is(...)`-список в `UserProfilePage.css:610-633`, покрывающий `user-profile-stat span`, `user-profile-muted`, `section-heading p`, `progress-*`, `rating-band-progress-*`, `phase-accuracy-*` (кроме вложенного `.skill-tag` — см. 🔴 2); `role="status"/"alert"` уведомлениям логина/привязки и `role="alert"` ошибке профиля; e2e длинного email и 768px (шапка/статы без обрезки) проходят.
- **`PhaseAccuracyWidget.jsx/.css`.** Финальная нормализация устойчива к `{}`/`[null]`/битым `comparisons`/`errors`/`errors_per_100_moves`/`topic_evidence`; фоллбэк `moves_scored → moves_evaluated` проверен e2e (`8 ходов`); роли loading/error/empty (`aria-busy`, `role=status/alert`), `role=group` у summary, отдельный focus-visible ring точки графика (в т.ч. тёмный), проценты в `aria-label`/`title`/summary через `ru-RU`; тёмные переопределения для новых цветов (`--phase-muted`, grid text, axis, ошибки) есть в `theme.css`/`UserProfilePage.css`; `profileStats.spec.js` и новые регрессионные тесты проходят.
- **`ProgressWidget.jsx/.css`.** Loading — `role=status`/`aria-busy`, ошибка — `role=alert` с рабочей кнопкой «Повторить» (`onClick={load}`, `load` — `useCallback`), тёмный цвет `.progress-widget--error`; новые базовые цвета direct-child элементов покрыты тёмным списком в `UserProfilePage.css` (кроме вложенного `.skill-tag` — 🔴 2); тёмная плашка `progress-topic__difficulty` добавлена.
- **`Club.jsx/.css`.** Слайдер скрывается при одном пункте (`rows.length > 1`), `aria-valuetext` с датой/рейтингом, `aria-live="polite"` у hero-строки, `aria-busy` у секции отчёта, `role=status` у пустых/загрузочных состояний, `aria-label` у `progress`; нормализация rating/parent-report и фильтр `null`/`""`/boolean; кастомный range в обеих темах и focus-visible; e2e переключений периода/ошибок/частичных payload’ов и выравнивания проходят.
- **`UserRecordsWidget.jsx/.css` + `light.css`.** `compactCount` (4-значные → `1,9k`, e2e проверяет отсутствие перекрытия подписей), пустой график рендерит `aria-hidden`-колонки вместо фокусируемых кнопок, сообщение пустого периода — `role=status`, loading — `aria-busy`/`role=status`, строки активности нормализуются, `formatRange` проверяет обе даты; focus-ring колонки светлый/тёмный; светлые цвета вторичного текста в `light.css` стали контрастнее, тёмные базовые значения `UserRecordsWidget.css` не изменены; `profileStats.spec.js` (14/7 дней, «Партии/Задачи», тултипы) и `profileBlocks`/`profileRegressions` проходят.
- **`OpeningStats.jsx/.css`.** Лишние `aria-labelledby` убраны, у `ul` остался `aria-label` («Статистика по семействам дебютов»), заголовки 24px в загрузке/ошибке/пустоте/данных; модель и e2e не сломаны.
- **Сборка/тесты**: `npm test` — 136/136; профильные Playwright-спеки — 86/86 (desktop + mobile); пересборка совпадает с `frontend/dist` (`index-Blcv5Jq6.css` / `index-2qfMVYIs.js`); `git diff --check` чистый.

### Ограничения проверки после design review

- Браузерная проверка — только Chromium (Playwright), без Firefox/Safari и скринридера; контраст оценён по вычисленным цветам (для `#526b61` на тёмной поверхности ≈3:1), без полного WCAG-аудита. Полный набор e2e (156 pass по отчёту QA) не перезапускался — прогнаны 4 профильных spec-файла (86 pass).
- Бэкенд не запускался; формы ответов сверены по коду сервисов и мокам. Проверка `/training` выполнена с моком `/api/learning/level-progress` и `elo: 2000` (ветка `training-register-wall`), без реального бэкенда.
- Новые исходники/тесты/e2e и новые ассеты `frontend/dist/assets/*` остаются untracked — при коммите нужен `git add`; `docs/design-reviews/2026-12-23-profile-fixes.md` и `docs/design-reviews/assets/profile-fixes/` — артефакты design review, не из код-среза; `docs/reviews/2026-12-23-profile-fixes.md` тоже ещё не в индексе.
- `frontend/dist/*` как код не ревьюился: проверены воспроизводимость сборки и совпадение хешей.

### Новый вердикт

**Нужны правки.** Закрыть два регрессионных дефекта тёмной темы (оба — точечные CSS-правки):

- 🔴 1 — `RatingBandProgress.css:26-31,43-47,67-72` + отсутствие общих тёмных правил для `__title > span`, `__rating small`, `__caption` вне `.training-hero`/`.user-profile-page`: на `/training` (продвинутая стена, `elo ≥ 2000`) тёмный текст `#526b61` на тёмной панели;
- 🔴 2 — `ProgressWidget.css:316` (`.progress-topic small`) перебивает `.skill-tag` с `data-level="average"/"insufficient"`, а тёмное переопределение в `UserProfilePage.css:622` покрывает только `.progress-topic > small`: в тёмной теме профиля тег уровня тёмный на тёмном. Сузить селектор до `.progress-topic > small` (или `:not(.skill-tag)`).

Остальные находки всех предыдущих итераций закрыты, иных регрессий (включая `home.css` на 641–820px, общие `Club.css`/`UserRecordsWidget.css`/`light.css` и `/training` в `training-hero`) не найдено; после закрытия 🔴 1–2 пакет можно мержить.

---

## Точечная перепроверка 🔴 1–2 (2026-12-23)

Срез: `feature/branches`, рабочее дерево поверх `603bd4d`. Изменения после предыдущей проверки: `ProgressWidget.css` (`.progress-topic small` → `.progress-topic > small { color: #526b61; font-size: 11px; opacity: 1; }`), `UserProfilePage.css` (в тёмном списке оставлен только `.progress-topic > small`), `theme.css:1877-1882` (общие тёмные правила для `.rating-band-progress__title > span`, `.rating-band-progress__rating small`, `.rating-band-progress__caption` рядом с `:root[data-theme="dark"] .rating-band-progress`). Пересобран `frontend/dist`: `index-r3Y8x34r.css` / `index-BRjhc-rF.js`.

### Как проверялось

- `git diff --check` — чисто; чтение изменённых мест `ProgressWidget.css`, `UserProfilePage.css`, `theme.css`, сверка специфичности с правилами `.training-hero` (`theme.css:1327-1362`) и `.user-profile-page` (`UserProfilePage.css:610-633`).
- `cd frontend && npm test` — **136 pass, 0 fail**.
- `cd frontend && npx playwright test e2e/profileStatistics.spec.js e2e/profileBlocks.spec.js e2e/profileRegressions.spec.js e2e/profileStats.spec.js --reporter=list` — **86 passed** (desktop + mobile); полный прогон (166 pass по отчёту) не перезапускался.
- `cd frontend && npx vite build --outDir /tmp/opencode/frontend-build-recheck2 --emptyOutDir` — успешно, хеши совпали с `frontend/dist` (`index-r3Y8x34r.css` / `index-BRjhc-rF.js`).
- Chromium против `vite preview`:
  - `/profile`, тёмная и светлая темы, моки `weaknesses.topics` со всеми шестью `strength_level` (`insufficient`, `very_weak`, `weak`, `average`, `strong`, `very_strong`) и `phase-accuracy` с теми же уровнями — вычисленные `color` у `.progress-topic .skill-tag`, `.phase-accuracy__summary-item .skill-tag` и подсказки `.progress-topic > small`, `pageerror` нет;
  - `/training`, `elo: 2000`, мок `/api/learning/level-progress`, ветка `training-register-wall`, тёмная и светлая темы — вычисленные цвета и `opacity` у `__title > span`, `__rating small`, `__caption`.

### Статусы 🔴 предыдущей проверки

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🔴 1 | `RatingBandProgress` в тёмной теме на `/training` (продвинутая стена) | **закрыто** | `theme.css:1877-1882` задаёт `color: var(--sf-muted); opacity: 1` для трёх селекторов. В Chromium на `/training` (`elo: 2000`, `data-theme="dark"`) `.training-register-wall .rating-band-progress__title > span`, `__rating small`, `__caption` вычисляются как `rgba(246, 244, 239, 0.7)` на тёмной панели (текст панели `rgb(246, 244, 239)`), `opacity: 1` — контраст восстановлен; в светлой теме осталось `rgb(82, 107, 97)`. Специфичность общих правил `(0,3,1)` ниже `.training-hero .rating-band-progress...` `(0,4,1)`, поэтому шапка обучения сохраняет свои тёмные цвета (`--sf-gold`/`--sf-muted-2`/`--sf-muted`); профильный override `(0,4,1)` в `UserProfilePage.css` тоже остаётся приоритетным. |
| 🔴 2 | `.progress-topic small` перебивает `.skill-tag` в `ProgressWidget` | **закрыто** | `ProgressWidget.css:316` теперь `.progress-topic > small` — matches только прямой потомок (подсказка об ошибках в партиях, `ProgressWidget.jsx:237`), вложенный `<small className="skill-tag">` внутри `.progress-topic__name` (`ProgressWidget.jsx:219-220`) не затрагивается; лишний `.progress-topic small` из тёмного списка `UserProfilePage.css` убран, `.progress-topic > small` там остался. В Chromium на `/profile` (`data-theme="dark"`): `ProgressWidget` — `insufficient`/`average` → `rgba(246, 244, 239, 0.62)` (как `.progress-topic__name`), `weak`/`very_weak` → `rgb(255, 173, 149)` (`--skill-down`), `strong`/`very_strong` → `rgb(147, 232, 192)` (`--skill-up`), подсказка `.progress-topic > small` → `rgba(246, 244, 239, 0.62)`. В светлой теме: `insufficient`/`average` → `rgb(32, 51, 45)` (наследование от `.progress-topic__name`), `weak`/`very_weak` → `rgb(163, 66, 40)`, `strong`/`very_strong` → `rgb(20, 109, 76)`, подсказка → `rgb(82, 107, 97)`. `.phase-accuracy .skill-tag` (свои `--phase-muted`/`--skill-*`) также корректен во всех шести уровнях в обеих темах. |

### Проверено, новых регрессий нет

- Изменения точечные: `.progress-topic > small` совпадает с существующим правилом `.progress-topic-list .progress-topic > small` (`ProgressWidget.css:323`) и с тёмным переопределением; на другие элементы `ProgressWidget` не влияет. Общие тёмные правила `RatingBandProgress` не перебивают `.training-hero` (меньшая специфичность) и профильный вариант; цвета `RatingBandProgress` в светлой теме не менялись.
- Остальные находки всех предыдущих итераций остаются закрытыми; `home.css`, `Club.css`, `UserRecordsWidget.css`, `light.css` и прочие файлы в этом срезе не менялись.
- `npm test` 136/136; профильные Playwright-спеки 86/86; сборка совпадает с `frontend/dist` (`index-r3Y8x34r.css` / `index-BRjhc-rF.js`); `git diff --check` чистый.

### Ограничения перепроверки

- Chromium only, без Firefox/Safari и скринридера; контраст оценён по вычисленным цветам (в тёмной теме теперь светлый muted-цвет на тёмном фоне), без полного WCAG-аудита. Полный e2e на 166 тестов не перезапускался — прогнаны 4 профильных spec-файла (86 pass). Бэкенд не запускался; `/training` проверен с моками.
- Новые исходники/тесты/e2e и `frontend/dist/assets/*` по-прежнему untracked — нужен `git add`; `docs/design-reviews/*` и `docs/reviews/2026-12-23-profile-fixes.md` тоже не в индексе. `frontend/dist/*` как код не ревьюился, проверены воспроизводимость сборки и хеши.

### Итоговый вердикт

**Можно мержить.** Оба 🔴 (тёмная тема `RatingBandProgress` вне `.training-hero`/`.user-profile-page` и перекрытие `.skill-tag` в `ProgressWidget`) закрыты и подтверждены в Chromium для всех уровней `data-level` в обеих темах; новых регрессий не найдено, все находки всех итераций закрыты или приняты осознанно. Тесты (136 unit, 86 профильных e2e) и сборка согласованы с `frontend/dist`.
