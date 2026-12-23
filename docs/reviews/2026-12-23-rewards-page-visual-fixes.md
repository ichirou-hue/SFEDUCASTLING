# Ревью: визуальная правка /rewards — заголовки, мобильный лидерборд и «Недельный план обучения»

Ветка: `feature/branches`, незакоммиченные изменения (рабочее дерево, HEAD `eb18256`). Дата: 2026-12-23.

## Контекст правки

Чисто визуальная доработка страницы `/rewards` («Награды»), контракты API и бэкенд не менялись:

1. **`Club.css`** — удалены все устаревшие правила `.rewards-page` (переменные, поверхности `> section`, `h2`, `p`, `button`, `select`, таблица лидерборда, фильтры, `.week-plan ul/li/a`), которые перебивали стили новых компонентов. Правила `.club`, `.club-grid`, `.club.arena`, `.archive-tools` сохранены.
2. **`Achievements.css`, `DailyQuests.css`, `Leaderboard.css`** — заголовкам `h2` заданы `font-family: var(--font-ui)`, `font-weight: 700`, `line-height: 1.2`, чтобы после удаления `.rewards-page h2` они выглядели одинаково.
3. **`Leaderboard.css`** — на `max-width: 560px` таблице заданы `table-layout: fixed` и фиксированные ширины колонок места (56px) и значения (78px), уменьшен `gap` у игрока; в `theme.css` добавлен тёмный стиль `option` у `.leaderboard-select`.
4. **`WeekPlan.jsx` + новый `WeekPlan.css`** — блок «Недельный план обучения» переработан: шапка с подзаголовком, состояния загрузки/ошибки/пустоты, карточки с иконкой, `why`, чипом `target` и ссылкой-действием; отмена запроса при размонтировании; маршруты те же (`/play`, `/puzzles`, `/review`).
5. **`theme.css`** — `.week-plan` добавлен в общие тёмные карточки и заголовки, для него определены все `--wp-*`-переменные (18 штук).

Затронутые файлы `frontend/src`: `components/Club.css`, `components/Achievements.css`, `components/Leaderboard.css`, `components/DailyQuests.css`, `components/WeekPlan.jsx`, `components/WeekPlan.css` (новый), `theme.css`. Пересобран `frontend/dist/*` (новые `index-CAWijOcZ.css`/`index-CTRH2i4O.js`, старые удалены) — сам артефакт не ревьюился.

## Как проверялось

- `git status --short`, `git diff` по всем изменённым файлам `frontend/src`, `git diff --check` — чисто; чтение изменённых файлов целиком.
- `grep` по `rewards-page`, `.club`, `.club-grid`, `.club.arena`, `.club-link` в `src`: `.rewards-page` остался только в разметке `app.jsx:617`, CSS-правил для него нет ни в исходниках, ни в собранном CSS; классы `.club*` используются в `Club.jsx`, `Arena.jsx`, `GameReviewPage.jsx`, `PuzzlesPage.jsx` и сохранены в `Club.css`.
- Сверка с контрактом: `backend/api_gateway/routes/week_plan.py:61-63`, `backend/services/week_plan.py:46-109` (поля `code`, `title`, `why`, `target`, `action`), `frontend/src/components/QuestIcon.jsx` (иконки `book`, `knight`, `puzzle`, `calendar`), маршруты в `app.jsx:539,550,563` (`/play`, `/review`, `/puzzles`).
- Проверка каскада/специфичности и тем: `UserProfilePage.css:1-44` (ширина и gap прямых детей `.user-profile-page`), `theme.css:2714-2729,2908-2927,2990-2993`, `light.css`, `mobile.css`, `style.css:1-42` (`--font-ui`, `body`, `box-sizing`). Отдельно проверено, что все 18 `--wp-*`-переменных из `WeekPlan.css` переопределены в тёмной теме, а `--font-ui` определён в `style.css:12` и попадает в бандл.
- `cd frontend && npm test` — 110 pass, 0 fail.
- `cd frontend && npx vite build --outDir /tmp/opencode/frontend-build-check --emptyOutDir` — успешно; получены те же хеши, что лежат в `frontend/dist` (`index-CAWijOcZ.css`, `index-CTRH2i4O.js`), сборка согласована.
- Сверка удалённых селекторов с текущей разметкой: `leaderboard-filter*` и `.week-plan a/ul/li` в новых компонентах не используются; текущий лидерборд использует `.leaderboard__filters` / `.leaderboard-segment__btn.is-active` / `.leaderboard-row--me td` (`Leaderboard.jsx:85-134,244-248`, `Leaderboard.css:51-96,520-531`), новый `WeekPlan` — `.week-plan__list`, `.week-plan-card__action`.

## Находки

### 🟡 1. В карточке «Недельного плана» показывается сырой технический текст `why` (и дублируется `target`)

`frontend/src/components/WeekPlan.jsx:92-96`, `backend/services/week_plan.py:76-77`

Новая разметка впервые выводит на экран поля `task.why` и `task.target` (раньше показывались только `title` и `action`). Для задачи по слабому дебюту бэкенд отдаёт `why: "win_percent = 40.5%, games = 7 в дебюте 'Italian Game'"` — сырые английские ключи и десятичные числа в русском интерфейсе. Это видит любой пользователь, у которого есть семейство дебюта с `games >= 3` (`week_plan.py:61-68` — типичный случай). Там же `target: "повторить линию в тренажёре"` дословно повторяет заголовок «Повторить линию в тренажёре» и рядом дублирует `action`, образуя три почти одинаковых текста в одной карточке.

Предложение: локализовать `why` на бэкенде (например, «В дебюте „…“ выиграно 40% из 7 партий») или до исправления бэкенда не выводить `why`/`target` для задач с `opening_*` в `WeekPlan.jsx`; для `opening_*` также не показывать дублирующий чип `target`. Инвариант для теста: юнит-тест `build_week_plan` для ветки `worst_opening` проверяет, что `why` не содержит `win_percent`/`games =`, а `title`/`target` не совпадают дословно.

### 🟡 2. Пустое состояние не озвучивается скринридером

`frontend/src/components/WeekPlan.jsx:64-80`

Состояние загрузки получило `role="status"`, ошибка — `role="alert"`, а пустое состояние — обычный `<p className="week-plan__status">` без live-региона. Когда запрос завершается с `plan: []`, элемент с `role="status"` («Загружаем план обучения…») удаляется и заменяется обычным текстом «План пуст — данных для расчёта нет.»; скринридер не получает уведомления о завершении загрузки и пустом результате, если фокус не на этом блоке.

Предложение: добавить `role="status"` пустому состоянию (или обернуть область статусов в один контейнер с `aria-live="polite"` и менять его содержимое). Инвариант: в accessibility-снимке блока при пустом ответе присутствует статус с текстом «План пуст…».

### 🟡 3. Маппинг задач плана в маршруты и иконки не вынесен в модель и не покрыт тестами

`frontend/src/components/WeekPlan.jsx:7-19`

`iconForTask` и `linkForTask` — новые чистые функции, определяющие навигацию и иконку карточки. Сейчас маршруты совпадают с прежними (`clock_games` → `/play`, `topic_*` → `/puzzles`, `phase_*`/`opening_*` → `/review`), а иконки существуют в `QuestIcon`, но логика живёт внутри JSX и не закреплена тестом. В проекте уже принято выносить такие функции в модели и покрывать `node --test` (`frontend/src/leaderboardModel.js`, `frontend/src/questModel.js` + `frontend/tests/*.test.js`); при изменении кодов задач на бэкенде (`phase_*`, `opening_*`, `topic_*`, `clock_games`) регрессию сейчас поймает только ручная проверка.

Предложение: вынести `iconForTask`/`linkForTask` в `frontend/src/weekPlanModel.js` и добавить тесты в `frontend/tests/` на все ветки кодов, включая пустой/неизвестный код (`iconForTask("")` → `calendar`, `linkForTask("")` → `/review`), чтобы зафиксировать соответствие маршрутам `/play`, `/puzzles`, `/review`.

### ⚪ 1. В состоянии ошибки нет кнопки «Повторить»

`frontend/src/components/WeekPlan.jsx:70-74`

При ошибке запроса показывается только текст с `role="alert"`; у соседних блоков `/rewards` есть кнопка повтора (`.leaderboard__retry`, `.daily-quests__retry`). Это не регрессия (старый `WeekPlan` тоже не умел повторять запрос), но после переработки состояний блок выглядит менее завершённым: при временном сбое помогает только перезагрузка страницы. Можно вынести `loadPlan` в `useCallback` и добавить кнопку «Повторить» по образцу лидерборда.

### ⚪ 2. Фиксированная колонка значения 78px на мобильном может переполниться длинным значением

`frontend/src/components/Leaderboard.css:613-628` (и `.leaderboard-value__line` в `Leaderboard.css:563-567`)

На `≤560px` колонка значения — 78px, у ячейки `padding: 8px` (из `≤760px`), то есть ~62px на контент. Внутри `.leaderboard-value__line` — `inline-flex` без переноса, `gap: 5px`: число 14px/700 + единица 10px. Для `scope=puzzles` значение вроде `1000` + «пазлов» даёт примерно 68–70px и выходит за ширину ячейки; `.leaderboard-value` выровнен по правому краю (`justify-items: end`) и не обрезает overflow, поэтому строка может наехать на колонку игрока/ник. Для Elo из 4 цифр + «Elo» (~56px) и `streak` запас есть; 3-значные «пазлы» на грани. Условие проявления — `value >= 1000` в рейтинге пазлов на узком экране.

Предложение: увеличить ширину колонки значения до ~90–96px (с пересчётом колонки игрока) либо разрешить перенос/уменьшение единицы (`min-width: 0`, меньший шрифт юнита, `overflow: hidden` с ellipsis) и проверить на 390px с моком `{ scope: "puzzles", items: [{ value: 1000, ... }] }`.

### ⚪ 3. В `app.jsx` остался класс `rewards-page` без CSS-правил

`frontend/src/app.jsx:617`

После удаления правил `.rewards-page` из `Club.css` этот класс больше не встречается ни в одном CSS-файле (проверено по `src` и собранному бандлу) — остался только в разметке `<main className="user-profile-page rewards-page">`. Вреда нет; либо убрать его, либо оставить как намеренный хук для будущих стилей/тестов и не считать мёртвым.

### ⚪ 4. Палитра `/rewards` продублирована в четвёртый раз

`frontend/src/components/WeekPlan.css:6-36`, `frontend/src/theme.css:2908-2927`

Светлая поверхность/рамка/тень/цвета `WeekPlan.css` повторяют значения `Achievements.css`, `DailyQuests.css`, `Leaderboard.css`, а тёмная палитра — новый блок `--wp-*` в `theme.css`. В дизайн-ревью «Квестов дня» уже предлагалось вынести общие `--rewards-*`-токены; четвёртая копия увеличивает шанс расхождения при следующей правке темы (например, у блоков уже расходятся заголовки секций). Необязательный рефакторинг на будущее.

## Проверено, претензий нет

- **Удаление `.rewards-page` из `Club.css` не ломает другие страницы.** `.rewards-page` использовался только на `/rewards` (`app.jsx:617`); все правила `.club`, `.club-grid`, `.club.arena`, `.archive-tools`, `.club [role="alert"]`, `.club .goods` сохранены без изменения специфичности. `Arena.jsx` (`club arena`, `club-grid`), `Club.jsx` (`club club-grid`, `club`), `GameReviewPage.jsx` (`club archive-tools`, `club`) и `PuzzlesPage.jsx` (`club-link`) продолжают получать свои стили. На `/rewards` ширина и ритм секций задаются `.user-profile-page > *` / `gap: 18px` из `UserProfilePage.css:23-44`, а не удалёнными правилами. Переменные `--g`/`--ink`/`--mint` на новых компонентах `/rewards` не используются.
- **Удалённые устаревшие селекторы действительно не используются.** `.leaderboard-filters`, `.leaderboard-filter-btn`, `.rewards-page table/td/th`, `.rewards-page .week-plan ul/li/a` в текущих `Leaderboard.jsx`, `DailyQuests.jsx`, `Achievements.jsx`, `WeekPlan.jsx` отсутствуют; старый `.week-plan-link` заменён на `.week-plan-card__action` со своим CSS.
- **Каскад и темы.** `:root[data-theme="dark"] .week-plan` (специфичность 0,3,0) перекрывает базовые `.week-plan` (0,1,0) из `WeekPlan.css`; все 18 переменных `--wp-*` из светлой палитры переопределены в `theme.css:2908-2927`, заголовок покрыт тёмным правилом `theme.css:2727-2728`. `light.css`, `mobile.css`, `home.css` и `UserProfilePage.css` не содержат правил для `.achievements`/`.leaderboard`/`.daily-quests`/`.week-plan`, конфликтов нет. `--font-ui` определён в `style.css:12` (попадает в общий бандл). Светлая и тёмная палитры новых элементов совпадают с соседними блоками (поверхность, рамка 22px, тень, `h2` 23px/700, иконки 42px).
- **`WeekPlan.jsx`: состояния, отмена, доступность, маршруты.** `loading` показывает статус с `role="status"` и `aria-busy="true"`; ошибка — `role="alert"`; пусто — понятный текст; при размонтировании `cancelled` не даёт обновить состояние (включая StrictMode double-effect); `finally` снимает `loading` только у живого эффекта. Семантика: `section[aria-labelledby="week-plan-title"]` → `h2#week-plan-title` → `h3` карточек; иконки и стрелка `aria-hidden="true"`; ссылка имеет видимый текст, `focus-visible`, `text-decoration: none`; `prefers-reduced-motion` отключает переходы. `linkForTask` возвращает те же маршруты, что и прежняя инлайн-логика; `iconForTask` возвращает существующие имена `QuestIcon` (`book`, `knight`, `puzzle`, `calendar`); поля `task.why`/`task.target`/`task.action`/`task.title` соответствуют ответу `build_week_plan`.
- **Мобильная таблица лидерборда.** Классы `leaderboard-table__col-rank`, `leaderboard-table__col-value`, `leaderboard-table__rank`, `leaderboard-table__value` присутствуют в разметке (`Leaderboard.jsx:230,234,250,283`); правила `≤560px` идут после базовых и `≤760px`, поэтому переопределяют ширины 68/52px. У `.leaderboard-player` есть `min-width: 0`, у ника — `overflow-wrap: anywhere`, чип «Вы» — `white-space: nowrap`; у `.leaderboard-value` на `≤560px` `min-width: 0`, полоса скрыта. Горизонтальный скролл таблицы остаётся в `.leaderboard-table-wrap` (`overflow-x: auto`). Тёмный стиль `option` у селекта добавлен (`theme.css:2990-2993`).
- **Заголовки трёх блоков** получили одинаковые `font-family/weight/line-height`, тёмные цвета покрыты общим правилом `theme.css:2724-2729`; светлые цвета — прежние палитровые значения.
- **Сборка и тесты.** `npm test` — 110 pass; сборка в отдельный каталог проходит и даёт хеши, совпадающие с `frontend/dist`; `git diff --check` чистый.

## Ограничения ревью

- Приложение в браузере не запускалось, скриншоты и геометрию DOM я не снимал: выводы по каскаду, раскладке и переполнениям (в частности, ⚪ 2 про ширину 78px) сделаны по коду и арифметике ширин, а не по фактическим `getBoundingClientRect`/`getComputedStyle`. Контраст новых цветов инструментально не измерялся — палитра повторяет уже проверенные в соседних блоках значения.
- `frontend/dist/*` не ревьюился; проверена только воспроизводимость сборки. В рабочем дереве новые ассеты `dist/assets/index-CAWijOcZ.css`/`index-CTRH2i4O.js` и `frontend/src/components/WeekPlan.css` пока untracked — при коммите их нужно добавить через `git add` (старые `index-BiNZ5l7m.js`/`index-DY-nntBB.css` удалены).
- Playwright e2e не перезапускался; в существующих `frontend/e2e/*` сценариев `/rewards` нет, поэтому регрессии вёрстки мобильной таблицы и состояний `WeekPlan` автотестами проекта сейчас не покрыты.
- Бэкенд не запускался: форма ответа `/api/learning/week-plan` проверена по коду `backend/services/week_plan.py` и тестам, но реальные тексты `why` не снимались.

## Вердикт

**Можно мержить.** Блокирующих 🔴 нет: удаление `.rewards-page` из `Club.css` безопасно для остальных страниц, новые стили и тёмная тема согласованы, маршруты и контракт `WeekPlan` сохранены, сборка и тесты проходят. Желательно до выкладки закрыть 🟡 1 (сырой технический текст `why` в карточке дебюта — виден пользователю сразу) и 🟡 2 (пустое состояние не озвучивается), а также рассмотреть 🟡 3 (тесты маппинга); ⚪ 1–4 — необязательные улучшения.

---

## Повторная проверка (2026-12-23)

Срез: `feature/branches`, рабочее дерево (HEAD `eb18256`), изменения после первичного ревью: `frontend/src/components/WeekPlan.jsx`, `frontend/src/components/WeekPlan.css`, новый `frontend/src/weekPlanModel.js`, новый `frontend/tests/weekPlan.test.js`, `frontend/src/components/Achievements.css`, `frontend/src/components/Leaderboard.css`; `Club.css`, `DailyQuests.css` и `theme.css` с прошлого среза не менялись. Пересобран `frontend/dist` (`index-BvtZT_GF.css`, `index-CbAcyFQo.js`; старые `index-CAWijOcZ.css`/`index-CTRH2i4O.js` удалены).

### Как проверялось

- `git status --short`, `git diff` по изменённым файлам, `git diff --check` — чисто; чтение `weekPlanModel.js`, `tests/weekPlan.test.js`, `WeekPlan.jsx`, `WeekPlan.css`, изменённых мест `Achievements.css`/`Leaderboard.css`/`theme.css`.
- Сверка `weekPlanModel.js` с реальным форматом `backend/services/week_plan.py:76-77` (`win_percent = {worst_percent}%, games = {worst_games} в дебюте '{title}'`), с `QuestIcon.jsx` и маршрутами `app.jsx` (`/play`, `/puzzles`, `/review`).
- Проверка каскада/тем: новые правила `≤560px` в `Leaderboard.css:620-670` идут после базовых и `≤760px`; sr-only-правило `.leaderboard-value__unit` не перебивается тёмным `theme.css:3114` (там только `color`); все изменённые светлые цвета `Achievements.css`/`Leaderboard.css` имеют тёмные переопределения в `theme.css` (`2733-2829`, `2947-3114`).
- `cd frontend && npm test` — 116 pass, 0 fail (включая 6 новых тестов `weekPlan.test.js`).
- `cd frontend && npx vite build --outDir /tmp/opencode/frontend-build-recheck --emptyOutDir` — успешно; хеши совпали с `frontend/dist` (`index-BvtZT_GF.css`, `index-CbAcyFQo.js`), `dist/index.html` ссылается на них.

### Статусы находок первичного ревью

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🟡 1 | Сырой технический `why` и дублирующий `target` у `opening_*` | **закрыто** | `weekPlanModel.js:41-57`: `weekPlanWhy()` распознаёт строку бэкенда и возвращает «В дебюте «…»: 40,5% побед из 5 партий»; `formatPercent` переводит десятичную точку в запятую и ограничивает 1 знаком (`40.5 → 40,5`, `20.0 → 20`), `gamesWord` корректно склоняет после «из» (`1/21 → партии`, `2/3/5/11 → партий`). `weekPlanTarget()` (`:61-67`) скрывает дублирующий `target` у `opening_*` и сохраняет его у `phase_*`/`topic_*`/`clock_games`. `WeekPlan.jsx:87-100` использует обе функции; для не-`opening_*` и для уже человеческого текста `why` возвращается как есть. Тесты: `weekPlan.test.js:28-86`. |
| 🟡 2 | Пустое состояние не озвучивается скринридером | **закрыто** | `WeekPlan.jsx:78-82`: `<p className="week-plan__status" role="status">План пуст — данных для расчёта нет.</p>`; загрузка и пустота теперь оба live-региона, ошибка — `role="alert"`. |
| 🟡 3 | Маппинг задач в маршруты/иконки не вынесен и не покрыт тестами | **закрыто** | `weekPlanModel.js:9-22`: `weekPlanIcon`/`weekPlanLink` с безопасной обработкой `undefined`/`null`; `WeekPlan.jsx:5-10,92,105` использует их. `weekPlan.test.js:11-26` проверяет все коды (`phase_* → book`, `opening_* → knight`, `topic_* → puzzle`, `clock_games → calendar`; маршруты `/play`, `/puzzles`, `/review`) и пустой код. |
| ⚪ 1 | В состоянии ошибки нет кнопки «Повторить» | **закрыто** | `WeekPlan.jsx:17,19-42,65-76`: `reloadKey` в зависимостях эффекта, при старте эффекта `setLoading(true)`/`setError("")`, кнопка `.week-plan__retry` инкрементирует `reloadKey`; отмена прошлого запроса сохранена (`cancelled`). Стили `WeekPlan.css:77-101` (hover, `:focus-visible`, тёмная тема через `--wp-*`), `prefers-reduced-motion` включает `.week-plan__retry` (`:284-289`). |
| ⚪ 2 | Колонка значения 78px на мобильном может переполниться | **закрыто** | `Leaderboard.css:626-649`: на `≤560px` колонки 56/74px, `padding` ячеек 6px (контент значения 62px), шапка 10px/`letter-spacing .06em`, `.leaderboard-value__unit` скрыта визуально sr-only-техникой (остаётся в accessibility tree, т.к. не `aria-hidden`). Для `10000` (5 цифр, 14px/700 ≈ 42px) запас есть; шапка «Пазлов решено» переносится на две строки. Тёмное правило `theme.css:3114` задаёт только цвет и не ломает sr-only. |
| ⚪ 3 | Класс `rewards-page` без CSS-правил | **не закрыто** (необязательно) | `app.jsx:617` по-прежнему содержит `rewards-page`; CSS-правил для него нет. Вреда нет; можно убрать или оставить как хук. |
| ⚪ 4 | Палитра `/rewards` продублирована в четвёртый раз | **не закрыто** (необязательно) | `WeekPlan.css:6-36` по-прежнему повторяет палитру соседних блоков; рефакторинг на общие `--rewards-*`-токены не делался. |

### Дополнительные изменения (сверх находок)

Проверены по коду, претензий нет:

- **Контраст светлой темы** (`Achievements.css`, `Leaderboard.css`): все `#748279`, `#6b7a71`, `#8a968e` в этих файлах заменены на `#5f7067` (grep по файлам — старых значений не осталось). Тёмные переопределения в `theme.css` не менялись и покрывают все затронутые селекторы: `.achievements__summary`, `.achievements__empty`, `.achievements__group-title`, `.achievement-card__lock`, `.achievement-card__desc`, `.achievement-card.is-locked .achievement-card__desc`, `.achievement-card__progress-text` (`theme.css:2733-2829`), а также `.leaderboard__subtitle`, `.leaderboard-limit`, `.leaderboard__empty`, `.leaderboard__hint`, `.leaderboard-podium__unit`, `.leaderboard-table thead th`, `.leaderboard-table__rank-num`, `.leaderboard-value__unit` (`theme.css:2947-3114`). В светлой теме `#5f7067` — уже используемый в проекте токен `--lt-muted` с контрастом выше AA (по замеру дизайн-ревью ~5.1:1 на `#fbfdfb`).
- **Защита от длинных неразрывных строк** (`WeekPlan.css:154-208`): `overflow-wrap: anywhere` добавлен к `.week-plan-card__title`, `__why`, `__target`, `__action`; у `__target` — `max-width: 100%`, у `__action` — `max-width: min(250px, 100%)` (и `min(210px, 100%)` на `≤760px`, `100%` на `≤640px`). Переполнения карточки не будет.
- **Сборка и тесты**: `npm test` — 116 pass; сборка в отдельный каталог даёт те же хеши, что лежат в `frontend/dist`; `git diff --check` чистый.

### Новые находки

Новых находок нет. Вне наших находок остаётся необязательное ⚪ 2 дизайн-ревью (скачок высоты блока `WeekPlan` между загрузкой/пустотой и списком карточек — скелетон не добавлялся); на вердикт не влияет.

### Ограничения повторной проверки

- В браузере приложение не запускалось: форматирование `why`, sr-only-скрытие единицы и отсутствие переполнения проверены по коду, тестам и арифметике ширин; заявленные дизайн-ревью браузерные замеры (включая `scope=puzzles` со значениями 10000) приняты как контекст, но мной не перепроверялись.
- `frontend/dist/*` не ревьюился, проверена только воспроизводимость сборки. В рабочем дереве untracked остаются `frontend/src/weekPlanModel.js`, `frontend/tests/weekPlan.test.js`, `frontend/src/components/WeekPlan.css`, новые ассеты `dist/assets/index-BvtZT_GF.css`/`index-CbAcyFQo.js` и документы ревью — при коммите их нужно добавить через `git add`.
- Playwright e2e не перезапускался; сценариев `/rewards` в `frontend/e2e/*` по-прежнему нет.

### Новый вердикт

**Можно мержить.** Все 🟡 1–3 и ⚪ 1–2 первичного ревью закрыты, блокирующих 🔴 нет; новые изменения не ломают каскад, темы, доступность и контракт `WeekPlan`, тесты (116 pass) и сборка проходят. Открытыми остаются только необязательные ⚪ 3 (мёртвый класс `rewards-page`) и ⚪ 4 (дублирование палитры), а также не входивший в наши находки ⚪ 2 дизайн-ревью про скачок высоты.
