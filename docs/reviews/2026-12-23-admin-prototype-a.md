# Ревью: реализация прототипа A в «База данных», «ИИ», «Логи» админки

Ветка: `feature/admin-redesign`, незакоммиченные изменения (рабочее дерево). Дата: 2026-12-23.

## Контекст правки

Реализация выбранного прототипа A (`prototypes/admin-data-tabs-redesign/variant-1.html`) во вкладках админки «База данных», «ИИ» и «Логи»: компактный табличный дашборд с KPI-рядом, панелями, таблицами, inline-раскрытием строк и управляющей полосой логов. Затронуты:

- `frontend/src/components/AdminPage.css` — токены `warn`/`info`/`border-soft`, примитивы `adm-head`, `adm-kpi`, `adm-panel`, `adm-tbl-scroll`/`adm-table`, `adm-tag`/`adm-lvl`/`adm-row-toggle`/`adm-meta-grid`/`adm-chips`, мобильный карточный режим таблиц ИИ/логов;
- `AdminDatabasePanel.{jsx,css}` — KPI-ряд, PostgreSQL + проверки, разбивки + динамика, справочники, группы таблиц;
- `AdminCatalogsSection.{jsx,css}` — компактные карточки справочников внутри панели, удалены описание тулбара и подсказка `catalog.hint`;
- `AdminAiPanel.{jsx,css}` — 5 KPI, модули, 4 разбивки-фильтра, таблица ошибок с inline-раскрытием, чипы фильтров, пагинация, пустые состояния;
- `AdminLogsPanel.{jsx,css}` — тулбар + чипы уровней/активные фильтры, HTTP-сводка, таблицы сервера/аудита с inline-раскрытием;
- `frontend/dist/*` пересобран (не ревьюился).

В рабочем дереве также лежат незакоммиченные изменения предыдущих итераций (`AdminDocumentsPanel`, `AdminChatsPanel`, `AdminUi.jsx`, `style.css`, часть `e2e/admin.spec.js`); они не перепроверялись в этом ревью (см. ограничения).

## Как проверялось

- `git diff` и `git status` по рабочему дереву, чтение текущих версий всех перечисленных JSX/CSS целиком; `git diff --check` — чисто;
- сверка с прототипом A (`variant-1.html`: KPI, колонки таблиц, мобильный карточный режим, HTTP-тоггл, пустые состояния, плейсхолдеры);
- сверка с backend-контрактами: `admin_logs.py`, `services/app_log_reader.py`, `admin_ai.py`, `services/ai_error_log.py`, `admin_database.py`, `services/audit_log.py`;
- сверка с `frontend/e2e/admin.spec.js` (селекторы, тексты, роли, клавиатура) и моками (`databaseFixture`, `appLogsFixture`, `auditFixture`, `aiFixture`);
- проверка CSS-каскада/специфичности по собранному `dist/assets/index-cz1OkRWV.css` (порядок `AdminPage.css` → панели), расчёт ширин колонок и колонок сетки на 390/760/800/1060 px;
- grep на мёртвые классы/переменные/импорты и остатки старых классов; тесты, сборку и браузер сам не перезапускал (см. ограничения).

## Находки

### 🟡 1. Мобильный KPI-ряд не доведён до прототипа: БД обрезает значения, у ИИ ломаются рамки ячеек

`frontend/src/components/AdminPage.css:1874-1890`, `frontend/src/components/AdminAiPanel.css:378-380`, `frontend/src/components/AdminPage.css:1458-1467`, `frontend/src/components/AdminDatabasePanel.css:448-486`

В прототипе A на ≤800 px KPI-ряд переходит на 2 колонки с явным сбросом рамок (`variant-1.html:3192-3228, 3544-3552`). В реализации:

- **БД** на ≤760 px (включая 390 px) остаётся 4-колоночным (правило `@media (max-width: 1060px)` в `AdminPage.css`), своей мобильной раскладки у `.db` нет. При ширине 350 px контент ячейки ≈ 59 px, а `.adm-kpi__value` задаёт `clamp(18px, …)` + `white-space: nowrap; text-overflow: ellipsis` — значения вроде `315 215` или `156 МБ` обрезаются многоточием на телефоне; в прототипе они помещаются в 2 колонки.
- **ИИ** на ≤720 px переключает `.adm-kpi--five` на 2 колонки, но не сбрасывает правила рамок из `AdminPage.css:1879-1888`: для 2-колоночной раскладки `:nth-child(-n+4){border-top:0}` снимает верхнюю границу у ячеек 3–4 (они уже второй ряд), а `:nth-child(4n+1){border-left:0}` оставляет лишнюю левую границу у ячейки 3 (она уже первая колонка). Получается разрыв горизонтальной линии между первым и вторым рядом и двойная линия слева во втором ряду.
- Дополнительно: `.db-pg-grid` на ≤420 px остаётся 2-колоночным (`AdminDatabasePanel.css:448-451`), тогда как в прототипе (`variant-1.html:3554-3562`) он становится 1-колоночным; на 320 px дата «Запущена» рискует обрезаться.

Предложение: вынести 2-колоночный KPI-брейкпоинт в `AdminPage.css` (для `.adm-kpi` и `.adm-kpi--five`) и вместе с ним переопределить `border-top`/`border-left` по образцу прототипа (для 2 колонок: `border-top` есть у всех, кроме первых двух; `border-left` только у чётных), после чего убрать локальное правило из `AdminAiPanel.css`; при желании добавить 1 колоночный `.db-pg-grid` на ≤420 px. Инвариант для проверки: при ширине 390 px ни одно значение KPI не обрезано, у ячеек 3–4 есть верхняя граница и нет левой.

### 🟡 2. Теги в таблицах ИИ и аудита выходят за фиксированные колонки

`frontend/src/components/AdminPage.css:1573-1585`, `frontend/src/components/AdminAiPanel.css:235-245`, `frontend/src/components/AdminLogsPanel.css:374-382`

`.adm-tag` задаёт `white-space: nowrap` без `overflow: hidden`/`max-width`, а таблицы — `table-layout: fixed` с узкими колонками. В прототипе A колонка «Тип» в ИИ шире (150 px против 110 px в `AdminAiPanel.css:243`), а для тегов аудита явно разрешён перенос (`.audit-tbl .tag { white-space: normal; line-height: 1.25 }`, `variant-1.html:3055-3064`; колонка «Событие» — 200 px против 178 px). Реальные подписи из backend длиннее колонок:

- `Ошибка HTTP провайдера`, `Модель недоступна` (`backend/services/ai_error_log.py:49-59`) — при ширине ячейки 90 px (110 − padding 20) тег шириной ~110–135 px наезжает на соседнюю колонку «HTTP»;
- `Загружен справочник (паззлы/дебюты)`, `Загружен внутренний документ` (`backend/services/audit_log.py:35-49`) — в колонке 178 px (контент 158 px) тег не переносится и залезает в «Сообщение».

Это видно на обычном десктопе при реальных данных (моки e2e содержат только короткие подписи, поэтому тесты не ловят). Предложение: привести ширины колонок к прототипу (ИИ «Тип» ~150 px, HTTP ~64 px; аудит «Событие» ~200 px, «Категория» ~148 px, «Автор → Цель» ~160 px) и/или добавить для `.adm-tag` в ячейках `max-width: 100%; overflow: hidden; text-overflow: ellipsis`, а для `.audit-tbl .adm-tag` — `white-space: normal; line-height: 1.25`. Проверка: `scrollWidth <= clientWidth` у ячейки с самым длинным `EVENT_LABELS`/`CATEGORY_LABELS` либо перенос тега без наезда на соседнюю колонку.

### 🟡 3. В логах не перенесены состояния прототипа A: нет сворачивания HTTP-сводки и сброса фильтров в пустых состояниях

`frontend/src/components/AdminLogsPanel.jsx:400-443`, `frontend/src/components/AdminLogsPanel.jsx:459-466`, `frontend/src/components/AdminLogsPanel.jsx:643-650`

В прототипе A HTTP-сводка сворачивается/разворачивается кнопкой-тогглом в управляющей полосе (`httpToggleHtml`, `aria-expanded`, `variant-1.html:6006-6019, 6277-6280`), а пустые состояния журнала сервера и аудита содержат кнопку «Сбросить фильтры» (`serverEmptyHtml`/`auditEmptyHtml`, `variant-1.html:6088-6113`). В реализации:

- HTTP-панель рендерится всегда отдельным блоком (`LogsHttpSummary`), состояния `httpOpen` и кнопки-тоггла в полосе нет — страница логов на мобильном всегда длиннее прототипа, свернуть сводку нельзя;
- серверное пустое состояние при активном уровне/поиске (например, поиск `zzzz`) всё равно пишет «За выбранный период записей нет.» (`:459-466`), не отличая «пусто за период» от «ничего не найдено по фильтру»; кнопки «Сбросить фильтры» в пустом состоянии нет ни у сервера, ни у аудита (у аудита текст про фильтры есть, `:647-649`, но сброс доступен только чипами выше).

Предложение: добавить `httpOpen` (по умолчанию `true`) и кнопку-тоггл в `.logs-band__row` с `aria-expanded`/`aria-controls`, рендерить `LogsHttpSummary`/скелетон только при `httpOpen`; в пустых состояниях учитывать `level`/`query`/`category`/`eventType` в тексте и добавлять кнопку сброса (как в прототипе). Инвариант: при вводе `zzzz` в поиск показывается текст про фильтр и кнопка сброса, после нажатия фильтры и поиск очищаются, запрос уходит без `q`.

### 🟡 4. Доступность таблиц: мобильный карточный режим теряет заголовки колонок, тогглы раскрытия — без контекста строки

`frontend/src/components/AdminPage.css:1921-1924`, `frontend/src/components/AdminAiPanel.jsx:437-470`, `frontend/src/components/AdminLogsPanel.jsx:487-509`, `frontend/src/components/AdminLogsPanel.jsx:671-702`

- На ≤760 px `thead` скрывается через `display: none`. Атрибуты `data-label` расставлены во всех `td` таблиц ИИ/логов/аудита (`AdminAiPanel.jsx:437-460`, `AdminLogsPanel.jsx:487-497, 671-690`), но нигде в CSS не используются (`content: attr(data-label)` отсутствует), а визуально в карточках остаются только значения. Для скринридера заголовки колонок при этом исчезают, а `display: block/flex` на `table`/`tbody`/`tr` может ломать табличную семантику.
- Кнопки `.adm-row-toggle` получили `aria-expanded`, но их `aria-label` — одинаковые «Раскрыть ошибку» / «Раскрыть запись» / «Раскрыть событие» для всех строк (`AdminAiPanel.jsx:461-470`, `AdminLogsPanel.jsx:499-509, 692-702`), без привязки к строке (`aria-controls`/id detail-строки отсутствуют). Раньше доступное имя кнопки включало текст строки, теперь в списке кнопок нельзя понять, какую запись раскрываешь.

Предложение: на мобильном либо выводить `td::before { content: attr(data-label) }`/sr-only подписи, либо оставлять `thead` визуально скрытым (не `display:none`), сохраняя доступные заголовки; в `aria-label` тоггла включать краткий контекст строки (время/уровень/сообщение или `aria-labelledby` на ячейки строки) и связать кнопку с detail-строкой через `aria-controls` + `id`. Проверка: в accessibility tree мобильной карточки есть названия полей, у кнопок раскрытия разные имена, привязанные к строкам.

### ⚪ 1. Тестовая база ослаблена и не покрывает новую интерактивность

`frontend/e2e/admin.spec.js:644-648`

В тесте «database panel shows PostgreSQL stats and per-table sizes» удалены проверки `Версия 16.4` и `база gigachess` из `.db-postgres`, хотя карточка их по-прежнему показывает в `.adm-panel__sub` (`AdminDatabasePanel.jsx:265-267`, текст `gigachess · версия 16.4`). Лучше не удалять покрытие, а обновить ожидания под новый регистр/формат (`gigachess`, `версия 16.4`). Также новые сценарии прототипа (чипы активных фильтров и «Сбросить все», inline-раскрытие строк ИИ/логов, пагинация, пустые состояния с кнопкой сброса) в e2e не закреплены — существующие тесты проверяют только сводку уровня, HTTP-строки, клавиатуру вкладок и базовую загрузку БД. Стоит добавить хотя бы один тест на раскрытие строки и сброс фильтра.

### ⚪ 2. Потеряны пояснения из API и хромает плюрализация подписей

`frontend/src/components/AdminDatabasePanel.jsx:225, 230, 255, 331, 338-342, 437-441`

- `group.description` не выводится (в прототипе `dbGroupBlock` показывает `<p>` с описанием группы, и в старом UI оно было) — заголовок группы остался без пояснения;
- подсказка `check.hint` доступна только в `title` у `<li>` (`:341`), т.е. недоступна с клавиатуры/на тач-устройствах, тогда как раньше она была видимым текстом;
- `storage.note` из backend больше не используется в подсказке KPI «Размер БД» (`:255` выводит только `engineLabel`); для SQLite в памяти / недоступного размера теряется текст «База в памяти»/«Размер недоступен»;
- `"в {totalTables} {tableWord(...)}"` (`:225`) даёт «в 23 таблицы» вместо «в 23 таблицах» (в прототипе «в 23 таблицах»); подписи `{checks.length} проверок`, `{groups.length} групп`, `{modules.length} модулей`, `{pagination?.total} записей/событий` не склоняются по числу (1 даёт «1 проверок», «1 событий»).

Предложение: вернуть `group.description` (можно в `.adm-panel__sub`/под `<h3>`), связать `check.hint` через `aria-describedby`/видимый `<small>` или оставить title как дополнение, вернуть `storage.note` в hint; поправить строки плюрализации в стиле уже существующих `rowWord`/`tableWord`.

### ⚪ 3. Мелкий мёртвый CSS/ARIA-шум

- `AdminPage.css:1632-1635` — модификаторы `.adm-dot--gold/--red/--warn/--muted` нигде не используются, живой только `adm-dot--green` (`AdminDatabasePanel.jsx:270`); либо удалить неиспользуемые, либо задействовать в БД/логах.
- `AdminLogsPanel.css:510-520` — `.logs-sr-only` полностью дублирует `.admin-sr-only` (`AdminPage.css:782-792`); оставить один класс и использовать его в `AdminLogsPanel.jsx:549`.
- `AdminDatabasePanel.jsx:221`, `AdminAiPanel.jsx:283, 369, 376` — `aria-label` на `div` без роли (`role="group"`) игнорируется частью скринридеров; у `.logs-summary` (`AdminLogsPanel.jsx:226`) роль уже есть — стоит добавить `role="group"` и KPI/чипам ИИ.
- `data-label` в разметке таблиц без CSS-обработки (см. 🟡 4) — либо использовать, либо убрать, чтобы не создавать ложного впечатления поддержки подписей.

## Проверено, претензий нет

- **Импорты/переменные**: в `AdminDatabasePanel.jsx`, `AdminAiPanel.jsx`, `AdminLogsPanel.jsx` нет неиспользуемых импортов и переменных; `PERIODS` везде переведены на `{value,label}`, `AdminSegment` получает тот же формат; `useDebouncedValue`, `MetaList`/`MetaItem`, `UserRef`, `formatMetaValue`, `Pagination`, скелетоны используются.
- **Логика фильтров/пагинации/раскрытия**: смена фильтра/периода/поиска сбрасывает `offset` и раскрытую строку; `resetPage` в ИИ сбрасывает и `expandedId`; пагинация «Назад/Далее» добавляет/вычитает размер страницы и блокируется при `loading`/`!has_more`; закрытие раскрытой строки при смене страницы/фильтра/ручном «Обновить» в логах есть; в ИИ `expandedId` привязан к `item.id`, в серверных логах ключ строки включает `created_at-level-logger-index` (стабилен в пределах страницы); аудит: смена категории сбрасывает несовместимый `eventType` через `filters.event_types` (`AdminLogsPanel.jsx:864-871`), `eventTypes` пересчитывается по категории; HTTP-строка ищет `item.path` и снимает поиск повторным кликом; `requests - 4xx - 5xx` корректно считается с `Math.max(0, …)`; `by_level`/`summary.total` из backend не зависят от `level`-фильтра, поэтому счётчики чипов не «прыгают».
- **Контракты API**: параметры запросов совпадают с backend (`days`, `level`, `q`, `limit`, `offset` для `/api/admin/logs/app`; `days`, `category`, `event_type`, `q`, `limit`, `offset` для audit; `days`, `component`, `provider`, `category`, `http_status`, `limit`, `offset` для AI; `days` для database); поля ответа используются по фактическим именам (`http.by_class`, `http.endpoints[*]`, `http.pairs`, `summary.by_level`, `filters.categories/event_types`, `filters.event_types[*].category`, `postgres.*`, `checks[*].severity`, `groups[*].tables[*].size_bytes/index_size_bytes`, `dynamics.dates/values`); `available === false` и `!data` различаются в пустых состояниях логов.
- **e2e-контракты**: сохранены `.db-postgres`, `.db-table`, `.db-table__size` с `title "Индексы: …"`, `.db-checks`, `.logs-summary` и `.logs-summary__card--{total,info,warning,error,critical}` с `aria-pressed`, `.logs-http`/`.logs-http__chips`/`.logs-http__row`, `.logs-toolbar .logs-input`, `role="tab"`/`tablist` с `aria-selected` и стрелками/Home/End, тексты заголовков «База данных», «Ошибки ИИ», «Логи», «Журнал сервера», «Действия пользователей», «Справочники вне БД», `#admin-catalog-puzzles`, тексты диалогов «Отмена»/«Применить»/«Заменить PDF» не менялись; моки e2e (`3 из 100`, `512 КБ`, `128 КБ`, `16 КБ`, `Мёртвые строки (VACUUM)`, `12`, `6/3/2/1/0`, `×2`, `И ещё 1 пар «код + эндпоинт»`) сходятся с JSX; удалённые классы старых панелей (`logs-row`, `logs-badge`, `ai-breakdown`, `db-card`, `db-stats` и т.п.) в `src`/`e2e` не упоминаются.
- **Доступность (кроме находок)**: `AdminSegment` — `role="group"` + `aria-pressed`; чипы уровней/фильтров — кнопки с `aria-pressed`/`title`; `section` с `aria-labelledby` у панелей; `th scope="col"`, sr-only подписи колонок «Раскрыть»; HTTPS-полоса/график БД — `role="img"` с текстовым `aria-label`; пустые состояния с `role="status"`; `:focus-visible` покрывает новые кнопки, сегменты, чипы, тогглы, инпуты (`AdminPage.css:304`, локальные правила `.db`/`.ai`/`.logs`/`.catalogs`); `prefers-reduced-motion` покрывает новые transition в `AdminPage.css`, `AdminAiPanel.css`, `AdminLogsPanel.css`, `AdminDatabasePanel.css`, `AdminCatalogsSection.css`.
- **Темы и каскад**: `--adm-warn*`, `--adm-info*`, `--adm-border-soft` определены в светлой и тёмной темах (`AdminPage.css:14-40, 68-95`); `light.css` очищен от `.admin-kicker`, ссылок на `admin-kicker` в `src`/`e2e`/dist нет; `AdminAiPanel.css`/`AdminLogsPanel.css`/`AdminDatabasePanel.css` подключаются после `AdminPage.css` (проверено в собранном CSS), кроме намеренных переопределений конфликтов нет; `catalogs-modal` в портале по-прежнему использует собственные тёмные цвета и полные `border`, `.admin-btn` и его токены в портал не протекают.
- **Справочники/toast/modal**: `AdminCatalogsSection.jsx` удаление `catalog.hint` и описания тулбара согласовано с удалением `.catalogs-card__hint`/`.catalogs-toolbar p` из CSS; `statusMeta` (`ok/warn/off`) соответствует классам `.catalogs-status--*`; сетка на ≤680 px — 1 колонка; код тостов и модалки не менялся, `AdminToastStack` по-прежнему внутри секции; `AdminCatalogsSection.css` компактные размеры не ломают `.catalogs-file-input` (absolute внутри `.admin-page` с `position: relative`).
- **`git diff --check`** — чисто.

## Ограничения ревью

- Приложение в браузере не запускалось, скриншоты не снимались, `npm test`/Playwright/`npm run build` не перезапускались: опираюсь на заявленные разработчиком результаты (`npm test` 61 pass, `npx playwright test e2e/admin.spec.js` 28 pass) и проверку кода/собранного CSS. Находки 🟡 1, 2 и 4 (визуальная часть) выведены из арифметики CSS и известных подписей backend, а не из живого рендера.
- `frontend/dist/*` не ревьюился; в рабочем дереве старые ассеты удалены, новые `frontend/dist/assets/index-Csf6TxO2.js` и `index-cz1OkRWV.css` untracked, `index.html` уже ссылается на них — при коммите бандла нужен `git add`.
- В рабочем дереве есть изменения предыдущих итераций (`AdminDocumentsPanel`, `AdminChatsPanel`, `AdminUi.jsx`, `style.css`, тесты футера/ошибок документов в `e2e`), они не входили в предмет этого ревью и подробно не перепроверялись.
- Реальные данные backend и mock-состояния сверх e2e-фикстур не прогонялись (например, поведение при очень длинных логинах/метках проверено только по исходникам словарей).

## Вердикт

**Можно мержить.** Блокирующих 🔴 (баги логики, регрессии контрактов/API/e2e, потеря данных) нет: фильтры, пагинация, раскрытие, e2e-селекторы, темы и токены согласованы, сборка свежее исходников. До мержа желательно закрыть 🟡 1 и 🟡 2 (обрезание KPI/битые рамки на мобильном и наезд тегов на соседние колонки в таблицах — это видимые дефекты выбранного прототипа A на реальных данных); 🟡 3–4 (недостающие состояния прототипа в логах и доступность табличных карточек) — по возможности в этой же итерации; ⚪ 1–3 необязательны.

---

## Повторная проверка (2026-12-23)

Срез: `feature/admin-redesign`, рабочее дерево (незакоммиченные изменения после исправлений). Проверял по коду и собранному CSS; браузер, сборку, `npm test` и Playwright сам не перезапускал (опираюсь на заявленные разработчиком результаты: `npm test` 61 pass, admin e2e 30 pass; `dist` пересобран в 13:29, позже исходников).

Примечание: часть пунктов в присланном списке исправлений нумеруется иначе, чем в этом отчёте (контраст шапки/меток, фокус модалки, `pickedLabels`, заглушка пустых справочников, высота `logs-http-toggle` и т.д. — это пункты вне находок данного документа). Ниже — статусы именно находок первичного раздела; дополнительные правки из списка тоже проверены по коду.

### Статусы находок первичного ревью

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🟡 1 | Мобильный KPI-ряд обрезал значения БД и терял рамки ИИ | **закрыто** | `AdminPage.css:1885-1901` — 4-колоночное правило ограничено `@media (min-width: 761px) and (max-width: 1060px)`; `:1916-1933` — на ≤760 px 2 колонки для `.adm-kpi` и `.adm-kpi--five` с корректным сбросом `border-top` (`:nth-child(-n+2)`) и `border-left` (`:nth-child(odd)`); локальное правило в `AdminAiPanel.css` удалено. В `AdminDatabasePanel.css:488-502` добавлен 1-колоночный `.db-pg-grid` на ≤420 px (но см. новую ⚪ 1). Значения БД/ИИ на 390 px теперь в 2 колонках и не режутся. |
| 🟡 2 | Теги в таблицах ИИ и аудита выходили за колонки | **закрыто** | `AdminAiPanel.css:235-256`: ширины колонок приведены к прототипу (126/132/120/150/76/38, `min-width: 850px`), `.ai-table .adm-tag` переносится (`white-space: normal`, `max-width: 100%`), `.adm-tag--mono` остаётся `nowrap`. `AdminLogsPanel.css:420-437`: колонки аудита 132/148/200/160/34, `.audit-tbl .adm-tag` переносится. Длинные подписи `CATEGORY_LABELS`/`EVENT_LABELS` больше не наезжают на соседние колонки. |
| 🟡 3 | В логах не было состояний прототипа A: HTTP-тоггла и сброса фильтров | **закрыто** | `AdminLogsPanel.jsx:384, 430-478, 501-535, 714-748`: добавлен `httpOpen` с кнопкой `.logs-http-toggle` (`aria-expanded`, `aria-controls`), панель рендерится только при `httpOpen && showHttp`, где `showHttp` требует `http.requests > 0`; пустая обёртка не создаётся. Пустые состояния сервера/аудита переведены на `.adm-empty-state` с `role="status"`, учитывают `hasFilters` (`level`/`query`/`category`/`eventType`), показывают кнопку «Сбросить фильтры» и вызывают соответствующие `onLevel(null)/onQuery("")`/`onCategory(null)/onEventType(null)/onQuery("")`. |
| 🟡 4 | Доступность таблиц: скрытые заголовки на мобильном и тогглы без контекста | **закрыто** | `AdminPage.css:1950-1961`: на ≤760 px `thead` больше не `display: none`, а визуально скрыт (`position: absolute; width/height: 1px; clip; overflow: hidden`) — заголовки остаются в DOM; `data-label` из разметки удалены. У тогглов ИИ/логов/аудита `aria-label` содержит уровень/сообщение или компонент/сообщение/событие, добавлены `aria-controls` и `id` у detail-строк (`AdminAiPanel.jsx:486-500`, `AdminLogsPanel.jsx:566-580, 785-800`). Остаётся общий риск семантики `display: block/flex` на таблице в карточном режиме, но исходное замечание (скрытые заголовки/безымянные тогглы) устранено. |
| ⚪ 1 | Тесты: ослаблены проверки PostgreSQL и не покрыта новая интерактивность | **закрыто** | `frontend/e2e/admin.spec.js:644-648`: проверки вернулись в обновлённом виде (`gigachess`, `версия 16.4`), соответствуют `.adm-panel__sub` (`AdminDatabasePanel.jsx:265-267`). Добавлен e2e-тест `server log rows expand inline and empty search resets filters` (`admin.spec.js:875-910`): раскрытие строки, пустой поиск с кнопкой сброса, очистка `q` и возврат строки. Также обновлены ожидания плюрализации (`2 записи`, `1 пара`). HTTP-тоггл и чипы ИИ отдельным e2e всё ещё не покрыты — необязательное расширение. |
| ⚪ 2 | Потерянные пояснения и плюрализация | **частично; остаток — отклонено пользователем (2026-12-23)** | `storage.note` возвращён в hint KPI «Размер БД» (`AdminDatabasePanel.jsx:255`); `pluralRu` добавлен в `adminFormat.js:50-56` и применён в БД/ИИ/логах/справочниках (`AdminDatabasePanel.jsx:227,234,339,359,430`, `AdminAiPanel.jsx:270-341`, `AdminLogsPanel.jsx:350,493,706`, `AdminCatalogsSection.jsx:169,387`), строки e2e обновлены. `group.description` и видимая подсказка `check.hint` сознательно не возвращены по решению пользователя (hint остаётся в `title`, `AdminDatabasePanel.jsx:350`); зафиксировано как отклонённое пользователем. |
| ⚪ 3 | Мёртвый CSS/ARIA-шум | **закрыто** | `AdminPage.css:1638-1646`: удалены неиспользуемые `.adm-dot--gold/--red/--warn/--muted`, остался живой `.adm-dot--green`; `AdminLogsPanel.css` больше не содержит дублирующего `.logs-sr-only`, live-регион использует `.admin-sr-only` (`AdminLogsPanel.jsx:617`); у KPI/чипов добавлен `role="group"` (`AdminDatabasePanel.jsx:222`, `AdminAiPanel.jsx:300,391,398`, `AdminLogsPanel.jsx:251,258`); `data-label` удалены. |

### Новые находки (повторная проверка)

#### ⚪ 1. В одноколоночном `.db-pg-grid` на ≤420 px у 4-й ячейки остаётся лишняя левая рамка

`frontend/src/components/AdminDatabasePanel.css:488-502`, `:461-467`, `:63-65`

В новом `@media (max-width: 420px)` правило `.admin-page .db-pg-fact { border-left: 0; }` имеет специфичность (0,2,0), а более раннее правило из `@media (max-width: 680px)` `.admin-page .db-pg-fact:nth-child(3n+1) { border-left: 1px solid var(--adm-border-soft); }` — (0,3,0). Для четвёртой ячейки (`4 = 3n+1`, не попадает под `:nth-child(odd)` и `:nth-child(-n+2)`) побеждает правило 680 px, поэтому в одноколоночном режиме на телефоне у строки «Мёртвые строки» будет видна вертикальная линия слева, у остальных строк её не будет. Предложение: в `@media (max-width: 420px)` добавить `.admin-page .db-pg-fact:nth-child(3n+1), .admin-page .db-pg-fact:nth-child(n) { border-left: 0; }` (или перекрыть все `:nth-child` тем же селектором с более высокой/равной специфичностью).

#### ⚪ 2. Новый шеврон HTTP-тоггла не отключается в `prefers-reduced-motion`

`frontend/src/components/AdminLogsPanel.css:264-267, 611-617`

У `.logs-http-toggle__chev` есть `transition: transform .15s ease`, но в `@media (prefers-reduced-motion: reduce)` перечислены только `.adm-source-tab`, `.adm-level-chip`, `.logs-http__row`. Добавить `.admin-page .logs-http-toggle__chev` (и при желании `.logs-http-toggle`) в reduced-motion.

#### ⚪ 3. При ошибке валидации файла справочника фокус может теряться после повторного включения input

`frontend/src/components/AdminCatalogsSection.jsx:342-373, 286, 290`

Фокус модалки исправлен: `pickFile` сохраняет `document.activeElement` в `returnFocusRef` до `setCheckingKind`, `CatalogReportModal` возвращает фокус на сохранённый элемент или на `#admin-catalog-<kind>` после rAF (`:57-103`, проверено по коду). Но файл-инпут отключается на время проверки (`controlsDisabled = busy || dialog != null`, `disabled={controlsDisabled}`), и если `validateAdminCatalog` завершился ошибкой (модалка не открывается), в `catch`/`finally` нет восстановления фокуса: после `setCheckingKind(null)` фокус может остаться на `body`. Стоит в `catch` (после снятия `checkingKind`) вернуть фокус на `returnFocusRef.current` тем же rAF-способом. Это не блокирует и не относится к исходной находке 🟡 4 (модалка), но закрывает соседний путь.

### Проверено, претензий нет (повторно)

- **Правки из присланного списка**: `.adm-head` получил `border`, `border-radius`, `padding: 12px 16px` и непрозрачный `background: var(--adm-solid)` (`AdminPage.css:1375-1385`); токены `--adm-warn: #7a5510`, `--adm-info: #37657a` в светлой теме (`AdminPage.css:35-40`); фон раскрытой строки лога — `var(--adm-soft)` с золотой полоской `inset 2px 0 0 var(--adm-focus)` (`AdminLogsPanel.css:472-477`); `returnFocusRef` и fallback в модалке; `pickedLabels` в ИИ (`AdminAiPanel.jsx:152, 206, 239-250, 405-415`); заглушка «Справочников нет» при пустом ответе (`AdminCatalogsSection.jsx:423-430`); `.logs-http-toggle` `min-height: 28px`, селектор фокуса `.catalogs-section :where(button, a, label):focus-visible` вместо мёртвого `.catalogs`.
- **Импорты и хуки**: `pluralRu` импортируется там, где используется; `pickedLabels`/`selectFilter`/`clearAllFilters` согласованы, `pickedLabels` сбрасывается при сбросе всех фильтров; `httpOpen` объявлен на верхнем уровне `ServerLogs`; `returnFocusRef` передаётся в модалку; новых неиспользуемых импортов/переменных нет.
- **Логика**: периоды/уровни/поиск/категория/событие по-прежнему сбрасывают offset и раскрытие; серверный и аудиторский пустые ответы корректно различают `!data`, `available === false` и активные фильтры; сброс фильтров сбрасывает `q` и возвращает список; `httpOpen` не влияет на загрузку данных и сброс фильтров; HTTP-сводка при `requests === 0` не рендерит ни панель, ни тоггл; при `!data` и `httpOpen` скелетон показывается только на время первичной загрузки.
- **E2E-ожидания**: обновлённые тексты `2 записи`, `1 пара «код + эндпоинт»`, `gigachess`/`версия 16.4` соответствуют JSX; новый тест раскрытия строки и сброса фильтров согласован с `aria-label`/классами `.logs-empty`, `.detail-row`, `.log-row`; старые селекторы `.db-postgres`, `.db-table`, `.db-table__size`, `.db-checks`, `.logs-summary*`, `.logs-http*`, `.logs-toolbar .logs-input`, `role=tab` не затронуты.
- **Темы/каскад**: новые значения `--adm-warn`/`--adm-info` используются в обеих темах; `.adm-head` фон/рамка не конфликтуют с `.admin-heading`; `.adm-tag` переопределения в таблицах (`AdminAiPanel.css:247-257`, `AdminLogsPanel.css:430-437`) перекрывают базовый `white-space: nowrap`; `.db-pg-grid` на ≤420 перекрывает 680-е правило по `grid-template-columns` (мелкий исключён в ⚪ 1); `git diff --check` чистый.
- **`frontend/dist`**: пересобран после правок (13:29); в CSS уже есть новые правила (`grid-template-columns` 2 колонки на `<=760`, 4 колонки на `761…1060`, `width>=761px`, `.adm-head` с `padding: 12px 16px`, `.logs-http-toggle`, ширины колонок ИИ/аудита). Старые ассеты удалены, новые `frontend/dist/assets/index-CLIvWy5r.js` и `index-CoRbPDyl.css` untracked, `index.html` ссылается на них — при коммите бандла нужен `git add`.

### Ограничения повторной проверки

- Приложение, сборку, `npm test` и Playwright не перезапускал; опираюсь на заявленные 61 unit pass / 30 e2e pass и чтение кода/собранного CSS. Визуальные пункты ⚪ 1 и ⚪ 2 выведены из специфичности CSS; ⚪ 3 — из порядка React-обновлений и поведения `disabled` у сфокусированного файл-инпута.
- Скринридер/клавиатурный проход по мобильному карточному режиму после замены `thead` на sr-only не запускался: по коду заголовки остались в DOM, `aria-controls`/`id` связаны, но фактическую озвучку в браузере не проверял.
- `frontend/dist` по-прежнему не ревьюился; изменения предыдущих итераций (`AdminDocumentsPanel`, `AdminChatsPanel`, `AdminUi`, `style.css`, соответствующие e2e-тесты) не перепроверял.
- Реальные данные backend не запускались; длинные подписи проверены по словарям `backend/services/ai_error_log.py`/`audit_log.py`.

### Итоговый вердикт

**Можно мержить.** Все 🟡 1–4 первичного ревью закрыты; ⚪ 1 и ⚪ 3 закрыты, ⚪ 2 закрыто частично (остаток `group.description`/`check.hint` — «отклонено пользователем (2026-12-23)»). Новые ⚪ 1–3 — мелкие косметические/доступностные замечания в только что добавленных ветках (лишняя рамка 4-й ячейки PostgreSQL на ≤420 px, reduced-motion для шеврона HTTP-тоггла, возврат фокуса при ошибке валидации справочника), блокирующих 🔴 нет. Напоминание: новые ассеты `dist` untracked — добавить через `git add` при коммите бандла.
