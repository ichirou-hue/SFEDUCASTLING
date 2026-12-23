# Design review: объединённая страница «Разбор партий» (`/mistakes`)

Дата: 2026-12-23. Срез: ветка `feature/branches`, рабочее дерево поверх `137d9a2`; изменены `frontend/src/app.jsx`, `frontend/src/components/GameMistakesPage.jsx`, `GameMistakesPage.css`, `GameReviewPage.jsx`, `TopBar.jsx`, `Sidebar.jsx`, `UserProfilePage.jsx`, `Chessboard.jsx`, а также пересобран `frontend/dist` (`index-CUgpeQf_.css`, `index-BPsEh_Dj.js`). Сервер `http://127.0.0.1:8005` раздаёт именно эту сборку (проверено `curl`: `index.html` и оба ассета отвечают 200).

## Что и как проверено

**По коду:** прочитаны все изменённые файлы, `GameReviewPage.css`, `light.css`, `mobile.css`, `Club.css`, `home.css`, `frontend/e2e/reviewMistakes.spec.js`; сверены роуты, разметка, ARIA-атрибуты, обработчики, CSS-селекторы тёмной и светлой тем, правила мобильной нижней навигации и переопределения архива в светлой теме.

**В браузере:** Chromium/Playwright 1.64.1 (headless), запущенный сервер `http://127.0.0.1:8005`, API замокан по образцу `frontend/e2e/reviewMistakes.spec.js` (профиль, `/api/auth/me`, `/api/game/mistakes*`, `/api/game/local-history`, `/api/game/review`, `/api/game/:id`, импорт Lichess). Проверены маршруты `/mistakes`, `/mistakes?tab=history`, `/mistakes/51`, `/review/game/server-7001`.

- **Размеры:** 1280×900, 768×1024, 390×844, 360×844.
- **Темы:** `dark` и `light` (для встроенного архива в том числе hover строки, открытый импорт, пустое состояние).
- **Состояния:** список ошибок с 25 позициями, фильтры, 2-я страница пагинации, восстановление; история с карточками и «Показать ещё»; открытый «Импорт партий»; пусто/загрузка/ошибка для обеих вкладок (загрузка — с искусственной задержкой ответа 1.8 с); детальная позиция; детальный разбор партии.
- **Навигация и ввод:** активность одной вкладки «Разбор партий» (mobile-подпись «Разбор») и `aria-current="page"` на всех четырёх маршрутах; переполнение шапки; Tab+Enter по вкладкам; фокус на вкладках, фильтрах, карточках, пагинации, кнопках и строках архива; `elementFromPoint` для нижних кнопок относительно фиксированной mobile-навигации; горизонтальный overflow (`scrollWidth`/`clientWidth` и обход видимых элементов).
- **Контраст:** рассчитан по фактическим `getComputedStyle` для ключевых пар (фон градиентов брался по базовому цвету/непрозрачному слою).

Скриншоты сохранены в `docs/design-reviews/assets/merged-review-mistakes/` (49 файлов), основные:

- `desktop-1280-dark-mistakes-list.png`, `desktop-1280-dark-history.png`, `desktop-1280-light-history.png`, `desktop-1280-light-history-import-open.png`, `desktop-1280-light-history-empty.png`
- `desktop-1280-dark-history-loading.png`, `desktop-1280-dark-history-error.png`, `desktop-1280-dark-history-empty.png`, `desktop-1280-dark-mistakes-empty.png`, `desktop-1280-dark-mistakes-error.png`
- `desktop-1280-dark-mistake-detail.png`, `desktop-1280-dark-review-game.png`
- `tablet-768-dark-mistakes.png`, `tablet-768-dark-history.png`, `tablet-768-dark-mistake-detail.png`, `tablet-768-dark-review-game.png`
- `mobile-390-dark-mistakes-top.png`, `mobile-390-dark-mistakes-bottom.png`, `mobile-390-dark-history-top.png`, `mobile-390-dark-history-bottom.png`, `mobile-390-dark-mistake-detail.png`, `mobile-390-dark-review-game.png`
- `mobile-360-dark-mistakes-top.png`, `mobile-360-dark-history-top.png`, `mobile-360-light-history-top.png`, `mobile-360-dark-history-import-open.png`, `mobile-360-dark-mistakes-bottom.png`, `mobile-360-light-history-bottom.png`
- `desktop-1280-dark-tabs-focus.png`, `desktop-1280-dark-mistakes-card-focus.png`, `desktop-1280-dark-pagination-focus.png`, `desktop-1280-dark-mistake-detail-focus.png`, `desktop-1280-dark-history-row-focus.png`, `desktop-1280-light-history-row-hover.png`

## Находки

Блокирующих 🔴 нет: обе проблемы из ревью `docs/reviews/2026-12-23-merge-review-mistakes.md` закрыты (подсветка раздела на `/review/game/:id` и `/mistakes/:id` работает на desktop и mobile; нижняя навигация оставляет 16 px до «Далее →» и «Показать ещё» на 390 и 360; светлая тема больше не перекрашивает строки и пустое состояние архива в белое — проверены `getComputedStyle` и скриншоты). Коллизия `.game-mistakes-history` тоже устранена (блок попыток переименован в `.game-mistakes-attempts`).

### 🟡 1. Активный фильтр статуса «Мои ошибки» не передан ассистивным технологиям

`frontend/src/components/GameMistakesPage.jsx:295-298`

Кнопки `.gm-filter` внутри `role="group" aria-label="Фильтр по статусу"` получают только CSS-класс `is-active`; `aria-pressed` или `aria-current` у них нет. В браузере до и после переключения на «Не разобрано» у всех четырёх кнопок `ariaPressed: null` (в истории при этом `aria-pressed` корректно выставлен у «Все / С Maia / С людьми» и у платформ импорта). Пользователь скринридера на `/mistakes` не узнаёт, какой статус выбран, а e2e-проверка смотрит только класс. Предложение: добавить `aria-pressed={filter === value}` (или перевести группу на `radiogroup`/`role="radio"` с `aria-checked`) и проверить это в `reviewMistakes.spec.js`.

### 🟡 2. На вкладке «История партий» нет состояния загрузки, а пустой текст показывается во время загрузки и при ошибке

`frontend/src/components/GameReviewPage.jsx:352-381, 405-426`

`loadingArchive` выставляется, но нигде не отрисовывается: при запросе `/api/game/local-history`, длящемся 1.8 с, на `/mistakes?tab=history` (1280×900) уже через 0.5 с показан `.review-empty` «Завершённых партий пока нет…», а `role="status"`/`aria-busy` отсутствует. При ответе 500 одновременно остаются `role="alert"` «Не удалось загрузить архив.» и тот же текст «Завершённых партий пока нет. Сыграйте партию…», то есть интерфейс сообщает и об ошибке, и о том, что партий нет (скриншоты `desktop-1280-dark-history-loading.png`, `desktop-1280-dark-history-error.png`, `desktop-1280-light-history-error.png`). «Показать ещё» на время загрузки лишь становится disabled, без текста/спиннера. Предложение: при `loadingArchive && !games.length` показывать загрузочное состояние (`role="status"`, например «Загружаем архив партий…» и/или skeleton), не рендерить `.review-empty` при `error` (оставить ошибку с повторной попыткой), повесить `aria-busy={loadingArchive}` на `.review-archive`; ожидание `.review-empty` в тесте ошибки (`frontend/e2e/reviewMistakes.spec.js:426`) обновить.

### ⚪ 1. Загрузка детальной страницы ошибки подписана как загрузка всего архива

`frontend/src/components/GameMistakesPage.jsx:242`

На `/mistakes/:id` при `loading` показывается тот же текст «Загружаем шахматный архив…», что и для списка ошибок, хотя грузится одна позиция. Условие видно при медленном ответе `GET /api/game/mistakes/:id` или при переходе по карточке. Предложение: для `mistakeId` использовать отдельную подпись, например «Загружаем позицию…».

### ⚪ 2. Для большинства контролов нет явного `:focus-visible` в стиле страницы

`frontend/src/components/GameMistakesPage.css:32, 50, 72, 77, 83`; `frontend/src/components/GameReviewPage.jsx:386-431`

Явный фокус-ринг (2 px золотой) задан только для вкладок `.game-mistakes-tabs a:focus-visible` и строк архива `.review-game-row:focus-visible` (в том числе light-переопределение). У `.gm-filter button`, `.game-mistakes-card`, `.game-mistakes-pagination button`, `.gm-btn` и кнопок `.archive-tools` остаётся браузерный `outline: rgb(238, 238, 238) auto 1px` (проверено на активном фильтре, «Назад», «← Все позиции»). Кольцо видно на скриншотах, но оно разной толщины и цвета с дизайн-системой, а на золотой активной кнопке/вкладке менее заметно, чем на тёмном фоне. Предложение: задать общее `:focus-visible { outline: 2px solid #e0c58e; outline-offset: 2px }` для интерактивных элементов `.game-mistakes-page` и `.archive-tools` (с проверкой на светлую тему, где страница остаётся тёмной).

### ⚪ 3. Декоративные иконки KPI озвучиваются, а `<time>` не имеет `dateTime`

`frontend/src/components/GameMistakesPage.jsx:259-262, 315`

Иконки `♟`, `!`, `↻`, `✓` в `.gm-kpi-icon` не помечены `aria-hidden="true"` (в отличие от арта hero, иконки восстановления и иллюстрации пустого состояния), поэтому скринридер зачитывает их вместе с названием показателя («♟ Всего ошибок 25»). У `<time>{gameDate(item.created_at)}</time>` нет атрибута `dateTime={item.created_at}`. Предложение: добавить `aria-hidden="true"` декоративным глифам и `dateTime` элементу времени.

### ⚪ 4. Заголовок блока восстановления противоречит счётчикам при уже сохранённых ошибках

`frontend/src/components/GameMistakesPage.jsx:265-290`

На `/mistakes` с 25 сохранёнными ошибками и 12 серверными партиями (скриншот `desktop-1280-dark-mistakes-list.png`) блок восстановления всё равно озаглавлен «Партии есть, а ошибок нет?» и предлагает восстановить ошибки, хотя KPI показывают «Всего ошибок 25», «Ждут исправления 19». Пользователь может решить, что архив не обработан. Предложение: менять заголовок/подпись при `allCount > 0` (например, «Проверить старый архив партий») или сворачивать блок, когда восстанавливать нечего (`!overview?.server_games && !localGames.length && !anonymousGames.length`); решение продуктовое, поэтому ⚪.

## Проверено, претензий нет

- **Навигация и активные состояния.** В верхней навигации одна ссылка `/mistakes` с подписью «Разбор партий» (mobile-подпись «Разбор»), ссылки `/review` нет. `top-nav-link--active` и `aria-current="page"` присутствуют на `/mistakes`, `/mistakes?tab=history`, `/mistakes/51`, `/review/game/server-7001` на desktop и mobile (360/390). `Sidebar.jsx` не смонтирован в текущем `App` (импортов `<Sidebar` в `src` нет), но его логика активности совпадает с `TopBar` по коду.
- **Шапка.** На 1280, 768, 390 и 360 `.top-bar` не переполняется (`scrollWidth == clientWidth`), на 768 все 6 пунктов меню влезают (326 px при доступной ширине между логотипом и user-box), на 390/360 фиксированная нижняя навигация вписана в вьюпорт (390: x=10..380; 360: x=6..354), горизонтального overflow нет ни на одной проверенной странице/состоянии (включая открытый импорт на 360/390 и детальную страницу с доской 310 px на 390).
- **Hero, переключатель вкладок.** Заголовок `h1` «Разбор партий», `nav[aria-label="Разделы разбора"]`, `aria-current="page"` только у активной вкладки; активная/неактивная вкладки различимы (контраст 8.43 и 7.34), фокус 2 px `#e0c58e` виден; Tab→Tab→Enter переключает на `/mistakes?tab=history` и обратно; на ≤600 вкладки занимают две равные колонки; на `/mistakes/:id` вкладки скрыты, есть «← Все позиции».
- **«Мои ошибки».** KPI, счётчики восстановления, сетка карточек, фильтры, пагинация (1/2 → 2/2, «Далее →» disabled на последней), пустое состояние со ссылкой на историю, alert ошибки (`role="alert"`) и загрузка (`role="status"`) отрисовываются корректно; на 360/390 нижние кнопки пагинации находятся выше `.top-nav` на 16 px и реально кликабельны (`elementFromPoint` возвращает кнопку), padding-bottom страницы 90 px.
- **«История партий».** Заголовок секции связан с `aria-labelledby="game-mistakes-history-title"`; фильтры «Все / С Maia / С людьми» и платформы импорта имеют `aria-pressed`; «Импорт партий» открывается/закрывается, на 360/390 не даёт overflow; карточки `.review-game-row` вписываются в вьюпорт (360: 334 px, 390: 364 px), «Показать ещё» над нижней навигацией с зазором 16 px и кликабелен.
- **Светлая тема.** `/mistakes` остаётся тёмной страницей, а встроенный архив внутри неё — тёмным: `.review-game-row` = `rgba(7,25,27,.937)`, hover = `rgb(16,38,40)` без белого градиента, текст строк 9.5–16:1, `.review-empty` = `#b5bfbb` на `#061314` (10.02:1), тулбар и фильтры архива тёмные (`#142c2c`/`#d6b77c`), у активного фильтра контраст 8.43. В light-теме пустое состояние истории читается, ошибка архива `#ffd2c9`.
- **Контраст ключевых пар (dark).** Вкладки 7.34/8.43, KPI name/small/strong 9.58/5.60/15.04, recovery p 7.23, card meta/time 8.28/5.87, pagination 8.12/10.24, hero p 9.10, history head p 10.0, archive row 9.57–15.99 — все ≥ 4.5:1. `pageerror` нет; в консоли только уже существующие предупреждения CSP о заблокированном `fonts.googleapis.com`.

## Ограничения

- Бэкенд и реальные движки (Stockfish/Maia/LLM) не запускались: все API-ответы, включая ошибки и задержки загрузки, замоканы; проверены только UI-состояния, а не реальные данные/производительность.
- Проверялся только Chromium (Playwright 1.64.1); Firefox и Safari/WebKit не проверялись.
- Автоматического аудита доступности (axe/WAVE) не было: роли, заголовки и ARIA проверены по коду и через DOM/Playwright, контраст рассчитан вручную по вычисленным цветам (для градиентов использован базовый цвет слоя, поэтому возможна небольшая погрешность).
- Полный набор e2e (`npm run test:e2e`) не перезапускался; его сценарии и моки использованы как основа для собственного Playwright-скрипта на порту 8005 (`/tmp/opencode/audit-mistakes.cjs`, `/tmp/opencode/audit2.cjs`), продакшен-код и тесты не менялись.
- `Sidebar.jsx` в текущей сборке не рендерится (в `src` нет импорта компонента), поэтому его активное состояние проверено только по коду.
- Область проверки ограничена объединённой страницей «Разбор партий» и упомянутыми детальными маршрутами; остальные страницы приложения не аудировались.

## Повторная проверка (2026-12-23)

Срез: рабочее дерево поверх `137d9a2` с исправлениями; `frontend/dist` пересобран (`index-BXIYlrwG.css`, `index-DmblPTwJ.js`), сервер `http://127.0.0.1:8005` раздаёт именно эту сборку (проверено `curl` и `dist/index.html`). По сообщению разработчика: `npm test` — 138 pass, полный Playwright — 202 passed. Независимо перепроверено в Chromium/Playwright на 8005 с теми же моками API (задержки загрузки 1.8 с, ошибка 500, 25 позиций, 390/360/1280, dark/light); новые скриншоты — `assets/merged-review-mistakes/rereview-*.png`. Код и тесты при перепроверке не менялись.

### Статусы находок

- **🟡 1 — закрыто.** `frontend/src/components/GameMistakesPage.jsx:299-310`: у кнопок статусов добавлен `aria-pressed={filter === value}`. В браузере у всех четырёх кнопок есть `aria-pressed`: до клика «Все» = `true`, остальные `false`; после клика «Не разобрано» — `true` у неё и `false` у «Все». Визуальный `is-active` совпадает с `aria-pressed`, регрессий нет.
- **🟡 2 — закрыто.** `frontend/src/components/GameReviewPage.jsx:352, 403-409, 435-439`, `GameMistakesPage.css:91`, `frontend/e2e/reviewMistakes.spec.js:420-429`. При задержанном ответе `/api/game/local-history` через 0.5 с виден `.gm-history-status[role="status"][aria-busy="true"]` с текстом «Загружаем историю партий…» и спиннером (`animation-name: gm-spin`); `.review-empty`, `.review-game-row` и «Показать ещё» отсутствуют (0). После успешного ответа показываются 2 карточки и «Показать ещё», статус исчезает; при пустом успешном ответе остаётся корректный `.review-empty`; при 500 показывается только `role="alert"` «Не удалось загрузить архив.», без `.review-empty`, строк, `.review-archive` и «Показать ещё». E2E-ожидание обновлено на `.review-empty` count 0. В светлой теме статус и ошибка читаются на тёмной странице; на 360/390 статус и alert вписываются без overflow, после загрузки «Показать ещё» по-прежнему выше нижней навигации на 16 px и кликабельно.
- **⚪ 1 — закрыто.** `frontend/src/components/GameMistakesPage.jsx:242-245`: на `/mistakes/51` при задержке ответа показывается «Загружаем позицию…» (`role="status"`, вкладки скрыты), на `/mistakes` — прежнее «Загружаем шахматный архив…».
- **⚪ 2 — частично.** `frontend/src/components/GameMistakesPage.css:92`: добавлен общий `:focus-visible` (2 px `solid #e0c58e`, offset 2 px) для `.gm-btn`, `.gm-filter button`, `.game-mistakes-pagination button`, `.game-mistakes-card`, `.game-mistakes-promotion select`. Проверено с клавиатуры: активный фильтр «Не разобрано», карточка ошибки, «Назад» в пагинации, «← Все позиции», селект превращения — у всех `outline: rgb(224, 197, 142) solid 2px`. Осталась исходная часть про `.archive-tools`: кнопки фильтров архива, `summary` «Импорт партий» и кнопка импорта не входят в новый селектор и сохраняют браузерный `outline: rgb(238, 238, 238) auto 1px` (замерено на «С Maia»; скриншот `rereview-desktop-1280-dark-archive-focus.png`). Это не блокер и не регрессия; для полного закрытия достаточно распространить правило на `.game-mistakes-history .archive-tools :is(button, summary, input):focus-visible`.
- **⚪ 3 — закрыто.** `frontend/src/components/GameMistakesPage.jsx:263-266, 327`: у всех четырёх `.gm-kpi-icon` `aria-hidden="true"`; у `<time>` в карточках `dateTime="2026-12-03T12:00:00Z"` (совпадает с `created_at`).
- **⚪ 4 — закрыто.** `frontend/src/components/GameMistakesPage.jsx:272`: при 25 сохранённых ошибках заголовок блока — «Проверить старые партии»; при 0 ошибках сохраняется «Партии есть, а ошибок нет?».

### Регрессии

Не выявлено: на 1280/390/360 нет горизонтального overflow и переполнения шапки; нижняя навигация после загрузки истории не перекрывает «Показать ещё» (зазор 16 px, `elementFromPoint` возвращает кнопку); светлая тема архива остаётся тёмной; `pageerror` нет, не относящихся к уже известному CSP-предупреждению о `fonts.googleapis.com` ошибок консоли нет. Полный e2e-набор независимо не перезапускался (взяты результаты разработчика 202 passed и обновлённый код теста; собственные браузерные сценарии на 8005 пройдены).

## Вердикт

**Можно мержить.** Блокирующих 🔴 нет; 🟡 1 и 🟡 2 закрыты, ⚪ 1, ⚪ 3 и ⚪ 4 закрыты. ⚪ 2 закрыта частично: единый `focus-visible` есть у контролов страницы и детальной позиции, но контролы `.archive-tools` (кнопки фильтров, `summary`, импорт) всё ещё используют браузерный 1 px outline — не блокирует, можно доделать отдельно.
