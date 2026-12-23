# Ревью: объединение вкладок «Разбор» и «Мои ошибки» в «Разбор партий»

Ветка: `feature/branches`, рабочее дерево поверх `137d9a2` (HEAD не менялся). Дата: 2026-12-23.

Срез зафиксирован в 21:36: исходники фронтенда последний раз менялись в 21:22–21:23 (`GameReviewPage.jsx`, `GameMistakesPage.jsx`, `GameMistakesPage.css`, `TopBar.jsx`, `Sidebar.jsx`, `app.jsx`, `Chessboard.jsx`, `UserProfilePage.jsx`, `dist`), а тесты дописывались во время ревью — `frontend/e2e/reviewMistakes.spec.js` изменялся в 21:28 и 21:34, `frontend/tests/reviewLinks.test.js` появился в 21:28. Все проверки и находки ниже относятся к этому финальному срезу (md5: `TopBar.jsx e109e337…`, `GameMistakesPage.css e1920d8e…`, `GameMistakesPage.jsx b6a5ca8a…`, `GameReviewPage.jsx 98017724…`, `reviewMistakes.spec.js a9ad801b…`).

## Контекст правки

- **`frontend/src/app.jsx:550`** — `/review` теперь `Navigate to="/mistakes?tab=history" replace`; `/review/game/:gameId`, `/mistakes`, `/mistakes/:mistakeId` остались отдельными маршрутами.
- **`frontend/src/components/GameReviewPage.jsx`** — архив партий вынесен в экспортируемый `GameArchive` (фильтры `all/bot/pvp`, курсор/«Показать ещё», импорт, локальные партии и дедупликация); в `GameReviewPage` осталась детальная страница, fallback при `!detail` — `<Navigate to="/mistakes?tab=history" replace />`, ссылка «К истории партий» ведёт на вкладку истории. Эффект детальной загрузки с сервера теперь с зависимостью `[gameId]`.
- **`frontend/src/components/GameMistakesPage.jsx` / `.css`** — на `/mistakes` добавлены вкладки «Мои ошибки / История партий» через `?tab=history`; на вкладке истории рендерится `GameArchive`, ошибки/уведомления/загрузка и опрос фоновой обработки ошибок на ней отключены; запросы ошибок не идут на вкладке истории. Детальная страница `/mistakes/:id` сохраняет прежнее поведение, вкладки на ней скрыты.
- **`TopBar.jsx`, `Sidebar.jsx`** — одна вкладка «Разбор партий» с маршрутом `/mistakes`; в мобильной навигации подпись «Разбор».
- **`Chessboard.jsx`, `UserProfilePage.jsx`** — fallback-ссылки на разбор переведены с `/review` на `/mistakes?tab=history`.
- **Тесты** — новый `frontend/e2e/reviewMistakes.spec.js` (18 сценариев, в т.ч. мобильный, клавиатура, запросы по вкладкам, ошибки, детальные страницы, редирект `/review`, недельный план, профиль) и новый `frontend/tests/reviewLinks.test.js` (сканирование исходников `Chessboard.jsx`/`Sidebar.jsx`).
- **`frontend/dist`** — пересобран: `index-CvohF0Jq.js`, `index-DEIwZq6-.css`; старые ассеты удалены.

## Как проверялось

- `git diff 137d9a2 -- frontend/src frontend/dist/index.html`, `git status --short`, `git diff --check` — чтение всех изменённых файлов, `grep` по `/review`, `/mistakes`, «Мои ошибки», «Разбор партий» в `src`, `tests`, `e2e`.
- `cd frontend && npm test` — **138 pass, 0 fail** (включая новые `tests/reviewLinks.test.js`).
- `cd frontend && npx vite build --outDir /tmp/opencode/build-check2 --emptyOutDir` — успешно; хеши совпали с `frontend/dist` (`index-CvohF0Jq.js`, `index-DEIwZq6-.css`), `dist/index.html` ссылается на них.
- Playwright, десктоп: `npx playwright test e2e/reviewMistakes.spec.js e2e/pages.spec.js e2e/pvp.spec.js --project=desktop --retries=0` — **30 passed, 1 skipped, 1 failed** (падение: `reviewMistakes.spec.js:506` «top bar marks Разбор партий active on game review detail»).
- Playwright, мобильный: `npx playwright test e2e/reviewMistakes.spec.js --project=mobile --retries=0` — **14 passed, 4 failed** (`reviewMistakes.spec.js:248`, `:350` — таймаут клика, перехвачен `.top-nav`; `:506` — активность пункта меню; `:553` — `pagination button bottom 786.9375px is under fixed nav top 765px`). Ранее на том же срезе исходников `pages.spec.js`/`pvp.spec.js` прошли в обоих проектах (16/16 desktop, 16/16 mobile; до дописывания `reviewMistakes.spec.js`).
- Браузерные проверки на `vite preview` (временный Playwright-скрипт, моки API): изоляция запросов по вкладкам, переключение клавиатурой (Tab+Enter), отсутствие горизонтального переполнения на 1280×900 и 390×844, возврат `goBack` после редиректа `/review` (возврат на `/training`, т.к. redirect с `replace`), трассировка `/review/` (редирект), вычисленные стили `.game-mistakes-history` на `/mistakes/55`, цвета в светлой теме (`sfedu_theme=light`), ширина/позиции элементов относительно фиксированной нижней навигации на мобильном.

## Находки

### 🔴 1. Вкладка «Разбор партий» не активна на `/review/game/:id`, новый e2e падает в обоих проектах

`frontend/src/components/TopBar.jsx:20`, `frontend/src/components/Sidebar.jsx:58-67`, `frontend/src/app.jsx:551`, `frontend/e2e/reviewMistakes.spec.js:506-513`

Единственный пункт меню — `NavLink to="/mistakes"`. React Router считает его активным только на путях с префиксом `/mistakes`, а детальная страница разбора партии осталась на `/review/game/:gameId` (`app.jsx:551`). Раньше `NavLink to="/review"` был активен и на `/review/game/...`; теперь при открытии партии из истории/ссылки пункт «Разбор партий» в верхнем меню/нижней мобильной навигации и в сайдбаре не подсвечивается и не имеет `aria-current="page"`. Проверено в браузере: на `/review/game/server-7001` `.top-nav-link--active` отсутствует, у ссылки `class="top-nav-link "`. Новый тест `reviewMistakes.spec.js:506` («top bar marks Разбор партий active on game review detail») падает и на desktop, и на mobile (`Expected /top-nav-link--active/, received "top-nav-link "`), то есть CI (`npm run test:e2e`, оба проекта) красный.

Предложение: считать раздел активным для `/mistakes`, `/mistakes/*`, `/review` и `/review/game/*` — например, вычислять класс/`aria-current` по `useLocation()`/`useMatch('/review/game/:gameId')` в `TopBar` и `Sidebar` (или завести общий помощник). Для `TopBar` это уже требует добавленный тест; стоит также закрепить активность в `Sidebar` (сейчас тест проверяет только `.top-nav`).

### 🔴 2. На мобильном фиксированная нижняя навигация перекрывает «Далее →» и «Показать ещё»

`frontend/src/components/GameMistakesPage.css:85`, `frontend/src/mobile.css:164-171, 386-399`, `frontend/e2e/reviewMistakes.spec.js:248, 350, 553`

На `≤600px` у `.game-mistakes-page` задано `padding: 18px 13px 52px`, тогда как фиксированная `.top-nav` имеет высоту 66px и отступ 8px (`--mobile-footer-clearance: 74px`), а самой страницы нет в списке селекторов `mobile.css:386-399`, которым выставляется `padding-bottom: var(--mobile-footer-clearance)`. При прокрутке вниз элементы управления у нижнего края остаются под меню: на Pixel 7 у кнопки «Далее →» `bottom = 786.9px` при `navTop = 765px`; центр кнопки попадает в `.top-nav`, и Playwright-клик перехватывается ссылкой меню (`TimeoutError: locator.click ... <nav class="top-nav"> ... intercepts pointer events`). Пользователь видит кнопки частично под панелью и при тапе попадает в пункт навигации. Это ломает три мобильных теста: `mistakes filters and pagination request the expected pages` (`:248`), `history tab switches filters, loads more games and imports` (`:350`) и `mobile fixed nav does not cover pagination and load-more controls` (`:553`, сообщение `pagination button bottom 786.9375px is under fixed nav top 765px`). Для «Показать ещё» в истории рендерится тот же контейнер `.game-mistakes-page`, поэтому новая кнопка также перекрыта.

Предложение: на мобильном дать `.game-mistakes-page` отступ снизу не меньше `var(--mobile-footer-clearance)` плюс зазор (например, `padding-bottom: calc(var(--mobile-footer-clearance, 74px) + 16px)` и `scroll-padding-bottom: var(--mobile-footer-clearance)`), вынеся это в `mobile.css` (добавить класс в список `:386-399` или отдельное правило после `GameMistakesPage.css` с нужной специфичностью) и убрать/переопределить `52px` из `GameMistakesPage.css:85`. Проверить обе вкладки на максимальной прокрутке при 390/412px. Замечание: `52px` для пагинации `/mistakes` было и до объединения, но теперь это блокирует новые мобильные тесты и затрагивает новую кнопку истории.

### 🟡 1. Светлая тема: правила `.review-page` из `light.css` перекрашивают архив внутри тёмной страницы `/mistakes`

`frontend/src/light.css:1094-1102, 1138-1154, 1172-1184`, `frontend/src/components/GameMistakesPage.css:1-8, 44-45`, `frontend/src/components/GameReviewPage.jsx:405-428`

Правила светлой темы для архива (`:root[data-theme="light"] .review-game-row`, `.review-empty` и т.д.) глобальные и раньше применялись только внутри `.review-page`. После переноса `GameArchive` в `.game-mistakes-page`, у которой нет ни одного правила в `light.css`/`theme.css` и которая в светлой теме остаётся тёмной (`background:#061314`), в `/mistakes?tab=history` при `sfedu_theme=light` получаем: строки архива — светлые карточки (`background: var(--lt-surface)`, градиент `rgba(255,255,255,.97) → rgba(250,247,239,.95)`) на тёмной странице; пустое состояние `.review-empty` — цвет `var(--lt-muted)` `rgb(95,112,103)` на фоне `rgb(6,19,20)` (контраст ≈3.9:1, ниже AA для обычного текста; правило `.game-mistakes-history .review-empty { color:#a9bab4 }` проигрывает по специфичности `:root[data-theme="light"] .review-empty`). На скриншоте 1280×900 текст «Завершённых партий пока нет…» почти не читается, а белые карточки выбиваются из тёмной страницы. Остальные элементы (`archive-tools`, вкладки, заголовок) остаются тёмными.

Предложение: ограничить светлые правила архива контекстом `.review-page` (например, `:root[data-theme="light"] .review-page .review-game-row`, `.review-page .review-empty`, `.review-page .review-game-info span` и т.д.), чтобы встроенный `GameArchive` наследовал тёмную палитру `/mistakes`; либо добавить `.game-mistakes-history` светлую/тёмную тему согласованно со всей страницей. Проверить оба состояния (с партиями и пустое) на 1280 и 390 в светлой теме.

### 🟡 2. Коллизия класса `.game-mistakes-history`: секция вкладки истории и блок «История попыток» на детальной странице

`frontend/src/components/GameMistakesPage.css:33-45` и `:82`, `frontend/src/components/GameMistakesPage.jsx:245` и `:376`

Новое правило `.game-mistakes-history { display:grid; gap:18px }` и все новые дочерние селекторы используют то же имя, что и существовавший блок истории попыток `.game-mistakes-history` (`margin-top:24px; padding-top:10px; border-top:1px solid var(--gm-line)` + `h3/ul/li`). В результате: (1) на `/mistakes/:id` блок «История попыток» стал grid-контейнером с `gap:18px` — между `h3` и списком появился дополнительный зазор 18px (замерено: `ul.top - h3.bottom = 18px`, при `h3 margin-bottom: 0`), чего не было до правки; (2) на вкладке истории `<section class="game-mistakes-history">` унаследовала `margin-top:24px; padding-top:10px; border-top:1px solid …` и правила для `h3/ul/li` от блока попыток — над «АРХИВ» появилась разделительная линия с отступами, которых новая вёрстка не задавал. Это хрупкая связь: любое изменение стилей «Истории попыток» будет менять вкладку истории и наоборот.

Предложение: переименовать новый класс секции (например, `.game-mistakes-archive-section` / `.game-mistakes-history-tab`) и обновить селекторы `:33-45` и JSX `:245`, либо ограничить старые правила контекстом `.game-mistakes-info .game-mistakes-history` (тогда и `:82` не зацепит новую секцию).

### ⚪ 1. `weekPlanModel` продолжает генерировать ссылки на устаревший `/review`

`frontend/src/weekPlanModel.js:21`, `frontend/tests/weekPlan.test.js:23-25`, `frontend/e2e/reviewMistakes.spec.js:686-706`

Клик по задаче недельного плана работает: `/review` редиректит на `/mistakes?tab=history` с `replace`, e2e это проверяет (и тест проходит). Но новый UI продолжает создавать ссылки на legacy-маршрут и закрепляет это в юнит-тесте (`weekPlanLink(...) === "/review"`) и в e2e (`href="/review"`). Это лишний redirect-хоп и связанность с редиректом, который со временем может быть удалён. Предложение: возвращать из `weekPlanLink` сразу `/mistakes?tab=history`, обновить `tests/weekPlan.test.js:23-25` и ожидание `href` в e2e; сам маршрут `/review` оставить для старых закладок.

### ⚪ 2. `tests/reviewLinks.test.js` проверяет исходники регулярками и не проверяет поведение

`frontend/tests/reviewLinks.test.js:3-22`

Тест читает `Chessboard.jsx`/`Sidebar.jsx` через `readFileSync` и ищет `source.includes('"/review"')`, `match(/\/mistakes\?tab=history/g)` и `to="\/mistakes"`. Это единственный такой тест в `frontend/tests`; он сломается при смене кавычек/форматирования/разбиении строки на константу и ничего не говорит о фактическом поведении ссылок (поведение fallback-ссылок `Chessboard` в e2e не покрыто). Предложение: вынести формирование fallback-маршрута в чистую функцию и тестировать её, либо проверять рендер/`href` в Playwright; если оставлять сканирование, делать его устойчивым к форматированию.

### ⚪ 3. Мёртвая ветка вывода ошибки в `GameArchive`

`frontend/src/components/GameReviewPage.jsx:401-404` (и эффект `:355-356`)

`{error && !getAccessToken() && <p role="alert">{error}</p>}` никогда не отрисуется: `error` выставляется только внутри эффекта, который при отсутствии токена сразу возвращает `undefined`; при наличии токена ошибка уже выводится строкой выше внутри `.archive-tools`. Лишний дублирующий условный рендер стоит убрать (или, если планировался показ ошибки без токена, задавать её явно).

## Проверено, претензий нет

- **Роутинг и старые ссылки.** `/review` → `<Navigate to="/mistakes?tab=history" replace>`; проверено, что `goBack` после перехода на `/review` возвращает на предыдущую страницу (`/training`), а `/review/` с завершающим слэшем тоже редиректится. `/review/game/:gameId` и `/mistakes/:id` остаются рабочими (e2e `server game review keeps history back link and mistake links`, `mistake detail opens from /mistakes/:id...`; `pvp.spec` и `profileBlocks.spec` ожидания `/review/game/server-*` сохранены). Циклов редиректов нет: fallback `GameReviewPage` при `!detail` ведёт на `/mistakes?tab=history`, а `/review` до компонента не доходит.
- **Перенос `GameArchive`.** Эффект загрузки архива перенесён без изменения логики: те же фильтры `all/bot/pvp`, `cursor`/`next_cursor`, `ArchiveImport.refresh` сбрасывает фильтр/страницу и инкрементит ревизию, локальные партии подмешиваются и дедуплицируются по сигнатуре, ответы устаревших запросов отсекаются флагом `active`, при отсутствии токена запросов нет и показываются только локальные партии. Проверены сценарии фильтров, «Показать ещё», импорта и ошибки загрузки (e2e + ручной прогон с моками).
- **`GameMistakesPage` и изоляция вкладок.** На `/mistakes` не запрашивается `/api/game/local-history`, на `/mistakes?tab=history` — ни `/api/game/mistakes`, ни `/api/game/mistakes/recovery` (подтверждено логом запросов и e2e). При возврате на «Мои ошибки» данные перезапрашиваются, ошибка предыдущей загрузки сбрасывается, опрос `jobRunning` на истории останавливается и возобновляется при возврате. Детальная страница грузит позицию, скрывает вкладки, сохраняет «← Все позиции» и ссылку на исходную партию.
- **Доступность и вёрстка переключателя.** `nav[aria-label="Разделы разбора"]`, ссылки с `aria-current="page"` только у активной вкладки, видимый `:focus-visible`, переключение Tab/Enter работает, активный класс совпадает с URL (`?tab=history` / без параметра), заголовки `h1` → `h2 id="game-mistakes-history-title"` связаны через `aria-labelledby`. На 1280×900 и 390×844 горизонтального переполнения нет (`.tabs`, `.archive-tools`, `.review-game-row` вписываются в вьюпорт; e2e-тест `tabs and archive fit...` проходит в обоих проектах). Вкладки на ≤600 раскладываются в две равные колонки.
- **Сборка и тесты.** `npm test` — 138/138; `vite build` воспроизводит хеши `frontend/dist`; `git diff --check` чистый. `pages.spec.js` (`/review` с 401 API) и `pvp.spec.js` (переход `/review` → архив → детальный разбор) проходят.

## Ограничения ревью

- Полный набор e2e (`npm run test:e2e`, все спеки) не запускался: проверены только `reviewMistakes`, `pages`, `pvp` (desktop; для `pages`/`pvp` также mobile) и отдельные ручные сценарии на моках. Бэкенд не запускался, контракты API проверены по мокам существующих спек.
- Светлая тема проверялась только в браузере на моках (скриншоты и `getComputedStyle`); контраст посчитан вручную (≈3.9:1), инструментального аудита (axe/скриншотный контраст) не было.
- `frontend/dist/*` как код не ревьюился — проверена только воспроизводимость сборки по исходникам.
- Во время ревью тестовые файлы менялись другим процессом (см. срез): `frontend/e2e/reviewMistakes.spec.js` дописывался в 21:28 и 21:34, `frontend/tests/reviewLinks.test.js` добавлен в 21:28. В рабочем дереве эти файлы и новые ассеты `frontend/dist/assets/index-CvohF0Jq.js`, `index-DEIwZq6-.css` пока untracked — при коммите нужен `git add`; старые `index-BRjhc-rF.js`/`index-r3Y8x34r.css` удалены.

## Вердикт

**Нужны правки.** Сейчас CI красный: `npm run test:e2e` даёт 1 падение на desktop и 4 на mobile в `frontend/e2e/reviewMistakes.spec.js` (🔴 1 — потеря подсветки раздела на `/review/game/:id`; 🔴 2 — перекрытие нижней навигацией кнопок «Далее →» и «Показать ещё» на мобильном). После исправления этих двух пунктов и зелёного прогона `reviewMistakes`/`pages`/`pvp` в обоих проектах изменение можно мержить; 🟡 1 (светлая тема на вкладке истории) и 🟡 2 (коллизия `.game-mistakes-history`) желательно закрыть в этом же изменении, ⚪ 1–3 — необязательные улучшения.

---

## Повторная проверка (2026-12-23)

Срез: `feature/branches`, рабочее дерево поверх `137d9a2`, зафиксировано в 22:01. Исходники последний раз менялись в 21:39–21:56 (`TopBar.jsx`, `Sidebar.jsx` — 21:39; `GameMistakesPage.jsx` — 21:54; `GameMistakesPage.css` и `e2e/reviewMistakes.spec.js` — 21:55; `GameReviewPage.jsx` — 21:56); `frontend/dist` пересобран в 21:56: новые `index-BXIYlrwG.css` / `index-DmblPTwJ.js`, старые `index-CvohF0Jq.js` / `index-DEIwZq6-.css` удалены. `tests/reviewLinks.test.js` не менялся с 21:28. В рабочем дереве также появились артефакты дизайн-ревью `docs/design-reviews/2026-12-23-merged-review-mistakes.md` и `docs/design-reviews/assets/merged-review-mistakes/` — они не ревьюились.

### Как проверялось

- `git status --short`, `git diff 137d9a2 --stat`, чтение изменённых файлов (`TopBar.jsx`, `Sidebar.jsx`, `GameMistakesPage.jsx/.css`, `GameReviewPage.jsx`), `grep` по новым классам/правилам и тестам, `git diff --check` — чисто.
- `cd frontend && npm test` — **138 pass, 0 fail**.
- `cd frontend && npx vite build --outDir /tmp/opencode/build-recheck --emptyOutDir` — успешно; хеши совпали с `frontend/dist`: `index-BXIYlrwG.css`, `index-DmblPTwJ.js`; `dist/index.html` ссылается на них.
- `cd frontend && npx playwright test --reporter=line` — **202 passed (44.0s)**, оба проекта (desktop + mobile), включая обновлённый `reviewMistakes.spec.js` (18 сценариев), `pages.spec.js`, `pvp.spec.js`, `profileBlocks.spec.js` и остальные спеки.
- Ручные браузерные проверки на `vite preview` с моками API: активность пункта «Разбор партий» в `.top-nav` и `aria-current` на `/mistakes`, `/mistakes?tab=history`, `/mistakes/55`, `/review/game/server-7001`, а также корректная единственная активная вкладка на `/`, `/play`, `/puzzles`, `/training`, `/rewards`; цвета в светлой теме (`sfedu_theme=light`) на `/mistakes?tab=history`; состояние загрузки (`gm-history-status`, «Загружаем историю партий…») и ошибки (`Не удалось загрузить архив.`); зазор в блоке попыток и стили секции истории; `padding-bottom` и геометрия нижних кнопок на мобильном (дополнительно закреплено e2e-тестом `:553`, проходящим в mobile).
- `Sidebar.jsx` по-прежнему не импортируется ни в одном файле `frontend/src` (так было и в `137d9a2`), поэтому его активность проверена по коду (`reviewActive`, `aria-current`, класс `sidebar-link--active`), а не в браузере.

### Статусы находок первичного ревью

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🔴 1 | Вкладка «Разбор партий» не активна на `/review/game/:id`, e2e падал | **закрыто** | `TopBar.jsx:8-17,54-70` и `Sidebar.jsx:6-10,63-69`: пункт `/mistakes` активен для `/mistakes`, `/mistakes/*`, `/review`, `/review/*`, выставляет `top-nav-link--active`/`sidebar-link--active` и `aria-current="page"`. В браузере проверены `/mistakes`, `/mistakes?tab=history`, `/mistakes/55`, `/review/game/server-7001` (активен только «Разбор партий», `aria-current` ровно один) и остальные разделы; тест `reviewMistakes.spec.js:506-513` проходит в desktop и mobile, полный e2e — 202 passed. Остальные пункты `TopBar` сохранили прежнюю логику активности (точное `/` и префикс для разделов). |
| 🔴 2 | Мобильная нижняя навигация перекрывала «Далее →» и «Показать ещё» | **закрыто** | `GameMistakesPage.css:96`: на `≤600px` `padding-bottom: calc(var(--mobile-footer-clearance, 74px) + 16px)`; при 412×839 в конце прокрутки кнопки оказываются выше `top-nav`, тап/клик срабатывают. Тесты `reviewMistakes.spec.js:248`, `:350`, `:553` проходят в обоих проектах (202 passed), включая проверку `buttonBottom <= navTop + 0.5` и реального `tap()` на mobile. |
| 🟡 1 | В светлой теме правила `.review-*` из `light.css` перекрашивали архив внутри тёмной `/mistakes` | **закрыто** | `GameMistakesPage.css:48-54`: добавлены `:root[data-theme="light"] .game-mistakes-history .review-*` с достаточной специфичностью (0,4,0+ против 0,3,0 у `light.css`) для строки, hover/focus, strong/span/empty/open. В браузере при `sfedu_theme=light`: карточка остаётся тёмной (`color rgb(244,241,233)`, тёмный фон/рамка), `.review-empty` — `rgb(181,191,187)` на фоне `rgb(6,19,20)` (контраст высокий), страница тёмная. Добавлены `gm-history-status` (loading) и alert ошибки; e2e `history tab reports archive loading error` обновлён и проходит. |
| 🟡 2 | Коллизия класса `.game-mistakes-history` между вкладкой истории и «Историей попыток» | **закрыто** | Блок попыток переименован в `.game-mistakes-attempts` (`GameMistakesPage.css:93`, `GameMistakesPage.jsx:388`). В браузере на `/mistakes/55`: `display:block`, `gap:normal`, зазор между `h3` и `ul` — 0px; у секции истории на вкладке `margin-top:0; padding-top:0; border-top:0` и `display:grid; gap:18px`. |
| ⚪ 1 | `weekPlanModel` продолжает генерировать legacy `/review` | **отклонено пользователем (2026-12-23)** | Оставлено осознанно: `/review` редиректит на `/mistakes?tab=history`, старые ссылки работают; e2e `weekly plan review link redirects...` проходит в обоих проектах; `tests/weekPlan.test.js` по-прежнему фиксирует `/review`. |
| ⚪ 2 | `tests/reviewLinks.test.js` сканирует исходники и не проверяет поведение | **частично** | `Sidebar` переведён на `Link` с корректной активностью (см. 🔴 1), статический тест проходит; но сам тест не менялся — по-прежнему читает `Chessboard.jsx`/`Sidebar.jsx` через `readFileSync` и проверяет строки/регулярки, не покрывая поведение активной ссылки и fallback-ссылок `Chessboard`. Необязательное замечание остаётся. |
| ⚪ 3 | Мёртвая ветка ошибки в `GameArchive` | **закрыто** | Ветка `error && !getAccessToken()` удалена; ошибка выводится в едином блоке состояния `GameReviewPage.jsx:403-409`, при этом добавлены loading-статус и alert. e2e-тест ошибки архива обновлён (`review-empty` отсутствует, есть `role="alert"` с текстом) и проходит. |

### Дополнительные изменения (сверх находок)

Проверены по коду, претензий нет:

- `GameMistakesPage.jsx:305` — `aria-pressed` у кнопок фильтра статуса; активный фильтр отдаёт `true`; визуальный класс `is-active` сохранён.
- `GameMistakesPage.jsx:242-245` — подпись загрузки зависит от контекста: «Загружаем позицию…» на `/mistakes/:id`, «Загружаем шахматный архив…» на списке.
- `GameMistakesPage.jsx:263-266` — декоративные символы иконок KPI скрыты `aria-hidden="true"`, текстовые названия KPI остаются доступными.
- `GameMistakesPage.jsx:327` — `<time dateTime={item.created_at || undefined}>`; при отсутствии даты атрибут не выводится, подпись `gameDate` сохранена.
- `GameMistakesPage.css:92` — общий `:focus-visible` с `outline:2px solid #e0c58e` для `.gm-btn`, кнопок фильтра/пагинации, карточек и `select`; `prefers-reduced-motion` не затронут.
- `GameMistakesPage.jsx:272` — заголовок блока восстановления при `allCount > 0` — «Проверить старые партии» вместо «Партии есть, а ошибок нет?».

### Новые находки

Новых находок нет. Все блокирующие и желательные находки первичного ревью закрыты; ⚪ 1 отклонена пользователем, ⚪ 2 остаётся необязательным замечанием к стилю теста, ⚪ 3 закрыта. Полный Playwright (202 passed) и `npm test` (138 pass) зелёные, сборка воспроизводит `dist`.

### Ограничения повторной проверки

- Бэкенд не запускался: UI проверялся на моках API из e2e/ручных сценариев; контракты API не менялись.
- Светлая тема проверялась по вычисленным стилям и скриншотам в браузере на моках, без инструментального аудита контраста (axe/пиксельный замер).
- `frontend/dist/*` как код не ревьюился — проверена только воспроизводимость сборки по исходникам.
- В рабочем дереве untracked: `frontend/e2e/reviewMistakes.spec.js`, `frontend/tests/reviewLinks.test.js`, новые ассеты `frontend/dist/assets/index-BXIYlrwG.css`/`index-DmblPTwJ.js`, артефакты дизайн-ревью и этот документ — при коммите нужен `git add`; старые ассеты удалены.

### Новый вердикт

**Можно мержить.** Находки 🔴 1, 🔴 2, 🟡 1, 🟡 2 и ⚪ 3 закрыты и подтверждены кодом, браузерными проверками и зелёным полным прогоном Playwright (202 passed в desktop и mobile), `npm test` (138 pass) и совпадением сборки с `frontend/dist`; ⚪ 1 оставлена осознанно (редирект `/review` работает), ⚪ 2 — необязательное замечание к тесту, не влияющее на поведение.
