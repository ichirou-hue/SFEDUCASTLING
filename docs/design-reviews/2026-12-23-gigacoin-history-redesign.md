# Design review: редизайн блока «История GigaCoin» на `/gigacoins`

Дата: 2026-12-23. Срез: ветка `feature/branches`, рабочее дерево (HEAD `00e85ad`): изменены `frontend/src/components/GigacoinHistory.jsx`, `GigacoinHistory.css`, `frontend/src/light.css`; добавлены `frontend/src/gigacoinHistoryModel.js`, `frontend/tests/gigacoinHistory.test.js`; `frontend/dist` пересобран (`index-D_-_KeQv.css` / `index-OarCU6eO.js`, ссылки в `dist/index.html`), его раздаёт сервер `http://127.0.0.1:8005`.

Файлы фронтенд-среза и `dist` не менялись в ходе проверки (md5 сверены до и после). Во время проверки (17:25) в рабочем дереве вне среза появились `backend/services/gigacoin_labels.py` (+ заголовки `training_repeat`, `active_streak`, `puzzle_streak`), `tests/test_gigacoin_labels.py` и `docs/reviews/2026-12-23-gigacoin-history-redesign.md` — на них опирается только замечание про заголовки в 🟡 3; поведение фронтенда проверялось на моках.

## Что и как проверено

- **По коду:** `GigacoinHistory.jsx` и `GigacoinHistory.css` целиком, новый блок `light.css:695-839`, `gigacoinHistoryModel.js`, `tests/gigacoinHistory.test.js`; контекст — `GigacoinShopPage.jsx/.css`, `GigacoinShop.jsx/.css`, `UserProfilePage.css` (`.user-profile-kicker`), `theme.css`/`light.css` (переопределения темы, фокусы), `style.css` (базовые шрифты), `api.js` (`requestPvpApi`), бэкенд-контракт `GET /api/gigacoins/history` (`backend/api_gateway/routes/gigacoins.py:173-210`), `GigacoinEvent`, все места записи причин (`gigacoin_service.py`, `learning.py`, `training.py`, `quests.py`, `auth.py`, `game.py`, `consumables.py`), `backend/services/gigacoin_labels.py`. В `dist` проверено наличие новых классов/правил (`.gigacoin-history__skeleton-card`, `__day-date`, `:root[data-theme=light] .gigacoin-history`) и отсутствие ссылок на старые `index-DGqJXhR6.css`/`index-DxkkNWq-.js`.
- **В браузере:** Chromium через Playwright из `frontend/node_modules`, сервер `http://127.0.0.1:8005`. Моки `/api/auth/me`, `/api/gigacoins/shop`, `/api/gigacoins/consumables`, `/api/gigacoins/history`; токен/пользователь/тема задавались в `localStorage` (`gigachess_access`, `gigachess_user`, `gigachess_last_ui_activity`, `sfedu_theme`); реальные данные пользователей не менялись. Причины из БД сверены read-only запросом к `backend.db`.
- **Темы и ширины:** тёмная и светлая темы на 1280×900 (desktop), 390×844 (mobile), дополнительно 768×1024 (tablet) и 360×844 (narrow). В темах сняты все состояния и данные.
- **Сценарии:** основная лента из 16 карточек в 5 группах («Сегодня», «Вчера», «21 декабря», «5 ЯНВАРЯ 2025 Г.», «Без даты»): начисления, списания, ноль, все категории, `some_unknown_reason`, `mystery_reason` без даты, реальные `puzzle_streak`/`training_repeat`; загрузка с задержкой 1,8 с (skeleton), пустой ответ, первичная ошибка 500 с повтором, успешная пагинация (10+4 и 30+5, склейка дня через границу страниц), ошибка второй/третьей страницы, «Показать ещё» после ошибки, стресс-данные (длинное название с пробелами, неразрывный токен 80 `A`, смешанное длинное название, суммы `+100000`, `−1234567`, `+999999999`, `−999999`, ноль), запись с известной причиной без даты и с невалидной датой, `prefers-reduced-motion: reduce`.
- **Доступность:** aria-снимки блока в каждом состоянии, заголовки/списки/`<time>`/`dateTime`, скрытые подписи сумм, `aria-busy`, `role="alert"`, Tab-порядок и `:focus-visible` у «Повторить»/«Показать ещё», активация с клавиатуры (Enter), декоративные SVG `aria-hidden`.
- **Контраст:** расчёт по WCAG 2.1 relative luminance с композитингом полупрозрачных слоёв на панель/карточку (тёмная панель `#071216…#0a191b`, карточка `rgba(246,244,239,.045)`; светлая `#fffefe…#faf6ee`, карточка `rgba(255,255,255,.72)`).
- **Тесты:** `node --test tests/gigacoinHistory.test.js` — 6/6 pass; `npm test` — 122 pass, 0 fail; `git diff --check` чист.
- **Скриншоты:** `docs/design-reviews/assets/gigacoin-history-redesign/` (53 файла: лента/стресс/состояния/пагинация/фокус в обеих темах и на всех ширинах).

## Находки

### 🔴 Блокирующих нет

### 🟡 1. Ошибка «Показать ещё» появляется вне экрана, а «Повторить» сбрасывает уже загруженные страницы и теряет фокус

`frontend/src/components/GigacoinHistory.jsx:115-127, 212-221`.

Блок ошибки рендерится до групп (вверху секции), а «Повторить» вызывает `loadHistory(null)` вместо повтора неудавшегося курсора. Условие: первая страница длинная (30 записей, как `limit=30`), пользователь внизу нажимает «Показать ещё», вторая страница отвечает 503/500.

- 1280×900: после клика у `.gigacoin-shop-page` `scrollTop=1595`, блок ошибки `top=-493.9`, «Повторить» `top=-465.9` — обе кнопки выше видимой области. На экране остаётся только «Показать ещё» (`disabled=false`, текст вернулся из «Загружаем…»). На 390×844 ошибка ещё выше: `top=-1596.3` при `window.scrollY=3688`. `role="alert"` озвучивает ошибку скринридеру, но зрячий пользователь не видит ни сообщения, ни кнопки.
- Если вторая страница уже была загружена (35 карточек) и упала третья, клик по «Повторить» шлёт `?limit=30` (запросы: `?limit=30`, `?limit=30&cursor=971`, `?limit=30&cursor=896`, `?limit=30`): список молча схлопывается с 35 до 30 карточек, `scrollTop` прыгает 1829→909, skeleton не показывается (`items.length > 0`), `aria-busy` остаётся `false`, а фокус после размонтирования блока ошибки уходит на `body`.
- Сама «Показать ещё» после ошибки остаётся рабочей: повторный клик по ней успешно догружает страницу (в тесте 12+4 → 16 карточек). То есть рядом два конкурирующих действия: одно не сообщает об ошибке на экране, второе сбрасывает загруженные страницы.

Скриншоты: `desktop-dark-pagination-before.png`, `desktop-dark-pagination-after-error-current.png`, `desktop-dark-pagination-after-error-top.png`, `desktop-dark-pagination-retry-during.png`, `desktop-dark-pagination-after-retry.png`; мобильные — `mobile-dark-pagination-after-error-current.png`, `mobile-dark-pagination-after-error-top.png`, `mobile-light-pagination-after-error-current.png`.

Предложение: показывать ошибку догрузки рядом с кнопкой «Показать ещё» (или прокручивать/переводить фокус на `role="alert"`), запоминать неудавшийся курсор и повторять именно его, не заменяя уже загруженные `items`; дать видимый и озвучиваемый индикатор загрузки и не терять фокус (не отключать/не размонтировать сфокусированный элемент без переноса фокуса).

### 🟡 2. Подпись даты рядом с «Сегодня»/«Вчера» не проходит контраст AA в обеих темах

`frontend/src/components/GigacoinHistory.css:91-97`, `frontend/src/light.css:722-724`.

`.gigacoin-history__day-date` — 11px/600. В тёмной теме `rgba(246, 244, 239, 0.45)` поверх панели даёт **4.21:1** (на нижнем стопе градиента ≈ 4.15:1), в светлой `#7f8b83` (`--lt-muted-2`) на поверхности — **3.53:1** сверху и **3.30:1** внизу. Для обычного текста WCAG AA нужно ≥ 4.5:1. Это видно в каждой группе «СЕГОДНЯ 23 декабря» / «ВЧЕРА 22 декабря» (`desktop-light-history.png`, `desktop-dark-history.png`, `mobile-light-history.png`). Остальные текстовые пары и иконки проходят (см. ниже).

Предложение: в светлой теме взять `--lt-muted` (`#5f7067`, 5.2:1), в тёмной поднять альфу до ~0,58 (≈5.9:1) или задать явный светлый оттенок. Точка-разделитель `__dot` декоративная (`aria-hidden`), к ней требование не относится.

### 🟡 3. Не все реальные `reason` из журнала попадают в категории: карточки без подписи и с иконкой «монета»; `training_first` отнесён к «Задачам»

`frontend/src/gigacoinHistoryModel.js:5-27`, `backend/services/gigacoin_service.py:117, 284-285`, `backend/api_gateway/routes/learning.py:700-702`.

Бэкенд пишет причины `training_repeat`, `active_streak`, `puzzle_streak`, которых нет в `CATEGORY_BY_REASON`. В браузере карточки `puzzle_streak` и `training_repeat` получили класс `gigacoin-history__icon--other` (золотая монета) и пустую подпись категории — в мета осталось только время (`active_streak` идёт тем же путём; запись `puzzle_streak` реально есть в `backend.db`). Отдельно `training_first` («Первое решение задания» курса) отнесён к `puzzle` («Задачи», иконка пазла), тогда как `training_activity` и `module_complete` — к `learning` («Обучение»).

Про заголовки: на старте проверки `REASON_TITLES` этих кодов не знал, и бэкенд отдавал сырой `puzzle_streak`; во время проверки в рабочем дереве `backend/services/gigacoin_labels.py:17-21` уже добавили русские заголовки, но фронтенд-маппинг категорий не менялся — карточки по-прежнему без категории и с иконкой-монетой (в обновлённых `*-history-full.png` заголовки русские, подписи категории нет).

Предложение: добавить `active_streak` и `puzzle_streak` в `rewards` (или `puzzle` для серии задач — решить осознанно), `training_repeat` — в `learning`, `training_first` перенести в `learning`. Инвариант для теста: у всех причин, которые пишет бэкенд (`REASON_TITLES` + `active_streak`/`puzzle_streak`/`training_repeat`), `historyCategory(reason).label` непустой, а `training_first` имеет категорию `learning`.

### ⚪ 1. У записи с известной категорией и без даты остаётся висячий разделитель «·»

`frontend/src/components/GigacoinHistory.jsx:183-195`.

Точка `__dot` рендерится при наличии `item.category.label`, не проверяя `item.time`. Для `reason: "puzzle"`, `created_at: ""` (и для невалидной даты) в мета выводится «Задачи ·» без времени: `meta.innerText` = `"Задачи\n·"`, элемента `<time>` нет. Видно на `mobile-light-no-date-known-reason.png` / `mobile-dark-no-date-known-reason.png`. Тест `tests/gigacoinHistory.test.js:127-148` этого не ловит, потому что использует неизвестный `reason` с пустой подписью.

Предложение: выводить разделитель только когда есть и категория, и время (или собирать части `meta` через `join(" · ")`); добавить тест на известный `reason` без даты.

### ⚪ 2. Загрузка и пустота не объявляются как live-регион; `aria-busy` не выставляется при догрузке и повторе

`frontend/src/components/GigacoinHistory.jsx:99-105, 129-155`.

`aria-busy="true"` на первичной загрузке работает (проверено, после ответа становится `"false"`), но текст «Загружаем историю…» — обычный `.gigacoin-history__sr` без `role="status"`, а пустое состояние — `div`/`p` без `role="status"`/`aria-live`. При переходе «загрузка → пусто» скринридер не получает уведомления (как в замечании к `WeekPlan` от 2026-12-23). При догрузке «Показать ещё» и при «Повторить» с уже загруженным списком `aria-busy` остаётся `false`, skeleton не появляется; сфокусированная кнопка становится `disabled`, и фокус падает на `body` (см. 🟡 1).

Предложение: `role="status"` (или общий `aria-live="polite"`) для текста загрузки и пустого состояния; `aria-busy={loading}` на секцию; сохранять фокус.

### ⚪ 3. На первом рендере мелькает «Пока нет начислений» до skeleton

`frontend/src/components/GigacoinHistory.jsx:71, 91-99, 145`.

`loading` инициализируется `false`, `useEffect` выставляет его после первой отрисовки. По замерам MutationObserver при задержанном на 800 мс ответе история показала: `empty` в 193.5 мс → `skeleton` в 290.2 мс → `empty` в 1102.6 мс, то есть около 97 мс (несколько кадров) видно пустое состояние вместо загрузки. На быстром стенде коротко, на медленном рендере может быть заметнее. Предложение: `useState(true)` для `loading` или отдельный флаг запроса, включающий skeleton с первого кадра.

### ⚪ 4. У «Повторить»/«Показать ещё» только браузерная обводка фокуса

`frontend/src/components/GigacoinHistory.css:43-71`, `frontend/src/light.css:829-839`.

При Tab у обеих кнопок computed-стиль `outline: 1px auto rgb(238, 238, 238)` в тёмной теме и `rgb(16, 16, 16)` в светлой, `outline-offset: 0`. Контраст к фону высокий, кольцо видно (`desktop-dark-error-focus.png`, `desktop-light-error-focus.png`, `mobile-light-pagination-focus-keyboard.png`), но это не проектный стиль соседних блоков (`.daily-quests__retry`, `.leaderboard__retry` — `2px solid` + `outline-offset: 2px`). Предложение: добавить `:focus-visible` по образцу соседей.

### ⚪ 5. Суммы из 5+ цифр не разделяются по разрядам

`frontend/src/gigacoinHistoryModel.js:72-77`.

`formatHistoryAmount` возвращает `+100000`, `−1234567`, `+999999999` без разделителей, тогда как баланс в шапке магазина выводится через `toLocaleString("ru-RU")` (`GigacoinShop.jsx:106`). На 360×844 стресс-карточки не переполняются (самый широкий бейдж `+999999999` — 102.6 px, у текста остаётся 115.4 px), но длинные суммы читаются хуже. Предложение: группировать разряды (например, `Intl.NumberFormat("ru-RU")` с NBSP), сохраняя числовое значение в `amountAria`/атрибутах.

### ⚪ 6. Расхождения с соседним `.gigacoin-shop` по кнопке и внутренним отступам

`frontend/src/components/GigacoinHistory.css:1-10, 67-71`, `frontend/src/components/GigacoinShop.css:1-10, 35`.

Поверхность, padding 22 px, radius 22 px, карточки 15 px / иконки 42 px и цвета совпадают с магазином (на ≤560 px оба 16 px / 18 px). Отличия: `.gigacoin-history__more` — pill `border-radius: 999px`, тогда как все кнопки магазина и «Повторить» — `10px`; внутренний `gap` истории `18px` против `22px` у магазина и `margin-bottom` заголовка `3px` против `6px`. На скриншотах pill «Показать ещё» заметно отличается от кнопок магазина. Если единый стиль важен — привести к `10px` и выровнять gap; если pill осознанный — зафиксировать.

### ⚪ 7. «Сегодня»/«Вчера» считаются по локальному дню браузера, а не по дню приложения Europe/Moscow

`frontend/src/gigacoinHistoryModel.js:41-42, 93-111, 115-151`; `backend/services/gigacoin_service.py:121-125`.

Группировка использует локальные `getFullYear/getMonth/getDate` и `toLocaleDateString` устройства, а бэкенд дневные лимиты, серии и `activity_day` считает в Europe/Moscow. Для пользователя вне МСК (например, Владивосток UTC+10, 00:00–07:00 местного) запись может попасть под «Сегодня», хотя по логике приложения это ещё «вчера». Раньше группировки по дням не было, так что это новая семантика. Предложение: либо считать день группы в `Europe/Moscow` через `Intl.DateTimeFormat` (время оставить локальным), либо явно задокументировать локальность в комментарии/тесте.

## Проверено, претензий нет

- **Контракт и данные.** Запросы `GET /api/gigacoins/history?limit=30` / `?limit=30&cursor=<id>` не изменились; читаются `items`/`next_cursor`; `parseHistoryDate` добавляет `Z` только к наивной строке (SQLite) и не ломает готовый `Z`/`+00:00`; порядок записей сохраняется, группы склеиваются по всему массиву (10+4 одной даты дали одну группу из 14 карточек). «Без даты» получает одноимённую группу без `<time>`; для другого года добавляется год (`5 ЯНВАРЯ 2025 Г.`).
- **Состояния.** Skeleton: 4 карточки, сетка повторяет раскладку (2×532 px desktop, 1×332 px mobile), `aria-busy="true"` → `"false"`, скрытый текст «Загружаем историю…», при `prefers-reduced-motion: reduce` `animation-name: none`. Пустота: иконка-монета, заголовок и подсказка, без списка. Первичная ошибка: `role="alert"`, текст из `detail`, «Повторить» 100×36, после клика ошибка очищается, показывается skeleton и 4 карточки. Пагинация: «Показать ещё» 180×36 desktop, на мобильном растянута; во время загрузки `disabled`, текст «Загружаем…»; `next_cursor=null` скрывает кнопку. Ошибки моков в консоли ожидаемые; ошибок React/приложения нет (кроме штатного CSP-сообщения про Google Fonts).
- **Лента и семантика.** Таблиц нет (`table/tr/td/th` — 0), 5 `<ul>` и 16 `<li>`; `h2` → `h3` групп; 19 `<time>` (4 даты групп + 15 времён), у записей с временем `dateTime` — ISO; у «Без даты» и записи без времени `<time>` отсутствует. Суммы: `+3✦` / `−45` / `0` визуально скрыты (`aria-hidden`), скринридеру — «Начислено 3 GigaCoin» / «Списано 45 GigaCoin» / «Без изменения баланса» (16 из 16). SVG иконки `aria-hidden="true" focusable="false"`. `role="button"`/`type="button"` у кнопок, Tab-порядок: «Повторить»/«Показать ещё» → ссылки футера.
- **Обе темы и соответствие магазину.** `light.css` перекрывает все элементы истории (панель, заголовок, подзаголовок, дни, карточки, 5 цветов иконок, сумма credit/debit/neutral, пустота, skeleton, ошибка, кнопки) — вычисленные цвета совпадают с ожидаемыми; тёмная тема осталась прежней. Surface: padding 22 px, radius 22 px, border `var(--lt-line-gold)`/`rgba(213,180,118,.22)`, тень, `h2` 26 px/700 (20 px на ≤768), kicker цвет тон-в-тон с магазином; карточки radius 15 px, фон `rgba(246,244,239,.045)` / `rgba(255,255,255,.72)`, иконка 42×42 radius 13 — как `.gigacoin-shop__item`/`__preview`; на ≤560 px оба блока 16 px/radius 18.
- **Ширины и переполнение.** На 1280×900, 768×1024, 390×844, 360×844 `documentElement.scrollWidth == innerWidth`, `scrollWidth == clientWidth` у страницы, секции (1118/726/364/334 px) и всех карточек; сетка 2 колонки до 761 px (532/336 px) и 1 колонка на ≤760 px (332/302 px). Стресс-тест: длинные названия переносятся (`overflow-wrap: anywhere`), неразрывный токен из 80 `A` ломается, мета-строка переносится (`flex-wrap`), суммы `+100000`, `−1234567`, `+999999999`, `−999999` помещаются на 360 px; переполнений 0.
- **Контраст (кроме 🟡 2).** Светлая тема: title `#16261f` 15.75, meta/time/neutral `#5f7067` 5.22–5.24, category/day `#20332d` 13.3, credit `#826125` на золотой подложке 5.02, debit `#97414c` 6.04, error `#b3543a` 4.92, retry 5.01, empty-hint 5.24, иконки 4.54–5.86 (>3:1). Тёмная тема: title 15.7, day 12.79, subtitle 6.27, meta 4.82, category 6.71, credit 8.30, debit 8.52, neutral 5.29, error 9.89, retry 11.46, empty-hint 4.89, иконки 7.91–9.06.
- **Неизвестный `reason`.** Fallback работает как задумано: подпись категории пустая, иконка — нейтральная монета (`icon--other`), точка и подпись категории не выводятся, время и сумма остаются; заголовок берётся из `title` ответа.
- **Сборка и тесты.** `frontend/dist` раздаётся сервером (`index-OarCU6eO.js` / `index-D_-_KeQv.css`), содержит новые классы и light-правила; `node --test tests/gigacoinHistory.test.js` — 6/6, полный `npm test` — 122 pass.

## Ограничения

- Проверялся только Chromium (Playwright); Firefox/Safari, реальные тач-устройства iOS/Android и настоящий скринридер (NVDA/VoiceOver) не запускались — доступность проверена aria-снимками, DOM-инспекцией и событиями клавиатуры.
- API был замокан; вход под реальным пользователем не выполнялся, `backend.db` открывалась только на чтение. Поведение серверного `created_at` (наивный UTC в SQLite / `+00:00` в PostgreSQL) сверено по коду и модели.
- Контраст посчитан аналитически по CSS-слоям; под полупрозрачной панелью (96–97%) лежит фотография, поэтому на реальных пикселях возможны отклонения в пределах ~0.1–0.2. Скриншоты сделаны с моками и подменённым контентом.
- `frontend/dist` в ходе проверки не пересобирался — проверялась лежащая в дереве сборка; её хеши и наличие новых селекторов сверены с `index.html` и сервером.
- Во время проверки параллельно менялся `backend/services/gigacoin_labels.py` (17:25); заголовки для `puzzle_streak`/`training_repeat` в моках взяты уже по обновлённому словарю. Файлы фронтенд-среза и `dist` не менялись.

## Повторная проверка после исправлений (2026-12-23)

Срез: ветка `feature/branches`, рабочее дерево (HEAD `00e85ad`): обновлены `frontend/src/components/GigacoinHistory.jsx`, `GigacoinHistory.css`, `GigacoinShop.jsx`, `frontend/src/light.css`, `frontend/src/gigacoinHistoryModel.js`, `frontend/tests/gigacoinHistory.test.js`; `frontend/dist` пересобран (`index-BEPtShxS.css` / `index-iIUW8Vco.js`, 17:36), сервер `http://127.0.0.1:8005` раздаёт его.

**Важно про сборку:** во время повторной проверки (17:39) `GigacoinHistory.jsx` и `tests/gigacoinHistory.test.js` получили ещё две правки (`requestIdRef` против устаревших ответов и перевод фокуса на «Повторить» при ошибке догрузки; +2 теста), но `frontend/dist` в дереве остался от 17:36. Текущие исходники дополнительно собраны в `/tmp/opencode/gc-recheck-dist` (`index-Ba-QHcLM.js`, CSS совпал — `index-BEPtShxS.css`) и проверены на временном сервере `127.0.0.1:8006`; поэтому ниже отдельно отмечено, что проверено на сборке `:8005`, а что — на свежей сборке `:8006`. Перед мержем `frontend/dist` нужно пересобрать (`npm run build`).

### Что и как проверено

- **По коду:** актуальные `GigacoinHistory.jsx` (refs, `failedCursor`, `aria-disabled`, `role="status"`, `aria-busy={loading}`, `requestIdRef`), `GigacoinHistory.css` (gap 22/17, `:focus-visible`, `aria-disabled`-стили, `:focus { outline: none }`), блок `light.css`, `gigacoinHistoryModel.js` (`puzzle_streak`/`active_streak` → rewards, `training_repeat`/`training_first` → learning, `Intl.NumberFormat("ru-RU")`, комментарий про локальный день), `GigacoinShop.jsx` (`shop-change` после покупки), `tests/gigacoinHistory.test.js` (8 тестов).
- **В браузере:** Chromium/Playwright, те же моки API; тёмная и светлая темы; 1280×900 и 390×844, дополнительно 360×844 и 768×1024. Сценарии: ошибка 2-й/3-й страницы у низа длинного списка (30→35→37 карточек), «Повторить» с тем же курсором, успешная догрузка последней страницы, исчезновение кнопки, фокус и Tab/Enter; категории новых причин; запись без даты; skeleton/пустота и live-регионы; отсутствие мелькания пустоты (MutationObserver); `:focus-visible`; стресс-суммы `+100000`, `−1234567`, `+999999999` на 360 px; соответствие магазину; покупка косметики и `shop-change`.
- **Контраст:** пересчитан по WCAG 2.1 с композитингом слоёв; цвета подтверждены `getComputedStyle`.
- **Тесты:** `node --test tests/gigacoinHistory.test.js` — 8/8 pass; `npm test` — 124 pass, 0 fail; `git diff --check` чист; в консоли браузера только ожидаемые 500/503 моков и CSP-сообщение про Google Fonts.
- **Скриншоты:** новые файлы `recheck-*` в `docs/design-reviews/assets/gigacoin-history-redesign/` (плюс `recheck-latest-desktop-dark-pagination-error-focus-retry.png` со свежей сборки `:8006`); прежние скриншоты сохранены.

### Статусы находок

| Находка | Статус | Что проверено |
|---|---|---|
| 🟡 1. Ошибка «Показать ещё» вне экрана, «Повторить» сбрасывал страницы и фокус | **закрыто** | Блок ошибки теперь после групп, внизу: 1280×900 — `top 793.1 / bottom 883.1` при `innerHeight 900`, 390×844 — `676.7 / 766.7` при `844`, полностью в видимой области и сразу под последней карточкой (`recheck-desktop-dark-pagination-error-bottom.png`, `recheck-mobile-light-pagination-error-bottom.png`). «Показать ещё» скрыта при ошибке, `role="alert"`. Запросы: `?limit=30`, `?limit=30&cursor=971`, `?limit=30&cursor=971`; после успеха 35 карточек (и 37 после ошибки 3-й страницы с курсором 896), данные не сбрасываются. Во время повтора блок ошибки остаётся с текстом «Загружаем…», `aria-disabled="true"`, `aria-busy="true"`, фокус остаётся на кнопке; после успеха фокус переходит на «Показать ещё» (если есть следующая страница) или на секцию (`tabIndex=-1`, `outline: none`), при последней странице `more` исчезает, фокус на `.gigacoin-history`. На сборке `:8005` при появлении ошибки `activeElement` на миг `BODY`, но Tab ведёт на «Повторить»; в актуальных исходниках (`:8006`) фокус сразу переводится на «Повторить» (`recheck-latest-desktop-dark-pagination-error-focus-retry.png`). |
| 🟡 2. Контраст `.gigacoin-history__day-date` | **закрыто** | Тёмная тема `rgba(246, 244, 239, 0.62)` → **7.02:1** сверху / **6.85:1** внизу градиента; светлая `var(--lt-muted)` (`#5f7067`, computed `rgb(95, 112, 103)`) → **5.22:1 / 4.88:1**; 11px/600, оба ≥ 4.5 AA. |
| 🟡 3. Категории реальных причин и `training_first` | **закрыто** | В браузере: `puzzle_streak` → `icon--rewards`, «Награды» (звезда); `active_streak` → «Награды»; `training_repeat` и `training_first` → `icon--learning`, «Обучение» (книга); `icon--other` остался только у `some_unknown_reason`/`mystery_reason`. Бэкенд отдаёт русские заголовки; тест перебирает все 24 реальные причины и проверяет `training_first`/`training_repeat` → `learning`. |
| ⚪ 1. Висячий «·» у записи без даты | **закрыто** | Для `reason: "puzzle"`, `created_at: ""` и для невалидной даты `.gigacoin-history__meta` содержит только `<span class="…__category">Задачи</span>`: `hasDot=false`, `hasTime=false`, `innerText` = «Задачи»; для датированной записи «Задачи · 12:00» сохраняется (`recheck-mobile-light-no-date-no-dot.png`, `recheck-mobile-dark-no-date-no-dot.png`). |
| ⚪ 2. Live-регионы загрузки/пустоты и `aria-busy` | **закрыто** | Skeleton: `<span class="…__sr" role="status">Загружаем историю…</span>`, в aria-снимке `status: Загружаем историю…`; пустота: `<div role="status">`, в снимке `status: Пока нет начислений …`; `aria-busy` = `"true"` во время первичной загрузки, догрузки и повтора, `"false"` после. |
| ⚪ 3. Мелькание пустоты до skeleton | **закрыто** | `loading` стартует с `true`; MutationObserver при задержанном на 800 мс ответе: `skeleton` в 246.3 мс → `empty` в 1116.3 мс, пустоты до skeleton нет. |
| ⚪ 4. Фокус-обводка кнопок | **закрыто** | На Tab `:focus-visible` у «Повторить» и «Показать ещё»: `outline: 2px solid rgb(226, 198, 142)`, `outline-offset: 2px` в тёмной теме и `2px solid rgb(130, 97, 37)`, offset 2px в светлой; контраст кольца к панели/фону кнопки 11.45/9.94 (тёмная) и 5.67/5.01 (светлая) — ≥ 3:1 (`recheck-desktop-dark-error-focus.png`, `recheck-desktop-light-error-focus.png`, `recheck-mobile-light-error-focus.png`, `recheck-desktop-dark-more-focus.png`). У сфокусированной секции после исчезновения последней страницы `outline: none` — осознанно. |
| ⚪ 5. Суммы без разделителей разрядов | **закрыто** | `Intl.NumberFormat("ru-RU")` с NBSP: `+100 000`, `−1 234 567`, `+999 999 999`, `+12 345`, `−999 999` (коды `U+00A0`); ARIA-подписи остаются числовыми (`Начислено 999999999 GigaCoin`). На 360×844 и 390×844 переполнений карточек 0, самый широкий бейдж `+999 999 999` — 108.9 px при теле карточки 109.1 px; длинные названия/неразрывный токен переносятся (`recheck-narrow-light-stress.png`, `recheck-narrow-dark-stress.png`, `recheck-mobile-light-stress.png`). |
| ⚪ 6. Отличия от `.gigacoin-shop` | **закрыто** | В браузере совпали: `gap` 22 px (>560 px) / 17 px (≤560 px), padding 22/16, radius 22/18, `margin` h2 `4px 0 6px`, размер h2 26/20 px; «Показать ещё» — `border-radius: 10px`, 180×36 px по центру на десктопе и растянута на мобильном, как кнопки магазина (`border-radius: 10px`). |
| ⚪ 7. Локальный день групп вместо Europe/Moscow | **открыто (осознанно оставлено)** | В `gigacoinHistoryModel.js:119-121` добавлен комментарий, что группировка по локальному календарному дню браузера сделана осознанно (время в карточках тоже локальное). Вопрос остаётся открытым на будущее, в текущей правке не менялся. |

### Дополнительно проверено

- **`GigacoinShop.jsx` + `shop-change`:** клик «Купить» на «Сапфире» → `POST /api/gigacoins/shop/purchase`, затем `shop-change`; история запрашивается повторно (запросов `/api/gigacoins/history` стало 2), на странице без перезагрузки появилась карточка «Покупка в магазине» и уведомление «Сапфир куплен…» (`recheck-desktop-light-shop-change.png`).
- **Защита от гонки (`requestIdRef`, свежая сборка `:8006`):** догрузка `cursor=971` (600 мс) + одновременный `shop-change` (100 мс): устаревший ответ второй страницы отброшен, в ленте остались 2 карточки свежего первого запроса, `aria-busy` снят. На `:8005` этой правки ещё нет (она появилась в исходниках после сборки 17:36).
- **Регрессии вёрстки:** основная лента из 16 карточек в 5 группах на 1280×900, 768×1024, 390×844, 360×844 в обеих темах: `documentElement.scrollWidth == innerWidth`, `scrollWidth == clientWidth` у секции (1118/726/364/334) и всех карточек, переполнений 0; сетка 2→1 колонка на ≤760 px сохранена; `aria-busy="false"` после загрузки; логи чистые. Скриншоты: `recheck-desktop-dark-history.png`, `recheck-desktop-light-history.png`, `recheck-mobile-dark-history.png`, `recheck-mobile-light-history.png`, `recheck-tablet-*.png`, `recheck-narrow-*.png`, состояния — `recheck-*-skeleton.png`, `recheck-*-empty.png`, `recheck-*-error-*.png`.
- **Контраст новых элементов:** ошибочный блок — тёмная тема текст `#f0aaa1` на `rgba(240,170,161,.07)` ≈ **8.90:1**, светлая `#b3543a` на `rgba(168,60,71,.05)` ≈ **4.57:1** (≥ 4.5); кнопка «Повторить» в светлой 5.01:1, в тёмной 11.46:1. Остальные пары из первого отчёта не менялись и остаются в норме.

### Остаточные замечания и ограничения повторной проверки

- **`frontend/dist` в рабочем дереве отстаёт от исходников** (сборка 17:36, `GigacoinHistory.jsx`/тесты — 17:39): в сборке на `:8005` нет `requestIdRef` и перевода фокуса на «Повторить» при ошибке догрузки. Свежая сборка из текущих исходников даёт `index-Ba-QHcLM.js` (CSS `index-BEPtShxS.css` совпал) и проверена на `:8006`; перед мержем нужно пересобрать `frontend/dist`.
- Проверялся только Chromium (Playwright), без Firefox/Safari, реальных скринридеров и тач-устройств; API замокан, реальный пользователь не входил. Контраст посчитан по CSS-слоям.
- В сборке `:8005` при замене «Показать ещё» на блок ошибки `activeElement` становится `BODY` (Tab сразу попадает на «Повторить», `role="alert"` озвучивает ошибку); в актуальных исходниках это уже исправлено — фокус получает «Повторить».

## Вердикт

**Можно мержить** — все 🟡 и ⚪ 1–6 закрыты, ⚪ 7 осознанно оставлен открытым и задокументирован; блокирующих и новых регрессий нет. Перед мержем/выкаткой обязательно пересобрать `frontend/dist` из текущих исходников (`npm run build`), чтобы в раздаваемую сборку попали `requestIdRef` и фокус на «Повторить» при ошибке догрузки.
