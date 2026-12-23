# Ревью: точечная доработка админки — «Внутренние документы», футер и скролл

Ветка: `feature/admin-redesign`, незакоммиченные изменения (рабочее дерево; HEAD `9b8208c`). Дата: 2026-12-23.

## Контекст правки

Проверяется точечная доработка поверх ранее отревьюенного редизайна вкладок админки:

1. **«Внутренние документы»** (`AdminDocumentsPanel.jsx`, `AdminDocumentsPanel.css`): у шапки `AdminPageHeading` убраны `subtitle` и `actions`; кнопка «Обновить список» перенесена из шапки страницы в правую часть строки заголовка секции «Документы на сайте (футер)» — на место удалённой плашки «PDF · до 20 МБ».
2. **Футер админки** (`AdminPage.css`, `style.css`): `.admin-page > .site-footer` больше не наследует ширину `min(1200px, calc(100% - 40px))` от `.admin-page > *` и устаревший `margin-bottom: -48px` из `style.css`; теперь `align-self: stretch; width: 100%; max-width: none; margin: auto 0 0` (во всю ширину, прижат к низу коротких страниц). В `style.css` админка убрана из правила с отрицательным `margin-bottom`, для `.user-profile-page` правило оставлено.
3. **Чёрная зона при прокрутке вниз** (`AdminPage.css`): `.admin-page` получил `position: relative; overscroll-behavior-y: contain;`. Причина — скрытые абсолютные `input[type=file]` (`.catalogs-file-input`, `.admin-documents__file-input`) имели содержащим блоком initial containing block и расширяли `document.scrollHeight` (1242 при viewport 900), из-за чего wheel у низа `.admin-page` прокручивал body.

Пересобран `frontend/dist/*` (`index-C4e-V8hM.css`, `index-DmJg1JYG.js`; старые ассеты удалены).

## Как проверялось

- `git status --short`, `git diff` по перечисленным файлам, чтение текущих `AdminDocumentsPanel.jsx/.css`, `AdminPage.css`, `style.css`, `AdminUi.jsx`, `AdminPage.jsx`, `AdminUsersPanel.jsx`, `mobile.css`, `theme.css`, `light.css`, `home.css`, `e2e/admin.spec.js`; `git diff --check` — чисто.
- Сверка селекторов/текстов с `frontend/e2e/admin.spec.js` (заголовки, «Обновить список», «Библиотека документов», `.admin-documents__site-card`, `.admin-documents__warning`).
- Проверка каскада и специфичности: `.admin-page > *` vs `.admin-page > .site-footer` (0,1,0 vs 0,2,0), порядок в собранном CSS (правило админки до `mobile.css`, мобильное `.admin-page > .site-footer` идёт позже с той же специфичностью 0,2,0), пересечение с `.site-footer` из `mobile.css` (100vw / left 50% / translateX(-50%)).
- Инвентаризация `position: absolute` / `sticky` / `fixed` в `Admin*.css`: проверено, какие элементы получают новый containing block от `.admin-page`, а какие уже позиционируются собственными обёртками или порталятся в `body`.
- Проверка, что от удалённой разметки (`admin-documents__head`, `admin-documents__button*`, плашка «PDF · до 20 МБ») не осталось ссылок в `src`/`e2e`/`tests`, и что `.admin-documents__count` ещё используется счётчиком библиотеки.
- Сверка собранного бандла: новые правила (`position: relative`, `overscroll-behavior-y: contain`, `.admin-page > .site-footer`, `margin-bottom: -48px` только для user-profile, класс `admin-documents__refresh` в JS) присутствуют в `dist`.
- `cd frontend && npm test` — 61 pass, 0 fail. E2e (`npx playwright test e2e/admin.spec.js` — 26 pass) взят из постановки, сам не перезапускался.

## Находки

### 🟡 1. На длинной вкладке «Пользователи» футер примыкает к последнему блоку без отступа

`frontend/src/components/AdminPage.css:112-117`, `frontend/src/components/AdminPage.css:814, 858`, `frontend/src/components/AdminUsersPanel.jsx:682-989`

Замена `margin-top: 18px` на `margin: auto 0 0` убирает верхний зазор у футера на длинных страницах: в flex-колонке `margin-top: auto` поглощает свободное место только когда оно есть, а при переполнении `.admin-page` (`overflow-y: auto`) auto-поле вычисляется в 0. У остальных секций нижний отступ задаёт сам корневой блок: `.admin-documents` — 30px, `.chats-layout`, `.db`, `.ai`, `.logs`, `.ga` — 34px. У «Пользователей» корневого контейнера с нижним отступом нет: последним элементом на странице оказывается `.admin-detail-zone` (или `.admin-empty` при пустом списке/без выбора), у обоих `margin-bottom: 0`. Условия проявления: вкладка `/admin` (особенно `/admin?user=2` или длинный список пользователей) на ширине > 760px, когда контент выше контейнера `.admin-page`: нижняя граница последней карточки/пустого состояния соприкасается с 1px `border-top` футера вплотную, тогда как на остальных вкладках до футера 30–34px. Раньше это давал `margin-top: 18px`. Визуальная регрессия вёрстки, сценарии не ломаются.

Предложение: вернуть зазор на длинных страницах, не отнимая прижатие к низу на коротких: добавить нижний отступ последнему блоку панели «Пользователи» (например, обернуть содержимое `AdminUsersPanel` в контейнер с `margin-bottom: 34px`/`padding-bottom`, как у остальных секций, либо `.admin-page .admin-detail-zone, .admin-page > .admin-empty, .admin-page > .admin-empty-skeleton { margin-bottom: 18px; }`). Инвариант для проверки: на `/admin?user=2` при 1280×900 и переполнении `.admin-page` разница `footer.getBoundingClientRect().top - lastContentBlock.getBoundingClientRect().bottom >= 18`.

### ⚪ 1. Класс `admin-documents__refresh` нигде не используется

`frontend/src/components/AdminDocumentsPanel.jsx:624`

Кнопка получила `className="admin-btn admin-documents__refresh"`, но `.admin-documents__refresh` нет ни в `AdminDocumentsPanel.css`, ни в `AdminPage.css`, ни в `mobile.css`, ни в e2e. Вёрстка держится на `.admin-btn` и `.admin-documents__list-heading > .admin-btn`; сам класс сейчас «висячий». Не влияет на работу; стоит либо убрать его, либо использовать для планируемых стилей/селектора в тесте.

### ⚪ 2. Фикс `scrollHeight`/футера не закреплён автотестом

`frontend/e2e/admin.spec.js:530-542, 713-759`

Новый e2e-сценарий документов проверяет ошибки загрузки, но ни один тест не проверяет геометрию футера и отсутствие прокрутки `document` — именно то, что ломало «Базу данных» и что менялось в этой правке. Поскольку `e2e` проходит и на старом поведении (как отмечено в предыдущем ревью), регрессия `document.scrollHeight > innerHeight` или потерянная ширина/прижатие футера снова останутся незамеченными. Предложение (необязательно): в `admin.spec.js` добавить проверку на `/admin/database` (`document.scrollingElement.scrollHeight === window.innerHeight` после загрузки; wheel у нижнего края не меняет `window.scrollY`) и на короткой/длинной вкладках — `footer.bottom === innerHeight` и `footer.width === innerWidth` (desktop), плюс `page.getByRole('button', { name: 'Обновить список' })` имеет count 1 на `/admin/documents`.

### ⚪ 3. Остаточные мёртвые стили после перехода на `AdminPageHeading`

`frontend/src/components/AdminPage.css:195, 1249, 1257`, `frontend/src/light.css:506`

`.admin-kicker` (и его light-override) больше не используется ни в одной админ-панели — после перехода на `AdminPageHeading` подписи-кикеры удалены; `.admin-notice` / `.admin-notice--success` не используются вовсе (были мертвы и в HEAD). К текущей точечной правке отношения не имеют, но раз речь о чистке стилей — можно удалить заодно.

## Проверено, претензий нет

- **Перенос кнопки «Обновить список»**: в `src`/`e2e`/`tests` осталась ровно одна кнопка с таким доступным именем (`AdminDocumentsPanel.jsx:622-630`); `AdminPageHeading` на странице документов получает только `title` и `pills`, без `subtitle`/`actions` (остальные панели по-прежнему используют эти пропсы — компонент не сломан). Кнопка сохранила `type="button"`, `onClick={loadAll}`, прежнее условие блокировки `loading || anyBusy || preview?.status === "loading"` и декоративную `svg aria-hidden`. В строке заголовка секции она не сжимается (`flex: none`), на ≤680px заголовок и кнопка переносятся (`flex-wrap: wrap`), ширина кнопки (~180px) помещается даже на 320px; ссылки на старые `.admin-documents__head`/`.admin-documents__button*` и текст «PDF · до 20 МБ» отсутствуют, лимит размера остался в подсказке формы загрузки. E2e-селекторы заголовка/«Библиотека документов»/`.admin-documents__site-card` не затронуты.
- **Футер**: `.admin-page > .site-footer` (0,2,0) перекрывает `.admin-page > *` (0,1,0) по ширине/полям; `margin: auto 0 0` в flex-колонке прижимает футер к низу коротких страниц (высота `.admin-page` задаётся `flex: 1; min-height: 0` в `#root`). Из `style.css` убран только `.admin-page > .site-footer`, правило `.user-profile-page > .site-footer { margin-bottom: -48px }` сохранено. Мобильные правила `mobile.css:430-465` применяются после `AdminPage.css` (подтверждено порядком в собранном CSS) и с той же специфичностью (`.admin-page > .site-footer`) возвращают `width/max-width: 100vw`, `left: 50%` + `translateX(-50%)`; `position: relative` на `.admin-page` не меняет containing block для `position: relative` футера, горизонтального переполнения нет.
- **`position: relative` на `.admin-page`**: новый containing block получают скрытые `.catalogs-file-input` и `.admin-documents__file-input` (1×1px, `clip-path`, статическая позиция внутри своего flex-контейнера) — именно они расширяли документ. Остальные абсолютные элементы не полагаются на initial containing block: `.admin-select__panel` — внутри `.admin-select { position: relative }`, `.ga-hero__tip` — внутри `.ga-hero__wrap { position: relative }`, `.admin-documents__modal-close` — внутри `.admin-documents__modal { position: relative }` (портал), `.admin-ring__center` — внутри `.admin-ring { position: relative }`; модалки/предпросмотр/тосты/каталоги рендерятся порталом в `body`, backdrop'и `fixed`. `sticky`-элементы (`.chats-users { top: 12px }`, `thead th { top: 0 }`) продолжают прилипать к scrollport `.admin-page`; `position: relative` не создаёт stacking context без `z-index` и не меняет поведение `fixed`/порталов. `overscroll-behavior-y: contain` на desktop-скролл-контейнере останавливает цепочку прокрутки к body; на мобильных, где `.admin-page` имеет `overflow: visible` и скроллится document, `contain` уже был в `mobile.css:390`, а `position: relative` не даёт скрытым input'ам растягивать документ.
- **Документы/стили**: `.admin-documents__warning` стилизуется через `.admin-page .admin-documents .admin-warning` (специфичность и отступы `width: auto; margin: 0` в порядке); `.admin-documents__count` удалён из шапки сайта, но по-прежнему используется счётчиком библиотеки; `MAX_FILE_MB` используется в подсказке и валидации; удалённых стилей `.admin-documents__head`/`__button` в коде и бандле нет.
- **Темы и сборка**: футер использует прежние токены/переопределения `theme.css`/`light.css`, новых цветов нет. `dist/index.html` ссылается на существующие `index-C4e-V8hM.css`/`index-DmJg1JYG.js`, новые правила присутствуют в собранном CSS/JS.

## Ограничения ревью

- В браузере приложение не запускалось, скриншоты/геометрию в DOM я не снимал: находка 🟡 1 выведена из каскада и flex-раскладки по коду; заявленные ручные Playwright-проверки (scrollHeight=900, footer 1280×900, wheel не меняет scrollY) приняты на веру.
- `npm test` перезапущен (61 pass); Playwright e2e (26 pass) не перезапускал, чтобы не создавать артефакты прогона в рабочем дереве.
- `frontend/dist/*` проверялся только на наличие/порядок ключевых правил и классов, не ревьюился целиком. Новые ассеты `dist/assets/index-C4e-V8hM.css` и `index-DmJg1JYG.js` untracked, старые удалены — при коммите бандла нужен `git add`.

## Вердикт

**Можно мержить.** Блокирующих 🔴 нет: перенос кнопки сохраняет функциональность и единственность селектора, фикс скролла и футера корректен по каскаду и не ломает sticky/absolute/модалки/мобильные правила. Желательно до/сразу после мержа закрыть 🟡 1 (вернуть отступ перед футером на длинной вкладке «Пользователи»); ⚪ 1–3 — необязательные улучшения и уборка.

---

## Повторная проверка (2026-12-23)

Срез: `feature/admin-redesign`, рабочее дерево (HEAD `9b8208c`), изменения после первичного ревью: `AdminPage.css`, `AdminDocumentsPanel.jsx`, `AdminDocumentsPanel.css`, `light.css`, `e2e/admin.spec.js`; пересобран `frontend/dist` (`index-CbjauEuf.css`, `index-DhsLyZaI.js`). Проверка по коду; `npm test` — 61 pass; `npx playwright test e2e/admin.spec.js` — 28 pass по данным постановки (сам не перезапускал).

### Статусы находок первичного ревью

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🟡 1 | Футер примыкал к последнему блоку на длинной вкладке «Пользователи» | **закрыто** | `AdminPage.css:806-817`: `.admin-detail-zone` получил `margin-bottom: 34px`, `.admin-page > .admin-empty` — тоже 34px. `.admin-detail-zone` — прямой ребёнок `.admin-page` (фрагмент `AdminUsersPanel`), у flex-элементов margin не схлопывается, значит зазор перед футером на длинной странице 34px, как у остальных секций; на короткой остаётся `margin-top: auto`. Селектор `.admin-page > .admin-empty` срабатывает для пустого списка пользователей (прямой ребёнок) и не задевает `.admin-empty` в «Чатах» (лежит внутри `.chats-layout`) и `.admin-documents__empty`. Новый e2e проверяет `footer.top - .admin-detail-zone.bottom >= 18` на `/admin?user=2`. |
| ⚪ 1 | Неиспользуемый класс `admin-documents__refresh` | **закрыто** | `AdminDocumentsPanel.jsx:621-629`: кнопка теперь `className="admin-btn"`. Grep по `src`/`e2e`/`tests` и собранным ассетам — `admin-documents__refresh` не встречается; вёрстка кнопки по-прежнему на `.admin-btn` и `.admin-documents__list-heading > .admin-btn`. |
| ⚪ 2 | Геометрия футера и `scrollHeight` не закреплены автотестом | **закрыто** | `frontend/e2e/admin.spec.js:577-623`: тест `admin footer spans full width and page does not scroll body past the bottom`. Desktop: на `/admin/database` проверяются `documentElement.scrollHeight <= innerHeight`, `footer.left === 0`, `footer.right === innerWidth`, прокрутка `.admin-page` до низа + wheel и `window.scrollY === 0`; на `/admin?user=2` — зазор `footer.top - .admin-detail-zone.bottom >= 18`; оба проекта на `/admin/documents` проверяют count 1 у кнопки «Обновить список» и видимость заголовка «Документы на сайте (футер)». Селекторы/мок совпадают с JSX и `mockAdminApi`. Слабость wheel-части — см. новое ⚪ 2 ниже; корневой баг закрыт проверкой `docHeight`. |
| ⚪ 3 | Остаточные мёртвые `.admin-kicker`, `.admin-notice*` | **закрыто** | `AdminPage.css` больше не содержит `.admin-kicker`, `.admin-notice`, `.admin-notice--success`; в `light.css:504-506` из группового правила удалён `.admin-kicker` (остались `.user-profile-kicker` и `.training-kicker`); grep по `src`/`e2e`/`tests`/`dist` — вхождений нет. Остались только неиспользуемые токены `--adm-kicker` (см. новое ⚪ 1). |

### Дополнительные изменения (сверх находок)

Проверены по коду, претензий нет:

- **Пилюли документов во время обновления** (`AdminDocumentsPanel.jsx:588-600`): условие `loading ? [] : [...]` убрано, пилюли строятся только по `libraryLoaded`/`siteLoaded` и данным. Начальная загрузка: оба флага `false` → пилюль нет. После успешной загрузки/частичного сбоя обновление (`loading === true`) больше не скрывает пилюли закэшированных данных; при ошибке обновления флаги и списки сохраняются, пилюли соответствуют показанным данным. Частичные сбои и `libraryLoaded`/`siteLoaded` остались раздельными; счётчик библиотеки (`!loading && libraryLoaded`) во время обновления по-прежнему скрывается — кратковременно расходится с пилюлей, но данные те же, это не регрессия.
- **Кнопка обновления на мобильном** (`AdminDocumentsPanel.css:127`): `.admin-documents__list-heading > .admin-btn { flex: none; margin-left: auto; }` действует только на кнопку в шапке слотов (в шапке библиотеки прямого `.admin-btn` нет — там `.admin-documents__list-tools`). При `flex-wrap: wrap` на ≤680px кнопка переносится и прижимается вправо; на десктопе дублирует `justify-content: space-between`, переполнения нет.
- **Новый e2e-тест**: маршруты `/admin/database`, `/admin?user=2`, `/admin/documents` замоканы общим `mockAdminApi`; desktop/mobile ветки разделены корректно; ожидания совпадают с DOM (`gap` = 34px + возможный auto, `docHeight` = viewport после фикса, футер 100%); на мобильном геометрия документа не проверяется намеренно (там скроллится body).
- **Сборка**: `dist/index.html` ссылается на `index-CbjauEuf.css`/`index-DhsLyZaI.js`; в CSS присутствуют `.admin-detail-zone` с `margin-bottom:34px`, `.admin-page>.admin-empty{margin-bottom:34px}`, `margin-left:auto` у кнопки, нет `admin-kicker`/`admin-notice`; в JS нет `admin-documents__refresh`. `git diff --check` чистый.

### Новые находки

#### ⚪ 1. Токены `--adm-kicker` остались без потребителей

`frontend/src/components/AdminPage.css:18, 67`

После удаления `.admin-kicker` (единственного потребителя) объявления `--adm-kicker` в светлой и тёмной темах больше нигде не используются (`grep --adm-kicker` — только эти две строки). На работу не влияет; можно убрать заодно как продолжение чистки ⚪ 3.

#### ⚪ 2. Wheel-проверка в новом e2e не дожидается завершения прокрутки

`frontend/e2e/admin.spec.js:599-606`

`await page.mouse.wheel(0, 1200)` резолвится сразу после отправки wheel-события; по документации Playwright прокрутка от wheel может завершиться позже, поэтому первый замер в `expect.poll(() => window.scrollY)` может увидеть исходный 0 ещё до фактического скролла и пройти, даже если body всё-таки начал прокручиваться. Исходный баг при этом всё равно ловится соседней проверкой `documentElement.scrollHeight <= innerHeight`, поэтому не блокирует; для надёжности wheel-часть стоит усилить (дождаться пары кадров/`requestAnimationFrame` или `waitForFunction` после wheel и только потом проверять `window.scrollY`).

### Как проверялось (повторно)

- Чтение текущих `AdminPage.css`, `AdminDocumentsPanel.jsx/.css`, `light.css`, `style.css`, `e2e/admin.spec.js`, `AdminUsersPanel.jsx`, `mobile.css`; `git diff --check`; grep по удалённым классам/селекторам в `src`, `e2e`, `tests` и собранных ассетах; сверка правил в `dist/assets/index-CbjauEuf.css` и наличия класса кнопки в `index-DhsLyZaI.js`.
- `cd frontend && npm test` — 61 pass, 0 fail. E2e (28 pass) и браузерная проверка не перезапускались; новые правила оценены по коду.

### Вердикт (повторная проверка)

**Можно мержить.** Все находки первичного ревью (🟡 1, ⚪ 1–3) закрыты; блокирующих 🔴 и новых 🟡 нет, новые ⚪ — необязательные мелочи (неиспользуемые токены `--adm-kicker`, слабая синхронизация wheel-проверки в e2e). Напоминание: новые ассеты `frontend/dist/assets/index-CbjauEuf.css` и `index-DhsLyZaI.js` untracked — при коммите бандла нужен `git add`.
