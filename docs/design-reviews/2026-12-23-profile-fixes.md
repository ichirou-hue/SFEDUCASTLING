# Design review: страница профиля `/profile` после доработок

Дата: 2026-12-23. Срез: ветка `feature/branches`, рабочее дерево поверх `603bd4d` (изменены/добавлены `frontend/src/components/ProfileStatistics.jsx/.css`, `OpeningStats.jsx/.css`, `Club.jsx/.css`, `UserRecordsWidget.jsx`, `PhaseAccuracyWidget.jsx`, `UserProfilePage.css`, `mobile.css`, `frontend/src/profileStatisticsModel.js`, `openingStatsModel.js`, тесты и `frontend/e2e/profileBlocks.spec.js`, `profileRegressions.spec.js`, `profileStatistics.spec.js`).

Во время ревью дерево менялось: на старте сервер `http://127.0.0.1:8005` раздавал сборку `index-jOfIDQdt.css` / `index-DLc9NYU7.js` (как в постановке), в 19:36 она была пересобрана в `index-Co6dqrfY.css` / `index-CYyN6VVd.js`, а `PhaseAccuracyWidget.jsx` изменён в 19:37:45 уже после этой сборки. Ниже код и строки — по рабочему дереву на 19:50, браузерные проверки и скриншоты — по раздаваемой сборке 19:36 (кроме отмеченного в ограничениях). Правки в продакшен-код не вносились.

## Что и как проверено

- **По коду:** `ProfileStatistics.jsx/.css` + `profileStatisticsModel.js`, `OpeningStats.jsx/.css` + `openingStatsModel.js`, `Club.jsx/.css`, `UserRecordsWidget.jsx/.css`, `PhaseAccuracyWidget.jsx/.css`, `UserProfilePage.jsx/.css`, `ChessAccountsSection.jsx/.css`, `ChessAccountVerificationPanel.jsx/.css`, `ProgressWidget.jsx/.css`, `StarJourney.jsx` + `StarCourse.css`, `RatingBandProgress.css`, `theme.css`/`light.css` (перекрытия тем), `mobile.css`, `home.css`; сверены вычисленные цвета/стили и `ariaSnapshot` в браузере.
- **В браузере:** Chromium (Playwright из `frontend/node_modules`), реальный сервер `http://127.0.0.1:8005`, API замоканы (фикстуры из `profileBlocks.spec.js`/`profileStatistics.spec.js` и дополнительные сценарии). Обе темы (`dark`/`light`), ширины **1280×900**, **768×1024**, **390×844**, **360×844**; таблица точности дополнительно на 1100/1024/960/950/900. Проверялись полные страницы, секции и состояния, отсутствие горизонтального переполнения (`documentElement.scrollWidth`, `.user-profile-page.scrollWidth`, `scrollWidth` карточек и ячеек), пересечения ячеек таблицы, отступы и выравнивание карточек, фокус-порядок и `:focus-visible`.
- **Состояния:** загрузка (гейты на запросы), ошибка `500` всех эндпоинтов, ошибка отдельного фильтра, «Повторить», обновление со старыми данными (`is-updating`), пусто по каждому фильтру, pending-разбор с ошибкой 503, открытые `details`; пусто/ошибка/загрузка `OpeningStats`, `ProfileTrends`, `UserRecordsWidget`, `PhaseAccuracyWidget`, `ProgressWidget`; 7/30 дней в отчёте, один пункт рейтинга, 30-дневный отчёт; связанные аккаунты и их загрузка; уведомления логина.
- **Стресс-данные:** длинный email/ник/логин, длинные и неразрывные названия дебютов, этапов, тем и фаз, 4–8-значные суммы и рейтинги, 35/45-символьные ники Chess.com/Lichess, большие дневные значения активности.
- **Контраст:** WCAG 2.1 relative luminance по фактическим `getComputedStyle`, с композицией alpha и вложенных `opacity` на цвет поверхности карточки; для градиентных карточек — на фактические базовые цвета (`#fff`/`#f9fbf9` в светлой, `#09171a`/`#162326` в тёмной).
- **Скриншоты:** `docs/design-reviews/assets/profile-fixes/` — полные страницы `desktop-{dark,light}-fullpage.png`, `mobile-{dark,light}-full.png`, `tablet-*`, секции `desktop/mobile-{theme}-{stats,records,phase,club,opening,progress}.png`, состояния `*-loading-full`, `*-error-full`, `*-stats-{skeleton,empty-filter,error-filter,updating,pending-details}.png`, `*-club-{empty,error,single,month30}.png`, `*-opening-{empty,error,long}.png`, `*-chess-{loading,loaded,long-360}.png`, `*-progress-rich.png`, `*-records-huge-*.png`, `focus-*.png`, `topbar-768.png`.

## Находки

### 🔴 1. Длинный ник привязанного шахматного аккаунта вылезает за мобильный экран

`frontend/src/components/ChessAccountVerificationPanel.css:38-42,70-79` (`__identity` — `flex-wrap: nowrap; min-width: 0`, `__username` — `max-width: 360px; white-space: nowrap`), обёртка `<div>` вокруг провайдера и ника в `ChessAccountVerificationPanel.jsx:171-182` не имеет `min-width: 0`.

При связанном аккаунте с длинным ником (35 символов — допустимый максимум Chess.com) на 390px: `.user-profile-card.scrollWidth=390` при `clientWidth=364`, `.user-profile-page.scrollWidth=403` при 390; на 360px — 390/334 и 403/360. Ник заканчивается на `x=388`, за правым краем вьюпорта; `overflow-x: hidden` у `html/body` срезает ник, бейдж и кнопки действий, а на 45-символьном нике — 442/455px. См. `mobile-light-chess-long-360.png` (видно обрезанный `abcdefghijklmnopqrstuvwxyz123…` и уехавшие вправо элементы). С дефолтным пустым `/api/chess-profile/linked` и ником 16–20 символов переполнения нет.

Предложение: у текстовой обёртки в `__identity` задать `min-width: 0; flex: 1 1 auto`, у `__username` — `max-width: 100%` (или `width: 100%`), при необходимости разрешить `__identity` сжиматься/переносить бейдж; добавить e2e с 35-символьным ником на 390 и 360, проверяя `scrollWidth <= clientWidth` у `.user-profile-card` и `.user-profile-page`.

### 🟡 1. На 768×1024 значения карточек профиля обрезаны многоточием

`frontend/src/components/UserProfilePage.css:142-147` (`.user-profile-stats` — 4 колонки), `:169-186` (`overflow: hidden; text-overflow: ellipsis; white-space: nowrap`), `:253-277` (переход на одну колонку только при `max-width: 760px`).

На 768px карточка профиля ещё горизонтальная (аватар 72px + gap 20px), поэтому на каждую из 4 плиток остаётся 108px контента. В браузере: «Любительский» — `115` при `108`, `rook@example.com` — `148/108`, «05 января 2026 г.» — `129/108`; пользователь видит `Любительск…`, `rook@exam…`, `05 января 2…` (`tablet-light-profile-card.png`, `tablet-light-full.png`). На 390/360/1280 обрезания нет.

Предложение: переносить `.user-profile-stats` в 2 колонки (или карточку в колонку) уже на ~900–960px, либо дать плиткам больше места, скрывая аватар/уменьшая его; проверять на 768×1024 отсутствие `scrollWidth > clientWidth` у `.user-profile-stat strong` или показ полного текста без ellipsis.

### 🟡 2. На 768×1024 верхняя панель не помещается и срезает правую часть

`frontend/src/home.css:1-46` (десктопная шапка), `frontend/src/mobile.css:161,203-310` (мобильная раскладка включается только при `max-width: 760px`).

На 768px `.top-bar.scrollWidth=966` при 768; `.user-box` занимает `x=735..966`, то есть имя пользователя, баланс и переключатель темы уходят за экран и обрезаются (`topbar-768.png`; виден только обрезанный значок монеты справа). Это общий шелл приложения, не из этой правки, но на `/profile` он виден на требуемой ширине.

Предложение: поднять брейкпоинт компактной шапки до ~900–1024px (или разрешить навигации сжиматься/скрывать подписи), добавить проверку `top-bar.scrollWidth <= innerWidth` на 768.

### 🟡 3. Светлая тема: низкий контраст в «Активности и сериях»

`frontend/src/components/UserRecordsWidget.css:108-113` (`.user-record-card__detail`, `#748078`, 11px), `frontend/src/light.css:412-413` (тот же цвет), `frontend/src/light.css:425-431` (`#7d8a81` для `.user-record-chart__empty/count/date/footer > strong`), `UserRecordsWidget.css:295-296,453` (даты 8–10px на мобильном), `light.css:446-448` (кнопки табов `#6d786f` на `#f3f0e7`).

Фактические отношения (на белой/светлой поверхности карточки): описание карточки — **4.12:1** (3.60–4.05 на градиенте), счётчики/даты/итог графика — **3.60:1** (на `#fdfbf6` 3.49), неактивные табы — **4.04:1**. Текст 10–12px, ниже AA 4.5:1. В тёмной теме те же элементы проходят (5.93–6.21:1). См. `desktop-light-records.png`, `mobile-light-records.png`.

Предложение: заменить светлую вторичную палитру на уже используемую в соседних блоках `#5f7067`/`#526b61` (5.2–5.8:1); проверить контраст для `count/date/footer/detail/tabs`.

### 🟡 4. Светлая тема: низкий контраст в «Точности по этапам»

`frontend/src/components/PhaseAccuracyWidget.css:5` (`--phase-muted: #748279`), `:75-78` (подзаголовок 13px — **4.03:1**), `:244-247` (`.phase-accuracy__summary-item span` `#6b7a71` — 4.52:1, на градиенте ~4.4), `:256-260` (`small` `#8b978f` — **3.03:1**, 10px, на мобильном 9px `:322`), `:288-291` (`.phase-accuracy__details-heading span` `#829087` — **3.10:1**, 10px), `:310` (`.phase-accuracy__error--soft` `#8b7139` на `#f7f0dd` — **4.09:1**), `:124-128,355` (подписи оси `fill: #96a29a` — **2.65:1** на белом, 2.49:1 на градиенте), а также `.skill-tag` («Мало данных») наследует `--phase-muted` — 4.03:1.

На десктопе подписи оси 100%/75%/… видны и содержат шкалу, но почти сливаются с фоном; на мобильном они скрыты (`:330-336`). Тёмная тема проходит (≥6.4:1). См. `desktop-light-phase.png`, `mobile-light-phase.png`.

Предложение: затемнить светлые токены (`--phase-muted` до ~`#5f7067`, `small`/`details span` до ≥4.5:1, `error--soft` до ≥4.5, ось до ≥4.5 или сделать её не текстовой); проверить контраст всех перечисленных пар.

### 🟡 5. Тёмная тема: двойная прозрачность вторичного текста даёт 3.6–3.9:1

В тёмных перекрытиях цвет задан как `var(--profile-muted)` (`rgba(246, 244, 239, 0.62)`), а базовые правила дополнительно применяют `opacity`:

- `frontend/src/components/UserProfilePage.css:174-178` (`opacity: 0.66`) + `:512-524` → подписи `.user-profile-stat span` 12px — **3.60:1**; в светлой теме тот же приём даёт 4.47:1 (тоже чуть ниже 4.5);
- `UserProfilePage.css:322-326` (`opacity: 0.66`) + `:461-464` → `.user-profile-muted` (баланс/смена ника, 13px) — **3.68:1**;
- `UserProfilePage.css:239-245` (`opacity: 0.68`) + `:461-464` → описание раздела «Логин», 13px — **3.83:1**;
- `frontend/src/components/ProgressWidget.css:105-109` (`opacity: 0.7`) + `UserProfilePage.css:516` → «модулей пройдено» — **3.88:1**;
- `frontend/src/components/RatingBandProgress.css:25-31,64-68` (`opacity: 0.65/0.76`) + `UserProfilePage.css:514-515` → «Ваш уровень» — **3.61:1**, подпись турнира — 4.49:1.

См. `desktop-dark-fullpage.png`, `desktop-dark-progress-rich.png`. Текст вторичный, но информирует о балансе/уровне/прогрессе.

Предложение: в тёмной теме либо не применять дополнительный `opacity` (сбросить в 1 для этих селекторов), либо задать `--profile-muted` с alpha ≥0.8; целиться в ≥4.5:1; заодно поднять `opacity` подписей плиток в светлой теме до ≥4.5.

### 🟡 6. Тёмная тема: плашка сложности темы «ур. N/3» почти не читается (2.47:1)

`frontend/src/components/ProgressWidget.css:184-193` (`background: rgba(79,147,92,.14); color: #3f6a46; font-size: 11px`), в `UserProfilePage.css`/`theme.css` тёмного переопределения для `.progress-topic__difficulty` нет.

На тёмной поверхности (смешение `rgba(79,147,92,.14)` с `#09171a`) `#3f6a46` даёт **2.47:1** — плашка «ур. 2/3» в `Навыки по темам` практически исчезает (`desktop-dark-progress-rich.png`). В светлой теме 5.35:1, нормально. Элемент появляется, когда `/api/learning/difficulty` возвращает темы.

Предложение: добавить тёмное правило (например, `color: #9bd0a6; background: rgba(102,180,128,.16);` или токены `--sf-green`/`--sf-green-soft`), проверить контраст ≥4.5.

### 🟡 7. Светлая тема: «Шахматные аккаунты» — низкий контраст мелкого текста и маленькие цели

- `ChessAccountVerificationPanel.css:63-68` — провайдер «Lichess» 10px, `rgba(32,51,45,.58)` на `#fff` = **3.63:1**;
- `ChessAccountsSection.css:148-151` — «Не подключён» 15px, `rgba(32,51,45,.55)` = **3.34:1**;
- `ChessAccountVerificationPanel.css:158-162` — мета «Подтверждён: …» 9.5px, `rgba(32,51,45,.52)` = **3.09:1**;
- `ChessAccountsSection.css:182` — placeholder «Ник на Lichess» `#8c9992` = **2.96:1**;
- `ChessAccountVerificationPanel.css:111-118,148-156` — нейтральный бейдж/статус доверия `#68776f` на `#f1f4f1`/`#f2f4f2` = **4.25–4.26:1**;
- `ChessAccountsSection.css:243-255` — примечание про OAuth `#64746c` на `#f2f5f2` = 4.49:1 (на грани);
- `ChessAccountVerificationPanel.css:175-187` — кнопки действий `min-height: 30px`, `font-size: 10.5px`; на мобильном это мелкие цели касания (<44px).

В тёмной теме эти пары переопределены и проходят (5.12–8.27:1). См. `desktop-light-profile-card-linked.png`, `mobile-light-profile-card-linked.png`.

Предложение: затемнить светлые цвета до ≥4.5:1 (как в соседних карточках), поднять кегль меты/провайдера до 11–12px, на мобильном увеличить кнопки действий до 40–44px.

### 🟡 8. «Точность по этапам» и «Прогресс»: загрузка/ошибка/пустота не объявляются

- `frontend/src/components/PhaseAccuracyWidget.jsx:424-469`: у loading нет `aria-busy`/`role="status"`, у ошибки (`:450-457`) нет `role="alert"`, у пустого состояния (`:461-467`) нет `role="status"`; кнопки «Повторить»/«Обновить» есть, но смена сообщения скринридером не анонсируется.
- `frontend/src/components/ProgressWidget.jsx:110-124`: loading/ошибка — обычные `<section>` без `role="status"`/`role="alert"`/`aria-busy`; у ошибки нет кнопки повтора. В тёмной теме ошибка ещё и теряет красный цвет: `UserProfilePage.css:442-452` (`.progress-widget`, специфичность 0,4,0) перекрывает `theme.css:1758-1760` (`.progress-widget--error`, 0,3,0), и текст остаётся светлым (`mobile-dark-progress-error.png` против красного `mobile-light-progress-error.png`).

Предложение: добавить `aria-busy`/`role="status"` на загрузку, `role="alert"` на ошибку (и кнопку «Повторить» в «Прогрессе»), для тёмной ошибки поднять специфичность/перенести переопределение в `UserProfilePage.css`.

### 🟡 9. Пустые состояния и сообщения форм не озвучиваются

- `frontend/src/components/Club.jsx:143,183` — пустые «В этом периоде пока нет завершённых встреч.» и «Нет данных за выбранный период.» без `role="status"`; у секции отчёта (`:148`) нет `aria-busy` (у рейтинга есть, `:85`);
- `frontend/src/components/UserRecordsWidget.jsx:129-132` — `.user-record-chart__empty` без `role="status"` (`aria-live` есть только у `.record-day` на `:124`);
- `frontend/src/components/UserProfilePage.jsx:289-297` — уведомления смены логина (успех/ошибка) — обычный `<div className="user-profile-warning">` без `role="status"`/`role="alert"`/`aria-live` (проверено: `role=null`, `aria-live=null`); `:483` — ошибка загрузки профиля тоже без роли.

Предложение: добавить `role="status"`/`role="alert"` (или общий `aria-live="polite"` контейнер) для этих сообщений; для секции отчёта — `aria-busy={!report}` в загрузке.

### 🟡 10. «Рейтинг PvP»: слайдер выглядит как второй прогресс-бар и не даёт контекста

`frontend/src/components/Club.css:96-101` (`.club input[type="range"] { width: 100%; accent-color: var(--mint); margin: 8px 0 14px; }`), `Club.jsx:128-135`.

Под графиком рендерится полноширинный зелёный трек с круглым бегунком, визуально неотличимый от полосы прогресса/второй оси; на одном пункте (`rows.length === 1`, `min=0 max=0`) он остаётся, а график показывает только точку без линии (`mobile-dark-club-single.png`, `desktop-light-club.png`). Для скринридера это `slider "Выбрать партию"` со значением-индексом без даты/рейтинга; при переключении стрелками меняются `hero` и дата (`Club.jsx:97-98`), но это не live-регион. См. `ariaSnapshot` клуба.

Предложение: стилизовать range как тонкий «скраббер» (или показывать только бегунок/появляться по hover/focus), скрывать при `rows.length <= 1`, добавить `aria-valuetext` вида «06.12.2026, 1210» и `aria-live="polite"` на героя/дату.

### 🟡 11. Фокус-кольца: точки графика и поля шахматных аккаунтов

- `frontend/src/components/PhaseAccuracyWidget.css:150-155` — у `.phase-accuracy__point { outline: none; }`, а `:focus-visible` (`:176-186,207-211`) лишь повторяет стиль `is-selected`/`:hover` (halo r=19/opacity .22, core r=8/stroke 5). На выбранной точке фокус неотличим от выделения; на скриншоте `focus-dark-phase-point.png` изменение почти незаметно.
- `frontend/src/components/ChessAccountsSection.css:167-187` — у инпута `outline: none`; `:focus` даёт border `rgba(71,112,85,.54)` (**2.26:1** к белому) и тень `rgba(71,112,85,.08)` — в светлой теме кольцо практически не видно (`focus-light-chess-input.png`). В тёмной теме border золотой, лучше.
- `frontend/src/components/UserRecordsWidget.css:448` — `outline: 2px solid #ca9845` на белой поверхности = **2.60:1** (<3:1 для нетекстового индикатора); при этом колонка ещё получает заливку `[aria-pressed=true]`, так что визуально различима, но само кольцо слабое.

Предложение: для точек графика — отдельный контрастный ring/цвет halo (не совпадающий с selected), для инпутов — `outline: 2px solid #1b7758` с offset или более плотную тень/рамку, для колонок — более тёмный золотой focus-ring (≥3:1).

### 🟡 12. «Шахматные аккаунты»: нет состояния загрузки — связанные аккаунты на секунду выглядят как «Не подключён»

`frontend/src/components/ChessAccountsSection.jsx:54-69,156-223`: `accounts` стартует с `[]`, `capabilities` с `null`, отдельного `loading` нет. При задержке `/api/chess-profile/linked` и `/api/auth/oauth/providers` (проверено 1 с) блок показывает для Lichess «Не подключён» с полем и кнопкой «Добавить» и предупреждение «OAuth Chess.com пока не настроен», а затем заменяет их на карточки связанных аккаунтов (`mobile-light-chess-loading.png` → `mobile-light-chess-loaded.png`); `aria-busy` отсутствует. На медленной сети пользователь видит ложное состояние и скачок высоты.

Предложение: ввести `loading`/скелетон карточек до завершения обоих запросов (`aria-busy="true"`), не показывать «Не подключён» и OAuth-примечание до получения `capabilities`.

### 🟡 13. График активности: подписи значений перекрываются при 4+ цифрах на мобильном

`frontend/src/components/UserRecordsWidget.css:154-198,453` (`grid-template-columns: repeat(14, minmax(0, 1fr))`, `count` — 10–12px, колонка ~20.1px на 390 и 18px на 360).

При дневном итоге `1887` (4 цифры) ширина текста 22.9px > шаг колонки, перекрываются все 13 соседних пар (при `18887` на скриншоте счётчики сливаются в сплошную строку); 3-значный итог `550` (17.2px) помещается. См. `mobile-light-records-huge-390.png`, `mobile-light-records-huge-360.png`.

Предложение: для значений ≥1000 использовать компактный формат (`1,9k`), уменьшить шрифт/показывать подписи через одну, либо переносить число; закрепить тест с 4-значными значениями на 390/360.

### ⚪ 1. Светлая тема: блок «Звёзды курса» остаётся тёмной карточкой внутри светлого «Прогресса»

`frontend/src/components/StarCourse.css:1-10` задаёт постоянный тёмный градиент `#0b2021` и светлый текст; в `light.css` переопределения нет. На `/profile` он вложен в белую `.user-profile-progress-section` (`ProgressWidget.jsx:141`), тогда как соседние `Club`/`OpeningStats`/`ProfileStatistics` переведены в светлую тему (`desktop-light-fullpage.png`, `desktop-light-progress-rich.png`). Если тёмный блок — намеренный акцент «звёздного неба», можно оставить; иначе добавить светлый вариант для светлой темы.

### ⚪ 2. Скачки высоты и кегля заголовков в состояниях загрузки

`ProfileStatistics.jsx:161-183`, `ProfileStatistics.css:470-505`: скелетон 375px против 614px загруженного на десктопе и 713px против 1107px на 390 — при медленном ответе страница прыгает на 240–394px (`desktop-dark-stats-skeleton.png`, `mobile-dark-stats-skeleton.png`). У `OpeningStats` и `PhaseAccuracy` заголовок в loading/error/empty — 20px против 23px в загруженном (`OpeningStats.css:62-65` vs `:104-108`; `PhaseAccuracyWidget.css:35-39` vs `:69-73`). Предложение: приблизить скелетон к итоговой высоте, сохранять размер h2.

### ⚪ 3. Разнобой размеров заголовков и padding между карточками

Левый край/ширина/вертикальный ритм совпадают у всех карточек (проверено: `gap 18px`, `left 80/w 1120` на 1280, `20/728` на 768, `12/366` на 390), но `h2`: 24px у `Профиль/Логин/Игровая статистика/Рейтинг PvP/Отчёт/Прогресс`, 23px у `Точность по этапам/Ваши дебюты`, 22px у `Активность и серии` (`ProfileStatistics.css:62-65`, `Club.css:330-338`, `OpeningStats.css:104-108`, `PhaseAccuracyWidget.css:69-73`, `UserRecordsWidget.css:28-31`); padding 24px у статистики против 22px у записей/прогресса. Предложение: выровнять шкалу до 24px (или 23px) и единый padding 22–24px.

### ⚪ 4. Пустой график активности оставляет 14 фокусируемых кнопок с нулями

`frontend/src/components/UserRecordsWidget.jsx:134-170`: при нулевом периоде или пустом массиве (`rows` из нулей) рендерятся 14 `<button class="user-record-chart__column">` с `aria-label="…: 0"` и `aria-pressed` на последнем, хотя поверх написано «За выбранный период нет записей» (`cols: 14` в проверке `empty-zero`). Клавиатурному пользователю приходится проходить 14 пустых кнопок. Предложение: при `total === 0` не рендерить кнопки (или `tabIndex=-1`/`aria-hidden`).

### ⚪ 5. Мелкие ARIA-неточности

- `frontend/src/components/PhaseAccuracyWidget.jsx:501` — `aria-label="Показатели по этапам"` на generic `<div>` без роли игнорируется AT; добавить `role="group"`/`role="list"`.
- `frontend/src/components/Club.jsx:156,169` — нативные `<progress>` без доступного имени (в `ariaSnapshot` три безымянных `progressbar`); добавить `aria-label`/`aria-labelledby`.
- `PhaseAccuracyWidget.jsx:133,143` — в `aria-label`/`<title>` точки используется сырое `65.5%` (точка), тогда как визуально и в кнопках — `65,5%`; форматировать через `toLocaleString("ru-RU")`.
- `OpeningStats.jsx:108` — на `<section>` одновременно `aria-label` и `aria-labelledby` с одинаковым текстом «Ваши дебюты» (безвредно, но избыточно); у `<ul>` сейчас корректно только `aria-label`, доступное имя «Статистика по семействам дебютов» подтверждено в `ariaSnapshot`.

### ⚪ 6. Сборка в `frontend/dist` отстаёт от исходника после правки 19:37

`frontend/dist/index.html` ссылается на `index-Co6dqrfY.css` / `index-CYyN6VVd.js` (сборка 19:36:54), а `frontend/src/components/PhaseAccuracyWidget.jsx` изменён в 19:37:45 (добавлена нормализация `comparisons`/`errors_per_100_moves`/`topic_evidence`); в раздаваемом бандле её нет. Перед финальной проверкой/выкладкой пересобрать `dist` и убедиться, что хеши в `index.html` соответствуют исходникам.

## Проверено, претензий нет

- **Исправленные регрессии.** `.ps-stripe` в обеих темах окрашен и совпадает с легендой: `rgb(118,207,169)/rgb(86,174,135)` для побед, `rgb(195,173,120)` ничьи, `rgb(220,135,125)` поражения; в DOM ширина сегментов 5:2:5, высота 8px, прозрачных спанов нет. `Club.css` больше не сбивает центрирование: на 1280 `.profile-stats`, `.club--profile`, `.opening-stats` — `left 80, width 1120`; на 768 — `left 20, width 728`; на 720/390/360 — одинаковая ширина с соседями. «Ваши дебюты» и «Рейтинг PvP»/«Отчёт для родителей» в тёмной теме — тёмные градиентные карточки с золотой рамкой, в светлой — белые; `OpeningStats` в светлой теме теперь не белая карточка на тёмной (и наоборот), фон/текст/рамка переключаются.
- **«Игровая статистика».** Шапка, фильтры `mode` (4 кнопки с `aria-pressed`) и `select` периода, KPI (4 карточки), легенда, `.ps-by-mode`, таблица точности и «Личные рекорды», футер с `role=status`, «Как считаем» (details), пусто по каждому фильтру (`role=status` с текстом по режиму/периоду), ошибка + «Повторить» (`role=alert`), состояние обновления (`aria-busy=true`, `is-updating`, opacity 0.55), pending-разбор с `role=status`, остановка и ошибка разбора (`role=alert`), `undated`/`invalid`-примечания. На 1280/1100/1024/960/950/900/768/390/360 таблица не перекрывается (все `scrollWidth == clientWidth`, пересечений ячеек 0; на ≤~900 колонки складываются в одну), KPI не переполняются даже на 8-значных суммах (`1 234 567`), карточки одинаковой ширины, `gap 18px`. При длинных значениях `ps-results`/`ps-by-mode` переносятся без переполнения.
- **«Ваши дебюты».** Сетка 2 колонки на 1280/768, 1 на 390/360; длинные и неразрывные названия переносятся (`overflow-wrap:anywhere`), большие числа не ломают карточку; состояния loading/error/empty имеют `aria-label`/`role`/`aria-busy`, кнопка «Повторить» с focus-visible; пусто без `%`; контраст в обеих темах ≥4.78:1 (светлая) и ≥6.37:1 (тёмная); `ariaSnapshot`: `region "Ваши дебюты"` → `heading [level=2]` → `list "Статистика по семействам дебютов"` → `listitem` → `heading [level=3]`.
- **«Рейтинг PvP» и «Отчёт для родителей».** Все состояния (загрузка `role=status`, ошибки `role=alert`, пусто, переключение периода/режима, один пункт, 30 дней) отрисовываются без падений; график/точка/сетка меняют цвет по темe (`stroke #3d8f63 / #8fe1bd`, `fill #c9922e / #e2c68e`, grid `rgba(34,90,115,.12) / rgba(246,244,239,.14)`); прогресс-бары отчёта рисуются (`4/7`, `80/100`, `66/100`); длинные названия фаз переносятся; 30-дневный отчёт показывает 10/2/5, 40/50, 85%/70%; на 768 секции 355px, на 390 — 366px, без overflow.
- **Карточка профиля, «Логин», «Шахматные аккаунты» (кроме найденного).** Длинный email/ник/логин на 390/360 не дают горизонтального скролла (ellipsis/перенос, `min-width: 0`, `max-width: 100%`); форма логина и уведомления отображаются в обеих темах, disabled-состояния читаемы; форма привязки аккаунтов, ошибка привязки (`role=status`, контраст 5.92:1 в светлой / 7.22:1 в тёмной) и закрытие ошибки работают; вход/выход из OAuth-состояния не ломает профиль.
- **«Активность и серии».** Метрики, кольцо, легенда, 14/7 дней, «Задачи/Партии», выбор дня, пустой период (`За выбранный период нет записей`, «Нет данных», 0 попыток), ошибка `role=alert`, загрузка `role=status`+`aria-busy`, длинные значения в карточках и переключатели — без горизонтального переполнения (кроме найденного перекрытия счётчиков на 4+ цифрах). Тёмная тема по контрасту проходит.
- **«Точность по этапам».** График, точки (`role=button`, `aria-label`, `aria-pressed`), карточки-этапы (при выборе обновляется `aria-live`-блок деталей), таблица «Динамика точности» (7/30 дней, отрицательные/положительные изменения, `—` для null), свёрнутое «Как считаем точность», `skill-change` на 390/360 без переполнения; состояния loading/error/empty отрисовываются и не роняют страницу (кроме озвучивания).
- **«Прогресс».** `RatingBandProgress` (рейтинг, полоса, ссылка), `StarJourney` (6 из 18, выбор фигуры, ссылка), карточки курса/задач, «Персональная тренировка», «Ошибки для переигрывания», «Навыки по темам» с длинными названиями и `difficulty` — без горизонтального переполнения; ошибка всех запросов показывает текст ошибки (не падает); в светлой/тёмной теме кроме перечисленных контрастных пар остальное читаемо.
- **Доступность в целом.** `ariaSnapshot` подтверждает регионы/заголовки/списки: `region "Игровая статистика"`, `region "Активность и серии"`, `region "Точность по этапам"`, `region "Ваши дебюты"`, `region "Звёзды курса"`, `region "Общий прогресс обучения"`; `aria-pressed` на всех переключателях; `aria-busy="true"/"false"` у статистики и дебютов; `role=status/alert` у исправленных блоков в обычных состояниях; порядок Tab логичный (шапка → профиль → логин → статистика → записи → фаза → клуб → дебюты → прогресс → футер), у основных кнопок/`summary`/колонок/селекта статистики видимое кольцо фокуса (2px solid `#1b7758`/`#92e4c2`; фокус на `summary` и селекте виден).
- **Консоль/ошибки.** При моках ошибок 500 страница не падает (`pageerror` нет); `emptyResponses` и частичные/битые payload'ы не ломают рендер; единственная ошибка консоли — CSP-блокировка Google Fonts (см. ограничения).

## Ограничения

- Проверялся только Chromium (Playwright) на фиксированных ширинах 1280×900, 768×1024, 390×844, 360×844 (плюс промежуточные для таблицы); Firefox/Safari, реальный тач на iOS/Android и скринридер (NVDA/VoiceOver) не запускались — доступность оценена по DOM/ARIA-снимкам, вычисленным стилям и фокус-порядку.
- API полностью замоканы; реальные данные с бэкенда и реальные тайминги не проверялись. Контраст рассчитывался по вычисленным цветам с ручной композицией полупрозрачных слоёв на поверхность карточки (для градиентов — базовая точка); погрешность для градиентных участков ±0.1–0.2.
- CSP в раздаваемой сборке блокирует `fonts.googleapis.com` (Manrope), поэтому скриншоты и метрики набраны системным fallback-шрифтом; в окружении с загруженным Manrope возможны небольшие отличия ширины текста (в т.ч. порог обрезания на 768 и переполнение длинного ника).
- Во время ревью исходники и `frontend/dist` менялись: финальный код-срез — 19:37–19:50, раздаваемая сборка — 19:36 (`index-Co6dqrfY.css`/`index-CYyN6VVd.js`), последняя правка `PhaseAccuracyWidget.jsx` (19:37:45) в неё не вошла; визуальные проверки `PhaseAccuracy` сделаны на сборке 19:36, код-находки — по текущему файлу. Нативные `<select>`/`option` не открывались в headless (проверены computed-стили и программный выбор), поведение системного поповера зависит от ОС.
- Полный `npm test`/Playwright-набор проекта в рамках дизайн-ревью не перезапускался (проверка велась собственными сценариями в Chromium); опора на существующие тесты — по коду и отчёту ревьюера. Скриншоты в `docs/design-reviews/assets/profile-fixes/` — артефакты этого ревью, не продакшен-код.

---

## Повторная проверка после исправлений (2026-12-23)

Срез: ветка `feature/branches`, рабочее дерево поверх `603bd4d`; `frontend/dist` пересобран в `index-Blcv5Jq6.css` / `index-2qfMVYIs.js` (20:01:54), сервер `http://127.0.0.1:8005` раздаёт именно эти хеши; последние правки исходников (`UserProfilePage.css` 20:01:30) старше сборки. Изменены `ChessAccountVerificationPanel.jsx/.css`, `ChessAccountsSection.jsx/.css`, `UserProfilePage.css/.jsx`, `home.css`, `light.css`, `PhaseAccuracyWidget.css/.jsx`, `ProgressWidget.css/.jsx`, `UserRecordsWidget.css/.jsx`, `Club.css/.jsx`, `RatingBandProgress.css`, `OpeningStats.css/.jsx`, `ProfileStatistics.css`, `mobile.css`.

**Как проверялось:** Chromium/Playwright против `http://127.0.0.1:8005` с моками API; обе темы; 1280×900, 768×1024, 390×844, 360×844; дополнительные 640/641/700/821/900/980/981/1024 (шапка и сетка статистики) и 320 (график активности); состояния loading/error/empty/retry, длинные ники (35 символов), большие дневные значения, клавиатурный `ArrowLeft` на слайдере, `:focus-visible`, `ariaSnapshot`, расчёт контраста по computed-стилям. Скриншоты обновлены: `desktop-{dark,light}-fullpage.png`, `mobile-{dark,light}-full.png`, `tablet-light-full.png`, `topbar-768.png`, `recheck-chess-long-{360,390}.png`, `recheck-chess-loading-{light,dark}.png`, `recheck-tablet-profile-card-768.png`, `recheck-club-empty.png`, `desktop-light-club.png`, `mobile-dark-club-single.png`, `recheck-records-huge-{light,dark}.png`, `recheck-records-huge-360.png`, `recheck-records-empty.png`, `recheck-progress-error-{light,dark}.png`, `recheck-phase-error.png`, `focus-{light,dark}-chess-input.png`, `focus-{light,dark}-phase-point.png`, `recheck-profile-card-add-{light,dark}.png`, `desktop-{dark,light}-progress-rich.png`.

### Статусы находок первичной проверки

| № | Находка | Статус | Что проверено |
|---|---|---|---|
| 🔴 1 | Длинный ник привязанного аккаунта ломает мобильную ширину | **закрыто** | `ChessAccountVerificationPanel.jsx:201` (`__identity-text`) + CSS `:38-52,73-90`: `grid-template-columns: minmax(0,1fr)`, `min-width: 0` у head/identity/identity-text, `flex: 1 1 0`, `overflow: hidden`, `max-width: 100%` у ника. На 35-символьном Chess.com-нике (и Lichess `MagnusCarlsen_2026`) в обеих темах: 390 — `cardScroll=364=client`, `pageScroll=390=client`; 360 — `334/334`, `360/360`; `docScroll=innerWidth`, `overflowing=[]`. Ники обрезаются многоточием внутри карточки (`recheck-chess-long-360.png`). |
| 🟡 1 | 768×1024: обрезанные значения плиток профиля | **закрыто** | `UserProfilePage.css:255-259`: 2 колонки на 761–980px. На 761/768/900/980 — `grid-template-columns: 2 колонки` (283.5/287/353/393px), `clipped=[]`; на 981/1280 — 4 колонки (190.75/235.5px), значения «Любительский», email, дата и баланс помещаются без ellipsis. `recheck-tablet-profile-card-768.png`. |
| 🟡 2 | 768×1024: переполнение верхней панели | **закрыто для 768 (остаток 821–1180)** | `home.css:325-362`: компактная шапка 641–820px. На 641/700/768/820 `bar.scrollWidth === clientWidth` (641/700/768/820), логотип 130×32, навигация 9px, имя 72px с ellipsis, виден переключатель темы и GigaCoin (`topbar-768.png`); на 1280 `scrollWidth=1280=clientWidth`. На 821/900/1024 всё ещё `scrollWidth 1147/1162/1187` при 821/900/1024 — см. ⚪ 7 ниже. |
| 🟡 3 | Светлая тема: контраст «Активности и серий» | **закрыто** | `light.css:412-413,425-431,446-448`: detail `#5f7067` — **5.16:1**, count/date/empty/footer — **5.24:1**, табы `#526b61` на `#f3f0e7` — **5.77:1**; тёмная тема 5.93–6.21:1. |
| 🟡 4 | Светлая тема: контраст «Точности по этапам» | **закрыто** | `PhaseAccuracyWidget.css:5,75-78,124-128,256-260,288-291,310`: header — **5.25:1**, summary span/strong/small — 5.78+, skill-tag — **5.25:1**, details span — **5.36:1**, error-soft `#7a5d1f` — **5.41:1**, ось/сетка `#526b61` — **5.78:1**; тёмная тема ≥6.44:1. Заголовки loaded/state на десктопе — 24px. |
| 🟡 5 | Тёмная тема: двойная прозрачность вторичного текста | **закрыто** | `UserProfilePage.css:611-635` сбрасывает `opacity: 1` и красит в `var(--profile-muted)`; `ProgressWidget.css` и `RatingBandProgress.css` — `opacity: 1`. В браузере тёмная: stat label **6.44:1**, muted/описание раздела — **6.91:1**, «Ваш уровень» — **6.91:1**, подпись турнира — **6.91:1**, «модулей пройдено» — **6.44:1**; светлая: 5.50–5.78:1. |
| 🟡 6 | Плашка `ур. N/3` в тёмной теме | **закрыто** | `ProgressWidget.css:217-220`: `#9bd0a6` на `rgba(102,180,128,.16)` — **7.99:1** (в светлой 5.35:1). `desktop-dark-progress-rich.png`. |
| 🟡 7 | Светлая тема: контраст/мелкие элементы «Шахматных аккаунтов» | **закрыто** | `ChessAccountVerificationPanel.css:73-78,168-172,185-207` и `ChessAccountsSection.css:148-151,182,243-255`: провайдер 11px `#526b61` — **5.78:1**, «Не подключён» — **5.78:1**, мета 11px — 5.78:1, placeholder `#5f7067` — **5.25:1**, примечание `#526b61` на `#f2f5f2` — **5.26:1**. На 390 кнопки действий — 40px/12px (было 30px/10.5px). `recheck-profile-card-add-light.png`. |
| 🟡 8 | Не озвучиваются состояния «Точности по этапам» и «Прогресса» | **закрыто** | `PhaseAccuracyWidget.jsx:437-470`: loading — `aria-busy="true"` + `span role=status`, error — `span role=alert`, empty — `span role=status`; «Повторить» переводит в loaded. `ProgressWidget.jsx:112-124`: loading — `role=status` + `aria-busy`, error — `role=alert` + кнопка «Повторить» (36px), клик загружает данные; тёмная ошибка `rgb(232,160,148)` (`UserProfilePage.css:605-607`), `recheck-progress-error-dark.png`. |
| 🟡 9 | Пустые состояния и сообщения форм | **закрыто** | `Club.jsx:85,143,148,153,183`: обе пустые фразы `role=status`, обе секции `aria-busy` в loading (`true`→`false`). `UserRecordsWidget.jsx:129-132`: пустой график `role=status`. `UserProfilePage.jsx:295,485`: ошибка логина `role=alert`, успех `role=status`, ошибка профиля `role=alert` (в браузере: err `role=alert` «Логин уже занят», ok `role=status` с ценой 10/20). |
| 🟡 10 | Слайдер рейтинга PvP | **закрыто** | `Club.jsx:97-139` + `Club.css:458-520`: при 1 точке `input[type=range]` не рендерится (`ranges=0`, `mobile-dark-club-single.png`); при 3 точках кастомный тонкий трек 18px, `aria-valuetext="06.12.2026, 1210"`, `ArrowLeft` меняет на `"03.12.2026, 1195"` и героя в `aria-live="polite"`. `<progress>` получили `aria-label` («Дней с занятиями», «Точность: Дебют/Миттельшпиль»). `desktop-light-club.png`. |
| 🟡 11 | Фокус-кольца точек графика/полей/колонок | **закрыто** | Точка этапа в фокусе: `core stroke` `rgb(27,119,88)` (светлая) / `rgb(146,228,194)` (тёмная), `stroke-width≈6`, отлично от selected (золотой/тёмно-зелёный); `focus-dark-phase-point.png`. Поля/кнопки аккаунтов — `outline: 2px solid #1b7758` (dark `#92e4c2`), offset 2px; `focus-light-chess-input.png`. Колонка активности — `outline: 2px solid #8a5f16` (dark `#ca9845`), offset 2px. |
| 🟡 12 | Нет loading-состояния «Шахматных аккаунтов» | **закрыто** | `ChessAccountsSection.jsx:52-68,159-172`: при задержке 900мс `list aria-busy="true"`, sr-статус «Загружаем шахматные аккаунты…», 2 skeleton-карточки, `inputs=0`, «Не подключён» и OAuth-примечание отсутствуют; после ответа `aria-busy="false"`, skeleton 0, связанный аккаунт на месте, `cardScroll=364=client`. `recheck-chess-loading-light.png`. |
| 🟡 13 | Перекрытие счётчиков графика активности / фокус на пустых колонках | **закрыто (390/360; остаток 320)** | `UserRecordsWidget.jsx:52-57,141-147,159`: дневной итог 1887 → «1,9k»; на 390 и 360 `overlaps=0` (`recheck-records-huge-light.png`, `recheck-records-huge-360.png`). Пустой период: `empty role=status`, 14 неинтерактивных `div.user-record-chart__column[aria-hidden=true]`, `button=0`. `recheck-records-empty.png`. На 320 — см. ⚪ 8. |
| ⚪ 1 | Тёмный «Звёзды курса» в светлой теме | **не менялось (осознанно)** | `StarCourse.css:1-10` без изменений; оставлено акцентом по решению developer/продукта. |
| ⚪ 2 | Скачки высоты и кегля в состояниях загрузки | **частично** | Заголовки Opening/Phase на десктопе выровнены до 24px, padding статистики 22px; скелетон `ProfileStatistics` не менялся (375→614 desktop, 713→1107 mobile). На мобильном loaded-заголовки `OpeningStats`/`PhaseAccuracy` остались 20px против 24px в loading/error/empty — см. ⚪ 9. |
| ⚪ 3 | Разнобой заголовков/padding карточек | **частично** | H2 теперь 24px у Логина, статистики, клуба, дебютов, точности, прогресса; padding статистики 22px. Осталось: `Активность и серии` h2 22px (`UserRecordsWidget.css:28-31`), у `phase`/`opening` padding `22px 24px 17px`, у клуба/карточки 24px — некритично. |
| ⚪ 4 | Пустой график с 14 фокусируемыми кнопками | **закрыто** | В пустом периоде 14 `div` с `aria-hidden="true"`, `button.user-record-chart__column` — 0; таб-остановок нет. |
| ⚪ 5 | Мелкие ARIA-неточности | **закрыто** | `PhaseAccuracyWidget.jsx:505`: `role=group` + `aria-label="Показатели по этапам"` (в snapshot `group "Показатели по этапам"`); точка: `aria-label`/`title` «Миттельшпиль: 65,5%, 20 ходов» (ru-RU); `Club.jsx:161,174`: у `<progress>` aria-label; `OpeningStats.jsx:108-116`: у section только `aria-label`, у `ul` — только `aria-label` «Статистика по семействам дебютов». |
| ⚪ 6 | `dist` отстаёт от исходника | **закрыто** | `dist/index.html` → `index-Blcv5Jq6.css`/`index-2qfMVYIs.js` (20:01:54), все изменённые исходники старше (последний 20:01:30), 8005 раздаёт эти же хеши; `pageerror=[]` в обеих темах. |

### Новые находки и остаточные наблюдения повторной проверки

#### 🟡 14. Новая регрессия тёмной темы: подпись уровня в «Навыках по темам» стала тёмной на тёмном (3.16:1)

`frontend/src/components/ProgressWidget.css:316` (`.progress-topic small { color: #526b61; ... }`), `frontend/src/components/UserProfilePage.css:611-635` (в тёмном `:is(...)` есть только `.progress-topic > small` — прямой потомок).

Новое правило `.progress-topic small` ловит и вложенный `<small class="skill-tag" data-level="insufficient|medium">` внутри `.progress-topic__name` (`ProgressWidget.jsx:218-220`), а тёмный override его не перекрывает, потому что селектор `> small` не совпадает с вложенным элементом. В тёмной теме такой `.skill-tag` получает `rgb(82,107,97)` на фоне карточки `#09171a` — **3.16:1** (было 6.44–6.91:1); на `desktop-dark-progress-rich.png` «Мало данных · 8» под «Тактика» почти не читается, тогда как «Слабая · 5» (data-level=weak) отрабатывает через `--skill-down`.

Предложение: сузить новое правило до прямого потомка (`.progress-topic > small { color: #526b61 }`) или добавить `.progress-topic .skill-tag` (или `.progress-topic small`) в тёмный список с `color: var(--profile-muted)`, сохранив приоритет правил `[data-level="strong"/"weak"]`; проверить в тёмной теме на теме со `strength_level: "insufficient"`/`"medium"` (контраст ≥4.5:1).

#### ⚪ 7. Шапка всё ещё переполняется на 821–~1180px (остаток 🟡 2, было и до правки)

`frontend/src/home.css:325-362` (компактная шапка только 641–820px), базовые `.top-bar`/`.top-nav` `:1-31`. На 821 — `scrollWidth=1147` при 821; на 900 — 1162/900; на 1024 — 1187/1024; `.user-box` уходит вправо за экран (обрезка имени/монет/темы), как и до исправления. Это не регрессия (на 768 и 641–820 теперь ровно), но для планшетов 821–1180 логично расширить компактный режим или разрешить навигации сжиматься.

#### ⚪ 8. На 320px с 4-значными дневными значениями компактные счётчики ещё перекрываются

`UserRecordsWidget.jsx:52-57`, `UserRecordsWidget.css:154-164,455`: на 320 `colW=15.1`, текст «1,9k» 19.5px → 13 перекрывающихся пар (`sw=294=cw`). На 360/390 (рабочие ширины из постановки) перекрытий 0. Если нужна поддержка 320, можно скрывать часть подписей или уменьшать шрифт счётчика на `max-width: 360px`.

#### ⚪ 9. На мобильном заголовки состояний Opening/Phase крупнее загруженных

`OpeningStats.css:62-65,223-225` и `PhaseAccuracyWidget.css:35-39,321`: на 390 loaded h2 — 20px, loading/error/empty — 24px; на десктопе оба 24px. Мелкое несоответствие, не ломает вёрстку.

### Новый вердикт

**Нужны правки.** Обязательно закрыть новую регрессию **🟡 14** (`ProgressWidget.css:316` + `UserProfilePage.css:611-635` — тёмная подпись `.skill-tag` в «Навыках по темам»). Все остальные пункты первичной проверки закрыты: 🔴 1 и 🟡 1, 3–13 подтверждены в браузере; 🟡 2 закрыт для заявленного 768×1024 (остаётся 821–1180, ⚪ 7); 🟡 13 закрыт на 390/360 (остаётся 320, ⚪ 8). ⚪ 1 оставлен осознанно, ⚪ 2/3 — частично (косметика, ⚪ 9). После исправления 🟡 14 и пересборки `dist` страницу можно мержить; повторная проверка нужна только для этой правки.

---

## Повторная проверка 2 (2026-12-23)

Срез: ветка `feature/branches`, рабочее дерево; `frontend/dist` пересобран в `index-PSrv_7ge.css` / `index-CfUhd7rb.js` (20:12:43), сервер `http://127.0.0.1:8005` раздаёт эти хеши; изменённые исходники (`UserProfilePage.css`, `OpeningStats.css`, `PhaseAccuracyWidget.css`, `UserRecordsWidget.css`) — 20:12:30, то есть старше сборки.

**Как проверялось:** Chromium/Playwright против `http://127.0.0.1:8005` с моками API; обе темы; 1280×900 и 390×844, 360×844, 320×844; темы с пятью уровнями `strength_level` (`insufficient`, `weak`, `average`, `strong`, `very_strong`) и `difficulty`; замеры computed-цветов и контраста для `.progress-topic__name small`/`.skill-tag`; состояния loaded/error/empty для `OpeningStats`/`PhaseAccuracy` на мобильном; большие дневные значения активности на 320/360; повторный прогон матрицы ширин и полных страниц. Скриншоты обновлены: `recheck2-progress-rich-{dark,light}.png`, `recheck2-records-huge-{320,360}.png`, `desktop-{dark,light}-progress-rich.png`, `desktop-{dark,light}-fullpage.png`, `mobile-{dark,light}-full.png`, секции `desktop/mobile-*`.

### Статусы

| Находка | Статус | Что проверено |
|---|---|---|
| 🟡 14. Подпись уровня темы в тёмной теме | **закрыто** | `UserProfilePage.css:622` (`.progress-topic small` добавлен в тёмный `:is(...)` вторичного текста). В тёмной теме `.progress-topic__name small`: `insufficient`/`average` — `rgba(246,244,239,.62)` на `#09171a` = **6.91:1** (было 3.16:1); `weak` — `rgb(255,173,149)`; `strong`/`very_strong` — `rgb(147,232,192)` (цветовые акценты `data-level` не перебиты). В светлой теме: `#20332d` для insufficient/average, `#a34228` weak, `#146d4c` strong; всё ≥4.5:1. Плашка `ур. 2/3` в тёмной — `rgb(155,208,166)` на `rgba(102,180,128,.16)` (**7.99:1**). Визуально «Мало данных · 8» и «Средняя · 8» снова светлые, «Слабая» — красная, «Сильная» — мятная (`recheck2-progress-rich-dark.png`). |
| ⚪ 8. Счётчики графика на 320px | **закрыто** | `UserRecordsWidget.css:467-469`: при `max-width: 360px` счётчик 8px. На 320 и 360 с дневным итогом 1887 («1,9k»): ширина текста 14.6px при колонке 15.1/18px, `overlaps=0`; `scrollWidth === clientWidth` у карточки (`recheck2-records-huge-320.png`, `recheck2-records-huge-360.png`). |
| ⚪ 9. Заголовки состояний на мобильном | **закрыто** | `OpeningStats.css:223-226`, `PhaseAccuracyWidget.css:321-323`: на 390 и в обеих темах loaded, loading, error и empty — **20px** (совпадает); на десктопе по-прежнему 24px. |
| ⚪ 2 (остаток) | **закрыто по заголовкам; скелетон — осознанно** | Кегль состояний выровнен; высота скелетона `ProfileStatistics` не менялась по решению developer. |
| ⚪ 3 (остаток) | **не менялось (некритично)** | H2 «Активность и серии» остаётся 22px против 24px у соседних секций; padding `22px 24px 17px` у phase/opening. |
| ⚪ 7 (остаток) | **не менялось (вне исходного условия)** | Шапка на 821–~1180px по-прежнему шире вьюпорта (правка 🟡 2 ограничена 641–820px); на 768/1280 и мобильных переполнения нет. |

**Регрессии:** новых визуальных регрессий не найдено. Матрица ширин 1280/1100/1024/960/950/900/768/390/360 — без горизонтального переполнения и пересечений ячеек; на 1280×900 `docScroll=1280`, `pageScroll=1280=client`; `pageerror=[]` в обеих темах; контраст и цвета `data-level` проверены для всех пяти уровней; мобильные заголовки и счётчики не ломают вёрстку.

### Новый вердикт

**Можно мержить.** 🟡 14 закрыт и подтверждён в Chromium; 🔴 1 и все 🟡 1–13 закрыты (🟡 2 — для заявленного 768×1024, 🟡 13 — на 390/360), ⚪ 4–6, 8, 9 закрыты, ⚪ 1 оставлен осознанно, ⚪ 2/3 — необязательные остатки, ⚪ 7 (шапка 821–~1180) — существовавшее до правки ограничение вне заявленных ширин. `dist` соответствует исходникам, новых регрессий нет. По данным задачи `npm test` — 136 pass, профильные Playwright-спеки — 86 pass (в рамках design-review не перезапускались; проверка выполнена собственными сценариями в Chromium).
