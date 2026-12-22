# Ревью: «Квесты дня 2.0»

## Контекст

Задача: у квестов дня появились разные награды, выдача награды переехала на
отдельный идемпотентный `POST /api/quests/claim`, а блок квестов на `/rewards`
переработан (карточки, иконки, прогресс, кнопка «Забрать», недельная секция).

Ревьюировались только изменения этой задачи (остальные незакоммиченные правки
рабочей копии — достижения, лидерборд, разбор дебютов, часы — не смотрел):

- `backend/services/quests.py` — таблица квестов с `reward`, `description`,
  `period`, `claimed`; `quest_reason`, `quest_claim_ref`, `QUEST_REASONS`,
  `ALL_QUEST_CODES`, `build_quests(..., claimed_codes=...)`;
- `backend/api_gateway/routes/quests.py` — вынесены `_collect_stats` и
  `_claimed_codes`; `GET /today` с новыми полями; новый `POST /claim`;
- `backend/services/gigacoin_service.py` — `_earned_between` исключает
  `QUEST_REASONS` + импорт;
- `backend/services/gigacoin_labels.py` — 4 заголовка `quest_*`;
- `tests/services/test_quests.py`, `tests/routes/test_quests.py` (новый),
  `tests/test_gigacoin_economy.py` — тесты;
- `frontend/src/components/DailyQuests.jsx` / `.css` (переписаны),
  `frontend/src/components/QuestIcon.jsx` (новый), `frontend/src/theme.css`
  (только секция квестов + `.daily-quests__heading h2`),
  `frontend/src/api.js` (только `claimQuestReward`).

## Вердикт

**Можно мержить** (по итогам повторной проверки; первичный вердикт был
«нужны правки»). Блокирующих (🔴) находок нет ни в первой, ни во второй
итерации: логика идемпотентности, расчёт `claimed` и исключение наград из
дневного лимита корректны. Значимые пункты (🟡1-🟡5, ⚪1-7, 9, 10, 13)
закрыты правками; открытыми остались только мелочи (⚪8, ⚪11, ⚪12 и три
новых ⚪️) и сознательно отложенный 🟡6. Подробности —
в разделе [«Повторная проверка»](#повторная-проверка-после-правок) в конце отчёта.

Проверено запуском (первая итерация, до правок — актуальные прогоны см. в
«Повторной проверке»):

- `.venv/bin/python -m pytest tests/services/test_quests.py tests/routes/test_quests.py tests/test_gigacoin_economy.py -q -o addopts=""` — 24 passed;
- `.venv/bin/python -m pytest tests/services tests/routes/test_gigacoin_history.py tests/routes/test_gigacoin_shop.py tests/routes/test_achievements.py -q -o addopts=""` — 178 passed;
- `cd frontend && npm test` — 97/97;
- `cd frontend && npx vite build --outDir /tmp/opencode/dq-build` — собирается,
  хеши ассетов (`index-B4SdXAKZ.js`, `index-CdlKLjXZ.css`) совпадают с уже
  лежащими в рабочем дереве `frontend/dist` (то есть dist пересобран
  согласованно).

## Находки

### 🟡 1. Фронт игнорирует `already_claimed`: кнопка «Забрать» остаётся навсегда

`frontend/src/components/DailyQuests.jsx:165`:

```js
quest.code === code && result?.claimed
  ? { ...quest, claimed: true }
  : quest,
```

Сервер на повторный claim отвечает `200 {claimed: false, already_claimed: true,
amount: 0, gigacoins_earned: 0}` (`backend/api_gateway/routes/quests.py:200-209`).
В этом случае `result.claimed` — `false`, поэтому состояние карточки не
меняется вовсе: `claimed` остаётся `false`, кнопка «Забрать +N» никуда не
девается, тоста нет (`announceGigacoinReward` при `amount === 0` молчит,
`frontend/src/api.js:41`), ошибка не показывается. Клик выглядит как «ничего
не произошло», и так до перезагрузки страницы.

Сценарий реальный: страница `/rewards` открыта в двух вкладках/на двух
устройствах, либо карточка была отрисована до того, как награду забрали в
другом месте (компонент не перезапрашивает `/today` после claim).

Почему важно: единственная видимая реакция на важное действие — тишина, а
кнопка, которая всегда возвращает 0 монет, выглядит как баг начисления.

Предлагаю:
`quest.code === code && (result?.claimed || result?.already_claimed)` — и
заодно перезагружать `/today` (`load()`) после успешного claim, чтобы взять
состояние с сервера, а не достраивать его локально.

### 🟡 2. Поле `claimed` в ответах `GET /today` и `POST /claim` означает разное

- `GET /today`: `claimed: true` — «награда за период уже получена»
  (`backend/services/quests.py:106`);
- `POST /claim`: `claimed` — «начислено именно этим запросом», а
  «уже было получено» лежит в `already_claimed`
  (`backend/api_gateway/routes/quests.py:203`, `:244-245`).

Одно и то же имя в одном API-контракте означает противоположные вещи:
`claimed: false` в POST не значит «не забрано». Именно на этом спотыкается
фронт (находка 1).

Плюс ветки ответа несимметричны: в раннем возврате (строка 200-209) нет
`streak_bonus`, тогда как в успешной ветке он есть (строка 247). Потребитель,
читающий `body.streak_bonus`, получит `undefined` на повторном claim.

Предлагаю: назвать поле в POST `credited` (или наоборот — в POST считать
`claimed` = «получено всего» и добавить `credited_now`), и в обеих ветках
возвращать один и тот же набор ключей (`streak_bonus: 0` в раннем возврате).
Контракт лучше зафиксировать хотя бы тестом на набор ключей.

### 🟡 3. `credited` определяется повторным SELECT из журнала — неявная связка с `award_gigacoins`

`backend/api_gateway/routes/quests.py:227-238`: после `award_gigacoins(...)`
роут заново читает `GigacoinEvent.amount` по `(user_id, reason, ref)` и по
нему решает `claimed` / `already_claimed` / `streak_bonus`, потому что
`award_gigacoins` возвращает `credited + streak_bonus` одним числом
(`backend/services/gigacoin_service.py:288`).

Сейчас это работает: если запись уже есть, `_record_activity_day` внутри
`award_gigacoins` тоже ничего не пишет (её `activity_day` создаётся в той же
транзакции, что и событие квеста), поэтому `is_new_activity_day == False`,
streak-бонуса нет и `total_earned == 0`. То есть ветка `total_earned > 0 при
existing is not None` сегодня недостижима. Но связка неявная: если
`_record_activity_day`/порядок проверок в `award_gigacoins` поменяют, роут
начнёт возвращать `claimed: true, already_claimed: false` (и `amount: 2`) на
запрос, который ничего не начислил — просто потому, что повторно прочитанная
сумма старой записи > 0.

Второй край того же решения — фильтр `GigacoinEvent.amount > 0` в
`_claimed_codes` (`routes/quests.py:137`). `award_gigacoins` при
`existing is None` пишет запись даже с `amount = 0`
(`gigacoin_service.py:273-274`), а повторную выдачу блокирует по факту
существования строки. Если награда когда-нибудь станет 0 (или её урежет
какой-то лимит), получим «залипание»: `GET /today` вечно отдаёт
`claimed: false`, а `POST /claim` вечно отвечает `already_claimed`, монеты не
начисляются никогда.

Предлагаю: либо заставить `award_gigacoins` возвращать разбивку
(`credited`, `streak_bonus`) или отдельный флаг «создано сейчас», либо в роуте
проверять существование записи до вызова, а не перечитывать сумму. В
`_claimed_codes` убрать `amount > 0` (фильтра по `reason` уже достаточно).

### 🟡 4. Тесты: гонка, недельная награда «на следующий день», чистота GET

Покрытие в целом хорошее (404, 409, однократность, недельный квест, формат,
`claimed_codes`, `quest_claim_ref`, лимит), но не хватает:

- **гонки двух одновременных claim** — заявленный в комментарии
  (`routes/quests.py:225-226`) механизм нигде не проверяется; тест
  последовательный;
- **недельной награды при смене дня внутри той же ISO-недели** — интеграционно
  проверяется только повторный claim в тот же день; свойство «один ref на
  неделю» есть только в юнит-тесте `quest_claim_ref`
  (`tests/services/test_quests.py:157-168`). Подмену «сегодня» в тесте
  сделать легко (монkeypatch `local_today`), и это самый ценный инвариант
  фичи;
- **отсутствия побочных записей у `GET /today`** — в докстринге роута
  заявлено, а теста нет (достаточно посчитать `GigacoinEvent` до/после);
- **claim при исчерпанном дневном лимите на уровне роута** — что награда
  всё равно приходит полностью (`exempt_daily_cap`), проверено только в
  сервисе;
- **409 при незавершённом квесте не оставляет следов** — сейчас проверяется
  косвенно (`claimed is False`), но не отсутствие события в журнале.

### 🟡 5. Хелперы квестов на фронте не вынесены в модель и не покрыты тестами

`questReward` (fallback по `reward_hint`, `DailyQuests.jsx:31-36`),
`isWeeklyQuest` (`:38-40`), разбиение на дневные/недельные, вычисление
`percent` — вся эта логика живёт внутри JSX. В проекте уже есть практика
выносить чистые функции в отдельные модели и гонять их `node --test`
(`frontend/src/leaderboardModel.js`, `frontend/src/clockModel.js` +
`frontend/tests/*.test.js`). Из-за этого баг из находки 1 и fallback для
старого бэкенда не пойманы ни одним тестом.

Предлагаю: `frontend/src/questModel.js` (`questReward`, `isWeeklyQuest`,
`applyClaimResult(quests, code, result)`), 5-6 тестов в `frontend/tests/` — и
баг 1 закрывается тестом на `already_claimed`.

### 🟡 6. Серия и «дни активности» квеста считаются по датам в UTC, а не по местному дню

Предсуществующее, но теперь от него зависит выдача +10 монет за
`active_week`:

- квесты берут `today` из `local_today()` — Europe/Moscow
  (`routes/quests.py:165,193`);
- строки `UserActivityDay` пишет `record_user_visit` через
  `select(func.current_date())` (`backend/services/user_activity.py:27`), а
  зона сессии БД по умолчанию `UTC`
  (`backend/config/settings.py:117`, `_connect_args` в `backend/db/session.py`).

Значит визит в 00:00–03:00 по Москве засчитывается предыдущим днём, и
`activity_days`/`streak` в `/today` могут не совпасть с реальным локальным
днём: в 7-дневном окне появятся «дырка» или лишний день, а с ними — то
`6/7` вместо `7/7`, то преждевременная доступность недельного квеста. То же
касается `streak` на UI (бейдж «Серия дней»).

Предлагаю: писать `activity_date` тем же `local_today()` (или
`current_date AT TIME ZONE` от локальной зоны), а не «сырым» `current_date()`.
Проверять это отдельным тестом с подменённой датой.

## ⚪️ Мелочи

1. **Доступность, награда.** `DailyQuests.jsx:77-83` — `aria-label` на
   generic-`span`. У generic-роли `aria-label` запрещён, часть скринридеров
   его проигнорирует и прочитает просто «+2». Надёжнее визуально скрытый
   текст («Награда: 2 GigaCoin») или `role="text"`.
2. **Доступность, заголовки.** Дневные квесты идут сразу `h4`
   (`DailyQuests.jsx:70`) под `h2` из шапки: пропущен уровень `h3` (он есть
   только у недельной секции, `:246`). Либо `h3` для всех, либо явный
   заголовок секции у дневных.
3. **Фокус после claim.** Кнопка заменяется на `span.quest-card__claimed`
   (`:96-101`) — фокус теряется и падает на `body`. Стоит оставить фокус в
   карточке (`tabIndex={-1}` + `ref.focus()`), иначе клавиатурный пользователь
   «вылетает» из списка.
4. **Одна строка `claiming` на все карточки.** `:132`, `:174` — при быстром
   клике по двум квестам первый ответ делает `setClaiming("")` и
   разблокирует вторую кнопку, пока её запрос ещё в полёте. Данные не
   пострадают (бэкенд идемпотентен, `setData` функциональный), но состояние
   «Забираем…» мигает. Достаточно `Set`/счётчика или `claiming !== ""`.
5. **`questReward` fallback = 2** (`:35`) — магическое число. Для старого
   бэкенда оно совпадает со старым `reward_hint`, но кнопка «Забрать» на
   старом бэкенде всё равно получит `405 Method Not Allowed` и покажет
   английское «Method Not Allowed» в русском интерфейсе. Если совместимость
   со старым бэкендом важна — прятать кнопку, когда в ответе нет поля
   `reward` (или хотя бы маппить 404/405 в понятный текст).
6. **`load()` без отмены и без сброса `loading`.** `:135-149` — нет
   cancelled-флага (в `Achievements.jsx` он есть), `loading` не поднимается
   обратно при повторной загрузке (а она, судя по находке 1, понадобится).
   `claimError` не сбрасывается при `load()`, и ошибка claim показывается
   общей строкой без привязки к квесту.
7. **Подпись про недельный квест.** `:192-197` — «Выполнено X из 4 · новые
   появятся завтра» считает и недельный квест, который завтра не обновится.
   Мелочь, но текст вводит в заблуждение.
8. **`claimed: true` при `done: false` у недельного квеста.** После получения
   награды в середине ISO-недели окно последних 7 дней может «съехать» на 6
   дней — `GET /today` отдаст `done: false, claimed: true`, и карточка
   покажет «Забрано» на незавершённом квесте (`DailyQuests.jsx:96-101`).
   Семантически верно (награда за неделю получена), но стоит подтвердить, что
   такой вид ожидаем; при желании — показывать «Награда за неделю получена».
9. **`QuestClaimRequest.code`.** `routes/quests.py:37-38` — `str` без
   `max_length`; `str(payload.code or "")` (строка 189) избыточно, поскольку
   `code: str` обязательное и `null`/не-строка отвалятся с 422 раньше. Не
   баг, просто шум.
10. **Тест экономики хардкодит строку причины.**
    `tests/test_gigacoin_economy.py:176` — `"quest_active_week"` строкой, хотя
    есть `quest_reason("active_week")`. При переименовании причины тест упадёт
    не с понятной ошибкой; лучше импортировать функцию.
11. **`test_weekly_quest_reward_credits_once`** (`tests/routes/test_quests.py:175-191`)
    не проверяет `streak`/`gigacoins_earned`/`streak_bonus` и то, что баланс
    вырос ровно на 10 с учётом возможного бонуса серии.
12. **Новые файлы не в индексе.** `frontend/src/components/QuestIcon.jsx` и
    `tests/routes/test_quests.py` — untracked (`??`); не забыть `git add`,
    иначе фича приедет без иконок и роутовых тестов.
13. **Комментарий про гонку** (`routes/quests.py:225-226`) обещает, что
    «проигравший получает `total_earned == 0`». На PostgreSQL это так
    (`select ... for update` сериализует), но на SQLite (локальная разработка)
    `FOR UPDATE` — no-op, и проигравший получит `IntegrityError` → 500, а не
    `0`. Поведение не новое (так работает весь `award_gigacoins`), но
    формулировка в комментарии верна только для Postgres.

## Проверено, претензий нет

- **Идемпотентность и гонки.** Уникальный индекс
  `uq_gigacoin_event_user_reason_ref` (`backend/models/gigacoin_event.py:12-14`)
  + блокировка строки пользователя `select(User.id).with_for_update()` в
  `award_gigacoins` (`gigacoin_service.py:246`). Проигравший запрос после
  снятия блокировки видит `existing is not None` → `credited = 0`,
  `_record_activity_day` тоже уже отработал → streak-бонуса нет →
  `total_earned == 0` → `credited = 0`, `already_claimed = true`, монеты не
  начисляются. Повторный монетный дубль невозможен даже без предпроверки
  (`quest["claimed"]` до блокировки) — она лишь ускоряет ответ.
- **Недельный квест не выдаётся ежедневно.** `quest_claim_ref` для
  `active_week` возвращает `YYYY-Www` по `date.isocalendar()`
  (`services/quests.py:78-80`), у дневных — `today.isoformat()`. Строки
  разного формата не пересекаются (`2026-12-21` vs `2026-W52`), переход через
  границу года/ISO-недели учтён (`isocalendar` берёт ISO-год, а не
  календарный). `_claimed_codes` строит `ref`-ы тем же `quest_claim_ref` и тем
  же `today`, что и `claim`, и сверяет `ref == ref_by_code[code]`, поэтому
  `claimed` в `GET /today` корректен и между днями, и при старых записях за
  прошлые периоды. Колонки: `reason` 32 символа (`quest_solve_puzzles` — 19),
  `ref` 128 — влезает.
- **Награды квестов и дневной лимит.** `_earned_between` исключает
  `QUEST_REASONS` (`gigacoin_service.py:148`), `QUEST_REASONS` совпадает с
  причинами, которые пишет claim (`quest_reason`), импорт без цикла
  (`services/quests.py` — только stdlib). `exempt_daily_cap=True` в роуте
  обходит лимит, а исключение из `_earned_between` не даёт квестам уменьшать
  остаток обычных наград. Новый тест `test_quest_rewards_do_not_consume_daily_cap`
  реально ловит регрессию: без правки `training_first` получил бы 40 вместо 50.
  Streak-бонус (`active_streak`) и `activity_day` не затронуты — `amount = 0`
  у `activity_day` отсекается условием `amount > 0`, `active_streak` и раньше
  был в `not_in`.
- **`GET /today` без побочных эффектов.** Только `SELECT`-ы (`_collect_stats`,
  `_claimed_codes`), `award_gigacoins` не вызывается, `commit` нет.
- **Обратная совместимость `/today`.** `date`, `quests`, `streak` остались,
  у квестов сохранён `reward_hint` (`+{reward} GigaCoin`), поля добавлены
  сверх прежних; `title` поменялись текстом (`Решить пазлы` →
  `Решить 3 пазла без подсказок`), но фронт всегда предпочитает серверный
  `title`.
- **Валидация и безопасность.** Код сверяется с фиксированным
  `ALL_QUEST_CODES` → 404 для прочего; `user_id` берётся только из
  `Depends(get_current_user)`, клиент не может ни выбрать чужого
  пользователя, ни подменить период (`ref` не содержит пользовательского
  ввода). Невыполненный квест — 409, `next(...)` по валидированному коду
  безопасен. Формат ошибок — `HTTPException` → `{"detail": ...}`, как в
  проекте. На месте и `# noqa: E712` там, где сравнивается с `True`/`False`.
- **`claimed` зависит от факта выполнения.** Награду за `active_week` нельзя
  забрать, не имея 7 `UserActivityDay`: строки в эту таблицу пишет только
  `record_user_visit` с серверной датой, клиент дату не присылает.
- **Метки журнала.** Все 4 причины `quest_*` покрыты в
  `gigacoin_labels.REASON_TITLES`, поэтому `/api/gigacoins/history` покажет
  русские заголовки, а не сырые `reason`.
- **Фронт: баланс и событие.** `claimQuestReward` (`api.js:424-429`) после
  POST шлёт `sfedu-gigacoins-earned`, `app.jsx:421-437` обновляет
  `user.gigacoins` и показывает тост; `gigacoins_balance` берётся из ответа
  сервера (после мутации `user` в `award_gigacoins`), `gigacoins_earned`
  включает streak-бонус, поэтому тост «+12» при квесте +2 и бонусе +10
  согласован с балансом. При `amount === 0` событие не шлётся.
- **Фронт: ререндеры и утечки.** `QuestCard` объявлен на уровне модуля
  (не пересоздаётся), `handleClaim`/`load` — стабильные `useCallback`,
  `quests` — `useMemo`, обновление `setData` функциональное (не теряет
  соседние изменения). Компонент не заводит слушателей и таймеров, так что
  утечек нет; `load()` без отмены — см. ⚪️ 6.
- **Состояния loading/error.** `loading` стартует `true` и снимается в
  `finally`; при ошибке показывается `role="alert"`, «Квесты недоступны»
  при этом не дублируется (`!error`); ошибка claim выводится отдельной
  строкой с `role="alert"`.
- **Доступность в целом.** `aria-labelledby` на секции, `progressbar` с
  `aria-valuemin/max/now` и `aria-label` («5 из 7»), `aria-hidden` на
  декоративных иконках, `:focus-visible` у кнопки, `prefers-reduced-motion`
  отключает переходы (`DailyQuests.css:405-411`).
- **Темы и CSS.** Все 22 переменные `--dq-*` из `DailyQuests.css:7-28`
  переопределены в тёмной теме (`theme.css:2918-2941`), все использованные
  `--sf-*` определены в `theme.css`. Старых правил для `.daily-quests*` в
  других файлах не осталось (grep по `frontend/src/**/*.css` чистый),
  переименование `.daily-quests__header h2` → `.daily-quests__heading h2`
  согласовано с новой разметкой.
- **Импорты/чистота.** `routes/quests.py`: `UTC`, `datetime`, `time`,
  `timedelta`, `LOCAL_TZ`, `GigacoinEvent`, `User` — все используются;
  `func`, `select` тоже. `_collect_stats` — точный рефакторинг прежнего тела
  `get_quests_today`, поведение `streak` не изменилось (условие «сегодня есть
  в наборе дат» и цикл вниз по дням эквивалентны старой сортировке).

## Что осталось непроверенным

- Живое поведение в браузере: вид карточек, тёмная и светлая тема,
  мобильная раскладка, тост награды, потеря фокуса после claim
  (Playwright e2e не запускал).
- Реальная гонка двух `POST /claim` на PostgreSQL: разбирал по коду
  (`FOR UPDATE` + уникальный индекс), тестом не воспроизводил; путь на SQLite
  (где `FOR UPDATE` — no-op) не проверял.
- Поведение при `TIMEZONE != Europe/Moscow` (`local_today()` vs захардкоженный
  `MOSCOW_TZ` в `gigacoin_service`): границы «дня» у квестов и у дневного
  лимита разойдутся, на награды это не влияет (лимит обойдён), но
  `activity_day`/cap-день будут считаться по другой зоне.
- Скринридер-поведение новых карточек (в частности sr-only «GigaCoin» рядом
  с `+N` и `role="alert"` с кнопкой — см. «Повторная проверка»).

---

## Повторная проверка (после правок)

Проверено по актуальному рабочему дереву. Запуски:

- `.venv/bin/python -m pytest tests/services/test_quests.py tests/routes/test_quests.py tests/test_gigacoin_economy.py -q -o addopts=""` — **27 passed**;
- `cd frontend && npm test` — **106/106** (добавились 6 тестов `questModel`);
- `cd frontend && npx vite build --outDir /tmp/opencode/dq-build2` — собирается;
  хеши `index-D6JRubER.js` / `index-CufWGW1h.css` совпадают с
  `frontend/dist` (dist пересобран под правки).

### Закрыто

1. ✅ **🟡1 (`already_claimed` на фронте).** Логика вынесена в
   `frontend/src/questModel.js`: `claimReceived(result)` = `result?.claimed ||
   result?.credited || result?.already_claimed` (`:68-70`),
   `applyClaimResult` (`:72-85`) переводит карточку в «Забрано» в обеих ветках,
   не мутирует исходный массив и не трогает карточку при неуспешном ответе.
   Покрыто `frontend/tests/questModel.test.js:80-124`.
2. ✅ **🟡2 (контракт `claimed`/`streak_bonus`).**
   `backend/api_gateway/routes/quests.py`: `claimed` в обеих ветках означает
   «награда за период получена» (как в `GET /today`), `credited` — «начислено
   этим запросом»; в раннем возврате добавлены `credited: false` и
   `streak_bonus: 0` (`:202-214`), в успешной ветке `claimed: true`,
   `credited: credited > 0` (`:248-259`). Набор ключей одинаков — проверено
   тестом `set(body) == set(again)` (`tests/routes/test_quests.py:179`).
   Семантика зафиксирована в докстринге (`:184-190`) и в комментарии
   `questModel.js:66-67`.
3. ✅/⚪️ **🟡3 (`credited` через повторный SELECT).** Фильтр `amount > 0`
   из `_claimed_codes` убран (`routes/quests.py:132-138`), так что «залипание»
   `claimed: false` на нулевой записи журнала невозможно — факт существования
   строки и признак «получено» теперь совпадают. Повторное чтение суммы
   осталось, но объяснено комментарием (`:230-233`); edge-ветка
   (`total_earned > 0` при уже существующей записи) недостижима: запись квеста
   создаётся в одной транзакции с `activity_day` того же дня, значит при
   `existing is not None` `is_new_activity_day == False`, streak-бонуса нет и
   `total_earned == 0`. Остаточный ⚪️: связка всё ещё неявная — надёжнее
   возвращать из `award_gigacoins` разбивку `(credited, streak_bonus)`.
4. ✅/⚪️ **🟡4 (тесты).** Добавлены:
   `test_today_does_not_write_to_gigacoin_journal` (`tests/routes/test_quests.py:141`),
   проверка 0 событий `quest_%` при 409 (`:198-203`),
   `test_claim_works_when_daily_cap_is_exhausted` (`:216`),
   `test_weekly_reward_is_not_credited_twice_within_iso_week` (`:263`, monkeypatch
   `quests_route.local_today` на среду/четверг одной ISO-недели: `done: true`,
   `claimed: true` в `GET`, `credited: false`, ровно 1 событие), симметрия
   ключей ответа (`:179`). Осталось ⚪️: теста на реальную гонку двух
   одновременных claim нет; на SQLite (где `FOR UPDATE` — no-op) он
   бессмысленен, на PostgreSQL нужен отдельный интеграционный стенд.
5. ✅ **🟡5 (тестируемость фронта).** `frontend/src/questModel.js` (title,
   icon, reward, progress, weekly, split, claimReceived, applyClaimResult) +
   `frontend/tests/questModel.test.js` — 6 тестов, включая fallback на
   `reward_hint` и устойчивость к прежнему контракту (`claimed: false,
   already_claimed: true`).
6. ❌ **🟡6 (даты `UserActivityDay` в UTC) — сознательно отложено.**
   Согласен с аргументом: `func.current_date()` в той же UTC-зоне использует
   дневной лимит пробных задач в `learning.py`, починка должна быть общей и
   отдельной задачей. Риск при этом остаётся: около полуночи по Москве
   `activity_days` в `/today` может «съехать» на день, и тогда недельный квест
   на день раньше станет `done` или наоборот — не доберёт 7/7.

### ⚪️ Мелочи: статус

1. ✅ **sr-only вместо `aria-label`.** `DailyQuests.jsx:61-65` — чип награды
   теперь читается как «+2 GigaCoin» за счёт
   `<span className="quest-card__sr-only"> GigaCoin</span>`
   (`DailyQuests.css:313-323`), иконка по-прежнему `aria-hidden` внутри
   `QuestIcon`. Заодно `aria-hidden` на счётчике `2/3` (`:106`) — прогресс
   озвучивается через `aria-label` прогрессбара, дубля нет.
2. ✅ **Уровни заголовков.** Дневные карточки — `h3` (`titleAs="h3"`,
   `:234`), в недельной секции есть `h3` «Недельный квест» (`:245-249`) и
   карточка `h4` (`titleAs="h4"`, `:258`). Разрыв уровня ушёл.
3. ✅/⚪️ **Фокус после claim.** `wasBusyRef` + `useEffect`
   (`:27-34`) переводят фокус на чип «Забрано» (`tabIndex={-1}`, `:82`).
   Остаточный ⚪️: при **ошибке** claim кнопка была `disabled` (её снимают с
   фокуса браузером) и фокус уходит в `body` — можно возвращать фокус на
   кнопку в `catch`; в прежней версии было так же, не регрессия.
4. ✅ **Гонка «Забираем…».** `anyClaiming = Boolean(claiming)` блокирует все
   кнопки на время любого claim (`:21`, `:73`).
5. ✅/⚪️ **Fallback награды.** `questReward` возвращает `0`, если награды нет
   (`questModel.js:31-36`), тогда чип не рисуется и кнопка остаётся «Забрать»
   без суммы (`:60-66`, `:75`). Остаточный ⚪️: на старом бэкенде
   `reward_hint` даст ненулевую награду, кнопка появится, а запрос получит
   405 и покажет английское «Method Not Allowed» — если совместимость со
   старым бэкендом ещё нужна, стоит прятать кнопку при отсутствии `reward`.
6. ✅ **Загрузка и ошибки.** `load()` с `requestIdRef`: отмена устаревших
   ответов, инкремент в cleanup (`:121-147`), `setLoading(true)`,
   сброс `error`/`claimError`, кнопка «Повторить» (`:202-213`).
7. ✅ **Подпись счётчика.** «Дневные квесты: выполнено X из Y» по
   `dailyDone`/`daily.length` (`:178-183`); недельный квест больше не входит в
   счётчик «новые появятся завтра».
8. ⚪️ **Без изменений.** `done: false, claimed: true` у `active_week` в
   середине ISO-недели по-прежнему рисуется как «Забрано» на незавершённом
   квесте (`:68`, `:79-88`). Нужно подтвердить, что вид ожидаемый; иначе —
   отдельный текст «Награда за неделю получена».
9. ✅ **Валидация входа.** `code: str = Field(max_length=64)` (`:38`),
   `code = payload.code.strip()` (`:192`), `or ""`-костыль убран.
10. ✅ **Тест экономики.** `tests/test_gigacoin_economy.py:177` использует
    `quest_reason("active_week")` (импорт `:31`).
11. ⚪️ **Без изменений.** `test_weekly_quest_reward_credits_once` не проверяет
    `gigacoins_earned`/`streak_bonus` (есть только тест на симметрию ключей).
12. ⚪️ **Новые файлы всё ещё untracked** (`git status`):
    `frontend/src/questModel.js`, `frontend/tests/questModel.test.js`,
    `frontend/src/components/QuestIcon.jsx`, `tests/routes/test_quests.py`,
    `docs/reviews/daily-quests.md`, а также новые ассеты
    `frontend/dist/assets/index-D6JRubER.js` / `index-CufWGW1h.css`. Не забыть
    `git add`, иначе фича приедет без модели, иконок и тестов.
13. ✅ **Комментарий про гонку** уточнён: `FOR UPDATE` на PostgreSQL +
    уникальный индекс, у проигравшего `total_earned == 0`
    (`routes/quests.py:230-233`).

### Новые мелочи

- ⚪️ `role="alert"` на контейнере с кнопкой «Повторить»
  (`DailyQuests.jsx:202-213`): алерт-регион обычно не должен содержать
  интерактивные элементы — скринридер объявит контейнер целиком, а кнопка
  внутри `role="alert"` ведёт себя нестабильно. Лучше
  `<p role="alert">{error}</p>` и кнопка рядом.
- ⚪️ `splitQuests` возвращает `total` и `done` (`questModel.js:60-61`), но
  компонент их не использует — поля нужны только тесту.
- ⚪️ `tests/routes/test_quests.py:220-231`: сид «исчерпанного лимита» кладёт
  `GigacoinEvent(training_first, DAILY_CAP)`, но не увеличивает баланс
  `user.gigacoins` — сид полу-консистентный (на проверяемое `+2` не влияет).

### Что осталось непроверенным после правок

- Живой браузер: вид карточек в обеих темах и на мобильном, чип награды с
  sr-only, фокус на «Забрано», тост, кнопка «Повторить» (Playwright e2e не
  запускал).
- Реальная гонка двух `POST /claim` на PostgreSQL — только по коду.
- Поведение при `TIMEZONE != Europe/Moscow`.
- Скринридер-поведение `role="alert"` с кнопкой и sr-only текста награды.

### Итог

Все 🟡1-🟡5 и ⚪1-7, 9, 10, 13 закрыты. 🟡3 снят с оговоркой (осталась
неявная связка повторного SELECT), 🟡4 — без теста на гонку (осознанно),
🟡6 — отложен отдельной задачей. Новых 🟡/🔴 правки не внесли; открытыми
остались ⚪8 (`claimed` при `done: false` у недельного квеста — нужен ответ,
ожидаемый ли вид), ⚪11 (`streak_bonus`/`gigacoins_earned` не в тестах),
⚪12 (файлы не в индексе) и три новых ⚪️ выше.
