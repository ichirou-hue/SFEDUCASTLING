# Подключение модели GigaChess к SFEDUCASTLING

Ветка `dev`, коммит [eb18256f](https://github.com/ichirou-hue/SFEDUCASTLING/commit/eb18256fa7fcee72b9c10d108ba144383c5e0ea2). Проверено 23 декабря 2026 года. Ссылки на код ведут к этой версии репозитория.

[Чат](#chat) · [Объяснение хода](#explain) · [Настройки](#config) · [Локальная проверка](#local) · [Ошибки](#errors) · [Модели и данные в ML](#ml) · [Полные запросы](#wire)

Для подключения к обоим сценариям нужен HTTP-сервис с методом `POST /chat`. FastAPI отправляет ему массив `messages` и параметры генерации. Из ответа читает одну строку по пути `choices[0].message.content`. Адрес сервиса задаётся на бэкенде через `GIGACHESS__BASE_URL`. Веса модели остаются на стороне сервиса.

Самый простой способ увидеть обмен целиком — [запустить локальную заглушку](#local) и сыграть `1. e4 e5`. В чате спросим «Какой ход за белых?», а на доске запросим объяснение `2. Nf3`. Ниже разобраны оба запроса для одной позиции. В [приложении](#wire) лежат их полные тела с инструкциями модели.

| Задача | Что вызывает клиент приложения | Что получает модель |
| --- | --- | --- |
| Задать вопрос | `POST /api/chat/ask` | Два сообщения, `system` и `user`. Позиция и вопрос записаны в тексте |
| Объяснить ход | `POST /api/explain-move` | В первой попытке одно сообщение `user`. Позиция указана в тексте и в `attachments[0]`. Ход, рейтинг и факты о ходе записаны в тексте |
| Показать варианты движков | `POST /api/compare-moves` | Здесь работают Stockfish и Maia3. Запрос к языковой модели появляется на следующем шаге, когда интерфейс запрашивает объяснение |
| Сделать ход за соперника | `POST /api/maia-move` или `POST /api/stockfish-move` | Ход выбирает движок из поля `engine`. GigaChess в этом вызове не участвует |

## Что реализовать на сервере модели

[GigachessClient.chat](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/gigachess.py) убирает завершающий `/` из базового адреса, добавляет `/chat` и делает обычный HTTP POST с `Content-Type: application/json`. Например, для `http://127.0.0.1:9102` итоговый адрес будет `http://127.0.0.1:9102/chat`.

Ниже короткий запрос для проверки самого сервиса. В рабочем запросе на объяснение есть ещё факты о ходе и правила формулировки ответа.

```json
{
  "model": "gigachess",
  "messages": [
    {
      "role": "user",
      "content": "Позиция FEN:\nrnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\nОбъясни ход g1f3.",
      "attachments": ["rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"]
    }
  ],
  "temperature": 0.0,
  "top_p": 1.0,
  "max_tokens": 280,
  "n": 1,
  "repetition_penalty": 1.0
}
```

| Поле | Что передаёт бэкенд |
| --- | --- |
| `model` | Строковый идентификатор, по умолчанию `gigachess`. Имя должно быть известно серверу модели |
| `messages` | Массив сообщений в порядке чтения. Серверу нужно принимать и одно `user`, и пару `system` + `user` |
| `messages[i].content` | Строка с русским текстом и переводами строк |
| `messages[i].attachments` | Необязательный массив с одной строкой FEN. Находится внутри сообщения. В чате и части повторных запросов ключ отсутствует |
| `temperature`, `top_p` | Параметры выбора следующего токена. Первая попытка объяснения использует `temperature=0.0` |
| `max_tokens` | Запрошенный предел длины ответа в токенах. Длина входного текста сюда не входит |
| `n`, `repetition_penalty` | Основной клиент всегда посылает `1` и `1.0` соответственно |

Ответ сервиса — один JSON-объект в UTF-8. Так выглядит подходящий ответ для `g1f3`.

```json
{
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "Белый конь переходит с g1 на f3 ходом буквой «Г». Так белые развивают коня."
      }
    }
  ]
}
```

Клиент вызывает `response.raise_for_status()`, затем `response.json()`. Берёт первый вариант и убирает пробелы по краям. Остальные поля, включая `usage` и `finish_reason`, он игнорирует. Пустая строка, массив фрагментов вместо строки, `{"reply": "..."}`, пустой `choices` и поток SSE приведут к ошибке `GigachessError`. Внешнему сервису не нужно собирать стрелку, рассчитывать оценку или возвращать всю структуру ответа FastAPI.

Основной клиент не добавляет заголовок `Authorization` и не вызывает `/ping`. Если сервис требует авторизацию, её придётся настроить на промежуточном сервере или добавить в клиент. Вставлять ключ в URL нельзя — приложение печатает адрес в журнале.

## Доска и ход в примерах

После `1. e4 e5` очередь белых. На вход объяснения передаём эту позицию и ход коня. Позицию после хода вычислит бэкенд.

| Где используется | Значение |
| --- | --- |
| `fen` до хода | `rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2` |
| `moves` до хода | `["e2e4", "e7e5"]` |
| `move` в формате UCI | `g1f3` |
| Запись для показа игроку, SAN | `Nf3` |
| `fen_after` | `rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2` |

В FEN шесть полей. Первое описывает ряды от восьмого до первого, заглавные буквы обозначают белые фигуры. Дальше идут сторона хода (`w` или `b`), права на рокировку, поле взятия на проходе или `-`, счётчик полуходов и номер полного хода. Одна расстановка без стороны хода и прав на рокировку может дать другой набор легальных ходов.

В UCI пишутся исходная и конечная клетки подряд. Короткая рокировка белых записывается `e1g1`, превращение пешки в ферзя — `e7e8q`. Если взять `fen_after` и ещё раз передать `g1f3`, на `g1` уже пусто и ход отклонят. При сравнении FEN учитывайте, что `chess.Board(...).fen()` по умолчанию оставляет поле взятия на проходе только при наличии легального взятия.

<a id="chat"></a>

## Чат

[ChatPanel.jsx](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/frontend/src/components/ChatPanel.jsx) очищает ввод, определяет приветствие и вызывает [askLLM](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/frontend/src/api.js). Для задач тот же метод использует [PuzzlesPage.jsx](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/frontend/src/components/PuzzlesPage.jsx). Обработчик запроса находится в [routes/chat.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/chat.py), схема `ChatAskRequest` — в [models.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/models.py).

### POST /api/chat/ask

```json
{
  "message": "Какой ход за белых?",
  "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
  "moves": ["e2e4", "e7e5"],
  "is_greeting": false
}
```

| Поле | Тип и значение по умолчанию | Как используется |
| --- | --- | --- |
| `message` | Обязательная строка длиной 1–4000 символов | Вопрос пользователя |
| `fen` | Строка, `""` | Текущая позиция. В этой схеме нет отдельного валидатора FEN. Неразбираемая строка может попасть в текст вопроса |
| `moves` | Массив строк, `[]` | Для текста берутся последние 10 полуходов. Поиск дебюта получает всю присланную историю |
| `is_greeting` | Логическое значение, `false` | При `true` в `user.content` остаётся только `message`. Системная инструкция сохраняется |
| `elo` | Целое число, `1500` | Схема принимает поле, но обработчик чата не подставляет его в запрос. `askLLM` его не отправляет |

Системное сообщение задаёт язык, правила выбора хода и формат показа позиции. Второе сообщение в проверочном запросе получилось таким.

```text
Текущая позиция (FEN): rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2
История ходов: e2e4 e7e5
Дебют: Партия королевской пешки (C20)
Лучший ход Stockfish: Nf3 (g1f3)
Вопрос: Какой ход за белых?
```

При `is_greeting=false` строка с FEN добавляется даже при пустом `fen`. Остальные строки зависят от позиции и вопроса.

* `_mentions_position` ищет в тексте слова о ходе, фигурах и позиции. Если есть подходящая позиция, `_best_move_arrow` запрашивает ход у Stockfish и проверяет его легальность. Тот же ход виден модели в SAN и UCI.
* `_opening_fact` запрашивает название и код ECO у [локальной базы дебютов](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/services/opening_explorer.py). При выходе из книги название может определиться по истории партии.
* Для вопросов с фрагментами `дебют`, `открыт`, `теори` или `начал` сервер дополнительно запрашивает первое книжное продолжение через `explore(..., limit=1, online=False)`. Оно может отличаться от рекомендации Stockfish. Стрелка остаётся привязана к расчёту движка.

### Ответ браузеру

```json
{
  "reply": "Тест чата. Связь с сервером есть.",
  "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
  "arrow": {"uci": "g1f3", "san": "Nf3", "from": "g1", "to": "f3"}
}
```

Здесь фраза пришла от заглушки, ход посчитал Stockfish. При другой версии движка или параметрах поиска ход может измениться.

Модель может попросить показать другую доску. Для этого последней строкой в `content` она добавляет, например, такую запись.

```text
[ДОСКА: rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2]
```

`extract_board_fen` ищет первое совпадение, разбирает FEN через `python-chess` и удаляет распознанную метку из текста. В этом примере доска уже показывает `2. Nf3`, поэтому **стрелка будет за чёрных**. Для изменившейся позиции Stockfish вызывается заново. Неразбираемая метка останется в тексте. Без пригодной метки сервер может показать входную доску, если вопрос относится к позиции и это не приветствие. Оба поля `fen` и `arrow` могут быть `null`.

История переписки хранится в `chat_messages`. Бэкенд сохраняет очищенные тексты вопроса и ответа, у гостя `user_id` пустой. В следующий вызов модели предыдущие реплики автоматически не попадают. `moves` описывает ходы партии. Для чтения собственной переписки есть `GET /api/chat/messages?after=0` и `GET /api/chat/messages/count`. Метод `POST /api/chat/ingest` сохраняет реплику от имени пользователя без генерации. Эти три операции требуют входа в аккаунт.

<a id="explain"></a>

## Объяснение хода

В [Chessboard.jsx](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/frontend/src/components/Chessboard.jsx) кнопка «Лучший ход» запускает два последовательных запроса. Сначала `fetchCompareMoves` передаёт `fen`, `elo`, историю UCI и `game_uid` в [/api/compare-moves](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/game.py). Бэкенд получает варианты Stockfish и Maia3. Для авторизованного игрока с `game_uid` здесь же учитывается подсказка. Затем `fetchExplainMove` берёт исходную позицию, ход Stockfish из ответа и рейтинг. Если объяснение не пришло, интерфейс оставляет сравнение движков.

### POST /api/explain-move

```json
{
  "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
  "move": "g1f3",
  "elo": 1500
}
```

| Поле | Проверка в [ExplainMoveRequest](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/models.py) | Дальнейшее использование |
| --- | --- | --- |
| `fen` | Обязательная строка, которую может разобрать `chess.Board` | Позиция **до** хода. Отдельной проверки `board.is_valid()` в схеме нет |
| `move` | Обязательная непустая строка. Пробелы по краям удаляются | Сервис разбирает UCI и проверяет ход в `board.legal_moves` |
| `elo` | Целое число от 0 до 3000 включительно, по умолчанию 1500 | Указан в тексте задания для модели и передан Maia3 |
| `moves` | Массив строк, по умолчанию `[]`. Удаляются пустые строки и пробелы по краям | История UCI до `fen` для Maia3. Текущий `fetchExplainMove` поле пропускает. При прямом запросе здесь можно передать `["e2e4", "e7e5"]` |

[Маршрут](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/explanation.py) передаёт `move` как `played_move` в [explain_move](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/service.py). Файл [chess_explainer.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/chess_explainer.py) сохранили для старых импортов. Реализация находится в каталоге `backend/llm/explainer/`.

### Как сервер готовит факты

1. Сервис разбирает доску и ход. [stockfish.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/stockfish.py) запрашивает пять лучших продолжений, при отсутствии пригодного результата пробует `get_best_move()`. Если движок недоступен, обработка заканчивается с `ok=false` до обращения к модели.
2. Объясняется переданный `move`. При новом поиске Stockfish может выбрать другой ход. Это не меняет ход, который игрок уже увидел на доске. Внутреннюю функцию можно вызвать без хода, тогда она возьмёт лучший найденный. Через HTTP отсутствие `move` даст 422.
3. Сервис делает ход на копии доски. [move_facts.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/move_facts.py) описывает сам ход, [position_facts.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/position_facts.py) сравнивает позиции, [derived_facts.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/derived_facts.py) вычисляет дополнительные признаки. Maia3 отдельно предлагает ход для сравнения. Если Maia3 недоступна, объяснение продолжается.
4. [grounding.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/grounding.py) выбирает до пяти фактов и определяет, какие поля, фигуры и события допустимо упоминать. [prompts.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/prompts.py) помещает выбранные фразы в одно сообщение `user`. Полные словари анализа, историю партии и весь список вариантов Stockfish модель не получает.
5. [validation.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/validation.py) проверяет ответ. Если он не подходит, [repair.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/repair.py) готовит следующее задание. На случай отказа уже есть текст, собранный [deterministic.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/deterministic.py) из фактов о ходе.

Вот начало `messages[0].content` для нашей позиции. Дальше идут требования к русскому тексту и точности описания.

```text
Позиция FEN:
rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2

Объясни ход Stockfish g1f3 как шахматный тренер для игрока рейтинга около 1500 Elo.

Проверенные факты:
- Конь белых идёт с g1 на f3 ходом буквой «Г».
- После хода перемещённая фигура контролирует d4, e5 и d2.
- Ход усиливает влияние белых на центр.
- Ход помогает дальнейшему развитию фигур белых.
- После хода под атакой оказывается пешка чёрных на e5.
```

Фраза «ход Stockfish» в шаблоне стоит всегда. При прямом вызове можно передать любой легальный ход. Если нужно установить, выбрал ли его движок при этом поиске, сравните `explained_move.uci` со `stockfish.best_move.uci`. В локальном объяснении сервис сравнивает эти поля. При несовпадении он явно сообщает, что Stockfish предпочитает другой ход. Если движок не вернул лучший ход, результат сравнения неизвестен, даже если в тексте есть слово «рекомендует».

### Что получает приложение

Из ответа для `g1f3` ниже оставлены поля, нужные для вывода объяснения и проверки его источника. В тесте вызов Maia3 заменён возвратом `None`.

```json
{
  "ok": true,
  "fen_before": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
  "fen_after": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
  "explained_move": {"uci": "g1f3", "san": "Nf3", "from": "g1", "to": "f3", "piece": "конь белых"},
  "maia3": {"available": false, "move": null, "elo": 1500},
  "same_as_maia3": false,
  "explanation": "Белый конь переходит с g1 на f3 ходом буквой «Г». Так белые развивают коня.",
  "explanation_source": "gigachess",
  "gigachess": {
    "available": true,
    "used": true,
    "retry": false,
    "attempt_count": 1,
    "input_type": "fen_content+attachment+compact_grounding_v37"
  }
}
```

| Поля полного ответа | Что по ним можно узнать |
| --- | --- |
| `played_move`, `explained_move` | Какой ход передали и какой в итоге объяснили. Для обычного успешного HTTP-запроса они совпадают |
| `stockfish.best_move`, `stockfish.evaluation`, `stockfish.top_moves` | Результат анализа исходной позиции. Оценка имеет вид `{"type":"cp","value":35}` в сотых долях пешки, `{"type":"mate","value":2}` для мата или `null`. Это не разница оценок до и после хода |
| `maia3.available`, `maia3.move`, `same_as_maia3` | При `available=false` значение `same_as_maia3=false` означает, что сравнить было не с чем |
| `move_facts`, `position_facts`, `derived_facts` | Подробные результаты вычислений на бэкенде |
| `gigachess_grounding` | Короткий список `facts`, допустимые клетки и фигуры, поля атаки и защиты, признаки окончания партии и другие основания для проверки |
| `gigachess.attempts[]` | По каждой генерации доступны `mode`, `temperature`, `answer`, `valid`, `errors` и список `transport_attempts`. У некоторых повторов есть `raw_answer` до замены маркеров. При отсутствии клиента массива нет |
| `explanation`, `explanation_source`, `gigachess.used` | Текст для игрока, его источник и признак использования ответа модели. Отбракованные варианты могут остаться в диагностике |

### Что проверяется и когда идёт повтор

В первом запросе модель просят написать 1–4 коротких предложения обычным русским текстом. Валидатор сверяет упомянутый UCI, клетки и фигуры со сведениями из короткого списка. Для коня важна траектория буквой «Г», для взятия — уже совершившееся событие, для рокировки — движение обеих фигур. Утверждения о мате, единственном ходе или победе проверяются отдельно. Ограничения на форму в коде мягче инструкции. Отклоняются тексты длиннее 1400 символов, более пяти предложений, фигурные скобки и тройные обратные кавычки. В свободном чате такой проверки нет.

Сервис различает два случая.

* **Запрос не дал текста.** При `GigachessError` бэкенд до трёх раз отправляет одно и то же тело. Перед второй отправкой ждёт 0,6 с, перед третьей 1,2 с. Если все три не удались, сразу возвращает подготовленное объяснение по правилам.
* **Текст пришёл, но содержит ошибку.** Бэкенд собирает новое задание. Предыдущий ответ в него не копирует. Всего разрешено четыре генерации вместе с первой. У каждой свой лимит HTTP-попыток. Значения заданы в [constants.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/constants.py).

| `mode` в диагностике | Что должен принять сервер модели |
| --- | --- |
| `initial_compact` | FEN в тексте и `attachments`, UCI, Elo, факты и правила |
| `compact_repair` | Та же форма с короткими указаниями по исправлению |
| `strict_special_rewrite` | Факты и требования к описанию движения или события. FEN и `attachments` отсутствуют. Такой повтор получает и обычный ход коня `g1f3` |
| `protected_castling_rewrite`, `protected_en_passant_rewrite`, `protected_promotion_rewrite`, `protected_capture_promotion_rewrite` | Текст с маркерами вместо конкретных данных. Например, для рокировки нужно ровно по одному разу сохранить `<KING_FROM>`, `<KING_TO>`, `<ROOK_FROM>`, `<ROOK_TO>`. Координаты подставит Python. Вложения нет |

Поле `input_type` остаётся одинаковым на уровне результата. Форму отдельного запроса определяйте по `mode` и самому сообщению. Обязательное требование `attachments` на сервере модели сломает и чат, и часть повторов.

| Наблюдение | Расшифровка |
| --- | --- |
| `explanation_source="gigachess"` | Принят ответ на исходное задание. HTTP-отправок могло быть несколько |
| `gigachess_repair_1`, `gigachess_repair_2` или `gigachess_repair_3` | Ответ принят со второй, третьей или четвёртой генерации |
| `deterministic`, `available=false`, `attempt_count=0` | Бэкенд не получил клиента модели |
| `deterministic`, `available=true`, `used=false` | Объект клиента был создан, но пригодного текста нет. Смотрите `validation_errors` и `attempts[].transport_attempts` |

Например, при трёх подряд ошибках соединения `attempt_count` равен **1**, а `attempts[0].transport_attempt_count` равен **3**. При неверном ответе про `d2d4` и успешном исправлении на `g1f3` значения будут `attempt_count=2` и `explanation_source="gigachess_repair_1"`.

<a id="config"></a>

## Настройки и выбор провайдера

[settings.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/config/settings.py) читает `.env` в корне репозитория. Вложенные поля разделяются двумя подчёркиваниями (`env_nested_delimiter="__"`). В README и части диагностических сообщений встречается `GIGACHESS_BASE_URL`. В проверенной версии одиночное подчёркивание даёт значение в `os.getenv`, но оставляет `settings.gigachess.base_url` пустым, если нет других настроек. Смотрите строку `[Config] Gigachess URL` в журнале.

Пример для локального сервиса с `POST /chat`. Адрес `127.0.0.1` относится к машине или контейнеру, где запущен FastAPI.

```dotenv
GIGACHESS__BASE_URL=http://127.0.0.1:9102
GIGACHESS__MODEL=gigachess
GIGACHESS__CONNECT_TIMEOUT=15
GIGACHESS__READ_TIMEOUT=60
GIGACHESS__MAX_TOKENS=700
CHAT_FALLBACK__PREFER=false
```

В [state.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/state.py) функции `get_gigachess()` и `get_chat_fallback()` создают клиентов при первом обращении и сохраняют их в памяти процесса. После изменения конфигурации перезапустите бэкенд. Запись `Client ready` подтверждает создание Python-объекта. Для проверки связи нужен реальный POST.

| Настройка | Значение по умолчанию | Назначение |
| --- | --- | --- |
| `GIGACHESS__BASE_URL` | Пустая строка | Без адреса основной клиент не создаётся. Суффикс `/chat` добавит клиент |
| `GIGACHESS__MODEL` | `gigachess` | Значение поля `model` в JSON |
| `GIGACHESS__CONNECT_TIMEOUT`, `GIGACHESS__READ_TIMEOUT` | 15 и 900 секунд | Соединение и ожидание чтения для одной отправки. В примере выше ожидание сокращено до 60 секунд. При ручном создании `GigachessClient` без настроек значение чтения в конструкторе 120 секунд |
| `GIGACHESS__MAX_TOKENS` | 700 | Учитывается для первой генерации объяснения с верхней границей 280 |
| `CHAT_FALLBACK__BASE_URL`, `CHAT_FALLBACK__API_KEY` | Обе пустые | Второй клиент включается только с адресом и непустым ключом |
| `CHAT_FALLBACK__MODEL` | `gpt-6-luna` | Для своей модели укажите имя, которое обслуживает ваш сервер |
| `CHAT_FALLBACK__PREFER` | `true` | При двух настроенных клиентах первым в чате будет резервный. `false` ставит первым GigaChess, но сохраняет возможность переключения |
| `CHAT_FALLBACK__CONNECT_TIMEOUT`, `CHAT_FALLBACK__READ_TIMEOUT` | 15 и 60 секунд | Таймауты второго клиента |

Фактические параметры запроса определяют [chat_ask](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/chat.py) и [explain_move](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/explainer/service.py). Изменение полей `temperature` и `top_p` в настройках само по себе эти вызовы не перенастроит.

| Запрос | `temperature` | `top_p` | `max_tokens` |
| --- | ---: | ---: | ---: |
| Чат, оба провайдера | 0.2 | 0.95 | 700 |
| Приветствие | 0.3 | 0.95 | 300 |
| Первое объяснение | 0.0 | 1.0 | `min(GIGACHESS__MAX_TOKENS, 280)` |
| Генерации 2, 3 и 4 | 0.12, 0.18, 0.22 | 1.0 | 280 |

### Если сервер поддерживает только /v1/chat/completions

Для чата уже есть [OpenAICompatClient](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/llm/openai_compat.py). При базовом адресе `http://127.0.0.1:8000/v1` он вызовет `POST /v1/chat/completions`. Клиент отправляет `Authorization: Bearer …`, поля `model`, `messages`, `temperature`, `top_p`, `max_tokens`, `n`. Поле `repetition_penalty` здесь отсутствует.

В [start_llm.sh](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/start_llm.sh) приведён запуск vLLM для `Qwen/Qwen3-8B` с именем `qwen3-8b` на порту 8000. Скрипт рассчитан на своё окружение `../llm_env` и `--tensor-parallel-size 2`. Для такого API укажите соответствующие значения в `.env`. Ключ подставьте из конфигурации своего сервера.

```dotenv
CHAT_FALLBACK__BASE_URL=http://127.0.0.1:8000/v1
CHAT_FALLBACK__MODEL=qwen3-8b
CHAT_FALLBACK__API_KEY=<ключ сервиса>
CHAT_FALLBACK__PREFER=true
```

При исключении или пустом ответе чат переходит к следующему доступному клиенту. Успешный `/api/chat/ask` не сообщает имя провайдера. Смотрите префиксы `[Gigachess] POST` и `[LLMFallback] POST`. Если на тесте данные должны остаться локально, отключите второй клиент, убрав его адрес или ключ из действующих настроек.

**Для объяснения хода используется только `get_gigachess()`.** Чтобы обслужить оба сценария одной моделью через Chat Completions, потребуется обработчик `/chat` перед ней либо отдельное изменение бэкенда. Для такого обработчика важны следующие детали.

1. Примите обе формы `messages`. В чате сохраните системную инструкцию. В запросе с вложением извлеките FEN из `messages[0].attachments[0]`. Для модели с шахматным энкодером передайте его отдельно в энкодер. Для текстового сервера, который отвергает `attachments`, оставьте дубликат FEN в `content` и уберите нестандартный ключ перед пересылкой.
2. Если вложение отсутствует, обработайте текст как есть. В запросе на исправление рокировки нужно сохранить маркеры. Подставлять доску из прошлого обращения нельзя.
3. Сопоставьте имя модели с обслуживаемым именем, передайте поддерживаемые параметры и верните один завершённый ответ в `choices[0].message.content`. Если реализация не умеет принимать `temperature=0`, предусмотрите для этого значения режим без случайного выбора.
4. Проверьте длину входа на [полном запросе](#wire). В нашем примере одно сообщение объяснения содержит 3022 символа до токенизации. Серверу нужно место и для входа, и для ответа. Бэкенд не измеряет длину контекста токенизатором вашей модели.

<a id="local"></a>

## Проверка на локальной машине

Ниже используется отдельная SQLite-база. Команды рассчитаны на PowerShell из корня проекта и Python 3.14. Если окружение уже подготовлено, пропустите создание `.venv` и установку зависимостей.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
```

Для объяснения понадобится исполняемый файл Stockfish. Python-пакет `stockfish` служит обёрткой. [ModelManager](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/state.py) проверяет `STOCKFISH_PATH`, затем `stockfish` из `PATH`, затем `stockfish_engine/stockfish` и `stockfish_engine/stockfish.exe`. В этом примере бинарник лежит в последнем из этих мест. В Git он не включён, для чистого клона его нужно установить отдельно.

### Первое окно. Сервис с фиксированным ответом

Сохраните код как `mock_gigachess.py` в отдельной временной папке и запустите `python mock_gigachess.py` из неё. Сервис слушает только локальный адрес и печатает входной JSON. Текст ответа рассчитан на конкретный ход `g1f3`. Для проверки настоящей модели пропустите этот шаг и укажите её адрес во втором окне.

```python
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/chat":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = req["messages"]
        print(json.dumps(req, ensure_ascii=False, indent=2), flush=True)
        if messages[0]["role"] == "system":
            answer = "Тест чата. Связь с сервером есть."
        else:
            answer = "Белый конь переходит с g1 на f3 ходом буквой «Г». Так белые развивают коня."
        result = {"choices": [{"message": {"role": "assistant", "content": answer}}]}
        body = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 9102), Handler).serve_forever()
```

### Второе окно. Бэкенд

Настройки действуют в текущем сеансе PowerShell. Команда генерирует случайный ключ для тестового запуска. Перед миграцией проверьте, что имя тестовой базы свободно. Для подключения к своей базе используйте её штатную процедуру миграции.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:DATABASE_URL = "sqlite+aiosqlite:///./model-integration-test.db"
$env:JWT_SECRET_KEY = & $python -c "import secrets; print(secrets.token_urlsafe(48))"
$env:STOCKFISH_PATH = (Resolve-Path .\stockfish_engine\stockfish.exe).Path
$env:MAIA3_PRELOAD = "0"
$env:GIGACHESS__BASE_URL = "http://127.0.0.1:9102"
$env:GIGACHESS__MODEL = "gigachess"
$env:GIGACHESS__READ_TIMEOUT = "60"
$env:CHAT_FALLBACK__PREFER = "false"
$env:CHAT_FALLBACK__BASE_URL = "http://127.0.0.1:9103/v1"
$env:CHAT_FALLBACK__API_KEY = "local-test"
& $python -m scripts.init_db
if ($LASTEXITCODE -eq 0) { & $python -m backend.app }
```

Резервный адрес и фиктивный ключ здесь перекрывают возможные настройки из `.env`. Оставьте порт 9103 свободным. Для проверки одного клиента в чистом окружении можно просто не задавать `CHAT_FALLBACK__BASE_URL` и `CHAT_FALLBACK__API_KEY`. `MAIA3_PRELOAD=0` отключает фоновый прогрев. Объяснение всё равно попробует обратиться к Maia3, поэтому первый запрос на машине с установленным модулем может занять больше времени.

### Третье окно. Контрольные запросы

В Python-примере используются только публичные маршруты приложения. Сохраните код в UTF-8 как `check_model.py` и выполните `.\.venv\Scripts\python.exe check_model.py` из корня проекта.

```python
import requests

api = "http://127.0.0.1:8005"
fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

def post(path, **payload):
    r = requests.post(api + path, json=payload, timeout=(5, 300))
    r.raise_for_status()
    return r.json()

health = requests.get(api + "/api/health", timeout=15)
print(health.status_code, health.json())

chat = post("/api/chat/ask", message="Какой ход за белых?",
            fen=fen, moves=["e2e4", "e7e5"], is_greeting=False)
print(chat["reply"], chat["arrow"])

result = post("/api/explain-move", fen=fen, move="g1f3", elo=1500)
if not result["ok"]:
    raise RuntimeError(result["error"])
print(result["explanation_source"], result["explanation"])
assert result["explained_move"]["uci"] == "g1f3"
assert result["fen_after"] == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
assert result["gigachess"]["used"], result["gigachess"]
```

В первом окне должны появиться два `POST /chat`. У первого запроса два сообщения, у второго одно с вложением. Для заглушки ожидается `Тест чата. Связь с сервером есть.` и `explanation_source="gigachess"` с `attempt_count=1`. Если остановить заглушку и повторить запрос объяснения, результат при исправном Stockfish будет `deterministic`. Последний `assert` специально прервёт проверку, чтобы не принять локальный текст за ответ модели.

Для проверки маршрутов чата и лимитов в тестовом окружении с отдельной базой (после остановки бэкенда во втором окне) предусмотрены [test_chat.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/tests/routes/test_chat.py) и [test_llm_quota.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/tests/services/test_llm_quota.py). В тестах чата внешние клиенты подменены.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe -m pytest -o addopts= -q tests/routes/test_chat.py tests/services/test_llm_quota.py
```

<a id="errors"></a>

## Как читать ошибки

Если чат ответил через резервного провайдера или объяснение построено локально, HTTP 200 ещё не подтверждает работу модели. В [журнале ошибок ИИ](../../backend/services/ai_error_log.py) ищите компонент `chat` или `explain` и поле `provider`. Ошибки попыток одного запроса к языковой модели можно сопоставить по `request_id`. Для чата записывается длительность неудачной попытки в миллисекундах, для объяснения различаются транспортная попытка и повтор после проверки смысла. Сбои Stockfish и Maia3 регистрируются отдельно.

| Симптом | Что проверить |
| --- | --- |
| `GET /api/health` вернул 200, но объяснение локальное | [health.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/health.py) проверяет БД и Stockfish. Доступность модели смотрите по `gigachess.used` и журналу запроса |
| 200 и сообщение «AI не подключён…» | `_chat_engines()` не нашёл клиентов. Проверьте два подчёркивания в `GIGACHESS__BASE_URL` и фактическую настройку процесса |
| 200 и сообщение «Извините, AI временно недоступен…» | Чат перебрал всех настроенных провайдеров без текста. В журнале ищите `[Chat] gigachess error` или `[Chat] fallback error` |
| Чат отвечает, а в журнале нет `[Gigachess] POST` | Проверьте `CHAT_FALLBACK__PREFER`. Если резервный клиент настроен и отвечает первым, запрос до основного не дойдёт |
| Модель возвращает 404 | Проверьте окончательный URL в логе. При `GIGACHESS__BASE_URL=http://host:port/chat` фактический путь будет `/chat/chat`. Для резервного провайдера суффикс — `/chat/completions` |
| Внешний сервер возвращает 400 или 422 | Сверьте схему `messages`, поддержку `attachments`, `repetition_penalty`, нулевой температуры и размер контекста. Статус внешнего сервиса может остаться только в диагностике |
| `/api/explain-move` вернул 422 с `detail` | Проверьте обязательные `fen` и `move`, формат FEN, пустой ход, типы и диапазон Elo. Для чата проверьте `message` и его длину |
| 200 и `{"ok":false,"error":"Некорректный UCI ход: Nf3"}` | В поле `move` пришёл SAN. Для этой позиции нужен `g1f3` |
| 200, `ok=false` и сообщение о нелегальном ходе | Сверьте очередь хода, начальную клетку, права рокировки, суффикс превращения и момент сохранения FEN |
| 200, `ok=false` и `Stockfish недоступен.` | Проверьте бинарник через `STOCKFISH_PATH`. Модель ещё не вызывалась |
| `/api/explain-move` вернул 400 или 500 | В обработчик вышел `ValueError` или непредвиденное исключение. Для 500 ищите `[Explanation]` в журнале бэкенда |
| 403 в чате | Для аккаунта с ограничениями требуется согласие родителя |
| 429 | Посмотрите `Retry-After`. Для гостей при включённом ограничителе разрешено 5 обращений в минуту на IP отдельно для каждого вида запроса |

Оба маршрута допускают запросы без входа. Для аккаунта передаётся `Authorization: Bearer <access_token>` на адрес FastAPI. Это отдельная авторизация приложения. [usage.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/usage.py) и [llm_quota.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/services/llm_quota.py) ограничивают пользователя 30 запросами чата и 60 объяснениями в сутки. После исчерпания объяснений возможна оплата из `review_credit`. Счётчик хранится в памяти каждого процесса, календарный день определяется [local_time.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/services/local_time.py), по умолчанию по Москве. Повторные запросы к модели внутри одного объяснения проходят в рамках одного вызова API.

При долгом ожидании проверьте отдельно запуск Maia3, расчёт Stockfish, сетевые попытки и повторные генерации. Таймаут чтения в `requests` действует на ожидание данных при одной отправке. Это не предел длительности обработки на FastAPI. Перед передачей журналов уберите адреса закрытых сервисов, вопросы и данные партий. Основной клиент выводит до 2000 символов ответа, а объяснитель может печатать факты и сам текст целиком.

<a id="ml"></a>

## Где в репозитории встречаются другие форматы модели

### Клиент из ml/gigachess

В [sber_client.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/ml/gigachess/sber_client.py) есть самостоятельные `ping_server()`, `ask_gigachess(prompt, fen)` и `extract_uci_move(text)`. Клиент использует свой адрес, `GET /ping` для проверки и `POST /chat` для генерации. В одном сообщении `user` передаётся `prompt`, при непустом `fen` добавляется `attachments: [fen]`. Предел ответа — 128 токенов. Здесь нет автоматической вставки FEN в текст. В скрипте отключена проверка TLS-сертификата. Для нового сервиса используйте обычную проверку сертификатов.

Основной бэкенд этот скрипт не импортирует. Если изменить в нём адрес или парсер хода, поведение кнопки «Лучший ход» останется прежним.

### Локальный запуск GigaBench

[GigaChessAdapter.predict](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/ml/gigabench/gigabench/adapters.py) работает с Python-функцией `generate` из отдельной поставки модели. Здесь доска передаётся отдельным аргументом даже при профиле `question_only`.

```python
result = self.generate(
    self.runtime,
    query["fen"],
    self.build_input(query),
    profile=self.profile,
    max_new_tokens=query["max_new_tokens"],
)
text = result["decoded"]["candidate_body_text"]
```

* Профиль `question_only` отдаёт в текстовую часть только `query["prompt"]`.
* `contract_v1_fen` добавляет перед текстом строку `Позиция FEN: {fen}`.
* Внешний профиль подключается как `путь/к/файлу.py:функция`. По `stop_reason == "max_new_tokens"` адаптер отмечает обрезанный ответ.

В указанном `project_root` должны быть `releases/gigachess-control-v1/gigachess_runtime.py` и код интерфейса в `code/interface_resolution_v1_20261018/`. Если используется дополнительный адаптер, загрузчик берётся из `tools/pilot_adapter_train.py`. По одному репозиторию SFEDUCASTLING нельзя установить, какие веса стоят за конкретным HTTP-адресом. Настройка `GIGACHESS__MODEL` передаёт серверу имя, загрузкой весов она не занимается.

### Как устроены обучающие примеры

В [gcdata/template.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/ml/dataset_gen/gigachess_data/gcdata/template.py) текст для подготовки данных строится из одной позиции до хода и вопроса. Пример формы `user_body(fen, question)` для той же доски приведён с коротким вопросом.

```text
Позиция: <|gigatoken_6|>
Позиция FEN: rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2
Ход белых: конь с g1 на f3.
Опиши этот ход.
```

При подготовке данных координаты отделяются пробелами, чтобы их мог заменить кодировщик. На доску отведено 69 позиций последовательности. Бюджет по умолчанию — 512 позиций на весь пример с вопросом, доской, служебными токенами и ответом. Без токенизатора длина оценивается приближённо. Эти числа относятся к сборке данных. Нельзя брать `max_tokens=700` из чата за размер контекста этой модели или вставлять маркер `<|gigatoken_6|>` в браузерный запрос.

[Сборщик s6_build.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/ml/dataset_gen/gigachess_data/s6_build.py) разделяет данные по назначению.

| Файл | Содержимое |
| --- | --- |
| `tqu_v1.jsonl` | Версия `gigachess-dataset-v1`. Вопросы `free_square` и `piece_on_square` об одной клетке. Поля `fen`, `square`, `question`, `answer` и `target` с фигурой и признаком пустой клетки |
| `commentary_v2.jsonl` | Черновая схема `gigachess-dataset-v2-draft`, задача `move_commentary`. Указываются `fen` до хода, `move_uci`, вопрос и ответ. В `target` находятся `move_uci`, `fen_after`, `nag`, `verdict` и `cpl` |
| `facts_v2.jsonl` | Расширенные факты и черновик по `id`, длина последовательности и признак точного подсчёта |
| `dpo_pairs.jsonl` | Пары принятого и отклонённого ответов только из обучающей части |

Поэтому при подключении модели, обученной на таких данных, стоит сначала прогнать оба полных HTTP-примера ниже. Если её интерфейс строго требует отдельную доску на каждом вызове, заранее определите обработку приветствий и повторов без позиции. Эти сообщения уже есть в протоколе приложения.

### Игровая модель Maia3

Maia3 запускается локальным процессом через `python -m maia3.uci` из подмодуля. Для установки полного окружения сначала выполните `git submodule update --init maia3`, затем `python -m pip install -r requirements.txt`. Для подключения внешнего `/chat` отдельно устанавливать этот стек не требуется.

В [state.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/state.py) функция `get_maia3` запускает процесс через `chess.engine.SimpleEngine.popen_uci`. По умолчанию используются `maia3-5m`, `cpu`, история 8 и Elo 1500. В [game.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/game.py) функция `_history_board` воспроизводит `moves` от начальной позиции и сравнивает расстановку, сторону хода и права на рокировку. Если история не сходится, остаётся переданная доска без стека ходов. В `_play_maia` передаются `Elo`, `SelfElo`, `OppoElo` и `Temperature`. Движок возвращает ход.

Пример тела `POST /api/maia-move` для той же позиции.

```json
{
  "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
  "moves": ["e2e4", "e7e5"],
  "elo": 1500,
  "engine": "maia3"
}
```

Оба маршрута хода используют одну функцию `ai_move`. Для Stockfish передавайте `"engine": "stockfish"` явно, даже на `/api/stockfish-move`. В схеме по умолчанию стоит `maia3`. При недоступности выбранного движка сервер вернёт 503. В `/api/explain-move` недоступность Maia3 лишь убирает сравнение.

Ещё два похожих названия могут сбить с толку. В [analysis.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/analysis.py) метод `POST /api/analyze` вызывает Stockfish. Загрузка изображения в [vision.py](https://github.com/ichirou-hue/SFEDUCASTLING/blob/eb18256fa7fcee72b9c10d108ba144383c5e0ea2/backend/api_gateway/routes/vision.py) проходит через отдельный `/api/analyze-image`, а загрузчик `load_llava()` в этой версии возвращает `False`. Вложение в `/chat` содержит строку FEN, передавать туда файл с изображением доски не нужно.

<a id="wire"></a>

## Приложение. Полные тела POST /chat

Записаны на локальном HTTP-сервисе при вызове двух маршрутов FastAPI. Использовались отдельная SQLite-база, настоящий Stockfish и фиксированные ответы вместо генерации. Вызов Maia3 в проверке объяснения заменён возвратом пустого результата. Внешний сервис и его веса в этой проверке не участвовали. Строки с инструкциями воспроизведены дословно из приложения.

<details>
<summary>Запрос чата после 1. e4 e5</summary>

```json
{
  "messages": [
    {
      "role": "system",
      "content": "Ты - шахматный ассистент SFEDUCASTLING.\nОтвечай на русском языке. Кратко и по существу.\n\nНе используй длинные и типографские тире. При необходимости ставь обычный дефис (-).\nЕсли пользователь здоровается или спрашивает не о шахматах, ответь дружелюбно и мягко направь к шахматам.\nЕсли вопрос о шахматах, отвечай с опорой на позицию (FEN).\nЕсли в контексте указан дебют позиции, используй именно его название. Не отвечай, что дебют не найден, если название дано в контексте.\nЕсли в контексте указан лучший ход Stockfish, рекомендуй именно его и не предлагай другой ход: стрелка на доске всегда показывает этот ход.\nЕсли в контексте указано «Топовое продолжение дебюта», рекомендуй именно этот ход как продолжение и не придумывай другой.\n\nКогда полезно показать шахматную позицию, добавь в самый конец ответа отдельной строкой маркер доски:\n[ДОСКА: <FEN>]\nНапример: [ДОСКА: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1]\nПравила использования маркера:\n- ход за ходом показывай позиции (начальная и после каждого хода);\n- перед маркером оставляй перевод строки, после него ничего не пиши;\n- не выдумывай FEN, бери только реальную позицию из контекста или производи её из уже сыгранных ходов.\n- если позиция не нужна, не добавляй маркер вовсе."
    },
    {
      "role": "user",
      "content": "Текущая позиция (FEN): rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\nИстория ходов: e2e4 e7e5\nДебют: Партия королевской пешки (C20)\nЛучший ход Stockfish: Nf3 (g1f3)\nВопрос: Какой ход за белых?"
    }
  ],
  "temperature": 0.2,
  "top_p": 0.95,
  "max_tokens": 700,
  "n": 1,
  "repetition_penalty": 1,
  "model": "gigachess"
}
```

</details>

<details>
<summary>Первый запрос объяснения 2. Nf3 со всеми правилами и вложением</summary>

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Позиция FEN:\nrnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\n\nОбъясни ход Stockfish g1f3 как шахматный тренер для игрока рейтинга около 1500 Elo.\n\nПроверенные факты:\n- Конь белых идёт с g1 на f3 ходом буквой «Г».\n- После хода перемещённая фигура контролирует d4, e5 и d2.\n- Ход усиливает влияние белых на центр.\n- Ход помогает дальнейшему развитию фигур белых.\n- После хода под атакой оказывается пешка чёрных на e5.\n\nИспользуй только эти шахматные факты.\nЕсли среди фактов явно указан тип траектории «по диагонали», «по горизонтали», «по вертикали» или «ходом буквой „Г“», сохрани именно этот тип движения.\nДля коня формулировка «ходом буквой „Г“» означает его особый прыжок; не называй такой ход диагональю, горизонталью или вертикалью.\nДля обычного хода короля формулировка «на соседнюю клетку» означает переход ровно на одно соседнее поле; не называй такой ход прыжком или рокировкой.\nЕсли проверенный ход - обычное взятие пешкой, обязательно скажи, что пешка берёт по диагонали вперёд. Не заменяй это общим «белые/чёрные берут фигуру»: назови пешку явно.\nЕсли проверенный ход - обычный ход пешки без взятия и без двойного шага, обязательно скажи, что пешка идёт прямо вперёд на одну клетку.\nВажно: для линейных фигур тип траектории описывает движение ОТ исходного поля ДО конечного поля. Не переопределяй его по букве или цифре конечной клетки: например, поле h1 само по себе не означает, что ход был «по вертикали h».\nЕсли среди фактов есть взятие, шах, мат, рокировка или превращение, обязательно опиши это как событие, уже происходящее в данном ходе, а не как будущую возможность.\nПри рокировке обязательно упомяни оба перемещения - короля и ладьи - если они указаны среди фактов.\nНе добавляй цели вроде «безопасное поле», «укрывает короля», «для защиты» или другие стратегические оценки, если их нет среди проверенных фактов.\nНе утверждай, что у соперника нет ходов или что он не может сделать ход, если это прямо не указано среди проверенных фактов.\nНе утверждай и косвенно, что ход уже выигрывает партию («выигрывая партию», «принося победу»), если немедленная победа не указана среди проверенных фактов.\nНе называй ход «единственным», «единственно возможным» или «единственным вариантом»: backend не передаёт подтверждённый факт уникальности хода.\nНе прогнозируй «неизбежный мат», «неудержимую пешку», «король не может догнать пешку» или гарантированное превращение, если такого проверенного факта нет.\nПиши грамматически корректно по-русски: согласовывай род и падеж («белая ладья», «берёт чёрного ферзя»).\nНе оставляй незавершённые конструкции вроде «на поле» без координаты; если координата не нужна, просто не упоминай поле.\nИспользуй только обычные координаты вида e1, g1, h1, f1; не используй описательную нотацию вроде QB2 или KR2.\nНе называй другие конкретные клетки, фигуры, взятия, угрозы, дебюты или тактические события.\nСвяжи факты в естественное и понятное объяснение.\nНе перечисляй факты механически.\nНапиши 1-4 коротких предложения.\n\nВерни только объяснение обычным русским текстом.",
      "attachments": [
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
      ]
    }
  ],
  "temperature": 0,
  "top_p": 1,
  "max_tokens": 280,
  "n": 1,
  "repetition_penalty": 1,
  "model": "gigachess"
}
```

</details>
