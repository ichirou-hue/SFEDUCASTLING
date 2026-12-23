"""Ответы о текущей доске, которые можно проверить без генерации."""
import re

import chess

DEFINITIONS = {
    "вилка": "Вилкой называют двойное нападение одной фигурой. Например, конь на c7 может одновременно дать шах королю на e8 и напасть на ладью на a8.",
    "связка": "При связке фигура прикрывает от нападения другую фигуру. Если за ней король, уйти с линии и открыть шах нельзя.",
    "пат": "При пате партия заканчивается вничью. У стороны, которой нужно ходить, нет ни одного легального хода, а её король не под шахом.",
    "мат": "Мат означает, что король под шахом и нет ни одного легального способа снять шах. Партия окончена.",
    "цугцванг": "В цугцванге любой ход ухудшает позицию игрока, но пропускать ход нельзя.",
    "оппозиция": "В пешечном эндшпиле короли могут стоять напротив друг друга через одно поле. Если ходить приходится королём, он должен уступить дорогу. Так работает ближняя оппозиция.",
    "взятие на проходе": "Если пешка соперника первым ходом прошла два поля и встала рядом с твоей пешкой на той же горизонтали, её можно взять так, будто она прошла одно поле. Только следующим ходом и без шаха своему королю.",
    "рокировка": "Король идёт на два поля к ладье, а ладья встаёт рядом с ним с другой стороны. Оба ещё не ходили, между ними нет фигур. Король не может быть под шахом, пересекать битое поле или попадать под шах.",
    "шах": "Король под ударом. Нужно уйти королём, взять атакующую фигуру или перекрыть линию удара. После ответа король должен быть в безопасности.",
    "превращение пешки": "На последней горизонтали пешка обязательно превращается в ферзя, ладью, слона или коня своего цвета. Второй ферзь разрешён.",
}

MOVEMENT = {
    "конь": "Конь ходит буквой Г, на два поля по одной оси и на одно по другой. Может перепрыгивать через фигуры.",
    "слон": "Слон ходит по диагонали на любое расстояние до первой фигуры. Чужую фигуру на пути можно взять.",
    "ладья": "Ладья ходит по вертикали или горизонтали до первой фигуры. Чужую фигуру на пути можно взять.",
    "ферзь": "Ферзь ходит по диагонали, вертикали или горизонтали. Перепрыгивать через фигуры нельзя.",
    "король": "Король ходит на одно поле в любом направлении, если там нет своей фигуры и поле не под ударом. Особый ход короля называется рокировкой.",
    "пешка": "Пешка идёт вперёд на одно свободное поле, с начальной позиции может пройти два свободных поля. Берёт на одно поле вперёд по диагонали. Есть и взятие на проходе.",
}

EARLY_QUEEN = (
    "Соперник может развить фигуру с темпом. "
    "После 1.e4 d5 2.exd5 Qxd5 3.Nc3 белый конь выходит на c3 и атакует ферзя на d5. "
    "Пока чёрные уводят ферзя, белые успевают развить ещё одну фигуру. "
    "Если конкретной угрозы нет, обычно полезнее вывести коней и слонов."
)

RULES = {
    r"(?:почему|чем|стоит ли|можно ли) (?=.{0,60}(?:дебюте|начале партии|рано|ранний))(?:в дебюте |в начале партии )?"
    r"(?:(?:не стоит|нельзя|опасен|опасно|плохо|невыгодно) )?(?:(?:слишком )?рано )?"
    r"(?:выводить ферзя|ходить ферз[её]м|играть ферз[её]м|ранний (?:выход|вывод) ферзя)"
    r"(?: слишком рано| рано| в дебюте| в начале партии)?": EARLY_QUEEN,
    r"можно ли (?:делать рокировку|рокироваться) (?:под шахом|из-под шаха|через шах)": "Нет. " + DEFINITIONS["рокировка"],
    r"(?:во что|в кого) (?:можно )?превратить пешку|во что превращается пешка": DEFINITIONS["превращение пешки"],
    r"можно ли (?:взять|съесть|срубить) короля": "Нет. Партия заканчивается матом, короля не снимают с доски.",
    r"сколько (?:полей|клеток) на (?:шахматной )?доске": "На доске 64 поля, по восемь в каждом ряду.",
    r"как (?:защититься|спастись) от шаха": DEFINITIONS["шах"],
    r"(?:зачем|почему (?:нужно|важно)) развивать фигуры": "В начале партии слоны и ладьи заперты за пешками. Выводи лёгкие фигуры, чтобы контролировать центр и подготовить рокировку.",
}


# Match theory questions only. A question about a specific position needs the board.
LESSONS = {
    r"центр|контрол.*центр|захват.*центр": "OPENING_CENTER",
    r"рокировк|безопасност.*корол": "OPENING_KING_SAFETY",
    r"дебютн.*принцип|принцип.*дебют": "OPENING_PRINCIPLES",
    r"ошиб.*дебют": "OPENING_MISTAKES",
    r"двойно.*удар": "DOUBLE_ATTACK",
    r"вскрыт.*шах": "DISCOVERED_CHECK",
    r"открыт.*нападен": "DISCOVERED_ATTACK",
    r"линейн.*мат": "LINEAR_MATE",
    r"мат (?:одной )?ладь": "ROOK_MATE",
    r"мат ферз": "QUEEN_MATE",
    r"правило квадрат": "PAWN_SQUARE",
    r"проходн.*пеш": "PASSED_PAWN",
    r"сдвоенн.*пеш": "DOUBLED_PAWNS",
    r"пешечн.*структур|слаб.*пеш": "PAWN_STRUCTURE",
    r"открыт.*лини": "OPEN_FILES",
    r"стоимост.*фигур|ценност.*фигур": "PIECE_VALUES",
    r"вариант.*ничь|вид.*ничь": "DRAW_TYPES",
    r"эндшпил": "ENDGAME_BASICS",
    r"темп": "DEVELOPMENT_TEMPO",
    r"нотаци": "NOTATION",
}


def course_answer(text: str) -> str | None:
    if len(text) > 100 or re.search(r"[a-h][1-8]|сейчас|здесь|мне|позици|доске|в этой", text):
        return None
    topic = re.match(
        r"(?:что такое|объясни|расскажи про|зачем(?: нуж(?:ен|на|но|ны)| делать)?|как распознать|как поставить) (.+)",
        text,
    )
    if not topic:
        return None
    for pattern, lesson in LESSONS.items():
        if re.match(pattern, topic[1]):
            from backend.services import training_course_data

            return getattr(training_course_data, lesson)["theory"].strip()
    return None


def notation_answer(message: str) -> str | None:
    match = re.fullmatch(
        r"(?:что (?:значит|означает)|как (?:читать|прочитать)) (?:запись |ход )?"
        r"([KQRBN]?)(x?)([a-h][1-8])([+#]?)[?!. ]*", message.strip(), re.I,
    )
    if not match:
        return None
    symbol, capture, target, suffix = match.groups()
    piece = PIECES[chess.Piece.from_symbol(symbol or "P").piece_type]
    action = "берёт фигуру на" if capture else "идёт на"
    ending = {"#": " и ставит мат", "+": " и даёт шах", "": ""}[suffix]
    return f"{piece.capitalize()} {action} {target.lower()}{ending}."


def definition(message: str) -> str | None:
    text = " ".join(message.lower().strip(" ?!.").split()).removesuffix(" в шахматах")
    match = re.fullmatch(r"(?:что (?:такое|значит|означает)|объясни(?: что такое)?) (.+)", text)
    if match and match[1] in DEFINITIONS:
        return DEFINITIONS[match[1]]
    match = re.fullmatch(r"как (?:ходит|двигается|может ходить) (\w+)", text)
    if match:
        return MOVEMENT.get(match[1])
    match = re.fullmatch(r"(?:какого цвета поле|какой цвет у поля) ([a-h][1-8])", text)
    if match:
        square = chess.parse_square(match[1])
        color = "тёмное" if chess.BB_SQUARES[square] & chess.BB_DARK_SQUARES else "светлое"
        return f"Поле {match[1]} {color}."
    match = re.fullmatch(r"может ли (конь|слон|пешка|ладья|ферзь|король) перепрыгивать.*", text)
    if match:
        return ("Да. " if match[1] == "конь" else "Нет. ") + MOVEMENT[match[1]]
    if "превращени" in text and "пешк" in text and "фигур" in text:
        return DEFINITIONS["превращение пешки"]
    if re.fullmatch(r"как (?:лучше )?(?:тренировать|улучшить) тактику", text):
        return "Начни с задач на одну тему. До первого хода найди ответ соперника и рассчитай продолжение. На следующий день реши без подсказок те позиции, где ошибся."
    if re.fullmatch(r"как (?:новичку )?(?:перестать|не) (?:зевать|терять) фигур[уы]", text):
        return "Перед ходом проверь, что атаковал соперник. Представь свой ход и проверь, какая фигура останется без защиты. Начни с шахов и взятий соперника."
    rule = next((answer for pattern, answer in RULES.items() if re.fullmatch(pattern, text)), None)
    return rule or notation_answer(message) or course_answer(text)


TURN = re.compile(r"(?:чей (?:сейчас )?ход|кто (?:сейчас )?ходит|кому ходить)[?!. ]*", re.I)
LEGAL = re.compile(
    r"(?:можно ли|могу ли я|легален ли|возможен ли) (?:сыграть |пойти |ход )?"
    r"([a-h][1-8][ -]?[a-h][1-8][qrbn]?|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?|O-O(?:-O)?)[?!. ]*",
    re.I,
)


PIECES = ("", "пешка", "конь", "слон", "ладья", "ферзь", "король")
MOVE_REQUEST = re.compile(
    r"какой ход|лучший ход|как (?:лучше )?(?:ходить|сыграть|продолжить)|"
    r"что (?:мне )?(?:сыграть|ходить)|что делать (?:в этой позиции|на доске)|(?:подскажи|посоветуй|предложи).*ход|куда ходить",
    re.I,
)
SQUARE = re.compile(
    r"(?:что (?:стоит )?на (?:поле )?|поле |свободно ли (?:поле )?|занято ли (?:поле )?)"
    r"([a-h][1-8])(?: свободно| занято)?[?.! ]*", re.I,
)


def board_reply(message: str, fen: str, arrow: dict | None) -> str | None:
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    if not board.is_valid():
        return None
    side = "белых" if board.turn else "чёрных"
    square = SQUARE.fullmatch(message.strip())
    if square:
        name = square[1].lower()
        piece = board.piece_at(chess.parse_square(name))
        if not piece:
            return f"Поле {name} свободно."
        owner = "белых" if piece.color else "чёрных"
        return f"На {name} стоит {PIECES[piece.piece_type]} {owner}."
    legal = LEGAL.fullmatch(message.strip())
    if not MOVE_REQUEST.search(message) and not TURN.fullmatch(message.strip()) and not legal:
        return None
    if board.is_checkmate():
        return f"Мат. У {side} нет легальных ходов."
    if board.is_game_over():
        return "Партия завершилась вничью."
    if legal:
        notation = legal[1].replace(" ", "").replace("-", "") if not legal[1].upper().startswith("O") else legal[1].upper()
        try:
            move = board.parse_san(notation)
        except ValueError:
            return f"Сейчас ход {side}. Ход {notation} в этой позиции невозможен или записан неоднозначно."
        return f"Да, за {side} можно сыграть {board.san(move)} ({move.uci()})."
    if not MOVE_REQUEST.search(message):
        return f"Сейчас ход {side}."
    if not arrow:
        return f"Ход {side}. Не удалось проверить лучший ход движком."
    move = chess.Move.from_uci(arrow["uci"])
    if move not in board.legal_moves:
        return None
    piece = PIECES[board.piece_type_at(move.from_square)]
    start, end = chess.square_name(move.from_square), chess.square_name(move.to_square)
    text = f"За {side} Stockfish рекомендует {board.san(move)} ({piece} с {start} на {end})."
    if board.is_castling(move):
        text += " Рокировка вводит ладью в игру."
    elif board.is_capture(move):
        target = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        text += f" С доски уходит {PIECES[target]} соперника."
    board.push(move)
    if board.is_checkmate():
        return text + " Это мат."
    if board.is_game_over():
        return text + " Это ничья."
    if board.is_check():
        return text + " Сопернику придётся отвечать на шах."
    attacks = board.attacks(move.to_square)
    targets = attacks & board.occupied_co[board.turn]
    center = attacks & chess.BB_CENTER
    if targets:
        text += " Под ударом " + ", ".join(chess.square_name(s) for s in targets) + "."
    elif center:
        text += f" С {end} фигура контролирует " + ", ".join(chess.square_name(s) for s in center) + "."
    return text
