from unittest.mock import patch

import chess
import pytest

from backend.llm.board_reply import board_reply, definition
from backend.llm.openai_compat import OpenAICompatClient, OpenAICompatError


def test_recommendation_matches_arrow():
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    reply = board_reply("Какой ход за белых и почему?", board.fen(), {"uci": "g1f3"})
    assert "Nf3" in reply and "конь с g1 на f3" in reply and "e5" in reply
    assert board_reply("Лучший ход?", board.fen(), {"uci": "e2e4"}) is None
    assert board_reply("Что такое вилка?", board.fen(), None) is None
    assert "свободно" in board_reply("Поле e2 свободно?", board.fen(), None)
    assert "пешка чёрных" in board_reply("Что на e5?", board.fen(), None)


def test_no_move_after_mate():
    board = chess.Board()
    for san in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(san)
    assert "Мат" in board_reply("Какой ход?", board.fen(), None)


@pytest.mark.parametrize("status", [302, 401, 429, 503, 200])
def test_fail_closed(status):
    client = OpenAICompatClient("https://example.invalid/v1", "dummy", "qwen3-1.7b-chess")
    with patch("backend.llm.openai_compat.requests.post") as post:
        post.return_value.status_code = status
        post.return_value.content = b'{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}'
        with pytest.raises(OpenAICompatError) as error:
            client.chat([{"role": "user", "content": "test"}], temperature=0.2, max_tokens=50)
        assert "partial" not in str(error.value)
        assert post.call_args.kwargs["allow_redirects"] is False


@pytest.mark.parametrize(("question", "expected"), [
    ("Как ходит конь?", "буквой Г"),
    ("Как двигается слон в шахматах?", "диагонали"),
    ("Как ходит ферзь?", "Перепрыгивать"),
    ("Что означает цугцванг?", "ухудшает"),
    ("Что такое оппозиция?", "короли"),
    ("Что такое взятие на проходе?", "следующим ходом"),
    ("Можно ли делать рокировку через шах?", "Нет"),
    ("В кого можно превратить пешку?", "слона или коня"),
    ("Как спастись от шаха?", "перекрыть"),
    ("Можно ли съесть короля?", "Нет"),
])
def test_rule_answers(question, expected):
    assert expected in definition(question)


@pytest.mark.parametrize(("moves", "question", "answer"), [
    ([], "Кто сейчас ходит?", "белых"),
    (["e4"], "Кому ходить?", "чёрных"),
    (["e4"], "Что стоит на поле e4?", "пешка белых"),
    ([], "Можно ли пойти e2-e4?", "Да"),
    (["e4", "e5"], "Можно ли сыграть e2e4?", "невозможен"),
    (["e4", "e5"], "Могу ли я сыграть Nf3?", "g1f3"),
    (["e4", "e5"], "Легален ли g1h4?", "невозможен"),
    (["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"], "Можно ли сыграть O-O?", "e1g1"),
    ([], "Можно ли сыграть O-O?", "невозможен"),
    (["e4", "a6", "e5", "d5"], "Можно ли сыграть e5d6?", "exd6"),
])
def test_position_questions(moves, question, answer):
    board = chess.Board()
    for san in moves:
        board.push_san(san)
    assert answer in board_reply(question, board.fen(), None)


def test_promotion_and_stalemate():
    assert "e8=Q" in board_reply("Можно ли сыграть e7e8q?", "7k/4P3/8/8/8/8/8/K7 w - - 0 1", None)
    assert "вничью" in board_reply("Чей ход?", "7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", None)


@pytest.mark.parametrize(("question", "expected"), [
    ("Что означает запись Nf3?", "Конь идёт на f3"),
    ("Как прочитать Qxh7+?", "Ферзь берёт фигуру на h7 и даёт шах"),
    ("Какого цвета поле h1?", "светлое"),
    ("Какой цвет у поля a1?", "тёмное"),
    ("Что такое правило квадрата?", "пешк"),
    ("Зачем нужен контроль центра в дебюте?", "e4"),
    ("Зачем делать рокировку?", "король"),
    ("Может ли ладья перепрыгивать свои фигуры?", "Нет"),
])
def test_lessons_and_notation(question, expected):
    assert expected in definition(question)


def test_lesson_does_not_replace_position_analysis():
    assert definition("Зачем делать рокировку в этой позиции?") is None


@pytest.mark.parametrize("question", [
    "Почему в дебюте опасно рано выводить ферзя?",
    "Почему нельзя выводить ферзя слишком рано?",
    "Стоит ли ходить ферзём в начале партии?",
    "Чем опасен ранний выход ферзя?",
])
def test_early_queen_explanation(question):
    answer = definition(question)
    assert "с темпом" in answer
    board = chess.Board()
    for san in ("e4", "d5", "exd5", "Qxd5", "Nc3"):
        assert san in answer
        board.push_san(san)
    assert chess.D5 in board.attacks(chess.C3)
    assert board.piece_at(chess.D5) == chess.Piece(chess.QUEEN, chess.BLACK)


def test_theory_and_position_are_separate():
    assert definition("Что такое неизвестный термин?") is None
    assert definition("Стоит ли выводить ферзя на h5 сейчас?") is None
    assert definition("Можно ли ходить ферзем?") is None
    assert "ферзя" in definition("Какие фигуры доступны при превращении пешки?")
    assert "задач" in definition("Как тренировать тактику?")
    assert "защиты" in definition("Как не зевать фигуры?")
    for fen in ("invalid", "8/8/8/8/8/8/8/8 w - - 0 1"):
        assert board_reply("Какой ход?", fen, None) is None
    assert "движком" in board_reply("Какой ход?", chess.STARTING_FEN, None)


@pytest.mark.parametrize(("moves", "uci", "expected"), [
    (["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"], "e1g1", "Рокировка"),
    (["e4", "d5"], "e4d5", "пешка соперника"),
    (["e4", "a6", "e5", "d5"], "e5d6", "пешка соперника"),
    (["f3", "e5", "g4"], "d8h4", "Это мат"),
    (["e4", "d5", "exd5", "Qxd5", "Nc3"], "d5e5", "отвечать на шах"),
    ([], "g1f3", "контролирует"),
])
def test_arrow_explanation(moves, uci, expected):
    board = chess.Board()
    for san in moves:
        board.push_san(san)
    assert expected in board_reply("Лучший ход?", board.fen(), {"uci": uci})


def test_arrow_leads_to_stalemate():
    reply = board_reply("Лучший ход?", "7k/5K2/8/6Q1/8/8/8/8 w - - 0 1", {"uci": "g5g6"})
    assert "Это ничья" in reply
