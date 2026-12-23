"""Матчи за переход в следующую корзину. Клиент отправляет только свой ход."""
from collections.abc import Callable
from dataclasses import dataclass

import chess

from backend.services.assessment import RATING_FLOOR, RATING_GROUPS, rating_group_for

# Индекс турнира начинается с 0. В users.skill_band хранятся ID групп 1..4.
START_RATING = RATING_FLOOR
CUPS = (
    (START_RATING, 700, 900, RATING_GROUPS[1]["min"]),
    (RATING_GROUPS[1]["min"], 1200, 1400, RATING_GROUPS[2]["min"]),
    (RATING_GROUPS[2]["min"], 1600, 1800, RATING_GROUPS[3]["min"]),
)
MAX_BAND = len(CUPS)
MAX_PLIES = 600


def band_index(elo: int | None) -> int:
    return rating_group_for(elo or START_RATING)["id"] - 1


def pvp_rating(current: int, proposed: int) -> int:
    """Glicko меняет очки внутри корзины. Открытый уровень сохраняется."""
    group = rating_group_for(current)
    floor = max(group["min"], min(current, START_RATING))
    return max(floor, min(proposed, group["max"]))


class InvalidMove(ValueError):
    pass


class BotUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Turn:
    moves: list[str]
    result: str | None  # win, loss, draw с точки зрения игрока


def choose_reply(board: chess.Board, level: int) -> chess.Move:
    """Рейтинг задаёт сервер. Используем тот же вызов Maia3, что в обычной игре."""
    from backend.api_gateway.routes.game import _ask_maia

    move = _ask_maia(board, level)
    if move is None or move not in board.legal_moves:
        raise BotUnavailable
    return move


def _result(board: chess.Board) -> str | None:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "draw" if len(board.move_stack) >= MAX_PLIES else None
    if outcome.winner is None:
        return "draw"
    return "win" if outcome.winner == chess.WHITE else "loss"


def play_turn(
    moves: list[str], uci: str, level: int,
    reply: Callable[[chess.Board, int], chess.Move] = choose_reply,
) -> Turn:
    """Один атомарный ход белых с ответом бота. Сбой бота не меняет партию."""
    board = chess.Board()
    for previous in moves:
        board.push_uci(previous)
    if board.turn != chess.WHITE or _result(board):
        raise InvalidMove("Партия уже закончена или сейчас ход соперника.")
    try:
        move = chess.Move.from_uci(uci)
    except ValueError as exc:
        raise InvalidMove("Некорректная запись хода.") from exc
    if move not in board.legal_moves:
        raise InvalidMove("Такой ход невозможен.")
    board.push(move)
    result = _result(board)
    if result is None:
        answer = reply(board.copy(), level)
        if answer is None or answer not in board.legal_moves:
            raise BotUnavailable
        board.push(answer)
        result = _result(board)
    return Turn([m.uci() for m in board.move_stack], result)


def advance(band: int, stage: int, result: str) -> tuple[int, int]:
    if not 0 <= band < MAX_BAND or not 0 <= stage < len(CUPS[band]):
        raise ValueError("Нет такого этапа турнира.")
    if result not in {"win", "loss", "draw", "resigned"}:
        raise ValueError("Неизвестный результат.")
    if result != "win":
        return band, stage
    if stage + 1 == len(CUPS[band]):
        return band + 1, 0
    return band, stage + 1
