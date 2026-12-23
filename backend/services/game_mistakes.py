"""Игровые ошибки: консервативная тема, серверная оценка переигрывания.

Вся оценка в cp *от белых*. Перевод в перспективу игрока делается
только для разницы и интерфейса. Score/класс согласованы с win_probability.
"""

from __future__ import annotations

import chess

from backend.analysis.engine_eval import ensure_single_line, position_eval
from backend.analysis.win_probability import classify, move_accuracy, player_win_percent
from backend.api_gateway.state import ensure_stockfish, stockfish_lock

SEARCH_MS = 400
_SUCCESS_CLASSES = {"best", "excellent", "good"}


class MistakeEngineUnavailable(RuntimeError):
    pass


def classify_game_mistake_topic(
    fen_before: str, played_uci: str, eval_after_cp: float, mate: int | None = None,
) -> tuple[str | None, str]:
    """Только проверяемые признаки. Обычная потеря оценки => *не* тема.

    king-safety: подтверждённая движком матовая угроза соперника после ошибки.
    tactics: после ошибки появилась новая явно беззащитная и атакованная
    ладья/ферзь. Иные причины без дополнительной проверки не маркируются.
    """
    try:
        before = chess.Board(fen_before)
        move = chess.Move.from_uci(played_uci)
        if move not in before.legal_moves:
            return None, "unclassified"
        own = before.turn
        sign = 1 if own == chess.WHITE else -1
        after = before.copy(stack=False)
        after.push(move)
        if mate is not None and eval_after_cp * sign < 0:
            return "king-safety", "forced_mate_against_player"

        for sq, piece in after.piece_map().items():
            if piece.color != own or piece.piece_type not in (chess.ROOK, chess.QUEEN):
                continue
            hanging_after = after.is_attacked_by(not own, sq) and not after.is_attacked_by(own, sq)
            if not hanging_after:
                continue
            old_piece = before.piece_at(sq)
            hanging_before = (
                old_piece is not None and old_piece.color == own
                and before.is_attacked_by(not own, sq) and not before.is_attacked_by(own, sq)
            )
            if not hanging_before:
                return "tactics", "newly_hanging_major_piece"
    except (ValueError, AssertionError):
        pass
    return None, "unclassified"


def evaluate_replay(fen_before: str, attempted_uci: str) -> dict:
    """Best-vs-played на одной исходной FEN; без совпадения UCI как критерия.

    Функция синхронна — endpoint выполняет её в threadpool. Для поиска
    используется единственный общий Stockfish и его thread lock.
    """
    try:
        board = chess.Board(fen_before)
        move = chess.Move.from_uci(attempted_uci)
    except (ValueError, TypeError) as exc:
        raise ValueError("Некорректная позиция или UCI") from exc
    if not board.is_valid() or move not in board.legal_moves:
        raise ValueError("Недопустимый ход в сохранённой позиции")
    own = board.turn
    san = board.san(move)

    try:
        engine = ensure_stockfish()
        if engine is None:
            raise MistakeEngineUnavailable("Stockfish недоступен")
        with stockfish_lock:
            ensure_single_line(engine)
            engine.update_engine_parameters({"UCI_LimitStrength": False})
            engine.set_fen_position(board.fen())
            best_uci = engine.get_best_move_time(SEARCH_MS)
        if not best_uci:
            raise MistakeEngineUnavailable("Движок не нашёл лучший ход")
        best_move = chess.Move.from_uci(best_uci)
        if best_move not in board.legal_moves:
            raise MistakeEngineUnavailable("Движок вернул недопустимый ход")
        best_san = board.san(best_move)

        best_board = board.copy(stack=False)
        best_board.push(best_move)
        best_cp, best_mate = position_eval(engine, best_board, SEARCH_MS)
        attempted_board = board.copy(stack=False)
        attempted_board.push(move)
        if move == best_move:
            attempted_cp, attempted_mate = best_cp, best_mate
        else:
            attempted_cp, attempted_mate = position_eval(engine, attempted_board, SEARCH_MS)
    except MistakeEngineUnavailable:
        raise
    except Exception as exc:
        raise MistakeEngineUnavailable("Не удалось оценить ход Stockfish") from exc

    best_win = player_win_percent(best_cp, own)
    attempted_win = player_win_percent(attempted_cp, own)
    grade = classify(best_win, attempted_win)
    sign = 1 if own == chess.WHITE else -1
    return {
        "attempted_uci": move.uci(),
        "attempted_san": san,
        "best_move_uci": best_move.uci(),
        "best_move_san": best_san,
        "best_eval_cp": round(best_cp, 1),
        "best_mate": best_mate,
        "eval_after_cp": round(attempted_cp, 1),
        "mate": attempted_mate,
        "eval_player_cp": round(attempted_cp * sign, 1),
        "best_eval_player_cp": round(best_cp * sign, 1),
        "loss_vs_best": round(max(0.0, (best_cp - attempted_cp) * sign), 1),
        "score": round(move_accuracy(best_win, attempted_win), 1),
        "classification": grade,
        "successful_move": grade in _SUCCESS_CLASSES,
    }


def topic_game_totals(rows: list) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Одна ошибка => один отрицательный сигнал, одно решение => положительный.

    При 10 повторных успешных попытках в теме останется всего один сигнал
    успешного исправления этой же ошибки (строка GameMistake.status).
    """
    stats: dict[str, dict[str, int]] = {}
    summary = {"total": 0, "blunders": 0, "practiced": 0, "solved": 0, "unclassified": 0, "remaining": 0}
    for mistake in rows:
        summary["total"] += 1
        if mistake.classification == "blunder":
            summary["blunders"] += 1
        if mistake.status != "new":
            summary["practiced"] += 1
        if mistake.status == "solved":
            summary["solved"] += 1
        else:
            summary["remaining"] += 1
        if not mistake.topic_slug:
            summary["unclassified"] += 1
            continue
        s = stats.setdefault(mistake.topic_slug, {"mistakes": 0, "blunders": 0, "practiced": 0, "solved": 0})
        s["mistakes"] += 1
        if mistake.classification == "blunder":
            s["blunders"] += 1
        if mistake.status != "new":
            s["practiced"] += 1
        if mistake.status == "solved":
            s["solved"] += 1
    return stats, summary
