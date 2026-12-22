"""Оценка позиции через Stockfish (общая для разбора и записи партий).

``position_eval`` возвращает оценку в сантипешках от лица белых и мат
от лица белых. Мат сводится к ``±MATE_CP``: для шкалы и точности важно
только то, что позиция решена, а не число ходов до мата.
"""

from __future__ import annotations

import chess

from backend.analysis.win_probability import MATE_CP
from backend.api_gateway.state import stockfish_lock

# Сколько времени движок думает над одной позицией, мс. Один полуход -
# один поиск. Это верхняя граница: короткие партии получают её целиком,
# длинные - меньше, см. ``search_time_for_game``.
DEFAULT_SEARCH_MS = 300

# Суммарный бюджет времени движка на разбор одной партии, мс. Раньше
# каждая позиция получала фиксированные 300 мс, и партия на 100+ полуходов
# разбиралась больше минуты. Теперь время на позицию подбирается под
# длину партии, чтобы разбор укладывался в этот бюджет.
TOTAL_REVIEW_BUDGET_MS = 24_000

# Нижняя граница времени поиска на позицию: на очень длинных партиях
# быстрее 150 мс оценка начинает шуметь и классификация ходов плывёт.
# Качество на этой границе компенсирует многопоточный движок
# (Threads > 1 в настройках Stockfish): за те же 150-220 мс он успевает
# примерно ту же глубину, что один поток раньше давал за 300 мс.
# Бюджет при этом перестаёт быть потолком: партии длиннее ~160 полуходов
# упираются в пол и считаются дольше (600 полуходов - около 90 с).
MIN_REVIEW_SEARCH_MS = 150


def search_time_for_game(plies: int) -> int:
    """Время поиска на одну позицию под длину партии.

    Короткие партии (примерно до 80 полуходов) получают
    ``DEFAULT_SEARCH_MS`` на позицию, как раньше. Для длинных время на
    позицию уменьшается так, чтобы весь разбор уложился в
    ``TOTAL_REVIEW_BUDGET_MS``, но не опускается ниже
    ``MIN_REVIEW_SEARCH_MS``. На партиях длиннее ~160 полуходов срабатывает
    пол, и суммарное время снова растёт линейно от длины.
    """
    count = max(1, int(plies))
    per_ply = TOTAL_REVIEW_BUDGET_MS // count
    return max(MIN_REVIEW_SEARCH_MS, min(DEFAULT_SEARCH_MS, per_ply))


def ensure_single_line(engine) -> None:
    """Ставит движку MultiPV = 1 перед серией оценок.

    ``get_evaluation`` возвращает оценку из последней строки ``info``.
    Если у движка включён MultiPV, последняя строка - это худший из
    показанных ходов, и оценка позиции уезжает на несколько пешек.
    """
    multipv: int | None = None

    try:
        multipv = int(engine.get_engine_parameters().get("MultiPV", 1))
    except Exception:  # pragma: no cover - зависит от версии обёртки
        try:
            multipv = int(engine.get_parameters().get("MultiPV", 1))
        except Exception:
            multipv = None

    if multipv == 1:
        return

    try:
        engine.update_engine_parameters({"MultiPV": 1})
    except Exception:  # pragma: no cover - зависит от версии обёртки
        try:
            engine._set_option("MultiPV", 1)
            engine._is_ready()
        except Exception:
            pass


def position_eval(
    engine,
    board: chess.Board,
    search_time_ms: int = DEFAULT_SEARCH_MS,
) -> tuple[float, int | None]:
    """Оценка позиции: (сантипешки от лица белых, мат от лица белых).

    Мат приходит числом ходов: положительное - мат ставят белые,
    отрицательное - чёрные, 0 - на доске уже мат. ``None`` - мата нет.
    Для расчётов мат равен ``±MATE_CP``.

    Завершённые позиции не отправляем в движок: на мате движок всё равно
    не даёт содержательной оценки, а на ничьей она равна нулю.
    """
    if board.is_checkmate():
        return (MATE_CP, 0) if board.turn == chess.BLACK else (-MATE_CP, 0)
    if board.is_game_over(claim_draw=False):
        return 0.0, None

    with stockfish_lock:
        engine.set_fen_position(board.fen())
        evaluation = engine.get_evaluation(searchtime=search_time_ms)

    sign = 1.0 if board.turn == chess.WHITE else -1.0

    if evaluation and evaluation.get("type") == "mate":
        mate = int(evaluation.get("value") or 0)
        direction = 1.0 if mate > 0 else -1.0
        return direction * sign * MATE_CP, mate * int(sign)

    cp = float(evaluation.get("value") or 0) * sign
    return cp, None


def _best_move_from_last_search(engine) -> str | None:
    """Лучший ход из последнего поиска ``get_evaluation``.

    ``python-stockfish`` складывает сырой вывод последнего поиска в
    ``_raw_stockfish_output['get_evaluation']``, включая строку ``bestmove``.
    Читаем её и возвращаем UCI хода (или None, если хода нет или на доске мат).
    """
    raw = getattr(engine, "_raw_stockfish_output", None)
    lines = (raw or {}).get("get_evaluation") or []
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith("bestmove"):
            parts = stripped.split()
            if len(parts) >= 2 and parts[1] != "(none)":
                return parts[1]
            return None
    return None


def position_analysis(
    engine,
    board: chess.Board,
    search_time_ms: int = DEFAULT_SEARCH_MS,
) -> tuple[float, int | None, str | None]:
    """Оценка позиции + лучший ход за один поиск: (cp, mate, best_uci).

    Полный аналог ``position_eval``, но дополнительно вынимает рекомендованный
    движком ход из того же поиска (строки ``bestmove``). Это позволяет разбору
    партии показать стрелку лучшего продолжения без отдельного поиска.
    """
    if board.is_checkmate():
        if board.turn == chess.BLACK:
            return MATE_CP, 0, None
        return -MATE_CP, 0, None
    if board.is_game_over(claim_draw=False):
        return 0.0, None, None

    with stockfish_lock:
        engine.set_fen_position(board.fen())
        evaluation = engine.get_evaluation(searchtime=search_time_ms)
        best_uci = _best_move_from_last_search(engine)

    sign = 1.0 if board.turn == chess.WHITE else -1.0

    if evaluation and evaluation.get("type") == "mate":
        mate = int(evaluation.get("value") or 0)
        direction = 1.0 if mate > 0 else -1.0
        return direction * sign * MATE_CP, mate * int(sign), best_uci

    cp = float(evaluation.get("value") or 0) * sign
    return cp, None, best_uci
