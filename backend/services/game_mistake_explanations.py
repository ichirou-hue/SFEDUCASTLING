"""Проверяемые объяснения лучших ходов для новичков.

Stockfish сообщает качество, но не шахматную причину оценки. Этот модуль
описывает только факты из исходной FEN: взятие, шах, защиту, угрозы
незащищённым фигурам, контроль центра и непосредственный мат.

Никаких запросов к LLM и дополнительных обращений к движку: результат
воспроизводим и не может «галлюцинировать» о несуществующих ходах.
"""

from __future__ import annotations

import chess


_NAMES = {
    chess.PAWN: ("пешка", "пешку"),
    chess.KNIGHT: ("конь", "коня"),
    chess.BISHOP: ("слон", "слона"),
    chess.ROOK: ("ладья", "ладью"),
    chess.QUEEN: ("ферзь", "ферзя"),
    chess.KING: ("король", "короля"),
}
_CENTRE = {chess.D4, chess.E4, chess.D5, chess.E5}
_IMPORTANT = {chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN}


def _piece_name(piece: chess.Piece, *, accusative: bool = False) -> str:
    return _NAMES[piece.piece_type][1 if accusative else 0]


def _after(board: chess.Board, move: chess.Move) -> chess.Board:
    next_board = board.copy(stack=False)
    next_board.push(move)
    return next_board


def _mate_in_one(board: chess.Board) -> str | None:
    """Только математически проверяемый немедленный мат, без угадывания PV."""
    for move in board.legal_moves:
        after = _after(board, move)
        if after.is_checkmate():
            return board.san(move)
    return None


def _unprotected_pieces(board: chess.Board, owner: chess.Color) -> list[tuple[int, chess.Piece]]:
    result = []
    for sq, piece in board.piece_map().items():
        if piece.color != owner or piece.piece_type == chess.KING:
            continue
        if board.is_attacked_by(not owner, sq) and not board.is_attacked_by(owner, sq):
            result.append((sq, piece))
    return result


def explain_recommended_move(
    fen_before: str,
    best_uci: str,
    *,
    attempted_uci: str | None = None,
    original_uci: str | None = None,
) -> dict:
    """Структурированное объяснение без выдуманной причинно-следственной связи.

    Все move strings проверяются на легальность. Наличие проверенных фактов
    НЕ доказывает, что только они вызвали числовое преимущество Stockfish.
    Поле ``basis`` подчёркивает это ограничение для UI.
    """
    board = chess.Board(fen_before)
    if not board.is_valid():
        raise ValueError("Некорректная шахматная позиция")
    best = chess.Move.from_uci(best_uci)
    if best not in board.legal_moves:
        raise ValueError("Рекомендованный ход невозможен в данной позиции")
    own = board.turn
    after = _after(board, best)
    san = board.san(best)
    piece = board.piece_at(best.from_square)
    assert piece is not None
    destination = chess.square_name(best.to_square)
    origin = chess.square_name(best.from_square)
    details: list[str] = []
    key_reason: str | None = None

    if after.is_checkmate():
        key_reason = (
            f"Ход {san} сразу ставит мат: король соперника под шахом, "
            "и у соперника нет ни одного разрешённого ответа. Это выигрыш партии."
        )
    elif best.promotion is not None:
        promoted = _NAMES[best.promotion][1] if best.promotion else "новую фигуру"
        key_reason = (
            f"Пешка дошла до последней горизонтали и превращается в {promoted}. "
            "Ты получаешь новую фигуру вместо пешки."
        )
    elif board.is_castling(best):
        key_reason = (
            "Ты делаешь рокировку: король уходит из центра, а ладья перемещается "
            "ближе к игре. Это помогает организовать защиту короля."
        )
    elif board.is_capture(best):
        captured_square = best.to_square
        if board.is_en_passant(best):
            captured_square = chess.square(
                chess.square_file(best.to_square), chess.square_rank(best.from_square)
            )
        victim = board.piece_at(captured_square)
        if victim:
            key_reason = (
                f"Ходом {san} ты сразу берёшь {_piece_name(victim, accusative=True)} "
                f"соперника на {chess.square_name(captured_square)}. "
                "У соперника становится на одну фигуру меньше, хотя он может ответить взятием."
            )

    if after.is_check() and not after.is_checkmate():
        details.append(
            "Ты ставишь шах. Король соперника обязан уйти из-под удара, "
            "либо соперник должен закрыться или забрать атакующую фигуру."
        )

    if piece.piece_type == chess.PAWN and best.to_square in _CENTRE:
        attacked = sorted(chess.square_name(sq) for sq in after.attacks(best.to_square))
        details.append(
            f"Пешка идёт с {origin} на {destination}, одну из центральных клеток доски. "
            f"Оттуда она атакует {', '.join(attacked)}: если соперник поставит туда фигуру, "
            "пешка сможет её взять (при отсутствии других ограничений). "
            "Контроль центра часто помогает остальным фигурам действовать свободнее."
        )
    elif piece.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        original_start = {
            chess.WHITE: {chess.B1, chess.G1, chess.C1, chess.F1, chess.A1, chess.H1},
            chess.BLACK: {chess.B8, chess.G8, chess.C8, chess.F8, chess.A8, chess.H8},
        }
        if best.from_square in original_start[own] and best.to_square not in original_start[own]:
            details.append(
                f"Ты выводишь {_piece_name(piece, accusative=True)} с начального поля {origin} "
                f"на {destination}, чтобы фигура могла участвовать в игре."
            )
        if best.to_square in _CENTRE:
            details.append(
                f"Фигура оказывается на центральной клетке {destination}, "
                "откуда может воздействовать на несколько направлений доски."
            )

    # Только реально атакуемые фигуры соперника (не фантазируем взятие).
    threatened = []
    for sq in sorted(after.attacks(best.to_square)):
        enemy = after.piece_at(sq)
        if enemy and enemy.color != own and enemy.piece_type in _IMPORTANT:
            threatened.append(f"{_piece_name(enemy, accusative=True)} на {chess.square_name(sq)}")
    if threatened:
        details.append(
            "Перемещённая фигура теперь атакует " + " и ".join(threatened[:2])
            + ". Это означает угрозу взятия, но не обязательно выигрыш фигуры: "
            "соперник может её защитить или отвести."
        )

    # Новая защита ранее висевшей фигуры (именно поле атаковано до и после).
    defended = []
    for sq, friend in board.piece_map().items():
        if (friend.color != own or friend.piece_type == chess.KING
                or sq in (best.from_square, best.to_square)):
            continue
        if (board.is_attacked_by(not own, sq) and not board.is_attacked_by(own, sq)
                and after.piece_at(sq) == friend
                and after.is_attacked_by(not own, sq) and after.is_attacked_by(own, sq)):
            defended.append(f"{_piece_name(friend, accusative=True)} на {chess.square_name(sq)}")
    if defended:
        details.append(
            "До хода у соперника была возможность атаковать "
            + " и ".join(defended[:2])
            + " без защиты другой твоей фигурой. Теперь эта фигура получила защиту."
        )

    if key_reason is None:
        if details:
            key_reason = details.pop(0)
        else:
            key_reason = (
                f"Stockfish предлагает ход {san}: {_piece_name(piece).capitalize()} "
                f"переходит с {origin} на {destination}. "
                "Немедленного взятия или мата нет. Преимущество может проявиться "
                "через несколько ответных ходов соперника."
            )

    comparison = None
    other_uci = attempted_uci if attempted_uci and attempted_uci != best_uci else original_uci
    if other_uci and other_uci != best_uci:
        try:
            other = chess.Move.from_uci(other_uci)
            if other in board.legal_moves:
                other_san = board.san(other)
                after_other = _after(board, other)
                mate = _mate_in_one(after_other)
                best_mate = _mate_in_one(after)
                if mate and not best_mate:
                    comparison = (
                        f"После хода {other_san} соперник может сразу поставить мат "
                        f"ходом {mate}. После {san} такого немедленного мата нет."
                    )
                else:
                    bad_dangers = _unprotected_pieces(after_other, own)
                    good_squares = {sq for sq, _ in _unprotected_pieces(after, own)}
                    highlighted = [(sq, p) for sq, p in bad_dangers if sq not in good_squares]
                    if highlighted:
                        sq, danger = max(highlighted, key=lambda x: x[1].piece_type)
                        comparison = (
                            f"После {other_san} твоя фигура ({_piece_name(danger)}) на "
                            f"{chess.square_name(sq)} остаётся под ударом соперника "
                            "без защиты другой фигурой. После рекомендованного хода "
                            "этой конкретной уязвимости на указанной клетке нет."
                        )
                    else:
                        comparison = (
                            f"Ход {other_san} разрешён правилами, но Stockfish оценивает "
                            f"его хуже, чем {san}. По проверяемым событиям одного хода "
                            "нельзя надёжно назвать единственную причину разницы."
                        )
        except ValueError:
            comparison = None

    return {
        "title": f"Что даёт ход {san}?",
        "summary": key_reason,
        "facts": details[:3],
        "comparison": comparison,
        "tip": "Смотри на три вещи: что твой ход атакует, что защищает и чем сможет ответить соперник.",
        "basis": "Факты проверены по позиции; они не обязательно объясняют всю оценку Stockfish.",
    }
