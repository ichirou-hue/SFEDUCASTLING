"""Endpoint'ы сбора данных и парсинга PGN."""

import io
import json
from datetime import UTC, datetime

import chess
import chess.pgn
from backend.api_gateway.rate_limit import limiter
from fastapi import Request, Response, APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from backend.api_gateway.dependecies import get_current_admin, get_current_user
from backend.api_gateway.models import DatasetMoveRequest, PGNTextRequest
from backend.api_gateway.state import ensure_stockfish, stockfish_lock
from backend.api_gateway.upload_security import (
    PGN_MAX_BYTES,
    check_pgn_prefix,
    looks_like_svg,
    stream_upload_to_temp,
)
from backend.config.settings import settings
from backend.db.session import get_db
from backend.models.dataset_move import DatasetMove
from backend.models.user import User

router = APIRouter(tags=["data"])


def _analyse_move_with_stockfish(fen: str):
    """Считает эталонный ход Stockfish и оценку позиции.

    Две поисковые операции занимают около двух секунд. Обработчик ниже
    асинхронный, а расчёт раньше выполнялся прямо в нём и на всё это
    время останавливал event loop: запрос хода Maia3, который фронтенд
    отправляет сразу после хода игрока, стоял в очереди и ответ
    приходил через секунды. Теперь расчёт идёт в отдельном потоке,
    как и остальные обращения к движку.
    """

    stockfish = ensure_stockfish()
    if not stockfish:
        return None

    with stockfish_lock:
        stockfish.set_fen_position(fen)
        best_move = stockfish.get_best_move_time(1000)
        evaluation = stockfish.get_evaluation(searchtime=1000)

    return best_move, evaluation


def _normalize_legal_move(fen: str, move: str) -> str | None:
    """Приводит UCI/SAN-ход к UCI, если он легален на позиции; иначе None."""
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    try:
        m = chess.Move.from_uci(move)
        if m in board.legal_moves:
            return m.uci()
        # Превращение пешки присылают и без фигуры (e7e8): в легальных
        # ходах оно записано как e7e8q/e7e8r/... Берём ферзя, как и
        # интерфейс доски.
        if len(move) == 4 and chess.Move.from_uci(move + "q") in board.legal_moves:
            return move + "q"
    except ValueError:
        pass
    try:
        m = board.parse_san(move)
        if m in board.legal_moves:
            return m.uci()
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError):
        pass
    return None


@router.post("/api/save-move-to-dataset")
@limiter.limit("10/minute")
async def save_move_to_dataset(
    request: Request,
    response: Response,
    req: DatasetMoveRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Сохраняет ход пользователя в тренировочный датасет с оценкой Stockfish."""
    # user_id берём только из токена (IDOR: client-supplied id игнорируется),
    # а ход валидируем против позиции, чтобы в датасет не попадал мусор.
    legal_move = _normalize_legal_move(req.fen, req.move)
    if legal_move is None:
        raise HTTPException(status_code=422, detail="Ход не соответствует позиции")

    try:
        analysis = await run_in_threadpool(_analyse_move_with_stockfish, req.fen)
        if analysis is None:
            return {"error": "Stockfish не загружен"}

        stockfish_best, stockfish_eval = analysis

        row = DatasetMove(
            fen=req.fen,
            user_move=legal_move,
            stockfish_move=stockfish_best,
            stockfish_eval=stockfish_eval,
            user_id=user.id,
            game_id=req.game_id,
        )
        db.add(row)
        await db.commit()
        await db.refresh(row)

        total = await db.scalar(select(func.count(DatasetMove.id)))
        return {
            "status": "saved",
            "dataset_size": total,
            "data": {
                "fen": row.fen,
                "user_move": row.user_move,
                "stockfish_move": row.stockfish_move,
                "stockfish_eval": row.stockfish_eval,
                "user_id": row.user_id,
                "game_id": row.game_id,
                "timestamp": row.timestamp.isoformat() if row.timestamp else datetime.now(UTC).isoformat(),
            },
        }
    except Exception as e:
        return {"error": str(e)}


@router.get("/api/dataset/export")
async def export_dataset(
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(get_current_admin),
):
    """Выгружает весь датасет в формате NDJSON (по строке на объект).

    Каждая строка повторяет структуру объекта из старого dataset.jsonl,
    чтобы ML-пайплайн работал без изменений.
    """

    async def row_gen():
        result = await db.stream(select(DatasetMove).order_by(DatasetMove.id.asc()))
        async for row in result.scalars():
            ts = row.timestamp.isoformat() if row.timestamp else datetime.now(UTC).isoformat()
            payload = {
                "fen": row.fen,
                "user_move": row.user_move,
                "stockfish_move": row.stockfish_move,
                "stockfish_eval": row.stockfish_eval,
                "user_id": row.user_id,
                "game_id": row.game_id,
                "timestamp": ts,
            }
            yield json.dumps(payload, ensure_ascii=False) + "\n"

    return StreamingResponse(row_gen(), media_type="application/x-ndjson")


@router.post("/api/parse-pgn-text")
@limiter.limit("10/minute")
def parse_pgn_text(
    request: Request,
    response: Response,
    req: PGNTextRequest,
):
    """Разбирает PGN-текст, вставленный пользователем, в структурированный формат."""
    try:
        pgn_io = io.StringIO(req.pgn)
        game = chess.pgn.read_game(pgn_io)

        if not game:
            return {"error": "Не удалось распознать PGN. Проверьте формат."}

        headers = game.headers
        white = headers.get("White", "Unknown")
        black = headers.get("Black", "Unknown")
        result = headers.get("Result", "*")

        board = game.board()
        moves_list = []

        moves_list.append({
            "fen": board.fen(),
            "move": "start",
            "move_number": 0,
            "turn": "white",
        })

        move_number = 1

        for move in game.mainline_moves():
            fen_before = board.fen()
            san = board.san(move)
            turn_color = "white" if board.turn == chess.WHITE else "black"

            moves_list.append({
                "fen": fen_before,
                "move": san,
                "move_number": move_number,
                "turn": turn_color,
                "uci": move.uci(),
            })

            board.push(move)

            if turn_color == "black":
                move_number += 1

        moves_list.append({
            "fen": board.fen(),
            "move": "end",
            "move_number": move_number,
            "turn": "white" if board.turn == chess.WHITE else "black",
        })

        return {
            "games_count": 1,
            "games": [{
                "id": 1,
                "white": white,
                "black": black,
                "result": result,
                "date": headers.get("Date", "?"),
                "opening": headers.get("Opening", "?"),
                "moves": moves_list,
            }],
        }

    except Exception:
        return {"error": "Ошибка парсинга PGN"}


@router.post("/api/parse-pgn")
@limiter.limit("10/minute")
async def parse_pgn(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    _actor: User = Depends(get_current_user),
):
    """Разбирает только настоящий PGN; загрузка ограничена 5 МиБ."""
    filename = (file.filename or "").replace("\\", "/").split("/")[-1]
    if not filename.lower().endswith(".pgn"):
        await file.close()
        raise HTTPException(status_code=415, detail="Разрешены только файлы .pgn")

    path, _size, prefix = await stream_upload_to_temp(
        file, max_bytes=PGN_MAX_BYTES, suffix=".pgn",
    )
    try:
        check_pgn_prefix(prefix)
        raw = path.read_bytes()  # уже проверенные <= 5 МиБ
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")  # совместимость со старыми PGN
        if looks_like_svg(raw[:16384]):
            raise HTTPException(status_code=415, detail="Загрузка SVG запрещена")
        pgn_io = io.StringIO(text)
        games = []
        total_moves = 0
        while len(games) < settings.data.max_games_to_parse:
            game = chess.pgn.read_game(pgn_io)
            if game is None:
                break
            if game.errors:
                raise HTTPException(status_code=422, detail="В PGN найдены некорректные ходы")
            headers = game.headers
            board = game.board()
            moves_list = [{"fen": board.fen(), "move": "start", "move_number": 0, "turn": "white"}]
            move_number = 1
            for move in game.mainline_moves():
                total_moves += 1
                if total_moves > 50000:
                    raise HTTPException(status_code=413, detail="Слишком много ходов в PGN")
                fen_before = board.fen()
                san = board.san(move)
                color = "white" if board.turn == chess.WHITE else "black"
                moves_list.append({"fen": fen_before, "move": san, "move_number": move_number,
                                   "turn": color, "uci": move.uci()})
                board.push(move)
                if color == "black":
                    move_number += 1
            if len(moves_list) == 1:
                raise HTTPException(status_code=422, detail="Партия PGN не содержит ходов")
            moves_list.append({"fen": board.fen(), "move": "end", "move_number": move_number,
                               "turn": "white" if board.turn == chess.WHITE else "black"})
            games.append({"id": len(games) + 1, "white": headers.get("White", "Unknown"),
                          "black": headers.get("Black", "Unknown"),
                          "result": headers.get("Result", "*"),
                          "date": headers.get("Date", "?"),
                          "opening": headers.get("Opening", "?"), "moves": moves_list})
        if not games:
            raise HTTPException(status_code=415, detail="Файл не содержит корректных партий PGN")
        return {"games_count": len(games), "games": games}
    finally:
        path.unlink(missing_ok=True)
