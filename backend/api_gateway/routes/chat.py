"""Endpoint'ы чата: приём комментариев от LLM/пользователя и выдача их во фронтенд.

Сообщения хранятся в PostgreSQL (таблица chat_messages) и опрашиваются
фронтендом через /api/chat/messages?after=<id>.
"""

import re
import time

import chess
from backend.api_gateway.rate_limit import limiter
from fastapi import Request, Response, APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from backend.api_gateway.dependecies import get_current_user, get_optional_current_user
from backend.api_gateway.models import ChatAskRequest
from backend.api_gateway.sanitize import sanitize_text
from backend.api_gateway.state import (
    ensure_stockfish,
    get_chat_fallback,
    get_gigachess,
    stockfish_lock,
)
from backend.config.settings import settings
from backend.db.session import get_db
from backend.models.chat_message import ChatMessage
from backend.models.user import User
from backend.services.ai_error_log import new_ai_request_id, record_ai_error
from backend.services.opening_explorer import explore, resolve_opening

from backend.llm.board_reply import LEGAL, MOVE_REQUEST, SQUARE, TURN, board_reply, definition

router = APIRouter(tags=["chat"])


BOARD_MARKER = re.compile(r"\[ДОСКА:([^\[\]]{1,160})\]", re.IGNORECASE)

# Вопрос про дебют: тогда в контекст добавляется топовое продолжение книги.
_OPENING_QUESTION = re.compile(r"дебют|открыт|теори|начал", re.IGNORECASE)


_POSITION_KEYWORDS = {
    "ход", "ходить", "сделать", "продолжить", "что делать", "что сыгр",
    "позиция", "положение", "лучший", "оценка", "выигр", "проигр",
    "мат", "вилка", "связка", "жертв", "пешка", "ферзь", "король",
    "конь", "слон", "ладь", "рокировка", "дебют", "эндшпиль", "миттельшпиль",
    "теоретич", "фигур", "белых", "чёрных", "за белых", "за чёрных",
    "ходить", "какой ход", "что поставить", "удар", "тактика",
}

_NON_POSITION_KEYWORDS = {
    "привет", "здравств", "добрый день", "добрый вечер", "как дела",
    "спасибо", "пока", "до свидания", "кто ты", "как тебя зовут",
    "что ты умееш", "зачем", "расскажи о себе", "погода", "новости",
    "музыка", "фильм", "книга", "что делаешь", "анекдот",
}


def _mentions_position(message: str) -> bool:
    """Определяет, относится ли вопрос к текущей позиции/ходу.

    Легкая эвристика по ключевым словам:
    - признаки «про позицию» (ход, фигуры, выигрыш, оценка и т.д.);
    - признаки «не про позицию» (приветствие, бытовая тема).
    Если обе группы не совпали — считаем, что вопрос не про позицию,
    чтобы доска не «прилипала» к не-шахматным репликам.
    """
    if MOVE_REQUEST.search(message) or SQUARE.fullmatch(message.strip()):
        return True
    text = message.lower()

    if any(k in text for k in _POSITION_KEYWORDS):
        return True

    if any(k in text for k in _NON_POSITION_KEYWORDS):
        return False

    # Словесное «что мне делать с этой позицией?» без прямых маркеров —
    # ловим вопросами про доску/прогресс.
    if any(w in text for w in ("доска", "на доске", "партию", "играю", "у меня")):
        return True

    return False


def _best_move_arrow(fen: str) -> dict | None:
    """Настоящий лучший ход Stockfish для позиции (детерминированная стрелка).

    Ответ LLM может называть несуществующие ходы, поэтому стрелка на доске
    всегда берётся из Stockfish, а не из текста модели.
    """
    stockfish = ensure_stockfish()
    if stockfish is None:
        return None

    try:
        board = chess.Board(fen)
    except ValueError:
        return None

    try:
        with stockfish_lock:
            stockfish.set_fen_position(board.fen())
            move_uci = stockfish.get_best_move()

        if not move_uci:
            return None

        move = chess.Move.from_uci(move_uci)
        if move not in board.legal_moves:
            return None

        return {
            "uci": move.uci(),
            "san": board.san(move),
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
        }
    except Exception:
        return None


def extract_board_fen(text: str) -> tuple[str, str | None]:
    """Извлекает из текста маркер `[ДОСКА: <FEN>]`.

    Модель добавляет его в конец ответа, когда хочет показать
    позицию на доске. Маркер вырезается из текста, а FEN валидируется
    через python-chess. Некорректный FEN игнорируется — маркер
    остаётся в тексте как есть.

    Returns:
        (текст без маркера, валидный FEN или None).
    """
    clean = text
    fen = None

    match = BOARD_MARKER.search(clean)
    if match:
        candidate = match.group(1).strip()
        try:
            fen = chess.Board(candidate).fen()
        except ValueError:
            return clean.strip(), None
        clean = clean.replace(match.group(0), "")

    return clean.strip(), fen


class IngestMessage(BaseModel):
    """Запрос: сообщение от LLM или пользователя."""
    message: str = Field(..., min_length=1, max_length=4000)
    role: str = Field(default="assistant", pattern="^(user|assistant)$")


@router.post("/api/chat/ingest")
async def ingest_comment(
    req: IngestMessage,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Принимает сообщение и сохраняет его в чате владельца."""
    # Сообщение всегда привязывается к текущему аккаунту; роль внешнего
    # источника не доверяем - пользователь пишет как user (pentest 3.4).
    message = ChatMessage(role="user", text=sanitize_text(req.message), user_id=user.id)
    db.add(message)
    await db.commit()
    total = await db.scalar(
        select(func.count(ChatMessage.id)).where(ChatMessage.user_id == user.id)
    )
    return {"ok": True, "count": total}


@router.get("/api/chat/messages")
async def get_chat_messages(
    after: int = 0,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Отдаёт сообщения текущего пользователя с id > `after` (для опроса)."""
    rows = (
        await db.execute(
            select(ChatMessage)
            .where(ChatMessage.user_id == user.id, ChatMessage.id > after)
            .order_by(ChatMessage.id.asc())
        )
    ).scalars().all()
    return {
        "messages": [
            {"id": m.id, "role": m.role, "text": m.text, "ts": m.ts}
            for m in rows
        ]
    }


@router.get("/api/chat/messages/count")
async def get_messages_count(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Возвращает текущее количество сообщений пользователя (для опроса)."""
    total = await db.scalar(
        select(func.count(ChatMessage.id)).where(ChatMessage.user_id == user.id)
    )
    return {"count": total}


SYSTEM_PROMPT = (
    "Ты - шахматный ассистент SFEDUCASTLING.\n"
    "Отвечай на русском языке. Кратко и по существу.\n\n"
    "Не используй длинные и типографские тире. При необходимости ставь обычный дефис (-).\n"
    "Если пользователь здоровается или спрашивает не о шахматах, ответь "
    "дружелюбно и мягко направь к шахматам.\n"
    "Если вопрос о шахматах, отвечай с опорой на позицию (FEN).\n"
    "Если в контексте указан дебют позиции, используй именно его название. "
    "Не отвечай, что дебют не найден, если название дано в контексте.\n"
    "Если в контексте указан лучший ход Stockfish, рекомендуй именно его и не "
    "предлагай другой ход: стрелка на доске всегда показывает этот ход.\n"
    "Если в контексте указано «Топовое продолжение дебюта», рекомендуй именно "
    "этот ход как продолжение и не придумывай другой.\n\n"
    "Когда полезно показать шахматную позицию, добавь в самый конец ответа "
    "отдельной строкой маркер доски:\n"
    "[ДОСКА: <FEN>]\n"
    "Например: [ДОСКА: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1]\n"
    "Правила использования маркера:\n"
    "- ход за ходом показывай позиции (начальная и после каждого хода);\n"
    "- перед маркером оставляй перевод строки, после него ничего не пиши;\n"
    "- не выдумывай FEN, бери только реальную позицию из контекста или "
    "производи её из уже сыгранных ходов.\n"
    "- если позиция не нужна, не добавляй маркер вовсе."
)


def _opening_fact(fen: str, moves: list[str] | None) -> str | None:
    """Название дебюта одной строкой для промпта чата."""
    try:
        opening = resolve_opening(fen, moves)
    except Exception:
        return None
    if not opening:
        return None
    title = opening.get("name_ru") or opening.get("name") or ""
    if not title:
        return None
    eco = opening.get("eco") or ""
    fact = f"{title} ({eco})" if eco else title
    if opening.get("off_book"):
        fact += "; позиция уже вне книги дебютов, название взято по ходу партии"
    return fact


def _opening_tip(fen: str, moves: list[str] | None) -> str | None:
    """Топовое продолжение дебюта одной строкой для промпта чата.

    Берём первое продолжение локальной базы (без сети, чтобы ответ чата не
    зависел от Lichess) и книжную линию от текущей позиции.
    """
    try:
        data = explore(fen, limit=1, online=False, history=moves)
        top_move = data.get("top_move") or None
        if not top_move:
            return None
        san = top_move.get("san") or ""
        if not san:
            return None

        title = top_move.get("name_ru") or top_move.get("name") or ""
        line = f"Топовое продолжение дебюта: {san}"
        if title:
            line += f" ({title})"
        top_line = data.get("top_line") or []
        if len(top_line) > 1:
            line += "; линия: " + " ".join(str(move) for move in top_line)
        return line
    except Exception:
        return None


def _chat_engines() -> list[tuple[str, object]]:
    """Возвращает доступные LLM-клиенты в порядке приоритета.

    Пока в .env задан резервный провайдер и включён ``prefer``, чат
    сначала идёт в него, а основная модель остаётся запасным вариантом.
    Это позволяет быстро вернуть работоспособность, не удаляя
    конфигурацию Gigachess.
    """

    primary = get_gigachess()
    fallback = get_chat_fallback()

    if settings.chat_fallback.prefer and fallback is not None:
        ordered = [
            ("fallback", fallback),
            ("gigachess", primary),
        ]
    else:
        ordered = [
            ("gigachess", primary),
            ("fallback", fallback),
        ]

    return [
        (name, engine)
        for name, engine in ordered
        if engine is not None
    ]


from backend.api_gateway.usage import quota
from fastapi import Depends as UsageDepends

@router.post("/api/chat/ask", dependencies=[UsageDepends(quota("chat"))])
@limiter.limit("30/minute")
async def chat_ask(
    request: Request,
    response: Response,
    req: ChatAskRequest,
    db: AsyncSession = Depends(get_db),
    user=Depends(get_optional_current_user),
):
    """Задаёт вопрос AI-ассистенту с учётом позиции на доске.

    Вопрос пользователя и ответ ассистента сохраняются в chat_messages
    с привязкой к аккаунту (если залогинен), чтобы история не терялась.
    """
    uid = user.id if user else None
    request_id = new_ai_request_id()

    db.add(ChatMessage(role="user", text=sanitize_text(req.message), user_id=uid))

    # Лучший ход считает сервер, а не модель: стрелка под доской и текст
    # подсказки должны называть один и тот же ход. Раньше модель предлагала
    # свой ход, а стрелка показывала ход Stockfish - «подсказка в чате» и
    # «подсказка под доской» расходились.
    position_arrow = None
    glossary = definition(req.message)
    fact_request = any(pattern.fullmatch(req.message.strip()) for pattern in (SQUARE, TURN, LEGAL))
    opening_request = re.fullmatch(r"(?:как называется|какой (?:это|сейчас)|что за) дебют[?!. ]*", req.message.strip(), re.I)
    show_arrow = not any((glossary, fact_request, opening_request))
    if show_arrow and not req.is_greeting and req.fen.strip() and _mentions_position(req.message):
        try:
            chess.Board(req.fen)
        except ValueError:
            position_arrow = None
        else:
            position_arrow = await run_in_threadpool(_best_move_arrow, req.fen)

    engines = _chat_engines()
    if not engines:
        record_ai_error(
            component="chat",
            provider="config",
            category="not_configured",
            message=(
                "AI не подключён: не заданы GIGACHESS_BASE_URL "
                "или CHAT_FALLBACK__API_KEY в .env."
            ),
            endpoint="/api/chat/ask",
            user_id=uid,
            request_id=request_id,
        )
        reply_text = (
            "AI не подключён. Проверьте GIGACHESS_BASE_URL "
            "или CHAT_FALLBACK__API_KEY в .env."
        )
    else:
        if req.is_greeting:
            user_content = req.message
        else:
            user_content = f"Текущая позиция (FEN): {req.fen}\n"
            if req.moves:
                user_content += f"История ходов: {' '.join(req.moves[-10:])}\n"
            # Дебют считает сервер по базе ECO, а не модель: так ответ про
            # дебют не превращается в «Дебют не найден в базе», даже когда
            # последний ход вывел партию из книги.
            opening = _opening_fact(req.fen, req.moves)
            if opening:
                user_content += f"Дебют: {opening}\n"
            # Топовое продолжение книги нужно только для вопросов про дебют:
            # на вопрос «что делать в позиции» отвечает Stockfish.
            if req.fen.strip() and _OPENING_QUESTION.search(req.message):
                try:
                    chess.Board(req.fen)
                except ValueError:
                    pass
                else:
                    tip = _opening_tip(req.fen, req.moves)
                    if tip:
                        user_content += f"{tip}\n"
            if position_arrow:
                user_content += (
                    f"Лучший ход Stockfish: {position_arrow['san']} "
                    f"({position_arrow['uci']})\n"
                )
            user_content += f"Вопрос: {req.message}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        reply_text = None

        for attempt_index, (name, engine) in enumerate(engines, start=1):
            model_messages = messages
            if getattr(engine, "model", None) == "qwen3-1.7b-chess" and not req.is_greeting:
                verified = glossary or board_reply(req.message, req.fen, position_arrow)
                if opening_request and opening:
                    verified = opening
                if verified:
                    reply_text = verified
                    break
                model_messages = [
                    {"role": "system", "content": "Ты шахматный тренер. Ответь кратко по-русски. Не выдумывай ходы."},
                    {"role": "user", "content": user_content if _mentions_position(req.message) else req.message},
                ]
            started_at = time.perf_counter()
            try:
                # engine.chat - блокирующий HTTP-вызов; в async-эндпоинте
                # его нельзя звать напрямую, иначе он замораживает event loop.
                candidate = await run_in_threadpool(
                    lambda e=engine: e.chat(
                        model_messages,
                        temperature=0.3 if req.is_greeting else 0.2,
                        max_tokens=300 if req.is_greeting else 700,
                    )
                )
            except Exception as e:
                # Один провайдер упал - пробуем следующий, чтобы чат
                # ответил хотя бы через резервную модель.
                print(f"[Chat] {name} error: {e}")
                record_ai_error(
                    component="chat",
                    provider="chat_fallback" if name == "fallback" else name,
                    message=str(e),
                    exc=e,
                    endpoint="/api/chat/ask",
                    user_id=uid,
                    request_id=request_id,
                    meta={
                        "attempt": attempt_index,
                        "duration_ms": int((time.perf_counter() - started_at) * 1000),
                        "model": getattr(engine, "model", None),
                    },
                )
                continue

            if candidate and candidate.strip():
                reply_text = candidate
                break

        if reply_text is None:
            reply_text = "Извините, AI временно недоступен. Попробуйте позже."

    reply_text, board_fen = extract_board_fen(reply_text)

    # Если модель не приложила свою позицию — показываем активную позицию
    # игрока ТОЛЬКО когда вопрос относится к шахматной позиции на доске.
    # Это убирает «прилипание» доски к не-шахматным репликам (погода, привет).
    if (
        board_fen is None
        and not glossary
        and not req.is_greeting
        and req.fen.strip()
        and (fact_request or _mentions_position(req.message))
    ):
        try:
            board_fen = chess.Board(req.fen).fen()
        except ValueError:
            board_fen = None

    db.add(ChatMessage(role="assistant", text=sanitize_text(reply_text), user_id=uid))
    await db.commit()

    arrow = None
    if show_arrow and board_fen is not None:
        # Позиция из маркера модели может отличаться от доски игрока:
        # стрелку считаем заново только для неё, иначе переиспользуем
        # ход, который уже назвали модели в контексте.
        if (
            position_arrow is not None
            and req.fen.strip()
            and board_fen == chess.Board(req.fen).fen()
        ):
            arrow = position_arrow
        else:
            arrow = await run_in_threadpool(_best_move_arrow, board_fen)

    return {"reply": reply_text, "fen": board_fen, "arrow": arrow}
