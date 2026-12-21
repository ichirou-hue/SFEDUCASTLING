import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import chess
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.db.base import Base
from backend.models.game import Game, GameMove
from backend.models.user import User
from backend.services.opening_explorer import resolve_opening
from backend.services.phase_accuracy import (
    DECIDED_WIN_PERCENT,
    MIN_SCORED_MOVES,
    _phase_for_position,
    _player_color,
    build_phase_accuracy,
    load_user_phase_accuracy,
)


START_FEN = chess.STARTING_FEN
ENDGAME_FEN = "8/8/8/8/8/8/4K3/6Rk w - - 0 11"
V2 = {"model": "win_probability"}

# Ранний размен ферзей: ферзей нет, но остались четыре ладьи, слоны и кони.
NO_QUEENS_FEN = "r3k2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R3K2R w KQkq - 6 8"
# Ферзей нет, но материал перекошен: у белых 13 очков (две ладьи и конь),
# у чёрных 16 - по 13 очкам на сторону эндшпиль не начинается.
ONE_SIDED_MATERIAL_FEN = "rn1bk2r/8/8/8/8/8/8/R3K1NR w - - 0 22"
KNOWLEDGE_FILE = (
    Path(__file__).resolve().parents[2] / "backend" / "knowledge" / "openings.json"
)


def knowledge_openings() -> list[dict] | None:
    """Записи книги дебютов из файла базы знаний."""
    if not KNOWLEDGE_FILE.exists():
        return None
    try:
        data = json.loads(KNOWLEDGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data.get("openings") or None


def book_fen_after_open_ply(last_fullmove: int = 12) -> str | None:
    """FEN книжной позиции на нужном полном ходу (или ``None``, если книги нет)."""
    openings = knowledge_openings()
    if not openings:
        return None
    for entry in openings:
        fens = entry.get("fens") or []
        moves = entry.get("moves") or []
        if len(fens) < 2 or not moves:
            continue
        board = chess.Board()
        try:
            for uci in moves[: len(fens) - 1]:
                board.push_uci(uci)
        except ValueError:
            continue
        if board.fullmove_number != last_fullmove:
            continue
        if board.board_fen() != fens[-1].split()[0]:
            continue
        try:
            if not resolve_opening(board.fen()):
                continue
        except Exception:
            return None
        return board.fen()
    return None


def move(
    move_no: int,
    turn: str,
    classification: str | None = "best",
    fen: str = START_FEN,
    ev_before: float | None = 0.0,
    ev_after: float | None = 0.0,
    eval_raw: dict | None = None,
):
    return SimpleNamespace(
        move_no=move_no,
        turn=turn,
        classification=classification,
        fen=fen,
        ev_before=ev_before,
        ev_after=ev_after,
        eval_raw=V2 if eval_raw is None else eval_raw,
    )


def test_phase_boundaries_use_fullmove_and_material():
    assert _phase_for_position(START_FEN, 20) == "opening"
    assert _phase_for_position(START_FEN, 21) == "middlegame"
    assert _phase_for_position(ENDGAME_FEN, 21) == "endgame"


def test_queen_trade_early_is_not_endgame():
    # Размен ферзей оставляет на доске четыре ладьи, по слону и по два коня.
    queenless = chess.Board(NO_QUEENS_FEN)
    assert not queenless.pieces(chess.QUEEN, chess.WHITE)
    assert not queenless.pieces(chess.QUEEN, chess.BLACK)

    # 8-й полный ход (полуход 15): по правилу это ещё дебют, но главное -
    # один размен ферзей больше не отправляет партию в эндшпиль.
    assert _phase_for_position(NO_QUEENS_FEN, 15) == "opening"
    # Та же позиция на 12-м полном ходу и вне книги - миттельшпиль:
    # прежнее правило объявляло эндшпиль на любом ходу без ферзей.
    assert _phase_for_position(NO_QUEENS_FEN, 23) == "middlegame"


def test_book_position_after_tenth_move_stays_opening(monkeypatch):
    from backend import api_gateway

    openings = knowledge_openings()
    if not openings:
        pytest.skip("книга дебютов не найдена")
    # Тест не зависит от загрузки приложения: база подставляется напрямую.
    monkeypatch.setattr(api_gateway.state, "knowledge_base", {"openings": openings})

    fen = book_fen_after_open_ply(12)
    if fen is None:
        pytest.skip("в книге нет позиции на 12-м полном ходу")
    # Тест сам убеждается, что позиция книжная: иначе он проверял бы не то.
    assert resolve_opening(fen)

    # Полный ход 12 (полуход 23) - уже за прежней границей дебюта.
    assert _phase_for_position(fen, 23) == "opening"


def test_one_sided_material_is_not_endgame():
    board = chess.Board(ONE_SIDED_MATERIAL_FEN)
    white_material = (
        len(board.pieces(chess.ROOK, chess.WHITE)) * 5
        + len(board.pieces(chess.KNIGHT, chess.WHITE)) * 3
        + len(board.pieces(chess.BISHOP, chess.WHITE)) * 3
    )
    black_material = (
        len(board.pieces(chess.ROOK, chess.BLACK)) * 5
        + len(board.pieces(chess.KNIGHT, chess.BLACK)) * 3
        + len(board.pieces(chess.BISHOP, chess.BLACK)) * 3
    )
    # Ферзей нет: у белых 13 очков, у чёрных больше. Прежнее правило
    # объявляло эндшпиль по одному отсутствию ферзей, новое смотрит
    # на материал каждой стороны.
    assert not board.pieces(chess.QUEEN, chess.WHITE)
    assert not board.pieces(chess.QUEEN, chess.BLACK)
    assert white_material == 13
    assert black_material == 16

    assert _phase_for_position(ONE_SIDED_MATERIAL_FEN, 43) == "middlegame"


def test_errors_per_100_moves_counts_errors_over_scored_moves():
    game = SimpleNamespace(
        result="1-0",
        white="player",
        black="AI",
        moves=[
            # Живые ходы: одна грубая ошибка на четыре оценённых хода - 25 %.
            move(1, "w"),
            move(3, "w", ev_before=0.0, ev_after=-500.0),
            move(5, "w"),
            move(7, "w"),
        ],
    )

    opening = build_phase_accuracy([game])["phases"][0]

    assert opening["moves_scored"] == 4
    assert opening["errors"]["blunder"] == 1
    assert opening["errors_per_100_moves"] == 25.0


def test_errors_per_100_moves_is_none_without_scored_moves():
    game = SimpleNamespace(
        result="1-0",
        white="player",
        black="AI",
        moves=[move(1, "w", ev_before=None, ev_after=None)],
    )

    phases = build_phase_accuracy([game])["phases"]

    assert all(phase["moves_scored"] == 0 for phase in phases)
    assert all(phase["errors_per_100_moves"] is None for phase in phases)
    assert "opening_rule" in build_phase_accuracy([])["method"]
    assert "endgame_rule" in build_phase_accuracy([])["method"]


def test_accuracy_uses_win_percent_not_stored_classification():
    game = SimpleNamespace(
        result="1-0",
        white="AI",
        black="player",
        moves=[
            move(1, "w"),  # ход соперника
            # Чёрные теряют больше четырёх пешек: с 50 % до ~17 %.
            move(2, "b", classification="best", ev_before=0.0, ev_after=430.0),
            move(4, "b"),
            move(6, "b"),
        ],
    )

    result = build_phase_accuracy([game])
    opening = result["phases"][0]

    assert result["games_analyzed"] == 1
    assert opening["moves_total"] == 3
    assert opening["moves_evaluated"] == 3
    assert opening["moves_scored"] == 3
    # Хранимый класс best не должен завышать точность: ход пересчитан
    # по оценкам и попал в грубые ошибки.
    assert opening["errors"]["blunder"] == 1
    assert opening["accuracy_percent"] is not None
    assert opening["accuracy_percent"] < 70


def test_decided_positions_are_scored_by_centipawn_loss():
    # Белые в +9 пешек: у чёрных вероятность победы ниже предела.
    # Такие ходы не выпадают из этапа - они оцениваются потерей
    # в сантипешках, иначе эндшпиль оставался бы без процента.
    decided_before = 900.0
    game = SimpleNamespace(
        result="1-0",
        white="AI",
        black="player",
        moves=[
            move(2, "b", ev_before=decided_before, ev_after=decided_before),
            move(4, "b", ev_before=decided_before, ev_after=decided_before),
            move(6, "b", ev_before=decided_before, ev_after=decided_before + 400.0),
        ],
    )

    opening = build_phase_accuracy([game])["phases"][0]

    assert opening["moves_evaluated"] == 3
    assert opening["moves_decided"] == 3
    assert opening["moves_scored"] == 3
    # Два спокойных хода - 100 %, потеря четырёх пешек - зевок.
    assert opening["errors"]["blunder"] == 1
    assert opening["accuracy_percent"] is not None
    assert opening["accuracy_percent"] < 70
    assert MIN_SCORED_MOVES == 3
    assert DECIDED_WIN_PERCENT == 15.0


def test_endgame_gets_accuracy_even_in_lost_game():
    # Партия потеряна раньше, эндшпиль доигран без ошибок: этап получает
    # процент, а не пустоту, и видно, что потеряно было не здесь.
    game = SimpleNamespace(
        result="1-0",
        white="AI",
        black="player",
        moves=[
            move(21, "b", fen=ENDGAME_FEN, ev_before=800.0, ev_after=800.0),
            move(23, "b", fen=ENDGAME_FEN, ev_before=800.0, ev_after=790.0),
            move(25, "b", fen=ENDGAME_FEN, ev_before=790.0, ev_after=800.0),
        ],
    )

    phases = {phase["key"]: phase for phase in build_phase_accuracy([game])["phases"]}

    assert phases["endgame"]["moves_total"] == 3
    assert phases["endgame"]["moves_decided"] == 3
    assert phases["endgame"]["accuracy_percent"] is not None
    assert phases["endgame"]["accuracy_percent"] > 90


def test_moves_without_eval_are_reported_separately():
    game = SimpleNamespace(
        result="1-0",
        white="player",
        black="AI",
        moves=[
            move(1, "w", ev_before=None, ev_after=None),
            # Старая модель оценки: значения несопоставимы, не используем.
            move(
                3,
                "w",
                ev_before=100.0,
                ev_after=-300.0,
                eval_raw={"best_uci": "e2e4"},
            ),
            move(5, "w"),
        ],
    )

    opening = build_phase_accuracy([game])["phases"][0]

    assert opening["moves_total"] == 3
    assert opening["moves_evaluated"] == 1
    assert opening["moves_without_eval"] == 2
    assert opening["moves_scored"] == 1
    assert opening["accuracy_percent"] is None


def test_unfinished_games_are_ignored():
    game = SimpleNamespace(result="*", white="player", black="AI", moves=[move(1, "w")])

    result = build_phase_accuracy([game])

    assert result["games_analyzed"] == 0
    assert result["phases"][0]["moves_total"] == 0
    assert result["phases"][0]["accuracy_percent"] is None


# --- PvP-партии в профиле этапов ---

PLAYER_ID = 771001
RIVAL_ID = 771002


@pytest.fixture()
def pvp_database(tmp_path):
    """Отдельная SQLite-база: PvP-партии кладутся прямо в Game/GameMove."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///" + str(tmp_path / "phase-pvp.db"), poolclass=NullPool
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def setup():
        async with engine.begin() as connection:
            await connection.run_sync(
                lambda sync: Base.metadata.create_all(
                    sync, tables=[User.__table__, Game.__table__, GameMove.__table__]
                )
            )
        async with factory() as db:
            db.add_all([
                User(id=PLAYER_ID, login="phase-player", password_hash="test"),
                User(id=RIVAL_ID, login="phase-rival", password_hash="test"),
            ])
            await db.commit()

    asyncio.run(setup())
    yield factory
    asyncio.run(engine.dispose())


def store_pvp_game(factory, *, scored: bool, player_is_white: bool) -> None:
    """Сохраняет PvP-партию; ``scored`` ставит оценки ходов движком."""
    async def write():
        async with factory() as db:
            game = Game(
                user_id=PLAYER_ID,
                white="phase-player" if player_is_white else "phase-rival",
                black="phase-rival" if player_is_white else "phase-player",
                result="1-0",
                status="checkmate",
                elo=None,
                engine="pvp",
                meta={
                    "pvp_game_id": f"phase{int(scored)}{int(player_is_white)}",
                    "white_user_id": PLAYER_ID if player_is_white else RIVAL_ID,
                    "black_user_id": RIVAL_ID if player_is_white else PLAYER_ID,
                },
            )
            db.add(game)
            await db.flush()
            for index, turn in enumerate(("w", "b", "w", "b"), start=1):
                db.add(GameMove(
                    game_id=game.id,
                    move_no=index,
                    fen=START_FEN,
                    uci="e2e4" if turn == "w" else "e7e5",
                    # Соперник играет так же плохо, как игрок: если его
                    # ходы попадут в счёт, это сразу видно по числам.
                    turn=turn,
                    classification="best",
                    ev_before=0.0,
                    ev_after=0.0,
                    eval_raw=V2 if scored else None,
                ))
            await db.commit()

    asyncio.run(write())


def load_report(factory):
    async def read():
        async with factory() as db:
            return await load_user_phase_accuracy(db, user_id=PLAYER_ID)

    return asyncio.run(read())


def test_pvp_game_without_evaluations_is_ignored(pvp_database):
    # PvP пишется без оценок: точность по этапам считать не из чего.
    store_pvp_game(pvp_database, scored=False, player_is_white=True)

    report = load_report(pvp_database)

    assert report["games_analyzed"] == 0
    assert report["phases"][0]["moves_total"] == 0
    assert report["phases"][0]["accuracy_percent"] is None


def test_pvp_game_with_evaluations_counts_only_player_moves(pvp_database):
    # Игрок в этой партии чёрный: ходы белых (соперника) не считаются.
    store_pvp_game(pvp_database, scored=True, player_is_white=False)

    report = load_report(pvp_database)
    opening = report["phases"][0]

    assert report["games_analyzed"] == 1
    assert opening["moves_total"] == 2
    assert opening["moves_evaluated"] == 2
    assert opening["moves_scored"] == 2


def test_pvp_player_side_comes_from_meta(pvp_database, monkeypatch):
    import backend.services.phase_accuracy as phase_accuracy

    seen: list = []

    def capture(games):
        seen.extend(games)
        return {"games_analyzed": 0, "phases": []}

    monkeypatch.setattr(phase_accuracy, "build_phase_accuracy", capture)
    store_pvp_game(pvp_database, scored=True, player_is_white=False)

    load_report(pvp_database)

    # Сторону задаёт meta.black_user_id, а не имена white/black.
    assert [game.player_side for game in seen] == ["b"]


def test_player_color_prefers_pvp_side_over_names():
    pvp_game = SimpleNamespace(white="phase-rival", black="phase-player", player_side="b")

    assert _player_color(pvp_game) == chess.BLACK
    # Без player_side работает прежнее правило по именам.
    assert _player_color(SimpleNamespace(white="AI", black="player")) == chess.BLACK
