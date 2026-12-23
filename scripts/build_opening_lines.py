"""Сборка базы теоретических линий дебютов для «Разбора партии».

Источник — открытая база ``lichess-org/chess-openings``
(``backend/knowledge/openings.json``). Скрипт берёт по одной самой
глубокой линии на каждое семейство дебюта, отбирает самые крупные
семейства и сохраняет компактный файл ``backend/knowledge/opening_lines.json``
для дебютного слоя разбора (отклонения от теории, подсказка «ожидался ход»,
статистика продолжений).

Каждая линия переигрывается через ``python-chess``: ходы, SAN и FEN
считаются заново, поэтому в файл не может попасть нелегальная или
рассинхронизированная линия. Дополнительно:

- ``--online`` обогащает линию популярностью из статистики мастеров
  Lichess (через ``opening_explorer``); без сети поле просто не
  заполняется;
- ``--validate`` прогоняет конечную позицию через Stockfish и записывает
  оценку (``eval_cp`` / ``mate``). Без движка шаг пропускается.

Скрипт детерминированный: при тех же входных данных результат совпадает.
Запуск из корня проекта (с активным venv)::

    python scripts/build_opening_lines.py
    python scripts/build_opening_lines.py --limit 40 --online --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from backend.knowledge.openings_ru import translate_opening_name  # noqa: E402

DEFAULT_SOURCE = ROOT / "backend" / "knowledge" / "openings.json"
DEFAULT_OUT = ROOT / "backend" / "knowledge" / "opening_lines.json"
SCHEMA_VERSION = 1
DEFAULT_LIMIT = 60
DEFAULT_MIN_PLIES = 8
VALIDATE_SEARCH_MS = 200


def _family_key(name: str) -> str:
    """Семейство дебюта: часть названия до уточнения через двоеточие."""
    return (name or "").split(":", 1)[0].strip().lower()


def _candidate_families(
    openings: list[dict],
    *,
    min_plies: int,
) -> list[dict]:
    """Самые крупные семейства и самая глубокая линия каждого."""
    families: dict[str, dict] = {}
    for entry in openings:
        moves = entry.get("moves") or []
        name = entry.get("name") or ""
        if len(moves) < min_plies or not name:
            continue

        key = _family_key(name)
        if not key:
            continue

        current = families.get(key)
        if current is None:
            families[key] = {
                "family": key,
                "eco": entry.get("eco") or "",
                "name": name,
                "name_ru": translate_opening_name(name) or "",
                "source_pgn": entry.get("pgn") or "",
                "source_moves": list(moves),
                "members": 1,
            }
            continue

        current["members"] += 1
        if len(moves) > len(current["source_moves"]) or (
            len(moves) == len(current["source_moves"])
            and (entry.get("eco") or "") < current["eco"]
        ):
            current.update(
                {
                    "eco": entry.get("eco") or "",
                    "name": name,
                    "name_ru": translate_opening_name(name) or "",
                    "source_pgn": entry.get("pgn") or "",
                    "source_moves": list(moves),
                }
            )

    candidates = list(families.values())
    # Сначала крупные семейства (много вариаций в базе), при равенстве —
    # более глубокая линия, затем стабильный ключ для детерминизма.
    candidates.sort(
        key=lambda item: (
            -int(item["members"]),
            -len(item["source_moves"]),
            item["family"],
        )
    )
    return candidates


def _replay_line(source_moves: list[str]) -> dict | None:
    """Переигрывает линию, возвращает нормализованные поля или ``None``."""
    board = chess.Board()
    uci_moves: list[str] = []
    san_moves: list[str] = []
    fens: list[str] = []

    for token in source_moves:
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            return None
        if move not in board.legal_moves:
            return None
        san = board.san(move)
        uci_moves.append(move.uci())
        san_moves.append(san)
        board.push(move)
        fens.append(board.fen())

    if not uci_moves:
        return None
    return {
        "moves": uci_moves,
        "san": san_moves,
        "fens": fens,
        "plies": len(uci_moves),
        "final_fen": fens[-1],
    }


def _pgn_from_san(san_moves: list[str]) -> str:
    parts: list[str] = []
    for index, san in enumerate(san_moves):
        if index % 2 == 0:
            parts.append(f"{index // 2 + 1}.")
        parts.append(san)
    return " ".join(parts)


def _masters_games(entry: dict) -> int | None:
    """Сколько партий мастеров прошло дальше по линии (Lichess, до 8 ply)."""
    try:
        from backend.services.opening_explorer import fetch_masters
    except Exception:
        return None

    board = chess.Board()
    moves = entry["moves"]
    probe = min(len(moves) - 1, 8)
    for index in range(probe):
        try:
            board.push(chess.Move.from_uci(moves[index]))
        except ValueError:
            return None

    try:
        payload = fetch_masters(board.fen(), limit=20)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    next_uci = moves[probe] if probe < len(moves) else None
    if next_uci is None:
        return int(payload.get("games") or 0)
    for move in payload.get("moves") or []:
        if isinstance(move, dict) and move.get("uci") == next_uci:
            return int(move.get("white") or 0) + int(move.get("draws") or 0) + int(
                move.get("black") or 0
            )
    return 0


def _validate_with_engine(entry: dict, *, search_ms: int = VALIDATE_SEARCH_MS) -> dict | None:
    """Оценка конечной позиции линии от лица белых; ``None`` если движка нет."""
    try:
        from backend.analysis.engine_eval import ensure_single_line, position_eval
        from backend.api_gateway.state import ensure_stockfish, stockfish_lock
    except Exception:
        return None

    engine = ensure_stockfish()
    if engine is None:
        return None
    try:
        board = chess.Board(entry["final_fen"])
        with stockfish_lock:
            ensure_single_line(engine)
            cp, mate = position_eval(engine, board, search_ms)
    except Exception:
        return None

    result: dict = {"eval_cp": round(float(cp), 1)}
    if mate is not None:
        result["mate"] = int(mate)
    return result


def build_lines(
    openings: list[dict],
    *,
    limit: int = DEFAULT_LIMIT,
    min_plies: int = DEFAULT_MIN_PLIES,
    online: bool = False,
    validate: bool = False,
) -> list[dict]:
    """Отбирает и нормализует линии; возвращает список словарей."""
    lines: list[dict] = []
    for candidate in _candidate_families(openings, min_plies=min_plies)[: max(0, limit)]:
        replayed = _replay_line(candidate["source_moves"])
        if replayed is None:
            continue

        entry: dict = {
            "id": f"{candidate['eco'].lower()}-{candidate['family'].replace(' ', '-')}",
            "eco": candidate["eco"],
            "name": candidate["name"],
            "name_ru": candidate["name_ru"],
            "plies": replayed["plies"],
            "pgn": _pgn_from_san(replayed["san"]),
            "moves": replayed["moves"],
            "san": replayed["san"],
            "fens": replayed["fens"],
            "final_fen": replayed["final_fen"],
            "book_weight": int(candidate["members"]),
        }
        if online:
            games = _masters_games(entry)
            if games is not None:
                entry["masters_games"] = games
        if validate:
            evaluation = _validate_with_engine(entry)
            if evaluation is not None:
                entry["eval_cp"] = evaluation["eval_cp"]
                if "mate" in evaluation:
                    entry["mate"] = evaluation["mate"]
        lines.append(entry)

    lines.sort(key=lambda item: (item["eco"], item["name"], item["id"]))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--min-plies", type=int, default=DEFAULT_MIN_PLIES)
    parser.add_argument(
        "--online",
        action="store_true",
        help="обогатить линии популярностью из статистики мастеров Lichess",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="оценить конечные позиции линий через Stockfish (если движок доступен)",
    )
    args = parser.parse_args()

    raw = json.loads(Path(args.source).read_text(encoding="utf-8"))
    openings = raw.get("openings") if isinstance(raw, dict) else raw
    if not isinstance(openings, list) or not openings:
        raise SystemExit("В источнике нет списка openings")

    lines = build_lines(
        openings,
        limit=args.limit,
        min_plies=args.min_plies,
        online=args.online,
        validate=args.validate,
    )
    if not lines:
        raise SystemExit("Не удалось собрать ни одной линии")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "source": "derived from lichess-org/chess-openings (backend/knowledge/openings.json)",
        "lines": lines,
    }
    out_path = Path(args.out)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"[OpeningLines] Записано {len(lines)} линий в {out_path}")


if __name__ == "__main__":
    main()
