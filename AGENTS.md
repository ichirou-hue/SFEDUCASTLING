# AGENTS.md

AI chess platform: FastAPI backend (Python 3.14) serving a built React 19 + Vite frontend, plus an `ml/` research stack. The working contour is `backend/` + `frontend/` + `ml/`. Several top-level dirs are stubs (`analysis/`, `input_gateway/`, `reasoning/`, `memory/`, `evaluation/`, `backend/async_queue/`, `backend/monitoring/`); don't assume they contain real logic.

## Commands

Run from repo root with `.venv` active.

- Server: `python -m backend.app` — always `-m`, never `python backend/app.py` (project root must be in `sys.path`). Serves built frontend from `frontend/dist/` on http://127.0.0.1:8005.
- One-shot setup: `run.bat` (Windows) / `bash run.sh` (Linux/macOS) — venv, deps, `.env`, migrations, server.
- Database: `python -m scripts.init_db` (applies `alembic upgrade head`). Flags: `--admin <login> <pass>`, `--check`. Seed the course: `python -m backend.services.training_seed` (idempotent).
- Frontend: `cd frontend && npm install && npm run build` (produces `dist/` that the backend serves; CI uses `npm ci`). Dev: `npm run dev` on :5173, proxies `/api` -> :8005.

## Environment

- Config = `backend/config/settings.py` (pydantic-settings) + `.env` at repo root. **`.env.example` is referenced by README/run.sh but is NOT committed** — `run.sh`'s `cp .env.example .env` fails on a clean checkout; `run.bat` writes a minimal `.env` itself. Defaults work out of the box (SQLite `backend.db`).
- Key vars: `DATABASE_URL` (default `sqlite+aiosqlite:///.../backend.db`; PostgreSQL = `postgresql+asyncpg://...`), `JWT_SECRET_KEY`, `MAIA3_*`, `GIGACHESS_BASE_URL`, `STOCKFISH_PATH`.

## Dependencies

- Python >= 3.14 (CI pins 3.14). `requirements.txt` = full (torch, CV, ML deps); `requirements-runtime.txt` = minimal runtime; `requirements-ci.txt` = runtime + pytest/ruff (what CI installs). `pyproject.toml`/`uv.lock` exist but CI uses pip.
- Maia3 is a git submodule installed editable (`-e ./maia3` in requirements.txt). Run `git submodule update --init maia3` **before** `pip install`, or the install fails on the empty dir.

## Architecture

- `backend/api_gateway/routes/` = one FastAPI router per domain (auth, chat, game, analysis, training, learning, admin, health, ...). `backend/services/` = business logic. `backend/models/` = SQLAlchemy ORM. `backend/db/` = async session factory.
- Singleton engine/model managers (Stockfish, Maia3, GigaChess, puzzles, openings, LLaVA) live in `backend/api_gateway/state.py`.
- `backend/app.py` mounts `frontend/dist` with an SPA fallback: any non-`/api` 404 returns `index.html`.
- Async SQLAlchemy 2 throughout; timestamps stored in UTC, local calendar day computed in app code (`backend/services/local_time.py`).

## Migrations

- Alembic; versions in `alembic/versions/` (~40, with many merge revisions). The DB URL comes from settings/`.env`, not `alembic.ini` (its `sqlalchemy.url` is a placeholder). `python -m scripts.init_db` is the canonical apply; CI runs `python -m alembic upgrade head` against PostgreSQL.

## API conventions

- Error shape is **not uniform**. Strict errors raise `HTTPException` -> `{"detail": ...}` (400/401/403/404/409/422/503). "Soft" errors (Stockfish uninitialized, puzzles not loaded, LLaVA offline) return HTTP 200 with an `error` field. Handle both.
- Roles `guest`/`learner`/`admin` derive solely from `users.role` (default `learner`), enforced by `require_roles(...)` in `backend/api_gateway/dependecies.py` (note the misspelled filename, no "n").
- FEN is validated via `python-chess`; malformed FEN -> 422.

## Tests

- `pytest` from repo root (coverage is wired via pyproject `addopts`). Requires full deps installed plus a migrated DB at `DATABASE_URL` (CI applies migrations first against PostgreSQL; locally defaults to SQLite).
- Single test: `pytest tests/routes/test_game.py::TestLegalMoves::test_valid_start_position`.
- Importing `backend.app` spins up engine singletons; `tests/conftest.py` sets `MAIA3_PRELOAD=0` to keep Maia3/torch out of tests — don't remove it.
- CI (`.github/workflows/ci.yml`) order of record: `ruff` (only 2 files) -> `alembic upgrade head` -> `pytest` -> frontend `npm ci`/`test`/`build` -> Playwright e2e -> `python scripts/release_manifest.py`.

## Tooling

- lint/format: ruff; types: mypy; both configured in `pyproject.toml` (line length 120, double quotes). The `src`/`known-first-party` lists include stale top-level paths and a typo (`learninig_system`) — real code lives under `backend/`, `tests/`, `scripts/`, `ml/`.