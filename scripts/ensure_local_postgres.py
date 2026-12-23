"""Reuse the configured local PostgreSQL endpoint or start its Windows cluster."""

import os
import subprocess
import time
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy.engine import make_url


def main() -> int:
    url = make_url(os.getenv("DATABASE_URL") or dotenv_values(".env").get("DATABASE_URL") or "sqlite:///")
    if url.get_backend_name() != "postgresql" or url.host not in ("127.0.0.1", "localhost", "::1"):
        return 0

    root = Path(os.environ["ProgramFiles"]) / "PostgreSQL/18"
    ctl = root / "bin/pg_ctl.exe"
    ready = root / "bin/pg_isready.exe"
    data = root / "data"
    port = str(url.port or 5432)
    if not ready.is_file():
        print(f"PostgreSQL tools not found in {root / 'bin'}")
        return 1

    def probe(timeout):
        return subprocess.run(
            [ready, "-h", url.host, "-p", port, "-t", str(timeout),
             "-U", url.username or "postgres", "-d", url.database or "postgres"],
            stdout=subprocess.DEVNULL,
        ).returncode

    state = probe(2)
    if state == 0:
        print(f"Using PostgreSQL at {url.host}:{port}")
        return 0
    if not ctl.is_file() or not (data / "PG_VERSION").is_file():
        print(f"PostgreSQL unavailable at {url.host}:{port}. Check the configured database.")
        return 1

    def control(*args):
        return subprocess.run([ctl, *args, "-D", data], stdout=subprocess.DEVNULL).returncode

    status = control("status")
    if status == 3 and state == 2:
        # Never start a second cluster or override its configured port.
        configured = subprocess.check_output(
            [root / "bin/postgres.exe", "-D", data, "-C", "port"], text=True
        ).strip()
        if configured != port:
            print(f"Configured endpoint uses {port}, Windows cluster uses {configured}. Check DATABASE_URL.")
            return 1
        print("Starting local PostgreSQL 18...", flush=True)
        control("start", "-w", "-t", "30")
    elif status != 0 and state != 1:
        print(f"Cannot determine PostgreSQL cluster status ({status}).")
        return 1

    # A service or another launcher may have started it between the checks.
    for _ in range(10):
        if probe(1) == 0:
            return 0
        time.sleep(0.5)
    print(f"PostgreSQL unavailable at {url.host}:{port}. Check {data / 'log'} and the port owner.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
