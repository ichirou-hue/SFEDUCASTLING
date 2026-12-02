#!/usr/bin/env python3
"""Read-only inspection of Python logging/print sites in GigaChess.

The report is a static triage checklist, NOT proof all runtime sinks are clean.
It deliberately never reads .env, files from data/, or any user/token values.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{call_name(node.value)}.{node.attr}"
    return ""


def main():
    parser = argparse.ArgumentParser(description="Report potentially sensitive logging calls")
    parser.add_argument("--output", default="", help="Optional local report path")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]
    backend = root / "backend"
    if not backend.is_dir():
        raise SystemExit("Not in GigaChess repository")

    files = sorted(backend.rglob("*.py"))
    sites = []
    candidates = []
    request_headers = []
    keywords = re.compile(r"(?i)authorization|cookie|request\.headers|request\.scope|(?:bearer|headers|access_token|refresh_token|request\.body)")
    log_methods = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
    for path in files:
        content = path.read_text(encoding="utf-8-sig", errors="replace")
        try:
            parsed = ast.parse(content, filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(parsed):
            if isinstance(node, ast.Attribute) and node.attr == "headers" and call_name(node.value) in {"request", "req"}:
                request_headers.append((path.relative_to(root).as_posix(), node.lineno))
            if not isinstance(node, ast.Call):
                continue
            name = call_name(node.func)
            if name != "print" and name.split(".")[-1] not in log_methods:
                continue
            location = (path.relative_to(root).as_posix(), node.lineno, name)
            sites.append(location)
            snippet = ast.get_source_segment(content, node) or ""
            if keywords.search(snippet):
                candidates.append((*location, " ".join(snippet.split())[:180]))

    summary = [
        "GigaChess: static review of console/logging calls",
        f"Python files scanned: {len(files)}",
        f"print()/logger calls found: {len(sites)}",
        f"Request-header object accesses found: {len(request_headers)}",
        f"Logging calls to inspect manually: {len(candidates)}",
        "",
        "DIRECT REQUEST HEADER ACCESSES:",
        *(f"{f}:{line}" for f, line in request_headers),
        "",
        "POSSIBLY SENSITIVE LOGGING (manual review needed):",
        *(f"{f}:{line} [{func}] {snippet}" for f, line, func, snippet in candidates),
        "",
        "LIMITATION: direct stdout writes, native modules, proxies, cloud loggers,",
        "previously saved logs and non-Python logging sinks require a separate audit.",
    ]
    report = "\n".join(summary) + "\n"
    print(report)
    if args.output:
        destination = pathlib.Path(args.output)
        destination.write_text(report, encoding="utf-8")
        print("Saved:", destination)


if __name__ == "__main__":
    main()
