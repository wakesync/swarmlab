#!/usr/bin/env python3
"""Tamper-evident deterministic gate runner for SwarmLab.

Inspired by dmarzzz/OpenSwarm's receipt-verified gate pattern:
- Hashes src/, tests/, scripts/, and root manifests before and after each gate.
- Fails if a gate mutates source trees or writes __pycache__ / bytecode into them.
- Emits structured JSON receipts under .runs/gates/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parent.parent
WATCHED_DIRS = ("src", "tests", "scripts")
WATCHED_FILES = ("pyproject.toml", "AGENTS.md", "README.md")
FORBIDDEN_ARTIFACTS = ("__pycache__", ".pytest_cache", ".ruff_cache")


class CommandResult(TypedDict):
    cmd: list[str]
    returncode: int
    stdout: str
    stderr: str


class GateResult(TypedDict, total=False):
    gate: str
    ok: bool
    error: str
    duration_seconds: float
    before_sha256: str
    after_sha256: str
    tree_clean: bool
    artifact_violations: list[str]
    commands: list[CommandResult]
    timestamp_utc: str


def _tree_digest() -> tuple[str, list[str]]:
    hasher = hashlib.sha256()
    violations: list[str] = []
    entries: list[Path] = []
    for fname in WATCHED_FILES:
        p = ROOT / fname
        if p.exists():
            entries.append(p)
    for dname in WATCHED_DIRS:
        base = ROOT / dname
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if any(part in FORBIDDEN_ARTIFACTS for part in p.parts) or p.suffix == ".pyc":
                violations.append(str(p.relative_to(ROOT)))
                continue
            if p.is_file():
                entries.append(p)
    for p in sorted(entries):
        rel = str(p.relative_to(ROOT))
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(p.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest(), sorted(set(violations))


def _gate_commands() -> dict[str, list[list[str]]]:
    gates: dict[str, list[list[str]]] = {
        "lint": [
            ["uv", "run", "--locked", "ruff", "check", "src", "tests", "scripts"],
            ["uv", "run", "--locked", "ruff", "format", "--check", "src", "tests", "scripts"],
        ],
        "types": [
            ["uv", "run", "--locked", "pyright"],
        ],
        "test": [
            ["uv", "run", "--locked", "pytest"],
        ],
    }
    if (ROOT / "scripts" / "arch_lint.py").exists():
        gates["arch"] = [
            ["uv", "run", "--locked", "python3", "-B", "scripts/arch_lint.py"],
        ]
    if (ROOT / "scripts" / "docs_check.py").exists():
        gates["docs"] = [
            ["uv", "run", "--locked", "python3", "-B", "scripts/docs_check.py"],
        ]
    return gates


def _run_gate(name: str, cmds: list[list[str]]) -> GateResult:
    before_hash, before_violations = _tree_digest()
    if before_violations:
        return GateResult(
            gate=name,
            ok=False,
            error=f"Forbidden cache artifacts present before run: {before_violations[:5]}",
            before_sha256=before_hash,
        )

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RUFF_CACHE_DIR"] = str(ROOT / ".build" / "ruff")
    env["UV_CACHE_DIR"] = str(ROOT / ".build" / "uv")

    t0 = time.monotonic()
    cmd_results: list[CommandResult] = []
    ok = True
    for cmd in cmds:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        cmd_results.append(
            CommandResult(
                cmd=cmd,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        )
        if proc.returncode != 0:
            ok = False
            break
    duration = round(time.monotonic() - t0, 3)

    after_hash, after_violations = _tree_digest()
    tree_clean = before_hash == after_hash and not after_violations
    if not tree_clean:
        ok = False

    return GateResult(
        gate=name,
        ok=ok,
        duration_seconds=duration,
        before_sha256=before_hash,
        after_sha256=after_hash,
        tree_clean=tree_clean,
        artifact_violations=after_violations,
        commands=cmd_results,
        timestamp_utc=datetime.now(UTC).isoformat(),
    )


def main(argv: list[str] | None = None) -> int:
    gates = _gate_commands()
    parser = argparse.ArgumentParser(description="Run deterministic SwarmLab gates with receipts.")
    parser.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=["all", *gates.keys()],
        help="Gate target to run (default: all).",
    )
    args = parser.parse_args(argv)

    targets = list(gates.keys()) if args.target == "all" else [args.target]
    receipt_dir = ROOT / ".runs" / "gates"
    receipt_dir.mkdir(parents=True, exist_ok=True)

    all_ok = True
    summary: list[GateResult] = []
    for name in targets:
        result = _run_gate(name, gates[name])
        summary.append(result)
        is_ok = result.get("ok", False)
        status = "PASS" if is_ok else "FAIL"
        print(f"[gate:{name}] {status} ({result.get('duration_seconds', 0.0)}s)")
        if not is_ok:
            all_ok = False
            if "error" in result:
                print(f"  error: {result['error']}")
            if not result.get("tree_clean", True):
                print(
                    f"  tree mutated or bytecode left behind: violations={result.get('artifact_violations')}"
                )
            for c in result.get("commands", []):
                if c["returncode"] != 0:
                    print(f"  cmd failed ({c['returncode']}): {' '.join(c['cmd'])}")
                    if c["stdout"]:
                        print(c["stdout"].rstrip())
                    if c["stderr"]:
                        print(c["stderr"].rstrip())

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    receipt_path = receipt_dir / f"receipt-{ts}-{args.target}.json"
    receipt_path.write_text(
        json.dumps({"ok": all_ok, "gates": summary}, indent=2), encoding="utf-8"
    )
    print(f"receipt: {receipt_path.relative_to(ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
