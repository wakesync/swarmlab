#!/usr/bin/env python3
"""Tamper-evident deterministic gate runner for SwarmLab.

Inspired by dmarzzz/OpenSwarm's receipt-verified gate pattern:
- Hashes src/, tests/, scripts/, and root manifests before and after each gate.
- Fails if a gate mutates source trees or writes __pycache__ / bytecode into them.
- Emits structured JSON receipts under .runs/gates/.

Two orchestrators produce the same receipt shape:
- "smithers": delegates to .smithers/gate-runner.ts, which skips a gate whose
  narrowed read-set digest already has a passing result in the step cache.
- "python-fallback": runs every gate directly. Used with --no-smithers, when
  node or the sidecar dependencies are missing, or when the sidecar itself fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

ROOT = Path(__file__).resolve().parent.parent
WATCHED_DIRS = ("src", "tests", "scripts")
WATCHED_FILES = ("pyproject.toml", "AGENTS.md", "README.md")
FORBIDDEN_ARTIFACTS = ("__pycache__", ".pytest_cache", ".ruff_cache")
SIDECAR = ROOT / ".smithers"
# Exit codes of .smithers/gate-runner.ts that mean it ran the gates to completion.
RUNNER_COMPLETED = (0, 1)
DEFAULT_GATE_TIMEOUT_SECONDS = 600.0
VALID_VERDICTS = ("PASSED", "FAILED", "INFRA_FAIL")

Orchestrator = Literal["smithers", "python-fallback"]
GateVerdict = Literal["PASSED", "FAILED", "INFRA_FAIL"]


class CommandResult(TypedDict, total=False):
    cmd: list[str]
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str


class GateResult(TypedDict, total=False):
    gate: str
    verdict: GateVerdict
    ok: bool
    orchestrator: Orchestrator
    input_digest: str
    cache_hit: bool
    read_set_file_count: int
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


def _gate_timeout_seconds() -> float:
    raw = os.environ.get("SWARMLAB_GATE_TIMEOUT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_GATE_TIMEOUT_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_GATE_TIMEOUT_SECONDS
    return parsed if parsed > 0 else DEFAULT_GATE_TIMEOUT_SECONDS


def _dirty_tree_result(
    name: str, orchestrator: Orchestrator, digest: str, violations: list[str]
) -> GateResult:
    return GateResult(
        gate=name,
        verdict="INFRA_FAIL",
        ok=False,
        orchestrator=orchestrator,
        cache_hit=False,
        error=f"Forbidden cache artifacts present before run: {violations[:5]}",
        before_sha256=digest,
    )


def _run_gate(name: str, cmds: list[list[str]], timeout_seconds: float) -> GateResult:
    before_hash, before_violations = _tree_digest()
    if before_violations:
        return _dirty_tree_result(name, "python-fallback", before_hash, before_violations)

    if not cmds:
        return GateResult(
            gate=name,
            verdict="INFRA_FAIL",
            ok=False,
            orchestrator="python-fallback",
            cache_hit=False,
            error="Gate has no commands declared (fail-closed)",
            before_sha256=before_hash,
            after_sha256=before_hash,
            tree_clean=True,
            artifact_violations=[],
            commands=[],
            timestamp_utc=datetime.now(UTC).isoformat(),
        )

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RUFF_CACHE_DIR"] = str(ROOT / ".build" / "ruff")
    env["UV_CACHE_DIR"] = str(ROOT / ".build" / "uv")

    t0 = time.monotonic()
    deadline = t0 + timeout_seconds
    cmd_results: list[CommandResult] = []
    verdict: GateVerdict = "PASSED"
    error_msg = ""
    for cmd in cmds:
        remaining = max(0.05, deadline - time.monotonic())
        try:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=remaining,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_text = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr_text = exc.stderr if isinstance(exc.stderr, str) else ""
            cmd_results.append(
                CommandResult(
                    cmd=cmd,
                    returncode=124,
                    timed_out=True,
                    stdout=stdout_text,
                    stderr=stderr_text,
                )
            )
            verdict = "INFRA_FAIL"
            error_msg = f"Gate exceeded hard wall-clock deadline ({timeout_seconds}s)"
            break
        except OSError as exc:
            cmd_results.append(
                CommandResult(
                    cmd=cmd,
                    returncode=127,
                    stdout="",
                    stderr=str(exc),
                )
            )
            verdict = "INFRA_FAIL"
            error_msg = f"Failed to execute gate command: {exc}"
            break

        cmd_results.append(
            CommandResult(
                cmd=cmd,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        )
        if proc.returncode != 0:
            verdict = "FAILED"
            break
    duration = round(time.monotonic() - t0, 3)

    after_hash, after_violations = _tree_digest()
    tree_clean = before_hash == after_hash and not after_violations
    if not tree_clean and verdict != "INFRA_FAIL":
        verdict = "INFRA_FAIL"
    ok = verdict == "PASSED"

    result = GateResult(
        gate=name,
        verdict=verdict,
        ok=ok,
        orchestrator="python-fallback",
        cache_hit=False,
        duration_seconds=duration,
        before_sha256=before_hash,
        after_sha256=after_hash,
        tree_clean=tree_clean,
        artifact_violations=after_violations,
        commands=cmd_results,
        timestamp_utc=datetime.now(UTC).isoformat(),
    )
    if error_msg:
        result["error"] = error_msg
    return result


def _smithers_available() -> bool:
    modules = SIDECAR / "node_modules" / "@smthrs"
    return (
        shutil.which("node") is not None
        and (SIDECAR / "gate-runner.ts").is_file()
        and (modules / "step-cache").exists()
        and (modules / "targets").exists()
    )


def _flows_dir() -> Path:
    override = os.environ.get("SWARMLAB_FLOWS_DIR")
    return Path(override).resolve() if override else ROOT / ".flows"


def _venv_python_version() -> str:
    """Version of the interpreter the gates run under, which keys the step cache."""
    cfg = ROOT / ".venv" / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in ("version_info", "version") and value.strip():
                return value.strip()
    return platform.python_version()


def _parse_runner_gates(stdout: str, targets: list[str]) -> list[GateResult] | None:
    """Validate the sidecar response. None means it cannot be trusted as a result."""
    if not targets:
        return None
    try:
        parsed: object = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    parsed_dict = cast(dict[str, object], parsed)
    raw_expected = parsed_dict.get("expected_targets")
    if raw_expected != targets:
        return None
    raw_gates = parsed_dict.get("gates")
    if not isinstance(raw_gates, list):
        return None
    items = cast(list[object], raw_gates)
    if len(items) != len(targets):
        return None
    results: list[GateResult] = []
    for name, item in zip(targets, items, strict=True):
        if not isinstance(item, dict):
            return None
        gate = cast(dict[str, object], item)
        verdict = gate.get("verdict")
        if (
            gate.get("gate") != name
            or verdict not in VALID_VERDICTS
            or not isinstance(gate.get("ok"), bool)
            or gate.get("ok") != (verdict == "PASSED")
            or not isinstance(gate.get("cache_hit"), bool)
            or not isinstance(gate.get("input_digest"), str)
        ):
            return None
        result = cast(GateResult, gate)
        result["orchestrator"] = "smithers"
        results.append(result)
    return results


def _evaluate_expected_targets(
    expected_targets: list[str],
    results: list[GateResult],
) -> tuple[bool, list[GateResult]]:
    """Fail-closed per-target aggregation: every expected target must explicitly PASSED.

    Any expected target missing or duplicated resolves to INFRA_FAIL by construction.
    An empty expected_targets manifest always fails closed.
    """
    if not expected_targets:
        return False, results
    by_name: dict[str, list[GateResult]] = {}
    for item in results:
        gate_name = item.get("gate", "")
        by_name.setdefault(gate_name, []).append(item)

    normalized: list[GateResult] = []
    all_passed = True
    for target in expected_targets:
        matches = by_name.get(target, [])
        if len(matches) != 1:
            all_passed = False
            normalized.append(
                GateResult(
                    gate=target,
                    verdict="INFRA_FAIL",
                    ok=False,
                    orchestrator="python-fallback",
                    cache_hit=False,
                    error=(
                        f"Missing expected target result for {target!r}"
                        if not matches
                        else f"Duplicate target results ({len(matches)}) for {target!r}"
                    ),
                    timestamp_utc=datetime.now(UTC).isoformat(),
                )
            )
            continue
        entry = matches[0]
        verdict = entry.get("verdict")
        if verdict not in VALID_VERDICTS:
            entry["verdict"] = "INFRA_FAIL"
            entry["ok"] = False
            entry["error"] = f"Invalid or missing typed verdict: {verdict!r}"
            all_passed = False
        elif verdict != "PASSED" or entry.get("ok") is not True:
            entry["ok"] = False
            all_passed = False
        normalized.append(entry)

    return all_passed, normalized


def _run_gates_smithers(
    targets: list[str],
    gates: dict[str, list[list[str]]],
    timeout_seconds: float,
) -> tuple[list[GateResult] | None, str]:
    """Run gates through the sidecar.

    Returns (results, ""), or (None, reason) when the sidecar itself failed and
    the caller must fall back to running every gate directly.
    """
    before_hash, before_violations = _tree_digest()
    if before_violations:
        dirty = [
            _dirty_tree_result(name, "smithers", before_hash, before_violations) for name in targets
        ]
        return dirty, ""

    timeout_ms = max(1, int(timeout_seconds * 1000))
    request = {
        "root": str(ROOT),
        "flows_dir": str(_flows_dir()),
        "python_version": _venv_python_version(),
        "timeout_ms": timeout_ms,
        "gates": [{"name": name, "commands": gates[name]} for name in targets],
    }
    overall_timeout = max(5.0, timeout_seconds * max(1, len(targets)) + 15.0)
    try:
        proc = subprocess.run(
            ["node", str(SIDECAR / "gate-runner.ts")],
            cwd=ROOT,
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=overall_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"gate-runner exceeded overall wall-clock cap ({overall_timeout}s)"
    except OSError as exc:
        return None, f"could not start node: {exc}"
    if proc.returncode not in RUNNER_COMPLETED:
        detail = proc.stderr.strip().splitlines()[-1:] or ["no stderr"]
        return None, f"gate-runner exited {proc.returncode}: {detail[0]}"
    results = _parse_runner_gates(proc.stdout, targets)
    if results is None:
        return None, "gate-runner returned an unexpected response"

    # Independent of the sidecar's own per-gate check: the tree must be unchanged.
    after_hash, after_violations = _tree_digest()
    if before_hash != after_hash or after_violations:
        for result in results:
            result["verdict"] = "INFRA_FAIL"
            result["ok"] = False
            result["tree_clean"] = False
            result["after_sha256"] = after_hash
            result["artifact_violations"] = after_violations
    return results, ""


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
    parser.add_argument(
        "--no-smithers",
        action="store_true",
        help="Run every gate directly in Python, without the .smithers step cache.",
    )
    args = parser.parse_args(argv)

    targets = list(gates.keys()) if args.target == "all" else [args.target]
    timeout_seconds = _gate_timeout_seconds()
    receipt_dir = ROOT / ".runs" / "gates"
    receipt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    summary: list[GateResult] | None = None
    smithers_error = ""
    if not args.no_smithers and _smithers_available():
        summary, smithers_error = _run_gates_smithers(targets, gates, timeout_seconds)
        if summary is None:
            print(
                f"smithers sidecar unavailable, running in Python: {smithers_error}",
                file=sys.stderr,
            )
    orchestrator: Orchestrator = "smithers"
    if summary is None:
        orchestrator = "python-fallback"
        summary = [_run_gate(name, gates[name], timeout_seconds) for name in targets]
    total_seconds = round(time.monotonic() - t0, 3)

    all_ok, summary = _evaluate_expected_targets(targets, summary)
    for result in summary:
        verdict = result.get("verdict", "INFRA_FAIL")
        is_ok = verdict == "PASSED" and result.get("ok") is True
        cached = " [cached]" if result.get("cache_hit", False) else ""
        name = result.get("gate", "?")
        print(f"[gate:{name}] {verdict} ({result.get('duration_seconds', 0.0)}s){cached}")
        if not is_ok:
            if "error" in result:
                print(f"  error: {result['error']}")
            if not result.get("tree_clean", True):
                print(
                    f"  tree mutated or bytecode left behind: violations={result.get('artifact_violations')}"
                )
            for c in result.get("commands", []):
                if c.get("returncode", 1) != 0:
                    print(f"  cmd failed ({c.get('returncode')}): {' '.join(c.get('cmd', []))}")
                    stdout_str = c.get("stdout", "")
                    if stdout_str:
                        print(stdout_str.rstrip())
                    stderr_str = c.get("stderr", "")
                    if stderr_str:
                        print(stderr_str.rstrip())
    print(f"orchestrator: {orchestrator} (total {total_seconds}s)")

    # Microseconds keep sub-second cached runs from overwriting each other's receipts.
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    receipt_path = receipt_dir / f"receipt-{ts}-{args.target}.json"
    receipt: dict[str, object] = {
        "ok": all_ok,
        "orchestrator": orchestrator,
        "expected_targets": targets,
        "total_seconds": total_seconds,
        "gates": summary,
    }
    if smithers_error:
        receipt["smithers_error"] = smithers_error
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"receipt: {receipt_path.relative_to(ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
