#!/usr/bin/env python3
"""Run the local lane checks for a set of files and tests as one plain command.

    python3 -B scripts/lane_check.py --files scripts/gate.py --tests tests/test_gate_shards.py

Every step runs even if an earlier one fails, and any failure makes the exit code 1.
Caches and Hypothesis data stay out of the worktree. scripts/gate.py remains the
authoritative gate; this is the quick check for one lane.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
STATIC_TIMEOUT_SECONDS = 180.0
PYRIGHT_TIMEOUT_SECONDS = 600.0
PYTEST_TIMEOUT_SECONDS = 1800.0


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...] = ()
    timeout: float = STATIC_TIMEOUT_SECONDS
    skipped: str = ""


def _default_venv(root: Path) -> Path:
    """The checkout's own environment, else the one of the main checkout it is a worktree of."""
    local = root / ".venv" / "bin"
    if local.is_dir():
        return local
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        found = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return Path(found.stdout.strip()).parent / ".venv" / "bin"
    return local


def _plan(
    root: Path, venv: Path, files: Sequence[str], tests: Sequence[str], *, shadow_stack: bool
) -> list[Step]:
    python = str(venv / "python")
    steps: list[Step] = []

    tool = shutil.which("shadow-stack", path=f"{venv}{os.pathsep}{os.environ.get('PATH', '')}")
    for check in ("hygiene", "drift"):
        name = f"shadow-stack {check}"
        if not shadow_stack:
            steps.append(Step(name, skipped="--skip-shadow-stack"))
        elif tool is None:
            steps.append(Step(name, skipped="shadow-stack not found"))
        else:
            steps.append(Step(name, (tool, check)))

    steps.append(Step("spec drift", (python, "-B", "scripts/check_spec_drift.py")))
    steps.append(Step("arch lint", (python, "-B", "scripts/arch_lint.py")))

    # Named explicitly, a .ts or .md file would be parsed as Python.
    code = [name for name in files if (root / name).is_dir() or name.endswith((".py", ".pyi"))]
    if files and not code:
        steps += [
            Step(name, skipped="no Python files")
            for name in ("ruff check", "ruff format", "pyright")
        ]
    else:
        ruff, lint = str(venv / "ruff"), code or ["."]
        steps += [
            Step("ruff check", (ruff, "check", "--no-cache", *lint)),
            Step("ruff format", (ruff, "format", "--check", "--no-cache", *lint)),
            Step(
                "pyright",
                (str(venv / "pyright"), "--pythonpath", python, *code),
                PYRIGHT_TIMEOUT_SECONDS,
            ),
        ]

    if tests:
        pytest = (python, "-B", "-m", "pytest", "-q", "-o", "pythonpath=src")
        steps.append(
            Step("pytest", (*pytest, "-p", "no:cacheprovider", *tests), PYTEST_TIMEOUT_SECONDS)
        )
    else:
        steps.append(Step("pytest", skipped="no --tests"))
    return steps


def _path_problem(root: Path, name: str) -> str:
    """Why ``name`` is not a usable path of this checkout, or an empty string if it is."""
    if not name:
        return "empty path"
    try:
        # Resolved like the tools open it, so ".." and symlinks cannot leave the checkout.
        target = (root / name).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):  # RuntimeError: a symlink loop.
        return f"no such path in {root}: {name}"
    return "" if target.is_relative_to(root.resolve()) else f"path is outside {root}: {name}"


def _child_env(root: Path, hypothesis_dir: str) -> dict[str, str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env["HYPOTHESIS_STORAGE_DIRECTORY"] = hypothesis_dir
    # Pytest's pythonpath option only reaches the pytest process. The processes that tests
    # start need this to not import the editable install of another checkout.
    source, inherited = os.path.abspath(root / "src"), env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{source}{os.pathsep}{inherited}" if inherited else source
    # Inherited options such as --collect-only could turn the run into a no-op.
    env.pop("PYTEST_ADDOPTS", None)
    return env


def _run(step: Step, root: Path, env: dict[str, str]) -> str:
    """Run one step in its own process group. Returns its result for the summary."""
    try:
        proc = subprocess.Popen(
            step.command, cwd=root, env=env, stdin=subprocess.DEVNULL, start_new_session=True
        )
    except OSError as exc:
        return f"FAILED (cannot start: {exc.strerror})"
    try:
        code = proc.wait(timeout=step.timeout)
    except subprocess.TimeoutExpired:
        return f"FAILED (timed out after {step.timeout:g}s)"
    finally:
        # Also on success or Ctrl-C: nothing a step started may outlive it.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    return "PASSED" if code == 0 else f"FAILED (exit {code})"


def _on_sigterm(signum: int, _frame: FrameType | None) -> None:
    # The default action would skip the cleanup in the finally blocks.
    raise SystemExit(128 + signum)


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description="Run the local lane checks as one command.")
    parser.add_argument(
        "--files", nargs="+", default=[], help="Files for ruff and pyright (default: all)."
    )
    parser.add_argument(
        "--tests", nargs="+", default=[], help="Test files or node ids (default: run no tests)."
    )
    parser.add_argument("--venv", type=Path, help="Path to the environment's bin directory.")
    parser.add_argument("--skip-shadow-stack", action="store_true")
    args = parser.parse_args(argv)
    files, tests = cast(list[str], args.files), cast(list[str], args.tests)

    # Do not resolve symlinks: venv/bin/python links to the interpreter outside the venv.
    venv = Path(os.path.abspath(cast(Path | None, args.venv) or _default_venv(root)))
    if not (venv / "python").exists():
        parser.error(f"no python in {venv}, pass --venv")
    for name in (*files, *(test.split("::", 1)[0] for test in tests)):
        if problem := _path_problem(root, name):
            parser.error(problem)

    results: list[tuple[str, str, float]] = []
    previous = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        with tempfile.TemporaryDirectory(prefix="lane-check-") as hypothesis_dir:
            env = _child_env(root, hypothesis_dir)
            for step in _plan(root, venv, files, tests, shadow_stack=not args.skip_shadow_stack):
                if step.skipped:
                    results.append((step.name, f"SKIPPED ({step.skipped})", 0.0))
                    continue
                print(f"==> {step.name}", flush=True)
                start = time.monotonic()
                results.append((step.name, _run(step, root, env), time.monotonic() - start))
    finally:
        signal.signal(signal.SIGTERM, previous)

    print("\nlane check summary")
    for name, result, seconds in results:
        print(f"  {name:<21} {seconds:>7.1f}s  {result}")
    ok = not any(result.startswith("FAILED") for _, result, _ in results)
    print(f"lane check: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
