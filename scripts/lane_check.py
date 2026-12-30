#!/usr/bin/env python3
"""Run the local lane checks for a set of files and tests as one plain command.

    python3 -B scripts/lane_check.py --files scripts/gate.py --tests tests/test_gate_shards.py

Every step runs even if an earlier one fails, and any failure makes the exit code 1.
Caches and Hypothesis data stay out of the worktree. scripts/gate.py remains the
authoritative gate; this is the quick check for one lane.

Cleanup covers only the process group each step starts in. A child that moves to another
group or session (setsid, setpgid, start_new_session=True) is not tracked and can outlive
the run.

POSIX only: it needs process groups and exit statuses that nothing else collects. So where
SIGCHLD exists, it must have its default disposition, also when main() is called in-process.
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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
STATIC_TIMEOUT_SECONDS = 180.0
PYRIGHT_TIMEOUT_SECONDS = 600.0
PYTEST_TIMEOUT_SECONDS = 1800.0
# How long one wait may last, and so how late a signal may be noticed.
WAIT_SLICE_SECONDS = 0.1

_Handler = Callable[[int, FrameType | None], object] | int | None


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


def _canonical_path(root: Path, name: str) -> str:
    """The real absolute path of ``name``. Raises ValueError unless it is in this checkout.

    The tools must get this path and not ``name``. Some of them collapse ".." before they
    follow symlinks, so for ``link/../a.py`` they could open a file that was never checked.
    """
    if not name:
        raise ValueError("empty path")
    try:
        target = (root / name).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):  # RuntimeError: a symlink loop.
        raise ValueError(f"no such path in {root}: {name}") from None
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"path is outside {root}: {name}")
    return str(target)


def _canonical_test(root: Path, test: str) -> str:
    """``test`` with a canonical path and an unchanged node id."""
    name, separator, node = test.partition("::")
    path = _canonical_path(root, name)
    # Pytest ends the path at the first of these, so it would open a different one.
    if "::" in path or "[" in path:
        raise ValueError(f"pytest cannot address this path: {path}")
    return f"{path}{separator}{node}"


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


class _Termination:
    """Records the first SIGINT or SIGTERM. Only check() turns it into SystemExit.

    The handler must never raise. An exception inside Popen.wait can leave its internal lock
    held, and the wait of the cleanup would then hang. One during the start or the cleanup of
    a step could leave its process group alive.
    The signals are not blocked: children would inherit a blocked signal.
    """

    def __init__(self) -> None:
        self._signum: int | None = None

    def handle(self, signum: int, _frame: FrameType | None) -> None:
        if self._signum is None:
            self._signum = signum

    def check(self) -> None:
        if self._signum is not None:
            raise SystemExit(128 + self._signum)


def _run(step: Step, root: Path, env: dict[str, str], termination: _Termination) -> str:
    """Run one step in its own process group. Returns its result for the summary.

    Whatever is left in that group is killed afterwards. Children that left it are not.
    """
    try:
        proc = subprocess.Popen(
            step.command, cwd=root, env=env, stdin=subprocess.DEVNULL, start_new_session=True
        )
    except OSError as exc:
        return f"FAILED (cannot start: {exc.strerror})"
    try:
        deadline = time.monotonic() + step.timeout
        while True:
            termination.check()  # Also covers a signal that arrived during the start.
            remaining = max(0.0, deadline - time.monotonic())
            try:
                code = proc.wait(timeout=min(WAIT_SLICE_SECONDS, remaining))
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    return f"FAILED (timed out after {step.timeout:g}s)"
    finally:
        # Also on success or cancellation. Only reaches the step's original process group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    return "PASSED" if code == 0 else f"FAILED (exit {code})"


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    # No abbreviations: "--skip" must not silently skip shadow-stack.
    parser = argparse.ArgumentParser(
        description="Run the local lane checks as one command.", allow_abbrev=False
    )
    parser.add_argument(
        "--files",
        nargs="+",
        action="extend",
        default=[],
        help="Files for ruff and pyright (default: all).",
    )
    parser.add_argument(
        "--tests",
        nargs="+",
        action="extend",
        default=[],
        help="Test files or node ids (default: run no tests).",
    )
    parser.add_argument("--venv", type=Path, help="Path to the environment's bin directory.")
    parser.add_argument("--skip-shadow-stack", action="store_true")
    args = parser.parse_args(argv)

    # Checked before the first child, which may be the git call of _default_venv. If SIGCHLD is
    # ignored, the kernel discards exit statuses. A handler may collect them first. Either way
    # subprocess reports 0 for a failed child. None is a handler not installed from Python.
    # The disposition belongs to the caller, so it is refused and never changed.
    sigchld = cast(signal.Signals | None, getattr(signal, "SIGCHLD", None))
    if sigchld is not None:
        disposition = signal.getsignal(sigchld)
        if disposition is not signal.SIG_DFL:
            state = "ignored" if disposition is signal.SIG_IGN else "handled by other code"
            parser.error(
                f"SIGCHLD is {state}, so failed checks could look passed; run with its default"
            )

    # Do not resolve symlinks: venv/bin/python links to the interpreter outside the venv.
    venv = Path(os.path.abspath(cast(Path | None, args.venv) or _default_venv(root)))
    if not (venv / "python").exists():
        parser.error(f"no python in {venv}, pass --venv")
    try:
        files = [_canonical_path(root, name) for name in cast(list[str], args.files)]
        tests = [_canonical_test(root, test) for test in cast(list[str], args.tests)]
    except ValueError as exc:
        parser.error(str(exc))

    results: list[tuple[str, str, float]] = []
    termination = _Termination()
    previous: dict[signal.Signals, _Handler] = {}
    try:
        # SIGINT is installed first and restored last: its usual handler raises
        # KeyboardInterrupt, which could skip the restoration of the other one. If it is
        # ignored, as in a background job, it stays ignored here and in the children.
        if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:
            previous[signal.SIGINT] = signal.signal(signal.SIGINT, termination.handle)
        previous[signal.SIGTERM] = signal.signal(signal.SIGTERM, termination.handle)
        with tempfile.TemporaryDirectory(prefix="lane-check-") as hypothesis_dir:
            env = _child_env(root, hypothesis_dir)
            for step in _plan(root, venv, files, tests, shadow_stack=not args.skip_shadow_stack):
                termination.check()
                if step.skipped:
                    results.append((step.name, f"SKIPPED ({step.skipped})", 0.0))
                    continue
                print(f"==> {step.name}", flush=True)
                start = time.monotonic()
                result = _run(step, root, env, termination)
                results.append((step.name, result, time.monotonic() - start))
    finally:
        for signum, handler in reversed(previous.items()):
            signal.signal(signum, handler)
    termination.check()

    print("\nlane check summary")
    for name, result, seconds in results:
        print(f"  {name:<21} {seconds:>7.1f}s  {result}")
    ok = not any(result.startswith("FAILED") for _, result, _ in results)
    print(f"lane check: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
