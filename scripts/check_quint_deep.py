#!/usr/bin/env python3
"""Deep multi-seed Quint simulation and bounded Apalache verify runner (formal audit P2-5).

``--mode simulate`` replays Quint models across multiple deterministically derived seeds
and deeper step bounds. ``--mode verify`` runs bounded symbolic verification via Apalache
(``quint verify``) up to ``--max-steps``. Neither is an unbounded proof. Authoritative
models, invariants, and coverage witnesses are imported from ``check_quint.FIXED``.

Exit codes: 0 passed, 1 violation or failed run, 2 usage error, 127 missing tool.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, TypedDict, cast

from check_quint import FIXED, GW, HIBERNATION, POOL, QUORUM, ROOT, SPECS, SRPS_RSI, WITNESS
from check_quint import simulation as gate_simulation

SCHEMA = "swarmlab.quint_deep.v1"
QUINT_VERSION = "0.33.1"
APALACHE_VERSION = "0.62.4"
BASE_SEED = 35
# Compact safety-critical models named in formal audit P2-5 for bounded model checking.
VERIFY_DEFAULT: tuple[str, ...] = (WITNESS, POOL, GW, QUORUM)
VERIFY_UNSUPPORTED: dict[str, str] = {
    SRPS_RSI: "Apalache requires constant integer ranges, and the ledger range depends on state",
}
VERIFY_NOTES: dict[str, str] = {
    HIBERNATION: "slow: single-step verification exceeded 150 s",
}
DEFAULT_SEEDS = 5
DEFAULT_SAMPLES = 2000
DEFAULT_STEPS: dict[str, int] = {"simulate": 80, "verify": 5}
MAX_STEPS: dict[str, int] = {"simulate": 1000, "verify": 50}
MAX_SEEDS = 1000
MAX_SAMPLES = 1_000_000
DEFAULT_TIMEOUT = 600.0
MAX_TIMEOUT = 7200.0
OUTPUT_TAIL = 4000
# Retained bytes per stream. Real runs print under 1 KiB, and truncated output never passes.
CAPTURE_LIMIT = 1_048_576
READ_SIZE = 65_536
# Total seconds allowed after SIGKILL to drain pipes and reap the process.
CLEANUP_TIMEOUT = 5.0

# Exact stdout records of Quint 0.33.1 with --verbosity=1. JavaScript prints the rate as
# "Infinity" when the elapsed time rounds to 0 ms.
SIMULATE_OK = re.compile(
    r"\[ok\] No violation found \([0-9]+ms at (?:[0-9]+|Infinity) traces/second\)\."
)
VERIFY_OK = re.compile(r"\[ok\] No violation found \([0-9]+ms\)\.")
WITNESSED = re.compile(
    r"(\w+) was witnessed in ([0-9]{1,12}) trace\(s\) out of ([0-9]{1,12}) explored "
    r"\([0-9]{1,3}\.[0-9]{2}%\)",
    re.ASCII,
)

Mode = Literal["simulate", "verify"]
RunStatus = Literal["planned", "passed", "violated", "timeout", "error"]
ReportStatus = Literal["planned", "passed", "violated", "failed", "tool_missing"]


@dataclass(frozen=True)
class Config:
    mode: Mode
    models: tuple[str, ...]
    seeds: int | None
    base_seed: int | None
    max_samples: int | None
    max_steps: int
    timeout: float
    allow_unwitnessed: bool
    as_json: bool
    dry_run: bool
    list_models: bool


class Run(TypedDict):
    model: str
    seed: int | None
    command: list[str]
    status: RunStatus
    returncode: int | None
    duration_seconds: float
    violated: list[str]
    witnesses: dict[str, int]
    output: str


class Report(TypedDict):
    schema: str
    mode: Mode
    status: ReportStatus
    exit_code: int
    error: str
    quint_version: str
    apalache_version: str | None
    base_seed: int | None
    seeds: int | None
    max_samples: int | None
    max_steps: int
    timeout_seconds: float
    models: list[str]
    runs: list[Run]
    unwitnessed: dict[str, list[str]]


@dataclass(frozen=True)
class Result:
    """Outcome of one command. ``returncode`` is None after a timeout."""

    returncode: int | None
    stdout: str
    stderr: str
    truncated: bool = False


class Capture:
    """Keep the last ``CAPTURE_LIMIT`` bytes of a stream and record whether any were dropped."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.truncated = False

    def add(self, chunk: bytes) -> None:
        self.data += chunk
        excess = len(self.data) - CAPTURE_LIMIT
        if excess > 0:
            del self.data[:excess]
            self.truncated = True

    def text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


class ToolMissing(Exception):
    """A required external tool is not installed."""


def derive_seed(base: int, model: str, index: int) -> int:
    """Derive a deterministic 48-bit seed (exact in JSON, stable as ``--seeds`` grows)."""
    digest = hashlib.sha256(f"{base}:{model}:{index}".encode()).digest()
    return int.from_bytes(digest[:6], "big")


def simulate_command(model: str, seed: int, samples: int, steps: int) -> list[str]:
    """Build a ``quint run`` command from the PR gate template with deep bounds."""
    bounds = ("--max-samples=", "--max-steps=")
    invariants, witnesses = FIXED[model]
    return [
        "quint",
        *(arg for arg in gate_simulation(model, seed) if not arg.startswith(bounds)),
        f"--max-samples={samples}",
        f"--max-steps={steps}",
        "--invariants",
        *invariants,
        "--witnesses",
        *witnesses,
    ]


def verify_command(model: str, steps: int, port: int | str) -> list[str]:
    """Build a bounded ``quint verify`` command using Apalache."""
    return [
        "quint",
        "verify",
        str(SPECS / f"{model}.qnt"),
        "--backend=apalache",
        f"--apalache-version={APALACHE_VERSION}",
        f"--server-endpoint=localhost:{port}",
        f"--max-steps={steps}",
        "--verbosity=1",
        "--invariants",
        *FIXED[model][0],
    ]


def redact(text: str) -> str:
    """Replace the home directory with ``~`` so reports do not expose local paths."""
    home = str(Path.home())
    return text if home in {"/", "."} else text.replace(home, "~")


def find_quint() -> str:
    found = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    if not found:
        raise ToolMissing(
            "Quint not found on PATH or in the global npm bin directory. "
            f"Run: npm install -g @informalsystems/quint@{QUINT_VERSION}"
        )
    return found


def require_apalache() -> None:
    """Fail closed before invoking ``quint verify`` if Java or Apalache is absent."""
    if not shutil.which("java"):
        raise ToolMissing("Java not found on PATH. Apalache needs a JRE, version 17 or later.")
    quint_home = os.environ.get("QUINT_HOME")
    # Quint only falls back when QUINT_HOME is unset. Empty or relative values resolve
    # against its working directory, which execute() sets to ROOT.
    home = ROOT / quint_home if quint_home is not None else Path.home() / ".quint"
    binary_name = "apalache-mc.bat" if os.name == "nt" else "apalache-mc"
    binary = home / f"apalache-dist-{APALACHE_VERSION}" / "apalache" / "bin" / binary_name
    if not binary.is_file():
        raise ToolMissing(
            f"Apalache {APALACHE_VERSION} is not installed. Quint downloads it on first use. Run: "
            "quint verify specs/quint/task_ownership.qnt --max-steps=1 --invariants inv_create"
        )


def _drain(selector: selectors.BaseSelector, captures: dict[int, Capture], deadline: float) -> bool:
    """Read registered pipes until all reach EOF. Return False if the deadline passes first."""
    while selector.get_map():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        for key, _ in selector.select(remaining):
            chunk = os.read(key.fd, READ_SIZE)
            if chunk:
                captures[key.fd].add(chunk)
            else:
                selector.unregister(key.fd)
    return True


def execute(command: Sequence[str], timeout: float) -> Result:
    """Run a command with a hard timeout and bounded output capture.

    A dedicated process group lets cleanup stop any Apalache child. Cleanup has its own
    deadline, so an unkillable process or an inherited pipe cannot block the runner.
    """
    with tempfile.TemporaryDirectory(prefix="quint-deep-", ignore_cleanup_errors=True) as scratch:
        # Apalache writes run logs under OUT_DIR, which defaults to _apalache-out/ in cwd.
        # Its launcher creates SANY* directories under TMPDIR, which defaults to tmp/ in cwd.
        env = dict(os.environ, NO_COLOR="1", OUT_DIR=scratch, TMPDIR=scratch)
        env.pop("FORCE_COLOR", None)
        deadline = time.monotonic() + timeout
        # Popen's context manager waits without a limit on exit, so it is not used here.
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdout is not None
        assert proc.stderr is not None
        out, err = Capture(), Capture()
        captures = {proc.stdout.fileno(): out, proc.stderr.fileno(): err}
        returncode: int | None = None
        with proc.stdout, proc.stderr, selectors.DefaultSelector() as selector:
            try:
                for fd in captures:
                    selector.register(fd, selectors.EVENT_READ)
                if _drain(selector, captures, deadline):
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        returncode = proc.wait(max(0.0, deadline - time.monotonic()))
            finally:
                if returncode is None:
                    cleanup_deadline = time.monotonic() + CLEANUP_TIMEOUT
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    _drain(selector, captures, cleanup_deadline)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(max(0.0, cleanup_deadline - time.monotonic()))
        return Result(returncode, out.text(), err.text(), out.truncated or err.truncated)


def parse_witnesses(stdout: str, expected: Sequence[str], samples: int) -> dict[str, int] | None:
    """Return witness counts, or None unless each expected witness has one valid record."""
    counts: dict[str, int] = {}
    for line in stdout.split("\n"):
        if "was witnessed in" not in line:
            continue
        match = WITNESSED.fullmatch(line)
        if match is None:
            return None
        name, count, total = match[1], int(match[2]), int(match[3])
        if name in counts or total != samples or count > total:
            return None
        counts[name] = count
    return counts if set(counts) == set(expected) else None


def classify(run: Run, result: Result, samples: int | None) -> None:
    """Classify one command outcome fail-closed. ``samples`` is None for verify runs."""
    invariants, witnesses = FIXED[run["model"]]
    run["returncode"] = result.returncode
    output = "\n".join(text for text in (result.stdout, result.stderr) if text)
    # Redact first, because cutting a path in half would hide it from redaction.
    run["output"] = redact(output)[-OUTPUT_TAIL:]
    if result.returncode is None:
        run["status"] = "timeout"
        return
    if "[violation]" in output:
        names = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", output, re.MULTILINE)
        # Quint omits per-invariant cross-mark lines when checking a single invariant.
        run["violated"] = names or (list(invariants) if len(invariants) == 1 else [])
        run["status"] = "violated"
        return
    run["status"] = "error"
    if result.returncode != 0 or result.truncated:
        return
    success = VERIFY_OK if samples is None else SIMULATE_OK
    records = [line for line in result.stdout.split("\n") if "[ok]" in line]
    if len(records) != 1 or not success.fullmatch(records[0]):
        return
    if samples is not None:
        counts = parse_witnesses(result.stdout, witnesses, samples)
        if counts is None:
            return
        run["witnesses"] = counts
    run["status"] = "passed"


def free_port() -> int:
    """Reserve an unused localhost TCP port so Quint spawns an isolated Apalache server."""
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return int(sock.getsockname()[1])


def check_inventory(models: Sequence[str]) -> None:
    for model in models:
        text = (ROOT / SPECS / f"{model}.qnt").read_text(encoding="utf-8")
        declared = set(re.findall(r"\bval\s+(inv_\w+)", text))
        if declared != set(FIXED[model][0]):
            raise ValueError(f"invariant inventory mismatch: {model}: {sorted(declared)}")


def check_version(quint: str, timeout: float) -> None:
    result = execute([quint, "--version"], min(timeout, 90.0))
    if result.truncated:
        raise ValueError(f"expected Quint {QUINT_VERSION}, version output was truncated")
    if result.returncode != 0 or result.stdout.strip() != QUINT_VERSION:
        got = redact(result.stdout.strip() or result.stderr.strip())[:200]
        raise ValueError(f"expected Quint {QUINT_VERSION}, got {got!r}")


def plan(config: Config) -> list[Run]:
    commands: list[tuple[str, int | None, list[str]]] = []
    for model in config.models:
        if config.mode == "verify":
            commands.append((model, None, verify_command(model, config.max_steps, "PORT")))
            continue
        assert config.seeds is not None
        assert config.base_seed is not None
        assert config.max_samples is not None
        for index in range(config.seeds):
            seed = derive_seed(config.base_seed, model, index)
            command = simulate_command(model, seed, config.max_samples, config.max_steps)
            commands.append((model, seed, command))
    return [
        Run(
            model=model,
            seed=seed,
            command=command,
            status="planned",
            returncode=None,
            duration_seconds=0.0,
            violated=[],
            witnesses={},
            output="",
        )
        for model, seed, command in commands
    ]


def run_all(config: Config, report: Report) -> None:
    """Execute every planned run so one report captures all failures."""
    check_inventory(report["models"])
    quint = find_quint()
    if config.mode == "verify":
        require_apalache()
    check_version(quint, config.timeout)
    for run in report["runs"]:
        if config.mode == "verify":
            run["command"] = verify_command(run["model"], config.max_steps, free_port())
        started = time.monotonic()
        result = execute([quint, *run["command"][1:]], config.timeout)
        run["duration_seconds"] = round(time.monotonic() - started, 3)
        classify(run, result, config.max_samples)
        seed = "" if run["seed"] is None else f" seed={run['seed']}"
        print(
            f"{run['status'].upper()} {config.mode} {run['model']}{seed} "
            f"steps={config.max_steps} {run['duration_seconds']:.1f}s",
            *run["violated"],
            file=sys.stderr,
            flush=True,
        )
        if run["status"] != "passed":
            print(f"  {' '.join(run['command'])}\n{run['output']}", file=sys.stderr, flush=True)
    if config.mode == "simulate":
        for model in report["models"]:
            runs = [run for run in report["runs"] if run["model"] == model]
            missing = [
                name
                for name in FIXED[model][1]
                if not any(run["witnesses"].get(name) for run in runs)
            ]
            if missing:
                report["unwitnessed"][model] = missing


def settle(report: Report, allow_unwitnessed: bool) -> None:
    statuses = {run["status"] for run in report["runs"]}
    if "violated" in statuses:
        report["status"] = "violated"
    elif statuses != {"passed"}:
        report["status"] = "failed"
        report["error"] = "at least one run timed out or gave no clear result"
    elif report["unwitnessed"] and not allow_unwitnessed:
        # Guard against vacuous success, e.g. a model that only stutters.
        report["status"] = "failed"
        report["error"] = f"never witnessed in any seed: {report['unwitnessed']}"
    else:
        report["status"] = "passed"
    report["exit_code"] = 0 if report["status"] == "passed" else 1


def _bounded(low: int, high: int) -> Callable[[str], int]:
    def integer(text: str) -> int:
        value = int(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}, got {value}")
        return value

    return integer


def _timeout(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and 0 < value <= MAX_TIMEOUT):
        raise argparse.ArgumentTypeError(f"must be above 0 and at most {MAX_TIMEOUT:g}")
    return value


def parse_args(argv: Sequence[str] | None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("simulate", "verify"), default="simulate")
    parser.add_argument(
        "--model",
        action="append",
        choices=tuple(FIXED),
        metavar="NAME",
        help="repeatable; default: all models, or compact safety-critical models with verify",
    )
    parser.add_argument(
        "--seeds",
        type=_bounded(1, MAX_SEEDS),
        help=f"seeds per model, simulate only (default {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--base-seed",
        type=_bounded(0, 2**64 - 1),
        help=f"input to deterministic seed derivation, simulate only (default {BASE_SEED})",
    )
    parser.add_argument(
        "--max-samples",
        type=_bounded(1, MAX_SAMPLES),
        help=f"traces per seed, simulate only (default {DEFAULT_SAMPLES})",
    )
    parser.add_argument(
        "--max-steps",
        type=_bounded(1, MAX_STEPS["simulate"]),
        help=(
            f"steps per trace (default {DEFAULT_STEPS['simulate']}, "
            f"verify {DEFAULT_STEPS['verify']} and at most {MAX_STEPS['verify']})"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=_timeout,
        default=DEFAULT_TIMEOUT,
        help="seconds per command (default %(default)g)",
    )
    parser.add_argument(
        "--allow-unwitnessed",
        action="store_true",
        help="pass even if a coverage witness never occurs, for tiny smoke runs; simulate only",
    )
    parser.add_argument("--json", action="store_true", help="print a JSON report to stdout")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="print planned commands only")
    action.add_argument("--list-models", action="store_true", help="print models only")
    raw = parser.parse_args(argv)

    mode = cast(Mode, raw.mode)
    requested_models = cast(list[str] | None, raw.model)
    seeds = cast(int | None, raw.seeds)
    base_seed = cast(int | None, raw.base_seed)
    max_samples = cast(int | None, raw.max_samples)
    max_steps = cast(int | None, raw.max_steps)
    timeout = cast(float, raw.timeout)
    allow_unwitnessed = cast(bool, raw.allow_unwitnessed)
    as_json = cast(bool, raw.json)
    dry_run = cast(bool, raw.dry_run)
    list_models_flag = cast(bool, raw.list_models)

    if mode == "verify":
        given = {
            "--seeds": seeds is not None,
            "--base-seed": base_seed is not None,
            "--max-samples": max_samples is not None,
            "--allow-unwitnessed": allow_unwitnessed,
        }
        for flag, present in given.items():
            if present:
                parser.error(f"{flag} has no effect with --mode verify")
        for model in requested_models or ():
            if model in VERIFY_UNSUPPORTED:
                parser.error(f"{model} does not support verify: {VERIFY_UNSUPPORTED[model]}")
    else:
        seeds = DEFAULT_SEEDS if seeds is None else seeds
        base_seed = BASE_SEED if base_seed is None else base_seed
        max_samples = DEFAULT_SAMPLES if max_samples is None else max_samples

    resolved_steps = DEFAULT_STEPS[mode] if max_steps is None else max_steps
    if resolved_steps > MAX_STEPS[mode]:
        parser.error(f"--max-steps is at most {MAX_STEPS[mode]} with --mode {mode}")

    default_models: Sequence[str] = VERIFY_DEFAULT if mode == "verify" else tuple(FIXED)
    models = tuple(dict.fromkeys(requested_models or default_models))
    return Config(
        mode=mode,
        models=models,
        seeds=seeds,
        base_seed=base_seed,
        max_samples=max_samples,
        max_steps=resolved_steps,
        timeout=timeout,
        allow_unwitnessed=allow_unwitnessed,
        as_json=as_json,
        dry_run=dry_run,
        list_models=list_models_flag,
    )


def list_models(as_json: bool) -> None:
    rows = [
        {
            "model": model,
            "invariants": list(invariants),
            "witnesses": list(witnesses),
            "verify_supported": model not in VERIFY_UNSUPPORTED,
            "verify_default": model in VERIFY_DEFAULT,
            "verify_note": VERIFY_UNSUPPORTED.get(model) or VERIFY_NOTES.get(model, ""),
        }
        for model, (invariants, witnesses) in FIXED.items()
    ]
    if as_json:
        print(json.dumps({"schema": SCHEMA, "models": rows}, indent=2))
        return
    for row in rows:
        verify = "default" if row["verify_default"] else "yes" if row["verify_supported"] else "no"
        note = f" ({row['verify_note']})" if row["verify_note"] else ""
        print(f"{row['model']} verify={verify}{note}")


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    if config.list_models:
        list_models(config.as_json)
        return 0
    report = Report(
        schema=SCHEMA,
        mode=config.mode,
        status="planned",
        exit_code=0,
        error="",
        quint_version=QUINT_VERSION,
        apalache_version=APALACHE_VERSION if config.mode == "verify" else None,
        base_seed=config.base_seed,
        seeds=config.seeds,
        max_samples=config.max_samples,
        max_steps=config.max_steps,
        timeout_seconds=config.timeout,
        models=list(config.models),
        runs=plan(config),
        unwitnessed={},
    )
    if config.dry_run:
        if not config.as_json:
            for run in report["runs"]:
                print(" ".join(run["command"]))
    else:
        try:
            run_all(config, report)
            settle(report, config.allow_unwitnessed)
        except ToolMissing as exc:
            report["status"] = "tool_missing"
            report["exit_code"] = 127
            report["error"] = str(exc)
        except (OSError, ValueError) as exc:
            report["status"] = "failed"
            report["exit_code"] = 1
            report["error"] = str(exc)
        report["error"] = redact(report["error"])
        if report["error"]:
            print(f"FAIL: {report['error']}", file=sys.stderr)
        if not config.as_json:
            passed = sum(run["status"] == "passed" for run in report["runs"])
            print(f"{report['status'].upper()} {passed}/{len(report['runs'])} runs passed")
    if config.as_json:
        print(json.dumps(report, indent=2))
    return report["exit_code"]


def _terminate(signum: int, _frame: object) -> NoReturn:
    # Unwind so execute() kills the child process group.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    raise SystemExit(main())
