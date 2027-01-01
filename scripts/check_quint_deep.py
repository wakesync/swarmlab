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
    home = Path(quint_home) if quint_home else Path.home() / ".quint"
    binary_name = "apalache-mc.bat" if os.name == "nt" else "apalache-mc"
    binary = home / f"apalache-dist-{APALACHE_VERSION}" / "apalache" / "bin" / binary_name
    if not binary.is_file():
        raise ToolMissing(
            f"Apalache {APALACHE_VERSION} is not installed. Quint downloads it on first use. Run: "
            "quint verify specs/quint/task_ownership.qnt --max-steps=1 --invariants inv_create"
        )


def execute(command: Sequence[str], timeout: float) -> tuple[int | None, str]:
    """Run a command with a hard timeout and return ``(returncode, output)``.

    Uses a dedicated process group so timeout or termination also stops any Apalache child.
    """
    with tempfile.TemporaryDirectory(prefix="quint-deep-") as scratch:
        # Apalache writes run logs under OUT_DIR, which defaults to _apalache-out/ in cwd.
        env = dict(os.environ, NO_COLOR="1", OUT_DIR=scratch)
        env.pop("FORCE_COLOR", None)
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc:
            try:
                output, _ = proc.communicate(timeout=timeout)
                return proc.returncode, output
            except BaseException as exc:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                if not isinstance(exc, subprocess.TimeoutExpired):
                    raise
                output, _ = proc.communicate()
                return None, output


def classify(run: Run, returncode: int | None, output: str, samples: int | None) -> None:
    """Classify one command outcome fail-closed."""
    invariants, witnesses = FIXED[run["model"]]
    run["returncode"] = returncode
    home = str(Path.home())
    tail = output[-OUTPUT_TAIL:]
    run["output"] = tail.replace(home, "~") if home and home != "/" else tail
    if returncode is None:
        run["status"] = "timeout"
        return
    if "[violation]" in output:
        names = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", output, re.MULTILINE)
        # Quint omits per-invariant cross-mark lines when checking a single invariant.
        run["violated"] = names or (list(invariants) if len(invariants) == 1 else [])
        run["status"] = "violated"
        return
    run["status"] = "error"
    if returncode != 0 or "[ok] No violation found" not in output:
        return
    if samples is not None:
        pattern = rf"^(\w+) was witnessed in (\d+) trace\(s\) out of {samples} explored"
        counts = {name: int(n) for name, n in re.findall(pattern, output, re.MULTILINE)}
        run["witnesses"] = counts
        if set(counts) != set(witnesses):
            return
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
    code, output = execute([quint, "--version"], min(timeout, 90.0))
    if code != 0 or output.strip() != QUINT_VERSION:
        raise ValueError(f"expected Quint {QUINT_VERSION}, got {output.strip()[:200]!r}")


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
        code, output = execute([quint, *run["command"][1:]], config.timeout)
        run["duration_seconds"] = round(time.monotonic() - started, 3)
        classify(run, code, output, config.max_samples)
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
