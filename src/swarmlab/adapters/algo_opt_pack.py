"""Algorithmic optimization benchmark pack v1. Invoke verification inside an isolated Witness guest only."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Literal, cast

PACK_ID = "algo-opt-pack-v1"
PACK = Path(__file__).resolve().parents[3] / "problems" / PACK_ID
MANIFEST_SHA256 = "86495888cf73892954385912df5c1fb49b3712fe7f21ac5e019bf33419eb23ce"
LOCK_SHA256 = "9057856a9069d23b4cc57c8f2eb89aa5a7abe4f8d12981d43b9d0840587d5f39"
MAX_CANDIDATE_BYTES = 65_536
_SEED_LIMIT = 1 << 63

Split = Literal["train", "held_out"]
_BARE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class Task:
    task_id: str
    canonical_id: str
    problem_family: str
    split: Split
    never_train: bool
    domain: str
    expected_speedup: float
    sha256: dict[str, str]


@dataclass(frozen=True)
class Result:
    verdict: Literal["pass", "fail"] = "fail"
    public_passed: bool = False
    hidden_passed: bool = False
    speedup: float | None = None
    improved: bool = False
    abba_ns: tuple[tuple[int, ...], ...] = ()
    seeds: tuple[int, ...] = ()
    error: str = ""
    # True if the result says something about the submission: a completed measurement, a refused
    # source, or failed tests that the worker reported without an error of its own.
    conclusive: bool = False


class _Refused(ValueError):
    """The submission itself is unusable."""


def parse_task_id(task_id: str) -> str:
    """Normalize a bare or pack-scoped canonical task ID to its bare task_id."""
    if type(task_id) is not str or not task_id:
        raise ValueError("invalid task id")
    if ":" in task_id:
        prefix, sep, bare = task_id.partition(":")
        if not sep or prefix != PACK_ID or ":" in bare:
            raise ValueError("unknown pack prefix")
        task_id = bare
    if not _BARE_ID_RE.fullmatch(task_id):
        raise ValueError("invalid task id")
    return task_id


def canonical_task_id(task_id: str) -> str:
    """Return pack-scoped canonical ID ``algo-opt-pack-v1:<task_id>``."""
    return f"{PACK_ID}:{parse_task_id(task_id)}"


def _read_verified_manifest(pack_dir: Path = PACK) -> dict[str, Any]:
    manifest_path = pack_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("missing manifest")
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("manifest drift")
    manifest = cast(dict[str, Any], json.loads(raw))
    if manifest.get("pack_id") != PACK_ID:
        raise ValueError("pack id drift")
    return manifest


def _parse_task_row(row: dict[str, Any]) -> Task:
    task = Task(
        task_id=str(row["task_id"]),
        canonical_id=str(row["canonical_id"]),
        problem_family=str(row["problem_family"]),
        split=cast(Split, row["split"]),
        never_train=bool(row["never_train"]),
        domain=str(row["domain"]),
        expected_speedup=float(row["expected_speedup"]),
        sha256={str(k): str(v) for k, v in cast(dict[str, Any], row["sha256"]).items()},
    )
    if task.canonical_id != canonical_task_id(task.task_id):
        raise ValueError("canonical id drift")
    if task.split not in ("train", "held_out"):
        raise ValueError("unknown split in manifest")
    if task.never_train != (task.split == "held_out"):
        raise ValueError("never_train mismatch")
    if task.problem_family != f"{PACK_ID}:{task.split}:{task.task_id}":
        raise ValueError("problem_family drift")
    return task


def load_tasks(
    split: Split | None = "train",
    *,
    allow_held_out: bool = False,
) -> tuple[Task, ...]:
    """Load pack tasks for a split. Fails closed on held_out unless allow_held_out=True."""
    if split not in (None, "train", "held_out"):
        raise ValueError("unknown split")
    if type(allow_held_out) is not bool:
        raise ValueError("allow_held_out must be bool")
    if split in (None, "held_out") and allow_held_out is not True:
        raise ValueError("held out tasks require allow_held_out=True")
    manifest = _read_verified_manifest()
    rows = cast(list[dict[str, Any]], manifest["tasks"])
    return tuple(
        task
        for task in (_parse_task_row(row) for row in rows)
        if split is None or task.split == split
    )


def list_tasks(
    split: Split | None = "train",
    *,
    allow_held_out: bool = False,
) -> tuple[Task, ...]:
    """Alias for ``load_tasks`` matching cpu_perf_regression interface."""
    return load_tasks(split=split, allow_held_out=allow_held_out)


def load_task(task_id: str, *, allow_held_out: bool = False) -> Task:
    """Load and SHA-256 verify a single task by bare or canonical ID."""
    if type(allow_held_out) is not bool:
        raise ValueError("allow_held_out must be bool")
    bare = parse_task_id(task_id)
    manifest = _read_verified_manifest()
    rows = cast(list[dict[str, Any]], manifest["tasks"])
    for row in rows:
        task = _parse_task_row(row)
        if task.task_id != bare:
            continue
        if task.never_train and allow_held_out is not True:
            raise ValueError("held out task requires allow_held_out=True")
        root = PACK / task.task_id
        for name, digest in task.sha256.items():
            file_path = root / name
            if file_path.is_symlink() or not file_path.is_file():
                raise ValueError("pack drift")
            if hashlib.sha256(file_path.read_bytes()).hexdigest() != digest:
                raise ValueError("pack drift")
        bench_path = PACK / "bench.py"
        if (
            bench_path.is_symlink()
            or not bench_path.is_file()
            or hashlib.sha256(bench_path.read_bytes()).hexdigest() != manifest["bench_sha256"]
        ):
            raise ValueError("bench drift")
        return task
    raise ValueError("unknown task")


def materialize_task(task_id: str, dest_dir: Path, *, allow_held_out: bool = False) -> Path:
    """Copy only public task files into an empty directory. Fails closed on held_out."""
    task = load_task(task_id, allow_held_out=allow_held_out)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if any(dest_dir.iterdir()):
        raise ValueError("expected empty destination")
    root = PACK / task.task_id
    for name in ("target.py", "test_public.py"):
        (dest_dir / name).write_bytes((root / name).read_bytes())
    (dest_dir / ".task").write_text(task.canonical_id, encoding="utf-8")
    return dest_dir


def verify_pack_lock(pack_dir: Path = PACK, lock_path: Path | None = None) -> None:
    """Verify pack lock.json SHA-256, every file digest, and manifest integrity fail-closed."""
    resolved_lock = lock_path if lock_path is not None else pack_dir / "lock.json"
    if resolved_lock.is_symlink() or not resolved_lock.is_file():
        raise ValueError("algo-opt lock missing or symlinked")
    raw = resolved_lock.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256:
        raise ValueError("algo-opt lock drift")
    expected_obj: object = json.loads(raw)
    if not isinstance(expected_obj, dict):
        raise ValueError("malformed algo-opt lock")
    expected = cast(dict[str, str], expected_obj)
    for path in pack_dir.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlinked algo-opt pack entry: {path}")
        if path.is_file() and path != resolved_lock:
            rel = path.relative_to(pack_dir).as_posix()
            if rel not in expected:
                raise ValueError(f"unexpected algo-opt pack entry: {rel}")
    for name, digest in expected.items():
        target = pack_dir / name
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"missing algo-opt pack entry: {name}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"algo-opt pack drift: {name}")
    _read_verified_manifest(pack_dir)


def _source(text: str, base: str) -> str:
    """Accept source or exact-context unified hunks against the pinned target only."""
    if text.startswith("diff --git "):
        text = text[text.index("--- ") :]
    if not text.startswith("--- "):
        return text
    lines = text.splitlines(keepends=True)
    if lines[:2] not in (
        ["--- a/target.py\n", "+++ b/target.py\n"],
        ["--- target.py\n", "+++ target.py\n"],
    ):
        raise ValueError("patch path")
    old = base.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    i = 2
    while i < len(lines):
        match = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n", lines[i])
        if not match:
            raise ValueError("hunk")
        start, count, new, size = (int(v) for v in match.groups("1"))
        offset = start - int(count > 0)
        if not pos <= offset <= len(old):
            raise ValueError("offset")
        out.extend(old[pos:offset])
        pos = offset
        if len(out) != new - int(size > 0):
            raise ValueError("new offset")
        before = len(out)
        i += 1
        while i < len(lines) and not lines[i].startswith("@@ "):
            op, line = lines[i][0], lines[i][1:]
            i += 1
            if op not in " +-":
                raise ValueError("operation")
            if op != "+":
                if pos >= len(old) or old[pos] != line:
                    raise ValueError("context")
                pos += 1
            if op != "-":
                out.append(line)
        if pos - offset != count or len(out) - before != size:
            raise ValueError("length")
    return "".join(out + old[pos:])


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    pid = getattr(proc, "pid", None)
    if type(pid) is int and pid > 0:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        if proc.poll() is None:
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=2)


def _run_bench(cmd: list[str], source: str, *, timeout_s: float) -> str:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, _stderr = proc.communicate(input=source, timeout=timeout_s)
    except BaseException:
        _terminate_process_group(proc)
        raise
    finally:
        pid = getattr(proc, "pid", None)
        if type(pid) is int and pid > 0:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            if proc.poll() is None:
                proc.wait(timeout=2)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return stdout


def _validate_replay_seeds(replay_seeds: Sequence[int] | None, reps: int) -> list[int] | None:
    if replay_seeds is None:
        return None
    if not isinstance(replay_seeds, (list, tuple)) or len(replay_seeds) != 2 * reps:
        raise ValueError("invalid replay_seeds")
    seeds = list(replay_seeds)
    if any(type(s) is not int or not 0 <= s < _SEED_LIMIT for s in seeds) or len(set(seeds)) != len(
        seeds
    ):
        raise ValueError("invalid replay_seeds")
    return seeds


def verify_candidate(
    task_dir: Path,
    candidate_code_or_patch: str,
    reps: int = 9,
    paired: bool = True,
    *,
    expected_task_id: str | None = None,
    allow_held_out: bool = False,
    replay_seeds: Sequence[int] | None = None,
    timeout_s: float = 60.0,
) -> Result:
    """Verify candidate source or unified diff against a Witness-materialized task_dir."""
    try:
        if type(allow_held_out) is not bool:
            return Result(error="allow_held_out must be bool")
        if type(candidate_code_or_patch) is not str or not candidate_code_or_patch.strip():
            raise _Refused("empty submission")
        if len(candidate_code_or_patch.encode("utf-8")) > MAX_CANDIDATE_BYTES:
            raise _Refused("candidate too large")
        if (
            paired is not True
            or type(reps) is not int
            or not 1 <= reps <= 20
            or type(timeout_s) not in (int, float)
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 600
        ):
            raise ValueError("configuration")
        validated_seeds = _validate_replay_seeds(replay_seeds, reps)
        if {p.name for p in task_dir.iterdir()} != {".task", "test_public.py", "target.py"} or any(
            p.is_symlink() or not p.is_file() for p in task_dir.iterdir()
        ):
            raise ValueError("unexpected files")
        raw_task_id = (task_dir / ".task").read_text(encoding="utf-8").strip()
        try:
            task = load_task(raw_task_id, allow_held_out=allow_held_out)
        except ValueError as exc:
            if "held out" in str(exc):
                return Result(error="held out task requires allow_held_out=True")
            raise
        if raw_task_id not in (task.task_id, task.canonical_id):
            raise ValueError("task marker mismatch")
        if expected_task_id is not None and parse_task_id(expected_task_id) != task.task_id:
            raise ValueError("assignment mismatch")
        root = PACK / task.task_id
        if (task_dir / "test_public.py").read_bytes() != (root / "test_public.py").read_bytes():
            raise ValueError("public drift")
        base = (root / "target.py").read_text(encoding="utf-8")
        try:
            source = _source(candidate_code_or_patch, base)
        except ValueError as exc:
            raise _Refused("submission") from exc
        if len(source.encode("utf-8")) > MAX_CANDIDATE_BYTES:
            raise _Refused("candidate too large")
        leg_timeout_s = min(10.0, max(1.0, float(timeout_s) / 2.0))
        cmd = [
            sys.executable,
            "-IBS",
            str(PACK / "bench.py"),
            str(root),
            str(reps),
            "--leg-timeout",
            f"{leg_timeout_s:.3f}",
        ]
        if validated_seeds is not None:
            cmd.extend(["--seeds", ",".join(str(s) for s in validated_seeds)])
        stdout = _run_bench(cmd, source, timeout_s=float(timeout_s))
        raw = json.loads(stdout)
        if not isinstance(raw, dict) or raw.keys() != Result.__dataclass_fields__.keys() - {
            "conclusive"
        }:
            raise ValueError("schema")
        data = cast(dict[str, Any], raw)
        rows = cast(list[list[int]], data["abba_ns"])
        seeds = cast(list[int], data["seeds"])
        speed = data["speedup"]
        if (
            type(data["abba_ns"]) is not list
            or type(data["seeds"]) is not list
            or not isinstance(data["error"], str)
            or any(
                type(data[k]) is not bool for k in ("public_passed", "hidden_passed", "improved")
            )
            or (data["hidden_passed"] and not data["public_passed"])
        ):
            raise ValueError("fields")
        if data["verdict"] == "pass":
            if (
                not data["hidden_passed"]
                or data["error"]
                or len(rows) != reps
                or len(seeds) != 2 * reps
                or any(type(s) is not int or not 0 <= s < _SEED_LIMIT for s in seeds)
                or len(set(seeds)) != len(seeds)
                or (validated_seeds is not None and seeds != validated_seeds)
                or type(speed) is not float
                or not math.isfinite(speed)
                or any(
                    type(row) is not list
                    or len(row) != 4
                    or any(type(x) is not int or x <= 0 for x in row)
                    or min(row[0], row[3]) < 100_000
                    for row in rows
                )
            ):
                raise ValueError("timings")
            ratios = sorted((a + d) / (b + c) for a, b, c, d in rows)
            if speed != median(ratios) or (
                data["improved"] and (speed < 1.15 or ratios[(reps - 1) // 4] <= 1.05)
            ):
                raise ValueError("speedup")
        elif data["verdict"] != "fail" or rows or seeds or speed is not None or data["improved"]:
            raise ValueError("verdict")
        data["abba_ns"] = tuple(tuple(row) for row in rows)
        data["seeds"] = tuple(seeds)
        # Failed tests after the hidden ones passed can also mean an invalid baseline timing.
        failed_tests = not data["hidden_passed"] and not data["error"]
        return Result(**data, conclusive=data["verdict"] == "pass" or failed_tests)
    except _Refused:
        return Result(error="invalid submission or worker failure", conclusive=True)
    except (
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        subprocess.SubprocessError,
    ):
        return Result(error="invalid submission or worker failure")
