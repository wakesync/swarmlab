"""Algorithmic optimization benchmark pack v1. Invoke verification inside an isolated Witness guest only."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any, Literal, NoReturn, cast

PACK_ID = "algo-opt-pack-v1"
PACK = Path(__file__).resolve().parents[3] / "problems" / PACK_ID
MANIFEST_SHA256 = "86495888cf73892954385912df5c1fb49b3712fe7f21ac5e019bf33419eb23ce"
LOCK_SHA256 = "9057856a9069d23b4cc57c8f2eb89aa5a7abe4f8d12981d43b9d0840587d5f39"
MAX_CANDIDATE_BYTES = 65_536
_MAX_FILE_BYTES = 1024 * 1024
_MAX_REPORT_BYTES = 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 65_536
_REAP_TIMEOUT_S = 5.0
# ``Popen.returncode`` for a lost status. No real exit code or signal has this value.
_LOST_STATUS = sys.maxsize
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


# The Witness guest mounts this file alone and imports it as a top-level module, so it cannot
# share helpers with the other packs.
def _read_regular(path: Path, limit: int = _MAX_FILE_BYTES) -> bytes:
    """Read one single-link regular file, not a final symlink, up to ``limit`` bytes."""
    if type(limit) is not int or not 0 <= limit <= _MAX_FILE_BYTES:
        raise ValueError("invalid file limit")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a regular file")
        if info.st_size > limit:
            raise ValueError("oversize file")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversize file")
    return data


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_constant(_name: str) -> NoReturn:
    raise ValueError("non-finite JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _strict_json(raw: str | bytes) -> Any:
    """Parse JSON with byte, node and depth limits, unique keys and finite numbers."""
    data = raw.encode() if isinstance(raw, str) else raw
    if len(data) > _MAX_FILE_BYTES:
        raise ValueError("oversize JSON")
    remaining = _MAX_JSON_NODES

    def visit(item: object, depth: int) -> None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > _MAX_JSON_DEPTH:
            raise ValueError("JSON structure limit")
        if isinstance(item, dict):
            for value in cast(dict[str, object], item).values():
                visit(value, depth + 1)
        elif isinstance(item, list):
            for child in cast(list[object], item):
                visit(child, depth + 1)

    try:
        parsed = json.loads(
            data.decode(),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("JSON structure limit") from exc
    visit(parsed, 0)
    return parsed


def _read_verified_manifest(pack_dir: Path = PACK) -> dict[str, Any]:
    manifest_path = pack_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("missing manifest")
    raw = _read_regular(manifest_path)
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("manifest drift")
    manifest = cast(dict[str, Any], _strict_json(raw))
    if manifest.get("pack_id") != PACK_ID:
        raise ValueError("pack id drift")
    return manifest


def _parse_task_row(row: dict[str, Any]) -> Task:
    speed = row.get("expected_speedup", 0)
    if type(speed) not in (int, float) or not 0 < speed <= 1e12:
        raise ValueError("invalid speedup")
    if type(row.get("never_train")) is not bool:
        raise ValueError("invalid split flag")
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
            if hashlib.sha256(_read_regular(file_path)).hexdigest() != digest:
                raise ValueError("pack drift")
        bench_path = PACK / "bench.py"
        if (
            bench_path.is_symlink()
            or not bench_path.is_file()
            or hashlib.sha256(_read_regular(bench_path)).hexdigest() != manifest["bench_sha256"]
        ):
            raise ValueError("bench drift")
        return task
    raise ValueError("unknown task")


def materialize_task(task_id: str, dest_dir: Path, *, allow_held_out: bool = False) -> Path:
    """Copy only public task files into an empty directory. Fails closed on held_out."""
    task = load_task(task_id, allow_held_out=allow_held_out)
    if dest_dir.is_symlink():
        raise ValueError("symlink destination")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with os.scandir(dest_dir) as entries:
        if next(entries, None) is not None:
            raise ValueError("expected empty destination")
    root = PACK / task.task_id
    for name in ("target.py", "test_public.py"):
        with (dest_dir / name).open("xb") as handle:
            handle.write(_read_regular(root / name))
    with (dest_dir / ".task").open("x", encoding="utf-8") as handle:
        handle.write(task.canonical_id)
    return dest_dir


def verify_pack_lock(pack_dir: Path = PACK, lock_path: Path | None = None) -> None:
    """Verify pack lock.json SHA-256, every file digest, and manifest integrity fail-closed."""
    resolved_lock = lock_path if lock_path is not None else pack_dir / "lock.json"
    if resolved_lock.is_symlink() or not resolved_lock.is_file():
        raise ValueError("algo-opt lock missing or symlinked")
    raw = _read_regular(resolved_lock)
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256:
        raise ValueError("algo-opt lock drift")
    expected_obj: object = _strict_json(raw)
    if not isinstance(expected_obj, dict):
        raise ValueError("malformed algo-opt lock")
    expected = cast(dict[str, str], expected_obj)
    folders = {pack_dir / Path(name).parent for name in expected} | {pack_dir}
    try:
        for folder in folders:
            if folder.is_symlink():
                raise ValueError("symlinked algo-opt pack directory")
            with os.scandir(folder) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_symlink():
                        raise ValueError(f"symlinked algo-opt pack entry: {path}")
                    rel = path.relative_to(pack_dir).as_posix()
                    if path not in folders and path != resolved_lock and rel not in expected:
                        raise ValueError(f"unexpected algo-opt pack entry: {rel}")
    except OSError as exc:
        raise ValueError("missing algo-opt pack entry") from exc
    for name, digest in expected.items():
        target = pack_dir / name
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"missing algo-opt pack entry: {name}")
        if hashlib.sha256(_read_regular(target)).hexdigest() != digest:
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


class _CleanupError(subprocess.SubprocessError):
    """The child or its group could not be safely started, verified, killed or reaped."""


def _exclusive_reaping() -> bool:
    """True if ``SIGCHLD`` has its default action, so an exited child stays ours until we reap it.

    An ignored signal makes the kernel reap children, and a handler may reap them. Either frees
    the PID and group ID before our kill. ``getsignal`` gives None for a handler that Python did
    not install, which is refused too.

    Python cannot see everything. We assume that no other thread waits for any child, such as
    with ``waitpid(-1)``, and that no native code changes the action of ``SIGCHLD`` or sets
    ``SA_NOCLDWAIT`` after the interpreter starts. A child lost that way fails the call when we
    notice it, but a PID reused between a check and its signal would go unnoticed.
    """
    return signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL


def _require_exclusive_reaping() -> None:
    """Refuse to start a child that something else could reap."""
    if not _exclusive_reaping():
        raise _CleanupError("SIGCHLD does not have its default action")


def _owns_child(pid: int) -> bool:
    """True only if ``pid`` is our unreaped child, so the PID cannot have been recycled."""
    if type(pid) is not int or pid <= 1:
        return False
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
    except OSError:
        return False
    return True


def _owns_group(pid: int) -> bool:
    """True only if ``pid`` is our unreaped child and leads a group other than ours.

    ``killpg(1)`` signals every process we may signal and ``killpg(0)`` signals our own group.
    The action of ``SIGCHLD`` is checked again, because it may have changed since the spawn.
    """
    try:
        return (
            _exclusive_reaping()
            and _owns_child(pid)
            and os.getpgid(pid) == pid
            and os.getpgrp() != pid
        )
    except OSError:
        return False


def _reap(proc: subprocess.Popen[bytes]) -> str | None:
    """Reap our child within ``_REAP_TIMEOUT_S`` and return what went wrong, if anything.

    ``Popen.wait`` reports status 0 for a child that something else reaped. This does not. It
    records ``_LOST_STATUS``, because ``Popen.__del__`` waits again while there is no return code,
    and the PID may belong to another child by then.
    """
    deadline = time.monotonic() + _REAP_TIMEOUT_S
    while proc.returncode is None:
        try:
            pid, status = os.waitpid(proc.pid, os.WNOHANG)
        except OSError:
            proc.returncode = _LOST_STATUS
            return "child exit status was lost"
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
        elif time.monotonic() >= deadline:
            return "child could not be reaped"
        else:
            time.sleep(0.001)
    return None


def _terminate(proc: subprocess.Popen[bytes]) -> str | None:
    """Kill the verified group, then reap its leader. Return the first failure, if any.

    Without a verified group, or if its kill fails, only our own unreaped child is killed.
    ``Popen.kill`` polls first. It may reap the child, or record status 0 for a lost one, so
    ``error`` is kept whatever the return code says.
    """
    error = None
    if _owns_group(proc.pid):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError as exc:
            error = f"group kill failed: {type(exc).__name__}"
    else:
        error = "unverified child process group"
    if error and _owns_child(proc.pid):
        with contextlib.suppress(OSError):
            proc.kill()
    for stream in (proc.stdin, proc.stdout):
        if stream:
            with contextlib.suppress(OSError):
                stream.close()
    unreaped = _reap(proc)
    return error or unreaped


@contextlib.contextmanager
def _supervised(proc: subprocess.Popen[bytes]) -> Generator[None]:
    """Leave no child behind, in bounded time. ``Popen.__exit__`` would wait without limit.

    A failed cleanup replaces the result and any ordinary error, because a surviving process
    is a verifier failure and not a property of the submission.
    """
    # Checked before any wait or signal: ``waitpid(-1)`` would reap an unrelated child.
    if type(proc.pid) is not int or proc.pid <= 1:
        raise ValueError("invalid child process group")
    try:
        yield
    except Exception as exc:
        if error := _terminate(proc):
            raise _CleanupError(error) from exc
        raise
    except BaseException:
        _terminate(proc)
        raise
    if error := _terminate(proc):
        raise _CleanupError(error)


def _run_bench(
    cmd: list[str], source: str, *, timeout_s: float, env: dict[str, str] | None = None
) -> str:
    """Run the worker with bounded output and kill its group before reaping its leader.

    If the group cannot be verified or killed, the call raises, whatever the worker reported.
    """
    deadline = time.monotonic() + timeout_s
    out = bytearray()
    pending = memoryview(source.encode())
    with selectors.DefaultSelector() as selector:
        _require_exclusive_reaping()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        with _supervised(proc):
            assert proc.stdin and proc.stdout
            for stream, event in (
                (proc.stdin, selectors.EVENT_WRITE),
                (proc.stdout, selectors.EVENT_READ),
            ):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, event)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout_s)
                for key, _ in selector.select(remaining):
                    if key.fileobj is proc.stdin:
                        try:
                            pending = pending[os.write(key.fd, pending[:65536]) :]
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            pending = pending[:0]
                        if not pending:
                            selector.unregister(proc.stdin)
                            proc.stdin.close()
                        continue
                    try:
                        chunk = os.read(key.fd, min(65536, _MAX_REPORT_BYTES + 1 - len(out)))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(proc.stdout)
                    out += chunk
                    if len(out) > _MAX_REPORT_BYTES:
                        raise subprocess.SubprocessError("child output exceeds its limit")
            while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout_s)
                time.sleep(0.001)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return out.decode()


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
    """Verify candidate source or unified diff against a Witness-materialized task_dir.

    The calling process must reap its children exclusively during the call: ``SIGCHLD`` keeps its
    default action, no other thread waits for arbitrary children, such as with ``waitpid(-1)``,
    and no native code sets ``SA_NOCLDWAIT``. Waiting for another child by its own PID is safe.
    Any other ``SIGCHLD`` action that Python can see gives a result that is not ``conclusive``.
    Python cannot detect the other violations, so the caller must rule them out.
    """
    try:
        if type(allow_held_out) is not bool:
            return Result(error="allow_held_out must be bool")
        if type(candidate_code_or_patch) is not str or not candidate_code_or_patch.strip():
            raise _Refused("empty submission")
        if len(candidate_code_or_patch) > MAX_CANDIDATE_BYTES:
            raise _Refused("candidate too large")
        if len(candidate_code_or_patch.encode("utf-8")) > MAX_CANDIDATE_BYTES:
            raise _Refused("candidate too large")
        if (
            paired is not True
            or type(reps) is not int
            or not 1 <= reps <= 20
            or type(timeout_s) not in (int, float)
            or not 0 < timeout_s <= 600
        ):
            raise ValueError("configuration")
        validated_seeds = _validate_replay_seeds(replay_seeds, reps)
        if task_dir.is_symlink():
            raise ValueError("symlink workspace")
        task_dir = task_dir.resolve()
        with os.scandir(task_dir) as entries:
            if any(e.name not in {".task", "test_public.py", "target.py"} for e in entries):
                raise ValueError("unexpected files")
        _read_regular(task_dir / "target.py")
        raw_task_id = _read_regular(task_dir / ".task", 256).decode().strip()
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
        if _read_regular(task_dir / "test_public.py") != _read_regular(root / "test_public.py"):
            raise ValueError("public drift")
        base = _read_regular(root / "target.py").decode()
        # Match text-mode reads, so patches with LF context apply to any checkout.
        base = base.replace("\r\n", "\n").replace("\r", "\n")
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
        # A killed worker cannot remove its own temporary directories.
        with TemporaryDirectory() as scratch:
            env = {**os.environ, "TMPDIR": scratch}
            stdout = _run_bench(cmd, source, timeout_s=float(timeout_s), env=env)
        raw = _strict_json(stdout)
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
                    or any(type(x) is not int or not 0 < x < 2**63 for x in row)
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
