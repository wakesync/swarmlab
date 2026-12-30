"""CPU regression pack. Invoke verification inside an isolated Witness guest only."""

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
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Literal, NoReturn, cast

PACK = Path(__file__).resolve().parents[3] / "problems" / "cpu-perf-regression-v1"
Split = Literal["train", "held_out"]
_MAX_FILE_BYTES = 1024 * 1024
_MAX_SUBMISSION_BYTES = 1024 * 1024
_MAX_REPORT_BYTES = 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 65_536
_REAP_TIMEOUT_S = 5.0
# ``Popen.returncode`` for a lost status. No real exit code or signal has this value.
_LOST_STATUS = sys.maxsize
_TASK_FILES = frozenset({".task", "test_public.py", "target.py"})


@dataclass(frozen=True)
class Task:
    task_id: str
    split: Split
    never_train: bool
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
    error: str = ""
    # Set when the verifier itself failed. The submission is then unmeasured, not wrong.
    infra_error: str | None = None


class _Rejected(ValueError):
    """The submission or its task directory is at fault, not the verifier."""


_REJECTED = "invalid submission or worker failure"
_FAILURES = (
    OSError,
    ValueError,
    TypeError,
    OverflowError,
    RecursionError,
    subprocess.SubprocessError,
)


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


def _manifest() -> dict[str, Any]:
    raw = _read_regular(PACK / "manifest.json")
    if (
        hashlib.sha256(raw).hexdigest()
        != "7e3af31911c38a79cae6b54e86c877aea4156348dc8fd66c15833840a10abdce"
    ):
        raise ValueError("manifest drift")
    return _strict_json(raw)


def list_tasks(split: Split | None = "train") -> tuple[Task, ...]:
    if split not in (None, "train", "held_out"):
        raise ValueError("unknown split")
    manifest = _manifest()
    return tuple(Task(**row) for row in manifest["tasks"] if split is None or row["split"] == split)


def load_task(task_id: str) -> Task:
    for task in list_tasks(None):
        if task.task_id == task_id:
            root = PACK / task_id
            for name, digest in task.sha256.items():
                if hashlib.sha256(_read_regular(root / name)).hexdigest() != digest:
                    raise ValueError("pack drift")
            bench = _read_regular(PACK / "bench.py")
            if hashlib.sha256(bench).hexdigest() != _manifest()["bench_sha256"]:
                raise ValueError("bench drift")
            return task
    raise ValueError("unknown task")


def materialize_task(task_id: str, dest_dir: Path, *, allow_held_out: bool = False) -> Path:
    if load_task(task_id).never_train and allow_held_out is not True:
        raise ValueError("held out")
    if dest_dir.is_symlink():
        raise ValueError("symlink destination")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with os.scandir(dest_dir) as entries:
        if next(entries, None) is not None:
            raise ValueError("expected empty destination")
    for name in ("target.py", "test_public.py"):
        with (dest_dir / name).open("xb") as handle:
            handle.write(_read_regular(PACK / task_id / name))
    with (dest_dir / ".task").open("x") as handle:
        handle.write(task_id)
    return dest_dir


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


class _OutputLimit(subprocess.SubprocessError):
    """The child wrote more than its output cap."""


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


def _run_bounded(
    command: list[str],
    data: bytes,
    timeout_s: float,
    limit: int,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    """Run a child in its own process group and return at most ``limit`` bytes of stdout.

    The group is killed before its leader is reaped, so the group id cannot have been
    reused. If that cleanup fails, the call raises instead of returning output. The
    selector exists before the child does, so its failure cannot leave a child outside the
    deadline and the cleanup.
    """
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 600:
        raise ValueError("invalid timeout")
    if type(limit) is not int or not 1 <= limit <= _MAX_REPORT_BYTES:
        raise ValueError("invalid output limit")
    # A patched source is at most the submission plus the pinned base.
    if len(data) > _MAX_SUBMISSION_BYTES + _MAX_FILE_BYTES:
        raise ValueError("oversize input")
    deadline = time.monotonic() + timeout_s
    out = bytearray()
    pending = memoryview(data)
    with selectors.DefaultSelector() as selector:
        _require_exclusive_reaping()
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
        with _supervised(proc):
            assert proc.stdin and proc.stdout
            os.set_blocking(proc.stdin.fileno(), False)
            os.set_blocking(proc.stdout.fileno(), False)
            selector.register(proc.stdin, selectors.EVENT_WRITE)
            selector.register(proc.stdout, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_s)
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
                        chunk = os.read(key.fd, min(65536, limit + 1 - len(out)))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(proc.stdout)
                    out += chunk
                    if len(out) > limit:
                        raise _OutputLimit("child output exceeds its limit")
            while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                time.sleep(0.001)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return bytes(out)


def _run_worker(command: list[str], source: str, timeout_s: float) -> str:
    """Run the worker in its own process group and leave no process behind.

    A hanging submission would otherwise outlive the timeout, keep its CPU busy and
    slow down every later measurement on it, the baseline check included.
    """
    return _run_bounded(command, source.encode(), timeout_s, _MAX_REPORT_BYTES).decode()


def _bench(root: Path, source: str, reps: int) -> Result:
    """Run the pinned worker once and check its whole report. Raises on a bad report."""
    command = [sys.executable, "-IBS", str(PACK / "bench.py"), str(root), str(reps)]
    raw = _strict_json(_run_worker(command, source, 30))
    if not isinstance(raw, dict) or raw.keys() != Result.__dataclass_fields__.keys() - {
        "infra_error"
    }:
        raise ValueError("schema")
    data = cast(dict[str, Any], raw)
    rows = cast(list[list[int]], data["abba_ns"])
    speed = data["speedup"]
    if (
        type(data["abba_ns"]) is not list
        or not isinstance(data["error"], str)
        or any(type(data[k]) is not bool for k in ("public_passed", "hidden_passed", "improved"))
        or (data["hidden_passed"] and not data["public_passed"])
    ):
        raise ValueError("fields")
    if data["verdict"] == "pass":
        if (
            not data["hidden_passed"]
            or data["error"]
            or len(rows) != reps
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
    elif data["verdict"] != "fail" or rows or speed is not None or data["improved"]:
        raise ValueError("verdict")
    data["abba_ns"] = tuple(tuple(row) for row in rows)
    return Result(**data)


def _has_only_task_files(task_dir: Path) -> bool:
    """Stop at the first unexpected entry, so a flooded directory costs nothing."""
    seen: set[str] = set()
    with os.scandir(task_dir) as entries:
        for entry in entries:
            if entry.name not in _TASK_FILES or not entry.is_file(follow_symlinks=False):
                return False
            if entry.stat(follow_symlinks=False).st_nlink != 1:
                return False
            seen.add(entry.name)
    return len(seen) == len(_TASK_FILES)


def verify_candidate(
    task_dir: Path,
    candidate_code_or_patch: str,
    reps: int = 9,
    paired: bool = True,
    *,
    expected_task_id: str | None = None,
) -> Result:
    """Verify one submission. ``infra_error`` marks a verifier failure, not a wrong answer.

    The calling process must reap its children exclusively during the call: ``SIGCHLD`` keeps its
    default action, no other thread waits for arbitrary children, such as with ``waitpid(-1)``,
    and no native code sets ``SA_NOCLDWAIT``. Waiting for another child by its own PID is safe.
    Any other ``SIGCHLD`` action that Python can see is reported as ``infra_error``.
    Python cannot detect the other violations, so the caller must rule them out.
    """
    try:
        if type(candidate_code_or_patch) is not str or not candidate_code_or_patch.strip():
            raise _Rejected("empty submission")
        # The limit counts UTF-8 bytes. A character takes one to four of them, so the cheap
        # character count only avoids encoding a text that is certainly too large.
        if len(candidate_code_or_patch) > _MAX_SUBMISSION_BYTES:
            raise _Rejected("oversize submission")
        try:
            encoded = candidate_code_or_patch.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _Rejected("submission is not valid Unicode") from exc
        if len(encoded) > _MAX_SUBMISSION_BYTES:
            raise _Rejected("oversize submission")
        if paired is not True or type(reps) is not int or not 1 <= reps <= 20:
            raise ValueError("configuration")
        if len(candidate_code_or_patch.splitlines()) > 65536 or task_dir.is_symlink():
            raise _Rejected("invalid workspace or source")
        task_dir = task_dir.resolve()
        if not _has_only_task_files(task_dir):
            raise _Rejected("unexpected files")
        task = load_task(_read_regular(task_dir / ".task").decode())
        if expected_task_id is not None and expected_task_id != task.task_id:
            raise _Rejected("assignment mismatch")
        root = PACK / task.task_id
        public = _read_regular(root / "test_public.py")
        try:
            drift = _read_regular(task_dir / "test_public.py", len(public)) != public
        except ValueError:
            drift = True
        if drift:
            raise _Rejected("public drift")
        base = _read_regular(root / "target.py").decode()
        try:
            source = _source(candidate_code_or_patch, base)
        except (ValueError, IndexError, OverflowError) as exc:
            raise _Rejected("submission") from exc
        try:
            result = _bench(root, source, reps)
        except subprocess.TimeoutExpired:
            result = Result(error=_REJECTED)
        # The worker reports a failed spawn or a full disk like a crash of the submission.
        # Only a baseline that still works puts the blame on the submission.
        if result.verdict != "pass" and not _bench(root, base, 1).hidden_passed:
            raise OSError("the pinned baseline fails as well")
        return result
    except _Rejected:
        return Result(error=_REJECTED)
    except _FAILURES as exc:
        return Result(error="verifier failure", infra_error=f"{type(exc).__name__}: {exc}"[:500])
