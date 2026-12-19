"""POSIX oracle primitives. Run inside an outer sandbox with read-only tools.

A fresh cwd and environment do not isolate host files, network or credentials
available to the same uid. Callers must mount frozen references separately.
"""

import ctypes
import math
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class Output:
    returncode: int
    stdout: bytes
    stderr: bytes
    wall_ns: int
    peak_kib: int
    failure: str | None
    combined: bytes = b""


def _group() -> Path | None:
    """Use a delegated unified hierarchy only if both accounting and kill work."""
    with suppress(OSError):
        for row in Path("/proc/self/cgroup").read_text().splitlines():
            if row.startswith("0::"):
                group = Path("/sys/fs/cgroup") / row[3:].lstrip("/") / f"oracle-{uuid4().hex}"
                group.mkdir()
                if (
                    os.access(group / "cgroup.kill", os.W_OK)
                    and os.access(group / "cgroup.procs", os.W_OK)
                    and os.access(group / "memory.peak", os.R_OK)
                ):
                    return group
                group.rmdir()
    return None


def _kill_adopted() -> None:
    # The supervisor is single-threaded and does not reap during this scan.
    root = os.getpid()
    try:
        children: list[str] = Path(f"/proc/{root}/task/{root}/children").read_text().split()
    except OSError:
        children = []
        for entry in Path("/proc").iterdir():
            if entry.name.isdecimal():
                with suppress(OSError):
                    if (
                        f"PPid:\t{root}"
                        in (entry / "status").read_text(errors="replace").splitlines()
                    ):
                        children.append(entry.name)
    for token in children:
        with suppress(ProcessLookupError):
            os.kill(int(token), signal.SIGKILL)


def _sample(root: int) -> int:
    """Sum live descendant RSS (shared pages can be counted more than once)."""
    pending = [root]
    seen = {root}
    total = 0
    while pending:
        parent = pending.pop()
        for children in Path(f"/proc/{parent}/task").glob("*/children"):
            with suppress(OSError):
                for token in children.read_text().split():
                    pid = int(token)
                    if pid in seen:
                        continue
                    seen.add(pid)
                    pending.append(pid)
                    for line in Path(f"/proc/{pid}/status").read_bytes().splitlines():
                        if line.startswith(b"VmRSS:"):
                            total += int(line.split()[1])
                            break
    return total


def _supervise(fd: int, argv: list[str]) -> None:
    """Fresh interpreter keeps the caller's RSS out of child wait4 accounting.

    Prefer cgroup v2 memory.peak (charged bytes). Otherwise sample tree RSS
    every ~2 ms and retain wait4 high-water marks even for short-lived orphans.
    Concurrent peaks between samples may be missed. This is not isolation.
    """
    stopping = False

    def stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        raise RuntimeError("cannot supervise descendants")
    os.set_inheritable(fd, False)
    group = _group()
    start = time.perf_counter_ns()
    child = os.fork()
    if not child:
        try:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.setsid()
            if group:
                (group / "cgroup.procs").write_text("0")
            os.execvp(argv[0], argv)
        except OSError as exc:
            os.write(fd, b"launch_error ")
            os.write(2, str(exc).encode())
            os._exit(127)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGCHLD})
    peak = 0
    code = None
    try:
        while True:
            try:
                pid, status, usage = os.wait4(-1, os.WNOHANG)
            except ChildProcessError:
                elapsed = time.perf_counter_ns() - start
                break
            if pid:
                peak = max(peak, int(usage.ru_maxrss))
                if pid == child:
                    code = os.waitstatus_to_exitcode(status)
                continue
            if stopping:
                if group:
                    with suppress(OSError):
                        (group / "cgroup.kill").write_text("1")
                if code is None:  # The leader PID cannot have been reused yet.
                    with suppress(ProcessLookupError):
                        os.killpg(child, signal.SIGKILL)
                    with suppress(ProcessLookupError):
                        os.kill(child, signal.SIGKILL)
                _kill_adopted()
            elif not group:
                peak = max(peak, _sample(os.getpid()))
            signal.sigtimedwait({signal.SIGCHLD}, 0.002)
    finally:
        if group:
            with suppress(OSError):
                (group / "cgroup.kill").write_text("1")
            try:
                peak = int((group / "memory.peak").read_text()) // 1024
            finally:
                with suppress(OSError):
                    group.rmdir()
    os.write(fd, f"{code} {peak} {elapsed}".encode())


if __name__ == "__main__":
    _supervise(int(sys.argv[1]), sys.argv[2:])
    sys.exit()


def execute(argv: tuple[str, ...], data: bytes, timeout: float, limit: int) -> Output:
    """Drain both streams concurrently, failing closed on either overflow.

    Linux wall time and timeout cover the full process tree. Fallback peak_kib
    includes the forked helper baseline, common to both sides of peak_delta_kib.
    Combined bytes follow selector read order, not a timestamp for simultaneous writes.
    """
    if not argv:
        raise ValueError("empty argv")
    combined = bytearray()
    last_fd: int | None = None
    if not math.isfinite(timeout) or timeout <= 0 or limit < 1:
        raise ValueError("invalid execution bounds")
    out, err = bytearray(), bytearray()
    failure = None
    with (
        tempfile.TemporaryDirectory() as cwd,
        tempfile.TemporaryFile() as source,
        tempfile.TemporaryFile() as report,
        selectors.DefaultSelector() as sel,
    ):
        source.write(data)
        source.seek(0)
        env = {
            "PATH": os.defpath,
            "HOME": cwd,
            "TMPDIR": cwd,
            "LC_ALL": "C",
            "TZ": "UTC",
            "PYTHONHASHSEED": "0",
        }
        linux = sys.platform == "linux"
        command = (
            (sys.executable, "-IS", str(Path(__file__).resolve()), str(report.fileno()), *argv)
            if linux
            else argv
        )
        start = time.perf_counter_ns()
        proc = subprocess.Popen(
            command,
            pass_fds=(report.fileno(),) if linux else (),
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
        assert proc.stdout and proc.stderr
        with proc.stdout, proc.stderr:
            try:
                sel.register(proc.stdout, selectors.EVENT_READ)
                sel.register(proc.stderr, selectors.EVENT_READ)
                while True:
                    remaining = timeout - (time.perf_counter_ns() - start) / 1e9
                    if remaining <= 0:
                        failure = "timeout"
                        break
                    if not sel.get_map():
                        if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
                            break
                        time.sleep(min(remaining, 0.001))
                        continue
                    for key, _ in sel.select(remaining):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fd)
                            continue
                        buf = out if key.fileobj is proc.stdout else err
                        room = limit - len(buf)
                        buf.extend(chunk[:room])
                        # End partial lines on stream switches, not on read boundaries.
                        if room and last_fd != key.fd and combined and not combined.endswith(b"\n"):
                            combined.extend(b"\n")
                        combined.extend(chunk[:room])
                        last_fd = key.fd
                        if len(chunk) > room:
                            failure = "output_limit"
                            break
                    if failure:
                        break
            finally:
                with suppress(ProcessLookupError):
                    if linux:
                        os.kill(proc.pid, signal.SIGTERM)
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                # Popen.__exit__ would wait indefinitely, even on an error.
                deadline = time.monotonic() + 1
                forced = False
                while True:
                    pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                    if pid:
                        break
                    if time.monotonic() >= deadline:
                        if forced:
                            raise RuntimeError("oracle supervisor could not be reaped")
                        os.kill(proc.pid, signal.SIGKILL)
                        forced = True
                        deadline = time.monotonic() + 1
                    time.sleep(0.002)
                proc.returncode = os.waitstatus_to_exitcode(status)
                if forced:
                    raise RuntimeError("oracle supervisor teardown timed out")
            elapsed = time.perf_counter_ns() - start
            rss = usage.ru_maxrss // (1024 if sys.platform == "darwin" else 1)
            code = proc.returncode
            if linux:
                report.seek(0)
                metrics = report.read().split()
                if metrics and metrics[0] == b"launch_error":
                    failure = failure or "launch_error"
                    metrics = metrics[1:]
                if metrics:
                    code, rss, elapsed = map(int, metrics)
                elif not failure:
                    raise RuntimeError("oracle supervisor failed")
                else:
                    rss = 0
            return Output(code, bytes(out), bytes(err), elapsed, int(rss), failure, bytes(combined))


class NonReproduction(ValueError):
    """The original signature was absent on replay."""


def validate_budget(max_evals: int, max_wall_s: float | None) -> None:
    if (
        type(max_evals) is not int
        or max_evals <= 0
        or (max_wall_s is not None and (not math.isfinite(max_wall_s) or max_wall_s <= 0))
    ):
        raise ValueError("invalid shrink budget")


def ddmin[T](
    events: Sequence[T],
    fails: Callable[[tuple[T, ...]], bool],
    *,
    max_evals: int = 64,
    max_wall_s: float | None = None,
) -> tuple[T, ...]:
    """Return best failure within budget, checking time between predicate calls."""
    validate_budget(max_evals, max_wall_s)
    deadline = time.monotonic() + max_wall_s if max_wall_s is not None else math.inf
    current = tuple(events)
    if not fails(current):
        raise NonReproduction("initial sequence does not reproduce")
    if not current or max_evals == 1 or time.monotonic() >= deadline:
        return current
    remaining = max_evals - 2
    if fails(()):
        return ()
    n = 2
    while len(current) >= 2:
        width = (len(current) + n - 1) // n
        for i in range(0, len(current), width):
            if not remaining or time.monotonic() >= deadline:
                return current
            remaining -= 1
            trial = current[:i] + current[i + width :]
            if fails(trial):
                current = trial
                n = max(2, n - 1)
                break
        else:
            if n >= len(current):
                break
            n = min(len(current), n * 2)
    return current
