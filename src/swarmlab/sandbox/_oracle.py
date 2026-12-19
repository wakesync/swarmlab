"""POSIX oracle primitives. Run inside an outer sandbox with read-only tools.

A fresh cwd and environment do not isolate host files, network or credentials
available to the same uid. Callers must mount frozen references separately.
"""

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


@dataclass(frozen=True)
class Output:
    returncode: int
    stdout: bytes
    stderr: bytes
    wall_ns: int
    peak_kib: int
    failure: str | None


def execute(argv: tuple[str, ...], data: bytes, timeout: float, limit: int) -> Output:
    """Drain both streams concurrently, failing closed on either overflow."""
    if not math.isfinite(timeout) or timeout <= 0 or limit < 1:
        raise ValueError("invalid execution bounds")
    out, err = bytearray(), bytearray()
    failure = None
    with (
        tempfile.TemporaryDirectory() as cwd,
        tempfile.TemporaryFile() as source,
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
        start = time.perf_counter_ns()
        with subprocess.Popen(
            argv,
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=True,
        ) as proc:
            assert proc.stdout and proc.stderr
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
                        if len(chunk) > room:
                            failure = "output_limit"
                            break
                    if failure:
                        break
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
            elapsed = time.perf_counter_ns() - start
            rss = usage.ru_maxrss // (1024 if sys.platform == "darwin" else 1)
            return Output(proc.returncode, bytes(out), bytes(err), elapsed, int(rss), failure)


def ddmin[T](events: Sequence[T], fails: Callable[[tuple[T, ...]], bool]) -> tuple[T, ...]:
    """Reduce to a deletion-minimal ordered subsequence under a stable predicate."""
    current = tuple(events)
    if not fails(current):
        raise ValueError("initial sequence does not reproduce")
    if fails(()):
        return ()
    n = 2
    while len(current) >= 2:
        width = (len(current) + n - 1) // n
        for i in range(0, len(current), width):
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
