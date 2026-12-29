"""One disposable interpreter per source-check phase. Never execute submitted code here."""

import ctypes
import math
import os
import pickle
import resource
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

# Keep application imports out of the supervisor.
if TYPE_CHECKING or __name__ != "__main__":
    from swarmlab.contracts.models import SCAN_FAILED, SCAN_TIMEOUT


class ScanRejection(Exception):
    """Expected policy rejection, distinct from worker failure."""


class ScanError(RuntimeError):
    pass


MAX_SCAN_BYTES = 32 << 20
MAX_SCAN_TIMEOUT_S = 120


def bounded[T, **P](fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Private pipes carry trusted Python objects; patch text is only a string field."""
    try:
        seconds = float(os.environ.get("SWARMLAB_SCAN_SECONDS", "10"))
        if not 0 < seconds <= MAX_SCAN_TIMEOUT_S:
            raise ValueError
        payload = pickle.dumps((fn, args, kwargs))
        if len(payload) > MAX_SCAN_BYTES:
            raise ScanError(SCAN_FAILED)
        deadline = time.monotonic() + seconds
        with subprocess.Popen(
            [sys.executable, "-B", "-P", __file__, str(os.getpid()), str(deadline)],
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).parents[2])),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as child:
            try:
                data, _ = child.communicate(payload, timeout=seconds)
            finally:
                if child.returncode is None:
                    child.terminate()
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            if child.returncode == 124:
                raise ScanError(SCAN_TIMEOUT)
            if child.returncode:
                raise ScanError(SCAN_FAILED)
            success, result = pickle.loads(data)
            if type(success) is not bool:
                raise ValueError
    except subprocess.TimeoutExpired as exc:
        raise ScanError(SCAN_TIMEOUT) from exc
    except ScanError:
        raise
    except Exception as exc:
        raise ScanError(SCAN_FAILED) from exc
    if not success:
        if isinstance(result, ScanRejection):
            raise result
        raise ScanError(SCAN_FAILED)
    return cast(T, result)


def _worker(seconds: float) -> None:
    os.setpgid(0, 0)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM, signal.SIGXCPU})
    signal.setitimer(signal.ITIMER_REAL, seconds + 0.5)
    cpu = math.ceil(seconds) + 1
    for kind, cap in ((resource.RLIMIT_CPU, cpu), (resource.RLIMIT_AS, 1536 << 20)):
        _, hard = resource.getrlimit(kind)
        limit = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
        resource.setrlimit(kind, (limit, limit))
    function, arguments, options = pickle.load(sys.stdin.buffer)
    try:
        response = (True, function(*arguments, **options))
    except Exception as error:
        response = (False, error)
    encoded = pickle.dumps(response)
    if len(encoded) > MAX_SCAN_BYTES:
        raise ValueError("oversized scan response")
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def _supervise(parent: int, deadline: float) -> int:
    # Fork only in this fresh, single-threaded interpreter. Keep the cleanup owner
    # outside the worker's process group so it can kill even blocked git children.
    stopping = False

    def notified(sig: int, _frame: object) -> None:
        nonlocal stopping
        # Linux also signals on creator *thread* exit. Only trust process identity.
        stopping = sig == signal.SIGTERM or stopping or os.getppid() != parent

    signal.signal(signal.SIGTERM, notified)
    signal.signal(signal.SIGUSR1, notified)
    if sys.platform == "linux" and ctypes.CDLL(None).prctl(1, signal.SIGUSR1, 0, 0, 0):
        raise OSError("PR_SET_PDEATHSIG")
    if os.getppid() != parent or deadline <= time.monotonic():
        return 124
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TMPDIR"] = tempfile.tempdir = tmp
        pid = os.fork()
        if not pid:
            try:
                _worker(max(0, deadline - time.monotonic()))
            except BaseException:
                os._exit(1)
            os._exit(0)
        try:
            with suppress(ProcessLookupError):
                os.setpgid(pid, pid)
            while not stopping and os.getppid() == parent and time.monotonic() < deadline:
                if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                    break
                time.sleep(0.01)
            else:
                return 124
        finally:
            with suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
            _, status = os.waitpid(pid, 0)
        return int(status != 0)


if __name__ == "__main__":
    sys.exit(_supervise(int(sys.argv[1]), float(sys.argv[2])))
