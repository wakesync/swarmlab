"""One disposable interpreter per source-check phase. Never execute submitted code here."""

import math
import os
import pickle
import resource
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

SCAN_TIMEOUT = "source check deadline exceeded"


class ScanRejection(Exception):
    """Expected policy rejection, distinct from worker failure."""


class ScanError(RuntimeError):
    pass


def bounded[T, **P](fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Private pipes carry trusted Python objects; patch text is only a string field."""
    try:
        seconds = float(os.environ.get("SWARMLAB_SCAN_SECONDS", "10"))
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError
        payload = pickle.dumps((fn, args, kwargs))
        # Own temporary indexes here so even SIGKILL cannot strand them.
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, TMPDIR=tmp, PYTHONPATH=str(Path(__file__).parents[2]))
            with subprocess.Popen(
                [sys.executable, "-B", "-P", "-m", "swarmlab.sandbox.scan"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            ) as child:
                try:
                    data, _ = child.communicate(payload, timeout=seconds)
                finally:
                    if child.returncode is None:
                        with suppress(ProcessLookupError):
                            os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                if child.returncode:
                    raise ScanError("source check worker failed")
                success, result = pickle.loads(data)
    except subprocess.TimeoutExpired as exc:
        raise ScanError(SCAN_TIMEOUT) from exc
    except (OSError, ValueError, EOFError, pickle.PickleError) as exc:
        raise ScanError("source check worker failed") from exc
    if not success:
        if isinstance(result, ScanRejection):
            raise result
        raise ScanError("source check worker failed")
    return cast(T, result)


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (1536 << 20, 1536 << 20))
    function, arguments, options = pickle.load(sys.stdin.buffer)
    try:
        response = (True, function(*arguments, **options))
    except Exception as error:
        response = (False, error)
    pickle.dump(response, sys.stdout.buffer)
