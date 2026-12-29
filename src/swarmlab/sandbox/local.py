import contextlib
import hashlib
import json
import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable

from swarmlab.contracts.models import SandboxKind

from .protocol import ExecutionOutput, ExecutionRequest


def environment(request: ExecutionRequest) -> dict[str, str]:
    return {
        **{k: v for k, v in request.env.items() if k in {"LANG", "LC_ALL", "TZ"}},
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }


_REAP_SECONDS = 2


def _wait_leader(proc: subprocess.Popen[bytes], deadline: float) -> None:
    """Wait for exit without reaping, so that nothing else can take over the group ID."""
    if not hasattr(os, "waitid"):  # macOS before Python 3.13: this reaps
        proc.wait(timeout=max(0, deadline - time.monotonic()))
        return
    delay = 0.0005  # the same polling as Popen.wait
    while os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, 0)
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, 0.05)


def _stop_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill what is left of the process group, then reap its leader.

    After the leader is reaped the group ID may belong to someone else, so it is never
    signalled then. A process that left the group is not reached.
    """
    if proc.returncode is not None:
        return
    if hasattr(os, "waitid"):
        # Fails if the leader is no longer ours, for example when SIGCHLD is ignored.
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if sys.platform == "linux":  # elsewhere a group of zombies answers like this
            raise
    proc.wait(timeout=_REAP_SECONDS)


def execute(
    request: ExecutionRequest,
    command: tuple[str, ...],
    kind: SandboxKind,
    reason: str | None,
    identity: str,
    *,
    remove: Callable[[], bool] | None = None,
) -> ExecutionOutput:
    """Run ``command`` in its own process group and stop the whole group on every way out.

    ``remove`` is for a docker client: it removes the container and returns True only if
    the container is certainly gone. An uncertain cleanup raises instead of returning.
    """
    env = environment(request)
    digest = hashlib.sha256(
        json.dumps([kind.value, identity, env], sort_keys=True).encode()
    ).hexdigest()
    start = time.monotonic()
    timeout = False
    deadline = start + request.timeout_seconds
    out, err = bytearray(), bytearray()
    limit = 1024 * 1024  # per stream; never score a truncated result
    overflow = False
    removed = remove is None
    proc = subprocess.Popen(
        command,
        cwd=request.workdir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stderr is not None
        with proc.stdout, proc.stderr, selectors.DefaultSelector() as poller:
            buffers = {proc.stdout.fileno(): out, proc.stderr.fileno(): err}
            for fd in buffers:
                poller.register(fd, selectors.EVENT_READ)
            try:
                while poller.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, request.timeout_seconds)
                    for key, _ in poller.select(remaining):
                        block = os.read(key.fd, 65536)
                        if not block:
                            poller.unregister(key.fd)
                            continue
                        buf = buffers[key.fd]
                        room = limit - len(buf)
                        overflow |= len(block) > room
                        buf.extend(block[:room])
                _wait_leader(proc, deadline)
            except subprocess.TimeoutExpired:
                timeout = True
            # Before the pipes close, or a writer could die of that instead.
            _stop_group(proc)
        duration = time.monotonic() - start
        # Docker answers 125 when the run did not start or its outcome is unknown.
        unknown = proc.returncode < 0 or proc.returncode == 125
        if remove is not None and (timeout or unknown):
            gone = remove()
            removed = True
            if not gone:
                raise RuntimeError("container removal not confirmed")
            if not timeout:
                raise RuntimeError("docker did not report the outcome of the run")
    except BaseException:
        with contextlib.suppress(Exception):
            _stop_group(proc)
        if remove is not None and not removed:
            with contextlib.suppress(Exception):
                remove()
        raise
    return ExecutionOutput(
        proc.returncode or int(overflow),
        out.decode(errors="replace"),
        err.decode(errors="replace"),
        duration,
        timeout,
        kind,
        False,
        reason,
        digest,
        truncated=overflow,
    )


class LocalProcessBackend:
    sandbox_kind: SandboxKind = SandboxKind.LOCAL_PROCESS
    security_acceptance = False

    def __init__(self, allow_unsandboxed_reason: str = "") -> None:
        if not allow_unsandboxed_reason.strip():
            raise ValueError("explicit unsandboxed reason required")
        self.allow_unsandboxed_reason = allow_unsandboxed_reason

    def is_available(self) -> bool:
        return True

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        return execute(
            request, request.command, self.sandbox_kind, self.allow_unsandboxed_reason, "host"
        )
