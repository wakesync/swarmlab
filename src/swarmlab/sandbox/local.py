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
from swarmlab.core.sandbox_witness import Run, execution_step, exit_class

from .protocol import ExecutionOutput, ExecutionRequest


def environment(request: ExecutionRequest) -> dict[str, str]:
    return {
        **{k: v for k, v in request.env.items() if k in {"LANG", "LC_ALL", "TZ"}},
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }


_REAP_SECONDS = 2
_LIMIT = 1024 * 1024  # per stream; never score a truncated result


class _Leader:
    """One child in its own process group. Each method is one step of ``execution_step``."""

    def __init__(self, command: tuple[str, ...], request: ExecutionRequest) -> None:
        self.command, self.request = command, request
        self.out, self.err = bytearray(), bytearray()
        self.start = time.monotonic()
        self.deadline = self.start + request.timeout_seconds
        self.duration = 0.0
        self.cut = False
        self.proc: subprocess.Popen[bytes] | None = None
        self.poller = selectors.DefaultSelector()

    def spawn(self) -> str:
        self.proc = proc = subprocess.Popen(
            self.command,
            cwd=self.request.workdir,
            env=environment(self.request),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        for pipe, buffer in ((proc.stdout, self.out), (proc.stderr, self.err)):
            self.poller.register(pipe, selectors.EVENT_READ, buffer)
        return "spawned"

    def wait(self) -> str:
        """Read until both pipes end and the leader exits. A first cut is reported at once."""
        while self.poller.get_map():
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                return "deadline"
            for key, _ in self.poller.select(remaining):
                block = os.read(key.fd, 65536)
                if not block:
                    self.poller.unregister(key.fileobj)
                    continue
                room = _LIMIT - len(key.data)
                key.data.extend(block[:room])
                if len(block) > room and not self.cut:
                    self.cut = True
                    return "cut"
        return "exit" if self._exited() else "deadline"

    def _exited(self) -> bool:
        assert self.proc is not None
        if not hasattr(os, "waitid"):  # macOS before Python 3.13: this reaps
            try:
                self.proc.wait(timeout=max(0, self.deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                return False
            return True
        # Do not reap yet, so that nothing else can take over the group ID.
        delay = 0.0005  # the same polling as Popen.wait
        while os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.05)
        return True

    def signal(self) -> str:
        """Kill what is left of the group. A process that left the group is not reached.

        After the leader is reaped the group ID may belong to someone else, so it is never
        signalled then.
        """
        assert self.proc is not None
        if self.proc.returncode is None:
            if hasattr(os, "waitid"):
                # Fails if the leader is no longer ours, for example when SIGCHLD is ignored.
                os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                if sys.platform == "linux":  # elsewhere a group of zombies answers like this
                    raise
        return "signalled"

    def reap(self) -> int:
        assert self.proc is not None
        code = self.proc.wait(timeout=_REAP_SECONDS)
        self.duration = time.monotonic() - self.start
        return code

    def close(self) -> None:
        self.poller.close()
        for pipe in (self.proc.stdout, self.proc.stderr) if self.proc else ():
            if pipe is not None:
                pipe.close()


def execute(
    request: ExecutionRequest,
    command: tuple[str, ...],
    kind: SandboxKind,
    reason: str | None,
    identity: str,
    *,
    remove: Callable[[], bool] | None = None,
) -> ExecutionOutput:
    """Run ``command`` in its own process group and stop that group before returning.

    ``core.sandbox_witness`` decides each next step. ``remove`` is for a docker client: it
    removes the container and returns True only if the container is certainly gone. An
    uncertain cleanup raises instead of returning.

    An exception while the command runs also stops the group and then comes out. Limits:
    an interrupt between the process start and storing its handle leaves the process alone,
    and a further interrupt during that recovery can skip the rest of it. Nothing else may
    reap the leader. Without ``os.waitid`` a normal exit reaps the leader first, and its
    group is then not signalled.
    """
    digest = hashlib.sha256(
        json.dumps([kind.value, identity, environment(request)], sort_keys=True).encode()
    ).hexdigest()
    leader = _Leader(command, request)
    run = Run(docker=remove is not None)
    failure: BaseException | None = None
    gone = remove is None

    def act() -> tuple[str, str]:
        nonlocal gone
        match run.todo:
            case "spawn":
                return leader.spawn(), ""
            case "wait":
                return leader.wait(), ""
            case "signal":
                return leader.signal(), ""
            case "reap":
                return "reaped", exit_class(leader.reap(), docker=run.docker)
            case _:
                removed = remove is not None and remove()
                gone = gone or removed  # a later attempt cannot take a confirmation back
                return "removed" if removed else "kept", ""

    try:
        while True:
            try:
                while run.todo not in ("return", "raise"):
                    run = execution_step(run, *act())
                break
            except BaseException as exc:  # also between two steps
                if run.todo in ("return", "raise"):
                    raise
                if failure is None:
                    failure = exc
                if run.todo == "spawn" and leader.proc is not None:
                    run = execution_step(run, "spawned")
                run = execution_step(run, "raised")
    finally:
        leader.close()
    if failure is not None and leader.proc is not None and not gone:
        with contextlib.suppress(Exception):  # the note must not replace the exception
            failure.add_note("container removal not confirmed")
    if run.todo == "raise" or leader.proc is None:
        if failure is None:
            raise RuntimeError("the end of the docker run is not confirmed")
        raise failure
    return ExecutionOutput(
        0 if run.outcome == "zero" else leader.proc.returncode or 1,
        leader.out.decode(errors="replace"),
        leader.err.decode(errors="replace"),
        leader.duration,
        run.cause == "deadline",
        kind,
        False,
        reason,
        digest,
        truncated=run.cut,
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
