import contextlib
import hashlib
import json
import os
import selectors
import signal
import subprocess
import time

from swarmlab.contracts.models import SandboxKind

from .protocol import ExecutionOutput, ExecutionRequest


def environment(request: ExecutionRequest) -> dict[str, str]:
    return {
        **{k: v for k, v in request.env.items() if k in {"LANG", "LC_ALL", "TZ"}},
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }


def execute(
    request: ExecutionRequest,
    command: tuple[str, ...],
    kind: SandboxKind,
    reason: str | None,
    identity: str,
) -> ExecutionOutput:
    env = environment(request)
    digest = hashlib.sha256(
        json.dumps([kind.value, identity, env], sort_keys=True).encode()
    ).hexdigest()
    start = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=request.workdir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timeout = False
    deadline = start + request.timeout_seconds
    out, err = bytearray(), bytearray()
    limit = 1024 * 1024  # per stream; never score a truncated result
    overflow = False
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
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timeout = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=2)
    return ExecutionOutput(
        proc.returncode or int(overflow),
        out.decode(errors="replace"),
        err.decode(errors="replace"),
        time.monotonic() - start,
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
