import hashlib
import json
import os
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
    try:
        out, err = proc.communicate(timeout=request.timeout_seconds)
    except subprocess.TimeoutExpired:
        timeout = True
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate(timeout=2)
    return ExecutionOutput(
        proc.returncode,
        out.decode(errors="replace"),
        err.decode(errors="replace"),
        time.monotonic() - start,
        timeout,
        kind,
        False,
        reason,
        digest,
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
