from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from swarmlab.contracts.models import HostTelemetry, SandboxKind

# Guest agents have no typed field for a cut stream, so they end stderr with this line.
TRUNCATION_MARKER = "swarm-vsock-agent: output truncated"


@dataclass(frozen=True)
class ExecutionRequest:
    workdir: Path
    command: tuple[str, ...]
    timeout_seconds: int
    env: dict[str, str]
    network_disabled: bool = True


@dataclass(frozen=True)
class ExecutionOutput:
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    sandbox_kind: SandboxKind
    security_acceptance: bool
    allow_unsandboxed_reason: str | None
    environment_digest: str
    host_telemetry: HostTelemetry | None = None
    # Set when the backend dropped part of stdout or stderr.
    truncated: bool = False

    @property
    def is_truncated(self) -> bool:
        """True when either the backend or the guest agent cut the output."""
        return self.truncated or TRUNCATION_MARKER in self.stderr


class ExecutionBackend(Protocol):
    sandbox_kind: SandboxKind
    security_acceptance: bool

    def is_available(self) -> bool: ...
    def run(self, request: ExecutionRequest) -> ExecutionOutput: ...
