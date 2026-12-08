"""OpenSwarm run specification and deployment-specific jailed runner boundary."""

import os
import shutil
import subprocess
from collections.abc import Callable

from swarmlab.contracts.models import SandboxKind

from .protocol import ExecutionOutput, ExecutionRequest


def render_openswarm_spec(request: ExecutionRequest) -> str:
    # The trusted witness world stages the checkout and command in the guest.
    return f"""name = "witness"
[world]
name = "world/world.py:Witness"
seed = 1
duration_s = {request.timeout_seconds}
teams = "1x1"
[agents]
count = 1
client = "nanocodex"
model = "mock"
[sandbox]
kind = "firecracker"
cpus = 2
memory_mib = 2048
[gateway]
mode = "mock"
models = ["mock"]
"""


class OpenSwarmBackend:
    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER
    security_acceptance = True

    def __init__(
        self, jailed_runner: Callable[[str, ExecutionRequest], ExecutionOutput] | None = None
    ) -> None:
        self._runner = jailed_runner

    def is_available(self) -> bool:
        binary = shutil.which("openswarm")
        if (
            not binary
            or self._runner is None
            or not os.access("/dev/kvm", os.R_OK | os.W_OK)
            or not all(shutil.which(name) for name in ("firecracker", "jailer"))
        ):
            return False
        # The upstream doctor exits nonzero when host admission checks fail.
        try:
            result = subprocess.run(
                (binary, "doctor"),
                cwd="/",
                env={"PATH": os.defpath},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        if not self.is_available() or self._runner is None:
            raise RuntimeError("OpenSwarm jailed witness deployment unavailable")
        output = self._runner(render_openswarm_spec(request), request)
        if output.sandbox_kind != self.sandbox_kind or not output.security_acceptance:
            raise RuntimeError("runner did not accept Firecracker confinement")
        return output
