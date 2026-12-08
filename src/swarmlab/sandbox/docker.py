import re
import shutil
import subprocess
import uuid

from swarmlab.contracts.models import SandboxKind

from .local import environment, execute
from .protocol import ExecutionOutput, ExecutionRequest


def build_docker_command(
    request: ExecutionRequest, image: str = "python:3.12-slim"
) -> tuple[str, ...]:
    """For reproducible images use registry/name@sha256:<64 lowercase hex digits>."""
    if "@" in image and not re.fullmatch(r"[^@]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("invalid image digest")
    workdir = str(request.workdir.resolve(strict=True))
    if "," in workdir or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./:@_-]*", image):
        raise ValueError("invalid container mount or image")
    env = tuple(
        arg
        for k, v in sorted(environment(request).items())
        if k != "PATH"
        for arg in ("--env", f"{k}={v}")
    )
    return (
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--memory=2g",
        "--memory-swap=2g",
        "--user=65532:65532",
        "--cpus=2",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "--mount",
        f"type=bind,source={workdir},target=/work,readonly",
        "--workdir",
        "/work",
        *env,
        image,
        *request.command,
    )


class DockerBackend:
    sandbox_kind: SandboxKind = SandboxKind.DOCKER
    security_acceptance = False

    def __init__(self, image: str = "python:3.12-slim") -> None:
        self.image = image

    def is_available(self) -> bool:
        return shutil.which("docker") is not None

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        command = build_docker_command(request, self.image)
        name = "witness-" + uuid.uuid4().hex
        output = execute(
            request,
            (*command[:2], "--name", name, *command[2:]),
            self.sandbox_kind,
            None,
            self.image,
        )
        if output.timed_out:
            # Killing the client does not necessarily stop the daemon-side workload.
            subprocess.run(
                ("docker", "rm", "--force", name),
                cwd="/",
                env=environment(request),
                capture_output=True,
                timeout=15,
                check=False,
            )
        return output
