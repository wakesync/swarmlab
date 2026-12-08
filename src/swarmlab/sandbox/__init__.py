"""Layer 1A: patch guard, execution backends, and independent Witness verifier."""

from .docker import DockerBackend, build_docker_command
from .local import LocalProcessBackend
from .openswarm import OpenSwarmBackend, render_openswarm_spec
from .patch_guard import PatchGuardResult, PatchGuardViolation, inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest
from .witness import Witness, verify_attempt, verify_receipt_integrity

__all__ = [
    "DockerBackend",
    "ExecutionBackend",
    "ExecutionOutput",
    "ExecutionRequest",
    "LocalProcessBackend",
    "OpenSwarmBackend",
    "PatchGuardResult",
    "PatchGuardViolation",
    "Witness",
    "build_docker_command",
    "inspect_unified_diff",
    "render_openswarm_spec",
    "verify_attempt",
    "verify_receipt_integrity",
]
