"""Layer 1A: patch guard, execution backends, and independent Witness verifier."""

from .docker import DockerBackend, build_docker_command
from .local import LocalProcessBackend
from .openswarm import (
    MicroVMAttestation,
    OpenSwarmBackend,
    OpenSwarmJailedRunner,
    OpenSwarmRunnerConfig,
    build_guest_env,
    compute_command_digest,
    compute_env_digest,
    is_sensitive_env_key,
    render_openswarm_spec,
    scrub_credentials,
    verify_microvm_attestation,
)
from .patch_guard import PatchGuardResult, PatchGuardViolation, inspect_unified_diff
from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest
from .witness import Witness, verify_attempt, verify_receipt_integrity

__all__ = [
    "DockerBackend",
    "ExecutionBackend",
    "ExecutionOutput",
    "ExecutionRequest",
    "LocalProcessBackend",
    "MicroVMAttestation",
    "OpenSwarmBackend",
    "OpenSwarmJailedRunner",
    "OpenSwarmRunnerConfig",
    "PatchGuardResult",
    "PatchGuardViolation",
    "Witness",
    "build_docker_command",
    "build_guest_env",
    "compute_command_digest",
    "compute_env_digest",
    "inspect_unified_diff",
    "is_sensitive_env_key",
    "render_openswarm_spec",
    "scrub_credentials",
    "verify_attempt",
    "verify_microvm_attestation",
    "verify_receipt_integrity",
]
