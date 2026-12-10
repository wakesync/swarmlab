"""Layer 1A: patch guard, execution backends, and independent Witness verifier."""

from .anti_vacuity import (
    AntiVacuityConfig,
    AntiVacuityReport,
    TargetVerdict,
    check_static_anti_vacuity,
    check_workspace_anti_vacuity,
    evaluate_expected_targets,
    parse_target_verdicts,
)
from .docker import DockerBackend, build_docker_command
from .local import LocalProcessBackend
from .openswarm import (
    MicroVMAttestation,
    OpenSwarmBackend,
    OpenSwarmJailedRunner,
    OpenSwarmRunnerConfig,
    build_guest_env,
    build_openswarm_replay_argv,
    build_openswarm_run_argv,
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
    "AntiVacuityConfig",
    "AntiVacuityReport",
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
    "TargetVerdict",
    "Witness",
    "build_docker_command",
    "build_guest_env",
    "build_openswarm_replay_argv",
    "build_openswarm_run_argv",
    "check_static_anti_vacuity",
    "check_workspace_anti_vacuity",
    "compute_command_digest",
    "compute_env_digest",
    "evaluate_expected_targets",
    "inspect_unified_diff",
    "is_sensitive_env_key",
    "parse_target_verdicts",
    "render_openswarm_spec",
    "scrub_credentials",
    "verify_attempt",
    "verify_microvm_attestation",
    "verify_receipt_integrity",
]
