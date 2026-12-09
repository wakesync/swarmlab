"""Layer 2: concrete verifiable research problem adapters."""

from swarmlab.adapters.flashprove import (
    FlashProveAdapterError,
    FlashProveBaseline,
    FlashProveResultsFile,
    ImportedEvidence,
    ProblemLock,
    build_flashprove_cpu_verifier_problem,
    compute_problem_lock_digest,
    extract_cpu_verifier_baseline,
    parse_flashprove_results_yaml,
    verify_problem_lock,
)

__all__ = [
    "FlashProveAdapterError",
    "FlashProveBaseline",
    "FlashProveResultsFile",
    "ImportedEvidence",
    "ProblemLock",
    "build_flashprove_cpu_verifier_problem",
    "compute_problem_lock_digest",
    "extract_cpu_verifier_baseline",
    "parse_flashprove_results_yaml",
    "verify_problem_lock",
]
