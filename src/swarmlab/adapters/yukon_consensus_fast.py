"""Layer 2 adapter for eigenlabs/consensus-fast (Layr-Labs/consensus-fast-public).

Offline spec and lock for the external frontier pack ``problems/yukon-consensus-fast/``:
the pinned ``ProblemSpec``, a patch check, and the pack lock.

The score is decided in one place, the pack's stdlib-only ``verify_wrapper.py``, which
runs inside the Witness guest. This module does not parse scores or scan Lean source, so
there is no second copy of those rules to keep in step. Soundness is decided by the
pinned upstream harness: its Lean kernel replay and axiom audit.

``baseline_metric`` is None on purpose. The pinned commit already contains the leading
submission, so using the starter's score as the baseline would credit an unchanged
checkout with the whole improvement. The pinned submission's score under the public
seeds used here has not been measured.

Submitting to Yukon or opening upstream PRs is out of scope and needs human approval.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import replace
from pathlib import Path

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.patch_guard import PatchGuardResult, inspect_unified_diff

__all__ = [
    "ALLOWED_PATHS",
    "FILE_SHA256",
    "FROZEN_PATHS",
    "PACK_DIR",
    "PACK_ID",
    "PINNED_BASE_SHA",
    "UPSTREAM_REPO_URL",
    "YukonConsensusFastError",
    "build_yukon_consensus_fast_problem",
    "render_yukon_consensus_fast_lock",
    "validate_candidate_patch",
    "verify_yukon_consensus_fast_pack",
]

PACK_ID = "yukon-consensus-fast"
PACK_DIR = Path(__file__).resolve().parents[3] / "problems" / PACK_ID
UPSTREAM_REPO_URL = "https://github.com/Layr-Labs/consensus-fast-public"
PINNED_BASE_SHA = "4324f3d69b5fc155594e0782e3b9340a6e58491a"

FILE_SHA256 = {
    "README.md": "135618f06a2155a6bd28c4895cb7ec0f8b6eaba5757aeb7af56c8c99a253f87f",
    "manifest.json": "fd051734068d27d2caab31b2f3658a8e886e6162ea6f647d0f34edb6b344e085",
    "verify_wrapper.py": "ea26e9ccafe63f84b86ad7d7e489efafde0e7719d48c916b46ddec94ac4ac17c",
}

# Upstream's editable path is "submission", and its rules allow only these files in it.
ALLOWED_PATHS = ("submission/Solution.lean", "submission/ConsensusCandidate/**")
# Every other top-level entry of the pinned commit.
FROZEN_PATHS = (
    ".github/**",
    ".gitignore",
    "ADAPTER_BASELINE.json",
    "AGENTS.md",
    "BASELINE.json",
    "BASELINE_IMPORT.json",
    "CLAUDE.md",
    "Consensus.lean",
    "Consensus/**",
    "ConsensusTests.lean",
    "README.md",
    "RULES.md",
    "baseline/**",
    "benchmark.json",
    "conftest.py",
    "docs/**",
    "integration.dev.json",
    "integration.json",
    "lake-manifest.json",
    "lakefile.lean",
    "lean-toolchain",
    "profiles/**",
    "requirements-dev.txt",
    "scripts/**",
    "simulator/**",
    "tests/**",
    "verifier/**",
)
# The wrapper allows 12,600 s for the harness, then up to 150 s to stop it.
TIMEOUT_SECONDS = 13_200
MAX_PACK_FILE_BYTES = 256 * 1024

# PatchGuard compares paths without case. Upstream's layout is case-sensitive.
_SUBMISSION_PATH = re.compile(
    r"submission/(?:Solution|ConsensusCandidate(?:/[A-Za-z_][A-Za-z0-9_]*)+)\.lean"
)


class YukonConsensusFastError(ValueError):
    """The pack differs from its code-pinned lock."""


def build_yukon_consensus_fast_problem() -> ProblemSpec:
    """Build the pinned ProblemSpec for the single upstream track, ``full``."""
    return ProblemSpec(
        problem_id=PACK_ID,
        title="Yukon consensus-fast (full)",
        description=(
            "Minimize simulated latency in nanoseconds of a Lean-certified one-shot "
            "multi-valued agreement protocol, on upstream's frozen consensus-fast-dev-v5 "
            "profile with its public development seeds."
        ),
        repo_url=UPSTREAM_REPO_URL,
        base_sha=PINNED_BASE_SHA,
        allowed_paths=ALLOWED_PATHS,
        frozen_paths=FROZEN_PATHS,
        verifier=VerifierSpec(
            command=(
                "python3",
                "-I",
                "-B",
                "/srv/swarmlab-verifier/verify_wrapper.py",
                "--repo",
                ".",
                "--baked-repo",
                "/srv/consensus-fast",
            ),
            timeout_seconds=TIMEOUT_SECONDS,
            metric_key="score",
            direction=MetricDirection.MINIMIZE,
        ),
        baseline_metric=None,
        tags=(
            PACK_ID,
            "yukon",
            "lean4",
            "distributed-systems",
            f"wrapper-sha256:{FILE_SHA256['verify_wrapper.py'][:16]}",
        ),
    )


def validate_candidate_patch(patch_diff: str) -> PatchGuardResult:
    """Check that a patch only touches allowed submission files, with exact case.

    This is early feedback. The wrapper checks the whole patched tree again.
    """
    if len(patch_diff) > 1048576 or patch_diff.count("\n") > 65536:
        return PatchGuardResult(False, (), "oversized patch")
    result = inspect_unified_diff(patch_diff, ALLOWED_PATHS, FROZEN_PATHS)
    if result.ok:
        for path in result.touched_paths:
            if not _SUBMISSION_PATH.fullmatch(path):
                return replace(result, ok=False, reason=f"not a submission file: {path}")
    return result


def render_yukon_consensus_fast_lock() -> str:
    """Render the canonical lock.json text."""
    spec = build_yukon_consensus_fast_problem().model_dump(mode="json")
    lock = {
        "file_sha256": FILE_SHA256,
        "kind": "swarmlab.yukon_consensus_fast_lock.v1",
        "pack_id": PACK_ID,
        "pack_version": 1,
        "pinned_base_sha": PINNED_BASE_SHA,
        "spec_sha256": canonical_sha256(["swarmlab:yukon-consensus-fast-spec:v1", spec]),
    }
    return json.dumps(lock, indent=2, sort_keys=True) + "\n"


def verify_yukon_consensus_fast_pack(pack_dir: Path, lock_path: Path) -> None:
    """Check that the pack holds exactly the pinned files, byte for byte."""
    lock = render_yukon_consensus_fast_lock().encode()
    expected = {**FILE_SHA256, "lock.json": hashlib.sha256(lock).hexdigest()}
    if (
        any(p.is_symlink() for p in pack_dir.parents)
        or pack_dir.is_symlink()
        or not pack_dir.is_dir()
        or lock_path != pack_dir / "lock.json"
    ):
        raise YukonConsensusFastError("pack is not a real directory with its own lock.json")
    try:
        with os.scandir(pack_dir) as entries:
            unexpected = any(entry.name not in expected for entry in entries)
    except OSError as exc:
        raise YukonConsensusFastError("cannot list pack") from exc
    if unexpected:
        raise YukonConsensusFastError(f"{PACK_ID} must contain exactly {sorted(expected)}")
    for name, digest in expected.items():
        try:
            path = pack_dir / name
            if path.is_symlink() or not path.is_file():
                raise YukonConsensusFastError(f"not a regular file: {name}")
            info = path.lstat()
            if (
                info.st_nlink != 1
                or info.st_size > MAX_PACK_FILE_BYTES
                or not stat.S_ISREG(info.st_mode)
            ):
                raise YukonConsensusFastError(f"linked or oversized file: {name}")
            with open(
                path,
                "rb",
                opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK),
            ) as stream:
                opened = os.fstat(stream.fileno())
                if (
                    not os.path.samestat(info, opened)
                    or opened.st_nlink != 1
                    or not stat.S_ISREG(opened.st_mode)
                ):
                    raise YukonConsensusFastError("file changed during verification")
                data = stream.read(MAX_PACK_FILE_BYTES + 1)
        except OSError as exc:
            raise YukonConsensusFastError(f"cannot read {name}") from exc
        if (
            len(data) > MAX_PACK_FILE_BYTES
            or data.count(b"\n") > 65536
            or hashlib.sha256(data).hexdigest() != digest
        ):
            raise YukonConsensusFastError(f"{name} differs from its pinned digest")
