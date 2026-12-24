"""Layer 2 adapter for eigenlabs/commit-golf (Layr-Labs/commit.golf).

Pure, deterministic, offline-only validation and spec locking for the Phase 2 #1
external frontier pack (`problems/yukon-commit-golf/`):

- Pins upstream repository commit, Lean 4 toolchain, comparator/landrun revisions,
  and all six open Yukon tracks (defaulting to `commit-golf-64-32-pareto`).
- Enforces strict PatchGuard path confinement (`submission-<track>/**` only;
  blocks frozen paths, symlinks, mode changes, and build-script injection).
- Enforces anti-Goodhart invariants: zero `sorry`/`admit`, zero custom axioms
  beyond `{propext, Classical.choice, Quot.sound}`, binding and hiding security
  parameters >= 120 bits, and strict arithmetic + digest validation on
  `score.json` and `verifier/verify.py` stdout reports.
- Emits canonical single-line JSON `{"score": <float>, "ok": true, ...}` with
  direction `minimize` compatible with SwarmLab's jailed Witness.

External submissions (`yukon submit` or PRs against `Layr-Labs/commit.golf`) are
explicitly out of scope and require human approval outside this adapter.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.patch_guard import inspect_unified_diff

__all__ = [
    "COMMIT_GOLF_TRACKS",
    "COMMON_FROZEN_PATHS",
    "COMPARATOR_REV",
    "DEFAULT_TRACK",
    "LANDRUN_REV",
    "LEAN_TOOLCHAIN",
    "LOCK_KIND",
    "MAX_SCORE",
    "MAX_SUBMISSION_BYTES",
    "METRIC_KEY",
    "MIN_SECURITY_BITS",
    "PACK_DIR",
    "PACK_ID",
    "PACK_VERSION",
    "PERMITTED_AXIOMS",
    "PINNED_BASE_SHA",
    "UPSTREAM_BRANCH",
    "UPSTREAM_CHALLENGE",
    "UPSTREAM_REPO_URL",
    "CandidatePatchValidation",
    "CommitGolfScoreResult",
    "CommitGolfTrackSpec",
    "ContractSecurityStatus",
    "YukonCommitGolfError",
    "YukonCommitGolfPackLock",
    "allowed_paths_for_track",
    "build_yukon_commit_golf_lock",
    "build_yukon_commit_golf_manifest",
    "build_yukon_commit_golf_problem",
    "compute_track_spec_digest",
    "format_canonical_verifier_output",
    "frozen_paths_for_track",
    "get_track",
    "list_tracks",
    "load_yukon_commit_golf_lock",
    "parse_and_validate_score_json",
    "render_yukon_commit_golf_lock",
    "render_yukon_commit_golf_manifest",
    "scan_lean_source",
    "strip_lean_comments_and_strings",
    "validate_axioms_used",
    "validate_candidate_patch",
    "validate_comparator_config",
    "validate_contract_parameters",
    "validate_submission_relative_path",
    "validate_submission_tree",
    "verify_yukon_commit_golf_pack",
]

PACK_ID = "yukon-commit-golf"
PACK_VERSION = 1
LOCK_KIND = "swarmlab.yukon_commit_golf_lock.v1"

UPSTREAM_CHALLENGE = "eigenlabs/commit-golf"
UPSTREAM_REPO_URL = "https://github.com/Layr-Labs/commit.golf"
UPSTREAM_BRANCH = "master"
PINNED_BASE_SHA = "2cd59c35e476e9280d63cc929d7e83a7658b3592"
API_SNAPSHOT_DATE = "2026-12-24"

LEAN_TOOLCHAIN = "leanprover/lean4:v4.35.0"
COMPARATOR_REV = "e3dcf3083fc53d44b27a4431fabf7d43181583f5"
LANDRUN_REV = "811cfff51ceaf3d9843708aa6d22e9b84ccac8b4"

DEFAULT_TRACK = "commit-golf-64-32-pareto"
METRIC_KEY = "score"
MIN_SECURITY_BITS = 120
BATCH_SIZE = 128
LEAF_SIZE_BITS = 2048
LOG_LENGTH = 24
COMPRESSION_CYCLES = 8
MAX_SCORE = (1 << 53) - 1
MAX_FILES = 1000
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_SUBMISSION_BYTES = 32 * 1024 * 1024
MAX_CLAIM_BYTES = 512
MAX_SCORE_JSON_BYTES = 64 * 1024
MAX_LOCK_BYTES = 256 * 1024
DEFAULT_TIMEOUT_SECONDS = 14_400

PERMITTED_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
ALLOWED_LEAN_LIBRARIES: tuple[str, ...] = (
    "Mathlib",
    "ToMathlib",
    "VCVio",
    "Batteries",
    "Lean",
    "Init",
    "Std",
    "RiscvZkvm",
    "ArkLib",
    "CompPoly",
)
ALLOWED_CONTRACT_MODULES: frozenset[str] = frozenset(
    {
        "CommitGolf",
        "CommitGolf.Parameters",
        "CommitGolf.Oracle",
        "CommitGolf.Scheme",
        "CommitGolf.Honest",
        "CommitGolf.Binding",
        "CommitGolf.Hiding",
        "CommitGolf.Statements",
        "CommitGolf.Riscv",
        "CommitGolf.Programs",
        "CommitGolf.Artifact",
        "CommitGolf.ArtifactEncoding",
    }
)
ALLOWED_SUBMISSION_TOP_FILES: frozenset[str] = frozenset(
    {"Solution.lean", "claim.json", "programs.json", "README.md"}
)

PACK_DIR = Path(__file__).resolve().parents[3] / "problems" / PACK_ID
PINNED_WRAPPER_SHA256 = "41bdb78614a6281af36c2bad0cd81d008024208c6fa7a5221ab238c83fd1e9e4"
PINNED_README_SHA256 = "768584b549738b789e2bc92324c91cc9301c68c1ca97c3609cd2d08265045c10"
PINNED_ROOTFS_BAKE_SHA256 = "2dfdf198c89888308ff5b4d43534243f03369a900e96cc3f4ce20945f553bdad"

COMMON_FROZEN_PATHS: tuple[str, ...] = (
    ".yukon/**",
    ".github/**",
    "scripts/**",
    "verifier/**",
    "CommitGolf/**",
    "CommitGolf.lean",
    "CommitGolfBaseline/**",
    "CommitGolfBaseline.lean",
    "CommitGolfTests.lean",
    "Cargo.toml",
    "Cargo.lock",
    "lakefile.*",
    "lake-manifest.json",
    "lean-toolchain",
    "benchmark.json",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "Makefile",
    "CMakeLists.txt",
    "build.rs",
    "AGENTS.md",
    "README.md",
    "RULES.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "licenses/**",
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_MODULE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$")
_MODULE_PART_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
_LEAN_TOKEN_RE = re.compile(r'/-|-/|--[^\n]*|"(?:\\.|[^"\\])*"|"')
_LEAN_COMMENT_RE = re.compile(r"/-|-/|--[^\n]*")
_BLOCK_EDGE_RE = re.compile(r"/-|-/")
_ALTERNATE_HEADER_RE = re.compile(r"^(?:prelude|module|public|private|meta)\b")
_BANNED_SET_OPTION_RE = re.compile(
    r"(?<![A-Za-z0-9_'])set_option\s+(?:debug\.skipKernelTC|skipKernelTC|trustCompiler)\b"
)
_BANNED_AXIOMS_DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|local|scoped|noncomputable)\s+)*axioms\b"
)
_BANNED_LEAN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_'])(?:"
    r"sorry|admit|sorryAx|lcProof|"
    r"axiom|"
    r"unsafe|implemented_by|extern|native_decide|"
    r"trustCompiler|skipKernelTC|"
    r"ofReduceBool|reduceBool|ofReduceNat|reduceNat|"
    r"unsafeCast|csimp|builtin_initialize|initialize|"
    r"run_cmd|run_tac|dbg_trace"
    r")(?![A-Za-z0-9_'])"
)


class YukonCommitGolfError(ValueError):
    """Raised on any malformed input, anti-Goodhart violation, or lock mismatch."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CommitGolfTrackSpec(_Frozen):
    """Pinned metadata for one official track of eigenlabs/commit-golf."""

    track_name: str = Field(min_length=1)
    mode: Literal["pareto", "scalar"]
    submission_dir: str = Field(min_length=1)
    score_path: str = Field(min_length=1)
    benchmark_command: tuple[str, ...] = Field(min_length=1)
    permutation_cycles: int = Field(ge=1)
    compression_input_bytes: int = Field(ge=1)
    baseline_prover_cycles: int = Field(ge=1)
    baseline_proof_bytes: int = Field(ge=1)
    baseline_product_score: int = Field(ge=1)
    api_baseline_score: int = Field(ge=1)
    api_current_best_score: int = Field(ge=1)
    api_snapshot_date: str = API_SNAPSHOT_DATE
    observed_evidence: Literal["CLAIMED_ONLY"] = "CLAIMED_ONLY"
    min_binding_security_bits: int = MIN_SECURITY_BITS
    min_hiding_security_bits: int = MIN_SECURITY_BITS
    max_submission_bytes: int = MAX_SUBMISSION_BYTES


class ContractSecurityStatus(_Frozen):
    """Parsed security and cost parameters from CommitGolf/Parameters.lean."""

    binding_security_bits: int = Field(ge=MIN_SECURITY_BITS)
    hiding_security_bits: int = Field(ge=MIN_SECURITY_BITS)
    batch_size: int
    leaf_size: int
    log_length: int
    compression_cycles: int
    permutation_cycles: int
    compression_input_length: int


class CandidatePatchValidation(_Frozen):
    """Structured result of PatchGuard + Lean anti-Goodhart inspection."""

    ok: bool
    touched_paths: tuple[str, ...]
    reason: str | None = None


class CommitGolfScoreResult(_Frozen):
    """Validated, deterministic score output ready for SwarmLab Witness ingestion."""

    track: str
    mode: Literal["pareto", "scalar"]
    score: float
    prover_cycles: int
    commit_cycles: int
    opening_cycles: int
    proof_bytes: int
    product_score: int
    permutation_cycles: int
    compression_input_bytes: int
    contract_commit: str
    artifact_digest: str
    binding_security_bits: int
    hiding_security_bits: int
    axioms: tuple[str, ...]
    ok: Literal[True] = True
    direction: Literal["minimize"] = "minimize"

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "artifact_digest": self.artifact_digest,
            "binding_security_bits": self.binding_security_bits,
            "commit_cycles": self.commit_cycles,
            "compression_input_bytes": self.compression_input_bytes,
            "contract_commit": self.contract_commit,
            "direction": self.direction,
            "hiding_security_bits": self.hiding_security_bits,
            "ok": True,
            "opening_cycles": self.opening_cycles,
            "permutation_cycles": self.permutation_cycles,
            "proof_bytes": self.proof_bytes,
            "prover_cycles": self.prover_cycles,
            "score": self.score,
            "track": self.track,
        }

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_canonical_dict(), sort_keys=True, allow_nan=False)


class YukonCommitGolfPackLock(_Frozen):
    """Content-addressed lock file schema for problems/yukon-commit-golf/lock.json."""

    kind: Literal["swarmlab.yukon_commit_golf_lock.v1"] = LOCK_KIND
    pack_id: Literal["yukon-commit-golf"] = PACK_ID
    pack_version: int = PACK_VERSION
    upstream_challenge: str = UPSTREAM_CHALLENGE
    upstream_repo_url: str = UPSTREAM_REPO_URL
    pinned_base_sha: str = PINNED_BASE_SHA
    default_track: str = DEFAULT_TRACK
    lean_toolchain: str = LEAN_TOOLCHAIN
    default_spec_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    track_spec_digests: dict[str, str]
    file_sha256: dict[str, str]
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


COMMIT_GOLF_TRACKS: dict[str, CommitGolfTrackSpec] = {
    "commit-golf-64-32-pareto": CommitGolfTrackSpec(
        track_name="commit-golf-64-32-pareto",
        mode="pareto",
        submission_dir="submission-commit-golf-64-32-pareto",
        score_path="scripts/commit-golf-64-32-pareto/score.json",
        benchmark_command=("python3", "scripts/run.py", "--track", "commit-golf-64-32-pareto"),
        permutation_cycles=30,
        compression_input_bytes=64,
        baseline_prover_cycles=3_959_471_682,
        baseline_proof_bytes=102_400,
        baseline_product_score=405_449_900_236_800,
        api_baseline_score=3_959_471_682,
        api_current_best_score=3_959_471_682,
    ),
    "commit-golf-64-32-product": CommitGolfTrackSpec(
        track_name="commit-golf-64-32-product",
        mode="scalar",
        submission_dir="submission-commit-golf-64-32-product",
        score_path="scripts/commit-golf-64-32-product/score.json",
        benchmark_command=("python3", "scripts/run.py", "--track", "commit-golf-64-32-product"),
        permutation_cycles=30,
        compression_input_bytes=64,
        baseline_prover_cycles=3_959_471_682,
        baseline_proof_bytes=102_400,
        baseline_product_score=405_449_900_236_800,
        api_baseline_score=405_449_900_236_800,
        api_current_best_score=79_948_308_692_736,
    ),
    "commit-golf-96-32-pareto": CommitGolfTrackSpec(
        track_name="commit-golf-96-32-pareto",
        mode="pareto",
        submission_dir="submission-commit-golf-96-32-pareto",
        score_path="scripts/commit-golf-96-32-pareto/score.json",
        benchmark_command=("python3", "scripts/run.py", "--track", "commit-golf-96-32-pareto"),
        permutation_cycles=30,
        compression_input_bytes=96,
        baseline_prover_cycles=6_375_390_770,
        baseline_proof_bytes=102_400,
        baseline_product_score=652_840_014_848_000,
        api_baseline_score=6_375_390_770,
        api_current_best_score=6_375_390_770,
    ),
    "commit-golf-96-32-product": CommitGolfTrackSpec(
        track_name="commit-golf-96-32-product",
        mode="scalar",
        submission_dir="submission-commit-golf-96-32-product",
        score_path="scripts/commit-golf-96-32-product/score.json",
        benchmark_command=("python3", "scripts/run.py", "--track", "commit-golf-96-32-product"),
        permutation_cycles=30,
        compression_input_bytes=96,
        baseline_prover_cycles=6_375_390_770,
        baseline_proof_bytes=102_400,
        baseline_product_score=652_840_014_848_000,
        api_baseline_score=652_840_014_848_000,
        api_current_best_score=58_081_264_483_529,
    ),
    "pareto": CommitGolfTrackSpec(
        track_name="pareto",
        mode="pareto",
        submission_dir="submission-pareto",
        score_path="scripts/pareto/score.json",
        benchmark_command=("python3", "scripts/run.py", "--track", "pareto"),
        permutation_cycles=8,
        compression_input_bytes=64,
        baseline_prover_cycles=3_959_471_682,
        baseline_proof_bytes=102_400,
        baseline_product_score=405_449_900_236_800,
        api_baseline_score=3_959_471_682,
        api_current_best_score=3_959_471_682,
    ),
    "product": CommitGolfTrackSpec(
        track_name="product",
        mode="scalar",
        submission_dir="submission",
        score_path="scripts/score.json",
        benchmark_command=("python3", "scripts/run.py"),
        permutation_cycles=8,
        compression_input_bytes=64,
        baseline_prover_cycles=3_959_471_682,
        baseline_proof_bytes=102_400,
        baseline_product_score=405_449_900_236_800,
        api_baseline_score=405_449_900_236_800,
        api_current_best_score=36_300_395_728_524,
    ),
}


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise YukonCommitGolfError("duplicate JSON key")
    return result


def _parse_json_object(
    raw: bytes | str,
    *,
    label: str,
    max_bytes: int = MAX_SCORE_JSON_BYTES,
) -> dict[str, object]:
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(data) > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise YukonCommitGolfError(f"{label} is not valid UTF-8") from exc

    def reject_constant(token: str) -> object:
        raise YukonCommitGolfError(f"non-finite JSON constant {token} in {label}")

    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=reject_constant,
        )
    except YukonCommitGolfError:
        raise
    except (ValueError, RecursionError) as exc:
        raise YukonCommitGolfError(f"malformed JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise YukonCommitGolfError(f"{label} must be a JSON object")
    return cast(dict[str, object], parsed)


def _read_regular_file(path: Path, *, root: Path, label: str, max_bytes: int) -> bytes:
    try:
        st = path.lstat()
    except OSError as exc:
        raise YukonCommitGolfError(f"missing {label}: {path.name}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise YukonCommitGolfError(f"{label} must be a regular non-symlink file")
    if not path.resolve().is_relative_to(root.resolve()):
        raise YukonCommitGolfError(f"{label} escapes root directory")
    if st.st_size > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise YukonCommitGolfError(f"{label} changed to non-regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            payload = stream.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(payload) > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    return payload


def get_track(track_name: str = DEFAULT_TRACK) -> CommitGolfTrackSpec:
    """Return pinned metadata for a commit.golf track or raise fail-closed."""
    track = COMMIT_GOLF_TRACKS.get(track_name)
    if track is None:
        raise YukonCommitGolfError(f"unknown commit.golf track: {track_name}")
    return track


def list_tracks() -> tuple[CommitGolfTrackSpec, ...]:
    """Return all six official open tracks in deterministic sorted order."""
    return tuple(COMMIT_GOLF_TRACKS[name] for name in sorted(COMMIT_GOLF_TRACKS))


def allowed_paths_for_track(track_name: str = DEFAULT_TRACK) -> tuple[str, ...]:
    """Return PatchGuard allowlist scoped strictly to the selected track submission."""
    track = get_track(track_name)
    return (f"{track.submission_dir}/**",)


def frozen_paths_for_track(track_name: str = DEFAULT_TRACK) -> tuple[str, ...]:
    """Return PatchGuard denylist covering contract, scripts, tooling, and sibling tracks."""
    track = get_track(track_name)
    sibling_submissions = tuple(
        f"{other.submission_dir}/**"
        for other in list_tracks()
        if other.submission_dir != track.submission_dir
    )
    return (*COMMON_FROZEN_PATHS, *sibling_submissions)


def build_yukon_commit_golf_problem(
    track_name: str = DEFAULT_TRACK,
    *,
    base_sha: str = PINNED_BASE_SHA,
    verifier_command: Sequence[str] | None = None,
) -> ProblemSpec:
    """Build the immutable SwarmLab ProblemSpec for an eigenlabs/commit-golf track."""
    track = get_track(track_name)
    if not _HEX40_RE.fullmatch(base_sha):
        raise YukonCommitGolfError("base_sha must be a 40-char lowercase hex commit SHA")
    if verifier_command is not None:
        command = tuple(verifier_command)
        if not command or not all(command):
            raise YukonCommitGolfError("verifier_command must be a non-empty argv tuple")
    else:
        command = (
            "python3",
            "-I",
            "-B",
            "/srv/swarmlab-verifier/verify_wrapper.py",
            "--repo",
            ".",
            "--track",
            track.track_name,
            "--expected-commit",
            base_sha,
        )
    problem_id = PACK_ID if track.track_name == DEFAULT_TRACK else f"{PACK_ID}-{track.track_name}"
    return ProblemSpec(
        problem_id=problem_id,
        title=f"Yukon commit.golf ({track.track_name})",
        description=(
            "Minimize certified prover cycles times opening-proof bytes for a 120-bit "
            "statistically hiding vector commitment over 2^24 leaves (128-leaf opening) "
            f"on eigenlabs/commit-golf track {track.track_name}."
        ),
        repo_url=UPSTREAM_REPO_URL,
        base_sha=base_sha,
        allowed_paths=allowed_paths_for_track(track.track_name),
        frozen_paths=frozen_paths_for_track(track.track_name),
        verifier=VerifierSpec(
            command=command,
            timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
            metric_key=METRIC_KEY,
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        baseline_metric=float(track.baseline_product_score),
        tags=(
            PACK_ID,
            "yukon",
            "lean4",
            "cryptography",
            track.track_name,
            track.mode,
            f"wrapper-sha256:{PINNED_WRAPPER_SHA256[:16]}",
        ),
    )


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip nested Lean block comments, line comments, and string literals."""
    out: list[str] = []
    pos = 0
    depth = 0
    n = len(source)
    while pos < n:
        if depth == 0:
            match = _LEAN_TOKEN_RE.search(source, pos)
            if match is None:
                out.append(source[pos:])
                break
            start, end = match.span()
            if start > pos:
                out.append(source[pos:start])
            tok = match.group(0)
            if tok == "/-":
                depth = 1
                out.append(" ")
            elif tok == "-/":
                raise YukonCommitGolfError("unmatched Lean block comment close")
            elif tok.startswith("--"):
                out.append(" ")
            elif tok == '"':
                raise YukonCommitGolfError("unterminated Lean string literal")
            else:
                out.append("\n" * tok.count("\n") or " ")
            pos = end
        else:
            match = _BLOCK_EDGE_RE.search(source, pos)
            if match is None:
                raise YukonCommitGolfError("unclosed Lean block comment")
            start, end = match.span()
            newlines = source[pos:start].count("\n")
            if newlines:
                out.append("\n" * newlines)
            if match.group(0) == "/-":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    out.append(" ")
            pos = end
    if depth != 0:
        raise YukonCommitGolfError("unclosed Lean block comment")
    return "".join(out)


def _strip_lean_comments_only(source: str) -> str:
    out: list[str] = []
    pos = 0
    depth = 0
    n = len(source)
    while pos < n:
        if depth == 0:
            match = _LEAN_COMMENT_RE.search(source, pos)
            if match is None:
                out.append(source[pos:])
                break
            start, end = match.span()
            if start > pos:
                out.append(source[pos:start])
            tok = match.group(0)
            if tok == "/-":
                depth = 1
                out.append(" ")
            elif tok == "-/":
                raise YukonCommitGolfError("unmatched Lean block comment close")
            else:
                out.append(" ")
            pos = end
        else:
            match = _BLOCK_EDGE_RE.search(source, pos)
            if match is None:
                raise YukonCommitGolfError("unclosed Lean block comment")
            start, end = match.span()
            newlines = source[pos:start].count("\n")
            if newlines:
                out.append("\n" * newlines)
            if match.group(0) == "/-":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    out.append(" ")
            pos = end
    if depth != 0:
        raise YukonCommitGolfError("unclosed Lean block comment")
    return "".join(out)


def scan_lean_source(
    source: str,
    *,
    local_modules: frozenset[str] = frozenset(),
    label: str = "Solution.lean",
    allow_any_local_candidate: bool = False,
) -> tuple[str, ...]:
    """Return anti-Goodhart violation strings for a Lean 4 source file (empty = clean)."""
    violations: list[str] = []
    if "\x00" in source:
        return (f"{label}: NUL byte forbidden",)
    try:
        no_comments = _strip_lean_comments_only(source)
        code = strip_lean_comments_and_strings(source)
    except YukonCommitGolfError as exc:
        return (f"{label}: {exc}",)

    for line in no_comments.lstrip("\ufeff").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _ALTERNATE_HEADER_RE.match(stripped):
            violations.append(f"{label}: alternate module header forbidden")
            break
        if stripped.startswith("import"):
            parts = stripped.split()
            if len(parts) != 2 or not _MODULE_IDENT_RE.fullmatch(parts[1]):
                violations.append(f"{label}: malformed import statement")
                continue
            mod = parts[1]
            is_local = mod in local_modules or (
                allow_any_local_candidate
                and (mod == "CommitGolfCandidate" or mod.startswith("CommitGolfCandidate."))
            )
            if (
                mod not in ALLOWED_CONTRACT_MODULES
                and not is_local
                and not any(
                    mod == lib or mod.startswith(lib + ".") for lib in ALLOWED_LEAN_LIBRARIES
                )
            ):
                violations.append(f"{label}: disallowed import {mod}")
            continue
        break

    if "«" in code or "»" in code:
        violations.append(f"{label}: escaped guillemet identifiers forbidden")
    bad_opt = _BANNED_SET_OPTION_RE.search(code)
    if bad_opt is not None:
        violations.append(f"{label}: disallowed option {bad_opt.group(0)}")
    if _BANNED_AXIOMS_DECL_RE.search(code) is not None:
        violations.append(f"{label}: forbidden Lean cheat token 'axioms'")
    bad_tok = _BANNED_LEAN_TOKEN_RE.search(code)
    if bad_tok is not None:
        violations.append(f"{label}: forbidden Lean cheat token '{bad_tok.group(0)}'")
    return tuple(violations)


def validate_axioms_used(axioms: Iterable[object]) -> tuple[str, ...]:
    """Fail closed if any axiom outside {propext, Classical.choice, Quot.sound} appears."""
    normalized: list[str] = []
    for raw in axioms:
        if not isinstance(raw, str) or not raw:
            raise YukonCommitGolfError(f"invalid axiom entry: {raw!r}")
        if raw not in PERMITTED_AXIOMS:
            raise YukonCommitGolfError(f"disallowed axiom: {raw}")
        normalized.append(raw)
    return tuple(sorted(set(normalized)))


def validate_contract_parameters(
    parameters_source: str,
    *,
    min_security_bits: int = MIN_SECURITY_BITS,
) -> ContractSecurityStatus:
    """Validate CommitGolf/Parameters.lean security parameters and canonical constants."""
    if type(min_security_bits) is not int or min_security_bits < MIN_SECURITY_BITS:
        raise YukonCommitGolfError(f"min_security_bits must be an int >= {MIN_SECURITY_BITS}")
    code = strip_lean_comments_and_strings(parameters_source)

    def extract_nat(name: str) -> int:
        matches = re.findall(rf"(?m)^def\s+{re.escape(name)}\s*:\s*Nat\s*:=\s*([0-9]+)\s*$", code)
        if len(matches) != 1:
            raise YukonCommitGolfError(f"Parameters.lean missing unique definition for {name}")
        return int(matches[0])

    binding_bits = extract_nat("BINDING_SECURITY_BITS")
    hiding_bits = extract_nat("HIDING_SECURITY_BITS")
    if binding_bits < min_security_bits:
        raise YukonCommitGolfError(
            f"BINDING_SECURITY_BITS={binding_bits} below required {min_security_bits}"
        )
    if hiding_bits < min_security_bits:
        raise YukonCommitGolfError(
            f"HIDING_SECURITY_BITS={hiding_bits} below required {min_security_bits}"
        )
    batch_size = extract_nat("BATCH")
    leaf_size = extract_nat("LEAF_SIZE")
    log_length = extract_nat("LOG_LENGTH")
    compression_cycles = extract_nat("COMPRESSION_CYCLES")
    permutation_cycles = extract_nat("PERMUTATION_CYCLES")
    compression_input_length = extract_nat("COMPRESSION_INPUT_LENGTH")
    if batch_size != BATCH_SIZE:
        raise YukonCommitGolfError(f"BATCH must equal {BATCH_SIZE}, got {batch_size}")
    if leaf_size != LEAF_SIZE_BITS:
        raise YukonCommitGolfError(f"LEAF_SIZE must equal {LEAF_SIZE_BITS}, got {leaf_size}")
    if log_length != LOG_LENGTH:
        raise YukonCommitGolfError(f"LOG_LENGTH must equal {LOG_LENGTH}, got {log_length}")
    if compression_cycles != COMPRESSION_CYCLES:
        raise YukonCommitGolfError(
            f"COMPRESSION_CYCLES must equal {COMPRESSION_CYCLES}, got {compression_cycles}"
        )
    if permutation_cycles != 8:
        raise YukonCommitGolfError(
            f"base PERMUTATION_CYCLES must equal 8, got {permutation_cycles}"
        )
    if compression_input_length != 512:
        raise YukonCommitGolfError(
            f"base COMPRESSION_INPUT_LENGTH must equal 512, got {compression_input_length}"
        )
    return ContractSecurityStatus(
        binding_security_bits=binding_bits,
        hiding_security_bits=hiding_bits,
        batch_size=batch_size,
        leaf_size=leaf_size,
        log_length=log_length,
        compression_cycles=compression_cycles,
        permutation_cycles=permutation_cycles,
        compression_input_length=compression_input_length,
    )


def validate_comparator_config(raw: bytes | str) -> tuple[str, ...]:
    """Validate verifier/comparator.json permits only standard Lean axioms and required theorems."""
    cfg = _parse_json_object(raw, label="verifier/comparator.json", max_bytes=16 * 1024)
    if cfg.get("challenge_module") != "CommitGolf.Challenge":
        raise YukonCommitGolfError("comparator.json challenge_module mismatch")
    if cfg.get("solution_module") != "Solution":
        raise YukonCommitGolfError("comparator.json solution_module mismatch")
    theorems_obj = cfg.get("theorem_names")
    required = {
        "CommitGolf.Challenge.certificate",
        "CommitGolf.Challenge.submission_matches_artifact",
    }
    if not isinstance(theorems_obj, list):
        raise YukonCommitGolfError("comparator.json theorem_names must be a list")
    theorems = cast(list[object], theorems_obj)
    if (
        any(not isinstance(item, str) for item in theorems)
        or set(cast(list[str], theorems)) != required
    ):
        raise YukonCommitGolfError("comparator.json theorem_names tampered")
    axioms_obj = cfg.get("permitted_axioms")
    if not isinstance(axioms_obj, list) or not axioms_obj:
        raise YukonCommitGolfError("comparator.json permitted_axioms must be a non-empty list")
    axioms_list = cast(list[object], axioms_obj)
    if any(not isinstance(item, str) for item in axioms_list):
        raise YukonCommitGolfError("comparator.json permitted_axioms must contain strings")
    return validate_axioms_used(cast(list[str], axioms_list))


def validate_submission_relative_path(rel_path: str, *, track_name: str = DEFAULT_TRACK) -> None:
    """Enforce commit.golf's strict per-file allowlist inside submission-<track>/."""
    track = get_track(track_name)
    prefix = f"{track.submission_dir}/"
    if not rel_path.startswith(prefix):
        raise YukonCommitGolfError(f"path outside {track.submission_dir}/: {rel_path}")
    inner = rel_path.removeprefix(prefix)
    if not inner or inner.startswith("/") or ".." in inner.split("/") or "\\" in inner:
        raise YukonCommitGolfError(f"unsafe submission path: {rel_path}")
    if inner in ALLOWED_SUBMISSION_TOP_FILES:
        return
    parts = inner.split("/")
    if (
        len(parts) >= 2
        and parts[0] == "CommitGolfCandidate"
        and parts[-1].endswith(".lean")
        and all(_MODULE_PART_RE.fullmatch(part) for part in (*parts[:-1], parts[-1][:-5]))
    ):
        return
    raise YukonCommitGolfError(f"disallowed file inside {track.submission_dir}/: {inner}")


def _extract_added_lean_by_file(patch_diff: str) -> dict[str, str]:
    """Extract added lines per touched .lean file from a validated unified diff."""
    added: dict[str, list[str]] = {}
    current_path: str | None = None
    in_hunk = False
    for line in patch_diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:]
            current_path = None if target == "/dev/null" else target.removeprefix("b/")
            in_hunk = False
            continue
        if line.startswith("--- ") or line.startswith("diff --git "):
            in_hunk = False
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if (
            in_hunk
            and current_path is not None
            and current_path.endswith(".lean")
            and line.startswith("+")
        ):
            added.setdefault(current_path, []).append(line[1:])
    return {path: "\n".join(lines) + "\n" for path, lines in added.items()}


def validate_candidate_patch(
    patch_diff: str,
    *,
    track_name: str = DEFAULT_TRACK,
    max_bytes: int = 1_048_576,
) -> CandidatePatchValidation:
    """Enforce PatchGuard path confinement, build-script blocking, and Lean anti-Goodhart rules."""
    if not patch_diff.strip():
        return CandidatePatchValidation(ok=False, touched_paths=(), reason="empty patch")
    guard = inspect_unified_diff(
        patch_diff,
        allowed_paths=allowed_paths_for_track(track_name),
        frozen_paths=frozen_paths_for_track(track_name),
        max_bytes=max_bytes,
    )
    if not guard.ok:
        return CandidatePatchValidation(
            ok=False, touched_paths=guard.touched_paths, reason=guard.reason
        )
    if not guard.touched_paths:
        return CandidatePatchValidation(ok=False, touched_paths=(), reason="patch touches no files")

    for touched in guard.touched_paths:
        try:
            validate_submission_relative_path(touched, track_name=track_name)
        except YukonCommitGolfError as exc:
            return CandidatePatchValidation(
                ok=False, touched_paths=guard.touched_paths, reason=str(exc)
            )

    for lean_path, added_text in _extract_added_lean_by_file(patch_diff).items():
        issues = scan_lean_source(
            added_text,
            label=lean_path,
            allow_any_local_candidate=True,
        )
        if issues:
            return CandidatePatchValidation(
                ok=False, touched_paths=guard.touched_paths, reason="; ".join(issues)
            )

    return CandidatePatchValidation(ok=True, touched_paths=guard.touched_paths)


def validate_submission_tree(
    submission_dir: Path,
    *,
    track_name: str = DEFAULT_TRACK,
) -> tuple[dict[str, int], str]:
    """Validate an on-disk candidate submission directory fail-closed."""
    track = get_track(track_name)
    try:
        st = submission_dir.lstat()
    except OSError as exc:
        raise YukonCommitGolfError(f"missing submission directory: {submission_dir}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise YukonCommitGolfError("submission directory must be a regular non-symlink directory")

    entries = sorted(submission_dir.rglob("*"))
    if len(entries) > MAX_FILES:
        raise YukonCommitGolfError(f"submission exceeds {MAX_FILES} entries")

    total_bytes = 0
    lean_files: list[Path] = []
    for entry in entries:
        rel = entry.relative_to(submission_dir)
        est = entry.lstat()
        if stat.S_ISLNK(est.st_mode):
            raise YukonCommitGolfError(f"{rel.as_posix()}: symlink forbidden")
        if stat.S_ISDIR(est.st_mode):
            if rel.parts[0] != "CommitGolfCandidate" or not all(
                _MODULE_PART_RE.fullmatch(part) for part in rel.parts
            ):
                raise YukonCommitGolfError(f"{rel.as_posix()}: disallowed submission directory")
            continue
        if not stat.S_ISREG(est.st_mode):
            raise YukonCommitGolfError(f"{rel.as_posix()}: special file forbidden")
        validate_submission_relative_path(
            f"{track.submission_dir}/{rel.as_posix()}",
            track_name=track_name,
        )
        if est.st_size > MAX_FILE_BYTES:
            raise YukonCommitGolfError(f"{rel.as_posix()}: file exceeds 8 MiB")
        total_bytes += est.st_size
        if total_bytes > MAX_SUBMISSION_BYTES:
            raise YukonCommitGolfError("submission exceeds 32 MiB")
        if entry.suffix == ".lean":
            lean_files.append(entry)

    if not (submission_dir / "Solution.lean").is_file():
        raise YukonCommitGolfError("Solution.lean is required")

    claim_raw = _read_regular_file(
        submission_dir / "claim.json",
        root=submission_dir,
        label="claim.json",
        max_bytes=MAX_CLAIM_BYTES,
    )
    claim_obj = _parse_json_object(claim_raw, label="claim.json", max_bytes=MAX_CLAIM_BYTES)
    claim_keys = ("proofBytes", "commitCycles", "openingCycles")
    if set(claim_obj.keys()) != set(claim_keys):
        raise YukonCommitGolfError(
            "claim.json must contain proofBytes, commitCycles, openingCycles"
        )
    claim: dict[str, int] = {}
    for key in claim_keys:
        val = claim_obj[key]
        if type(val) is not int or val < 0 or val > MAX_SCORE:
            raise YukonCommitGolfError(f"invalid claim.{key}")
        claim[key] = val
    prover_cycles = claim["commitCycles"] + claim["openingCycles"]
    if claim["proofBytes"] <= 0 or prover_cycles <= 0:
        raise YukonCommitGolfError("claim proofBytes and proverCycles must be positive")
    if prover_cycles > MAX_SCORE or prover_cycles * claim["proofBytes"] > MAX_SCORE:
        raise YukonCommitGolfError("claim product exceeds 2^53 - 1")

    programs_raw = _read_regular_file(
        submission_dir / "programs.json",
        root=submission_dir,
        label="programs.json",
        max_bytes=MAX_FILE_BYTES,
    )
    artifact_digest = hashlib.sha256(programs_raw).hexdigest()

    local_modules = frozenset(
        ".".join(path.relative_to(submission_dir).with_suffix("").parts) for path in lean_files
    )
    for path in lean_files:
        rel_posix = path.relative_to(submission_dir).as_posix()
        raw_lean = _read_regular_file(
            path,
            root=submission_dir,
            label=rel_posix,
            max_bytes=MAX_FILE_BYTES,
        )
        try:
            text = raw_lean.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise YukonCommitGolfError(f"{rel_posix}: invalid UTF-8") from exc
        issues = scan_lean_source(text, local_modules=local_modules, label=rel_posix)
        if issues:
            raise YukonCommitGolfError("; ".join(issues))

    return claim, artifact_digest


def _require_int_field(mapping: Mapping[str, object], key: str) -> int:
    val = mapping.get(key)
    if type(val) is not int or val < 0 or val > MAX_SCORE:
        raise YukonCommitGolfError(f"invalid integer field metrics.{key}")
    return val


def parse_and_validate_score_json(
    raw: bytes | str,
    *,
    track_name: str = DEFAULT_TRACK,
    expected_contract_commit: str | None = None,
    expected_artifact_digest: str | None = None,
    observed_axioms: Iterable[str] | None = None,
    observed_binding_bits: int = MIN_SECURITY_BITS,
    observed_hiding_bits: int = MIN_SECURITY_BITS,
    min_security_bits: int = MIN_SECURITY_BITS,
    upstream_report: Mapping[str, object] | None = None,
) -> CommitGolfScoreResult:
    """Strictly parse and validate commit.golf score.json with anti-Goodhart gates."""
    track = get_track(track_name)
    if type(min_security_bits) is not int or min_security_bits < MIN_SECURITY_BITS:
        raise YukonCommitGolfError(f"min_security_bits must be >= {MIN_SECURITY_BITS}")
    if type(observed_binding_bits) is not int or observed_binding_bits < min_security_bits:
        raise YukonCommitGolfError(
            f"binding security bits ({observed_binding_bits}) below {min_security_bits}"
        )
    if type(observed_hiding_bits) is not int or observed_hiding_bits < min_security_bits:
        raise YukonCommitGolfError(
            f"hiding security bits ({observed_hiding_bits}) below {min_security_bits}"
        )

    payload = _parse_json_object(raw, label="score.json", max_bytes=MAX_SCORE_JSON_BYTES)
    metrics_obj = payload.get("metrics")
    if not isinstance(metrics_obj, dict):
        raise YukonCommitGolfError("score.json missing metrics object")
    metrics = cast(dict[str, object], metrics_obj)
    if metrics.get("verified") is not True:
        raise YukonCommitGolfError("score.json metrics.verified is not true")

    reported_track = metrics.get("track")
    if reported_track is not None and reported_track != track.track_name:
        raise YukonCommitGolfError(
            f"score.json track mismatch: expected {track.track_name}, got {reported_track!r}"
        )

    perm_cycles = metrics.get("permutationCycles")
    if type(perm_cycles) is not int or perm_cycles != track.permutation_cycles:
        raise YukonCommitGolfError("score.json permutationCycles mismatch")
    comp_bytes = metrics.get("compressionInputBytes")
    if type(comp_bytes) is not int or comp_bytes != track.compression_input_bytes:
        raise YukonCommitGolfError("score.json compressionInputBytes mismatch")

    proof_bytes = _require_int_field(metrics, "proofBytes")
    commit_cycles = _require_int_field(metrics, "commitCycles")
    opening_cycles = _require_int_field(metrics, "openingCycles")
    prover_cycles = _require_int_field(metrics, "proverCycles")
    if proof_bytes <= 0 or prover_cycles <= 0:
        raise YukonCommitGolfError("score.json proofBytes and proverCycles must be positive")
    if commit_cycles + opening_cycles != prover_cycles:
        raise YukonCommitGolfError("score.json proverCycles != commitCycles + openingCycles")
    product_score = prover_cycles * proof_bytes
    if product_score > MAX_SCORE:
        raise YukonCommitGolfError("score.json product exceeds 2^53 - 1")

    if track.mode == "pareto":
        if payload.get("valid") is not True:
            raise YukonCommitGolfError("pareto score.json valid must be true")
        scores_obj = payload.get("scores")
        if not isinstance(scores_obj, list):
            raise YukonCommitGolfError("pareto score.json scores must be a 2-element list")
        scores = cast(list[object], scores_obj)
        if (
            len(scores) != 2
            or type(scores[0]) is not int
            or type(scores[1]) is not int
            or scores[0] != prover_cycles
            or scores[1] != proof_bytes
        ):
            raise YukonCommitGolfError("pareto score.json scores disagree with metrics")
    else:
        raw_score = payload.get("score")
        if type(raw_score) is not int or raw_score != product_score:
            raise YukonCommitGolfError("scalar score.json score != proverCycles * proofBytes")

    contract_commit = metrics.get("contractCommit")
    if not isinstance(contract_commit, str) or not _HEX40_RE.fullmatch(contract_commit):
        raise YukonCommitGolfError("score.json invalid contractCommit")
    if expected_contract_commit is not None and contract_commit != expected_contract_commit:
        raise YukonCommitGolfError("score.json contractCommit mismatch")

    artifact_digest = metrics.get("artifactDigest")
    if not isinstance(artifact_digest, str) or not _HEX64_RE.fullmatch(artifact_digest):
        raise YukonCommitGolfError("score.json invalid artifactDigest")
    if expected_artifact_digest is not None and artifact_digest != expected_artifact_digest:
        raise YukonCommitGolfError("score.json artifactDigest mismatch")

    for sec_key in ("bindingSecurityBits", "hidingSecurityBits"):
        if sec_key in metrics:
            val = metrics[sec_key]
            if type(val) is not int or val < min_security_bits:
                raise YukonCommitGolfError(
                    f"score.json metrics.{sec_key} below {min_security_bits}"
                )

    checked_axioms: set[str] = set()
    if observed_axioms is not None:
        checked_axioms.update(validate_axioms_used(observed_axioms))
    if "axioms" in metrics:
        raw_axioms = metrics["axioms"]
        if not isinstance(raw_axioms, list):
            raise YukonCommitGolfError("score.json metrics.axioms must be a list")
        checked_axioms.update(validate_axioms_used(cast(list[str], raw_axioms)))

    if upstream_report is not None:
        if upstream_report.get("status") != "verified":
            raise YukonCommitGolfError("upstream verifier status is not verified")
        if upstream_report.get("track") != track.track_name:
            raise YukonCommitGolfError("upstream verifier track mismatch")
        up_score = upstream_report.get("score")
        if type(up_score) is not int or up_score != product_score:
            raise YukonCommitGolfError("upstream verifier score disagrees with score.json")
        if upstream_report.get("artifact_digest") != artifact_digest:
            raise YukonCommitGolfError("upstream verifier artifact_digest mismatch")
        if upstream_report.get("contract_commit") != contract_commit:
            raise YukonCommitGolfError("upstream verifier contract_commit mismatch")
        if "axioms" in upstream_report:
            up_axioms = upstream_report["axioms"]
            if not isinstance(up_axioms, list):
                raise YukonCommitGolfError("upstream verifier axioms must be a list")
            checked_axioms.update(validate_axioms_used(cast(list[str], up_axioms)))

    score_float = float(product_score)
    if not math.isfinite(score_float) or score_float <= 0.0:
        raise YukonCommitGolfError("non-finite or non-positive score")

    return CommitGolfScoreResult(
        track=track.track_name,
        mode=track.mode,
        score=score_float,
        prover_cycles=prover_cycles,
        commit_cycles=commit_cycles,
        opening_cycles=opening_cycles,
        proof_bytes=proof_bytes,
        product_score=product_score,
        permutation_cycles=track.permutation_cycles,
        compression_input_bytes=track.compression_input_bytes,
        contract_commit=contract_commit,
        artifact_digest=artifact_digest,
        binding_security_bits=observed_binding_bits,
        hiding_security_bits=observed_hiding_bits,
        axioms=tuple(sorted(checked_axioms)) if checked_axioms else tuple(sorted(PERMITTED_AXIOMS)),
    )


def format_canonical_verifier_output(result: CommitGolfScoreResult) -> str:
    """Format a validated score result as SwarmLab's canonical single-line JSON."""
    return result.to_canonical_json()


def compute_track_spec_digest(track_name: str = DEFAULT_TRACK) -> str:
    """Compute canonical SHA-256 of the pinned ProblemSpec for a track."""
    spec = build_yukon_commit_golf_problem(track_name)
    return canonical_sha256(["swarmlab:yukon-commit-golf-spec:v1", spec.model_dump(mode="json")])


def build_yukon_commit_golf_manifest() -> dict[str, object]:
    """Build the canonical manifest.json object for problems/yukon-commit-golf/."""
    return {
        "pack_id": PACK_ID,
        "pack_version": PACK_VERSION,
        "upstream_challenge": UPSTREAM_CHALLENGE,
        "upstream_repo_url": UPSTREAM_REPO_URL,
        "upstream_branch": UPSTREAM_BRANCH,
        "pinned_base_sha": PINNED_BASE_SHA,
        "api_snapshot_date": API_SNAPSHOT_DATE,
        "default_track": DEFAULT_TRACK,
        "direction": MetricDirection.MINIMIZE.value,
        "metric_key": METRIC_KEY,
        "lean_toolchain": LEAN_TOOLCHAIN,
        "comparator_rev": COMPARATOR_REV,
        "landrun_rev": LANDRUN_REV,
        "min_binding_security_bits": MIN_SECURITY_BITS,
        "min_hiding_security_bits": MIN_SECURITY_BITS,
        "permitted_axioms": sorted(PERMITTED_AXIOMS),
        "min_witness_replicates": 1,
        "allowed_paths": list(allowed_paths_for_track(DEFAULT_TRACK)),
        "frozen_paths": list(frozen_paths_for_track(DEFAULT_TRACK)),
        "verifier_wrapper": "verify_wrapper.py",
        "verifier_wrapper_sha256": PINNED_WRAPPER_SHA256,
        "rootfs_bake_recipe": "ROOTFS_BAKE.md",
        "human_submission_gate": (
            "External submissions (yukon submit or PRs against Layr-Labs/commit.golf) "
            "are forbidden inside SwarmLab and require explicit human approval."
        ),
        "tracks": [track.model_dump(mode="json") for track in list_tracks()],
    }


def render_yukon_commit_golf_manifest() -> str:
    """Render deterministic manifest.json text with trailing newline."""
    return json.dumps(build_yukon_commit_golf_manifest(), indent=2, sort_keys=True) + "\n"


def build_yukon_commit_golf_lock() -> YukonCommitGolfPackLock:
    """Build the canonical lock object pinned to code constants and pack file digests."""
    manifest_bytes = render_yukon_commit_golf_manifest().encode("utf-8")
    manifest_file_sha = hashlib.sha256(manifest_bytes).hexdigest()
    file_sha256 = {
        "README.md": PINNED_README_SHA256,
        "ROOTFS_BAKE.md": PINNED_ROOTFS_BAKE_SHA256,
        "manifest.json": manifest_file_sha,
        "verify_wrapper.py": PINNED_WRAPPER_SHA256,
    }
    track_digests = {
        track.track_name: compute_track_spec_digest(track.track_name) for track in list_tracks()
    }
    default_spec_sha = track_digests[DEFAULT_TRACK]
    manifest_sha = canonical_sha256(
        [
            "swarmlab:yukon-commit-golf-lock:v1",
            PACK_ID,
            PACK_VERSION,
            UPSTREAM_CHALLENGE,
            UPSTREAM_REPO_URL,
            PINNED_BASE_SHA,
            DEFAULT_TRACK,
            LEAN_TOOLCHAIN,
            default_spec_sha,
            track_digests,
            file_sha256,
        ]
    )
    return YukonCommitGolfPackLock(
        default_spec_sha256=default_spec_sha,
        track_spec_digests=track_digests,
        file_sha256=file_sha256,
        manifest_sha256=manifest_sha,
    )


def render_yukon_commit_golf_lock(lock: YukonCommitGolfPackLock | None = None) -> str:
    """Render deterministic lock.json text with trailing newline."""
    data = (lock or build_yukon_commit_golf_lock()).model_dump(mode="json")
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def load_yukon_commit_golf_lock(path: Path) -> YukonCommitGolfPackLock:
    """Load and strictly validate a lock.json file."""
    raw = _read_regular_file(path, root=path.parent, label="lock.json", max_bytes=MAX_LOCK_BYTES)
    data = _parse_json_object(raw, label="lock.json", max_bytes=MAX_LOCK_BYTES)
    try:
        return YukonCommitGolfPackLock.model_validate(data, strict=True)
    except Exception as exc:
        raise YukonCommitGolfError(f"invalid yukon-commit-golf lock: {exc}") from exc


def verify_yukon_commit_golf_pack(pack_dir: Path, lock_path: Path) -> None:
    """Fail-closed audit of problems/yukon-commit-golf/ against code-pinned lock."""
    if pack_dir.is_symlink() or not pack_dir.is_dir():
        raise YukonCommitGolfError(f"pack directory is not a regular directory: {pack_dir}")
    if (pack_dir / "problem.json").exists():
        raise YukonCommitGolfError(
            "pinned pack 'yukon-commit-golf' must not include a self-attesting sibling problem.json"
        )
    observed_lock = load_yukon_commit_golf_lock(lock_path)
    expected_lock = build_yukon_commit_golf_lock()
    if observed_lock != expected_lock:
        raise YukonCommitGolfError("yukon-commit-golf lock.json mismatch")

    observed_files: dict[str, str] = {}
    for entry in sorted(pack_dir.rglob("*")):
        if entry == lock_path:
            continue
        rel = entry.relative_to(pack_dir).as_posix()
        if entry.is_symlink():
            raise YukonCommitGolfError(f"symlink rejected in pack: {rel}")
        if entry.name.startswith("."):
            raise YukonCommitGolfError(f"hidden entry rejected in pack: {rel}")
        if entry.is_dir():
            raise YukonCommitGolfError(f"unexpected subdirectory in pack: {rel}")
        raw = _read_regular_file(entry, root=pack_dir, label=rel, max_bytes=MAX_FILE_BYTES)
        observed_files[rel] = hashlib.sha256(raw).hexdigest()

    if observed_files != expected_lock.file_sha256:
        raise YukonCommitGolfError("yukon-commit-golf pack files differ from lock.json")

    manifest_raw = _read_regular_file(
        pack_dir / "manifest.json",
        root=pack_dir,
        label="manifest.json",
        max_bytes=MAX_LOCK_BYTES,
    )
    if _parse_json_object(manifest_raw, label="manifest.json", max_bytes=MAX_LOCK_BYTES) != (
        build_yukon_commit_golf_manifest()
    ):
        raise YukonCommitGolfError("yukon-commit-golf manifest.json content drift")
