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
import shlex
import stat
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.patch_guard import inspect_unified_diff, parse_hunk_header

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
# landrun hangs on ABI 4 (Linux 6.8) and works on ABI 8 (Linux 7.0).
MIN_LANDLOCK_ABI = 8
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
GUEST_WRAPPER = "/srv/swarmlab-verifier/verify_wrapper.py"
DEFAULT_BAKED_REPO = "/srv/commit-benchmark"
DEFAULT_STAGE_ROOT = "/srv/commit-benchmark-stage"
DEFAULT_WRAPPER_TIMEOUT_SECONDS = 14_640
DEFAULT_TIMEOUT_SECONDS = 14_940
_MAX_INTERP_DEPTH = 64
_SPECULATIVE_JOIN_OVERLAP_CHARS = 512
_SPECULATIVE_MIN_BUDGET = 1_000_000
_SPECULATIVE_BUDGET_FACTOR = 8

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
PINNED_WRAPPER_SHA256 = "f6149326bd57420f441a2dcd92b8a1ddbaee1b21282d2cc8fd90ba6bbfb701ea"
PINNED_README_SHA256 = "9f1d7557d418bb71150cc0f807e1eecdfd340234336e5dc99f8a23d9221cd61b"
PINNED_ROOTFS_BAKE_SHA256 = "169690463ec7eb919b1691148fde9b15933f67f283c28d9be88ec2e0db06eccf"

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
# Frozen 0801e14 lexer constants, deliberately independent of the current lexer.
_BASE_MAX_INTERP_DEPTH = 64
_BASE_CHAR_LIT_RE = re.compile(
    r"'(?:\\(?:x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|u\{[0-9A-Fa-f]{1,6}\}|[^\n])|[^'\\\n])'"
)
_BASE_INTEREST_RE = re.compile(r"""[/"'!\-r]""")
_BASE_INTEREST_BRACE_RE = re.compile(r"""[/"'{}!\-r]""")

_LEAN_CHAR_LIT_RE = re.compile(
    r"'(?:\\(?:x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|u\{[0-9A-Fa-f]{1,6}\}|[^\n])|\r\n|[^'\\])'"
)
# Lean v4.35.0 src/Init/Meta/Defs.lean: isIdFirst, isIdRest, isLetterLike,
# isSubScriptAlnum. Consume whole identifiers forward: ! and ? can continue
# one but cannot start one, and primed names must not trigger backward scans.
_LEAN_ID_FIRST = (
    r"A-Za-z_\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1-\u03a2\u03a4-\u03a9"
    r"\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f\U0001d49c-\U0001d59f"
    r"\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f"
)
_LEAN_ID_REST = _LEAN_ID_FIRST + r"0-9'!?\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c"
_LEAN_ID_PART = rf"[{_LEAN_ID_FIRST}][{_LEAN_ID_REST}]*"
_LEAN_IDENT = rf"{_LEAN_ID_PART}(?:\.{_LEAN_ID_PART})*"
# Lean v4.35.0 src/Lean/Parser/Basic.lean: numberFnAux, decimalNumberFn.
# Keep radix prefixes, digit separators and exponents out of following names.
_LEAN_NUMBER = (
    r"0[xX][0-9A-Fa-f_]+|0[bB][01_]+|0[oO][0-7_]+|"
    r"[0-9][0-9_]*(?:\.[0-9][0-9_]*)?(?:[eE][+-]?[0-9][0-9_]*)?"
)
# A single dot selects a field index, not a fractional or scientific
# literal. Consume primed and multi-character operators before comments.
_LEAN_TOKENS = (
    "`?"
    + _LEAN_IDENT
    + r"|(?<=\.)(?<!\.\.)[0-9]+|"
    + _LEAN_NUMBER
    + r"|''|⁻¹'|[\]\u00d7⊕\u2218]'|//|<-|\\/"
)
_RAW_TAIL_RE = re.compile(r'#*"')
_ID_FIRST_RE = re.compile(rf"[{_LEAN_ID_FIRST}]")
_LEX_INTEREST_RE = re.compile(_LEAN_TOKENS + r"""|[/"'\-]""")
_LEX_INTEREST_BRACE_RE = re.compile(_LEAN_TOKENS + r"""|[/"'{}\-]""")
# No word boundaries: Lean also starts a command directly after a number.
_CUSTOM_SYNTAX_RE = re.compile(
    r"infix|prefix|postfix|notation|syntax|macro|elab|binder_predicate|"
    r"leading_parser|trailing_parser|[sS]ymbol|ParserDescr|addToken|addParserTokens"
)
_LEAN_ESCAPE_RE = re.compile(r"\\(?:x([0-9A-Fa-f]{2})|u([0-9A-Fa-f]{4})|\r?\n\s*|(.))")
# A token with one of these shapes can swallow a literal or comment opener.
_UNSAFE_ATOM_RE = re.compile(r"""["']|/-|--|[/\-]\Z""")
_LITERAL_PREFIX_ATOM_RE = re.compile(r"(?:r#*|[smf]!)\Z")
_LEAN_IDENT_RE = re.compile(_LEAN_IDENT)
_ALTERNATE_HEADER_RE = re.compile(r"^(?:prelude|module|public|private|meta)\b")
_BANNED_SET_OPTION_RE = re.compile(
    r"(?<![A-Za-z0-9_'])set_option\s+"
    r"(?:debug\.skipKernelTC|skipKernelTC|debug\.byAsSorry|byAsSorry|trustCompiler)"
    r"(?![A-Za-z0-9_'])"
)
# Only an explicit false field is safe. This also covers +native, typed fields,
# field punning and expressions that merely start with false. -native disables it.
_BANNED_DECIDE_NATIVE_RE = re.compile(r"\+?(?<!-)\bnative(?![\w'!?])(?!\s*:=\s*false\s*[,})])")
_BANNED_INITIALIZE_DECL_RE = re.compile(
    # Avoid repeatedly rescanning multiline whitespace, attributes and
    # modifiers from each line start. Keep qualified field names legal.
    r"(?<![A-Za-z0-9_'.])"
    r"(?:builtin_initialize|initialize)(?![A-Za-z0-9_'])"
)
_BANNED_AXIOMS_DECL_RE = re.compile(
    r"(?m)^[^\S\n]*(?:(?:private|protected|local|scoped|noncomputable)[^\S\n]+)*axioms\b"
)
_BANNED_LEAN_WORDS = (
    r"sorry|admit|sorryAx|lcProof|"
    r"axiom|"
    r"unsafe|implemented_by|extern|native_decide|bv_decide|"
    r"trustCompiler|skipKernelTC|byAsSorry|"
    r"ofReduceBool|reduceBool|ofReduceNat|reduceNat|"
    r"unsafeCast|csimp|"
    r"run_cmd|run_tac|run_meta|run_elab|by_elab|addDecl|addAndCompile|elabCommand|dbg_trace"
)
_BANNED_LEAN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_'])(?:" + _BANNED_LEAN_WORDS + r")(?![A-Za-z0-9_'])"
)
# Necessary substrings for every stripped-code rule. Blanking inserts whitespace,
# never joins word fragments. No boundaries here: a different reading can expose
# a boundary, even across comments or multiline declarations (axiom covers axioms).
# Every forbidden option name is already a banned word, and both native
# decide forms require "native". Plain decide and unrelated options are safe.
_SPECULATIVE_MARKER_RE = re.compile(_BANNED_LEAN_WORDS + r'|[«»]|native|initialize|panic!r(?=["#])')


class YukonCommitGolfError(ValueError):
    """Raised on any malformed input, anti-Goodhart violation, or lock mismatch."""


class _FatalLexError(YukonCommitGolfError):
    """A limit or ambiguous token that must also reject speculative readings."""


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


def _bounded_text(text: str, limit: int) -> bool:
    if len(text) > limit or text.count("\n") > 131072:
        return False
    try:
        return len(text.encode()) <= limit
    except UnicodeEncodeError:
        return False


def _entries(root: Path, limit: int) -> list[Path]:
    if root.is_symlink() or any(parent.is_symlink() for parent in root.parents):
        raise YukonCommitGolfError("symlink in directory path")
    pending = [root]
    entries: list[Path] = []
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as children:
                for child in children:
                    path = Path(child.path)
                    if len(entries) >= limit or len(path.relative_to(root).parts) > 32:
                        raise YukonCommitGolfError("directory exceeds entry or depth limit")
                    entries.append(path)
                    if child.is_dir(follow_symlinks=False):
                        pending.append(path)
        except OSError as exc:
            raise YukonCommitGolfError("cannot scan directory") from exc
    return sorted(entries)


def _check_json(value: object, depth: int = 0, remaining: list[int] | None = None) -> None:
    if remaining is None:
        remaining = [4096]
    if remaining[0] == 0:
        raise YukonCommitGolfError("JSON node limit exceeded")
    remaining[0] -= 1
    if depth > 32:
        raise YukonCommitGolfError("excessive JSON nesting")
    if isinstance(value, dict):
        obj = cast(dict[str, object], value)
        if len(obj) > 256 or any(len(k) > 256 for k in obj):
            raise YukonCommitGolfError("JSON key limit exceeded")
        for child in obj.values():
            _check_json(child, depth + 1, remaining)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            _check_json(child, depth + 1, remaining)
    elif isinstance(value, float) and not math.isfinite(value):
        raise YukonCommitGolfError("non-finite JSON number")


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
    if len(raw) > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    if isinstance(raw, str) and not _bounded_text(raw, max_bytes):
        raise YukonCommitGolfError(f"{label} invalid UTF-8 or exceeds limits")
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(data) > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise YukonCommitGolfError(f"{label} is not valid UTF-8") from exc

    if text.count("\n") > 8192:
        raise YukonCommitGolfError("JSON line limit exceeded")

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
    _check_json(parsed)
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
    if st.st_nlink != 1 or any(parent.is_symlink() for parent in path.parents):
        raise YukonCommitGolfError(f"{label}: hardlink or ancestor symlink forbidden")
    if not path.resolve().is_relative_to(root.resolve()):
        raise YukonCommitGolfError(f"{label} escapes root directory")
    if st.st_size > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = -1
    try:
        fd = os.open(path, flags)
        opened = os.fstat(fd)
        if (
            not os.path.samestat(st, opened)
            or opened.st_nlink != 1
            or not stat.S_ISREG(opened.st_mode)
        ):
            raise YukonCommitGolfError(f"{label} changed to non-regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            payload = stream.read(max_bytes + 1)
    except OSError as exc:
        raise YukonCommitGolfError(f"cannot read {label}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if len(payload) > max_bytes:
        raise YukonCommitGolfError(f"{label} exceeds {max_bytes} bytes")
    if payload.count(b"\n") > 131072:
        raise YukonCommitGolfError("file line limit exceeded")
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


def _problem_id(track_name: str) -> str:
    return PACK_ID if track_name == DEFAULT_TRACK else f"{PACK_ID}-{track_name}"


def is_commit_golf_request(problem_id: str | None, verify_cmd: str) -> bool:
    """Recognize a commit.golf verification by its problem ID or its wrapper call."""
    if problem_id in {_problem_id(name) for name in COMMIT_GOLF_TRACKS}:
        return True
    try:
        argv = shlex.split(verify_cmd)
    except ValueError:
        return False
    # Other packs install their wrapper at the same path, so the path alone proves nothing.
    return GUEST_WRAPPER in argv and (
        DEFAULT_BAKED_REPO in argv
        or any(a == "--track" and b in COMMIT_GOLF_TRACKS for a, b in pairwise(argv))
    )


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
        if (
            isinstance(verifier_command, (str, bytes))
            or len(verifier_command) > 128
            or any(
                not isinstance(arg, str) or len(arg) > 4096 or "\x00" in arg
                for arg in cast(Sequence[object], verifier_command)
            )
        ):
            raise YukonCommitGolfError("invalid verifier_command bounds")
        command = tuple(verifier_command)
        if not command or not all(command):
            raise YukonCommitGolfError("verifier_command must be a non-empty argv tuple")
    else:
        command = (
            "python3",
            "-I",
            "-B",
            GUEST_WRAPPER,
            "--repo",
            ".",
            "--baked-repo",
            DEFAULT_BAKED_REPO,
            "--stage-root",
            DEFAULT_STAGE_ROOT,
            "--track",
            track.track_name,
            "--expected-commit",
            base_sha,
            "--timeout-seconds",
            str(DEFAULT_WRAPPER_TIMEOUT_SECONDS),
        )
    return ProblemSpec(
        problem_id=_problem_id(track.track_name),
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


def _base_lex(
    source: str,
    *,
    interpolate_plain_strings: bool = False,
    record_brace_strings: dict[int, int] | None = None,
    nested_braces: list[int] | None = None,
    visited_top: dict[int, tuple[list[str], int]] | None = None,
    budget: list[int] | None = None,
    start_pos: int = 0,
    single_interp_quote_pos: int | None = None,
    partial_out: list[str] | None = None,
) -> tuple[list[str], int]:
    """Frozen token boundaries from 0801e14, specialized to strip_strings=True.

    Do not improve or merge this with the current lexer. Its independent token
    boundaries catch code that a different interpretation can turn into text.
    Record braces for the bounded driver, not the old speculation algorithm.
    """
    n = len(source)

    def spend(delta: int) -> None:
        if budget is not None and delta > 0:
            budget[0] -= delta
            if budget[0] < 0:
                raise _FatalLexError("excessive Lean string interpolation backtracking")

    def ident_char(ch: str) -> bool:
        return ch.isalnum() or ch in ("_", "'", "?")

    def lex_interp_body(pos: int, *, depth: int) -> tuple[list[str], int]:
        parts: list[str] = []
        closed = False
        chunk_newlines = 0
        while pos < n:
            ic = source[pos]
            if ic == "\\":
                if pos + 1 >= n:
                    raise YukonCommitGolfError("unterminated Lean interpolated string literal")
                if source[pos + 1] == "\n":
                    chunk_newlines += 1
                pos += 2
                spend(2)
            elif ic == '"':
                parts.append("\n" * chunk_newlines or " ")
                pos += 1
                spend(1)
                closed = True
                break
            elif ic == "{":
                parts.append("\n" * chunk_newlines or " ")
                chunk_newlines = 0
                parts.append(" ")
                spend(1)
                inner_out, pos = lex_segment(pos + 1, stop_on_close_brace=True, depth=depth + 1)
                parts.extend(inner_out)
                parts.append(" ")
            else:
                if ic == "\n":
                    chunk_newlines += 1
                pos += 1
                spend(1)
        if not closed:
            raise YukonCommitGolfError("unterminated Lean interpolated string literal")
        return parts, pos

    def lex_segment(
        pos: int,
        *,
        stop_on_close_brace: bool,
        depth: int,
        out_buf: list[str] | None = None,
    ) -> tuple[list[str], int]:
        if depth > _BASE_MAX_INTERP_DEPTH:
            raise _FatalLexError("excessive Lean string interpolation nesting")
        out: list[str] = out_buf if out_buf is not None else []
        brace_depth = 1 if stop_on_close_brace else 0
        interest_re = _BASE_INTEREST_BRACE_RE if stop_on_close_brace else _BASE_INTEREST_RE
        while pos < n:
            if not stop_on_close_brace and visited_top is not None:
                if pos in visited_top:
                    _append_join_overlap(out, visited_top[pos], spend)
                    return out, pos
                visited_top[pos] = (out, len(out))
            match = interest_re.search(source, pos)
            if match is None:
                spend(n - pos)
                out.append(source[pos:])
                pos = n
                break
            if match.start() > pos:
                spend(match.start() - pos)
                out.append(source[pos : match.start()])
                pos = match.start()
                if not stop_on_close_brace and visited_top is not None:
                    if pos in visited_top:
                        _append_join_overlap(out, visited_top[pos], spend)
                        return out, pos
                    visited_top[pos] = (out, len(out))

            ch = source[pos]
            if stop_on_close_brace and ch == "{":
                brace_depth += 1
                if brace_depth > _BASE_MAX_INTERP_DEPTH:
                    raise _FatalLexError("excessive Lean string interpolation nesting")
                out.append("{")
                pos += 1
                spend(1)
                continue
            if stop_on_close_brace and ch == "}":
                brace_depth -= 1
                spend(1)
                if brace_depth == 0:
                    return out, pos + 1
                out.append("}")
                pos += 1
                continue

            # Nested block comment /- ... -/
            if ch == "/" and pos + 1 < n and source[pos + 1] == "-":
                cstart = pos
                cdepth = 1
                # Only the outer doc opener consumes a third character.
                pos += 3 if source.startswith(("/--", "/-!"), pos) else 2
                newlines = 0
                while pos < n and cdepth > 0:
                    if source[pos] == "/" and pos + 1 < n and source[pos + 1] == "-":
                        cdepth += 1
                        pos += 2
                    elif source[pos] == "-" and pos + 1 < n and source[pos + 1] == "/":
                        cdepth -= 1
                        pos += 2
                    else:
                        if source[pos] == "\n":
                            newlines += 1
                        pos += 1
                spend(pos - cstart)
                if cdepth != 0:
                    raise YukonCommitGolfError("unclosed Lean block comment")
                out.append("\n" * newlines if newlines else " ")
                continue

            # Unmatched block comment close -/
            if ch == "-" and pos + 1 < n and source[pos + 1] == "/":
                raise YukonCommitGolfError("unmatched Lean block comment close")

            # Line comment -- ...
            if ch == "-" and pos + 1 < n and source[pos + 1] == "-":
                cstart = pos
                nl = source.find("\n", pos + 2)
                pos = n if nl == -1 else nl
                spend(pos - cstart)
                out.append(" ")
                continue

            # Raw string literal r#*"..."#* (k >= 0 hashes)
            if ch == "r" and (pos == 0 or not ident_char(source[pos - 1])):
                j = pos + 1
                while j < n and source[j] == "#":
                    j += 1
                hashes = j - (pos + 1)
                if j < n and source[j] == '"':
                    delim = '"' + "#" * hashes
                    close = source.find(delim, j + 1)
                    if close == -1:
                        spend(n - pos)
                        raise YukonCommitGolfError("unterminated Lean raw string literal")
                    end = close + len(delim)
                    spend(end - pos)
                    raw = source[pos:end]
                    out.append("\n" * raw.count("\n") or " ")
                    pos = end
                    continue

            # Known interpolated string literal s!, m!, or f!"...{expr}..."
            if (
                ch == "!"
                and pos + 1 < n
                and source[pos + 1] == '"'
                and pos > 0
                and source[pos - 1] in ("s", "m", "f")
                and (pos == 1 or not (ident_char(source[pos - 2]) or source[pos - 2] == "."))
            ):
                spend(2)
                parts, pos = lex_interp_body(pos + 2, depth=depth)
                out.extend(parts)
                continue

            # Regular double-quoted string literal "..." (or unknown ident!"...")
            if ch == '"':
                if interpolate_plain_strings:
                    spend(1)
                    parts, pos = lex_interp_body(pos + 1, depth=depth)
                    out.extend(parts)
                    continue
                start = pos
                has_unescaped_brace = False
                pos += 1
                closed = False
                while pos < n:
                    sc = source[pos]
                    if sc == "\\":
                        if pos + 1 >= n:
                            spend(n - start)
                            raise YukonCommitGolfError("unterminated Lean string literal")
                        pos += 2
                    elif sc == "{":
                        if depth and nested_braces is not None and not nested_braces:
                            # A failed plain reading may itself hide a nested quote.
                            nested_braces.append(start)
                        has_unescaped_brace = True
                        pos += 1
                    elif sc == '"':
                        pos += 1
                        closed = True
                        break
                    else:
                        pos += 1
                spend(pos - start)
                if not closed:
                    raise YukonCommitGolfError("unterminated Lean string literal")
                if has_unescaped_brace and not depth and record_brace_strings is not None:
                    record_brace_strings[start] = pos
                raw = source[start:pos]
                out.append("\n" * raw.count("\n") or " ")
                continue

            # Character literal 'a', '\'', '"', '\n', '\x41', '\u0041'
            if ch == "'" and (pos == 0 or not ident_char(source[pos - 1])):
                cm = _BASE_CHAR_LIT_RE.match(source, pos)
                if cm is not None:
                    spend(cm.end() - pos)
                    out.append(" ")
                    pos = cm.end()
                    continue

            spend(1)
            out.append(ch)
            pos += 1

        if stop_on_close_brace:
            raise YukonCommitGolfError("unclosed Lean string interpolation")
        return out, pos

    if single_interp_quote_pos is not None:
        spend(1)
        return lex_interp_body(single_interp_quote_pos + 1, depth=0)
    return lex_segment(start_pos, stop_on_close_brace=False, depth=0, out_buf=partial_out)


def _append_join_overlap(
    out: list[str],
    target: tuple[list[str], int],
    spend: Callable[[int], None],
) -> None:
    """Append a bounded already-lexed tail when a speculative branch rejoins a visited offset."""
    owner_out, owner_idx = target
    non_ws = 0
    for index in range(owner_idx, len(owner_out)):
        if non_ws >= _SPECULATIVE_JOIN_OVERLAP_CHARS:
            break
        chunk = owner_out[index]
        if not chunk:
            continue
        if chunk.isspace():
            spend(1)
            out.append("\n" if "\n" in chunk else " ")
            continue
        taken_chars = len(chunk)
        for idx, ch in enumerate(chunk):
            if not ch.isspace():
                non_ws += 1
                if non_ws >= _SPECULATIVE_JOIN_OVERLAP_CHARS:
                    taken_chars = idx + 1
                    break
        piece = chunk[:taken_chars]
        spend(max(1, len(piece)))
        out.append(piece)


def _has_unsafe_atom(literals: list[str]) -> bool:
    """Whether any literal, declared as a Lean token, could hide a boundary."""
    for literal in literals:
        if literal.startswith("r"):
            atom = literal[1:].strip("#")[1:-1]
        else:
            atom = _LEAN_ESCAPE_RE.sub(
                lambda m: (
                    chr(int(m[1] or m[2], 16))
                    if m[1] or m[2]
                    else " "
                    if m[3] in ("n", "r", "t")
                    else m[3] or ""
                ),
                literal[1:-1],
            )
        atom = atom.strip()
        # Plain division and minus are already Lean tokens.
        if atom not in ("/", "-") and _UNSAFE_ATOM_RE.search(atom):
            return True
        # An operator can end in what looks like a raw or interpolation prefix.
        if _LITERAL_PREFIX_ATOM_RE.search(atom) and (
            len(atom) <= 2 or not _LEAN_IDENT_RE.fullmatch(atom)
        ):
            return True
    return False


def _lex_lean_core(
    source: str,
    *,
    strip_strings: bool = True,
    interpolate_plain_strings: bool = False,
    record_brace_strings: dict[int, int] | None = None,
    nested_braces: list[int] | None = None,
    visited_top: dict[int, tuple[list[str], int]] | None = None,
    budget: list[int] | None = None,
    start_pos: int = 0,
    single_interp_quote_pos: int | None = None,
    partial_out: list[str] | None = None,
    literals: list[str] | None = None,
) -> tuple[list[str], int]:
    """Lex Lean 4 comments, char literals, strings, raw strings, and interpolated strings.

    When ``strip_strings=True``, comments, character literals, and string literal
    text are blanked (preserving newlines), while expressions inside ``{...}``
    interpolations of ``s!"..."`` / ``m!"..."`` / ``f!"..."`` (and, in
    speculative mode, plain or macro-prefixed strings containing ``{``) are
    recursively lexed and kept so cheats inside interpolations are always scanned.
    """
    n = len(source)
    custom_syntax = _CUSTOM_SYNTAX_RE.search(source) is not None

    def spend(delta: int) -> None:
        if budget is not None and delta > 0:
            budget[0] -= delta
            if budget[0] < 0:
                raise _FatalLexError("excessive Lean string interpolation backtracking")

    def lex_interp_body(pos: int, *, depth: int) -> tuple[list[str], int]:
        parts: list[str] = []
        closed = False
        chunk_newlines = 0
        while pos < n:
            ic = source[pos]
            if ic == "\\":
                if pos + 1 >= n:
                    raise YukonCommitGolfError("unterminated Lean interpolated string literal")
                if not strip_strings:
                    parts.append(source[pos : pos + 2])
                elif source[pos + 1] == "\n":
                    chunk_newlines += 1
                pos += 2
                spend(2)
            elif ic == '"':
                if strip_strings:
                    parts.append("\n" * chunk_newlines if chunk_newlines else " ")
                else:
                    parts.append('"')
                pos += 1
                spend(1)
                closed = True
                break
            elif ic == "{":
                if strip_strings:
                    parts.append("\n" * chunk_newlines if chunk_newlines else " ")
                    chunk_newlines = 0
                    parts.append(" ")
                else:
                    parts.append("{")
                spend(1)
                inner_out, pos = lex_segment(pos + 1, stop_on_close_brace=True, depth=depth + 1)
                parts.extend(inner_out)
                parts.append(" " if strip_strings else "}")
            else:
                if ic == "\n":
                    chunk_newlines += 1
                if not strip_strings:
                    parts.append(ic)
                pos += 1
                spend(1)
        if not closed:
            raise YukonCommitGolfError("unterminated Lean interpolated string literal")
        return parts, pos

    def lex_segment(
        pos: int,
        *,
        stop_on_close_brace: bool,
        depth: int,
        out_buf: list[str] | None = None,
    ) -> tuple[list[str], int]:
        if depth > _MAX_INTERP_DEPTH:
            raise _FatalLexError("excessive Lean string interpolation nesting")
        out: list[str] = out_buf if out_buf is not None else []
        brace_depth = 1 if stop_on_close_brace else 0
        comment_end = -1
        interest_re = _LEX_INTEREST_BRACE_RE if stop_on_close_brace else _LEX_INTEREST_RE
        while pos < n:
            if not stop_on_close_brace and visited_top is not None:
                if pos in visited_top:
                    _append_join_overlap(out, visited_top[pos], spend)
                    return out, pos
                visited_top[pos] = (out, len(out))
            match = interest_re.search(source, pos)
            if match is None:
                spend(n - pos)
                out.append(source[pos:])
                pos = n
                break
            if match.start() > pos:
                spend(match.start() - pos)
                out.append(source[pos : match.start()])
                pos = match.start()
                if not stop_on_close_brace and visited_top is not None:
                    if pos in visited_top:
                        _append_join_overlap(out, visited_top[pos], spend)
                        return out, pos
                    visited_top[pos] = (out, len(out))

            ch = source[pos]
            if stop_on_close_brace and ch == "{":
                brace_depth += 1
                if brace_depth > _MAX_INTERP_DEPTH:
                    raise _FatalLexError("excessive Lean string interpolation nesting")
                out.append("{")
                pos += 1
                spend(1)
                continue
            if stop_on_close_brace and ch == "}":
                brace_depth -= 1
                spend(1)
                if brace_depth == 0:
                    return out, pos + 1
                out.append("}")
                pos += 1
                continue

            # A custom operator may consume the first character of a comment.
            if (
                pos
                and source.startswith(("/-", "--"), pos)
                and pos != comment_end
                and not source[pos - 1].isspace()
                and not source[pos - 1].isalnum()
                and source[pos - 1] not in '_"([{,;'
            ):
                raise _FatalLexError("ambiguous Lean operator before comment")

            # Nested block comment /- ... -/
            if ch == "/" and pos + 1 < n and source[pos + 1] == "-":
                cstart = pos
                cdepth = 1
                # Only the outer doc opener consumes a third character.
                pos += 3 if source.startswith(("/--", "/-!"), pos) else 2
                newlines = 0
                while pos < n and cdepth > 0:
                    if source[pos] == "/" and pos + 1 < n and source[pos + 1] == "-":
                        cdepth += 1
                        pos += 2
                    elif source[pos] == "-" and pos + 1 < n and source[pos + 1] == "/":
                        cdepth -= 1
                        pos += 2
                    else:
                        if source[pos] == "\n":
                            newlines += 1
                        pos += 1
                spend(pos - cstart)
                if cdepth != 0:
                    raise YukonCommitGolfError("unclosed Lean block comment")
                comment_end = pos
                out.append("\n" * newlines if newlines else " ")
                continue

            # Unmatched block comment close -/
            if ch == "-" and pos + 1 < n and source[pos + 1] == "/":
                raise YukonCommitGolfError("unmatched Lean block comment close")

            # Line comment -- ...
            if ch == "-" and pos + 1 < n and source[pos + 1] == "-":
                cstart = pos
                nl = source.find("\n", pos + 2)
                pos = n if nl == -1 else nl
                spend(pos - cstart)
                out.append(" ")
                continue

            token = match.group()
            # The apparent operator may instead end a longer token just
            # before a comment. Neither interpretation is safe to discard.
            # A slash shared with the next //- can also hide that boundary.
            if (token in ("<-", "//", "\\/") and source.startswith("-", match.end())) or (
                token == "\\/" and source.startswith("/-", match.end())
            ):
                raise _FatalLexError("ambiguous Lean operator before comment")
            # Without Mathlib the prime may instead start a character literal.
            if token in ("''", "⁻¹'", "]'", "\u00d7'", "⊕'", "∘'") and _LEAN_CHAR_LIT_RE.match(
                source, match.end() - 1
            ):
                raise _FatalLexError("ambiguous Lean primed operator")
            prev = source[pos - 1] if pos else " "
            unqualified = prev != "."
            # Commands such as #eval end before a following literal, while the
            # name after # can appear to absorb its prime or raw prefix.
            if (
                prev == "#"
                and _ID_FIRST_RE.match(token)
                and ("'" in token or (token[-1] == "r" and _RAW_TAIL_RE.match(source, match.end())))
            ):
                raise _FatalLexError("ambiguous Lean command before literal")
            # Do not choose between an identifier and panic! plus a raw
            # literal: these readings can disagree on where live code resumes.
            if (
                token in ("panic!r", "`panic!r") or token.endswith(".panic!r")
            ) and source.startswith(('"', "#"), match.end()):
                raise _FatalLexError("ambiguous panic!r literal")

            # The dot or backquote can end an imported or declared operator.
            # Do not guess whether the next token is a field, name or literal.
            after_dot = not unqualified and source[pos - 2 : pos] != ".."
            if (
                token == "`r" or token.endswith(".r") or (after_dot and token == "r")
            ) and _RAW_TAIL_RE.match(source, match.end()):
                raise _FatalLexError("ambiguous Lean raw string prefix")
            if after_dot and token.isdigit() and _ID_FIRST_RE.match(source, match.end()):
                raise _FatalLexError("ambiguous Lean field index")

            # A custom token can absorb the start of an apparent identifier,
            # leaving a raw or interpolated string prefix at its end.
            uncertain = custom_syntax or not (prev.isspace() or pos == comment_end)
            if (
                token != "r"
                and token.endswith("r")
                and _RAW_TAIL_RE.match(source, match.end())
                and (uncertain or source[match.end()] == "#")
            ):
                raise _FatalLexError("ambiguous Lean raw string after identifier")
            if (
                uncertain
                and token != "s!"
                and token.endswith("s!")
                and source.startswith('"', match.end())
            ):
                raise _FatalLexError("ambiguous Lean interpolation after identifier")

            # Raw string literal r#*"..."#* (k >= 0 hashes)
            if token == "r":
                j = pos + 1
                while j < n and source[j] == "#":
                    j += 1
                hashes = j - (pos + 1)
                if j < n and source[j] == '"':
                    # Tokens such as Mathlib's relation arrows can end in r.
                    if (
                        pos != comment_end
                        and not prev.isspace()
                        and not prev.isdecimal()
                        and not prev.isalpha()
                        and prev not in "([{,;!?."
                    ):
                        raise _FatalLexError("ambiguous Lean raw string prefix")
                    delim = '"' + "#" * hashes
                    close = source.find(delim, j + 1)
                    if close == -1:
                        spend(n - pos)
                        raise YukonCommitGolfError("unterminated Lean raw string literal")
                    end = close + len(delim)
                    spend(end - pos)
                    raw = source[pos:end]
                    if literals is not None:
                        literals.append(raw)
                    out.append(("\n" * raw.count("\n") or " ") if strip_strings else raw)
                    pos = end
                    continue

            # Only an entire, unqualified s!, m! or f! introduces interpolation.
            if unqualified and token in ("s!", "m!", "f!") and source.startswith('"', match.end()):
                out.append(token[0] if strip_strings else token + '"')
                spend(3)
                parts, pos = lex_interp_body(match.end() + 1, depth=depth)
                out.extend(parts)
                continue

            # Regular double-quoted string literal "..." (or unknown ident!"...")
            if ch == '"':
                if interpolate_plain_strings and strip_strings:
                    spend(1)
                    parts, pos = lex_interp_body(pos + 1, depth=depth)
                    out.extend(parts)
                    continue
                start = pos
                has_unescaped_brace = False
                pos += 1
                closed = False
                while pos < n:
                    sc = source[pos]
                    if sc == "\\":
                        if pos + 1 >= n:
                            spend(n - start)
                            raise YukonCommitGolfError("unterminated Lean string literal")
                        pos += 2
                    elif sc == "{":
                        if depth and nested_braces is not None and not nested_braces:
                            # A failed plain reading may itself hide a nested quote.
                            nested_braces.append(start)
                        has_unescaped_brace = True
                        pos += 1
                    elif sc == '"':
                        pos += 1
                        closed = True
                        break
                    else:
                        pos += 1
                spend(pos - start)
                if not closed:
                    raise YukonCommitGolfError("unterminated Lean string literal")
                if has_unescaped_brace and not depth and record_brace_strings is not None:
                    record_brace_strings[start] = pos
                raw = source[start:pos]
                if literals is not None:
                    literals.append(raw)
                out.append(("\n" * raw.count("\n") or " ") if strip_strings else raw)
                continue

            # Character literal 'a', '\'', '"', '\n', '\x41', '\u0041'
            if ch == "'":
                cm = _LEAN_CHAR_LIT_RE.match(source, pos)
                if cm is not None:
                    # An unlisted primed operator can consume the opening
                    # quote, changing the reading of all following literals.
                    # Lean normalizes CRLF before tokenization.
                    if cm.group() in ("'\n'", "'\r\n'") or (
                        pos != comment_end and not prev.isspace() and prev not in "([{,;!?"
                    ):
                        raise _FatalLexError("ambiguous Lean character literal")
                    spend(cm.end() - pos)
                    out.append(" " if strip_strings else cm.group(0))
                    pos = cm.end()
                    continue

            spend(len(token))
            out.append(token)
            pos = match.end()

        if stop_on_close_brace:
            raise YukonCommitGolfError("unclosed Lean string interpolation")
        return out, pos

    if single_interp_quote_pos is not None:
        spend(1)
        return lex_interp_body(single_interp_quote_pos + 1, depth=0)
    return lex_segment(start_pos, stop_on_close_brace=False, depth=0, out_buf=partial_out)


def _check_brace_readings(
    source: str,
    check: Callable[[str], bool],
    *,
    speculate: bool,
    literals: list[str] | None = None,
) -> None:
    """Check plain code, interpolations and continuations under one tokenization.

    A live forbidden token rejected by 0801e14 must stay rejected, including
    when only an interpolation reading exposes it. Each lexer gets independent
    join offsets and a linear budget; neither may override the other's veto.
    The current lexer also collects ``literals``; without it, use the frozen one.
    """
    lex = _base_lex if literals is None else partial(_lex_lean_core, literals=literals)
    brace_starts: dict[int, int] = {}
    nested_braces: list[int] = []
    visited_top: dict[int, tuple[list[str], int]] = {}
    plain, _ = lex(
        source,
        record_brace_strings=brace_starts if speculate else None,
        nested_braces=nested_braces if speculate else None,
        visited_top=visited_top if speculate else None,
    )
    if not check("".join(plain)) or not (brace_starts or nested_braces):
        return

    budget = [max(len(source) * _SPECULATIVE_BUDGET_FACTOR, _SPECULATIVE_MIN_BUDGET)]
    last_close = source.rfind("}")
    queue = deque(brace_starts)
    while queue and not nested_braces:
        qpos = queue.popleft()
        if qpos > last_close:
            # No possible closing brace, so only the plain reading is viable.
            continue
        try:
            parts, after_pos = lex(
                source,
                nested_braces=nested_braces,
                budget=budget,
                single_interp_quote_pos=qpos,
            )
        except _FatalLexError:
            raise
        except YukonCommitGolfError:
            continue
        if not check("".join(parts)):
            return
        if after_pos == brace_starts[qpos]:
            # Both readings consume the same literal. The complete continuation
            # was already scanned; copying an overlap here wastes the budget.
            continue
        more: dict[int, int] = {}
        out = ["_ "]
        try:
            lex(
                source,
                record_brace_strings=more,
                nested_braces=nested_braces,
                visited_top=visited_top,
                budget=budget,
                start_pos=after_pos,
                partial_out=out,
            )
        except _FatalLexError:
            raise
        except YukonCommitGolfError:
            pass
        if not check("".join(out)):
            return
        for start, end in more.items():
            if start not in brace_starts:
                brace_starts[start] = end
                queue.append(start)

    if nested_braces:
        # Neither all-plain nor all-interpolated covers mixed nested readings.
        # Keep the latter for specific diagnostics only; never accept on it.
        try:
            diagnostic, _ = lex(source, interpolate_plain_strings=True)
        except YukonCommitGolfError:
            pass
        else:
            check("".join(diagnostic))
        raise YukonCommitGolfError("ambiguous nested Lean string interpolation")


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip nested Lean block comments, line comments, char literals, and string text."""
    if not _bounded_text(source, MAX_FILE_BYTES):
        raise YukonCommitGolfError("source exceeds limits")
    out, _ = _lex_lean_core(source, strip_strings=True)
    return "".join(out)


def _strip_lean_comments_only(source: str) -> str:
    out, _ = _lex_lean_core(source, strip_strings=False)
    return "".join(out)


def _collect_stripped_code_violations(code: str, *, label: str, violations: list[str]) -> None:
    def _add(msg: str) -> None:
        if msg not in violations:
            violations.append(msg)

    if "«" in code or "»" in code:
        _add(f"{label}: escaped guillemet identifiers forbidden")
    bad_opt = _BANNED_SET_OPTION_RE.search(code)
    if bad_opt is not None:
        _add(f"{label}: disallowed option {bad_opt.group(0)}")
    bad_decide = _BANNED_DECIDE_NATIVE_RE.search(code)
    if bad_decide is not None:
        _add(f"{label}: forbidden native decide '{bad_decide.group(0).strip()}'")
    if _BANNED_AXIOMS_DECL_RE.search(code) is not None:
        _add(f"{label}: forbidden Lean cheat token 'axioms'")
    bad_init = _BANNED_INITIALIZE_DECL_RE.search(code)
    if bad_init is not None:
        tok = "builtin_initialize" if "builtin_initialize" in bad_init.group(0) else "initialize"
        _add(f"{label}: forbidden Lean cheat token '{tok}'")
    bad_tok = _BANNED_LEAN_TOKEN_RE.search(code)
    if bad_tok is not None:
        _add(f"{label}: forbidden Lean cheat token '{bad_tok.group(0)}'")


def scan_lean_source(
    source: str,
    *,
    local_modules: frozenset[str] = frozenset(),
    label: str = "Solution.lean",
    allow_any_local_candidate: bool = False,
) -> tuple[str, ...]:
    """Return anti-Goodhart violation strings for a Lean 4 source file (empty = clean).

    Defense-in-depth static pre-check; upstream ``comparator`` + ``#print axioms``
    is the authoritative Lean kernel soundness gate.
    """
    violations: list[str] = []
    if not _bounded_text(source, MAX_FILE_BYTES):
        return (f"{label}: source exceeds limits",)
    if "\x00" in source:
        return (f"{label}: NUL byte forbidden",)
    # Never skip normal lexing or header checks. Only alternate string readings
    # are unnecessary when none of the possible forbidden substrings occurs.
    speculate = "{" in source and _SPECULATIVE_MARKER_RE.search(source) is not None
    try:
        no_comments = _strip_lean_comments_only(source)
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

    literals: list[str] = []
    custom_syntax = False

    def check(code: str) -> bool:
        nonlocal custom_syntax
        custom_syntax = custom_syntax or _CUSTOM_SYNTAX_RE.search(code) is not None
        _collect_stripped_code_violations(code, label=label, violations=violations)
        return not violations

    try:
        _check_brace_readings(source, check, speculate=speculate, literals=literals)
        if not violations:
            _check_brace_readings(source, check, speculate=speculate)
        if not violations and custom_syntax and _has_unsafe_atom(literals):
            raise YukonCommitGolfError("ambiguous custom Lean syntax token")
    except YukonCommitGolfError as exc:
        violations.append(f"{label}: {exc}")
    return tuple(violations)


def validate_axioms_used(axioms: Iterable[object]) -> tuple[str, ...]:
    """Fail closed if any axiom outside {propext, Classical.choice, Quot.sound} appears."""
    normalized: list[str] = []
    for raw in axioms:
        if len(normalized) >= 4096:
            raise YukonCommitGolfError("too many axioms")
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
    if type(min_security_bits) is not int or not MIN_SECURITY_BITS <= min_security_bits <= 65536:
        raise YukonCommitGolfError(
            f"min_security_bits must be an int in [{MIN_SECURITY_BITS}, 65536]"
        )
    code = strip_lean_comments_and_strings(parameters_source)

    def extract_nat(name: str) -> int:
        matches = re.findall(rf"(?m)^def\s+{re.escape(name)}\s*:\s*Nat\s*:=\s*([0-9]+)\s*$", code)
        if len(matches) != 1:
            raise YukonCommitGolfError(f"Parameters.lean missing unique definition for {name}")
        if len(matches[0]) > 9 or int(matches[0]) > 65536:
            raise YukonCommitGolfError(f"{name} exceeds limit")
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


@dataclass(frozen=True)
class _ParsedHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    entries: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _ParsedFileDiff:
    path: str
    is_new_file: bool
    is_deleted: bool
    hunks: tuple[_ParsedHunk, ...]


def _parse_unified_diff_files(patch_diff: str) -> tuple[_ParsedFileDiff, ...]:
    """Parse a PatchGuard-validated unified diff strictly using hunk header line counts.

    Never mistakes deleted ``-- comment`` (``--- comment``) or added ``++ ...``
    (``+++ ...``) lines inside a hunk body for file headers.
    """
    lines = patch_diff.removesuffix("\n").split("\n")
    parsed_files: list[_ParsedFileDiff] = []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].startswith("diff --git "):
            i += 1
            while i < n and not lines[i].startswith("--- "):
                i += 1
        if i + 1 >= n or not lines[i].startswith("--- ") or not lines[i + 1].startswith("+++ "):
            raise YukonCommitGolfError("malformed unified diff file headers")
        old_hdr = lines[i]
        new_hdr = lines[i + 1]
        i += 2
        is_new_file = old_hdr == "--- /dev/null"
        is_deleted = new_hdr == "+++ /dev/null"
        path = old_hdr[4:].removeprefix("a/") if is_deleted else new_hdr[4:].removeprefix("b/")
        hunks: list[_ParsedHunk] = []
        while i < n and lines[i].startswith("@@ "):
            old_start, old_count, new_start, new_count = parse_hunk_header(lines[i])
            i += 1
            left, right = old_count, new_count
            entries: list[tuple[str, str]] = []
            while left or right:
                if i >= n or not lines[i]:
                    raise YukonCommitGolfError("truncated unified diff hunk")
                raw_line = lines[i]
                i += 1
                tag = raw_line[0]
                if tag not in " +-":
                    raise YukonCommitGolfError("invalid hunk body line")
                entries.append((tag, raw_line[1:]))
                left -= tag != "+"
                right -= tag != "-"
                if min(left, right) < 0:
                    raise YukonCommitGolfError("unified diff hunk line count mismatch")
                if i < n and lines[i] == r"\ No newline at end of file":
                    i += 1
            hunks.append(_ParsedHunk(old_start, old_count, new_start, new_count, tuple(entries)))
        parsed_files.append(_ParsedFileDiff(path, is_new_file, is_deleted, tuple(hunks)))
    return tuple(parsed_files)


def _apply_hunks_to_text(base_text: str, hunks: Sequence[_ParsedHunk]) -> str:
    """Reconstruct full post-patch file text by applying parsed unified-diff hunks."""
    base_lines = [] if not base_text else base_text.removesuffix("\n").split("\n")
    out_lines: list[str] = []
    cursor = 0
    for hunk in hunks:
        target_idx = hunk.old_start if hunk.old_count == 0 else hunk.old_start - 1
        if target_idx < cursor or target_idx > len(base_lines):
            raise YukonCommitGolfError("patch hunk line range out of bounds")
        out_lines.extend(base_lines[cursor:target_idx])
        cursor = target_idx
        for tag, payload in hunk.entries:
            if tag == " ":
                if cursor >= len(base_lines) or base_lines[cursor] != payload:
                    raise YukonCommitGolfError("patch hunk context mismatch")
                out_lines.append(payload)
                cursor += 1
            elif tag == "-":
                if cursor >= len(base_lines) or base_lines[cursor] != payload:
                    raise YukonCommitGolfError("patch hunk deletion mismatch")
                cursor += 1
            elif tag == "+":
                out_lines.append(payload)
    out_lines.extend(base_lines[cursor:])
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def validate_candidate_patch(
    patch_diff: str,
    *,
    track_name: str = DEFAULT_TRACK,
    max_bytes: int = 1_048_576,
    base_files: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> CandidatePatchValidation:
    """Enforce PatchGuard path confinement, build-script blocking, and Lean anti-Goodhart rules.

    When ``base_files`` or ``repo_root`` supplies pre-patch contents for a modified
    ``.lean`` file, hunks are applied to reconstruct and scan the complete post-patch
    Lean source (preventing false positives on edits inside existing block comments).
    Otherwise, added lines are extracted with strict hunk-count tracking.
    """
    if (
        type(max_bytes) is not int
        or not 1 <= max_bytes <= MAX_FILE_BYTES
        or not _bounded_text(patch_diff, max_bytes)
    ):
        return CandidatePatchValidation(
            ok=False, touched_paths=(), reason="invalid or oversized patch"
        )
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
        if repo_root is not None:
            target = repo_root / touched
            if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
                return CandidatePatchValidation(
                    ok=False, touched_paths=guard.touched_paths, reason="symlink in patch target"
                )
        try:
            validate_submission_relative_path(touched, track_name=track_name)
        except YukonCommitGolfError as exc:
            return CandidatePatchValidation(
                ok=False, touched_paths=guard.touched_paths, reason=str(exc)
            )

    try:
        parsed_files = _parse_unified_diff_files(patch_diff)
    except YukonCommitGolfError as exc:
        return CandidatePatchValidation(
            ok=False, touched_paths=guard.touched_paths, reason=str(exc)
        )

    if len(parsed_files) > MAX_FILES:
        return CandidatePatchValidation(
            ok=False, touched_paths=guard.touched_paths, reason="too many files"
        )
    remaining = MAX_SUBMISSION_BYTES
    for file_diff in parsed_files:
        if file_diff.is_deleted or not file_diff.path.endswith(".lean"):
            continue
        lean_path = file_diff.path
        base_text: str | None = None
        if file_diff.is_new_file:
            base_text = ""
        elif base_files is not None and lean_path in base_files:
            base_text = base_files[lean_path]
        elif repo_root is not None:
            candidate_path = repo_root / lean_path
            try:
                raw = _read_regular_file(
                    candidate_path,
                    root=repo_root,
                    label=lean_path,
                    max_bytes=MAX_FILE_BYTES,
                )
                base_text = raw.decode("utf-8")
            except (YukonCommitGolfError, UnicodeDecodeError, OSError) as exc:
                return CandidatePatchValidation(
                    ok=False, touched_paths=guard.touched_paths, reason=str(exc)
                )

        elif base_files is not None:
            return CandidatePatchValidation(
                ok=False, touched_paths=guard.touched_paths, reason=f"missing base: {lean_path}"
            )
        if base_text is not None:
            if not _bounded_text(base_text, min(remaining, MAX_FILE_BYTES)):
                return CandidatePatchValidation(
                    ok=False, touched_paths=guard.touched_paths, reason="base exceeds limits"
                )
            remaining -= len(base_text.encode())
            try:
                text_to_scan = _apply_hunks_to_text(base_text, file_diff.hunks)
            except YukonCommitGolfError as exc:
                return CandidatePatchValidation(
                    ok=False,
                    touched_paths=guard.touched_paths,
                    reason=f"{lean_path}: {exc}",
                )
        else:
            added_lines = [
                payload for hunk in file_diff.hunks for tag, payload in hunk.entries if tag == "+"
            ]
            if not added_lines:
                continue
            text_to_scan = "\n".join(added_lines) + "\n"

        issues = scan_lean_source(
            text_to_scan,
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

    entries = _entries(submission_dir, MAX_FILES)

    total_bytes = 0
    lean_files: list[Path] = []
    for entry in entries:
        rel = entry.relative_to(submission_dir)
        try:
            est = entry.lstat()
        except OSError as exc:
            raise YukonCommitGolfError(f"cannot inspect {rel}") from exc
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
        if est.st_nlink != 1:
            raise YukonCommitGolfError(f"{rel}: hardlink forbidden")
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
    if type(min_security_bits) is not int or not MIN_SECURITY_BITS <= min_security_bits <= 65536:
        raise YukonCommitGolfError(
            f"min_security_bits must be an int in [{MIN_SECURITY_BITS}, 65536]"
        )
    if (
        type(observed_binding_bits) is not int
        or not min_security_bits <= observed_binding_bits <= 65536
    ):
        raise YukonCommitGolfError(
            f"binding security bits ({observed_binding_bits}) outside [{min_security_bits}, 65536]"
        )
    if (
        type(observed_hiding_bits) is not int
        or not min_security_bits <= observed_hiding_bits <= 65536
    ):
        raise YukonCommitGolfError(
            f"hiding security bits ({observed_hiding_bits}) outside [{min_security_bits}, 65536]"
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
            if type(val) is not int or not min_security_bits <= val <= 65536:
                raise YukonCommitGolfError(
                    f"score.json metrics.{sec_key} outside [{min_security_bits}, 65536]"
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
    if any(parent.is_symlink() for parent in pack_dir.parents) or pack_dir.is_symlink():
        raise YukonCommitGolfError("symlink in pack directory path")
    if not pack_dir.is_dir():
        raise YukonCommitGolfError(f"pack directory is not a regular directory: {pack_dir}")
    if (pack_dir / "problem.json").exists():
        raise YukonCommitGolfError(
            "pinned pack 'yukon-commit-golf' must not include a self-attesting sibling problem.json"
        )
    if lock_path != pack_dir / "lock.json":
        raise YukonCommitGolfError("wrong lock path")
    observed_lock = load_yukon_commit_golf_lock(lock_path)
    expected_lock = build_yukon_commit_golf_lock()
    if observed_lock != expected_lock:
        raise YukonCommitGolfError("yukon-commit-golf lock.json mismatch")

    observed_files: dict[str, str] = {}
    for entry in _entries(pack_dir, len(expected_lock.file_sha256) + 1):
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
