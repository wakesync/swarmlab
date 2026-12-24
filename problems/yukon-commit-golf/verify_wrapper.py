#!/usr/bin/env python3
"""Deterministic offline verifier wrapper for eigenlabs/commit-golf (Layr-Labs/commit.golf).

Stdlib-only so it runs directly inside a jailed Firecracker Witness guest without
requiring SwarmLab to be installed inside the guest rootfs.

Responsibilities (fail-closed):
1. Verify frozen contract invariants before running candidate code:
   - CommitGolf/Parameters.lean keeps BINDING_SECURITY_BITS >= 120,
     HIDING_SECURITY_BITS >= 120, BATCH == 128, LEAF_SIZE == 2048,
     LOG_LENGTH == 24, COMPRESSION_CYCLES == 8, and canonical base widths/costs.
   - verifier/comparator.json permits only {propext, Classical.choice, Quot.sound}
     and checks CommitGolf.Challenge.certificate + submission_matches_artifact.
2. Pre-check the candidate submission directory (<repo>/<submission_dir>):
   - Reject symlinks, special files, build scripts, and any file outside the
     strict upstream allowlist (Solution.lean, claim.json, programs.json,
     README.md, CommitGolfCandidate/**/*.lean).
   - Scan every Lean file (with nested comment stripping) to reject sorry, admit,
     custom axioms, unsafe/extern/native_decide/trustCompiler/skipKernelTC cheats,
     alternate module headers, and disallowed imports.
   - Validate claim.json arithmetic and compute programs.json SHA-256.
3. Run upstream `python3 scripts/run.py --track <track>` (or `--score-only` in
   offline audit/unit-test mode) with clean offline environment.
4. Strictly parse and cross-check upstream stdout report + <score_path> JSON,
   enforce zero custom axioms and >= 120-bit security, and emit ONE canonical
   single-line JSON object to stdout:
     {"score": <float>, "ok": true, "direction": "minimize", ...}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast

MAX_SCORE = (1 << 53) - 1
MAX_SCORE_JSON_BYTES = 64 * 1024
MAX_STDOUT_BYTES = 4 * 1024 * 1024
MAX_FILES = 1000
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_CLAIM_BYTES = 512
MIN_REQUIRED_SECURITY_BITS = 120

PERMITTED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
ALLOWED_LIBRARIES = (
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
ALLOWED_CONTRACT_MODULES = frozenset(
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
ALLOWED_TOP_LEVEL_FILES = frozenset({"Solution.lean", "claim.json", "programs.json", "README.md"})
MODULE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$")
MODULE_PART_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

BANNED_LEAN_TOKEN_RE = re.compile(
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
BANNED_AXIOMS_DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|local|scoped|noncomputable)\s+)*axioms\b"
)
BANNED_SET_OPTION_RE = re.compile(
    r"(?<![A-Za-z0-9_'])set_option\s+(?:debug\.skipKernelTC|skipKernelTC|trustCompiler)\b"
)
ALTERNATE_HEADER_RE = re.compile(r"^(?:prelude|module|public|private|meta)\b")
_LEAN_TOKEN_RE = re.compile(r'/-|-/|--[^\n]*|"(?:\\.|[^"\\])*"|"')
_LEAN_COMMENT_RE = re.compile(r"/-|-/|--[^\n]*")
_BLOCK_EDGE_RE = re.compile(r"/-|-/")


class TrackConfig(TypedDict):
    submission: str
    score_path: str
    pareto: bool
    permutation_cycles: int
    compression_input_bytes: int


# Track table pinned to Layr-Labs/commit.golf verifier/tracks.py.
TRACKS: dict[str, TrackConfig] = {
    "product": {
        "submission": "submission",
        "score_path": "scripts/score.json",
        "pareto": False,
        "permutation_cycles": 8,
        "compression_input_bytes": 64,
    },
    "pareto": {
        "submission": "submission-pareto",
        "score_path": "scripts/pareto/score.json",
        "pareto": True,
        "permutation_cycles": 8,
        "compression_input_bytes": 64,
    },
    "commit-golf-64-32-product": {
        "submission": "submission-commit-golf-64-32-product",
        "score_path": "scripts/commit-golf-64-32-product/score.json",
        "pareto": False,
        "permutation_cycles": 30,
        "compression_input_bytes": 64,
    },
    "commit-golf-64-32-pareto": {
        "submission": "submission-commit-golf-64-32-pareto",
        "score_path": "scripts/commit-golf-64-32-pareto/score.json",
        "pareto": True,
        "permutation_cycles": 30,
        "compression_input_bytes": 64,
    },
    "commit-golf-96-32-product": {
        "submission": "submission-commit-golf-96-32-product",
        "score_path": "scripts/commit-golf-96-32-product/score.json",
        "pareto": False,
        "permutation_cycles": 30,
        "compression_input_bytes": 96,
    },
    "commit-golf-96-32-pareto": {
        "submission": "submission-commit-golf-96-32-pareto",
        "score_path": "scripts/commit-golf-96-32-pareto/score.json",
        "pareto": True,
        "permutation_cycles": 30,
        "compression_input_bytes": 96,
    },
}


class VerificationError(ValueError):
    """Fail-closed validation error."""


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise VerificationError("duplicate JSON key")
    return result


def _parse_json_object(raw: bytes, *, label: str, max_bytes: int) -> dict[str, object]:
    if len(raw) > max_bytes:
        raise VerificationError(f"{label} exceeds {max_bytes} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError(f"{label} is not valid UTF-8") from exc
    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(
                VerificationError(f"non-finite JSON constant {c} in {label}")
            ),
        )
    except VerificationError:
        raise
    except (ValueError, RecursionError) as exc:
        raise VerificationError(f"malformed JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise VerificationError(f"{label} must be a JSON object")
    return cast(dict[str, object], parsed)


def _read_regular_file(path: Path, *, root: Path, label: str, max_bytes: int) -> bytes:
    try:
        st = path.lstat()
    except OSError as exc:
        raise VerificationError(f"missing {label}: {path.name}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise VerificationError(f"{label} must be a regular non-symlink file")
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise VerificationError(f"{label} escapes repository root")
    if st.st_size > max_bytes:
        raise VerificationError(f"{label} exceeds {max_bytes} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise VerificationError(f"{label} changed to non-regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            data = stream.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise VerificationError(f"{label} exceeds {max_bytes} bytes")
    return data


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
                raise VerificationError("unmatched Lean block comment close")
            elif tok.startswith("--"):
                out.append(" ")
            elif tok == '"':
                raise VerificationError("unterminated Lean string literal")
            else:
                out.append("\n" * tok.count("\n") or " ")
            pos = end
        else:
            match = _BLOCK_EDGE_RE.search(source, pos)
            if match is None:
                raise VerificationError("unclosed Lean block comment")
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
        raise VerificationError("unclosed Lean block comment")
    return "".join(out)


def _strip_lean_comments_only(source: str) -> str:
    """Strip Lean comments while preserving string tokens (for header/import checks)."""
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
                raise VerificationError("unmatched Lean block comment close")
            else:
                out.append(" ")
            pos = end
        else:
            match = _BLOCK_EDGE_RE.search(source, pos)
            if match is None:
                raise VerificationError("unclosed Lean block comment")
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
        raise VerificationError("unclosed Lean block comment")
    return "".join(out)


def scan_lean_source(source: str, *, local_modules: set[str], label: str) -> None:
    """Validate Lean source for anti-Goodhart cheats and disallowed imports."""
    if "\x00" in source:
        raise VerificationError(f"{label}: NUL byte forbidden")
    no_comments = _strip_lean_comments_only(source)
    for line in no_comments.lstrip("\ufeff").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if ALTERNATE_HEADER_RE.match(stripped):
            raise VerificationError(f"{label}: alternate module header forbidden")
        if stripped.startswith("import"):
            parts = stripped.split()
            if len(parts) != 2 or not MODULE_IDENT_RE.fullmatch(parts[1]):
                raise VerificationError(f"{label}: malformed import statement")
            mod = parts[1]
            if (
                mod not in ALLOWED_CONTRACT_MODULES
                and mod not in local_modules
                and not any(mod == lib or mod.startswith(lib + ".") for lib in ALLOWED_LIBRARIES)
            ):
                raise VerificationError(f"{label}: disallowed import {mod}")
            continue
        break

    code = strip_lean_comments_and_strings(source)
    if "«" in code or "»" in code:
        raise VerificationError(f"{label}: escaped guillemet identifiers forbidden")
    bad_opt = BANNED_SET_OPTION_RE.search(code)
    if bad_opt is not None:
        raise VerificationError(f"{label}: disallowed option {bad_opt.group(0)}")
    if BANNED_AXIOMS_DECL_RE.search(code) is not None:
        raise VerificationError(f"{label}: forbidden Lean cheat token 'axioms'")
    bad_tok = BANNED_LEAN_TOKEN_RE.search(code)
    if bad_tok is not None:
        raise VerificationError(f"{label}: forbidden Lean cheat token '{bad_tok.group(0)}'")


def check_contract_parameters(repo: Path, *, min_security_bits: int) -> tuple[int, int]:
    """Check CommitGolf/Parameters.lean security bits and canonical parameters."""
    if min_security_bits < MIN_REQUIRED_SECURITY_BITS:
        raise VerificationError(f"min_security_bits must be >= {MIN_REQUIRED_SECURITY_BITS}")
    params_path = repo / "CommitGolf" / "Parameters.lean"
    raw = _read_regular_file(
        params_path, root=repo, label="CommitGolf/Parameters.lean", max_bytes=256 * 1024
    )
    code = strip_lean_comments_and_strings(raw.decode("utf-8"))

    def extract_nat(name: str) -> int:
        matches = re.findall(rf"(?m)^def\s+{re.escape(name)}\s*:\s*Nat\s*:=\s*([0-9]+)\s*$", code)
        if len(matches) != 1:
            raise VerificationError(f"CommitGolf/Parameters.lean missing unique {name}")
        return int(matches[0])

    binding_bits = extract_nat("BINDING_SECURITY_BITS")
    hiding_bits = extract_nat("HIDING_SECURITY_BITS")
    if binding_bits < min_security_bits:
        raise VerificationError(
            f"BINDING_SECURITY_BITS={binding_bits} below required {min_security_bits}"
        )
    if hiding_bits < min_security_bits:
        raise VerificationError(
            f"HIDING_SECURITY_BITS={hiding_bits} below required {min_security_bits}"
        )
    if extract_nat("BATCH") != 128:
        raise VerificationError("CommitGolf/Parameters.lean BATCH must equal 128")
    if extract_nat("LEAF_SIZE") != 2048:
        raise VerificationError("CommitGolf/Parameters.lean LEAF_SIZE must equal 2048")
    if extract_nat("LOG_LENGTH") != 24:
        raise VerificationError("CommitGolf/Parameters.lean LOG_LENGTH must equal 24")
    if extract_nat("COMPRESSION_CYCLES") != 8:
        raise VerificationError("CommitGolf/Parameters.lean COMPRESSION_CYCLES must equal 8")
    if extract_nat("PERMUTATION_CYCLES") != 8:
        raise VerificationError("CommitGolf/Parameters.lean base PERMUTATION_CYCLES must equal 8")
    if extract_nat("COMPRESSION_INPUT_LENGTH") != 512:
        raise VerificationError(
            "CommitGolf/Parameters.lean base COMPRESSION_INPUT_LENGTH must equal 512"
        )
    return binding_bits, hiding_bits


def check_comparator_config(repo: Path) -> None:
    """Check verifier/comparator.json enforces standard axioms and challenge theorems."""
    comp_path = repo / "verifier" / "comparator.json"
    raw = _read_regular_file(
        comp_path, root=repo, label="verifier/comparator.json", max_bytes=16 * 1024
    )
    cfg = _parse_json_object(raw, label="verifier/comparator.json", max_bytes=16 * 1024)
    if cfg.get("challenge_module") != "CommitGolf.Challenge":
        raise VerificationError("comparator.json challenge_module mismatch")
    if cfg.get("solution_module") != "Solution":
        raise VerificationError("comparator.json solution_module mismatch")
    theorems_obj = cfg.get("theorem_names")
    required_theorems = {
        "CommitGolf.Challenge.certificate",
        "CommitGolf.Challenge.submission_matches_artifact",
    }
    if not isinstance(theorems_obj, list):
        raise VerificationError("comparator.json theorem_names tampered")
    theorems_list = cast(list[object], theorems_obj)
    if (
        any(not isinstance(t, str) for t in theorems_list)
        or set(cast(list[str], theorems_list)) != required_theorems
    ):
        raise VerificationError("comparator.json theorem_names tampered")
    axioms_obj = cfg.get("permitted_axioms")
    if not isinstance(axioms_obj, list):
        raise VerificationError("comparator.json permits disallowed axioms")
    axioms_list = cast(list[object], axioms_obj)
    if not axioms_list or any(
        not isinstance(ax, str) or ax not in PERMITTED_AXIOMS for ax in axioms_list
    ):
        raise VerificationError("comparator.json permits disallowed axioms")


def check_submission_tree(repo: Path, submission_rel: str) -> tuple[dict[str, int], str]:
    """Validate submission tree confinement, claim.json, programs.json digest, and Lean code."""
    sub_dir = repo / submission_rel
    try:
        st = sub_dir.lstat()
    except OSError as exc:
        raise VerificationError(f"missing submission directory {submission_rel}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise VerificationError(f"{submission_rel} must be a regular directory")
    if not sub_dir.resolve().is_relative_to(repo.resolve()):
        raise VerificationError(f"{submission_rel} escapes repository root")

    entries = sorted(sub_dir.rglob("*"))
    if len(entries) > MAX_FILES:
        raise VerificationError(f"{submission_rel} exceeds {MAX_FILES} entries")

    total_bytes = 0
    lean_files: list[Path] = []
    for entry in entries:
        rel = entry.relative_to(sub_dir)
        est = entry.lstat()
        if stat.S_ISLNK(est.st_mode):
            raise VerificationError(f"{submission_rel}/{rel.as_posix()}: symlink forbidden")
        if stat.S_ISDIR(est.st_mode):
            if rel.parts[0] != "CommitGolfCandidate":
                raise VerificationError(
                    f"{submission_rel}/{rel.as_posix()}: only CommitGolfCandidate/ dirs allowed"
                )
            if not all(MODULE_PART_RE.fullmatch(part) for part in rel.parts):
                raise VerificationError(
                    f"{submission_rel}/{rel.as_posix()}: invalid module directory name"
                )
            continue
        if not stat.S_ISREG(est.st_mode):
            raise VerificationError(f"{submission_rel}/{rel.as_posix()}: special file forbidden")
        rel_posix = rel.as_posix()
        is_allowed_lean = (
            rel.parts[0] == "CommitGolfCandidate"
            and entry.suffix == ".lean"
            and all(MODULE_PART_RE.fullmatch(part) for part in rel.with_suffix("").parts)
        )
        if rel_posix not in ALLOWED_TOP_LEVEL_FILES and not is_allowed_lean:
            raise VerificationError(f"{submission_rel}/{rel_posix}: disallowed file in submission")
        if est.st_size > MAX_FILE_BYTES:
            raise VerificationError(f"{submission_rel}/{rel_posix}: file exceeds 8 MiB")
        total_bytes += est.st_size
        if total_bytes > MAX_TOTAL_BYTES:
            raise VerificationError(f"{submission_rel}: submission exceeds 32 MiB")
        if entry.suffix == ".lean":
            lean_files.append(entry)

    if not (sub_dir / "Solution.lean").is_file():
        raise VerificationError(f"{submission_rel}/Solution.lean is required")

    claim_raw = _read_regular_file(
        sub_dir / "claim.json",
        root=sub_dir,
        label=f"{submission_rel}/claim.json",
        max_bytes=MAX_CLAIM_BYTES,
    )
    claim = _parse_json_object(
        claim_raw, label=f"{submission_rel}/claim.json", max_bytes=MAX_CLAIM_BYTES
    )
    claim_keys = ("proofBytes", "commitCycles", "openingCycles")
    if set(claim.keys()) != set(claim_keys):
        raise VerificationError("claim.json must contain proofBytes, commitCycles, openingCycles")
    claim_ints: dict[str, int] = {}
    for key in claim_keys:
        val = claim[key]
        if type(val) is not int or val < 0 or val > MAX_SCORE:
            raise VerificationError(f"invalid claim.{key}")
        claim_ints[key] = val
    prover_cycles = claim_ints["commitCycles"] + claim_ints["openingCycles"]
    if claim_ints["proofBytes"] <= 0 or prover_cycles <= 0:
        raise VerificationError("claim proofBytes and proverCycles must be positive")
    if prover_cycles > MAX_SCORE or prover_cycles * claim_ints["proofBytes"] > MAX_SCORE:
        raise VerificationError("claim product exceeds 2^53 - 1")

    programs_raw = _read_regular_file(
        sub_dir / "programs.json",
        root=sub_dir,
        label=f"{submission_rel}/programs.json",
        max_bytes=MAX_FILE_BYTES,
    )
    artifact_digest = hashlib.sha256(programs_raw).hexdigest()

    local_modules = {
        ".".join(path.relative_to(sub_dir).with_suffix("").parts) for path in lean_files
    }
    for path in lean_files:
        raw_lean = _read_regular_file(
            path,
            root=sub_dir,
            label=f"{submission_rel}/{path.relative_to(sub_dir).as_posix()}",
            max_bytes=MAX_FILE_BYTES,
        )
        try:
            text = raw_lean.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise VerificationError(
                f"{submission_rel}/{path.relative_to(sub_dir).as_posix()}: invalid UTF-8"
            ) from exc
        scan_lean_source(
            text,
            local_modules=local_modules,
            label=f"{submission_rel}/{path.relative_to(sub_dir).as_posix()}",
        )

    return claim_ints, artifact_digest


def validate_axioms(axioms: object) -> None:
    if not isinstance(axioms, list):
        raise VerificationError("axioms field must be a list of strings")
    items = cast(list[object], axioms)
    for item in items:
        if not isinstance(item, str) or item not in PERMITTED_AXIOMS:
            raise VerificationError(f"disallowed axiom reported: {item!r}")


def _require_nonneg_int(mapping: dict[str, object], key: str) -> int:
    val = mapping.get(key)
    if type(val) is not int or val < 0 or val > MAX_SCORE:
        raise VerificationError(f"score.json invalid integer metrics.{key}")
    return val


def validate_score_payload(
    payload: dict[str, object],
    *,
    track_name: str,
    expected_artifact_digest: str | None,
    expected_contract_commit: str | None,
    binding_bits: int,
    hiding_bits: int,
    min_security_bits: int,
    upstream_report: dict[str, object] | None = None,
) -> dict[str, object]:
    track = TRACKS[track_name]
    metrics_obj = payload.get("metrics")
    if not isinstance(metrics_obj, dict):
        raise VerificationError("score.json missing metrics object")
    metrics = cast(dict[str, object], metrics_obj)
    if metrics.get("verified") is not True:
        raise VerificationError("score.json metrics.verified is not true")

    reported_track = metrics.get("track")
    if reported_track is not None and reported_track != track_name:
        raise VerificationError(
            f"score.json track mismatch: expected {track_name}, got {reported_track}"
        )

    perm_val = metrics.get("permutationCycles")
    if type(perm_val) is not int or perm_val != track["permutation_cycles"]:
        raise VerificationError("score.json permutationCycles mismatch")
    comp_val = metrics.get("compressionInputBytes")
    if type(comp_val) is not int or comp_val != track["compression_input_bytes"]:
        raise VerificationError("score.json compressionInputBytes mismatch")

    proof_bytes = _require_nonneg_int(metrics, "proofBytes")
    commit_cycles = _require_nonneg_int(metrics, "commitCycles")
    opening_cycles = _require_nonneg_int(metrics, "openingCycles")
    prover_cycles = _require_nonneg_int(metrics, "proverCycles")
    if proof_bytes <= 0 or prover_cycles <= 0:
        raise VerificationError("score.json proofBytes and proverCycles must be positive")
    if commit_cycles + opening_cycles != prover_cycles:
        raise VerificationError("score.json proverCycles != commitCycles + openingCycles")
    product_score = prover_cycles * proof_bytes
    if product_score > MAX_SCORE:
        raise VerificationError("score.json product exceeds 2^53 - 1")

    if track["pareto"]:
        if payload.get("valid") is not True:
            raise VerificationError("pareto score.json valid must be true")
        scores_obj = payload.get("scores")
        if not isinstance(scores_obj, list):
            raise VerificationError("pareto score.json scores mismatch")
        scores = cast(list[object], scores_obj)
        if (
            len(scores) != 2
            or type(scores[0]) is not int
            or type(scores[1]) is not int
            or scores[0] != prover_cycles
            or scores[1] != proof_bytes
        ):
            raise VerificationError("pareto score.json scores mismatch")
    else:
        raw_score = payload.get("score")
        if type(raw_score) is not int or raw_score != product_score:
            raise VerificationError("scalar score.json score != proverCycles * proofBytes")

    contract_commit = metrics.get("contractCommit")
    if not isinstance(contract_commit, str) or not HEX40_RE.fullmatch(contract_commit):
        raise VerificationError("score.json invalid contractCommit")
    if expected_contract_commit is not None and contract_commit != expected_contract_commit:
        raise VerificationError("score.json contractCommit mismatch")

    artifact_digest = metrics.get("artifactDigest")
    if not isinstance(artifact_digest, str) or not HEX64_RE.fullmatch(artifact_digest):
        raise VerificationError("score.json invalid artifactDigest")
    if expected_artifact_digest is not None and artifact_digest != expected_artifact_digest:
        raise VerificationError("score.json artifactDigest mismatch")

    for sec_key, observed in (
        ("bindingSecurityBits", binding_bits),
        ("hidingSecurityBits", hiding_bits),
    ):
        if observed < min_security_bits:
            raise VerificationError(f"{sec_key} below {min_security_bits}")
        if sec_key in metrics:
            mval = metrics[sec_key]
            if type(mval) is not int or mval < min_security_bits:
                raise VerificationError(f"metrics.{sec_key} below {min_security_bits}")

    if "axioms" in metrics:
        validate_axioms(metrics["axioms"])

    if upstream_report is not None:
        if upstream_report.get("status") != "verified":
            raise VerificationError("upstream verifier status is not verified")
        if upstream_report.get("track") != track_name:
            raise VerificationError("upstream verifier track mismatch")
        up_score = upstream_report.get("score")
        if type(up_score) is not int or up_score != product_score:
            raise VerificationError("upstream verifier score disagrees with score.json")
        if upstream_report.get("artifact_digest") != artifact_digest:
            raise VerificationError("upstream verifier artifact_digest mismatch")
        if upstream_report.get("contract_commit") != contract_commit:
            raise VerificationError("upstream verifier contract_commit mismatch")
        if "axioms" in upstream_report:
            validate_axioms(upstream_report["axioms"])

    score_float = float(product_score)
    if not math.isfinite(score_float) or score_float <= 0.0:
        raise VerificationError("non-finite or non-positive score")

    return {
        "artifact_digest": artifact_digest,
        "binding_security_bits": binding_bits,
        "commit_cycles": commit_cycles,
        "compression_input_bytes": track["compression_input_bytes"],
        "contract_commit": contract_commit,
        "direction": "minimize",
        "hiding_security_bits": hiding_bits,
        "ok": True,
        "opening_cycles": opening_cycles,
        "permutation_cycles": track["permutation_cycles"],
        "proof_bytes": proof_bytes,
        "prover_cycles": prover_cycles,
        "score": score_float,
        "track": track_name,
    }


def _git_head(repo: Path) -> str | None:
    if not (repo / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if HEX40_RE.fullmatch(sha) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmLab verifier wrapper for commit.golf")
    parser.add_argument(
        "--track",
        choices=tuple(sorted(TRACKS)),
        default="commit-golf-64-32-pareto",
    )
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--min-security-bits", type=int, default=MIN_REQUIRED_SECURITY_BITS)
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Validate existing score.json + submission tree without invoking scripts/run.py",
    )
    args = parser.parse_args(argv)

    try:
        repo = args.repo.resolve()
        if not repo.is_dir():
            raise VerificationError("repository root is not a directory")
        if args.expected_commit is not None and not HEX40_RE.fullmatch(args.expected_commit):
            raise VerificationError("--expected-commit must be a 40-hex commit SHA")
        if args.min_security_bits < MIN_REQUIRED_SECURITY_BITS:
            raise VerificationError(f"--min-security-bits must be >= {MIN_REQUIRED_SECURITY_BITS}")

        binding_bits, hiding_bits = check_contract_parameters(
            repo, min_security_bits=args.min_security_bits
        )
        check_comparator_config(repo)
        track = TRACKS[args.track]
        _claim, artifact_digest = check_submission_tree(repo, track["submission"])

        expected_commit = args.expected_commit or _git_head(repo)
        upstream_report: dict[str, object] | None = None

        if not args.score_only:
            if sys.platform != "linux":
                raise VerificationError("official commit.golf verification requires Linux")
            clean_env = {
                key: val
                for key, val in os.environ.items()
                if key not in {"BENCHMARK_INSECURE_LOCAL", "GITHUB_TOKEN", "GH_TOKEN"}
            }
            clean_env["GIT_TERMINAL_PROMPT"] = "0"
            cmd = [sys.executable, "scripts/run.py", "--track", args.track]
            with subprocess.Popen(
                cmd,
                cwd=repo,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as proc:
                assert proc.stdout is not None and proc.stderr is not None
                stdout_raw = proc.stdout.read(MAX_STDOUT_BYTES + 1)
                stderr_raw = proc.stderr.read(MAX_SCORE_JSON_BYTES)
                if len(stdout_raw) > MAX_STDOUT_BYTES:
                    proc.kill()
                    proc.wait()
                    raise VerificationError("upstream verifier stdout exceeded byte cap")
                rc = proc.wait()
            if rc != 0:
                detail = stderr_raw.decode("utf-8", errors="replace").strip()[-400:]
                raise VerificationError(
                    f"scripts/run.py exited {rc}" + (f": {detail}" if detail else "")
                )
            upstream_report = _parse_json_object(
                stdout_raw.strip(),
                label="scripts/run.py stdout",
                max_bytes=MAX_STDOUT_BYTES,
            )

        score_file = repo / track["score_path"]
        score_raw = _read_regular_file(
            score_file,
            root=repo,
            label=track["score_path"],
            max_bytes=MAX_SCORE_JSON_BYTES,
        )
        score_payload = _parse_json_object(
            score_raw, label=track["score_path"], max_bytes=MAX_SCORE_JSON_BYTES
        )
        canonical = validate_score_payload(
            score_payload,
            track_name=args.track,
            expected_artifact_digest=artifact_digest,
            expected_contract_commit=expected_commit,
            binding_bits=binding_bits,
            hiding_bits=hiding_bits,
            min_security_bits=args.min_security_bits,
            upstream_report=upstream_report,
        )
    except VerificationError as exc:
        sys.stderr.write(f"yukon-commit-golf verify error: {exc}\n")
        return 1

    sys.stdout.write(json.dumps(canonical, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
