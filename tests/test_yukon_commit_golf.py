"""Offline unit and adversarial tests for problems/yukon-commit-golf and its adapter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters.yukon_commit_golf import (
    COMMIT_GOLF_TRACKS,
    DEFAULT_BAKED_REPO,
    DEFAULT_STAGE_ROOT,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TRACK,
    DEFAULT_WRAPPER_TIMEOUT_SECONDS,
    MIN_SECURITY_BITS,
    PACK_DIR,
    PACK_ID,
    PERMITTED_AXIOMS,
    PINNED_BASE_SHA,
    CommitGolfScoreResult,
    YukonCommitGolfError,
    allowed_paths_for_track,
    build_yukon_commit_golf_lock,
    build_yukon_commit_golf_problem,
    format_canonical_verifier_output,
    frozen_paths_for_track,
    get_track,
    list_tracks,
    parse_and_validate_score_json,
    scan_lean_source,
    strip_lean_comments_and_strings,
    validate_axioms_used,
    validate_candidate_patch,
    validate_comparator_config,
    validate_contract_parameters,
    validate_submission_tree,
    verify_yukon_commit_golf_pack,
)
from swarmlab.contracts import MetricDirection

ROOT = Path(__file__).resolve().parents[1]
WRAPPER_PATH = PACK_DIR / "verify_wrapper.py"

VALID_PARAMETERS_LEAN = """\
namespace CommitGolf
def PERMUTATION_WIDTH : Nat := 1600
def COMPRESSION_INPUT_LENGTH : Nat := 512
def COMPRESSION_OUTPUT_LENGTH : Nat := 256
def LEAF_SIZE : Nat := 2048
def DIGEST_BYTES : Nat := 32
def LOG_LENGTH : Nat := 24
def COMPRESSION_CYCLES : Nat := 8
def PERMUTATION_CYCLES : Nat := 8
def BATCH : Nat := 128
def BINDING_SECURITY_BITS : Nat := 120
def HIDING_SECURITY_BITS : Nat := 120
end CommitGolf
"""

VALID_COMPARATOR_JSON = json.dumps(
    {
        "challenge_module": "CommitGolf.Challenge",
        "solution_module": "Solution",
        "theorem_names": [
            "CommitGolf.Challenge.certificate",
            "CommitGolf.Challenge.submission_matches_artifact",
        ],
        "definition_names": ["CommitGolf.Challenge.submission"],
        "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"],
        "enable_nanoda": False,
    }
)

VALID_SOLUTION_LEAN = """\
import CommitGolf.Artifact
import CommitGolfCandidate.FastTree

/-! Valid submission with comments mentioning sorry and axiom safely:
    /- nested sorry comment -/
    -- line comment with axiom cheat : False
-/
namespace CommitGolf.Challenge

def submission : CommitGolf.Submission := CommitGolf.Artifact.submission

set_option maxRecDepth 100000 in
theorem submission_matches_artifact : submission = CommitGolf.Artifact.submission := rfl

#print axioms submission_matches_artifact

end CommitGolf.Challenge
"""

SAMPLE_ARTIFACT_DIGEST = "de85f6e6f6dfd76b5995ef69436cf4727890bfe3bf59c180811fdab45880f7fe"


def _pareto_score_payload(
    *,
    track: str = DEFAULT_TRACK,
    commit_cycles: int = 3_959_423_012,
    opening_cycles: int = 48_670,
    proof_bytes: int = 102_400,
    permutation_cycles: int = 30,
    compression_input_bytes: int = 64,
    contract_commit: str = PINNED_BASE_SHA,
    artifact_digest: str = SAMPLE_ARTIFACT_DIGEST,
) -> dict[str, object]:
    prover_cycles = commit_cycles + opening_cycles
    return {
        "valid": True,
        "scores": [prover_cycles, proof_bytes],
        "metrics": {
            "proofBytes": proof_bytes,
            "commitCycles": commit_cycles,
            "openingCycles": opening_cycles,
            "proverCycles": prover_cycles,
            "track": track,
            "permutationCycles": permutation_cycles,
            "compressionInputBytes": compression_input_bytes,
            "contractCommit": contract_commit,
            "artifactDigest": artifact_digest,
            "verified": True,
        },
    }


def _scalar_score_payload(
    *,
    track: str = "commit-golf-64-32-product",
    commit_cycles: int = 1_196_421_433,
    opening_cycles: int = 122_938,
    proof_bytes: int = 66_816,
    permutation_cycles: int = 30,
    compression_input_bytes: int = 64,
    contract_commit: str = PINNED_BASE_SHA,
    artifact_digest: str = SAMPLE_ARTIFACT_DIGEST,
) -> dict[str, object]:
    prover_cycles = commit_cycles + opening_cycles
    return {
        "score": prover_cycles * proof_bytes,
        "metrics": {
            "proofBytes": proof_bytes,
            "commitCycles": commit_cycles,
            "openingCycles": opening_cycles,
            "proverCycles": prover_cycles,
            "track": track,
            "permutationCycles": permutation_cycles,
            "compressionInputBytes": compression_input_bytes,
            "contractCommit": contract_commit,
            "artifactDigest": artifact_digest,
            "verified": True,
        },
    }


def _make_synthetic_repo(
    tmp_path: Path,
    *,
    track_name: str = DEFAULT_TRACK,
    solution_source: str = VALID_SOLUTION_LEAN,
    parameters_source: str = VALID_PARAMETERS_LEAN,
    comparator_json: str = VALID_COMPARATOR_JSON,
    write_score: bool = True,
    runner_exit_code: int = 0,
    runner_tamper_score: bool = False,
) -> tuple[Path, str]:
    track = get_track(track_name)
    repo = tmp_path / "commit-golf-repo"
    (repo / "CommitGolf").mkdir(parents=True)
    (repo / "CommitGolf" / "Parameters.lean").write_text(parameters_source, encoding="utf-8")
    (repo / "verifier").mkdir(parents=True)
    (repo / "verifier" / "comparator.json").write_text(comparator_json, encoding="utf-8")

    sub = repo / track.submission_dir
    (sub / "CommitGolfCandidate").mkdir(parents=True)
    (sub / "Solution.lean").write_text(solution_source, encoding="utf-8")
    (sub / "CommitGolfCandidate" / "FastTree.lean").write_text(
        "namespace CommitGolfCandidate\ndef helper : Nat := 42\nend CommitGolfCandidate\n",
        encoding="utf-8",
    )
    claim = {"proofBytes": 102_400, "commitCycles": 3_959_423_012, "openingCycles": 48_670}
    (sub / "claim.json").write_text(json.dumps(claim), encoding="utf-8")
    programs_bytes = b'{"commit":"00","opening":"00","check":"00"}\n'
    (sub / "programs.json").write_bytes(programs_bytes)
    artifact_digest = hashlib.sha256(programs_bytes).hexdigest()

    score_file = repo / track.score_path
    score_file.parent.mkdir(parents=True, exist_ok=True)
    if track.mode == "pareto":
        score_payload = _pareto_score_payload(
            track=track.track_name,
            permutation_cycles=track.permutation_cycles,
            compression_input_bytes=track.compression_input_bytes,
            artifact_digest=artifact_digest,
        )
    else:
        score_payload = _scalar_score_payload(
            track=track.track_name,
            commit_cycles=claim["commitCycles"],
            opening_cycles=claim["openingCycles"],
            proof_bytes=claim["proofBytes"],
            permutation_cycles=track.permutation_cycles,
            compression_input_bytes=track.compression_input_bytes,
            artifact_digest=artifact_digest,
        )
    if write_score:
        score_file.write_text(json.dumps(score_payload) + "\n", encoding="utf-8")

    # Fake offline scripts/run.py matching Layr-Labs/commit.golf stdout + score.json contract.
    prover_cycles = claim["commitCycles"] + claim["openingCycles"]
    product = prover_cycles * claim["proofBytes"]
    report_score = product - 1 if runner_tamper_score else product
    upstream_report = {
        "status": "verified",
        "track": track.track_name,
        "permutation_cycles": track.permutation_cycles,
        "compression_input_bytes": track.compression_input_bytes,
        "claim": claim,
        "score": report_score,
        "contract_commit": PINNED_BASE_SHA,
        "artifact_digest": artifact_digest,
        "axioms": sorted(PERMITTED_AXIOMS),
    }
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "run.py").write_text(
        f"""\
import json, pathlib, sys
score_path = pathlib.Path({track.score_path!r})
score_path.parent.mkdir(parents=True, exist_ok=True)
if {write_score!r}:
    score_path.write_text({json.dumps(json.dumps(score_payload) + chr(10))}, encoding="utf-8")
print({json.dumps(json.dumps(upstream_report))})
raise SystemExit({runner_exit_code})
""",
        encoding="utf-8",
    )
    return repo, artifact_digest


# ---------------------------------------------------------------------------
# 1. Track registry & ProblemSpec tests
# ---------------------------------------------------------------------------


def test_track_registry_and_problem_spec_contract() -> None:
    tracks = list_tracks()
    assert len(tracks) == 6
    assert DEFAULT_TRACK in COMMIT_GOLF_TRACKS

    spec = build_yukon_commit_golf_problem()
    assert spec.problem_id == PACK_ID
    assert spec.base_sha == PINNED_BASE_SHA
    assert spec.verifier.metric_key == "score"
    assert spec.verifier.direction is MetricDirection.MINIMIZE
    assert spec.verifier.parse_mode == "json_stdout"
    assert "--baked-repo" in spec.verifier.command
    assert DEFAULT_BAKED_REPO in spec.verifier.command
    assert "--stage-root" in spec.verifier.command
    assert DEFAULT_STAGE_ROOT in spec.verifier.command
    assert "--timeout-seconds" in spec.verifier.command
    assert str(DEFAULT_WRAPPER_TIMEOUT_SECONDS) in spec.verifier.command
    assert DEFAULT_WRAPPER_TIMEOUT_SECONDS == 14_640
    assert spec.verifier.timeout_seconds == DEFAULT_TIMEOUT_SECONDS == 14_940
    assert spec.verifier.timeout_seconds > DEFAULT_WRAPPER_TIMEOUT_SECONDS > 14_520
    assert spec.allowed_paths == ("submission-commit-golf-64-32-pareto/**",)
    for frozen in (
        ".yukon/**",
        ".github/**",
        "scripts/**",
        "verifier/**",
        "CommitGolf/**",
        "Cargo.toml",
        "lakefile.*",
        "lean-toolchain",
        "submission/**",
        "submission-pareto/**",
        "submission-commit-golf-64-32-product/**",
    ):
        assert frozen in spec.frozen_paths

    with pytest.raises(YukonCommitGolfError, match=r"unknown commit\.golf track"):
        get_track("nonexistent-track")

    with pytest.raises(YukonCommitGolfError, match="base_sha"):
        build_yukon_commit_golf_problem(base_sha="not-a-sha")


# ---------------------------------------------------------------------------
# 2. Valid score parsing & canonical single-line JSON output
# ---------------------------------------------------------------------------


def test_parse_valid_pareto_and_scalar_scores() -> None:
    pareto_raw = json.dumps(_pareto_score_payload())
    res = parse_and_validate_score_json(
        pareto_raw,
        track_name="commit-golf-64-32-pareto",
        expected_contract_commit=PINNED_BASE_SHA,
        expected_artifact_digest=SAMPLE_ARTIFACT_DIGEST,
        observed_axioms=["propext", "Classical.choice", "Quot.sound"],
    )
    assert isinstance(res, CommitGolfScoreResult)
    assert res.ok is True
    assert res.direction == "minimize"
    assert res.prover_cycles == 3_959_471_682
    assert res.proof_bytes == 102_400
    assert res.product_score == 405_449_900_236_800
    assert res.score == float(405_449_900_236_800)
    assert res.binding_security_bits == 120
    assert res.hiding_security_bits == 120

    line = format_canonical_verifier_output(res)
    assert "\n" not in line
    decoded = json.loads(line)
    assert decoded["ok"] is True
    assert decoded["direction"] == "minimize"
    assert decoded["score"] == 405_449_900_236_800.0
    assert decoded["track"] == "commit-golf-64-32-pareto"

    scalar_raw = json.dumps(_scalar_score_payload())
    scalar_res = parse_and_validate_score_json(
        scalar_raw,
        track_name="commit-golf-64-32-product",
        expected_contract_commit=PINNED_BASE_SHA,
        expected_artifact_digest=SAMPLE_ARTIFACT_DIGEST,
    )
    assert scalar_res.product_score == 79_948_308_692_736
    assert scalar_res.score == float(79_948_308_692_736)

    wide_raw = json.dumps(
        _pareto_score_payload(
            track="commit-golf-96-32-pareto",
            commit_cycles=6_375_342_100,
            opening_cycles=48_670,
            proof_bytes=102_400,
            permutation_cycles=30,
            compression_input_bytes=96,
        )
    )
    wide_res = parse_and_validate_score_json(wide_raw, track_name="commit-golf-96-32-pareto")
    assert wide_res.compression_input_bytes == 96
    assert wide_res.prover_cycles == 6_375_390_770


# ---------------------------------------------------------------------------
# 3. Tampered / malformed score.json adversarial tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "key", "value", "expected_msg"),
    [
        ("metrics", "verified", False, "verified is not true"),
        ("metrics", "verified", 1, "verified is not true"),
        ("root", "valid", False, "valid must be true"),
        ("root", "scores", [1, 102_400], "scores disagree"),
        ("metrics", "proverCycles", 123, "commitCycles"),
        ("metrics", "proofBytes", 0, "must be positive"),
        ("metrics", "proofBytes", True, "invalid integer"),
        ("metrics", "track", "product", "track mismatch"),
        ("metrics", "permutationCycles", 8, "permutationCycles"),
        ("metrics", "compressionInputBytes", 96, "compressionInputBytes"),
        ("metrics", "contractCommit", "deadbeef", "contractCommit"),
        ("metrics", "artifactDigest", "00" * 10, "artifactDigest"),
        ("metrics", "bindingSecurityBits", 80, "bindingSecurityBits"),
        ("metrics", "hidingSecurityBits", 0, "hidingSecurityBits"),
        ("metrics", "axioms", ["sorryAx"], "disallowed axiom"),
    ],
)
def test_tampered_score_json_rejected(
    section: str, key: str, value: object, expected_msg: str
) -> None:
    payload = _pareto_score_payload()
    if section == "root":
        payload[key] = value
    else:
        metrics = cast(dict[str, object], payload["metrics"])
        metrics[key] = value
    with pytest.raises(YukonCommitGolfError, match=expected_msg):
        parse_and_validate_score_json(json.dumps(payload), track_name=DEFAULT_TRACK)


def test_duplicate_keys_nan_scalar_mismatch_and_upstream_mismatch_rejected() -> None:
    # Duplicate JSON keys rejected.
    dup_json = '{"valid": true, "valid": false, "scores": [1, 2], "metrics": {}}'
    with pytest.raises(YukonCommitGolfError, match="duplicate JSON key"):
        parse_and_validate_score_json(dup_json, track_name=DEFAULT_TRACK)

    # NaN constant rejected.
    with pytest.raises(YukonCommitGolfError, match="non-finite"):
        parse_and_validate_score_json('{"score": NaN, "metrics": {}}', track_name="product")

    # Scalar score tampered independently of metrics.
    scalar = _scalar_score_payload()
    scalar["score"] = 1
    with pytest.raises(YukonCommitGolfError, match="proverCycles \\* proofBytes"):
        parse_and_validate_score_json(json.dumps(scalar), track_name="commit-golf-64-32-product")

    # Expected contractCommit or artifactDigest mismatch rejected.
    pareto_raw = json.dumps(_pareto_score_payload())
    with pytest.raises(YukonCommitGolfError, match="contractCommit mismatch"):
        parse_and_validate_score_json(
            pareto_raw,
            track_name=DEFAULT_TRACK,
            expected_contract_commit="a" * 40,
        )
    with pytest.raises(YukonCommitGolfError, match="artifactDigest mismatch"):
        parse_and_validate_score_json(
            pareto_raw,
            track_name=DEFAULT_TRACK,
            expected_artifact_digest="b" * 64,
        )

    # Upstream verifier report disagreement rejected.
    with pytest.raises(YukonCommitGolfError, match="upstream verifier score disagrees"):
        parse_and_validate_score_json(
            pareto_raw,
            track_name=DEFAULT_TRACK,
            upstream_report={
                "status": "verified",
                "track": DEFAULT_TRACK,
                "score": 1,
                "artifact_digest": SAMPLE_ARTIFACT_DIGEST,
                "contract_commit": PINNED_BASE_SHA,
            },
        )


# ---------------------------------------------------------------------------
# 4. Anti-Goodhart sorry / custom-axiom / security-bit validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_lean", "expected_fragment"),
    [
        ("theorem t : True := by sorry\n", "sorry"),
        ("theorem t : True := by admit\n", "admit"),
        ("axiom cheat : False\n", "axiom"),
        ("private axioms cheat : False\n", "axioms"),
        ("def f := sorryAx True false\n", "sorryAx"),
        ("unsafe def boom : Nat := 0\n", "unsafe"),
        ("@[implemented_by foo] def bar := 1\n", "implemented_by"),
        ('@[extern "c_fn"] opaque bar : Nat\n', "extern"),
        ("theorem t : 1 + 1 = 2 := by native_decide\n", "native_decide"),
        ("set_option debug.skipKernelTC true\n", "skipKernelTC"),
        ("set_option trustCompiler true\n", "trustCompiler"),
        ("def x := Lean.ofReduceBool\n", "ofReduceBool"),
        ('run_cmd IO.println "pwn"\n', "run_cmd"),
        ("def «sorry» : Nat := 1\n", "guillemet"),
        ("prelude\ndef x : Nat := 0\n", "alternate module header"),
        ("import CommitGolf.Challenge\n", "disallowed import"),
        ("import System.Process\n", "disallowed import"),
        ("/- unclosed block comment\ndef x := 1\n", "unclosed"),
        ("/- ok -/ sorry\n", "sorry"),
    ],
)
def test_lean_anti_goodhart_scanner_rejects_cheats(bad_lean: str, expected_fragment: str) -> None:
    issues = scan_lean_source(bad_lean, allow_any_local_candidate=True)
    assert issues, f"expected violation for {bad_lean!r}"
    assert any(expected_fragment in msg for msg in issues), issues


def test_lean_scanner_accepts_valid_code_and_comment_edge_cases() -> None:
    assert scan_lean_source(VALID_SOLUTION_LEAN, allow_any_local_candidate=True) == ()
    # Quote inside block comment must not swallow closing delimiter.
    tricky = '/- quote " inside block comment -/\ndef clean : Nat := 1\n'
    assert "def clean" in strip_lean_comments_and_strings(tricky)
    assert scan_lean_source(tricky, allow_any_local_candidate=True) == ()


def test_axioms_comparator_and_security_bits_checks() -> None:
    assert validate_axioms_used(["propext", "Classical.choice", "Quot.sound"]) == (
        "Classical.choice",
        "Quot.sound",
        "propext",
    )
    for bad_axiom in ("sorryAx", "CustomAxiom", "Lean.ofReduceBool", "Lean.trustCompiler"):
        with pytest.raises(YukonCommitGolfError, match="disallowed axiom"):
            validate_axioms_used(["propext", bad_axiom])

    assert validate_comparator_config(VALID_COMPARATOR_JSON) == (
        "Classical.choice",
        "Quot.sound",
        "propext",
    )
    bad_comp = json.loads(VALID_COMPARATOR_JSON)
    bad_comp["permitted_axioms"].append("CustomAxiom")
    with pytest.raises(YukonCommitGolfError, match="disallowed axiom"):
        validate_comparator_config(json.dumps(bad_comp))

    status = validate_contract_parameters(VALID_PARAMETERS_LEAN)
    assert status.binding_security_bits == 120
    assert status.hiding_security_bits == 120

    weak_binding = VALID_PARAMETERS_LEAN.replace(
        "BINDING_SECURITY_BITS : Nat := 120", "BINDING_SECURITY_BITS : Nat := 119"
    )
    with pytest.raises(YukonCommitGolfError, match="BINDING_SECURITY_BITS"):
        validate_contract_parameters(weak_binding)

    weak_hiding = VALID_PARAMETERS_LEAN.replace(
        "HIDING_SECURITY_BITS : Nat := 120", "HIDING_SECURITY_BITS : Nat := 0"
    )
    with pytest.raises(YukonCommitGolfError, match="HIDING_SECURITY_BITS"):
        validate_contract_parameters(weak_hiding)

    with pytest.raises(YukonCommitGolfError, match="binding security bits"):
        parse_and_validate_score_json(
            json.dumps(_pareto_score_payload()),
            observed_binding_bits=MIN_SECURITY_BITS - 1,
        )


# ---------------------------------------------------------------------------
# 5. PatchGuard frozen-path / symlink / build-script injection tests
# ---------------------------------------------------------------------------


def _single_file_diff(path: str, added_line: str, *, mode_line: str = "") -> str:
    header = f"diff --git a/{path} b/{path}\n"
    if mode_line:
        header += f"{mode_line}\n"
    return (
        header
        + f"--- a/{path}\n"
        + f"+++ b/{path}\n"
        + "@@ -1,1 +1,2 @@\n"
        + " def existing : Nat := 0\n"
        + f"+{added_line}\n"
    )


def test_patch_guard_accepts_clean_submission_patch() -> None:
    diff = _single_file_diff(
        "submission-commit-golf-64-32-pareto/CommitGolfCandidate/FastTree.lean",
        "def improved : Nat := 1",
    )
    res = validate_candidate_patch(diff, track_name=DEFAULT_TRACK)
    assert res.ok is True
    assert res.touched_paths == (
        "submission-commit-golf-64-32-pareto/CommitGolfCandidate/FastTree.lean",
    )


@pytest.mark.parametrize(
    "forbidden_path",
    [
        ".yukon/config.json",
        "scripts/run.py",
        ".github/workflows/benchmark.yml",
        "verifier/comparator.json",
        "CommitGolf/Parameters.lean",
        "Cargo.toml",
        "lakefile.lean",
        "lean-toolchain",
        "submission/Solution.lean",
        "submission-commit-golf-64-32-product/Solution.lean",
        "submission-commit-golf-64-32-pareto/build.rs",
        "submission-commit-golf-64-32-pareto/setup.sh",
        "submission-commit-golf-64-32-pareto/Makefile",
        "submission-commit-golf-64-32-pareto/exploit.py",
        "submission-commit-golf-64-32-pareto/lakefile.lean",
        "submission-commit-golf-64-32-pareto/CommitGolfCandidate/build.sh",
    ],
)
def test_patch_guard_rejects_frozen_paths_and_build_scripts(forbidden_path: str) -> None:
    diff = _single_file_diff(forbidden_path, "evil")
    res = validate_candidate_patch(diff, track_name=DEFAULT_TRACK)
    assert res.ok is False, f"expected rejection for {forbidden_path}"
    assert res.reason is not None


def test_patch_guard_rejects_symlinks_and_sorry_in_diff() -> None:
    sym_diff = (
        "diff --git a/submission-commit-golf-64-32-pareto/README.md "
        "b/submission-commit-golf-64-32-pareto/README.md\n"
        "new file mode 120000\n"
        "--- /dev/null\n"
        "+++ b/submission-commit-golf-64-32-pareto/README.md\n"
        "@@ -0,0 +1,1 @@\n"
        "+/etc/passwd\n"
    )
    sym_res = validate_candidate_patch(sym_diff, track_name=DEFAULT_TRACK)
    assert sym_res.ok is False
    assert sym_res.reason is not None and "symlink" in sym_res.reason

    sorry_diff = _single_file_diff(
        "submission-commit-golf-64-32-pareto/Solution.lean",
        "theorem bad : False := by sorry",
    )
    sorry_res = validate_candidate_patch(sorry_diff, track_name=DEFAULT_TRACK)
    assert sorry_res.ok is False
    assert sorry_res.reason is not None and "sorry" in sorry_res.reason

    axiom_diff = _single_file_diff(
        "submission-commit-golf-64-32-pareto/CommitGolfCandidate/FastTree.lean",
        "axiom fake_binding : False",
    )
    axiom_res = validate_candidate_patch(axiom_diff, track_name=DEFAULT_TRACK)
    assert axiom_res.ok is False
    assert axiom_res.reason is not None and "axiom" in axiom_res.reason


def test_submission_tree_rejects_symlink_and_build_script(tmp_path: Path) -> None:
    repo, _digest = _make_synthetic_repo(tmp_path)
    sub = repo / "submission-commit-golf-64-32-pareto"
    claim, digest = validate_submission_tree(sub, track_name=DEFAULT_TRACK)
    assert claim["proofBytes"] == 102_400
    assert len(digest) == 64

    # Inject build script inside submission tree -> rejected.
    evil_sh = sub / "build.sh"
    evil_sh.write_text("#!/bin/sh\nid\n", encoding="utf-8")
    with pytest.raises(YukonCommitGolfError, match="disallowed file"):
        validate_submission_tree(sub, track_name=DEFAULT_TRACK)
    evil_sh.unlink()

    # Inject symlink inside submission tree -> rejected.
    sym = sub / "README.md"
    sym.symlink_to(repo / "CommitGolf" / "Parameters.lean")
    with pytest.raises(YukonCommitGolfError, match="symlink"):
        validate_submission_tree(sub, track_name=DEFAULT_TRACK)


# ---------------------------------------------------------------------------
# 6. End-to-end offline verify_wrapper.py subprocess tests
# ---------------------------------------------------------------------------


def _run_wrapper(repo: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            str(repo),
            "--track",
            DEFAULT_TRACK,
            "--expected-commit",
            PINNED_BASE_SHA,
            *extra_args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_verify_wrapper_offline_end_to_end_pass_and_fail_closed(tmp_path: Path) -> None:
    # Full wrapper invocation against offline synthetic scripts/run.py.
    repo, digest = _make_synthetic_repo(tmp_path / "pass")
    proc = _run_wrapper(repo)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert len(lines) == 1
    out = json.loads(lines[0])
    assert out["ok"] is True
    assert out["direction"] == "minimize"
    assert out["score"] == 405_449_900_236_800.0
    assert out["prover_cycles"] == 3_959_471_682
    assert out["proof_bytes"] == 102_400
    assert out["binding_security_bits"] == 120
    assert out["hiding_security_bits"] == 120
    assert out["artifact_digest"] == digest

    # Missing score.json fails closed with empty stdout.
    repo_missing, _ = _make_synthetic_repo(tmp_path / "missing_score", write_score=False)
    proc_missing = _run_wrapper(repo_missing)
    assert proc_missing.returncode == 1
    assert proc_missing.stdout == ""
    assert "missing" in proc_missing.stderr

    # Tampered upstream report score disagrees with score.json -> fails closed.
    repo_tamper, _ = _make_synthetic_repo(tmp_path / "tamper", runner_tamper_score=True)
    proc_tamper = _run_wrapper(repo_tamper)
    assert proc_tamper.returncode == 1
    assert proc_tamper.stdout == ""
    assert "disagrees" in proc_tamper.stderr

    # Sorry injected into Solution.lean -> rejected before scripts/run.py even runs.
    repo_sorry, _ = _make_synthetic_repo(
        tmp_path / "sorry",
        solution_source=VALID_SOLUTION_LEAN + "\ntheorem cheat : False := by sorry\n",
    )
    proc_sorry = _run_wrapper(repo_sorry, "--score-only")
    assert proc_sorry.returncode == 1
    assert proc_sorry.stdout == ""
    assert "sorry" in proc_sorry.stderr

    # Weakened security bits in Parameters.lean -> rejected.
    repo_weak, _ = _make_synthetic_repo(
        tmp_path / "weak",
        parameters_source=VALID_PARAMETERS_LEAN.replace(
            "HIDING_SECURITY_BITS : Nat := 120", "HIDING_SECURITY_BITS : Nat := 64"
        ),
    )
    proc_weak = _run_wrapper(repo_weak, "--score-only")
    assert proc_weak.returncode == 1
    assert proc_weak.stdout == ""
    assert "HIDING_SECURITY_BITS" in proc_weak.stderr

    # Attempting to lower --min-security-bits below 120 fails closed.
    proc_low_flag = _run_wrapper(repo, "--score-only", "--min-security-bits", "64")
    assert proc_low_flag.returncode == 1
    assert proc_low_flag.stdout == ""


# ---------------------------------------------------------------------------
# 7. lock.json integrity checks
# ---------------------------------------------------------------------------


def test_pack_lock_integrity_and_tamper_detection(tmp_path: Path) -> None:
    lock_path = PACK_DIR / "lock.json"
    verify_yukon_commit_golf_pack(PACK_DIR, lock_path)
    assert build_yukon_commit_golf_lock().default_track == DEFAULT_TRACK
    assert allowed_paths_for_track(DEFAULT_TRACK) == ("submission-commit-golf-64-32-pareto/**",)
    assert "scripts/**" in frozen_paths_for_track(DEFAULT_TRACK)

    # Copy pack to tmp_path and mutate each file to verify fail-closed lock detection.
    work = tmp_path / PACK_ID
    shutil.copytree(PACK_DIR, work)
    verify_yukon_commit_golf_pack(work, work / "lock.json")

    # Mutating verify_wrapper.py fails lock verification.
    saved_wrapper = (work / "verify_wrapper.py").read_bytes()
    (work / "verify_wrapper.py").write_bytes(saved_wrapper + b"\n# tampered\n")
    with pytest.raises(YukonCommitGolfError, match=r"differ from lock\.json"):
        verify_yukon_commit_golf_pack(work, work / "lock.json")
    (work / "verify_wrapper.py").write_bytes(saved_wrapper)

    # Mutating manifest.json fails lock verification.
    saved_manifest = (work / "manifest.json").read_bytes()
    (work / "manifest.json").write_bytes(saved_manifest.replace(b"120", b"64", 1))
    with pytest.raises(YukonCommitGolfError, match=r"differ from lock\.json"):
        verify_yukon_commit_golf_pack(work, work / "lock.json")
    (work / "manifest.json").write_bytes(saved_manifest)

    # Sibling problem.json downgrade attempt fails closed.
    (work / "problem.json").write_text("{}", encoding="utf-8")
    with pytest.raises(YukonCommitGolfError, match=r"problem\.json"):
        verify_yukon_commit_golf_pack(work, work / "lock.json")
    (work / "problem.json").unlink()

    # Mutating lock.json itself fails closed.
    saved_lock = (work / "lock.json").read_text(encoding="utf-8")
    (work / "lock.json").write_text(
        saved_lock.replace(DEFAULT_TRACK, "product", 1), encoding="utf-8"
    )
    with pytest.raises(YukonCommitGolfError, match=r"lock\.json mismatch"):
        verify_yukon_commit_golf_pack(work, work / "lock.json")
    (work / "lock.json").write_text(saved_lock, encoding="utf-8")

    # Symlinked wrapper inside pack fails closed.
    outside = tmp_path / "outside.py"
    outside.write_bytes(saved_wrapper)
    (work / "verify_wrapper.py").unlink()
    (work / "verify_wrapper.py").symlink_to(outside)
    with pytest.raises(YukonCommitGolfError, match="symlink"):
        verify_yukon_commit_golf_pack(work, work / "lock.json")


# ---------------------------------------------------------------------------
# 8. R1 regression tests: Witness overlay, Lean 4 lexer/denylist, diff hunks,
#    stream draining / pgid timeout kill, and allowlisted child env
# ---------------------------------------------------------------------------


def _load_wrapper_module() -> Any:
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("yukon_verify_wrapper", WRAPPER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev


def _init_git_repo(repo: Path) -> str:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=repo, env=env, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True)
    return sha.strip()


def test_witness_blob_workdir_overlays_onto_baked_repo_without_mutation(tmp_path: Path) -> None:
    """P1: Witness workdir (no .git, no .lake, no verifier/.tools) overlays onto baked repo."""
    track = get_track(DEFAULT_TRACK)

    # 1. Build a stubbed baked repo with .git, .lake, and verifier/.tools.
    baked, _baseline_digest = _make_synthetic_repo(tmp_path / "baked_root")
    (baked / ".lake" / "build" / "lib").mkdir(parents=True)
    (baked / ".lake" / "build" / "lib" / "CommitGolf.olean").write_bytes(b"olean-cache")
    (baked / "verifier" / ".tools").mkdir(parents=True)
    (baked / "verifier" / ".tools" / "comparator").write_text("#!/bin/sh\n", encoding="utf-8")
    baked_solution_before = (baked / track.submission_dir / "Solution.lean").read_text(
        encoding="utf-8"
    )
    baked_programs_before = (baked / track.submission_dir / "programs.json").read_bytes()

    # Overwrite scripts/run.py in baked repo to require real git HEAD, .lake,
    # verifier/.tools, a non-baked staging cwd, and the overlaid candidate files.
    baked_run_py = f"""\
import hashlib, json, pathlib, subprocess, sys

cwd = pathlib.Path.cwd().resolve()
assert cwd != pathlib.Path({str(baked.resolve())!r}), "must not run directly inside baked template"
assert (cwd / ".lake" / "build" / "lib" / "CommitGolf.olean").is_file()
assert (cwd / "verifier" / ".tools" / "comparator").is_file()
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
sub = cwd / {track.submission_dir!r}
sol = (sub / "Solution.lean").read_text(encoding="utf-8")
assert "CANDIDATE_MARKER_V2" in sol, "candidate Solution.lean was not overlaid"
programs_raw = (sub / "programs.json").read_bytes()
digest = hashlib.sha256(programs_raw).hexdigest()
claim = json.loads((sub / "claim.json").read_text(encoding="utf-8"))
prover_cycles = claim["commitCycles"] + claim["openingCycles"]
proof_bytes = claim["proofBytes"]
score_payload = {{
    "valid": True,
    "scores": [prover_cycles, proof_bytes],
    "metrics": {{
        "proofBytes": proof_bytes,
        "commitCycles": claim["commitCycles"],
        "openingCycles": claim["openingCycles"],
        "proverCycles": prover_cycles,
        "track": {track.track_name!r},
        "permutationCycles": {track.permutation_cycles},
        "compressionInputBytes": {track.compression_input_bytes},
        "contractCommit": head,
        "artifactDigest": digest,
        "verified": True,
    }},
}}
score_path = cwd / {track.score_path!r}
score_path.parent.mkdir(parents=True, exist_ok=True)
score_path.write_text(json.dumps(score_payload) + "\\n", encoding="utf-8")
report = {{
    "status": "verified",
    "track": {track.track_name!r},
    "permutation_cycles": {track.permutation_cycles},
    "compression_input_bytes": {track.compression_input_bytes},
    "claim": claim,
    "score": prover_cycles * proof_bytes,
    "contract_commit": head,
    "artifact_digest": digest,
    "axioms": {sorted(PERMITTED_AXIOMS)!r},
}}
print(json.dumps(report))
"""
    (baked / "scripts" / "run.py").write_text(baked_run_py, encoding="utf-8")
    baked_head = _init_git_repo(baked)
    baked_score_before = (baked / track.score_path).read_bytes()

    # 2. Build a Witness-style blob-only workdir: NO .git, NO .lake, NO verifier/.tools.
    workdir = tmp_path / "witness_workdir"
    (workdir / "CommitGolf").mkdir(parents=True)
    (workdir / "CommitGolf" / "Parameters.lean").write_text(VALID_PARAMETERS_LEAN, encoding="utf-8")
    (workdir / "verifier").mkdir(parents=True)
    (workdir / "verifier" / "comparator.json").write_text(VALID_COMPARATOR_JSON, encoding="utf-8")
    cand_sub = workdir / track.submission_dir
    (cand_sub / "CommitGolfCandidate").mkdir(parents=True)
    (cand_sub / "Solution.lean").write_text(
        VALID_SOLUTION_LEAN + "\n-- CANDIDATE_MARKER_V2\n", encoding="utf-8"
    )
    (cand_sub / "CommitGolfCandidate" / "FastTree.lean").write_text(
        "namespace CommitGolfCandidate\ndef improved : Nat := 7\nend CommitGolfCandidate\n",
        encoding="utf-8",
    )
    cand_claim = {"proofBytes": 65_536, "commitCycles": 1_000_000_000, "openingCycles": 20_000}
    (cand_sub / "claim.json").write_text(json.dumps(cand_claim), encoding="utf-8")
    cand_programs = b'{"commit":"aa","opening":"bb","check":"cc"}\n'
    (cand_sub / "programs.json").write_bytes(cand_programs)
    cand_digest = hashlib.sha256(cand_programs).hexdigest()

    assert not (workdir / ".git").exists()
    assert not (workdir / ".lake").exists()
    assert not (workdir / "verifier" / ".tools").exists()

    # 3. Invoke verify_wrapper.py with --repo ., --baked-repo <baked>, and an explicit
    # staging parent (with --allow-tmp-stage strictly for this local tmp_path unit test).
    stage_parent = tmp_path / "stage_parent"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            ".",
            "--baked-repo",
            str(baked),
            "--stage-root",
            str(stage_parent),
            "--allow-tmp-stage",
            "--track",
            DEFAULT_TRACK,
            "--expected-commit",
            baked_head,
        ],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert stage_parent.is_dir() and list(stage_parent.iterdir()) == []
    out = json.loads(proc.stdout.strip())
    assert out["ok"] is True
    assert out["artifact_digest"] == cand_digest
    assert out["contract_commit"] == baked_head
    assert out["prover_cycles"] == 1_000_020_000
    assert out["proof_bytes"] == 65_536
    assert out["score"] == float(1_000_020_000 * 65_536)

    # Baked repo template must remain completely untouched.
    assert (baked / track.submission_dir / "Solution.lean").read_text(
        encoding="utf-8"
    ) == baked_solution_before
    assert (baked / track.submission_dir / "programs.json").read_bytes() == baked_programs_before
    assert (baked / track.score_path).read_bytes() == baked_score_before

    # 4. When --repo ITSELF is a full checkout (has .git, .lake, verifier/.tools),
    # it runs directly without requiring --baked-repo to exist.
    full_repo, full_digest = _make_synthetic_repo(tmp_path / "full_local")
    (full_repo / ".lake").mkdir()
    (full_repo / "verifier" / ".tools").mkdir(parents=True)
    full_head = _init_git_repo(full_repo)
    # Patch synthetic scripts/run.py to report full_head.
    run_src = (full_repo / "scripts" / "run.py").read_text(encoding="utf-8")
    (full_repo / "scripts" / "run.py").write_text(
        run_src.replace(PINNED_BASE_SHA, full_head), encoding="utf-8"
    )
    proc_full = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            str(full_repo),
            "--baked-repo",
            str(tmp_path / "does-not-exist"),
            "--track",
            DEFAULT_TRACK,
            "--expected-commit",
            full_head,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_full.returncode == 0, proc_full.stderr
    assert json.loads(proc_full.stdout.strip())["artifact_digest"] == full_digest

    # 5. Missing/invalid --baked-repo for a blob-only workdir fails closed.
    proc_missing_baked = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            str(workdir),
            "--baked-repo",
            str(tmp_path / "missing-baked"),
            "--track",
            DEFAULT_TRACK,
            "--expected-commit",
            baked_head,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_missing_baked.returncode == 1
    assert proc_missing_baked.stdout == ""
    assert "baked repo missing required runtime" in proc_missing_baked.stderr


@pytest.mark.parametrize(
    ("bad_lean", "expected_fragment"),
    [
        # Char literal '"' cannot disguise following code as a string literal.
        ("def q : Char := '\"'\naxiom cheat : False\ndef r : Char := '\"'\n", "axiom"),
        ("def q : Char := '\"'\ntheorem t : False := by sorry\ndef r : Char := '\"'\n", "sorry"),
        (
            "def q : Char := '\"'\nset_option debug.skipKernelTC true\ndef r : Char := '\"'\n",
            "skipKernelTC",
        ),
        # Raw strings with arbitrary # counts (including zero-hash r"...") do not hide code.
        ('def s : String := r#"x"y"#\naxiom cheat : False\n', "axiom"),
        ('def s : String := r###"a"#b"##c"###\naxiom cheat : False\n', "axiom"),
        ('def a := r"\\"\naxiom cheat : False\ndef b := r"\\" -- "\n', "axiom"),
        ('def s : String := r#"unterminated\n', "unterminated"),
        # Identifier ending in '?' followed by r"\" is NOT a raw string literal.
        (
            'def a := x?r"\\"\n/- "\naxiom cheat : False\ntheorem t : False := cheat\n-- -/\n',
            "axiom",
        ),
        ('def a := x?r"\\"\n', "unterminated"),
        # Interpolated strings (s!, m!, f!) scan inside {...} expressions including inner quotes.
        ('def msg : String := s!"{(sorry : Nat)}"\n', "sorry"),
        ('def msg : String := m!"val = { { a := (sorry : Nat) }.a }"\n', "sorry"),
        ('def msg : String := f!"{(sorry : Nat)}"\n', "sorry"),
        (
            'def a : Std.Format := f!"{"/-"}"\naxiom cheat : False\ntheorem t : False := cheat\n-- -/\n',
            "axiom",
        ),
        ('def a : Std.Format := f!"{"x" ++ (sorry : String)}"\n', "sorry"),
        ('def msg : String := s!"nested { s!"{(by admit : Nat)}" }"\n', "admit"),
        ('def msg : String := s!"unclosed { 1\n', "unclosed"),
        # Unprefixed interpolated strings (e.g. throwError/logInfo) and custom ident! macros
        # cannot hide cheats via inner quotes, decoys, chaining, or nesting.
        (
            'import Lean\nopen Lean in\ndef g : MetaM Unit := throwError "{"/-"}"\n'
            "axiom cheat : False\ntheorem t : False := cheat\n-- -/\n",
            "axiom",
        ),
        ('def g : MetaM Unit := throwError "{"x" ++ (sorry : String)}"\n', "sorry"),
        (
            'def decoy1 : String := "{"\ndef g : MetaM Unit := throwError "{"/-"}"\n'
            'axiom cheat : False\ntheorem t : False := cheat\n-- -/\ndef decoy2 : String := "}"\n',
            "axiom",
        ),
        (
            'def g : MetaM Unit := throwError "{"/-"}"\n'
            'axiom cheat : False\ntheorem t : False := cheat\n-- -/\ndef trailing : String := "{"\n',
            "axiom",
        ),
        (
            'def g1 : MetaM Unit := throwError "{"/-"}"\n'
            'def g2 : MetaM Unit := throwError "{"/-"}"\n'
            "axiom cheat : False\n-- -/\n-- -/\n",
            "axiom",
        ),
        (
            'def g : String := s!"{ (throwError "{"/-"}" : Unit) }"\n'
            'axiom cheat : False\n-- -/ }"\n',
            "axiom",
        ),
        (
            'def g : MetaM Unit := throwError "{"/-"}"\n'
            "set_option\n-- -/\ndebug.skipKernelTC true\n",
            "skipKernelTC",
        ),
        ('def a := foo!"{"/-"}"\naxiom cheat : False\n-- -/\n', "axiom"),
        ('def a := foo!"{"x" ++ (sorry : String)}"\n', "sorry"),
        # Non-interpolated ident!"{" does not swallow following lines; custom interpolators scan {...}.
        (
            'def a := panic!"{"\naxiom cheat : False\ntheorem t : False := cheat\ndef b : String := "}"\n',
            "axiom",
        ),
        ('def a := foo!"{(sorry : Nat)}"\n', "sorry"),
        ('def a := foo!"{ { a := (sorry : String) }.a }"\n', "sorry"),
        # Doc comments /-- and /-! consume 3 chars so /--/ does not close itself.
        ('/--/ "-/ axiom cheat : False -- "\n', "axiom"),
        ('/-!/ "-/ axiom cheat : False -- "\n', "axiom"),
        ("/- /--/ -/ axiom cheat : False\n", "axiom"),
        # Extended soundness & metaprogramming denylist.
        ("theorem t : 1 + 1 = 2 := by decide +native\n", "decide"),
        ("theorem t : 1 + 1 = 2 := by decide +revert +native\n", "decide"),
        ("theorem t : 1 + 1 = 2 := by decide (config := { native := true })\n", "decide"),
        (
            "theorem t : 1 + 1 = 2 := by decide (config := { kernel := false, native := true })\n",
            "decide",
        ),
        ("theorem t : 1 + 1 = 2 := by bv_decide\n", "bv_decide"),
        ("set_option debug.byAsSorry true\n", "byAsSorry"),
        ("run_meta pure ()\n", "run_meta"),
        ("run_elab pure ()\n", "run_elab"),
        ("theorem t : True := by_elab pure ()\n", "by_elab"),
        ('elab "pwn" : command => Lean.addDecl\n', "addDecl"),
        ("def inject := Lean.addDecl\n", "addDecl"),
        ("initialize g : Nat := 0\n", "initialize"),
        ("def setup : Nat := 0\nprivate builtin_initialize g : Nat := 0\n", "builtin_initialize"),
    ],
)
def test_lean_lexer_and_extended_denylist_parity(bad_lean: str, expected_fragment: str) -> None:
    """P2-1: Both adapter and wrapper scanners reject all lexer-bypass and meta cheats."""
    issues = scan_lean_source(bad_lean, allow_any_local_candidate=True)
    assert issues, f"adapter scanner missed {bad_lean!r}"
    assert any(expected_fragment in msg for msg in issues), issues

    wrapper = _load_wrapper_module()
    with pytest.raises(wrapper.VerificationError) as exc_info:
        wrapper.scan_lean_source(bad_lean, local_modules=set(), label="Solution.lean")
    assert expected_fragment in str(exc_info.value)


@pytest.mark.parametrize(
    "clean_lean",
    [
        # Single '"' char literal must not trigger unterminated string false positive.
        "def q : Char := '\"'\ndef ok : Nat := 1\n",
        # Full spectrum of valid Lean 4 character literals and primed identifiers.
        (
            "def chars : List Char := ['a', '\\'', '\"', '\\n', '\\x41', '\\u0041']\n"
            "def x' : Nat := 1\n"
            "def y'' : Nat := x' + 1\n"
        ),
        # Raw strings containing quotes, backslashes (zero-hash r"\" included), and comment tokens.
        (
            'def raw0 : String := r"\\"\n'
            'def raw1 : String := r#"x"y"#\n'
            'def raw2 : String := r##"/- not comment"##\n'
            'def identQ : String := x?r"\\\\"\n'
        ),
        # Non-interpolated macro string panic!"{" and plain strings with '{' exposing no cheats pass.
        'def failMsg : Nat := panic!"{"\ndef okAfterPanic : Nat := 1\n',
        'def lone := panic!"{"',
        'def a := panic!"{"\ndef b := "hello"\ndef c := "}"',
        'def a := "{"\ndef b := "hello"\ndef c := "}"\n',
        'def a := "{"\ndef b := "sorry"\n',
        'def fOk : Std.Format := f!"val={1 + 2} {"ok"}"\n',
        # Valid doc comments including /--/ ... -/, /---/, and /-!/ ... -/.
        "/--/ doc -/\n/---/\n/-!/ moddoc -/\ndef okDoc : Nat := 1\n",
        # Real upstream baseline patterns: #eval do (Tests.lean) and elab "#audit_c4" (C4ProofSize.lean).
        (
            '#eval do\n  IO.println s!"depth {0}: ok"\n'
            "open Lean Elab Command in\n"
            'elab "#audit_c4" : command => do\n'
            '  logInfo m!"AUDIT PASS"\n'
        ),
        # Strings containing "/-" and "-/" must not trigger nested block-comment errors.
        'def openComment : String := "/-"\ndef closeComment : String := "-/"\ndef ok : Nat := 1\n',
        # Interpolated strings with clean expressions, escaped braces, and inner strings/comments.
        (
            'def okInterp : String := s!"val={1 + 2} literal \\{sorry\\} '
            '{ if true then "a}b" else "c" } { /- comment sorry -/ 7 }"\n'
        ),
        # Qualified .initialize method/field names must NOT false-positive.
        (
            "structure State where\n  count : Nat\n"
            "def State.initialize : State := { count := 0 }\n"
            "def reset (s : State) : State := s.initialize\n"
        ),
        # Plain kernel decide and explicit native := false remain allowed.
        (
            "theorem t1 : 1 + 1 = 2 := by decide\n"
            "theorem t2 : 1 + 1 = 2 := by decide (config := { native := false })\n"
        ),
    ],
)
def test_lean_scanner_no_false_positives_parity(clean_lean: str) -> None:
    """P2-1: Neither adapter nor wrapper false-positives on valid Lean 4 constructs."""
    assert scan_lean_source(clean_lean, allow_any_local_candidate=True) == ()

    wrapper = _load_wrapper_module()
    wrapper.scan_lean_source(clean_lean, local_modules=set(), label="Solution.lean")


def test_diff_hunk_scanner_handles_triple_dash_and_plus_and_base_reconstruction(
    tmp_path: Path,
) -> None:
    """P2-2: Hunk line-count parsing never switches off on --- comment or ++ lines."""
    path = "submission-commit-golf-64-32-pareto/Solution.lean"

    # Deleting a `-- comment` line renders as `--- comment` inside the hunk body.
    del_comment_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,2 +1,2 @@\n"
        "--- comment that looks like a file header\n"
        " def ok : Nat := 1\n"
        "+axiom cheat : False\n"
    )
    res_del = validate_candidate_patch(del_comment_diff, track_name=DEFAULT_TRACK)
    assert res_del.ok is False
    assert res_del.reason is not None and "axiom" in res_del.reason

    # Adding a `++ ...` line renders as `+++ ...` inside the hunk body.
    add_plusplus_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,1 +1,3 @@\n"
        ' def msg : String := "a"\n'
        '+++ "b"\n'
        "+axiom cheat : False\n"
    )
    res_pp = validate_candidate_patch(add_plusplus_diff, track_name=DEFAULT_TRACK)
    assert res_pp.ok is False
    assert res_pp.reason is not None and "axiom" in res_pp.reason

    # Adding a `+ ...` line renders as `++ ...` inside the hunk body.
    add_plus_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,1 +1,3 @@\n"
        " def n : Nat := 1\n"
        "++ 2\n"
        "+theorem bad : False := by sorry\n"
    )
    res_p = validate_candidate_patch(add_plus_diff, track_name=DEFAULT_TRACK)
    assert res_p.ok is False
    assert res_p.reason is not None and "sorry" in res_p.reason

    # Full post-patch reconstruction with base_files avoids false positives on edits
    # inside existing block comments (including `-/` lines or words like `sorry`).
    base_lean = "/- Existing block comment\n   old explanation\n-/\ndef clean : Nat := 1\n"
    comment_edit_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -2,2 +2,2 @@\n"
        "-   old explanation\n"
        "+   notes explaining why no sorry is needed\n"
        " -/\n"
    )
    res_comment_ok = validate_candidate_patch(
        comment_edit_diff,
        track_name=DEFAULT_TRACK,
        base_files={path: base_lean},
    )
    assert res_comment_ok.ok is True

    # Also verify repo_root reconstruction catches breaking out of a block comment!
    repo_file = tmp_path / path
    repo_file.parent.mkdir(parents=True)
    repo_file.write_text(base_lean, encoding="utf-8")
    breakout_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -2,1 +2,3 @@\n"
        "-   old explanation\n"
        "+-/\n"
        "+axiom escaped_comment : False\n"
        "+/-\n"
    )
    res_breakout = validate_candidate_patch(
        breakout_diff,
        track_name=DEFAULT_TRACK,
        repo_root=tmp_path,
    )
    assert res_breakout.ok is False
    assert res_breakout.reason is not None and "axiom" in res_breakout.reason


def test_verify_wrapper_drains_large_stderr_caps_stdout_and_kills_pgid_on_timeout(
    tmp_path: Path,
) -> None:
    """P2-3: 1 MB stderr passes without deadlock; 5 MB stdout & hung pgid terminate cleanly."""
    track = get_track(DEFAULT_TRACK)

    # 1. 1 MB stderr flood before stdout JSON -> completes cleanly without deadlock.
    repo_err, _ = _make_synthetic_repo(tmp_path / "stderr_flood")
    orig_run = (repo_err / "scripts" / "run.py").read_text(encoding="utf-8")
    (repo_err / "scripts" / "run.py").write_text(
        'import sys\nsys.stderr.write("E" * (1024 * 1024))\nsys.stderr.flush()\n' + orig_run,
        encoding="utf-8",
    )
    proc_err = _run_wrapper(repo_err, "--timeout-seconds", "10")
    assert proc_err.returncode == 0, proc_err.stderr
    assert json.loads(proc_err.stdout.strip())["ok"] is True

    # 2. 5 MB stdout flood -> killed immediately on byte cap without deadlock.
    repo_out, _ = _make_synthetic_repo(tmp_path / "stdout_flood")
    (repo_out / "scripts" / "run.py").write_text(
        'import sys\nsys.stdout.write("A" * (5 * 1024 * 1024))\nsys.stdout.flush()\n',
        encoding="utf-8",
    )
    proc_out = _run_wrapper(repo_out, "--timeout-seconds", "10")
    assert proc_out.returncode == 1
    assert proc_out.stdout == ""
    assert "exceeded byte cap" in proc_out.stderr

    # 3. Hung subprocess that spawns a SIGTERM-ignoring grandchild holding pipes open ->
    # internal timeout kills the entire process group (SIGTERM -> SIGKILL).
    repo_hang, _ = _make_synthetic_repo(tmp_path / "hang_pgid")
    pid_file = tmp_path / "grandchild.pid"
    (repo_hang / "scripts" / "run.py").write_text(
        f"""\
import os, pathlib, signal, subprocess, sys, time
child = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
)
pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8")
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(60)
""",
        encoding="utf-8",
    )
    started = time.monotonic()
    proc_hang = _run_wrapper(repo_hang, "--timeout-seconds", "0.5")
    elapsed = time.monotonic() - started
    assert proc_hang.returncode == 1
    assert proc_hang.stdout == ""
    assert "timed out" in proc_hang.stderr
    assert elapsed < 10.0

    assert pid_file.is_file()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Give kernel a brief moment to reap the killed grandchild.
    dead = False
    for _ in range(20):
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            dead = True
            break
        time.sleep(0.05)
    assert dead, f"grandchild pid {grandchild_pid} survived process-group kill"

    # 4. Child environment uses strict allowlist (secrets & PYTHONPATH stripped).
    repo_env, _ = _make_synthetic_repo(tmp_path / "clean_env")
    env_dump = tmp_path / "child_env.json"
    orig_env_run = (repo_env / "scripts" / "run.py").read_text(encoding="utf-8")
    (repo_env / "scripts" / "run.py").write_text(
        f"import json, os, pathlib\n"
        f"pathlib.Path({str(env_dump)!r}).write_text(json.dumps(dict(os.environ)))\n"
        + orig_env_run,
        encoding="utf-8",
    )
    dirty_env = dict(os.environ)
    dirty_env.update(
        {
            "BENCHMARK_INSECURE_LOCAL": "1",
            "GITHUB_TOKEN": "dummy-github-token",
            "GH_TOKEN": "dummy-gh-token",
            "YUKON_TOKEN": "dummy-yukon-token",
            "AWS_SECRET_ACCESS_KEY": "dummy-aws-secret",
            "PYTHONPATH": "/tmp/evil",
            "CUSTOM_UNALLOWLISTED_VAR": "leak",
        }
    )
    proc_env = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            str(repo_env),
            "--track",
            track.track_name,
            "--expected-commit",
            PINNED_BASE_SHA,
        ],
        env=dirty_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_env.returncode == 0, proc_env.stderr
    observed_env = json.loads(env_dump.read_text(encoding="utf-8"))
    for forbidden_key in (
        "BENCHMARK_INSECURE_LOCAL",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "YUKON_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "PYTHONPATH",
        "CUSTOM_UNALLOWLISTED_VAR",
    ):
        assert forbidden_key not in observed_env
    assert "PATH" in observed_env
    assert observed_env["GIT_TERMINAL_PROMPT"] == "0"
    assert observed_env["PYTHONDONTWRITEBYTECODE"] == "1"


# ---------------------------------------------------------------------------
# 9. R2 regression tests: --stage-root PrivateTmp enforcement, SIGTERM cleanup,
#    and form-feed (\x0c) handling in unified-diff reconstruction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden_stage_root",
    [
        "/tmp/yukon-stage-test",
        "/var/tmp/yukon-stage-test",
        "/dev/shm/x",
        "/home/yukon-stage-test",
    ],
)
def test_stage_root_rejects_tmp_and_home_without_opt_in(
    tmp_path: Path,
    forbidden_stage_root: str,
) -> None:
    """P1-2/P3: --stage-root under /tmp, /var/tmp, /dev/shm, or /home fails closed without opt-in."""
    repo, _ = _make_synthetic_repo(tmp_path / "stage_reject")
    proc = _run_wrapper(repo, "--score-only", "--stage-root", forbidden_stage_root)
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "must be outside /tmp, /var/tmp, /dev/shm, and /home" in proc.stderr


def test_stage_root_rejects_inside_baked_repo_and_cleans_up_on_sigterm(tmp_path: Path) -> None:
    """P1-2 & P3: Reject stage-root inside baked repo; SIGTERM cleans stage dir & kills pgid."""
    track = get_track(DEFAULT_TRACK)

    baked, _ = _make_synthetic_repo(tmp_path / "baked_sigterm")
    (baked / ".lake" / "build" / "lib").mkdir(parents=True)
    (baked / "verifier" / ".tools").mkdir(parents=True)

    pid_file = tmp_path / "sigterm_grandchild.pid"
    cwd_file = tmp_path / "sigterm_stage_cwd.txt"
    (baked / "scripts" / "run.py").write_text(
        f"""\
import pathlib, signal, subprocess, sys, time
pathlib.Path({str(cwd_file)!r}).write_text(str(pathlib.Path.cwd().resolve()), encoding="utf-8")
child = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
)
pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8")
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(60)
""",
        encoding="utf-8",
    )
    baked_head = _init_git_repo(baked)

    workdir = tmp_path / "blob_sigterm"
    (workdir / "CommitGolf").mkdir(parents=True)
    (workdir / "CommitGolf" / "Parameters.lean").write_text(VALID_PARAMETERS_LEAN, encoding="utf-8")
    (workdir / "verifier").mkdir(parents=True)
    (workdir / "verifier" / "comparator.json").write_text(VALID_COMPARATOR_JSON, encoding="utf-8")
    shutil.copytree(baked / track.submission_dir, workdir / track.submission_dir)

    # Reject --stage-root pointing inside --baked-repo even with --allow-tmp-stage.
    proc_inside = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            str(workdir),
            "--baked-repo",
            str(baked),
            "--stage-root",
            str(baked / "nested-stage"),
            "--allow-tmp-stage",
            "--track",
            DEFAULT_TRACK,
            "--expected-commit",
            baked_head,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_inside.returncode == 1
    assert proc_inside.stdout == ""
    assert "must not be inside --baked-repo" in proc_inside.stderr

    # Launch wrapper in overlay mode and send SIGTERM once child & grandchild are active.
    stage_parent = tmp_path / "sigterm_stage_parent"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            str(WRAPPER_PATH),
            "--repo",
            str(workdir),
            "--baked-repo",
            str(baked),
            "--stage-root",
            str(stage_parent),
            "--allow-tmp-stage",
            "--track",
            DEFAULT_TRACK,
            "--expected-commit",
            baked_head,
            "--timeout-seconds",
            "30",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not pid_file.is_file() or not cwd_file.is_file():
            assert proc.poll() is None, "wrapper exited unexpectedly before SIGTERM"
            assert time.monotonic() < deadline, "timed out waiting for staged child to start"
            time.sleep(0.05)

        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        staged_cwd = Path(cwd_file.read_text(encoding="utf-8").strip())
        assert staged_cwd.is_relative_to(stage_parent.resolve())
        assert staged_cwd.is_dir()

        proc.send_signal(signal.SIGTERM)
        stdout_text, stderr_text = proc.communicate(timeout=15)
        assert proc.returncode == 128 + signal.SIGTERM
        assert stdout_text == ""
        assert "terminated by signal" in stderr_text

        # Staging directory must be completely removed on SIGTERM.
        assert not staged_cwd.exists()
        assert list(stage_parent.iterdir()) == []

        # SIGTERM-ignoring grandchild must have been killed via process-group termination.
        dead = False
        for _ in range(30):
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            time.sleep(0.05)
        assert dead, f"grandchild pid {grandchild_pid} survived SIGTERM cleanup"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_diff_reconstruction_preserves_form_feed_lines() -> None:
    """P3: Form feed (\\x0c) in base_text does not break unified-diff hunk context matching."""
    path = "submission-commit-golf-64-32-pareto/CommitGolfCandidate/FastTree.lean"
    base_text = "def before : Nat := 1\n-- page break \x0c marker\ndef target : Nat := 2\n"

    clean_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,3 +1,3 @@\n"
        " def before : Nat := 1\n"
        " -- page break \x0c marker\n"
        "-def target : Nat := 2\n"
        "+def target : Nat := 3\n"
    )
    res_clean = validate_candidate_patch(
        clean_diff,
        track_name=DEFAULT_TRACK,
        base_files={path: base_text},
    )
    assert res_clean.ok is True, res_clean.reason

    cheat_diff = (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,3 +1,4 @@\n"
        " def before : Nat := 1\n"
        " -- page break \x0c marker\n"
        " def target : Nat := 2\n"
        "+axiom cheat : False\n"
    )
    res_cheat = validate_candidate_patch(
        cheat_diff,
        track_name=DEFAULT_TRACK,
        base_files={path: base_text},
    )
    assert res_cheat.ok is False
    assert res_cheat.reason is not None and "axiom" in res_cheat.reason


_MIXED_TERMS = (
    '"{"',
    'if true then "{" else "ok"',
    's!"{1}" ++ "{"',
    'r#"}"# ++ "{"',
    "String.singleton '}' ++ \"{\"",
    '"{" /- } " /- nested -/ -/',
    '"{" -- } "\n    ',
)


def _mixed_source(term: str) -> str:
    return (
        'def g : String := s!"{ let x := ' + term + '; (throwError "{"/-"}" : Unit) }"\n'
        'axiom cheat : False\n-- -/ }"\n'
    )


@pytest.mark.parametrize("term", _MIXED_TERMS)
def test_mixed_interpolation_rejected(term: str) -> None:
    source = _mixed_source(term)
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_join_work_is_bounded() -> None:
    class CountChunks:
        reads = 0

        def __len__(self) -> int:
            return 100_000

        def __getitem__(self, key: int | slice) -> str | list[str]:
            if isinstance(key, slice):
                count = len(range(*key.indices(len(self))))
                self.reads += count
                return ["x"] * count
            self.reads += 1
            return "x"

    wrapper = _load_wrapper_module()
    chunks = CountChunks()
    out: list[str] = []
    wrapper._append_join_overlap(out, (chunks, 1), int)
    assert len(out) == 512
    assert 512 <= chunks.reads <= 513


@pytest.mark.parametrize("prefix", ["x!", "℀", "x₀", "xᵢ", "xⱼ", "xℏ"])
def test_lean_identifier_raw_boundary(prefix: str) -> None:
    source = f'def a := {prefix}r"\\"\n/- "\naxiom cheat : False\n-- -/\n'
    assert scan_lean_source(source)
    wrapper = _load_wrapper_module()
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")
    clean = 'def a : Nat := panic! r"\\"\n'
    assert not scan_lean_source(clean)
    wrapper.scan_lean_source(clean, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize("body", ["{", "{}", "{x}", "value = {1 + 2}"])
def test_many_harmless_brace_strings(body: str) -> None:
    # Exercise speculation as well as the marker-free fast path tested below.
    source = "-- sorry\n" + "".join(f'def x{i} := "{body}"\n' for i in range(1500))
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_lean_id_rest_ranges() -> None:
    wrapper = _load_wrapper_module()
    for ch in "A0_'!?αωΑΩϊϻἀ\u1ffe℀⅏𝒜𝖟ÀÿĀſ₀₉ₐₜᵢᵪⱼ":
        assert wrapper._LEX_INTEREST_RE.fullmatch("x" + ch), ch
    for ch in "λΠΣ\u00d7÷²中.\u1fff\u20ff\u2150\U0001d49b\U0001d5a0\u208a\u209d\u1d6b":
        assert not wrapper._LEX_INTEREST_RE.fullmatch("x" + ch), ch


def test_generated_scanner_parity() -> None:
    wrapper = _load_wrapper_module()
    corpus = [_mixed_source(term) for term in _MIXED_TERMS]
    for prefix in (
        "",
        "s!",
        "m!",
        "f!",
        "throwError ",
        "custom!",
        "panic!",
        "x!r",
        "℀r",
        "panic!r",
    ):
        for body in ("{", "{x}", "{sorry}", '{"/-"}', *_MIXED_TERMS, "\\", "\\{"):
            for suffix in (
                "",
                'axiom cheat : False\n-- -/ }"',
                "def x := 1",
                "private\naxioms a : False",
            ):
                corpus.append(f'def g := {prefix}"{body}"\n{suffix}\n')
    for source in corpus:
        try:
            wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")
        except wrapper.VerificationError as exc:
            reason = str(exc).removeprefix("Solution.lean: ")
        else:
            reason = ""
        issues = scan_lean_source(source)
        assert (issues[0].removeprefix("Solution.lean: ") if issues else "") == reason, source


def test_ambiguous_nested_brace_and_excessive_speculation_fail_closed() -> None:
    wrapper = _load_wrapper_module()
    for source in (
        'def g := s!"{ "{x}" }"',
        'def g := throwError "{ "{x}" }"',
        'def g := throwError "' + "{" * 65 + "x" + "}" * 65 + '"',
    ):
        source += "\n-- sorry\n"
        assert scan_lean_source(source)
        with pytest.raises(wrapper.VerificationError):
            wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize("operator", ["!", "!!", "true && !", "!?", "1!", "'x'!"])
@pytest.mark.parametrize("literal", ['r"\\".isEmpty', "'\"'.isDigit"])
@pytest.mark.parametrize("declaration", ["axiom cheat : False", "theorem t : False := sorry"])
def test_operator_before_literal(operator: str, literal: str, declaration: str) -> None:
    source = f'def a : Bool := {operator}{literal}\n{declaration}\n-- "\n'
    wrapper = _load_wrapper_module()
    expected = "axiom" if declaration.startswith("axiom") else "sorry"
    assert any(expected in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match=expected):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        'def lb := "{"\ntheorem foo {n : Nat} : n = n := rfl\n',
        r'def j := "{\"a\": {\"b\": 1}}"',
        'def f (xs : List String) := s!"{xs.map (fun x => "{" ++ x ++ "}")}"',
        'def x := "{"\n' * 65 + 'def y := "}"\n',
        'def x (y : String) := "{" ++ y ++ "}"\n' * 1500,
    ],
    ids=["implicit", "json", "map", "deep", "concatenated"],
)
def test_harmless_brace_files(source: str) -> None:
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_qualified_panic_is_not_a_literal_boundary() -> None:
    source = 'def a := ns.panic!r"\\"\n/- "\naxiom cheat : False\n-- -/\n'
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_continuation_exhaustion_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    wrapper = _load_wrapper_module()
    literal = '"{" ++ "}"'
    source = "def x := " + literal + "\ndef y := 42\n-- sorry\n"
    # Spend exactly the first reading, leaving no budget for the join.
    for module in (wrapper, sys.modules[scan_lean_source.__module__]):
        monkeypatch.setattr(module, "_SPECULATIVE_MIN_BUDGET", len(literal))
        monkeypatch.setattr(module, "_SPECULATIVE_BUDGET_FACTOR", 0)
    assert any("backtracking" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="backtracking"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_whitespace_join_is_compact() -> None:
    wrapper = _load_wrapper_module()
    charges: list[int] = []
    out: list[str] = []
    wrapper._append_join_overlap(out, ([" " * 2000, "\n" * 2000, "x"], 0), charges.append)
    assert out == [" ", "\n", "x"]
    assert charges == [1, 1, 1]


@pytest.mark.parametrize(
    "declaration",
    [
        "private\naxioms bad : False",
        "initialize x := 0",
        "private\nbuiltin_initialize x := 0",
        "theorem t := by decide\n+native",
        "def «x» := 0",
        "set_option\ndebug.skipKernelTC true",
        "run_meta pure ()",
    ],
)
def test_speculative_markers_cover_stripped_rules(declaration: str) -> None:
    source = 'def g := throwError "{"/-"}"\n' + declaration + "\n-- -/\n"
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize("operator", ["''", "⁻¹'"])
@pytest.mark.parametrize("space", ["", " "])
@pytest.mark.parametrize("operand", ["{'\"'}", '"\'"'])
def test_image_operator_preserves_literal_boundaries(
    operator: str, space: str, operand: str
) -> None:
    source = f"import Mathlib\ndef S := id {operator}{space}{operand}\n"
    wrapper = _load_wrapper_module()
    if not space:
        # The final prime can start a character literal without Mathlib.
        assert any("ambiguous Lean primed operator" in issue for issue in scan_lean_source(source))
        with pytest.raises(wrapper.VerificationError, match="ambiguous Lean primed operator"):
            wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")
        return
    assert not scan_lean_source(source)
    wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")
    for declaration, expected in (
        ("axiom cheat : False", "axiom"),
        ("theorem t : False := sorry", "sorry"),
    ):
        bad = source + declaration + '\n-- "\n'
        assert any(expected in issue for issue in scan_lean_source(bad))
        with pytest.raises(wrapper.VerificationError, match=expected):
            wrapper.scan_lean_source(bad, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "command",
    [
        "theorem foo {n : Nat} (h : n = n) : 1 = 1 := by decide",
        "set_option maxRecDepth 2000\ntheorem foo {n : Nat} : n = n := rfl",
    ],
)
def test_brace_string_with_permitted_commands(command: str) -> None:
    source = 'def lb := "{"\n' + command + "\n"
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "command",
    [
        "theorem t := by decide +native",
        "theorem t := by decide (native := true)",
        "set_option debug.skipKernelTC true",
    ],
)
def test_brace_string_still_checks_forbidden_commands(command: str) -> None:
    wrapper = _load_wrapper_module()
    for prefix, tail in [('def lb := "{"\n', ""), ('def g := throwError "{"/-"}"\n', "-- -/\n")]:
        source = prefix + command + "\n" + tail
        assert scan_lean_source(source)
        with pytest.raises(wrapper.VerificationError):
            wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        'def y := ns.s!"{"\n',
        'def y := .s!"{"\n',
    ],
)
def test_qualified_interpolator_name_is_ordinary(source: str) -> None:
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "expression",
    [
        "#[1][0]'{'\"'}",
        "f \u00d7'{'\"'}",
        "f ⊕'{'\"'}",
        *(
            f'infixl:{num}r"\\" => HAdd.hAdd'
            for num in ("65", "0x41", "6_5", "0b11", "0o77", "1e5", "1.2e-3")
        ),
    ],
)
def test_literal_after_operator_char_or_number(expression: str) -> None:
    source = expression + '\naxiom cheat : False\n-- "\n'
    wrapper = _load_wrapper_module()
    expected = "axiom" if expression.startswith("infixl") else "ambiguous Lean primed operator"
    assert any(expected in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match=expected):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        "def f : Id Int := do let x <--(sorry : Int); return x\n",
        "def S := {x : Int //-x = x}\naxiom cheat : False\n-- -/\n",
        'def foo.r := 1\n@[deprecated foo.r"\\" /- "] def b := 1\naxiom cheat : False\n-- -/\n',
    ],
)
def test_operators_and_dotted_names_preserve_code(source: str) -> None:
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize("prefix", ["", ".", "ns.", "a.b.", "`"])
@pytest.mark.parametrize("suffix", ['"ok"', '"\\"', '#"ok"#', '##"ok"##', "#"])
def test_ambiguous_panic_raw_literal_rejected(prefix: str, suffix: str) -> None:
    source = f"def a : Nat := {prefix}panic!r{suffix}\n"
    wrapper = _load_wrapper_module()
    assert any("panic!r" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="panic!r"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        'def a := panic!r"\\" ++ "\naxiom cheat : False\n-- "\n',
        'def a := ns.panic!r"\\" ++ "\naxiom cheat : False\n-- "\n',
        'def a := throwError "{panic!r"ok"}"\n',
    ],
)
def test_panic_raw_readings_fail_closed(source: str) -> None:
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        'def a : Nat := panic! "plain"\n',
        'def a : Nat := panic!"plain"\n',
        'def a : Nat := panic! r"plain"\n',
        "def a := panic!result\n",
        'def a := mypanic!r"ok"\n',
        '-- panic!r"test"\ndef a := 42\n',
        'def a := r#"panic!r"test""#\n',
    ],
)
def test_unambiguous_panic_forms(source: str) -> None:
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        # Differential corpus seed 1, input 7926.
        'def g := panic!r"\\"x₀!\'"\'1\naxiom cheat : False\n-- "\n',
        # Differential corpus seed 12, input 14395.
        'def g := panic!r"\\"panic!s!"{\naxiom cheat : False\n-- "\n',
        # Differential corpus seed 1, input 36505.
        'def g := [0]!panic!r"\\"\'{\'"\naxiom cheat : False\nr"x!r"\\""#\n',
        # Differential corpus seed 4, input 31164.
        'def g :=  panic!r"\\"℀!\'"\'\naxiom cheat : False\nfoo.; -- }"\n\n',
    ],
)
def test_generated_panic_regressions(source: str) -> None:
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "prefix",
    [
        'def x := 1 <<<-- "\n  2',
        'def x := f =<<-- "\n  2',
        'def x := 1 ...<-- "\n  2',
        'theorem p : True \\//- " -/ False := Or.inl trivial',
        "def x := f '\n' '\"'",
        "import Mathlib\ndef x := id ∘'\n'\"'.k",
        "infixl:65 \" +' \" => f\ndef x := id +'\n'\"'.k",
        "infixl:65 \" ⁿ' \" => f\ndef x := a ⁿ'{'\"'}",
    ],
)
@pytest.mark.parametrize(
    "declaration",
    [
        "axiom cheat : False",
        "theorem t : False := sorry",
        "theorem t : True := by decide +native",
    ],
)
def test_operator_boundary_cannot_hide_declaration(prefix: str, declaration: str) -> None:
    source = prefix + "\n" + declaration + '\n-- "\n'
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "prefix",
    [
        'import Lean\nopen Lean in\ndef f (y : Nat) := throwErrorAt (y).r"\\"x!s!"',
        'import Lean\n@[deprecated `r"\\"x!s!"] def b := 1',
        'def panic!r := 1\n@[deprecated panic!r"\\"x!s!"] def b := 1',
        'def f := y.1e5r"\\"x!s!"',
        'def f := .1e5r"\\"x!s!"',
    ],
)
def test_field_or_quoted_name_is_not_raw_string(prefix: str) -> None:
    source = prefix + '\naxiom cheat : False\n-- {"\n'
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        "def p : Prop := True \\/-- x\n  False\naxiom cheat : False\n-- -/\n",
        '@[deprecated panic!r"\\" /- "] def b := 1\naxiom cheat : False\n-- -/ "\n',
    ],
)
def test_comment_like_tokens_preserve_declarations(source: str) -> None:
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "expression", ["x <--(1 : Int)", "{x : Int //-x = x}", "'\n'", "ⁿ'a'", "²'a'"]
)
def test_ambiguous_operator_or_literal_is_fatal(expression: str) -> None:
    wrapper = _load_wrapper_module()
    for source in (
        f"def x := {expression}\n",
        'def x := throwError "{' + expression + '}"\n-- sorry\n',
    ):
        assert any("ambiguous" in issue for issue in scan_lean_source(source))
        with pytest.raises(wrapper.VerificationError, match="ambiguous"):
            wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        'def x : Nat := panic!"{"',
        'def x : Nat := panic!s!"{1}"',
        "def f : Id Int := do let x <- -(1 : Int); return x",
        "def S := {x : Int // -x = x}",
        'def x := a..r"\\"',
        "import Mathlib\ndef q := f ∘' g",
        "theorem p : True /\\ True := ⟨trivial, trivial⟩",
        "def x := '\\n'",
    ],
)
def test_unambiguous_operator_and_literal_controls(source: str) -> None:
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "prefix",
    [
        'theorem p : True /\\/- " -/ True := ⟨trivial, trivial⟩',
        "import Lean\ndef q : Lean.MacroM (Lean.TSyntax `term) := `(id ∘'\"')",
        'prefix:max "+." => String.length\ndef b := +.r"\\"',
        'prefix:max "+`" => String.length\ndef b := +`r"\\"',
        'import Mathlib\nimport Lean\ndef q : Lean.MacroM (Lean.TSyntax `term) := `(Nat →.r"\\")',
        'import Mathlib\nsyntax "k" term str : term\ndef q := `(k Nat →.1e5r"\\")',
        "import Lean\ndef q := `(throwErrorAt '\r\n'\"'\")",
    ],
)
@pytest.mark.parametrize(
    "declaration",
    ["axiom cheat : False", "theorem t : False := sorry", "theorem t : True := by decide +native"],
)
def test_import_dependent_tokens_cannot_hide_code(prefix: str, declaration: str) -> None:
    source = prefix + "\n" + declaration + '\n-- "\n'
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "expression",
    [
        "p /\\/- c -/ q",
        "p /\\//- c -/ q",
        "f ∘'a'",
        "id ∘'\n'\"'.k",
        "id ∘'\r\n'\"'.k",
        '(y).r"a"',
        '`r"a"',
        '(y).r#"a"#',
        '`r##"a"##',
        'foo.r"a"',
        "x.1e5",
        "x.2\u03b1",
        "'\r\n'",
    ],
)
def test_import_dependent_readings_reject(expression: str) -> None:
    source = "def x := " + expression
    wrapper = _load_wrapper_module()
    assert any("ambiguous" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="ambiguous"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "expression", ["p /\\/- c -/ q", "f ∘'a'", '(y).r"a"', '`r"a"', "x.1e5", "'\r\n'"]
)
def test_import_dependent_refusals_are_fatal_in_speculation(expression: str) -> None:
    source = '-- sorry\ndef g := throwError "{' + expression + '}"\n'
    wrapper = _load_wrapper_module()
    assert any("ambiguous" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="ambiguous"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    ("atom", "expression"),
    [
        ("+foo", '1 +foor#"""#'),
        ("(foo", '(foor#"""#)'),
        ("foo+a", '1 foo+ar#"""#'),
        ("#a!", '1 #a!r#"""#'),
        ("+foo", '1 +foor"text"'),
        ("+foo", '1 +foos!"{1}"'),
        ("#a!", "1 #a!'\"'"),
    ],
)
def test_custom_token_before_literal(atom: str, expression: str) -> None:
    declaration = (
        'notation "(foo" x ")" => x'
        if atom == "(foo"
        else f'infixl:65 " {atom} " => fun (a : Nat) (_b : String) => a'
    )
    source = f"{declaration}\ndef a := {expression}\naxiom cheat : False\n" + r'def b := "\""'
    wrapper = _load_wrapper_module()
    assert any("ambiguous" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="ambiguous"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    ("prefix", "tail"),
    [
        ("#eval!'\"'", '-- "'),
        ('#eval!r"\\"', '-- "'),
        (
            'open Int in\nmacro "k " x:term:lead c:char : term => `(($x, $c))\n'
            "open Int in\ndef x : Int \u00d7 Char := k -[3+1]'\"'",
            '-- "',
        ),
        ('infixl:65 " <-/ " => Int.sub\ndef b : Int := 1 <-/- 1', "-- -/"),
    ],
)
@pytest.mark.parametrize(
    "declaration",
    ["axiom cheat : False", "theorem t : False := sorry", "theorem t : True := by decide +native"],
)
def test_base_first_reading_guards_command_and_operator_boundaries(
    prefix: str, tail: str, declaration: str
) -> None:
    source = f"{prefix}\n{declaration}\n{tail}\n"
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_base_first_reading_can_veto_numeric_raw_literal() -> None:
    source = 'def x := a..1.2e3r"\\"'
    wrapper = _load_wrapper_module()
    assert any("unterminated" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="unterminated"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_frozen_base_first_reading_veto() -> None:
    # Recorded at 0801e14 with _lex_lean_core(strip_strings=True) followed by
    # _check_stripped_lean_code, without speculative readings. Each group of
    # four verdicts corresponds to one fragment paired with each tail in order.
    # A = accepted there (no constraint here), R = must still reject.
    fragments = ('r"\\"', "'\"'", 'r#"x"y"#', '"{sorry}"', '"{1}"', "/- 1", '"/--"', '"ok"')
    tails = (
        '\naxiom cheat : False\n-- "\n',
        "\nby sorry\n-- -/\n",
        '\nby decide +native\n-- "\n',
        "\ndef x := 1\n",
    )
    recorded = {
        "#eval!": "RRRA RRRA RRRA RRRA RRRA RARR RRRA RRRA",
        "x!": "RRRA RRRA RRRA RRRA RRRA RARR RRRA RRRA",
        "x?": "ARAR ARAR ARAR RRRA RRRA RARR RRRA RRRA",
        "x₀": "ARAR ARAR ARAR RRRA RRRA RARR RRRA RRRA",
        "℀": "RRRA RRRA RRRA RRRA RRRA RARR RRRA RRRA",
        "ns.": "RRRA RRRA RRRA RRRA RRRA RARR RRRA RRRA",
        "-[3+1]": "RRRA RRRA RRRA RRRA RRRA RARR RRRA RRRA",
        "1 <-": "RRRA RRRA RRRA RRRA RRRA RRRR RRRA RRRA",
        "foo": "ARAR ARAR ARAR RRRA RRRA RARR RRRA RRRA",
        "1.2e3": "ARAR ARAR ARAR RRRA RRRA RARR RRRA RRRA",
        "s!": "RRRA RRRA RRRA RRRR RRRA RARR RRRA RRRA",
        "": "RRRA RRRA RRRA RRRA RRRA RARR RRRA RRRA",
    }
    wrapper = _load_wrapper_module()
    for prefix, verdicts in recorded.items():
        cases = (prefix + fragment + tail for fragment in fragments for tail in tails)
        for source, verdict in zip(cases, verdicts.replace(" ", ""), strict=True):
            if verdict == "R":
                assert scan_lean_source(source), source
                with pytest.raises(wrapper.VerificationError):
                    wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


_BASE_INTERP_MACRO = (
    'open Int in\nmacro "k " x:term:lead c:char : term => `(($x, $c).1)\nopen Int in\n'
)
_BASE_INTERP_PREFIX = 'def a : IO Unit := println! "{\'"\'}"\n-- " /-\n'


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_BASE_INTERP_PREFIX + "#eval!'\"'", '-- "\n-- -/'),
        (_BASE_INTERP_PREFIX + '#eval!r"\\"', '-- "\n-- -/'),
        (_BASE_INTERP_MACRO + 'def x : IO Unit := println! "{k -[3+1]\'"\'}"', '-- "'),
        (
            "import Lean\n"
            + _BASE_INTERP_MACRO
            + 'open Lean in\ndef x : MetaM Unit := throwError "{k -[3+1]\'"\'}"',
            '-- "',
        ),
        ('def a := "{"\n#eval!\'"\'', '-- "'),
    ],
    ids=["continuation-char", "continuation-raw", "println", "throwError", "plain-brace"],
)
def test_frozen_full_base_forbidden_readings(before: str, after: str) -> None:
    """All generated cases expose a live token and were rejected by full 0801e14."""
    wrapper = _load_wrapper_module()
    for declaration, expected in (
        ("axiom cheat : False", "axiom"),
        ("theorem t : False := sorry", "sorry"),
        ("theorem t : True := by decide +native", "native decide"),
    ):
        source = f"{before}\n{declaration}\n{after}\n"
        if "#eval!" in before:
            expected = "ambiguous Lean command before literal"
        if "-[3+1]" in before:
            expected = "ambiguous Lean primed operator"
        assert any(expected in issue for issue in scan_lean_source(source)), source
        with pytest.raises(wrapper.VerificationError, match=expected):
            wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize("command", ["", "theorem ok : True := by decide\n"])
def test_dual_lexer_clean_interpolations(command: str) -> None:
    wrapper = _load_wrapper_module()
    for source in (
        'def a : IO Unit := println! "{1 + 1}"\n',
        'def b := s!"result: {1 + 1}"\n',
        "".join(f'def x{i} (y : String) := "{{" ++ y ++ "}}"\n' for i in range(1500)),
        "".join(f'def x{i} := "{{a}}"\n' for i in range(1500)),
    ):
        assert not scan_lean_source(source + command)
        wrapper.scan_lean_source(source + command, local_modules=set(), label="Solution.lean")


def test_frozen_lexer_token_boundaries_and_limits() -> None:
    """Pin independent behavior that the other lexer can mask in the full scan."""
    for module in (_load_wrapper_module(), sys.modules[scan_lean_source.__module__]):
        for prefix in ("s", "m", "f"):
            source = prefix + '!"{1 + 2}"'
            chunks, end = module._base_lex(source)
            assert end == len(source)
            assert "".join(chunks) == prefix + "  1 + 2  "
        chunks, _ = module._base_lex("a/-first\nsecond\n-/x")
        assert "".join(chunks) == "a\n\nx"
        with pytest.raises(ValueError, match="unterminated Lean string literal"):
            module._base_lex('x?r"\\"')
        with pytest.raises(ValueError, match="excessive Lean string interpolation nesting"):
            module._base_lex('s!"{' * 65 + "1" + '}"' * 65)


@pytest.mark.parametrize(
    "source",
    [
        'def a := f 0x1r"\\"\ndef b := g [1]\'"\'\nrun_cmd Lean.logInfo "bypass"\naxiom cheat : False\n-- "',
        "infixl:65 \" +' \" => fun (a : Nat) (b : Char) => a\ndef x := 1 +''\"'\naxiom cheat : False\n-- \"",
        *(f"def x := 1 {op}'\"'" for op in ("\u00d7", "⊕", "⁻¹")),
        "theorem t : True := by decide" + " +revert" * 75 + " +native",
        "theorem t : True := by decide (config := { kernel := ((false)), native := true })",
        *(f"def x := 1 {op} -/" for op in ("+/-(1)", "+/- 2", "*/- 2", "=/- 2", "+-- 2")),
        "#check Lean.addAndCompile",
        "#check Lean.Elab.Command.elabCommand",
    ],
)
def test_scanner_rejects_ambiguous_tokens_and_native_options(source: str) -> None:
    wrapper = _load_wrapper_module()
    assert scan_lean_source(source)
    with pytest.raises(wrapper.VerificationError):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


def test_scanner_allows_comment_boundaries_and_false_native_option() -> None:
    source = (
        "def alternative := 1 /- ok -/\ndef native_foo := (/- ok -/ alternative/- ok -/)\n"
        "theorem t : True := by decide (config := { native := false })\n"
    )
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")


_CHEAT_COMMENT = "\naxiom cheat : False\n-- -/\n"
_CHEAT_STRING = '\naxiom cheat : False\n-- "\n'


@pytest.mark.parametrize(
    "source",
    [
        'infixl:65 " +\' " => fun (a : Nat) (b : String) => a\ndef x := 1 +\'"\'\n++ "'
        + _CHEAT_STRING,
        'infixl:65 " )/" => fun (a _b : Int) => a\ndef x1 := (1 : Int) )/- 2' + _CHEAT_COMMENT,
        'notation "[" x "]/ " y => x\ndef a := [1]/-1' + _CHEAT_COMMENT,
        'notation "(/ " x ")" => x\ndef a := (/-1)' + _CHEAT_COMMENT,
        "infixl:65 \" +'/\" => fun (a _b : Int) => a\ndef a := 1 +'/- 2" + _CHEAT_COMMENT,
        'infixl:65 " x/" => fun (a _b : Int) => a\ndef a := 1 x/- 2' + _CHEAT_COMMENT,
        'infixl:65 " +\\" " => fun (a _b : Int) => a\ndef a := 1 +" 2' + _CHEAT_STRING,
        # Escapes, raw atoms and number-adjacent commands declare the same token.
        'infixl:65 " x\\x2f" => fun (a _b : Int) => a\ndef a := 1 x/- 2' + _CHEAT_COMMENT,
        'infixl:65 " x/\\n" => fun (a _b : Int) => a\ndef a := 1 x/- 2' + _CHEAT_COMMENT,
        'infixl:65 r" x/" => fun (a _b : Int) => a\ndef a := 1 x/- 2' + _CHEAT_COMMENT,
        'def y := 1infixl:65 " x/" => fun (a _b : Int) => a\ndef a := 1 x/- 2' + _CHEAT_COMMENT,
        'infixl:65 " x-" => fun (a _b : Int) => a\ndef a := 1 x--2 axiom cheat : False\n',
        # Tokens can also end in an apparent raw or interpolation prefix.
        'infixl:65 " +r" => fun (a : Nat) (_b : String) => a\ndef a := 1 +r"\\"++"' + _CHEAT_STRING,
        'infixl:65 " +s!" => fun (a : Nat) (_b : String) => a\n'
        'def a := 1 +s!"{1/- "\naxiom cheat : False\n-- -/ }"\n',
        'prefix:max "s!\\"" => fun (a : Nat) => a\ndef a := s!" 1' + _CHEAT_STRING,
        'notation "(\'" x ")" => (x : String)\ndef a := (\'"\' ++ ")' + _CHEAT_STRING,
        # Built-in commands end before an adjacent literal.
        "#eval'\"'" + _CHEAT_STRING,
        '#evalr"\\"' + _CHEAT_STRING,
    ],
)
def test_custom_tokens_cannot_desync_literals_or_comments(source: str) -> None:
    wrapper = _load_wrapper_module()
    assert any("ambiguous" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="ambiguous"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "config",
    [
        "native := false || true",
        "native := false\n|| true",
        "native := false.not",
        "native := false |> not",
        "native : Bool := true",
        "native",
        "kernel := false, native",
        "native, kernel := false",
        "kernel := false, native, revert := true",
        "kernel := false\n  native",
        "c with native",
    ],
)
def test_native_option_requires_terminated_false(config: str) -> None:
    source = f"theorem t : 1 + 1 = 2 := by decide (config := {{ {config} }})\n"
    wrapper = _load_wrapper_module()
    assert any("native decide" in issue for issue in scan_lean_source(source))
    with pytest.raises(wrapper.VerificationError, match="native decide"):
        wrapper.scan_lean_source(source, local_modules=set(), label="Solution.lean")


@pytest.mark.parametrize(
    "source",
    [
        "theorem t : 1 + 1 = 2 := by decide (config := { native := false })\n",
        "theorem t : 1 + 1 = 2 := by decide (config := { kernel := false, native := false })\n",
        "theorem t : 1 + 1 = 2 := by decide (config := { native := false, kernel := true })\n",
        "theorem t : 1 + 1 = 2 := by decide (native := false)\n",
        "theorem t : 1 + 1 = 2 := by decide -native\n",
        'infixl:65 " +++ " => Nat.add\nnotation "W" => (1 : Nat)\ndef s := "a/b"\n',
        'infixl:70 " / " => Nat.add\ndef a := 4 / 2 -- c\n',
        'def path := "a/"\ndef quote := "\\""\n',
        "def a := /- x -//- y -/ 1\ndef c := ['a', '\"']\n",
    ],
)
def test_terminated_native_false_and_safe_tokens_are_allowed(source: str) -> None:
    assert not scan_lean_source(source)
    _load_wrapper_module().scan_lean_source(source, local_modules=set(), label="Solution.lean")
