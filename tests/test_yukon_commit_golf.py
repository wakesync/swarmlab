"""Offline unit and adversarial tests for problems/yukon-commit-golf and its adapter."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from swarmlab.adapters.yukon_commit_golf import (
    COMMIT_GOLF_TRACKS,
    DEFAULT_TRACK,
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
