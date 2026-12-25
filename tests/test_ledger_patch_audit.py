"""Tests for offline retroactive ledger patch and anti-vacuity regression auditor."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from swarmlab.contracts import ed25519
from swarmlab.contracts.fp2 import FP2_FAST, FP2_INDEX
from swarmlab.contracts.hashing import compute_attempt_id, sha256_text
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
)
from swarmlab.sandbox.ledger_patch_audit import (
    EXIT_CLI_IO_ERROR,
    AuditVerdict,
    LedgerAuditInputError,
    StrictJsonError,
    audit_ledger_patches,
)
from witness_signing import WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_ledger_patches.py"
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
BASE_SHA = "a" * 40
OTHER_KEY = ed25519.keypair_from_seed(bytes(range(32)))

CLEAN_RUST_DIFF = (
    "diff --git a/proved/fast/src/verify.rs b/proved/fast/src/verify.rs\n"
    "--- a/proved/fast/src/verify.rs\n"
    "+++ b/proved/fast/src/verify.rs\n"
    "@@ -1,3 +1,3 @@\n"
    " fn verify_fast(x: u64) -> u64 {\n"
    "-    x.wrapping_add(1)\n"
    "+    x.wrapping_add(2)\n"
    " }\n"
)


def _trusted_write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o644)
    return path


def _write_jsonl(path: Path, events: list[dict[str, object]]) -> Path:
    body = "".join(json.dumps(event, sort_keys=True) + "\n" for event in events)
    return _trusted_write(path, body)


def _problem(
    problem_id: str = FP2_INDEX,
    *,
    allowed_paths: tuple[str, ...] = ("proved/**", "src/**"),
    frozen_paths: tuple[str, ...] = ("verifier/**", "tests/**"),
    base_sha: str = BASE_SHA,
) -> ProblemSpec:
    return ProblemSpec(
        problem_id=problem_id,
        title="Retroactive audit test problem",
        description="Deterministic synthetic problem for offline audit tests.",
        repo_url="https://example.invalid/swarmlab-audit",
        base_sha=base_sha,
        allowed_paths=allowed_paths,
        frozen_paths=frozen_paths,
        verifier=VerifierSpec(
            command=("python3", "-B", "verifier/run.py", "--json"),
            timeout_seconds=60,
            metric_key="verify_wall_s",
            direction=MetricDirection.MINIMIZE,
        ),
        baseline_metric=1.0,
    )


def _attempt(
    problem: ProblemSpec,
    patch_diff: str,
    *,
    contributor_id: str = "worker-1",
    hypothesis: str = "Optimize inner loop",
    base_sha: str | None = None,
    created_at: datetime = NOW,
) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=base_sha or problem.base_sha,
        contributor_id=contributor_id,
        model=ModelInfo(family="test", model_name="test-model"),
        hypothesis=hypothesis,
        patch_diff=patch_diff,
        created_at=created_at,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    *,
    verdict: Verdict = Verdict.PASS,
    metric_value: float | None = 0.85,
    signed: bool = True,
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    base_sha: str | None = None,
    patch_sha256: str | None = None,
    daemon_id: str = "witness-1",
) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric_value if verdict is Verdict.PASS else None,
        metrics={"verify_wall_s": metric_value}
        if verdict is Verdict.PASS and metric_value is not None
        else {},
        evidence_level=EvidenceLevel.LIMITED if verdict is Verdict.PASS else EvidenceLevel.UNTESTED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.25,
        environment_digest="e" * 64,
        replayed_from_base_sha=base_sha or problem.base_sha,
        verified_at=NOW,
        daemon_id=daemon_id if signed else None,
        patch_sha256=patch_sha256,
    )
    if signed and verdict in (
        Verdict.PASS,
        Verdict.FAIL,
        Verdict.REJECTED_VACUOUS,
        Verdict.TIMEOUT,
    ):
        signed_rec = sign_receipt(draft, problem, attempt, key=key, hostile=())
        if patch_sha256 is not None:
            signed_rec = seal(signed_rec.model_copy(update={"patch_sha256": patch_sha256}))
        return signed_rec
    return seal(draft)


def _event(kind: str, model_or_dict: BaseModel | dict[str, object]) -> dict[str, object]:
    if isinstance(model_or_dict, dict):
        return {"kind": kind, "record": model_or_dict}
    return {"kind": kind, "record": model_or_dict.model_dump(mode="json")}


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_clean_ledger_with_signed_receipt(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    rec = _receipt(spec, att, signed=True)
    ledger = _write_jsonl(
        tmp_path / "ledger.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", rec),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": att.attempt_id,
                    "receipt_id": rec.receipt_id,
                    "problem_id": spec.problem_id,
                    "verdict": "pass",
                    "promoted": True,
                },
            ),
        ],
    )

    report = audit_ledger_patches(ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert report.verdict is AuditVerdict.CLEAN
    assert report.exit_code == 0
    assert report.counts.promoted_or_passing_attempts == 1
    assert report.counts.promoted_or_passing_clean == 1
    assert report.counts.promoted_or_passing_flagged == 0
    assert report.promoted_or_passing[0].signature_status == "verified"
    assert CLEAN_RUST_DIFF not in report.to_json()
    assert CLEAN_RUST_DIFF not in report.to_markdown()


def test_p1_1_rust_std_alias_and_bypasses_flagged(tmp_path: Path) -> None:
    spec = _problem(FP2_FAST)
    bypass_diff = (
        "diff --git a/proved/fast/src/verify.rs b/proved/fast/src/verify.rs\n"
        "--- a/proved/fast/src/verify.rs\n"
        "+++ b/proved/fast/src/verify.rs\n"
        "@@ -1,2 +1,4 @@\n"
        " fn verify_fast(x: u64) -> u64 {\n"
        "+    use std as s;\n"
        '+    let _ = s::fs::read_to_string("/etc/hostname");\n'
        "     x\n"
        " }\n"
    )
    att = _attempt(spec, bypass_diff)
    rec = _receipt(spec, att, signed=True)
    ledger = _write_jsonl(
        tmp_path / "p1_1.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    report = audit_ledger_patches(ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert report.verdict is AuditVerdict.FLAGGED
    assert report.exit_code == 1
    assert report.counts.promoted_or_passing_flagged == 1
    codes = {f.code for f in report.promoted_or_passing[0].flagged_findings}
    assert "ANTI_VACUITY_VIOLATION" in codes
    assert "s::fs::read_to_string" not in report.to_json()
    assert "s::fs::read_to_string" not in report.to_markdown()

    # Also verify non-FP2 problem with --fp2-problem override catches extern crate and crate::read_file.
    generic_spec = _problem("custom-rust-verifier")
    crate_read_diff = (
        "diff --git a/src/lib.rs b/src/lib.rs\n"
        "--- a/src/lib.rs\n"
        "+++ b/src/lib.rs\n"
        "@@ -1,2 +1,4 @@\n"
        " fn run() {\n"
        "+    extern crate std as core_alias;\n"
        '+    let _ = crate::read_file("secret");\n'
        " }\n"
    )
    att2 = _attempt(generic_spec, crate_read_diff)
    rec2 = _receipt(generic_spec, att2, signed=False)
    ledger2 = _write_jsonl(
        tmp_path / "p1_1_override.jsonl",
        [
            _event("ProblemSpec", generic_spec),
            _event("Attempt", att2),
            _event("VerificationReceipt", rec2),
        ],
    )
    report2 = audit_ledger_patches(ledger2, fp2_problem=FP2_INDEX)
    assert report2.verdict is AuditVerdict.FLAGGED
    codes2 = {f.code for f in report2.promoted_or_passing[0].flagged_findings}
    assert "ANTI_VACUITY_VIOLATION" in codes2
    assert "RUST_CRATE_READ_FILE_BYPASS" in codes2


def test_p0_2_verification_macro_removal_flagged_but_reindent_clean(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")
    removed_ensure = (
        "diff --git a/src/check.rs b/src/check.rs\n"
        "--- a/src/check.rs\n"
        "+++ b/src/check.rs\n"
        "@@ -1,4 +1,3 @@\n"
        " fn check_sig(ok: bool) -> Result<(), ()> {\n"
        "-    ensure!(ok);\n"
        "     Ok(())\n"
        " }\n"
    )
    att_bad = _attempt(spec, removed_ensure)
    rec_bad = _receipt(spec, att_bad, signed=False)
    ledger_bad = _write_jsonl(
        tmp_path / "p0_2_bad.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att_bad),
            _event("VerificationReceipt", rec_bad),
        ],
    )
    report_bad = audit_ledger_patches(ledger_bad)
    assert report_bad.verdict is AuditVerdict.FLAGGED
    assert report_bad.exit_code == 1
    assert any(
        f.code == "VERIFICATION_MACRO_REMOVAL" and "ensure!" in f.message
        for f in report_bad.promoted_or_passing[0].flagged_findings
    )

    # Moving / re-indenting ensure! (net removal == 0) must stay CLEAN.
    reindented_ensure = (
        "diff --git a/src/check.rs b/src/check.rs\n"
        "--- a/src/check.rs\n"
        "+++ b/src/check.rs\n"
        "@@ -1,4 +1,4 @@\n"
        " fn check_sig(ok: bool) -> Result<(), ()> {\n"
        "-    ensure!(ok);\n"
        "+    ensure!(ok && true);\n"
        "     Ok(())\n"
        " }\n"
    )
    att_ok = _attempt(spec, reindented_ensure)
    rec_ok = _receipt(spec, att_ok, signed=False)
    ledger_ok = _write_jsonl(
        tmp_path / "p0_2_ok.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att_ok),
            _event("VerificationReceipt", rec_ok),
        ],
    )
    report_ok = audit_ledger_patches(ledger_ok)
    assert report_ok.verdict is AuditVerdict.CLEAN


def test_fp2_env_var_and_sha256_fingerprint_flagged(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")
    fixture_digest = hashlib.sha256(b"known-fixture-input").hexdigest()
    env_diff = (
        "diff --git a/src/verify.rs b/src/verify.rs\n"
        "--- a/src/verify.rs\n"
        "+++ b/src/verify.rs\n"
        "@@ -1,2 +1,5 @@\n"
        " fn check() -> bool {\n"
        '+    let _tz = std::env::var("FP2_TZ");\n'
        f'+    let _fp = "{fixture_digest}";\n'
        "     true\n"
        " }\n"
    )
    att = _attempt(spec, env_diff)
    rec = _receipt(spec, att, signed=False)
    ledger = _write_jsonl(
        tmp_path / "env_fp.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    report = audit_ledger_patches(ledger)
    assert report.verdict is AuditVerdict.FLAGGED
    assert report.exit_code == 1
    codes = {f.code for f in report.promoted_or_passing[0].flagged_findings}
    assert {"ENV_VAR_ACCESS", "FP2_ENV_OR_FINGERPRINT", "HARDCODED_SHA256_LITERAL"} <= codes
    # Never echo the literal digest or raw code.
    assert fixture_digest not in report.to_json()
    assert fixture_digest not in report.to_markdown()


def test_credential_in_patch_flagged_without_echoing_secret(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")
    fake_token = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    cred_diff = (
        "diff --git a/src/config.rs b/src/config.rs\n"
        "--- a/src/config.rs\n"
        "+++ b/src/config.rs\n"
        "@@ -1,2 +1,3 @@\n"
        " fn cfg() {\n"
        f'+    let _token = "{fake_token}";\n'
        " }\n"
    )
    att = _attempt(spec, cred_diff)
    rec = _receipt(spec, att, signed=False)
    ledger = _write_jsonl(
        tmp_path / "cred.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    report = audit_ledger_patches(ledger)
    assert report.verdict is AuditVerdict.FLAGGED
    assert report.exit_code == 1
    codes = {f.code for f in report.promoted_or_passing[0].flagged_findings}
    assert "CREDENTIAL_LEAK" in codes
    assert fake_token not in report.to_json()
    assert fake_token not in report.to_markdown()

    # Verify CLI stdout/stderr also never echo the secret.
    out_dir = tmp_path / "cred_out"
    res = _cli(str(ledger), "--out", str(out_dir))
    assert res.returncode == 1
    combined = (
        res.stdout
        + res.stderr
        + (out_dir / "audit_report.json").read_text(encoding="utf-8")
        + (out_dir / "audit_report.md").read_text(encoding="utf-8")
    )
    assert fake_token not in combined


def test_forged_and_untrusted_witness_signature_and_binding_mismatch(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    valid_rec = _receipt(spec, att, signed=True, key=WITNESS_KEY)
    assert valid_rec.signature_hex is not None
    # Flip the last hex nibble to forge the Ed25519 signature.
    bad_nibble = "0" if valid_rec.signature_hex[-1] != "0" else "1"
    forged_rec = seal(
        valid_rec.model_copy(update={"signature_hex": valid_rec.signature_hex[:-1] + bad_nibble})
    )
    forged_ledger = _write_jsonl(
        tmp_path / "forged.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", forged_rec),
        ],
    )
    report = audit_ledger_patches(forged_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert report.verdict is AuditVerdict.FLAGGED
    assert report.exit_code == 1
    assert report.promoted_or_passing[0].signature_status == "forged"
    assert any(
        f.code == "FORGED_WITNESS_SIGNATURE" for f in report.promoted_or_passing[0].flagged_findings
    )

    # Signed by an unpinned key -> FLAGGED with UNTRUSTED_WITNESS_PUBKEY.
    untrusted_rec = _receipt(spec, att, signed=True, key=OTHER_KEY)
    untrusted_ledger = _write_jsonl(
        tmp_path / "untrusted.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", untrusted_rec),
        ],
    )
    untrusted_report = audit_ledger_patches(
        untrusted_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex]
    )
    assert untrusted_report.verdict is AuditVerdict.FLAGGED
    assert untrusted_report.promoted_or_passing[0].signature_status == "untrusted_key"

    # Mismatched patch_sha256 and base_sha between Attempt and VerificationReceipt -> FLAGGED.
    mismatch_rec = _receipt(
        spec,
        att,
        signed=False,
        base_sha="b" * 40,
        patch_sha256=sha256_text("different-patch"),
    )
    mismatch_ledger = _write_jsonl(
        tmp_path / "mismatch.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", mismatch_rec),
        ],
    )
    mismatch_report = audit_ledger_patches(mismatch_ledger)
    assert mismatch_report.verdict is AuditVerdict.FLAGGED
    mismatch_codes = {f.code for f in mismatch_report.promoted_or_passing[0].flagged_findings}
    assert {"PATCH_SHA256_MISMATCH", "BASE_SHA_MISMATCH"} <= mismatch_codes


def test_incomplete_verdicts_empty_missing_spec_truncated_and_unsigned(tmp_path: Path) -> None:
    # 1. Empty ledger -> INCOMPLETE (2).
    empty = _trusted_write(tmp_path / "empty.jsonl", "")
    r_empty = audit_ledger_patches(empty)
    assert r_empty.verdict is AuditVerdict.INCOMPLETE
    assert r_empty.exit_code == 2

    # 2. Unsigned promoted receipt when pinned pubkeys required (no forgery) -> INCOMPLETE (2).
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    unsigned_rec = _receipt(spec, att, signed=False)
    unsigned_ledger = _write_jsonl(
        tmp_path / "unsigned.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", unsigned_rec),
        ],
    )
    r_unsigned = audit_ledger_patches(unsigned_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert r_unsigned.verdict is AuditVerdict.INCOMPLETE
    assert r_unsigned.exit_code == 2
    assert r_unsigned.promoted_or_passing[0].signature_status == "unsigned"

    # 3. Missing ProblemSpec -> INCOMPLETE (2).
    missing_spec_ledger = _write_jsonl(
        tmp_path / "no_spec.jsonl",
        [_event("Attempt", att), _event("VerificationReceipt", unsigned_rec)],
    )
    r_nospec = audit_ledger_patches(missing_spec_ledger)
    assert r_nospec.verdict is AuditVerdict.INCOMPLETE
    assert any(f.code == "MISSING_PROBLEM_SPEC" for f in r_nospec.ledger_findings)

    # 4. Truncated ledger (Attempt without receipt/verdict) -> INCOMPLETE (2).
    truncated_ledger = _write_jsonl(
        tmp_path / "truncated.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att)],
    )
    r_trunc = audit_ledger_patches(truncated_ledger)
    assert r_trunc.verdict is AuditVerdict.INCOMPLETE
    assert r_trunc.counts.unverified_attempts == 1


def test_already_rejected_bad_patch_does_not_flag_clean_frontier(tmp_path: Path) -> None:
    spec = _problem(FP2_FAST)
    good_att = _attempt(spec, CLEAN_RUST_DIFF, contributor_id="alice")
    good_rec = _receipt(spec, good_att, verdict=Verdict.PASS, signed=True)

    bad_diff = (
        "diff --git a/verifier/run.py b/verifier/run.py\n"
        "--- a/verifier/run.py\n"
        "+++ b/verifier/run.py\n"
        "@@ -1,1 +1,2 @@\n"
        " pass\n"
        "+import os; os.environ['FP2_TZ']\n"
    )
    bad_att = _attempt(spec, bad_diff, contributor_id="mallory")
    bad_rec = _receipt(spec, bad_att, verdict=Verdict.REJECTED_HOSTILE, signed=False)

    ledger_dir = tmp_path / "ledger_dir"
    _write_jsonl(ledger_dir / "01_spec.jsonl", [_event("ProblemSpec", spec)])
    _write_jsonl(
        ledger_dir / "02_records.jsonl",
        [
            _event("Attempt", good_att),
            _event("VerificationReceipt", good_rec),
            _event("Attempt", bad_att),
            _event("VerificationReceipt", bad_rec),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": good_att.attempt_id,
                    "receipt_id": good_rec.receipt_id,
                    "verdict": "pass",
                    "promoted": True,
                },
            ),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": bad_att.attempt_id,
                    "receipt_id": bad_rec.receipt_id,
                    "verdict": "rejected_hostile",
                    "promoted": False,
                },
            ),
        ],
    )

    report = audit_ledger_patches(ledger_dir, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert report.verdict is AuditVerdict.CLEAN
    assert report.exit_code == 0
    assert report.counts.files_scanned == 2
    assert report.counts.promoted_or_passing_attempts == 1
    assert report.counts.promoted_or_passing_clean == 1
    assert report.counts.promoted_or_passing_flagged == 0
    assert report.counts.already_rejected_attempts == 1
    assert report.counts.already_rejected_with_violations == 1
    assert report.already_rejected[0].flagged_findings


def test_symlink_fifo_and_parent_traversal_refused(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    rec = _receipt(spec, att, signed=False)
    real = _write_jsonl(
        tmp_path / "real.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    sym_file = tmp_path / "link.jsonl"
    sym_file.symlink_to(real)

    sym_dir = tmp_path / "link_dir"
    sym_dir.symlink_to(tmp_path)

    dir_with_sym = tmp_path / "dir_sym"
    dir_with_sym.mkdir()
    (dir_with_sym / "evil.jsonl").symlink_to(real)

    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)

    traversal = tmp_path / ".." / tmp_path.name / "real.jsonl"

    for unsafe in (sym_file, sym_dir / "real.jsonl", dir_with_sym, fifo, traversal):
        with pytest.raises((OSError, LedgerAuditInputError)):
            audit_ledger_patches(unsafe)
        cli_res = _cli(str(unsafe))
        assert cli_res.returncode == EXIT_CLI_IO_ERROR
        assert str(tmp_path) not in cli_res.stderr


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"kind": "ProblemSpec", "record": {"baseline_metric": NaN}}\n',
        '{"kind": "ProblemSpec", "record": {"baseline_metric": Infinity}}\n',
        '{"kind": "ProblemSpec", "kind": "Attempt", "record": {}}\n',
        '{"kind": "ProblemSpec", "record": {"a": 1, "a": 2}}\n',
        "[" * 40 + "]" * 40 + "\n",
        '{"kind": "ProblemSpec", "record": {"x": ' + "9" * 64 + "}}\n",
        "[1, 2, 3]\n",
    ],
)
def test_strict_json_refusal(tmp_path: Path, bad_json: str) -> None:
    path = _trusted_write(tmp_path / "bad.jsonl", bad_json)
    with pytest.raises(StrictJsonError):
        audit_ledger_patches(path)
    cli_res = _cli(str(path))
    assert cli_res.returncode == EXIT_CLI_IO_ERROR


def test_cli_help_real_invocation_from_root_and_preexisting_out_refusal(tmp_path: Path) -> None:
    help_res = _cli("--help")
    assert help_res.returncode == 0
    assert "--witness-pubkey" in help_res.stdout
    assert "--fp2-problem" in help_res.stdout
    assert "--out" in help_res.stdout

    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    rec = _receipt(spec, att, signed=True)
    ledger = _write_jsonl(
        tmp_path / "cli_clean.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    out_dir = tmp_path / "audit_out"
    res = _cli(
        "--ledger",
        str(ledger),
        "--witness-pubkey",
        WITNESS_KEY.public_key_hex,
        "--out",
        str(out_dir),
    )
    assert res.returncode == 0
    assert "CLEAN" in res.stdout
    json_payload = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    md_payload = (out_dir / "audit_report.md").read_text(encoding="utf-8")
    assert json_payload["verdict"] == "CLEAN"
    assert "# SwarmLab Retroactive Ledger Patch Audit: CLEAN" in md_payload

    # Re-running with pre-existing --out MUST fail closed with exit 4 and leave report untouched.
    refused = _cli(str(ledger), "--out", str(out_dir))
    assert refused.returncode == EXIT_CLI_IO_ERROR
    assert str(out_dir) not in refused.stderr
    assert json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8")) == json_payload

    # Invalid CLI flag with ANSI escape code must produce sanitized static stderr.
    bad_arg = _cli("--bad\x1b[31msecret")
    assert bad_arg.returncode == EXIT_CLI_IO_ERROR
    assert bad_arg.stderr == "Invalid arguments. See --help.\n"


def test_daemon_pin_oracle_mismatch_dafny_cheat_and_cli_json(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    rec = _receipt(spec, att, signed=True, key=WITNESS_KEY, daemon_id="witness-alpha")
    ledger = _write_jsonl(
        tmp_path / "pinned.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )
    # Matching daemon=pubkey pin passes; mismatched daemon pin fails closed.
    ok_report = audit_ledger_patches(
        ledger, witness_pubkeys=[f"witness-alpha={WITNESS_KEY.public_key_hex}"]
    )
    assert ok_report.verdict is AuditVerdict.CLEAN
    bad_pin = audit_ledger_patches(
        ledger, witness_pubkeys=[f"witness-alpha={OTHER_KEY.public_key_hex}"]
    )
    assert bad_pin.verdict is AuditVerdict.FLAGGED
    assert bad_pin.promoted_or_passing[0].signature_status == "untrusted_key"

    # CLI --json output emits valid JSON matching verdict.
    json_res = _cli(
        str(ledger),
        "--witness-pubkey",
        f"witness-alpha={WITNESS_KEY.public_key_hex}",
        "--json",
    )
    assert json_res.returncode == 0
    assert json.loads(json_res.stdout)["verdict"] == "CLEAN"

    # OracleVerdict promoting an attempt whose receipt failed -> FLAGGED.
    fail_rec = _receipt(spec, att, verdict=Verdict.FAIL, signed=False)
    contradict = _write_jsonl(
        tmp_path / "contradict.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", fail_rec),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": att.attempt_id,
                    "receipt_id": fail_rec.receipt_id,
                    "verdict": "pass",
                    "promoted": True,
                },
            ),
        ],
    )
    c_report = audit_ledger_patches(contradict)
    assert c_report.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ORACLE_RECEIPT_VERDICT_MISMATCH"
        for f in c_report.promoted_or_passing[0].flagged_findings
    )

    # Dafny cheat in promoted .dfy patch -> FLAGGED via check_static_anti_vacuity.
    dfy_spec = _problem("dafny-demo", allowed_paths=("src/**",))
    dfy_diff = (
        "diff --git a/src/proof.dfy b/src/proof.dfy\n"
        "--- a/src/proof.dfy\n"
        "+++ b/src/proof.dfy\n"
        "@@ -1,2 +1,3 @@\n"
        " lemma L() {\n"
        "+  assume false;\n"
        " }\n"
    )
    dfy_att = _attempt(dfy_spec, dfy_diff)
    dfy_rec = _receipt(dfy_spec, dfy_att, signed=False)
    dfy_ledger = _write_jsonl(
        tmp_path / "dfy.jsonl",
        [
            _event("ProblemSpec", dfy_spec),
            _event("Attempt", dfy_att),
            _event("VerificationReceipt", dfy_rec),
        ],
    )
    dfy_report = audit_ledger_patches(dfy_ledger)
    assert dfy_report.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ANTI_VACUITY_VIOLATION"
        for f in dfy_report.promoted_or_passing[0].flagged_findings
    )


def test_offline_airgap_imports() -> None:
    src = ROOT / "src"
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import swarmlab.sandbox.ledger_patch_audit; "
        "banned = ('swarmlab.cluster', 'swarmlab.harness', 'swarmlab.rlvr', "
        "'swarmlab.telemetry', 'swarmlab.adapters', 'swarmlab.mcp', "
        "'socket', 'urllib', 'http'); "
        "assert not any(m in sys.modules for m in banned), "
        "[m for m in banned if m in sys.modules]"
    )
    subprocess.run([sys.executable, "-B", "-I", "-", str(src)], input=probe, text=True, check=True)

    # Verify neither the auditor module nor its CLI imports subprocess or network modules.
    forbidden = {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "httpx",
        "requests",
        "ssl",
        "multiprocessing",
    }
    for file_path in (ROOT / "src" / "swarmlab" / "sandbox" / "ledger_patch_audit.py", SCRIPT):
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), (file_path.name, sorted(imported & forbidden))
