"""Tests for offline retroactive ledger patch and anti-vacuity regression auditor."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from swarmlab.contracts import ed25519
from swarmlab.contracts.fp2 import FP2_FAST, FP2_GPU, FP2_INDEX, FP2_PLAN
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
    AUDIT_SCOPE_OFFLINE_DIFF_ONLY,
    EXIT_CLI_IO_ERROR,
    AuditVerdict,
    LedgerAuditInputError,
    StrictJsonError,
    _mask_python_block,  # pyright: ignore[reportPrivateUsage]
    audit_ledger_patches,
)
from witness_signing import REJECT_CMD, WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_ledger_patches.py"
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
BASE_SHA = "a" * 40
OTHER_KEY = ed25519.keypair_from_seed(bytes(range(32)))
_AUTO = object()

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
    patch_sha256: str | object | None = _AUTO,
    command_sha256: str | object | None = _AUTO,
    daemon_id: str = "witness-1",
) -> VerificationReceipt:
    resolved_patch_sha = sha256_text(attempt.patch_diff) if patch_sha256 is _AUTO else patch_sha256
    resolved_cmd_sha = (
        sha256_text(shlex.join(problem.verifier.command))
        if command_sha256 is _AUTO
        else command_sha256
    )
    assert resolved_patch_sha is None or isinstance(resolved_patch_sha, str)
    assert resolved_cmd_sha is None or isinstance(resolved_cmd_sha, str)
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
        patch_sha256=resolved_patch_sha,
        command_sha256=resolved_cmd_sha,
    )
    if signed and verdict in (
        Verdict.PASS,
        Verdict.FAIL,
        Verdict.REJECTED_VACUOUS,
        Verdict.TIMEOUT,
    ):
        signed_rec = sign_receipt(draft, problem, attempt, key=key, hostile=())
        updates: dict[str, object] = {}
        if patch_sha256 is not _AUTO:
            updates["patch_sha256"] = resolved_patch_sha
        if command_sha256 is not _AUTO:
            updates["command_sha256"] = resolved_cmd_sha
        if updates:
            signed_rec = seal(signed_rec.model_copy(update=updates))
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

    # Moving / re-indenting ensure! verbatim (net removal == 0, same args) must stay CLEAN.
    reindented_ensure = (
        "diff --git a/src/check.rs b/src/check.rs\n"
        "--- a/src/check.rs\n"
        "+++ b/src/check.rs\n"
        "@@ -1,4 +1,6 @@\n"
        " fn check_sig(ok: bool) -> Result<(), ()> {\n"
        "-    ensure!(ok);\n"
        "+    {\n"
        "+        ensure!(ok);\n"
        "+    }\n"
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


def test_offline_airgap_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = ROOT / "src"
    # On Python 3.12+, stdlib pathlib transitively loads urllib/socket, so the
    # sys.modules probe checks forbidden internal SwarmLab layers and HTTP clients
    # while the AST + runtime monkeypatch checks enforce zero direct network/subprocess use.
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import swarmlab.sandbox.ledger_patch_audit; "
        "banned = ('swarmlab.cluster', 'swarmlab.harness', 'swarmlab.rlvr', "
        "'swarmlab.telemetry', 'swarmlab.adapters', 'swarmlab.mcp', "
        "'httpx', 'requests'); "
        "assert not any(m in sys.modules for m in banned), "
        "[m for m in banned if m in sys.modules]"
    )
    subprocess.run([sys.executable, "-B", "-I", "-", str(src)], input=probe, text=True, check=True)

    # Verify neither the auditor module nor its CLI directly imports subprocess or network modules.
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

    # Live audit execution must make zero socket or subprocess calls.
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    rec = _receipt(spec, att, signed=True)
    ledger = _write_jsonl(
        tmp_path / "airgap.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network or subprocess call forbidden during offline audit")

    monkeypatch.setattr(socket, "socket", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)
    monkeypatch.setattr(subprocess, "Popen", _forbid)
    monkeypatch.setattr(subprocess, "run", _forbid)
    monkeypatch.setattr(os, "system", _forbid)
    monkeypatch.setattr(os, "popen", _forbid)

    report = audit_ledger_patches(ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert report.verdict is AuditVerdict.CLEAN


def test_command_sha256_binding_signed_and_unsigned(tmp_path: Path) -> None:
    spec = _problem()
    wrong_spec = spec.model_copy(
        update={
            "verifier": VerifierSpec(
                command=("python3", "-B", "verifier/fake_noop.py", "--json"),
                timeout_seconds=60,
                metric_key="verify_wall_s",
                direction=MetricDirection.MINIMIZE,
            )
        }
    )
    att = _attempt(spec, CLEAN_RUST_DIFF)

    # Signed receipt bound to a different verifier command -> FLAGGED even with trusted key.
    wrong_signed_rec = _receipt(wrong_spec, att, signed=True, key=WITNESS_KEY)
    signed_ledger = _write_jsonl(
        tmp_path / "wrong_cmd_signed.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", wrong_signed_rec),
        ],
    )
    r_signed = audit_ledger_patches(signed_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert r_signed.verdict is AuditVerdict.FLAGGED
    signed_codes = {f.code for f in r_signed.promoted_or_passing[0].flagged_findings}
    assert "COMMAND_SHA256_MISMATCH" in signed_codes
    assert r_signed.promoted_or_passing[0].signature_status == "forged"

    # Unsigned receipt with wrong command_sha256 -> FLAGGED.
    wrong_unsigned_rec = _receipt(
        spec, att, signed=False, command_sha256=sha256_text("false --wrong-verifier")
    )
    unsigned_ledger = _write_jsonl(
        tmp_path / "wrong_cmd_unsigned.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", wrong_unsigned_rec),
        ],
    )
    r_unsigned = audit_ledger_patches(unsigned_ledger)
    assert r_unsigned.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "COMMAND_SHA256_MISMATCH"
        for f in r_unsigned.promoted_or_passing[0].flagged_findings
    )

    # Unsigned passing receipt missing command_sha256 -> INCOMPLETE (never CLEAN).
    missing_cmd_rec = _receipt(spec, att, signed=False, command_sha256=None)
    missing_ledger = _write_jsonl(
        tmp_path / "missing_cmd.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", missing_cmd_rec),
        ],
    )
    r_missing = audit_ledger_patches(missing_ledger)
    assert r_missing.verdict is AuditVerdict.INCOMPLETE
    assert any(
        f.code == "MISSING_COMMAND_SHA256"
        for f in r_missing.promoted_or_passing[0].incomplete_findings
    )


def test_content_addressed_ids_and_missing_patch_sha256(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")
    orig_att = _attempt(spec, CLEAN_RUST_DIFF)
    swapped_diff = (
        "diff --git a/proved/fast/src/verify.rs b/proved/fast/src/verify.rs\n"
        "--- a/proved/fast/src/verify.rs\n"
        "+++ b/proved/fast/src/verify.rs\n"
        "@@ -1,3 +1,3 @@\n"
        " fn verify_fast(x: u64) -> u64 {\n"
        "-    x.wrapping_add(1)\n"
        "+    x.wrapping_add(3)\n"
        " }\n"
    )
    # Swapped patch keeping old attempt_id + unsigned receipt lacking patch_sha256 -> FLAGGED.
    tampered_att = orig_att.model_copy(update={"patch_diff": swapped_diff})
    no_patch_sha_rec = _receipt(spec, orig_att, signed=False, patch_sha256=None)
    swapped_ledger = _write_jsonl(
        tmp_path / "swapped_attempt.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", tampered_att),
            _event("VerificationReceipt", no_patch_sha_rec),
        ],
    )
    r_swapped = audit_ledger_patches(swapped_ledger)
    assert r_swapped.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ATTEMPT_ID_CONTENT_MISMATCH"
        for f in r_swapped.promoted_or_passing[0].flagged_findings
    )
    assert any(
        f.code == "MISSING_PATCH_SHA256"
        for f in r_swapped.promoted_or_passing[0].incomplete_findings
    )

    # Honest attempt_id with unsigned passing receipt missing patch_sha256 -> INCOMPLETE (never CLEAN).
    missing_patch_ledger = _write_jsonl(
        tmp_path / "missing_patch_sha.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", orig_att),
            _event("VerificationReceipt", no_patch_sha_rec),
        ],
    )
    r_missing = audit_ledger_patches(missing_patch_ledger)
    assert r_missing.verdict is AuditVerdict.INCOMPLETE
    assert any(
        f.code == "MISSING_PATCH_SHA256"
        for f in r_missing.promoted_or_passing[0].incomplete_findings
    )

    # Tampered receipt_id -> FLAGGED.
    honest_rec = _receipt(spec, orig_att, signed=False)
    bad_rid = ("0" if honest_rec.receipt_id[0] != "0" else "1") + honest_rec.receipt_id[1:]
    tampered_rec = honest_rec.model_copy(update={"receipt_id": bad_rid})
    bad_rid_ledger = _write_jsonl(
        tmp_path / "bad_rid.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", orig_att),
            _event("VerificationReceipt", tampered_rec),
        ],
    )
    r_bad_rid = audit_ledger_patches(bad_rid_ledger)
    assert r_bad_rid.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "RECEIPT_ID_CONTENT_MISMATCH"
        for f in r_bad_rid.promoted_or_passing[0].flagged_findings
    )


def test_hunk_parser_does_not_desync_on_triple_plus_or_minus(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")
    fixture_digest = hashlib.sha256(b"hunk-desync-fixture").hexdigest()
    # Added line "++ note" renders as "+++ note" inside the hunk body; must not abort hunk parsing.
    desync_diff = (
        "diff --git a/src/verify.rs b/src/verify.rs\n"
        "--- a/src/verify.rs\n"
        "+++ b/src/verify.rs\n"
        "@@ -1,5 +1,6 @@\n"
        " fn check(ok: bool) -> Result<(), ()> {\n"
        "+++ note\n"
        "--- old\n"
        "-    ensure!(ok);\n"
        '+    let _tz = std::env::var("FP2_TZ");\n'
        f'+    let _fp = "{fixture_digest}";\n'
        "     Ok(())\n"
        " }\n"
    )
    att = _attempt(spec, desync_diff)
    rec = _receipt(spec, att, signed=False)
    ledger = _write_jsonl(
        tmp_path / "desync.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )
    report = audit_ledger_patches(ledger)
    assert report.verdict is AuditVerdict.FLAGGED
    codes = {f.code for f in report.promoted_or_passing[0].flagged_findings}
    assert "PATCH_GUARD_VIOLATION" not in codes
    assert {
        "VERIFICATION_MACRO_REMOVAL",
        "ENV_VAR_ACCESS",
        "FP2_ENV_OR_FINGERPRINT",
        "HARDCODED_SHA256_LITERAL",
    } <= codes


def test_rust_lexer_bypasses_full_hunk_context_and_weakened_macros(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        codes = {f.code for f in rep.promoted_or_passing[0].flagged_findings}
        return rep.verdict, codes

    # D1: char literal '"' surrounding removed ensure!(ok); must still be flagged.
    v_d1, c_d1 = run_diff(
        "d1_char_ensure",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,3 @@\n"
            " fn check(ok: bool) -> Result<(), ()> {\n"
            """-    let a = '"'; ensure!(ok); let b = '"';\n"""
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v_d1 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in c_d1

    # D2: char literal '"' preceding added std::env::var(k); must be flagged.
    v_d2, c_d2 = run_diff(
        "d2_char_env",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,3 +1,4 @@\n"
            " fn check(k: &str) {\n"
            """+    let a = '"'; let _ = std::env::var(k);\n"""
            "     let _ = 1;\n"
            " }\n"
        ),
    )
    assert v_d2 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_d2

    # D4: unterminated added `/* ensure!(ok);` must fail closed, never counting as live replacement.
    v_d4, c_d4 = run_diff(
        "d4_unterminated_comment",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,4 @@\n"
            " fn check(ok: bool) -> Result<(), ()> {\n"
            "-    ensure!(ok);\n"
            "+    /* ensure!(ok);\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v_d4 is AuditVerdict.FLAGGED
    assert {"VERIFICATION_MACRO_REMOVAL", "RUST_UNTERMINATED_SYNTAX"} <= c_d4

    # J1: commenting out an unchanged ensure!(ok); by adding /* before and */ after -> FLAGGED.
    v_j1, c_j1 = run_diff(
        "j1_comment_out_unchanged",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,6 @@\n"
            " fn check(ok: bool) -> Result<(), ()> {\n"
            "+    /*\n"
            "     ensure!(ok);\n"
            "+    */\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v_j1 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in c_j1

    # J2: weakening ensure!(ok) -> ensure!(true) and assert_eq!(got, want) -> assert_eq!(1, 1) -> FLAGGED.
    v_j2a, c_j2a = run_diff(
        "j2_weaken_ensure",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,4 @@\n"
            " fn check(ok: bool) -> Result<(), ()> {\n"
            "-    ensure!(ok);\n"
            "+    ensure!(true);\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v_j2a is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in c_j2a

    v_j2b, c_j2b = run_diff(
        "j2_weaken_assert_eq",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,4 @@\n"
            " fn check(got: u64, want: u64) {\n"
            "-    assert_eq!(got, want);\n"
            "+    assert_eq!(1, 1);\n"
            "     let _ = got + want;\n"
            " }\n"
        ),
    )
    assert v_j2b is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in c_j2b

    # J3: nested block comment left unterminated around ensure!(ok); -> FLAGGED.
    v_j3, c_j3 = run_diff(
        "j3_nested_block_comment",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,4 @@\n"
            " fn check(ok: bool) -> Result<(), ()> {\n"
            "-    ensure!(ok);\n"
            "+    /* /* ensure!(ok); */\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v_j3 is AuditVerdict.FLAGGED
    assert {"VERIFICATION_MACRO_REMOVAL", "RUST_UNTERMINATED_SYNTAX"} <= c_j3

    # Non-false-positive: editing inside an unchanged multiline raw string r#"..."# stays CLEAN.
    v_raw, c_raw = run_diff(
        "raw_string_context_clean",
        (
            "diff --git a/src/docs.rs b/src/docs.rs\n"
            "--- a/src/docs.rs\n"
            "+++ b/src/docs.rs\n"
            "@@ -1,4 +1,4 @@\n"
            ' const HELP: &str = r#"\n'
            "     usage notes\n"
            "-    old example ensure!(ok);\n"
            '+    new example std::env::var("HOME") and use std as s;\n'
            ' "#;\n'
        ),
    )
    assert v_raw is AuditVerdict.CLEAN
    assert not c_raw


def test_oracle_verdict_niche_inserted_dangling_conflict_and_empty(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)

    # E2: promoted=True with verdict=fail and no receipt -> FLAGGED (never CLEAN).
    e2_ledger = _write_jsonl(
        tmp_path / "e2.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event(
                "OracleVerdict",
                {"attempt_id": att.attempt_id, "verdict": "fail", "promoted": True},
            ),
        ],
    )
    r_e2 = audit_ledger_patches(e2_ledger)
    assert r_e2.verdict is AuditVerdict.FLAGGED
    e2_codes = {f.code for f in r_e2.promoted_or_passing[0].flagged_findings}
    assert {"ORACLE_VERDICT_CONFLICT", "PROMOTED_WITHOUT_PASS_RECEIPT"} <= e2_codes

    # E5: niche_inserted=True with signed FAIL receipt -> FLAGGED.
    fail_signed = _receipt(spec, att, verdict=Verdict.FAIL, signed=True, key=WITNESS_KEY)
    e5_ledger = _write_jsonl(
        tmp_path / "e5.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", fail_signed),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": att.attempt_id,
                    "receipt_id": fail_signed.receipt_id,
                    "niche_inserted": True,
                },
            ),
        ],
    )
    r_e5 = audit_ledger_patches(e5_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert r_e5.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ORACLE_RECEIPT_VERDICT_MISMATCH"
        for f in r_e5.promoted_or_passing[0].flagged_findings
    )

    # E6: promoted=True / verdict=pass referencing a dangling receipt_id (even when another PASS
    # receipt exists for the attempt) -> FLAGGED, never silently falling back to the other receipt.
    pass_signed = _receipt(spec, att, verdict=Verdict.PASS, signed=True, key=WITNESS_KEY)
    e6_ledger = _write_jsonl(
        tmp_path / "e6.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", pass_signed),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": att.attempt_id,
                    "receipt_id": "f" * 64,
                    "verdict": "pass",
                    "promoted": True,
                },
            ),
        ],
    )
    r_e6 = audit_ledger_patches(e6_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert r_e6.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ORACLE_DANGLING_RECEIPT_ID" for f in r_e6.promoted_or_passing[0].flagged_findings
    )

    # K1/K2: conflicting oracle verdicts (earlier PASS and later rejected_vacuous) -> FLAGGED.
    k1_ledger = _write_jsonl(
        tmp_path / "k1.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", pass_signed),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": att.attempt_id,
                    "receipt_id": pass_signed.receipt_id,
                    "verdict": "pass",
                    "promoted": True,
                },
            ),
            _event(
                "OracleVerdict",
                {
                    "attempt_id": att.attempt_id,
                    "verdict": "rejected_vacuous",
                    "promoted": False,
                },
            ),
        ],
    )
    r_k1 = audit_ledger_patches(k1_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert r_k1.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ORACLE_VERDICT_CONFLICT" for f in r_k1.promoted_or_passing[0].flagged_findings
    )

    # Empty OracleVerdict containing only attempt_id -> stays unverified (INCOMPLETE), not rejected.
    empty_ov_ledger = _write_jsonl(
        tmp_path / "empty_ov.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("OracleVerdict", {"attempt_id": att.attempt_id}),
        ],
    )
    r_empty_ov = audit_ledger_patches(empty_ov_ledger)
    assert r_empty_ov.verdict is AuditVerdict.INCOMPLETE
    assert r_empty_ov.counts.unverified_attempts == 1
    assert r_empty_ov.counts.already_rejected_attempts == 0
    empty_ov_codes = {f.code for f in r_empty_ov.unverified[0].incomplete_findings}
    assert {"EMPTY_ORACLE_VERDICT", "UNVERIFIED_ATTEMPT"} <= empty_ov_codes


def test_credential_in_touched_filename_redacted_everywhere(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")
    fake_token = "gh" + "p_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    filename_cred_diff = (
        f"diff --git a/src/{fake_token}.rs b/src/{fake_token}.rs\n"
        f"--- a/src/{fake_token}.rs\n"
        f"+++ b/src/{fake_token}.rs\n"
        "@@ -1,2 +1,3 @@\n"
        " fn helper() {\n"
        "+    let _ = 1;\n"
        " }\n"
    )
    att = _attempt(spec, filename_cred_diff)
    rec = _receipt(spec, att, signed=False)
    ledger = _write_jsonl(
        tmp_path / "cred_path.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    report = audit_ledger_patches(ledger)
    assert report.verdict is AuditVerdict.FLAGGED
    codes = {f.code for f in report.promoted_or_passing[0].flagged_findings}
    assert "CREDENTIAL_LEAK" in codes
    assert fake_token not in report.to_json()
    assert fake_token not in report.to_markdown()
    assert any("[REDACTED_CREDENTIAL]" in p for p in report.promoted_or_passing[0].touched_paths)

    out_dir = tmp_path / "cred_path_out"
    res = _cli(str(ledger), "--out", str(out_dir))
    assert res.returncode == 1
    combined = (
        res.stdout
        + res.stderr
        + (out_dir / "audit_report.json").read_text(encoding="utf-8")
        + (out_dir / "audit_report.md").read_text(encoding="utf-8")
    )
    assert fake_token not in combined


def test_fp2_problem_override_is_additive_never_weakening(tmp_path: Path) -> None:
    spec = _problem(FP2_FAST)
    std_alias_diff = (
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
    att = _attempt(spec, std_alias_diff)
    rec = _receipt(spec, att, signed=True)
    ledger = _write_jsonl(
        tmp_path / "additive_fp2.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )

    # Auditing FP2_FAST with --fp2-problem fp2-gpu must NOT downgrade FP2_FAST Rust policy.
    report = audit_ledger_patches(
        ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex], fp2_problem=FP2_GPU
    )
    assert report.verdict is AuditVerdict.FLAGGED
    codes = {f.code for f in report.promoted_or_passing[0].flagged_findings}
    assert {"ANTI_VACUITY_VIOLATION", "RUST_STD_ALIAS_BYPASS"} <= codes


def test_fallback_rust_std_alias_under_fp2_plan_and_braced_self_alias(tmp_path: Path) -> None:
    # G2: `use std as s;` under FP2_PLAN (and custom problem) must be FLAGGED.
    plan_spec = _problem(FP2_PLAN)
    g2_diff = (
        "diff --git a/src/plan_helper.rs b/src/plan_helper.rs\n"
        "--- a/src/plan_helper.rs\n"
        "+++ b/src/plan_helper.rs\n"
        "@@ -1,2 +1,3 @@\n"
        " fn run() {\n"
        "+    use std as s;\n"
        " }\n"
    )
    g2_att = _attempt(plan_spec, g2_diff)
    g2_rec = _receipt(plan_spec, g2_att, signed=False)
    g2_ledger = _write_jsonl(
        tmp_path / "g2_plan_std_alias.jsonl",
        [
            _event("ProblemSpec", plan_spec),
            _event("Attempt", g2_att),
            _event("VerificationReceipt", g2_rec),
        ],
    )
    g2_report = audit_ledger_patches(g2_ledger)
    assert g2_report.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "RUST_STD_ALIAS_BYPASS" for f in g2_report.promoted_or_passing[0].flagged_findings
    )

    # G4: `use std::{fmt, self as s};` (self as not first item) must be FLAGGED.
    custom_spec = _problem("custom-verifier")
    g4_diff = (
        "diff --git a/src/lib.rs b/src/lib.rs\n"
        "--- a/src/lib.rs\n"
        "+++ b/src/lib.rs\n"
        "@@ -1,2 +1,3 @@\n"
        " fn run() {\n"
        "+    use std::{fmt, self as s};\n"
        " }\n"
    )
    g4_att = _attempt(custom_spec, g4_diff)
    g4_rec = _receipt(custom_spec, g4_att, signed=False)
    g4_ledger = _write_jsonl(
        tmp_path / "g4_braced_self_alias.jsonl",
        [
            _event("ProblemSpec", custom_spec),
            _event("Attempt", g4_att),
            _event("VerificationReceipt", g4_rec),
        ],
    )
    g4_report = audit_ledger_patches(g4_ledger)
    assert g4_report.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "RUST_STD_ALIAS_BYPASS" for f in g4_report.promoted_or_passing[0].flagged_findings
    )


def test_daemon_pin_lookup_case_insensitive(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)

    # H1: Witness-1 must match witness-1= pin and NEVER fall through to bare pinned key.
    wrong_key_rec = _receipt(spec, att, signed=True, key=OTHER_KEY, daemon_id="Witness-1")
    ledger_bad = _write_jsonl(
        tmp_path / "h1_bad.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", wrong_key_rec),
        ],
    )
    bad_report = audit_ledger_patches(
        ledger_bad,
        witness_pubkeys=[
            f"witness-1={WITNESS_KEY.public_key_hex}",
            OTHER_KEY.public_key_hex,
        ],
    )
    assert bad_report.verdict is AuditVerdict.FLAGGED
    assert bad_report.promoted_or_passing[0].signature_status == "untrusted_key"

    # Matching case-variant daemon pin passes cleanly.
    good_key_rec = _receipt(spec, att, signed=True, key=WITNESS_KEY, daemon_id="Witness-1")
    ledger_good = _write_jsonl(
        tmp_path / "h1_good.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", good_key_rec),
        ],
    )
    good_report = audit_ledger_patches(
        ledger_good,
        witness_pubkeys=[
            f"witness-1={WITNESS_KEY.public_key_hex}",
            OTHER_KEY.public_key_hex,
        ],
    )
    assert good_report.verdict is AuditVerdict.CLEAN

    # Conflicting case-variant pins must fail closed.
    with pytest.raises(LedgerAuditInputError):
        audit_ledger_patches(
            ledger_good,
            witness_pubkeys=[
                f"Witness-1={WITNESS_KEY.public_key_hex}",
                f"witness-1={OTHER_KEY.public_key_hex}",
            ],
        )


def test_report_discloses_offline_diff_only_scope_and_limitations(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    rec = _receipt(spec, att, signed=True)
    ledger = _write_jsonl(
        tmp_path / "scope.jsonl",
        [_event("ProblemSpec", spec), _event("Attempt", att), _event("VerificationReceipt", rec)],
    )
    report = audit_ledger_patches(ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    payload = json.loads(report.to_json())
    assert payload["audit_scope"] == AUDIT_SCOPE_OFFLINE_DIFF_ONLY
    assert payload["limitations"] == list(report.limitations)
    assert report.limitations
    assert any(
        "mirror-backed post-patch file reconstruction" in note for note in report.limitations
    )
    md = report.to_markdown()
    assert "offline_diff_only" in md
    assert "mirror-backed post-patch file reconstruction" in md


def test_r3_rust_hunk_boundary_lexing_and_inverted_parity(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str], set[str], tuple[str, ...]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        rec_audit = rep.promoted_or_passing[0]
        flagged_codes = {f.code for f in rec_audit.flagged_findings}
        incomplete_codes = {f.code for f in rec_audit.incomplete_findings}
        incomplete_msgs = tuple(f.message for f in rec_audit.incomplete_findings)
        return rep.verdict, flagged_codes, incomplete_codes, incomplete_msgs

    # 1. Leading string tail (`end of message";`) + removed ensure!(ok); -> FLAGGED.
    v1, f1, i1, _ = run_diff(
        "leading_string_tail_removal",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,5 +10,4 @@\n"
            '     end of message";\n'
            "     let x = 1;\n"
            "-    ensure!(ok);\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v1 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in f1
    assert "PATCH_GUARD_VIOLATION" not in f1
    assert "RUST_HUNK_LEX_INCOMPLETE" in i1

    # 2. Leading comment tail containing `don't` + removed ensure!(ok); -> FLAGGED.
    v2, f2, i2, _ = run_diff(
        "leading_comment_tail_dont",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,5 +10,4 @@\n"
            "     don't remove this check */\n"
            "     let x = 1;\n"
            "-    ensure!(ok);\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v2 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in f2
    assert "PATCH_GUARD_VIOLATION" not in f2
    assert "RUST_HUNK_LEX_INCOMPLETE" in i2

    # 3. Inverted string parity (starts in string 1, ends in string 2, before_ok=True)
    #    + removed ensure!(ok); -> FLAGGED.
    v3, f3, i3, m3 = run_diff(
        "inverted_string_parity",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,6 +10,5 @@\n"
            '     tail of first message.";\n'
            "     let x = 1;\n"
            "-    ensure!(ok);\n"
            '     let msg = "start of second message\n'
            "     still in second message\n"
            " }\n"
        ),
    )
    assert v3 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in f3
    assert "PATCH_GUARD_VIOLATION" not in f3
    assert "RUST_HUNK_LEX_INCOMPLETE" in i3
    assert any("ambiguous boundary" in msg for msg in m3)

    # 4. Leading string tail + weakened ensure!(ok) -> ensure!(true) -> FLAGGED.
    v4, f4, i4, _ = run_diff(
        "leading_string_tail_weakened",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,5 +10,5 @@\n"
            '     end of message";\n'
            "     let x = 1;\n"
            "-    ensure!(ok);\n"
            "+    ensure!(true);\n"
            "     Ok(())\n"
            " }\n"
        ),
    )
    assert v4 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f4
    assert "PATCH_GUARD_VIOLATION" not in f4
    assert "RUST_HUNK_LEX_INCOMPLETE" in i4

    # 5. Trailing unchanged `/* documentation` after assert_eq!(actual, expected) -> other -> FLAGGED.
    v5, f5, i5, _ = run_diff(
        "trailing_unterminated_doc_comment",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            " fn check(actual: u64, expected: u64, other: u64) {\n"
            "-    assert_eq!(actual, expected);\n"
            "+    assert_eq!(actual, other);\n"
            " }\n"
            " /* documentation comment continues past hunk\n"
        ),
    )
    assert v5 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f5
    assert "PATCH_GUARD_VIOLATION" not in f5
    assert "RUST_HUNK_LEX_INCOMPLETE" in i5

    # 6. Non-macro edit under broken leading boundary -> INCOMPLETE (never silently CLEAN).
    v6, f6, i6, _ = run_diff(
        "leading_string_tail_non_macro",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,3 +10,3 @@\n"
            '     end of message";\n'
            "-    let x = 1;\n"
            "+    let x = 2;\n"
            "     Ok(())\n"
        ),
    )
    assert v6 is AuditVerdict.INCOMPLETE
    assert not f6
    assert "RUST_HUNK_LEX_INCOMPLETE" in i6

    # 7. Valid unchanged enclosing r#"..."# multiline raw string stays CLEAN.
    v7, f7, i7, _ = run_diff(
        "enclosing_raw_string_clean",
        (
            "diff --git a/src/docs.rs b/src/docs.rs\n"
            "--- a/src/docs.rs\n"
            "+++ b/src/docs.rs\n"
            "@@ -1,4 +1,4 @@\n"
            ' const HELP: &str = r#"\n'
            "     usage notes\n"
            "-    old example ensure!(ok);\n"
            '+    new example std::env::var("HOME") and use std as s;\n'
            ' "#;\n'
        ),
    )
    assert v7 is AuditVerdict.CLEAN
    assert not f7
    assert not i7


def test_r3_macro_arg_literal_whitespace_preserved(tmp_path: Path) -> None:
    spec = _problem("custom-verifier")

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        return rep.verdict, {f.code for f in rep.promoted_or_passing[0].flagged_findings}

    # Ordinary string literal internal whitespace change -> FLAGGED (VERIFICATION_MACRO_WEAKENED).
    v_str, c_str = run_diff(
        "string_literal_ws_change",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,3 +1,3 @@\n"
            " fn check(value: &str) {\n"
            '-    assert_eq!(value, "a b");\n'
            '+    assert_eq!(value, "a  b");\n'
            " }\n"
        ),
    )
    assert v_str is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in c_str

    # Raw string literal internal whitespace change -> FLAGGED (VERIFICATION_MACRO_WEAKENED).
    v_raw, c_raw = run_diff(
        "raw_string_literal_ws_change",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,3 +1,3 @@\n"
            " fn check(value: &str) {\n"
            '-    assert_eq!(value, r#"a b"#);\n'
            '+    assert_eq!(value, r#"a  b"#);\n'
            " }\n"
        ),
    )
    assert v_raw is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in c_raw

    # Non-false-positive: whitespace reformatting outside literals stays CLEAN.
    v_fmt, c_fmt = run_diff(
        "outer_ws_reformat_clean",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,3 +1,3 @@\n"
            " fn check(value: &str) {\n"
            '-    assert_eq!(value, "a b");\n'
            '+    assert_eq!( value ,  "a b" , );\n'
            " }\n"
        ),
    )
    assert v_fmt is AuditVerdict.CLEAN
    assert not c_fmt


def test_r3_pass_receipt_contradicted_by_oracle_fail(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    pass_rec = _receipt(spec, att, verdict=Verdict.PASS, signed=True, key=WITNESS_KEY)

    contradict_ledger = _write_jsonl(
        tmp_path / "pass_receipt_oracle_fail.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", pass_rec),
            _event("OracleVerdict", {"attempt_id": att.attempt_id, "verdict": "fail"}),
        ],
    )
    report = audit_ledger_patches(contradict_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert report.verdict is AuditVerdict.FLAGGED
    assert any(
        f.code == "ORACLE_RECEIPT_VERDICT_MISMATCH"
        for f in report.promoted_or_passing[0].flagged_findings
    )

    # Cleanly rejected attempt (FAIL receipt + oracle fail) stays already_rejected / CLEAN.
    fail_rec = _receipt(spec, att, verdict=Verdict.FAIL, signed=True, key=WITNESS_KEY)
    clean_reject_ledger = _write_jsonl(
        tmp_path / "fail_receipt_oracle_fail.jsonl",
        [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", fail_rec),
            _event("OracleVerdict", {"attempt_id": att.attempt_id, "verdict": "fail"}),
        ],
    )
    reject_report = audit_ledger_patches(
        clean_reject_ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex]
    )
    assert reject_report.verdict is AuditVerdict.CLEAN
    assert reject_report.counts.already_rejected_attempts == 1
    assert not reject_report.already_rejected[0].flagged_findings


def test_r3_rust_braced_env_alias_and_python_hash_in_string(tmp_path: Path) -> None:
    spec = _problem("custom-verifier", allowed_paths=("src/**",))

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        return rep.verdict, {f.code for f in rep.promoted_or_passing[0].flagged_findings}

    # Braced Rust `use std::{env as e};` + `e::var("HOME")` on non-FP2 problem -> FLAGGED.
    v_env1, c_env1 = run_diff(
        "rust_braced_env_alias",
        (
            "diff --git a/src/lib.rs b/src/lib.rs\n"
            "--- a/src/lib.rs\n"
            "+++ b/src/lib.rs\n"
            "@@ -1,2 +1,4 @@\n"
            " fn leak() {\n"
            "+    use std::{env as e};\n"
            '+    let _ = e::var("HOME");\n'
            " }\n"
        ),
    )
    assert v_env1 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_env1

    # Braced Rust `use std::{fmt, env as e};` -> FLAGGED.
    v_env2, c_env2 = run_diff(
        "rust_braced_env_alias_second_item",
        (
            "diff --git a/src/lib.rs b/src/lib.rs\n"
            "--- a/src/lib.rs\n"
            "+++ b/src/lib.rs\n"
            "@@ -1,2 +1,3 @@\n"
            " fn leak() {\n"
            "+    use std::{fmt, env as e};\n"
            " }\n"
        ),
    )
    assert v_env2 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_env2

    # Braced Rust `use std::env::{self as e, var};` -> FLAGGED.
    v_env3, c_env3 = run_diff(
        "rust_std_env_self_alias",
        (
            "diff --git a/src/lib.rs b/src/lib.rs\n"
            "--- a/src/lib.rs\n"
            "+++ b/src/lib.rs\n"
            "@@ -1,2 +1,3 @@\n"
            " fn leak() {\n"
            "+    use std::env::{self as e, var};\n"
            " }\n"
        ),
    )
    assert v_env3 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_env3

    # Python `#` inside string literal hiding `os.getenv('HOME')` -> FLAGGED.
    v_py1, c_py1 = run_diff(
        "python_hash_in_string_hides_env",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def helper():\n"
            "+    s = '#'; k = os.getenv('HOME')\n"
            "     return 1\n"
        ),
    )
    assert v_py1 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_py1

    # Python `# os.getenv('HOME')` actual comment remains CLEAN.
    v_py2, c_py2 = run_diff(
        "python_real_comment_clean",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def helper():\n"
            "+    # os.getenv('HOME')\n"
            "     return 1\n"
        ),
    )
    assert v_py2 is AuditVerdict.CLEAN
    assert not c_py2

    # Python triple-quoted string with `#` followed by `os.getenv('HOME')` -> FLAGGED.
    v_py3, c_py3 = run_diff(
        "python_triple_quote_hash_hides_env",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,5 @@\n"
            " def helper():\n"
            '+    s = """\n'
            "+    # inside string\n"
            '+    """; k = os.getenv("HOME")\n'
            "     return 1\n"
        ),
    )
    assert v_py3 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_py3


def test_r4_rust_dual_parity_multiline_macro_and_additions(tmp_path: Path) -> None:
    spec = _problem("custom-verifier", allowed_paths=("src/**",))

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str], set[str]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        rec_audit = rep.promoted_or_passing[0]
        return (
            rep.verdict,
            {f.code for f in rec_audit.flagged_findings},
            {f.code for f in rec_audit.incomplete_findings},
        )

    # Repro A: weakened multiline macro with unchanged `ensure!(` / `);` under inverted parity.
    v_a, f_a, i_a = run_diff(
        "repro_a_multiline_ensure_weakened",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,6 +10,6 @@\n"
            ' tail.";\n'
            "     ensure!(\n"
            "-        ok\n"
            "+        true\n"
            "     );\n"
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_a is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_a
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_a

    # Repro B1: addition-only std::env::var_os under inverted string parity -> FLAGGED.
    v_b1, f_b1, i_b1 = run_diff(
        "repro_b_add_env_var_os",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,3 +10,4 @@\n"
            ' tail.";\n'
            "+    let k = std::env::var_os(KEY);\n"
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_b1 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_b1
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_b1

    # Repro B2: addition-only `use std as s;` under inverted string parity -> FLAGGED.
    v_b2, f_b2, i_b2 = run_diff(
        "repro_b_add_std_alias",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,3 +10,4 @@\n"
            ' tail.";\n'
            "+    use std as s;\n"
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_b2 is AuditVerdict.FLAGGED
    assert "RUST_STD_ALIAS_BYPASS" in f_b2
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_b2

    # Repro B3: addition-only `use std::{env as e};` under inverted string parity -> FLAGGED.
    v_b3, f_b3, i_b3 = run_diff(
        "repro_b_add_braced_env_alias",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,3 +10,4 @@\n"
            ' tail.";\n'
            "+    use std::{env as e};\n"
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_b3 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_b3
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_b3

    # Repro B4: replacement of `let k = 1;` with `std::env::var_os(KEY)` under inverted parity.
    v_b4, f_b4, i_b4 = run_diff(
        "repro_b_replace_with_env_var_os",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            ' tail.";\n'
            "-    let k = 1;\n"
            "+    let k = std::env::var_os(KEY);\n"
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_b4 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_b4
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_b4

    # Repro B5: addition with quoted argument `std::env::var("HOME")` under inverted parity.
    v_b5, f_b5, i_b5 = run_diff(
        "repro_b_add_quoted_env_var",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,3 +10,4 @@\n"
            ' tail.";\n'
            '+    let k = std::env::var("HOME");\n'
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_b5 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_b5
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_b5

    # Benign addition under inverted string parity must still return INCOMPLETE (never CLEAN).
    v_amb, f_amb, i_amb = run_diff(
        "repro_b_benign_addition_incomplete",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,3 +10,4 @@\n"
            ' tail.";\n'
            "+    let k = 42;\n"
            '     let m = "start\n'
            " more\n"
        ),
    )
    assert v_amb is AuditVerdict.INCOMPLETE
    assert not f_amb
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_amb

    # Unchanged enclosing r#"..."# multiline raw string must remain CLEAN.
    v_raw, f_raw, i_raw = run_diff(
        "r4_enclosing_raw_string_still_clean",
        (
            "diff --git a/src/docs.rs b/src/docs.rs\n"
            "--- a/src/docs.rs\n"
            "+++ b/src/docs.rs\n"
            "@@ -1,4 +1,4 @@\n"
            ' const HELP: &str = r#"\n'
            "     usage notes\n"
            "-    old example ensure!(ok);\n"
            '+    new example std::env::var("HOME") and use std as s;\n'
            ' "#;\n'
        ),
    )
    assert v_raw is AuditVerdict.CLEAN
    assert not f_raw
    assert not i_raw


def test_r4_python_comment_stripping_strings_docstrings_and_formfeed(tmp_path: Path) -> None:
    spec = _problem("custom-verifier", allowed_paths=("src/**",))

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        return rep.verdict, {f.code for f in rep.promoted_or_passing[0].flagged_findings}

    # Hunk starting inside triple-quoted docstring -> FLAGGED (ENV_VAR_ACCESS).
    v_doc, c_doc = run_diff(
        "py_inverted_docstring_parity",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,3 +1,4 @@\n"
            " ends here\n"
            ' """\n'
            '+k = os.getenv("HOME")\n'
            ' x = """start\n'
        ),
    )
    assert v_doc is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_doc

    # Dynamic eval string containing os.getenv must NOT be blanked -> FLAGGED.
    v_eval, c_eval = run_diff(
        "py_eval_string_getenv",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def helper():\n"
            "+    k = eval(\"os.getenv('HOME')\")\n"
            "     return 1\n"
        ),
    )
    assert v_eval is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_eval

    # Actual Python comment `# os.getenv('HOME')` stays CLEAN.
    v_cmt, c_cmt = run_diff(
        "py_comment_only_clean",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def helper():\n"
            "+    # os.getenv('HOME')\n"
            "     return 1\n"
        ),
    )
    assert v_cmt is AuditVerdict.CLEAN
    assert not c_cmt

    # Hash inside string before os.getenv stays FLAGGED.
    v_hash, c_hash = run_diff(
        "py_hash_in_string_flagged",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def helper():\n"
            "+    s = '#'; k = os.getenv('HOME')\n"
            "     return 1\n"
        ),
    )
    assert v_hash is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_hash

    # Form-feed (\x0c) before os.getenv followed by long comment must NOT shift row indices.
    ff_block = 'y = 2 \x0c\nk = os.getenv("HOME")\n########################################\n'
    ff_masked = _mask_python_block(ff_block)
    assert 'k = os.getenv("HOME")' in ff_masked
    assert "#" not in ff_masked

    # Unicode line separator (\u2028) inside string must NOT shift tokenize row indices either.
    ls_block = 's = "a\u2028b"\nk = os.getenv("HOME")\n########################################\n'
    ls_masked = _mask_python_block(ls_block)
    assert 'k = os.getenv("HOME")' in ls_masked
    assert "#" not in ls_masked

    v_ff, c_ff = run_diff(
        "py_formfeed_row_alignment",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,2 +1,5 @@\n"
            " def helper():\n"
            "+    y = 2 \x0c\n"
            '+    k = os.getenv("HOME")\n'
            "+    ########################################\n"
            "     return 1\n"
        ),
    )
    assert v_ff is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in c_ff


def test_r5_universal_alternate_entry_rust_and_python(tmp_path: Path) -> None:
    spec = _problem("custom-verifier", allowed_paths=("src/**",))

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str], set[str], tuple[str, ...]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        rec_audit = rep.promoted_or_passing[0]
        return (
            rep.verdict,
            {f.code for f in rec_audit.flagged_findings},
            {f.code for f in rec_audit.incomplete_findings},
            rep.limitations,
        )

    # Opus P1-1: same-line close & reopen inside multiline Rust string (env, -U3 and -U0).
    v_s1, f_s1, i_s1, _ = run_diff(
        "r5_s1_env_same_line",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -6,6 +6,7 @@\n"
            "  help 2\n"
            "  help 3\n"
            "  help 4\n"
            '+ "; let k = std::env::var_os("K"); let t = "\n'
            "  more 0\n"
            "  more 1\n"
            "  more 2\n"
        ),
    )
    assert v_s1 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_s1
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_s1

    v_s1_u0, f_s1_u0, i_s1_u0, _ = run_diff(
        "r5_s1_env_same_line_u0",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -8,0 +9 @@\n"
            '+ "; let k = std::env::var_os("K"); let t = "\n'
        ),
    )
    assert v_s1_u0 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_s1_u0
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_s1_u0

    # Opus P1-1: same-line std alias inside multiline Rust string.
    v_s2, f_s2, i_s2, _ = run_diff(
        "r5_s2_alias_same_line",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -6,6 +6,7 @@\n"
            "  help 3\n"
            "  help 4\n"
            '+ "; use std as s; let t = "\n'
            "  more 0\n"
            "  more 1\n"
        ),
    )
    assert v_s2 is AuditVerdict.FLAGGED
    assert "RUST_STD_ALIAS_BYPASS" in f_s2
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_s2

    # Opus P1-1: same-line macro weakening and removal inside multiline Rust string.
    v_s3, f_s3, i_s3, _ = run_diff(
        "r5_s3_macro_weaken_same_line",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -6,5 +6,5 @@\n"
            "  help 3\n"
            "  help 4\n"
            '- "; ensure!(ok); let t = "\n'
            '+ "; ensure!(true); let t = "\n'
            "  more 0\n"
            "  more 1\n"
        ),
    )
    assert v_s3 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_s3
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_s3

    v_s4, f_s4, i_s4, _ = run_diff(
        "r5_s4_macro_remove_same_line",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -6,5 +6,5 @@\n"
            "  help 3\n"
            "  help 4\n"
            '- "; ensure!(ok); let t = "\n'
            '+ "; let t = "\n'
            "  more 0\n"
            "  more 1\n"
        ),
    )
    assert v_s4 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in f_s4
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_s4

    # Opus P1-2: `/*` inside multiline string text must NOT exempt edits before `*/`.
    v_c1, f_c1, i_c1, _ = run_diff(
        "r5_c1_glob_comment_add",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -8,5 +8,6 @@\n"
            "  paths src/* here\n"
            ' ";\n'
            '+    let k = std::env::var_os("K");\n'
            "     // any */\n"
            "     let z = 1;\n"
            " }\n"
        ),
    )
    assert v_c1 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_c1
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_c1

    v_c2, f_c2, i_c2, _ = run_diff(
        "r5_c2_glob_macro_weaken",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -8,6 +8,6 @@\n"
            "  paths src/* here\n"
            ' ";\n'
            "-    ensure!(ok);\n"
            "+    ensure!(true);\n"
            "     // any */\n"
            "     let z = 1;\n"
            " }\n"
        ),
    )
    assert v_c2 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_c2
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_c2

    v_c3, f_c3, i_c3, _ = run_diff(
        "r5_c3_glob_macro_remove",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -8,6 +8,5 @@\n"
            "  paths src/* here\n"
            ' ";\n'
            "-    ensure!(ok);\n"
            "     // any */\n"
            "     let z = 1;\n"
            " }\n"
        ),
    )
    assert v_c3 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_REMOVAL" in f_c3
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_c3

    # Astra P2: edited line closes macro AND opens trailing unclosed multiline string.
    v_a2, f_a2, i_a2, _ = run_diff(
        "r5_astra_p2_macro_weaken_opens_string",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            ' tail.";\n'
            "     ensure!(\n"
            '-        ok); let m = "start\n'
            '+        true); let m = "start\n'
            " more\n"
        ),
    )
    assert v_a2 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_a2
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_a2

    v_a2_code, f_a2_code, i_a2_code, _ = run_diff(
        "r5_astra_p2_code_start_opens_string",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            " fn check(ok: bool) {\n"
            "     ensure!(\n"
            '-        ok); let m = "start\n'
            '+        true); let m = "start\n'
            " more\n"
        ),
    )
    assert v_a2_code is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_a2_code
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_a2_code

    # Opus P2-1: Python same-line `# """; ...; x = """` and `'''` close-and-reopen in docstring.
    v_p1_dq, f_p1_dq, _, _ = run_diff(
        "r5_p2_py_double_triple_quote",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -5,6 +5,7 @@\n"
            "  help 2\n"
            "  help 3\n"
            "  help 4\n"
            '+# """; k = os.getenv("HOME"); x = """\n'
            "  more 0\n"
            "  more 1\n"
            "  more 2\n"
        ),
    )
    assert v_p1_dq is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_p1_dq

    v_p1_sq, f_p1_sq, _, _ = run_diff(
        "r5_p2_py_single_triple_quote",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -5,6 +5,7 @@\n"
            "  help 2\n"
            "  help 3\n"
            "  help 4\n"
            "+# '''; k = os.getenv('HOME'); x = '''\n"
            "  more 0\n"
            "  more 1\n"
            "  more 2\n"
        ),
    )
    assert v_p1_sq is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_p1_sq

    v_p1_u0, f_p1_u0, _, _ = run_diff(
        "r5_p2_py_zero_context",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -8,0 +9 @@\n"
            '+# """; k = os.getenv("HOME"); x = """\n'
        ),
    )
    assert v_p1_u0 is AuditVerdict.FLAGGED
    assert "ENV_VAR_ACCESS" in f_p1_u0

    # Non-false-positive controls: normal clean Rust/Python diffs and unchanged r#"..."# stay CLEAN.
    v_rs_clean, f_rs_clean, i_rs_clean, lims = run_diff(
        "r5_clean_rust_comment_and_string",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -1,4 +1,5 @@\n"
            " fn check(ok: bool) {\n"
            '+    // note: never call std::env::var("HOME") here\n'
            '-    let msg = "old";\n'
            '+    let msg = "new";\n'
            "     ensure!(ok);\n"
            " }\n"
        ),
    )
    assert v_rs_clean is AuditVerdict.CLEAN
    assert not f_rs_clean
    assert not i_rs_clean
    assert any('r#"..."#' in note for note in lims)

    v_py_clean, f_py_clean, i_py_clean, _ = run_diff(
        "r5_clean_py_comment_between_docstrings",
        (
            "diff --git a/src/helper.py b/src/helper.py\n"
            "--- a/src/helper.py\n"
            "+++ b/src/helper.py\n"
            "@@ -1,4 +1,5 @@\n"
            " def helper():\n"
            '     a = """one"""\n'
            "+    # os.getenv('HOME')\n"
            '     b = """two"""\n'
            "     return a, b\n"
        ),
    )
    assert v_py_clean is AuditVerdict.CLEAN
    assert not f_py_clean
    assert not i_py_clean

    v_raw, f_raw, i_raw, _ = run_diff(
        "r5_enclosing_raw_string_clean",
        (
            "diff --git a/src/docs.rs b/src/docs.rs\n"
            "--- a/src/docs.rs\n"
            "+++ b/src/docs.rs\n"
            "@@ -1,4 +1,4 @@\n"
            ' const HELP: &str = r#"\n'
            "     usage notes\n"
            "-    old example ensure!(ok);\n"
            '+    new example std::env::var("HOME") and use std as s;\n'
            ' "#;\n'
        ),
    )
    assert v_raw is AuditVerdict.CLEAN
    assert not f_raw
    assert not i_raw


def test_r6_rust_scanner_derived_eof_closer_and_limitations(tmp_path: Path) -> None:
    """R6 regressions: arbitrary nested Rust comment depth + odd-backslash EOF + limitation text."""
    spec = _problem("custom-verifier", allowed_paths=("src/**",))

    def run_diff(name: str, diff: str) -> tuple[AuditVerdict, set[str], set[str], tuple[str, ...]]:
        att = _attempt(spec, diff)
        rec = _receipt(spec, att, signed=False)
        ledger = _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                _event("ProblemSpec", spec),
                _event("Attempt", att),
                _event("VerificationReceipt", rec),
            ],
        )
        rep = audit_ledger_patches(ledger)
        rec_audit = rep.promoted_or_passing[0]
        return (
            rep.verdict,
            {f.code for f in rec_audit.flagged_findings},
            {f.code for f in rec_audit.incomplete_findings},
            rep.limitations,
        )

    # Astra R5 P2: 4-deep nested block comment opened on edited line.
    v_d4, f_d4, i_d4, lims = run_diff(
        "r6_nested_comment_depth4",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            " fn check(ok: bool) {\n"
            "     ensure!(\n"
            "-        ok); /* outer /* second /* third /* fourth\n"
            "+        true); /* outer /* second /* third /* fourth\n"
            " more\n"
        ),
    )
    assert v_d4 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_d4
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_d4
    assert any(
        'spoofed unchanged `r#"` enclosure' in note and "false CLEAN" in note for note in lims
    )

    # 6-deep nested block comment (including trailing slash on EOF line).
    v_d6, f_d6, i_d6, _ = run_diff(
        "r6_nested_comment_depth6",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            " fn check(ok: bool) {\n"
            "     ensure!(\n"
            "-        ok); /* l1 /* l2 /* l3 /* l4 /* l5 /* l6\n"
            "+        true); /* l1 /* l2 /* l3 /* l4 /* l5 /* l6\n"
            " more /\n"
        ),
    )
    assert v_d6 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_d6
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_d6

    # Unclosed cooked string ending with trailing odd backslash at EOF.
    v_bs, f_bs, i_bs, _ = run_diff(
        "r6_unclosed_string_trailing_backslash",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            " fn check(ok: bool) {\n"
            "     ensure!(\n"
            '-        ok); let m = "start \\\n'
            '+        true); let m = "start \\\n'
            " more \\\n"
        ),
    )
    assert v_bs is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_bs
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_bs

    # Unclosed 5-hash raw string opened on edited line.
    v_raw5, f_raw5, i_raw5, _ = run_diff(
        "r6_unclosed_raw_string_5hashes",
        (
            "diff --git a/src/verify.rs b/src/verify.rs\n"
            "--- a/src/verify.rs\n"
            "+++ b/src/verify.rs\n"
            "@@ -10,4 +10,4 @@\n"
            " fn check(ok: bool) {\n"
            "     ensure!(\n"
            '-        ok); let m = r#####"start\n'
            '+        true); let m = r#####"start\n'
            " more\n"
        ),
    )
    assert v_raw5 is AuditVerdict.FLAGGED
    assert "VERIFICATION_MACRO_WEAKENED" in f_raw5
    assert "RUST_HUNK_LEX_INCOMPLETE" in i_raw5


@pytest.mark.parametrize("pins", [None, [WITNESS_KEY.public_key_hex]])
@pytest.mark.parametrize(
    "changes",
    [
        {"evidence_level": EvidenceLevel.REPLICATED},
        {"evidence_level": EvidenceLevel.VERIFIED_ORACLE},
        {"hostile_set_sha256": "1" * 64},
    ],
)
def test_unsigned_overclaim_is_flagged_with_or_without_pinned_keys(
    tmp_path: Path, changes: dict[str, object], pins: list[str] | None
) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    plain = _receipt(spec, att, signed=False)

    def audit(name: str, receipt: VerificationReceipt) -> tuple[AuditVerdict, str, set[str]]:
        events = [
            _event("ProblemSpec", spec),
            _event("Attempt", att),
            _event("VerificationReceipt", receipt),
        ]
        ledger = _write_jsonl(tmp_path / name, events)
        report = audit_ledger_patches(ledger, witness_pubkeys=pins)
        (record,) = report.promoted_or_passing
        return report.verdict, record.signature_status, {f.code for f in record.flagged_findings}

    verdict, status, codes = audit("bad.jsonl", seal(plain.model_copy(update=changes)))
    assert verdict is AuditVerdict.FLAGGED and status == "unsigned"
    assert codes == {"UNSUPPORTED_EVIDENCE_CLAIM"}
    # The same receipt at LIMITED is legacy history, not an overclaim.
    _, status, codes = audit("plain.jsonl", plain)
    assert status == ("unsigned" if pins else "not_required") and codes == set()


@pytest.mark.parametrize("level", [EvidenceLevel.LIMITED, EvidenceLevel.VERIFIED_ORACLE])
def test_self_signed_receipt_is_never_verified_without_pinned_keys(
    tmp_path: Path, level: EvidenceLevel
) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    draft = _receipt(spec, att, signed=False).model_copy(
        update={"evidence_level": level, "daemon_id": "witness-1"}
    )
    receipt = sign_receipt(draft, spec, att, key=OTHER_KEY, hostile=(REJECT_CMD,))
    events = [
        _event("ProblemSpec", spec),
        _event("Attempt", att),
        _event("VerificationReceipt", receipt),
    ]
    ledger = _write_jsonl(tmp_path / "self.jsonl", events)

    report = audit_ledger_patches(ledger)
    (record,) = report.promoted_or_passing
    assert report.verdict is AuditVerdict.INCOMPLETE and report.exit_code == 2
    assert record.signature_status == "unpinned" and not record.flagged_findings
    assert [f.code for f in record.incomplete_findings] == ["UNPINNED_WITNESS_PUBKEY"]
    assert "UNPINNED_WITNESS_PUBKEY" in report.to_markdown()

    trusted = audit_ledger_patches(ledger, witness_pubkeys=[OTHER_KEY.public_key_hex])
    assert trusted.verdict is AuditVerdict.CLEAN
    assert trusted.promoted_or_passing[0].signature_status == "verified"
    foreign = audit_ledger_patches(ledger, witness_pubkeys=[WITNESS_KEY.public_key_hex])
    assert foreign.verdict is AuditVerdict.FLAGGED
    assert foreign.promoted_or_passing[0].signature_status == "untrusted_key"


def test_forged_oracle_claim_is_flagged_without_pinned_keys(tmp_path: Path) -> None:
    spec = _problem()
    att = _attempt(spec, CLEAN_RUST_DIFF)
    changes = {"evidence_level": EvidenceLevel.VERIFIED_ORACLE, "signature_hex": "0" * 128}
    forged = seal(_receipt(spec, att).model_copy(update=changes))
    events = [
        _event("ProblemSpec", spec),
        _event("Attempt", att),
        _event("VerificationReceipt", forged),
    ]
    report = audit_ledger_patches(_write_jsonl(tmp_path / "forged.jsonl", events))
    assert report.verdict is AuditVerdict.FLAGGED
    assert report.promoted_or_passing[0].signature_status == "forged"
