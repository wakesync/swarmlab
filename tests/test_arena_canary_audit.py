"""Arena canary audit on synthetic receipts, signed with the repo's own signing code.

No test here uses a receipt from a real VM. The registry, the timings and the noise model of the
simulation are made up as well.
"""

from __future__ import annotations

import ast
import errno
import json
import math
import os
import random
import runpy
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import pytest

import test_run1_staging as staging
from swarmlab.cluster import arena_canary_audit as canary
from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
)
from swarmlab.contracts.fp2 import FP2_FAST, fp2_extract_timing_samples
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.models import HostTelemetry
from swarmlab.mcp.join_cli import WITNESS_SIGNED_RECEIPT_FIELDS, WITNESS_UNSIGNED_RECEIPT_FIELDS
from swarmlab.sandbox.firecracker import CommandResult
from swarmlab.sandbox.host_telemetry import detect_telemetry_anomalies
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from test_fp2_packs import real_output_data
from witness_signing import seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_arena_canary.py"
MODULE = ROOT / "src" / "swarmlab" / "cluster" / "arena_canary_audit.py"
KEYS = [ed25519.keypair_from_seed(bytes([n]) * 32) for n in range(1, 5)]
DAEMONS = [f"{n:032x}" for n in range(1, 5)]
NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROBLEM = "canary-problem"
COMMAND = "verify"
BASE = "a" * 40
ENV = "e" * 64
BASELINE = 2.0
RULES = canary.Rules(problem_id=PROBLEM, command_sha256=sha256_text(COMMAND))
RUNS = canary.MIN_RUNS
jailed_env = staging.jailed_env

type Load = Callable[..., canary.Registry]


def _entry(n: int, **changes: Any) -> dict[str, Any]:
    entry = {
        "pubkey_hex": KEYS[n].public_key_hex,
        "host_id": f"host-{n}",
        "rootfs_sha256": "c" * 64,
        "expected_base_sha": BASE,
        "baseline_median_s": BASELINE,
    }
    return entry | changes


def _write_registry(path: Path, data: object) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    path.chmod(0o644)
    return path


def _write_receipts(directory: Path, rows: Sequence[VerificationReceipt]) -> Path:
    directory.mkdir()
    for index, row in enumerate(rows):
        (directory / f"{index:04d}.json").write_bytes(LedgerStore.encode(row))
    return directory


@pytest.fixture
def registry(tmp_path: Path) -> Load:
    def load(data: object = None) -> canary.Registry:
        path = _write_registry(tmp_path / "fleet.json", data or {DAEMONS[0]: _entry(0)})
        return canary.load_registry(path)

    return load


def _receipt(
    run: int = 0,
    *,
    n: int = 0,
    speed: float = 1.0,
    key: int | None = None,
    patch: str = "",
    problem_id: str = PROBLEM,
    base: str = BASE,
    command: str = COMMAND,
    hostile: tuple[str, ...] = (),
    nonce: str | None = None,
    run_id: str | None = None,
    **changes: Any,
) -> VerificationReceipt:
    """One signed canary of Witness ``n``. ``speed`` is the median of the run / baseline."""
    problem = ProblemSpec(
        problem_id=PROBLEM,
        title="t",
        description="t",
        repo_url="t",
        base_sha=base,
        verifier=VerifierSpec(
            command=(command,), metric_key="score", direction=MetricDirection.MINIMIZE
        ),
    ).model_copy(update={"problem_id": problem_id})  # Receipts allow any text here.
    attempt = Attempt(
        attempt_id="a" * 64,
        problem_id=problem_id,
        base_sha=base,
        contributor_id="t",
        model=ModelInfo(family="t", model_name="t"),
        hypothesis="t",
        patch_diff=patch,
        created_at=NOW,
    )
    middle = BASELINE * speed
    fields: dict[str, Any] = {
        "receipt_id": "0" * 64,
        "attempt_id": attempt.attempt_id,
        "problem_id": problem_id,
        "daemon_id": DAEMONS[n],
        "verdict": Verdict.PASS,
        "metric_value": 1.0,
        "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
        "security_acceptance": True,
        "stdout_sha256": "1" * 64,
        "stderr_sha256": "2" * 64,
        "duration_seconds": 10.0,
        "environment_digest": ENV,
        "replayed_from_base_sha": base,
        "verified_at": NOW + timedelta(hours=run),
        "timing_samples_s": (middle, middle * 0.99, middle * 1.01),
        "warmup_samples_s": (middle * 1.2,),
        "host_telemetry": HostTelemetry(),
    }
    return sign_receipt(
        VerificationReceipt(**(fields | changes)),
        problem,
        attempt,
        key=KEYS[n if key is None else key],
        nonce=nonce or f"nonce-{n}-{run:020d}",
        run_id=run_id or f"vm-{n}-{run}",
        hostile=hostile,
    )


def _runs(count: int = RUNS, *, start: int = 0, **changes: Any) -> list[VerificationReceipt]:
    return [_receipt(run, **changes) for run in range(start, start + count)]


def _unsigned(run: int = 0, **changes: Any) -> VerificationReceipt:
    """The shape the agent writes when it attaches no signature, for example after an error."""
    dropped = dict.fromkeys(
        (
            "signature_hex",
            "signer_pubkey_hex",
            "patch_sha256",
            "command_sha256",
            "daemon_id",
            "run_id",
            "request_nonce",
            "timing_samples_s",
            "warmup_samples_s",
        )
    )
    return seal(_receipt(run).model_copy(update=dropped | changes))


def _audit(
    rows: Sequence[VerificationReceipt],
    registry: canary.Registry,
    rules: canary.Rules = RULES,
    *,
    ordered: bool = False,
) -> canary.Report:
    return canary.audit(canary.Bundle(rows, ordered), registry, rules)


def _only(report: canary.Report) -> canary.Host:
    assert len(report.hosts) == 1
    return report.hosts[0]


# Verdicts ---------------------------------------------------------------------------------


def test_enough_steady_runs_are_healthy(registry: Load) -> None:
    report = _audit(_runs(), registry())
    host = _only(report)
    assert (report.verdict, host.verdict) == ("HEALTHY", "HEALTHY")
    assert host.remarks == ["ENVIRONMENT_NOT_PINNED"]
    assert report.caveats == host.caveats == list(canary.HEALTHY_CAVEATS)
    assert [entry.role for entry in host.receipts] == ["timed"] * RUNS
    pinned = registry({DAEMONS[0]: _entry(0, environment_digest=ENV)})
    assert _only(_audit(_runs(), pinned)).remarks == []


def test_too_little_evidence_is_incomplete(registry: Load) -> None:
    fleet = registry()

    def missing(rows: Sequence[VerificationReceipt]) -> list[str]:
        report = _audit(rows, fleet)
        assert report.verdict == "INCOMPLETE" and report.caveats == []
        return _only(report).missing

    assert missing([]) == ["NO_RECEIPTS"]
    assert missing(_runs(RUNS - 1)) == ["TOO_FEW_RUNS"]
    # Many samples in few runs do not help, and exact copies are not runs.
    assert missing(_runs(RUNS - 1, timing_samples_s=(2.0,) * 500)) == ["TOO_FEW_RUNS"]
    assert missing([*_runs(RUNS - 1), _receipt(0)]) == ["TOO_FEW_RUNS"]
    for samples in (None, (2.0, 2.0)):
        thin = _receipt(RUNS, timing_samples_s=samples)
        assert missing([*_runs(), thin]) == ["TOO_FEW_SAMPLES"]
        assert missing([thin]) == ["TOO_FEW_RUNS", "TOO_FEW_SAMPLES"]
    # Even far too slow runs give no timing verdict below the minimum.
    assert missing(_runs(RUNS - 1, speed=3.0)) == ["TOO_FEW_RUNS"]


def test_no_active_host_is_incomplete(registry: Load) -> None:
    for data in ("{}", {DAEMONS[0]: _entry(0, active=False)}):
        report = _audit([], registry(data))
        assert (report.verdict, report.missing) == ("INCOMPLETE", ["NO_ACTIVE_HOST"])


def test_each_host_is_reported_and_the_worst_one_wins(registry: Load) -> None:
    fleet = registry({DAEMONS[n]: _entry(n) for n in range(4)})
    rows = [
        *_runs(n=0),
        *_runs(n=1, speed=1.5),
        *_runs(n=2, security_acceptance=False),
    ]
    report = _audit(rows, fleet)
    verdicts = {host.host_id: host.verdict for host in report.hosts}
    assert verdicts == {
        "host-0": "HEALTHY",
        "host-1": "DEGRADED",
        "host-2": "REFUSED",
        "host-3": "INCOMPLETE",
    }
    assert report.verdict == "REFUSED"
    assert _audit(rows[: 2 * RUNS], fleet).verdict == "DEGRADED"
    assert _audit(rows[:RUNS], fleet).verdict == "INCOMPLETE"
    shuffled = random.Random(0).sample(rows, len(rows))
    assert canary.render_json(_audit(shuffled, fleet)) == canary.render_json(report)


# Integrity --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "changes"),
    [
        ("KEY_MISMATCH", {"key": 1}),
        ("NOT_SECURITY_ACCEPTED", {"security_acceptance": False}),
        ("PROBLEM_MISMATCH", {"problem_id": "other"}),
        ("COMMAND_MISMATCH", {"command": "other"}),
        ("BASE_MISMATCH", {"base": "b" * 40}),
        ("PATCH_NOT_IDENTITY", {"patch": "\n"}),
        ("RUN_REUSED", {"nonce": f"nonce-0-{0:020d}"}),
        ("RUN_REUSED", {"run_id": "vm-0-0"}),
        ("DAEMON_NOT_LISTED", {"n": 1}),
    ],
)
@pytest.mark.parametrize("speed", [1.0, 3.0])
def test_integrity_failures_refuse_whatever_the_timing(
    registry: Load, code: str, changes: dict[str, Any], speed: float
) -> None:
    report = _audit([*_runs(speed=speed), _receipt(99, **changes)], registry())
    assert report.verdict == "REFUSED"
    found = {code for host in report.hosts for code in host.refusals}
    found |= {code for entry in report.receipts_without_host for code in entry.reasons}
    assert found == {code}


def test_inactive_daemon_and_pinned_environment_refuse(registry: Load) -> None:
    fleet = registry({DAEMONS[0]: _entry(0), DAEMONS[1]: _entry(1, active=False)})
    report = _audit([*_runs(), _receipt(n=1)], fleet)
    assert [host.refusals for host in report.hosts] == [[], ["WITNESS_INACTIVE"]]
    assert report.verdict == "REFUSED"
    pinned = registry({DAEMONS[0]: _entry(0, environment_digest="9" * 64)})
    assert _only(_audit(_runs(), pinned)).refusals == ["ENVIRONMENT_MISMATCH"]


def test_only_pinned_patches_are_identities(registry: Load) -> None:
    assert sha256_text("") == canary.EMPTY_PATCH_SHA256
    rows = _runs(patch="no change")
    assert _only(_audit(rows, registry())).refusals == ["PATCH_NOT_IDENTITY"]
    pinned = replace(RULES, identity_patches=frozenset({sha256_text("no change")}))
    assert _audit(rows, registry(), pinned).verdict == "HEALTHY"
    assert _audit(_runs(), registry(), pinned).verdict == "HEALTHY"


def test_unauthenticated_receipts_refuse_and_leave_no_host_healthy(registry: Load) -> None:
    fleet = registry({DAEMONS[n]: _entry(n) for n in range(2)})
    good = [*_runs(n=0), *_runs(n=1)]
    assert _audit(good, fleet).verdict == "HEALTHY"
    forged = seal(_receipt(50).model_copy(update={"timing_samples_s": (2.0, 2.0, 2.0)}))
    for bad, codes in (
        (forged, ["SIGNATURE_INVALID"]),
        (_unsigned(), ["UNSIGNED"]),
        (_unsigned(verdict=Verdict.ERROR, metric_value=None), ["UNSIGNED_OUTCOME"]),
    ):
        report = _audit([*good, bad], fleet)
        assert report.verdict == "REFUSED"
        assert not any(host.verdict == "HEALTHY" for host in report.hosts)
        assert "UNAUTHENTICATED_RECEIPT_IN_BUNDLE" in report.hosts[1].missing
        entries = [*report.hosts[0].receipts, *report.receipts_without_host]
        assert [set(codes) <= set(e.reasons) for e in entries if e.role == "refused"] == [True]


def test_failed_runs_are_not_dropped(registry: Load) -> None:
    for verdict in (Verdict.FAIL, Verdict.TIMEOUT, Verdict.REJECTED_VACUOUS):
        host = _only(_audit([*_runs(), _receipt(50, verdict=verdict)], registry()))
        assert (host.verdict, host.degraded) == ("DEGRADED", ["CANARY_FAILED"])
        # fail and rejected_vacuous have the same signature, so only the outcome is signed.
        outcome = "timeout" if verdict is Verdict.TIMEOUT else "fail"
        assert host.signed_outcomes == {"pass": RUNS, outcome: 1}
        assert host.reported_verdicts_unsigned == {"pass": RUNS, verdict.value: 1}
        assert [e.role for e in host.receipts].count("failed") == 1
    for verdict in (Verdict.ERROR, Verdict.REJECTED_HOSTILE):
        report = _audit([*_runs(), _unsigned(verdict=verdict)], registry())
        assert report.verdict == "REFUSED"


def test_the_exact_verdict_is_not_signed(registry: Load) -> None:
    failed = _receipt(50, verdict=Verdict.FAIL)
    renamed = seal(failed.model_copy(update={"verdict": Verdict.REJECTED_VACUOUS}))
    hosts = [_only(_audit([*_runs(), row], registry())) for row in (failed, renamed)]
    assert [host.verdict for host in hosts] == ["DEGRADED", "DEGRADED"]
    assert hosts[0].signed_outcomes == hosts[1].signed_outcomes == {"pass": RUNS, "fail": 1}
    assert "verdict" not in canary.SIGNED_FIELDS_USED and "verdict" in canary.SIGNED_IN_PART


def test_evidence_level_is_not_required_but_its_proof_is(registry: Load) -> None:
    for level in (EvidenceLevel.UNTESTED, EvidenceLevel.LIMITED):
        assert _audit(_runs(evidence_level=level), registry()).verdict == "HEALTHY"
    top = EvidenceLevel.VERIFIED_ORACLE
    assert _audit(_runs(evidence_level=top, hostile=("false",)), registry()).verdict == "HEALTHY"
    host = _only(_audit(_runs(evidence_level=top), registry()))
    assert host.refusals == ["SIGNATURE_INVALID"]


# Every deciding field ---------------------------------------------------------------------

# One changed value per receipt field. The change is not signed again.
FIELD_EDITS: dict[str, Any] = {
    "receipt_id": "9" * 64,
    "attempt_id": "9" * 64,
    "problem_id": "other",
    "verdict": Verdict.FAIL,
    "metadata": {"messages_sha256": "9" * 64},
    "metric_value": 9.0,
    "metrics": {"x": 9.0},
    "evidence_level": EvidenceLevel.VERIFIED_ORACLE,
    "sandbox_kind": SandboxKind.DOCKER,
    "security_acceptance": False,
    "allow_unsandboxed_reason": "x",
    "stdout_sha256": "9" * 64,
    "stderr_sha256": "9" * 64,
    "duration_seconds": 9.0,
    "host_telemetry": HostTelemetry(memory_oom_events=1),
    "environment_digest": "9" * 64,
    "replayed_from_base_sha": "9" * 40,
    "verified_at": datetime(2020, 1, 1, tzinfo=UTC),
    "failure_reason": "x",
    "patch_sha256": "9" * 64,
    "command_sha256": "9" * 64,
    "daemon_id": DAEMONS[2],
    "run_id": "other",
    "request_nonce": "9" * 32,
    "signature_hex": "9" * 128,
    "signer_pubkey_hex": KEYS[2].public_key_hex,
    "timing_samples_s": (2.0, 2.0, 2.0),
    "warmup_samples_s": (9.0,),
    "hostile_set_sha256": "9" * 64,
    "hostile_attestations": (),
}
# Unsigned fields that no rule reads.
IGNORED = {
    "allow_unsandboxed_reason",
    "attempt_id",
    "failure_reason",
    "metadata",
    "sandbox_kind",  # The model already ties security_acceptance to Firecracker.
}
# Unsigned fields that a rule reads but nothing can check. The caveats name both.
TRUSTED = {"duration_seconds", "verified_at"}


def test_field_lists_match_the_contract() -> None:
    signed = {*canary.SIGNED_FIELDS_USED, *canary.SIGNED_IN_PART}
    assert signed <= set(WITNESS_SIGNED_RECEIPT_FIELDS)
    assert set(canary.UNSIGNED_FIELDS_USED) <= set(WITNESS_UNSIGNED_RECEIPT_FIELDS)
    assert set(FIELD_EDITS) == set(VerificationReceipt.model_fields)
    unsigned = set(WITNESS_UNSIGNED_RECEIPT_FIELDS) - {"signature_hex", "signer_pubkey_hex"}
    assert unsigned == IGNORED | set(canary.UNSIGNED_FIELDS_USED) and unsigned >= TRUSTED
    facts = {*canary.REGISTRY_ONLY_FACTS, *canary.REGISTRY_PINS}
    assert facts == set(canary.Witness.model_fields)
    caveats = " ".join(canary.HEALTHY_CAVEATS)
    assert "Receipt times are not signed" in caveats and "duration_seconds" in caveats


@pytest.mark.parametrize("name", FIELD_EDITS)
def test_one_changed_receipt_field_never_keeps_the_verdict(registry: Load, name: str) -> None:
    changed = _receipt(RUNS).model_copy(update={name: FIELD_EDITS[name]})
    if name != "receipt_id":
        changed = seal(changed)
    verdict = _audit([*_runs(), changed], registry()).verdict
    if name in IGNORED | TRUSTED:
        assert verdict == "HEALTHY"
    else:
        assert verdict == ("DEGRADED" if name == "host_telemetry" else "REFUSED")


@pytest.mark.parametrize(
    ("name", "value", "verdict"),
    [
        ("pubkey_hex", KEYS[3].public_key_hex, "REFUSED"),
        ("expected_base_sha", "9" * 40, "REFUSED"),
        ("environment_digest", "9" * 64, "REFUSED"),
        ("active", False, "REFUSED"),
        ("baseline_median_s", 1.0, "DEGRADED"),
        # Nothing in a receipt can contradict these two.
        ("host_id", "other", "HEALTHY"),
        ("rootfs_sha256", "9" * 64, "HEALTHY"),
    ],
)
def test_changed_registry_fields(registry: Load, name: str, value: object, verdict: str) -> None:
    fleet = registry({DAEMONS[0]: _entry(0, **{name: value})})
    assert _audit(_runs(), fleet).verdict == verdict


# Timing -----------------------------------------------------------------------------------


def _flat(value: float) -> dict[str, Any]:
    return {"timing_samples_s": (value,) * 3, "warmup_samples_s": None}


def test_shift_limits_are_exact(registry: Load) -> None:
    def degraded(value: float, baseline: float = 1.0) -> list[str]:
        fleet = registry({DAEMONS[0]: _entry(0, baseline_median_s=baseline)})
        return _only(_audit(_runs(**_flat(value)), fleet)).degraded

    assert degraded(1.1) == []
    assert degraded(1.1000000000000003) == ["SLOWER_THAN_BASELINE"]
    # 0.1 * 1.1 is above 0.11 in floats. As written, it is the limit.
    assert degraded(0.11, 0.1) == []
    assert degraded(1.0, 1.1) == []
    assert degraded(0.9999999999999999, 1.1) == ["FASTER_THAN_BASELINE"]


def test_figures_beyond_a_float_keep_their_size(registry: Load) -> None:
    for value, baseline, code, shown in (
        (1.7e308, 1e-6, "SLOWER_THAN_BASELINE", "1.700000E+314"),
        (5e-324, 86400.0, "FASTER_THAN_BASELINE", "5.787037E-329"),
    ):
        fleet = registry({DAEMONS[0]: _entry(0, baseline_median_s=baseline)})
        report = _audit(_runs(**_flat(value)), fleet)
        host = _only(report)
        assert host.degraded == [code]
        window = host.series[0].latest_runs
        assert (window.median_vs_baseline, window.relative_iqr) == (shown, 0.0)
        assert f'"median_vs_baseline": "{shown}"' in canary.render_json(report)
        assert f"median / baseline {shown}," in canary.render_markdown(report)


def test_zero_spread_does_not_make_later_runs_outliers(registry: Load) -> None:
    rows = [*_runs(3 * RUNS, **_flat(2.0)), _receipt(90, **_flat(2.1))]
    host = _only(_audit(rows, registry()))
    assert host.verdict == "HEALTHY"
    assert host.series[0].all_runs == canary.Window(3 * RUNS + 1, 1.0, 0.0, 0.0, 0.0)


def test_one_slow_run_is_only_a_remark(registry: Load) -> None:
    host = _only(_audit([*_runs(), _receipt(50, speed=3.0)], registry()))
    assert host.verdict == "HEALTHY" and "RUNS_OUTSIDE_LIMITS" in host.remarks
    assert host.series[0].single_runs_outside_limits == canary.SingleRuns(1, 0, 0, 0)


def test_recent_slowdown_shows_after_a_long_good_history(registry: Load) -> None:
    rows = [*_runs(50), *_runs(RUNS, start=50, speed=1.2)]
    host = _only(_audit(rows, registry()))
    assert host.degraded == ["SLOWER_THAN_BASELINE"]
    assert host.series[0].all_runs.median_vs_baseline == 1.0
    assert host.series[0].latest_runs == canary.Window(RUNS, 1.2, 0.0, 0.0, 0.01)
    # An old slow phase that is over still shows while it is most of the history.
    rows = [*_runs(50, speed=1.2), *_runs(RUNS, start=50)]
    assert _only(_audit(rows, registry())).degraded == ["SLOWER_THAN_BASELINE"]


# For each rule, the last ``MIN_RUNS`` runs that break it after a long good history.
def _turned_bad() -> dict[str, list[VerificationReceipt]]:
    pressed = HostTelemetry(psi_cpu_some_usec=2_000_001)
    noisy = [_receipt(24 + run, speed=(0.85, 1.05)[run % 2]) for run in range(RUNS)]
    return {
        "SLOWER_THAN_BASELINE": _runs(start=24, speed=1.2),
        "FASTER_THAN_BASELINE": _runs(start=24, speed=0.8),
        "NOISY_BETWEEN_RUNS": noisy,
        "NOISY_WITHIN_RUNS": _runs(start=24, timing_samples_s=(1.0, 2.0, 3.0)),
        "SLOWER_THAN_WARMUP": _runs(start=24, warmup_samples_s=(1.0,)),
        "HOST_PRESSURE": [
            *_runs(RUNS - 3, start=24),
            *_runs(3, start=24 + RUNS - 3, host_telemetry=pressed),
        ],
        "OUT_OF_MEMORY": [
            *_runs(RUNS - 1, start=24),
            _receipt(31, host_telemetry=HostTelemetry(memory_oom_events=1)),
        ],
        "CANARY_FAILED": [*_runs(RUNS - 1, start=24), _receipt(31, verdict=Verdict.FAIL)],
        "ENVIRONMENT_CHANGED": _runs(start=24, environment_digest="f" * 64),
    }


def test_every_rule_sees_a_series_that_turns_bad_at_the_end(registry: Load) -> None:
    cases = _turned_bad()
    assert set(cases) == {rule.code for rule in canary.DRIFT_RULES}
    fleet = registry()
    history = _runs(24)
    assert _audit(history, fleet).verdict == "HEALTHY"
    for code, recent in cases.items():
        host = _only(_audit([*history, *recent], fleet))
        assert (host.verdict, host.degraded) == ("DEGRADED", [code])


def test_every_rule_sees_a_series_that_was_bad_only_at_the_start(registry: Load) -> None:
    pressed = HostTelemetry(psi_cpu_some_usec=2_100_000)
    cases = {
        "SLOWER_THAN_BASELINE": _runs(24, speed=1.2),
        "FASTER_THAN_BASELINE": _runs(24, speed=0.8),
        "NOISY_BETWEEN_RUNS": [_receipt(run, speed=(0.85, 1.05)[run % 2]) for run in range(24)],
        "NOISY_WITHIN_RUNS": _runs(24, timing_samples_s=(1.0, 2.0, 3.0)),
        "SLOWER_THAN_WARMUP": _runs(24, warmup_samples_s=(1.0,)),
        "HOST_PRESSURE": _runs(24, host_telemetry=pressed),
        "OUT_OF_MEMORY": [
            _receipt(host_telemetry=HostTelemetry(memory_oom_events=1)),
            *_runs(23, start=1),
        ],
        "CANARY_FAILED": [_receipt(verdict=Verdict.FAIL), *_runs(23, start=1)],
        "ENVIRONMENT_CHANGED": _runs(24, environment_digest="f" * 64),
    }
    assert set(cases) == {rule.code for rule in canary.DRIFT_RULES}
    fleet = registry()
    for code, early in cases.items():
        host = _only(_audit([*early, *_runs(start=24)], fleet))
        assert (host.verdict, host.degraded) == ("DEGRADED", [code])


def test_both_windows_are_shown(registry: Load) -> None:
    cases = _turned_bad()
    history = _runs(24)
    host = _only(_audit([*history, *cases["NOISY_WITHIN_RUNS"]], registry()))
    part = host.series[0]
    assert part.all_runs.relative_iqr_within_runs == 0.01
    assert part.latest_runs.relative_iqr_within_runs == 0.5
    assert part.single_runs_outside_limits.noisy == RUNS
    report = _audit([*history, *cases["SLOWER_THAN_WARMUP"]], registry())
    part = _only(report).series[0]
    assert part.all_warmups == canary.WarmupWindow(24 + RUNS, 1 / 1.2)
    assert part.latest_warmups == canary.WarmupWindow(RUNS, 2.0)
    assert part.single_runs_outside_limits.slower_than_warmup == RUNS
    markdown = canary.render_markdown(report)
    assert f"Latest runs with warmup: {RUNS}, measured / warmup 2\n" in markdown
    host = _only(_audit([*history, *cases["HOST_PRESSURE"]], registry()))
    t = host.telemetry
    assert (t.under_pressure, t.receipts_with_telemetry) == (3, 24 + RUNS)
    assert (t.latest_under_pressure, t.latest_receipts_with_telemetry) == (3, RUNS)


def test_warmup_rule_has_its_own_latest_runs_and_minimum(registry: Load) -> None:
    slow: dict[str, Any] = {"warmup_samples_s": (1.0,)}
    without: dict[str, Any] = {"warmup_samples_s": None}
    for count, degraded in ((RUNS - 1, []), (RUNS, ["SLOWER_THAN_WARMUP"])):
        rows = [*_runs(count, **slow), *_runs(start=50, **without)]
        host = _only(_audit(rows, registry()))
        assert host.degraded == degraded
        assert {"RUNS_OUTSIDE_LIMITS", "WARMUP_MISSING"} <= set(host.remarks)
        assert host.series[0].latest_warmups == canary.WarmupWindow(count, 2.0)
    rows = [*_runs(24), *_runs(start=24, **slow), *_runs(start=50, **without)]
    assert _only(_audit(rows, registry())).degraded == ["SLOWER_THAN_WARMUP"]


def test_a_spread_equal_to_the_limit_is_allowed(registry: Load) -> None:
    within = _runs(timing_samples_s=(1.7, 2.0, 2.3))
    between = [*_runs(4, speed=0.925), *_runs(4, start=4, speed=1.075)]
    for rows, name in ((within, "relative_iqr_within_runs"), (between, "relative_iqr")):
        host = _only(_audit(rows, registry()))
        assert (host.verdict, getattr(host.series[0].all_runs, name)) == ("HEALTHY", 0.15)
        assert host.series[0].single_runs_outside_limits.noisy == 0


def test_ratios_equal_to_the_tolerance_are_allowed(registry: Load) -> None:
    for value, warmup, baseline in ((2.2, 2.0, 2.0), (2.0, None, 2.2)):
        samples = None if warmup is None else (warmup,)
        fleet = registry({DAEMONS[0]: _entry(0, baseline_median_s=baseline)})
        rows = _runs(timing_samples_s=(value,) * 3, warmup_samples_s=samples)
        host = _only(_audit(rows, fleet))
        assert (host.verdict, host.degraded) == ("HEALTHY", [])
        assert host.series[0].single_runs_outside_limits == canary.SingleRuns(0, 0, 0, 0)


def test_noise_is_found_between_and_within_runs(registry: Load) -> None:
    rows = [_receipt(run, speed=(0.85, 1.05)[run % 2]) for run in range(RUNS)]
    assert _only(_audit(rows, registry())).degraded == ["NOISY_BETWEEN_RUNS"]
    rows = _runs(timing_samples_s=(1.6, 2.0, 2.4))
    assert _only(_audit(rows, registry())).degraded == ["NOISY_WITHIN_RUNS"]


def test_warmup_is_compared_in_one_direction(registry: Load) -> None:
    host = _only(_audit(_runs(warmup_samples_s=(1.0,)), registry()))
    assert host.degraded == ["SLOWER_THAN_WARMUP"]
    assert host.series[0].all_warmups.measured_vs_warmup == 2.0
    host = _only(_audit(_runs(warmup_samples_s=(50.0,)), registry()))
    assert (host.verdict, host.series[0].all_warmups.measured_vs_warmup) == ("HEALTHY", 0.04)
    host = _only(_audit(_runs(warmup_samples_s=None), registry()))
    assert (host.verdict, host.series[0].all_warmups) == ("HEALTHY", canary.WarmupWindow(0, None))


def test_environments_are_never_mixed(registry: Load) -> None:
    rows = [*_runs(), *_runs(RUNS - 1, start=50, speed=3.0, environment_digest="f" * 64)]
    host = _only(_audit(rows, registry()))
    assert (host.degraded, host.missing) == (["ENVIRONMENT_CHANGED"], ["TOO_FEW_RUNS"])
    assert [part.all_runs.runs for part in host.series] == [RUNS, RUNS - 1]


def test_restarted_daemons_of_one_host_are_one_series(registry: Load) -> None:
    fleet = registry({DAEMONS[0]: _entry(0), DAEMONS[1]: _entry(1, host_id="host-0")})
    rows = [*_runs(4), *_runs(4, n=1, start=4)]
    host = _only(_audit(rows, fleet))
    assert (host.verdict, host.active_daemons) == ("HEALTHY", 2)
    assert host.series[0].all_runs.runs == 8


def test_order_of_time(registry: Load) -> None:
    rows = _runs()
    swapped = [rows[1], rows[0], *rows[2:]]
    assert _audit(rows, registry(), ordered=True).verdict == "HEALTHY"
    host = _only(_audit(swapped, registry(), ordered=True))
    assert (host.verdict, host.missing) == ("INCOMPLETE", ["ORDER_CONFLICT"])
    assert _audit(swapped, registry()).verdict == "HEALTHY"
    # Equal times in the lines are not a reversed order.
    host = _only(_audit(_runs(verified_at=NOW), registry(), ordered=True))
    assert (host.verdict, host.missing) == ("HEALTHY", [])
    # Runs with equal times all count as latest, in any order.
    tied = [_receipt(run, speed=1.0 + run / 100, verified_at=NOW) for run in range(2 * RUNS)]
    reports = [_audit(part, registry()) for part in (tied, tied[::-1])]
    assert canary.render_json(reports[0]) == canary.render_json(reports[1])
    host = _only(reports[0])
    assert "EQUAL_TIMES" in host.remarks and host.series[0].latest_runs.runs == 2 * RUNS


def _simulated(rate: canary.SimulatedRate, trials: int) -> tuple[float, float]:
    """Percent of simulated hosts with any finding, and with SLOWER_THAN_BASELINE."""
    rng = random.Random(f"{rate.speed}-{rate.noise}-{rate.spikes}-{rate.runs}")
    template = _receipt()
    hits = slower = 0
    for _ in range(trials):
        rows: list[canary._Row] = []
        for run in range(rate.runs):
            level = BASELINE * rate.speed * rng.lognormvariate(0, rate.noise)
            level *= 1.3 if rate.spikes and rng.random() < 0.05 else 1
            warmup, *samples = (level * rng.lognormvariate(0, rate.noise / 2) for _ in range(6))
            receipt = template.model_copy(
                update={
                    "timing_samples_s": tuple(samples),
                    "warmup_samples_s": (warmup,),
                    "verified_at": NOW + timedelta(hours=run),
                }
            )
            rows.append(canary._Row(run, str(run), receipt, None, True, []))
        found = canary._series(rows, Fraction(2), RULES).degraded
        hits += bool(found)
        slower += "SLOWER_THAN_BASELINE" in found
    return 100 * hits / trials, 100 * slower / trials


@pytest.mark.parametrize("rate", canary.SIMULATED_RATES, ids=str)
def test_published_error_rates_can_be_reproduced(rate: canary.SimulatedRate) -> None:
    """With fewer trials than the published 2,000, so within four standard errors."""
    trials = 100
    published = (rate.any_finding, rate.slower_than_baseline)
    for found, expected in zip(_simulated(rate, trials), published, strict=True):
        assert abs(found - expected) <= 2 + 4 * math.sqrt(expected * (100 - expected) / trials)


# Telemetry --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "name"),
    [
        ("cpu_throttled_usec", "cpu_throttled"),
        ("psi_cpu_some_usec", "cpu_pressure"),
        ("psi_mem_some_usec", "memory_pressure"),
        ("psi_io_some_usec", "io_pressure"),
    ],
)
def test_pressure_needs_a_share_of_the_time_and_of_the_runs(
    registry: Load, field: str, name: str
) -> None:
    def host(usec: int, runs: int) -> canary.Host:
        pressed = HostTelemetry.model_validate({field: usec})
        rows = [*_runs(runs, host_telemetry=pressed), *_runs(RUNS - runs, start=runs)]
        return _only(_audit(rows, registry()))

    # A run lasts 10 s, so 20% are 2 s.
    assert host(2_000_000, RUNS).verdict == "HEALTHY"
    assert host(2_000_001, 2).verdict == "HEALTHY"
    found = host(2_000_001, 3)
    assert found.degraded == ["HOST_PRESSURE"]
    assert getattr(found.telemetry, name) == 3


def test_out_of_memory_and_labels(registry: Load) -> None:
    writer = detect_telemetry_anomalies(
        HostTelemetry(
            pmu_available=True,
            instructions=0,
            memory_oom_kill_events=1,
            psi_cpu_some_usec=900,
            pmu_min_coverage=0.1,
        ),
        vm_wall_ms=1,
        verdict_passed=True,
    )
    assert sorted(writer) == sorted(canary.KNOWN_LABELS)
    for event in ("memory_oom_events", "memory_oom_kill_events"):
        only = HostTelemetry.model_validate({event: 1})
        host = _only(_audit([*_runs(), _receipt(50, host_telemetry=only)], registry()))
        assert host.degraded == ["OUT_OF_MEMORY"]
    noted = HostTelemetry(anomalies=(*writer, "private-\x1b[31m|`<b>"))
    report = _audit([*_runs(), _receipt(50, host_telemetry=noted)], registry())
    host = _only(report)
    assert host.degraded == ["OUT_OF_MEMORY"]
    assert host.telemetry.known_labels == dict.fromkeys(canary.KNOWN_LABELS, 1)
    assert host.telemetry.other_labels == 1
    text = canary.render_json(report) + canary.render_markdown(report)
    assert "private" not in text and "Temperature: not available" in text


def test_pressure_needs_two_receipts_and_can_rest_on_the_label(registry: Load) -> None:
    def verdict(pressed: HostTelemetry, runs: int, others: HostTelemetry | None) -> str:
        rows = [
            *_runs(runs, host_telemetry=pressed),
            *_runs(RUNS - runs, start=runs, host_telemetry=others),
        ]
        return _audit(rows, registry()).verdict

    for pressed in (
        HostTelemetry(psi_cpu_some_usec=2_000_001),
        HostTelemetry(anomalies=("high_host_cpu_psi",)),
    ):
        assert verdict(pressed, 1, None) == "HEALTHY"
        assert verdict(pressed, 2, None) == "DEGRADED"
        # Adding empty unsigned telemetry removes the finding. Notes and caveats say so.
        assert verdict(pressed, 2, HostTelemetry()) == "HEALTHY"
    assert any("can add or remove HOST_PRESSURE" in note for note in canary.NOTES)
    assert any("can hide host pressure" in caveat for caveat in canary.HEALTHY_CAVEATS)
    assert "only has the label" in canary.EXPLANATIONS["HOST_PRESSURE"]


def test_the_latest_telemetry_skips_receipts_without_it(registry: Load) -> None:
    pressed = HostTelemetry(psi_cpu_some_usec=2_100_000)
    rows = [
        *_runs(24),
        *_runs(3, start=24, host_telemetry=pressed),
        *_runs(start=27, host_telemetry=None),
    ]
    host = _only(_audit(rows, registry()))
    assert (host.verdict, host.degraded) == ("DEGRADED", ["HOST_PRESSURE"])
    t = host.telemetry
    assert (t.latest_under_pressure, t.latest_receipts_with_telemetry) == (3, RUNS)


def test_missing_telemetry_is_a_remark(registry: Load) -> None:
    host = _only(_audit(_runs(host_telemetry=None), registry()))
    assert host.verdict == "HEALTHY" and "TELEMETRY_MISSING" in host.remarks


# The real daemon --------------------------------------------------------------------------


def _fp2_stdout(value: float) -> str:
    data = real_output_data(FP2_FAST)
    data |= dict.fromkeys(("verify_wall_s", "verify_j1_wall_s", "fv_verify_j1_wall_s"), value)
    data |= {"bench_reps": 3, "verify_wall_min_s": value, "verify_wall_max_s": value}
    data |= {"verify_wall_samples_s": [value] * 3, "verify_warmup_samples_s": [value * 2]}
    return json.dumps(data)


def test_empty_patch_canaries_from_the_real_daemon(
    jailed_env: Any, tmp_path: Path, registry: Load
) -> None:
    """The daemon, its signer and the ledger writer are real. The VM reply is made up."""
    stdout = _fp2_stdout(2.0)
    daemon, _, bare, sha = jailed_env(
        verify_reply=CommandResult(
            exit_code=0, stdout=stdout, stderr="", elapsed_ms=1.0, guest_uid=1000
        )
    )
    command = "python3 check.py"
    samples, warmup = fp2_extract_timing_samples(stdout)
    ledger = LedgerStore(tmp_path / "ledger")
    bundle = tmp_path
    for run in range(RUNS):
        code, body = staging._verify(
            daemon,
            bare,
            sha,
            patch="",
            verify_cmd=command,
            request_nonce=f"{run:032d}",
            problem_id=FP2_FAST,
            metric_key="verify_j1_wall_s",
            parse_mode="json_stdout",
        )
        assert code == 200, body
        reply = cast(dict[str, Any], body)
        assert reply["patch_sha256"] == canary.EMPTY_PATCH_SHA256
        metrics = {
            key: float(value)
            for key, value in json.loads(stdout).items()
            if type(value) in (int, float)
        }
        receipt = VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id="a" * 64,
            problem_id=FP2_FAST,
            verdict=Verdict.PASS,
            metric_value=2.0,
            metrics=metrics,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=reply["security_acceptance"],
            stdout_sha256=sha256_text(stdout),
            stderr_sha256=sha256_text(""),
            duration_seconds=1.0,
            host_telemetry=HostTelemetry.model_validate(reply["host_telemetry"]),
            environment_digest=reply["environment_digest"],
            replayed_from_base_sha=reply["base_sha"],
            verified_at=NOW + timedelta(hours=run),
            patch_sha256=reply["patch_sha256"],
            command_sha256=reply["verify_cmd_sha256"],
            daemon_id=reply["daemon_id"],
            run_id=reply["runner_receipt"]["run_id"],
            request_nonce=reply["request_nonce"],
            signature_hex=reply["signature_hex"],
            signer_pubkey_hex=reply["signer_pubkey_hex"],
            timing_samples_s=samples,
            warmup_samples_s=warmup,
        )
        bundle = ledger.save_receipt(seal(receipt)).parent
    entry = _entry(0, pubkey_hex=daemon._witness_keypair.public_key_hex, expected_base_sha=sha)
    fleet = registry({daemon.daemon_id: entry})
    rules = canary.Rules(problem_id=FP2_FAST, command_sha256=sha256_text(command))
    report = canary.audit(canary.load_bundle(bundle), fleet, rules)
    assert report.verdict == "HEALTHY", _only(report)
    # The agent never gets this far: its patch guard refuses an empty patch.
    assert not inspect_unified_diff("", ("a.txt",), ()).ok


# Registry ---------------------------------------------------------------------------------


def _raw_entry(old: str, new: str) -> str:
    text = json.dumps({DAEMONS[0]: _entry(0)})
    assert old in text
    return text.replace(old, new)


@pytest.mark.parametrize(
    "data",
    [
        "[]",
        "{",
        _raw_entry(f'"{DAEMONS[0]}"', '"Upper"'),
        _raw_entry(f'"{DAEMONS[0]}"', '"daemon."'),
        _raw_entry('"host-0"', '"Host-0"'),
        _raw_entry('"host-0"', '"host-0."'),
        _raw_entry('"host-0"', '"localhost"'),
        _raw_entry('"host-0"', '"127.0.0.1"'),
        _raw_entry('"host-0"', '"host-0", "extra": 1'),
        _raw_entry('"host-0"', '"host-0", "host_id": "host-1"'),
        _raw_entry('"host-0"', '"host-0", "active": 1'),
        _raw_entry('"host-0"', '"host-0", "environment_digest": "e"'),
        _raw_entry(f'"{BASE}"', '"aaaaaaa"'),
        *(
            _raw_entry("2.0", text)
            for text in (
                "0",
                "-1",
                "true",
                '"2"',
                "NaN",
                "1e999",
                "1e-7",
                "86401",
                "9007199254740993",
                "1000000000000000128",
                "9" * 400,
                "9" * 5000,
                "1.500000000000000001",
            )
        ),
        json.dumps({DAEMONS[0]: _entry(0), DAEMONS[1]: _entry(0, host_id="host-1")}),
        json.dumps({DAEMONS[n]: _entry(n, host_id=h) for n, h in enumerate(("a", "a.b"))}),
        *(
            json.dumps({DAEMONS[0]: _entry(0), DAEMONS[1]: _entry(1, host_id="host-0", **change)})
            for change in (
                {"baseline_median_s": 3.0},
                {"rootfs_sha256": "d" * 64},
                {"expected_base_sha": "b" * 40},
                {"environment_digest": ENV},
            )
        ),
    ],
)
def test_registry_refusals(registry: Load, data: str) -> None:
    with pytest.raises(canary.AuditInputError, match=r"^registry refused"):
        registry(data)


def test_retired_entries_may_differ(registry: Load) -> None:
    old = _entry(0, active=False, baseline_median_s=9.0)
    assert _audit(_runs(n=1), registry({DAEMONS[0]: old, DAEMONS[1]: _entry(1)})).verdict == (
        "HEALTHY"
    )
    registry({DAEMONS[0]: old, DAEMONS[1]: _entry(0)})


def _unsafe_paths(tmp_path: Path, target: Path) -> list[Path]:
    link, parent, fifo = tmp_path / "link", tmp_path / "parent", tmp_path / "fifo"
    link.symlink_to(target)
    parent.symlink_to(target.parent)
    os.mkfifo(fifo, 0o644)
    up = target.parent / ".." / target.parent.name / target.name
    return [link, parent / target.name, fifo, up, tmp_path / "absent", Path("/dev/null")]


def test_registry_file_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_registry(tmp_path / "fleet.json", {DAEMONS[n]: _entry(n) for n in range(2)})
    assert len(canary.load_registry(path).witnesses) == 2
    for bad in (*_unsafe_paths(tmp_path, path), tmp_path):
        with pytest.raises(canary.AuditInputError):
            canary.load_registry(bad)
    for mode in (0o664, 0o646):
        path.chmod(mode)
        with pytest.raises(canary.AuditInputError, match="other users"):
            canary.load_registry(path)
    path.chmod(0o644)
    monkeypatch.setattr(canary, "MAX_WITNESSES", 1)
    with pytest.raises(canary.AuditInputError, match="too many"):
        canary.load_registry(path)
    monkeypatch.setattr(canary, "MAX_REGISTRY_BYTES", 10)
    with pytest.raises(canary.AuditInputError, match="invalid file"):
        canary.load_registry(path)


# Bundle -----------------------------------------------------------------------------------


def test_directory_and_jsonl(tmp_path: Path) -> None:
    rows = _runs(3)
    directory = _write_receipts(tmp_path / "receipts", rows)
    lines = tmp_path / "receipts.jsonl"
    lines.write_bytes(b"".join(LedgerStore.encode(row) for row in rows))
    assert canary.load_bundle(directory) == canary.Bundle(rows, ordered=False)
    assert canary.load_bundle(lines) == canary.Bundle(rows, ordered=True)
    lines.write_bytes(b"")
    assert canary.load_bundle(lines) == canary.Bundle([], ordered=True)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        *(
            (b'"duration_seconds":10.0', b'"duration_seconds":' + value)
            for value in (
                b"NaN",
                b"1e999",
                b"1e-999",
                b"9007199254740993",
                b"1000000000000000128",
                b"10.00000000000000000001",
                b"9" * 400,
                b"9" * 5000,
                b'"10"',
                b"[" * 50_000,
                b'10.0,"duration_seconds":10.0',
            )
        ),
        (b"[2.0,", b"[2.000000000000000001,"),
        (b"[2.0,", b"[0,"),
        (b'"verdict":"pass"', b'"verdict":"private-verdict"'),
        (b'"verdict":"pass"', b'"verdict":"pass","private-key":1'),
        (b'"canary-problem"', b'"\\ud800"'),
        (b'"canary-problem"', b'"\xff"'),
        *(
            (b'"2026-01-01T02:00:00+00:00"', value)
            for value in (
                b'"2026-01-01T02:00:00"',
                b'"0001-01-01T00:00:00+23:00"',
                b'"1767225600"',
                b"1767225600",
                b'"2026-01-01T02:00:00.1234567+00:00"',
            )
        ),
    ],
)
def test_malformed_receipt_stops_the_audit(tmp_path: Path, old: bytes, new: bytes) -> None:
    directory = _write_receipts(tmp_path / "receipts", _runs(3))
    path = directory / "0002.json"
    raw = path.read_bytes()
    assert old in raw
    path.write_bytes(raw.replace(old, new))
    with pytest.raises(canary.AuditInputError, match=r"^bundle refused: receipt 3 is not valid$"):
        canary.load_bundle(directory)


def test_a_respelled_signed_integer_is_refused(tmp_path: Path) -> None:
    """The integer is an exact float, but it is not the decimal that the Witness signed."""
    big = 1.0000000000000001e18
    for receipt in (
        _receipt(timing_samples_s=(2.0, 2.0, big)),
        _receipt(warmup_samples_s=(big,)),
        _receipt(metric_value=big),
        _receipt(metrics={"other": big}),
    ):
        raw = LedgerStore.encode(receipt)
        written = json.dumps(big).encode()
        assert raw.count(written) == 1
        path = tmp_path / "one.jsonl"
        for text, accepted in (
            (written, True),
            (b"1000000000000000100", True),
            (b"1000000000000000128", False),
            (b"1000000000000000129", False),
        ):
            path.write_bytes(raw.replace(written, text))
            if accepted:
                assert len(canary.load_bundle(path).receipts) == 1
                continue
            with pytest.raises(canary.AuditInputError, match="receipt 1 is not valid"):
                canary.load_bundle(path)


def test_integer_counters_keep_every_digit(tmp_path: Path) -> None:
    rows = [
        _receipt(run, host_telemetry=HostTelemetry(instructions=count, psi_io_some_usec=count))
        for run, count in enumerate((2**53 + 1, 1000000000000000128, 2**64 + 1))
    ]
    paths = [LedgerStore(tmp_path / "ledger").save_receipt(row) for row in rows]
    loaded = canary.load_bundle(paths[0].parent).receipts
    assert sorted(loaded, key=lambda row: row.verified_at) == rows


def test_optional_fields_may_be_written_as_null(tmp_path: Path) -> None:
    receipt = _receipt(warmup_samples_s=None)
    data = json.loads(LedgerStore.encode(receipt)) | {"warmup_samples_s": None, "metadata": {}}
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(data))
    assert canary.load_bundle(path).receipts == [receipt]


def test_bundle_paths_and_entries(tmp_path: Path) -> None:
    directory = _write_receipts(tmp_path / "receipts", _runs(1))
    for bad in _unsafe_paths(tmp_path, directory):
        with pytest.raises(canary.AuditInputError, match="missing, unsafe or oversized"):
            canary.load_bundle(bad)
    extras: list[Callable[[Path], object]] = [
        lambda path: path.symlink_to(directory / "0000.json"),
        lambda path: os.mkfifo(path),
        lambda path: path.mkdir(),
        lambda path: path.write_bytes(b""),
    ]
    for index, make in enumerate(extras):
        name = directory / f"extra-{index}.json"
        make(name)
        with pytest.raises(canary.AuditInputError):
            canary.load_bundle(directory)
        name.rename(tmp_path / name.name)
    (directory / "note.txt").write_text("{}")
    with pytest.raises(canary.AuditInputError, match=r"not \*\.json"):
        canary.load_bundle(directory)


def test_bundle_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_receipt(run, hostile=("false",)) for run in range(2)]
    directory = _write_receipts(tmp_path / "receipts", rows)
    lines = tmp_path / "receipts.jsonl"
    lines.write_bytes(b"".join(LedgerStore.encode(row) for row in rows))
    sizes = [len(LedgerStore.encode(row)) for row in rows]
    limits = [
        ("MAX_RECEIPTS", 2, 1),
        ("MAX_SIGNATURES", 4, 3),
        ("MAX_BYTES", max(sizes), min(sizes) - 2),
        ("MAX_BATCH_BYTES", sum(sizes), sum(sizes) - 1),
    ]
    for name, enough, too_small in limits:
        with monkeypatch.context() as patch:
            for path in (directory, lines):
                patch.setattr(canary, name, enough)
                assert len(canary.load_bundle(path).receipts) == 2
                patch.setattr(canary, name, too_small)
                with pytest.raises(canary.AuditInputError):
                    canary.load_bundle(path)


@pytest.mark.parametrize(
    "change",
    [
        {"problem_id": "private\n"},
        {"command_sha256": "A" * 64},
        {"identity_patches": frozenset({"x"})},
        {"tolerance": Fraction(0)},
        {"tolerance": Fraction(2)},
        {"spread_limit": Fraction(0)},
    ],
)
def test_rules_are_checked(change: dict[str, Any]) -> None:
    with pytest.raises(canary.AuditInputError):
        replace(RULES, **change)


# Output -----------------------------------------------------------------------------------


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_report_files(tmp_path: Path, registry: Load) -> None:
    report = _audit(_runs(), registry())
    out = tmp_path / "out"
    canary.publish(report, out)
    files = _files(out)
    assert set(files) == {canary.REPORT_JSON, canary.REPORT_MARKDOWN}
    assert out.stat().st_mode & 0o777 == 0o700
    umask = os.umask(0)
    os.umask(umask)
    assert {path.stat().st_mode & 0o777 for path in out.iterdir()} == {0o644 & ~umask}
    payload = json.loads(files[canary.REPORT_JSON])
    markdown = files[canary.REPORT_MARKDOWN].decode()
    assert payload["schema"] == canary.REPORT_SCHEMA
    assert payload["markdown_sha256"] == sha256_text(markdown)
    # The caveats follow every place that states HEALTHY as a verdict.
    parts = markdown.split("**HEALTHY**\n")
    assert len(parts) == 3
    for part in parts[1:]:
        assert part.startswith("".join(f"- {caveat}\n" for caveat in canary.HEALTHY_CAVEATS))
    with pytest.raises(canary.ReportExistsError):
        canary.publish(report, out)
    assert _files(out) == files


def test_host_without_active_daemons_has_no_baseline(registry: Load) -> None:
    fleet = registry({DAEMONS[0]: _entry(0), DAEMONS[1]: _entry(1, active=False)})
    markdown = canary.render_markdown(_audit([*_runs(), _receipt(n=1)], fleet))
    lines = [line for line in markdown.splitlines() if line.startswith("- Baseline")]
    assert lines == [
        f"- Baseline (registry only): {BASELINE} s",
        "- Baseline (registry only): none",
    ]


def test_both_reports_state_origin_rules_and_error_rates(registry: Load) -> None:
    report = _audit([], registry())
    payload, markdown = json.loads(canary.render_json(report)), canary.render_markdown(report)
    assert "Nothing in the SwarmLab repo writes canary receipts yet" in canary.NOTES[0]
    assert payload["notes"] == list(canary.NOTES)
    assert payload["simulated_error_rates"]["assumptions"] == canary.SIMULATION_ASSUMPTIONS
    assert "percentages" in payload["simulated_error_rates"]["unit"]
    assert len(payload["simulated_error_rates"]["rates"]) == len(canary.SIMULATED_RATES) > 0
    assert [rule["code"] for rule in payload["drift_rules"]] == [
        rule.code for rule in canary.DRIFT_RULES
    ]
    expected = [*canary.NOTES, canary.SIMULATION_ASSUMPTIONS, *canary.simulated_rates_table()]
    assert all(text in markdown for text in expected)
    assert all(
        f"| `{rule.code}` | {rule.value} | {rule.windows}" in markdown
        for rule in canary.DRIFT_RULES
    )


def test_reports_repeat_no_free_text(registry: Load) -> None:
    hostile = "private-\x1b[31m|`<b>\n# x"
    rows = [
        *_runs(),
        _receipt(50, problem_id=hostile, failure_reason=hostile),
        _receipt(51, environment_digest=hostile, run_id=hostile),
        _receipt(52, daemon_id="private-daemon"),
    ]
    report = _audit(rows, registry())
    text = canary.render_json(report) + canary.render_markdown(report)
    assert "private" not in text and "\x1b" not in text and "<b>" not in text
    assert DAEMONS[0] not in text


def test_every_code_is_explained() -> None:
    tree = ast.parse(MODULE.read_text())
    used = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.isupper()
        and "_" in node.value
        and " " not in node.value
    }
    assert used | {"UNSIGNED"} == set(canary.EXPLANATIONS)


def _assert_pair(out: Path, report: canary.Report) -> None:
    assert _files(out) == {
        canary.REPORT_MARKDOWN: canary.render_markdown(report).encode(),
        canary.REPORT_JSON: canary.render_json(report).encode(),
    }


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """An empty parent for the output."""
    path = tmp_path / "reports"
    path.mkdir()
    return path


# publish() flushes the Markdown, the JSON and the staging directory, renames, then flushes the
# parent directory.
BEFORE_COMMIT = ("fsync-1", "fsync-2", "fsync-3", "rename")


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "disk full"), KeyboardInterrupt()])
@pytest.mark.parametrize("step", BEFORE_COMMIT)
def test_failure_before_the_rename_exposes_nothing(
    step: str,
    error: BaseException,
    folder: Path,
    registry: Load,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, out = _audit([], registry()), folder / "out"
    real_fsync, real_place = os.fsync, canary.atomic_place_new
    seen: list[str] = []

    def reach(name: str) -> None:
        seen.append(name)
        # What a reader, or a crash at this point, can see: one private staging directory.
        (staging,) = folder.iterdir()
        assert staging.name.startswith(".") and staging.stat().st_mode & 0o777 == 0o700
        if name == step:
            raise error

    def fsync(fd: int) -> None:
        reach(f"fsync-{len(seen) + 1}")
        real_fsync(fd)

    def place(staging: Path, output: Path) -> None:
        _assert_pair(staging, report)
        reach("rename")
        real_place(staging, output)

    with monkeypatch.context() as patch:
        patch.setattr(canary.os, "fsync", fsync)
        patch.setattr(canary, "atomic_place_new", place)
        with pytest.raises(type(error)) as caught:
            canary.publish(report, out)
    assert caught.value is error
    assert seen == list(BEFORE_COMMIT[: BEFORE_COMMIT.index(step) + 1])
    assert list(folder.iterdir()) == []
    canary.publish(report, out)
    _assert_pair(out, report)
    assert list(folder.iterdir()) == [out]


@pytest.mark.parametrize("name", [canary.REPORT_MARKDOWN, canary.REPORT_JSON])
def test_failure_to_create_either_file_exposes_nothing(
    name: str, folder: Path, registry: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, out, real_open = _audit([], registry()), folder / "out", os.open

    def full(path: Any, *args: Any, **kwargs: Any) -> int:
        if path == name:
            raise OSError(errno.ENOSPC, "disk full")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(canary.os, "open", full)
        with pytest.raises(OSError, match="disk full"):
            canary.publish(report, out)
    assert list(folder.iterdir()) == []
    canary.publish(report, out)
    _assert_pair(out, report)


def test_rename_never_replaces_a_directory_made_meanwhile(
    folder: Path, registry: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, real_place = folder / "out", canary.atomic_place_new

    def race(staging: Path, output: Path) -> None:
        out.mkdir()  # A plain rename would replace this empty directory.
        real_place(staging, output)

    monkeypatch.setattr(canary, "atomic_place_new", race)
    with pytest.raises(canary.ReportExistsError):
        canary.publish(_audit([], registry()), out)
    assert (list(folder.iterdir()), list(out.iterdir())) == ([out], [])


def test_swapped_parent_does_not_redirect_the_rename(
    folder: Path, tmp_path: Path, registry: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, moved, real_place = _audit([], registry()), tmp_path / "moved", canary.atomic_place_new

    def swap(staging: Path, output: Path) -> None:
        folder.rename(moved)
        folder.mkdir()
        real_place(staging, output)

    monkeypatch.setattr(canary, "atomic_place_new", swap)
    canary.publish(report, folder / "out")
    assert list(folder.iterdir()) == []
    assert list(moved.iterdir()) == [moved / "out"]
    _assert_pair(moved / "out", report)


def test_existing_targets_are_untouched(folder: Path, registry: Load) -> None:
    report = _audit([], registry())
    file, empty, used = folder / "file", folder / "empty", folder / "used"
    link, dangling = folder / "link", folder / "dangling"
    file.write_text("theirs")
    empty.mkdir()
    used.mkdir()
    (used / canary.REPORT_JSON).write_text("theirs")
    link.symlink_to(empty)
    dangling.symlink_to(folder / "nowhere")
    before = sorted(folder.iterdir())
    for target in before:
        with pytest.raises(canary.ReportExistsError):
            canary.publish(report, target)
    assert sorted(folder.iterdir()) == before
    assert file.read_text() == "theirs" and list(empty.iterdir()) == []
    assert _files(used) == {canary.REPORT_JSON: b"theirs"}
    assert link.readlink() == empty and dangling.readlink() == folder / "nowhere"


def test_publish_refuses_unsafe_paths(folder: Path, registry: Load) -> None:
    report = _audit([], registry())
    real, link, file = folder / "real", folder / "link", folder / "file"
    real.mkdir()
    link.symlink_to(real)
    file.write_text("theirs")
    before = sorted(folder.iterdir())
    for bad in (
        link / "new",
        file / "new",
        folder / "absent" / "new",
        real / "..",
        real / ".." / "new",
        folder / "cut\0short",
        Path("/"),
    ):
        with pytest.raises((OSError, ValueError)):
            canary.publish(report, bad)
    assert sorted(folder.iterdir()) == before and list(real.iterdir()) == []


# CLI --------------------------------------------------------------------------------------

BENCHMARK = ("--problem-id", PROBLEM, "--command-sha256", RULES.command_sha256)


def _cli(*args: object) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *map(str, args)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_from_another_directory(tmp_path: Path) -> None:
    shown = _cli("--help")
    assert shown.returncode == 0 and "INCOMPLETE" in shown.stdout
    assert all(line in shown.stdout for line in canary.simulated_rates_table())
    assert "RENAME_NOREPLACE" in shown.stdout and "procfs" in shown.stdout
    fleet = _write_registry(tmp_path / "fleet.json", {DAEMONS[0]: _entry(0)})
    bundles = {
        "HEALTHY": (0, _runs()),
        "REFUSED": (1, _runs(patch="x")),
        "DEGRADED": (2, _runs(speed=1.5)),
        "INCOMPLETE": (2, _runs(1)),
    }
    for verdict, (code, rows) in bundles.items():
        bundle = _write_receipts(tmp_path / verdict, rows)
        out = tmp_path / f"{verdict}-out"
        args = ("--registry", fleet, "--receipts", bundle, "--out", out, *BENCHMARK)
        done = _cli(*args)
        assert (done.returncode, done.stderr) == (code, "")
        summary = json.loads(done.stdout)
        assert (summary["verdict"], summary["hosts"]) == (verdict, {"host-0": verdict})
        assert bool(summary["caveats"]) is (verdict == "HEALTHY")
        assert json.loads((out / canary.REPORT_JSON).read_text())["verdict"] == verdict
        before = _files(out)
        again = _cli(*args)
        assert (again.returncode, again.stdout) == (4, "") and _files(out) == before
        assert "already exists" in again.stderr


def test_failed_flush_after_the_rename_keeps_the_complete_pair(
    folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fleet = _write_registry(tmp_path / "fleet.json", {DAEMONS[0]: _entry(0)})
    bundle = _write_receipts(tmp_path / "receipts", _runs())
    report = canary.audit(canary.load_bundle(bundle), canary.load_registry(fleet), RULES)
    main = cast(Callable[[list[str]], int], runpy.run_path(str(SCRIPT))["main"])
    out, real_fsync = folder / "out", os.fsync

    def fsync(fd: int) -> None:
        if not list(folder.glob(".*")):  # The staging directory has been renamed.
            raise OSError(errno.EIO, "input/output error")
        real_fsync(fd)

    monkeypatch.setattr(canary.os, "fsync", fsync)
    args = ("--registry", fleet, "--receipts", bundle, "--out", out, *BENCHMARK)
    assert main([str(arg) for arg in args]) == 4
    shown = capsys.readouterr()
    assert shown.out == "" and "complete report was written" in shown.err
    assert list(folder.iterdir()) == [out]
    _assert_pair(out, report)
    with pytest.raises(canary.ReportNotDurableError):
        canary.publish(report, folder / "second")
    _assert_pair(folder / "second", report)


def test_cli_options_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fleet = _write_registry(tmp_path / "private-fleet.json", {DAEMONS[0]: _entry(0)})
    bundle = _write_receipts(tmp_path / "private-receipts", _runs(patch="same", speed=1.15))
    main = cast(Callable[[list[str]], int], runpy.run_path(str(SCRIPT))["main"])

    def run(name: str, *extra: str, **paths: Path) -> int | str | None:
        out = tmp_path / name
        used = {"registry": fleet, "receipts": bundle, "out": out} | paths
        argv = [item for key, path in used.items() for item in (f"--{key}", str(path))]
        try:
            return main([*argv, *BENCHMARK, *extra])
        except SystemExit as exc:
            return exc.code

    same = ("--identity-patch-sha256", sha256_text("same"))
    assert run("not-pinned") == 1
    assert run("pinned", *same) == 2
    assert run("wider", *same, "--tolerance", "0.2") == 0
    assert run("narrow", *same, "--tolerance", "0.2", "--spread-limit", "0.001") == 2
    capsys.readouterr()
    absent = tmp_path / "private-absent"
    cases: list[tuple[tuple[str, ...], dict[str, Path]]] = [
        ((), {"registry": absent}),
        ((), {"receipts": absent}),
        ((), {"out": absent / "new"}),
        (("--problem-id", "private-\x1b"), {}),
        (("--identity-patch-sha256", "private"), {}),
        (("--private-option",), {}),
        *((("--tolerance", text), {}) for text in ("0", "2", "nan", "1e-1", "private-\x1b")),
    ]
    for index, (extra, paths) in enumerate(cases):
        code = run(f"private-{index}", *extra, **paths)
        shown = capsys.readouterr()
        assert (code, shown.out) == (4, "") and shown.err
        assert "private" not in shown.err and "\x1b" not in shown.err
        assert not (tmp_path / f"private-{index}").exists()
    assert not absent.exists()


def test_module_has_no_network_or_process_imports() -> None:
    names: set[str] = set()
    for path in (MODULE, SCRIPT):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])
    assert not names & {"asyncio", "http", "multiprocessing", "requests", "socket", "subprocess"}
