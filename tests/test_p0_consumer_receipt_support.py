"""Receipt consumers must not promote evidence that no valid Witness signature supports (P0)."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from typing import Any, cast

import pytest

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
    check_ledger_invariants,
    compute_attempt_id,
    ed25519,
)
from swarmlab.dashboard import StaticExportError, build_frontier_payload
from swarmlab.dashboard import static_export as site
from swarmlab.rsi import coord_diagnostics as coord
from swarmlab.telemetry import anytime_aupc as aupc
from swarmlab.telemetry import loss_curve_bridge as bridge
from swarmlab.telemetry import loss_curve_ingestor as ingestor
from swarmlab.telemetry.loss_curve_inbox import DashboardError, FrontierPoint
from witness_signing import REJECT_CMD, WITNESS_KEY, seal, sign_receipt

NOW = datetime(2026, 12, 29, tzinfo=UTC)
E2, E3, E4 = EvidenceLevel.LIMITED, EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE
KEY = WITNESS_KEY.public_key_hex
OTHER = ed25519.keypair_from_seed(b"\x09" * 32)
PROBLEM = ProblemSpec(
    problem_id="p",
    title="p",
    description="p",
    repo_url="https://example.invalid/p",
    base_sha="a" * 40,
    allowed_paths=("src/",),
    baseline_metric=100.0,
    verifier=VerifierSpec(
        command=("verify",), metric_key="score", direction=MetricDirection.MINIMIZE
    ),
)
_DRAFT = Attempt(
    attempt_id="0" * 64,
    problem_id="p",
    base_sha=PROBLEM.base_sha,
    contributor_id="c",
    model=ModelInfo(family="f", model_name="m"),
    hypothesis="h",
    patch_diff="--- a/src/a\n+++ b/src/a\n@@ -1 +1 @@\n-a\n+b\n",
    created_at=NOW,
)
ATTEMPT = _DRAFT.model_copy(update={"attempt_id": compute_attempt_id(_DRAFT)})
PLAN = aupc.Plan("x", "y", {"p": 50.0}, "usd", "cost_to_target")


def unsigned(level: EvidenceLevel = E4, **changes: Any) -> VerificationReceipt:
    fields: dict[str, Any] = {
        "receipt_id": "0" * 64,
        "attempt_id": ATTEMPT.attempt_id,
        "problem_id": "p",
        "verdict": Verdict.PASS,
        "metric_value": 50.0,
        "evidence_level": level,
        "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
        "security_acceptance": True,
        "stdout_sha256": "0" * 64,
        "stderr_sha256": "0" * 64,
        "duration_seconds": 1.0,
        "environment_digest": "e" * 64,
        "replayed_from_base_sha": PROBLEM.base_sha,
        "verified_at": NOW,
    }
    return seal(VerificationReceipt(**{**fields, **changes}))


def signed(level: EvidenceLevel = E4, **options: Any) -> VerificationReceipt:
    return sign_receipt(
        unsigned(level), PROBLEM, ATTEMPT, **cast(Any, {"hostile": (REJECT_CMD,), **options})
    )


def forged(level: EvidenceLevel = E4) -> VerificationReceipt:
    return seal(signed(level).model_copy(update={"signature_hex": "0" * 128}))


def unproven() -> VerificationReceipt:
    """A valid signature, but no hostile suite behind the E4 label."""
    return signed(hostile=())


BAD: dict[str, Callable[[], VerificationReceipt]] = {
    "unsigned-e4": unsigned,
    "unsigned-e3": lambda: unsigned(E3),
    "forged-e4": forged,
    "forged-e3": lambda: forged(E3),
    "no-hostile-proof": unproven,
}
bad_receipts = pytest.mark.parametrize("make", BAD.values(), ids=BAD.keys())


def stray(field: str, **changes: Any) -> VerificationReceipt:
    """An unsigned E2 receipt that kept one hostile field of a signed one."""
    fields = {field: getattr(signed(), field), **changes}
    return seal(unsigned(E2).model_copy(update=fields))


stray_fields = pytest.mark.parametrize("field", ["hostile_set_sha256", "hostile_attestations"])
LOCAL: dict[str, Any] = {
    "security_acceptance": False,
    "sandbox_kind": SandboxKind.LOCAL_PROCESS,
    "allow_unsandboxed_reason": "unit test",
}


# Ledger invariants and static export ----------------------------------------


def _store(root: Path, receipt: VerificationReceipt) -> LedgerStore:
    store = LedgerStore(root)
    store.save_problem(PROBLEM)
    store.save_attempt(ATTEMPT)
    store.save_receipt(receipt)
    return store


@bad_receipts
def test_ledger_audit_and_export_refuse(
    tmp_path: Path, make: Callable[[], VerificationReceipt]
) -> None:
    receipt = make()
    report = check_ledger_invariants(_store(tmp_path, receipt))
    found = [v.record_id for v in report.violations if v.code == "EVIDENCE_UNSUPPORTED"]
    assert found == [receipt.receipt_id]
    # It does not count in the audited frontier either.
    snapshot = report.frontier("p")
    assert snapshot is not None and snapshot.best_metric == 100.0
    with pytest.raises(StaticExportError):
        build_frontier_payload(tmp_path)


@stray_fields
def test_ledger_audit_refuses_stray_hostile_fields(tmp_path: Path, field: str) -> None:
    report = check_ledger_invariants(_store(tmp_path, stray(field)))
    assert "EVIDENCE_UNSUPPORTED" in report.codes()


@pytest.mark.parametrize("make", [signed, lambda: signed(E3), lambda: unsigned(E2)])
def test_ledger_audit_accepts_supported_receipts(
    tmp_path: Path, make: Callable[[], VerificationReceipt]
) -> None:
    assert check_ledger_invariants(_store(tmp_path, make())).ok


@bad_receipts
def test_export_never_labels_it_verified(make: Callable[[], VerificationReceipt]) -> None:
    """The label itself holds, even without the ledger audit in front of it."""
    payload = site._problem_payload(PROBLEM, [ATTEMPT], [make()], False)
    tiers = payload["tiers"]
    assert tiers["all"]["verified_oracle_passes"] == 0
    assert tiers["verified_oracle"]["receipts_considered"] == 0
    assert tiers["verified_oracle"]["points"] == []
    for item in (*payload["rows"], *tiers["all"]["points"]):
        assert item["is_verified_oracle"] is False


def test_export_labels_a_proven_receipt() -> None:
    payload = site._problem_payload(PROBLEM, [ATTEMPT], [signed()], False)
    assert payload["tiers"]["verified_oracle"]["verified_oracle_passes"] == 1
    assert payload["rows"][0]["is_verified_oracle"] is True


# Anytime AUPC ---------------------------------------------------------------


@bad_receipts
@pytest.mark.parametrize("floor", [E2, E3, E4])
def test_aupc_refuses(make: Callable[[], VerificationReceipt], floor: EvidenceLevel) -> None:
    receipt = make()
    assert aupc._supported(PROBLEM, ATTEMPT, [receipt])[0] is None
    assert aupc._judge(PROBLEM, ATTEMPT, [receipt], replace(PLAN, evidence_floor=floor))[0] is None


@stray_fields
def test_aupc_refuses_stray_hostile_fields(field: str) -> None:
    assert aupc._judge(PROBLEM, ATTEMPT, [stray(field)], PLAN)[0] is None


def test_aupc_trusted_keys_bind_unsigned_receipts() -> None:
    strict = replace(PLAN, evidence_floor=E4)
    pinned = replace(PLAN, trusted_keys=(KEY,))
    assert pinned.require_signed is False and pinned.signatures_required is True
    assert aupc._judge(PROBLEM, ATTEMPT, [signed()], strict) == (50.0, "")
    assert aupc._judge(PROBLEM, ATTEMPT, [signed()], pinned) == (50.0, "")
    assert aupc._judge(PROBLEM, ATTEMPT, [unsigned(E2)], PLAN) == (50.0, "")
    # Pinned keys alone refuse an unsigned sample, also next to a signed one.
    plain = unsigned(E2, run_id="other-run")
    for samples in ([plain], [signed(E2), plain], [plain, signed(E2)]):
        assert aupc._judge(PROBLEM, ATTEMPT, samples, pinned) == (None, "not signed")
    assert aupc._judge(PROBLEM, ATTEMPT, [signed(key=OTHER)], pinned)[0] is None


# Loss curve -----------------------------------------------------------------


@bad_receipts
def test_loss_curve_consumers_refuse(make: Callable[[], VerificationReceipt]) -> None:
    receipt = make()
    with pytest.raises(DashboardError, match="no valid Witness signature"):
        FrontierPoint.from_receipt(receipt, usd=1.0)
    with pytest.raises(ingestor.IngestError, match="no valid Witness signature"):
        ingestor._index_receipts([receipt], ())
    with pytest.raises(bridge.BridgeError, match="no valid Witness signature"):
        bridge._Proofs(()).check(_bare_run(), receipt)


def _bare_run() -> Any:
    """The parts of a run that ``check`` reads when there is no ledger."""

    class Bare:
        role, ledger, bare = "run 1", None, True

    return Bare()


@stray_fields
@pytest.mark.parametrize("failed", [False, True])
def test_loss_curve_consumers_refuse_stray_hostile_fields(field: str, failed: bool) -> None:
    changes = dict(LOCAL)
    if failed:
        changes |= {
            "verdict": Verdict.FAIL,
            "metric_value": None,
            "evidence_level": EvidenceLevel.UNTESTED,
        }
    receipt = stray(field, **changes)
    with pytest.raises(DashboardError, match="no valid Witness signature"):
        FrontierPoint.from_receipt(receipt)
    with pytest.raises(ingestor.IngestError, match="no valid Witness signature"):
        ingestor._index_receipts([receipt], ())
    if failed:
        # The bridge keeps an unsigned failure, which claims no evidence. The ingestor judges it.
        bridge._Proofs(()).check(_bare_run(), receipt)
        return
    with pytest.raises(bridge.BridgeError, match="no valid Witness signature"):
        bridge._Proofs(()).check(_bare_run(), receipt)


def test_loss_curve_consumers_accept_supported_receipts() -> None:
    for receipt in (signed(), unsigned(E2, **LOCAL)):
        assert FrontierPoint.from_receipt(receipt).evidence_level is receipt.evidence_level
        assert ingestor._index_receipts([receipt], ())
        bridge._Proofs(()).check(_bare_run(), receipt)


# Offline diagnostics --------------------------------------------------------


@bad_receipts
def test_diagnostics_need_proof_above_limited(make: Callable[[], VerificationReceipt]) -> None:
    receipt = make()
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    raw = json.loads(receipt.model_dump_json())
    for floor in (E3, E4):
        assert coord._candidate(PROBLEM, [receipt], floor) is None
        assert coord._candidate(PROBLEM, [signed(), receipt], floor) is None
        assert meets(raw, floor) is False


def test_diagnostics_accept_proof_and_legacy_limited() -> None:
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    for receipt, floor in ((signed(), E4), (signed(), E3), (signed(E3), E3), (unsigned(E2), E2)):
        assert coord._candidate(PROBLEM, [receipt], floor) == 50.0
        assert meets(json.loads(receipt.model_dump_json()), floor) is True
    assert coord._candidate(PROBLEM, [signed(E3)], E4) is None


def test_fixture_binds_the_real_command() -> None:
    assert shlex.join(PROBLEM.verifier.command) == "verify"
    assert signed().signer_pubkey_hex == KEY
