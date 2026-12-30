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
from swarmlab.contracts.invariants import receipt_binding_matches
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.dashboard import StaticExportError, build_frontier_payload, export_static_frontier
from swarmlab.dashboard import static_export as site
from swarmlab.rlvr.triage_shadow import ShadowTriageScorer
from swarmlab.rsi import coord_diagnostics as coord
from swarmlab.telemetry import anytime_aupc as aupc
from swarmlab.telemetry import loss_curve_bridge as bridge
from swarmlab.telemetry import loss_curve_ingestor as ingestor
from swarmlab.telemetry.loss_curve_inbox import DashboardError, FrontierPoint
from test_witness_decision import ReplayRun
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


FAILED: dict[str, Any] = {
    "verdict": Verdict.FAIL,
    "metric_value": None,
    "evidence_level": EvidenceLevel.UNTESTED,
}


def partly_signed(field: str, base: VerificationReceipt) -> VerificationReceipt:
    """An unsigned receipt that kept one half of a signature."""
    return seal(base.model_copy(update={field: getattr(signed(), field)}))


signature_halves = pytest.mark.parametrize("half", ["signature_hex", "signer_pubkey_hex"])
_OTHER_DRAFT = _DRAFT.model_copy(update={"patch_diff": _DRAFT.patch_diff.replace("+b", "+c")})
OTHER_ATTEMPT = _OTHER_DRAFT.model_copy(update={"attempt_id": compute_attempt_id(_OTHER_DRAFT)})
OTHER_COMMAND = PROBLEM.model_copy(
    update={"verifier": PROBLEM.verifier.model_copy(update={"command": ("other",)})}
)


def transplanted() -> VerificationReceipt:
    """A real receipt of ATTEMPT, relabelled for OTHER_ATTEMPT. Its signature stays valid."""
    moved = seal(signed().model_copy(update={"attempt_id": OTHER_ATTEMPT.attempt_id}))
    assert receipt_evidence_supported(moved, trusted_pubkeys=(KEY,))
    return moved


NEW_PROBLEM = PROBLEM.model_copy(update={"base_sha": "b" * 40})
_NEW = ATTEMPT.model_copy(update={"base_sha": NEW_PROBLEM.base_sha})
NEW_ATTEMPT = _NEW.model_copy(update={"attempt_id": compute_attempt_id(_NEW)})


def stale() -> VerificationReceipt:
    return seal(signed().model_copy(update={"attempt_id": NEW_ATTEMPT.attempt_id}))


TRANSPLANTS: dict[str, tuple[ProblemSpec, Attempt, Callable[[], VerificationReceipt]]] = {
    "stale-base": (NEW_PROBLEM, NEW_ATTEMPT, stale),
    "other-patch": (PROBLEM, OTHER_ATTEMPT, transplanted),
    "other-command": (OTHER_COMMAND, ATTEMPT, signed),
}
transplants = pytest.mark.parametrize(
    ("problem", "attempt", "make"), TRANSPLANTS.values(), ids=TRANSPLANTS.keys()
)


# Ledger invariants and static export ----------------------------------------


def _store(
    root: Path,
    receipt: VerificationReceipt,
    problem: ProblemSpec = PROBLEM,
    attempt: Attempt = ATTEMPT,
) -> LedgerStore:
    store = LedgerStore(root)
    store.save_problem(problem)
    store.save_attempt(attempt)
    store.save_receipt(receipt)
    return store


@transplants
def test_a_signed_receipt_cannot_move_to_another_attempt(
    tmp_path: Path,
    problem: ProblemSpec,
    attempt: Attempt,
    make: Callable[[], VerificationReceipt],
) -> None:
    receipt = make()
    assert receipt_evidence_supported(receipt, trusted_pubkeys=(KEY,))
    assert coord._candidate(problem, attempt, [receipt], E2, (KEY,)) is None
    for keys in (None, (KEY,)):
        report = check_ledger_invariants(
            _store(tmp_path, receipt, problem, attempt), trusted_pubkeys=keys
        )
        assert "RECEIPT_BINDING_MISMATCH" in report.codes()
        assert "EVIDENCE_UNSUPPORTED" not in report.codes()
        snapshot = report.frontier("p")
        assert snapshot is not None and snapshot.best_metric == 100.0
        with pytest.raises(StaticExportError, match="RECEIPT_BINDING_MISMATCH"):
            build_frontier_payload(tmp_path, trusted_pubkeys=keys)
        payload = site._problem_payload(problem, [attempt], [receipt], False, keys)
        assert payload["tiers"]["verified_oracle"]["receipts_considered"] == 0
        model = ShadowTriageScorer.fit(problem, [attempt], [receipt], trusted_pubkeys=keys)
        assert (model.passing_attempts, model.excluded_pass_attempts) == (0, 1)


def test_pinned_keys_refuse_a_self_signed_oracle(tmp_path: Path) -> None:
    mine, theirs = signed(), signed(key=OTHER)
    for name, receipt, good in (("mine", mine, True), ("theirs", theirs, False)):
        store = _store(tmp_path / name, receipt)
        assert check_ledger_invariants(store).ok
        assert check_ledger_invariants(store, trusted_pubkeys=(KEY,)).ok is good
        payload = site._problem_payload(PROBLEM, [ATTEMPT], [receipt], False, (KEY,))
        assert payload["tiers"]["verified_oracle"]["verified_oracle_passes"] == int(good)
        assert payload["rows"][0]["is_verified_oracle"] is good
        model = ShadowTriageScorer.fit(PROBLEM, [ATTEMPT], [receipt], trusted_pubkeys=(KEY,))
        assert model.passing_attempts == int(good)
    pinned = build_frontier_payload(tmp_path / "mine", trusted_pubkeys=(KEY,))
    assert pinned["verification"]["keys_pinned"] is True
    assert pinned["verification"]["unpinned_warning"] is None
    with pytest.raises(StaticExportError, match="EVIDENCE_UNSUPPORTED"):
        build_frontier_payload(tmp_path / "theirs", trusted_pubkeys=(KEY,))


def test_unpinned_export_says_so_on_the_page(tmp_path: Path) -> None:
    _store(tmp_path / "e4", signed(key=OTHER))
    checks = build_frontier_payload(tmp_path / "e4")["verification"]
    assert checks["keys_pinned"] is False
    assert "not pinned. Receipts above E2 LIMITED: 1." in checks["unpinned_warning"]
    export_static_frontier(tmp_path / "e4", tmp_path / "out")
    page = (tmp_path / "out" / "index.html").read_text()
    assert page.count('id="key-warning"') == 1 and checks["unpinned_warning"] in page
    assert site.verify_static_bundle(tmp_path / "out") == []
    # Nothing above E2 means nothing rests on a key.
    _store(tmp_path / "e2", unsigned(E2))
    checks = build_frontier_payload(tmp_path / "e2")["verification"]
    assert (checks["keys_pinned"], checks["unpinned_warning"]) == (False, None)
    export_static_frontier(tmp_path / "e2", tmp_path / "plain")
    assert "key-warning" not in (tmp_path / "plain" / "index.html").read_text()


def test_pinned_keys_still_admit_unsigned_failures(tmp_path: Path) -> None:
    store = _store(tmp_path, unsigned(**{**FAILED, "level": EvidenceLevel.UNTESTED}))
    assert check_ledger_invariants(store, trusted_pubkeys=(KEY,)).ok
    plain = _store(tmp_path / "pass", unsigned(E2))
    assert not check_ledger_invariants(plain, trusted_pubkeys=(KEY,)).ok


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


@signature_halves
def test_aupc_calls_half_a_signature_a_bad_signature(half: str) -> None:
    receipt = partly_signed(half, unsigned(E2))
    assert aupc._supported(PROBLEM, ATTEMPT, [receipt]) == (None, aupc._BAD_SIGNATURE)
    assert aupc._supported(PROBLEM, ATTEMPT, [unsigned()]) == (None, aupc._NO_PROOF)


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
@pytest.mark.parametrize("changes", [LOCAL, {**LOCAL, **FAILED}, FAILED])
def test_loss_curve_consumers_refuse_stray_hostile_fields(
    field: str, changes: dict[str, Any]
) -> None:
    _refused_by_loss_curve(stray(field, **changes))


@signature_halves
@pytest.mark.parametrize("changes", [LOCAL, {**LOCAL, **FAILED}, FAILED])
def test_loss_curve_consumers_refuse_half_a_signature(half: str, changes: dict[str, Any]) -> None:
    base = unsigned(E2).model_copy(update=changes)
    _refused_by_loss_curve(partly_signed(half, base))


def _refused_by_loss_curve(receipt: VerificationReceipt) -> None:
    for keys in ((), (KEY,)):
        with pytest.raises(DashboardError, match="no valid Witness signature"):
            FrontierPoint.from_receipt(receipt, trusted_pubkeys=keys or None)
        with pytest.raises(ingestor.IngestError, match="no valid Witness signature"):
            ingestor._index_receipts([receipt], keys)
        with pytest.raises(bridge.BridgeError, match="no valid Witness signature"):
            bridge._Proofs(keys).check(_bare_run(), receipt)


@pytest.mark.parametrize("changes", [{**LOCAL, **FAILED}, FAILED])
@pytest.mark.parametrize("keys", [(), (KEY,)])
def test_bridge_keeps_ordinary_unsigned_failures(
    changes: dict[str, Any], keys: tuple[str, ...]
) -> None:
    receipt = seal(unsigned(E2).model_copy(update=changes))
    bridge._Proofs(keys).check(_bare_run(), receipt)


def test_loss_curve_pinned_keys_refuse_a_self_signed_oracle() -> None:
    theirs = signed(key=OTHER)
    assert FrontierPoint.from_receipt(theirs).evidence_level is E4
    assert FrontierPoint.from_receipt(signed(), trusted_pubkeys=(KEY,)).evidence_level is E4
    with pytest.raises(DashboardError, match="no valid Witness signature"):
        FrontierPoint.from_receipt(theirs, trusted_pubkeys=(KEY,))
    with pytest.raises(ingestor.IngestError, match="no valid Witness signature"):
        ingestor._index_receipts([theirs], (KEY,))
    with pytest.raises(bridge.BridgeError, match="no valid Witness signature"):
        bridge._Proofs((KEY,)).check(_bare_run(), theirs)


def test_loss_curve_note_names_unpinned_evidence() -> None:
    (note,) = ingestor.unpinned_note([signed(), signed(E3), unsigned(E2)], ())
    assert "not pinned: 2 receipts above E2" in note
    assert list(ingestor.unpinned_note([signed()], (KEY,))) == []
    assert list(ingestor.unpinned_note([unsigned(E2)], ())) == []


def test_loss_curve_consumers_accept_supported_receipts() -> None:
    for receipt in (signed(), unsigned(E2, **LOCAL)):
        assert FrontierPoint.from_receipt(receipt).evidence_level is receipt.evidence_level
        assert ingestor._index_receipts([receipt], ())
        bridge._Proofs(()).check(_bare_run(), receipt)


# Offline diagnostics --------------------------------------------------------


@bad_receipts
def test_diagnostics_need_proof_at_every_floor(make: Callable[[], VerificationReceipt]) -> None:
    receipt = make()
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    raw = json.loads(receipt.model_dump_json())
    for floor in (E2, E3, E4):
        assert coord._candidate(PROBLEM, ATTEMPT, [receipt], floor) is None
        assert coord._candidate(PROBLEM, ATTEMPT, [signed(), receipt], floor) is None
        assert meets(raw, floor) is False


def test_diagnostics_accept_proof_and_legacy_limited() -> None:
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    for receipt, floor in ((signed(), E4), (signed(), E3), (signed(E3), E3), (unsigned(E2), E2)):
        assert coord._candidate(PROBLEM, ATTEMPT, [receipt], floor) == 50.0
        assert meets(json.loads(receipt.model_dump_json()), floor) is True
    assert coord._candidate(PROBLEM, ATTEMPT, [signed(E3)], E4) is None


@pytest.mark.parametrize(
    "receipt",
    [
        partly_signed("signature_hex", unsigned(E2)),
        partly_signed("signer_pubkey_hex", unsigned(E2)),
        stray("hostile_set_sha256"),
        stray("hostile_attestations"),
        forged(E2),
    ],
    ids=["signature-only", "key-only", "stray-set", "stray-attestations", "forged"],
)
def test_diagnostics_refuse_broken_limited_receipts(receipt: VerificationReceipt) -> None:
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    assert coord._candidate(PROBLEM, ATTEMPT, [receipt], E2) is None
    assert meets(json.loads(receipt.model_dump_json()), E2) is False


def test_diagnostics_pinned_keys_refuse_other_signers() -> None:
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    for receipt, good in ((signed(), True), (signed(key=OTHER), False), (unsigned(E2), False)):
        score = coord._candidate(PROBLEM, ATTEMPT, [receipt], E2, (KEY,))
        assert score == (50.0 if good else None)
        assert meets(json.loads(receipt.model_dump_json()), E2, (KEY,)) is good


def test_replay_treats_a_malformed_receipt_as_unmet() -> None:
    meets = run_path("scripts/replay_witness_rules.py")["_meets"]
    raw = json.loads(signed().model_dump_json())
    missing = {k: v for k, v in raw.items() if k != "evidence_level"}
    for bad in ({}, missing, {**raw, "evidence_level": "x"}, {**raw, "extra": 1}, {"a": object()}):
        assert meets(bad, E2) is False


def test_replay_load_survives_malformed_receipts(tmp_path: Path) -> None:
    run = ReplayRun(tmp_path)
    good = run.add([2.0, 2.01, 2.02], [1, 2, 3], verdict_at=4)
    # Three valid receipts stay beside each malformed one, which is a full quorum of better scores.
    missing = run.add([3.0, 3.01, 3.02, 3.03], [5, 6, 7, 8], verdict_at=9)
    text = run.add([4.0, 4.01, 4.02, 4.03], [10, 11, 12, 13], verdict_at=14)
    broken = run.add([5.0], [15], verdict_at=16)
    clean = run.report()
    assert (clean["batches"], clean["malformed_receipts"]) == (4, 0)

    def corrupt(attempt_id: str, index: int, edit: Callable[[dict[str, Any]], object]) -> None:
        ((ids,),) = run.sql(
            run.LEDGER, "SELECT receipt_ids FROM batches WHERE attempt_id=?", attempt_id
        )
        key = json.loads(ids)[index]
        where = "WHERE kind='receipts' AND id=?"
        ((raw,),) = run.sql(run.LEDGER, f"SELECT body FROM records {where}", key)
        body = json.loads(raw)
        edit(body)
        run.sql(run.LEDGER, f"UPDATE records SET body=? {where}", json.dumps(body).encode(), key)

    corrupt(missing, 1, lambda body: body.pop("evidence_level"))
    corrupt(text, 0, lambda body: body.update(evidence_level="x"))
    corrupt(broken, 0, lambda body: body.pop("verified_at"))
    hill = run_path("scripts/replay_witness_rules.py")["load"](tmp_path)
    assert hill.counts["malformed_receipts"] == 3
    batches = {b.attempt_id: b for b in hill.batches}
    assert set(batches) == {good, missing, text}
    assert batches[good].values == [2.0, 2.01, 2.02] and batches[good].promoted
    # The malformed row ends the quorum where it stood, and only readable rows have a cost.
    assert batches[missing].values == [3.0] and batches[text].values == []
    for attempt_id in (missing, text):
        assert batches[attempt_id].seconds == [100.0] * 3
        assert not batches[attempt_id].won


def test_fixture_binds_the_real_command() -> None:
    assert shlex.join(PROBLEM.verifier.command) == "verify"
    assert signed().signer_pubkey_hex == KEY


def test_binding_requires_three_matching_bases() -> None:
    receipt = unsigned(E2)
    assert receipt_binding_matches(receipt, PROBLEM, ATTEMPT)
    assert not receipt_binding_matches(receipt, NEW_PROBLEM, ATTEMPT)
    assert not receipt_binding_matches(receipt, PROBLEM, NEW_ATTEMPT)
    assert not receipt_binding_matches(receipt, NEW_PROBLEM, NEW_ATTEMPT)


@pytest.mark.parametrize("base", ["       ", "", None])
def test_matching_invalid_bases(base: str | None) -> None:
    assert not receipt_binding_matches(
        unsigned(E2).model_copy(update={"replayed_from_base_sha": base}),
        PROBLEM.model_copy(update={"base_sha": base}),
        ATTEMPT.model_copy(update={"base_sha": base}),
    )


@pytest.mark.parametrize("field", ["patch_sha256", "command_sha256"])
def test_digest_omissions(field: str) -> None:
    limited = signed(E2)
    bare = unsigned(E2).model_copy(
        update={
            "patch_sha256": limited.patch_sha256,
            "command_sha256": limited.command_sha256,
            field: None,
        }
    )
    assert receipt_binding_matches(bare, PROBLEM, ATTEMPT)
    for half in ("signature_hex", "signer_pubkey_hex"):
        assert not receipt_binding_matches(partly_signed(half, bare), PROBLEM, ATTEMPT)
    for hostile in ("hostile_set_sha256", "hostile_attestations"):
        stray = bare.model_copy(update={hostile: getattr(signed(), hostile)})
        assert not receipt_binding_matches(stray, PROBLEM, ATTEMPT)
    for receipt in (limited, unsigned(E3), unsigned(E4), signed()):
        missing = receipt.model_copy(update={field: None})
        assert not receipt_binding_matches(missing, PROBLEM, ATTEMPT)
    assert not receipt_binding_matches(unsigned(E2, **{field: "f" * 64}), PROBLEM, ATTEMPT)


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("attempts", "patch_diff"),
        ("attempts", "base_sha"),
        ("problems", "command"),
        ("problems", "base_sha"),
        ("niches", "base_sha"),
    ],
)
def test_replay_binding(tmp_path: Path, kind: str, field: str) -> None:
    run = ReplayRun(tmp_path)
    scores = [2.0, 2.01, 2.02]
    run.add(scores, [1, 2, 3], verdict_at=4)
    run.event("run.lifecycle", 0, phase="finished")
    script = run_path("scripts/replay_witness_rules.py")
    assert script["load"](tmp_path).batches[0].values == scores
    # Change only the stored submission or envelope, never the signed receipts.
    target = "niches" if kind == "niches" else "records"
    where = "" if kind == "niches" else " WHERE kind=?"
    args = () if kind == "niches" else (kind,)
    ((raw,),) = run.sql(run.LEDGER, f"SELECT body FROM {target}{where}", *args)
    body = json.loads(raw)
    if field == "command":
        body["verifier"]["command"].append("--changed")
    elif field == "patch_diff":
        body[field] += "\n"
    else:
        body[field] = "f" * 40
    run.sql(run.LEDGER, f"UPDATE {target} SET body=?{where}", json.dumps(body).encode(), *args)
    for (raw,) in run.sql(run.LEDGER, "SELECT body FROM records WHERE kind='receipts'"):
        r = VerificationReceipt.model_validate_json(raw)
        assert r.signer_pubkey_hex is not None
        assert script["_meets"](r, E4, {r.signer_pubkey_hex}) is True
    hill = script["load"](tmp_path)
    assert hill.counts["malformed_receipts"] == 0
    assert hill.batches[0].values == []
