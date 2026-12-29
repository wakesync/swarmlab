"""Witness quorum audit on synthetic receipts, signed with the repo's own signing code.

No test here uses a receipt from a real VM. The registry is made up as well.
"""

from __future__ import annotations

import ast
import errno
import ipaddress
import json
import os
import random
import runpy
import socket
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from swarmlab.cluster import ed25519
from swarmlab.cluster import witness_quorum_audit as wq
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon, _Verify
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
    compute_attempt_id,
)
from swarmlab.contracts.hashing import canonical_sha256, sha256_text
from swarmlab.contracts.models import (
    HostileAttestation,
    HostTelemetry,
    hostile_set_digest,
    verify_receipt_signature,
    witness_receipt_signing_payload,
)
from swarmlab.harness import host_identity
from swarmlab.mcp.join_cli import WITNESS_SIGNED_RECEIPT_FIELDS, WITNESS_UNSIGNED_RECEIPT_FIELDS
from swarmlab.sandbox.firecracker import RunReceipt
from witness_signing import REJECT_CMD, REJECT_LINE, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_witness_quorum.py"
MODULE = ROOT / "src" / "swarmlab" / "cluster" / "witness_quorum_audit.py"
KEYS = [ed25519.keypair_from_seed(bytes([n]) * 32) for n in range(1, 6)]
DAEMONS = [f"{n:032x}" for n in range(1, 6)]
NOW = datetime(2026, 1, 1, tzinfo=UTC)
PROBLEM = "private-problem"
ROOTFS = "c" * 64
UNSIGN: dict[str, Any] = {"signature_hex": None, "signer_pubkey_hex": None}


def _entry(n: int, **changes: Any) -> dict[str, Any]:
    entry = {
        "pubkey_hex": KEYS[n].public_key_hex,
        "host_id": f"private-host-{n}",
        "rootfs_sha256": ROOTFS,
        "active": True,
    }
    return entry | changes


def _fleet(count: int = 3, **changes: dict[str, Any]) -> dict[str, Any]:
    """``w1={...}`` changes the entry of Witness 1."""
    return {DAEMONS[n]: _entry(n, **changes.get(f"w{n}", {})) for n in range(count)}


def _write_registry(path: Path, data: object) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    path.chmod(0o644)
    return path


def _write_receipts(directory: Path, *rows: VerificationReceipt) -> Path:
    directory.mkdir()
    for index, row in enumerate(rows):
        (directory / f"{index}.json").write_bytes(LedgerStore.encode(row))
    return directory


@pytest.fixture
def registry(tmp_path: Path) -> Callable[..., wq.Registry]:
    def load(data: object = None) -> wq.Registry:
        return wq.load_registry(_write_registry(tmp_path / "fleet.json", data or _fleet()))

    return load


def _receipt(
    n: int = 0,
    *,
    run: int | None = None,
    key: int | None = None,
    daemon: str | None = None,
    patch: str = "private-patch",
    problem_id: str = PROBLEM,
    base: str = "a" * 40,
    command: str = "verify",
    hostile: tuple[str, ...] = ("false",),
    attempt_note: str = "one",
    nonce: str | None = None,
    run_id: str | None = None,
    **changes: Any,
) -> VerificationReceipt:
    problem = ProblemSpec(
        problem_id=PROBLEM,
        title="t",
        description="t",
        repo_url="t",
        base_sha=base,
        verifier=VerifierSpec(
            command=(command,), metric_key="score", direction=MetricDirection.MAXIMIZE
        ),
    ).model_copy(update={"problem_id": problem_id})  # Receipts allow any text here.
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem_id,
        base_sha=base,
        contributor_id="t",
        model=ModelInfo(family="t", model_name="t"),
        hypothesis=attempt_note,
        patch_diff=patch,
        created_at=NOW,
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    verdict = changes.get("verdict", Verdict.PASS)
    fields: dict[str, Any] = {
        "receipt_id": "0" * 64,
        "attempt_id": attempt.attempt_id,
        "problem_id": problem_id,
        "verdict": verdict,
        "metric_value": 1.0,
        "evidence_level": EvidenceLevel.VERIFIED_ORACLE
        if verdict is Verdict.PASS
        else EvidenceLevel.UNTESTED,
        "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
        "security_acceptance": True,
        "stdout_sha256": "1" * 64,
        "stderr_sha256": "2" * 64,
        "duration_seconds": 1.0,
        "environment_digest": "e" * 64,
        "replayed_from_base_sha": base,
        "verified_at": NOW,
        "daemon_id": daemon or DAEMONS[n],
    }
    run = n if run is None else run
    return sign_receipt(
        VerificationReceipt(**(fields | changes)),
        problem,
        attempt,
        key=KEYS[n if key is None else key],
        nonce=nonce or f"nonce-{run:026d}",
        run_id=run_id or f"vm-{run:016x}",
        hostile=hostile,
    )


def _edit(row: VerificationReceipt, **changes: Any) -> VerificationReceipt:
    """Change fields without signing again, and make the unsigned receipt_id fit."""
    return seal(row.model_copy(update=changes))


def _only(report: wq.Report) -> wq.Group:
    (group,) = report.groups
    return group


# Votes ------------------------------------------------------------------------------------


def test_two_independent_hosts_verify(registry: Callable[..., wq.Registry]) -> None:
    report = wq.audit([_receipt(0), _receipt(1)], registry())
    group = _only(report)
    assert report.verdict == group.verdict == "QUORUM_VERIFIED"
    assert group.votes == 2 and group.refusals == group.missing == []
    assert report.caveats == group.caveats == list(wq.VERIFIED_CAVEATS)
    assert "left out" in report.caveats[0]
    assert group.registry_rootfs_sha256 == [ROOTFS]
    assert {entry.role for entry in group.receipts} == {"accepted"}


def test_quorum_size(registry: Callable[..., wq.Registry]) -> None:
    fleet = registry()
    rows = [_receipt(n) for n in range(3)]
    for count in range(4):
        for quorum in (2, 3, 4):
            report = wq.audit(rows[:count], fleet, min_quorum=quorum)
            verified = count >= quorum
            assert report.verdict == ("QUORUM_VERIFIED" if verified else "QUORUM_INCOMPLETE")
            assert bool(report.caveats) is verified
    assert wq.audit([], fleet).groups == []
    for bad in (1, 0, -1, 2.0, 2.5, True, "3"):
        with pytest.raises(wq.AuditInputError, match="must be an integer of at least 2"):
            wq.audit(rows, fleet, min_quorum=cast(Any, bad))


def test_repeated_receipts_and_daemons_are_not_extra_votes(
    registry: Callable[..., wq.Registry],
) -> None:
    copies = wq.audit([_receipt(0)] * 3, registry())
    assert copies.verdict == "QUORUM_INCOMPLETE"
    assert (copies.receipts_read, copies.copies_ignored) == (3, 2)

    again = _only(wq.audit([_receipt(0), _receipt(0, run=9)], registry()))
    assert (again.verdict, again.votes) == ("QUORUM_INCOMPLETE", 1)
    assert "HOST_COUNTED_ONCE" in again.remarks

    shared = registry(_fleet(w1={"host_id": "private-host-0"}))
    group = _only(wq.audit([_receipt(0), _receipt(1)], shared))
    assert (group.verdict, group.votes) == ("QUORUM_INCOMPLETE", 1)
    assert wq.audit([_receipt(n) for n in range(3)], shared).verdict == "QUORUM_VERIFIED"


def test_unlisted_and_inactive_witnesses_never_vote(registry: Callable[..., wq.Registry]) -> None:
    restarted = _receipt(1, daemon="f" * 32)  # Same key, a daemon_id from another process.
    report = wq.audit([_receipt(0), restarted], registry())
    assert (report.verdict, _only(report).votes) == ("QUORUM_INCOMPLETE", 1)
    assert [entry.reasons for entry in report.excluded] == [["DAEMON_NOT_LISTED"]]
    assert "restart" in wq.EXPLANATIONS["DAEMON_NOT_LISTED"]

    inactive = registry(_fleet(w1={"active": False}))
    report = wq.audit([_receipt(0), _receipt(1)], inactive)
    assert (report.verdict, _only(report).votes) == ("QUORUM_INCOMPLETE", 1)
    assert [entry.reasons for entry in report.excluded] == [["WITNESS_INACTIVE"]]
    group = _only(wq.audit([_receipt(n) for n in range(3)], inactive))
    assert (group.verdict, group.votes) == ("QUORUM_VERIFIED", 2)


# Dissent ----------------------------------------------------------------------------------


@pytest.mark.parametrize("verdict", [v for v in Verdict if v is not Verdict.PASS])
@pytest.mark.parametrize("sender", ["listed", "inactive", "unlisted"])
def test_any_dissent_refuses(
    registry: Callable[..., wq.Registry], verdict: Verdict, sender: str
) -> None:
    fleet = registry(_fleet(4, w3={"active": sender != "inactive"}))
    daemon = "f" * 32 if sender == "unlisted" else None
    if verdict in (Verdict.ERROR, Verdict.REJECTED_HOSTILE):  # Never signed.
        dissent = _edit(_receipt(3, daemon=daemon), verdict=verdict, **UNSIGN)
    else:
        dissent = _receipt(3, daemon=daemon, verdict=verdict)
    group = _only(wq.audit([_receipt(0), _receipt(1), _receipt(2), dissent], fleet))
    assert group.verdict == "QUORUM_REFUSED" and "VERDICT_NOT_PASS" in group.refusals
    assert group.votes == 3 and group.caveats == []


def test_real_error_receipt_shape_refuses_every_group(
    registry: Callable[..., wq.Registry],
) -> None:
    """``live_agent`` drops every binding from a receipt whose Witness was not attested."""
    names = ("patch_sha256", "command_sha256", "daemon_id", "run_id", "request_nonce")
    bare = _edit(
        _receipt(2, attempt_note="other"),
        verdict=Verdict.ERROR,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=False,
        hostile_set_sha256=None,
        hostile_attestations=None,
        **dict.fromkeys(names),
        **UNSIGN,
    )
    report = wq.audit([_receipt(0), _receipt(1), bare], registry())
    assert [group.verdict for group in report.groups] == ["QUORUM_REFUSED"] * 2
    assert all("UNAUTHENTICATED_RECEIPT_IN_BUNDLE" in group.refusals for group in report.groups)


def test_nothing_hides_a_signed_rejection(registry: Callable[..., wq.Registry]) -> None:
    good = [_receipt(0), _receipt(1)]
    dissent = _receipt(2, verdict=Verdict.FAIL)
    same_run = _receipt(2, verdict=Verdict.FAIL, run_id=good[0].run_id)
    same_nonce = _receipt(2, verdict=Verdict.FAIL, nonce=good[0].request_nonce)
    same_witness = _receipt(0, run=9, verdict=Verdict.FAIL)
    wrong_id = dissent.model_copy(update={"receipt_id": good[0].receipt_id})
    for row in (dissent, same_run, same_nonce, same_witness, wrong_id):
        group = _only(wq.audit([*good, row], registry()))
        assert group.verdict == "QUORUM_REFUSED"
        assert "VERDICT_NOT_PASS" in group.refusals


def test_low_evidence_and_no_security_acceptance_refuse(
    registry: Callable[..., wq.Registry],
) -> None:
    for level in (EvidenceLevel.UNTESTED, EvidenceLevel.LIMITED, EvidenceLevel.REPLICATED):
        weak = _receipt(2, evidence_level=level)
        group = _only(wq.audit([_receipt(0), _receipt(1), weak], registry()))
        assert group.refusals == ["EVIDENCE_BELOW_VERIFIED_ORACLE"]
    capped = _receipt(2, security_acceptance=False, evidence_level=EvidenceLevel.LIMITED)
    group = _only(wq.audit([_receipt(0), _receipt(1), capped], registry()))
    assert "NOT_SECURITY_ACCEPTED" in group.refusals


# Authenticity -----------------------------------------------------------------------------


def test_receipts_that_cannot_be_trusted_refuse(registry: Callable[..., wq.Registry]) -> None:
    good = _receipt(2)
    cases = {
        "UNSIGNED": _edit(good, **UNSIGN),
        "SIGNATURE_INVALID": _edit(good, metric_value=5.0),
        "KEY_MISMATCH": _receipt(2, key=4),
        "RECEIPT_ID_MISMATCH": good.model_copy(update={"receipt_id": "0" * 64}),
    }
    cases["SIGNATURE_INVALID "] = _edit(good, hostile_attestations=None)
    for code, row in cases.items():
        group = _only(wq.audit([_receipt(0), _receipt(1), row], registry()))
        assert group.verdict == "QUORUM_REFUSED" and code.strip() in group.refusals
        assert group.votes == 2


@pytest.mark.parametrize("how", ["altered", "other key"])
def test_unauthenticated_receipt_refuses_unrelated_groups(
    registry: Callable[..., wq.Registry], how: str
) -> None:
    far: dict[str, Any] = {"patch": "another", "attempt_note": "two"}
    row = _receipt(2, key=4, **far) if how == "other key" else _receipt(2, **far)
    if how == "altered":
        row = _edit(row, metric_value=5.0)
    report = wq.audit([_receipt(0), _receipt(1), row], registry())
    assert len(report.groups) == 2
    assert all("UNAUTHENTICATED_RECEIPT_IN_BUNDLE" in group.refusals for group in report.groups)


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("patch", ["private-patch", "another"])
def test_wrong_key_for_a_listed_daemon_refuses_every_group(
    registry: Callable[..., wq.Registry], active: bool, patch: str
) -> None:
    """The receipt is a full acceptance with a valid signature, but not from the listed key."""
    row = _receipt(2, key=4, patch=patch, attempt_note="two")
    assert verify_receipt_signature(row)
    report = wq.audit([_receipt(0), _receipt(1), row], registry(_fleet(w2={"active": active})))
    assert report.excluded == [] and len(report.groups) == 2
    assert {group.verdict for group in report.groups} == {"QUORUM_REFUSED"}
    refusals = {group.attempt_id_sha256: group.refusals for group in report.groups}
    assert "KEY_MISMATCH" in refusals[sha256_text(row.attempt_id)]


def test_reuse_refuses(registry: Callable[..., wq.Registry]) -> None:
    first = _receipt(0)
    assert first.hostile_attestations
    mutant = first.hostile_attestations[0]
    cases = [
        ("REQUEST_NONCE_REUSED", _receipt(1, nonce=first.request_nonce)),
        ("RUN_ID_REUSED", _receipt(1, run_id=first.run_id)),
        ("REQUEST_NONCE_REUSED", _receipt(1, nonce=mutant.request_nonce)),
        ("RUN_ID_REUSED", _receipt(1, run_id=mutant.run_id)),
        # The same signed content again, with a new and fitting receipt_id.
        ("REQUEST_NONCE_REUSED", _edit(first, failure_reason="again")),
        ("REQUEST_NONCE_REUSED", first.model_copy(update={"duration_seconds": 2.0})),
    ]
    for code, row in cases:
        report = wq.audit([first, row, _receipt(2), _receipt(3)], registry(_fleet(4)))
        assert report.verdict == "QUORUM_REFUSED"
        assert code in _only(report).refusals


# Agreement --------------------------------------------------------------------------------


def test_receipts_must_agree(registry: Callable[..., wq.Registry]) -> None:
    first = _receipt(0)
    cases = {
        "PROBLEM_MISMATCH": _edit(_receipt(1, problem_id="other"), attempt_id=first.attempt_id),
        "BASE_MISMATCH": _edit(_receipt(1, base="b" * 40), attempt_id=first.attempt_id),
        "PATCH_MISMATCH": _edit(_receipt(1, patch="other"), attempt_id=first.attempt_id),
        "COMMAND_MISMATCH": _receipt(1, command="true"),
        "ENVIRONMENT_MISMATCH": _receipt(1, environment_digest="d" * 64),
        "HOSTILE_SET_MISMATCH": _receipt(1, hostile=("true",)),
    }
    assert set(cases) == {code for code, _ in wq._PEER_FIELDS}
    for code, row in cases.items():
        group = _only(wq.audit([first, row], registry()))
        assert (group.verdict, group.refusals) == ("QUORUM_REFUSED", [code])

    skewed = registry(_fleet(w1={"rootfs_sha256": "d" * 64}))
    assert _only(wq.audit([first, _receipt(1)], skewed)).refusals == ["ROOTFS_MISMATCH"]


def test_scores_are_reported_but_not_a_condition(registry: Callable[..., wq.Registry]) -> None:
    group = _only(wq.audit([_receipt(0), _receipt(1, metric_value=2.0)], registry()))
    assert group.verdict == "QUORUM_VERIFIED" and "SCORES_DIFFER" in group.remarks
    assert (group.score_min, group.score_max) == (1.0, 2.0)


def test_each_group_has_a_verdict_and_the_worst_one_wins(
    registry: Callable[..., wq.Registry],
) -> None:
    a = [_receipt(0), _receipt(1)]
    b = [_receipt(0, run=10, patch="b", attempt_note="b")]
    c = [_receipt(0, run=20, patch="c", attempt_note="c", verdict=Verdict.FAIL)]
    both = wq.audit(a + b, registry())
    assert sorted(g.verdict for g in both.groups) == ["QUORUM_INCOMPLETE", "QUORUM_VERIFIED"]
    assert both.verdict == "QUORUM_INCOMPLETE" and both.caveats == []
    all_three = wq.audit(a + b + c, registry())
    assert all_three.verdict == "QUORUM_REFUSED"
    assert sorted(g.verdict for g in all_three.groups) == [
        "QUORUM_INCOMPLETE",
        "QUORUM_REFUSED",
        "QUORUM_VERIFIED",
    ]


def test_the_same_patch_on_another_problem_is_separate(
    registry: Callable[..., wq.Registry],
) -> None:
    good = [_receipt(0), _receipt(1)]
    others = {
        "QUORUM_REFUSED": _receipt(2, problem_id="other", verdict=Verdict.FAIL),
        "QUORUM_INCOMPLETE": _receipt(2, problem_id="other"),
    }
    for verdict, other in others.items():
        assert other.patch_sha256 == good[0].patch_sha256
        report = wq.audit([*good, other], registry())
        assert report.verdict == verdict
        assert {group.attempt_id_sha256: group.verdict for group in report.groups} == {
            sha256_text(good[0].attempt_id): "QUORUM_VERIFIED",
            sha256_text(other.attempt_id): verdict,
        }


def test_votes_are_never_pooled_across_attempts(registry: Callable[..., wq.Registry]) -> None:
    fleet = registry(_fleet(5))
    for size in (2, 3, 5):
        one = [_receipt(n) for n in range(size)]
        two = [_receipt(n, run=10 + n, attempt_note="two") for n in range(size)]
        both = wq.audit(one + two, fleet, min_quorum=size)
        assert both.verdict == "QUORUM_VERIFIED"
        assert [(g.verdict, g.votes) for g in both.groups] == [("QUORUM_VERIFIED", size)] * 2
        assert all("SAME_PATCH_IN_OTHER_ATTEMPT" in g.remarks for g in both.groups)
        # Enough hosts in total, but not for each attempt.
        split = wq.audit(one[:1] + two[1:], fleet, min_quorum=size)
        assert [g.refusals for g in split.groups] == [["SAME_PATCH_UNRESOLVED"]] * 2
        # A complete attempt does not pass beside an unmatched receipt either.
        partial = wq.audit(one + two[1:], fleet, min_quorum=size)
        verdicts = {g.attempt_id_sha256: g.verdict for g in partial.groups}
        assert verdicts == {
            sha256_text(one[0].attempt_id): "QUORUM_REFUSED",
            sha256_text(two[0].attempt_id): "QUORUM_INCOMPLETE",
        }
        assert all(g.caveats == [] for g in partial.groups)


def test_a_contradiction_cannot_be_moved_to_another_attempt(
    registry: Callable[..., wq.Registry],
) -> None:
    good = [_receipt(0), _receipt(1)]
    other = [_receipt(n, run=10 + n, attempt_note="two") for n in (0, 1)]
    odd = _receipt(2, command="true")
    for target in ("9" * 64, other[0].attempt_id):
        report = wq.audit([*good, *other, _edit(odd, attempt_id=target)], registry())
        assert report.verdict == "QUORUM_REFUSED"
        assert "QUORUM_VERIFIED" not in {group.verdict for group in report.groups}


def _dissent(kind: str, daemon: str | None, good: VerificationReceipt) -> VerificationReceipt:
    if kind in {v.value for v in Verdict}:
        if Verdict(kind) in (Verdict.ERROR, Verdict.REJECTED_HOSTILE):  # Never signed.
            return _edit(_receipt(3, daemon=daemon), verdict=Verdict(kind), **UNSIGN)
        return _receipt(3, daemon=daemon, verdict=Verdict(kind))
    options: dict[str, dict[str, Any]] = {
        "low evidence": {"evidence_level": EvidenceLevel.REPLICATED},
        "not accepted": {"security_acceptance": False, "evidence_level": EvidenceLevel.LIMITED},
        "same run": {"run_id": good.run_id},
        "same nonce": {"nonce": good.request_nonce},
    }
    row = _receipt(3, daemon=daemon, **options.get(kind, {}))
    if kind == "unsigned":
        return _edit(row, **UNSIGN)
    return _edit(row, metric_value=5.0) if kind == "altered" else row


@pytest.mark.parametrize(
    "kind",
    [
        *(v.value for v in Verdict if v is not Verdict.PASS),
        *("low evidence", "not accepted", "unsigned", "altered", "same run", "same nonce"),
    ],
)
@pytest.mark.parametrize("sender", ["listed", "inactive", "unlisted"])
def test_moved_dissent_still_refuses_the_attempt(
    registry: Callable[..., wq.Registry], kind: str, sender: str
) -> None:
    fleet = registry(_fleet(4, w3={"active": sender != "inactive"}))
    one = [_receipt(0), _receipt(1)]
    two = [_receipt(n, run=10 + n, attempt_note="two") for n in (0, 1)]
    good = [*one, *two]
    assert wq.audit(good, fleet).verdict == "QUORUM_VERIFIED"
    dissent = _dissent(kind, "f" * 32 if sender == "unlisted" else None, one[0])
    for attempt_id in (one[0].attempt_id, two[0].attempt_id, "9" * 64):
        moved = _edit(dissent, attempt_id=attempt_id)
        for position in range(len(good) + 1):
            report = wq.audit([*good[:position], moved, *good[position:]], fleet)
            assert report.excluded == []
            assert {group.verdict for group in report.groups} == {"QUORUM_REFUSED"}


@pytest.mark.parametrize("sender", ["inactive", "unlisted"])
def test_excluded_acceptances_do_not_affect_others(
    registry: Callable[..., wq.Registry], sender: str
) -> None:
    fleet = registry(_fleet(3, w2={"active": sender != "inactive"}))
    daemon = "f" * 32 if sender == "unlisted" else None
    good = [_receipt(0), _receipt(1)]
    expected = wq.audit(good, fleet).groups
    variants: list[dict[str, Any]] = [
        {},
        {"attempt_note": "two"},
        {"command": "true"},
        {"base": "b" * 40},
        {"environment_digest": "d" * 64},
        {"hostile": ("true",)},
        {"patch": "other"},
    ]
    code = "DAEMON_NOT_LISTED" if sender == "unlisted" else "WITNESS_INACTIVE"
    for variant in variants:
        extra = _receipt(2, daemon=daemon, **variant)
        report = wq.audit([*good, extra], fleet)
        assert report.verdict == "QUORUM_VERIFIED" and report.groups == expected
        assert [(entry.role, entry.reasons) for entry in report.excluded] == [("excluded", [code])]
        assert "## Excluded receipts" in wq.render_markdown(report)
        assert wq.audit([good[0], extra], fleet).verdict == "QUORUM_INCOMPLETE"
        alone = wq.audit([extra], fleet)
        assert (alone.verdict, alone.groups) == ("QUORUM_INCOMPLETE", [])

    # Nor does one link two attempts, by naming the first attempt and the patch of the second.
    second = _receipt(0, run=9, patch="other", attempt_note="other")
    bridge = _edit(_receipt(2, daemon=daemon, patch="other"), attempt_id=good[0].attempt_id)
    assert (
        wq.audit([*good, second, bridge], fleet).groups == wq.audit([*good, second], fleet).groups
    )


def test_only_the_outcome_is_signed(registry: Callable[..., wq.Registry]) -> None:
    fail = _daemon_receipt(0, exit_code=1)
    relabelled = _edit(fail, verdict=Verdict.REJECTED_VACUOUS)
    assert verify_receipt_signature(fail) and verify_receipt_signature(relabelled)
    for row in (fail, relabelled):
        report = wq.audit([row], registry())
        assert _only(report).reported_verdict_labels == {row.verdict.value: 1}
        payload = json.loads(wq.render_json(report))
        assert "verdict" not in payload["basis"]["signed"]
        assert payload["basis"]["signed_as_outcome_only"] == ["verdict"]
        assert "not the exact verdict label" in wq.render_markdown(report)


def test_order_does_not_change_the_report(registry: Callable[..., wq.Registry]) -> None:
    zero = _receipt(0, metric_value=0.0)
    rows = [
        zero,
        zero.model_copy(update={"metric_value": -0.0}),  # The same receipt, spelled differently.
        _receipt(1),
        _receipt(2, attempt_note="two"),
        _receipt(0, run=9, patch="alone", attempt_note="alone"),
        _receipt(2, run=10, daemon="f" * 32),
    ]
    expected = wq.audit(rows, registry())
    assert expected.copies_ignored == 1 and "-0.0" not in wq.render_json(expected)
    shuffler = random.Random(0)
    for _ in range(20):
        shuffler.shuffle(rows)
        report = wq.audit(rows, registry())
        assert wq.render_json(report) == wq.render_json(expected)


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
    "evidence_level": EvidenceLevel.REPLICATED,
    "sandbox_kind": SandboxKind.DOCKER,
    "security_acceptance": False,
    "allow_unsandboxed_reason": "x",
    "stdout_sha256": "9" * 64,
    "stderr_sha256": "9" * 64,
    "duration_seconds": 9.0,
    "host_telemetry": HostTelemetry(),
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
    "timing_samples_s": (9.0,),
    "warmup_samples_s": (9.0,),
    "hostile_set_sha256": "9" * 64,
    "hostile_attestations": (),
}
# Unsigned text and measurements that no rule reads.
IGNORED_FIELDS = {
    "allow_unsandboxed_reason",
    "duration_seconds",
    "failure_reason",
    "host_telemetry",
    "metadata",
    "sandbox_kind",  # The model already ties security_acceptance to Firecracker.
    "verified_at",
}


def test_field_lists_match_the_contract() -> None:
    signed = {
        *wq.SIGNED_FIELDS_USED,
        *wq.SIGNED_AS_OUTCOME_ONLY,
        *wq.SIGNED_FIELDS_REPORTED_ONLY,
    }
    assert signed <= set(WITNESS_SIGNED_RECEIPT_FIELDS)
    assert set(wq.UNSIGNED_FIELDS_USED) <= set(WITNESS_UNSIGNED_RECEIPT_FIELDS)
    assert set(wq.REGISTRY_ONLY_FACTS) == set(wq.Witness.model_fields)
    assert set(FIELD_EDITS) == set(VerificationReceipt.model_fields)
    assert set(WITNESS_UNSIGNED_RECEIPT_FIELDS) >= IGNORED_FIELDS


@pytest.mark.parametrize("name", FIELD_EDITS)
def test_one_changed_receipt_field_never_keeps_the_verdict(
    registry: Callable[..., wq.Registry], name: str
) -> None:
    changed = _receipt(1).model_copy(update={name: FIELD_EDITS[name]})
    if name != "receipt_id":
        changed = seal(changed)
    verdict = wq.audit([_receipt(0), changed], registry()).verdict
    assert verdict == ("QUORUM_VERIFIED" if name in IGNORED_FIELDS else "QUORUM_REFUSED")


def test_trusted_fields_in_all_receipts_are_named_in_the_caveats(
    registry: Callable[..., wq.Registry],
) -> None:
    """The one edit that keeps the verdict: the same unsigned field in every receipt."""
    moved = [_edit(_receipt(n), attempt_id="9" * 64) for n in (0, 1)]
    raised = [
        _edit(
            _receipt(n, evidence_level=EvidenceLevel.LIMITED),
            evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        )
        for n in (0, 1)
    ]
    for rows in (moved, raised):
        assert wq.audit(rows, registry()).verdict == "QUORUM_VERIFIED"
    assert "attempt_id and evidence_level are not signed" in wq.VERIFIED_CAVEATS[1]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("pubkey_hex", KEYS[4].public_key_hex),
        ("host_id", "private-host-0"),
        ("rootfs_sha256", "9" * 64),
        ("active", False),
    ],
)
def test_one_changed_registry_field_never_keeps_the_verdict(
    registry: Callable[..., wq.Registry], name: str, value: object
) -> None:
    fleet = registry(_fleet(2, w1={name: value}))
    assert wq.audit([_receipt(0), _receipt(1)], fleet).verdict != "QUORUM_VERIFIED"


# Timing -----------------------------------------------------------------------------------


def test_timing_is_exact_and_never_changes_the_verdict(
    registry: Callable[..., wq.Registry],
) -> None:
    def run(*samples: tuple[float, ...] | None, ratio: float = 2.0) -> wq.Group:
        rows = [_receipt(n, timing_samples_s=s) for n, s in enumerate(samples)]
        return _only(wq.audit(rows, registry(), wall_ratio=ratio))

    even = run((1.0, 5.0, 2.0), (4.0, 4.0))
    assert even.remarks == []
    assert even.timing == wq.Timing(2, 2.0, 4.0, 3.0, 2.0, [])
    assert run((0.1,), (0.3,), ratio=3.0).remarks == []
    # In floats this is equal to the limit. Exactly, it is above it.
    assert run((0.1,), (0.1 * 3.0,), ratio=3.0).remarks == ["TIMING_SPREAD_EXCEEDED"]
    assert run((0.1,), (0.3,), ratio=2.9).remarks == ["TIMING_SPREAD_EXCEEDED"]
    for group in (
        run((1.0,), (1e308,)),
        run((1.0,), None),
        run(None, None),
        run((5e-324,), (1.7e308,)),
    ):
        assert group.verdict == "QUORUM_VERIFIED" and group.remarks

    slow = _receipt(2, timing_samples_s=(1.0,), verdict=Verdict.FAIL)
    rows = [_receipt(n, timing_samples_s=(1.0,)) for n in (0, 1)]
    assert _only(wq.audit([*rows, slow], registry())).verdict == "QUORUM_REFUSED"
    for bad in (0.5, float("nan"), float("inf")):
        with pytest.raises(wq.AuditInputError):
            wq.audit(rows, registry(), wall_ratio=bad)


def test_timing_pools_samples_per_host(registry: Callable[..., wq.Registry]) -> None:
    rows = [
        _receipt(0, timing_samples_s=(1.0,)),
        _receipt(0, run=9, timing_samples_s=(3.0,)),
        _receipt(1, timing_samples_s=(2.0,)),
    ]
    timing = _only(wq.audit(rows, registry())).timing
    assert (timing.hosts_with_samples, timing.spread_s) == (2, 0.0)


# The daemon's own signer ------------------------------------------------------------------


def _daemon_receipt(n: int, exit_code: int = 0, *, legacy: bool = False) -> VerificationReceipt:
    """Signed by ``ClusterWorkerDaemon._sign_verify_reply``. Only the VM result is made up."""
    daemon = cast(
        ClusterWorkerDaemon,
        SimpleNamespace(node=f"node-{n}", daemon_id=DAEMONS[n], _witness_keypair=KEYS[n]),
    )
    environment = canonical_sha256(["jailed-verify-v1", "a" * 64, 1, 512, 512])
    command, code, record = ("false", 1, "") if legacy else (REJECT_CMD, 42, REJECT_LINE)
    hostile_set = hostile_set_digest([sha256_text(command)])
    nonce = f"daemon-nonce-{n:020d}"

    def reply(command: str, code: int, stdout: str, run_id: str, **request: Any) -> dict[str, Any]:
        return ClusterWorkerDaemon._sign_verify_reply(
            daemon,
            _Verify(verify_cmd=command, problem_id=PROBLEM, **request),
            receipt=RunReceipt(
                run_id=run_id,
                node=daemon.node,
                exit_code=code,
                stdout=stdout,
                stderr="",
                vm_wall_ms=1.0,
                total_ms=1.0,
                timed_out=False,
                network_mode="none",
                rootfs_read_only=True,
                guest_uid=1000,
                network_interfaces=0,
                firecracker_rc=0,
            ),
            environment_digest=environment,
            base_sha="a" * 40,
            mirror_tree_sha256=None,
            patch_sha256=sha256_text("p"),
            verify_cmd_sha256=sha256_text(command),
            security_acceptance=True,
        )

    stdout = '{"score": 3}' if exit_code == 0 else ""
    primary = reply(
        "check",
        exit_code,
        stdout,
        f"vm-{n}",
        request_nonce=nonce,
        metric_key="score",
        parse_mode="json_stdout",
        hostile_set_sha256=hostile_set,
    )
    mutant = reply(
        command,
        code,
        record,
        f"vm-{n}-mutant",
        request_nonce=nonce + "-mutant",
        hostile_set_sha256=hostile_set,
        hostile_parent_nonce=nonce,
    )
    passed = exit_code == 0
    proof = HostileAttestation(
        command_sha256=sha256_text(command),
        run_id=f"vm-{n}-mutant",
        request_nonce=nonce + "-mutant",
        stdout_sha256=sha256_text(record),
        stderr_sha256=sha256_text(""),
        signature_hex=mutant["signature_hex"],
    )
    return seal(
        VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id="a" * 64,
            problem_id=PROBLEM,
            verdict=Verdict.PASS if passed else Verdict.FAIL,
            metric_value=primary.get("signed_metric_value"),
            metrics={"score": 3.0} if passed else {},
            evidence_level=EvidenceLevel.VERIFIED_ORACLE if passed else EvidenceLevel.UNTESTED,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=True,
            stdout_sha256=sha256_text(stdout),
            stderr_sha256=sha256_text(""),
            duration_seconds=1.0,
            environment_digest=environment,
            replayed_from_base_sha="a" * 40,
            verified_at=NOW,
            patch_sha256=sha256_text("p"),
            command_sha256=sha256_text("check"),
            daemon_id=DAEMONS[n],
            run_id=f"vm-{n}",
            request_nonce=nonce,
            signature_hex=primary["signature_hex"],
            signer_pubkey_hex=primary["signer_pubkey_hex"],
            hostile_set_sha256=hostile_set,
            hostile_attestations=(proof,) if passed else None,
        )
    )


def test_receipts_from_the_daemon_signer_and_ledger_writer(
    tmp_path: Path, registry: Callable[..., wq.Registry]
) -> None:
    ledger = LedgerStore(tmp_path / "ledger")
    for n in (0, 1):
        path = ledger.save_receipt(_daemon_receipt(n))
    bundle = path.parent
    assert wq.audit(wq.load_bundle(bundle), registry()).verdict == "QUORUM_VERIFIED"
    ledger.save_receipt(_daemon_receipt(2, exit_code=1))
    group = _only(wq.audit(wq.load_bundle(bundle), registry()))
    assert group.refusals == ["EVIDENCE_BELOW_VERIFIED_ORACLE", "VERDICT_NOT_PASS"]


def test_legacy_daemon_failure_is_not_a_rejection(registry: Callable[..., wq.Registry]) -> None:
    rows = [_daemon_receipt(n, legacy=True) for n in (0, 1)]
    for n, r in enumerate(rows):
        # SIGNATURE_INVALID covers both malformed signatures and inadequate proof.
        # Independently authenticate both original signed messages and their bindings.
        assert r.hostile_attestations and r.signature_hex and r.request_nonce and r.run_id
        (m,) = r.hostile_attestations
        assert m.command_sha256 == sha256_text("false")
        assert m.stdout_sha256 == m.stderr_sha256 == sha256_text("")
        assert r.hostile_set_sha256 == hostile_set_digest([m.command_sha256])
        assert r.command_sha256 is not None
        assert r.command_sha256 == sha256_text("check")
        assert r.stdout_sha256 == sha256_text('{"score": 3}') and r.stderr_sha256 == sha256_text("")
        assert r.daemon_id == DAEMONS[n] and r.patch_sha256 == sha256_text("p")
        shared: dict[str, Any] = dict(
            daemon_id=r.daemon_id,
            problem_id=r.problem_id,
            base_sha=r.replayed_from_base_sha,
            patch_sha256=r.patch_sha256,
            environment_digest=r.environment_digest,
            security_acceptance=r.security_acceptance,
            hostile_set_sha256=r.hostile_set_sha256,
        )
        primary = witness_receipt_signing_payload(
            run_id=r.run_id,
            request_nonce=r.request_nonce,
            command_sha256=r.command_sha256,
            stdout_sha256=r.stdout_sha256,
            stderr_sha256=r.stderr_sha256,
            witness_outcome="pass",
            metric_value=r.metric_value,
            metrics=r.metrics,
            **shared,
        )
        mutant = witness_receipt_signing_payload(
            run_id=m.run_id,
            request_nonce=m.request_nonce,
            command_sha256=m.command_sha256,
            stdout_sha256=m.stdout_sha256,
            stderr_sha256=m.stderr_sha256,
            witness_outcome="fail",
            hostile_parent_nonce=r.request_nonce,
            **shared,
        )
        assert ed25519.verify(KEYS[n].public_key, primary, bytes.fromhex(r.signature_hex))
        assert ed25519.verify(KEYS[n].public_key, mutant, bytes.fromhex(m.signature_hex))
    group = _only(wq.audit(rows, registry()))
    assert group.verdict == "QUORUM_REFUSED" and group.votes == 0
    assert group.refusals == ["SIGNATURE_INVALID", "UNAUTHENTICATED_RECEIPT_IN_BUNDLE"]
    assert all(entry.reasons == ["SIGNATURE_INVALID"] for entry in group.receipts)


# Registry ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        _fleet(2, w1={"pubkey_hex": KEYS[0].public_key_hex}),
        _fleet(2, w1={"host_id": "Private-Host-0"}),
        _fleet(2, w1={"host_id": "private-host-0 "}),
        _fleet(2, w1={"host_id": "private-host-0."}),
        _fleet(2, w1={"host_id": "private-host-0.example.invalid"}),
        _fleet(2, w1={"host_id": "::ffff:192.0.2.1"}),
        _fleet(2, w0={"host_id": "192.0.2.1"}, w1={"host_id": "192.0.2.01"}),
        _fleet(2, w0={"host_id": "127.1"}, w1={"host_id": "127.0.1"}),
        _fleet(2, w0={"host_id": "node"}, w1={"host_id": "node:42"}),
        _fleet(2, w1={"host_id": "192.0.2.1:42"}),
        _fleet(2, w1={"host_id": "2001:0db8::1"}),
        _fleet(2, w1={"host_id": "localhost"}),
        _fleet(2, w1={"host_id": "a.localhost"}),
        _fleet(2, w1={"host_id": "127.0.0.2"}),
        _fleet(2, w1={"host_id": "::1"}),
        _fleet(2, w1={"host_id": ""}),
        _fleet(2, w1={"pubkey_hex": KEYS[1].public_key_hex.upper()}),
        _fleet(2, w1={"rootfs_sha256": "short"}),
        _fleet(2, w1={"active": 1}),
        _fleet(2, w1={"note": "x"}),
        {DAEMONS[0]: {k: v for k, v in _entry(0).items() if k != "active"}},
        {DAEMONS[0].replace("0", "A"): _entry(0)},
        {"a.": _entry(0)},
        [],
        "[" * 100_000,
        '{"a": NaN}',
        "{",
    ],
)
def test_registry_refusals(registry: Callable[..., wq.Registry], data: object) -> None:
    with pytest.raises(wq.AuditInputError, match="registry refused") as caught:
        registry(data if data != [] else "[]")
    assert "rivate" not in str(caught.value)


def test_loopback_rule_covers_the_harness_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_identity, "_own_names", lambda: frozenset[str]())
    names = [
        *host_identity._LOCAL_NAMES,
        *(f"{label}.localhost" for label in ("a", "b.c")),
        *(f"127.0.{n}.1" for n in range(0, 256, 15)),
        *(
            "0.0.0.0",
            "::",
            "::1",
            "192.0.2.1",
            "2001:db8::1",
            "node-1",
            "localhost-1",
            "notlocalhost",
        ),
    ]
    for name in names:
        local = host_identity.canonical_host_identity(name) == host_identity.LOCAL_HOST
        assert wq._is_loopback(name) is local, name


def test_only_canonical_addresses_look_numeric() -> None:
    """``inet_aton`` reads every short, octal and hex form without asking a resolver."""
    rng = random.Random(0)
    spell: list[Callable[[int], str]] = [str, "0{:o}".format, "0x{:x}".format, "00{:o}".format]
    for _ in range(500):
        value = rng.randrange(1 << 32)
        octets = value.to_bytes(4)
        count = rng.randrange(1, 5)
        parts = [*octets[: count - 1], int.from_bytes(octets[count - 1 :])]
        name = ".".join(rng.choice(spell)(part) for part in parts)
        assert socket.inet_aton(name) == octets
        canonical = str(ipaddress.IPv4Address(value))
        assert wq._is_ambiguous(name) is (name != canonical)
        assert not wq._is_ambiguous(canonical)
    names = ("node-1", "1node", "0xnode", "10.example", "2001:db8::1", "a.b1")
    for name in (*names, "node.1", "rack.01", "worker.0x1", "10.rack.01", "1.0xg.1"):
        assert not wq._is_ambiguous(name)
    for name in ("192.0.2.01", "127.1", "0x7f.01", "1.2.3.4.5", "0x", "256.1.1.1"):
        assert wq._is_ambiguous(name)
    for name in ("node:42", "rack.01:42", "192.0.2.1:42", "fe80:1"):
        assert wq._is_ambiguous(name)


@pytest.mark.parametrize("hosts", [("rack.01", "rack.02"), ("worker.0x1", "worker.0x2")])
def test_numeric_suffixes_are_ordinary_host_names(
    registry: Callable[..., wq.Registry], hosts: tuple[str, str]
) -> None:
    fleet = registry(_fleet(2, w0={"host_id": hosts[0]}, w1={"host_id": hosts[1]}))
    assert wq.audit([_receipt(0), _receipt(1)], fleet).verdict == "QUORUM_VERIFIED"


def test_registry_file_rules(tmp_path: Path) -> None:
    path = _write_registry(tmp_path / "fleet.json", _fleet())
    assert len(wq.load_registry(path).witnesses) == 3
    doubled = json.dumps(_fleet(1))[:-1] + "," + json.dumps(_fleet(1))[1:]
    with pytest.raises(wq.AuditInputError):
        wq.load_registry(_write_registry(tmp_path / "doubled.json", doubled))
    for mode in (0o664, 0o646):
        path.chmod(mode)
        with pytest.raises(wq.AuditInputError, match="other users"):
            wq.load_registry(path)
    path.chmod(0o644)
    for bad in _unsafe_paths(tmp_path, path):
        with pytest.raises(wq.AuditInputError):
            wq.load_registry(bad)


def _unsafe_paths(tmp_path: Path, target: Path) -> list[Path]:
    link, parent, fifo = tmp_path / "link", tmp_path / "parent", tmp_path / "fifo"
    link.symlink_to(target)
    parent.symlink_to(target.parent)
    os.mkfifo(fifo, 0o644)
    up = target.parent / ".." / target.parent.name / target.name
    return [link, parent / target.name, fifo, up, tmp_path / "absent", Path("/dev/null")]


def test_registry_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_registry(tmp_path / "fleet.json", _fleet())
    monkeypatch.setattr(wq, "MAX_WITNESSES", 2)
    with pytest.raises(wq.AuditInputError, match="too many"):
        wq.load_registry(path)
    monkeypatch.setattr(wq, "MAX_REGISTRY_BYTES", 10)
    with pytest.raises(wq.AuditInputError, match="invalid file"):
        wq.load_registry(path)


# Bundle -----------------------------------------------------------------------------------


def test_directory_and_jsonl_give_the_same_report(
    tmp_path: Path, registry: Callable[..., wq.Registry]
) -> None:
    rows = [_receipt(0, timing_samples_s=(1.5,)), _receipt(1)]
    directory = _write_receipts(tmp_path / "receipts", *rows)
    lines = tmp_path / "receipts.jsonl"
    lines.write_bytes(b"".join(LedgerStore.encode(row) for row in rows))
    assert wq.load_bundle(directory) == wq.load_bundle(lines) == rows
    lines.write_bytes(lines.read_bytes().rstrip(b"\n"))
    assert wq.load_bundle(lines) == rows
    lines.write_bytes(b"")
    assert wq.audit(wq.load_bundle(lines), registry()).verdict == "QUORUM_INCOMPLETE"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b'"duration_seconds":1.0', b'"duration_seconds":NaN'),
        (b'"duration_seconds":1.0', b'"duration_seconds":1e999'),
        (b'"duration_seconds":1.0', b'"duration_seconds":1e-999'),
        (b'"duration_seconds":1.0', b'"duration_seconds":9007199254740993'),
        (b'"duration_seconds":1.0', b'"duration_seconds":1.00000000000000000001'),
        (b'"duration_seconds":1.0', b'"duration_seconds":' + b"9" * 5000),
        (b'"duration_seconds":1.0', b'"duration_seconds":"1"'),
        (b'"duration_seconds":1.0', b'"duration_seconds":' + b"[" * 50_000),
        (b'"duration_seconds":1.0', b'"duration_seconds":1.0,"duration_seconds":1.0'),
        (b'"verdict":"pass"', b'"verdict":"private-verdict"'),
        (b'"verdict":"pass"', b'"verdict":"pass","private-key":1'),
        (b'"private-problem"', b'"\\ud800"'),
        (b'"private-problem"', b'"\xff"'),
        (b'"2026-01-01T00:00:00+00:00"', b'"2026-01-01T00:00:00"'),
        (b'"2026-01-01T00:00:00+00:00"', b'"0001-01-01T00:00:00+23:00"'),
    ],
)
def test_malformed_receipt_stops_the_audit(tmp_path: Path, old: bytes, new: bytes) -> None:
    directory = _write_receipts(tmp_path / "receipts", _receipt(0), _receipt(1), _receipt(2))
    path = directory / "2.json"
    raw = path.read_bytes()
    assert old in raw
    path.write_bytes(raw.replace(old, new))
    with pytest.raises(wq.AuditInputError, match=r"^bundle refused: receipt 3 is not valid$"):
        wq.load_bundle(directory)


def test_bundle_paths_and_entries(tmp_path: Path) -> None:
    directory = _write_receipts(tmp_path / "receipts", _receipt(0))
    inner = tmp_path / "inner"
    inner.mkdir()
    ends_in_parent = inner / ".."
    for bad in (*_unsafe_paths(tmp_path, directory), ends_in_parent):
        with pytest.raises(wq.AuditInputError, match="missing, unsafe or oversized"):
            wq.load_bundle(bad)
    extras: list[Callable[[Path], object]] = [
        lambda path: path.symlink_to(directory / "0.json"),
        lambda path: os.mkfifo(path),
        lambda path: path.mkdir(),
        lambda path: path.write_bytes(b""),
    ]
    for index, make in enumerate(extras):
        name = directory / f"extra-{index}.json"
        make(name)
        with pytest.raises(wq.AuditInputError):
            wq.load_bundle(directory)
        name.rename(tmp_path / name.name)
    assert len(wq.load_bundle(directory)) == 1
    for name in ("note.txt", ".tmp-1.part", "private.json.bak"):
        (directory / name).write_text("{}")
        with pytest.raises(wq.AuditInputError, match=r"not \*\.json"):
            wq.load_bundle(directory)
        (directory / name).unlink()


def test_bundle_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_receipt(0), _receipt(1)]
    directory = _write_receipts(tmp_path / "receipts", *rows)
    lines = tmp_path / "receipts.jsonl"
    lines.write_bytes(b"".join(LedgerStore.encode(row) for row in rows))
    size = len(LedgerStore.encode(rows[0]))
    limits = [
        ("MAX_RECEIPTS", 2, 1),
        ("MAX_SIGNATURES", 4, 3),
        ("MAX_BYTES", size, size - 2),
        ("MAX_BATCH_BYTES", 2 * size, 2 * size - 1),
    ]
    for name, enough, too_small in limits:
        with monkeypatch.context() as patch:
            for path in (directory, lines):
                patch.setattr(wq, name, enough)
                assert len(wq.load_bundle(path)) == 2
                patch.setattr(wq, name, too_small)
                with pytest.raises(wq.AuditInputError):
                    wq.load_bundle(path)


# Output -----------------------------------------------------------------------------------


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_report_files(tmp_path: Path, registry: Callable[..., wq.Registry]) -> None:
    report = wq.audit([_receipt(0), _receipt(1)], registry())
    out = tmp_path / "out"
    out.mkdir()
    wq.publish(report, out)
    files = _files(out)
    assert set(files) == {wq.REPORT_JSON, wq.REPORT_MARKDOWN}
    payload = json.loads(files[wq.REPORT_JSON])
    markdown = files[wq.REPORT_MARKDOWN].decode()
    assert payload["schema"] == wq.REPORT_SCHEMA
    assert payload["markdown_sha256"] == sha256_text(markdown)
    assert payload["basis"]["unsigned"] == list(wq.UNSIGNED_FIELDS_USED)
    assert payload["basis"]["registry_only"] == list(wq.REGISTRY_ONLY_FACTS)
    # The caveats follow every place that says QUORUM_VERIFIED.
    parts = markdown.split("**QUORUM_VERIFIED**\n")
    assert len(parts) == 3
    for part in parts[1:]:
        assert part.startswith("".join(f"- {caveat}\n" for caveat in wq.VERIFIED_CAVEATS))
    with pytest.raises(FileExistsError):
        wq.publish(report, out)
    assert _files(out) == files


def test_reports_repeat_no_input_text(registry: Callable[..., wq.Registry]) -> None:
    hostile = "private-\x1b[31m|`<b>\n# x"
    rows = [
        _receipt(0, problem_id=hostile, failure_reason=hostile),
        _receipt(1, problem_id=hostile, daemon="private-daemon", run_id=hostile),
        _receipt(2, verdict=Verdict.FAIL, environment_digest=hostile),
    ]
    report = wq.audit(rows, registry())
    text = wq.render_json(report) + wq.render_markdown(report)
    assert "private" not in text and "\x1b" not in text and "<b>" not in text
    assert not any(daemon in text for daemon in DAEMONS)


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
    codes = {code for code in used if not code.startswith(("QUORUM_", "O_"))} | {"UNSIGNED"}
    assert codes == set(wq.EXPLANATIONS)


def test_failed_publication_leaves_no_json_and_removes_nothing(
    tmp_path: Path, registry: Callable[..., wq.Registry], monkeypatch: pytest.MonkeyPatch
) -> None:
    report = wq.audit([_receipt(0), _receipt(1)], registry())
    out = tmp_path / "out"
    out.mkdir()
    real_link = os.link

    def link(src: str, dst: str, **kwargs: Any) -> None:
        if dst == wq.REPORT_JSON:  # Another process publishes first.
            (out / dst).write_text("theirs")
        real_link(src, dst, **kwargs)

    monkeypatch.setattr(wq.os, "link", link)
    with pytest.raises(FileExistsError):
        wq.publish(report, out)
    assert (out / wq.REPORT_JSON).read_text() == "theirs"
    assert set(_files(out)) == {wq.REPORT_JSON, wq.REPORT_MARKDOWN}


def test_publication_uses_no_name_that_others_can_replace(
    tmp_path: Path, registry: Callable[..., wq.Registry], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At each link, before and after it, no other name is in the directory."""
    report = wq.audit([_receipt(0), _receipt(1)], registry())
    out = tmp_path / "out"
    out.mkdir()
    real_link = os.link
    seen: list[set[str]] = []

    def link(src: str, dst: str, **kwargs: Any) -> None:
        seen.append(set(_files(out)))
        real_link(src, dst, **kwargs)
        seen.append(set(_files(out)))

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("publication must not remove or rename a file")

    monkeypatch.setattr(wq.os, "link", link)
    for name in ("unlink", "remove", "rename", "replace"):
        monkeypatch.setattr(wq.os, name, refuse)
    wq.publish(report, out)
    pair = {wq.REPORT_MARKDOWN, wq.REPORT_JSON}
    assert seen == [set(), {wq.REPORT_MARKDOWN}, {wq.REPORT_MARKDOWN}, pair]
    assert (out / wq.REPORT_JSON).read_text() == wq.render_json(report)


def test_publication_fails_closed_without_unnamed_files(
    tmp_path: Path, registry: Callable[..., wq.Registry], monkeypatch: pytest.MonkeyPatch
) -> None:
    report = wq.audit([], registry())
    out = tmp_path / "out"
    out.mkdir()
    with monkeypatch.context() as patch:
        patch.delattr(wq.os, "O_TMPFILE")
        with pytest.raises(OSError):
            wq.publish(report, out)
    real_open = os.open

    def unsupported(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(errno.EOPNOTSUPP, "not supported")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(wq.os, "open", unsupported)
    with pytest.raises(OSError):
        wq.publish(report, out)
    assert list(out.iterdir()) == []


def test_cli_message_when_only_the_markdown_was_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fleet = _write_registry(tmp_path / "fleet.json", _fleet())
    bundle = _write_receipts(tmp_path / "receipts", _receipt(0))
    out = tmp_path / "out"
    out.mkdir()
    main = cast(Callable[[list[str]], int], runpy.run_path(str(SCRIPT))["main"])
    argv = ["--registry", str(fleet), "--receipts", str(bundle), "--out", str(out)]
    real_link = os.link

    def link(src: str, dst: str, **kwargs: Any) -> None:
        if dst == wq.REPORT_JSON:
            (out / dst).write_text("theirs")
        real_link(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(wq.os, "link", link)
        assert main(argv) == 4
    shown = capsys.readouterr()
    assert shown.out == "" and "Publication failed" in shown.err
    assert "No report written" not in shown.err
    assert (out / wq.REPORT_JSON).read_text() == "theirs"
    assert main(argv) == 4
    assert "No report written" in capsys.readouterr().err


def test_publish_refuses_unsafe_directories(
    tmp_path: Path, registry: Callable[..., wq.Registry]
) -> None:
    report = wq.audit([], registry())
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "link").symlink_to(out)
    for bad in (
        tmp_path / "link",
        out / ".." / "out",
        tmp_path / "absent",
        tmp_path / "fleet.json",
    ):
        with pytest.raises((OSError, ValueError)):
            wq.publish(report, bad)
    (out / wq.REPORT_JSON).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(FileExistsError):
        wq.publish(report, out)
    assert not (tmp_path / "elsewhere").exists()
    assert [path.name for path in out.iterdir()] == [wq.REPORT_JSON]


# CLI --------------------------------------------------------------------------------------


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
    assert shown.returncode == 0 and "QUORUM_INCOMPLETE" in shown.stdout
    fleet = _write_registry(tmp_path / "fleet.json", _fleet())
    bundles = {
        "QUORUM_VERIFIED": (0, [_receipt(0), _receipt(1)]),
        "QUORUM_REFUSED": (1, [_receipt(0), _receipt(1), _receipt(2, verdict=Verdict.TIMEOUT)]),
        "QUORUM_INCOMPLETE": (2, [_receipt(0)]),
    }
    for verdict, (code, rows) in bundles.items():
        bundle = _write_receipts(tmp_path / verdict, *rows)
        out = tmp_path / f"{verdict}-out"
        out.mkdir()
        args = ("--registry", fleet, "--receipts", bundle, "--out", out)
        done = _cli(*args)
        assert (done.returncode, done.stderr) == (code, "")
        summary = json.loads(done.stdout)
        assert summary["verdict"] == verdict
        assert bool(summary["caveats"]) is (verdict == "QUORUM_VERIFIED")
        assert json.loads((out / wq.REPORT_JSON).read_text())["verdict"] == verdict
        before = _files(out)
        again = _cli(*args)
        assert (again.returncode, again.stdout) == (4, "") and _files(out) == before


def test_cli_errors_exit_4_without_input_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fleet = _write_registry(tmp_path / "private-fleet.json", _fleet())
    bundle = _write_receipts(tmp_path / "private-receipts", _receipt(0))
    out = tmp_path / "private-out"
    out.mkdir()
    main = cast(Callable[[list[str]], int], runpy.run_path(str(SCRIPT))["main"])
    base: dict[str, object] = {"--registry": fleet, "--receipts": bundle, "--out": out}
    absent = tmp_path / "private-absent"
    cases: list[dict[str, object]] = [
        base | {"--registry": absent},
        base | {"--receipts": absent},
        base | {"--out": absent},
        base | {"--min-quorum": 1},
        base | {"--min-quorum": "private-\x1b"},
        base | {"--wall-ratio": "nan"},
        base | {"--private-option": 1},
        {"--registry": fleet},
    ]
    for case in cases:
        argv = [str(item) for pair in case.items() for item in pair]
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code
        shown = capsys.readouterr()
        assert (code, shown.out) == (4, "") and shown.err
        assert "private" not in shown.err and "\x1b" not in shown.err
    assert list(out.iterdir()) == []


def test_module_has_no_network_or_process_imports() -> None:
    names: set[str] = set()
    for path in (MODULE, SCRIPT):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])
    assert not names & {"asyncio", "http", "multiprocessing", "requests", "socket", "subprocess"}
