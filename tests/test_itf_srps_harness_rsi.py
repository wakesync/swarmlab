"""Bidirectional ITF parity, Quint trace replay, core mutants, and runtime wiring for V4-F-01."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from swarmlab.contracts import HarnessPolicy, ed25519
from swarmlab.contracts import publication as pub_mod
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256, sha256_text
from swarmlab.contracts.research_ticket import (
    ResearchReceipt,
    ResearchTicket,
    lint_research_ticket,
)
from swarmlab.core import srps_harness_rsi as core
from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.srps_harness_rsi import (
    MAX_LEDGER_ENTRIES_MODEL,
    MAX_ROLLBACK_LOOKS_MODEL,
    PUB_FAULTS,
    RIGHTS_CLOSED,
    RIGHTS_OPEN,
    InvariantViolation,
    LedgerItem,
    Lifecycle,
    PubLane,
    RsiLane,
    State,
    check_pub_invariants,
    check_rsi_invariants,
)
from swarmlab.rsi import harness_rsi as hrsi
from swarmlab.rsi import promotion_gate as pgate
from swarmlab.rsi import promotion_ledger as pledger
from swarmlab.rsi import rollback_guard as rguard
from swarmlab.telemetry import research_pub_verifier as rpv


def _ticket_valid(kind: str, mode: str, fields_ok: bool) -> bool:
    return fields_ok and (
        (kind == "research" and mode == "markdown_brief")
        or (kind == "scrape" and mode == "structured_records")
    )


def expected_pub(p: PubLane) -> set[PubLane]:
    check_pub_invariants(p)
    out: set[PubLane] = set()
    if p.phase == "draft":
        for scenario in ("research_ok", "scrape_ok", "mode_mismatch", "bad_fields"):
            kind = "scrape" if scenario == "scrape_ok" else "research"
            mode = (
                "structured_records"
                if scenario in {"scrape_ok", "mode_mismatch"}
                else "markdown_brief"
            )
            fields_ok = scenario != "bad_fields"
            ok = _ticket_valid(kind, mode, fields_ok)
            out.add(
                replace(
                    p,
                    phase="ticket_ok" if ok else "refused",
                    kind=kind,
                    output_mode=mode,
                    ticket_fields_ok=fields_ok,
                )
            )
    elif p.phase == "ticket_ok":
        for scenario in (
            "pass_ok",
            "fail_ok",
            "fail_published",
            "incomplete_pass",
            "truth_claimed",
        ):
            passed = scenario in {"pass_ok", "incomplete_pass", "truth_claimed"}
            published = scenario in {"pass_ok", "fail_published", "truth_claimed"}
            evidence_ok = scenario != "incomplete_pass"
            truth_claimed = scenario == "truth_claimed"
            ok = not truth_claimed and (
                (published and evidence_ok) if passed else (not published and evidence_ok)
            )
            if ok:
                out.add(
                    replace(
                        p,
                        phase="receipt_ok",
                        job_passed=passed,
                        receipt_published=published,
                        truth_claimed=truth_claimed,
                    )
                )
            else:
                out.add(
                    replace(
                        p,
                        phase="refused",
                        job_passed=False,
                        receipt_published=False,
                        truth_claimed=False,
                    )
                )
    elif p.phase == "receipt_ok":
        if p.job_passed:
            for track in ("executable", "empirical"):
                for heldout in ("sealed", "public"):
                    out.add(
                        replace(
                            p,
                            phase="bundled",
                            track=track,
                            heldout_status=heldout,
                            fault="none",
                            key_overlap=False,
                            recomp_match=True,
                            heldout_leak=False,
                            claims_ok=True,
                            audit_complete=track == "executable",
                            position=0,
                        )
                    )
        else:
            out.add(p)
    elif p.phase == "bundled":
        for fault in PUB_FAULTS:
            nxt = replace(
                p,
                phase="checking",
                position=0,
                fault=fault,
                key_overlap=fault == "key_overlap",
                recomp_match=fault not in {"recomp_mismatch", "hash_mismatch"},
                heldout_leak=fault == "heldout_leak",
                claims_ok=fault != "bad_claim",
                audit_complete=p.audit_complete and fault != "incomplete_audit",
            )
            out.add(nxt)
    elif p.phase == "checking":
        if p.position == 0:
            out.add(replace(p, position=1) if not p.key_overlap else replace(p, phase="refused"))
        elif p.position == 1:
            out.add(replace(p, position=2) if p.recomp_match else replace(p, phase="refused"))
        elif p.position == 2:
            out.add(replace(p, position=3) if not p.heldout_leak else replace(p, phase="refused"))
        elif p.position == 3:
            out.add(replace(p, position=4) if p.claims_ok else replace(p, phase="refused"))
        else:
            out.add(
                replace(p, phase="valid", position=5)
                if p.audit_complete and p.track == "executable"
                else replace(p, phase="incomplete")
            )
    else:
        out.add(p)
    return out


def _expected_baseline_idx(
    ledger: tuple[LedgerItem, ...], retired: frozenset[int], accepted: frozenset[int]
) -> int:
    if len(ledger) < 2:
        return -1
    tip = ledger[-1]
    if tip.seq in accepted or tip.artifact in retired:
        return -1
    for i in range(len(ledger) - 2, -1, -1):
        entry = ledger[i]
        if (
            entry.seq in accepted
            and entry.artifact not in retired
            and entry.artifact != tip.artifact
        ):
            return i
    return -1


def _reset_cand(r: RsiLane, phase: str) -> RsiLane:
    return replace(
        r,
        eval_phase=phase,
        visible_result="NOT_RUN",
        cand_id=0,
        cand_incumbent=0,
        cand_rights=RIGHTS_OPEN,
        recomp_ok=True,
        train_verdict="none",
        holdout_required=True,
        holdout_verdict="none",
    )


def _reset_grd(r: RsiLane, phase: str) -> RsiLane:
    return replace(
        r,
        eval_phase=phase,
        guard_looks=0,
        guard_anchored=False,
        guard_prefix_ok=False,
        guard_evidence_clean=False,
        guard_regressed=False,
        guard_verdict="none",
        guard_target_artifact=-1,
        guard_target_seq=0,
        earlier_regression=False,
    )


def expected_rsi(r: RsiLane) -> set[RsiLane]:
    check_rsi_invariants(r)
    out: set[RsiLane] = set()
    if r.eval_phase == "idle":
        if len(r.ledger) < MAX_LEDGER_ENTRIES_MODEL and r.next_artifact <= 2:
            out.add(replace(r, proposer_blocked=True))
            for rights in (RIGHTS_OPEN, RIGHTS_CLOSED):
                for req_holdout in (False, True):
                    out.add(
                        replace(
                            r,
                            eval_phase="proposed",
                            cand_id=r.next_artifact,
                            cand_incumbent=r.incumbent,
                            cand_rights=rights,
                            recomp_ok=True,
                            train_verdict="none",
                            holdout_required=req_holdout,
                            holdout_verdict="none",
                        )
                    )
        else:
            out.add(r)
    elif r.eval_phase == "proposed":
        for mode in ("insufficient", "recomp_mismatch", "reject", "promote"):
            recomp = mode != "recomp_mismatch"
            verdict = (
                "INSUFFICIENT_DATA"
                if mode == "insufficient"
                else "PROMOTE"
                if mode == "promote"
                else "REJECT"
            )
            out.add(replace(r, eval_phase="train_checked", recomp_ok=recomp, train_verdict=verdict))
    elif r.eval_phase == "train_checked":
        out.add(r)
        for mode in ("skip", "pass", "fail"):
            verdict = "PASS" if mode == "pass" else "FAIL" if mode == "fail" else "none"
            out.add(
                replace(
                    r,
                    eval_phase="holdout_checked",
                    holdout_verdict=verdict,
                    visible_result="NOT_RUN" if mode == "skip" else verdict,
                )
            )
    elif r.eval_phase == "holdout_checked":
        for arm_bound, backup_ok in ((True, True), (False, True), (True, False)):
            holdout_ok = (
                r.holdout_verdict == "PASS" if r.holdout_required else r.holdout_verdict != "FAIL"
            )
            admitted = (
                r.train_verdict == "PROMOTE"
                and r.recomp_ok
                and holdout_ok
                and r.cand_rights == RIGHTS_OPEN
                and r.cand_incumbent == r.incumbent
                and r.cand_id != r.incumbent
                and r.cand_id not in r.used_artifacts
                and arm_bound
                and backup_ok
            )
            if not admitted:
                out.add(replace(_reset_cand(r, "idle"), gate_refused=True))
            else:
                entry = LedgerItem(
                    seq=len(r.ledger) + 1,
                    kind="promotion",
                    artifact=r.cand_id,
                    prev=r.incumbent,
                    returns_to=0,
                    decision_id=r.next_decision,
                    holdout=r.holdout_verdict,
                    required=r.holdout_required,
                    evaluated_base=r.incumbent,
                )
                nxt_ledger = (*r.ledger, entry)
                promoted = replace(
                    _reset_cand(r, "monitoring"),
                    incumbent=r.cand_id,
                    next_artifact=r.cand_id + 1,
                    ledger=nxt_ledger,
                    trusted_head_len=len(nxt_ledger),
                    next_decision=r.next_decision + 1,
                    used_artifacts=r.used_artifacts | {r.cand_id},
                )
                out.add(_reset_grd(promoted, "monitoring"))
    elif r.eval_phase == "monitoring":
        if r.guard_looks < MAX_ROLLBACK_LOOKS_MODEL and r.guard_verdict != "ROLLBACK":
            for scenario in (
                "unanchored",
                "bad_prefix",
                "clean_hold",
                "minor_warn",
                "unconfirmed_regression",
                "clean_rollback",
            ):
                anchored = scenario != "unanchored"
                prefix_ok = scenario != "bad_prefix"
                base_idx = _expected_baseline_idx(r.ledger, r.retired, r.accepted)
                if not anchored or not prefix_ok or base_idx < 0:
                    out.add(
                        replace(
                            r,
                            guard_anchored=anchored,
                            guard_prefix_ok=prefix_ok,
                            guard_evidence_clean=False,
                            guard_regressed=False,
                            guard_verdict="REFUSED",
                            guard_target_artifact=-1,
                            guard_target_seq=0,
                        )
                    )
                else:
                    base = r.ledger[base_idx]
                    clean = scenario != "unconfirmed_regression"
                    regressed = scenario in {"clean_rollback", "unconfirmed_regression"}
                    minor = scenario == "minor_warn"
                    look_v = (
                        "ROLLBACK"
                        if (regressed and clean)
                        else "WARN"
                        if (regressed or not clean or minor)
                        else "HOLD"
                    )
                    final_v = "WARN" if (r.earlier_regression and look_v != "ROLLBACK") else look_v
                    out.add(
                        replace(
                            r,
                            guard_looks=r.guard_looks + 1,
                            guard_anchored=True,
                            guard_prefix_ok=True,
                            guard_evidence_clean=clean,
                            guard_regressed=regressed,
                            guard_verdict=final_v,
                            guard_target_artifact=base.artifact if final_v == "ROLLBACK" else -1,
                            guard_target_seq=base.seq if final_v == "ROLLBACK" else 0,
                            earlier_regression=r.earlier_regression or regressed,
                        )
                    )
        if r.guard_verdict == "HOLD":
            tip = r.ledger[-1]
            out.add(
                _reset_grd(
                    replace(r, accepted=r.accepted | {tip.seq}),
                    "idle",
                )
            )
        if r.guard_verdict == "ROLLBACK" and len(r.ledger) < MAX_LEDGER_ENTRIES_MODEL:
            target_art = r.guard_target_artifact
            target_seq = r.guard_target_seq
            newly_retired = frozenset(
                item.artifact for item in r.ledger[target_seq:] if item.artifact != target_art
            )
            rb = LedgerItem(
                seq=len(r.ledger) + 1,
                kind="rollback",
                evaluated_base=r.incumbent,
                artifact=target_art,
                prev=r.incumbent,
                returns_to=target_seq,
                decision_id=r.next_decision,
            )
            nxt_ledger = (*r.ledger, rb)
            out.add(
                _reset_grd(
                    replace(
                        r,
                        incumbent=target_art,
                        ledger=nxt_ledger,
                        trusted_head_len=len(nxt_ledger),
                        next_decision=r.next_decision + 1,
                        retired=r.retired | newly_retired,
                    ),
                    "idle",
                )
            )
        if r.guard_verdict == "WARN" and r.guard_looks == MAX_ROLLBACK_LOOKS_MODEL:
            out.add(_reset_grd(r, "idle"))
        if not out:
            out.add(r)
    else:
        out.add(r)
    return out


# ---------------------------------------------------------------------------
# Exhaustive bidirectional exploration
# ---------------------------------------------------------------------------


def explore_pub(machine: Lifecycle, *, check_parity: bool = True) -> set[PubLane]:
    seen: set[PubLane] = set()
    stack = [machine.initial().p]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        check_pub_invariants(cur)
        actual = {machine.pub_step(cur, act) for act in machine.pub_actions(cur)}
        if check_parity:
            assert actual == expected_pub(cur), f"PubLane parity mismatch at {cur}"
        stack.extend(actual - seen)
    return seen


def explore_rsi(machine: Lifecycle, *, check_parity: bool = True) -> set[RsiLane]:
    seen: set[RsiLane] = set()
    stack = [machine.initial().r]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        check_rsi_invariants(cur)
        actual = {machine.rsi_step(cur, act) for act in machine.rsi_actions(cur)}
        if check_parity:
            assert all(post.ledger[: len(cur.ledger)] == cur.ledger for post in actual)
            assert actual == expected_rsi(cur), f"RsiLane parity mismatch at {cur}"
        stack.extend(actual - seen)
    return seen


def test_exhaustive_bidirectional_parity() -> None:
    machine = Lifecycle()
    pub_states = explore_pub(machine, check_parity=True)
    rsi_states = explore_rsi(machine, check_parity=True)
    assert len(pub_states) > 40
    assert len(rsi_states) > 100
    assert {s.phase for s in pub_states} >= {
        "draft",
        "ticket_ok",
        "receipt_ok",
        "bundled",
        "checking",
        "valid",
        "incomplete",
        "refused",
    }
    assert any(s.ledger[-1].kind == "rollback" for s in rsi_states)
    assert any(s.earlier_regression and s.guard_verdict == "WARN" for s in rsi_states)
    assert any(s.retired and s.incumbent == 0 for s in rsi_states)


# ---------------------------------------------------------------------------
# Seeded Rust Quint ITF trace replay
# ---------------------------------------------------------------------------


def test_itf_replay_matches_quint_relation(tmp_path: Path) -> None:
    spec = Path(__file__).resolve().parents[1] / "specs/quint/srps_harness_rsi_lifecycle.qnt"
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint binary required for ITF replay"
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=300",
            "--max-steps=40",
            "--n-traces=300",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = sorted(tmp_path.glob("*.json"))
    assert len(paths) == 300
    machine = Lifecycle()
    visited: list[State] = []

    def visit(state: State) -> None:
        actual = {machine.step(state, act) for act in machine.actions(state)}
        expected = {replace(state, p=p) for p in expected_pub(state.p)} | {
            replace(state, r=r) for r in expected_rsi(state.r)
        }
        assert actual == expected
        visited.append(state)

    for path in paths:
        replay_itf_trace(machine, path.read_text(encoding="utf-8"), visit=visit)

    assert len(visited) == 300 * 41
    assert {s.p.phase for s in visited} >= {"valid", "incomplete", "refused"}
    assert any(s.r.proposer_blocked for s in visited)
    assert any(s.r.gate_refused for s in visited)
    assert any(len(s.r.ledger) >= 2 and s.r.ledger[1].kind == "promotion" for s in visited)
    assert any(any(item.kind == "rollback" for item in s.r.ledger) for s in visited)


# ---------------------------------------------------------------------------
# Guard-drop Python core mutants killing their exact named invariant
# ---------------------------------------------------------------------------


def _always(value: object) -> Callable[..., object]:
    return lambda *_args, **_kwargs: value


PUB_MUTANTS: dict[str, tuple[str, Callable[..., object], str]] = {
    "hash_guard_dropped": ("file_bound", _always(True), "inv_publication_recomputation_bound"),
    "ticket_mode_guard_dropped": (
        "lint_research_ticket_rules",
        _always(()),
        "inv_ticket_mode_valid",
    ),
    "failed_receipt_publish_guard_dropped": (
        "validate_research_receipt_outcome",
        _always(None),
        "inv_failed_research_no_publish",
    ),
    "publisher_witness_disjoint_guard_dropped": (
        "keys_disjoint",
        _always(True),
        "inv_publisher_witness_disjoint",
    ),
    "recomputation_match_guard_dropped": (
        "baseline_recomputation_status",
        _always("ok"),
        "inv_publication_recomputation_bound",
    ),
    "heldout_blinding_guard_dropped": (
        "heldout_blinding_issues",
        _always(()),
        "inv_heldout_unleaked",
    ),
    "claim_support_guard_dropped": (
        "verify_supported_claim_rules",
        _always(None),
        "inv_claims_supported",
    ),
    "incomplete_verdict_guard_dropped": (
        "classify_srps_verdict",
        _always("VALID"),
        "inv_incomplete_never_valid",
    ),
}


@pytest.mark.parametrize("name", PUB_MUTANTS)
def test_pub_core_mutant_kills_exact_invariant(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    target_fn, mutant, expected_inv = PUB_MUTANTS[name]
    monkeypatch.setattr(core, target_fn, mutant)
    with pytest.raises(InvariantViolation) as caught:
        explore_pub(Lifecycle(), check_parity=False)
    assert caught.value.invariant == expected_inv


def _allow_unclean_rollback(**kwargs: Any) -> tuple[str, tuple[str, ...]]:
    confirmed = kwargs["confirmed_signals"]
    if any(confirmed):
        return "ROLLBACK", ()
    return "HOLD", ()


def _drop_earlier_sticky(**kwargs: Any) -> tuple[str, tuple[str, ...]]:
    return str(kwargs["verdict"]), tuple(kwargs["causes"])


def test_rsi_core_mutants_kill_exact_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    for fn, value, invariant in (
        ("visible_result", "PASS", "inv_proposer_blinded"),
        ("admit_proposer_splits", True, "inv_proposer_blinded"),
        ("admit_harness_promotion", None, "inv_promotion_fail_closed"),
        ("check_recomputed_summary", None, "inv_promotion_fail_closed"),
        ("validate_router_promotion_admission", None, "inv_promotion_fail_closed"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(core, fn, _always(value))
            with pytest.raises(InvariantViolation) as broken:
                explore_rsi(Lifecycle(), check_parity=False)
            assert broken.value.invariant == invariant

    # 3. Dropping rollback evidence-quality guard -> inv_rollback_guard_anchored
    monkeypatch.setattr(core, "classify_rollback_look", _allow_unclean_rollback)
    with pytest.raises(InvariantViolation) as c3:
        explore_rsi(Lifecycle(), check_parity=False)
    assert c3.value.invariant == "inv_rollback_guard_anchored"
    monkeypatch.undo()

    # 4. Dropping sticky earlier-regression carry-forward -> inv_earlier_regression_sticky
    monkeypatch.setattr(core, "apply_earlier_regression", _drop_earlier_sticky)
    with pytest.raises(InvariantViolation) as c4:
        explore_rsi(Lifecycle(), check_parity=False)
    assert c4.value.invariant == "inv_earlier_regression_sticky"
    monkeypatch.undo()

    # 5. Dropping retired-artifact exclusion in baseline selector -> inv_retired_artifacts_excluded
    orig_select = core.select_verified_baseline

    def pick_retired(entries: Any) -> tuple[int | None, frozenset[str], str | None]:
        for idx in range(len(entries) - 2, -1, -1):
            if entries[idx].quarantined:
                return idx, frozenset(), None
        return orig_select(entries)

    monkeypatch.setattr(core, "select_verified_baseline", pick_retired)
    with pytest.raises(InvariantViolation) as c5:
        explore_rsi(Lifecycle(), check_parity=False)
    assert c5.value.invariant == "inv_retired_artifacts_excluded"
    monkeypatch.undo()

    def ignore_accepted(entries: Any) -> tuple[int | None, frozenset[str], str | None]:
        return orig_select(
            [replace(entry, has_accepted=True) for entry in entries[:-1]] + [entries[-1]]
        )

    monkeypatch.setattr(core, "select_verified_baseline", ignore_accepted)
    with pytest.raises(InvariantViolation) as wrong_target:
        explore_rsi(Lifecycle(), check_parity=False)
    assert wrong_target.value.invariant == "inv_rollback_target_verified"
    monkeypatch.undo()

    original = core.validate_ledger_entry_transition

    def reuse(**kwargs: Any) -> str | None:
        kwargs["seen_artifacts"] = ()
        return original(**kwargs)

    monkeypatch.setattr(core, "validate_ledger_entry_transition", reuse)
    with pytest.raises(InvariantViolation) as c6:
        explore_rsi(Lifecycle(), check_parity=False)
    assert c6.value.invariant == "inv_ledger_monotonic_chain"


# ---------------------------------------------------------------------------
# Runtime wiring + regression tests for all 7 production modules & 3 real bugs
# ---------------------------------------------------------------------------


def test_runtime_wiring_research_ticket(monkeypatch: pytest.MonkeyPatch) -> None:
    ticket = ResearchTicket(
        kind="research",
        objective="Check mode mismatch",
        allowed_urls=("https://example.org/doc",),
        max_fetches=1,
        max_budget_usd=1.0,
        max_agents=1,
        output_mode="structured_records",
        min_verified_citations=1,
    )
    assert not lint_research_ticket(ticket).ok
    assert "research_mode" in lint_research_ticket(ticket).errors

    # Failed receipt cannot publish artifact
    with pytest.raises(ValidationError, match="cannot publish"):
        ResearchReceipt(
            kind="research",
            run_id="r1",
            ticket_sha256="a" * 64,
            passed=False,
            error="boom",
            artifact_sha256="b" * 64,
            head_chain_sha256=None,
            citation_verdict="failed",
            quote_attested=0,
            schema_verdict="not_checked",
            fetches=1,
            spend_usd=0.0,
            held_usd=0.0,
        )

    # Wiring proof: mutating imported core reducer changes runtime lint outcome
    import swarmlab.contracts.research_ticket as rt_mod

    monkeypatch.setattr(rt_mod, "lint_research_ticket_rules", _always(()))
    assert lint_research_ticket(ticket).ok


def test_runtime_wiring_publication_and_verifier_bug2_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug 2 regression: research_pub_verifier MUST refuse when publisher_key overlaps witness_keys
    pub_key = ed25519.keypair_from_seed(bytes([42]) * 32)
    now = "2026-12-24T00:00:00Z"
    payloads: dict[str, Any] = {
        "corpus_manifest.json": [
            {
                "source_id": "s",
                "source_kind": "paper",
                "canonical_locator": "doi:10.1/example",
                "content_sha256": "a" * 64,
                "retrieved_at_utc": now,
                "evidence_tier": "animal",
            }
        ],
        "anti_slop_audit.json": [
            {
                "source_id": "s",
                "phantom_citations_found": 0,
                "stat_inconsistency_flags": [],
                "ablation_present": True,
                "replication_status": "unverified",
                "slop_verdict": "pass",
            }
        ],
        "claim_graph.json": [
            {
                "claim_id": "c",
                "statement": "Observed effect",
                "status": "supported",
                "highest_evidence_tier": "animal",
                "supporting_source_ids": ["s"],
                "contradicting_source_ids": [],
                "confounders": [],
                "boundary_conditions": [],
            }
        ],
        "dead_end_ledger.json": [
            {"hypothesis_id": "h", "reason_killed": "No effect", "source_ids": ["s"]}
        ],
        "report.md": "# Findings",
    }
    files: dict[str, Any] = {}
    for name, value in payloads.items():
        raw = value.encode() if isinstance(value, str) else canonical_json_bytes(value)
        (tmp_path / name).write_bytes(raw)
        files[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    manifest: dict[str, Any] = {
        "schema": "swarmlab.research_pub.v1",
        "publication_id": "p1",
        "publisher_id": "lab",
        "topic": "tests",
        "track_class": "empirical",
        "created_at_utc": now,
        "publisher_pubkey_hex": pub_key.public_key.hex(),
        "files": files,
    }
    manifest["signature_hex"] = pub_key.sign(
        rpv.SIGNATURE_DOMAIN + canonical_json_bytes(manifest)
    ).hex()
    (tmp_path / rpv.MANIFEST).write_bytes(canonical_json_bytes(manifest))

    # Disjoint witness key passes
    other_key = ed25519.keypair_from_seed(bytes([7]) * 32)
    ok_res = rpv.verify_publication(
        tmp_path, pub_key.public_key, witness_keys=(other_key.public_key,)
    )
    assert ok_res["verdict"] == "VERIFIED_PUBLICATION"

    # Overlapping publisher/witness key MUST be refused (regression for Bug 2)
    bad_res = rpv.verify_publication(
        tmp_path, pub_key.public_key, witness_keys=(pub_key.public_key,)
    )
    assert bad_res["verdict"] == "REFUSED"
    assert bad_res["findings"][0]["code"] == "invalid_receipt"

    # Wiring proof: mutating core keys_disjoint in research_pub_verifier breaks refusal
    monkeypatch.setattr(rpv, "keys_disjoint", _always(True))
    assert (
        rpv.verify_publication(tmp_path, pub_key.public_key, witness_keys=(pub_key.public_key,))[
            "verdict"
        ]
        == "VERIFIED_PUBLICATION"
    )
    monkeypatch.undo()

    # Wiring proof for contracts/publication.py verdict classifier
    findings = pub_mod.Findings()
    findings.add(pub_mod.NOT_RUN)
    assert pub_mod._result(findings).verdict == "INCOMPLETE"
    monkeypatch.setattr(pub_mod, "classify_srps_verdict", _always("VALID"))
    assert pub_mod._result(findings).verdict == "VALID"


def test_runtime_wiring_promotion_gate_bug1_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bug 1 regression: report with valid pools AND forged comparisons[cand]["p_value"] MUST REJECT
    pools: list[dict[str, object]] = []
    for seed in range(1, 9):
        pools.append(
            {
                "arm": "base",
                "pack": "p1",
                "seed": seed,
                "valid": True,
                "relative_improvement": 0.5,
            }
        )
        pools.append(
            {
                "arm": "cand",
                "pack": "p1",
                "seed": seed,
                "valid": True,
                "relative_improvement": 1.0,
            }
        )
    # Exact p-value for 8 positive deltas is 1 / 256 = 0.00390625
    report: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.5, "failed_pools": 0},
            "cand": {"relative_improvement": 1.0, "failed_pools": 0},
        },
        "pools": pools,
        "policies": [{"name": "p1"}],
        "comparisons": {
            "cand": {
                "mean_delta": 0.5,
                "nonzero": 8,
                "p_value": 0.00390625,
                "pack_deltas": {"p1": [0.5] * 8},
            }
        },
    }
    policy = pgate.PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    good = pgate.evaluate_promotion(report, policy=policy)
    assert good.verdict == "PROMOTE"
    assert (
        pgate.evaluate_promotion(report, policy=policy, primary_digest="a" * 64).verdict == "REJECT"
    )
    assert (
        pgate.evaluate_promotion(
            report, policy=policy, holdout_reports=[report], holdout_digests=["a" * 64]
        ).verdict
        == "REJECT"
    )

    # Tamper p_value in embedded comparison while keeping pools valid
    tampered = {
        **report,
        "comparisons": {
            "cand": {
                "mean_delta": 0.5,
                "nonzero": 8,
                "p_value": 0.003906250001,
                "pack_deltas": {"p1": [0.5] * 8},
            }
        },
    }
    rejected = pgate.evaluate_promotion(tampered, policy=policy)
    assert rejected.verdict == "REJECT"
    assert any("p_value" in reason for reason in rejected.reasons)

    # Wiring proof: dropping check_recomputed_summary lets tampered p_value slip through
    monkeypatch.setattr(pgate, "check_recomputed_summary", _always(None))
    assert pgate.evaluate_promotion(tampered, policy=policy).verdict == "PROMOTE"


def test_runtime_wiring_harness_rsi_bug3_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = hrsi.RSIGateConfig()
    pol = HarnessPolicy()

    def make_obs(
        policy_id: str, scores: list[float], split: hrsi.Split = "train"
    ) -> list[hrsi.TaskObservation]:
        return [
            hrsi.TaskObservation(
                pack=hrsi.TICKET_PACK,
                task_id=f"t-{i}",
                seed=0,
                split=split,
                policy_id=policy_id,
                passed=True,
                turns=1,
                cost_usd=0.01,
                latency_s=0.1,
                score=s,
            )
            for i, s in enumerate(scores)
        ]

    # Bug 3 regression: comparing a policy against itself MUST raise ValueError
    with pytest.raises(ValueError, match="distinct policy_id"):
        hrsi.evaluate_train_gate(
            make_obs(pol.policy_id, [1.0] * 8),
            make_obs(pol.policy_id, [2.0] * 8),
            cfg,
        )
    with pytest.raises(ValueError, match="distinct policy_id"):
        hrsi.evaluate_holdout_gate(
            make_obs(pol.policy_id, [1.0] * 4, split="held_out"),
            make_obs(pol.policy_id, [2.0] * 4, split="held_out"),
            cfg,
        )

    # Wiring proof: proposer blinding firewall delegates to core.admit_proposer_splits
    mixed_obs = make_obs(pol.policy_id, [1.0], split="held_out")
    with pytest.raises(ValueError, match="train observations"):
        hrsi.build_proposer_messages(pol, [], mixed_obs)
    monkeypatch.setattr(hrsi, "admit_proposer_splits", _always(True))
    msgs = hrsi.build_proposer_messages(pol, [], mixed_obs)
    assert len(msgs) == 2
    monkeypatch.undo()

    # Wiring proof: RSIArchive.promote_incumbent delegates to core.admit_harness_promotion
    cand = HarnessPolicy(max_turns=12)
    archive = hrsi.RSIArchive(tmp_path / "state", config=cfg)
    archive.initialize_incumbent(pol)
    train_reject = hrsi.evaluate_train_gate(
        make_obs(pol.policy_id, [1.0] * 8),
        make_obs(cand.policy_id, [0.5] * 8),
        cfg,
    )
    rec = hrsi.RSIGenerationRecord(
        generation=1,
        name="bad",
        incumbent_policy_id=pol.policy_id,
        candidate_policy_id=cand.policy_id,
        candidate_policy=cand,
        train_gate=train_reject,
    )
    with pytest.raises(ValueError, match="train gate"):
        archive.promote_incumbent(rec)


def test_runtime_wiring_promotion_ledger_and_rollback_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 12, 24, 21, 0, tzinfo=UTC)
    path = tmp_path / "ledger.jsonl"
    d1 = pledger.EntryDraft(
        kind=pledger.EntryKind.PROMOTION,
        artifact_sha256=sha256_text("art-a"),
        previous_artifact_sha256=None,
        holdout_receipt_sha256=sha256_text("rec-a"),
        decision_sha256=sha256_text("dec-a"),
        rights_lane="green",
        recorded_at=now,
    )
    h1 = pledger.append_entry(path, d1, ledger_id="l1", loop=pledger.Loop.POLICY, trusted_head=None)

    # Reusing artifact on a second promotion is refused via core reducer
    d2_reuse = pledger.EntryDraft(
        kind=pledger.EntryKind.PROMOTION,
        artifact_sha256=sha256_text("art-a"),
        previous_artifact_sha256=sha256_text("art-a"),
        holdout_receipt_sha256=sha256_text("rec-a2"),
        decision_sha256=sha256_text("dec-a2"),
        rights_lane="green",
        recorded_at=now,
    )
    with pytest.raises(pledger.EntryRefused) as refused:
        pledger.append_entry(
            path, d2_reuse, ledger_id="l1", loop=pledger.Loop.POLICY, trusted_head=h1
        )
    assert refused.value.reason is pledger.Reason.ARTIFACT_REUSED

    # Wiring proof for promotion_ledger
    monkeypatch.setattr(pledger, "validate_ledger_entry_transition", _always(None))
    h2 = pledger.append_entry(
        path, d2_reuse, ledger_id="l1", loop=pledger.Loop.POLICY, trusted_head=h1
    )
    assert h2.count == 2
    monkeypatch.undo()

    # Wiring proof for rollback_guard
    def make_window(art: str, num: int, outcome: str, start: int) -> rguard.Window:
        attempts = tuple(
            rguard.Attempt(
                attempt_id=sha256_text(f"{art}-{num}-{i}"),
                task_sha256=sha256_text(f"task-{i}"),
                replicate=0,
                outcome=outcome,  # type: ignore[arg-type]
                cost_microusd=100,
            )
            for i in range(16)
        )
        ordered = tuple(sorted(attempts, key=lambda a: a.key))
        return rguard.Window(
            loop="loop1_policy",
            artifact_sha256=sha256_text(art),
            pack_sha256=sha256_text("pack"),
            lock_sha256=sha256_text("lock"),
            task_set_sha256=canonical_sha256([a.key for a in ordered]),
            number=num,
            start_ns=start,
            end_ns=start + 100,
            verified=True,
            attempts=ordered,
        )

    base_win = make_window("a", 1, "pass", 10)
    plan = rguard.Plan(
        lineage=(
            rguard.Entry(
                loop="loop1_policy",
                sequence=1,
                entry_digest=sha256_text("e1"),
                parent_digest=sha256_text("gen"),
                artifact_sha256=sha256_text("a"),
                previous_artifact_sha256=None,
                kind="promotion",
                returns_to=None,
                quarantined=False,
                accepted=base_win,
            ),
            rguard.Entry(
                loop="loop1_policy",
                sequence=2,
                entry_digest=sha256_text("e2"),
                parent_digest=sha256_text("e1"),
                artifact_sha256=sha256_text("b"),
                previous_artifact_sha256=sha256_text("a"),
                kind="promotion",
                returns_to=None,
                quarantined=False,
                accepted=None,
            ),
        ),
        max_looks=2,
        alpha=0.05,
        design_effect=1.0,
        pass_drop=0.1,
        timeout_increase=0.05,
        cost_ratio=1.5,
        infra_rate=0.2,
    )
    ev = rguard.Evidence(plan=plan, windows=(make_window("b", 1, "fail", 200),))
    res = rguard.evaluate(ev, trusted_head=plan.head(), look=1)
    assert res.verdict == "ROLLBACK"
    assert res.last_good_sha256 == sha256_text("a")

    # Dropping rollback_guard's core look classifier changes ROLLBACK to HOLD
    monkeypatch.setattr(rguard, "classify_rollback_look", _always(("HOLD", ())))
    assert rguard.evaluate(ev, trusted_head=plan.head(), look=1).verdict == "HOLD"
