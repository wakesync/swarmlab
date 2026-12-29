"""Pure decision reducers for SRPS publication, research tickets, and outer-loop harness RSI.

Production modules in ``contracts``, ``telemetry``, and ``rsi`` delegate admission,
blinding, recomputation, promotion-gate, ledger-chain, and rollback-guard decisions
to the pure functions here. ``Lifecycle`` composes those same decisions into the
transition relation of ``specs/quint/srps_harness_rsi_lifecycle.qnt``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace

from swarmlab.core.itf import Snapshot

PUB_CHECKS: tuple[str, ...] = (
    "key_separation",
    "recomputation",
    "heldout_blinding",
    "claims_and_slop",
    "completeness",
)
PUB_REFUSED = -1
PUB_INCOMPLETE = -2

PUB_FAULTS: tuple[str, ...] = (
    "none",
    "key_overlap",
    "hash_mismatch",
    "recomp_mismatch",
    "heldout_leak",
    "bad_claim",
    "incomplete_audit",
)

RIGHTS_OPEN = "open_weight_oss"
RIGHTS_UNVERIFIED = "unverified_quarantined"
RIGHTS_CLOSED = "closed_frontier_quarantined"
MAX_LEDGER_ENTRIES_MODEL = 4
MAX_ROLLBACK_LOOKS_MODEL = 2


# ---------------------------------------------------------------------------
# Pure decision functions used by research_ticket.py
# ---------------------------------------------------------------------------


def lint_research_ticket_rules(
    *,
    kind: str,
    output_mode: str,
    has_urls: bool,
    all_urls_valid: bool,
    all_domains_valid: bool,
    unique_starts: int,
    max_fetches: int,
    min_verified_citations: int | None,
    required_fields: Sequence[str] | None,
    min_records: int | None,
) -> tuple[str, ...]:
    """Return sorted lint errors for a research or scrape ticket."""
    errors: list[str] = []
    if not has_urls:
        errors.append("missing_urls")
    if not all_urls_valid:
        errors.append("invalid_url")
    if not all_domains_valid:
        errors.append("invalid_domain")
    if unique_starts > max_fetches:
        errors.append("fetch_limit")
    if kind == "research":
        if output_mode != "markdown_brief":
            errors.append("research_mode")
        if not min_verified_citations:
            errors.append("citation_minimum")
        if required_fields is not None or min_records is not None:
            errors.append("scrape_fields")
    else:
        if output_mode != "structured_records":
            errors.append("scrape_mode")
        if not min_records:
            errors.append("record_minimum")
        if not required_fields or len(set(required_fields)) != len(required_fields):
            errors.append("invalid_fields")
        if min_verified_citations is not None:
            errors.append("research_fields")
    return tuple(sorted(errors))


def validate_research_receipt_outcome(
    *,
    kind: str,
    passed: bool,
    has_error: bool,
    has_artifact: bool,
    has_head_chain: bool,
    fetches: int,
    quote_attested: int,
    claim_truth_checked: bool,
    citation_verdict: str,
    schema_verdict: str,
    has_followups: bool,
) -> str | None:
    """Validate research receipt completeness and non-publication on failure."""
    if claim_truth_checked:
        return "research receipts cannot claim truth checking"
    if passed:
        expected_schema = "passed" if kind == "scrape" else "not_checked"
        if (
            has_error
            or not has_artifact
            or not has_head_chain
            or not fetches
            or not quote_attested
            or citation_verdict != "QUOTE_ATTESTED_ONLY"
            or schema_verdict != expected_schema
        ):
            return "incomplete evidence for passed job"
        return None
    if not has_error or has_artifact or has_followups:
        return "failed job needs an error and cannot publish"
    return None


# ---------------------------------------------------------------------------
# Pure decision functions used by publication.py and research_pub_verifier.py
# ---------------------------------------------------------------------------


def keys_disjoint(left: Collection[str], right: Collection[str]) -> bool:
    """Publisher signing keys and Witness signing keys must never overlap."""
    left_norm = {k.strip().lower() for k in left}
    right_norm = {k.strip().lower() for k in right}
    return not (left_norm & right_norm)


def classify_srps_verdict(codes: Collection[str], incomplete_codes: Collection[str]) -> str:
    """Map finding codes to REFUSED, INCOMPLETE, or VALID (fail-closed)."""
    code_set = set(codes)
    incomplete_set = set(incomplete_codes)
    if code_set - incomplete_set:
        return "REFUSED"
    if code_set:
        return "INCOMPLETE"
    return "VALID"


def heldout_blinding_issues(
    *,
    status: str,
    sealed_runs: int,
    has_split_digest: bool,
    all_surfaces_present: bool,
    searchable_items_ok: bool,
    leak_detected: bool,
    has_sealed_metadata: bool,
) -> tuple[str, ...]:
    """Check sealed held-out blinding completeness and non-leakage."""
    if status != "sealed":
        return ("HELDOUT_LEAK",) if has_sealed_metadata else ()
    issues: list[str] = []
    if not sealed_runs:
        issues.append("no_sealed_runs")
    if not has_split_digest:
        issues.append("no_split_digest")
    if not all_surfaces_present:
        issues.append("missing_surfaces")
    if not searchable_items_ok:
        issues.append("unsearchable_sealed_items")
    if leak_detected:
        issues.append("HELDOUT_LEAK")
    return tuple(issues)


def baseline_recomputation_status(
    *,
    has_lock: bool,
    lock_baseline: float | None,
    patch_is_empty: bool,
    has_baseline_receipt: bool,
    baseline_passed: bool,
    baseline_metric: float | None,
    noise_floor: float,
) -> str:
    """Classify baseline recomputation evidence: ok, gap, or unsupported."""
    if (
        not has_lock
        or lock_baseline is None
        or patch_is_empty
        or not has_baseline_receipt
        or not baseline_passed
        or baseline_metric is None
    ):
        return "gap"
    if abs(baseline_metric - lock_baseline) > noise_floor:
        return "unsupported"
    return "ok"


def quorum_claim_status(verdicts: Collection[str], *, has_audit: bool) -> str:
    """Classify independent-replication quorum verdicts for a claim."""
    verdict_set = set(verdicts)
    if "QUORUM_REFUSED" in verdict_set:
        return "unsupported"
    if verdict_set == {"QUORUM_VERIFIED"}:
        return "ok"
    return "missing_audit" if not has_audit else "incomplete"


def verify_evidence_tier_ceiling(
    *,
    claimed_tier: str,
    source_tiers: Sequence[str],
    ordered_tiers: Sequence[str],
    default_tier: str,
) -> bool:
    """Claimed evidence tier must not exceed the highest cited source tier."""
    if claimed_tier not in ordered_tiers:
        return False
    ceiling = max(
        (ordered_tiers.index(t) for t in source_tiers),
        default=ordered_tiers.index(default_tier),
    )
    return ordered_tiers.index(claimed_tier) <= ceiling


def verify_supported_claim_rules(
    *,
    status: str,
    track_kind: str,
    has_support: bool,
    has_failed_support: bool,
    unaddressed_contradictions: bool,
    has_receipts: bool,
    all_receipts_eligible: bool,
) -> str | None:
    """Check requirements for a supported claim in research_pub_verifier."""
    if status != "supported":
        return None
    if has_failed_support:
        return "failed_replication"
    if not has_support:
        return "unsupported_claim"
    if unaddressed_contradictions:
        return "unaddressed_contradiction"
    if track_kind == "executable":
        if not has_receipts:
            return "missing_receipt"
        if not all_receipts_eligible:
            return "insufficient_proof"
    return None


def advance_publication_check(
    position: int,
    check: str,
    *,
    passed: bool,
    incomplete: bool = False,
) -> int:
    """Advance sequential publication verification by one check."""
    if not 0 <= position < len(PUB_CHECKS) or PUB_CHECKS[position] != check:
        raise ValueError(f"publication check {check!r} is out of order")
    if not passed:
        return PUB_REFUSED
    if incomplete:
        return PUB_INCOMPLETE
    return position + 1


# ---------------------------------------------------------------------------
# Pure decision functions used by harness_rsi.py and promotion_gate.py
# ---------------------------------------------------------------------------


def merge_rights_classes(sources: Iterable[str]) -> str:
    """Return the most restrictive rights class across all lineage sources."""
    found = set(sources)
    if RIGHTS_CLOSED in found:
        return RIGHTS_CLOSED
    return RIGHTS_OPEN if found == {RIGHTS_OPEN} else RIGHTS_UNVERIFIED


def visible_result(closed: bool, result: str) -> str:
    return result if closed and result in {"PASS", "FAIL"} else "NOT_RUN"


def file_bound(expected: str, actual: str, expected_size: int, actual_size: int) -> bool:
    return expected == actual and expected_size == actual_size


def admit_proposer_splits(splits: Iterable[str]) -> bool:
    """Proposer blinding firewall: admit only train observations."""
    return all(split == "train" for split in splits)


def validate_distinct_policies(incumbent_policy_id: str, candidate_policy_id: str) -> bool:
    """A candidate promotion or comparison must target a policy distinct from incumbent."""
    return (
        bool(incumbent_policy_id)
        and bool(candidate_policy_id)
        and (incumbent_policy_id != candidate_policy_id)
    )


def decide_train_gate(
    *,
    n_pairs: int,
    nonzero_pairs: int,
    min_pairs: int,
    min_nonzero_pairs: int,
    mean_delta: float,
    min_mean_delta: float,
    p_value: float,
    alpha: float,
    candidate_error_rate: float,
    incumbent_error_rate: float,
    max_error_rate: float,
    pack_deltas: Sequence[tuple[str, float]],
    max_pack_regression: float,
    eps: float,
) -> tuple[str, tuple[str, ...]]:
    """Fail-closed paired train gate decision."""
    reasons: list[str] = []
    if n_pairs < min_pairs:
        reasons.append(f"{n_pairs} pairs < {min_pairs}")
    if nonzero_pairs < min_nonzero_pairs:
        reasons.append(f"{nonzero_pairs} nonzero pairs < {min_nonzero_pairs}")
    if reasons:
        return "INSUFFICIENT_DATA", tuple(reasons)
    if candidate_error_rate > max_error_rate:
        reasons.append(f"candidate error rate {candidate_error_rate:.3f}")
    if mean_delta < min_mean_delta:
        reasons.append(f"mean delta {mean_delta:.4f} < {min_mean_delta}")
    if p_value > alpha:
        reasons.append(f"p-value {p_value:.4f} > {alpha:.4f}")
    reasons.extend(
        f"pack {pack} regressed by {-delta:.4f}"
        for pack, delta in pack_deltas
        if delta < -max_pack_regression - eps
    )
    verdict = "REJECT" if reasons else "PROMOTE"
    if verdict == "PROMOTE" and incumbent_error_rate > max_error_rate:
        verdict = "INSUFFICIENT_DATA"
        reasons.append(f"incumbent error rate {incumbent_error_rate:.3f}")
    return verdict, tuple(reasons)


def decide_holdout_gate(
    *,
    incumbent_error_rate: float,
    candidate_error_rate: float,
    max_candidate_error_rate: float,
    pack_deltas: Sequence[float],
    max_holdout_regression: float,
    eps: float,
) -> str:
    """Fail-closed held-out non-regression gate decision."""
    failed = (
        incumbent_error_rate > 0.0
        or candidate_error_rate > max_candidate_error_rate
        or any(delta < -max_holdout_regression - eps for delta in pack_deltas)
    )
    return "FAIL" if failed else "PASS"


def admit_harness_promotion(
    *,
    train_verdict: str,
    holdout_verdict: str | None,
    require_holdout: bool,
    record_incumbent_id: str,
    current_incumbent_id: str,
    candidate_policy_id: str,
    has_pending: bool,
) -> str | None:
    """Return None if harness policy promotion is admitted, else exact refusal message."""
    if train_verdict != "PROMOTE":
        return f"promotion refused: train gate is {train_verdict}"
    if holdout_verdict is None:
        if require_holdout:
            return "promotion refused: holdout gate is required"
    elif holdout_verdict != "PASS":
        return "promotion refused: holdout gate failed"
    if not validate_distinct_policies(record_incumbent_id, candidate_policy_id):
        return "promotion refused: candidate policy matches incumbent"
    if record_incumbent_id != current_incumbent_id:
        return "promotion refused: gate evidence belongs to other policies"
    if has_pending:
        return "promotion refused: an earlier promotion is unfinished"
    return None


def check_recomputed_summary(
    *,
    reported_mean_delta: float | None,
    recomputed_mean_delta: float,
    reported_nonzero: int | None,
    recomputed_nonzero: int,
    reported_p_value: float | None,
    recomputed_p_value: float,
) -> str | None:
    """Verify embedded summary statistics match independently recomputed values."""
    if reported_mean_delta is not None and reported_mean_delta != recomputed_mean_delta:
        return (
            f"comparison mean_delta ({reported_mean_delta}) "
            f"inconsistent with recomputed mean_delta ({recomputed_mean_delta})"
        )
    if reported_nonzero is not None and reported_nonzero != recomputed_nonzero:
        return (
            f"comparison nonzero ({reported_nonzero!r}) "
            f"inconsistent with recomputed nonzero ({recomputed_nonzero})"
        )
    if reported_p_value is not None:
        if not (0.0 <= reported_p_value <= 1.0):
            return f"p_value out of [0, 1]: {reported_p_value}"
        if reported_p_value != recomputed_p_value:
            return (
                f"comparison p_value ({reported_p_value}) "
                f"inconsistent with recomputed p_value ({recomputed_p_value})"
            )
    return None


def decide_promotion_gate(
    *,
    reject_count: int,
    insufficient_count: int,
) -> str:
    """Fail-closed outer promotion gate verdict: REJECT dominates INSUFFICIENT_DATA."""
    if reject_count > 0:
        return "REJECT"
    if insufficient_count > 0:
        return "INSUFFICIENT_DATA"
    return "PROMOTE"


def validate_router_promotion_admission(
    *,
    verdict: str,
    candidate_arm: str,
    candidate_backend_id: str,
    arm_to_backend: Mapping[str, str] | None,
) -> str | None:
    """Verify PROMOTE verdict and exact arm-to-backend binding before router mutation."""
    if verdict != "PROMOTE":
        return f"refusing router promotion: decision verdict must be 'PROMOTE', got {verdict!r}"
    if arm_to_backend is not None:
        if candidate_arm not in arm_to_backend:
            return f"evaluated candidate arm {candidate_arm!r} is not bound in arm_to_backend"
        bound = arm_to_backend[candidate_arm]
        bound_canonical = bound if bound.startswith("oss:") else f"oss:{bound}"
        cand_canonical = (
            candidate_backend_id
            if candidate_backend_id.startswith("oss:")
            else f"oss:{candidate_backend_id}"
        )
        if bound_canonical != cand_canonical:
            return (
                f"arm-to-backend mismatch: arm {candidate_arm!r} is bound to {bound!r}, "
                f"not {candidate_backend_id!r}"
            )
        return None
    if candidate_backend_id not in {candidate_arm, f"oss:{candidate_arm}"}:
        return (
            f"candidate_backend_id {candidate_backend_id!r} is not bound to evaluated "
            f"candidate arm {candidate_arm!r}; supply arm_to_backend mapping or match arm name"
        )
    return None


# ---------------------------------------------------------------------------
# Pure decision functions used by promotion_ledger.py and rollback_guard.py
# ---------------------------------------------------------------------------


def validate_ledger_entry_transition(
    *,
    sequence: int,
    expected_sequence: int,
    parent_digest: str,
    expected_parent: str,
    rights_lane: str,
    green_lane: str,
    kind: str,
    artifact_sha256: str,
    previous_artifact_sha256: str | None,
    current_artifact: str | None,
    returns_to: str | None,
    artifact_by_entry: Mapping[str, str],
    seen_artifacts: Collection[str],
    receipt_artifact: str | None,
    decision_seen: bool,
) -> str | None:
    """Validate one promotion/rollback ledger transition. Returns failure tag or None."""
    if rights_lane != green_lane:
        return "rights"
    if sequence != expected_sequence:
        return "sequence"
    if parent_digest != expected_parent:
        return "parent"
    if current_artifact is not None and previous_artifact_sha256 != current_artifact:
        return "previous_artifact"
    if kind == "rollback":
        target = artifact_by_entry.get(returns_to or "")
        if target != artifact_sha256 or artifact_sha256 == previous_artifact_sha256:
            return "rollback_target"
    elif returns_to is not None:
        return "rollback_target"
    elif artifact_sha256 in seen_artifacts or artifact_sha256 == previous_artifact_sha256:
        return "artifact_reused"
    if receipt_artifact is not None and receipt_artifact != artifact_sha256:
        return "receipt_replayed"
    if decision_seen:
        return "decision_replayed"
    return None


def validate_trusted_head_prefix(
    *,
    entry_count: int,
    trusted_count: int,
    digest_at_trusted: str | None,
    trusted_digest: str,
) -> str | None:
    """Ensure a ledger never shrinks or diverges from a separately stored trusted head."""
    if entry_count < trusted_count:
        return "shorter"
    if digest_at_trusted != trusted_digest:
        return "diverges"
    return None


@dataclass(frozen=True)
class LineageProjection:
    """Pure projection of one ledger entry for rollback baseline selection."""

    loop: str
    sequence: int
    entry_digest: str
    parent_digest: str
    artifact_sha256: str
    previous_artifact_sha256: str | None
    kind: str
    returns_to: str | None
    quarantined: bool
    has_accepted: bool


def select_verified_baseline(
    entries: Sequence[LineageProjection],
) -> tuple[int | None, frozenset[str], str | None]:
    """Validate projected lineage, retire rolled-back artifacts, and pick latest good baseline.

    Returns ``(baseline_index, excluded_artifacts, refusal_reason)``.
    """
    seen: dict[str, str] = {}
    excluded: set[str] = set()
    artifacts: set[str] = set()
    prior: LineageProjection | None = None
    for number, entry in enumerate(entries, 1):
        if (
            entry.sequence != number
            or entry.entry_digest in seen
            or entry.entry_digest == entry.parent_digest
        ):
            return None, frozenset(excluded), "Invalid lineage order or repeated entry."
        if prior and (
            entry.parent_digest != prior.entry_digest
            or entry.previous_artifact_sha256 != prior.artifact_sha256
            or entry.loop != prior.loop
        ):
            return None, frozenset(excluded), "Broken lineage link or loop mismatch."
        if not prior and entry.previous_artifact_sha256:
            artifacts.add(entry.previous_artifact_sha256)
        if entry.kind == "rollback":
            if (
                not prior
                or seen.get(entry.returns_to or "") != entry.artifact_sha256
                or prior.artifact_sha256 == entry.artifact_sha256
            ):
                return None, frozenset(excluded), "Invalid rollback target."
            target = next(
                i for i, item in enumerate(entries) if item.entry_digest == entry.returns_to
            )
            excluded.update(
                item.artifact_sha256
                for item in entries[target + 1 : number - 1]
                if item.artifact_sha256 != entry.artifact_sha256
            )
        elif entry.returns_to is not None or entry.artifact_sha256 in artifacts:
            return None, frozenset(excluded), "Invalid promotion or artifact reuse."
        if entry.quarantined:
            excluded.add(entry.artifact_sha256)
        artifacts.add(entry.artifact_sha256)
        seen[entry.entry_digest] = entry.artifact_sha256
        prior = entry
    if not prior or prior.has_accepted or prior.artifact_sha256 in excluded:
        return (
            None,
            frozenset(excluded),
            "Missing or ineligible active artifact. Request manual review.",
        )
    excluded.add(prior.artifact_sha256)
    for idx in range(len(entries) - 2, -1, -1):
        entry = entries[idx]
        if entry.has_accepted and entry.artifact_sha256 not in excluded:
            return idx, frozenset(excluded), None
    return (
        None,
        frozenset(excluded),
        "No eligible known-good artifact. Freeze promotion and collect a verified baseline for manual review.",
    )


def classify_rollback_look(
    *,
    infra_high: bool,
    dependence_unknown: bool,
    sample_too_small: bool,
    confirmed_signals: Sequence[bool],
    worst_case_conceal: bool,
    significant_not_practical: bool,
    practical_not_significant: bool,
) -> tuple[str, tuple[str, ...]]:
    """Classify one monitoring look into ROLLBACK, WARN, or HOLD with ordered causes."""
    causes: list[str] = []
    if infra_high:
        causes.append("infra_high")
    if dependence_unknown:
        causes.append("dependence_unknown")
    if sample_too_small:
        causes.append("sample_too_small")
    any_confirmed = any(confirmed_signals)
    rollback = not causes and any_confirmed
    if causes and any_confirmed:
        causes.insert(0, "regression_unconfirmed")
    if worst_case_conceal:
        causes.append("infra_could_conceal")
    if significant_not_practical:
        causes.append("significant_not_practical")
    if practical_not_significant:
        causes.append("practical_not_significant")
    if rollback:
        return "ROLLBACK", tuple(causes)
    if causes:
        return "WARN", tuple(causes)
    return "HOLD", ()


def apply_earlier_regression(
    *,
    verdict: str,
    causes: tuple[str, ...],
    has_earlier_regression: bool,
) -> tuple[str, tuple[str, ...]]:
    """Carry forward confirmed earlier regressions so later looks never return HOLD."""
    if not has_earlier_regression:
        return verdict, causes
    updated_causes = ("earlier_regression", *causes)
    if verdict == "ROLLBACK":
        return "ROLLBACK", updated_causes
    return "WARN", updated_causes


# ---------------------------------------------------------------------------
# Quint lifecycle state machine (exact match to srps_harness_rsi_lifecycle.qnt)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PubLane:
    phase: str = "draft"
    kind: str = "none"
    output_mode: str = "none"
    ticket_fields_ok: bool = False
    job_passed: bool = False
    receipt_published: bool = False
    truth_claimed: bool = False
    track: str = "none"
    heldout_status: str = "none"
    fault: str = "none"
    key_overlap: bool = False
    recomp_match: bool = True
    heldout_leak: bool = False
    claims_ok: bool = True
    audit_complete: bool = True
    position: int = 0


@dataclass(frozen=True)
class LedgerItem:
    seq: int
    kind: str
    artifact: int
    prev: int
    returns_to: int
    decision_id: int
    train: str = "PROMOTE"
    holdout: str = "PASS"
    required: bool = True
    matched: bool = True
    evaluated_base: int = -1
    bound: bool = True
    backed: bool = True
    green: bool = True


def _genesis_item() -> LedgerItem:
    return LedgerItem(
        seq=1,
        kind="promotion",
        artifact=0,
        prev=-1,
        returns_to=0,
        decision_id=1,
    )


@dataclass(frozen=True)
class RsiLane:
    incumbent: int = 0
    next_artifact: int = 1
    proposer_saw_heldout: bool = False
    visible_result: str = "NOT_RUN"
    proposer_blocked: bool = False
    gate_refused: bool = False
    ledger: tuple[LedgerItem, ...] = (_genesis_item(),)
    accepted: frozenset[int] = frozenset({1})
    trusted_head_len: int = 1
    next_decision: int = 2
    used_artifacts: frozenset[int] = frozenset({0})
    retired: frozenset[int] = frozenset()
    eval_phase: str = "idle"
    cand_id: int = 0
    cand_incumbent: int = 0
    cand_rights: str = RIGHTS_OPEN
    recomp_ok: bool = True
    train_verdict: str = "none"
    holdout_required: bool = True
    holdout_verdict: str = "none"
    guard_looks: int = 0
    guard_anchored: bool = False
    guard_prefix_ok: bool = False
    guard_evidence_clean: bool = False
    guard_regressed: bool = False
    guard_verdict: str = "none"
    guard_target_artifact: int = -1
    guard_target_seq: int = 0
    earlier_regression: bool = False


@dataclass(frozen=True)
class State:
    p: PubLane = PubLane()
    r: RsiLane = RsiLane()


@dataclass(frozen=True)
class Event:
    lane: str
    name: str
    arg: str = ""
    other: str = ""
    flags: tuple[bool, ...] = ()


def _inject_pub_fault(p: PubLane, fault: str) -> PubLane:
    match fault:
        case "none":
            return replace(p, fault="none")
        case "key_overlap":
            return replace(p, fault="key_overlap", key_overlap=True)
        case "hash_mismatch":
            return replace(p, fault=fault, recomp_match=False)
        case "recomp_mismatch":
            return replace(p, fault="recomp_mismatch", recomp_match=False)
        case "heldout_leak":
            return replace(p, fault="heldout_leak", heldout_leak=True)
        case "bad_claim":
            return replace(p, fault="bad_claim", claims_ok=False)
        case "incomplete_audit":
            return replace(p, fault="incomplete_audit", audit_complete=False)
        case _:
            raise ValueError(f"unknown publication fault: {fault!r}")


def _to_projections(
    ledger: Sequence[LedgerItem], retired: Collection[int], accepted: Collection[int]
) -> list[LineageProjection]:
    out: list[LineageProjection] = []
    for idx, item in enumerate(ledger):
        parent = f"entry-{ledger[idx - 1].seq}" if idx > 0 else "genesis"
        prev_art = f"art-{item.prev}" if item.prev >= 0 else None
        ret_to = f"entry-{item.returns_to}" if item.returns_to > 0 else None
        out.append(
            LineageProjection(
                loop="loop1_policy",
                sequence=item.seq,
                entry_digest=f"entry-{item.seq}",
                parent_digest=parent,
                artifact_sha256=f"art-{item.artifact}",
                previous_artifact_sha256=prev_art,
                kind=item.kind,
                returns_to=ret_to,
                quarantined=item.artifact in retired,
                has_accepted=item.seq in accepted,
            )
        )
    return out


def _select_model_baseline(r: RsiLane) -> tuple[int, int]:
    """Select latest verified, unretired baseline via the shared core reducer."""
    idx, _, err = select_verified_baseline(_to_projections(r.ledger, r.retired, r.accepted))
    if err is not None or idx is None:
        return -1, 0
    item = r.ledger[idx]
    return item.artifact, item.seq


def _reset_candidate(r: RsiLane, *, phase: str = "idle") -> RsiLane:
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


def _reset_guard(r: RsiLane, *, phase: str = "idle") -> RsiLane:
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


class Lifecycle:
    """In-memory transition relation matching ``specs/quint/srps_harness_rsi_lifecycle.qnt``."""

    def initial(self) -> State:
        return State()

    def project(self, state: State) -> Snapshot:
        r_dict: dict[str, object] = asdict(state.r)
        r_dict["ledger"] = [asdict(item) for item in state.r.ledger]
        r_dict["used_artifacts"] = {"#set": sorted(state.r.used_artifacts)}
        r_dict["accepted"] = {"#set": sorted(state.r.accepted)}
        r_dict["retired"] = {"#set": sorted(state.r.retired)}
        return {"p": asdict(state.p), "r": r_dict}

    def actions(self, state: State) -> Iterator[Event]:
        yield from self.pub_actions(state.p)
        yield from self.rsi_actions(state.r)

    def step(self, state: State, action: Event) -> State:
        if action.lane == "p":
            return replace(state, p=self.pub_step(state.p, action))
        return replace(state, r=self.rsi_step(state.r, action))

    # -- Publication lane -------------------------------------------------

    def pub_actions(self, p: PubLane) -> Iterator[Event]:
        match p.phase:
            case "draft":
                for scenario in ("research_ok", "scrape_ok", "mode_mismatch", "bad_fields"):
                    yield Event("p", "lint_ticket", scenario)
            case "ticket_ok":
                for scenario in (
                    "pass_ok",
                    "fail_ok",
                    "fail_published",
                    "incomplete_pass",
                    "truth_claimed",
                ):
                    yield Event("p", "issue_receipt", scenario)
            case "receipt_ok":
                if p.job_passed:
                    for track in ("executable", "empirical"):
                        for heldout in ("sealed", "public"):
                            yield Event("p", "build_bundle", track, heldout)
                else:
                    yield Event("p", "rest")
            case "bundled":
                for fault in PUB_FAULTS:
                    yield Event("p", "begin_verify", fault)
            case "checking":
                yield Event("p", "check_step")
            case _:
                yield Event("p", "rest")

    def pub_step(self, p: PubLane, action: Event) -> PubLane:
        match action.name:
            case "lint_ticket":
                scenario = action.arg
                kind = "scrape" if scenario == "scrape_ok" else "research"
                mode = (
                    "structured_records"
                    if scenario in {"scrape_ok", "mode_mismatch"}
                    else "markdown_brief"
                )
                fields_ok = scenario != "bad_fields"
                errors = lint_research_ticket_rules(
                    kind=kind,
                    output_mode=mode,
                    has_urls=fields_ok,
                    all_urls_valid=fields_ok,
                    all_domains_valid=True,
                    unique_starts=1,
                    max_fetches=1,
                    min_verified_citations=1 if (kind == "research" and fields_ok) else None,
                    required_fields=("field_a",) if (kind == "scrape" and fields_ok) else None,
                    min_records=1 if (kind == "scrape" and fields_ok) else None,
                )
                return replace(
                    p,
                    phase="ticket_ok" if not errors else "refused",
                    kind=kind,
                    output_mode=mode,
                    ticket_fields_ok=fields_ok,
                )
            case "issue_receipt":
                scenario = action.arg
                passed = scenario in {"pass_ok", "incomplete_pass", "truth_claimed"}
                published = scenario in {"pass_ok", "fail_published", "truth_claimed"}
                evidence_ok = scenario != "incomplete_pass"
                truth_claimed = scenario == "truth_claimed"
                expected_schema = "passed" if p.kind == "scrape" else "not_checked"
                err = validate_research_receipt_outcome(
                    kind=p.kind,
                    passed=passed,
                    has_error=not passed,
                    has_artifact=published,
                    has_head_chain=evidence_ok,
                    fetches=1 if evidence_ok else 0,
                    quote_attested=1 if evidence_ok else 0,
                    claim_truth_checked=truth_claimed,
                    citation_verdict="QUOTE_ATTESTED_ONLY" if evidence_ok else "failed",
                    schema_verdict=expected_schema if evidence_ok else "failed",
                    has_followups=published and not passed,
                )
                if err is not None:
                    return replace(
                        p,
                        phase="refused",
                        job_passed=False,
                        receipt_published=False,
                        truth_claimed=False,
                    )
                return replace(
                    p,
                    phase="receipt_ok",
                    job_passed=passed,
                    receipt_published=published,
                    truth_claimed=truth_claimed,
                )
            case "build_bundle":
                track, heldout = action.arg, action.other
                return replace(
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
            case "begin_verify":
                mutated = _inject_pub_fault(p, action.arg)
                return replace(mutated, phase="checking", position=0)
            case "check_step":
                check = PUB_CHECKS[p.position]
                passed, incomplete = self._pub_check_evidence(p, check)
                nxt = advance_publication_check(
                    p.position, check, passed=passed, incomplete=incomplete
                )
                if nxt == PUB_REFUSED:
                    return replace(p, phase="refused")
                if nxt == PUB_INCOMPLETE:
                    return replace(p, phase="incomplete")
                if nxt == len(PUB_CHECKS):
                    return replace(p, phase="valid", position=nxt)
                return replace(p, position=nxt)
            case _:
                return p

    def _pub_check_evidence(self, p: PubLane, check: str) -> tuple[bool, bool]:
        match check:
            case "key_separation":
                pub_keys = ("pub-key",)
                wit_keys = ("pub-key",) if p.key_overlap else ("wit-key",)
                return keys_disjoint(pub_keys, wit_keys), False
            case "recomputation":
                status = baseline_recomputation_status(
                    has_lock=True,
                    lock_baseline=1.0,
                    patch_is_empty=False,
                    has_baseline_receipt=True,
                    baseline_passed=True,
                    baseline_metric=5.0 if p.fault == "recomp_mismatch" else 1.0,
                    noise_floor=0.1,
                )
                return status == "ok" and file_bound(
                    "locked", "other" if p.fault == "hash_mismatch" else "locked", 1, 1
                ), False
            case "heldout_blinding":
                issues = heldout_blinding_issues(
                    status=p.heldout_status,
                    sealed_runs=1 if p.heldout_status == "sealed" else 0,
                    has_split_digest=p.heldout_status == "sealed",
                    all_surfaces_present=True,
                    searchable_items_ok=True,
                    leak_detected=p.heldout_leak,
                    has_sealed_metadata=p.heldout_leak and p.heldout_status != "sealed",
                )
                return "HELDOUT_LEAK" not in issues, False
            case "claims_and_slop":
                err = verify_supported_claim_rules(
                    status="supported",
                    track_kind=p.track,
                    has_support=p.claims_ok,
                    has_failed_support=False,
                    unaddressed_contradictions=False,
                    has_receipts=p.claims_ok,
                    all_receipts_eligible=p.claims_ok,
                )
                return err is None, False
            case "completeness":
                codes: list[str] = []
                if not p.audit_complete or p.track == "empirical":
                    codes.append("CHECK_NOT_RUN")
                verdict = classify_srps_verdict(codes, ("CHECK_NOT_RUN",))
                return verdict != "REFUSED", verdict == "INCOMPLETE"
            case _:
                raise ValueError(f"unknown publication check: {check!r}")

    # -- Harness RSI outer-loop lane --------------------------------------

    def rsi_actions(self, r: RsiLane) -> Iterator[Event]:
        match r.eval_phase:
            case "idle":
                if len(r.ledger) < MAX_LEDGER_ENTRIES_MODEL and r.next_artifact <= 2:
                    yield Event("r", "propose", "held_out", RIGHTS_OPEN, (True,))
                    for rights in (RIGHTS_OPEN, RIGHTS_CLOSED):
                        for req_holdout in (False, True):
                            yield Event("r", "propose", "train", rights, (req_holdout,))
                else:
                    yield Event("r", "rest")
            case "proposed":
                for mode in ("insufficient", "recomp_mismatch", "reject", "promote"):
                    yield Event("r", "eval_train", mode)
            case "train_checked":
                yield Event("r", "peek")
                for mode in ("skip", "pass", "fail"):
                    yield Event("r", "eval_holdout", mode)
            case "holdout_checked":
                for arm_bound, backup_ok in ((True, True), (False, True), (True, False)):
                    yield Event("r", "promote", flags=(arm_bound, backup_ok))
                yield Event("r", "promote", "stale", flags=(True, True))
                if r.incumbent != 0:
                    yield Event("r", "promote", "reuse", flags=(True, True))
            case "monitoring":
                if r.guard_looks < MAX_ROLLBACK_LOOKS_MODEL and r.guard_verdict != "ROLLBACK":
                    for scenario in (
                        "unanchored",
                        "bad_prefix",
                        "clean_hold",
                        "minor_warn",
                        "unconfirmed_regression",
                        "clean_rollback",
                    ):
                        yield Event("r", "monitor_look", scenario)
                if r.guard_verdict == "HOLD":
                    yield Event("r", "accept_baseline")
                if r.guard_verdict == "ROLLBACK" and len(r.ledger) < MAX_LEDGER_ENTRIES_MODEL:
                    yield Event("r", "execute_rollback")
                if r.guard_verdict == "WARN" and r.guard_looks == MAX_ROLLBACK_LOOKS_MODEL:
                    yield Event("r", "close_warn")
                if (
                    r.guard_verdict == "ROLLBACK" and len(r.ledger) >= MAX_LEDGER_ENTRIES_MODEL
                ) or (
                    r.guard_looks == MAX_ROLLBACK_LOOKS_MODEL
                    and r.guard_verdict not in {"HOLD", "WARN", "ROLLBACK"}
                ):
                    yield Event("r", "rest")
            case _:
                yield Event("r", "rest")

    def rsi_step(self, r: RsiLane, action: Event) -> RsiLane:
        match action.name:
            case "propose":
                split, rights_in = action.arg, action.other
                req_holdout = action.flags[0]
                if not admit_proposer_splits((split,)):
                    return replace(r, proposer_blocked=True)
                merged = merge_rights_classes((rights_in, RIGHTS_OPEN))
                return replace(
                    r,
                    eval_phase="proposed",
                    proposer_saw_heldout=split != "train",
                    cand_id=r.next_artifact,
                    cand_incumbent=r.incumbent,
                    cand_rights=merged,
                    recomp_ok=True,
                    train_verdict="none",
                    holdout_required=req_holdout,
                    holdout_verdict="none",
                )
            case "eval_train":
                mode = action.arg
                recomp_err = check_recomputed_summary(
                    reported_mean_delta=0.5,
                    recomputed_mean_delta=0.5,
                    reported_nonzero=8,
                    recomputed_nonzero=8,
                    reported_p_value=0.01 if mode != "recomp_mismatch" else 0.5,
                    recomputed_p_value=0.01,
                )
                if recomp_err is not None:
                    return replace(
                        r,
                        eval_phase="train_checked",
                        recomp_ok=False,
                        train_verdict="REJECT",
                    )
                good_metrics = mode in {"promote", "recomp_mismatch"}
                verdict, _ = decide_train_gate(
                    n_pairs=4 if mode == "insufficient" else 8,
                    nonzero_pairs=4 if mode == "insufficient" else 8,
                    min_pairs=8,
                    min_nonzero_pairs=4,
                    mean_delta=0.5 if good_metrics else 0.01,
                    min_mean_delta=0.03,
                    p_value=0.01 if good_metrics else 0.4,
                    alpha=0.05,
                    candidate_error_rate=0.0,
                    incumbent_error_rate=0.0,
                    max_error_rate=0.10,
                    pack_deltas=(("pack", 0.5 if good_metrics else -0.2),),
                    max_pack_regression=0.01,
                    eps=1e-12,
                )
                return replace(
                    r,
                    eval_phase="train_checked",
                    recomp_ok=mode != "recomp_mismatch",
                    train_verdict=verdict,
                )
            case "peek":
                return replace(r, visible_result=visible_result(False, "PASS"))
            case "eval_holdout":
                mode = action.arg
                if mode == "skip":
                    return replace(r, eval_phase="holdout_checked", holdout_verdict="none")
                verdict = decide_holdout_gate(
                    incumbent_error_rate=0.0,
                    candidate_error_rate=0.0,
                    max_candidate_error_rate=0.10,
                    pack_deltas=(0.1,) if mode == "pass" else (-0.1,),
                    max_holdout_regression=0.0,
                    eps=1e-12,
                )
                return replace(
                    r,
                    eval_phase="holdout_checked",
                    holdout_verdict=verdict,
                    visible_result=visible_result(True, verdict),
                )
            case "promote":
                arm_bound, backup_ok = action.flags
                evaluated_base = -1 if action.arg == "stale" else r.cand_incumbent
                candidate = 0 if action.arg == "reuse" else r.cand_id
                holdout_v = None if r.holdout_verdict == "none" else r.holdout_verdict
                harness_err = admit_harness_promotion(
                    train_verdict=r.train_verdict,
                    holdout_verdict=holdout_v,
                    require_holdout=r.holdout_required,
                    record_incumbent_id=f"art-{evaluated_base}",
                    current_incumbent_id=f"art-{r.incumbent}",
                    candidate_policy_id=f"art-{candidate}",
                    has_pending=False,
                )
                gate_verdict = decide_promotion_gate(
                    reject_count=int(harness_err is not None or not backup_ok),
                    insufficient_count=0,
                )
                router_err = validate_router_promotion_admission(
                    verdict=gate_verdict,
                    candidate_arm=f"art-{candidate}",
                    candidate_backend_id=f"oss:art-{candidate}" if arm_bound else "oss:other",
                    arm_to_backend=None,
                )
                ledger_err = validate_ledger_entry_transition(
                    sequence=len(r.ledger) + 1,
                    expected_sequence=len(r.ledger) + 1,
                    parent_digest=f"entry-{r.ledger[-1].seq}",
                    expected_parent=f"entry-{r.ledger[-1].seq}",
                    rights_lane="green" if r.cand_rights == RIGHTS_OPEN else "quarantined",
                    green_lane="green",
                    kind="promotion",
                    artifact_sha256=f"art-{candidate}",
                    previous_artifact_sha256=f"art-{r.incumbent}",
                    current_artifact=f"art-{r.ledger[-1].artifact}",
                    returns_to=None,
                    artifact_by_entry={
                        f"entry-{item.seq}": f"art-{item.artifact}" for item in r.ledger
                    },
                    seen_artifacts={f"art-{art}" for art in r.used_artifacts},
                    receipt_artifact=None,
                    decision_seen=False,
                )
                if harness_err is not None or router_err is not None or ledger_err is not None:
                    return replace(_reset_candidate(r, phase="idle"), gate_refused=True)
                new_item = LedgerItem(
                    seq=len(r.ledger) + 1,
                    kind="promotion",
                    artifact=candidate,
                    prev=r.incumbent,
                    returns_to=0,
                    decision_id=r.next_decision,
                    train=r.train_verdict,
                    holdout=r.holdout_verdict,
                    required=r.holdout_required,
                    matched=r.recomp_ok,
                    evaluated_base=evaluated_base,
                    bound=arm_bound,
                    backed=backup_ok,
                    green=r.cand_rights == RIGHTS_OPEN,
                )
                new_ledger = (*r.ledger, new_item)
                promoted = replace(
                    _reset_candidate(r, phase="monitoring"),
                    incumbent=candidate,
                    next_artifact=candidate + 1,
                    ledger=new_ledger,
                    trusted_head_len=len(new_ledger),
                    next_decision=r.next_decision + 1,
                    used_artifacts=r.used_artifacts | {candidate},
                )
                return _reset_guard(promoted, phase="monitoring")
            case "monitor_look":
                scenario = action.arg
                anchored = scenario != "unanchored"
                prefix_ok = scenario != "bad_prefix"
                base_art, base_seq = _select_model_baseline(r)
                if not anchored or not prefix_ok or base_art < 0:
                    return replace(
                        r,
                        guard_anchored=anchored,
                        guard_prefix_ok=prefix_ok,
                        guard_evidence_clean=False,
                        guard_regressed=False,
                        guard_verdict="REFUSED",
                        guard_target_artifact=-1,
                        guard_target_seq=0,
                    )
                evidence_clean = scenario != "unconfirmed_regression"
                regressed = scenario in {"clean_rollback", "unconfirmed_regression"}
                minor = scenario == "minor_warn"
                look_verdict, causes = classify_rollback_look(
                    infra_high=not evidence_clean,
                    dependence_unknown=False,
                    sample_too_small=False,
                    confirmed_signals=(regressed,),
                    worst_case_conceal=minor,
                    significant_not_practical=False,
                    practical_not_significant=False,
                )
                final_verdict, _ = apply_earlier_regression(
                    verdict=look_verdict,
                    causes=causes,
                    has_earlier_regression=r.earlier_regression,
                )
                return replace(
                    r,
                    guard_looks=r.guard_looks + 1,
                    guard_anchored=True,
                    guard_prefix_ok=True,
                    guard_evidence_clean=evidence_clean,
                    guard_regressed=regressed,
                    guard_verdict=final_verdict,
                    guard_target_artifact=base_art if final_verdict == "ROLLBACK" else -1,
                    guard_target_seq=base_seq if final_verdict == "ROLLBACK" else 0,
                    earlier_regression=r.earlier_regression or regressed,
                )
            case "accept_baseline":
                return _reset_guard(replace(r, accepted=r.accepted | {len(r.ledger)}), phase="idle")
            case "execute_rollback":
                target_art = r.guard_target_artifact
                target_seq = r.guard_target_seq
                ledger_err = validate_ledger_entry_transition(
                    sequence=len(r.ledger) + 1,
                    expected_sequence=len(r.ledger) + 1,
                    parent_digest=f"entry-{r.ledger[-1].seq}",
                    expected_parent=f"entry-{r.ledger[-1].seq}",
                    rights_lane="green",
                    green_lane="green",
                    kind="rollback",
                    artifact_sha256=f"art-{target_art}",
                    previous_artifact_sha256=f"art-{r.incumbent}",
                    current_artifact=f"art-{r.ledger[-1].artifact}",
                    returns_to=f"entry-{target_seq}",
                    artifact_by_entry={
                        f"entry-{item.seq}": f"art-{item.artifact}" for item in r.ledger
                    },
                    seen_artifacts={f"art-{art}" for art in r.used_artifacts},
                    receipt_artifact=f"art-{target_art}",
                    decision_seen=False,
                )
                if ledger_err is not None:
                    return _reset_guard(r, phase="idle")
                newly_retired = frozenset(
                    item.artifact for item in r.ledger[target_seq:] if item.artifact != target_art
                )
                rb_item = LedgerItem(
                    evaluated_base=r.incumbent,
                    seq=len(r.ledger) + 1,
                    kind="rollback",
                    artifact=target_art,
                    prev=r.incumbent,
                    returns_to=target_seq,
                    decision_id=r.next_decision,
                )
                new_ledger = (*r.ledger, rb_item)
                rolled = replace(
                    r,
                    incumbent=target_art,
                    ledger=new_ledger,
                    trusted_head_len=len(new_ledger),
                    next_decision=r.next_decision + 1,
                    retired=r.retired | newly_retired,
                )
                return _reset_guard(rolled, phase="idle")
            case "close_warn":
                return _reset_guard(r, phase="idle")
            case _:
                return r


class InvariantViolation(AssertionError):
    """Raised with the exact named invariant broken by a state or mutant."""

    def __init__(self, invariant: str, detail: str = "") -> None:
        super().__init__(f"{invariant}: {detail}" if detail else invariant)
        self.invariant = invariant


# ---------------------------------------------------------------------------
# Independent transcription of Quint invariants and transition relations
# ---------------------------------------------------------------------------


def _ticket_valid(kind: str, mode: str, fields_ok: bool) -> bool:
    return fields_ok and (
        (kind == "research" and mode == "markdown_brief")
        or (kind == "scrape" and mode == "structured_records")
    )


def check_pub_invariants(p: PubLane) -> None:
    past_ticket = p.phase in {
        "ticket_ok",
        "receipt_ok",
        "bundled",
        "checking",
        "valid",
        "incomplete",
    }
    if past_ticket and not _ticket_valid(p.kind, p.output_mode, p.ticket_fields_ok):
        raise InvariantViolation("inv_ticket_mode_valid", repr(p))
    if (not p.job_passed and p.receipt_published) or p.truth_claimed:
        raise InvariantViolation("inv_failed_research_no_publish", repr(p))
    if p.phase == "valid":
        if p.key_overlap:
            raise InvariantViolation("inv_publisher_witness_disjoint", repr(p))
        if not p.recomp_match:
            raise InvariantViolation("inv_publication_recomputation_bound", repr(p))
        if p.heldout_leak:
            raise InvariantViolation("inv_heldout_unleaked", repr(p))
        if not p.claims_ok:
            raise InvariantViolation("inv_claims_supported", repr(p))
        if not p.audit_complete or p.track != "executable":
            raise InvariantViolation("inv_incomplete_never_valid", repr(p))


def check_rsi_invariants(r: RsiLane) -> None:
    if r.proposer_saw_heldout or (
        r.visible_result != "NOT_RUN"
        and not (
            r.eval_phase == "holdout_checked"
            and r.visible_result == r.holdout_verdict
            and r.visible_result in {"PASS", "FAIL"}
        )
    ):
        raise InvariantViolation("inv_proposer_blinded", repr(r))
    for item in r.ledger:
        if item.kind == "promotion" and not (
            item.train == "PROMOTE"
            and item.matched
            and item.evaluated_base == item.prev
            and (item.holdout == "PASS" or (not item.required and item.holdout == "none"))
            and item.bound
            and item.backed
            and item.green
        ):
            raise InvariantViolation("inv_promotion_fail_closed", repr(item))
    if len(r.ledger) < r.trusted_head_len:
        raise InvariantViolation("inv_ledger_monotonic_chain", "truncated below trusted head")
    seen_decisions: set[int] = set()
    for i, item in enumerate(r.ledger):
        if item.seq != i + 1:
            raise InvariantViolation("inv_ledger_monotonic_chain", f"bad seq at {i}")
        if i > 0 and item.prev != r.ledger[i - 1].artifact:
            raise InvariantViolation("inv_ledger_monotonic_chain", f"prev mismatch at {i}")
        if item.decision_id in seen_decisions:
            raise InvariantViolation("inv_ledger_monotonic_chain", f"dup decision at {i}")
        seen_decisions.add(item.decision_id)
        if item.kind == "promotion" and any(
            r.ledger[k].artifact == item.artifact for k in range(i)
        ):
            raise InvariantViolation("inv_ledger_monotonic_chain", f"artifact reused at {i}")
    for i, item in enumerate(r.ledger):
        if item.kind == "rollback":
            if not (1 <= item.returns_to <= i):
                raise InvariantViolation("inv_rollback_target_verified", f"bad returns_to at {i}")
            target = r.ledger[item.returns_to - 1]
            if (
                target.artifact != item.artifact
                or target.seq not in r.accepted
                or item.artifact == item.prev
            ):
                raise InvariantViolation("inv_rollback_target_verified", repr(item))
    if r.guard_verdict == "ROLLBACK" and r.guard_target_artifact not in r.retired:
        latest = next(
            (
                row
                for row in reversed(r.ledger[:-1])
                if row.seq in r.accepted
                and row.artifact not in r.retired
                and row.artifact != r.incumbent
            ),
            None,
        )
        if latest is None or (latest.seq, latest.artifact) != (
            r.guard_target_seq,
            r.guard_target_artifact,
        ):
            raise InvariantViolation("inv_rollback_target_verified")
    if r.guard_verdict == "ROLLBACK" and not (
        r.guard_anchored
        and r.guard_prefix_ok
        and r.guard_looks >= 1
        and r.guard_evidence_clean
        and r.guard_regressed
        and r.guard_target_artifact >= 0
        and r.guard_target_artifact != r.incumbent
    ):
        raise InvariantViolation("inv_rollback_guard_anchored", repr(r))
    if r.earlier_regression and r.guard_verdict == "HOLD":
        raise InvariantViolation("inv_earlier_regression_sticky", repr(r))
    if r.guard_target_artifact in r.retired or any(
        item.kind == "rollback" and item.artifact in r.retired for item in r.ledger
    ):
        raise InvariantViolation("inv_retired_artifacts_excluded", repr(r))
