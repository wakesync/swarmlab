"""Loss-curve ingestor: honest evidence, honest cost, bounded input and ordered decisions."""

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
)
from swarmlab.telemetry import loss_curve_inbox as inbox_module
from swarmlab.telemetry import loss_curve_ingestor as m
from swarmlab.telemetry.loss_curve_inbox import (
    CostAxis,
    DecisionCategory,
    DecisionInbox,
    DecisionItem,
    DecisionStatus,
    Outcome,
    RunKind,
    decision_receipt,
)
from witness_signing import WITNESS_KEY, seal, sign_receipt

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
HOUR = timedelta(hours=1)
TOO_EARLY = "0001-01-01T00:00:00+01:00"  # Before the year 1 in UTC.
HIDDEN = ["a\x00b", "a\nb", "a\u202eb", "a\u200bb", "a\u2028b", "a\u2014b"]
METRIC = {
    "name": "Validation loss",
    "unit": "nats",
    "direction": "minimize",
    "baseline": 10.0,
    "target": 0.0,
}
USD = CostAxis.USD


def row(name: str, score: float | None = None, /, **changes: Any) -> dict[str, Any]:
    """A self-reported attempt: an E2 pass with a score, or a failure without one."""
    fields: dict[str, Any] = {
        "point_id": name,
        "arm_id": "full",
        "run_kind": "repeat",
        "metric": METRIC,
        "verdict": "fail" if score is None else "pass",
        "usd": 1.0,
    }
    if score is not None:
        fields |= {"score": score, "evidence_level": 2, "receipt_id": f"receipt-{name}"}
    return {**fields, **changes}


def jsonl(*rows: Any) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def build(*rows: dict[str, Any], **options: Any) -> Any:
    return m.build_series(m.parse_episodes(jsonl(*rows)), **options)


def problem() -> ProblemSpec:
    return ProblemSpec(
        problem_id="problem-a",
        title="Problem",
        description="A problem.",
        repo_url="https://example.com/repo",
        base_sha="0" * 40,
        verifier=VerifierSpec(
            command=("true",), metric_key="loss", direction=MetricDirection.MINIMIZE
        ),
    )


def attempt(name: str) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id="problem-a",
        base_sha="0" * 40,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="test"),
        hypothesis=name,
        patch_diff=f"patch {name}",
        created_at=NOW,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def receipt(name: str = "a", **changes: Any) -> VerificationReceipt:
    """An unsigned E2 pass from a local process."""
    fields: dict[str, Any] = {
        "receipt_id": "0" * 64,
        "attempt_id": attempt(name).attempt_id,
        "problem_id": "problem-a",
        "verdict": Verdict.PASS,
        "metric_value": 3.0,
        "evidence_level": EvidenceLevel.LIMITED,
        "sandbox_kind": SandboxKind.LOCAL_PROCESS,
        "security_acceptance": False,
        "allow_unsandboxed_reason": "unit test",
        "stdout_sha256": "0" * 64,
        "stderr_sha256": "0" * 64,
        "duration_seconds": 1.0,
        "environment_digest": "0" * 64,
        "replayed_from_base_sha": "0" * 40,
        "verified_at": NOW,
    }
    return seal(VerificationReceipt(**{**fields, **changes}))


ACCEPTED: dict[str, Any] = {
    "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
    "security_acceptance": True,
    "allow_unsandboxed_reason": None,
}


def oracle(name: str = "a", **changes: Any) -> VerificationReceipt:
    """A signed E4 pass from an accepted jail."""
    fields: dict[str, Any] = {**ACCEPTED, "evidence_level": EvidenceLevel.VERIFIED_ORACLE}
    return sign_receipt(receipt(name, **{**fields, **changes}), problem(), attempt(name))


def named(proof: VerificationReceipt, **changes: Any) -> dict[str, Any]:
    """The smallest row that names ``proof``."""
    fields: dict[str, Any] = {
        "verdict": proof.verdict.value,
        "receipt_id": proof.receipt_id,
    }
    return row(proof.attempt_id, None, **{**fields, **changes})


def dump(*proofs: VerificationReceipt) -> bytes:
    return "".join(proof.model_dump_json() + "\n" for proof in proofs).encode()


def item(name: str, **changes: Any) -> DecisionItem:
    fields: dict[str, Any] = {
        "item_id": name,
        "category": DecisionCategory.SPEC_TRADEOFF,
        "urgency": 2,
        "title": f"Decide {name}",
        "recommendation": "Accept the weaker bound.",
        "impact": "Unblocks two lanes.",
        "cost_usd_micros": 0,
        "created_at": NOW,
    }
    return DecisionItem(**{**fields, **changes})


def applied(
    inbox: DecisionInbox, name: str, status: DecisionStatus, at: datetime
) -> dict[str, Any]:
    shown = next(i for i in inbox.items if i.item_id == name)
    return {"at": at.isoformat(), "receipt": json.loads(decision_receipt(shown, status))}


# Costs and curves ----------------------------------------------------------


def test_costs_add_up_and_failures_count() -> None:
    (series,) = build(
        row("a", 8.0, usd=1.0, tokens=10),
        row("b", None, usd=2.5, tokens=5),
        row("c", 4.0, usd=0.5, tokens=0),
    )
    assert [p.usd for p in series.points] == [1.0, 3.5, 4.0]
    assert [p.tokens for p in series.points] == [10, 15, 15]
    assert series.outcomes() == (Outcome.ADVANCE, Outcome.FAILED, Outcome.ADVANCE)
    assert series.cost_per_verified_point(USD) == 2.0


def test_a_recorded_zero_is_not_an_unmetered_cost() -> None:
    (series,) = build(row("a", 8.0, usd=0.0, wall_s=None), row("b", usd=0.0))
    assert series.total_cost(USD) == 0.0
    assert series.total_cost(CostAxis.WALL_S) is None
    assert series.total_cost(CostAxis.TOKENS) is None
    for gap in ({"usd": None, "tokens": 1}, {"tokens": 1}):
        with pytest.raises(m.IngestError, match="metered for only part"):
            build(row("a", 8.0), row("b", **gap))
    with pytest.raises(m.IngestError, match="no cost"):
        build(row("a", 8.0, usd=None))


@given(
    st.lists(
        st.floats(min_value=0, max_value=1e9).filter(lambda x: x == 0 or x >= 1e-9),
        min_size=1,
        max_size=30,
    )
)
def test_cumulative_cost_is_exact_and_never_falls(costs: list[float]) -> None:
    (series,) = build(*(row(f"p{i}", usd=cost) for i, cost in enumerate(costs)))
    totals = [p.usd for p in series.points]
    assert totals == sorted(totals)
    assert totals[-1] == math.fsum(costs)


def test_series_are_split_by_kind_arm_and_model() -> None:
    series = build(
        row("a", 8.0),
        row("b", 7.0, run_kind="transfer"),
        row("c", 6.0, arm_id="no-memory"),
        row("d", 5.0, model_version="org/model b"),
        row("e", 4.0),
    )
    assert [(s.run_kind, *s.arm) for s in series] == [
        (RunKind.REPEAT_TASK, "full", "unspecified"),
        (RunKind.TRANSFER, "full", "unspecified"),
        (RunKind.REPEAT_TASK, "no-memory", "unspecified"),
        (RunKind.REPEAT_TASK, "full", "org/model b"),
    ]
    assert [p.point_id for p in series[0].points] == ["a", "e"]
    assert len({s.series_id for s in series}) == 4


def test_repeat_and_transfer_cannot_be_mixed() -> None:
    with pytest.raises(m.IngestError, match="both repeat and transfer"):
        build(row("a", problem_id="p"), row("b", problem_id="p", run_kind="transfer"))
    with pytest.raises(m.IngestError, match="more than one problem"):
        build(row("a", problem_id="p"), row("b", problem_id="q"))
    moved = [row(n, problem_id=n, run_kind="transfer") for n in ("p", "q")]
    assert len(build(*moved)[0].points) == 2


def test_metrics_cannot_be_mixed() -> None:
    up = METRIC | {"direction": "maximize", "baseline": 0.0, "target": 1.0}
    with pytest.raises(m.IngestError, match="mix metric directions"):
        build(row("a"), row("b", metric=up))
    with pytest.raises(m.IngestError, match="mix metrics"):
        build(row("a"), row("b", arm_id="x", metric=METRIC | {"target": 1.0}))
    assert len(build(row("a"), row("b", run_kind="transfer", metric=up))) == 2


def test_duplicates_and_time_travel_are_refused() -> None:
    with pytest.raises(m.IngestError, match="episode 2: duplicate point_id"):
        build(row("a"), row("a", arm_id="other", run_kind="transfer"))
    with pytest.raises(m.IngestError, match="goes back"):
        build(
            row("a", recorded_at=NOW.isoformat()),
            row("b", recorded_at=(NOW - HOUR).isoformat()),
        )


# Self-reported evidence ----------------------------------------------------


@pytest.mark.parametrize("level", [3, 4])
def test_strong_evidence_needs_the_receipt_itself(level: int) -> None:
    for accepted in (True, False):
        with pytest.raises(m.IngestError, match="needs its Witness receipt"):
            build(row("a", 5.0, evidence_level=level, security_acceptance=accepted))
    with pytest.raises(m.IngestError, match="needs its Witness receipt"):
        build(row("a", 5.0, security_acceptance=True))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"evidence_level": 0}, "above E0"),
        ({"evidence_level": None}, "above E0"),
        ({"receipt_id": None}, "score and a receipt"),
        ({"score": None}, "score and a receipt"),
        ({"verdict": "fail"}, "only a pass"),
        ({"verdict": "timeout", "score": None}, "did not pass"),
    ],
)
def test_inconsistent_claims_are_refused(changes: dict[str, Any], reason: str) -> None:
    with pytest.raises(m.IngestError, match=reason):
        build(row("a", 5.0, **changes))


def test_self_reported_rows_cannot_share_a_receipt() -> None:
    first = row("a", 5.0, receipt_id="shared")
    for second in (
        row("b", 4.0, receipt_id="shared"),
        row("b", receipt_id="shared"),
        row("b", 4.0, receipt_id="shared", arm_id="other", run_kind="transfer"),
    ):
        with pytest.raises(m.IngestError, match="episode 2: its receipt is already used"):
            build(first, second)
    assert build(row("a"), row("b"))  # Rows without a receipt do not clash.


# Witness receipts ----------------------------------------------------------


def test_a_receipt_decides_score_and_evidence() -> None:
    weak, failed = receipt("a"), receipt("b", verdict=Verdict.FAIL, evidence_level=0)
    strong = oracle("c", metric_value=2.0)
    proofs = m.parse_receipts(dump(weak, failed, strong))
    (series,) = build(*(named(p) for p in (weak, failed, strong)), receipts=proofs)
    assert [p.score for p in series.points] == [3.0, None, 2.0]
    assert [int(p.evidence_level) for p in series.points] == [2, 0, 4]
    assert [p.security_acceptance for p in series.points] == [False, False, True]
    assert [p.usd for p in series.points] == [1.0, 2.0, 3.0]
    assert series.best_verified_oracle() == 2.0


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"score": 1.0}, "score"),
        ({"evidence_level": 4}, "evidence_level"),
        ({"security_acceptance": True}, "security_acceptance"),
        ({"problem_id": "other"}, "problem_id"),
        ({"point_id": "other"}, "point_id"),
        ({"verdict": "fail"}, "verdict"),
    ],
)
def test_a_row_cannot_contradict_its_receipt(changes: dict[str, Any], field: str) -> None:
    proof = receipt()
    with pytest.raises(m.IngestError, match=f"{field} disagrees"):
        build(named(proof, **changes), receipts=(proof,))


def test_a_failed_receipt_cannot_become_a_pass() -> None:
    proof = receipt(verdict=Verdict.FAIL, evidence_level=0)
    with pytest.raises(m.IngestError, match="verdict disagrees"):
        build(named(proof, verdict="pass", score=3.0, evidence_level=2), receipts=(proof,))


def test_receipts_and_rows_must_match_one_to_one() -> None:
    first, second = receipt("a"), receipt("b")
    with pytest.raises(m.IngestError, match="1 not named"):
        build(named(first), receipts=(first, second))
    with pytest.raises(m.IngestError, match="not in the receipts"):
        build(named(first), receipts=())
    with pytest.raises(m.IngestError, match="already used"):
        build(named(first), named(first, point_id="x"), receipts=(first,))
    with pytest.raises(m.IngestError, match="duplicate receipt_id"):
        build(named(first), receipts=(first, first))


def test_receipts_cannot_claim_more_than_their_sandbox() -> None:
    proof = receipt(evidence_level=EvidenceLevel.VERIFIED_ORACLE)
    with pytest.raises(m.IngestError, match="no valid Witness signature"):
        build(named(proof), receipts=(proof,))
    untested = receipt(evidence_level=EvidenceLevel.UNTESTED)
    with pytest.raises(m.IngestError, match="above E0"):
        build(named(untested), receipts=(untested,))


def test_signatures_are_checked() -> None:
    good = oracle()
    trusted = {"witness_pubkeys": (WITNESS_KEY.public_key_hex,)}
    assert build(named(good), receipts=(good,), **trusted)[0].best_verified_oracle() == 3.0
    # An edited score is refused even after the id is computed again.
    edited = seal(good.model_copy(update={"metric_value": 0.5}))
    unsigned = receipt(**ACCEPTED, evidence_level=4)
    for bad in (edited, unsigned):
        with pytest.raises(m.IngestError, match="no valid Witness signature"):
            build(named(bad), receipts=(bad,))
    with pytest.raises(m.IngestError, match="no valid Witness signature"):
        build(named(good), receipts=(good,), witness_pubkeys=("ab" * 32,))
    weak = receipt()
    assert build(named(weak), receipts=(weak,))
    with pytest.raises(m.IngestError, match="no valid Witness signature"):
        build(named(weak), receipts=(weak,), **trusted)


SIGNED_FAILURES = (Verdict.FAIL, Verdict.TIMEOUT, Verdict.REJECTED_VACUOUS)


def signed_failure(verdict: Verdict) -> VerificationReceipt:
    return oracle(verdict=verdict, metric_value=None, evidence_level=EvidenceLevel.UNTESTED)


@pytest.mark.parametrize("verdict", SIGNED_FAILURES)
def test_signatures_of_failures_are_checked(verdict: Verdict) -> None:
    good = signed_failure(verdict)
    trusted = (WITNESS_KEY.public_key_hex,)
    for keys in ((), trusted):
        (series,) = build(named(good), receipts=(good,), witness_pubkeys=keys)
        assert series.points[0].verdict is verdict
    forged = seal(good.model_copy(update={"signature_hex": "0" * 128}))
    for proof, keys in ((forged, ()), (forged, trusted), (good, ("ab" * 32,))):
        with pytest.raises(m.IngestError, match="no valid Witness signature"):
            build(named(proof), receipts=(proof,), witness_pubkeys=keys)


def test_a_signature_cannot_be_moved_to_an_error() -> None:
    # The Witness signs no outcome for an error, so no signature can be valid there.
    moved = seal(signed_failure(Verdict.FAIL).model_copy(update={"verdict": Verdict.ERROR}))
    with pytest.raises(m.IngestError, match="no valid Witness signature"):
        build(named(moved), receipts=(moved,))


@pytest.mark.parametrize("verdict", [Verdict.PASS, *SIGNED_FAILURES, Verdict.ERROR])
def test_an_accepted_sandbox_needs_a_signature(verdict: Verdict) -> None:
    level = 2 if verdict is Verdict.PASS else 0
    proof = receipt(**ACCEPTED, verdict=verdict, evidence_level=level)
    with pytest.raises(m.IngestError, match="no valid Witness signature"):
        build(named(proof), receipts=(proof,))


def test_unsigned_failures_are_allowed_with_pinned_keys() -> None:
    proof = receipt(verdict=Verdict.FAIL, evidence_level=0)
    assert build(named(proof), receipts=(proof,), witness_pubkeys=(WITNESS_KEY.public_key_hex,))


@pytest.mark.parametrize("bad", ["", "hunter2", "AB" * 32, "ab" * 31, "ab" * 32 + "\n"])
def test_malformed_witness_keys_are_refused(bad: str) -> None:
    failed, good = receipt(verdict=Verdict.FAIL, evidence_level=0), oracle()
    trusted = WITNESS_KEY.public_key_hex
    for keys in ((bad,), (trusted, bad), (bad, trusted)):
        for line, proofs in (
            (row("a"), ()),
            (named(failed), (failed,)),
            (named(good), (good,)),
        ):
            with pytest.raises(m.IngestError) as caught:
                build(line, receipts=proofs, witness_pubkeys=keys)
            assert str(caught.value) == "witness-pubkey: expected 64 lowercase hex characters"


def test_one_signed_replay_cannot_back_two_attempts() -> None:
    good = oracle("a")
    # The attempt id is not part of the signature, so the copy still verifies.
    copied = seal(good.model_copy(update={"attempt_id": attempt("b").attempt_id}))
    with pytest.raises(m.IngestError, match="reuses the Witness replay"):
        build(named(good), named(copied), receipts=(good, copied))


def test_damaged_receipts_are_refused() -> None:
    raw = json.loads(receipt().model_dump_json())
    for changes, reason in (
        ({"metric_value": 1.0}, "does not match the content"),
        ({"verified_at": "2026-01-05T12:00:00"}, "no timezone"),
        ({"evidence_level": True}, "boolean"),
        ({"security_acceptance": "false"}, "security_acceptance"),
        ({"surprise": 1}, "Extra inputs"),
        ({"metric_value": 10**400}, "not finite"),
        ({"duration_seconds": 10**400}, "not finite"),
        ({"timing_samples_s": [10**400]}, "out of range"),
        ({"verified_at": TOO_EARLY}, "verified_at is out of range"),
        ({"security_acceptance": True}, "openswarm_firecracker"),
    ):
        with pytest.raises(m.IngestError, match=reason):
            m.parse_receipts(jsonl(raw | changes))


# Strict parsing and bounds -------------------------------------------------


@pytest.mark.parametrize("name", ["score", "usd", "wall_s", "tokens", "evidence_level"])
@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "true", '"1"', "-1e99"])
def test_bad_numbers_are_refused(name: str, value: str) -> None:
    text = json.dumps(row("a", 5.0) | {name: "@"}).replace('"@"', value)
    with pytest.raises(m.IngestError, match="episodes line 1"):
        m.parse_episodes(text.encode())


@pytest.mark.parametrize("name", ["usd", "wall_s", "tokens"])
def test_negative_costs_are_refused(name: str) -> None:
    with pytest.raises(m.IngestError, match=name):
        m.parse_episodes(jsonl(row("a", **{name: -1})))


@pytest.mark.parametrize("name", ["usd", "wall_s", "tokens"])
@pytest.mark.parametrize("value", ["-1e-500", "-0.0", "-0e0", "-1e-9"])
def test_negative_costs_that_round_to_zero_are_refused(name: str, value: str) -> None:
    text = json.dumps(row("a") | {name: "@"}).replace('"@"', value)
    with pytest.raises(m.IngestError, match=f"episodes line 1: {name}: "):
        m.parse_episodes(text.encode())


def test_a_negative_zero_score_is_stored_as_zero() -> None:
    proof = receipt(metric_value=-0.0)
    for series in (build(row("a", -0.0)), build(named(proof), receipts=(proof,))):
        score = series[0].points[0].score
        assert score == 0.0 and math.copysign(1.0, score) == 1.0


@pytest.mark.parametrize(("name", "limit"), [("usd", 1e15), ("wall_s", 1e15), ("tokens", 10**15)])
def test_cumulative_costs_are_bounded(name: str, limit: float) -> None:
    assert build(row("a", **{name: limit}), row("b", **{name: 0}))
    with pytest.raises(m.IngestError, match=f"episode 2: {name}: "):
        build(row("a", **{name: limit}), row("b", **{name: 1}))


def test_times_outside_the_utc_range_are_refused() -> None:
    with pytest.raises(m.IngestError, match=r"episodes line 1: .*out of range"):
        m.parse_episodes(jsonl(row("a", recorded_at=TOO_EARLY)))
    with pytest.raises(m.IngestError, match=r"apply-receipts line 1: .*out of range"):
        m.parse_receipt_log(jsonl({"at": TOO_EARLY, "receipt": {}}))


@pytest.mark.parametrize("name", ["note", "model_version"])
@pytest.mark.parametrize("text", HIDDEN)
def test_hidden_characters_in_rows_are_refused(name: str, text: str) -> None:
    with pytest.raises(m.IngestError, match=f"episodes line 1: {name}: "):
        m.parse_episodes(jsonl(row("a", **{name: text})))


@pytest.mark.parametrize(
    "line",
    [
        b"{",
        b"[]",
        b"null",
        b"",
        b"\xff",
        b'{"point_id":"a","point_id":"b"}',
        b'{"a":' * 100 + b"1" + b"}" * 100,
    ],
)
def test_malformed_lines_are_refused_with_their_position(line: bytes) -> None:
    good = jsonl(row("a"))
    with pytest.raises(m.IngestError, match="episodes line 2"):
        m.parse_episodes(good + line + b"\n" + jsonl(row("c")))


@pytest.mark.parametrize(
    "changes",
    [
        {"run_kind": "repeat_task"},
        {"run_kind": "both"},
        {"verdict": "PASS"},
        {"arm_id": "a b"},
        {"arm_id": "a" * 65},
        {"recorded_at": "2026-01-05T12:00:00"},
        {"surprise": 1},
        {"metric": METRIC | {"target": 11.0}},
        {"tokens": 1.5},
    ],
)
def test_invalid_rows_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(m.IngestError):
        m.parse_episodes(jsonl(row("a", **changes)))


def test_errors_do_not_repeat_the_input() -> None:
    secret = "hunter2"
    for changes in ({secret: 1}, {"arm_id": f"{secret} x"}, {"verdict": secret}):
        with pytest.raises(m.IngestError) as caught:
            m.parse_episodes(jsonl(row("a", **changes)))
        assert secret not in str(caught.value)


def test_line_limits() -> None:
    with pytest.raises(m.IngestError, match="no records"):
        m.parse_episodes(b"")
    with pytest.raises(m.IngestError, match="more than"):
        m.parse_episodes(b"{}\n" * (m.MAX_POINTS + 1))
    with pytest.raises(m.IngestError, match="longer than"):
        m.parse_episodes(b" " * (m.MAX_EPISODE_LINE_BYTES + 1))
    with pytest.raises(m.IngestError, match="more than"):
        m.parse_receipt_log(b"{}\n" * (m.MAX_LOG_LINES + 1))


def test_point_and_series_limits() -> None:
    limit = m.MAX_POINTS_PER_SERIES
    rows = m.parse_episodes(jsonl(*(row(f"p{i}") for i in range(limit + 1))))
    assert len(m.build_series(rows[:limit])[0].points) == limit
    with pytest.raises(m.IngestError, match="in one series"):
        m.build_series(rows)
    with pytest.raises(m.IngestError, match="attempts"):
        m.build_series(rows * 5)


def test_arm_limit_counts_pairs_of_arm_and_model() -> None:
    names = [f"a{i}" for i in range(m.MAX_ARMS)]
    full = [row(f"{n}-{k}", arm_id=n, run_kind=k) for n in names for k in ("repeat", "transfer")]
    assert len(build(*full)) == 2 * m.MAX_ARMS
    for extra in ({"arm_id": "new"}, {"arm_id": "a0", "model_version": "new"}):
        with pytest.raises(m.IngestError, match="pairs of arm and model version"):
            build(*full, row("x", **extra))


# Decisions -----------------------------------------------------------------


def test_receipts_apply_in_order() -> None:
    start = DecisionInbox(items=(item("one"), item("two")))
    first = applied(start, "one", DecisionStatus.DEFERRED, NOW)
    middle = m.apply_receipt_log(start, m.parse_receipt_log(jsonl(first)))
    second = applied(middle, "one", DecisionStatus.APPROVED, NOW + HOUR) | {"note": "ok"}
    done = m.apply_receipt_log(start, m.parse_receipt_log(jsonl(first, second)))
    one = next(i for i in done.items if i.item_id == "one")
    assert (one.status, one.revision, one.decision_note) == (DecisionStatus.APPROVED, 2, "ok")

    for log, reason in (
        ((second, first), "receipt 1: the item changed"),
        ((first, first), "receipt 2: the item changed"),
        ((first, second, second), "receipt 3: the item changed"),
        (
            (first, applied(start, "two", DecisionStatus.APPROVED, NOW - HOUR)),
            "receipt 2: older than",
        ),
    ):
        with pytest.raises(m.IngestError, match=reason):
            m.apply_receipt_log(start, m.parse_receipt_log(jsonl(*log)))


def test_unusable_decision_receipts_are_refused() -> None:
    start = DecisionInbox(items=(item("one"),))
    good = applied(start, "one", DecisionStatus.APPROVED, NOW)
    cases: tuple[dict[str, Any], ...] = (
        {"receipt": good["receipt"] | {"item_id": "two"}},
        {"receipt": good["receipt"] | {"schema_id": "other/v1"}},
        {"receipt": good["receipt"] | {"item_revision": True}},
        {"receipt": {}},
        {"at": (NOW - HOUR).isoformat()},
    )
    for changes in cases:
        with pytest.raises(m.IngestError, match="decision receipt 1"):
            m.apply_receipt_log(start, m.parse_receipt_log(jsonl(good | changes)))
    for name, value in (("item_sha256", "x"), ("decision", "maybe"), ("schema_id", "other/v1")):
        bad = good | {"receipt": good["receipt"] | {name: value}}
        with pytest.raises(m.IngestError, match=f"decision receipt 1: {name}: "):
            m.apply_receipt_log(start, m.parse_receipt_log(jsonl(bad)))
    unknown = good | {"receipt": good["receipt"] | {"hunter2": 1}}
    with pytest.raises(m.IngestError, match="Extra inputs") as caught:
        m.apply_receipt_log(start, m.parse_receipt_log(jsonl(unknown)))
    assert "hunter2" not in str(caught.value)
    with pytest.raises(m.IngestError, match="at: "):
        m.parse_receipt_log(jsonl(good | {"at": "2026-01-05T12:00:00"}))
    doubled = jsonl(good).replace(b'"item_id"', b'"item_id": "x", "item_id"')
    with pytest.raises(m.IngestError, match="invalid JSON"):
        m.parse_receipt_log(doubled)


# Command line --------------------------------------------------------------


class Files:
    """Writes inputs to a directory and runs the command on them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.out = root / "out"

    def write(self, name: str, data: bytes) -> str:
        path = self.root / name
        path.write_bytes(data)
        return str(path)

    def run(self, *args: str) -> int:
        fixed = ("--title", "Nightly", "--source", "run 7", "--out-dir", str(self.out))
        return m.main([*args, *fixed])


@pytest.fixture
def files(tmp_path: Path) -> Files:
    return Files(tmp_path)


def test_command_writes_a_valid_page(files: Files) -> None:
    strong, failed = oracle("a"), receipt("b", verdict=Verdict.FAIL, evidence_level=0)
    start = DecisionInbox(items=(item("one"), item("two")))
    decision = applied(start, "one", DecisionStatus.APPROVED, NOW + HOUR)
    code = files.run(
        "--episodes",
        files.write("e1.jsonl", jsonl(named(strong))),
        files.write("e2.jsonl", jsonl(named(failed, usd=2.0))),
        "--receipts",
        files.write("r.jsonl", dump(failed, strong)),
        "--witness-pubkey",
        WITNESS_KEY.public_key_hex,
        "--inbox",
        files.write("inbox.json", start.model_dump_json().encode()),
        "--apply-receipts",
        files.write("log.jsonl", jsonl(decision)),
    )
    assert code == 0
    assert {p.name for p in files.out.iterdir()} == {"dashboard.json", "index.html"}
    board = inbox_module.load_dashboard_json((files.out / "dashboard.json").read_text())
    assert board.as_of == NOW + HOUR
    assert board.series[0].total_cost(USD) == 3.0
    assert board.series[0].best_verified_oracle() == 3.0
    assert [i.item_id for i in board.inbox.pending()] == ["two"]
    page = (files.out / "index.html").read_text()
    assert page == inbox_module.render_dashboard_html(board)
    assert "default-src 'none'" in page and "http://" not in page and "https://" not in page


def test_equal_input_gives_equal_bytes(files: Files) -> None:
    path = files.write("e.jsonl", jsonl(row("a", 5.0, recorded_at=NOW.isoformat())))
    pages = list[bytes]()
    for name in ("one", "two"):
        files.out = files.root / name
        assert files.run("--episodes", path) == 0
        pages.append((files.out / "index.html").read_bytes())
    assert pages[0] == pages[1]


def test_page_date(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    undated = files.write("e.jsonl", jsonl(row("a")))
    dated = files.write("d.jsonl", jsonl(row("a", recorded_at=NOW.isoformat())))
    assert files.run("--episodes", undated) == 1
    assert "must be given" in capsys.readouterr().err
    assert files.run("--episodes", undated, "--as-of", "2026-01-05T12:00:00") == 1
    assert "timezone" in capsys.readouterr().err
    assert files.run("--episodes", dated, "--as-of", (NOW - HOUR).isoformat()) == 1
    assert "earlier" in capsys.readouterr().err
    assert not files.out.exists()
    assert files.run("--episodes", undated, "--as-of", NOW.isoformat()) == 0


def test_out_of_range_times_have_no_traceback(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    undated = files.write("e.jsonl", jsonl(row("a")))
    early = files.write("early.jsonl", jsonl(row("a", recorded_at=TOO_EARLY)))
    assert files.run("--episodes", early) == 1
    assert "out of range" in capsys.readouterr().err
    assert files.run("--episodes", undated, "--as-of", TOO_EARLY) == 1
    assert capsys.readouterr().err == "error: as-of: out of range\n"
    assert not files.out.exists()


@pytest.mark.parametrize("name", ["title", "source"])
@pytest.mark.parametrize("text", HIDDEN)
def test_hidden_characters_in_the_heading_are_refused(files: Files, name: str, text: str) -> None:
    path = Path(files.write("e.jsonl", jsonl(row("a"))))
    heading = {"title": "Nightly", "source": "run 7"} | {name: text}
    with pytest.raises(m.IngestError, match=f"dashboard: {name}: "):
        m.ingest([path], title=heading["title"], source=heading["source"], as_of=NOW)


def test_malformed_witness_key_stops_the_command(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = files.write("e.jsonl", jsonl(row("a", recorded_at=NOW.isoformat())))
    empty = files.write("r.jsonl", b"")
    for keys in (["hunter2"], [WITNESS_KEY.public_key_hex, "hunter2"]):
        options = [part for key in keys for part in ("--witness-pubkey", key)]
        assert files.run("--episodes", rows, "--receipts", empty, *options) == 1
        shown = capsys.readouterr().err
        assert "witness-pubkey: expected" in shown and "hunter2" not in shown
    assert not files.out.exists()


def test_unsafe_files_are_refused(files: Files, monkeypatch: pytest.MonkeyPatch) -> None:
    good = files.write("e.jsonl", jsonl(row("a", recorded_at=NOW.isoformat())))
    link = files.root / "link.jsonl"
    link.symlink_to(good)
    for path in (str(link), str(files.root), str(files.root / "missing")):
        assert files.run("--episodes", path) == 1
    assert files.run("--episodes", *[good] * (m.MAX_FILES + 1)) == 1
    assert files.run("--episodes", good, good) == 1  # Duplicate attempts across files.
    monkeypatch.setattr(m, "MAX_EPISODE_FILE_BYTES", 10)
    assert files.run("--episodes", good) == 1
    assert not files.out.exists()


def test_options_that_need_each_other(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    good = files.write("e.jsonl", jsonl(row("a", 5.0, recorded_at=NOW.isoformat())))
    empty = files.write("empty.jsonl", b"")
    assert files.run("--episodes", good, "--apply-receipts", empty) == 1
    assert "needs an inbox" in capsys.readouterr().err
    assert files.run("--episodes", good, "--witness-pubkey", "ab" * 32) == 1
    assert "needs receipts" in capsys.readouterr().err
    # An empty receipts file is not the same as no receipts file.
    assert files.run("--episodes", good, "--receipts", empty) == 1
    assert "not in the receipts" in capsys.readouterr().err
    assert not files.out.exists()


def test_a_bad_inbox_is_refused(files: Files) -> None:
    good = files.write("e.jsonl", jsonl(row("a", recorded_at=NOW.isoformat())))
    raw = json.loads(DecisionInbox(items=(item("one"),)).model_dump_json())
    twice = raw | {"items": raw["items"] * 2}
    crowded = raw | {"capacity": 1, "items": [*raw["items"], raw["items"][0] | {"item_id": "x"}]}
    cases: tuple[object, ...] = (twice, crowded, raw | {"capacity": 10**6}, [], raw | {"extra": 1})
    for bad in cases:
        path = files.write("inbox.json", json.dumps(bad).encode())
        assert files.run("--episodes", good, "--inbox", path) == 1
    assert not files.out.exists()


def test_private_text_is_never_exported(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    secret = "see /" + "home/someone/run"
    path = files.write("e.jsonl", jsonl(row("a", note=secret, recorded_at=NOW.isoformat())))
    assert files.run("--episodes", path) == 1
    assert "someone" not in capsys.readouterr().err
    assert not files.out.exists()


def test_existing_output_is_kept(files: Files) -> None:
    path = files.write("e.jsonl", jsonl(row("a", recorded_at=NOW.isoformat())))
    files.out.mkdir()
    assert files.run("--episodes", path) == 1
    assert not list(files.out.iterdir())
