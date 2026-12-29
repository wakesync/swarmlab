"""Loss curve and decision inbox: curve math, honest labels, queue rules and safe export."""

import json
import math
import re
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    SandboxKind,
    Verdict,
    VerificationReceipt,
)
from swarmlab.telemetry import loss_curve_inbox as m
from swarmlab.telemetry.loss_curve_inbox import (
    CostAxis,
    DecisionCategory,
    DecisionInbox,
    DecisionItem,
    DecisionStatus,
    FrontierPoint,
    FrontierSeries,
    LossCurveDashboard,
    MetricSpec,
    Outcome,
    RunKind,
)

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
LOSS = MetricSpec(
    name="Validation loss",
    unit="nats",
    direction=MetricDirection.MINIMIZE,
    baseline=10.0,
    target=0.0,
)
USD = CostAxis.USD
E4 = EvidenceLevel.VERIFIED_ORACLE
EVIL = "<script>alert(1)</script>\"'><img src=x onerror=alert(2)>&amp;"


def point(name: str, score: float | None, usd: float, /, **changes: Any) -> FrontierPoint:
    passed: dict[str, Any] = {
        "verdict": Verdict.PASS,
        "evidence_level": E4,
        "security_acceptance": True,
        "receipt_id": f"receipt-{name}",
    }
    fields: dict[str, Any] = {"verdict": Verdict.FAIL} if score is None else passed
    fields |= {"point_id": name, "score": score, "usd": usd}
    return FrontierPoint(**{**fields, **changes})


def series(*points: FrontierPoint, **changes: Any) -> FrontierSeries:
    fields: dict[str, Any] = {
        "series_id": "full-repeat",
        "run_kind": RunKind.REPEAT_TASK,
        "ablation_group": "full",
        "model_version": "model-a",
        "metric": LOSS,
        "points": points,
    }
    return FrontierSeries(**{**fields, **changes})


def curve(**changes: Any) -> FrontierSeries:
    return series(
        point("a", 8.0, 1.0),
        point("b", None, 2.0, note="diverged"),
        point("c", 9.0, 3.0),
        point("d", 4.0, 4.0),
        point("e", 4.0, 5.0),
        **changes,
    )


def item(name: str, **changes: Any) -> DecisionItem:
    fields: dict[str, Any] = {
        "item_id": name,
        "category": DecisionCategory.SPEC_TRADEOFF,
        "urgency": 2,
        "title": f"Decide {name}",
        "recommendation": "Accept the weaker bound.",
        "impact": "Unblocks two lanes.",
        "cost_usd_micros": 1_500_000,
        "created_at": NOW,
    }
    return DecisionItem(**{**fields, **changes})


def moved(name: str, status: DecisionStatus, at: datetime, **changes: Any) -> DecisionItem:
    """An item after one status change."""
    return item(name, status=status, decided_at=at, revision=1, last_transition_ts=at, **changes)


def board(**changes: Any) -> LossCurveDashboard:
    fields: dict[str, Any] = {
        "title": "Nightly frontier",
        "source": "run nightly-7",
        "as_of": NOW,
        "series": (curve(),),
        "inbox": DecisionInbox(items=(item("one", command="swarmlab run --go"),)),
    }
    return LossCurveDashboard(**{**fields, **changes})


class Page(HTMLParser):
    """Collects what a browser would see."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text = ""
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text += data

    def having(self, name: str) -> list[str]:
        return [value for _, attrs in self.tags if (value := attrs.get(name)) is not None]

    def count(self, tag: str, style: str) -> int:
        return sum(t == tag and style in (a.get("class") or "").split() for t, a in self.tags)


# Curves --------------------------------------------------------------------


def test_frontier_keeps_the_running_best_and_every_null_result() -> None:
    run = curve()
    assert run.running_best() == (8.0, 8.0, 8.0, 4.0, 4.0)
    assert run.outcomes() == (
        Outcome.ADVANCE,
        Outcome.FAILED,
        Outcome.NO_GAIN,
        Outcome.ADVANCE,
        Outcome.NO_GAIN,
    )
    assert [p.point_id for p in run.advances()] == ["a", "d"]


def test_aupc_and_cost_ratios_match_a_hand_calculation() -> None:
    run = curve()
    # Progress is 0 for one dollar, 0.2 for three and 0.6 for the last one.
    assert math.isclose(run.aupc(USD) or 0, (0 * 1 + 0.2 * 3 + 0.6 * 1) / 5)
    assert math.isclose(run.aupc(USD, 4.0) or 0, 0.6 / 4)
    assert run.cost_per_verified_point(USD) == 5.0 / 4
    assert run.cost_per_advance(USD) == 2.5
    with pytest.raises(m.DashboardError):
        run.aupc(USD, 5.1)


def test_a_run_of_failures_has_cost_but_no_result() -> None:
    run = series(point("a", None, 1.0), point("b", None, 2.0))
    assert run.aupc(USD) == 0.0
    assert run.cost_per_verified_point(USD) is None
    assert run.best_verified_oracle() is None
    page = Page(m.render_dashboard_html(board(series=(run,))))
    assert page.count("path", "fail") == 2 + 1  # The legend has one.


@given(
    st.lists(st.none() | st.floats(-100, 100), min_size=1, max_size=30),
    st.sampled_from(MetricDirection),
)
def test_frontier_is_monotone_and_aupc_is_bounded(
    scores: list[float | None], direction: MetricDirection
) -> None:
    minimize = direction is MetricDirection.MINIMIZE
    metric = MetricSpec(
        name="m", direction=direction, baseline=0.0, target=-50.0 if minimize else 50.0
    )
    run = series(*(point(f"p{i}", s, i + 1.0) for i, s in enumerate(scores)), metric=metric)
    best = run.running_best()
    assert list(best) == sorted(best, reverse=minimize)
    aupc = run.aupc(USD)
    assert aupc is not None and 0 <= aupc <= 1
    assert sum(o is Outcome.FAILED for o in run.outcomes()) == scores.count(None)


def test_arms_are_compared_over_the_cost_that_both_reached() -> None:
    short = series(point("s", 5.0, 2.0), series_id="short", ablation_group="no-board")
    both = board(series=(curve(), short))
    assert both.horizon(RunKind.REPEAT_TASK, USD) == 2.0
    derived = json.loads(m.render_dashboard_json(both))["derived"]["series"]
    assert math.isclose(derived["full-repeat"]["axes"]["usd"]["aupc"], 0.1)
    assert derived["short"]["axes"]["usd"]["aupc"] == 0.0


def test_repeat_and_transfer_stay_apart() -> None:
    transfer = series(point("t", 9.5, 7.0), series_id="full-transfer", run_kind=RunKind.TRANSFER)
    both = board(series=(curve(), transfer))
    assert both.panel(RunKind.REPEAT_TASK) == (curve(),)
    assert both.panel(RunKind.TRANSFER) == (transfer,)
    assert both.horizon(RunKind.REPEAT_TASK, USD) == 5.0
    assert both.horizon(RunKind.TRANSFER, USD) == 7.0
    page = m.render_dashboard_html(both)
    repeat_html, transfer_html = page.split("<h2>Transfer</h2>")
    assert "receipt-t" in transfer_html and "receipt-t" not in repeat_html
    assert "receipt-a" in repeat_html and "receipt-a" not in transfer_html
    assert "No transfer runs recorded." in m.render_dashboard_html(board())


# Evidence ------------------------------------------------------------------


def test_weak_evidence_is_labelled_and_never_replaces_the_oracle_best() -> None:
    limited = point("f", 1.0, 6.0, evidence_level=EvidenceLevel.LIMITED, security_acceptance=False)
    run = series(*curve().points, limited)
    result = board(series=(run,))
    derived = json.loads(m.render_dashboard_json(result))["derived"]["series"]["full-repeat"]
    assert derived["best"] == 1.0
    assert derived["best_evidence"] == "E2 LIMITED"
    assert derived["best_verified_oracle"] == 4.0
    page = Page(m.render_dashboard_html(result))
    assert "E2 LIMITED" in page.text and "E4 VERIFIED_ORACLE" in page.text
    # Baseline, the part held by the limited point, and the legend are dashed.
    assert page.count("line", "weak") == 3


@pytest.mark.parametrize(
    "changes",
    [
        {"security_acceptance": False},
        {"evidence_level": EvidenceLevel.UNTESTED},
        {"evidence_level": EvidenceLevel.UNTESTED, "security_acceptance": False},
        {"receipt_id": None},
        {"score": None},
        {"verdict": Verdict.FAIL},
        {"verdict": Verdict.FAIL, "score": None},
        {"score": float("nan")},
        {"usd": -1.0},
        {"usd": 1e-300},
        {"note": "a \u2014 b"},
        {"note": "a\u202eb"},
    ],
)
def test_dishonest_or_unusable_points_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        point("a", 1.0, 1.0, **changes)


def receipt(**changes: Any) -> VerificationReceipt:
    fields: dict[str, Any] = {
        "receipt_id": "receipt-0123456789",
        "attempt_id": "attempt-0123456789",
        "problem_id": "problem",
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
    return VerificationReceipt(**{**fields, **changes})


def test_a_receipt_gives_its_own_evidence_and_cannot_overclaim() -> None:
    made = FrontierPoint.from_receipt(receipt(), usd=2.0)
    assert (made.score, made.evidence_level) == (3.0, EvidenceLevel.LIMITED)
    failed = receipt(verdict=Verdict.FAIL, evidence_level=EvidenceLevel.UNTESTED)
    assert FrontierPoint.from_receipt(failed, usd=2.0).score is None
    with pytest.raises(m.DashboardError):
        FrontierPoint.from_receipt(receipt(evidence_level=E4), usd=2.0)


def test_a_pass_without_evidence_never_reaches_the_frontier() -> None:
    fields: dict[str, Any] = {
        "point_id": "a",
        "verdict": Verdict.PASS,
        "score": 1.0,
        "receipt_id": "receipt-a",
        "usd": 1.0,
    }
    with pytest.raises(ValidationError, match="evidence above E0"):
        FrontierPoint(**fields)
    with pytest.raises(ValidationError, match="evidence above E0"):
        FrontierPoint.model_validate_json(json.dumps(fields | {"verdict": "pass"}))
    with pytest.raises(ValidationError, match="evidence above E0"):
        FrontierPoint.from_receipt(receipt(evidence_level=EvidenceLevel.UNTESTED), usd=1.0)
    weakest = FrontierPoint(**fields, evidence_level=EvidenceLevel(1))
    run = series(weakest, point("b", None, 3.0))
    assert run.advances() == (weakest,)
    assert run.cost_per_verified_point(USD) == 3.0


@pytest.mark.parametrize("flag", [True, False])
def test_a_json_boolean_is_not_an_evidence_level(flag: bool, tmp_path: Path) -> None:
    # Each point would be valid if the boolean were read as 1 or 0.
    source = point("a", 1.0, 1.0) if flag else point("a", None, 1.0)
    raw = source.model_dump(mode="json")
    as_number = FrontierPoint.model_validate_json(json.dumps(raw | {"evidence_level": int(flag)}))
    assert as_number.evidence_level == int(flag)
    raw["evidence_level"] = flag
    with pytest.raises(ValidationError, match="not a boolean"):
        FrontierPoint.model_validate_json(json.dumps(raw))

    dump = board(series=(series(source),)).model_dump(mode="json")
    dump["series"][0]["points"][0] = raw
    text = json.dumps(dump)
    with pytest.raises(ValidationError, match="not a boolean"):
        LossCurveDashboard.model_validate_json(text)
    path = tmp_path / "input.json"
    path.write_text(text)
    assert m.main([str(path), str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


def test_negative_zero_is_stored_and_written_as_zero() -> None:
    def zeros(zero: float) -> LossCurveDashboard:
        down = MetricSpec(
            name="loss", direction=MetricDirection.MINIMIZE, baseline=10.0, target=zero
        )
        up = MetricSpec(name="gain", direction=MetricDirection.MAXIMIZE, baseline=zero, target=1.0)
        first = series(point("a", zero, zero, wall_s=zero), metric=down)
        second = series(point("b", zero, 1.0), series_id="up", run_kind=RunKind.TRANSFER, metric=up)
        return board(series=(first, second))

    negative, positive = zeros(-0.0), zeros(0.0)
    first = negative.series[0].points[0]
    values = (first.score, first.usd, first.wall_s, negative.series[0].metric.target)
    assert [math.copysign(1, value) for value in values if value is not None] == [1.0] * 4
    text = m.render_dashboard_json(negative)
    assert "-0.0" not in text and text == m.render_dashboard_json(positive)
    assert m.render_dashboard_html(negative) == m.render_dashboard_html(positive)
    raw = positive.model_dump_json()
    signed = raw.replace('"usd":0.0', '"usd":-0.0')
    assert signed != raw
    loaded = LossCurveDashboard.model_validate_json(signed)
    assert m.render_dashboard_json(loaded) == text
    # Token counts are integers, so a negative zero is either refused or already plain.
    whole = json.dumps(point("c", None, 1.0, tokens=0).model_dump(mode="json"))
    assert '"tokens": 0' in whole
    parsed = FrontierPoint.model_validate_json(whole.replace('"tokens": 0', '"tokens": -0'))
    assert '"tokens":0' in parsed.model_dump_json()
    with pytest.raises(ValidationError):
        FrontierPoint.model_validate_json(whole.replace('"tokens": 0', '"tokens": -0.0'))


def test_a_recorded_zero_cost_is_not_a_missing_cost() -> None:
    free = series(point("z", 5.0, 0.0, tokens=0), series_id="free", ablation_group="cached")
    assert free.total_cost(USD) == 0.0
    assert free.aupc(USD) is None and free.aupc(USD, 0.0) is None
    assert free.cost_per_verified_point(USD) == 0.0
    with pytest.raises(m.DashboardError):
        free.aupc(USD, 1.0)
    with pytest.raises(m.DashboardError):
        curve().aupc(USD, -1.0)

    both = board(series=(curve(), free))
    assert both.horizon(RunKind.REPEAT_TASK, USD) == 0.0
    assert both.horizon(RunKind.REPEAT_TASK, CostAxis.WALL_S) is None
    text = m.render_dashboard_json(both)
    derived = json.loads(text)["derived"]["series"]
    for name, total in (("full-repeat", 5.0), ("free", 0.0)):
        usd = derived[name]["axes"]["usd"]
        assert (usd["total"], usd["aupc_horizon"], usd["aupc"]) == (total, 0.0, None)
    unmetered = derived["full-repeat"]["axes"]["tokens"]
    assert (unmetered["total"], unmetered["aupc_horizon"]) == (None, None)
    assert m.load_dashboard_json(text) == both

    page = m.render_dashboard_html(both)
    usd_plot = page.split('data-axis="usd"')[1].split('data-axis="wall_s"')[0]
    assert "cached, model-a: z, advance" in usd_plot and "Not drawn" not in usd_plot
    assert "AUPC is undefined" in usd_plot
    assert "Not drawn, no tokens recorded: full-repeat<" in page


def test_a_page_with_only_zero_costs_still_draws() -> None:
    free = series(point("y", None, 0.0, tokens=0), point("z", 5.0, 0.0, tokens=0))
    page = Page(m.render_dashboard_html(board(series=(free,))))
    axes = [a["data-value"] for _, a in page.tags if a.get("data-group") == "axis"]
    assert axes == ["usd", "tokens"]
    assert page.count("circle", "advance") == 2 + 1  # One per axis, and the legend.
    assert page.count("path", "fail") == 2 + 1
    assert "nan" not in " ".join(page.having("x1") + page.having("cx"))


def test_missing_costs_are_never_read_as_zero() -> None:
    with pytest.raises(ValidationError, match="missing for some"):
        series(point("a", 1.0, 1.0, tokens=5), point("b", 1.0, 2.0))
    with pytest.raises(ValidationError, match="decreases"):
        series(point("a", 1.0, 2.0), point("b", 1.0, 1.0))
    with pytest.raises(ValidationError, match="no cost"):
        series(point("a", 1.0, 1.0, usd=None))
    assert curve().total_cost(CostAxis.TOKENS) is None
    assert curve().aupc(CostAxis.TOKENS) is None
    assert "not metered" in m.render_dashboard_html(board())


def test_ambiguous_series_are_refused() -> None:
    other = LOSS.model_copy(update={"target": 1.0})
    for clash in (
        curve(ablation_group="x"),
        curve(series_id="x"),
        curve(series_id="x", ablation_group="x", metric=other),
    ):
        with pytest.raises(ValidationError):
            board(series=(curve(), clash))
    arms = tuple(curve(series_id=f"s{i}", ablation_group=f"g{i}") for i in range(m.MAX_ARMS + 1))
    assert "t7" in m.render_dashboard_html(board(series=arms[:-1]))
    with pytest.raises(ValidationError, match="too many pairs"):
        board(series=arms)


# Inbox ---------------------------------------------------------------------


def test_priority_order_does_not_depend_on_input_order() -> None:
    later = NOW + timedelta(hours=1)
    expected = (
        item("urgent", urgency=0),
        item("due", urgency=1, deadline=later),
        item("spend", urgency=1, category=DecisionCategory.SPEND_GO),
        item("older", urgency=1),
        item("tie-a", urgency=1, created_at=later),
        item("tie-b", urgency=1, created_at=later),
        moved("parked", DecisionStatus.DEFERRED, later, urgency=0),
        moved("done", DecisionStatus.APPROVED, later, urgency=0),
    )
    assert DecisionInbox(items=expected[::-1]).items == expected
    assert DecisionInbox(items=expected[3:] + expected[:3]).items == expected


def test_category_comes_before_age_without_deadlines() -> None:
    newer_spend = item(
        "spend", category=DecisionCategory.SPEND_GO, created_at=NOW + timedelta(hours=1)
    )
    older_spec = item("spec", category=DecisionCategory.SPEC_TRADEOFF)
    assert newer_spend.deadline is None and older_spec.deadline is None
    for items in ((older_spec, newer_spend), (newer_spend, older_spec)):
        assert DecisionInbox(items=items).items == (newer_spend, older_spec)


def test_status_changes_follow_the_table() -> None:
    start = DecisionInbox(items=(item("one"),))
    for source in DecisionStatus:
        current = start if source is DecisionStatus.PENDING else start.decide("one", source, at=NOW)
        for target in DecisionStatus:
            if target in m.TRANSITIONS[source]:
                assert current.decide("one", target, at=NOW).items[0].status is target
            else:
                with pytest.raises(m.DashboardError):
                    current.decide("one", target, at=NOW)
    assert start.items[0].status is DecisionStatus.PENDING
    with pytest.raises(m.DashboardError, match="no such item"):
        start.decide("two", DecisionStatus.APPROVED, at=NOW)
    with pytest.raises(ValidationError):
        start.decide("one", DecisionStatus.APPROVED, at=NOW - timedelta(days=1))


def test_a_full_inbox_refuses_and_keeps_what_it_has() -> None:
    full = DecisionInbox(capacity=2, items=(item("a"), item("b")))
    with pytest.raises(m.InboxFullError):
        full.add(item("c", urgency=0))
    assert [i.item_id for i in full.items] == ["a", "b"]
    with pytest.raises(m.InboxFullError):
        full.decide("a", DecisionStatus.DEFERRED, at=NOW).add(item("c"))
    after = full.decide("a", DecisionStatus.REJECTED, at=NOW).add(item("c"))
    assert [i.item_id for i in after.items] == ["b", "c", "a"]
    with pytest.raises(ValidationError):
        DecisionInbox(capacity=1, items=(item("a"), item("b")))
    with pytest.raises(ValidationError):
        DecisionInbox(items=(item("a"), item("a")))


def test_a_receipt_only_applies_to_the_item_that_was_shown() -> None:
    inbox = DecisionInbox(items=(item("one"),))
    approve = m.decision_receipt(inbox.items[0], DecisionStatus.APPROVED)
    done = m.apply_receipt(inbox, approve, at=NOW, note="ok")
    assert (done.items[0].status, done.items[0].decision_note) == (DecisionStatus.APPROVED, "ok")
    with pytest.raises(m.DashboardError, match="changed"):
        m.apply_receipt(done, approve, at=NOW)
    dearer = DecisionInbox(items=(item("one", cost_usd_micros=9_000_000),))
    with pytest.raises(m.DashboardError, match="changed"):
        m.apply_receipt(dearer, approve, at=NOW)
    doubled = approve.replace("{", '{"decision":"rejected",', 1)
    with pytest.raises(ValueError, match="invalid JSON"):
        m.apply_receipt(inbox, doubled, at=NOW)
    with pytest.raises(m.DashboardError):
        m.decision_receipt(done.items[0], DecisionStatus.REJECTED)


@pytest.mark.parametrize("revision", [0, 1, 2])
def test_a_decision_time_without_a_timezone_is_refused(revision: int) -> None:
    inbox = DecisionInbox(items=(item("one"),))
    for status in (DecisionStatus.DEFERRED, DecisionStatus.PENDING)[:revision]:
        inbox = inbox.decide("one", status, at=NOW)
    assert inbox.items[0].revision == revision
    naive = (NOW + timedelta(hours=1)).replace(tzinfo=None)
    with pytest.raises(m.DashboardError, match="timezone"):
        inbox.decide("one", DecisionStatus.APPROVED, at=naive)
    approve = m.decision_receipt(inbox.items[0], DecisionStatus.APPROVED)
    with pytest.raises(m.DashboardError, match="timezone"):
        m.apply_receipt(inbox, approve, at=naive)


def test_a_receipt_must_name_its_schema() -> None:
    inbox = DecisionInbox(items=(item("one"),))
    fields = json.loads(m.decision_receipt(inbox.items[0], DecisionStatus.APPROVED))
    assert fields["schema_id"] == m.RECEIPT_SCHEMA
    with pytest.raises(ValidationError, match="schema_id"):
        m.apply_receipt(inbox, json.dumps(fields | {"schema_id": "other/v1"}), at=NOW)
    del fields["schema_id"]
    with pytest.raises(ValidationError, match="schema_id"):
        m.apply_receipt(inbox, json.dumps(fields), at=NOW)


@pytest.mark.parametrize("step", [timedelta(0), timedelta(hours=1)])
def test_reopening_does_not_revive_older_receipts(step: timedelta) -> None:
    start = DecisionInbox(items=(item("one"),))
    stale = m.decision_receipt(start.items[0], DecisionStatus.APPROVED)
    deferred = start.decide("one", DecisionStatus.DEFERRED, at=NOW + step)
    stale_deferred = m.decision_receipt(deferred.items[0], DecisionStatus.APPROVED)
    reopened = deferred.decide("one", DecisionStatus.PENDING, at=NOW + 2 * step)
    now = reopened.items[0]
    assert (now.status, now.decided_at) == (DecisionStatus.PENDING, None)
    assert (now.revision, now.last_transition_ts) == (2, NOW + 2 * step)
    assert now.sha256() != start.items[0].sha256()
    for old in (stale, stale_deferred):
        for at in (NOW, NOW + 3 * step):
            with pytest.raises(m.DashboardError, match="changed"):
                m.apply_receipt(reopened, old, at=at)
    # The revision is checked by itself too, not only through the digest.
    forged = json.loads(stale) | {"item_sha256": now.sha256()}
    with pytest.raises(m.DashboardError, match="changed"):
        m.apply_receipt(reopened, json.dumps(forged), at=NOW + 3 * step)

    fresh = m.decision_receipt(now, DecisionStatus.APPROVED)
    with pytest.raises(m.DashboardError, match="precedes"):
        m.apply_receipt(reopened, fresh, at=NOW + 2 * step - timedelta(seconds=1))
    done = m.apply_receipt(reopened, fresh, at=NOW + 2 * step).items[0]
    assert (done.status, done.revision) == (DecisionStatus.APPROVED, 3)

    # The history survives an export, so a receipt stays stale after a reload.
    loaded = m.load_dashboard_json(m.render_dashboard_json(board(inbox=reopened)))
    with pytest.raises(m.DashboardError, match="changed"):
        m.apply_receipt(loaded.inbox, stale, at=NOW + 3 * step)


@pytest.mark.parametrize(
    "changes",
    [
        {"revision": -1},
        {"revision": 2},
        {"last_transition_ts": NOW},
        {"revision": 2, "last_transition_ts": NOW - timedelta(seconds=1)},
        {"status": DecisionStatus.DEFERRED, "decided_at": NOW},
        {
            "status": DecisionStatus.DEFERRED,
            "decided_at": NOW,
            "revision": 1,
            "last_transition_ts": NOW + timedelta(seconds=1),
        },
        {"category": DecisionCategory.SPEND_GO, "cost_usd_micros": 0},
        {"urgency": 4},
        {"deadline": NOW - timedelta(seconds=1)},
        {"status": DecisionStatus.APPROVED},
        {"decided_at": NOW},
        {"decision_note": "early"},
        {"created_at": NOW.replace(tzinfo=None)},
        {"command": "run\nrm"},
        {"command": "run \u0430"},
        {"recommendation": ""},
    ],
)
def test_invalid_items_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        item("one", **changes)


@pytest.mark.parametrize(
    "href",
    [
        "javascript:alert(1)",
        "http://example.com",
        "//example.com",
        "/etc/x",
        "a/../b",
        'a"b',
        "a b",
    ],
)
def test_unsafe_links_are_refused(href: str) -> None:
    with pytest.raises(ValidationError):
        m.ReceiptLink(label="log", href=href)


# Export --------------------------------------------------------------------


def test_hostile_text_stays_text() -> None:
    label = EVIL[:80]
    run = series(
        point("a", 5.0, 1.0, note=EVIL),
        ablation_group=label,
        model_version=label,
        metric=LOSS.model_copy(update={"name": label, "unit": "<b>"}),
    )
    evil = item("one", title=EVIL, context=EVIL, recommendation=EVIL, impact=EVIL, command=EVIL)
    text = m.render_dashboard_html(
        board(title=label, source=EVIL, series=(run,), inbox=DecisionInbox(items=(evil,)))
    )
    page, clean = Page(text), Page(m.render_dashboard_html(board()))
    assert {tag for tag, _ in page.tags} <= {tag for tag, _ in clean.tags}
    assert text.count("<script") == 1 and "<img" not in text and "<b>alert" not in text
    assert not [name for _, attrs in page.tags for name in attrs if name.startswith("on")]
    assert EVIL in page.having("data-copy")  # The exact command survives for copying.
    assert EVIL in page.text


def test_page_is_self_contained_and_locked_down() -> None:
    link = m.ReceiptLink(label="PR 12", href="https://example.com/pull/12")
    text = m.render_dashboard_html(
        board(inbox=DecisionInbox(items=(item("one", receipts=(link,)),)))
    )
    page = Page(text)
    assert re.findall(r"https?://[^\"<]*", text) == [link.href]
    assert not page.having("src") and page.having("href") == [link.href]
    assert not {tag for tag, _ in page.tags} & {"link", "iframe", "object", "form", "img"}
    policy = page.having("content")[0]
    assert "default-src 'none'" in policy and "unsafe" not in policy
    style = text.split("<style>")[1].split("</style>")[0]
    script = text.split("<script>")[1].split("</script>")[0]
    assert m._csp_hash(style) in policy and m._csp_hash(script) in policy
    assert "\u2014" not in text


def test_copied_receipts_can_be_applied() -> None:
    source = board()
    page = Page(m.render_dashboard_html(source))
    copied = page.having("data-copy")
    assert "swarmlab run --go" in copied
    results = [
        m.apply_receipt(source.inbox, text, at=NOW).items[0].status
        for text in copied
        if text.startswith("{")
    ]
    assert results == [DecisionStatus.APPROVED, DecisionStatus.REJECTED, DecisionStatus.DEFERRED]


@pytest.mark.parametrize(
    "secret", ["see /" + "home/someone/run", "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"]
)
def test_private_text_is_never_exported(secret: str) -> None:
    leaky = board(inbox=DecisionInbox(items=(item("one", context=secret),)))
    for render in (m.render_dashboard_html, m.render_dashboard_json):
        with pytest.raises(m.DashboardLeakError) as caught:
            render(leaky)
        assert secret not in str(caught.value)


def test_json_round_trip_is_exact_and_edits_are_refused() -> None:
    text = m.render_dashboard_json(board())
    loaded = m.load_dashboard_json(text)
    assert loaded == board()
    assert m.render_dashboard_json(loaded) == text
    assert m.render_dashboard_html(loaded) == m.render_dashboard_html(board())
    raw = json.loads(text)
    raw["derived"]["series"]["full-repeat"]["best"] = 0.5
    with pytest.raises(m.DashboardError, match="does not match"):
        m.load_dashboard_json(json.dumps(raw, sort_keys=True, indent=1) + "\n")
    with pytest.raises(m.DashboardError, match="unknown schema"):
        m.load_dashboard_json("{}")


def test_export_writes_both_files_once(tmp_path: Path) -> None:
    source, output = tmp_path / "input.json", tmp_path / "out"
    source.write_text(board().model_dump_json())
    assert m.main([str(source), str(output)]) == 0
    assert {path.name for path in output.iterdir()} == {m.JSON_FILE, m.HTML_FILE}
    assert (output / m.HTML_FILE).read_text() == m.render_dashboard_html(board())
    assert m.load_dashboard_json((output / m.JSON_FILE).read_text()) == board()
    assert m.main([str(source), str(output)]) == 1
    source.write_text("{}")
    assert m.main([str(source), str(tmp_path / "other")]) == 1
    assert not (tmp_path / "other").exists()
    assert m.main([]) == 2


def test_empty_dashboard_says_so() -> None:
    text = m.render_dashboard_html(board(series=(), inbox=DecisionInbox()))
    assert "Nothing needs a decision." in text
    assert "No repeat task runs recorded." in text
