"""Frontier loss curve and decision inbox: one read-only page for the human operator.

Input is a :class:`LossCurveDashboard`: verified scores against cumulative cost, and the
decisions that wait for a person. Output is ``dashboard.json`` and a self-contained
``index.html``. Both depend on the input alone, so equal input gives equal bytes.

Curves:

- A series holds one run kind, ablation group and model version, so repeat-task and transfer
  results cannot be mixed in one curve. The page draws the two kinds in separate panels.
- Only a pass with a receipt and evidence of at least E1 has a score. A failed attempt is still a point: its cost counts and
  the page marks it. So does a pass that did not beat the frontier.
- A pass from an unaccepted sandbox is at most E2 LIMITED, as in
  :func:`swarmlab.contracts.invariants.max_evidence_level`. The frontier is dashed where weaker
  evidence than E4 holds it, and the best E4 score is reported on its own.
- An unmetered cost is ``None``, never zero. It must be missing from the whole series. A
  recorded zero is a real cost: it is drawn and counts towards the shared horizon.
- AUPC is the mean progress from baseline (0) to target (1) up to a cost horizon. A panel uses the
  smallest final cost among its series, so no curve is extended past what was observed. Over
  a horizon of zero it is undefined, and reported as ``None``.

Inbox:

- Order: open items first, then urgency, deadline, category, age and id. No clock is read.
- Approved and rejected are final. A full inbox refuses new items instead of dropping old ones.
- The page cannot change anything. Its buttons copy a :class:`DecisionReceipt`, which
  :func:`apply_receipt` accepts only while the item is exactly the one that was shown.
- Every status change raises the item's revision and records its time. A reopened item is
  therefore never the item it was before, and receipts copied earlier stay stale.

Limits: Witness receipts are referenced, not replayed, so the evidence labels are as good as the
caller's input. Decision receipts are unsigned: whoever applies one must know who sent it.

Usage: ``python -m swarmlab.telemetry.loss_curve_inbox INPUT.json OUTPUT_DIR``. The output
directory must not exist.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    Verdict,
    VerificationReceipt,
    canonical_json,
    canonical_sha256,
)
from swarmlab.contracts.invariants import (
    TrustedPubkeys,
    max_evidence_level,
    receipt_supported_by,
)
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.telemetry.anytime_aupc import normalized_area, progress
from swarmlab.telemetry.phase1_packager import MAX_JSON_BYTES, publish, strict_object
from swarmlab.telemetry.scrubber import find_leaks

SCHEMA = "swarmlab-loss-curve-inbox/v1"
RECEIPT_SCHEMA = "swarmlab-decision-receipt/v1"
JSON_FILE = "dashboard.json"
HTML_FILE = "index.html"

MAX_POINTS_PER_SERIES = 512
MAX_POINTS = 2048
MAX_ARMS = 8  # Pairs of ablation group and model version. Each has its own color.
MAX_OPEN_ITEMS = 64
MAX_ITEMS = 512
MAX_COST = 1e15
MIN_COST = 1e-9  # Smaller non-zero costs are rounding noise and would break the axis.


class DashboardError(ValueError):
    """The input cannot be shown or changed as asked."""


class DashboardLeakError(DashboardError):
    """A string looks private. The message never repeats it."""


class InboxFullError(DashboardError):
    """The inbox is at capacity. Nothing was added."""


# Field types ---------------------------------------------------------------


def _plain_text(text: str) -> str:
    # Format characters include bidi overrides, which can make a command read as another one.
    if any(unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in text):
        raise ValueError("control or invisible format character")
    if "\u2014" in text:
        raise ValueError("em dash")
    if text != text.strip():
        raise ValueError("leading or trailing space")
    return text


def _ascii(text: str) -> str:
    if not text.isascii():
        raise ValueError("a command must be ASCII")
    return text


def _no_negative_zero(value: float) -> float:
    # -0.0 equals 0.0 but is written differently, so equal input would not give equal bytes.
    return value + 0.0


def _not_bool(value: object) -> object:
    # From JSON, pydantic reads true as 1 and false as 0 for an IntEnum, even in strict mode.
    if isinstance(value, bool):
        raise ValueError("an evidence level is not a boolean")
    return value


def _cost(value: float) -> float:
    if 0 < value < MIN_COST:
        raise ValueError("cost is too small")
    return value


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


def _href(text: str) -> str:
    if ".." in text or "//" in text.removeprefix("https://"):
        raise ValueError("ambiguous path in link")
    return text


Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]
Label = Annotated[str, Field(min_length=1, max_length=80), AfterValidator(_plain_text)]
Text = Annotated[str, Field(min_length=1, max_length=600), AfterValidator(_plain_text)]
Note = Annotated[str, Field(max_length=600), AfterValidator(_plain_text)]
Command = Annotated[str, Field(max_length=600), AfterValidator(_plain_text), AfterValidator(_ascii)]
# An https URL or a relative path. No other scheme has a way in.
Href = Annotated[
    str,
    Field(
        max_length=500,
        pattern=r"^(?:https://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~/%?=&#+-]*)?|[A-Za-z0-9_][A-Za-z0-9._/-]*)$",
    ),
    AfterValidator(_href),
]
Cost = Annotated[
    float, Field(ge=0, le=MAX_COST), AfterValidator(_cost), AfterValidator(_no_negative_zero)
]
Score = Annotated[float, Field(ge=-MAX_COST, le=MAX_COST), AfterValidator(_no_negative_zero)]
Evidence = Annotated[EvidenceLevel, BeforeValidator(_not_bool)]
Time = Annotated[AwareDatetime, AfterValidator(_utc)]


class _Strict(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )

    def _with(self, **changes: object) -> Self:
        """A validated copy. ``model_copy`` would skip the validators."""
        return type(self).model_validate({**dict(self), **changes})


# Frontier ------------------------------------------------------------------


class RunKind(StrEnum):
    REPEAT_TASK = "repeat_task"
    TRANSFER = "transfer"


class CostAxis(StrEnum):
    USD = "usd"
    WALL_S = "wall_s"
    TOKENS = "tokens"


class Outcome(StrEnum):
    ADVANCE = "advance"
    NO_GAIN = "no_gain"
    FAILED = "failed"


def evidence_label(level: EvidenceLevel) -> str:
    return f"E{int(level)} {level.name}"


class MetricSpec(_Strict):
    name: Label
    unit: Annotated[str, Field(max_length=20), AfterValidator(_plain_text)] = ""
    direction: MetricDirection
    baseline: Score
    target: Score

    @model_validator(mode="after")
    def _check(self) -> Self:
        gap = self.target - self.baseline
        if self.direction is MetricDirection.MINIMIZE:
            gap = -gap
        if gap < 1e-9 * max(1.0, abs(self.baseline), abs(self.target)):
            raise ValueError("the target must be better than the baseline")
        return self

    def better(self, new: float, old: float) -> bool:
        return new < old if self.direction is MetricDirection.MINIMIZE else new > old


class FrontierPoint(_Strict):
    """One attempt. Costs are cumulative over its series, this attempt included."""

    point_id: Id
    verdict: Verdict
    score: Score | None = None
    evidence_level: Evidence = EvidenceLevel.UNTESTED
    security_acceptance: bool = False
    receipt_id: Id | None = None
    usd: Cost | None = None
    wall_s: Cost | None = None
    tokens: Annotated[int, Field(ge=0, le=10**15)] | None = None
    note: Note = ""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.verdict is Verdict.PASS:
            if self.score is None or self.receipt_id is None:
                raise ValueError("a pass needs a score and a receipt")
            if self.evidence_level is EvidenceLevel.UNTESTED:
                raise ValueError("a pass needs evidence above E0 UNTESTED")
            if self.evidence_level > EvidenceLevel.LIMITED and not self.security_acceptance:
                raise ValueError("evidence above E2 LIMITED needs an accepted sandbox")
        elif self.score is not None:
            raise ValueError("only a pass has a verified score")
        elif self.evidence_level is not EvidenceLevel.UNTESTED:
            raise ValueError("an attempt that did not pass is E0 UNTESTED")
        return self

    @classmethod
    def from_receipt(
        cls,
        receipt: VerificationReceipt,
        *,
        usd: float | None = None,
        wall_s: float | None = None,
        tokens: int | None = None,
        note: str = "",
        trusted_pubkeys: TrustedPubkeys | None = None,
    ) -> Self:
        """Take the outcome and evidence from a Witness receipt.

        A signature must be valid, and evidence above E2 needs one. With ``trusted_pubkeys`` every
        pass needs one, and every signature must come from one of those keys. Without it any key
        counts. Whether an accepted sandbox needs a signature is left to the caller.
        """
        ceiling = max_evidence_level(
            receipt.verdict, receipt.sandbox_kind, receipt.security_acceptance
        )
        if receipt.evidence_level > ceiling:
            raise DashboardError("the receipt claims more evidence than its sandbox allows")
        if not receipt_supported_by(receipt, trusted_pubkeys):
            raise DashboardError("the receipt has no valid Witness signature for its evidence")
        return cls(
            point_id=receipt.attempt_id,
            verdict=receipt.verdict,
            score=receipt.metric_value if receipt.verdict is Verdict.PASS else None,
            evidence_level=receipt.evidence_level,
            security_acceptance=receipt.security_acceptance,
            receipt_id=receipt.receipt_id,
            usd=usd,
            wall_s=wall_s,
            tokens=tokens,
            note=note,
        )

    def cost(self, axis: CostAxis) -> float | None:
        return {
            CostAxis.USD: self.usd,
            CostAxis.WALL_S: self.wall_s,
            CostAxis.TOKENS: self.tokens,
        }[axis]


class FrontierSeries(_Strict):
    """Attempts of one run kind, ablation group and model version, in the order they ran."""

    series_id: Id
    run_kind: RunKind
    ablation_group: Label
    model_version: Label
    metric: MetricSpec
    points: Annotated[
        tuple[FrontierPoint, ...], Field(min_length=1, max_length=MAX_POINTS_PER_SERIES)
    ]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len({point.point_id for point in self.points}) != len(self.points):
            raise ValueError("duplicate point_id")
        metered = False
        for axis in CostAxis:
            costs = [cost for p in self.points if (cost := p.cost(axis)) is not None]
            if costs and len(costs) != len(self.points):
                raise ValueError(f"{axis.value} is missing for some points")
            if any(after < before for before, after in pairwise(costs)):
                raise ValueError(f"cumulative {axis.value} decreases")
            metered = metered or bool(costs)
        if not metered:
            raise ValueError("no cost was recorded")
        return self

    @property
    def arm(self) -> tuple[str, str]:
        return self.ablation_group, self.model_version

    def running_best(self) -> tuple[float, ...]:
        """Frontier after each attempt. It starts at the baseline and never gets worse."""
        best, result = self.metric.baseline, list[float]()
        for point in self.points:
            if point.score is not None and self.metric.better(point.score, best):
                best = point.score
            result.append(best)
        return tuple(result)

    def outcomes(self) -> tuple[Outcome, ...]:
        """What each attempt did to the frontier. A tie is not an advance."""
        before = (self.metric.baseline, *self.running_best())
        return tuple(
            Outcome.FAILED
            if point.score is None
            else Outcome.ADVANCE
            if self.metric.better(point.score, best)
            else Outcome.NO_GAIN
            for point, best in zip(self.points, before, strict=False)
        )

    def advances(self) -> tuple[FrontierPoint, ...]:
        pairs = zip(self.points, self.outcomes(), strict=True)
        return tuple(point for point, outcome in pairs if outcome is Outcome.ADVANCE)

    def best_verified_oracle(self) -> float | None:
        """Best E4 score that beats the baseline, whatever weaker evidence claims."""
        scores = [
            p.score
            for p in self.points
            if p.score is not None
            and p.evidence_level is EvidenceLevel.VERIFIED_ORACLE
            and self.metric.better(p.score, self.metric.baseline)
        ]
        if not scores:
            return None
        return min(scores) if self.metric.direction is MetricDirection.MINIMIZE else max(scores)

    def total_cost(self, axis: CostAxis) -> float | None:
        return self.points[-1].cost(axis)

    def aupc(self, axis: CostAxis, horizon: float | None = None) -> float | None:
        """Mean progress up to ``horizon``, by default the final cost.

        None if the cost was not metered, or if the horizon is zero and there is no mean.
        """
        total = self.total_cost(axis)
        if total is None:
            return None
        if horizon is None:
            horizon = total
        elif not 0 <= horizon <= total:
            raise DashboardError("the horizon must lie within the observed cost")
        if horizon == 0:
            return None
        metric = self.metric
        minimize = metric.direction is MetricDirection.MINIMIZE
        curve = [
            (cost, progress(p.score, metric.baseline, metric.target, minimize=minimize))
            for p in self.points
            if p.score is not None and (cost := p.cost(axis)) is not None
        ]
        return normalized_area(curve, 0.0, horizon)

    def cost_per_verified_point(self, axis: CostAxis) -> float | None:
        """Whole cost, failures included, divided by the number of passes."""
        return self._cost_per(axis, sum(p.score is not None for p in self.points))

    def cost_per_advance(self, axis: CostAxis) -> float | None:
        """Whole cost, failures included, divided by the number of frontier advances."""
        return self._cost_per(axis, len(self.advances()))

    def _cost_per(self, axis: CostAxis, count: int) -> float | None:
        total = self.total_cost(axis)
        return None if total is None or not count else total / count


# Decisions -----------------------------------------------------------------


class DecisionCategory(StrEnum):
    """Listed in the order that breaks ties between equally urgent items."""

    SPEND_GO = "spend_go"
    HARDWARE_CHANGE = "hardware_change"
    PR_OVERRIDE = "pr_override"
    NOVEL_FAILURE = "novel_failure"
    SPEC_TRADEOFF = "spec_tradeoff"


class DecisionStatus(StrEnum):
    PENDING = "pending"
    DEFERRED = "deferred"
    APPROVED = "approved"
    REJECTED = "rejected"


_NO_DEADLINE = datetime.max.replace(tzinfo=UTC)
_CATEGORY_RANK = {category: rank for rank, category in enumerate(DecisionCategory)}
_STATUS_RANK = {
    DecisionStatus.PENDING: 0,
    DecisionStatus.DEFERRED: 1,
    DecisionStatus.APPROVED: 2,
    DecisionStatus.REJECTED: 2,
}
TRANSITIONS: dict[DecisionStatus, tuple[DecisionStatus, ...]] = {
    DecisionStatus.PENDING: (
        DecisionStatus.APPROVED,
        DecisionStatus.REJECTED,
        DecisionStatus.DEFERRED,
    ),
    DecisionStatus.DEFERRED: (
        DecisionStatus.APPROVED,
        DecisionStatus.REJECTED,
        DecisionStatus.PENDING,
    ),
    DecisionStatus.APPROVED: (),
    DecisionStatus.REJECTED: (),
}


class ReceiptLink(_Strict):
    label: Label
    href: Href


class DecisionItem(_Strict):
    """One question for the operator, with one recommended action and its exact cost."""

    item_id: Id
    category: DecisionCategory
    urgency: Annotated[int, Field(ge=0, le=3)]  # 0 is the most urgent.
    title: Annotated[str, Field(min_length=1, max_length=140), AfterValidator(_plain_text)]
    context: Note = ""
    recommendation: Text
    impact: Text
    cost_usd_micros: Annotated[int, Field(ge=0, le=10**15)]
    command: Command = ""
    receipts: Annotated[tuple[ReceiptLink, ...], Field(max_length=8)] = ()
    created_at: Time
    deadline: Time | None = None
    status: DecisionStatus = DecisionStatus.PENDING
    decided_at: Time | None = None
    decision_note: Note = ""
    # Status changes so far, and the time of the last one. Reopening clears decided_at, not these.
    revision: Annotated[int, Field(ge=0, le=10**9)] = 0
    last_transition_ts: Time | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.category is DecisionCategory.SPEND_GO and self.cost_usd_micros == 0:
            raise ValueError("a spend decision needs its cost")
        if self.deadline is not None and self.deadline < self.created_at:
            raise ValueError("the deadline precedes the item")
        if (self.decided_at is None) != (self.status is DecisionStatus.PENDING):
            raise ValueError("decided_at must be set exactly when the item is not pending")
        if self.decided_at is not None and self.decided_at < self.created_at:
            raise ValueError("the decision precedes the item")
        if self.decision_note and self.decided_at is None:
            raise ValueError("a pending item has no decision note")
        if (self.last_transition_ts is None) != (self.revision == 0):
            raise ValueError("last_transition_ts must be set exactly when the revision is not zero")
        if self.last_transition_ts is not None and self.last_transition_ts < self.created_at:
            raise ValueError("the last transition precedes the item")
        if self.decided_at is not None and self.decided_at != self.last_transition_ts:
            raise ValueError("decided_at must be the time of the last transition")
        return self

    @property
    def is_open(self) -> bool:
        return bool(TRANSITIONS[self.status])

    def sha256(self) -> str:
        """Digest of every field. Any edit or status change makes older receipts stale."""
        return canonical_sha256(self.model_dump(mode="json"))

    def sort_key(self) -> tuple[int, int, bool, datetime, int, datetime, str]:
        return (
            _STATUS_RANK[self.status],
            self.urgency,
            self.deadline is None,
            self.deadline or _NO_DEADLINE,
            _CATEGORY_RANK[self.category],
            self.created_at,
            self.item_id,
        )


class DecisionReceipt(_Strict):
    """What the page copies: a decision bound to the exact item that was on screen."""

    schema_id: Literal["swarmlab-decision-receipt/v1"]  # Required: receipts are untrusted input.
    item_id: Id
    item_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    item_revision: Annotated[int, Field(ge=0, le=10**9)]
    decision: DecisionStatus


class DecisionInbox(_Strict):
    """Bounded queue, always in priority order. Every change returns a new inbox."""

    capacity: Annotated[int, Field(ge=1, le=MAX_OPEN_ITEMS)] = MAX_OPEN_ITEMS
    items: Annotated[tuple[DecisionItem, ...], Field(max_length=MAX_ITEMS)] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len({item.item_id for item in self.items}) != len(self.items):
            raise ValueError("duplicate item_id")
        if sum(item.is_open for item in self.items) > self.capacity:
            raise ValueError("more open items than the inbox holds")
        # The model is frozen, so the canonical order is set here, before anyone sees it.
        object.__setattr__(self, "items", tuple(sorted(self.items, key=DecisionItem.sort_key)))
        return self

    def open_items(self) -> tuple[DecisionItem, ...]:
        return tuple(item for item in self.items if item.is_open)

    def pending(self) -> tuple[DecisionItem, ...]:
        return tuple(item for item in self.items if item.status is DecisionStatus.PENDING)

    def add(self, item: DecisionItem) -> DecisionInbox:
        full = item.is_open and len(self.open_items()) >= self.capacity
        if full or len(self.items) >= MAX_ITEMS:
            raise InboxFullError("the inbox is full")
        return self._with(items=(*self.items, item))

    def decide(
        self, item_id: str, status: DecisionStatus, *, at: datetime, note: str = ""
    ) -> DecisionInbox:
        if at.utcoffset() is None:
            raise DashboardError("the decision time needs a timezone")
        item = next((item for item in self.items if item.item_id == item_id), None)
        if item is None:
            raise DashboardError("no such item")
        _check_transition(item, status)
        if item.last_transition_ts is not None and at < item.last_transition_ts:
            raise DashboardError("the decision precedes the previous one")
        changed = item._with(
            status=status,
            decided_at=None if status is DecisionStatus.PENDING else at,
            decision_note=note,
            revision=item.revision + 1,
            last_transition_ts=at,
        )
        return self._with(items=tuple(changed if i is item else i for i in self.items))


def _check_transition(item: DecisionItem, status: DecisionStatus) -> None:
    if status not in TRANSITIONS[item.status]:
        raise DashboardError(f"cannot change {item.status.value} to {status.value}")


def decision_receipt(item: DecisionItem, decision: DecisionStatus) -> str:
    """Canonical JSON of the receipt for ``decision`` on ``item`` as it is now."""
    _check_transition(item, decision)
    receipt = DecisionReceipt(
        schema_id=RECEIPT_SCHEMA,
        item_id=item.item_id,
        item_sha256=item.sha256(),
        item_revision=item.revision,
        decision=decision,
    )
    return canonical_json(receipt.model_dump(mode="json"))


def apply_receipt(
    inbox: DecisionInbox, receipt: str, *, at: datetime, note: str = ""
) -> DecisionInbox:
    """Apply a copied receipt. Refused if the item changed after it was shown."""
    strict_object(receipt, "receipt")  # Refuses duplicate keys, which pydantic accepts.
    parsed = DecisionReceipt.model_validate_json(receipt)
    for item in inbox.items:
        if item.item_id == parsed.item_id and (item.revision, item.sha256()) != (
            parsed.item_revision,
            parsed.item_sha256,
        ):
            raise DashboardError("the item changed after this receipt was copied")
    return inbox.decide(parsed.item_id, parsed.decision, at=at, note=note)


# Dashboard -----------------------------------------------------------------


class LossCurveDashboard(_Strict):
    title: Label
    source: Text  # Where the numbers come from, for example a run id and commit.
    as_of: Time
    series: Annotated[tuple[FrontierSeries, ...], Field(max_length=MAX_ARMS * len(RunKind))] = ()
    inbox: DecisionInbox = DecisionInbox()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len({series.series_id for series in self.series}) != len(self.series):
            raise ValueError("duplicate series_id")
        if len({(series.run_kind, series.arm) for series in self.series}) != len(self.series):
            raise ValueError("two series share run kind, ablation group and model version")
        if len({series.arm for series in self.series}) > MAX_ARMS:
            raise ValueError("too many pairs of ablation group and model version")
        if sum(len(series.points) for series in self.series) > MAX_POINTS:
            raise ValueError("too many points")
        for kind in RunKind:
            panel = self.panel(kind)
            if any(series.metric != panel[0].metric for series in panel):
                raise ValueError(f"{kind.value} series must share one metric")
        return self

    def panel(self, kind: RunKind) -> tuple[FrontierSeries, ...]:
        return tuple(series for series in self.series if series.run_kind is kind)

    def horizon(self, kind: RunKind, axis: CostAxis) -> float | None:
        """Largest cost that every metered series of the panel reached. It can be zero."""
        totals = [series.total_cost(axis) for series in self.panel(kind)]
        return min((total for total in totals if total is not None), default=None)


def _derived_series(board: LossCurveDashboard, series: FrontierSeries) -> dict[str, object]:
    outcomes, advances = series.outcomes(), series.advances()
    axes: dict[str, object] = {}
    for axis in CostAxis:
        total = series.total_cost(axis)
        horizon = board.horizon(series.run_kind, axis) if total is not None else None
        axes[axis.value] = {
            "aupc": series.aupc(axis, horizon),
            "aupc_horizon": horizon,
            "cost_per_advance": series.cost_per_advance(axis),
            "cost_per_verified_point": series.cost_per_verified_point(axis),
            "total": total,
        }
    return {
        "axes": axes,
        "best": advances[-1].score if advances else None,
        "best_evidence": evidence_label(advances[-1].evidence_level) if advances else None,
        "best_verified_oracle": series.best_verified_oracle(),
        "outcome_counts": {outcome.value: outcomes.count(outcome) for outcome in Outcome},
        "points": [
            {
                "evidence": evidence_label(point.evidence_level),
                "outcome": outcome.value,
                "point_id": point.point_id,
                "running_best": best,
            }
            for point, outcome, best in zip(
                series.points, outcomes, series.running_best(), strict=True
            )
        ],
    }


def _strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in cast(dict[str, object], value).values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            yield from _strings(child)


def _checked_dump(board: LossCurveDashboard) -> dict[str, object]:
    dump = board.model_dump(mode="json")
    for text in set(_strings(dump)):
        if find_leaks(text) or detect_credential(text) is not None:
            raise DashboardLeakError("a field holds a credential or private identifier")
    return dump


def _pending_cost(inbox: DecisionInbox) -> int:
    return sum(item.cost_usd_micros for item in inbox.pending())


def render_dashboard_json(board: LossCurveDashboard) -> str:
    payload = {
        "dashboard": _checked_dump(board),
        "derived": {
            "inbox": {
                "item_sha256": {item.item_id: item.sha256() for item in board.inbox.items},
                "pending": len(board.inbox.pending()),
                "pending_cost_usd_micros": _pending_cost(board.inbox),
            },
            "series": {series.series_id: _derived_series(board, series) for series in board.series},
        },
        "schema": SCHEMA,
    }
    return json.dumps(payload, sort_keys=True, indent=1, allow_nan=False) + "\n"


def load_dashboard_json(text: str) -> LossCurveDashboard:
    """Read an export back. Any difference from what this version would write is refused."""
    raw = strict_object(text, JSON_FILE)
    if raw.get("schema") != SCHEMA:
        raise DashboardError("unknown schema")
    board = LossCurveDashboard.model_validate_json(json.dumps(raw.get("dashboard")))
    if render_dashboard_json(board) != text:
        raise DashboardError("the export does not match its own data")
    return board


# Formatting ----------------------------------------------------------------


def _e(text: str) -> str:
    return html.escape(text, quote=True)


def _number(value: float) -> str:
    if value and not 1e-3 <= abs(value) < 1e9:
        return f"{value:.4g}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _score_text(value: float | None, metric: MetricSpec, missing: str = "none") -> str:
    return missing if value is None else f"{_number(value)} {metric.unit}".strip()


def _dollars(micros: int) -> str:
    whole, fraction = divmod(micros, 1_000_000)
    return f"${whole:,}.{f'{fraction:06d}'.rstrip('0').ljust(2, '0')}"


def _cost_text(value: float | None, axis: CostAxis) -> str:
    if value is None:
        return "n/a"
    if axis is CostAxis.USD:
        return f"${value:,.2f}" if value >= 1 or not value else f"${value:.4g}"
    if axis is CostAxis.TOKENS:
        return f"{value:,.0f}"
    seconds = round(value)
    if seconds < 60:
        return f"{value:.3g}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600:,}h {seconds % 3600 // 60:02d}m"


def _time_text(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC")


def _words(value: StrEnum) -> str:
    return value.value.replace("_", " ").replace("pr override", "PR override")


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


# Chart ---------------------------------------------------------------------

type Tones = dict[tuple[str, str], int]

_WIDTH, _HEIGHT = 760, 372
_LEFT, _RIGHT, _TOP, _BOTTOM = 66, 744, 16, 292
_RAIL = 314  # Failed attempts have no score. They sit on this line at their cost.
_AXIS_NAME = {CostAxis.USD: "Spend", CostAxis.WALL_S: "Wall clock", CostAxis.TOKENS: "Tokens"}


@dataclass(frozen=True)
class _Scale:
    low: float
    high: float
    start: float
    end: float

    def __call__(self, value: float) -> str:
        share = (value - self.low) / (self.high - self.low)
        return f"{self.start + share * (self.end - self.start):.2f}"


def _ticks(low: float, high: float) -> list[float]:
    """Round values within the range, at most eight."""
    rough = (high - low) / 5
    power = 10.0 ** math.floor(math.log10(rough))
    step = next((m * power for m in (1, 2, 5) if m * power >= rough), 10 * power)
    first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
    return [n * step for n in range(first, min(last, first + 7) + 1)]


def _axis_unit(axis: CostAxis, high: float) -> tuple[float, str]:
    if axis is CostAxis.WALL_S:
        if high >= 7200:
            return 3600.0, "hours"
        return (60.0, "minutes") if high >= 120 else (1.0, "seconds")
    if axis is CostAxis.TOKENS:
        if high >= 1e6:
            return 1e6, "millions"
        return (1e3, "thousands") if high >= 1e4 else (1.0, "")
    return 1.0, "USD"


def _segment(tone: str, oracle: bool, x1: str, x2: str, at: str) -> str:
    weak = "" if oracle else " weak"
    return f'<line class="step{weak} {tone}" x1="{x1}" x2="{x2}" y1="{at}" y2="{at}"/>'


def _series_marks(
    series: FrontierSeries, tone: str, axis: CostAxis, x: _Scale, y: _Scale
) -> tuple[list[str], list[str]]:
    """The frontier step line, and one mark per attempt."""
    metric = series.metric
    lines, marks = list[str](), list[str]()
    since, level, oracle = 0.0, metric.baseline, False
    for point, outcome in zip(series.points, series.outcomes(), strict=True):
        cost = cast(float, point.cost(axis))
        px = x(cost)
        tip = (
            f"{series.ablation_group}, {series.model_version}: {point.point_id}, "
            f"{_words(outcome)}, {_score_text(point.score, metric, _words(point.verdict))}, "
            f"{evidence_label(point.evidence_level)}, {_cost_text(cost, axis)}"
        )
        title = f"<title>{_e(tip)}</title>"
        if point.score is None:
            left, right = f"{float(px) - 4:.2f}", f"{float(px) + 4:.2f}"
            top, bottom = _RAIL - 4, _RAIL + 4
            path = f"M{left} {top}L{right} {bottom}M{left} {bottom}L{right} {top}"
            marks.append(f'<path class="fail {tone}" d="{path}">{title}</path>')
            continue
        py = y(point.score)
        if outcome is Outcome.ADVANCE:
            lines.append(_segment(tone, oracle, x(since), px, y(level)))
            lines.append(
                f'<line class="step {tone}" x1="{px}" x2="{px}" y1="{y(level)}" y2="{py}"/>'
            )
            since, level = cost, point.score
            oracle = point.evidence_level is EvidenceLevel.VERIFIED_ORACLE
        marks.append(
            f'<circle class="{outcome.value} {tone}" cx="{px}" cy="{py}" r="4">{title}</circle>'
        )
    end = x(cast(float, series.total_cost(axis)))
    lines.append(_segment(tone, oracle, x(since), end, y(level)))
    return lines, marks


def _svg(panel: Sequence[FrontierSeries], tones: Tones, axis: CostAxis, kind: RunKind) -> str:
    metric = panel[0].metric
    # If every cost is zero, any positive width will do: all marks sit at the origin.
    x_max = max(cast(float, series.total_cost(axis)) for series in panel) or 1.0
    values = [p.score for s in panel for p in s.points if p.score is not None]
    values += [metric.baseline, metric.target]
    pad = (max(values) - min(values)) * 0.06
    low, high = min(values) - pad, max(values) + pad
    x, y = _Scale(0.0, x_max, _LEFT, _RIGHT), _Scale(low, high, _BOTTOM, _TOP)
    divisor, unit = _axis_unit(axis, x_max)
    axis_name = "cumulative " + _AXIS_NAME[axis].lower() + (f", {unit}" if unit else "")
    name = f"{_words(kind)}: {metric.name} against {axis_name}"
    out = [f'<svg viewBox="0 0 {_WIDTH} {_HEIGHT}" role="img" aria-label="{_e(name)}">']
    for tick in _ticks(low, high):
        at = y(tick)
        out.append(f'<line class="grid" x1="{_LEFT}" x2="{_RIGHT}" y1="{at}" y2="{at}"/>')
        out.append(f'<text class="end" x="{_LEFT - 9}" y="{at}" dy="4">{_number(tick)}</text>')
    for tick in _ticks(0.0, x_max / divisor):
        at = x(tick * divisor)
        out.append(f'<line class="stub" x1="{at}" x2="{at}" y1="{_RAIL + 12}" y2="{_RAIL + 17}"/>')
        out.append(f'<text class="mid" x="{at}" y="{_RAIL + 31}">{_number(tick)}</text>')
    out.append(f'<text class="end" x="{_RIGHT}" y="{_HEIGHT - 7}">{_e(axis_name)}</text>')
    for label, value in (("target", metric.target), ("baseline", metric.baseline)):
        at = y(value)
        out.append(f'<line class="ref" x1="{_LEFT}" x2="{_RIGHT}" y1="{at}" y2="{at}"/>')
        out.append(f'<text class="end" x="{_RIGHT}" y="{at}" dy="-5">{label}</text>')
    out.append(f'<line class="rail" x1="{_LEFT}" x2="{_RIGHT}" y1="{_RAIL}" y2="{_RAIL}"/>')
    out.append(f'<text class="end" x="{_LEFT - 9}" y="{_RAIL}" dy="4">failed</text>')
    marks = list[str]()
    for series in panel:
        lines, points = _series_marks(series, f"t{tones[series.arm]}", axis, x, y)
        out += lines
        marks += points
    return "".join([*out, *marks, "</svg>"])


# Page ----------------------------------------------------------------------


def _table(head: Sequence[str], rows: Iterable[str], style: str = "") -> str:
    cells = "".join(f'<th scope="col">{cell}</th>' for cell in head)
    return (
        f'<div class="scroll" tabindex="0"><table class="{style}"><thead><tr>{cells}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _cells(cells: Iterable[str]) -> str:
    return "".join(f"<td>{_e(cell)}</td>" for cell in cells)


def _summary(
    board: LossCurveDashboard,
    panel: Sequence[FrontierSeries],
    tones: Tones,
    axis: CostAxis,
    kind: RunKind,
) -> str:
    rows = list[str]()
    horizon = board.horizon(kind, axis)
    for series in panel:
        outcomes, advances = series.outcomes(), series.advances()
        total = series.total_cost(axis)
        aupc = series.aupc(axis, horizon)
        cells = (
            _score_text(advances[-1].score if advances else None, series.metric),
            evidence_label(advances[-1].evidence_level) if advances else "no gain",
            _score_text(series.best_verified_oracle(), series.metric),
            "n/a" if aupc is None else f"{aupc:.3f}",
            " / ".join(str(outcomes.count(outcome)) for outcome in Outcome),
            "not metered" if total is None else _cost_text(total, axis),
            _cost_text(series.cost_per_verified_point(axis), axis),
        )
        rows.append(
            f'<tr><th scope="row"><i class="key t{tones[series.arm]}"></i>'
            f"{_e(series.ablation_group)}<small>{_e(series.model_version)}</small></th>"
            f"{_cells(cells)}</tr>"
        )
    head = (
        "Ablation",
        "Best",
        "Evidence",
        "Best E4",
        "AUPC",
        "Advance / no gain / failed",
        "Total cost",
        "Cost per pass",
    )
    if horizon is None:
        note = "AUPC needs a recorded cost."
    elif horizon == 0:
        note = (
            "AUPC is undefined: a metered series recorded zero cost, so the shared horizon is zero."
        )
    else:
        reached = _cost_text(horizon, axis)
        note = f"AUPC runs to {reached}, the largest cost that every metered series reached."
    return f'{_table(head, rows)}<p class="fine">{_e(note)}</p>'


def _attempt_log(panel: Sequence[FrontierSeries]) -> str:
    rows = list[str]()
    for series in panel:
        for point, outcome in zip(series.points, series.outcomes(), strict=True):
            cells = (
                series.series_id,
                point.point_id,
                _words(outcome),
                _score_text(point.score, series.metric, _words(point.verdict)),
                evidence_label(point.evidence_level),
                *(_cost_text(point.cost(axis), axis) for axis in CostAxis),
                point.receipt_id or "none",
                point.note,
            )
            rows.append(f'<tr class="{outcome.value}">{_cells(cells)}</tr>')
    head = (
        "Series",
        "Attempt",
        "Outcome",
        "Score",
        "Evidence",
        "Spend",
        "Wall clock",
        "Tokens",
        "Receipt",
        "Note",
    )
    return (
        f"<details><summary>All {_count(len(rows), 'attempt')}, null results included</summary>"
        f"{_table(head, rows, 'log')}</details>"
    )


def _panel_html(board: LossCurveDashboard, kind: RunKind, tones: Tones) -> str:
    panel = board.panel(kind)
    heading = f"<h2>{_words(kind).capitalize()}</h2>"
    if not panel:
        return (
            f'<section class="panel">{heading}'
            f'<p class="empty">No {_words(kind)} runs recorded.</p></section>'
        )
    metric = panel[0].metric
    goal = "lower" if metric.direction is MetricDirection.MINIMIZE else "higher"
    unit = f" ({metric.unit})" if metric.unit else ""
    out = [
        f'<section class="panel">{heading}',
        f'<p class="sub">{_e(metric.name + unit)}, {goal} is better</p>',
    ]
    for axis in CostAxis:
        drawn = [series for series in panel if series.total_cost(axis) is not None]
        missing = [series.series_id for series in panel if series.total_cost(axis) is None]
        out.append(f'<div class="plot" data-axis="{axis.value}">')
        if drawn:
            out.append(f'<div class="scroll" tabindex="0">{_svg(drawn, tones, axis, kind)}</div>')
        if missing:
            text = f"Not drawn, no {_AXIS_NAME[axis].lower()} recorded: {', '.join(missing)}"
            out.append(f'<p class="empty">{_e(text)}</p>')
        out.append(f"{_summary(board, panel, tones, axis, kind)}</div>")
    return "".join([*out, _attempt_log(panel), "</section>"])


_ACTIONS = {
    DecisionStatus.APPROVED: ("a", "Approve"),
    DecisionStatus.REJECTED: ("r", "Reject"),
    DecisionStatus.DEFERRED: ("d", "Defer"),
    DecisionStatus.PENDING: ("o", "Reopen"),
}


def _copy_button(key: str, label: str, payload: str, said: str, style: str = "") -> str:
    return (
        f'<button type="button" class="act {style}" data-key="{key}" data-copy="{_e(payload)}" '
        f'data-said="{_e(said)}">{label}<kbd>{key}</kbd></button>'
    )


def _item_html(item: DecisionItem) -> str:
    facts = [("Do", item.recommendation), ("Impact", item.impact)]
    if item.context:
        facts.append(("Why", item.context))
    if item.decided_at is not None:
        decided = f"{_words(item.status).capitalize()} {_time_text(item.decided_at)}"
        facts.append(("Status", f"{decided}. {item.decision_note}".strip()))
    due = f"due {_time_text(item.deadline)}" if item.deadline else "no deadline"
    state = "open" if item.is_open else "decided"
    out = [
        f'<li class="item u{item.urgency}" tabindex="-1" '
        f'data-category="{item.category.value}" data-state="{state}">',
        f'<div class="row"><span class="urgency">P{item.urgency}</span>',
        f'<h3>{_e(item.title)}</h3><span class="cost">{_dollars(item.cost_usd_micros)}</span>',
        f'<p class="meta">{_words(item.category)}, {_words(item.status)}, {due}</p></div>',
        '<div class="detail"><dl>',
        *(f"<dt>{label}</dt><dd>{_e(text)}</dd>" for label, text in facts),
        "</dl>",
    ]
    if item.command:
        out.append(f"<pre><code>{_e(item.command)}</code></pre>")
    if item.receipts:
        links = (
            f'<li><a href="{_e(link.href)}" rel="noopener noreferrer">{_e(link.label)}</a></li>'
            for link in item.receipts
        )
        out.append(f'<ul class="links">{"".join(links)}</ul>')
    buttons = list[str]()
    for status in TRANSITIONS[item.status]:
        key, label = _ACTIONS[status]
        style = "primary" if status is DecisionStatus.APPROVED else ""
        said = f"{label} receipt copied for {item.item_id}"
        buttons.append(_copy_button(key, label, decision_receipt(item, status), said, style))
    if item.command:
        said = f"Command copied for {item.item_id}"
        buttons.append(_copy_button("c", "Copy command", item.command, said))
    if buttons:
        out.append(f'<div class="acts">{"".join(buttons)}</div>')
    return "".join([*out, "</div></li>"])


def _chip(group: str, value: str, label: str, count: int | None = None) -> str:
    number = "" if count is None else f" <b>{count}</b>"
    return (
        f'<button type="button" class="chip" data-group="{group}" data-value="{value}" '
        f'aria-pressed="false">{_e(label)}{number}</button>'
    )


def _chips(label: str, chips: Iterable[str]) -> str:
    return f'<div class="chips" role="group" aria-label="{label}">{"".join(chips)}</div>'


def _inbox_html(inbox: DecisionInbox) -> str:
    items = inbox.items
    if not items:
        return (
            '<section class="inbox"><h2>Decisions</h2>'
            '<p class="empty">Nothing needs a decision.</p></section>'
        )
    opened = len(inbox.open_items())
    states = (("open", opened), ("decided", len(items) - opened), ("all", len(items)))
    used = {item.category for item in items}
    categories = [
        _chip("category", category.value, _sentence(_words(category)))
        for category in DecisionCategory
        if category in used
    ]
    return "".join(
        [
            '<section class="inbox"><h2>Decisions</h2>',
            _chips("Filter by state", (_chip("state", s, s.capitalize(), n) for s, n in states)),
            _chips("Filter by type", [_chip("category", "all", "Any type"), *categories]),
            '<ol class="items">',
            *(_item_html(item) for item in items),
            '</ol><p class="empty" id="none" hidden>No decisions match these filters.</p>',
            '<p class="fine"><kbd>j</kbd><kbd>k</kbd>move between decisions. This page changes '
            "nothing: approve, reject, defer and reopen copy a receipt for the swarm to apply.</p>"
            "</section>",
        ]
    )


_TONES = ("e2b04a", "74b3ce", "e07a5f", "9bbf73", "c79bd2", "5fc2a8", "d9d2c3", "d98aa5")
assert len(_TONES) == MAX_ARMS

_CSS = """
:root{--bg:#1b1c1d;--raise:#242526;--line:#3d3d3b;--soft:#2c2d2d;--ink:#eeeae1;--dim:#aca698;
--hot:#ff7a59;--serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
--sans:system-ui,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
--mono:ui-monospace,"SFMono-Regular",Menlo,Consolas,monospace;color-scheme:dark}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans)}
h1,h2,h3,p,dl,dd,ol,ul,pre{margin:0;padding:0}
ol,ul{list-style:none}
header{display:flex;flex-wrap:wrap;gap:8px 32px;align-items:end;justify-content:space-between;
padding:28px 32px 18px;border-bottom:1px solid var(--ink)}
h1{font:400 30px/1.15 var(--serif);text-wrap:balance}
h2{font:400 21px/1.2 var(--serif)}
h3{font:600 14px/1.5 var(--sans);overflow-wrap:anywhere}
.sub,.meta,.fine,.empty,header p{color:var(--dim)}
header p{overflow-wrap:anywhere}
.fine{font-size:12px;margin-top:10px;max-width:70ch}
.empty{padding:18px 0}
main{display:grid;grid-template-columns:minmax(340px,5fr) minmax(0,8fr)}
main>*{min-width:0;padding:24px 32px 40px}
.inbox{border-right:1px solid var(--line)}
.panel+.panel{margin-top:36px;padding-top:24px;border-top:1px solid var(--line)}
button{font:inherit;color:inherit;background:none;border:1px solid var(--line);border-radius:2px;
cursor:pointer;min-height:32px;padding:4px 10px}
button:hover{border-color:var(--dim)}
:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.curves>.chips{margin-top:0}
.chip{font-size:12px;color:var(--dim)}
.chip b{font-family:var(--mono);font-weight:400}
.chip[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:var(--bg)}
html:not(.js) :is(.chips,.acts){display:none}
.items{margin-top:16px;border-top:1px solid var(--line)}
.item{border-bottom:1px solid var(--line)}
.row{display:grid;grid-template-columns:26px minmax(0,1fr) auto;gap:0 10px;padding:11px 10px}
.js .row{cursor:pointer}
.js .row:hover{background:var(--soft)}
.urgency,.cost{font:13px/21px var(--mono);font-variant-numeric:tabular-nums}
.urgency{color:var(--dim)}
.u0 .urgency{color:var(--hot);font-weight:700}
.meta{grid-column:2/-1;font-size:12px}
.item.on{background:var(--raise)}
.item:focus-visible{outline-offset:-2px}
.js .item:not(.on) .detail{display:none}
.detail{padding:2px 10px 16px 46px}
dl{display:grid;grid-template-columns:52px minmax(0,1fr);gap:6px 10px}
dt{color:var(--dim)}
dd{overflow-wrap:anywhere}
pre{margin-top:12px;padding:9px 11px;background:var(--bg);border:1px solid var(--line);
font:12px/1.5 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.links{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:10px}
a{color:var(--ink);text-underline-offset:3px}
.acts{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.primary{background:var(--ink);border-color:var(--ink);color:var(--bg);font-weight:600}
kbd{font:11px/1 var(--mono);margin-left:7px;opacity:.7}
.fine kbd{margin:0 5px 0 0;padding:1px 5px;border:1px solid var(--line);opacity:1}
.scroll{overflow-x:auto}
svg{display:block;width:100%;min-width:600px;margin-top:12px}
svg text{font:11px var(--mono);fill:var(--dim)}
.end{text-anchor:end}
.mid{text-anchor:middle}
.grid{stroke:var(--soft)}
.stub,.rail{stroke:var(--line)}
.ref{stroke:var(--dim);stroke-dasharray:1 4}
.step{stroke:var(--tone);stroke-width:2}
.step.weak{stroke-dasharray:5 4}
circle{stroke:var(--tone);stroke-width:1.5}
circle.advance{fill:var(--tone)}
circle.no_gain{fill:var(--bg)}
path.fail{fill:none;stroke:var(--tone);stroke-width:1.5}
.legend{display:flex;flex-wrap:wrap;gap:4px 20px;color:var(--dim);font-size:12px;margin:14px 0 24px}
.legend svg{display:inline-block;width:26px;min-width:0;height:10px;margin:0 7px 0 0;--tone:var(--ink)}
.key{display:inline-block;width:14px;height:3px;margin-right:8px;vertical-align:middle;background:var(--tone)}
table{border-collapse:collapse;width:100%;margin-top:10px;font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:7px 14px 7px 0;text-align:left;vertical-align:top;border-bottom:1px solid var(--soft);white-space:nowrap}
thead th{color:var(--dim);font-weight:400;border-color:var(--line);white-space:normal;vertical-align:bottom}
tbody th{font-weight:600}
tbody th small{display:block;margin-left:22px;font-weight:400;color:var(--dim)}
td{font-family:var(--mono)}
.log .failed td,.log .no_gain td{color:var(--dim)}
.log td:last-child{white-space:normal;min-width:200px;font-family:var(--sans)}
details{margin-top:14px}
summary{cursor:pointer;padding:6px 0}
#said{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);max-width:90vw;padding:9px 16px;
background:var(--ink);color:var(--bg);border-radius:2px}
#said:empty{padding:0}
@media(max-width:1000px){main{grid-template-columns:minmax(0,1fr)}
.inbox{border-right:0;border-bottom:1px solid var(--line)}
header,main>*{padding-left:18px;padding-right:18px}
.detail{padding-left:10px}}
""" + "".join(f".t{index}{{--tone:#{tone}}}\n" for index, tone in enumerate(_TONES))

_JS = """
(function () {
  "use strict";
  var all = function (query) { return Array.from(document.querySelectorAll(query)); };
  var items = all(".item"), chips = all(".chip"), plots = all(".plot");
  var said = document.getElementById("said"), none = document.getElementById("none");
  var pick = { state: "open", category: "all", axis: "" };
  var current = null, timer = 0;
  document.documentElement.classList.add("js");

  function say(text) {
    said.textContent = text;
    clearTimeout(timer);
    timer = setTimeout(function () { said.textContent = ""; }, 2600);
  }
  function visible() { return items.filter(function (item) { return !item.hidden; }); }
  function select(item, focus) {
    if (current) { current.classList.remove("on"); current.removeAttribute("aria-current"); }
    current = item || null;
    if (!current) { return; }
    current.classList.add("on");
    current.setAttribute("aria-current", "true");
    if (focus) { current.focus({ preventScroll: true }); current.scrollIntoView({ block: "nearest" }); }
  }
  function refresh() {
    chips.forEach(function (chip) {
      chip.setAttribute("aria-pressed", String(pick[chip.dataset.group] === chip.dataset.value));
    });
    plots.forEach(function (plot) { plot.hidden = plot.dataset.axis !== pick.axis; });
    items.forEach(function (item) {
      item.hidden = (pick.state !== "all" && item.dataset.state !== pick.state) ||
        (pick.category !== "all" && item.dataset.category !== pick.category);
    });
    var shown = visible();
    if (none) { none.hidden = shown.length > 0; }
    if (!shown.includes(current)) { select(shown[0], false); }
  }
  function fallback(text) {
    var area = document.createElement("textarea"), back = document.activeElement, ok = false;
    area.value = text;
    area.readOnly = true;
    document.body.appendChild(area);
    area.select();
    try { ok = document.execCommand("copy"); } catch (error) { ok = false; }
    area.remove();
    if (back) { back.focus({ preventScroll: true }); }
    return ok;
  }
  function copy(button) {
    var text = button.dataset.copy;
    var report = function (ok) { say(ok ? button.dataset.said : "Copy failed: the browser blocked it"); };
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text).then(
        function () { report(true); }, function () { report(fallback(text)); });
    } else { report(fallback(text)); }
  }

  chips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      pick[chip.dataset.group] = chip.dataset.value;
      refresh();
    });
  });
  all(".act").forEach(function (button) {
    button.addEventListener("click", function () { copy(button); });
  });
  items.forEach(function (item) {
    item.querySelector(".row").addEventListener("click", function () { select(item, true); });
  });
  document.addEventListener("keydown", function (event) {
    if (event.ctrlKey || event.metaKey || event.altKey) { return; }
    if (event.key === "j" || event.key === "k") {
      var shown = visible();
      var next = shown[shown.indexOf(current) + (event.key === "j" ? 1 : -1)] || current;
      if (next) { event.preventDefault(); select(next, true); }
    } else if (current && !event.repeat && /^[a-z]$/.test(event.key)) {
      var button = current.querySelector('.act[data-key="' + event.key + '"]');
      if (button) { event.preventDefault(); copy(button); }
    }
  });
  var first = chips.find(function (chip) { return chip.dataset.group === "axis"; });
  if (first) { pick.axis = first.dataset.value; }
  refresh();
})();
"""


def _legend(shape: str, label: str) -> str:
    return f'<span><svg viewBox="0 0 26 10" aria-hidden="true">{shape}</svg>{label}</span>'


_LEGEND = "".join(
    [
        '<div class="legend">',
        _legend('<line class="step" x1="0" x2="26" y1="5" y2="5"/>', "Frontier held by E4"),
        _legend(
            '<line class="step weak" x1="0" x2="26" y1="5" y2="5"/>',
            "Baseline or weaker evidence",
        ),
        _legend('<circle class="advance" cx="13" cy="5" r="4"/>', "Advance"),
        _legend('<circle class="no_gain" cx="13" cy="5" r="4"/>', "Pass, no gain"),
        _legend('<path class="fail" d="M9 1L17 9M9 9L17 1"/>', "Failed, no score"),
        "</div>",
    ]
)


def _csp_hash(text: str) -> str:
    return f"'sha256-{base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()}'"


def render_dashboard_html(board: LossCurveDashboard) -> str:
    """One HTML file without external requests. Works from disk, and readable without scripts."""
    _checked_dump(board)
    tones = {arm: tone for tone, arm in enumerate(sorted({s.arm for s in board.series}))}
    pending = len(board.inbox.pending())
    waiting = (
        f"{_count(pending, 'decision')} waiting, {_dollars(_pending_cost(board.inbox))} in total"
        if pending
        else "No decisions waiting"
    )
    axes = [
        axis
        for axis in CostAxis
        if any(series.total_cost(axis) is not None for series in board.series)
    ]
    switch = _chips("Cost axis", (_chip("axis", axis.value, _AXIS_NAME[axis]) for axis in axes))
    policy = (
        f"default-src 'none'; style-src {_csp_hash(_CSS)}; script-src {_csp_hash(_JS)}; "
        "base-uri 'none'; form-action 'none'"
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(board.title)}</title><style>{_CSS}</style></head><body>"
        f"<header><div><h1>{_e(board.title)}</h1><p>{waiting}</p></div>"
        f"<p>{_e(board.source)}<br>As of {_time_text(board.as_of)}</p></header><main>"
        f'{_inbox_html(board.inbox)}<div class="curves">'
        f"{switch if axes else ''}{_LEGEND if board.series else ''}"
        f"{''.join(_panel_html(board, kind, tones) for kind in RunKind)}</div></main>"
        f'<div id="said" role="status"></div><script>{_JS}</script></body></html>\n'
    )


# Export --------------------------------------------------------------------


def export_dashboard(board: LossCurveDashboard, output: Path) -> None:
    """Write both files to the new directory ``output`` in one step, or nothing at all."""
    files = {
        JSON_FILE: render_dashboard_json(board).encode(),
        HTML_FILE: render_dashboard_html(board).encode(),
    }
    publish(files, output)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write("usage: loss_curve_inbox INPUT.json OUTPUT_DIR\n")
        return 2
    try:
        with Path(args[0]).open("rb") as handle:
            data = handle.read(MAX_JSON_BYTES + 1)
        if len(data) > MAX_JSON_BYTES:
            raise DashboardError("the input is too large")
        strict_object(data, "input")
        export_dashboard(LossCurveDashboard.model_validate_json(data), Path(args[1]))
    except OSError:
        sys.stderr.write("error: the input cannot be read\n")
        return 1
    except ValueError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
