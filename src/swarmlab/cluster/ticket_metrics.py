"""Run metrics from the ticket journal plus facts the store cannot know.

Definitions follow section 8 of the ticket swarm spec. A rate with nothing to divide by
is ``None``, never zero.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise

from swarmlab.cluster._ticket_bounded import require_bounded_str, require_finite_float
from swarmlab.cluster.ticket_store import Record, State, TicketStore

__all__ = [
    "MAX_EXTERNAL_SPEND_ITEMS",
    "MAX_METRICS_CALLS",
    "MAX_METRICS_REVERTS",
    "MAX_METRICS_SPEND_USD",
    "MAX_METRICS_TICKETS",
    "MAX_REPORT_BYTES",
    "MAX_RUN_ELAPSED_SECONDS",
    "REVERT_WINDOW_SECONDS",
    "ExternalSpend",
    "MetricsReport",
    "QueueAge",
    "Revert",
    "build_report",
    "render_report",
]

REVERT_WINDOW_SECONDS = 14 * 24 * 3600
MAX_METRICS_CALLS = 100_000
MAX_EXTERNAL_SPEND_ITEMS = 10_000
MAX_METRICS_TICKETS = 100_000
MAX_METRICS_REVERTS = 100_000
MAX_METRICS_SPEND_USD = 1_000_000_000.0
MAX_RUN_ELAPSED_SECONDS = 10 * 365 * 24 * 3600.0
MAX_REPORT_BYTES = 1 * 1024 * 1024
MAX_LABEL_BYTES = 512
_QUEUES = (State.CHECKING, State.REVIEW, State.MERGE_READY, State.BATCHED)


@dataclass(frozen=True)
class Revert:
    """A merged ticket that was reverted or hot-fixed at ``at`` (store clock seconds)."""

    ticket_id: str
    at: float


@dataclass(frozen=True)
class ExternalSpend:
    """Spend outside the store's model intents, such as planning calls."""

    label: str
    list_usd: float
    cash_usd: float


@dataclass(frozen=True)
class QueueAge:
    """Nearest-rank wait times in seconds. Tickets still waiting count up to the report."""

    count: int
    p50: float | None
    p95: float | None


@dataclass(frozen=True)
class MetricsReport:
    elapsed_seconds: float
    submitted: int
    reviewed: int
    passed_checks: int
    merged: int
    merged_per_hour: float | None
    list_usd: float
    # None when some model calls have no known cash cost.
    cash_usd: float | None
    calls_without_cash: int
    list_usd_per_merge: float | None
    cash_usd_per_merge: float | None
    reworked: int
    rework_rate: float | None
    reverted: int
    revert_rate: float | None
    bad_tickets: int
    bad_ticket_rate: float | None
    escaped: int
    escape_rate: float | None
    queue_age: dict[str, QueueAge]

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def _ratio(part: float, whole: float) -> float | None:
    if whole <= 0:
        return None
    result = part / whole
    if not math.isfinite(result):
        raise ValueError("non-finite metric ratio")
    return result


def _queue_age(waits: Sequence[float]) -> QueueAge:
    ordered = sorted(waits)

    def rank(percent: int) -> float | None:
        if not ordered:
            return None
        return ordered[max(0, math.ceil(percent * len(ordered) / 100) - 1)]

    return QueueAge(len(ordered), rank(50), rank(95))


def _waits(moves: Mapping[str, list[Record]], ended_at: float) -> dict[str, QueueAge]:
    waits: dict[str, list[float]] = {state.value: [] for state in _QUEUES}
    approval_to_merge: list[float] = []
    for records in moves.values():
        ends: list[tuple[str, float]] = []
        for record in records:
            target = record.body.get("to")
            if not isinstance(target, str):
                raise ValueError("state journal record missing string target")
            at = require_finite_float(record.at, "record.at")
            ends.append((target, at))
        for (state, start), (_, end) in pairwise([*ends, ("", ended_at)]):
            if state in waits:
                delta = end - start
                if not math.isfinite(delta):
                    raise ValueError("non-finite wait duration")
                waits[state].append(max(0.0, delta))
        approved: float | None = None
        for record, (target, at) in zip(records, ends, strict=True):
            if record.body == {"from": State.REVIEW.value, "to": State.MERGE_READY.value}:
                approved = at
            elif target not in (State.MERGE_READY, State.BATCHED):
                if target == State.MERGED and approved is not None:
                    delta = at - approved
                    if not math.isfinite(delta):
                        raise ValueError("non-finite approval wait duration")
                    approval_to_merge.append(max(0.0, delta))
                # Merged, or the approval no longer counts.
                approved = None
        if approved is not None:
            delta = ended_at - approved
            if not math.isfinite(delta):
                raise ValueError("non-finite approval wait duration")
            approval_to_merge.append(max(0.0, delta))
    ages = {state: _queue_age(values) for state, values in waits.items()}
    return {**ages, "approval_to_merge": _queue_age(approval_to_merge)}


def build_report(
    store: TicketStore,
    *,
    started_at: float,
    ended_at: float,
    cash_usd_by_call: Mapping[str, float] | None = None,
    external_spend: Sequence[ExternalSpend] = (),
    rejected_at_admission: Collection[str] = (),
    reverts: Sequence[Revert] = (),
) -> MetricsReport:
    """Compute the run's metrics.

    ``started_at`` and ``ended_at`` bound the whole run, idle time included.
    ``cash_usd_by_call`` maps model intent keys to money paid. The store holds only the
    list-price equivalent, so a call missing from the map makes total cash unknown.
    """
    start_s = require_finite_float(started_at, "started_at")
    end_s = require_finite_float(ended_at, "ended_at")
    elapsed = end_s - start_s
    if not math.isfinite(elapsed) or elapsed < 0 or elapsed > MAX_RUN_ELAPSED_SECONDS:
        raise ValueError("run must end at or after its start within supported elapsed range")
    cash_by_call = cash_usd_by_call or {}
    if len(cash_by_call) > MAX_METRICS_CALLS:
        raise ValueError(f"cash_usd_by_call exceeds {MAX_METRICS_CALLS} entries")
    if len(external_spend) > MAX_EXTERNAL_SPEND_ITEMS:
        raise ValueError(f"external_spend exceeds {MAX_EXTERNAL_SPEND_ITEMS} entries")
    if len(rejected_at_admission) > MAX_METRICS_TICKETS:
        raise ValueError(f"rejected_at_admission exceeds {MAX_METRICS_TICKETS} entries")
    if len(reverts) > MAX_METRICS_REVERTS:
        raise ValueError(f"reverts exceeds {MAX_METRICS_REVERTS} entries")

    validated_cash: dict[str, float] = {}
    for call_key, amount in cash_by_call.items():
        require_bounded_str(call_key, "call key", max_bytes=MAX_LABEL_BYTES, allow_newlines=False)
        validated_cash[call_key] = require_finite_float(
            amount, "spend", min_value=0.0, max_value=MAX_METRICS_SPEND_USD
        )
    validated_external: list[tuple[float, float]] = []
    for item in external_spend:
        require_bounded_str(item.label, "external_spend.label", max_bytes=MAX_LABEL_BYTES)
        list_val = require_finite_float(
            item.list_usd, "external_spend.list_usd", min_value=0.0, max_value=MAX_METRICS_SPEND_USD
        )
        cash_val = require_finite_float(
            item.cash_usd, "external_spend.cash_usd", min_value=0.0, max_value=MAX_METRICS_SPEND_USD
        )
        validated_external.append((list_val, cash_val))
    validated_reverts: list[tuple[str, float]] = []
    for rev in reverts:
        require_bounded_str(
            rev.ticket_id, "revert.ticket_id", max_bytes=MAX_LABEL_BYTES, allow_newlines=False
        )
        validated_reverts.append((rev.ticket_id, require_finite_float(rev.at, "revert.at")))
    for ticket_id in rejected_at_admission:
        require_bounded_str(
            ticket_id, "rejected_at_admission", max_bytes=MAX_LABEL_BYTES, allow_newlines=False
        )

    moves: dict[str, list[Record]] = {}
    for record in store.records("state"):
        moves.setdefault(record.ticket_id, []).append(record)
    merged_at = {
        ticket: require_finite_float(record.at, "merged_at")
        for ticket, records in moves.items()
        for record in records
        if record.body.get("to") == State.MERGED
    }
    entries = store.entries()
    # Tickets merged before the journal existed count as merges, but their time is unknown.
    merged = len(merged_at.keys() | {e.ticket.id for e in entries if e.state is State.MERGED})

    reviews = store.records("review")
    reviewed = {r.ticket_id for r in reviews}
    # Only tickets that failed the full gate alone. A clash between two good tickets is not one.
    escaped = {r.ticket_id for r in store.records("batch_failed")}
    sent_back = {r.ticket_id for r in reviews if r.body.get("verdict") == "request_changes"}
    outdated = {r.ticket_id for r in store.records("recheck_failed")}
    reworked = reviewed & (sent_back | escaped | outdated)
    passed_checks = {
        ticket
        for ticket, records in moves.items()
        if any(r.body.get("to") == State.REVIEW for r in records)
    }
    # Held and failed tickets both wait for the planner, whatever the reason.
    returned = {
        ticket
        for ticket, records in moves.items()
        if any(r.body.get("to") in (State.HELD, State.FAILED) for r in records)
    }
    rejected = set(rejected_at_admission)
    submitted = {e.ticket.id for e in entries} | rejected
    bad = returned | rejected
    reverted = {
        tid
        for tid, rev_at in validated_reverts
        if tid in merged_at and 0 <= rev_at - merged_at[tid] <= REVERT_WINDOW_SECONDS
    }

    charges = store.charges()
    list_usd = sum(c.cents for c in charges) / 100 + sum(lv for lv, _ in validated_external)
    if not math.isfinite(list_usd) or list_usd < 0:
        raise ValueError("list_usd must be finite and non-negative")
    unknown = sum(c.key not in validated_cash for c in charges)
    cash_usd = (
        None
        if unknown
        else sum(validated_cash[c.key] for c in charges) + sum(cv for _, cv in validated_external)
    )
    if cash_usd is not None and (not math.isfinite(cash_usd) or cash_usd < 0):
        raise ValueError("cash_usd must be finite and non-negative")
    return MetricsReport(
        elapsed_seconds=elapsed,
        submitted=len(submitted),
        reviewed=len(reviewed),
        passed_checks=len(passed_checks),
        merged=merged,
        merged_per_hour=_ratio(merged * 3600, elapsed),
        list_usd=list_usd,
        cash_usd=cash_usd,
        calls_without_cash=unknown,
        list_usd_per_merge=_ratio(list_usd, merged),
        cash_usd_per_merge=None if cash_usd is None else _ratio(cash_usd, merged),
        reworked=len(reworked),
        rework_rate=_ratio(len(reworked), len(reviewed)),
        reverted=len(reverted),
        revert_rate=_ratio(len(reverted), merged),
        bad_tickets=len(bad),
        bad_ticket_rate=_ratio(len(bad), len(submitted)),
        escaped=len(escaped),
        escape_rate=_ratio(len(escaped), len(passed_checks)),
        queue_age=_waits(moves, end_s),
    )


def render_report(report: MetricsReport) -> str:
    """Render the report as plain text."""

    def finite_opt(value: float | None, name: str) -> float | None:
        return None if value is None else require_finite_float(value, name)

    def usd(value: float | None, name: str) -> str:
        checked = finite_opt(value, name)
        return "n/a" if checked is None else f"${checked:.2f}"

    def rate(value: float | None, part: int, whole: int, name: str) -> str:
        checked = finite_opt(value, name)
        return "n/a" if checked is None else f"{checked:.1%} ({part} of {whole})"

    def minutes(value: float | None, name: str) -> str:
        checked = finite_opt(value, name)
        return "n/a" if checked is None else f"{checked / 60:.1f} min"

    r = report
    elapsed = require_finite_float(r.elapsed_seconds, "elapsed_seconds", min_value=0.0)
    speed_val = finite_opt(r.merged_per_hour, "merged_per_hour")
    speed = "n/a" if speed_val is None else f"{speed_val:.2f}"
    lines = [
        f"Verified merged tickets per hour: {speed}",
        f"Merged: {r.merged} of {r.submitted} submitted in {elapsed / 3600:.2f} h",
        f"Cost per merge, list price: {usd(r.list_usd_per_merge, 'list_usd_per_merge')} "
        f"(total {usd(r.list_usd, 'list_usd')})",
        f"Cost per merge, cash: {usd(r.cash_usd_per_merge, 'cash_usd_per_merge')} "
        f"(total {usd(r.cash_usd, 'cash_usd')})",
        f"Rework rate: {rate(r.rework_rate, r.reworked, r.reviewed, 'rework_rate')}",
        f"Revert rate, 14 days: {rate(r.revert_rate, r.reverted, r.merged, 'revert_rate')}",
        f"Bad-ticket rate: {rate(r.bad_ticket_rate, r.bad_tickets, r.submitted, 'bad_ticket_rate')}",
        f"Escape rate: {rate(r.escape_rate, r.escaped, r.passed_checks, 'escape_rate')}",
    ]
    if r.calls_without_cash:
        lines.append(f"Model calls with unknown cash cost: {r.calls_without_cash}")
    lines.append("Queue age (p50, p95):")
    for name, age in r.queue_age.items():
        lines.append(
            f"  {name}: {minutes(age.p50, f'queue_age.{name}.p50')}, "
            f"{minutes(age.p95, f'queue_age.{name}.p95')} (n={age.count})"
        )
    rendered = "\n".join(lines) + "\n"
    if len(rendered.encode("utf-8")) > MAX_REPORT_BYTES:
        raise ValueError(f"rendered metrics report exceeds {MAX_REPORT_BYTES} bytes")
    return rendered
