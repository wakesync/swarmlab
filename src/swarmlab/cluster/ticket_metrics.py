"""Run metrics from the ticket journal plus facts the store cannot know.

Definitions follow section 8 of the ticket swarm spec. A rate with nothing to divide by
is ``None``, never zero.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise

from swarmlab.cluster.ticket_store import Record, State, TicketStore

__all__ = [
    "REVERT_WINDOW_SECONDS",
    "ExternalSpend",
    "MetricsReport",
    "QueueAge",
    "Revert",
    "build_report",
    "render_report",
]

REVERT_WINDOW_SECONDS = 14 * 24 * 3600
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
    return part / whole if whole > 0 else None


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
        ends = [(r.body["to"], r.at) for r in records]
        for (state, start), (_, end) in pairwise([*ends, ("", ended_at)]):
            if state in waits:
                waits[state].append(max(0.0, end - start))
        approved: float | None = None
        for record in records:
            target = record.body["to"]
            if record.body == {"from": State.REVIEW.value, "to": State.MERGE_READY.value}:
                approved = record.at
            elif target not in (State.MERGE_READY, State.BATCHED):
                if target == State.MERGED and approved is not None:
                    approval_to_merge.append(max(0.0, record.at - approved))
                # Merged, or the approval no longer counts.
                approved = None
        if approved is not None:
            approval_to_merge.append(max(0.0, ended_at - approved))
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
    elapsed = ended_at - started_at
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("run must end at or after its start")
    cash_by_call = cash_usd_by_call or {}
    amounts = [*cash_by_call.values()]
    amounts += [v for s in external_spend for v in (s.list_usd, s.cash_usd)]
    if any(not math.isfinite(v) or v < 0 for v in amounts):
        raise ValueError("spend must be finite and non-negative")

    moves: dict[str, list[Record]] = {}
    for record in store.records("state"):
        moves.setdefault(record.ticket_id, []).append(record)
    merged_at = {
        ticket: record.at
        for ticket, records in moves.items()
        for record in records
        if record.body["to"] == State.MERGED
    }
    entries = store.entries()
    # Tickets merged before the journal existed count as merges, but their time is unknown.
    merged = len(merged_at.keys() | {e.ticket.id for e in entries if e.state is State.MERGED})

    reviews = store.records("review")
    reviewed = {r.ticket_id for r in reviews}
    # Only tickets that failed the full gate alone. A clash between two good tickets is not one.
    escaped = {r.ticket_id for r in store.records("batch_failed")}
    sent_back = {r.ticket_id for r in reviews if r.body["verdict"] == "request_changes"}
    outdated = {r.ticket_id for r in store.records("recheck_failed")}
    reworked = reviewed & (sent_back | escaped | outdated)
    passed_checks = {
        ticket
        for ticket, records in moves.items()
        if any(r.body["to"] == State.REVIEW for r in records)
    }
    # Held and failed tickets both wait for the planner, whatever the reason.
    returned = {
        ticket
        for ticket, records in moves.items()
        if any(r.body["to"] in (State.HELD, State.FAILED) for r in records)
    }
    rejected = set(rejected_at_admission)
    submitted = {e.ticket.id for e in entries} | rejected
    bad = returned | rejected
    reverted = {
        r.ticket_id
        for r in reverts
        if r.ticket_id in merged_at and 0 <= r.at - merged_at[r.ticket_id] <= REVERT_WINDOW_SECONDS
    }

    charges = store.charges()
    list_usd = sum(c.cents for c in charges) / 100 + sum(s.list_usd for s in external_spend)
    unknown = sum(c.key not in cash_by_call for c in charges)
    cash_usd = (
        None
        if unknown
        else sum(cash_by_call[c.key] for c in charges) + sum(s.cash_usd for s in external_spend)
    )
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
        queue_age=_waits(moves, ended_at),
    )


def render_report(report: MetricsReport) -> str:
    """Render the report as plain text."""

    def usd(value: float | None) -> str:
        return "n/a" if value is None else f"${value:.2f}"

    def rate(value: float | None, part: int, whole: int) -> str:
        return "n/a" if value is None else f"{value:.1%} ({part} of {whole})"

    def minutes(value: float | None) -> str:
        return "n/a" if value is None else f"{value / 60:.1f} min"

    r = report
    speed = "n/a" if r.merged_per_hour is None else f"{r.merged_per_hour:.2f}"
    lines = [
        f"Verified merged tickets per hour: {speed}",
        f"Merged: {r.merged} of {r.submitted} submitted in {r.elapsed_seconds / 3600:.2f} h",
        f"Cost per merge, list price: {usd(r.list_usd_per_merge)} (total {usd(r.list_usd)})",
        f"Cost per merge, cash: {usd(r.cash_usd_per_merge)} (total {usd(r.cash_usd)})",
        f"Rework rate: {rate(r.rework_rate, r.reworked, r.reviewed)}",
        f"Revert rate, 14 days: {rate(r.revert_rate, r.reverted, r.merged)}",
        f"Bad-ticket rate: {rate(r.bad_ticket_rate, r.bad_tickets, r.submitted)}",
        f"Escape rate: {rate(r.escape_rate, r.escaped, r.passed_checks)}",
    ]
    if r.calls_without_cash:
        lines.append(f"Model calls with unknown cash cost: {r.calls_without_cash}")
    lines.append("Queue age (p50, p95):")
    for name, age in r.queue_age.items():
        lines.append(f"  {name}: {minutes(age.p50)}, {minutes(age.p95)} (n={age.count})")
    return "\n".join(lines) + "\n"
