"""Witness policy and finite lifecycle for one immutable replay, serialized by permit."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Booking:
    host: str
    daemon: str
    base: str | None
    patch: str
    command: str

    def matches(self, observed: Booking) -> bool:
        return bool(self.daemon and self.host) and self == observed


def capacity(
    limit: int, slots: int, active: int, available: int | None, exclusive: bool, sessions: int
) -> bool:
    return (
        0 <= active < min(limit, slots)
        and (available is None or available > 0)
        and (not exclusive or sessions == 0)
    )


def retry_post(status: int | None, protocol_error: bool) -> bool:
    """Only explicit refusal before execution allows resending on this permit."""
    return status == 429 and not protocol_error


@dataclass(frozen=True)
class Tally:
    count: int
    enough: bool
    approved: bool


def tally(operators: Iterable[str], threshold: int, dissent: bool) -> Tally:
    count = len(set(operators))
    enough = count >= threshold >= 2
    return Tally(count, enough, enough and not dissent)


# Two physical hosts share one operator. The third is independent.
OPERATORS = {"a": "west", "b": "east", "c": "west"}
EVENTS = (
    *OPERATORS,
    "full",
    "execute",
    "restart",
    "move",
    "pass",
    "patch",
    "daemon",
    "host",
    "reject",
    "busy",
    "unknown",
    "retry",
)


@dataclass(frozen=True)
class State:
    phase: str = "idle"
    host: str = ""
    free: bool = True
    drift: str = ""
    origin: str = ""
    votes: frozenset[str] = frozenset()
    count: int = 0

    def violations(self) -> set[str]:
        checks = {
            "inv_capacity": self.free,
            "inv_binding": not self.drift,
            "inv_independence": self.count == len({OPERATORS[h] for h in self.votes}),
            "inv_threshold": (self.phase != "approved" or self.count >= 2)
            and (self.phase != "idle" or self.count < 2),
            "inv_retry": self.origin in ("", "busy"),
        }
        return {name for name, ok in checks.items() if not ok}


def transition(s: State, event: str) -> State:
    """Disabled actions stutter. Unknown POST outcome defers, never resends."""
    if (
        event == "retry"
        and s.phase in ("busy", "unknown", "approved", "rejected")
        and retry_post(429 if s.phase == "busy" else None, False)
    ):
        return replace(s, phase="booked", origin=s.phase)
    if s.phase == "idle" and (event in OPERATORS or event == "full"):
        free = event != "full"
        if capacity(1, 1, int(not free), None, False, 0):
            return replace(s, phase="booked", host=event if free else "a", free=free)
    pin = Booking(s.host, "original", "base", "patch", "cmd")
    observed = replace(
        pin,
        host="other" if event in ("move", "host") else pin.host,
        daemon="new" if event in ("restart", "daemon") else pin.daemon,
        patch="different" if event == "patch" else pin.patch,
    )
    if s.phase == "booked" and event in ("execute", "restart", "move"):
        if not pin.matches(observed):
            return replace(s, phase="fenced")
        return replace(s, phase="running", drift="" if observed == pin else event)
    if s.phase == "running":
        if event in ("busy", "unknown"):
            return replace(s, phase=event)
        if event in ("pass", "reject", "host", "patch", "daemon"):
            if not pin.matches(observed):
                return replace(s, phase="fenced")
            dissent = event == "reject"
            votes = s.votes if dissent else s.votes | {s.host}
            result = tally((OPERATORS[h] for h in votes), 2, dissent)
            phase = "approved" if result.approved else "rejected" if dissent else "idle"
            return State(
                phase,
                s.host,
                drift="" if observed == pin else event,
                votes=votes,
                count=result.count,
            )
    return s
