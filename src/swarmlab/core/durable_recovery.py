"""Admission and the only state fold of the durable round journal.

The event log is authoritative. The host asks ``admit`` which facts a request may
record, writes them as events and folds each event through ``apply``. A reopened
journal folds the stored events the same way in ``rebuild``. Digests, prompts,
patches, workspaces and storage belong to the host.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import assert_never


@dataclass(frozen=True)
class Rules:
    agents: frozenset[str]
    cap: int
    strict: bool
    pause_limit: int


@dataclass(frozen=True)
class Slot:
    """An agent's turn in the open round: reserved, then staged or terminal."""

    kind: str
    ceiling: int = 0
    cost: int = 0
    status: str = ""


@dataclass(frozen=True)
class Round:
    """Totals up to now, plus the slots of the open round. No slot means untouched."""

    sku: str
    index: int = 0
    posts: int = 0
    spent: int = 0
    reserved: int = 0
    losses: int = 0
    pauses: int = 0
    paused: bool = False
    mixed: bool = False
    slots: Mapping[str, Slot] = field(default_factory=dict[str, Slot])

    def pending(self, agent: str) -> bool:
        return agent not in self.slots or self.slots[agent].kind == "reserved"


@dataclass(frozen=True)
class Reserved:
    agent: str
    ceiling: int


@dataclass(frozen=True)
class Settled:
    agent: str
    kind: str
    cost: int
    status: str = ""


@dataclass(frozen=True)
class Barrier:
    """Round ``index`` is sealed. The totals include it."""

    index: int
    posts: int
    spent: int
    losses: int


@dataclass(frozen=True)
class Paused:
    pass


@dataclass(frozen=True)
class Mixed:
    pass


@dataclass(frozen=True)
class Resumed:
    sku: str


type Fact = Reserved | Settled | Barrier | Paused | Mixed | Resumed


@dataclass(frozen=True)
class Reserve:
    index: int
    agent: str
    ceiling: int


@dataclass(frozen=True)
class Stage:
    """``repeat``: the host already holds this exact turn for the open round."""

    index: int
    agent: str
    cost: int
    sku: str
    losses: int
    repeat: bool = False


@dataclass(frozen=True)
class Terminal:
    index: int
    agent: str
    status: str
    cost: int


@dataclass(frozen=True)
class Seal:
    pass


@dataclass(frozen=True)
class Pause:
    pass


@dataclass(frozen=True)
class Replace:
    sku: str
    allow_mixed: bool


type Request = Reserve | Stage | Terminal | Seal | Pause | Replace


def admit(r: Round, request: Request, rules: Rules) -> tuple[Fact, ...]:
    """Return the facts to record, in order. A refusal raises.

    No facts means that nothing changes: an exact repeat, or a replacement that a
    strict run declines while it stays paused.
    """
    match request:
        # The upper limits below do not stop a negative amount, which would raise the budget.
        case Reserve(ceiling=amount) | Stage(cost=amount) | Terminal(cost=amount) if amount < 0:
            raise ValueError("negative amount")
        case Reserve(index, agent, ceiling):
            if index != r.index or agent not in rules.agents or not r.pending(agent) or r.paused:
                raise ValueError("turn not pending")
            if agent in r.slots:
                if r.slots[agent].ceiling != ceiling:
                    raise ValueError("reservation mismatch")
                return ()
            if r.spent + r.reserved + ceiling > rules.cap:
                raise ValueError("budget cap exceeded")
            return (Reserved(agent, ceiling),)
        case Stage(index, agent, cost, sku, losses, repeat):
            if repeat:
                return ()
            slot = r.slots.get(agent)
            if (
                r.paused
                or index != r.index
                or slot is None
                or slot.kind != "reserved"
                or cost > slot.ceiling
                or sku != r.sku
                or losses != r.losses
            ):
                raise ValueError("turn does not match active reservation or backend")
            return (Settled(agent, "staged", cost),)
        case Terminal(index, agent, status, cost):
            slot = r.slots.get(agent, Slot("free"))
            if index == r.index and (slot.kind, slot.status, slot.cost) == (
                "terminal",
                status,
                cost,
            ):
                return ()
            if (
                index != r.index
                or r.paused
                or agent not in rules.agents
                or not r.pending(agent)
                or cost > slot.ceiling
            ):
                raise ValueError("invalid terminal slot or cost")
            return (Settled(agent, "terminal", cost, status),)
        case Seal():
            if r.paused or any(r.pending(agent) for agent in rules.agents):
                raise ValueError("incomplete or paused round")
            staged = sum(slot.kind == "staged" for slot in r.slots.values())
            return (Barrier(r.index, r.posts + staged, r.spent, r.losses),)
        case Pause():
            if r.paused:
                raise ValueError("run already paused")
            if r.pauses >= rules.pause_limit:
                raise ValueError("round preemption limit exceeded")
            return (Paused(),)
        case Replace(sku, allow_mixed):
            if not r.paused:
                raise ValueError("run not paused")
            if sku == r.sku:
                return (Resumed(sku),)
            return () if rules.strict and not allow_mixed else (Mixed(), Resumed(sku))
        case _:
            assert_never(request)


def apply(r: Round, fact: Fact) -> Round:
    """Fold one recorded fact. Facts are not checked again, the log has the last word."""
    match fact:
        case Reserved(agent, ceiling):
            slots = {**r.slots, agent: Slot("reserved", ceiling)}
            return replace(r, reserved=r.reserved + ceiling, slots=slots)
        case Settled(agent, kind, cost, status):
            slot = r.slots.get(agent, Slot("free"))
            if kind == "staged" and slot.kind != "reserved":
                raise KeyError(agent)
            held = slot.ceiling if slot.kind == "reserved" else 0
            return replace(
                r,
                reserved=r.reserved - held,
                spent=r.spent + cost,
                slots={**r.slots, agent: Slot(kind, slot.ceiling, cost, status)},
            )
        case Barrier(index, posts, spent, losses):
            return Round(
                r.sku, index + 1, posts, spent, losses=losses, paused=r.paused, mixed=r.mixed
            )
        case Paused():
            return replace(r, paused=True, losses=r.losses + 1, pauses=r.pauses + 1)
        case Mixed():
            return replace(r, mixed=True)
        case Resumed(sku):
            return replace(r, paused=False, sku=sku)
        case _:
            assert_never(fact)


def rebuild(sku: str, sealed: Iterable[Fact], tail: Iterable[Fact]) -> Round:
    """State of a stored log.

    ``sealed`` summarizes the history up to the last barrier: that barrier, the last
    replacement and whether there ever was a mixed one. ``tail`` is everything after it.
    """
    r = Round(sku)
    for facts in (sealed, tail):
        for fact in facts:
            r = apply(r, fact)
    return r
