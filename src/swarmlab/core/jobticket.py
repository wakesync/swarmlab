"""JobTicket v2 bounded journal model. Nonces index a single fixed issuer.

Standalone spec-parity model with no runtime importer. Wrong receipts are
rejected messages here; production cluster/ticket_issuer.py also quarantines
conflicting pins and can transition to conflict_held.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

type Action = tuple[str, int]
KEYS = (1, 2)
OCCUPIED = ("held", "committed", "running", "closing")


@dataclass(frozen=True)
class Ticket:
    phase: str = "issued"
    heldAt: int = -1
    deadline: int = -1
    committedAt: int = -1
    execId: int = 0
    paidId: int = 0
    paidEpoch: int = -1
    launches: int = 0
    premature: bool = False
    deliveries: int = 0
    settlements: int = 0
    returns: int = 0

    def release(self) -> Ticket:
        return replace(self, phase="released", returns=self.returns + 1)


@dataclass(frozen=True)
class Journal:
    tickets: tuple[Ticket, ...] = (Ticket(), Ticket())
    epoch: int = 0
    now: int = 0
    online: bool = True
    slots: frozenset[int] = frozenset()
    vms: frozenset[int] = frozenset()
    pending: frozenset[int] = frozenset()
    receipts: frozenset[tuple[int, int]] = frozenset()
    rejectedLaunch: bool = False
    rejectedReceipt: bool = False
    duplicate: bool = False
    killed: bool = False

    def get(self, k: int) -> Ticket:
        return self.tickets[k - 1]

    def put(self, k: int, t: Ticket) -> Journal:
        return replace(self, tickets=tuple(t if i == k else self.get(i) for i in KEYS))


def _key(k: int) -> dict[str, list[object]]:
    return {"#tup": ["issuer", k]}


class Lifecycle:
    def initial(self) -> Journal:
        return Journal()

    def actions(self, state: Journal) -> Iterable[Action]:
        s = state
        yield "idle", 0
        if s.now < 13:
            yield "tick", 0
        if not s.online:
            if s.epoch < 4:
                yield "restart", 0
            return
        if s.epoch < 4:
            yield "crash", 0
        for k in KEYS:
            t = s.get(k)
            if t.phase == "issued" and not s.slots and 1 <= s.now < 6:
                yield "hold", k
            if t.phase == "held" and k not in s.vms:
                yield "release", k
                if 1 <= s.now < 6 and s.now < t.deadline:
                    yield "commit", k
            if t.phase == "committed":
                if k in s.vms:
                    yield "running", k
                elif not t.launches and s.now < t.deadline:
                    yield "launch", k
            if t.phase in ("committed", "running"):
                yield "closing", k
            if t.phase == "closing":
                yield "finalize", k
            if k in s.pending:
                yield "complete", k
            for offset, op in enumerate(("deliver", "conflict")):
                if (k, t.execId + offset) in s.receipts:
                    yield op, k

    def step(self, state: Journal, action: Action) -> Journal:
        s = state
        if action not in self.actions(s):
            raise ValueError("disabled action")
        op, k = action
        if op == "idle":
            return s
        if op == "crash":
            return replace(s, online=False, slots=frozenset())
        if op == "restart":
            for i in KEYS:
                t = s.get(i)
                if t.phase == "held":
                    s = s.put(i, t.release())
                elif t.phase == "committed" or (t.phase == "running" and i not in s.vms):
                    s = s.put(i, replace(t, phase="pending_review"))
            return replace(
                s,
                online=True,
                epoch=s.epoch + 1,
                slots=frozenset(i for i in KEYS if s.get(i).phase in OCCUPIED),
                vms=frozenset(i for i in s.vms if s.get(i).phase == "running"),
            )
        if op == "tick":
            now = s.now + 1
            for i in KEYS if s.online else ():
                t = s.get(i)
                if t.phase == "held" and now >= 6:
                    s = replace(s.put(i, t.release()), slots=s.slots - {i})
                elif t.phase in ("committed", "running") and now >= t.deadline:
                    s = s.put(i, replace(t, phase="closing"))
            return replace(
                s,
                now=now,
                killed=s.killed or any(s.get(i).deadline == now for i in s.vms),
                vms=frozenset(i for i in s.vms if now < s.get(i).deadline),
            )
        t = s.get(k)
        match op:
            case "hold":
                return replace(
                    s.put(
                        k,
                        replace(
                            t,
                            phase="held",
                            heldAt=s.now,
                            deadline=s.now + 7,
                            execId=10 * s.epoch + k,
                        ),
                    ),
                    slots=frozenset({k}),
                )
            case "release":
                return replace(s.put(k, t.release()), slots=s.slots - {k})
            case "commit":
                return s.put(k, replace(t, phase="committed", committedAt=s.now))
            case "launch":
                return replace(
                    s.put(k, replace(t, launches=t.launches + 1, premature=t.committedAt < 0)),
                    pending=s.pending | {k},
                )
            case "complete":
                # Single admission: the immutable execId encodes the attempt epoch.
                stale = t.execId // 10 < s.epoch
                s = replace(s, pending=s.pending - {k})
                if not stale and t.phase == "committed" and s.now < t.deadline:
                    return replace(s, vms=s.vms | {k})
                return replace(s, rejectedLaunch=s.rejectedLaunch or stale)
            case "running" | "closing":
                return s.put(k, replace(t, phase=op))
            case "finalize":
                return replace(
                    s.put(k, replace(t, phase="finalized")),
                    slots=s.slots - {k},
                    vms=s.vms - {k},
                    receipts=s.receipts | {(k, t.execId), (k, t.execId + 1)},
                )
            case "conflict":
                return replace(s, rejectedReceipt=True, receipts=s.receipts - {(k, t.execId + 1)})
            case "deliver":
                t = replace(t, deliveries=t.deliveries + 1)
                if t.phase == "settled":
                    return replace(s.put(k, t), duplicate=s.duplicate or t.paidEpoch < s.epoch)
                return s.put(
                    k,
                    replace(
                        t,
                        phase="settled",
                        paidId=t.execId,
                        paidEpoch=s.epoch,
                        returns=t.returns + 1,
                        settlements=t.settlements + 1,
                    ),
                )
            case _:
                raise ValueError(op)

    def project(self, state: Journal) -> dict[str, object]:
        s = state
        return {
            "s": dict(
                now=s.now,
                online=s.online,
                epoch=s.epoch,
                killed=s.killed,
                duplicate=s.duplicate,
                rejectedReceipt=s.rejectedReceipt,
                rejectedLaunch=s.rejectedLaunch,
                tickets={"#map": [[_key(i), asdict(s.get(i))] for i in KEYS]},
                slots={"#set": [_key(i) for i in s.slots]},
                vms={"#set": [_key(i) for i in s.vms]},
                pending={
                    "#set": [
                        dict(
                            key=_key(i), attemptEpoch=s.get(i).execId // 10, execId=s.get(i).execId
                        )
                        for i in s.pending
                    ]
                },
                receipts={"#set": [dict(key=_key(i), execId=e) for i, e in s.receipts]},
            )
        }
