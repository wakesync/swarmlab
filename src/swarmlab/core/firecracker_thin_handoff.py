"""Handoff of one thin snapshot between a jailed Firecracker session and the pool.

The session shell asks ``advance`` before each effect and ``retirement`` when it closes.
``Lifecycle`` composes that reducer with the pool reducer and an abstract VMM for replay.
What is assumed about the host is listed once, in ``specs/quint/firecracker_thin_handoff.qnt``.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from swarmlab.core.thin_storage import RETIRING, Device, State
from swarmlab.core.thin_storage import advance as advance_pool

CLOSED = ("closed", "uncertain")


class HandoffError(RuntimeError):
    """The session may not take this step now."""


@dataclass(frozen=True)
class Handoff:
    phase: str = "fresh"
    disk: int = 0


def advance(h: Handoff, op: str, disk: int = 0) -> Handoff:
    match op:
        case "stage" if h.phase == "fresh":
            # Stored before the snapshot: after a failed one only close is possible, and the
            # pool owns what is left.
            return replace(h, phase="staging")
        case "bind" if h.phase == "staging" and disk > 0:
            return Handoff("staged", disk)
        case "allow" if h.phase == "staged":
            return replace(h, phase="allowed")
        case "boot" if h.phase == "allowed":
            return replace(h, phase="booted")
        case "boot" if h.phase == "fresh":
            return h  # No thin disk, so no device policy to wait for.
        case "close" | "abandon":
            # Cleanup is never refused, and the first verdict about the VMM stands.
            if h.phase in CLOSED:
                return h
            return replace(h, phase="closed" if op == "close" else "uncertain")
        case _:
            raise HandoffError(f"thin handoff: {op} refused while {h.phase}")


def retirement(h: Handoff) -> int | None:
    """The snapshot a closed session must queue, also when the VMM may still run.

    What then protects a live VMM is the environment assumption in the spec.
    """
    return h.disk if h.phase in CLOSED and h.disk else None


GUESTS = ("a", "b")
IDS = (2, 3)
TEMPLATE_ONLY = State(2, (Device(1, phase="ready"),))


@dataclass(frozen=True)
class Guest:
    handoff: Handoff = Handoff()
    vmm: str = "none"  # none, running, attached (work device open), dead
    policy: bool = False
    drive: bool = False


@dataclass(frozen=True)
class Model:
    guests: tuple[Guest, ...] = (Guest(), Guest())
    pool: State = TEMPLATE_ONLY
    pending: frozenset[int] = frozenset()
    event: str = ""


type Action = tuple[str, int]


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("disabled")


def _run(pool: State, i: int, *ops: str) -> State:
    for op in ops:
        pool = advance_pool(pool, op, i)
    return pool


class Lifecycle:
    """Actions name a guest index or a snapshot ID. Guards live in ``step``."""

    def initial(self) -> Model:
        return Model()

    def actions(self, state: Model) -> Iterable[Action]:
        guest_ops = ("launch", "snapshot", "rolledBack", "unacknowledged", "stuck", "unbound")
        guest_ops += ("denied", "allow", "boot", "open", "exit", "close", "abandon")
        for action in (
            *((op, g) for op in guest_ops for g in range(len(GUESTS))),
            *((op, i) for op in ("retire", "refuse", "unmap", "delete") for i in IDS),
            ("restart", 0),
            ("restartKilled", 0),
        ):
            try:
                self.step(state, action)
            except (HandoffError, KeyError, ValueError):
                continue
            yield action

    def step(self, state: Model, action: Action) -> Model:
        op, n = action
        if op in ("retire", "refuse", "unmap", "delete"):
            return self._sweep(state, op, n)
        if op in ("restart", "restartKilled"):
            return self._restart(state, op)
        guest, pool, pending = state.guests[n], state.pool, state.pending
        h, vmm = guest.handoff, guest.vmm
        match op:
            case "launch":
                _require(h.phase == "fresh" and vmm == "none")
                guest = replace(guest, vmm="running")
            case "denied":
                # The pool refused before it recorded anything, for example under pressure.
                _require(vmm == "running")
                guest = replace(guest, handoff=advance(h, "stage"))
            case "snapshot" | "rolledBack" | "unacknowledged" | "stuck" | "unbound":
                i = pool.next_id
                _require(vmm == "running" and i in IDS)
                staging = advance(h, "stage")
                guest = replace(guest, handoff=staging)
                pool = advance_pool(pool, "snap", 1, GUESTS[n])
                if op == "snapshot":
                    pool = _run(pool, i, "map", "finish")
                    guest = replace(guest, handoff=advance(staging, "bind", i))
                elif op == "unbound":
                    # The pool succeeded, the session failed before it recorded the ID.
                    pool, pending = _run(pool, i, "map", "finish"), pending | {i}
                elif op == "rolledBack":
                    pool = _run(pool, i, "map", "teardown", "unmap", "delete")
                elif op == "unacknowledged":
                    pool = _run(pool, i, "teardown")
                else:
                    pool = _run(pool, i, "map", "teardown", "busy")
            case "allow":
                _require(vmm == "running")
                guest = replace(guest, handoff=advance(h, op), policy=True)
            case "boot":
                _require(h.phase != "fresh")  # Sessions without a thin disk are left out.
                guest = replace(guest, handoff=advance(h, op), drive=True)
            case "open":
                _require(guest.drive and vmm == "running" and pool.get(h.disk).mapped)
                guest = replace(guest, vmm="attached")
            case "exit":
                _require(vmm in ("running", "attached"))
                guest = replace(guest, vmm="dead")
            case "close" | "abandon":
                _require(vmm != "none" and h.phase not in (*CLOSED, "lost"))
                after = advance(h, op)
                guest = replace(guest, handoff=after, vmm="dead" if op == "close" else vmm)
                disk = retirement(after)
                pending = pending if disk is None else pending | {disk}
            case _:
                raise ValueError("unknown action")
        guests = (*state.guests[:n], guest, *state.guests[n + 1 :])
        return Model(guests, pool, pending, op)

    def _sweep(self, state: Model, op: str, i: int) -> Model:
        device, pool, pending = state.pool.get(i), state.pool, state.pending
        if op == "retire":
            _require(i in pending)
            pool, pending = _run(pool, i, "teardown"), pending - {i}
        elif op == "refuse":
            _require(device.phase in RETIRING and device.mapped)
            pool = pool if device.phase == "quarantined" else _run(pool, i, "busy")
        else:
            # Assumed of the host, not enforced by the reducer.
            attached = any(g.vmm == "attached" and g.handoff.disk == i for g in state.guests)
            _require(op == "delete" or not attached)
            pool = _run(pool, i, op)
        return replace(state, pool=pool, pending=pending, event=op)

    def _restart(self, state: Model, op: str) -> Model:
        """The queue and the sessions die with the daemon. A VMM may outlive its kill."""
        _require(any(g.vmm != "none" for g in state.guests))
        guests: list[Guest] = []
        for g in state.guests:
            if g.vmm != "none":
                if g.handoff.phase not in CLOSED:
                    g = replace(g, handoff=replace(g.handoff, phase="lost"))
                if op == "restartKilled":
                    g = replace(g, vmm="dead")
            guests.append(g)
        pool = state.pool
        for i in pool.recovery():
            if pool.get(i).phase not in RETIRING:
                pool = _run(pool, i, "teardown")
        return Model(tuple(guests), pool, frozenset(), op)

    def project(self, state: Model) -> dict[str, object]:
        devices = {d.id: d for d in state.pool.devices}
        guests: list[list[object]] = [
            [
                name,
                dict(
                    phase=g.handoff.phase,
                    disk=g.handoff.disk,
                    vmm=g.vmm,
                    policy=g.policy,
                    drive=g.drive,
                ),
            ]
            for name, g in zip(GUESTS, state.guests, strict=True)
        ]
        disks: list[list[object]] = []
        for i in IDS:
            d = devices.get(i, Device(i, phase="absent"))
            disks.append([i, dict(phase=d.phase, owner=d.owner, mapped=d.mapped)])
        return {
            "s": dict(
                guests={"#map": guests},
                disks={"#map": disks},
                pending={"#set": sorted(state.pending)},
                cursor=state.pool.next_id,
                event=state.event,
            )
        }
