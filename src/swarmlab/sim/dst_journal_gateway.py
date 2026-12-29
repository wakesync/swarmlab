"""Seeded, sequential fault episodes. Each step drains one bounded booking.

A booking uses one journal and one reusable gateway slot. The daemon owns one
snapshot at a time. An attached VMM prevents unmap until exit.
"""

import hashlib
import random
from collections import Counter

from swarmlab.core import firecracker_thin_handoff as handoff
from swarmlab.core import fleet_runner as fleet
from swarmlab.core import gateway_lease as lease
from swarmlab.core import inference_gateway as inference
from swarmlab.core import thin_storage as thin
from swarmlab.core import ticket_issuer_outbox as outbox

MAX_STEPS = 10_000
MAX_EVENTS = 96
MAX_DRAIN = 4


class InvariantFailure(AssertionError):
    """An oracle failure already carrying replay context."""


class Simulation:
    def __init__(self, seed: int):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed")
        self.seed = seed
        self.rng = random.Random(seed)
        self.clock = self.steps = self.events = 0
        self.counts: Counter[str] = Counter()
        self.digest = hashlib.sha256(seed.to_bytes(8, "big"))
        self.link = outbox.Link()
        self.slot = lease.Slot()
        self.server = inference.Server()
        self.attached = False
        self.pool = thin.State()

    @property
    def event_trace_digest(self) -> str:
        return self.digest.hexdigest()

    def require(self, ok: bool, name: str) -> None:
        if not ok:
            raise InvariantFailure(
                f"(seed={self.seed}, step={self.steps}, tick={self.clock}, digest={self.event_trace_digest}) {name}"
            )

    def event(self, name: str, detail: object = "") -> None:
        self.events += 1
        self.require(self.events <= MAX_EVENTS, "event bound")
        self.clock += self.rng.randint(1, 3)
        self.counts[name] += 1
        self.digest.update(f"{self.clock}:{name}:{detail}\n".encode())

    def journal(self, op: str, arg: int = 0) -> None:
        self.link = x = outbox.link_step(self.link, (op, arg))
        self.event(
            "journal." + op,
            (arg, x.local, x.checkpoint, x.queue, x.hw, x.retry, x.forked, sorted(x.acked)),
        )
        for name, valid in outbox.invariants(outbox.Protocol(link=x)).items():
            self.require(valid, name)
        self.require(len(x.queue) <= outbox.MAX_ROWS, "queue bound")

    def replicate(self) -> None:
        self.link = outbox.Link()
        for _ in range(self.rng.randint(1, outbox.MAX_ROWS)):
            self.journal("append")
            self.journal("append")  # race the checkpoint
            self.journal("resume")
            self.journal(self.rng.choice(("held", "lost", "reply")))
        fault = self.rng.choice(("resume", "restore", "restore_both"))
        self.journal(fault, self.rng.randrange(len(self.link.local)))
        self.journal("resume")
        if fault == "restore_both":
            self.journal("append")
            self.journal("resume")
            self.journal("lost")
        for _ in range(MAX_DRAIN):
            if self.link.retired or not self.link.queue:
                break
            self.journal("reply")
        self.require(self.link.retired or not self.link.queue, "journal drain")
        if self.link.forked:
            self.event("fork")
            self.require(self.link.retired, "fork quarantine")

    def slot_event(self, op: str, stale: bool = False) -> None:
        old = self.slot
        g = old.generation - int(stale)
        self.slot = s = lease.transition(old, op, g, limit=1, key="turn")
        self.event("slot." + op, (g, s.generation, s.phase, s.pins, s.charges, s.stopped))
        if stale or (op == "acquire" and (old.phase != "free" or old.stopped)):
            self.require(s == old, "exclusive lease")
        self.require(
            0 <= s.pins <= 1 and (not s.pins or (s.pinned == s.generation and s.phase != "free")),
            "pin ownership",
        )
        self.require(s.charges == len(s.keys) <= 1, "single charge")

    def turn(self, op: str) -> None:
        before = self.server
        self.server = s = inference.Lifecycle().step(before, op)
        self.event("turn." + op, s)
        self.require(s.used == s.receipts and s.held >= 0, "charge accounting")
        if op == "reserve":
            code = {"rotate": 401, "bind": 409, "same": 0}[before.revision]
            self.require(
                s.status == code and s.held == (0 if code else 2), "authenticated reservation"
            )
        if op == "finish":
            expected = (
                "empty" if s.generation != s.lease else "tomb" if s.reply == "large" else "hit"
            )
            self.require(s.cache == expected, "cache publication")
        if before.lane != "start" and op in ("retry", "conflict"):
            code = 409 if op == "conflict" else 410 if before.cache == "tomb" else 200
            self.require(
                s.status == code
                and (s.used, s.calls, s.held) == (before.used, before.calls, before.held),
                "replay fence",
            )

    def refuse_pin(self, limit: int, reason: str) -> None:
        self.event(reason)
        probe = lease.transition(self.slot, "pin", self.slot.generation, limit=limit)
        self.require(probe == self.slot, reason)

    def gateway(self) -> None:
        self.slot = lease.Slot()
        for gen in (1, 2):
            self.slot_event("acquire")
            self.require(
                self.slot.generation == gen and self.slot.phase == "open", "lease acquisition"
            )
            self.slot_event("pin")
            self.refuse_pin(1, "pin over limit")
            self.slot_event("finish", stale=True)
            self.slot_event("acquire")
            self.server = inference.Server()
            lane = self.rng.choice(("auth", "backend", "retry", "budget"))
            for op in (lane, "claim", "lease"):
                self.turn(op)
            if lane == "auth":
                self.turn(self.rng.choice(("bind", "rotate")))
            model = inference.Lifecycle()
            if lane == "budget":
                self.event("over budget")
                rival = model.step(model.step(self.server, "reserve"), "rival")
                self.require(
                    rival.status == 429 and rival.held == 2 and not rival.rival, "over budget"
                )
            self.turn("reserve")
            self.slot_event("release" if gen == 1 else "stop")
            self.slot_event("acquire")
            self.refuse_pin(2, "pin while closing")
            deadline = self.clock + self.rng.randint(4, 30)
            if self.server.phase == "held":
                if lane == "budget":
                    self.turn("conflict")
                if lane == "backend":
                    self.event("stale send")
                    stale = model.step(model.step(self.server, "preempt"), "send")
                    self.require(
                        not stale.calls and not stale.held and stale.phase == "charged",
                        "stale send",
                    )
                self.turn("send")
                if lane == "backend":
                    self.turn("preempt")
                self.turn(self.rng.choice(("large", "ok")) if lane == "retry" else "ok")
                self.slot_event("charge")
                self.slot_event("charge")
                self.turn("finish")
                self.turn("cleanup")
                self.turn("disconnect" if lane == "retry" else "deliver")
                if lane == "retry":
                    self.turn("retry")
            self.require(
                self.slot.charges == self.server.calls and not self.server.held, "turn drain"
            )
            if gen == 2:
                expired = self.clock >= deadline
                phase = fleet.drain("running", stop=True, force=self.clock >= deadline)
                self.event(phase)
                self.require(
                    phase == ("escalated" if expired else "draining_stop"),
                    "stop deadline",
                )
            self.slot_event("finish")
            self.require(not self.slot.pins and self.slot.phase == "free", "slot drain")
        self.slot_event("acquire")
        self.require(self.slot.stopped, "terminal stop")

    def disk(self, op: str, i: int = 2) -> None:
        self.require(not self.attached or op not in ("unmap", "delete"), "live VMM retirement")
        self.pool = thin.advance(self.pool, op, i, "vm" if op == "snap" else "")
        self.event("disk." + op, self.pool)
        if op != "base":
            self.require(self.pool.get(1).refs == len(self.pool.devices) - 1, "snapshot refs")
        if op == "busy":
            self.require(
                self.pool.get(i).phase == "quarantined" and self.pool.get(i).mapped,
                "dirty quarantine",
            )

    def refuse_disk(self, op: str, i: int) -> None:
        self.event("disabled " + op)
        try:
            thin.advance(self.pool, op, i)
        except ValueError as exc:
            if str(exc) != "disabled " + op:
                raise
        else:
            self.require(False, "disabled " + op)

    def refuse_handoff(self, h: handoff.Handoff, op: str) -> None:
        self.event("premature " + op)
        try:
            handoff.advance(h, op)
        except handoff.HandoffError:
            return
        self.require(False, "premature " + op)

    def storage(self) -> None:
        self.pool = thin.State()
        self.disk("base", 0)
        self.disk("finish", 1)
        h = handoff.advance(handoff.Handoff(), "stage")
        self.disk("snap", 1)
        self.refuse_disk("teardown", 1)
        self.refuse_handoff(h, "bind")
        fault = self.rng.choice(("create_fail", "bind_fail", "clean", "uncertain", "restart"))
        self.event(fault)
        if fault != "create_fail":
            self.disk("map")
            self.disk("finish")
            self.refuse_disk("unmap", 2)
        if fault not in ("create_fail", "bind_fail"):
            h = handoff.advance(h, "bind", 2)
            self.refuse_handoff(h, "boot")
            h = handoff.advance(h, "allow")
            h = handoff.advance(h, "boot")
            self.require(
                h.disk == 2 and h.phase == "booted" and self.pool.get(2).mapped, "boot policy"
            )
            self.attached = True
            self.event("boot", h)
            try:
                handoff.advance(h, "boot")
            except handoff.HandoffError:
                pass
            else:
                self.require(False, "one-shot boot")
        if fault == "clean":
            self.attached = False
            self.event("vmm.exit")
        if fault == "restart":
            self.pool = thin.Lifecycle().step(thin.Model(self.pool), ("restart", 0, "")).pool
            self.event("daemon.restart", self.pool)
            self.require(self.pool.get(2).phase in thin.RETIRING, "restart reconciliation")
        else:
            h = handoff.advance(h, "abandon" if fault == "uncertain" else "close")
            self.require(h.phase == ("uncertain" if self.attached else "closed"), "close verdict")
            pending = handoff.retirement(h)
            self.event("maintenance", pending)
            self.require(
                pending == (2 if fault in ("clean", "uncertain") else None), "retirement ownership"
            )
            self.disk("teardown", pending or self.pool.recovery()[0])
        if self.attached:
            self.disk("busy")
            self.attached = False
            self.event("vmm.exit")
        if self.pool.get(2).mapped:
            self.refuse_disk("delete", 2)
            self.disk("unmap")
        self.disk("delete")
        self.require(not self.pool.recovery() and not self.pool.get(1).refs, "storage drain")

    def run(self, steps: int) -> None:
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS - self.steps:
            raise ValueError("steps")
        for _ in range(steps):
            self.steps += 1
            self.events = 0
            try:
                self.replicate()
                self.gateway()
                self.storage()
            except InvariantFailure:
                raise
            except Exception as exc:
                raise AssertionError(
                    f"(seed={self.seed}, step={self.steps}, tick={self.clock}, digest={self.event_trace_digest}) {exc}"
                ) from exc
