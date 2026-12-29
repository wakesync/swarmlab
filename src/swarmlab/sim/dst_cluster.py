"""Single-threaded DST. One active ticket per pin, fresh worker and issuer row.

Witness decisions precede issuance. Unknown attempts defer to a fresh booking;
explicit rejection aborts the ticket. Job recovery and pin quarantine feed a
linear fleet publication tail. Multi-ticket contention and link_step journal
replication are deferred; only job invariants are checked for the outbox.
"""

import argparse
import hashlib
import random
import sys
from collections import Counter
from dataclasses import astuple, dataclass

from swarmlab.core import fleet_runner as fleet
from swarmlab.core import multi_host_witness_quorum as quorum
from swarmlab.core import ticket_issuer_outbox as outbox
from swarmlab.core.witness_pool import Pool

MAX_QUEUE = 32
MAX_STEPS = 100_000
DRAIN = 128
HOSTS = tuple(quorum.OPERATORS)
DEFERRED_LINK_INVARIANTS = frozenset(
    {
        "inv_one_unacknowledged_write",
        "inv_issuer_history_linear",
        "inv_anchor_in_journal",
        "inv_acked_rows_stored",
        "inv_retry_same_batch",
    }
)


@dataclass(frozen=True)
class Faults:
    """Integer percentages per eligible tick or transmission."""

    drop: int = 16
    duplicate: int = 35
    reorder: int = 55
    partition: int = 5
    heal: int = 35
    delay: int = 40
    crash: int = 4
    restart: int = 55
    issuer_crash: int = 4
    timeout: int = 12
    refuse: int = 12
    lost_ack: int = 30

    def __post_init__(self) -> None:
        if any(type(p) is not int or not 0 <= p <= 100 for p in astuple(self)):
            raise ValueError("expected integer percentages")


@dataclass(frozen=True)
class Packet:
    due: int
    op: str
    arg: int


class SimulatedCluster:
    def __init__(self, seed: int, faults: Faults = Faults()):
        self.steps: int | None = None
        self.seed = seed
        self.rng = random.Random(seed)
        self.faults = faults
        self.now_ms = 0
        self.queue: list[Packet] = []
        self.coverage: Counter[str] = Counter()
        self.trace = hashlib.sha256(str(seed).encode())
        self.partitioned = False
        self.issuer_down = False
        self.draining = False
        self.pool = Pool((1,))
        self._new_ticket()

    def _new_ticket(self) -> None:
        self.job = outbox.Job()
        self.runner = fleet.Lifecycle().initial()
        self.votes: set[str] = set()
        self.approved = False
        self.dissent = False
        self.epoch = self.job.epoch
        self._event("ticket")

    @property
    def event_trace_digest(self) -> str:
        return self.trace.hexdigest()

    def _event(self, name: str, detail: object = "") -> None:
        self.coverage[name] += 1
        self.trace.update(f"{self.now_ms}:{name}:{detail}\n".encode())

    def _hit(self, p: int) -> bool:
        return not self.draining and self.rng.randrange(100) < p

    def _job(self, op: str, arg: int = 0) -> None:
        old = self.job
        if op == "drop":
            self._event("signer_lost", arg)
        self.job = outbox.job_step(old, (op, arg))
        self.epoch = max(self.epoch, self.job.epoch)
        self._event(op if old != self.job else "replay", (op, arg))
        if old.launches < self.job.launches:
            self.pool = self.pool.activate(1)
        if old.adm != self.job.adm:
            if self.job.adm == "held":
                self.pool = self.pool.reserve(1, 1)
            elif self.job.adm in ("released", "finalized"):
                self.pool = self.pool.release(1, clean=self.job.report != outbox.AMBIGUOUS)
                if self.pool.quarantine:
                    self._event("quarantine")
        if old.grant != self.job.grant and self.job.grant == "conflict_held":
            self._event("conflict")
        if old.settles < self.job.settles:
            self._event(
                "nonredemption" if self.job.grant == "released" else "settlement", self.job.grant
            )

    def _fleet(self, op: str) -> None:
        self.runner = fleet.Lifecycle().step(self.runner, op)
        self._event(op)

    def _offer(self, op: str, arg: int = 0) -> None:
        if self.draining and self.queue:
            return
        f = self.faults
        if self._hit(f.drop):
            self._event("network_drop", (op, arg))
            return
        for copy in range(1 + int(self._hit(f.duplicate))):
            if len(self.queue) >= MAX_QUEUE:
                self._event("overflow")
                return
            delay = self.rng.randint(1, 8) if self._hit(f.delay) else 0
            packet = Packet(self.now_ms + delay, op, arg)
            self.queue.append(packet)
            self._event("duplicate" if copy else "enqueue", packet)
            if delay:
                self._event("delay", delay)

    def _deliver(self) -> None:
        if self.partitioned:
            return
        ready = [i for i, p in enumerate(self.queue) if p.due <= self.now_ms]
        if not ready:
            return
        index = ready[0]
        if len(ready) > 1 and self._hit(self.faults.reorder):
            index = self.rng.choice(ready[1:])
            self._event("reorder", index)
        p = self.queue.pop(index)
        self._event("deliver", p)
        if p.op == "vote":
            self._vote(HOSTS[p.arg])
        elif p.op == "create":
            self._job("create")
        elif not self.issuer_down:
            lost = self._hit(self.faults.lost_ack)
            row = self.job.commitRow if p.arg == 0 else self.job.endRow
            if lost and row == "pending" and self.job.mode == "open":
                self._event("lost_ack", p.arg)
            self._job("send", p.arg + int(lost))
        else:
            self._event("issuer_unavailable")

    def _vote(self, host: str) -> None:
        if self.approved or self.dissent or host in self.votes:
            return
        state = quorum.State(
            votes=frozenset(self.votes), count=len({quorum.OPERATORS[h] for h in self.votes})
        )
        state = quorum.transition(quorum.transition(state, host), "execute")
        if self._hit(self.faults.timeout):
            self._event("timeout")
            unknown = quorum.transition(state, "unknown")
            self._require(quorum.transition(unknown, "retry") == unknown, "unsafe retry")
            return
        self.dissent = self._hit(self.faults.refuse)
        result = quorum.transition(state, "reject" if self.dissent else "pass")
        self.votes = set(result.votes)
        self.approved = result.phase == "approved"
        if self.dissent:
            self._require(result.phase == "rejected", "ignored dissent")
            self._event("refuse")
        elif self.approved:
            self._event("approve")
        elif len(self.votes) > result.count:
            self._event("shared_operator")

    def _faults(self) -> None:
        f = self.faults
        if self.partitioned and (self.draining or self._hit(f.heal)):
            self.partitioned = False
            self._event("heal")
        elif not self.partitioned and self._hit(f.partition):
            self.partitioned = True
            self._event("partition")
        if self.issuer_down and (self.draining or self._hit(f.restart)):
            self.issuer_down = False
            self._event("issuer_restart")
        elif not self.issuer_down and self._hit(f.issuer_crash):
            self.issuer_down = True
            self._event("issuer_crash")
            for client in sorted(self.job.signers):
                self._job("drop", client)

    def _progress(self) -> None:
        j = self.job
        if self.pool.quarantine:
            self.pool = self.pool.sweep(1, empty=not j.alive)
            self._event("sweep")
        elif j.mode == "open" and (self.dissent or self._released):
            return
        elif j.mode == "down":
            if self.draining or self._hit(self.faults.restart):
                self._job("supervisor" if j.child == "intent_recorded" else "restart")
        elif j.mode == "recover":
            self._job(
                {
                    "held": "release",
                    "committed": "close",
                    "running": "close",
                    "closing": "finalize",
                }.get(j.adm, "open")
            )
        elif j.epoch < outbox.MAX_EPOCH and self._hit(self.faults.crash):
            self._job("supervisor" if j.child in ("intent_recorded", "spawn_armed") else "crash")
        elif not self.approved:
            for i, h in enumerate(HOSTS):
                if h not in self.votes:
                    self._offer("vote", i)
        elif not j.wire:
            if not self.issuer_down:
                self._job("publish" if j.signers else "request", 1)
        elif j.adm == "none":
            self._job("hold")
        elif j.adm == "held":
            self._job("commit")
        elif j.commitRow == "pending":
            self._offer("send")
        elif j.grant == "conflict_held":
            # Ambiguous execution stays held for review, never paid or published.
            return
        elif j.endRow == "pending":
            self._offer("send", 2)
        elif j.endRow == "acked":
            self._publish()
        elif j.adm == "closing":
            self._job("finalize")
        elif not j.dispatched:
            self._job("dispatch")
        elif j.child == "none":
            self._offer("create")
        elif j.child == "intent_recorded":
            self._job("arm")
        elif j.child == "spawn_armed":
            self._job("record" if j.alive else "spawn")
        elif j.child == "running":
            self._job("exit" if j.adm == "running" else "run")
        else:
            self._job("close")

    def _publish(self) -> None:
        match self.runner.work:
            case "idle":
                self._fleet("queued")
            case "queued":
                self._fleet("start")
            case "verifying_async":
                self._fleet("committing")
            case "committing":
                self._fleet("uncertain" if self._hit(self.faults.lost_ack) else "published")
            case "uncertain":
                self._fleet("lookup")
            case "published":
                if self.runner.phase == "running":
                    self._fleet("normal")
                elif self.runner.phase != "stopped":
                    self._fleet("finish")
            case _:
                raise ValueError(self.runner.work)

    def _require(self, ok: bool, name: str) -> None:
        if not ok:
            raise AssertionError(name)

    def _check(self) -> None:
        j = self.job
        self._require(len(self.queue) <= MAX_QUEUE, "queue bound")
        self._require(self.epoch <= j.epoch <= outbox.MAX_EPOCH, "epoch regression")
        for name, ok in outbox.invariants(outbox.Protocol(job=j)).items():
            if name not in DEFERRED_LINK_INVARIANTS:
                self._require(ok, name)
        operators = {quorum.OPERATORS[h] for h in self.votes}
        self._require(not self.approved or len(operators) >= 2, "operator quorum")
        self._require(j.adm == "none" or self.approved, "admission without approval")
        self._require(
            not self.dissent
            or (
                not self.approved and j.adm == "none" and not j.settles and not self.runner.visible
            ),
            "dissent admitted",
        )
        occupied = j.adm in ("held", *outbox.EXECUTING)
        self._require(
            self.pool.busy == (frozenset({1}) if occupied else frozenset[int]()), "slot ownership"
        )
        self._require(self.runner.receipts <= 1 and j.settles <= 1, "duplicate settlement")
        if j.grant == "released":
            self._require(
                not self.runner.visible and not self.runner.receipts, "released publication"
            )
        if j.grant == "conflict_held":
            self._require(
                not j.settles and not self.runner.visible and not self.pool.busy and not j.alive,
                "unsafe conflict",
            )
        self._require(
            not self.runner.visible or (j.grant == "settled" and j.endRow == "acked"),
            "early publication",
        )
        if self.runner.phase == "stopped":
            self._require(
                not self.runner.held
                and not self.pool.busy
                and not j.alive
                and self.runner.receipts == 1,
                "drain leak",
            )

    def _failure(self, reason: object) -> AssertionError:
        return AssertionError(
            f"(seed={self.seed}, step={self.now_ms}, event_trace_digest={self.event_trace_digest}, steps={self.steps}, faults={self.faults}) {reason}"
        )

    @property
    def _released(self) -> bool:
        return self.job.grant == "released" and self.job.endRow == "acked"

    @property
    def complete(self) -> bool:
        return (
            (
                self.dissent
                or self._released
                or self.runner.phase == "stopped"
                or self.job.grant == "conflict_held"
            )
            and not self.pool.quarantine
            and not self.queue
            and self.job.mode == "open"
            and not self.issuer_down
            and not self.partitioned
        )

    def step(self) -> None:
        if self.now_ms >= MAX_STEPS + DRAIN or (not self.draining and self.now_ms >= MAX_STEPS):
            raise self._failure("step bound")
        self.now_ms += 1
        self._event("drain" if self.draining else "tick")
        try:
            self._check()
            if self.complete and not self.draining:
                self._new_ticket()
            self._faults()
            self._progress()
            self._deliver()
            self._check()
        except (AssertionError, ValueError, KeyError, IndexError) as error:
            raise self._failure(error) from error

    def run(self, steps: int) -> None:
        if type(steps) is not int or not 0 <= steps <= MAX_STEPS - self.now_ms or self.draining:
            raise ValueError("invalid step budget")
        self.steps = steps
        for _ in range(steps):
            self.step()
        self.draining = True
        for _ in range(DRAIN):
            self.step()
            if self.complete:
                return
        raise self._failure("drain exhausted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 100_000 or not 0 <= args.steps <= MAX_STEPS:
        parser.error("invalid campaign bounds")
    totals: Counter[str] = Counter()
    for seed in range(args.seed, args.seed + args.seeds):
        cluster = SimulatedCluster(seed)
        try:
            cluster.run(args.steps)
        except AssertionError as error:
            parser.exit(1, f"{error}\n")
        totals.update(cluster.coverage)
    sys.stdout.write(f"{dict(sorted(totals.items()))}\n")


if __name__ == "__main__":
    main()
