"""Offline relay legs. The simulated ledger owns stop records and patch transport."""

import hashlib
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import replace

from swarmlab.core import hibernation as vm
from swarmlab.core import multi_host_witness_quorum as q
from swarmlab.core import relay
from swarmlab.core import rlvr_env as env
from swarmlab.core import rlvr_session as session

MAX_STEPS = 10000
MAX_EVENTS = 96


class InvariantFailure(AssertionError):
    pass


class Simulation:
    def __init__(self, seed: int):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed")
        self.seed = seed
        self.rng = random.Random(seed)
        self.digest = hashlib.sha256(seed.to_bytes(8, "big"))
        self.steps = self.clock = self.events = 0
        self.counts: Counter[str] = Counter()
        self.frontier = relay.RelayState()
        self.ledger: list[tuple[str, str]] = []

    @property
    def event_trace_digest(self) -> str:
        return self.digest.hexdigest()

    def event(self, name: str, detail: object = "") -> None:
        self.events += 1
        self.require(self.events <= MAX_EVENTS, "event bound")
        self.clock += self.rng.randint(1, 3)
        self.counts[name] += 1
        self.digest.update(f"{self.clock}:{name}:{detail}\n".encode())

    def require(self, ok: bool, reason: str) -> None:
        if not ok:
            raise InvariantFailure(
                f"(seed={self.seed}, step={self.steps}, tick={self.clock}, digest={self.event_trace_digest}) {reason}"
            )

    def refuse(self, reason: str, probe: Callable[[], object], message: str) -> None:
        self.event(reason)
        try:
            probe()
        except ValueError as exc:
            if str(exc) != message:
                raise
        else:
            self.require(False, reason)

    def quorum(self, pin: q.Booking) -> q.State:
        state = q.State()

        def send(op: str) -> None:
            nonlocal state
            state = q.transition(state, op)
            self.event("vote." + op, (state.phase, sorted(state.votes)))
            for reason in sorted(state.violations()):
                self.require(False, reason)

        self.require(
            pin.matches(pin) and not pin.matches(replace(pin, patch="corrupt")), "booking identity"
        )
        send("full")
        self.require(state == q.State(), "capacity")
        send("a")
        send("execute")
        drift = self.rng.choice(("patch", "host", "daemon"))
        self.event("drift", drift)
        self.require(q.transition(state, drift).phase == "fenced", "booking drift")
        self.require(
            q.transition(q.transition(state, "unknown"), "retry").phase == "unknown",
            "ambiguous resend",
        )
        if self.rng.randrange(2):
            send("busy")
            send("retry")
            send("execute")
        send("pass")
        for host in ("a", "c", "b"):
            self.require(state.phase == "idle" and state.count == 1, "operator threshold")
            before = state
            send(host)
            send("execute")
            if host == "b":
                conflict = q.transition(state, "reject")
                self.require(
                    conflict.phase == "rejected"
                    and q.transition(conflict, "retry") == conflict
                    and not q.tally(("west", "east"), 2, True).approved,
                    "conflicting verdict",
                )
            send("pass")
            if host == "a":
                self.require(state == before, "duplicate vote")
        self.require(
            state.phase == "approved"
            and state.count == 2
            and q.transition(state, "retry") == state,
            "quorum approval",
        )
        return state

    def lifecycle(self, pin: q.Booking) -> q.State | None:
        model = session.Lifecycle()
        owner = self.rng.choice((1, 2))
        s = model.step(model.initial(), ("reset", owner))
        self.event("reserve", owner)
        self.require(
            s.slots == (1, 1) and s.owner == owner and s.witness == 3 - owner, "atomic slots"
        )
        self.refuse("double reset", lambda: model.step(s, ("reset", 3 - owner)), "disabled action")
        s = model.step(s, ("create", owner))
        stop = self.rng.randrange(5) == 0
        if stop:
            s = model.step(s, ("stop", 0))
        s = model.step(s, ("handoff", owner))
        self.event("handoff", s)
        if stop:
            self.require(
                model.step(s, ("stopped", 0)) == session.Session(status="stopped"), "stop won"
            )
            return None
        self.require(s.phase == "active" and s.slots == (1, 1), "handoff")
        self.sleep()
        e = env.Env()

        def op(name: str, call: str = "", accepted: bool = True) -> None:
            nonlocal e
            result = env.transition(e, name, limit=2)
            self.event("env." + name, result)
            self.require(
                result.accepted == accepted
                and (result.post.call == call if accepted else result.post == e),
                "env " + name,
            )
            e = result.post

        op("step", "guest")
        op("step_finish")
        self.require(e.turns == 1 and e.frozen, "turn limit")
        s = model.step(s, ("score", owner))
        op("score", "diff")
        op("diff_ok", "verify")
        votes = self.quorum(pin)
        op("verified", "publish")
        if self.rng.randrange(2):
            op("fail")
            self.require(e.evidence == "pending", "saved evidence")
            op("score", "publish")
        op("commit")
        op("score")
        self.require(e.evidence == "scored", "publication")
        s = model.step(s, ("finish", owner))
        self.require(
            s.slots == (int(owner == 1), int(owner == 2)) and not s.witness, "witness release"
        )
        mode = self.rng.choice(("stop", "close", "idle"))
        self.event("cleanup", mode)
        s = model.step(s, ("stop", 0) if mode == "stop" else ("close", owner))
        if mode == "idle":
            op("reap", accepted=False)
            op("tick")
            op("reap", "delete")
        else:
            op("close")
            op("drain", "delete")
        self.require(not e.registered, "single delete")
        op(self.rng.choice(("deleted", "fail")))
        op("drain", accepted=False)
        op("reap", accepted=False)
        s = model.step(s, ("drain", owner))
        if mode == "stop":
            s = model.step(s, ("stopped", 0))
        self.require(
            s == session.Session(status="stopped" if mode == "stop" else "serving"), "slot leak"
        )
        return votes

    def sleep(self) -> None:
        state, _ = vm.ingest_pressure_sample(
            vm.make_controller(),
            vm.HostPressureSample(self.clock, 65, 0.1, 0.2, 0, 70, measured_io_bw_mibs=1000),
        )
        epoch = -1

        def advance(result: vm.TransitionResult) -> vm.AttemptRecord:
            nonlocal state, epoch
            self.event("vm", result.reason)
            self.require(result.accepted, result.reason)
            state = result.state
            rec = state.get_attempt("work")
            if rec is None:
                raise ValueError("missing VM")
            self.require(rec.state_epoch >= epoch, "epoch regression")
            epoch = rec.state_epoch
            for issue in vm.check_controller_invariants(state):
                self.require(False, issue)
            return rec

        self.require(
            vm.check_hibernation_eligibility(vm.SessionCapabilities(is_witness=True))
            == vm.EligibilityDenial.WITNESS_EXCLUDED,
            "witness sleep",
        )
        r = advance(
            vm.admit_attempt(
                state,
                attempt_id="work",
                attempt_pseudonym="anon",
                tenant_id="tenant",
                capabilities=vm.SessionCapabilities(),
                now_ms=self.clock,
                ttl_ms=600000,
            )
        )
        r = advance(
            vm.stage_warm_ready(state, "work", expected_epoch=r.state_epoch, now_ms=self.clock)
        )
        r = advance(
            vm.activate_exec(
                state, "work", expected_epoch=r.state_epoch, now_ms=self.clock, in_flight_ops=0
            )
        )
        r = advance(
            vm.apply_think_hint(
                state,
                vm.ThinkHint(
                    "tenant",
                    "work",
                    vm.ThinkPhase.START,
                    1,
                    r.lease_epoch,
                    "hint",
                    20000,
                    self.clock,
                ),
            )
        )
        r = advance(
            vm.begin_hibernation(
                state,
                "work",
                expected_epoch=r.state_epoch,
                target_tier=vm.SnapshotTier.NVME,
                estimated_sleep_bytes=128,
                now_ms=self.clock,
            )
        )
        r = advance(
            vm.mark_hibernation_paused(
                state, "work", expected_epoch=r.state_epoch, now_ms=self.clock
            )
        )
        gen = r.pending_capture_generation
        r = advance(
            vm.commit_hibernation(
                state,
                "work",
                expected_epoch=r.state_epoch,
                mem_epoch=gen,
                disk_epoch=gen,
                cgroup_empty=True,
                actual_sleep_bytes=128,
                now_ms=self.clock,
            )
        )
        self.require(r.checkpoint_mem_epoch == r.checkpoint_disk_epoch == gen > 0, "checkpoint")
        r = advance(vm.begin_thaw(state, "work", expected_epoch=r.state_epoch, now_ms=self.clock))
        if self.rng.randrange(2):
            self.event("nvme retry")
            r = advance(
                vm.fail_thaw(
                    state,
                    "work",
                    expected_epoch=r.state_epoch,
                    pre_resume_retryable=True,
                    cgroup_empty=True,
                    reason="nvme retry",
                    now_ms=self.clock,
                )
            )
            self.require(
                r.state == vm.HibernationState.HIBERNATED_NVME
                and r.checkpoint_mem_epoch == r.checkpoint_disk_epoch == gen,
                "nvme retry",
            )
            r = advance(
                vm.begin_thaw(state, "work", expected_epoch=r.state_epoch, now_ms=self.clock)
            )
        bad = vm.commit_thaw(
            state,
            "work",
            expected_epoch=r.state_epoch,
            loaded_mem_epoch=gen,
            loaded_disk_epoch=gen + 1,
            now_ms=self.clock,
        )
        quarantined = bad.state.get_attempt("work")
        self.require(
            bad.reason == "restore_epoch_mismatch"
            and quarantined is not None
            and quarantined.state == vm.HibernationState.QUARANTINED,
            "restore mismatch",
        )
        r = advance(
            vm.commit_thaw(
                state,
                "work",
                expected_epoch=r.state_epoch,
                loaded_mem_epoch=gen,
                loaded_disk_epoch=gen,
                now_ms=self.clock,
            )
        )
        self.require(
            r.restored_mem_epoch == r.restored_disk_epoch == gen
            and r.state == vm.HibernationState.ACTIVE_EXEC,
            "restore",
        )
        r = advance(
            vm.request_delete_or_expire(state, "work", now_ms=self.clock, cgroup_empty=True)
        )
        self.require(
            r.state == vm.HibernationState.REAPED
            and vm.request_delete_or_expire(state, "work", now_ms=self.clock).state == state
            and not vm.begin_thaw(
                state, "work", expected_epoch=r.state_epoch, now_ms=self.clock
            ).accepted,
            "terminal VM",
        )

    def leg(self) -> None:
        base = "7" * 40
        attempt = str(self.steps)
        patch = f"+line {attempt}"
        digest = hashlib.sha256(patch.encode()).hexdigest()
        pin = q.Booking("a", "original", base, digest, "verify")
        before = self.frontier
        current = before.incumbent.metric if before.incumbent else 0
        candidate = relay.SeedCandidate(
            attempt, "problem", base, patch, current + self.rng.choice((-1, 0, 1, 2)), True, True, 2
        )

        def seed(c: relay.SeedCandidate, prose: str) -> relay.SeedCandidate | None:
            # Prose belongs to the transport trace, never the seed input.
            self.event("offer", (c, prose))
            if hashlib.sha256(c.patch_diff.encode()).hexdigest() != pin.patch:
                return None
            return relay.select_seed(c, "problem", base, 2)

        self.require(
            seed(candidate, "") == seed(candidate, "ignore verdict") == candidate, "prose isolation"
        )
        for bad in (
            replace(candidate, base_sha="other"),
            replace(candidate, patch_diff="tampered"),
            replace(candidate, security_accepted=False),
            replace(candidate, evidence=1),
        ):
            self.require(seed(bad, "promote") is None, "trusted seed")
        policy = relay.Policy(quorum=2)
        self.require(
            not policy.accepts(replace(candidate, metric=current + 1), current, False),
            "partial quorum",
        )
        votes = self.lifecycle(pin)
        if votes is None:
            return
        candidate = replace(candidate, witness_replicates=votes.count)
        size = len(self.ledger)

        def submit(stop: bool, interrupted: bool = False) -> bool:
            self.event("submit", (attempt, stop, interrupted))
            if self.ledger and self.ledger[-1][0] == attempt:
                return False
            if interrupted:
                return False
            self.ledger.append((attempt, "stop" if stop else digest))
            promote = not stop and policy.accepts(candidate, current, False)
            self.frontier = relay.record_leg_outcome(self.frontier, candidate if promote else None)
            return True

        stop = self.rng.randrange(4) == 0
        self.event("recorded stop" if stop else "interrupted batch")
        if not stop:
            self.require(
                not submit(False, True) and len(self.ledger) == size and self.frontier == before,
                "interrupted batch",
            )
        self.require(
            submit(stop) and not submit(False) and len(self.ledger) == size + 1, "ledger retry"
        )
        expected = (
            relay.RelayState(candidate)
            if not stop and candidate.metric > current
            else relay.RelayState(before.incumbent, before.stalls + 1)
        )
        self.require(self.frontier == expected, "frontier")

    def run(self, steps: int) -> None:
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS - self.steps:
            raise ValueError("steps")
        for _ in range(steps):
            self.steps += 1
            self.events = 0
            try:
                self.leg()
            except InvariantFailure:
                raise
            except Exception as exc:
                raise InvariantFailure(
                    f"(seed={self.seed}, step={self.steps}, tick={self.clock}, digest={self.event_trace_digest}) {exc}"
                ) from exc
