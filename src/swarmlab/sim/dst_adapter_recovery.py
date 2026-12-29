"""Bounded offline episodes. The simulated disk persists fact prefixes, not live state."""

import hashlib
import random
from collections import Counter
from collections.abc import Callable

from swarmlab.core import adapter_subreaper as sub
from swarmlab.core import durable_recovery as disk
from swarmlab.core import harness_grounding as ground
from swarmlab.core import sandbox_witness as witness
from swarmlab.core import srps_harness_rsi as rsi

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

    def recovery(self) -> None:
        rules = disk.Rules(frozenset(("a", "b")), 6, True, 1)
        journal: list[disk.Fact] = []
        state = disk.Round("cpu")
        cost = self.rng.randint(1, 3)
        crash = self.rng.randrange(1, 6)
        requests = (
            disk.Reserve(0, "a", 3),
            disk.Reserve(0, "b", 3),
            disk.Stage(0, "a", cost, "cpu", 0),
            disk.Terminal(0, "b", "failed", 1),
            disk.Seal(),
        )
        self.refuse(
            "budget cap",
            lambda: disk.admit(state, disk.Reserve(0, "a", 7), rules),
            "budget cap exceeded",
        )
        resumed = state
        for command in (disk.Reserve(0, "a", 3), disk.Pause(), disk.Replace("cpu", False)):
            resumed = disk.apply(resumed, disk.admit(resumed, command, rules)[0])
        self.require(
            resumed.losses == 1
            and bool(disk.admit(resumed, disk.Stage(0, "a", 3, "cpu", 1), rules)),
            "replacement",
        )
        for label, amount, losses in (("stage ceiling", 4, 1), ("stage losses", 3, 0)):
            stage = disk.Stage(0, "a", amount, "cpu", losses)
            self.refuse(
                label,
                lambda stage=stage: disk.admit(resumed, stage, rules),
                "turn does not match active reservation or backend",
            )
        for pos, request in enumerate(requests, 1):
            self.event("append", request)
            if pos < 5:
                self.refuse(
                    "early barrier",
                    lambda state=state: disk.admit(state, disk.Seal(), rules),
                    "incomplete or paused round",
                )
            facts = disk.admit(state, request, rules)
            self.require(len(facts) == 1, "atomic append")
            journal.extend(facts)
            state = disk.apply(state, facts[0])
            self.require(
                state.reserved >= 0 and state.spent + state.reserved <= rules.cap,
                "budget accounting",
            )
            self.require(
                (state.index, state.posts) == ((1, 1) if pos == 5 else (0, 0)), "atomic barrier"
            )
            if pos == crash:
                self.event("crash", pos)
                reopened = disk.rebuild("cpu", (), journal)
                self.require(state == reopened, "reopen")
                state = reopened
        self.require(
            state.spent == cost + 1 and not state.slots and not state.reserved, "settlement"
        )
        # Simulated export manifest is separate from the untrusted fact stream.
        bundle = tuple(journal)
        manifest = hashlib.sha256(repr(bundle).encode()).digest()
        self.event("export", manifest.hex())
        for name, data in [
            ("cut", bundle[:-1]),
            ("damaged", (disk.Reserved("a", 4), *bundle[1:])),
            ("restore", bundle),
        ]:
            self.event(name, data)
            restored = (
                disk.rebuild("cpu", (data[-1],), ())
                if hashlib.sha256(repr(data).encode()).digest() == manifest
                else None
            )
            self.require(restored == (state if name == "restore" else None), "cold restore")

    def adapter(self) -> None:
        state = sub.AdapterSubreaperState()

        def step(op: str, arg: str = "") -> None:
            nonlocal state
            self.event(op, arg)
            state = sub.transition(state, (op, arg))
            for name, ok in sub.check_invariants(state).items():
                self.require(ok, name)

        for op in (
            "open_pipe",
            "spawn_supervisor",
            "close_parent_write",
            "spawn_target",
            "spawn_descendant",
        ):
            step(op)
        self.require(state.descendants == 1, "descendant")
        status = self.rng.choice(("zero", "nonzero", "signaled"))
        step("target_exit", status)
        deadline = self.clock + self.rng.randint(1, 15)
        self.require(sub.should_signal_group(state.leader), "signal before reap")
        step("signal_group")
        step("reap_leader")
        step("signal_group")
        step("drain_complete")
        self.require(state.phase == "draining", "live descendant drain")
        stop = "timeout" if self.clock >= deadline else self.rng.choice(("cancel", "none"))
        self.event("race." + stop)
        if stop != "none":
            step("stop", stop)
        step("reap_descendant")
        step("drain_complete")
        step("settle", self.rng.choice(("normal", "auto_reaped")))
        expected = {
            "timeout": "timeout",
            "cancel": "cancelled",
            "none": "ok" if status == "zero" else status,
        }[stop]
        self.require(state.drained and state.outcome == expected, "drain outcome")

        child = {"zero": 0, "signaled": -9, "nonzero": 17}[status]
        record = sub.report_record(child, None, complete=state.drained)
        self.require(
            sub.resolve_supervisor_status(record, 0 if state.auto_reaped else child) == child,
            "status pipe",
        )

        self.refuse(
            "status mismatch",
            lambda: sub.resolve_supervisor_status(sub.report_record(17, None, complete=True), 18),
            "External command supervisor status mismatch: reported 17, supervisor returncode 18",
        )

    def execution(self, docker: bool, code: int, cut: bool = False, timeout: bool = False) -> str:
        run = witness.execution_step(witness.Run(docker), "spawned")
        self.event("spawn", (docker, code, cut, timeout))
        if cut:
            run = witness.execution_step(run, "cut")
        run = witness.execution_step(run, "deadline" if timeout else "exit")
        self.require(run.todo == "signal", "group before reap")
        run = witness.execution_step(run, "signalled")
        run = witness.execution_step(run, "reaped", witness.exit_class(code, docker=docker))
        if docker:
            self.require(run.todo == "remove", "docker cleanup")
            run = witness.execution_step(run, "removed")
            self.require(run.todo == "raise" and not run.outcome, "docker unknown")
            return "raised"
        self.require(
            run.todo == "return" and run.outcome == ("nonzero" if code or cut else "zero"),
            "local result",
        )
        return witness.run_observation(returncode=code, timed_out=timeout, truncated=cut)

    def attempt(self) -> str:
        self.execution(True, self.rng.choice((125, -9)))
        s = witness.Attempt("patch")
        self.refuse("skip bind", lambda: witness.attempt_step(s, "ok"), "unexpected ok  in start")
        for event, value in [("begin", "1"), ("ok", ""), ("ok", "")]:
            s = witness.attempt_step(s, event, value)
        mismatch = witness.attempt_step(s, "ok", "other")
        self.require(mismatch.verdict == "error" and mismatch.phase == "done", "patch binding")
        s = witness.attempt_step(s, "ok", "patch")
        s = witness.attempt_step(s, self.execution(False, 0), "strong")
        self.refuse(
            "raw mutant exit",
            lambda: witness.attempt_step(s, "nonzero", "strong"),
            "unexpected nonzero strong in mutant",
        )
        # This core-only simulator supplies the judge observation, not its parser.
        # Equal raw exit classes can represent different judgments. Check the raw
        # execution separately so a broken run_observation cannot hide behind one.
        fault = self.rng.choice(
            ("reject", "accept", "inconclusive", "cut", "killed", "timeout", "weaker", "raised")
        )
        self.event("mutant." + fault)
        if fault == "raised":
            s = witness.attempt_step(s, self.execution(True, 125))
            self.require(s.cause == "raised", "mutant evidence")
        else:
            code, raw, observation = {
                "reject": (42, "nonzero", "proven"),
                "accept": (0, "zero", "accepted"),
                "inconclusive": (1, "nonzero", "inconclusive"),
                "cut": (0, "cut", "cut"),
                "killed": (137, "killed", "killed"),
                "timeout": (1, "timeout", "timeout"),
                "weaker": (42, "nonzero", "proven"),
            }[fault]
            result = self.execution(False, code, fault == "cut", fault == "timeout")
            self.require(result == raw, "mutant evidence")
            s = witness.attempt_step(s, observation, "weak" if fault == "weaker" else "strong")
            self.require(
                s.mutant == ("weaker" if fault == "weaker" else observation), "mutant evidence"
            )
            s = witness.attempt_step(s, "ok")
        expected = {
            "reject": ("pass", "limited", 1),
            "accept": ("rejected_vacuous", "untested", 0),
        }.get(fault, ("error", "untested", 0))
        self.require(
            s.phase == "done" and (s.verdict, s.evidence, s.held) == expected, "mutant evidence"
        )
        return s.verdict

    def harness(self) -> None:
        self.event("train rejection")
        self.require(
            rsi.admit_harness_promotion(
                train_verdict="REJECT",
                holdout_verdict="PASS",
                require_holdout=True,
                record_incumbent_id="a",
                current_incumbent_id="a",
                candidate_policy_id="b",
                has_pending=False,
            )
            == "promotion refused: train gate is REJECT",
            "train rejection",
        )
        model = rsi.Lifecycle()
        lane = rsi.RsiLane()

        def step(name: str, arg: str = "", flags: tuple[bool, ...] = ()) -> None:
            nonlocal lane
            before = lane.ledger
            self.event(name, (arg, flags))
            lane = model.rsi_step(lane, rsi.Event("r", name, arg, rsi.RIGHTS_OPEN, flags))
            self.require(
                lane.ledger[: len(before)] == before and lane.ledger[-1].seq == len(lane.ledger),
                "ledger prefix",
            )
            rsi.check_rsi_invariants(lane)

        step("propose", "held_out", (True,))
        self.require(lane.proposer_blocked and lane.eval_phase == "idle", "split isolation")
        step("propose", "train", (True,))
        step("eval_train", "promote")
        step("peek")
        self.require(lane.visible_result == "NOT_RUN", "blinding")
        mode = self.rng.choice(("pass", "pass", "skip", "fail"))
        step("eval_holdout", mode)
        step("promote", flags=(True, True))
        self.require(len(lane.ledger) == (2 if mode == "pass" else 1), "promotion gate")
        if mode == "pass":
            step("monitor_look", self.rng.choice(("unanchored", "bad_prefix")))
            self.require(lane.guard_verdict == "REFUSED", "rollback guard")
            step("monitor_look", "clean_rollback")
            self.require(lane.guard_verdict == "ROLLBACK", "rollback decision")
            step("execute_rollback")
            self.require(lane.incumbent == 0 and len(lane.ledger) == 3, "rollback append")

    def grounding(self, verdict: str) -> None:
        model = ground.Lifecycle()
        g = ground.Ground()
        for action in (
            ground.Event("look", flags=(True, False)),
            ground.Event("look", flags=(True, True)),
            ground.Event("ground", "A", flags=(False,)),
        ):
            g = model.ground_step(g, action)
        obs = self.rng.choice((1, 2))
        self.event("act", obs)
        g = model.ground_step(g, ground.Event("act", "a11y_ref", flags=(False,), obs=obs))
        self.require(g.denied == (obs == 1) and len(g.rows) == obs - 1, "observation identity")
        if g.rows:
            row = g.rows[0]
            self.require(
                row.obs == row.seen == 2 and row.who == row.want == "A" and row.kind == "click_ref",
                "action identity",
            )
        metrics = {"score": 1} if verdict == "pass" else {}
        episode = model.episode_step(
            ground.Episode(),
            ground.Event("build", verdict, flags=("score" in metrics, True, False, False, False)),
        )
        expected_reward = {"pass": "improving", "rejected_vacuous": "vacuous", "error": "error"}
        self.require(episode.reward == expected_reward[verdict], "reward identity")
        self.event("non-pass metric")
        self.require(
            ground.reward_class(
                "rejected_vacuous",
                improving=True,
                referenced=False,
                promoted=False,
                duplicate=False,
            )
            == "vacuous",
            "non-pass metric",
        )
        episode = model.episode_step(episode, ground.Event("export", flags=(False,)))
        fault = self.rng.choice(("none", "reward", "held"))
        self.event("receive", (verdict, metrics, fault))
        episode = model.episode_step(episode, ground.Event("receive", fault, "fail", (True,)))
        for _ in range(len(ground.CHECKS) + 1):
            if episode.phase != "checking":
                break
            episode = model.episode_step(episode, ground.Event("check"))
        self.require(
            episode.phase == ("admitted" if fault == "none" else "refused"), "episode admission"
        )

    def run(self, steps: int) -> None:
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS - self.steps:
            raise ValueError("steps")
        for _ in range(steps):
            self.steps += 1
            self.events = 0
            try:
                self.recovery()
                self.adapter()
                self.grounding(self.attempt())
                self.harness()
            except InvariantFailure:
                raise
            except Exception as exc:
                raise InvariantFailure(
                    f"(seed={self.seed}, step={self.steps}, tick={self.clock}, digest={self.event_trace_digest}) {exc}"
                ) from exc
