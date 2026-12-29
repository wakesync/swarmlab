"""Single-threaded DST composing task ownership, harness turns, live gate, MAP-Elites, portfolio, and referee.

Every step executes one bounded, virtual-clock research episode across all six
pure Layer-0 reducers: git-native task ownership, bounded turn/repair scheduling,
live patch/preflight/jail/signal gating with lock-ordered ledger admission,
MAP-Elites niche archiving, portfolio slot allocation, and two-gate plateau
referee evaluation.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from typing import Literal, cast

from swarmlab.core import harness_turns as turns
from swarmlab.core import live_gate, portfolio, referee
from swarmlab.core import map_elites as elites
from swarmlab.core import task_ownership as ownership

MAX_STEPS = 10_000
MAX_EVENTS = 192

_PREFLIGHT_SPEC: dict[str, tuple[str, bool, bool, bool]] = {
    "optional": ("none", False, False, False),
    "forced": ("none", False, True, False),
    "rustPin": ("none", True, False, False),
    "staticPin": ("static", False, False, True),
    "cheats": ("baseOnly", False, False, False),
    "declared": ("baseOnly", False, False, True),
    "required": ("ensures", False, False, False),
}
_GATE_FAMILIES: tuple[str, ...] = ("plain", "fp", "rustPlain", "rustPatch")
_GATE_POLICIES: tuple[str, ...] = ("none", "static", "baseOnly", "workspace")
_GATE_OPTIONS: tuple[str, ...] = (
    "node",
    "host",
    "strictNode",
    "strictHost",
    "dedicated",
    "disabled",
)
_GATE_HOSTILE: frozenset[str] = frozenset({"guardRejected", "changed", "apply", "protected"})
_GATE_VACUOUS: frozenset[str] = frozenset(
    {"fpViolation", "rustViolation", "staticViolation", "weakPatch"}
)
_GATE_ERRORS: frozenset[str] = frozenset({"length", "longPath", "invalidBase"})
_GATE_READ_ERRORS: frozenset[str] = frozenset({"unreadable", "scan"})


_NICHE_AXES: tuple[elites.NicheAxis, ...] = ("path", "path_size", "path_scope", "dir_scope")
_DIRECTIONS: tuple[elites.Direction, ...] = ("minimize", "maximize")
_DIFF_PATHS: tuple[str, ...] = (
    "src/core/alpha.py",
    "src/core/beta.py",
    "lib/opt/gamma.py",
    "pkg/eval/delta.py",
)
_PRESSURE_MODES: tuple[str, ...] = (
    "normal",
    "mem_pressure",
    "io_throttle",
    "io_freeze",
    "hard_freeze",
)


class InvariantFailure(AssertionError):
    """Oracle or reducer failure carrying deterministic replay coordinates."""


def _make_diff(paths: tuple[str, ...], added_lines: int) -> str:
    blocks: list[str] = []
    for path in paths:
        body = "\n".join(f"+line_{idx} = {idx}" for idx in range(added_lines))
        blocks.append(
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            f"@@ -1,1 +1,{added_lines + 1} @@\n"
            f" base = 0\n"
            f"{body}"
        )
    return "\n".join(blocks) + "\n"


def _expected_improvement_threshold(incumbent: float, config: elites.NicheConfig) -> float:
    return max(config.min_delta, abs(incumbent) * config.noise_floor_ratio)


def _expected_improves(
    candidate: float,
    incumbent: float,
    direction: elites.Direction,
    config: elites.NicheConfig,
) -> bool:
    threshold = _expected_improvement_threshold(incumbent, config)
    if direction == "minimize":
        return candidate < incumbent - threshold
    return candidate > incumbent + threshold


def _expected_worse(
    candidate: float,
    baseline: float,
    direction: elites.Direction,
) -> bool:
    if direction == "minimize":
        return candidate > baseline
    return candidate < baseline


def _expected_gate_masks(family: str, policy: str) -> tuple[int, int]:
    prefix = 1 if family == "plain" else 15 if family == "rustPatch" else 7
    suffix = {"none": 0, "static": 16, "baseOnly": 48, "workspace": 112}[policy]
    return prefix, prefix + suffix


_EXPECTED_MODES = {
    "optional": "skip",
    "forced": "pin",
    "rustPin": "pin",
    "staticPin": "declaredPin",
    "cheats": "optionalTree",
    "declared": "tree",
    "required": "tree",
}
# Ordered stage bits select the next required check independently of core routing.
_STAGE_FAILURES = {
    "guard": ("guardRejected",),
    "inline": ("changed",),
    "builtin": ("fpViolation",),
    "rust": ("apply", "protected", "rustViolation", "longPath", "unreadable"),
    "configured": ("staticViolation",),
    "base": ("invalidBase", "unreadable"),
    "patched": ("weakPatch", "unreadable"),
}
_FINAL_DECISIONS = {
    "primary": {"failed": "blocked"},
    "output": {"absent": "clear", "matched": "clear", "missing": "vacuous"},
    "preflight": {"ready": "eligible", "io": "retry", "invalid": "blocked"},
}


def _gate_edges(before: live_gate.State) -> dict[str, live_gate.State]:
    """Keys are the complete allowed observations; missing edges preserve state."""
    phase = before.phase
    if phase == "start":
        edges = {family: live_gate.State("profile", family) for family in _GATE_FAMILIES}
        edges["dispatch"] = live_gate.State("dispatch")
        for option in _GATE_OPTIONS:
            decision = "allow" if option in ("node", "host") else "deny"
            edges[option] = live_gate.State("done", option, decision=decision)
        for name, mode in _EXPECTED_MODES.items():
            edges[name] = (
                live_gate.State("done", name, mode, decision="eligible")
                if mode == "skip"
                else live_gate.State("preflight", name, mode)
            )
        return edges
    if phase == "profile":
        return {
            policy: live_gate.State("guard", before.family, policy) for policy in _GATE_POLICIES
        }
    if phase == "dispatch":
        edges = {"eof": replace(before, phase="done", cause="eof")}
        if before.passed < 2:
            edges["byte"] = replace(
                before, passed=before.passed + 1, decision=("grace", "force")[before.passed]
            )
        return edges
    edges = {
        event: replace(before, phase="done", cause=event, decision=decision)
        for event, decision in _FINAL_DECISIONS.get(phase, {}).items()
    }
    if phase == "primary":
        edges["usable"] = replace(
            before, phase="output", cause="usable", passed=before.passed | 128
        )
    if phase in _STAGE_FAILURES:
        _, mask = _expected_gate_masks(before.family, before.policy)
        stages = tuple(_STAGE_FAILURES)
        index = stages.index(phase)
        following = next(
            (stage for i, stage in enumerate(stages) if i > index and mask & (1 << i)), "primary"
        )
        edges["ok"] = replace(before, phase=following, passed=before.passed | (1 << index))
        failures = ("scan", *_STAGE_FAILURES[phase])
        if phase == "guard" and before.family in ("rustPlain", "rustPatch"):
            failures += ("length",)
        for event in failures:
            decision = (
                "hostile"
                if event in _GATE_HOSTILE
                else "vacuous"
                if event in _GATE_VACUOUS
                else "error"
            )
            edges[event] = replace(before, phase="done", cause=event, decision=decision)
    return edges


class Simulation:
    """Single-threaded deterministic simulator for harness, live gate, archive, portfolio, and referee."""

    def __init__(self, seed: int) -> None:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed")
        self.seed = seed
        self.rng = random.Random(seed)
        self.digest = hashlib.sha256(seed.to_bytes(8, "big"))
        self.steps = 0
        self.clock = 0
        self.events = 0
        self.counts: Counter[str] = Counter()

        self.dep_task = ownership.Task()
        self.task = ownership.Task()
        self.schedule = turns.Schedule((0, 1), 2, 2)
        self.gate_state = live_gate.State()
        self.archive = elites.NicheArchive()
        self.hills: tuple[portfolio.HillSpec, ...] = ()
        self.workers: tuple[portfolio.WorkerCapability, ...] = ()
        self.headroom = portfolio.PoolHeadroom(0, 0)
        self.plan: portfolio.AllocationPlan | None = None
        self.ledger_seq = 0
        self.admitted_keys: set[str] = set()

    @property
    def event_trace_digest(self) -> str:
        return self.digest.hexdigest()

    def _format_failure(self, reason: object) -> InvariantFailure:
        return InvariantFailure(
            f"(seed={self.seed}, step={self.steps}, tick={self.clock}, "
            f"digest={self.event_trace_digest}) {reason}"
        )

    def _call[T](self, fn: Callable[[], T]) -> T:
        try:
            return fn()
        except InvariantFailure:
            raise
        except Exception as exc:
            raise self._format_failure(exc) from exc

    def require(self, ok: bool, name: str) -> None:
        if not ok:
            raise self._format_failure(name)

    def event(self, name: str, detail: object = "") -> None:
        self.events += 1
        self.require(self.events <= MAX_EVENTS, "event bound")
        self.clock += self.rng.randint(1, 3)
        self.counts[name] += 1
        self.digest.update(f"{self.clock}:{name}:{detail}\n".encode())

    def refuse(
        self,
        reason: str,
        probe: Callable[[], object],
        *,
        exc_type: type[Exception] = ValueError,
        match: str = "",
    ) -> None:
        self.event("refuse." + reason)
        try:
            probe()
        except exc_type as exc:
            if match and not re.search(match, str(exc)):
                raise self._format_failure(f"{reason}: {exc}") from exc
        except InvariantFailure:
            raise
        except Exception as exc:
            raise self._format_failure(exc) from exc
        else:
            self.require(False, reason)

    # ------------------------------------------------------------------
    # 1. Task ownership
    # ------------------------------------------------------------------

    def decide_task(
        self,
        task: ownership.Task,
        op: ownership.Operation,
        actor: str | None = None,
        *,
        dependencies: bool | None = None,
        initial: str = "open",
    ) -> ownership.Decision:
        return self._call(
            lambda: self._decide_task_impl(
                task, op, actor, dependencies=dependencies, initial=initial
            )
        )

    def _decide_task_impl(
        self,
        task: ownership.Task,
        op: ownership.Operation,
        actor: str | None = None,
        *,
        dependencies: bool | None = None,
        initial: str = "open",
    ) -> ownership.Decision:
        before = task
        decision = self._call(
            lambda: ownership.decide(
                before,
                op,
                actor,
                dependencies=dependencies,
                initial=initial,
            )
        )
        post = decision.task
        accepted = decision.reason == ""
        self.event(
            "task." + op,
            (
                before.status,
                before.owner,
                actor,
                dependencies,
                initial,
                post.status,
                post.owner,
                decision.reason,
            ),
        )
        if not accepted:
            self.require(post == before, "inv_task_refusal")
        if before.status == "completed":
            self.require(not accepted and post == before, "inv_task_terminal")
        if accepted and op == "create":
            self.require(
                before.status == "missing" and post.status == initial and post.owner is None,
                "inv_task_create",
            )
        if accepted and op == "claim":
            self.require(
                before.status == "open"
                and before.owner is None
                and post.status == "claimed"
                and post.owner == actor,
                "inv_task_claim",
            )
        if accepted and op == "complete":
            self.require(
                post.status == "completed"
                and post.owner == actor
                and (
                    before.status == "open"
                    or (before.status == "claimed" and before.owner == actor)
                ),
                "inv_task_complete",
            )
        if accepted and op in ("claim", "complete"):
            self.require(dependencies is True, "inv_task_dependency")
        if accepted and op == "release":
            self.require(
                before.status not in ("missing", "completed")
                and post.status == "open"
                and post.owner is None,
                "inv_task_release",
            )
        return decision

    def ownership_stage(self) -> str:
        return self._call(self._ownership_stage_impl)

    def _ownership_stage_impl(self) -> str:
        self.dep_task = ownership.Task()
        self.task = ownership.Task()

        missing_claim = self.decide_task(self.task, "claim", "a", dependencies=True)
        self.require(missing_claim.reason == "missing", "task missing claim")
        missing_release = self.decide_task(self.task, "release")
        self.require(missing_release.reason == "missing", "task missing release")

        dep_create = self.decide_task(self.dep_task, "create", initial="open")
        self.require(dep_create.reason == "", "dep create")
        self.dep_task = dep_create.task

        initial = self.rng.choice(("open", "open", "blocked", "claimed", "completed"))
        created = self.decide_task(self.task, "create", initial=initial)
        self.require(created.reason == "", "task create")
        self.task = created.task

        dup_create = self.decide_task(self.task, "create", initial="open")
        self.require(dup_create.reason == "exists", "task exists")

        if self.task.status != "completed":
            empty_actor = self.decide_task(self.task, "claim", "", dependencies=True)
            self.require(empty_actor.reason == "empty", "task empty actor")

        if self.task.status == "blocked":
            blocked_done = self.decide_task(self.task, "complete", "a", dependencies=None)
            self.require(blocked_done.reason == "blocked", "task blocked refusal")
            rel = self.decide_task(self.task, "release")
            self.require(rel.reason == "", "task release blocked")
            self.task = rel.task

        if self.task.status == "claimed":
            unavail = self.decide_task(self.task, "claim", "a", dependencies=True)
            self.require(unavail.reason == "unavailable", "task ownerless claim refusal")
            foreign = self.decide_task(self.task, "complete", "a", dependencies=True)
            self.require(foreign.reason == "foreign", "task ownerless complete refusal")
            rel = self.decide_task(self.task, "release")
            self.require(rel.reason == "", "task release imported")
            self.task = rel.task

        winner = "a"
        if self.task.status == "open":
            read_probe = self.decide_task(self.task, "claim", "a", dependencies=None)
            self.require(read_probe.reason == "read", "task dependency read")
            unfinished_claim = self.decide_task(
                self.task, "claim", "a", dependencies=self.dep_task.status == "completed"
            )
            self.require(unfinished_claim.reason == "unfinished", "task dependency gate")
            unfinished_done = self.decide_task(
                self.task, "complete", "a", dependencies=self.dep_task.status == "completed"
            )
            self.require(unfinished_done.reason == "unfinished", "task complete dependency gate")

            dep_done = self.decide_task(self.dep_task, "complete", "a", dependencies=True)
            self.require(dep_done.reason == "", "dep complete")
            self.dep_task = dep_done.task
            deps_ready = self.dep_task.status == "completed"

            path = self.rng.choice(("direct", "owner", "release_reclaim"))
            self.event("task.path." + path)
            if path == "direct":
                done = self.decide_task(self.task, "complete", "a", dependencies=deps_ready)
                self.require(done.reason == "", "task direct complete")
                self.task = done.task
                winner = "a"
            else:
                claimed = self.decide_task(self.task, "claim", "a", dependencies=deps_ready)
                self.require(claimed.reason == "", "task exclusive claim")
                self.task = claimed.task

                steal = self.decide_task(self.task, "claim", "b", dependencies=deps_ready)
                self.require(steal.reason == "unavailable", "task contention refusal")
                foreign = self.decide_task(self.task, "complete", "b", dependencies=deps_ready)
                self.require(foreign.reason == "foreign", "task foreign complete refusal")

                if path == "release_reclaim":
                    rel = self.decide_task(self.task, "release")
                    self.require(rel.reason == "", "task admin release")
                    self.task = rel.task
                    reclaim = self.decide_task(self.task, "claim", "b", dependencies=deps_ready)
                    self.require(reclaim.reason == "", "task reclaim after release")
                    self.task = reclaim.task
                    done = self.decide_task(self.task, "complete", "b", dependencies=deps_ready)
                    self.require(done.reason == "", "task owner complete b")
                    self.task = done.task
                    winner = "b"
                else:
                    done = self.decide_task(self.task, "complete", "a", dependencies=deps_ready)
                    self.require(done.reason == "", "task owner complete a")
                    self.task = done.task
                    winner = "a"

        # Terminal finality probes on completed task.
        term_rel = self.decide_task(self.task, "release")
        self.require(term_rel.reason == "terminal", "task terminal release")
        term_claim = self.decide_task(self.task, "claim", "b", dependencies=True)
        self.require(term_claim.reason == "unavailable", "task terminal claim")
        term_done = self.decide_task(self.task, "complete", "a", dependencies=True)
        self.require(term_done.reason == "completed", "task terminal complete")
        return winner

    # ------------------------------------------------------------------
    # 2. Harness turns
    # ------------------------------------------------------------------

    def settle_turn(self, turn: turns.Turn) -> turns.Schedule:
        return self._call(lambda: self._settle_turn_impl(turn))

    def _settle_turn_impl(self, turn: turns.Turn) -> turns.Schedule:
        before = self.schedule
        after = self._call(lambda: before.settle(turn))
        self.schedule = after
        self.event(
            "turns." + turn.result,
            (
                before.round_no,
                before.index,
                before.used,
                turn.attempt,
                turn.metric,
                turn.delta,
                after.round_no,
                after.index,
                after.used,
                sorted(after.abandoned),
                sorted(after.solved),
                after.winner,
                after.parent,
            ),
        )
        self._check_turns_invariants(before, turn, after)
        return after

    def _check_turns_invariants(
        self, before: turns.Schedule, turn: turns.Turn, after: turns.Schedule
    ) -> None:
        if before.done:
            self.require(after == before, "inv_turns_terminal")
            return

        self.require(
            0 <= after.used < after.cap and after.round_no <= after.rounds + 1,
            "inv_turns_slots",
        )
        same_slot = after.round_no == before.round_no and after.index == before.index
        retry_within_cap = turn.result in ("fail", "verification") and before.used + 1 < before.cap
        if retry_within_cap:
            self.require(
                same_slot
                and after.used == before.used + 1
                and after.abandoned == before.abandoned
                and after.solved == before.solved
                and after.winner == before.winner
                and after.metric == before.metric
                and after.parent == before.parent,
                "inv_turns_slots",
            )
            return

        self.require(not same_slot and after.used == 0, "inv_turns_slots")

        # Quarantine and alias invariants.
        self.require(before.abandoned <= after.abandoned, "inv_turns_quarantine")
        if turn.result == "proposal":
            self.require(before.adapters[before.index] in after.abandoned, "inv_turns_quarantine")
        if len(set(after.adapters)) == 1 and after.abandoned:
            self.require(
                all(adapter in after.abandoned for adapter in after.adapters) and after.done,
                "inv_turns_alias",
            )
        if not after.done:
            self.require(
                after.adapters[after.index] not in after.abandoned,
                "inv_turns_quarantine",
            )

        # Solved invariant.
        self.require(before.solved <= after.solved, "inv_turns_solved")
        if turn.result == "pass" and before.unsolved_only:
            self.require(before.index in after.solved, "inv_turns_solved")
        if not after.done:
            self.require(after.index not in after.solved, "inv_turns_solved")

        # Promotion invariant.
        expected_promote = (
            turn.result == "pass"
            and turn.metric is not None
            and math.isfinite(turn.metric)
            and (before.metric is None or turn.delta > 0)
        )
        if expected_promote:
            self.require(
                after.winner == turn.attempt and after.metric == turn.metric,
                "inv_turns_promotion",
            )
        else:
            self.require(
                after.winner == before.winner and after.metric == before.metric,
                "inv_turns_promotion",
            )
        if before.metric is not None and after.metric is not None:
            self.require(after.metric >= before.metric, "inv_turns_promotion")

        # Parent pinning / round-boundary advance invariant.
        if not after.done:
            if after.round_no == before.round_no:
                self.require(after.parent == before.parent, "inv_turns_parent")
            else:
                self.require(after.parent == after.winner, "inv_turns_parent")

        # Cursor advancement / exhaustion invariant.
        eligible = [
            idx
            for idx, adapter in enumerate(after.adapters)
            if adapter not in after.abandoned and idx not in after.solved
        ]
        if not eligible:
            self.require(
                after.done and after.round_no == after.rounds + 1 and after.index == 0,
                "inv_turns_cursor",
            )
        else:
            later = [idx for idx in eligible if idx > before.index]
            if later:
                self.require(
                    after.round_no == before.round_no and after.index == later[0],
                    "inv_turns_cursor",
                )
            else:
                self.require(
                    after.round_no == before.round_no + 1 and after.index == eligible[0],
                    "inv_turns_cursor",
                )

    def turns_stage(self, owner: str) -> tuple[float | None, str | None]:
        return self._call(lambda: self._turns_stage_impl(owner))

    def _turns_stage_impl(self, owner: str) -> tuple[float | None, str | None]:
        self.refuse(
            "schedule_empty_adapters",
            lambda: turns.Schedule((), 2, 2),
            match="invalid schedule bounds",
        )
        self.refuse(
            "schedule_neg_rounds",
            lambda: turns.Schedule((0,), -1, 2),
            match="invalid schedule bounds",
        )
        self.refuse(
            "schedule_zero_cap",
            lambda: turns.Schedule((0,), 2, 0),
            match="invalid schedule bounds",
        )

        mode = self.rng.choice(("arena", "alias", "unsolved"))
        self.event("turns.mode." + mode, owner)
        adapters = (0, 0) if mode == "alias" else (0, 1)
        cap = self.rng.choice((2, 3))
        self.schedule = self._call(
            lambda: turns.Schedule(adapters, rounds=2, cap=cap, unsolved_only=mode == "unsolved")
        )

        max_turns = self.schedule.rounds * len(adapters) * cap + 2
        for attempt_seq in range(1, max_turns + 1):
            if self.schedule.done:
                break
            attempt_id = f"{owner}-s{self.steps}-t{attempt_seq}"
            kind = self.rng.choice(
                ("fail", "verification", "proposal", "pass_improve", "pass_tie", "pass_nan")
            )
            self.event("turns.kind." + kind)
            if kind in ("fail", "verification", "proposal"):
                turn = turns.Turn(cast(turns.Result, kind), attempt_id)
            elif kind == "pass_nan":
                turn = turns.Turn("pass", attempt_id, float("nan"), 1.0)
            elif kind == "pass_tie":
                ref = self.schedule.metric if self.schedule.metric is not None else 1.0
                delta = self.rng.choice((0.0, -0.5)) if self.schedule.metric is not None else 0.0
                turn = turns.Turn("pass", attempt_id, ref + delta, delta)
            else:
                base = self.schedule.metric if self.schedule.metric is not None else 0.0
                step_gain = float(self.rng.randint(1, 3))
                turn = turns.Turn("pass", attempt_id, base + step_gain, step_gain)
            self.settle_turn(turn)

        self.require(self.schedule.done, "turns bounded drain")
        # Post-terminal probe: must be a strict no-op.
        self.settle_turn(turns.Turn("verification", f"{owner}-late"))
        return self.schedule.metric, self.schedule.winner

    # ------------------------------------------------------------------
    # 3. Live gate + lock-ordered ledger admission
    # ------------------------------------------------------------------

    def step_gate(self, event: str, *, via_lifecycle: bool = False) -> live_gate.State:
        return self._call(lambda: self._step_gate_impl(event, via_lifecycle=via_lifecycle))

    def _step_gate_impl(self, event: str, *, via_lifecycle: bool = False) -> live_gate.State:
        before = self.gate_state
        observations = self._call(lambda: live_gate.observations(before))
        allowed = event in observations
        if via_lifecycle:
            after = self._call(lambda: live_gate.Lifecycle().step(before, event))
        else:
            after = self._call(lambda: live_gate.transition(before, event))
        self.gate_state = after
        self.event(
            "gate." + event,
            (
                before.phase,
                after.phase,
                after.family,
                after.policy,
                after.passed,
                after.cause,
                after.decision,
                allowed,
            ),
        )
        self._check_gate_invariants(before, event, observations, after)
        return after

    def _check_gate_invariants(
        self,
        before: live_gate.State,
        event: str,
        observations: tuple[str, ...],
        state: live_gate.State,
    ) -> None:
        edges = _gate_edges(before)
        self.require(set(observations) == edges.keys(), "inv_gate_allowed")
        if event not in edges:
            self.require(state == before, "inv_gate_out_of_order")
            return
        if before.phase == "dispatch" or event == "dispatch":
            self.require(state == edges[event], "inv_gate_signal")
            return
        tag = "inv_gate_order"
        if event in _GATE_OPTIONS:
            tag = "inv_gate_jail"
        elif event in _EXPECTED_MODES or before.phase == "preflight":
            tag = "inv_gate_preflight"
        elif event in _GATE_READ_ERRORS:
            tag = "inv_gate_read"
        self.require(state == edges[event], tag)

        # Jail precedence invariant.
        if state.family in _GATE_OPTIONS:
            expected_allow = self._call(
                lambda: live_gate.fallback_allowed(
                    strict=state.family in ("strictNode", "strictHost"),
                    opted_in=state.family != "disabled",
                    dedicated=state.family == "dedicated",
                )
            )
            strict_expected = state.family in ("node", "host")
            self.require(
                expected_allow == strict_expected
                and state.phase == "done"
                and state.decision == ("allow" if strict_expected else "deny"),
                "inv_gate_jail",
            )
            return

        # Preflight invariant.
        if state.family in _PREFLIGHT_SPEC:
            pol, is_rust, force_pin, declared = _PREFLIGHT_SPEC[state.family]
            mode = self._call(
                lambda: live_gate.preflight_mode(
                    pol, rust=is_rust, force_pin=force_pin, declared=declared
                )
            )
            expected_mode = _EXPECTED_MODES[state.family]
            self.require(
                mode == expected_mode and state.policy == expected_mode, "inv_gate_preflight"
            )
            if state.family == "optional":
                self.require(
                    state.phase == "done" and state.decision == "eligible",
                    "inv_gate_preflight",
                )
            elif state.phase == "done":
                expected_decision = {"ready": "eligible", "io": "retry", "invalid": "blocked"}[
                    state.cause
                ]
                self.require(state.decision == expected_decision, "inv_gate_preflight")
            else:
                self.require(
                    state.phase == "preflight" and state.decision == "", "inv_gate_preflight"
                )
            return

        # Patch inspection pipeline invariants.
        if state.family in _GATE_FAMILIES and state.phase != "profile":
            prefix, complete = _expected_gate_masks(state.family, state.policy)
            phase = state.phase
            cause = state.cause
            passed = state.passed
            if phase == "guard":
                self.require(passed == 0, "inv_gate_order")
            elif phase == "inline":
                self.require(state.family != "plain" and passed == 1, "inv_gate_order")
            elif phase == "builtin":
                self.require(passed == 3, "inv_gate_order")
            elif phase == "rust":
                self.require(state.family == "rustPatch" and passed == 7, "inv_gate_order")
            elif phase == "configured":
                self.require(state.policy != "none" and passed == prefix, "inv_gate_order")
            elif phase == "base":
                self.require(
                    state.policy in ("baseOnly", "workspace") and passed == prefix + 16,
                    "inv_gate_order",
                )
            elif phase == "patched":
                self.require(
                    state.policy == "workspace" and passed == prefix + 48,
                    "inv_gate_order",
                )
            elif phase == "primary":
                self.require(passed == complete, "inv_gate_order")
            elif phase == "output":
                self.require(cause == "usable" and passed == complete + 128, "inv_gate_output")

            if phase != "done":
                self.require(state.decision == "", "inv_gate_order")

            if cause in ("length", "guardRejected"):
                self.require(passed == 0, "inv_gate_order")
            elif cause == "changed":
                self.require(passed == 1, "inv_gate_order")
            elif cause == "fpViolation":
                self.require(passed == 3, "inv_gate_order")
            elif cause in ("apply", "protected", "rustViolation", "longPath"):
                self.require(passed == 7, "inv_gate_order")
            elif cause == "staticViolation":
                self.require(passed == prefix, "inv_gate_order")
            elif cause == "invalidBase":
                self.require(passed == prefix + 16, "inv_gate_order")
            elif cause == "weakPatch":
                self.require(passed == prefix + 48, "inv_gate_order")
            elif cause == "unreadable":
                self.require(passed in (7, prefix + 16, prefix + 48), "inv_gate_order")

            if cause in _GATE_HOSTILE:
                self.require(state.decision == "hostile", "inv_gate_verdict")
            elif cause in _GATE_VACUOUS:
                self.require(state.decision == "vacuous", "inv_gate_verdict")
            elif cause in _GATE_ERRORS:
                self.require(state.decision == "error", "inv_gate_verdict")
            elif cause in _GATE_READ_ERRORS:
                self.require(state.decision == "error", "inv_gate_read")
            elif cause == "failed":
                self.require(state.decision == "blocked", "inv_gate_output")
            elif cause == "missing":
                self.require(
                    state.decision == "vacuous" and passed == complete + 128,
                    "inv_gate_output",
                )
            elif cause in ("matched", "absent"):
                self.require(
                    state.decision == "clear" and passed == complete + 128,
                    "inv_gate_output",
                )

    def admit_ledger(
        self,
        publication_key: str,
        *,
        preflight_decision: str,
        patch_decision: str,
        signal_decision: str,
        locks: tuple[str, ...],
    ) -> bool:
        return self._call(
            lambda: self._admit_ledger_impl(
                publication_key,
                preflight_decision=preflight_decision,
                patch_decision=patch_decision,
                signal_decision=signal_decision,
                locks=locks,
            )
        )

    def _admit_ledger_impl(
        self,
        publication_key: str,
        *,
        preflight_decision: str,
        patch_decision: str,
        signal_decision: str,
        locks: tuple[str, ...],
    ) -> bool:
        # Simulator-only lock ordering and single admission around live_gate, not a core reducer.
        ordered = locks == ("gate", "ledger")
        self.event(
            "ledger.attempt",
            (publication_key, preflight_decision, patch_decision, signal_decision, locks, ordered),
        )
        if not ordered:
            self.require(False, "inv_lock_order")
        eligible = (
            preflight_decision == "eligible"
            and patch_decision == "clear"
            and signal_decision != "force"
        )
        if not eligible:
            self.require(publication_key not in self.admitted_keys, "inv_ledger_fail_closed")
            return False
        before_seq = self.ledger_seq
        if publication_key in self.admitted_keys:
            self.event("ledger.duplicate", publication_key)
            return False
        self.admitted_keys.add(publication_key)
        self.ledger_seq += 1
        self.event("ledger.admit", (publication_key, self.ledger_seq))
        self.require(self.ledger_seq == before_seq + 1, "inv_ledger_single_admission")
        return True

    def live_gate_stage(self) -> bool:
        return self._call(self._live_gate_stage_impl)

    def _live_gate_stage_impl(self) -> bool:
        # 1. Jail precedence window.
        self.gate_state = live_gate.State()
        option = self.rng.choice(_GATE_OPTIONS)
        self.step_gate(option, via_lifecycle=True)
        self.step_gate("ok")  # out-of-order probe at done

        # 2. Preflight window.
        self.gate_state = live_gate.State()
        preflight_event = self.rng.choice(tuple(_PREFLIGHT_SPEC))
        self.step_gate(preflight_event)
        if self.gate_state.phase == "preflight":
            self.step_gate("matched")  # out-of-order probe
            self.step_gate(self.rng.choice(("ready", "ready", "io", "invalid")))
        preflight_decision = self.gate_state.decision

        # 3. Signal dispatch window.
        self.gate_state = live_gate.State()
        self.step_gate("dispatch")
        delivered_bytes = self.rng.choice((0, 1, 2))
        for _ in range(delivered_bytes):
            self.step_gate("byte")
        if delivered_bytes == 2:
            self.step_gate("byte")  # 3rd byte must be refused
        self.step_gate("eof")
        signal_decision = self.gate_state.decision

        # 4. Patch inspection pipeline window.
        self.gate_state = live_gate.State()
        family = self.rng.choice(_GATE_FAMILIES)
        policy = self.rng.choice(_GATE_POLICIES)
        self.step_gate(family)
        self.step_gate(policy)
        expected_start = self._call(
            lambda: live_gate.inspection(
                fp2=family != "plain",
                rust=family in ("rustPlain", "rustPatch"),
                touches_rust=family == "rustPatch",
                policy=policy,
            )
        )
        self.require(self.gate_state == expected_start, "inv_gate_order")
        self.step_gate("matched")  # out-of-order before output

        for _ in range(12):
            if self.gate_state.phase == "done":
                break
            obs = self._call(lambda: live_gate.observations(self.gate_state))
            if self.gate_state.phase == "output":
                self.step_gate("ok")  # out-of-order at output
                choice = self.rng.choice(obs)
            elif self.gate_state.phase == "primary":
                choice = self.rng.choice(("usable", "usable", "failed"))
            elif "ok" in obs and self.rng.randrange(10) < 7:
                choice = "ok"
            else:
                non_ok = tuple(item for item in obs if item != "ok")
                choice = self.rng.choice(non_ok) if non_ok else "ok"
            self.step_gate(choice, via_lifecycle=self.gate_state.phase == "primary")

        self.require(self.gate_state.phase == "done", "gate bounded drain")
        patch_decision = self.gate_state.decision

        # 5. Lock-ordered concurrent ledger admission simulation (2 racing writers).
        pub_key = f"pub-{self.steps}"
        first = self.admit_ledger(
            pub_key,
            preflight_decision=preflight_decision,
            patch_decision=patch_decision,
            signal_decision=signal_decision,
            locks=("gate", "ledger"),
        )
        second = self.admit_ledger(
            pub_key,
            preflight_decision=preflight_decision,
            patch_decision=patch_decision,
            signal_decision=signal_decision,
            locks=("gate", "ledger"),
        )
        self.require(not second, "inv_ledger_single_admission")
        return first

    # ------------------------------------------------------------------
    # 4. MAP-Elites + Portfolio + Referee
    # ------------------------------------------------------------------

    def archive_insert(
        self,
        entry: elites.NicheEntry,
        *,
        allow_worse_than_baseline: bool = False,
    ) -> elites.InsertResult:
        return self._call(
            lambda: self._archive_insert_impl(
                entry, allow_worse_than_baseline=allow_worse_than_baseline
            )
        )

    def _archive_insert_impl(
        self,
        entry: elites.NicheEntry,
        *,
        allow_worse_than_baseline: bool = False,
    ) -> elites.InsertResult:
        before = self.archive
        before_best = before.global_best()
        after, result = self._call(
            lambda: before.insert(entry, allow_worse_than_baseline=allow_worse_than_baseline)
        )
        self.archive = after
        self.event(
            "archive.insert." + result.reason,
            (
                entry.attempt_id,
                entry.niche_key,
                entry.metric,
                result.accepted,
                result.replaced_attempt_id,
                result.is_global_best,
                len(after.entries),
            ),
        )
        self._check_archive_invariants(
            before, before_best, entry, allow_worse_than_baseline, after, result
        )
        return result

    def _check_archive_invariants(
        self,
        before: elites.NicheArchive,
        before_best: elites.NicheEntry | None,
        entry: elites.NicheEntry,
        allow_worse: bool,
        after: elites.NicheArchive,
        result: elites.InsertResult,
    ) -> None:
        self.require(len(after.entries) <= after.config.max_niches, "inv_archive_cap")
        self.require(before.seen_attempt_ids <= after.seen_attempt_ids, "inv_archive_seen")

        def rank(item: elites.NicheEntry) -> tuple[float, int, str]:
            return (
                item.metric if before.direction == "minimize" else -item.metric,
                item.step_added,
                item.attempt_id,
            )

        ordered = sorted(before.entries.values(), key=rank)
        self.require(before_best == (ordered[0] if ordered else None), "inv_archive_best_monotone")
        if result.accepted:
            self.require(result.niche_key == entry.niche_key, "inv_archive_key")
        else:
            self.require(not result.is_global_best, "inv_archive_global_flag")
        if entry.attempt_id in before.seen_attempt_ids:
            self.require(
                not result.accepted and result.reason == "duplicate_attempt" and after == before,
                "inv_archive_duplicate",
            )
            return

        if (
            before.baseline_metric is not None
            and not allow_worse
            and _expected_worse(entry.metric, before.baseline_metric, before.direction)
        ):
            self.require(
                not result.accepted and result.reason == "worse_than_baseline" and after == before,
                "inv_archive_baseline",
            )
            return

        def expected_archive(victim: elites.NicheEntry | None = None) -> elites.NicheArchive:
            entries = dict(before.entries)
            if victim is not None:
                del entries[victim.niche_key]
            entries[entry.niche_key] = entry
            return replace(
                before,
                entries=entries,
                seen_attempt_ids=before.seen_attempt_ids | {entry.attempt_id},
            )

        existing = before.entries.get(entry.niche_key)
        if existing is not None:
            improves = _expected_improves(
                entry.metric, existing.metric, before.direction, before.config
            )
            if not improves:
                self.require(
                    not result.accepted
                    and result.reason == "below_improvement_threshold"
                    and after == before,
                    "inv_archive_threshold",
                )
            else:
                self.require(
                    result.accepted
                    and result.reason == "replaced_incumbent"
                    and result.replaced_attempt_id == existing.attempt_id
                    and after == expected_archive(),
                    "inv_archive_threshold",
                )
        elif len(before.entries) < before.config.max_niches:
            self.require(
                result.accepted
                and result.reason == "new_niche"
                and result.replaced_attempt_id is None
                and after == expected_archive(),
                "inv_archive_cap",
            )
        else:
            victim = ordered[-1] if len(ordered) > 1 else None
            if victim and _expected_improves(
                entry.metric, victim.metric, before.direction, before.config
            ):
                self.require(
                    result.accepted
                    and result.reason == "evicted_worst_niche"
                    and result.replaced_attempt_id == victim.attempt_id
                    and after == expected_archive(victim),
                    "inv_archive_eviction",
                )
            else:
                self.require(
                    not result.accepted and result.reason == "archive_full" and after == before,
                    "inv_archive_eviction",
                )

        self.require(
            result.is_global_best
            == (result.accepted and min(after.entries.values(), key=rank) == entry),
            "inv_archive_global_flag",
        )
        after_best = after.global_best()
        if before_best is not None and after_best is not None:
            if before.direction == "minimize":
                self.require(after_best.metric <= before_best.metric, "inv_archive_best_monotone")
            else:
                self.require(after_best.metric >= before_best.metric, "inv_archive_best_monotone")

    def archive_stage(self) -> elites.NicheArchive:
        return self._call(self._archive_stage_impl)

    def _archive_stage_impl(self) -> elites.NicheArchive:
        self.refuse(
            "archive_bool_cap", lambda: elites.NicheConfig(max_niches=True), match="max_niches"
        )
        valid = elites.NicheArchive().to_json()
        duplicate = valid.replace("{", '{"baseline_metric":null,', 1)
        nonfinite = valid.replace('"baseline_metric":null', '"baseline_metric":NaN')
        self.refuse(
            "archive_bad_json",
            lambda: elites.NicheArchive.from_json(duplicate),
            match="duplicate JSON object key",
        )
        self.refuse(
            "archive_nan_json",
            lambda: elites.NicheArchive.from_json(nonfinite),
            match="non-finite JSON numeric constant",
        )

        axis = self.rng.choice(_NICHE_AXES)
        direction = self.rng.choice(_DIRECTIONS)
        max_niches = self.rng.choice((2, 3))
        config = self._call(
            lambda: elites.NicheConfig(
                axis=axis,
                max_niches=max_niches,
                noise_floor_ratio=0.02,
                min_delta=0.05,
                exploration_c=1.0,
            )
        )
        baseline = 10.0
        self.archive = self._call(
            lambda: elites.NicheArchive(
                direction=direction, baseline_metric=baseline, config=config
            )
        )
        sign = -1.0 if direction == "minimize" else 1.0

        # Build distinct diffs across paths/scopes/sizes.
        diff_specs: tuple[tuple[tuple[str, ...], int], ...] = (
            ((_DIFF_PATHS[0],), 2),
            ((_DIFF_PATHS[1],), 12),
            ((_DIFF_PATHS[2], _DIFF_PATHS[3]), 4),
            ((_DIFF_PATHS[3],), 3),
        )
        descriptors: list[elites.DiffDescriptor] = []
        for paths, churn in diff_specs:
            diff_text = _make_diff(paths, churn)
            desc = self._call(
                lambda dt=diff_text, ax=axis: elites.describe_unified_diff(dt, axis=ax)
            )
            recomputed = self._call(lambda d=desc, ax=axis: elites.compute_niche_key(d, ax))
            self.require(recomputed == desc.niche_key, "inv_archive_niche_key")
            descriptors.append(desc)

        # Probe NaN metric refusal on NicheEntry.
        self.refuse(
            "archive_nan_metric",
            lambda: elites.NicheEntry(
                attempt_id="nan-0",
                niche_key=descriptors[0].niche_key,
                metric=float("nan"),
                parent_attempt_id=None,
                descriptor=descriptors[0],
            ),
            match="metric",
        )

        # 1. Worse-than-baseline candidate (refused).
        worse_entry = elites.NicheEntry(
            attempt_id=f"s{self.steps}-worse",
            niche_key=descriptors[0].niche_key,
            metric=baseline - sign * 1.5,
            parent_attempt_id=None,
            descriptor=descriptors[0],
            step_added=1,
        )
        self.archive_insert(worse_entry)

        # 2. Seed initial niches.
        first_id = f"s{self.steps}-e0"
        first_metric = baseline + sign * (1.0 + self.rng.randint(1, 3) * 0.25)
        self.archive_insert(
            elites.NicheEntry(
                attempt_id=first_id,
                niche_key=descriptors[0].niche_key,
                metric=first_metric,
                parent_attempt_id=None,
                descriptor=descriptors[0],
                step_added=1,
            )
        )

        # 3. Duplicate attempt_id replay (refused).
        self.archive_insert(
            elites.NicheEntry(
                attempt_id=first_id,
                niche_key=descriptors[0].niche_key,
                metric=first_metric + sign * 2.0,
                parent_attempt_id=None,
                descriptor=descriptors[0],
                step_added=2,
            )
        )

        # 4. Below-threshold candidate in same niche (refused).
        self.archive_insert(
            elites.NicheEntry(
                attempt_id=f"s{self.steps}-noise",
                niche_key=descriptors[0].niche_key,
                metric=first_metric + sign * 0.01,
                parent_attempt_id=first_id,
                descriptor=descriptors[0],
                step_added=2,
            )
        )

        # 5. Strictly improving replacement in same niche (accepted).
        improved_id = f"s{self.steps}-e0b"
        improved_metric = first_metric + sign * 1.5
        self.archive_insert(
            elites.NicheEntry(
                attempt_id=improved_id,
                niche_key=descriptors[0].niche_key,
                metric=improved_metric,
                parent_attempt_id=first_id,
                descriptor=descriptors[0],
                step_added=3,
            )
        )

        # 6. Fill remaining niches and test full-archive eviction & rejection.
        for idx in range(1, len(descriptors)):
            delta = 0.5 * idx if idx < len(descriptors) - 1 else self.rng.choice((0.2, 3.0))
            cand = elites.NicheEntry(
                attempt_id=f"s{self.steps}-n{idx}",
                niche_key=descriptors[idx].niche_key,
                metric=baseline + sign * delta,
                parent_attempt_id=improved_id,
                descriptor=descriptors[idx],
                step_added=3 + idx,
            )
            self.archive_insert(cand)

        # 7. Deterministic UCB parent selection + counter updates + JSON round-trip.
        p1 = self._call(
            lambda: self.archive.select_parents(2, seed_step=self.steps, reserve_global_best=True)
        )
        p2 = self._call(
            lambda: self.archive.select_parents(2, seed_step=self.steps, reserve_global_best=True)
        )
        self.require(p1 == p2 and len({e.attempt_id for e in p1}) == len(p1), "inv_archive_ucb")
        best = self.archive.global_best()
        if best is not None and p1:
            self.require(p1[0] == best, "inv_archive_ucb")
            before_sel = self.archive.total_selections
            self.archive = self._call(lambda: self.archive.record_selection(best.attempt_id))
            self.require(self.archive.total_selections == before_sel + 1, "inv_archive_selection")
            self.archive = self._call(
                lambda: self.archive.record_offspring_outcome(best.attempt_id, improved=True)
            )
            updated_best = self.archive.get_by_attempt_id(best.attempt_id)
            self.require(
                updated_best is not None and updated_best.offspring_improvements == 1,
                "inv_archive_offspring",
            )
            excluded = self._call(
                lambda: self.archive.select_parents(
                    2,
                    seed_step=self.steps,
                    exclude_attempt_ids=frozenset({best.attempt_id}),
                    reserve_global_best=True,
                )
            )
            self.require(
                all(item.attempt_id != best.attempt_id for item in excluded),
                "inv_archive_exclude",
            )

        raw_json = self._call(lambda: self.archive.to_json())
        restored = self._call(lambda: elites.NicheArchive.from_json(raw_json))
        self.event("archive.roundtrip", len(restored.entries))
        self.require(
            restored == self.archive and restored.to_json() == raw_json,
            "inv_archive_roundtrip",
        )
        return self.archive

    def allocate_step(
        self,
        hills: tuple[portfolio.HillSpec, ...],
        workers: tuple[portfolio.WorkerCapability, ...],
        headroom: portfolio.PoolHeadroom,
        *,
        strategy: Literal["spread", "pack"] = "spread",
    ) -> portfolio.AllocationPlan:
        return self._call(
            lambda: self._allocate_step_impl(hills, workers, headroom, strategy=strategy)
        )

    def _allocate_step_impl(
        self,
        hills: tuple[portfolio.HillSpec, ...],
        workers: tuple[portfolio.WorkerCapability, ...],
        headroom: portfolio.PoolHeadroom,
        *,
        strategy: Literal["spread", "pack"] = "spread",
    ) -> portfolio.AllocationPlan:
        self.hills = hills
        self.workers = workers
        self.headroom = headroom
        plan = self._call(
            lambda: portfolio.allocate_portfolio(
                hills,
                workers,
                headroom,
                placement_strategy=strategy,
            )
        )
        self.plan = plan
        self.event(
            "portfolio." + strategy,
            (
                plan.total_allocated,
                plan.paused_hills,
                plan.capped_by_inference,
                tuple(sorted(plan.slots_by_hill.items())),
            ),
        )
        self._check_portfolio_invariants(hills, workers, headroom, plan)
        return plan

    def _check_portfolio_invariants(
        self,
        hills: tuple[portfolio.HillSpec, ...],
        workers: tuple[portfolio.WorkerCapability, ...],
        headroom: portfolio.PoolHeadroom,
        plan: portfolio.AllocationPlan,
    ) -> None:
        hills_by_id = {h.hill_id: h for h in hills}
        workers_by_id = {w.worker_id: w for w in workers}

        expected_paused = tuple(
            sorted(
                h.hill_id
                for h in hills
                if h.paused
                or h.consecutive_stalls >= h.stall_pause_threshold
                or 0 < h.infra_error_pause_threshold <= h.consecutive_infra_errors
            )
        )
        free: dict[str, int] = {}
        for w in workers:
            if not w.healthy or w.draining or w.witness_only:
                continue
            room = w.max_slots - w.active_slots
            hib = w.hibernation
            if hib:
                reserve = max(
                    hib.wake_queue_depth,
                    int(hib.hibernated_session_slots > 0 and hib.max_active_exec_slots > 1),
                )
                room = (
                    0
                    if hib.pressure_mode == "hard_freeze"
                    else max(
                        0,
                        min(
                            room,
                            hib.admissible_new,
                            hib.max_active_exec_slots - hib.active_exec_slots - reserve,
                            hib.max_logical_sessions - hib.logical_sessions,
                        ),
                    )
                )
            free[w.worker_id] = room
        self.require(plan.paused_hills == expected_paused, "inv_portfolio_paused")

        total_from_hills = 0
        worker_assigned: dict[str, int] = {}
        frontier_used = 0
        oss_used = 0
        any_used = 0
        for hid, count in plan.slots_by_hill.items():
            hill = hills_by_id[hid]
            hill_assign = plan.assignments[hid]
            self.require(sum(hill_assign.values()) == count, "inv_portfolio_conservation")
            if hid in expected_paused:
                self.require(count == 0 and not hill_assign, "inv_portfolio_paused")
            self.require(
                0 <= count <= max(0, hill.max_slots - hill.active_slots), "inv_portfolio_hill_cap"
            )
            total_from_hills += count
            if hill.inference_tier == "frontier":
                frontier_used += count
            elif hill.inference_tier == "oss":
                oss_used += count
            else:
                any_used += count
            for wid, slots in hill_assign.items():
                worker = workers_by_id[wid]
                self.require(
                    slots > 0
                    and wid in free
                    and worker.hardware == hill.required_hardware
                    and hill.required_tags <= worker.tags,
                    "inv_portfolio_capability",
                )
                worker_assigned[wid] = worker_assigned.get(wid, 0) + slots

        self.require(total_from_hills == plan.total_allocated, "inv_portfolio_conservation")
        for wid, used in worker_assigned.items():
            self.require(used <= free[wid], "inv_portfolio_worker_cap")

        self.require(
            frontier_used <= headroom.frontier_slots
            and oss_used <= headroom.oss_slots
            and (frontier_used + oss_used + any_used)
            <= headroom.frontier_slots + headroom.oss_slots,
            "inv_portfolio_inference_2bucket",
        )

        expected_compute: dict[str, int] = {}
        for worker in workers:
            if worker.worker_id in free:
                expected_compute[worker.hardware] = (
                    expected_compute.get(worker.hardware, 0) + free[worker.worker_id]
                )
        self.require(
            dict(plan.available_compute_by_hardware) == dict(sorted(expected_compute.items())),
            "inv_portfolio_compute_summary",
        )

        # Hall bounds on the generated sets (at most three hills) account for
        # possible worker reassignment without relying on core placement code.
        active = sorted(
            (h for h in hills if h.hill_id not in expected_paused),
            key=lambda h: (
                -Fraction(h.priority * (1 + h.recent_improvements), 1 + h.consecutive_stalls),
                h.hill_id,
            ),
        )
        self.require(set(plan.slots_by_hill) == set(hills_by_id), "inv_portfolio_conservation")
        bounds = [
            (
                group,
                sum(
                    free[w.worker_id]
                    for w in workers
                    if w.worker_id in free
                    and any(
                        w.hardware == h.required_hardware and h.required_tags <= w.tags
                        for h in group
                    )
                ),
            )
            for n in range(1, len(active) + 1)
            for group in combinations(active, n)
        ]

        def room_for(hill: portfolio.HillSpec, counts: dict[str, int]) -> tuple[bool, bool]:
            compute = all(
                sum(counts[h.hill_id] for h in group) < cap
                for group, cap in bounds
                if hill in group
            )
            tier = hill.inference_tier
            inference = sum(counts.values()) < headroom.frontier_slots + headroom.oss_slots and (
                tier == "any"
                or sum(counts[h.hill_id] for h in active if h.inference_tier == tier)
                < (headroom.frontier_slots if tier == "frontier" else headroom.oss_slots)
            )
            return compute, inference

        floor = dict.fromkeys(hills_by_id, 0)
        for h in active:
            while floor[h.hill_id] < h.min_slots - h.active_slots and all(room_for(h, floor)):
                floor[h.hill_id] += 1
            self.require(
                plan.slots_by_hill[h.hill_id] >= floor[h.hill_id], "inv_portfolio_min_priority"
            )
        capped = False
        for h in active:
            if plan.slots_by_hill[h.hill_id] < h.max_slots - h.active_slots:
                compute, inference = room_for(h, dict(plan.slots_by_hill))
                self.require(not (compute and inference), "inv_portfolio_progress")
                capped |= compute and not inference
        self.require(plan.capped_by_inference == capped, "inv_portfolio_inference_cap")

    def portfolio_stage(self) -> portfolio.AllocationPlan:
        return self._call(self._portfolio_stage_impl)

    def _portfolio_stage_impl(self) -> portfolio.AllocationPlan:
        self.refuse(
            "portfolio_bad_strategy",
            lambda: portfolio.allocate_portfolio(
                (),
                (),
                portfolio.PoolHeadroom(1, 1),
                placement_strategy=cast(Literal["spread"], "x"),
            ),
            match="placement_strategy",
        )
        self.refuse(
            "portfolio_min_gt_max",
            lambda: portfolio.HillSpec("h", "p", "gpu", min_slots=4, max_slots=2),
            match="min_slots",
        )
        self.refuse(
            "portfolio_bad_pressure",
            lambda: portfolio.HibernationCapacity(1, 2, 0, 2, 0, 4, 0, 0, 2, pressure_mode="bad"),
            match="pressure_mode",
        )

        pause_mode = self.rng.choice(("manual", "stall", "infra", "active"))
        self.event("portfolio.pause_mode." + pause_mode)
        h_a = portfolio.HillSpec(
            hill_id="hill-a",
            problem_id="prob-a",
            required_hardware="gpu",
            required_tags=frozenset({"cuda"}),
            min_slots=1,
            max_slots=3,
            priority=self.rng.randint(2, 5),
            recent_improvements=self.rng.randint(0, 3),
            active_slots=self.rng.randint(0, 1),
            inference_tier="frontier",
        )
        h_b = portfolio.HillSpec(
            hill_id="hill-b",
            problem_id="prob-b",
            required_hardware="gpu",
            required_tags=frozenset({"cuda", "nvlink"}),
            min_slots=1,
            max_slots=3,
            priority=self.rng.randint(1, 4),
            paused=pause_mode == "manual",
            consecutive_stalls=12 if pause_mode == "stall" else self.rng.randint(0, 3),
            consecutive_infra_errors=5 if pause_mode == "infra" else 0,
            inference_tier="oss",
        )
        h_c = portfolio.HillSpec(
            hill_id="hill-c",
            problem_id="prob-c",
            required_hardware="cpu",
            required_tags=frozenset(),
            min_slots=0,
            max_slots=4,
            priority=2,
            inference_tier="any",
        )
        hills = (h_a, h_b, h_c)

        # Duplicate hill_id refusal probe.
        self.refuse(
            "portfolio_dup_hill",
            lambda: portfolio.allocate_portfolio((h_a, h_a), (), portfolio.PoolHeadroom(1, 1)),
            match="duplicate hill_id",
        )

        hib_mode = self.rng.choice(_PRESSURE_MODES)
        hib = portfolio.HibernationCapacity(
            worker_epoch=1,
            max_active_exec_slots=3,
            active_exec_slots=1,
            max_hibernated_session_slots=2,
            hibernated_session_slots=1,
            max_logical_sessions=4,
            logical_sessions=2,
            wake_queue_depth=0,
            admissible_new=2,
            pressure_mode=hib_mode,
        )
        w1 = portfolio.WorkerCapability(
            worker_id="w-gpu-1",
            hardware="gpu",
            tags=frozenset({"cuda", "nvlink"}),
            max_slots=3,
            active_slots=1,
            pressure_bps=self.rng.choice((0, 3500, 8500)),
            pressure_saturated=self.rng.choice((False, True)),
            hibernation=hib,
        ).with_tracked(2)
        w2 = portfolio.WorkerCapability(
            worker_id="w-gpu-2",
            hardware="gpu",
            tags=frozenset({"cuda"}),
            max_slots=3,
            active_slots=0,
            draining=self.rng.choice((False, False, True)),
        )
        w3 = portfolio.WorkerCapability(
            worker_id="w-cpu-1",
            hardware="cpu",
            tags=frozenset(),
            max_slots=3,
            active_slots=0,
            witness_only=self.rng.choice((False, False, True)),
        )
        workers = (w1, w2, w3)

        self.refuse(
            "portfolio_dup_worker",
            lambda: portfolio.allocate_portfolio(hills, (w1, w1), portfolio.PoolHeadroom(2, 2)),
            match="duplicate worker_id",
        )

        headroom = portfolio.PoolHeadroom(
            frontier_slots=self.rng.randint(0, 3),
            oss_slots=self.rng.randint(0, 3),
        )
        spread_plan = self.allocate_step(hills, workers, headroom, strategy="spread")
        # Order invariance check under reversed inputs.
        rev_plan = self._call(
            lambda: portfolio.allocate_portfolio(
                tuple(reversed(hills)),
                tuple(reversed(workers)),
                headroom,
                placement_strategy="spread",
            )
        )
        self.require(rev_plan == spread_plan, "inv_portfolio_order_invariance")

        # Pack strategy check.
        self.allocate_step(hills, workers, headroom, strategy="pack")

        # Pause -> resume verification when hill-b was paused.
        if pause_mode != "active":
            resumed_b = replace(h_b, paused=False, consecutive_stalls=0, consecutive_infra_errors=0)
            resumed_plan = self.allocate_step(
                (h_a, resumed_b, h_c),
                workers,
                portfolio.PoolHeadroom(max(1, headroom.frontier_slots), max(2, headroom.oss_slots)),
                strategy="spread",
            )
            self.require("hill-b" not in resumed_plan.paused_hills, "inv_portfolio_resume")

        return spread_plan

    def judge_step(
        self,
        config: referee.RefereeConfig,
        *,
        turn: int,
        tool_calls: int,
        samples: tuple[referee.BenchSample, ...],
        turns_without_edit: int,
        baseline_metric: float | None,
        bench_advisory: bool,
        gate2: referee.Gate2Verdict | None,
    ) -> referee.RefereeDecision:
        return self._call(
            lambda: self._judge_step_impl(
                config,
                turn=turn,
                tool_calls=tool_calls,
                samples=samples,
                turns_without_edit=turns_without_edit,
                baseline_metric=baseline_metric,
                bench_advisory=bench_advisory,
                gate2=gate2,
            )
        )

    def _judge_step_impl(
        self,
        config: referee.RefereeConfig,
        *,
        turn: int,
        tool_calls: int,
        samples: tuple[referee.BenchSample, ...],
        turns_without_edit: int,
        baseline_metric: float | None,
        bench_advisory: bool,
        gate2: referee.Gate2Verdict | None,
    ) -> referee.RefereeDecision:
        gate1 = self._call(
            lambda: referee.evaluate_gate1(
                config,
                turn=turn,
                tool_calls=tool_calls,
                bench_samples=samples,
                turns_without_edit=turns_without_edit,
                baseline_metric=baseline_metric,
                bench_advisory=bench_advisory,
            )
        )
        decision = self._call(lambda: referee.combine_gates(config, gate1, gate2))
        self.event(
            "referee." + decision.gate,
            (
                config.enabled,
                config.gate1_only,
                bench_advisory,
                turn,
                tool_calls,
                gate1.should_escalate,
                gate1.consecutive_regressions,
                gate1.turns_since_improvement,
                decision.action.value,
                decision.confidence,
            ),
        )
        self._check_referee_invariants(
            config,
            turn=turn,
            tool_calls=tool_calls,
            samples=samples,
            turns_without_edit=turns_without_edit,
            baseline_metric=baseline_metric,
            bench_advisory=bench_advisory,
            gate1=gate1,
            gate2=gate2,
            decision=decision,
        )
        return decision

    def _check_referee_invariants(
        self,
        config: referee.RefereeConfig,
        *,
        turn: int,
        tool_calls: int,
        samples: tuple[referee.BenchSample, ...],
        turns_without_edit: int,
        baseline_metric: float | None,
        bench_advisory: bool,
        gate1: referee.Gate1Signal,
        gate2: referee.Gate2Verdict | None,
        decision: referee.RefereeDecision,
    ) -> None:
        # Warmup and disabled guards.
        if not config.enabled or tool_calls < config.min_tool_calls or turn < config.min_turns:
            self.require(not gate1.should_escalate, "inv_referee_warmup")

        # Normalize to larger-is-better, independently of the core sample properties.
        sign = -1 if config.minimize else 1
        best = 1.0 if bench_advisory else baseline_metric
        if best is not None and not math.isfinite(best):
            best = None
        raw = None
        first = None
        last = None
        regressions = 0
        for sample in sorted(samples, key=lambda x: x.turn):
            value = sample.current_metric
            if not sample.valid or not math.isfinite(value) or sample.turn > turn:
                continue
            pair = sample.baseline_metric
            if pair is not None and not math.isfinite(pair):
                pair = None
            if bench_advisory:
                if pair is None or pair <= 0:
                    continue
                value /= pair
                if not math.isfinite(value):
                    continue
            if first is None:
                first = sample.turn
            if best is None:
                best = pair
            margin = abs(best) * config.noise_floor_ratio if best is not None else 0.0
            if best is None or sign * value > sign * best + margin:
                best = value
                raw = sample.current_metric
                last = sample.turn
                regressions = 0
            elif sign * value < sign * best - margin:
                regressions += 1
            else:
                regressions = 0
        can_stop = not (bench_advisory and config.gate1_only)
        since = turns_without_edit
        if last is not None:
            since = turn - last if can_stop else min(since, turn - last)
        elif can_stop and first is not None:
            since = max(since, turn - first)
        regressed = regressions >= config.max_consecutive_regressions
        escalate = (
            config.enabled
            and tool_calls >= config.min_tool_calls
            and turn >= config.min_turns
            and ((can_stop and regressed) or since >= config.stall_window)
        )
        self.require(
            (
                gate1.best_metric,
                gate1.best_relative,
                gate1.consecutive_regressions,
                gate1.turns_since_improvement,
                gate1.bench_advisory,
            )
            == (
                raw if bench_advisory else best,
                best if bench_advisory and raw is not None else None,
                regressions,
                since,
                bench_advisory,
            ),
            "inv_referee_sample_filter",
        )
        self.require(gate1.should_escalate == escalate, "inv_referee_escalation")
        expected_action = (
            referee.RefereeAction.STOP_REGRESSED
            if regressed and not bench_advisory
            else referee.RefereeAction.STOP_PLATEAU
        )
        if config.gate1_only:
            self.require(
                referee.gate1_stop_action(config, gate1) == expected_action,
                "inv_referee_advisory" if bench_advisory else "inv_referee_regression",
            )

        confidence = 0
        if escalate:
            if config.gate1_only:
                confidence = 100
            elif gate2 is not None and gate2.raw_valid:
                confidence = gate2.confidence
        self.require(
            decision.confidence == confidence and decision.gate1 == gate1,
            "inv_referee_two_gate_failsafe",
        )
        # Two-gate fail-safe invariant.
        if not config.enabled:
            self.require(
                decision.action == referee.RefereeAction.CONTINUE
                and decision.gate == "disabled"
                and not decision.should_stop,
                "inv_referee_two_gate_failsafe",
            )
        elif not escalate:
            self.require(
                decision.action == referee.RefereeAction.CONTINUE
                and decision.gate == "gate1_pass"
                and not decision.should_stop,
                "inv_referee_two_gate_failsafe",
            )
        elif config.gate1_only:
            self.require(
                decision.action == expected_action
                and decision.gate == "gate1_stop"
                and decision.should_stop,
                "inv_referee_two_gate_failsafe",
            )
        elif gate2 is None or not gate2.raw_valid:
            self.require(
                decision.action == referee.RefereeAction.CONTINUE
                and decision.gate == "gate2_fallback"
                and not decision.should_stop,
                "inv_referee_two_gate_failsafe",
            )
        elif (
            gate2.action != referee.RefereeAction.CONTINUE
            and gate2.confidence >= config.confidence_threshold
        ):
            self.require(
                decision.action == gate2.action
                and decision.gate == "gate2_stop"
                and decision.should_stop,
                "inv_referee_two_gate_failsafe",
            )
        else:
            self.require(
                decision.action == referee.RefereeAction.CONTINUE
                and decision.gate == "gate2_continue"
                and not decision.should_stop,
                "inv_referee_two_gate_failsafe",
            )

        # Confidence threshold monotonicity check on escalating two-gate episodes.
        if (
            config.enabled
            and not config.gate1_only
            and gate1.should_escalate
            and 1 <= config.confidence_threshold <= 100
        ):
            below = self._call(
                lambda: referee.combine_gates(
                    config,
                    gate1,
                    referee.Gate2Verdict(
                        referee.RefereeAction.STOP_PLATEAU,
                        config.confidence_threshold - 1,
                        "below",
                    ),
                )
            )
            at_thresh = self._call(
                lambda: referee.combine_gates(
                    config,
                    gate1,
                    referee.Gate2Verdict(
                        referee.RefereeAction.STOP_PLATEAU,
                        config.confidence_threshold,
                        "at",
                    ),
                )
            )
            self.require(
                not below.should_stop and at_thresh.should_stop,
                "inv_referee_confidence_monotonicity",
            )

    def referee_stage(self) -> referee.RefereeDecision:
        return self._call(self._referee_stage_impl)

    def _referee_stage_impl(self) -> referee.RefereeDecision:
        self.refuse(
            "referee_zero_calls",
            lambda: referee.RefereeConfig(min_tool_calls=0),
            match="min_tool_calls",
        )
        self.refuse(
            "referee_bad_conf",
            lambda: referee.RefereeConfig(confidence_threshold=101),
            match="confidence_threshold",
        )
        self.refuse(
            "referee_nan_noise",
            lambda: referee.RefereeConfig(noise_floor_ratio=float("nan")),
            match="noise_floor_ratio",
        )
        self.refuse(
            "referee_bool_turns", lambda: referee.RefereeConfig(min_turns=True), match="min_turns"
        )
        self.refuse(
            "referee_neg_sample",
            lambda: referee.BenchSample(turn=-1, current_metric=1.0),
            match="turn",
        )
        self.refuse(
            "referee_bad_verdict_conf",
            lambda: referee.Gate2Verdict(referee.RefereeAction.STOP_PLATEAU, 101, "over"),
            match="confidence",
        )

        minimize = self.rng.choice((True, False))
        gate1_only = self.rng.choice((False, False, True))
        enabled = self.rng.choice((True, True, True, False))
        bench_advisory = self.rng.choice((False, True))
        config = self._call(
            lambda: referee.RefereeConfig(
                enabled=enabled,
                min_tool_calls=4,
                min_turns=6,
                stall_window=4,
                max_consecutive_regressions=2,
                confidence_threshold=80,
                minimize=minimize,
                noise_floor_ratio=0.02,
                gate1_only=gate1_only,
            )
        )
        self.refuse(
            "referee_zero_min_samples",
            lambda: referee.evaluate_gate1(
                config,
                turn=10,
                tool_calls=10,
                bench_samples=(),
                turns_without_edit=0,
                stall_min_samples=0,
            ),
            match="stall_min_samples",
        )

        turn = self.rng.choice((4, 10, 12))
        tool_calls = self.rng.choice((3, 8, 12))
        turns_without_edit = self.rng.choice((1, 4, 6))
        sign = -1.0 if minimize else 1.0
        pattern = self.rng.choice(("improving", "stalled", "regressing"))
        self.event("referee.pattern." + pattern)

        if pattern == "improving":
            vals = (9.0, 9.0 + sign * 1.0, 9.0 + sign * 2.0)
        elif pattern == "stalled":
            vals = (9.0, 9.0 + sign * 0.01, 9.0 - sign * 0.01)
        else:
            vals = (9.0, 9.0 - sign * 1.0, 9.0 - sign * 2.0)

        samples = (
            referee.BenchSample(turn=2, current_metric=vals[0], baseline_metric=10.0),
            referee.BenchSample(turn=4, current_metric=vals[1], baseline_metric=10.0),
            referee.BenchSample(turn=6, current_metric=vals[2], baseline_metric=10.0),
            # Noise / invalid / future / unpaired samples that MUST be ignored.
            referee.BenchSample(turn=3, current_metric=float("nan"), baseline_metric=10.0),
            referee.BenchSample(turn=5, current_metric=100.0, baseline_metric=10.0, valid=False),
            referee.BenchSample(turn=turn + 5, current_metric=1.0, baseline_metric=10.0),
            referee.BenchSample(turn=7, current_metric=5.0, baseline_metric=None),
        )

        verdict_kind = self.rng.choice(
            ("none", "invalid", "continue", "low_conf", "stop_plateau", "stop_regressed")
        )
        gate2: referee.Gate2Verdict | None
        if verdict_kind == "none":
            gate2 = None
        elif verdict_kind == "invalid":
            gate2 = referee.Gate2Verdict(
                referee.RefereeAction.STOP_PLATEAU, 95, "parse error", raw_valid=False
            )
        elif verdict_kind == "continue":
            gate2 = referee.Gate2Verdict(referee.RefereeAction.CONTINUE, 95, "keep going")
        elif verdict_kind == "low_conf":
            gate2 = referee.Gate2Verdict(referee.RefereeAction.STOP_PLATEAU, 70, "unsure")
        elif verdict_kind == "stop_plateau":
            gate2 = referee.Gate2Verdict(referee.RefereeAction.STOP_PLATEAU, 85, "plateau")
        else:
            gate2 = referee.Gate2Verdict(referee.RefereeAction.STOP_REGRESSED, 92, "regressed")

        return self.judge_step(
            config,
            turn=turn,
            tool_calls=tool_calls,
            samples=samples,
            turns_without_edit=turns_without_edit,
            baseline_metric=10.0,
            bench_advisory=bench_advisory,
            gate2=gate2,
        )

    # ------------------------------------------------------------------
    # Top-level bounded simulation driver
    # ------------------------------------------------------------------

    def run(self, steps: int) -> None:
        if type(steps) is not int or not 1 <= steps <= MAX_STEPS - self.steps:
            raise ValueError("steps")
        for _ in range(steps):
            self.steps += 1
            self.events = 0
            self._call(self._step_once)

    def _step_once(self) -> None:
        owner = self.ownership_stage()
        metric, winner = self.turns_stage(owner)
        admitted = self.live_gate_stage()
        # Standalone edge probes, including improving, stalled and regressing traces.
        self.archive_stage()
        self.portfolio_stage()
        self.referee_stage()

        # Start a fresh episode archive, isolated from synthetic edge cases.
        self.archive = elites.NicheArchive(direction="maximize")
        if admitted and winner and metric is not None:
            descriptor = elites.describe_unified_diff(
                _make_diff((_DIFF_PATHS[0],), 2), axis=self.archive.config.axis
            )
            self.archive_insert(
                elites.NicheEntry(winner, descriptor.niche_key, metric, None, descriptor)
            )
        entries = tuple(self.archive.entries.values())
        demand = tuple(
            portfolio.HillSpec(e.attempt_id, "episode", "cpu", max_slots=1) for e in entries
        )
        worker = portfolio.WorkerCapability("episode", "cpu", frozenset(), 1, 0)
        plan = self.allocate_step(demand, (worker,), portfolio.PoolHeadroom(int(admitted), 0))
        samples = tuple(
            referee.BenchSample(10, e.metric) for e in entries if plan.slots_by_hill[e.attempt_id]
        )
        self.judge_step(
            referee.RefereeConfig(minimize=False),
            turn=10,
            tool_calls=12,
            samples=samples,
            turns_without_edit=0 if samples else 10,
            baseline_metric=0.0,
            bench_advisory=False,
            gate2=None,
        )
