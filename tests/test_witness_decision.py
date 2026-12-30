"""Stopping rules that spend less Witness time without changing what can be promoted."""

from __future__ import annotations

import json
import math
import runpy
import sqlite3
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmlab.cluster.fleet_dvr import FLEET_EVENT_KINDS, project_fleet_payload
from swarmlab.cluster.fleet_runner import build_parser, config_from_args, niche_reference
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerIntegrityError,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
)
from swarmlab.core import relay
from swarmlab.core.map_elites import NicheArchive, NicheConfig, NicheEntry, describe_unified_diff
from swarmlab.harness import live_agent as live
from swarmlab.harness.live_agent import (
    AgentLimits,
    LiveMicroVMAgent,
    LiveRunOutcome,
    NicheReference,
    RemoteVerifyResult,
    WitnessScreenPolicy,
    audit_cohort,
    guarded_frontier,
    normalized_patch,
    sha256_utf8,
)
from swarmlab.telemetry.schema import EventKind
from test_map_elites_fleet import _make_config, _make_outcome, _stored_archive
from test_two_stage_witness import (
    ScriptedChatClient,
    StubWorker,
    _base_cli_args,
    _make_problem,
    _sample_patch,
    _tool_turn,
)

GRID = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
SCREEN = ("python3", "verify_screen.py")
Events = list[tuple[str, dict[str, object]]]


def _candidate(patch: str = "p", metric: float = 0.0, replicates: int = 1) -> relay.SeedCandidate:
    return relay.SeedCandidate("a", "p", "b", patch, metric, True, True, 2, replicates)


def _oracle(
    values: Sequence[float], ref: float | None, policy: relay.Policy, minimize: bool, equal: bool
) -> bool:
    """Final decision for a complete quorum, written without the relay helpers."""
    if ref is None:
        return True
    sign = 1.0 if minimize else -1.0
    # Worse middle value: with everything mapped to "lower is better", round up.
    median = sorted(sign * v for v in values)[len(values) // 2]
    if equal:
        return median <= sign * ref
    return median < sign * ref - max(policy.min_delta, abs(ref) * policy.noise_floor_ratio)


POLICIES = st.builds(
    relay.Policy,
    min_delta=st.sampled_from([0.0, 0.5, 1.0]),
    noise_floor_ratio=st.sampled_from([0.0, 0.01, 0.5, 1.0]),
    quorum=st.integers(1, 5),
)


@settings(max_examples=300, deadline=None)
@given(
    policy=POLICIES,
    ref=st.none() | st.sampled_from([-1.0, -0.5, 0.0, 0.5, 1.0]),
    minimize=st.booleans(),
    equal=st.booleans(),
    data=st.data(),
)
def test_reachability_matches_exhaustive_oracle(
    policy: relay.Policy, ref: float | None, minimize: bool, equal: bool, data: st.DataObject
) -> None:
    # Every bar lies inside the grid, so enumerating the grid covers every outcome.
    k = data.draw(st.integers(1, policy.quorum))
    done = data.draw(st.lists(st.sampled_from(GRID), min_size=k, max_size=k))
    possible = any(
        _oracle([*done, *rest], ref, policy, minimize, equal)
        for rest in product(GRID, repeat=policy.quorum - k)
    )
    assert possible == relay.quorum_reachable(
        _candidate(), done, ref, policy, minimize=minimize, allow_equal=equal
    )


@settings(max_examples=300, deadline=None)
@given(
    policy=POLICIES,
    ref=st.floats(-5, 5),
    moves=st.lists(st.floats(0, 3), min_size=5, max_size=5),
    values=st.lists(st.floats(-6, 6), min_size=5, max_size=5),
    minimize=st.booleans(),
)
def test_stop_never_changes_a_decision_while_the_reference_moves(
    policy: relay.Policy, ref: float, moves: list[float], values: list[float], minimize: bool
) -> None:
    refs = [ref]
    for move in moves:
        refs.append(refs[-1] - move if minimize else refs[-1] + move)
    quorum = values[: policy.quorum]
    final = policy.accepts(
        _candidate(
            metric=relay.witnessed_median(quorum, minimize=minimize), replicates=len(quorum)
        ),
        refs[-1],
        minimize,
    )
    lost = any(
        not relay.quorum_reachable(_candidate(), quorum[:k], refs[k], policy, minimize=minimize)
        for k in range(1, len(quorum))
    )
    assert not (lost and final)


def _niche_patch(path: str) -> str:
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-1\n+2\n"


def _entry(path: str, metric: float, step: int) -> NicheEntry:
    descriptor = describe_unified_diff(_niche_patch(path), axis="path")
    return NicheEntry(
        attempt_id=f"{path}-{step}",
        niche_key=descriptor.niche_key,
        metric=metric,
        parent_attempt_id=None,
        descriptor=descriptor,
        step_added=step,
    )


@settings(max_examples=300, deadline=None)
@given(
    before=st.lists(st.tuples(st.sampled_from("abcd"), st.sampled_from(GRID)), max_size=6),
    during=st.lists(st.tuples(st.sampled_from("abcd"), st.sampled_from(GRID)), max_size=4),
    path=st.sampled_from("abcd"),
    policy=POLICIES,
    capacity=st.integers(1, 3),
    baseline=st.none() | st.sampled_from([-1.0, 0.0, 1.0]),
    minimize=st.booleans(),
    data=st.data(),
)
def test_a_lost_niche_quorum_could_never_have_been_inserted(
    before: list[tuple[str, float]],
    during: list[tuple[str, float]],
    path: str,
    policy: relay.Policy,
    capacity: int,
    baseline: float | None,
    minimize: bool,
    data: st.DataObject,
) -> None:
    archive = NicheArchive(
        "minimize" if minimize else "maximize",
        baseline,
        NicheConfig("path", capacity, policy.noise_floor_ratio, policy.min_delta),
    )
    for step, (key, metric) in enumerate(before, 1):
        archive, _ = archive.insert(_entry(f"{key}.rs", metric, step))
    k = data.draw(st.integers(1, policy.quorum))
    done = data.draw(st.lists(st.sampled_from(GRID), min_size=k, max_size=k))
    target = niche_reference(archive, _niche_patch(f"{path}.rs"))
    if target is not None and relay.quorum_reachable(
        _candidate(),
        done,
        target.reference,
        policy,
        minimize=minimize,
        allow_equal=target.allow_equal,
    ):
        return
    for step, (key, metric) in enumerate(during, 50):
        archive, _ = archive.insert(_entry(f"{key}.rs", metric, step))
    for rest in product((-9.0, 0.0, 9.0), repeat=policy.quorum - k):
        median = relay.witnessed_median([*done, *rest], minimize=minimize)
        assert not archive.insert(_entry(f"{path}.rs", median, 99))[1].accepted


def _run(
    ledger: Path,
    scores: Sequence[float],
    *,
    problem: ProblemSpec | None = None,
    policy: relay.Policy | None = None,
    patch: str = "2",
    screen: WitnessScreenPolicy | None = None,
    screen_score: float = 0.0,
    niche: Callable[[str], NicheReference | None] | None = None,
    before_replicate: Callable[[int], None] | None = None,
    futility_stop: bool = True,
    repeat_run_at: int | None = None,
) -> tuple[LiveRunOutcome, Events, int]:
    problem = problem or _make_problem()
    events: Events = []
    calls = 0

    def verify(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal calls
        if cmd == " ".join(SCREEN):
            return 0, json.dumps({"score": screen_score}), False, True
        calls += 1
        if before_replicate is not None:
            before_replicate(calls)
        return 0, json.dumps({"score": scores[calls - 1]}), False, True

    class Witness(StubWorker):
        """Optionally answers one call with the run ID of the call before it."""

        last: RemoteVerifyResult | None = None

        def verify(self, *args: Any, **kwargs: Any) -> RemoteVerifyResult:
            result = super().verify(*args, **kwargs)
            if calls == repeat_run_at and self.last is not None:
                result = replace(result, runner=replace(result.runner, run_id=self.last.run_id))
            self.last = result
            return result

    agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "done"})]),
        worker=StubWorker(  # type: ignore[arg-type]
            "work-1", "daemon-work", problem.base_sha, _sample_patch("app.py", patch)
        ),
        witness=Witness(  # type: ignore[arg-type]
            "witness-1", "daemon-witness", problem.base_sha, verify_handler=verify
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger,
        limits=AgentLimits(max_turns=4),
        policy=policy or relay.Policy(noise_floor_ratio=0.01, quorum=3),
        witness_screen=screen,
        niche_reference=niche,
        on_event=lambda kind, payload: events.append((kind, dict(payload))),
        futility_stop=futility_stop,
    )
    return agent.run(), events, calls


def _payloads(events: Events, kind: str) -> list[dict[str, object]]:
    return [payload for name, payload in events if name == kind]


@pytest.mark.parametrize(
    ("quorum", "direction", "scores", "ran"),
    [
        (5, MetricDirection.MINIMIZE, [0.9, 1.1, 1.1, 1.1, 0.9], 4),
        (5, MetricDirection.MAXIMIZE, [1.1, 0.9, 0.9, 0.9, 1.1], 4),
        # Even quorums take the worse middle sample, so two losses settle it.
        (4, MetricDirection.MINIMIZE, [0.9, 1.1, 1.1, 0.9], 3),
        (4, MetricDirection.MAXIMIZE, [1.1, 0.9, 0.9, 1.1], 3),
        # Under the 1% floor is a loss even though it beats the reference.
        (4, MetricDirection.MINIMIZE, [0.9, 0.995, 0.995, 0.9], 3),
        # A win is never called early, and one loss in three is still open.
        (5, MetricDirection.MINIMIZE, [0.9, 0.9, 0.9, 0.9, 0.9], 5),
        (3, MetricDirection.MINIMIZE, [0.9, 1.1, 1.1], 3),
        (3, MetricDirection.MINIMIZE, [0.9, 1.1, 0.9], 3),
    ],
)
def test_agent_stops_only_a_lost_quorum(
    tmp_path: Path, quorum: int, direction: MetricDirection, scores: list[float], ran: int
) -> None:
    problem = _make_problem(direction=direction)
    policy = relay.Policy(noise_floor_ratio=0.01, quorum=quorum)
    out, events, calls = _run(tmp_path / "new", scores, problem=problem, policy=policy)
    full, _, full_calls = _run(
        tmp_path / "old", scores, problem=problem, policy=policy, futility_stop=False
    )
    assert (calls, out.replicates, full_calls) == (ran, ran, quorum)
    assert out.promoted == full.promoted
    saved = _payloads(events, "witness.saved")
    assert [p["replicate"] for p in saved] == list(range(ran + 1, quorum + 1))
    assert all(p["reason"] == "quorum_lost" and p["estimated_vm_wall_ms"] == 12.0 for p in saved)


def test_reference_moving_mid_quorum_stops_and_blocks_a_redraw(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"

    def rival(call: int) -> None:
        if call == 2:
            assert _run(ledger, [0.5, 0.5, 0.5], patch="9")[0].promoted

    out, events, calls = _run(ledger, [0.9, 0.9, 0.9], before_replicate=rival)
    assert calls == 2 and not out.promoted
    assert [p["reference"] for p in _payloads(events, "witness.saved")] == [0.5]
    seed, _, _, seen = guarded_frontier(
        ledger,
        _make_problem(),
        EvidenceLevel.LIMITED,
        relay.Policy(noise_floor_ratio=0.01, quorum=3),
        baseline_metric=1.0,
    )
    assert seed is not None and seed.metric == 0.5
    # A stopped quorum counts as judged, exactly like a completed losing one.
    assert _sample_patch("app.py", "2") in seen
    again, _, calls = _run(ledger, [0.1, 0.1, 0.1])
    assert calls == 1 and not again.promoted


@pytest.mark.parametrize("futility_stop", [False, True])
def test_an_interrupted_quorum_can_be_retried(tmp_path: Path, futility_stop: bool) -> None:
    # The witness repeats a run ID, which ends the quorum without deciding anything.
    policy = relay.Policy(noise_floor_ratio=0.01, quorum=5)
    scores = [0.9, 1.1, 0.9, 1.1, 1.1] if futility_stop else [0.9, 1.1, 1.1, 1.1, 1.1]
    at = 3 if futility_stop else 5
    out, events, calls = _run(
        tmp_path, scores, policy=policy, futility_stop=futility_stop, repeat_run_at=at
    )
    assert (calls, out.replicates, out.promoted) == (at, at - 1, False)
    assert not _payloads(events, "witness.saved")
    again, _, calls = _run(tmp_path, [0.8] * 5, policy=policy, futility_stop=futility_stop)
    assert calls == 5 and again.promoted


def test_an_interrupted_niche_quorum_can_still_enter_its_niche(tmp_path: Path) -> None:
    policy = relay.Policy(noise_floor_ratio=0.01, quorum=4)
    assert _run(tmp_path, [0.5] * 4, patch="9", policy=policy)[0].promoted

    def niche(_patch: str) -> NicheReference:
        return NicheReference(0.95, "app.py")

    out, _, calls = _run(tmp_path, [0.9] * 4, policy=policy, niche=niche, repeat_run_at=3)
    assert (calls, out.replicates) == (3, 2)
    again, _, calls = _run(tmp_path, [0.9] * 4, policy=policy, niche=niche)
    assert (calls, again.replicates) == (4, 4)


@pytest.mark.parametrize(
    ("rival_scores", "lost", "admitted"),
    [
        ([1.1, 0.9, 0.91], live.LostQuorum(), False),
        ([0.9, 0.91, 0.92, 0.93], None, False),
        # An interrupted batch judged nothing, so the other attempt may still win.
        ([1.1, 0.9, 0.91], None, True),
    ],
)
def test_a_duplicate_racing_a_judged_patch_never_enters_the_niche(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rival_scores: list[float],
    lost: live.LostQuorum | None,
    admitted: bool,
) -> None:
    from swarmlab.cluster.fleet_runner import FleetRunner

    config = _make_config(
        tmp_path, min_witness_replicates=4, noise_floor_ratio=0.01, baseline_metric=1.0
    )
    runner = FleetRunner(config)
    patch = _niche_patch("a.rs")
    publish, extend = live.record_live_attempt, live._FrontierReplay.extend
    raced = False
    rivals: list[LiveRunOutcome] = []

    def race(replay: live._FrontierReplay, raw: Any) -> None:
        """Commit the rival after the winner read the history, before it takes the lock."""
        nonlocal raced
        extend(replay, raw)
        if not raced:
            raced = True
            with monkeypatch.context() as context:
                context.setattr(live, "record_live_attempt", partial(publish, lost=lost))
                rivals.append(_make_outcome(runner, scores=rival_scores, patch_diff=patch))

    monkeypatch.setattr(live._FrontierReplay, "extend", race)
    # The other score only changes the hypothesis, which makes it a separate attempt.
    winner = _make_outcome(runner, score=2.0, scores=[2.0, 2.01, 2.02, 2.03], patch_diff=patch)
    (rival,) = rivals
    assert winner.attempt is not None and rival.attempt is not None
    assert winner.attempt.attempt_id != rival.attempt.attempt_id
    assert winner.candidate is not None and winner.candidate.witness_replicates == 4
    elites = [e.attempt_id for e in _stored_archive(config).entries.values()]
    assert elites == ([winner.attempt.attempt_id] if admitted else [])
    assert (winner.niche_commit is not None) == admitted


def test_a_floor_above_one_never_stops() -> None:
    policy = relay.Policy(noise_floor_ratio=2.0, quorum=4)
    bars = [(1.0, False)]
    assert not relay.quorum_lost(_candidate(), [5.0, 5.0, 5.0], bars, policy, minimize=True)
    capped = replace(policy, noise_floor_ratio=1.0)
    assert relay.quorum_lost(_candidate(), [5.0, 5.0, 5.0], bars, capped, minimize=True)


@pytest.mark.parametrize("equal", [False, True])
def test_reachability_rejects_untrusted_or_non_finite_input(equal: bool) -> None:
    policy = relay.Policy(quorum=3)

    def reachable(candidate: relay.SeedCandidate, values: list[float]) -> bool:
        return relay.quorum_reachable(
            candidate, values, 1.0, policy, minimize=True, allow_equal=equal
        )

    good = _candidate()
    assert reachable(good, [0.5, 0.5])
    assert not reachable(replace(good, passed=False), [0.5, 0.5])
    assert not reachable(replace(good, security_accepted=False), [0.5, 0.5])
    assert not reachable(good, [float("-inf"), 0.5])


def test_open_niche_keeps_a_lost_frontier_quorum_running(tmp_path: Path) -> None:
    policy = relay.Policy(noise_floor_ratio=0.01, quorum=4)
    scores = [0.9, 1.1, 1.1, 1.1]
    for name, target, ran in (
        ("open", NicheReference(1.2, "app.py"), 4),
        ("empty", NicheReference(1.1, "app.py", allow_equal=True), 4),
        ("held", NicheReference(1.1, "app.py"), 3),
        ("closed", None, 3),
    ):
        _, _, calls = _run(tmp_path / name, scores, policy=policy, niche=lambda _p, t=target: t)
        assert calls == ran, name


def _screen(**kwargs: Any) -> WitnessScreenPolicy:
    return WitnessScreenPolicy(command=SCREEN, timeout_seconds=60, **kwargs)


@pytest.mark.parametrize("direction", list(MetricDirection))
def test_screen_bar_is_opt_in_and_never_looser_than_the_reference(
    tmp_path: Path, direction: MetricDirection
) -> None:
    sign = 1 if direction is MetricDirection.MINIMIZE else -1
    problem = _make_problem(direction=direction)
    for name, gain, allowance, escalated in (
        ("default", 0.001, None, True),
        ("short", 0.004, 0.005, False),
        ("enough", 0.006, 0.005, True),
        ("wide", 0.0, 0.5, True),
        ("wide_loss", -0.001, 0.5, False),
    ):
        score = 1.0 - sign * gain
        out, events, calls = _run(
            tmp_path / name,
            [score],
            problem=problem,
            screen=_screen(noise_allowance_ratio=allowance),
            screen_score=score,
        )
        assert (calls == 1, not out.screen_rejected) == (escalated, escalated), name
        payload = _payloads(events, "witness.screen")[0]
        assert payload["patch_sha256"] == sha256_utf8(_sample_patch("app.py", "2"))
        assert ("default_escalated" in payload) == (allowance is not None)
        saved = _payloads(events, "witness.saved")
        assert [p["reason"] for p in saved] == (
            ["screen_below_promotion_bar"] if name == "short" else []
        )


def test_screen_bar_uses_the_niche_rule(tmp_path: Path) -> None:
    policy = _screen(noise_allowance_ratio=0.005)
    for name, target, escalated in (
        ("beats_niche", NicheReference(1.05, "app.py"), True),
        ("short_of_niche", NicheReference(1.001, "app.py"), False),
        # An empty niche only asks for no regression, so no floor applies.
        ("empty_niche", NicheReference(0.999, "app.py", allow_equal=True), True),
    ):
        _, events, calls = _run(
            tmp_path / name,
            [0.999] * 3,
            screen=policy,
            screen_score=0.999,
            niche=lambda _p, t=target: t,
        )
        payload = _payloads(events, "witness.screen")[0]
        assert (calls > 0, payload["escalated"]) == (escalated, escalated), name
        assert payload.get("niche_key") == ("app.py" if escalated else None)


def test_audits_verify_rejections_and_are_reproducible(tmp_path: Path) -> None:
    policy = _screen(noise_allowance_ratio=0.0, audit_fraction=1.0)
    out, events, calls = _run(tmp_path / "a", [0.9] * 3, screen=policy, screen_score=0.999)
    payload = _payloads(events, "witness.screen")[0]
    assert payload["audit"] is True and payload["escalated"] is True
    assert str(payload["reason"]).startswith("audit: screen metric")
    assert calls == 3 and out.promoted
    assert _payloads(events, "oracle.verdict")[0]["screen_audit"] is True
    assert not _payloads(events, "witness.saved")

    # A screen that failed outright has nothing to audit.
    out, events, calls = _run(tmp_path / "b", [], screen=policy, screen_score=float("nan"))
    assert calls == 0 and out.screen_rejected
    assert _payloads(events, "witness.screen")[0]["audit"] is False

    ids = [f"cohort-{i}" for i in range(4000)]
    tenth = _screen(noise_allowance_ratio=0.0, audit_fraction=0.1, audit_seed=7)
    drawn = [i for i in ids if tenth.audits(b"k", i)]
    assert 300 < len(drawn) < 500
    assert drawn != [i for i in ids if replace(tenth, audit_seed=8).audits(b"k", i)]
    # Without the ledger's key the draw cannot be computed.
    assert drawn != [i for i in ids if tenth.audits(b"other", i)]
    assert not any(replace(tenth, audit_fraction=0.0).audits(b"k", i) for i in ids)


def test_resubmitting_a_patch_never_redraws_its_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _screen(noise_allowance_ratio=0.0, audit_fraction=0.5)
    # A fixed ledger key, so the test can pick one patch with each answer up front.
    key = "ab" * 32

    def token_hex(_size: int) -> str:
        return key

    monkeypatch.setattr("swarmlab.contracts.ledger_db.secrets.token_hex", token_hex)
    rules = relay.Policy(noise_floor_ratio=0.01, quorum=3)
    by_draw = {
        policy.audits(
            bytes.fromhex(key),
            audit_cohort(_make_problem(), _sample_patch("app.py", str(n)), policy, rules),
        ): n
        for n in range(64)
    }
    assert set(by_draw) == {True, False}
    for drawn, patch in by_draw.items():
        payloads = [
            _payloads(
                _run(tmp_path, [0.999], patch=str(patch), screen=policy, screen_score=0.999)[1],
                "witness.screen",
            )[0]
            for _ in range(3)
        ]
        assert len({p["attempt_id"] for p in payloads}) == 3
        assert len({p["audit_cohort"] for p in payloads}) == 1
        assert [p["audit"] for p in payloads] == [drawn] * 3


def test_audit_cohort_ignores_cosmetic_edits_but_not_code_or_policy() -> None:
    problem, policy = _make_problem(), relay.Policy(noise_floor_ratio=0.01, quorum=3)
    screen = _screen(noise_allowance_ratio=0.005)
    patch = _sample_patch("app.py", "2")
    base = audit_cohort(problem, patch, screen, policy)
    for same in (
        patch.replace("index 1111111..2222222", "index 1111111..3333333"),
        patch.replace("@@ -1 +1 @@", "@@ -7 +7 @@"),
        patch.replace("VALUE = 2", "VALUE  =  2 "),
        patch + "+\n",
    ):
        assert same != patch and audit_cohort(problem, same, screen, policy) == base
    others = {
        audit_cohort(problem, _sample_patch("app.py", "3"), screen, policy),
        audit_cohort(_make_problem(base_sha="b" * 40), patch, screen, policy),
        audit_cohort(problem, patch, screen, replace(policy, quorum=5)),
        audit_cohort(problem, patch, replace(screen, noise_allowance_ratio=0.004), policy),
        # Known limit: a comment is a real edit, so it does get a new draw.
        audit_cohort(problem, patch + "+# note\n", screen, policy),
    }
    assert len(others) == 5 and base not in others


@pytest.mark.parametrize("score", [1.001, 5.0])
def test_audits_skip_what_the_plain_screen_rejects(tmp_path: Path, score: float) -> None:
    policy = _screen(noise_allowance_ratio=0.005, audit_fraction=1.0)
    out, events, calls = _run(tmp_path, [], screen=policy, screen_score=score)
    payload = _payloads(events, "witness.screen")[0]
    assert (payload["default_escalated"], payload["audit"]) == (False, False)
    assert calls == 0 and out.screen_rejected


@pytest.mark.parametrize(
    "bad",
    [
        {"noise_allowance_ratio": -0.1},
        {"noise_allowance_ratio": float("nan")},
        {"noise_allowance_ratio": True},
        {"noise_allowance_ratio": 0.0, "margin_ratio": 0.01},
        {"noise_allowance_ratio": 0.0, "min_delta": 0.01},
        {"noise_allowance_ratio": 0.0, "audit_fraction": 1.5},
        {"noise_allowance_ratio": 0.0, "audit_fraction": float("nan")},
        {"noise_allowance_ratio": 0.0, "audit_seed": 1.0},
        {"audit_fraction": 0.1},
    ],
)
def test_screen_policy_rejects_bad_options(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _screen(**bad)


def test_cli_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "t" * 48)
    base = _base_cli_args(tmp_path)
    screen = ["--witness-screen-cmd", "python3 verify_screen.py"]
    config = config_from_args(build_parser().parse_args([*base, *screen]))
    assert config.witness_futility_stop is False
    assert config.witness_screen is not None
    assert config.witness_screen.noise_allowance_ratio is None
    assert config.witness_screen.audit_fraction == 0.0
    flags = ["--witness-screen-noise-allowance-ratio", "0.005"]
    more = ["--witness-screen-audit-fraction", "0.1", "--witness-screen-audit-seed", "3"]
    config = config_from_args(
        build_parser().parse_args([*base, *screen, *flags, *more, "--witness-futility-stop"])
    )
    assert config.witness_futility_stop is True
    assert config.witness_screen is not None
    assert (
        config.witness_screen.noise_allowance_ratio,
        config.witness_screen.audit_fraction,
        config.witness_screen.audit_seed,
    ) == (0.005, 0.1, 3)
    with pytest.raises(ValueError, match="require --witness-screen-cmd"):
        config_from_args(build_parser().parse_args([*base, *flags]))


def test_normalized_patch_reads_header_lookalikes_inside_a_hunk_as_code() -> None:
    def patch(added: str, removed: str, path: str = "b.c") -> str:
        return (
            f"--- a/a.c\n+++ b/a.c\n@@ -1,3 +1,3 @@\n x\n{removed}\n{added}\n\n"
            f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-1\n+2\n"
        )

    base = normalized_patch(patch("+++i;", "--- note"))
    first = ["--- a/a.c", "+++ b/a.c", "---note", "+++i;"]
    assert base.splitlines() == [*first, "--- a/b.c", "+++ b/b.c", "-1", "+2"]
    assert normalized_patch(patch("+++i ;", "---  note ")) == base
    assert normalized_patch(patch("+++j;", "--- note")) != base
    # Lines after a finished hunk are headers again, so a path keeps its spacing.
    assert "+++ b/b .c" in normalized_patch(patch("+++i;", "--- note", "b .c")).splitlines()


def test_saved_replicates_are_countable_metric_samples() -> None:
    assert FLEET_EVENT_KINDS["witness.saved"] is EventKind.METRIC_SAMPLE
    out = project_fleet_payload("witness.saved", {"reason": "quorum_lost", "replicate": 3})
    assert (out["name"], out["value"], out["reason"]) == ("witness_saved", 1.0, "quorum_lost")


EVENTS_TABLE = (
    "CREATE TABLE events (run_id TEXT, seq INTEGER PRIMARY KEY, kind TEXT, event_json TEXT)"
)
ADD_EVENT = "INSERT INTO events (run_id, kind, event_json) VALUES ('run', ?, ?)"


class ReplayRun:
    """A small recorded run whose receipt, screen and verdict times are chosen by the test."""

    LEDGER = "ledger/ledger.sqlite3"

    def __init__(self, root: Path, quorum: int = 3) -> None:
        from swarmlab.cluster.fleet_runner import FleetRunner

        self.root = root
        self.runner = FleetRunner(
            _make_config(
                root / "ledger",
                min_witness_replicates=quorum,
                noise_floor_ratio=0.01,
                baseline_metric=1.0,
            )
        )
        self.sql("telemetry.sqlite", EVENTS_TABLE)
        # Applied by ``report``: the ledger rejects edited receipts while still publishing.
        self.edits: dict[str, dict[str, object]] = {}

    def sql(self, name: str, statement: str, *args: object) -> list[Any]:
        db = sqlite3.connect(self.root / name)
        with db:
            rows = db.execute(statement, args).fetchall()
        db.close()
        return rows

    def event(self, kind: str, at: float, **payload: object) -> None:
        body = json.dumps({"ts_ms": at * 1000, "payload": payload})
        self.sql("telemetry.sqlite", ADD_EVENT, kind, body)

    def add(
        self,
        scores: list[float],
        times: list[float],
        *,
        path: str = "a.rs",
        verdict_at: float | None = None,
        screen: tuple[float, float, float] | None = None,
        patch_diff: str | None = None,
        fail_last: bool = False,
    ) -> str:
        """Publish one batch. ``screen`` is (time, metric, reference)."""
        outcome = _make_outcome(self.runner, path, scores=scores, patch_diff=patch_diff)
        assert outcome.attempt is not None
        attempt_id = outcome.attempt.attempt_id
        ((raw,),) = self.sql(
            self.LEDGER, "SELECT receipt_ids FROM batches WHERE attempt_id=?", attempt_id
        )
        ids: list[str] = json.loads(raw)
        for receipt_id, at in zip(ids, times, strict=True):
            self.edits[receipt_id] = {
                "verified_at": datetime.fromtimestamp(at, UTC).isoformat(),
                "duration_seconds": 100.0,
            }
        if fail_last:
            self.edits[ids[-1]].update(verdict="fail", metric_value=None)
        if screen is not None:
            at, metric, reference = screen
            self.event(
                "metric.sample",
                at,
                event="witness.screen",
                attempt_id=attempt_id,
                metric=metric,
                reference=reference,
            )
        if verdict_at is not None:
            self.event("oracle.verdict", verdict_at, event="oracle.verdict", attempt_id=attempt_id)
        return attempt_id

    def report(self, *allowances: float) -> dict[str, Any]:
        for receipt_id, edit in self.edits.items():
            ((raw,),) = self.sql(self.LEDGER, "SELECT body FROM records WHERE id=?", receipt_id)
            body = json.dumps({**json.loads(raw), **edit}).encode()
            self.sql(self.LEDGER, "UPDATE records SET body=? WHERE id=?", body, receipt_id)
        self.event("run.lifecycle", 0, phase="finished")
        script = runpy.run_path("scripts/replay_witness_rules.py")
        return script["report"](script["load"](self.root), list(allowances))


@pytest.mark.parametrize(("verdict_at", "saved"), [(21.0, [1, 1]), (None, [0, 1])])
def test_replay_judges_a_replicate_at_its_own_time(
    tmp_path: Path, verdict_at: float | None, saved: list[int]
) -> None:
    run = ReplayRun(tmp_path)
    # The rival lands between the first and second replicate of the batch after it.
    run.add([2.0, 2.01, 2.02], [5, 6, 20], verdict_at=verdict_at)
    run.add([1.1, 1.11, 1.12], [10, 30, 50], verdict_at=51)
    result = run.report()
    assert (result["promotions"], result["replay_mismatches"]) == (1, 0)
    assert result["futility"]["replicates_saved"] == saved
    assert result["futility"]["vm_s_saved"] == [100 * n for n in saved]


def test_replay_judges_a_screen_by_the_niche_it_saw(tmp_path: Path) -> None:
    run = ReplayRun(tmp_path)
    run.add([1.5, 1.51, 1.52], [1, 2, 3], path="b.rs", verdict_at=4)
    # Niche a.rs is empty at the screen and filled by a rival before the publication.
    run.add([1.4, 1.41, 1.42], [11, 12, 13], verdict_at=14)
    run.add([1.2], [20], screen=(10, 1.2, 1.51), verdict_at=21)
    result = run.report(0.005)
    assert result["baseline_exclusions"]["batches"] == 0
    assert result["baseline_vm_s"] == 700


def test_replay_handles_signed_zero_empty_and_failed_rows(tmp_path: Path) -> None:
    run = ReplayRun(tmp_path)
    run.add([-1.0], [1], screen=(0.5, 2.0, 1.0), verdict_at=2)
    run.add([0.0], [3], screen=(2.5, 2.0, 1.0), verdict_at=4)
    run.add([3.0], [5], screen=(4.5, 2.0, 0.0), verdict_at=6)
    run.add([2.0, 2.01, 2.02], [7, 8, 9], verdict_at=10, fail_last=True)
    empty = run.add([4.0], [11], verdict_at=12)
    run.sql(
        "ledger/ledger.sqlite3", "UPDATE batches SET receipt_ids='[]' WHERE attempt_id=?", empty
    )
    result = run.report(0.005)
    assert result["empty_batches"] == 1 and result["batches"] == 4
    # (-1 - 2) / 1 and (0 - 2) / 1. A zero reference has no scale, so it is only counted.
    assert math.isclose(result["screen_to_verify_sd_over_reference"], 0.5**0.5)
    assert result["noise_pairs_without_reference"] == 1
    # The failed quorum still cost three replicates.
    assert result["verify_vm_s"] == 600


def test_replay_treats_a_recorded_stop_as_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ReplayRun(tmp_path, quorum=4)
    patch = _niche_patch("a.rs")
    publish = live.record_live_attempt
    with monkeypatch.context() as context:
        context.setattr(live, "record_live_attempt", partial(publish, lost=live.LostQuorum(None)))
        run.add([1.1, 0.9, 0.91], [1, 2, 3], patch_diff=patch, verdict_at=4)
    run.add([2.0, 2.01, 2.02, 2.03], [5, 6, 7, 8], patch_diff=patch, verdict_at=9)
    result = run.report()
    assert (result["recorded_stops"], result["recorded_replicates_saved"]) == (1, 1)
    assert (result["promotions"], result["replay_mismatches"]) == (0, 0)


def test_replay_checks_a_stop_like_the_live_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ReplayRun(tmp_path, quorum=4)
    publish = live.record_live_attempt
    with monkeypatch.context() as context:
        context.setattr(live, "record_live_attempt", partial(publish, lost=live.LostQuorum(None)))
        run.add([1.1, 0.9, 0.91], [1, 2, 3], verdict_at=4)
    ((raw,),) = run.sql(run.LEDGER, "SELECT body FROM stops")
    content = json.loads(raw)
    del content["stop_id"]
    other = live._encode_stop({**content, "baseline": 1.05})
    run.sql(run.LEDGER, "UPDATE stops SET body=?", other)
    result = run.report()
    assert (result["recorded_stops"], result["stops_under_other_rules"]) == (0, 1)
    run.sql(run.LEDGER, "UPDATE stops SET body=?", other.replace(b"1.05", b"1.06"))
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        run.report()


@pytest.mark.parametrize(
    "change",
    [
        {"frontier_reference": 1.05},
        {"niche": {"reference": 0.5, "niche_key": "a.rs", "allow_equal": False}},
        {"niche": {"unknown": 1}},
    ],
)
def test_replay_and_live_reader_both_reject_an_unsupported_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]
) -> None:
    run = ReplayRun(tmp_path, quorum=4)
    publish = live.record_live_attempt
    with monkeypatch.context() as context:
        context.setattr(live, "record_live_attempt", partial(publish, lost=live.LostQuorum(None)))
        run.add([1.1, 0.9, 0.91], [1, 2, 3], verdict_at=4)
    ((raw,),) = run.sql(run.LEDGER, "SELECT body FROM stops")
    content = json.loads(raw)
    del content["stop_id"]
    # The hash and the batch are right. Only the claim is wrong.
    run.sql(run.LEDGER, "UPDATE stops SET body=?", live._encode_stop({**content, **change}))
    config = run.runner._config
    policy = relay.Policy(config.min_delta, config.noise_floor_ratio, 4)
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        guarded_frontier(
            config.ledger_root,
            config.tasks[0].problem,
            config.evidence_floor,
            policy,
            baseline_metric=1.0,
        )
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        run.report()


def test_replay_reads_one_snapshot_during_a_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ReplayRun(tmp_path)
    run.add([2.0, 2.01, 2.02], [1, 2, 3], verdict_at=4)
    run.event("run.lifecycle", 0, phase="finished")
    script = runpy.run_path("scripts/replay_witness_rules.py")
    # ``run.report`` edits the receipts, and then the rival could not publish.
    before = script["report"](script["load"](tmp_path), [])
    names = script["load"].__globals__
    checked_stops = names["_checked_stops"]
    rivals: list[Future[str]] = []

    with ThreadPoolExecutor(1) as pool:

        def race(*args: Any) -> Any:
            """Publish after the records were read and before the batches are."""
            scores, times = [3.0, 3.01, 3.02], [5.0, 6.0, 7.0]
            rivals.append(pool.submit(run.add, scores, times, path="b.rs", verdict_at=8))
            # The snapshot holds the rival's COMMIT back, so this normally times out.
            wait(rivals, timeout=1.0)
            return checked_stops(*args)

        monkeypatch.setitem(names, "_checked_stops", race)
        during = script["report"](script["load"](tmp_path), [])
        (rival,) = rivals
        rival.result(timeout=30)
    assert during == before
    after = run.report()
    assert (after["batches"], after["promotions"], after["niche_archive_mismatch"]) == (2, 2, 0)


def test_replay_does_not_count_a_quorum_the_first_replicate_did_not_earn(tmp_path: Path) -> None:
    run = ReplayRun(tmp_path)
    run.add([2.0, 2.01, 2.02], [1, 2, 3], verdict_at=4)
    run.add([1.1, 1.11, 1.12], [10, 11, 12], verdict_at=13)
    result = run.report()
    assert result["futility"]["replicates_saved"] == [0, 0]
    assert result["baseline_exclusions"]["unearned_replicates"] == 2
    assert result["baseline_vm_s"] == 400


def test_replay_script_reports_savings_and_lost_wins(tmp_path: Path) -> None:
    from swarmlab.cluster.fleet_runner import FleetRunner

    config = _make_config(
        tmp_path / "ledger", min_witness_replicates=4, noise_floor_ratio=0.01, baseline_metric=1.0
    )
    runner = FleetRunner(config)
    win = _make_outcome(runner, "a.rs", scores=[2.0, 2.0, 2.0, 2.0])
    lost = _make_outcome(runner, "a.rs", scores=[3.0, 1.5, 1.5, 3.0], score=3.0)
    small = _make_outcome(runner, "a.rs", scores=[2.03, 2.03, 2.03, 2.03], score=2.03)
    screens = ((win, 2.0, 1.0), (lost, 3.0, 2.0), (small, 2.001, 2.0))
    with sqlite3.connect(tmp_path / "telemetry.sqlite") as db:
        db.execute(EVENTS_TABLE)
        for outcome, metric, reference in screens:
            assert outcome.attempt is not None and outcome.receipt is not None
            attempt_id = outcome.attempt.attempt_id
            ends = [
                r.verified_at.timestamp() * 1000
                for r in LedgerStore(tmp_path / "ledger").list_receipts()
                if r.attempt_id == attempt_id
            ]
            screen = {
                "event": "witness.screen",
                "attempt_id": attempt_id,
                "metric": metric,
                "reference": reference,
            }
            verdict = {"event": "oracle.verdict", "attempt_id": attempt_id}
            for kind, ts_ms, payload in (
                ("metric.sample", min(ends), screen),
                ("oracle.verdict", max(ends), verdict),
            ):
                db.execute(
                    ADD_EVENT,
                    (kind, json.dumps({"ts_ms": ts_ms, "payload": payload})),
                )
        db.execute(ADD_EVENT, ("run.lifecycle", '{"payload": {"phase": "finished"}}'))
    db.close()
    script = runpy.run_path("scripts/replay_witness_rules.py")
    hill = script["load"](tmp_path)
    result = script["report"](hill, [0.0, 0.0099])
    assert (result["promotions"], result["replay_mismatches"]) == (2, 0)
    assert result["futility"]["replicates_saved"] == [1, 1]
    assert result["futility"]["lost"]["promotions"] == []
    strict, loose = result["screen"]
    assert small.attempt is not None
    # A bar this strict drops a real win, and the script has to say so.
    assert strict["lost"]["promotions"] == [small.attempt.attempt_id]
    assert loose["lost"]["promotions"] == []


UNSIGNED = dict.fromkeys(
    ("signature_hex", "signer_pubkey_hex", "hostile_set_sha256", "hostile_attestations")
)


@pytest.mark.parametrize(
    ("floor", "change", "promotions"),
    [
        ("verified_oracle", {}, 1),
        ("verified_oracle", UNSIGNED, 0),
        ("replicated", UNSIGNED, 0),
        ("verified_oracle", {"signature_hex": "0" * 128}, 0),
        ("limited", {}, 1),
        # The floor does not excuse a label above it, or a broken signature.
        ("limited", UNSIGNED, 0),
        ("limited", {"signature_hex": "0" * 128}, 0),
        ("limited", {"signature_hex": None}, 0),
        ("limited", {**UNSIGNED, "evidence_level": 2}, 1),
    ],
)
def test_replay_needs_proof_for_an_oracle_label(
    tmp_path: Path, floor: str, change: dict[str, object], promotions: int
) -> None:
    run = ReplayRun(tmp_path)
    run.add([2.0, 2.01, 2.02], [1, 2, 3], verdict_at=4)
    for edit in run.edits.values():
        edit.update({"evidence_level": 4, **change})
    ((raw,),) = run.sql(run.LEDGER, "SELECT body FROM niches")
    body = json.dumps({**json.loads(raw), "evidence_floor": floor}).encode()
    run.sql(run.LEDGER, "UPDATE niches SET body=?", body)
    assert run.report()["promotions"] == promotions


@pytest.mark.parametrize(
    ("streams", "fault"),
    [
        ({"a": [(1, "started"), (2, "finished")], "b": [(1, "started"), (2, "finished")]}, ""),
        # Together these have as many rows as their highest number.
        ({"a": [(1, "started"), (3, "finished")], "b": [(1, "finished")]}, "events are missing"),
        ({"a": [(1, "finished")], "b": [(2, "finished")]}, "events are missing"),
        ({"a": [(1, "started"), (2, "finished")], "b": [(1, "started")]}, "no finish"),
        ({"a": [(1, "started"), (2, "started"), (3, "finished")]}, "restarted"),
        ({"a": [(1, "finished"), (2, None)]}, "no finish"),
        ({}, "no finish"),
    ],
)
def test_replay_wants_every_run_to_be_whole(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    streams: dict[str, list[tuple[int, str | None]]],
    fault: str,
) -> None:
    path = tmp_path / "telemetry.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        for run, stream in streams.items():
            for seq, phase in stream:
                kind = "run.lifecycle" if phase else "vm.lifecycle"
                body = json.dumps({"payload": {"phase": phase}})
                db.execute("INSERT INTO events VALUES (?, ?, ?, ?)", (run, seq, kind, body))
    db.close()
    read = runpy.run_path("scripts/replay_witness_rules.py")["_events"]
    if fault:
        with pytest.raises(ValueError, match=f"telemetry_incomplete: .*{fault}"):
            read(path)
    else:
        assert read(path) == ({}, {})
        assert "gap tracking" in capsys.readouterr().err
