"""Stopping rules that spend less Witness time without changing what can be promoted."""

from __future__ import annotations

import json
import runpy
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmlab.cluster.fleet_dvr import FLEET_EVENT_KINDS, project_fleet_payload
from swarmlab.cluster.fleet_runner import build_parser, config_from_args, niche_reference
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import EvidenceLevel, MetricDirection, ProblemSpec
from swarmlab.core import relay
from swarmlab.core.map_elites import NicheArchive, NicheConfig, NicheEntry, describe_unified_diff
from swarmlab.harness.live_agent import (
    AgentLimits,
    LiveMicroVMAgent,
    LiveRunOutcome,
    NicheReference,
    WitnessScreenPolicy,
    guarded_frontier,
    sha256_utf8,
)
from swarmlab.telemetry.schema import EventKind
from test_map_elites_fleet import _make_config, _make_outcome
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

    agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "done"})]),
        worker=StubWorker(  # type: ignore[arg-type]
            "work-1", "daemon-work", problem.base_sha, _sample_patch("app.py", patch)
        ),
        witness=StubWorker(  # type: ignore[arg-type]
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

    ids = [f"attempt-{i}" for i in range(4000)]
    tenth = _screen(noise_allowance_ratio=0.0, audit_fraction=0.1, audit_seed=7)
    drawn = [i for i in ids if tenth.audits(i)]
    assert drawn == [i for i in ids if tenth.audits(i)]
    assert 300 < len(drawn) < 500
    assert drawn != [i for i in ids if replace(tenth, audit_seed=8).audits(i)]
    assert not any(replace(tenth, audit_fraction=0.0).audits(i) for i in ids)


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
    assert config.witness_futility_stop is True
    assert config.witness_screen is not None
    assert config.witness_screen.noise_allowance_ratio is None
    assert config.witness_screen.audit_fraction == 0.0
    flags = ["--witness-screen-noise-allowance-ratio", "0.005"]
    more = ["--witness-screen-audit-fraction", "0.1", "--witness-screen-audit-seed", "3"]
    config = config_from_args(
        build_parser().parse_args([*base, *screen, *flags, *more, "--no-witness-futility-stop"])
    )
    assert config.witness_futility_stop is False
    assert config.witness_screen is not None
    assert (
        config.witness_screen.noise_allowance_ratio,
        config.witness_screen.audit_fraction,
        config.witness_screen.audit_seed,
    ) == (0.005, 0.1, 3)
    with pytest.raises(ValueError, match="require --witness-screen-cmd"):
        config_from_args(build_parser().parse_args([*base, *flags]))


def test_saved_replicates_are_countable_metric_samples() -> None:
    assert FLEET_EVENT_KINDS["witness.saved"] is EventKind.METRIC_SAMPLE
    out = project_fleet_payload("witness.saved", {"reason": "quorum_lost", "replicate": 3})
    assert (out["name"], out["value"], out["reason"]) == ("witness_saved", 1.0, "quorum_lost")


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
        db.execute("CREATE TABLE events (kind TEXT, event_json TEXT)")
        for outcome, metric, reference in screens:
            assert outcome.attempt is not None
            payload = {
                "event": "witness.screen",
                "attempt_id": outcome.attempt.attempt_id,
                "metric": metric,
                "reference": reference,
            }
            db.execute(
                "INSERT INTO events VALUES ('metric.sample', ?)",
                (json.dumps({"payload": payload}),),
            )
    db.close()
    script = runpy.run_path("scripts/replay_witness_rules.py")
    hill = script["load"](tmp_path)
    result = script["report"](hill, [0.0, 0.0099])
    assert (result["promotions"], result["replay_mismatches"]) == (2, 0)
    assert result["futility"]["replicates_saved"] == 1
    assert result["futility"]["lost_promotions"] == []
    strict, loose = result["screen"]
    assert small.attempt is not None
    # A bar this strict drops a real win, and the script has to say so.
    assert strict["lost_promotions"] == [small.attempt.attempt_id]
    assert loose["lost_promotions"] == []
