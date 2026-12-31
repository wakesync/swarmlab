"""Anytime comparison of two bake-off arms, on records made by the real writers.

Simulated coverage of ``bootstrap_interval`` at a nominal 95%: 2,000 studies per cell, 4,000 draws.
``2x10`` is two problems with ten pairs each. This is why ``MIN_PAIRS`` is 20. Even there, a rare
large loss that the sample happens to miss leaves the interval too narrow, so it never names a
winner alone.

pairs                       8     12     16     20     30   2x10    4x5
no difference            93.9   95.0   94.8   95.2   95.4   95.3   94.3
large difference         94.8   95.0   94.6   93.8   95.8   95.5   95.3
target rarely reached    83.9   88.2   91.0   93.0   92.2   91.9   92.0
area difference          94.1   94.8   94.8   94.8   94.8   95.2   94.2
skewed                   90.8   90.6   92.6   92.7   93.4   93.0   93.4
one big loss in ten      58.3   71.0   79.8   88.7   96.4   87.7   86.7

A second simulation runs the whole decision, 2,000 studies per cell. "Interval" is how often the
interval alone would have named a winner, "winner" how often one is named with the conservative
check as well. At a true tie, both should be at most 5%.

true tie, pairs                 interval   winner
no difference, 20                    4.5      0.2
two problems of 25, lognormal        4.4      0.7
skewed, 20                           8.5      0.0
sparse hits, 20                     66.7      0.0
one big loss in ten, 20             12.7      0.0
one big loss in twenty, 20          38.7      0.0
the same, 50                         8.7      0.0
the same, two problems of 10        37.1      0.0
the same, 20 problems               35.7      0.0

real difference, pairs            20     30     50    100
large, interval                 75.7   91.7   98.9  100.0
large, winner                   31.2   65.2   93.5  100.0
area, interval                  48.6   66.3   87.9   99.3
area, winner                     0.3    5.9   41.3   93.7
moderate, interval              19.1   26.3   40.2   67.3
moderate, winner                 1.9    5.9   13.6   31.7
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import shutil
import sqlite3
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask, _TelemetryWriter
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_sha256,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.contracts.ledger_db import append_batch, transaction
from swarmlab.contracts.ledger_import import ensure_ledger
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.harness.live_agent import (
    ChatCompletion,
    LiveMicroVMAgent,
    RepoSource,
    TurnRefereeResult,
    WitnessScreenPolicy,
    measured_candidate,
)
from swarmlab.rsi import bakeoff
from swarmlab.telemetry import TelemetryStore, anytime_aupc
from swarmlab.telemetry.anytime_aupc import (
    _NOT_EXECUTED,
    MIN_PAIRS,
    AxisReport,
    Comparison,
    ComparisonRefused,
    PairResult,
    Plan,
    Report,
    _compare,
    _judge,
    analyze,
    bootstrap_interval,
    conservative_p,
    normalized_area,
    progress,
    render_json,
    render_markdown,
)
from swarmlab.telemetry.schema import EventKind, SwarmEvent
from test_fleet_dvr_board import NoteChat, _git
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker
from witness_signing import WITNESS_KEY, sign_receipt

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_anytime_aupc.py"
BLANK = "0" * 64
KEY = WITNESS_KEY.public_key_hex
GENERATION = "0123abcd"
NOON = 1_767_268_800_000  # 2026-01-01T12:00Z, after the time on every fixture receipt.
MODEL = "private-model"


def spec(
    pack: str = "latency", direction: str = "minimize", baseline: float | None = 100.0
) -> ProblemSpec:
    return ProblemSpec.model_validate(
        dict(
            problem_id=pack,
            title="private title",
            description="private prompt text",
            repo_url="https://example.org/repo",
            base_sha="a" * 40,
            baseline_metric=baseline,
            verifier=dict(command=["check"], metric_key="m", direction=direction),
        )
    )


@dataclass(frozen=True)
class Try:
    """One model turn, then a verification if ``score`` or a failing ``verdict`` is given."""

    usd: float = 1.0
    tokens: int = 100
    score: float | None = None
    verdict: Verdict = Verdict.PASS
    seconds: int = 10
    source: str = "provider"
    replicates: int = 1
    receipt: dict[str, Any] = field(default_factory=dict[str, Any])
    sign: bool = False
    # Without an answer the runner stores a fixed environment digest and no Witness run id.
    answered: bool = True
    metadata: dict[str, str] = field(default_factory=dict[str, str])


NO_SCORE = Try()
WORSE = Try(score=120.0)


def near(value: float | None, expected: float) -> bool:
    return value is not None and math.isclose(value, expected, abs_tol=1e-9)


class Study:
    """Writes a study root the way ``bakeoff.execute`` and ``FleetRunner`` lay it out."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.count = 0
        (root / "attempts").mkdir(parents=True)

    def run(
        self,
        arm: str,
        seed: int,
        tries: Sequence[Try],
        *,
        problem: ProblemSpec | None = None,
        launch: dict[str, Any] | None = None,
        stop: str = "episodes complete",
        extra_spend: float = 0.0,
        legs: Sequence[str] = (),
        name: str = "",
    ) -> Path:
        problem = problem or spec()
        self.count += 1
        run_id = name or f"pool-{arm}-{problem.problem_id}-{seed}"
        record: dict[str, Any] = dict(
            run_id=run_id,
            arm=arm,
            pack=problem.problem_id,
            seed=seed,
            budget=50.0,
            problem_digest=canonical_sha256(problem.model_dump(mode="json")),
        )
        record |= launch or {}
        lines = [json.dumps(record), json.dumps(dict(observation_digest=BLANK))]
        (self.root / "attempts" / f"{run_id}.jsonl").write_text("\n".join(lines) + "\n")
        folder = self.root / run_id
        ledger = folder / "ledger"
        ensure_ledger(ledger)
        store = LedgerStore(ledger)
        clock = NOON
        submitted = 0
        with TelemetryStore(folder / "telemetry.sqlite") as db:

            def emit(kind: str, event: str, payload: dict[str, Any], episode: str = "") -> None:
                data = dict(event=event, **payload)
                if episode:
                    data |= dict(rollout_id=episode, problem_id=problem.problem_id)
                db.append(
                    run_id,
                    kind=kind,
                    tick=0,
                    ts_ms=clock,
                    payload=data,
                    vm_id=f"{episode}-vm" if episode else None,
                    model_id=MODEL if episode else None,
                )

            started = dict(phase="started", problems=[problem.problem_id], max_budget_usd=50.0)
            emit("run.lifecycle", "run.lifecycle", started)
            ends: list[dict[str, Any]] = []
            medians: list[float | None] = []
            for index, item in enumerate(tries):
                episode = f"{run_id}-{GENERATION}-{index:06d}"
                leg: dict[str, Any] = dict(leg_id=episode, attempt_id=None, stop_reason="no_patch")
                ends.append(leg | dict(spent_usd=item.usd, leg_best=None))
                medians.append(None)
                clock += item.seconds * 1000
                emit(
                    "llm.turn",
                    "llm.turn",
                    dict(
                        turn=0,
                        prompt_tokens=item.tokens - item.tokens // 10,
                        completion_tokens=item.tokens // 10,
                        cost_usd=item.usd,
                        cost_source=item.source,
                    ),
                    episode,
                )
                if item.score is None and item.verdict is Verdict.PASS:
                    continue
                submitted += 1
                attempt, receipts = self._evidence(problem, item, f"{run_id}-{index}")
                ends[-1] |= dict(attempt_id=attempt.attempt_id, stop_reason="submitted")
                # The runner's own rule decides which score it records.
                accepted = measured_candidate(problem, attempt, receipts, EvidenceLevel.LIMITED)
                medians[-1] = accepted.metric if accepted else None
                passed = item.score if item.verdict is Verdict.PASS else None
                ends[-1]["leg_best"] = passed if medians[-1] is None else medians[-1]
                store.save_problem(problem)
                store.save_attempt(attempt)
                with transaction(ledger, write=True) as conn:
                    for r in {r.receipt_id: r for r in receipts}.values():
                        store.put_record(conn, store.receipt_path(r.receipt_id), r, store.encode(r))
                    append_batch(
                        conn,
                        f"{run_id}-{index}",
                        problem.problem_id,
                        attempt.attempt_id,
                        [r.receipt_id for r in receipts],
                    )
                emit(
                    "metric.sample", "oracle.started", dict(attempt_id=attempt.attempt_id), episode
                )
                emit(
                    "oracle.verdict",
                    "oracle.verdict",
                    dict(
                        attempt_id=attempt.attempt_id,
                        receipt_id=receipts[0].receipt_id,
                        verdict=receipts[0].verdict.value,
                        metric_value=receipts[0].metric_value,
                        evidence_level=int(receipts[0].evidence_level),
                        security_acceptance=receipts[0].security_acceptance,
                        replicates=len(receipts),
                        median=medians[-1],
                        witness_node="w1" if item.answered else None,
                    ),
                    episode,
                )
            spent = round(math.fsum(t.usd for t in tries) + extra_spend, 8)
            for index, reason in enumerate(legs, len(tries)):
                name = f"{run_id}-{GENERATION}-{index:06d}"
                leg = dict(leg_id=name, attempt_id=None, stop_reason=reason)
                ends.append(leg | dict(spent_usd=0.0, leg_best=None))
                medians.append(None)
            summary = dict(
                episodes_finished=len(ends),
                submitted=submitted,
                cost_usd=spent,
                stop_reason=stop,
                legs=ends,
            )
            for end, median in zip(ends, medians, strict=True):
                report = dict(problem_id=problem.problem_id, metric=median, **end)
                emit("leg.completed", "leg.completed", report)
            finished = dict(phase="finished", summary=summary)
            emit("run.lifecycle", "run.lifecycle", finished)
        status = dict(run_id=run_id, summary=summary, budget=dict(cap_usd=50.0, spent_usd=spent))
        (folder / "status.json").write_text(json.dumps(status))
        return folder

    @staticmethod
    def _evidence(
        problem: ProblemSpec, item: Try, label: str
    ) -> tuple[Attempt, list[VerificationReceipt]]:
        draft = Attempt(
            attempt_id=BLANK,
            problem_id=problem.problem_id,
            base_sha=problem.base_sha,
            contributor_id="c",
            model=ModelInfo(family="f", model_name=MODEL),
            hypothesis=label,
            patch_diff=f"private patch {label}",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            metadata=dict(
                run_status="submitted",
                turns="1",
                cost_usd=f"{item.usd:.8f}",
                prompt_tokens=str(item.tokens - item.tokens // 10),
                completion_tokens=str(item.tokens // 10),
            )
            | item.metadata,
        )
        attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
        receipts: list[VerificationReceipt] = []
        for index in range(item.replicates):
            fields: dict[str, Any] = dict(
                receipt_id=BLANK,
                attempt_id=attempt.attempt_id,
                problem_id=problem.problem_id,
                verdict=item.verdict,
                metric_value=item.score,
                evidence_level=2 if item.verdict is Verdict.PASS else 0,
                sandbox_kind="openswarm_firecracker",
                security_acceptance=True,
                stdout_sha256=BLANK,
                stderr_sha256=BLANK,
                duration_seconds=1,
                environment_digest="e" * 64 if item.answered else _NOT_EXECUTED,
                run_id=f"{label}-{index}" if item.answered else None,
                replayed_from_base_sha=problem.base_sha,
                verified_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
            r = VerificationReceipt.model_validate(fields | item.receipt)
            if item.sign:
                r = sign_receipt(r, problem, attempt)
            receipts.append(r.model_copy(update={"receipt_id": compute_receipt_id(r)}))
        return attempt, receipts


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study(tmp_path / "study")


PLAN = Plan("x", "y", {"latency": 80.0}, "usd", "cost_to_target")


def axis(report: Report, name: str = "usd") -> AxisReport:
    return next(a for a in report.axes if a.axis == name)


def compared(report: Report, name: str = "usd", metric: str = "cost_to_target") -> Comparison:
    return next(c for c in axis(report, name).comparisons if c.metric == metric)


def many(
    study: Study,
    x: Callable[[int], Sequence[Try]],
    y: Callable[[int], Sequence[Try]],
    pairs: int = MIN_PAIRS,
) -> None:
    for seed in range(pairs):
        study.run("x", seed, x(seed))
        study.run("y", seed, y(seed))


def hit_at(turn: int, turns: int = 10, score: float = 80.0) -> list[Try]:
    return [replace(NO_SCORE, score=score) if i == turn - 1 else NO_SCORE for i in range(turns)]


# ---------------------------------------------------------------------------
# Curves by hand
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "baseline", "target", "minimize", "expected"),
    [
        (90, 100, 80, True, 0.5),
        (80, 100, 80, True, 1.0),
        (70, 100, 80, True, 1.0),
        (120, 100, 80, True, 0.0),
        (15, 10, 20, False, 0.5),
        (20, 10, 20, False, 1.0),
        (5, 10, 20, False, 0.0),
        (100, 100, 100, True, 1.0),
        (0.0, -1.7e308, 1.7e308, False, 0.5),
    ],
)
def test_progress(
    value: float, baseline: float, target: float, minimize: bool, expected: float
) -> None:
    assert progress(value, baseline, target, minimize=minimize) == expected


def test_a_near_miss_never_counts_as_reached() -> None:
    target = 1e16
    assert progress(math.nextafter(target, 0), 0.0, target, minimize=False) < 1


def test_area_by_hand() -> None:
    # Level 0 for 2, 0.5 for 3, then 1 for the last 5 of 10.
    assert near(normalized_area([(2, 0.5), (5, 1.0)], 0.0, 10), 0.65)
    # A worse result later never lowers the best so far.
    assert near(normalized_area([(2, 0.5), (5, 0.1)], 0.0, 10), 0.4)
    # Nothing at or beyond the horizon counts.
    assert near(normalized_area([(2, 0.5), (4, 1.0)], 0.0, 4), 0.25)
    assert near(normalized_area([(2, 0.5), (5, 1.0)], 0.0, 4), 0.25)
    # Zero-cost events stack at one point.
    assert near(normalized_area([(0, 0.2), (0, 0.6)], 0.0, 5), 0.6)
    assert normalized_area([], 1.0, 5) == 1.0
    with pytest.raises(ValueError, match="decrease"):
        normalized_area([(5, 0.5), (4, 1.0)], 0.0, 10)
    for horizon in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="horizon"):
            normalized_area([], 0.0, horizon)


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_pair_by_hand_on_all_axes(study: Study, direction: str) -> None:
    sign = -1 if direction == "minimize" else 1
    problem = spec(direction=direction)
    half, full = 100 + sign * 10, 100 + sign * 20
    # X is halfway at 2 of 4 USD and there at 3. Y arrives at 4 and goes on to 5.
    study.run("x", 0, [Try(), Try(score=half), Try(score=full), Try()], problem=problem)
    study.run("y", 0, [Try(), Try(), Try(), Try(score=full), Try()], problem=problem)
    report = analyze(study.root, replace(PLAN, targets={"latency": float(full)}))
    (pair,) = axis(report).pairs
    assert (pair.horizon, pair.end_x, pair.end_y) == (4, 4, 5)
    assert (pair.cost_x, pair.cost_y) == (3, 4)
    assert near(pair.aupc_x, (0.5 * 1 + 1 * 1) / 4) and pair.aupc_y == 0
    assert near(pair.cost_saving, 0.25) and near(pair.aupc_gain, 0.375)
    (tokens,), (wall,) = axis(report, "tokens").pairs, axis(report, "wall_s").pairs
    assert (tokens.horizon, tokens.cost_x, tokens.cost_y) == (400, 300, 400)
    assert (wall.horizon, wall.cost_x, wall.cost_y) == (40, 30, 40)
    (calls,) = axis(report, "witness_calls").pairs
    assert (calls.horizon, calls.cost_x, calls.cost_y) == (1, 2, 1)
    assert report.verdict == "insufficient_data"
    assert {c.exploratory for a in report.axes for c in a.comparisons if a.axis != "usd"} == {True}


# ---------------------------------------------------------------------------
# Censoring
# ---------------------------------------------------------------------------


def test_censored_run_is_held_at_the_cost_it_used(study: Study) -> None:
    study.run("x", 0, [NO_SCORE] * 3)  # Stopped at 3 of a budget of 50.
    study.run("y", 0, hit_at(6))
    report = analyze(study.root, PLAN)
    (pair,) = axis(report).pairs
    assert (pair.horizon, pair.cost_x, pair.cost_y, pair.cost_saving) == (3, None, 6, 0)
    y = axis(report).y
    assert (y.reached, y.reached_within_horizon, y.censored) == (1, 0, 0)
    assert axis(report).x.censored == 1 and axis(report).x.mean_cost_capped_at_horizon == 3
    assert any("0 X runs and 1 Y runs reached the target only" in n for n in report.notices)


def test_all_censored_is_a_tie(study: Study) -> None:
    many(study, lambda _: [WORSE] * 4, lambda _: [WORSE] * 4)
    report = analyze(study.root, PLAN)
    assert report.verdict == "inconclusive"
    assert (axis(report).x.reached, axis(report).x.censored) == (0, MIN_PAIRS)


def test_without_any_submission_the_baseline_is_unknown(study: Study) -> None:
    study.run("x", 0, [NO_SCORE])
    study.run("y", 0, [NO_SCORE])
    report = analyze(study.root, PLAN)
    reason = "no run of this problem recorded its specification"
    assert all(a.exclusions == {reason: 1} for a in report.axes)
    assert report.problems["latency"].baseline is None
    study.run("x", 1, hit_at(2))
    study.run("y", 1, hit_at(2))
    report = analyze(study.root, PLAN)
    assert axis(report).usable_pairs == 2
    # No Witness ran in the first pair, so that axis has nothing to compare.
    assert axis(report, "witness_calls").exclusions == {"a run used nothing on this axis": 1}


@pytest.mark.parametrize("swap", [False, True])
def test_clear_winner(study: Study, swap: bool) -> None:
    def fast(seed: int) -> list[Try]:
        return hit_at(2 + seed % 3)

    def slow(seed: int) -> list[Try]:
        return hit_at(7 + seed % 3)

    many(study, *((slow, fast) if swap else (fast, slow)))
    report = analyze(study.root, PLAN)
    assert report.verdict == ("y_better" if swap else "x_better")
    assert near(compared(report).estimate, -0.5 if swap else 0.5)
    assert "Applies to repeat runs on these problems only" in report.claim
    assert axis(report).x.reached == axis(report).y.reached == MIN_PAIRS


def test_faster_but_less_often_does_not_win(study: Study) -> None:
    # X is quick in 14 of 20 runs and never arrives in the others. Y always arrives, late.
    many(study, lambda i: hit_at(1) if i < 14 else [NO_SCORE] * 10, lambda _: hit_at(9))
    report = analyze(study.root, PLAN)
    assert (axis(report).x.reached, axis(report).y.reached) == (14, 20)
    low = compared(report).ci_low
    assert low is not None and low > 0
    assert report.verdict == "inconclusive" and "fewer runs" in report.reason


def test_target_met_at_baseline_is_all_ties(study: Study) -> None:
    many(study, lambda _: hit_at(2), lambda _: hit_at(5))
    report = analyze(study.root, replace(PLAN, targets={"latency": 100.0}))
    assert report.verdict == "inconclusive"
    assert {(p.cost_x, p.cost_y, p.aupc_x, p.aupc_y) for p in axis(report).pairs} == {(0, 0, 1, 1)}
    assert any("already met by the baseline" in notice for notice in report.notices)


def test_early_stop_is_flagged(study: Study) -> None:
    study.run("x", 0, hit_at(2), stop="too many consecutive errors")
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert report.x.stops == {"other": 1} and report.y.stops == {"planned": 1}
    assert any("Informative censoring" in notice for notice in report.notices)


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(verdict=Verdict.FAIL, score=None), "verdict fail"),
        (dict(receipt=dict(security_acceptance=False)), "not security accepted"),
        (
            dict(receipt=dict(sandbox_kind=SandboxKind.DOCKER, security_acceptance=False)),
            "not security accepted",
        ),
        (dict(receipt=dict(evidence_level=1)), "evidence below the floor"),
        (
            dict(receipt=dict(replayed_from_base_sha="b" * 40)),
            "receipt is for another problem, base, patch or command",
        ),
        (
            dict(receipt=dict(patch_sha256="b" * 64)),
            "receipt is for another problem, base, patch or command",
        ),
    ],
)
def test_unverified_result_costs_but_never_wins(
    study: Study, change: dict[str, Any], reason: str
) -> None:
    would_win = Try(score=1.0)
    study.run("x", 0, [replace(would_win, **change), Try(), Try(score=80)])
    study.run("y", 0, hit_at(3, 3))
    report = analyze(study.root, PLAN)
    assert report.x.unverified == {reason: 1} and report.x.attempts == 2
    (pair,) = axis(report).pairs
    # Its dollar and its Witness call were real, so X still arrives at 3 USD and 2 calls.
    assert (pair.cost_x, pair.end_x) == (3, 3)
    assert axis(report, "witness_calls").pairs[0].cost_x == 2
    assert f"gave no progress, {reason}" in render_markdown(report)


def test_replicates_use_the_worse_middle_score(study: Study) -> None:
    study.run("x", 0, [Try(score=80, replicates=2)])
    study.run("y", 0, [Try(score=80)])
    report = analyze(study.root, replace(PLAN, min_replicates=2))
    assert report.y.unverified == {"too few replicates": 1} and report.x.verified == 1
    assert axis(report, "witness_calls").pairs[0].end_x == 2


@pytest.mark.parametrize(
    ("direction", "scores", "expected"),
    [("minimize", (70, 90), 90), ("maximize", (70, 90), 70), ("minimize", (90, 70, 80), 80)],
)
def test_differing_replicates(direction: str, scores: tuple[float, ...], expected: float) -> None:
    problem = spec(direction=direction)
    attempt, receipts = Study._evidence(problem, Try(score=1, replicates=len(scores)), "a")
    samples = [
        r.model_copy(update={"metric_value": float(v)})
        for r, v in zip(receipts, scores, strict=True)
    ]
    assert _judge(problem, attempt, samples, PLAN) == (expected, "")


def test_only_answered_verifications_are_calls(study: Study) -> None:
    study.run("x", 0, [Try(verdict=Verdict.ERROR, answered=False), Try(score=80)])
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert axis(report, "witness_calls").pairs[0].cost_x == 1
    assert report.x.unverified == {"verdict error": 1}


def _no_node(payload: dict[str, Any]) -> None:
    payload["witness_node"] = None


def _no_node_field(payload: dict[str, Any]) -> None:
    del payload["witness_node"]


@pytest.mark.parametrize("change", [_no_node, _no_node_field])
def test_contradictory_answer_hides_the_call_count(
    study: Study, change: Callable[[dict[str, Any]], object]
) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    edit_events(folder, change, "oracle.verdict")
    report = analyze(study.root, PLAN)
    (pair,) = axis(report, "witness_calls").pairs
    assert pair.excluded and "disagree on whether a Witness answered" in pair.excluded
    assert axis(report).usable_pairs == 1


def test_receipt_without_a_witness_run_id_hides_the_call_count(study: Study) -> None:
    study.run("x", 0, [Try(score=80, receipt=dict(run_id=None))])
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert axis(report, "witness_calls").usable_pairs == 0 and report.x.verified == 1


SEPARATE = "replicates are not shown to be separate Witness runs"


@pytest.mark.parametrize("run_id", [None, " ", "shared", "shared "])
def test_a_copied_receipt_is_not_a_second_replicate(study: Study, run_id: str | None) -> None:
    """The reviewer's case: a receipt, and its copy with another run id or none."""
    problem, item = spec(), Try(score=80, replicates=2)
    folder = study.run("x", 0, [item, Try()])
    study.run("y", 0, hit_at(2))
    attempt, receipts = Study._evidence(problem, item, f"{folder.name}-0")
    # In the ledger a reused id is refused outright, so ask the judge itself.
    if run_id and run_id.strip():
        named = [
            r.model_copy(update={"run_id": key})
            for r, key in zip(receipts, ("shared", run_id), strict=True)
        ]
        assert _judge(problem, attempt, named, PLAN) == (None, SEPARATE)
        return
    copy = receipts[0].model_copy(update={"run_id": run_id})
    copy = copy.model_copy(update={"receipt_id": compute_receipt_id(copy)})
    store = LedgerStore(folder / "ledger")
    with transaction(folder / "ledger", write=True) as db:
        store.put_record(db, store.receipt_path(copy.receipt_id), copy, store.encode(copy))
        db.execute("DELETE FROM records WHERE id=?", (receipts[1].receipt_id,))
        ids = json.dumps([receipts[0].receipt_id, copy.receipt_id])
        db.execute("UPDATE batches SET receipt_ids=?", (ids,))
    for floor in (1, 2):
        report = analyze(study.root, replace(PLAN, min_replicates=floor))
        assert report.x.verified == 0 and report.x.unverified == {SEPARATE: 1}
        # No progress, but the dollar it spent still counts.
        (pair,) = axis(report).pairs
        assert (pair.cost_x, pair.end_x) == (None, 2)


def test_forged_signature_fails_without_a_pinned_key() -> None:
    attempt, (receipt,) = Study._evidence(spec(), Try(score=80, sign=True), "a")
    assert _judge(spec(), attempt, [receipt], PLAN) == (80.0, "")
    forged = receipt.model_copy(update={"metric_value": 70.0})
    reason = "signature is invalid or its key is not trusted"
    assert _judge(spec(), attempt, [forged], PLAN) == (None, reason)


def test_evidence_floors_of_the_caller_and_the_runner() -> None:
    low = "evidence below the floor"
    attempt, receipts = Study._evidence(spec(), Try(score=80), "a")
    strict = replace(PLAN, evidence_floor=EvidenceLevel.REPLICATED)
    assert _judge(spec(), attempt, receipts, PLAN) == (80.0, "")
    assert _judge(spec(), attempt, receipts, strict) == (None, low)
    # The runner never accepts less than "limited", so a plan cannot claim a lower floor.
    weak = [r.model_copy(update={"evidence_level": EvidenceLevel.EXPLORATORY}) for r in receipts]
    assert _judge(spec(), attempt, weak, PLAN) == (None, low)
    for level in (EvidenceLevel.UNTESTED, EvidenceLevel.EXPLORATORY):
        with pytest.raises(ComparisonRefused, match="cannot be below limited"):
            replace(PLAN, evidence_floor=level)


def test_one_request_answered_twice_is_not_two_replicates() -> None:
    attempt, receipts = Study._evidence(spec(), Try(score=80, replicates=2), "a")
    for nonces, expected in (
        (("n" * 16, "m" * 16), (80.0, "")),
        (("n" * 16,) * 2, (None, SEPARATE)),
    ):
        samples = [
            r.model_copy(update={"request_nonce": nonce})
            for r, nonce in zip(receipts, nonces, strict=True)
        ]
        assert _judge(spec(), attempt, samples, PLAN) == expected


@pytest.mark.parametrize("run_id", [None, " "])
def test_one_receipt_without_a_run_id_is_enough_for_a_floor_of_one(run_id: str | None) -> None:
    item = Try(score=80, receipt=dict(run_id=run_id))
    attempt, receipts = Study._evidence(spec(), item, "a")
    assert _judge(spec(), attempt, receipts, PLAN) == (80.0, "")
    assert _judge(spec(), attempt, receipts, replace(PLAN, min_replicates=2))[0] is None


def test_every_replicate_must_say_whether_a_witness_answered(study: Study) -> None:
    folder = study.run("x", 0, [Try(score=80, replicates=2)])
    study.run("y", 0, hit_at(2))
    problem = spec()
    attempt, receipts = Study._evidence(problem, Try(score=80, replicates=2), f"{folder.name}-0")
    # Only the replicate that the verdict event does not name lacks its Witness run id.
    silent = receipts[1].model_copy(update={"run_id": None})
    silent = silent.model_copy(update={"receipt_id": compute_receipt_id(silent)})
    store = LedgerStore(folder / "ledger")
    with transaction(folder / "ledger", write=True) as db:
        path = store.receipt_path(silent.receipt_id)
        store.put_record(db, path, silent, store.encode(silent))
        db.execute("DELETE FROM records WHERE id=?", (receipts[1].receipt_id,))
        ids = json.dumps([receipts[0].receipt_id, silent.receipt_id])
        db.execute("UPDATE batches SET receipt_ids=?", (ids,))
    report = analyze(study.root, PLAN)
    # A median of two needs two shown runs as well, even though the floor is one.
    assert report.x.unverified == {SEPARATE: 1} and attempt.problem_id == problem.problem_id
    assert axis(report, "witness_calls").exclusions == {
        "X: a receipt does not say whether a Witness answered": 1
    }


def swap_receipt(folder: Path, old: str, new: VerificationReceipt) -> str:
    """Put ``new`` in place of a stored receipt, under the identifier of its own content."""
    new = new.model_copy(update={"receipt_id": compute_receipt_id(new)})
    store = LedgerStore(folder / "ledger")
    with transaction(folder / "ledger", write=True) as db:
        db.execute("DELETE FROM records WHERE id=?", (old,))
        known = db.execute("SELECT 1 FROM records WHERE id=?", (new.receipt_id,)).fetchone()
        if known is None:  # Otherwise it became a copy of a receipt that is already there.
            store.put_record(db, store.receipt_path(new.receipt_id), new, store.encode(new))
        db.execute(
            "UPDATE batches SET receipt_ids=replace(receipt_ids, ?, ?)", (old, new.receipt_id)
        )
    return new.receipt_id


UNSUPPORTED = "receipts do not support the score that the runner recorded"


def test_unnamed_replicate_must_support_the_recorded_score(study: Study) -> None:
    folder = study.run("x", 0, [Try(score=80, replicates=2), Try()])
    study.run("y", 0, hit_at(2))
    assert axis(analyze(study.root, PLAN)).pairs[0].cost_x == 1
    _, receipts = Study._evidence(spec(), Try(score=80, replicates=2), f"{folder.name}-0")
    old = receipts[1]
    # Scores may differ, as long as the worse middle one is what the runner recorded.
    better = old.model_copy(update={"metric_value": 70.0})
    changed = swap_receipt(folder, old.receipt_id, better)
    assert axis(analyze(study.root, PLAN)).pairs[0].cost_x == 1
    swap_receipt(folder, changed, old.model_copy(update={"metric_value": 99.0}))
    assert analyze(study.root, PLAN).x.unusable == {UNSUPPORTED: 1}


@pytest.mark.parametrize(
    ("event", "change", "reason"),
    [
        ("leg.completed", dict(metric=70.0), "a leg event and its verdict disagree about a score"),
        ("leg.completed", dict(leg_best=70.0), "a leg event contradicts the final legs"),
        ("oracle.verdict", dict(median=70.0), UNSUPPORTED),
        ("oracle.verdict", dict(median=None), "a leg event and its verdict disagree about a score"),
    ],
)
def test_recorded_scores_must_agree(
    study: Study, event: str, change: dict[str, Any], reason: str
) -> None:
    folder = study.run("x", 0, [Try(score=80)])
    study.run("y", 0, hit_at(2))
    edit_events(folder, lambda e: e.update(change), event)
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


@pytest.mark.parametrize(
    ("floor", "excluded"), [(None, True), ("replicated", False), ("unreadable", False)]
)
def test_only_a_higher_floor_explains_an_unrecorded_score(
    study: Study, floor: str | None, excluded: bool
) -> None:
    folder = study.run("x", 0, [Try(score=80)])
    study.run("y", 0, hit_at(2))
    # What a runner with a floor above "limited" records for this receipt.
    rewrite(folder, change=lambda e: e.update({k: None for k in ("median", "metric") if k in e}))
    path = folder / "status.json"
    status = json.loads(path.read_text())
    if floor:
        path.write_text(json.dumps(status | dict(evidence_floor=floor)))
    reason = "receipts support a score that the runner did not record"
    assert analyze(study.root, PLAN).x.unusable == ({reason: 1} if excluded else {})


def test_final_legs_must_agree_about_a_score(study: Study) -> None:
    folder = study.run("x", 0, [Try(score=80)])
    study.run("y", 0, hit_at(2))
    edit_events(
        folder,
        lambda e: e["summary"]["legs"][0].update(leg_best=70.0) if "summary" in e else None,
        "run.lifecycle",
    )
    rewrite(folder, drop="leg.completed")
    reason = "final legs and verdicts disagree about a score"
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


def test_one_receipt_listed_twice_is_refused(study: Study) -> None:
    """Two positions with one receipt are one observation, whatever the replicate floor."""
    study.run("x", 0, [Try(score=80, replicates=2, receipt=dict(run_id=None))])
    study.run("y", 0, [Try(score=80, replicates=2)])
    for floor in (1, 2):
        with pytest.raises(ComparisonRefused, match="listed twice"):
            analyze(study.root, replace(PLAN, min_replicates=floor))


def test_signatures(study: Study) -> None:
    study.run("x", 0, [Try(score=80, sign=True)])
    study.run("y", 0, [Try(score=80)])
    open_report = analyze(study.root, PLAN)
    # Valid under an unpinned key is not called trusted.
    assert open_report.x.verified == 1 and open_report.x.verified_with_trusted_signature == 0
    assert any("no signature checked" in notice for notice in open_report.notices)
    strict = replace(PLAN, trusted_keys=(KEY,), require_signed=True)
    report = analyze(study.root, strict)
    assert (report.x.verified, report.x.verified_with_trusted_signature) == (1, 1)
    assert report.y.unverified == {"not signed": 1}
    other = analyze(study.root, replace(strict, trusted_keys=("b" * 64,)))
    assert other.x.unverified == {"signature is invalid or its key is not trusted": 1}


def test_signature_does_not_cover_these_fields() -> None:
    """The docstring's claim, held to the real signing code."""
    problem = spec()
    attempt, (receipt,) = Study._evidence(problem, Try(score=80, sign=True), "a")
    assert attempt.attempt_id == receipt.attempt_id

    def valid(**change: Any) -> bool:
        changed = receipt.model_copy(update=change)
        return verify_receipt_signature(changed, trusted_pubkeys=[KEY], require_signed=True)

    assert valid()
    assert valid(attempt_id="b" * 64)
    assert valid(evidence_level=EvidenceLevel.VERIFIED_ORACLE)
    assert valid(sandbox_kind=SandboxKind.DOCKER)
    assert valid(verified_at=datetime(2020, 1, 1, tzinfo=UTC))
    for change in (
        dict(metric_value=1.0),
        dict(patch_sha256="b" * 64),
        dict(problem_id="other"),
        dict(replayed_from_base_sha="b" * 40),
        dict(environment_digest="b" * 64),
        dict(security_acceptance=False),
    ):
        assert not valid(**change)


# ---------------------------------------------------------------------------
# Missing axes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "missing"),
    [
        (dict(tries=[replace(NO_SCORE, source="held")]), {"usd", "tokens"}),
        (dict(tries=[replace(NO_SCORE, source="mystery")]), {"usd"}),
        (dict(tries=[replace(NO_SCORE, tokens=0)]), {"tokens"}),
        (dict(tries=[NO_SCORE], extra_spend=0.5), {"usd", "tokens"}),
        (dict(tries=[NO_SCORE], legs=["llm_error"]), {"usd", "tokens"}),
        (dict(tries=[NO_SCORE, replace(NO_SCORE, seconds=-5)]), {"wall_s"}),
    ],
)
def test_axis_without_a_record_is_null_with_a_reason(
    study: Study, change: dict[str, Any], missing: set[str]
) -> None:
    tries = [*change.pop("tries"), Try(score=80)]
    study.run("x", 0, tries, **change)
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert {a.axis for a in report.axes if a.exclusions} == missing
    for name in missing:
        (pair,) = axis(report, name).pairs
        assert pair.excluded and pair.cost_saving is None and pair.horizon is None


FREE = "a free model turn has no metered price"
NOMINAL = "a model turn has only a nominal price"
CONTRADICTS = "a model turn contradicts itself about its price"


def test_free_turns_have_no_price_but_count_tokens(study: Study) -> None:
    free = Try(usd=0.0, source="free")
    study.run("x", 0, [free, replace(free, score=80.0)])
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert axis(report).exclusions == {f"X: {FREE}": 1}
    assert axis(report, "tokens").pairs[0].cost_x == 200


@pytest.mark.parametrize(
    ("usd", "source", "reason"),
    [
        (0.0, "free", FREE),
        (0.0, "pricing", CONTRADICTS),
        (0.0, "provider", CONTRADICTS),
        (1e-13, "provider", NOMINAL),
        (1e-13, "pricing", NOMINAL),
        (1e-9, "provider", NOMINAL),
        (1e-7, "pricing", NOMINAL),
    ],
)
def test_unmetered_turns_never_win_on_dollars(
    study: Study, usd: float, source: str, reason: str
) -> None:
    """X does nearly all of its work on an unmetered route, and pays for one turn."""
    cheap = Try(usd=usd, source=source)
    many(study, lambda _: [cheap] * 8 + [Try(score=80), Try()], lambda _: hit_at(9))
    report = analyze(study.root, PLAN)
    assert report.verdict == "insufficient_data"
    assert axis(report).exclusions == {f"X: {reason}": MIN_PAIRS}
    assert {c.verdict for c in axis(report).comparisons} == {"insufficient_data"}
    # Its tokens were counted all the same.
    assert axis(report, "tokens").usable_pairs == MIN_PAIRS


@pytest.mark.parametrize("source", ["provider", "pricing"])
def test_small_metered_prices_still_count(study: Study, source: str) -> None:
    def cheap(tries: Sequence[Try]) -> list[Try]:
        return [replace(item, usd=0.0001, source=source) for item in tries]

    many(study, lambda _: cheap(hit_at(2)), lambda _: cheap(hit_at(8)))
    assert analyze(study.root, PLAN).verdict == "x_better"


def test_a_meter_without_spend_hides_dollars(study: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    nominal = [replace(item, usd=1e-9) for item in hit_at(1, 2)]
    many(study, lambda _: nominal, lambda _: hit_at(9))
    status = json.loads((study.root / "pool-x-latency-0" / "status.json").read_text())
    assert status["budget"]["spent_usd"] == 0.0
    report = analyze(study.root, PLAN)
    assert axis(report).exclusions == {f"X: {NOMINAL}": MIN_PAIRS}
    # The rounded total alone is enough, even if the price of each turn were accepted.
    monkeypatch.setattr(anytime_aupc, "_NOMINAL_USD", 0.0)
    report = analyze(study.root, PLAN)
    reason = "X: the budget meter shows no spend for the model turns"
    assert axis(report).exclusions == {reason: MIN_PAIRS}
    assert report.verdict == "insufficient_data"


@pytest.mark.parametrize("event", ["referee.verdict", "referee.error"])
def test_unmetered_referees_never_win_on_dollars(study: Study, event: str) -> None:
    many(study, lambda _: hit_at(2), lambda _: hit_at(9))
    assert analyze(study.root, PLAN).verdict == "x_better"
    for seed in range(MIN_PAIRS):
        rewrite(study.root / f"pool-x-latency-{seed}", insert=("metric.sample", dict(event=event)))
    report = analyze(study.root, PLAN)
    assert report.verdict == "insufficient_data"
    reason = "X: a referee ran and its price is not recorded"
    assert axis(report).exclusions == {reason: MIN_PAIRS}


@pytest.mark.parametrize("where", ["leg", "attempt"])
def test_failed_calls_never_win_on_dollars(study: Study, where: str) -> None:
    # The runner counts the failed call as a turn of the attempt, but sends no event for it.
    failed = Try(score=80, metadata=dict(run_status="llm_error", turns="2"))
    for seed in range(MIN_PAIRS):
        if where == "leg":
            study.run("x", seed, hit_at(2), legs=["llm_error"])
        else:
            # The leg says "submitted", so only the attempt shows the failure.
            study.run("x", seed, [Try(), failed, *[Try()] * 8])
        study.run("y", seed, hit_at(9))
    report = analyze(study.root, PLAN)
    assert report.verdict == "insufficient_data"
    for name, what in (("usd", "price is"), ("tokens", "tokens are")):
        reason = f"X: a model call failed and its {what} not recorded"
        assert axis(report, name).exclusions == {reason: MIN_PAIRS}
    assert axis(report, "wall_s").usable_pairs == MIN_PAIRS


def test_unanswered_verification_hides_the_call_count(study: Study) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    # The runner says a verification began and never says how it ended.
    rewrite(folder, insert=("metric.sample", dict(event="oracle.started", attempt_id="gone")))
    report = analyze(study.root, PLAN)
    assert axis(report, "witness_calls").usable_pairs == 0 and axis(report).usable_pairs == 1


def test_referee_tokens_and_price_are_not_recorded(study: Study) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    rewrite(folder, insert=("metric.sample", dict(event="referee.verdict")))
    report = analyze(study.root, PLAN)
    assert {a.axis for a in report.axes if a.exclusions} == {"usd", "tokens"}


def _late_start(payload: dict[str, Any]) -> None:
    payload["turn"] = 1


def _fewer_tokens(payload: dict[str, Any]) -> None:
    payload["prompt_tokens"] -= 1


@pytest.mark.parametrize("change", [_late_start, _fewer_tokens])
def test_lost_or_changed_turns_hide_cost(
    study: Study, change: Callable[[dict[str, Any]], object]
) -> None:
    folder = study.run("x", 0, hit_at(2, 2))
    study.run("y", 0, hit_at(2))
    edit_events(folder, change, "llm.turn")
    report = analyze(study.root, PLAN)
    assert {a.axis for a in report.axes if a.exclusions} == {"usd", "tokens"}


def test_episode_whose_only_turn_was_lost_hides_cost(study: Study) -> None:
    study.run("x", 0, hit_at(2), legs=["no_patch"])
    study.run("y", 0, hit_at(2), legs=["worker_error"])
    report = analyze(study.root, PLAN)
    assert axis(report, "tokens").exclusions == {"X: a model turn was not recorded": 1}


def test_costs_compare_in_whole_units(study: Study) -> None:
    study.run("x", 0, [Try(usd=0.1), Try(usd=0.2, score=80), Try(usd=0.4)])
    study.run("y", 0, [Try(usd=0.3, score=80)])
    report = analyze(study.root, PLAN)
    (pair,) = axis(report).pairs
    assert (pair.cost_x, pair.horizon, pair.cost_saving) == (0.3, 0.3, 0)
    assert axis(report).x.reached_within_horizon == 1
    assert not any("only after" in notice for notice in report.notices)


def test_meter_is_compared_at_its_own_precision(study: Study) -> None:
    study.run("x", 0, [Try(usd=0.123456789), Try(score=80)])
    study.run("y", 0, hit_at(2), extra_spend=0.00000002)
    report = analyze(study.root, PLAN)
    assert axis(report).exclusions == {"Y: model turns do not add up to the budget meter": 1}


def test_huge_costs_are_excluded_not_a_traceback(study: Study) -> None:
    for seed in range(2):
        study.run("x", seed, [Try(usd=1e308, score=80)])
        study.run("y", seed, [Try(usd=1e308, score=80)])
    assert analyze(study.root, PLAN).x.unusable == {"cost totals are out of range": 2}


def test_plateau_referee_stop_is_not_a_planned_stop(study: Study) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    for stop, count in ((False, 0), (True, 1)):
        rewrite(folder, insert=("metric.sample", dict(event="referee.verdict", stop=stop)))
        report = analyze(study.root, PLAN)
        assert report.x.referee_stopped_episodes == count
        assert any("plateau referee ended 1 X" in n for n in report.notices) is stop


# What the runner records with and without a Witness reply.
ANSWERED: dict[str, Any] = dict(
    event="witness.screen", node="w1", vm_wall_ms=40.0, passed=True, metric=80.0, escalated=True
)
SILENT: dict[str, Any] = ANSWERED | dict(
    node=None, vm_wall_ms=0.0, passed=False, metric=None, escalated=False
)


@pytest.mark.parametrize(
    ("screen", "calls"),
    [
        (ANSWERED, 2),
        (ANSWERED | dict(passed=False, metric=None), 2),
        (SILENT, 1),
        (ANSWERED | dict(node=None), None),
        (ANSWERED | dict(node=""), None),
        (ANSWERED | dict(node=5), None),
        (ANSWERED | dict(vm_wall_ms=0.0), None),
        (ANSWERED | dict(vm_wall_ms=None), None),
        (SILENT | dict(node="w1"), None),
        (SILENT | dict(vm_wall_ms=40.0), None),
        (SILENT | dict(vm_wall_ms="0"), None),
        (SILENT | dict(passed=True), None),
        (SILENT | dict(passed=None), None),
        (SILENT | dict(metric=80.0), None),
        ({key: value for key, value in SILENT.items() if key != "metric"}, None),
    ],
)
def test_screen_must_agree_with_itself(
    study: Study, screen: dict[str, Any], calls: int | None
) -> None:
    folder = study.run("x", 0, hit_at(1))
    study.run("y", 0, hit_at(2))
    verdict = next(e for e in read_events(folder) if e.kind is EventKind.ORACLE_VERDICT)
    bound = {key: verdict.payload[key] for key in ("attempt_id", "rollout_id")}
    rewrite(folder, insert=("metric.sample", screen | bound))
    report = analyze(study.root, PLAN)
    (pair,) = axis(report, "witness_calls").pairs
    assert pair.cost_x == calls
    if calls is None:
        assert pair.excluded == "X: a screen contradicts itself on whether a Witness answered"
    assert axis(report).usable_pairs == axis(report, "tokens").usable_pairs == 1


ORDER = "X: a model turn is missing or out of order within its own episode"
AFTER = "X: a model turn follows the verification of its own episode"
UNTIMED = "X: events around a verdict are out of time order"


def overlapping(study: Study) -> tuple[Path, list[SwarmEvent]]:
    """Two episodes of X. The second one starts its verification before the first one's verdict."""
    folder = study.run("x", 0, [Try(score=80), Try(score=80)])
    study.run("y", 0, hit_at(3))
    start, turn1, start1, verdict0 = (read_events(folder)[i] for i in (0, 4, 5, 3))
    turn0, start0, verdict1, *rest = (read_events(folder)[i] for i in (1, 2, 6, 7, 8, 9))
    late = dict(ts_ms=start1.ts_ms)
    events = [start, turn0, start0, turn1, start1, verdict0.model_copy(update=late), verdict1]
    return folder, [*events, *rest]


def test_turn_after_its_own_verification_hides_cost(study: Study) -> None:
    folder, events = overlapping(study)
    write_events(folder, events)
    # The second turn was spent before the first verdict. That is ordinary overlap.
    assert axis(analyze(study.root, PLAN)).pairs[0].cost_x == 2
    turn = events.pop(3)
    # Now it follows its own verification start and the other episode's verdict.
    write_events(folder, [*events[:5], turn, *events[5:]])
    report = analyze(study.root, PLAN)
    for name in ("usd", "tokens"):
        assert axis(report, name).exclusions == {AFTER: 1}
    assert axis(report, "witness_calls").usable_pairs == 1
    # Without any start event nothing contradicts the order, and no conflict is invented.
    starts = [e for e in [*events[:3], turn, *events[3:]] if e.payload["event"] != "oracle.started"]
    write_events(folder, starts)
    assert axis(analyze(study.root, PLAN)).pairs[0].cost_x == 2


def test_verdict_must_fit_the_times_around_it(study: Study) -> None:
    folder, events = overlapping(study)
    # The second turn slips behind the first verdict in order, but keeps its earlier time.
    verdict = events[5].model_copy(update=dict(ts_ms=events[5].ts_ms + 5))
    write_events(folder, [*events[:3], verdict, *events[3:5], *events[6:]])
    report = analyze(study.root, PLAN)
    for name in ("usd", "tokens", "witness_calls"):
        assert axis(report, name).exclusions == {UNTIMED: 1}
    assert axis(report, "wall_s").exclusions == {"X: the clock went backwards": 1}
    # The first verdict slips behind the second turn in order, but keeps its earlier time.
    verdict = events[5].model_copy(update=dict(ts_ms=events[3].ts_ms - 5))
    write_events(folder, [*events[:5], verdict, *events[6:]])
    report = analyze(study.root, PLAN)
    for name in ("usd", "tokens", "witness_calls"):
        assert axis(report, name).exclusions == {UNTIMED: 1}
    # A verdict cannot be stamped before the Witness result that it reports.
    early = [e.model_copy(update=dict(ts_ms=e.ts_ms - NOON)) for e in events]
    write_events(folder, early)
    reason = "a verdict is recorded before its receipts were verified"
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


@pytest.mark.parametrize(
    ("names", "hidden"),
    [
        (("ready", "turn", "tool", "gone"), False),
        (("turn", "ready", "tool", "gone"), True),
        (("ready", "tool", "turn", "gone"), True),
        (("ready", "turn", "tool", "tool", "gone"), True),
        (("ready", "gone", "turn"), True),
        # Any of these records may be lost.
        (("ready", "turn"), False),
        (("turn", "gone"), False),
    ],
)
def test_turn_must_fit_its_vm_and_tools(study: Study, names: Sequence[str], hidden: bool) -> None:
    folder = study.run("x", 0, hit_at(1, 1))
    study.run("y", 0, hit_at(1, 1))
    first, turn, *rest = read_events(folder)
    turn.payload["tool_calls"] = ["finish"]

    def other(kind: EventKind, **data: Any) -> SwarmEvent:
        bound = {key: turn.payload[key] for key in ("rollout_id", "problem_id")}
        return turn.model_copy(update=dict(kind=kind, payload=bound | data))

    parts = dict(
        turn=turn,
        tool=other(EventKind.TOOL_EXEC, event="tool.exec", tool="finish"),
        ready=other(EventKind.VM_LIFECYCLE, event="vm.session", phase="started"),
        gone=other(EventKind.VM_LIFECYCLE, event="vm.session", phase="deleted"),
    )
    write_events(folder, [first, *(parts[name] for name in names), *rest])
    report = analyze(study.root, PLAN)
    for name in ("usd", "tokens"):
        assert axis(report, name).exclusions == ({ORDER: 1} if hidden else {})
    assert axis(report, "wall_s").usable_pairs == 1


def ported(
    study: Study,
    ports: int = 1,
    *,
    failed: bool = False,
    session: bool = True,
    number: int = 1,
    metadata: Mapping[str, str] | None = None,
) -> tuple[Path, list[SwarmEvent]]:
    """X's second episode ends its session before the first verdict, and ports after it.

    With two ports, the first one also precedes that verdict. The session and the ports together
    cost 4 USD and 400 tokens, each port 1 USD and 100 tokens.
    """
    stored = dict(turns=str(ports + session)) | dict(metadata or {})
    second = Try(4.0, 400, None if failed else 80.0, metadata=stored)
    folder = study.run("x", 0, [Try(score=90.0), second, Try(score=70.0)])
    study.run("y", 0, [Try(usd=9.0, tokens=900, score=70.0)])
    events = read_events(folder)
    at = [i for i, e in enumerate(events) if e.kind is EventKind.LLM_TURN][1]
    turn, verdict = events.pop(at), events[at - 1]
    assert verdict.kind is EventKind.ORACLE_VERDICT

    def spent(usd: int, number: int) -> SwarmEvent:
        cost = dict(cost_usd=float(usd), prompt_tokens=usd * 90, completion_tokens=usd * 10)
        payload = turn.payload | cost | dict(turn=number)
        return turn.model_copy(update=dict(payload=payload, ts_ms=verdict.ts_ms))

    def vm(phase: str) -> SwarmEvent:
        bound = {key: turn.payload[key] for key in ("rollout_id", "problem_id")}
        payload = bound | dict(event="vm.session", phase=phase)
        change = dict(kind=EventKind.VM_LIFECYCLE, payload=payload, ts_ms=verdict.ts_ms)
        return turn.model_copy(update=change)

    late = [spent(1 if session else 4, number + i) for i in range(ports)]
    if late:
        late[-1] = late[-1].model_copy(update=dict(ts_ms=turn.ts_ms))
    before = [vm("started"), *([spent(4 - ports, 0)] if session else []), vm("deleted")]
    events[at:at] = late[-1:]
    events[at - 1 : at - 1] = [*before, *late[:-1]]
    leg = next(e for e in events if str(e.payload.get("leg_id")).endswith("-000001"))
    leg.payload.update(
        stale_patches_saved=1,
        stale_rebase_merged=0,
        stale_port_attempted=ports,
        stale_port_succeeded=0 if failed else ports,
        stale_skipped_dominated=0,
    )
    # The first and the last episode share a worker slot.
    for i, event in enumerate(events):
        if event.vm_id:
            index = int(episode_of(event)[-6:])
            tag = f"slot-{index % 2}-{GENERATION}-{index:06d}"
            events[i] = event.model_copy(update=dict(agent_id=tag))
    write_events(folder, events)
    return folder, events


def port_turn(events: Sequence[SwarmEvent]) -> int:
    """Where the second episode's last model turn is."""
    return max(
        i
        for i, e in enumerate(events)
        if e.kind is EventKind.LLM_TURN and episode_of(e).endswith("-000001")
    )


@pytest.mark.parametrize(
    ("ports", "failed"), [(1, False), (1, True), (2, False), (2, True)], ids=str
)
def test_port_turns_keep_their_cost_in_event_order(study: Study, ports: int, failed: bool) -> None:
    ported(study, ports, failed=failed)
    # At the first verdict the session and any earlier port are paid, but not the last port.
    for score, usd in ((90.0, 4), (80.0, 6 if failed else 5), (70.0, 6)):
        report = analyze(study.root, replace(PLAN, targets={"latency": score}))
        assert not any(a.exclusions for a in report.axes)
        for name, unit in (("usd", 1), ("tokens", 100)):
            (pair,) = axis(report, name).pairs
            assert (pair.cost_x, pair.end_x) == (usd * unit, 6 * unit)


LOST = "X: a model turn was not recorded"


@pytest.mark.parametrize("ports", [1, 2])
@pytest.mark.parametrize("number", [None, True, -1, 0, "float", "same", "skip"])
def test_port_turns_must_continue_the_numbering(study: Study, ports: int, number: object) -> None:
    folder, events = ported(study, ports)
    # The totals stay right, so only the number shows the damage.
    named = {"float": float(ports), "same": ports - 1, "skip": ports + 1}
    events[port_turn(events)].payload["turn"] = named.get(str(number), number)
    write_events(folder, events)
    report = analyze(study.root, PLAN)
    assert {a.axis: a.exclusions for a in report.axes if a.exclusions} == {
        "usd": {LOST: 1},
        "tokens": {LOST: 1},
    }


@pytest.mark.parametrize(
    "change",
    [
        dict(stale_port_attempted=1, stale_port_succeeded=1),  # One turn too many.
        dict(stale_port_attempted=0, stale_port_succeeded=0),
        dict(stale_port_attempted=3),  # One port has no turn, so its call may have failed.
        dict(stale_port_succeeded=3),
        *(
            {f"stale_{name}": value}
            for name in ("port_attempted", "port_succeeded", "rebase_merged")
            for value in (None, -1, 2.0, True, "2")
        ),
    ],
    ids=str,
)
def test_port_turns_need_sound_counters(study: Study, change: dict[str, object]) -> None:
    folder, events = ported(study, 2)
    leg = next(e for e in events if "stale_port_attempted" in e.payload)
    for null in (False, True):
        leg.payload.update(change)
        if not null:  # First without the field, then with null in it.
            for key in [key for key, value in change.items() if value is None]:
                del leg.payload[key]
        write_events(folder, events)
        report = analyze(study.root, PLAN)
        for name in ("usd", "tokens"):
            assert axis(report, name).exclusions == {ORDER: 1}
        assert axis(report, "wall_s").usable_pairs == 1


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("lost completion", ORDER),
        ("another episode's counters", ORDER),
        ("no session turn", ORDER),
        ("tool after port", ORDER),
        ("after start", AFTER),
        ("after screen", AFTER),
    ],
)
def test_port_turns_out_of_place_hide_cost(study: Study, case: str, reason: str) -> None:
    session = case != "no session turn"
    folder, events = ported(study, session=session, number=int(session))
    port = port_turn(events)
    leg = next(i for i, e in enumerate(events) if "stale_port_attempted" in e.payload)
    if case == "lost completion":
        del events[leg]
    elif case == "another episode's counters":
        own, other = events[leg].payload, events[leg + 1].payload
        for key in [key for key in own if key.startswith("stale_")]:
            other[key] = own.pop(key)
    elif case == "tool after port":
        bound = {key: events[port].payload[key] for key in ("rollout_id", "problem_id")}
        tool = dict(kind=EventKind.TOOL_EXEC, payload=bound | dict(event="tool.exec", tool="run"))
        events.insert(port + 1, events[port].model_copy(update=tool))
    elif case.startswith("after"):
        if case == "after screen":
            events[port + 1].payload.update(
                event="witness.screen", node="w1", vm_wall_ms=1.0, passed=True, reference=None
            )
        events[port : port + 2] = [events[port + 1], events[port]]
    write_events(folder, events)
    report = analyze(study.root, PLAN)
    for name in ("usd", "tokens"):
        assert axis(report, name).exclusions == {reason: 1}
    assert axis(report, "wall_s").usable_pairs == 1


@pytest.mark.parametrize(
    "case",
    ["before the port", "during refinement", "during refinement, port failed", "the port itself"],
)
def test_a_failed_call_hides_cost_with_a_port_too(study: Study, case: str) -> None:
    """The failed call has a number but no event, and no record gives its price."""
    if case == "the port itself":
        folder, events = ported(study, 0, failed=True)
        for event in events:
            for leg in [event.payload, *event.payload.get("summary", {}).get("legs", [])]:
                if str(leg.get("leg_id")).endswith("-000001"):
                    leg["stop_reason"] = "llm_error"
            if "stale_port_attempted" in event.payload:
                event.payload["stale_port_attempted"] = 1
        write_events(folder, events)
        path = folder / "status.json"
        status = json.loads(path.read_text()) | dict(summary=events[-1].payload["summary"])
        path.write_text(json.dumps(status))
    else:
        # After a saved refinement the attempt says "submitted", so only the numbers show it.
        failure = dict(run_status="llm_error") if case == "before the port" else {}
        # If the port gives no patch, no attempt stores a total either.
        ported(study, failed="port failed" in case, number=2, metadata=dict(turns="3") | failure)
    report = analyze(study.root, PLAN)
    assert {a.axis for a in report.axes if a.exclusions} == {"usd", "tokens"}
    failed = "X: a model call failed and its price is not recorded"
    assert axis(report).exclusions == {failed if case == "the port itself" else LOST: 1}


@pytest.mark.parametrize(("source", "usd"), [("free", 1.0), ("provider", 0.0)])
def test_turn_price_must_fit_its_source(study: Study, source: str, usd: float) -> None:
    study.run("x", 0, [Try(usd=usd, source=source), Try(score=80)])
    study.run("y", 0, hit_at(2))
    reason = "X: a model turn contradicts itself about its price"
    assert axis(analyze(study.root, PLAN)).exclusions == {reason: 1}


def test_screen_order_within_its_episode(study: Study) -> None:
    folder = study.run("x", 0, hit_at(1))
    study.run("y", 0, hit_at(2))
    first, turn, start, verdict, *rest = read_events(folder)
    bound = {key: verdict.payload[key] for key in ("attempt_id", "rollout_id", "problem_id")}
    screen = start.model_copy(update=dict(payload=ANSWERED | bound))
    for sequence, reason in (
        ([turn, start, screen], None),
        ([turn, screen, start], "X: a screen precedes the start of its own verification"),
        ([screen, turn, start], AFTER),
    ):
        write_events(folder, [first, *sequence, verdict, *rest])
        wanted = {} if reason is None else {reason: 1}
        assert axis(analyze(study.root, PLAN), "witness_calls").exclusions == wanted


REFERENCE = "X: a screen conflicts with the publication evidence for its reference"


def two_scores(study: Study) -> dict[str, SwarmEvent]:
    """X scores 90 and then 80. The second screen had to beat the first score."""
    folder = study.run("x", 0, [Try(score=90), Try(score=80)])
    study.run("y", 0, hit_at(3))
    names = [
        "start",
        "turn0",
        "begin0",
        "verdict0",
        "turn1",
        "begin1",
        "verdict1",
        "leg0",
        "leg1",
        "end",
    ]
    parts = dict(zip(names, read_events(folder), strict=True))
    for i, reference in enumerate((100.0, 90.0)):
        begun = parts[f"begin{i}"]
        data = ANSWERED | begun.payload | dict(event="witness.screen", reference=reference)
        parts[f"screen{i}"] = begun.model_copy(update=dict(payload=data))
    return parts


def play(study: Study, parts: dict[str, SwarmEvent], order: str) -> dict[str, dict[str, int]]:
    """Write these events of X, one second apart, and return the exclusions of each axis."""
    names = order.split()
    events = [
        parts[name].model_copy(update=dict(ts_ms=NOON + 1000 * i)) for i, name in enumerate(names)
    ]
    write_events(study.root / "pool-x-latency-0", events)
    report = analyze(study.root, PLAN)
    assert not report.x.unusable
    return {a.axis: a.exclusions for a in report.axes if a.exclusions}


def at(event: SwarmEvent, /, **change: Any) -> SwarmEvent:
    return event.model_copy(update=dict(payload=event.payload | change))


HEALTHY = "start turn0 turn1 screen0 verdict0 screen1 verdict1 end"


def test_screen_follows_the_publication_it_refers_to(study: Study) -> None:
    parts = two_scores(study)
    assert play(study, parts, HEALTHY) == {}
    # The score was published before its verdict was queued, so the screen may come first.
    assert play(study, parts, "start turn0 turn1 screen0 screen1 verdict0 verdict1 end") == {}
    # But not before the source's own screen, which came before its publication.
    order = "start turn0 turn1 screen1 screen0 verdict0 verdict1 end"
    assert play(study, parts, order) == {"witness_calls": {REFERENCE: 1}}
    # A reference may be out of date by the time its screen is recorded.
    old = parts | dict(screen1=at(parts["screen1"], reference=100.0))
    assert play(study, old, HEALTHY) == play(study, old, order) == {}
    # An older record without the field shows nothing.
    assert play(study, parts | dict(screen1=at(parts["screen1"], reference=None)), order) == {}
    # No publication ever had this score.
    wrong = parts | dict(screen1=at(parts["screen1"], reference=85.0))
    assert play(study, wrong, HEALTHY) == {"witness_calls": {REFERENCE: 1}}
    # The ledger has the second attempt after the first, so the first cannot have known its score.
    early = parts | dict(screen0=at(parts["screen0"], reference=80.0))
    early |= dict(screen1=at(parts["screen1"], reference=100.0))
    assert play(study, early, order) == {"witness_calls": {REFERENCE: 1}}


def test_screen_is_not_stamped_before_the_receipt_it_refers_to(study: Study) -> None:
    parts = two_scores(study)
    folder = study.root / "pool-x-latency-0"
    ids = [parts[f"verdict{i}"].payload["receipt_id"] for i in (0, 1)]
    receipts = {r.receipt_id: r for r in LedgerStore(folder / "ledger").list_receipts()}
    # The second screen is stamped 4,000 ms after noon. Whole milliseconds are compared.
    order = "start turn0 turn1 screen0 screen1 verdict0 verdict1 end"
    for late, excluded in ((4000.7, False), (4001.0, True)):
        moment = datetime.fromtimestamp((NOON + late) / 1000, UTC)
        # verified_at is not part of the identifier, so the receipt keeps its own.
        swap_receipt(folder, ids[0], receipts[ids[0]].model_copy(update={"verified_at": moment}))
        wanted = {"witness_calls": {REFERENCE: 1}} if excluded else {}
        assert play(study, parts, order) == wanted


@pytest.mark.parametrize(
    ("first", "second", "third", "excluded"),
    [(1, 3, 2, False), (3, 1, 2, False), (2, 3, 1, True)],
)
def test_any_attempt_with_the_score_is_enough(
    study: Study, first: int, second: int, third: int, excluded: bool
) -> None:
    folder = study.run("x", 0, [Try(score=90), Try(score=90), Try(score=80)])
    study.run("y", 0, hit_at(3))
    events = read_events(folder)
    # Each screen has its place in the order. The third one had to beat a score of 90.
    screens: dict[int, SwarmEvent] = {}
    for i, (place, reference) in enumerate(((first, 100.0), (second, 100.0), (third, 90.0))):
        data = ANSWERED | events[2 + 3 * i].payload
        data |= dict(event="witness.screen", reference=reference)
        screens[place] = events[2 + 3 * i].model_copy(update=dict(payload=data))
    turns, verdicts = [events[i] for i in (1, 4, 7)], [events[i] for i in (3, 6, 9)]
    order = [events[0], *turns, *(screens[i] for i in (1, 2, 3)), *verdicts, *events[10:]]
    write_events(folder, [e.model_copy(update=dict(ts_ms=NOON + i)) for i, e in enumerate(order)])
    lost = {a.axis: a.exclusions for a in analyze(study.root, PLAN).axes if a.exclusions}
    assert lost == ({"witness_calls": {REFERENCE: 1}} if excluded else {})


@pytest.mark.parametrize(
    ("order", "reason", "calls"),
    [
        ("start turn0 turn1 begin0 begin1 screen1 screen0 saved verdict1", "", 3),
        # The screen slipped past the event that reports what it saved.
        ("start turn0 turn1 begin0 begin1 screen1 saved verdict1 screen0", "saved", None),
        # The screen and its start were lost.
        ("start turn0 turn1 begin1 screen1 saved verdict1", "saved", None),
        # A quorum may be lost without any screen, so that reason shows nothing.
        ("start turn0 turn1 begin1 screen1 lost verdict1", "", 2),
        ("start turn0 turn1 begin0 begin1 screen1 silent saved verdict1", "saved", None),
    ],
)
def test_saved_verification_follows_its_screen(
    study: Study, order: str, reason: str, calls: int | None
) -> None:
    folder = study.run("x", 0, [Try(), Try(score=80)])
    study.run("y", 0, hit_at(4))
    names = ["start", "turn0", "turn1", "begin1", "verdict1", "leg0", "leg1", "end"]
    parts = dict(zip(names, read_events(folder), strict=True))
    # The first episode was rejected by its screen, so the ledger has nothing from it.
    final = json.loads(json.dumps(parts["end"].payload["summary"]))
    final["legs"][0]["stop_reason"] = "screen_rejected"
    parts |= dict(end=at(parts["end"], summary=final))
    parts |= dict(leg0=at(parts["leg0"], stop_reason="screen_rejected"))
    path = folder / "status.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | dict(summary=final)))
    rollout = parts["turn0"].payload["rollout_id"]
    data = parts["begin1"].payload | dict(rollout_id=rollout, attempt_id="e" * 64)
    begun = parts["turn0"].model_copy(update=dict(kind=EventKind.METRIC_SAMPLE, payload=data))
    saved = dict(event="witness.saved", reason="screen_below_promotion_bar", replicate=1)
    parts |= dict(
        begin0=begun,
        screen0=at(begun, **ANSWERED | dict(metric=100.0, escalated=False)),
        silent=at(begun, **SILENT),
        screen1=at(parts["begin1"], **ANSWERED),
        saved=at(begun, **saved),
        lost=at(begun, **saved | dict(reason="quorum_lost", replicate=2)),
    )
    lost = play(study, parts, f"{order} leg0 leg1 end")
    wanted = {"X: a saved verification has no earlier screen": 1}
    assert lost == ({"witness_calls": wanted} if reason else {})
    assert axis(analyze(study.root, PLAN), "witness_calls").pairs[0].end_x == calls


@pytest.mark.parametrize("field", ["rollout_id", "attempt_id"])
def test_saved_verification_with_a_malformed_id_has_no_screen(study: Study, field: str) -> None:
    parts = two_scores(study)
    saved = dict(event="witness.saved", reason="screen_below_promotion_bar")
    parts["saved"] = at(parts["begin1"], **saved | {field: []})
    order = "start turn0 turn1 screen0 verdict0 screen1 saved verdict1 end"
    reason = "X: a saved verification has no earlier screen"
    assert play(study, parts, order) == {"witness_calls": {reason: 1}}


def test_optional_event_with_a_malformed_rollout_shows_no_slot(study: Study) -> None:
    parts = two_scores(study)
    odd = at(parts["begin1"], event="witness.admission", rollout_id=[])
    parts["odd"] = odd.model_copy(update=dict(agent_id=f"slot-00-{GENERATION}-000001"))
    order = "start odd turn0 turn1 screen0 verdict0 screen1 verdict1 end"
    assert play(study, parts, order) == {}


@pytest.mark.parametrize("queued", [False, True])
def test_episodes_of_one_slot_do_not_overlap(study: Study, queued: bool) -> None:
    parts = two_scores(study)
    parts["screen1"] = at(parts["screen1"], reference=100.0)
    for name, event in parts.items():
        if name[-1].isdigit() and "leg" not in name:
            agent = f"slot-00-{GENERATION}-00000{name[-1]}"
            parts[name] = event.model_copy(update=dict(agent_id=agent))
    path = study.root / "pool-x-latency-0" / "status.json"
    status = json.loads(path.read_text())
    path.write_text(json.dumps(status | (dict(pending_verifies=0) if queued else {})))
    assert play(study, parts, "start turn0 screen0 verdict0 turn1 screen1 verdict1 end") == {}
    reason = {"X: episodes of one worker slot overlap": 1}
    # The slot moves on once the verification is queued, but never before its last turn.
    lost = play(study, parts, "start turn0 turn1 screen0 verdict0 screen1 verdict1 end")
    everything = {name: reason for name in ("usd", "tokens", "witness_calls", "wall_s")}
    assert lost == ({} if queued else everything)
    lost = play(study, parts, "start turn1 turn0 screen0 verdict0 screen1 verdict1 end")
    assert lost == ({name: reason for name in ("usd", "tokens")} if queued else everything)


def test_screen_is_not_stamped_before_its_attempt(study: Study) -> None:
    parts = two_scores(study)
    parts["screen1"] = at(parts["screen1"], reference=100.0)
    names = HEALTHY.split()
    # Attempts were created at midnight. Verdicts and turns are later, only the screen is not.
    midnight = NOON - 12 * 3600 * 1000
    for stamp, excluded in ((midnight, False), (midnight - 1, True)):
        events = [parts[n].model_copy(update=dict(ts_ms=midnight - 1)) for n in names[:3]]
        events += [parts[n].model_copy(update=dict(ts_ms=stamp)) for n in names[3:4]]
        events += [parts[n].model_copy(update=dict(ts_ms=NOON)) for n in names[4:]]
        write_events(study.root / "pool-x-latency-0", events)
        lost = {a.axis: a.exclusions for a in analyze(study.root, PLAN).axes if a.exclusions}
        reason = {"X: a screen is stamped before its attempt was created": 1}
        assert lost == ({"witness_calls": reason} if excluded else {})


LATE = "X: a frontier update precedes the verdict that caused it"


@pytest.mark.parametrize(
    ("order", "hidden"),
    [
        ("start turn0 start0 turn1 start1 verdict0 update verdict1 update", ""),
        # No update at all, or one that was lost, is no conflict.
        ("start turn0 start0 turn1 start1 verdict0 verdict1 update", ""),
        ("start turn0 start0 update verdict0 turn1 start1 verdict1", "wall_s witness_calls"),
        ("start turn0 start0 verdict0 update update turn1 start1 verdict1", "wall_s witness_calls"),
        # The other episode spent money between this one's last event and its late verdict.
        (
            "start turn0 start0 turn1 start1 update verdict0 verdict1",
            "usd tokens wall_s witness_calls",
        ),
    ],
)
def test_frontier_update_follows_its_verdict(study: Study, order: str, hidden: str) -> None:
    folder, events = overlapping(study)
    names = ["start", "turn0", "start0", "turn1", "start1", "verdict0", "verdict1"]
    parts = dict(zip(names, events, strict=False))
    data = dict(event="frontier.update", problem_id="latency", step=1)
    bare = dict(kind=EventKind.FRONTIER_UPDATE, payload=data, vm_id=None, model_id=None)
    parts["update"] = events[0].model_copy(update=bare)
    now = dict(ts_ms=events[-1].ts_ms)
    sequence = [parts[name].model_copy(update=now) for name in order.split()[1:]]
    write_events(folder, [events[0], *sequence, *events[7:]])
    report = analyze(study.root, PLAN)
    assert {a.axis for a in report.axes if a.exclusions} == set(hidden.split())
    for name in hidden.split():
        assert axis(report, name).exclusions == {LATE: 1}


@pytest.mark.parametrize(
    ("later", "kind"),
    [
        ("vm.session", EventKind.VM_LIFECYCLE),
        ("tool.exec", EventKind.TOOL_EXEC),
        ("referee.verdict", EventKind.METRIC_SAMPLE),
    ],
)
@pytest.mark.parametrize("started", [True, False])
def test_screen_follows_its_own_research(
    study: Study, later: str, kind: EventKind, started: bool
) -> None:
    folder = study.run("x", 0, hit_at(1))
    study.run("y", 0, hit_at(2))
    first, turn, start, verdict, *rest = read_events(folder)
    bound = {key: verdict.payload[key] for key in ("attempt_id", "rollout_id", "problem_id")}
    screen = start.model_copy(update=dict(payload=ANSWERED | bound))
    data = {key: bound[key] for key in ("rollout_id", "problem_id")}
    data |= dict(event=later, phase="deleted")
    research = turn.model_copy(update=dict(kind=kind, payload=data, ts_ms=start.ts_ms))
    begun = [start] if started else []
    write_events(folder, [first, turn, research, *begun, screen, verdict, *rest])
    lost = {a.axis for a in analyze(study.root, PLAN).axes if a.exclusions}
    referee = later == "referee.verdict"
    assert lost == ({"usd", "tokens"} if referee else set())
    write_events(folder, [first, turn, *begun, screen, research, verdict, *rest])
    report = analyze(study.root, PLAN)
    reason = "X: a screen precedes the end of its own research"
    assert axis(report, "witness_calls").exclusions == {reason: 1}
    assert axis(report).usable_pairs == (0 if referee else 1)
    assert axis(report, "wall_s").usable_pairs == 1


def test_writer_clock_cannot_go_back(study: Study) -> None:
    folder = study.run("x", 0, hit_at(1))
    study.run("y", 0, hit_at(2))
    events = [e.model_copy(update=dict(tick=i)) for i, e in enumerate(read_events(folder))]
    write_events(folder, events)
    assert not any(a.exclusions for a in analyze(study.root, PLAN).axes)
    events[2] = events[2].model_copy(update=dict(tick=0))
    write_events(folder, events)
    reason = "X: events are out of their recorded order"
    assert all(a.exclusions == {reason: 1} for a in analyze(study.root, PLAN).axes)


def test_repeated_screen_hides_only_the_call_count(study: Study) -> None:
    folder = study.run("x", 0, hit_at(1))
    study.run("y", 0, hit_at(2))
    verdict = next(e for e in read_events(folder) if e.kind is EventKind.ORACLE_VERDICT)
    screen = dict(ANSWERED)
    screen |= {key: verdict.payload[key] for key in ("attempt_id", "rollout_id")}
    for reasons in ({}, {"X: a screen was recorded twice": 1}):
        rewrite(folder, insert=("metric.sample", screen))
        report = analyze(study.root, PLAN)
        assert axis(report, "witness_calls").exclusions == reasons
        assert axis(report).usable_pairs == axis(report, "wall_s").usable_pairs == 1


def test_referee_stop_is_seen_without_its_event(study: Study) -> None:
    study.run("x", 0, [Try(score=80, metadata=dict(referee_stopped="true"))])
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert report.x.referee_stopped_episodes == 1
    assert {a.axis for a in report.axes if a.exclusions} == {"usd", "tokens"}


def test_screens_count_as_calls_when_a_witness_answered(study: Study) -> None:
    folder = study.run("x", 0, hit_at(1))
    study.run("y", 0, hit_at(2))
    verdict = next(e for e in read_events(folder) if e.kind is EventKind.ORACLE_VERDICT)
    rejected = SILENT | dict(attempt_id="s")
    rejected["rollout_id"] = f"{folder.name}-{GENERATION}-000001"
    rewrite(folder, insert=("metric.sample", rejected))
    # The runner screens every attempt or none, so the verified attempt lacks its screen.
    report = analyze(study.root, PLAN)
    assert axis(report, "witness_calls").exclusions == {"X: a screen was not recorded": 1}
    passed = ANSWERED | dict(attempt_id=verdict.payload["attempt_id"])
    passed["rollout_id"] = verdict.payload["rollout_id"]
    rewrite(folder, insert=("metric.sample", passed))
    assert axis(analyze(study.root, PLAN), "witness_calls").pairs[0].cost_x == 2


def read_events(folder: Path) -> list[SwarmEvent]:
    with TelemetryStore(folder / "telemetry.sqlite") as db:
        return list(db.iter_events(folder.name))


def write_events(folder: Path, events: Sequence[SwarmEvent]) -> None:
    """Replace the events through the real store, with new numbers and valid digests."""
    path = folder / "telemetry.sqlite"
    path.unlink()
    with TelemetryStore(path) as db:
        for e in events:
            db.append(
                e.run_id,
                kind=e.kind,
                tick=e.tick,
                ts_ms=e.ts_ms,
                payload=e.payload,
                vm_id=e.vm_id,
                model_id=e.model_id,
                agent_id=e.agent_id,
            )


def rewrite(
    folder: Path,
    *,
    insert: tuple[str, dict[str, Any]] | None = None,
    drop: str = "",
    change: Callable[[dict[str, Any]], object] | None = None,
) -> None:
    events = [e for e in read_events(folder) if e.payload["event"] != drop]
    for event in events:
        if change:
            change(event.payload)
    if insert:
        first = f"{folder.name}-{GENERATION}-000000"
        data = dict(rollout_id=first, problem_id="latency") | insert[1]
        extra = dict(kind=EventKind(insert[0]), payload=data, vm_id=f"{data['rollout_id']}-vm")
        # Where the runner would write it: after the episode's other events, before its verdict.
        at = max(
            i
            for i, e in enumerate(events)
            if e.payload.get("rollout_id") == data["rollout_id"]
            and e.kind is not EventKind.ORACLE_VERDICT
        )
        events.insert(at + 1, events[at].model_copy(update=extra | dict(model_id=MODEL)))
    write_events(folder, events)


def edit_events(folder: Path, change: Callable[[dict[str, Any]], object], name: str) -> None:
    rewrite(folder, change=lambda p: change(p) if p["event"] == name else None)


# ---------------------------------------------------------------------------
# Refusals and unusable runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("launch", "message"),
    [
        (dict(problem_digest="b" * 64), "digests differ"),
        (dict(problem_digest=None), "no valid problem digest"),
        (dict(pack_lock_sha256="b" * 64), "lock digests differ"),
        (dict(pack_lock_sha256="short"), "invalid pack lock"),
        (dict(budget=49.0), "different budgets"),
        (dict(budget=10**400), "invalid seed or budget"),
        (dict(seed=1.0), "invalid seed or budget"),
        (dict(seed=1), "same arm, problem and seed"),
        (dict(run_id="pool-other"), "run id is duplicated"),
        (dict(pack_digest="b" * 64), "unexpected fields"),
    ],
)
def test_launch_refusals(study: Study, launch: dict[str, Any], message: str) -> None:
    study.run("x", 0, hit_at(2))
    study.run("x", 1, hit_at(2))
    study.run("y", 0, hit_at(2), launch=launch if "seed" not in launch else None)
    if "seed" in launch:
        study.run("x", 2, hit_at(2), launch=launch)
    with pytest.raises(ComparisonRefused, match=message):
        analyze(study.root, PLAN)


@pytest.mark.parametrize(
    "end",
    [
        None,
        {},
        dict(observation_digest="short"),
        dict(failure=1),
        dict(failure="x", observation_digest=BLANK),
    ],
)
def test_launch_record_must_end_with_an_outcome(study: Study, end: dict[str, Any] | None) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    path = study.root / "attempts" / f"{folder.name}.jsonl"
    start = path.read_text().splitlines()[0]
    path.write_text(f"{start}\n{start if end is None else json.dumps(end)}\n")
    with pytest.raises(ComparisonRefused, match="does not end with an outcome"):
        analyze(study.root, PLAN)


@pytest.mark.parametrize("tail", ["", '{"failure": "fleet exited 1"}\n'])
def test_failed_launch_is_counted(study: Study, tail: str) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    path = study.root / "attempts" / f"{folder.name}.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n" + tail)
    reason = "launch record reports a failure or was never closed"
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


@pytest.mark.parametrize("source", ["telemetry", "status"])
def test_real_budget_cap_must_match_the_launch(study: Study, source: str) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    if source == "telemetry":
        edit_events(folder, lambda e: e.update(max_budget_usd=1.0), "run.lifecycle")
    else:
        path = folder / "status.json"
        status = json.loads(path.read_text())
        status["budget"]["cap_usd"] = 1.0
        path.write_text(json.dumps(status))
    with pytest.raises(ComparisonRefused, match="real budget cap"):
        analyze(study.root, PLAN)


def test_locks_are_reported_per_problem(study: Study) -> None:
    for name, launch in (("locked", dict(pack_lock_sha256=BLANK)), ("open", None)):
        for arm in "xy":
            study.run(arm, 0, hit_at(2), problem=spec(name), launch=launch)
    report = analyze(study.root, replace(PLAN, targets={"locked": 80.0, "open": 80.0}))
    notices = [n for n in report.notices if "lock digest" in n]
    assert len(notices) == 1 and "recorded for open." in notices[0]
    assert any("cannot prove" in n and "one study" in n for n in report.notices)


def test_ledger_with_another_problem_is_refused(study: Study) -> None:
    x, y = study.run("x", 0, hit_at(2)), study.run("y", 0, hit_at(2))
    other = Study(study.root.parent / "other")
    source = other.run("y", 0, hit_at(2), problem=spec(baseline=99.0))
    assert source.name == y.name and x.exists()
    shutil.rmtree(y)
    shutil.copytree(source, y)
    with pytest.raises(ComparisonRefused, match="another problem than its launch"):
        analyze(study.root, PLAN)


def test_reused_evidence_is_refused(study: Study) -> None:
    study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    source, target = study.root / "pool-x-latency-0", study.root / "pool-y-latency-0"
    shutil.rmtree(target / "ledger")
    shutil.copytree(source / "ledger", target / "ledger")
    with pytest.raises(ComparisonRefused, match="used twice"):
        analyze(study.root, PLAN)


def test_attempt_with_two_verdicts_is_refused(study: Study) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    with TelemetryStore(folder / "telemetry.sqlite") as db:
        verdict = next(e for e in db.iter_events(folder.name) if e.kind == "oracle.verdict")
    rewrite(folder, insert=("oracle.verdict", dict(verdict.payload)))
    with pytest.raises(ComparisonRefused, match="two verdicts"):
        analyze(study.root, PLAN)


def _wal(folder: Path) -> None:
    (folder / "telemetry.sqlite-wal").write_bytes(b"")


def _tamper(folder: Path) -> None:
    with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db, db:
        db.execute(
            "UPDATE events SET event_json=replace(event_json, '\"cost_usd\":1', '\"cost_usd\":0')"
        )


def _gap(folder: Path) -> None:
    with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db, db:
        db.execute("DELETE FROM events WHERE seq=2")


def _repeat(old: str, new: str) -> Callable[[Path], None]:
    """Repeat a key of the second event. The last value wins, so its digest still matches."""

    def change(folder: Path) -> None:
        with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db, db:
            ((body,),) = db.execute("SELECT event_json FROM events WHERE seq=2").fetchall()
            assert old in body
            changed = body.replace(old, new + old, 1)
            SwarmEvent.model_validate_json(changed)  # A lenient parser accepts it.
            db.execute("UPDATE events SET event_json=? WHERE seq=2", (changed,))

    return change


def _before_start(folder: Path) -> None:
    """A sample from before the start, stamped a minute after it."""
    first, *rest = read_events(folder)
    late = dict(ts_ms=first.ts_ms + 60_000, kind=EventKind.METRIC_SAMPLE)
    sample = first.model_copy(update=late | dict(payload=dict(event="metric.sample", value=1.0)))
    write_events(folder, [sample, first, *rest])


def _directory(folder: Path) -> None:
    path = folder / "telemetry.sqlite"
    path.unlink()
    path.mkdir()


def _unfinished(folder: Path) -> None:
    rewrite(folder, drop="run.lifecycle")


def _no_verdict(folder: Path) -> None:
    rewrite(folder, drop="oracle.verdict")


def _gone(folder: Path) -> None:
    shutil.rmtree(folder)


def _ledger_sql(sql: str) -> Callable[[Path], None]:
    def change(folder: Path) -> None:
        with closing(sqlite3.connect(folder / "ledger/ledger.sqlite3")) as db, db:
            db.executescript(sql)

    return change


def _empty_ledger(folder: Path) -> None:
    """An empty database beside the old file layout, which must never be read instead."""
    source = folder / "ledger/ledger.sqlite3"
    with closing(sqlite3.connect(source)) as db:
        rows = db.execute("SELECT kind, id, body FROM records").fetchall()
    for kind, key, body in rows:
        (folder / "ledger" / kind).mkdir(exist_ok=True)
        (folder / "ledger" / kind / f"{key}.json").write_bytes(body)
    source.write_bytes(b"")


def _foreign(key: str, value: str) -> Callable[[Path], None]:
    return lambda folder: edit_events(folder, lambda e: e.update({key: value}), "llm.turn")


TABLES = "ledger.sqlite3 does not have the expected tables"
FOREIGN = "telemetry event belongs to another run, episode or problem"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (_gone, "no ledger.sqlite3"),
        (_wal, "telemetry.sqlite was not closed cleanly"),
        (_tamper, "telemetry.sqlite is unreadable or fails its own checks"),
        (_repeat('"seq":2', '"seq":2,'), "telemetry.sqlite is unreadable or fails its own checks"),
        (_repeat('"seq":2', '"seq":9,'), "telemetry.sqlite is unreadable or fails its own checks"),
        (
            _repeat('"cost_usd":', '"cost_usd":0.5,'),
            "telemetry.sqlite is unreadable or fails its own checks",
        ),
        (_before_start, "telemetry has an event from before the run started"),
        (_directory, "telemetry.sqlite is not a regular file"),
        (_gap, "telemetry has missing events"),
        (_unfinished, "telemetry does not show one start and one finish"),
        (_no_verdict, "telemetry and ledger describe different attempts"),
        (_foreign("problem_id", "other"), FOREIGN),
        (_foreign("rollout_id", "other-0123abcd-000000"), FOREIGN),
        (_empty_ledger, TABLES),
        (_ledger_sql("ALTER TABLE batches ADD COLUMN x TEXT"), TABLES),
        (
            _ledger_sql("ALTER TABLE records RENAME TO r; CREATE VIEW records AS SELECT * FROM r;"),
            TABLES,
        ),
        (
            _ledger_sql("UPDATE batches SET decision=x'00'"),
            "ledger.sqlite3 has a value of the wrong type",
        ),
        (
            _ledger_sql("UPDATE batches SET problem_id='other'"),
            "ledger publication belongs to another problem",
        ),
        (
            _ledger_sql("UPDATE meta SET value='9' WHERE key='schema'"),
            "ledger has an unsupported schema",
        ),
        (
            _ledger_sql(
                "UPDATE records SET body=CAST(replace(CAST(body AS TEXT), '80.0', '10.0') AS BLOB) "
                "WHERE kind='receipts'"
            ),
            "ledger record does not match its identifier",
        ),
    ],
)
def test_unusable_run_is_counted_not_dropped(
    study: Study, damage: Callable[[Path], object], reason: str
) -> None:
    many(study, lambda _: hit_at(2), lambda _: hit_at(8), pairs=MIN_PAIRS + 1)
    damage(study.root / "pool-x-latency-3")
    report = analyze(study.root, PLAN)
    assert report.x.unusable == {reason: 1} and report.x.launched == MIN_PAIRS + 1
    assert axis(report).exclusions == {f"X: {reason}": 1}
    # The lost pair counts as the worst case for X, which widens the interval downwards.
    c = compared(report)
    assert report.verdict == "x_better" and c.ci_low is not None and c.ci_high is not None
    assert near(c.estimate, 0.6) and c.ci_low < 0.45 and c.ci_high < 0.75
    assert reason in render_markdown(report)


def swap_attempts(folder: Path, events: Sequence[str]) -> None:
    """Exchange everything that two episodes' events say about their attempts."""
    verdicts = [e.payload for e in read_events(folder) if e.kind is EventKind.ORACLE_VERDICT]
    other = {verdicts[0]["attempt_id"]: verdicts[1], verdicts[1]["attempt_id"]: verdicts[0]}

    def change(payload: dict[str, Any]) -> None:
        if payload["event"] in events:
            source = other[payload["attempt_id"]]
            payload |= {k: source[k] for k in payload if k in source and k not in KEPT}

    rewrite(folder, change=change)


KEPT = ("event", "rollout_id", "problem_id")
MADE = "final legs and verdicts disagree on which episode made an attempt"
TIED = "events disagree on which episode an attempt belongs to"


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        (("oracle.started", "oracle.verdict"), MADE),
        (("oracle.verdict",), TIED),
        (("oracle.started",), TIED),
    ],
)
def test_result_moved_to_another_episode(study: Study, events: Sequence[str], reason: str) -> None:
    tries = [Try(score=99), Try(score=80)]
    folder = study.run("x", 0, tries)
    study.run("y", 0, tries)
    assert axis(analyze(study.root, PLAN)).pairs[0].cost_x == 2
    swap_attempts(folder, events)
    report = analyze(study.root, PLAN)
    assert report.x.unusable == {reason: 1}
    assert all(a.usable_pairs == 0 for a in report.axes)


@pytest.mark.parametrize("case", ["one episode, two attempts", "one attempt, two episodes"])
def test_start_event_must_agree(study: Study, case: str) -> None:
    folder = study.run("x", 0, [Try(score=80), Try()])
    study.run("y", 0, hit_at(2))
    verdict = next(e for e in read_events(folder) if e.kind is EventKind.ORACLE_VERDICT)
    start: dict[str, Any] = dict(event="oracle.started", attempt_id="unknown")
    if case == "one attempt, two episodes":
        # The second episode submitted nothing, yet claims the first one's attempt.
        start["attempt_id"] = verdict.payload["attempt_id"]
        start["rollout_id"] = f"{folder.name}-{GENERATION}-000001"
    rewrite(folder, insert=("metric.sample", start))
    assert analyze(study.root, PLAN).x.unusable == {TIED: 1}


def test_second_verdict_for_one_episode(study: Study) -> None:
    folder = study.run("x", 0, [Try(score=99), Try(score=80)])
    study.run("y", 0, hit_at(2))
    first = f"{folder.name}-{GENERATION}-000000"
    events = read_events(folder)
    for index, e in enumerate(events):
        if e.kind is EventKind.ORACLE_VERDICT:
            data = e.payload | dict(rollout_id=first)
            events[index] = e.model_copy(update=dict(payload=data, vm_id=f"{first}-vm"))
    write_events(folder, events)
    assert analyze(study.root, PLAN).x.unusable == {"an episode has two verdicts": 1}


def _swap_legs(summary: dict[str, Any]) -> None:
    one, two = summary["legs"]
    one["attempt_id"], two["attempt_id"] = two["attempt_id"], one["attempt_id"]


def _other_process(summary: dict[str, Any]) -> None:
    summary["legs"][1]["leg_id"] = summary["legs"][1]["leg_id"].replace(GENERATION, "f" * 8)


@pytest.mark.parametrize(
    ("change", "where", "reason"),
    [
        (_swap_legs, "summary", MADE),
        (_swap_legs, "status", "status.json contradicts the final summary"),
        (_other_process, "summary", "final summary and telemetry disagree about episodes"),
    ],
)
def test_legs_must_name_the_same_attempts(
    study: Study, change: Callable[[dict[str, Any]], None], where: str, reason: str
) -> None:
    folder = study.run("x", 0, [Try(score=99), Try(score=80)])
    study.run("y", 0, hit_at(2))
    if where == "summary":
        edit_events(
            folder, lambda e: change(e["summary"]) if "summary" in e else None, "run.lifecycle"
        )
    else:
        path = folder / "status.json"
        status = json.loads(path.read_text())
        change(status["summary"])
        path.write_text(json.dumps(status))
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


def test_an_eventless_episode_of_another_process(study: Study) -> None:
    folder = study.run("x", 0, hit_at(1, 1), legs=["worker_error"])
    study.run("y", 0, hit_at(2))
    edit_events(
        folder,
        lambda e: _other_process(e["summary"]) if "summary" in e else None,
        "run.lifecycle",
    )
    reason = "final summary lists episodes of another run or process"
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


def test_status_of_another_run_and_an_old_status(study: Study) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    path = folder / "status.json"
    status = json.loads(path.read_text())
    # An older snapshot lists fewer legs but contradicts nothing.
    early = json.loads(path.read_text())
    early["summary"]["legs"].pop()
    path.write_text(json.dumps(early))
    report = analyze(study.root, PLAN)
    assert not report.x.unusable
    assert {a.axis for a in report.axes if a.exclusions} == {"usd", "tokens"}
    path.write_text(json.dumps(status | dict(run_id="other")))
    reason = "status.json contradicts the final summary"
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


def _set(name: str, **change: Any) -> Callable[[Path], None]:
    return lambda folder: edit_events(folder, lambda e: e.update(change), name)


def _late_turn(folder: Path) -> None:
    """Put the last episode's turn after its verdict."""
    events = read_events(folder)
    turn = max(i for i, e in enumerate(events) if e.kind is EventKind.LLM_TURN)
    events.insert(turn + 2, events.pop(turn))
    write_events(folder, events)


def _other_model(folder: Path) -> None:
    events = read_events(folder)
    write_events(
        folder,
        [e.model_copy(update=dict(model_id="other")) if e.model_id else e for e in events],
    )


def _mixed_models(folder: Path) -> None:
    events = read_events(folder)
    turn = max(i for i, e in enumerate(events) if e.kind is EventKind.LLM_TURN)
    events[turn] = events[turn].model_copy(update=dict(model_id="other"))
    write_events(folder, events)


def _orphan_receipt(folder: Path) -> None:
    _, (extra,) = Study._evidence(spec(), Try(score=80), "orphan")
    store = LedgerStore(folder / "ledger")
    with transaction(folder / "ledger", write=True) as db:
        store.put_record(db, store.receipt_path(extra.receipt_id), extra, store.encode(extra))


VERDICT = "telemetry and ledger disagree about a verdict or its model"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (_set("oracle.verdict", metric_value=79.0), VERDICT),
        (_set("oracle.verdict", verdict="fail"), VERDICT),
        (_set("oracle.verdict", evidence_level=4), VERDICT),
        (_set("oracle.verdict", security_acceptance=False), VERDICT),
        (_other_model, VERDICT),
        (_mixed_models, "events of one episode name different models or none"),
        (_set("leg.completed", problem_id="other"), "a leg event belongs to another problem"),
        (_late_turn, "an episode goes on after its verdict"),
        (_set("leg.completed", attempt_id="a" * 64), "a leg event contradicts the final legs"),
        (_orphan_receipt, "ledger holds a receipt that no publication lists"),
    ],
)
def test_contradictory_records_exclude_the_run(
    study: Study, damage: Callable[[Path], None], reason: str
) -> None:
    folder = study.run("x", 0, hit_at(2, 2))
    study.run("y", 0, hit_at(2, 2))
    damage(folder)
    assert analyze(study.root, PLAN).x.unusable == {reason: 1}


def test_spend_must_add_up_in_every_episode(study: Study) -> None:
    """Two errors that cancel in the total still hide the dollars."""
    folder = study.run("x", 0, [Try(usd=1.0), Try(usd=2.0), Try(score=80)])
    study.run("y", 0, hit_at(2))

    def even(payload: dict[str, Any]) -> None:
        if not payload["rollout_id"].endswith("2"):
            payload["cost_usd"] = 1.5

    edit_events(folder, even, "llm.turn")
    reason = "X: model turns do not add up to an episode's recorded spend"
    assert axis(analyze(study.root, PLAN)).exclusions == {reason: 1}


def test_missing_partner_is_counted(study: Study) -> None:
    study.run("x", 0, hit_at(2))
    study.run("x", 1, hit_at(2))
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert axis(report).exclusions == {"Y: no launch record for this block": 1}


def test_too_many_exclusions_leave_no_winner(study: Study) -> None:
    many(study, lambda _: hit_at(2), lambda _: hit_at(8), pairs=MIN_PAIRS + 12)
    for seed in range(12):
        shutil.rmtree(study.root / f"pool-x-latency-{seed}")
    report = analyze(study.root, PLAN)
    assert axis(report).usable_pairs == MIN_PAIRS and report.verdict == "inconclusive"


def test_symlinks_and_oversized_input_are_refused(study: Study, tmp_path: Path) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    real = tmp_path / "elsewhere"
    folder.rename(real)
    folder.symlink_to(real)
    assert analyze(study.root, PLAN).x.unusable == {
        "ledger.sqlite3 is unreadable or fails its own checks": 1
    }
    link = tmp_path / "link"
    link.symlink_to(study.root)
    with pytest.raises(ComparisonRefused, match="attempts directory"):
        analyze(link, PLAN)
    (study.root / "attempts" / "big.jsonl").write_text(" " * 70_000)
    with pytest.raises(ComparisonRefused, match="unreadable or invalid"):
        analyze(study.root, PLAN)


def test_database_replaced_by_a_link_to_itself_is_refused(study: Study, tmp_path: Path) -> None:
    folder = study.run("x", 0, hit_at(2))
    path, moved = folder / "telemetry.sqlite", tmp_path / "moved.sqlite"
    relative = path.relative_to(study.root)
    with (
        pytest.raises(anytime_aupc._Unusable, match="not a regular file"),
        anytime_aupc._database(study.root, relative, anytime_aupc._EVENT_TABLES),
    ):
        # The link leads to the same inode, size and time, so only the link itself differs.
        path.rename(moved)
        path.symlink_to(moved)


@pytest.mark.parametrize(
    "limit", ["MAX_ROWS", "MAX_DECODED_BYTES", "MAX_SQL_TICKS", "MAX_DB_BYTES"]
)
def test_database_limits(study: Study, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    study.run("x", 0, hit_at(2, 60))
    study.run("y", 0, hit_at(2, 60))
    monkeypatch.setattr(anytime_aupc, limit, 1)
    report = analyze(study.root, PLAN)
    assert sum(report.x.unusable.values()) == 1 and axis(report).usable_pairs == 0


@pytest.mark.parametrize("raw", ['{"budget": NaN}', '{"budget": Infinity}', "[]", '{"a":1,"a":2}'])
def test_strict_launch_json(study: Study, raw: str) -> None:
    (study.root / "attempts" / "pool-1.jsonl").write_text(raw)
    with pytest.raises(ComparisonRefused, match="unreadable or invalid"):
        analyze(study.root, PLAN)


@pytest.mark.parametrize(
    ("key", "value", "missing"),
    [
        ("prompt_tokens", 2**60, "tokens"),
        ("prompt_tokens", 1.5, "tokens"),
        ("cost_usd", 10**400, "usd"),
        ("cost_usd", -1, "usd"),
        ("cost_usd", "1", "usd"),
    ],
)
def test_hostile_numbers_in_events(study: Study, key: str, value: object, missing: str) -> None:
    folder = study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    edit_events(folder, lambda p: p.update({key: value}), "llm.turn")
    assert missing in {a.axis for a in analyze(study.root, PLAN).axes if a.exclusions}


def test_problem_without_baseline_is_refused(study: Study) -> None:
    problem = spec(baseline=None)
    study.run("x", 0, hit_at(2), problem=problem)
    study.run("y", 0, hit_at(2), problem=problem)
    with pytest.raises(ComparisonRefused, match="no baseline"):
        analyze(study.root, PLAN)


@pytest.mark.parametrize(
    "change",
    [
        dict(arm_y="x"),
        dict(arm_x="<b>"),
        dict(targets={"latency": math.nan}),
        dict(targets=dict[str, float]()),
        dict(min_replicates=0),
        dict(trusted_keys=("zz",)),
        dict(require_signed=True),
        dict(primary_axis="joules"),
        dict(arm_x="absent"),
    ],
)
def test_invalid_plan(study: Study, change: dict[str, Any]) -> None:
    study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    with pytest.raises(ComparisonRefused):
        analyze(study.root, replace(PLAN, **change))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_too_few_pairs_never_name_a_winner(study: Study) -> None:
    many(study, lambda _: hit_at(1), lambda _: hit_at(10), pairs=MIN_PAIRS - 1)
    report = analyze(study.root, PLAN)
    assert report.verdict == "insufficient_data" and compared(report).ci_low is None
    assert near(compared(report).estimate, 0.9)


def test_problems_are_resampled_whole_when_there_are_enough(study: Study) -> None:
    names = [f"p{i:02d}" for i in range(MIN_PAIRS)]
    for name in names:
        for seed in range(2):
            study.run("x", seed, hit_at(2, 5), problem=spec(name))
            study.run("y", seed, hit_at(4, 5), problem=spec(name))
    report = analyze(study.root, replace(PLAN, targets=dict.fromkeys(names, 80.0)))
    assert axis(report).resampled == "problems" and report.verdict == "x_better"
    assert "whole problems were resampled" in report.claim


def savings(groups: Sequence[Sequence[float]]) -> list[PairResult]:
    return [
        PairResult(f"p{i:02d}", seed, None, horizon=1, cost_x=0.0, cost_y=0.0, cost_saving=value)
        for i, group in enumerate(groups)
        for seed, value in enumerate(group)
    ]


def test_whole_problem_interval_matches_an_independent_bootstrap() -> None:
    # Effects differ between problems and are constant within each.
    means = [0.3 + 0.2 * math.sin(i) for i in range(MIN_PAIRS)]
    groups = [[mean] * 5 for mean in means]
    found = _compare("usd", "cost_to_target", savings(groups), PLAN)
    assert found.ci_low is not None and found.ci_high is not None
    # Resampling runs inside each problem would see no spread at all.
    low, high = bootstrap_interval(groups, seed="any")
    assert near(high - low, 0)
    rng, n = random.Random(99), len(means)
    centre = math.fsum(means) / n
    draws = sorted(math.fsum(rng.choice(means) for _ in means) / n for _ in range(20_000))
    stretch = 2.093 / 1.960 * math.sqrt(n / (n - 1))  # Student quantile, 19 degrees of freedom.
    assert abs(found.ci_low - (centre + (draws[500] - centre) * stretch)) < 0.005
    assert abs(found.ci_high - (centre + (draws[19_500] - centre) * stretch)) < 0.005
    assert near(found.conservative_p, min(1.0, 2 * conservative_p([means])))


def test_a_problem_with_few_pairs_blocks_the_verdict(study: Study) -> None:
    many(study, lambda _: hit_at(1), lambda _: hit_at(10))
    study.run("x", 0, hit_at(1), problem=spec("other"))
    study.run("y", 0, hit_at(10), problem=spec("other"))
    report = analyze(study.root, replace(PLAN, targets={"latency": 80.0, "other": 80.0}))
    assert report.verdict == "insufficient_data" and "fewer than 5" in report.reason


def test_interval_is_seeded_and_covers() -> None:
    values = [math.sin(i) / 2 for i in range(MIN_PAIRS)]
    assert bootstrap_interval([values], seed="a") == bootstrap_interval([values], seed="a")
    assert bootstrap_interval([values], seed="a") != bootstrap_interval([values], seed="b")
    assert bootstrap_interval([[0.5] * 20], seed="a") == (0.5, 0.5)
    with pytest.raises(ValueError):
        bootstrap_interval([[0.5]], seed="a")
    # A small fixed-seed version of the table above: the null cell with MIN_PAIRS pairs.
    rng = random.Random(3)

    def saving() -> float:
        x, y = (min(1.0, rng.lognormvariate(math.log(0.6), 0.9)) for _ in range(2))
        return y - x

    hits = 0
    for study_number in range(400):
        group = [saving() for _ in range(MIN_PAIRS)]
        low, high = bootstrap_interval([group], seed=str(study_number), draws=400)
        hits += low <= 0 <= high
    assert 0.92 <= hits / 400 <= 0.98


def test_conservative_p_by_hand() -> None:
    # One value of 1 multiplies each bet by 1.5, 1.75 and 1.95.
    assert near(conservative_p([[1.0]]), 3 / (1.5 + 1.75 + 1.95))
    assert conservative_p([[-1.0]]) == conservative_p([[0.0] * 50]) == 1
    # Groups count equally, so values from the larger group weigh half as much here.
    products = [(1 + bet) * (1 + bet / 2) ** 2 for bet in (0.5, 0.75, 0.95)]
    assert near(conservative_p([[1.0], [1.0, 1.0]]), 3 / math.fsum(products))
    assert 0 <= conservative_p([[1.0] * 5000]) < 1e-300
    for bad in ([[1.1]], [[math.nan]], [[0.5], []]):
        with pytest.raises(ValueError):
            conservative_p(bad)


def test_power_note_matches_the_rule(study: Study) -> None:
    for pairs, needed, below in ((20, 0.26, 0.25), (50, 0.10, 0.09), (200, 0.025, 0.023)):
        assert (
            2 * conservative_p([[needed] * pairs]) <= 0.05 < 2 * conservative_p([[below] * pairs])
        )
    # The same 200 pairs over 20 problems are 20 means, and need as much as 20 pairs do.
    for saving, verdict in ((0.025, "inconclusive"), (0.25, "inconclusive"), (0.26, "x_better")):
        found = _compare("usd", "cost_to_target", savings([[saving] * 10] * 20), PLAN)
        assert found.verdict == verdict
        assert near(found.conservative_p, min(1.0, 2 * conservative_p([[saving] * 20])))
    # Eight pools on one problem, with the largest saving there can be.
    found = _compare("usd", "cost_to_target", savings([[1.0] * 8]), PLAN)
    assert found.verdict == "insufficient_data"
    study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert anytime_aupc.POWER_NOTE in report.notices
    assert "eight pools on one problem can never name a winner" in render_markdown(report)
    words = " ".join((anytime_aupc.__doc__ or "").split())
    for sentence in anytime_aupc.POWER_NOTE.rstrip(".").split(". "):
        assert sentence in words


def test_anytime_is_explained_everywhere(
    study: Study, cli: Callable[..., int], capsys: pytest.CaptureFixture[str]
) -> None:
    """It means performance-cost curves, not a test that may be repeated as data arrive."""
    study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    report = analyze(study.root, PLAN)
    assert anytime_aupc.ANYTIME_NOTE in report.notices
    assert anytime_aupc.ANYTIME_NOTE in render_markdown(report)
    assert cli(study.root, "--help") == 0
    for text in (anytime_aupc.__doc__ or "", capsys.readouterr().out, anytime_aupc.ANYTIME_NOTE):
        words = " ".join(text.split())
        for part in (
            "anytime performance-cost curves (AUPC), evaluated on a finished study",
            "fixed-sample paired bootstrap plus a conservative bounded-difference test",
            "not anytime-valid: there is no sequential stopping rule and no confidence sequence",
        ):
            assert part in words


def test_identical_small_savings_name_no_winner() -> None:
    found = _compare("usd", "cost_to_target", savings([[0.05] * MIN_PAIRS]), PLAN)
    assert found.ci_low is not None and found.ci_low > 0
    assert found.verdict == "inconclusive" and "does not confirm" in found.reason


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("case", ["rare large loss", "skewed", "sparse hits"])
def test_false_winner_rate_at_a_true_tie(case: str, sign: int) -> None:
    rng = random.Random(f"{case}{sign}")

    def draw() -> float:
        if case == "rare large loss":
            return -0.95 if rng.random() < 0.05 else 0.05
        if case == "skewed":
            return rng.random() ** 6 - 1 / 7
        return (0.8 if rng.random() < 0.02 else 0.0) - 0.016

    studies = 4000
    wins = sum(
        2 * conservative_p([[sign * draw() for _ in range(MIN_PAIRS)]]) <= 0.05
        for _ in range(studies)
    )
    assert wins <= 0.025 * studies


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def test_output_is_deterministic_and_private(study: Study, tmp_path: Path) -> None:
    many(study, lambda i: hit_at(1 + i % 3), lambda i: hit_at(8 + i % 3))
    first = analyze(study.root, PLAN)
    # The same records created in the reverse order, under another root.
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "attempts").mkdir()
    for path in sorted((study.root / "attempts").iterdir(), reverse=True):
        shutil.copy(path, copy / "attempts" / path.name)
        shutil.copytree(study.root / path.stem, copy / path.stem)
    second = analyze(copy, PLAN)
    assert render_json(first) == render_json(second)
    assert render_markdown(first) == render_markdown(second)
    text = render_json(first) + render_markdown(first)
    assert "private" not in text and str(tmp_path) not in text and "pool-" not in text
    data = json.loads(render_json(first))
    assert data["verdict"] == "x_better" and data["seed"] == 0
    assert "witness\\_calls" in render_markdown(first)
    assert render_json(analyze(study.root, replace(PLAN, seed=1))) != render_json(first)


def test_analysis_changes_nothing(study: Study) -> None:
    study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))

    def snapshot() -> dict[str, bytes]:
        return {str(p): p.read_bytes() for p in sorted(study.root.rglob("*")) if p.is_file()}

    before = snapshot()
    analyze(study.root, PLAN)
    assert snapshot() == before


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


@pytest.fixture
def cli() -> Callable[..., int]:
    main = run_path(str(SCRIPT))["main"]

    def call(root: Path, *extra: str, target: str = "latency=80") -> int:
        args = [str(root), "--x", "x", "--y", "y", "--target", target]
        try:
            return main([*args, "--primary", "usd:cost_to_target", *extra])
        except SystemExit as exc:
            assert isinstance(exc.code, int)
            return exc.code

    return call


def test_cli(
    study: Study, tmp_path: Path, cli: Callable[..., int], capsys: pytest.CaptureFixture[str]
) -> None:
    study.run("x", 0, [Try(score=80, sign=True)])
    study.run("y", 0, hit_at(2))
    assert cli(study.root) == 0
    assert capsys.readouterr().out.startswith("# insufficient data")
    out, md = tmp_path / "out.json", tmp_path / "out.md"
    signed = ("--require-signed", "--trusted-key", KEY)
    assert cli(study.root, "--json", str(out), "--markdown", str(md), *signed) == 0
    assert json.loads(out.read_text())["signatures_required"] is True
    assert md.read_text().startswith("# insufficient data") and not capsys.readouterr().out
    refused: list[tuple[str, ...]] = [
        ("--json", str(out)),
        ("--json", str(study.root / "new.json")),
        ("--json", str(tmp_path / "no" / "new.json")),
        ("--json", str(tmp_path / "a"), "--markdown", str(tmp_path / "a")),
        ("--require-signed",),
        ("--min-replicates", "0"),
        ("--target", "latency=70"),
        ("--target", "other"),
        ("--evidence-floor", "none"),
    ]
    for extra in refused:
        assert cli(study.root, *extra) == 2
    for target in ("latency=nan", "latency=fast", "other=1"):
        assert cli(study.root, target=target) == 2
    assert cli(tmp_path / "absent") == 2
    assert not (tmp_path / "a").exists()


@pytest.fixture
def outputs(study: Study, tmp_path: Path) -> tuple[Path, Path]:
    """A study to report on, and one empty directory for each kind of report."""
    study.run("x", 0, hit_at(2))
    study.run("y", 0, hit_at(2))
    folders = tmp_path / "json", tmp_path / "markdown"
    for folder in folders:
        folder.mkdir()
    return folders


def write_both(cli: Callable[..., int], study: Study, folders: tuple[Path, Path]) -> int:
    one, two = folders
    return cli(study.root, "--json", str(one / "out.json"), "--markdown", str(two / "out.md"))


def test_outputs_are_complete_and_leave_nothing_else(
    study: Study,
    outputs: tuple[Path, Path],
    cli: Callable[..., int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert write_both(cli, study, outputs) == 0
    report = analyze(study.root, PLAN)
    files = outputs[0] / "out.json", outputs[1] / "out.md"
    assert [f.read_text() for f in files] == [render_json(report), render_markdown(report)]
    assert [[p.name for p in f.iterdir()] for f in outputs] == [["out.json"], ["out.md"]]
    assert all(f.stat().st_mode & 0o133 == 0 and f.stat().st_nlink == 1 for f in files)
    # A relative path may go through a real parent.
    monkeypatch.chdir(outputs[0])
    assert cli(study.root, "--json", "new.json", "--markdown", "../markdown/new.md") == 0
    assert (outputs[1] / "new.md").read_text() == render_markdown(report)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write to a read-only directory")
def test_read_only_second_directory_leaves_no_first_report(
    study: Study, outputs: tuple[Path, Path], cli: Callable[..., int]
) -> None:
    outputs[1].chmod(0o555)
    try:
        assert write_both(cli, study, outputs) == 2
    finally:
        outputs[1].chmod(0o755)
    assert [list(folder.iterdir()) for folder in outputs] == [[], []]


@pytest.mark.parametrize("failing", [1, 2, 3, 4])
def test_failed_write_leaves_no_report(
    study: Study,
    outputs: tuple[Path, Path],
    cli: Callable[..., int],
    monkeypatch: pytest.MonkeyPatch,
    failing: int,
) -> None:
    """Both files are synced after their text is written, then both directories."""
    real, calls = os.fsync, itertools.count(1)

    def fsync(fd: int) -> None:
        if next(calls) == failing:
            raise OSError("disk full")
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    assert write_both(cli, study, outputs) == 2
    assert next(calls) > failing
    assert [list(folder.iterdir()) for folder in outputs] == [[], []]


@pytest.mark.parametrize("taken", ["out.json", "out.md"])
def test_file_created_meanwhile_is_kept(
    study: Study,
    outputs: tuple[Path, Path],
    cli: Callable[..., int],
    monkeypatch: pytest.MonkeyPatch,
    taken: str,
) -> None:
    real = os.link
    other = outputs[taken == "out.md"] / taken

    def link(src: str, dst: str, **options: Any) -> None:
        if dst == taken:
            other.write_text("someone else's")
        real(src, dst, **options)

    monkeypatch.setattr(os, "link", link)
    assert write_both(cli, study, outputs) == 2
    assert other.read_text() == "someone else's"
    assert [p for folder in outputs for p in folder.iterdir()] == [other]


def test_linked_outputs_are_refused(
    study: Study, outputs: tuple[Path, Path], tmp_path: Path, cli: Callable[..., int]
) -> None:
    real = outputs[0]
    (real / "below").mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    dangling = outputs[1] / "dangling"
    dangling.symlink_to(real / "target")
    paths = (link / "out", link / "below" / "out", link / ".." / "out", dangling)
    for path in paths:
        for option in ("--json", "--markdown"):
            assert cli(study.root, option, str(path)) == 2
    assert [p.name for p in real.iterdir()] == ["below"] and not list((real / "below").iterdir())
    assert dangling.is_symlink() and not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Records from the real runner
# ---------------------------------------------------------------------------


@pytest.fixture
def fleet_problem(tmp_path: Path) -> tuple[ProblemSpec, dict[str, Any]]:
    repo = tmp_path / "mirror"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "value.txt").write_text("1\n")
    (repo / "check.py").write_text(
        "import json, pathlib\n"
        "v = int(pathlib.Path('value.txt').read_text())\n"
        "print(json.dumps({'score': v}))\n"
        "raise SystemExit(0 if v >= 0 else 1)\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "seed")
    raw: dict[str, Any] = dict(
        problem_id="toy-score",
        title="toy",
        description="d",
        repo_url=str(repo),
        base_sha=_git(repo, "rev-parse", "HEAD").strip(),
        allowed_paths=["value.txt"],
        frozen_paths=["check.py"],
        verifier=dict(command=["python3", "check.py"], metric_key="score", direction="maximize"),
        baseline_metric=1.0,
    )
    return ProblemSpec.model_validate(raw), raw


@pytest.fixture
def fleet_workers(tmp_path: Path) -> Iterator[list[FakeWorker]]:
    nodes: list[FakeWorker] = []
    for i in (1, 2):
        root = tmp_path / f"node{i}"
        root.mkdir()
        nodes.append(FakeWorker(node=f"robot-swarm-{i}", root=root).start())
    yield nodes
    for node in nodes:
        node.stop()


@dataclass
class MeetingChat(NoteChat):
    """Two of these finish their episodes' last model calls together, so the episodes overlap."""

    barrier: threading.Barrier | None = None

    def complete(self, *args: Any, **kwargs: Any) -> ChatCompletion:
        if self.barrier is not None and self.calls == 1:
            self.barrier.wait(timeout=60)
        return super().complete(*args, **kwargs)


def meet_after_screens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold X's two episodes, which try 4 and 9, until both screens are queued.

    Neither can then be verified before the other is screened, however the host schedules them.
    """
    barrier = threading.Barrier(2)
    emit = LiveMicroVMAgent._emit

    def meet(self: LiveMicroVMAgent, kind: str, payload: dict[str, object]) -> None:
        emit(self, kind, payload)
        chat = self._llm
        if kind == "witness.screen" and isinstance(chat, NoteChat) and chat.value in (4, 9):
            barrier.wait(timeout=60)

    monkeypatch.setattr(LiveMicroVMAgent, "_emit", meet)


type RealStudy = Callable[..., tuple[Path, str]]


@pytest.fixture
def real_study(
    tmp_path: Path,
    fleet_problem: tuple[ProblemSpec, dict[str, Any]],
    fleet_workers: list[FakeWorker],
) -> RealStudy:
    """``bakeoff.execute`` writes the launch records and ``FleetRunner`` everything else."""
    problem, raw = fleet_problem
    pack = bakeoff.Pack(
        name="toy-score",
        problem="p.json",
        baseline=1,
        direction="maximize",
        evidence_floor="limited",
    )
    study = bakeoff.Spec.model_validate(
        dict(
            arms=[dict(name="y", model="scripted"), dict(name="x", model="scripted")],
            packs=[pack.model_dump()],
            pools_per_arm=1,
            budget_per_arm_equiv_usd=5,
        )
    )
    digest = bakeoff._problem(raw, pack)

    def stop(_: object) -> TurnRefereeResult:
        return TurnRefereeResult(stop=True, gate="gate2_stop", reason="plateau")

    def make(
        values: dict[str, list[int]],
        referee_arm: str = "",
        quorum: int = 1,
        screen: bool = False,
        overlap: bool = False,
    ) -> tuple[Path, str]:
        root = tmp_path / "study"
        for job in bakeoff.plan(study, root):

            def fleet(
                *_: object, job: bakeoff.Job = job, **__: object
            ) -> subprocess.CompletedProcess[str]:
                scores = values[job.arm]
                together = overlap and len(scores) == 2
                barrier = threading.Barrier(2) if together else None
                config = FleetConfig(
                    tasks=(FleetTask(problem, RepoSource.from_problem(problem)),),
                    worker_urls=tuple(w.url for w in fleet_workers),
                    llm_factory=lambda i: MeetingChat(scores[i % len(scores)], [], barrier=barrier),
                    ledger_root=job.directory / "ledger",
                    concurrency=2 if together else 1,
                    episodes=len(scores),
                    max_budget_usd=job.budget,
                    telemetry_db=job.directory / "telemetry.sqlite",
                    status_path=job.directory / "status.json",
                    run_id=job.run_id,
                    worker_token=WORKER_TOKEN,
                    referee_hook=stop if job.arm == referee_arm else None,
                    min_witness_replicates=quorum,
                    witness_screen=(
                        WitnessScreenPolicy(("python3", "check.py")) if screen else None
                    ),
                )
                FleetRunner(config).run()
                return subprocess.CompletedProcess([], 0)

            # Replace only the name in bakeoff: the fake workers need the real subprocess.
            with patch("swarmlab.rsi.bakeoff.subprocess", Mock(run=fleet)):
                # True only if the bake-off accepts these records as well.
                assert bakeoff.execute(job, pack, digest)
        return root, digest

    return make


@pytest.mark.slow
def test_real_bakeoff_and_fleet_records(real_study: RealStudy) -> None:
    # X fails once and then reaches 9. Y improves three times and never arrives.
    root, digest = real_study({"x": [-1, 9], "y": [3, 4, 5]})
    plan = Plan("x", "y", {"toy-score": 9.0}, "usd", "cost_to_target")
    report = analyze(root, plan)
    assert report.problems["toy-score"].problem_sha256 == digest
    assert not report.x.unusable and not report.y.unusable
    assert report.x.unverified == {"verdict fail": 1} and report.y.verified == 3
    assert report.x.turn_cost_sources == {"provider": 4}
    # Two turns per episode at 0.01 USD and 110 tokens, and one Witness call each.
    (usd,), (tokens,) = axis(report).pairs, axis(report, "tokens").pairs
    (calls,), (wall,) = axis(report, "witness_calls").pairs, axis(report, "wall_s").pairs
    assert near(usd.cost_x, 0.04) and near(usd.end_x, 0.04)
    assert usd.cost_y is None and near(usd.end_y, 0.06)
    assert (tokens.cost_x, tokens.end_y) == (440, 660)
    assert (calls.cost_x, calls.end_y) == (2, 3)
    assert wall.cost_x is not None and wall.end_x is not None and 0 < wall.cost_x <= wall.end_x
    # Y held (3 - 1) / (9 - 1) from its first verdict at 0.02 of 0.04.
    assert near(usd.aupc_x == 0 and usd.aupc_y, 0.125)
    assert report.verdict == "insufficient_data"


@pytest.mark.slow
def test_real_referee_stops_and_lost_turn(
    real_study: RealStudy, monkeypatch: pytest.MonkeyPatch
) -> None:
    emit = _TelemetryWriter.emit

    def lossy(
        self: _TelemetryWriter, kind: str, payload: dict[str, object], **identity: str | None
    ) -> None:
        # What a full queue does, here to the first turn of X's second episode.
        lost = kind == "llm.turn" and payload["turn"] == 0
        if not (lost and str(payload["rollout_id"]).endswith("-000001")):
            emit(self, kind, payload, **identity)

    monkeypatch.setattr(_TelemetryWriter, "emit", lossy)
    root, _ = real_study({"x": [4, 9], "y": [2]}, referee_arm="y")
    report = analyze(root, Plan("x", "y", {"toy-score": 9.0}, "wall_s", "cost_to_target"))
    assert report.y.stops == {"planned": 1} and report.y.referee_stopped_episodes == 1
    assert any("plateau referee ended 0 X episodes and 1 Y" in n for n in report.notices)
    assert axis(report).exclusions == {ORDER: 1}
    assert axis(report, "wall_s").usable_pairs == 1


type Outcome = frozenset[str]
EXCLUDED: Outcome = frozenset({"excluded"})
SAME: Outcome = frozenset()
TURNS: Outcome = frozenset({"usd", "tokens"})
CALLS: Outcome = frozenset({"witness_calls"})


def outcome(root: Path, plan: Plan, healthy: Report) -> Outcome:
    """Excluded, or the axes that became null, or "changed" if a number silently moved."""
    try:
        report = analyze(root, plan)
    except ComparisonRefused:
        return EXCLUDED
    if report.x.unusable or report.y.unusable:
        return EXCLUDED
    lost: set[str] = set()
    for before, after in zip(healthy.axes, report.axes, strict=True):
        if after.pairs != before.pairs:
            hidden = all(pair.excluded for pair in after.pairs)
            lost.add(after.axis if hidden else "changed")
    return frozenset(lost)


@pytest.mark.slow
def test_real_records_changed_one_at_a_time(real_study: RealStudy, tmp_path: Path) -> None:
    """Change the events or receipts of a real run while its summaries stay honest."""
    root, _ = real_study({"x": [4, 9], "y": [2]}, referee_arm="y", quorum=2, screen=True)
    plan = Plan("x", "y", {"toy-score": 9.0}, "usd", "cost_to_target", min_replicates=2)
    healthy = analyze(root, plan)
    assert healthy.x.verified == 2 and healthy.y.verified == 1
    assert {a.axis for a in healthy.axes if a.exclusions} == TURNS  # Y's referee.
    # Those axes are null in any case, but a reason of X's own still shows up as a change.
    wrong: list[object] = []
    folders = {
        json.loads(f.read_text().splitlines()[0])["arm"]: root / f.stem
        for f in (root / "attempts").iterdir()
    }

    def variant(arm: str) -> tuple[Path, Path]:
        copy = tmp_path / "variant"
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(root, copy)
        return copy, copy / folders[arm].name

    def key(event: SwarmEvent) -> object:
        return event.payload.get("rollout_id") or event.payload.get("leg_id")

    # What repeating an event, moving it past its leg and moving it before the start must do.
    expected: dict[str, tuple[Outcome, Outcome, Outcome]] = {
        "run.lifecycle": (EXCLUDED, EXCLUDED, EXCLUDED),
        "llm.turn": (TURNS, EXCLUDED, EXCLUDED),
        "oracle.started": (SAME, EXCLUDED, EXCLUDED),
        "witness.screen": (CALLS, EXCLUDED, EXCLUDED),
        "oracle.verdict": (EXCLUDED, EXCLUDED, EXCLUDED),
        "leg.completed": (EXCLUDED, SAME, EXCLUDED),
        "referee.verdict": (SAME, EXCLUDED, EXCLUDED),
    }
    for name, outcomes in expected.items():
        arm = "y" if name == "referee.verdict" else "x"
        events = read_events(folders[arm])
        found = [i for i, e in enumerate(events) if e.payload["event"] == name]
        assert len(found) >= (1 if arm == "y" else 2), name
        for index in found:
            event = events[index]
            rest = events[:index] + events[index + 1 :]
            legs = [i for i, e in enumerate(rest) if e.payload["event"] == "leg.completed"]
            own = [i for i in legs if key(rest[i]) == key(event)]
            # A leg event has no later leg of its own, so it moves to just before the finish. The
            # run's start has none at all, so it passes the last leg.
            after = own[0] if own else len(rest) - 2 if name == "leg.completed" else legs[-1]
            if event.payload.get("phase") == "finished":
                after = 1  # Already last: put it right after the first events instead.
            late = event.model_copy(update=dict(ts_ms=rest[after].ts_ms, tick=rest[after].tick))
            early = event.model_copy(update=dict(ts_ms=events[0].ts_ms, tick=0))
            changed = (
                [*events[: index + 1], event, *events[index + 1 :]],
                [*rest[: after + 1], late, *rest[after + 1 :]],
                [early, *rest],
            )
            for what, sequence, wanted in zip(
                ("repeated", "late", "early"), changed, outcomes, strict=True
            ):
                if index == 0 and what == "early":
                    continue  # The start itself is already first.
                copy, folder = variant(arm)
                write_events(folder, sequence)
                got = outcome(copy, plan, healthy)
                if got != wanted:
                    wrong.append((name, index, what, sorted(got)))

    # A referee stop is also stored with the attempt, so its event cannot deny it.
    for stop in (None, False):
        copy, folder = variant("y")
        edit_events(folder, lambda e, stop=stop: e.update(stop=stop), "referee.verdict")
        assert outcome(copy, plan, healthy) == SAME
        assert analyze(copy, plan).y.referee_stopped_episodes == 1

    x = folders["x"]
    receipts = {r.receipt_id: r for r in LedgerStore(x / "ledger").list_receipts()}
    verdict = [e.payload for e in read_events(x) if e.kind is EventKind.ORACLE_VERDICT][-1]
    named = receipts[verdict["receipt_id"]]
    (other,) = [
        r
        for r in receipts.values()
        if r.attempt_id == named.attempt_id and r.receipt_id != named.receipt_id
    ]
    foreign = next(r for r in receipts.values() if r.attempt_id != named.attempt_id)
    forged = dict(signature_hex="0" * 128, signer_pubkey_hex="0" * 64)
    for target, twin in ((named, other), (other, named)):
        changes: list[tuple[dict[str, Any], Outcome]] = [
            (dict(verdict=Verdict.FAIL), EXCLUDED),
            (dict(metric_value=2.0), EXCLUDED),
            (dict(evidence_level=EvidenceLevel.EXPLORATORY), EXCLUDED),
            (dict(evidence_level=EvidenceLevel.VERIFIED_ORACLE), EXCLUDED),
            (dict(security_acceptance=False), EXCLUDED),
            (dict(security_acceptance=False, sandbox_kind=SandboxKind.DOCKER), EXCLUDED),
            (dict(environment_digest="b" * 64), EXCLUDED),
            (dict(environment_digest=_NOT_EXECUTED), EXCLUDED),
            (dict(problem_id="other"), EXCLUDED),
            (dict(attempt_id=foreign.attempt_id), EXCLUDED),
            (dict(replayed_from_base_sha="b" * 40), EXCLUDED),
            (dict(patch_sha256="b" * 64), EXCLUDED),
            (dict(command_sha256="b" * 64), EXCLUDED),
            (dict(run_id=twin.run_id), EXCLUDED),
            (dict(run_id=foreign.run_id), EXCLUDED),
            (forged, EXCLUDED),
            # Optional, or used by no result.
            (dict(patch_sha256=None, command_sha256=None), SAME),
            (dict(request_nonce="n" * 16), SAME),
            (dict(verified_at=datetime(2020, 1, 1, tzinfo=UTC), duration_seconds=9.0), SAME),
        ]
        for change, wanted in changes:
            assert target.model_copy(update=change) != target, change
            copy, folder = variant("x")
            new = swap_receipt(folder, target.receipt_id, target.model_copy(update=change))
            if target is named:
                # Let the verdict follow, so that only the changed field can give it away.
                edit_events(
                    folder,
                    lambda e, new=new: (
                        e.update(receipt_id=new) if e["receipt_id"] == named.receipt_id else None
                    ),
                    "oracle.verdict",
                )
            got = outcome(copy, plan, healthy)
            if got != wanted:
                wrong.append((target is named, change, sorted(got)))
        # The one change that may move a hit: without its Witness run id a replicate proves
        # nothing, so the attempt is unverified. It is counted with its reason, and still paid for.
        copy, folder = variant("x")
        new = swap_receipt(folder, target.receipt_id, target.model_copy(update={"run_id": None}))
        if target is named:
            edit_events(
                folder,
                lambda e, new=new: (
                    e.update(receipt_id=new) if e["receipt_id"] == named.receipt_id else None
                ),
                "oracle.verdict",
            )
        report = analyze(copy, plan)
        assert report.x.unverified == {SEPARATE: 1} and report.x.verified == 1
        assert axis(report, "witness_calls").usable_pairs == 0
        # Dollars are null here. test_a_copied_receipt_is_not_a_second_replicate checks those.
        (before,), (after,) = axis(healthy, "wall_s").pairs, axis(report, "wall_s").pairs
        assert after.end_x is not None and after.end_x == before.end_x
    assert not wrong, "\n".join(map(str, wrong))


def episode_of(event: SwarmEvent) -> str:
    return str(event.payload.get("rollout_id") or event.payload.get("leg_id") or "")


OPTIONAL = ("oracle.started", "vm.session", "tool.exec", "frontier.update", "leg.completed")


@dataclass(frozen=True)
class Move:
    """One event of a real run, put in another place."""

    kind: str
    episode: str
    old: int
    new: int
    how: str
    result: Outcome
    # No record contradicts it: times and ticks still rise, its episode keeps its own order, no
    # frontier update precedes the verdict it needs, and no screen precedes its reference.
    fits: bool


def rises(values: Sequence[int]) -> bool:
    return all(a <= b for a, b in itertools.pairwise(values))


def references_fit(events: Sequence[SwarmEvent], verified: Mapping[str, float]) -> bool:
    """Whether each screen follows the screen and the receipt of the score it refers to.

    Written apart from the analyzer, for a baseline of 1 and scores that all differ.
    """
    owner = {
        e.payload["median"]: e.payload["attempt_id"]
        for e in events
        if e.kind is EventKind.ORACLE_VERDICT
    }
    screens = [e for e in events if e.payload["event"] == "witness.screen"]
    seen = {e.payload["attempt_id"]: i for i, e in enumerate(screens)}
    for index, screen in enumerate(screens):
        if (score := screen.payload["reference"]) == 1:
            continue
        source = owner[score]
        if seen.get(source, -1) > index or screen.ts_ms < math.floor(verified[source]):
            return False
    return True


def sweep(
    events: Sequence[SwarmEvent],
    judge: Callable[[Sequence[SwarmEvent]], Outcome],
    verified: Mapping[str, float],
) -> list[Move]:
    """Move every event to every place, with its old time, a new time, and a new tick as well."""
    out: list[Move] = []
    for old, event in enumerate(events):
        if event.kind is EventKind.RUN_LIFECYCLE:
            continue
        rest = [*events[:old], *events[old + 1 :]]
        own = episode_of(event)
        mine = [i for i, e in enumerate(rest) if own and episode_of(e) == own]
        low = max((i + 1 for i in mine if i < old), default=1)
        high = min((i for i in mine if i >= old), default=len(rest) - 1)
        for new in range(1, len(rest)):
            if new == old:
                continue
            time = event.model_copy(update=dict(ts_ms=rest[new - 1].ts_ms))
            both = time.model_copy(update=dict(tick=rest[new - 1].tick))
            for how, moved in (("old time", event), ("new time", time), ("new tick", both)):
                sequence = [*rest[:new], moved, *rest[new:]]
                balance = itertools.accumulate(
                    (e.kind is EventKind.ORACLE_VERDICT) - (e.kind is EventKind.FRONTIER_UPDATE)
                    for e in sequence
                )
                fits = (
                    low <= new <= high
                    and rises([e.ts_ms for e in sequence])
                    and rises([e.tick for e in sequence])
                    and min(balance) >= 0
                    and references_fit(sequence, verified)
                )
                kind = event.payload["event"]
                out.append(Move(kind, own[-3:], old, new, how, judge(sequence), fits))
    return out


def sparse(events: Sequence[SwarmEvent]) -> Iterator[tuple[str, list[SwarmEvent]]]:
    """The run as it is, without each kind of optional event, and without all of them."""
    yield "nothing", list(events)
    for kind in OPTIONAL:
        yield kind, [e for e in events if e.payload["event"] != kind]
    yield "all", [e for e in events if e.payload["event"] not in OPTIONAL]


@pytest.mark.slow
@pytest.mark.parametrize("late", [False, True])
def test_real_moves_with_optional_events_missing(
    real_study: RealStudy, monkeypatch: pytest.MonkeyPatch, late: bool
) -> None:
    """A move may shift a result only if no record that is left contradicts it."""
    if late:
        # Keep the second episode's VM until the first verdict, as a slow cleanup would.
        judged = threading.Event()
        emit = LiveMicroVMAgent._emit

        def slow(self: LiveMicroVMAgent, kind: str, payload: dict[str, object]) -> None:
            chat = self._llm
            assert isinstance(chat, NoteChat)
            if kind == "vm.session" and payload["phase"] == "deleted" and chat.value == 9:
                assert judged.wait(60)
            emit(self, kind, payload)
            if kind == "oracle.verdict" and payload["metric_value"] == 4:
                judged.set()

        monkeypatch.setattr(LiveMicroVMAgent, "_emit", slow)
    else:
        meet_after_screens(monkeypatch)
    root, _ = real_study({"x": [4, 9], "y": [2]}, screen=True, overlap=True)
    shifts = {name: moves for name, moves in real_shifts(root, monkeypatch, sparse)}
    assert shifts.keys() == {"nothing", *OPTIONAL, "all"}
    for name, moves in shifts.items():
        assert all(move.fits for move in moves), (name, [m for m in moves if not m.fits])
        # A turn is held in place by the tools it called, unless their events are lost.
        free = {"llm.turn"} if name in ("tool.exec", "all") else set[str]()
        assert {move.kind for move in moves} <= {"witness.screen", "oracle.verdict"} | free, name


def real_shifts(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    variants: Callable[[Sequence[SwarmEvent]], Iterator[tuple[str, list[SwarmEvent]]]],
) -> Iterator[tuple[str, list[Move]]]:
    """For each variant of X's events, the moves that shift a result without a reason."""
    plan = Plan("x", "y", {"toy-score": 4.0}, "usd", "cost_to_target")
    healthy = analyze(root, plan)
    assert healthy.x.verified == 2 and not any(a.exclusions for a in healthy.axes)
    launches = [json.loads(f.read_text().splitlines()[0]) for f in (root / "attempts").iterdir()]
    name = next(launch["run_id"] for launch in launches if launch["arm"] == "x")
    events = read_events(root / name)
    stored: dict[str, list[SwarmEvent]] = {
        launch["run_id"]: read_events(root / launch["run_id"]) for launch in launches
    }

    # Thousands of variants: skip the databases, whose own checks other tests cover.
    ledgers = {
        run.run_id: anytime_aupc._read_ledger(root, run)
        for arm in anytime_aupc._read_launches(root, plan).values()
        for run in arm.values()
    }

    def ledger_from_memory(_: Path, launch: anytime_aupc._Launch) -> anytime_aupc._Ledger:
        return ledgers[launch.run_id]

    def from_memory(_: Path, launch: anytime_aupc._Launch) -> list[SwarmEvent]:
        return stored[launch.run_id]

    monkeypatch.setattr(anytime_aupc, "_read_events", from_memory)
    monkeypatch.setattr(anytime_aupc, "_read_ledger", ledger_from_memory)

    verified: dict[str, float] = {}
    for receipt in ledgers[name].receipts.values():
        stamp = receipt.verified_at.timestamp() * 1000
        verified[receipt.attempt_id] = max(stamp, verified.get(receipt.attempt_id, 0.0))

    def judge(sequence: Sequence[SwarmEvent]) -> Outcome:
        stored[name] = [e.model_copy(update=dict(seq=i)) for i, e in enumerate(sequence, 1)]
        return outcome(root, plan, healthy)

    for variant, kept in variants(events):
        assert judge(kept) == SAME, variant  # Losing these events is no conflict.
        moves = sweep(kept, judge, verified)
        shifts = [move for move in moves if "changed" in move.result]
        # Shown by ``pytest -s``. Exact numbers depend on how the two episodes interleaved.
        print(f"without {variant}: {len(moves)} moves, {len(shifts)} shift a result")
        for move in shifts:
            print(f"  {move}")
        yield variant, shifts


@pytest.mark.slow
def test_real_overlapping_episodes_contradicted(
    real_study: RealStudy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every payload field that is read, set to null or to something that cannot be true."""
    meet_after_screens(monkeypatch)
    root, _ = real_study({"x": [4, 9], "y": [2]}, screen=True, overlap=True)
    plan = Plan("x", "y", {"toy-score": 4.0}, "usd", "cost_to_target")
    healthy = analyze(root, plan)
    assert healthy.x.verified == 2 and not any(a.exclusions for a in healthy.axes)
    name = next(
        f.stem
        for f in (root / "attempts").iterdir()
        if json.loads(f.read_text().splitlines()[0])["arm"] == "x"
    )
    events = read_events(root / name)
    copy = tmp_path / "variant"
    shutil.copytree(root, copy)

    def result(changed: Sequence[SwarmEvent]) -> Outcome:
        write_events(copy / name, changed)
        return outcome(copy, plan, healthy)

    assert result(events) == SAME
    verdicts = [i for i, e in enumerate(events) if e.kind is EventKind.ORACLE_VERDICT]
    starts = [i for i, e in enumerate(events) if e.payload["event"] == "oracle.started"]
    assert max(starts) < min(verdicts)  # The episodes overlap.
    wrong: list[object] = []
    used = {"vm.session", "llm.turn", "tool.exec", "oracle.started", "witness.screen"}
    used |= {"oracle.verdict", "leg.completed"}

    gone = "0" * 64
    fields: dict[str, dict[str, tuple[object, ...]]] = {
        "llm.turn": dict(
            turn=(None, 7),
            prompt_tokens=(None, 0, 99),
            completion_tokens=(None, 0, 9),
            cost_usd=(None, 0.0, 0.02),
            cost_source=(None, "free", "held"),
            tool_calls=(None, [], ["a", "b"]),
        ),
        "vm.session": dict(phase=(None, "started", "deleted")),
        "oracle.started": dict(attempt_id=(None, gone)),
        "witness.screen": dict(
            attempt_id=(None, gone),
            node=(None, "", 5),
            vm_wall_ms=(None, 0.0, -1.0, "40"),
            passed=(None, False),
            metric=(None, 5.0),
            escalated=(None, False),
        ),
        "oracle.verdict": dict(
            attempt_id=(None, gone),
            receipt_id=(None, gone),
            verdict=(None, "fail"),
            metric_value=(None, 5.0),
            evidence_level=(None, 0),
            security_acceptance=(None, False),
            replicates=(None, 2),
            median=(None, 5.0),
            witness_node=(None,),
        ),
        "leg.completed": dict(
            leg_id=(None, "other"),
            attempt_id=(None, gone),
            stop_reason=(None, "llm_error"),
            spent_usd=(None, 0.5),
            leg_best=(None, 5.0),
            metric=(None, 5.0),
        ),
        "run.lifecycle": dict(
            phase=(None, "warning"),
            problems=(None, ["other"]),
            max_budget_usd=(None, 1.0),
            summary=(None, {}),
        ),
    }
    final = events[-1].payload["summary"]
    parts = dict(
        episodes_finished=(None, 1),
        submitted=(None, 1),
        cost_usd=(None, 0.5),
        stop_reason=(None, "other"),
        legs=(None, final["legs"][:1], final["legs"][::-1]),
    )
    for key, values in parts.items():
        for value in values:
            fields["run.lifecycle"]["summary"] += (final | {key: value},)
    table: dict[str, set[str]] = {}
    for index, event in enumerate(events):
        kind = event.payload["event"]
        if kind not in used | {"run.lifecycle"}:
            continue
        common: dict[str, tuple[object, ...]] = {"event": (None,), "problem_id": (None, "other")}
        common["rollout_id"] = (None, "other", f"{name}-{'f' * 8}-000000")
        for key, values in (common | fields.get(kind, {})).items():
            if key not in event.payload:
                continue
            for value in values:
                if value == event.payload[key]:
                    continue
                changed = event.model_copy(update=dict(payload=event.payload | {key: value}))
                got = result([*events[:index], changed, *events[index + 1 :]])
                table.setdefault(f"{kind}.{key}={value!r}", set()).add(",".join(sorted(got)))
                if "changed" in got:
                    wrong.append((kind, key, value, sorted(got)))
        for key in ("vm_id", "model_id"):
            if getattr(event, key) is not None:
                for value in (None, "other"):
                    changed = event.model_copy(update={key: value})
                    got = result([*events[:index], changed, *events[index + 1 :]])
                    table.setdefault(f"{kind}.{key}={value!r}", set()).add(",".join(sorted(got)))
                    if "changed" in got:
                        wrong.append((kind, key, value, sorted(got)))
    assert not wrong, "\n".join(map(str, wrong))
    # Every other value is noticed. These change nothing, because no result depends on them.
    harmless = {row.split("=")[0] for row, results in table.items() if "" in results}
    assert harmless == {
        *(f"{kind}.event" for kind in used - {"witness.screen"} | {"run.lifecycle"}),
        "llm.turn.tool_calls",
        "vm.session.phase",
        "witness.screen.escalated",
        "witness.screen.metric",
        "witness.screen.passed",
        "run.lifecycle.summary",
    }
    assert table["witness.screen.node=None"] == {"witness_calls"}
    assert table["llm.turn.cost_source='free'"] == {"usd"}
    # The only harmless summary is the one that lists the same legs in another order.
    same = [row for row, found in table.items() if "lifecycle.summary" in row and "" in found]
    assert same == [f"run.lifecycle.summary={final | dict(legs=final['legs'][::-1])!r}"]


def test_runs_without_gap_tracking_are_counted(study: Study) -> None:
    for arm in ("x", "y"):
        study.run(arm, 0, hit_at(1, 2))

    def notices() -> list[str]:
        report = analyze(study.root, PLAN)
        assert not report.x.unusable and not report.y.unusable
        return [notice for notice in report.notices if "gap tracking" in notice]

    assert notices()[0].startswith("2 of 2 runs: ")
    for folder, left in (("pool-x-latency-0", "1 of 2 runs: "), ("pool-y-latency-0", None)):
        events = read_events(study.root / folder)
        events[0].payload["gap_tracking"] = 1
        write_events(study.root / folder, events)
        found = notices()
        assert found[0].startswith(left) if left else not found
