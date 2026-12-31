"""Three-arm analyzer over run directories written by the real fleet, ledger and telemetry code."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import queue
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import count, product
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.fleet_dvr import (
    FLEET_EVENT_KINDS,
    frontier_event,
    project_fleet_payload,
)
from swarmlab.cluster.fleet_runner import (
    FleetConfig,
    FleetRunner,
    FleetSummary,
    FleetTask,
    NodePool,
    _TelemetryWriter,
)
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.witness_admission import AdmissionTiming
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_sha256,
    compute_attempt_id,
    compute_receipt_id,
    sha256_text,
)
from swarmlab.contracts.ledger_import import ensure_ledger
from swarmlab.core import relay
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatCompletion,
    RemoteWorkerClient,
    RepoSource,
    WitnessScreenPolicy,
    record_live_attempt,
)
from swarmlab.rsi import coord_diagnostics as cd
from swarmlab.rsi.coord_diagnostics import AnalysisInputError, Report, RunInput, RunReport, analyze
from swarmlab.telemetry.schema import LegRecord, SwarmEvent
from swarmlab.telemetry.store import TelemetryStore
from test_two_stage_witness import (
    ScriptedChatClient,
    StubWorker,
    _make_problem,
    _sample_patch,
    _tool_turn,
)
from witness_signing import REJECT_CMD, WITNESS_KEY, sign_receipt

ARMS = ("solo", "swarm", "swarm-notes")
START = 1_800_000_000.0
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_ab_run.py"


@dataclass
class Episode:
    """One finished episode. ``score`` is None for an episode that submitted nothing."""

    score: float | None = 0.5
    patch: str = "2"
    at: float = 10.0
    cost: float = 0.1
    source: str = "pricing"
    verdict: Verdict = Verdict.PASS
    reason: str | None = None
    screened: bool = False
    replicates: int = 1
    # Seconds between the creation of the attempt and its check.
    age: float = 0.0
    # Built on the attempt of the previous episode.
    seeded: bool = False
    # Verdict of one more check of the same patch, published in the same batch.
    second: Verdict | None = None
    # Scores of further checks in the same batch.
    others: Sequence[float] = ()
    # Seconds between the checks of a batch. The last one is at ``at``.
    gap: float = 0.0
    # Flags the runner also counts when the verdict alone would not show a broken episode.
    errored: bool = False
    scan_timeout: bool = False
    # An E4 receipt with a signed hostile proof, instead of an unsigned E2 one.
    signed: bool = False


@dataclass
class Plan:
    episodes: Sequence[Episode] = field(default_factory=lambda: [Episode()])
    length: float = 100.0
    cap: float = 5.0
    problem: ProblemSpec = field(default_factory=_make_problem)
    admission: tuple[float, float] | None = None
    stop: str = "episodes complete"
    unexplained: float = 0.0
    floor: str | None = None
    fallback: float | None = None
    target: int | None = None
    broken: int = 0
    log: str = ""


def _submit(
    root: Path, plan: Plan, item: Episode, index: int, when: float, seed: str | None = None
) -> tuple[Any, Any]:
    problem = plan.problem
    first = when - item.gap * len(item.others)
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        parent_attempt_id=seed,
        base_sha=problem.base_sha,
        contributor_id="fleet-test",
        model=ModelInfo(family="test", model_name="scripted"),
        hypothesis=f"{root} {index}",
        patch_diff=_sample_patch(value=item.patch),
        changed_paths=("app.py",),
        created_at=datetime.fromtimestamp(first - item.age, UTC),
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    raw = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=item.verdict,
        metric_value=item.score,
        evidence_level=EvidenceLevel.LIMITED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="0" * 64,
        stderr_sha256="0" * 64,
        duration_seconds=1.0,
        environment_digest="a" * 64,
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.fromtimestamp(first, UTC),
        failure_reason=item.reason,
    )
    receipt = raw.model_copy(update={"receipt_id": compute_receipt_id(raw)})
    if item.signed:
        oracle = raw.model_copy(update={"evidence_level": EvidenceLevel.VERIFIED_ORACLE})
        receipt = sign_receipt(oracle, problem, attempt, hostile=(REJECT_CMD,))
    additional = [receipt] * (item.replicates - 1)
    for number, score in enumerate(item.others, 1):
        moment = datetime.fromtimestamp(first + number * item.gap, UTC)
        other = raw.model_copy(update={"metric_value": score, "verified_at": moment})
        additional.append(other.model_copy(update={"receipt_id": compute_receipt_id(other)}))
    if item.second is not None:
        other = raw.model_copy(update={"verdict": item.second, "metric_value": None})
        additional.append(other.model_copy(update={"receipt_id": compute_receipt_id(other)}))
    recorded = record_live_attempt(
        root,
        problem,
        attempt,
        receipt,
        [],
        "prompt",
        {},
        additional=additional,
        policy=relay.Policy(quorum=item.replicates + len(item.others)),
        baseline_metric=plan.fallback,
    )
    return attempt, recorded


def write_run(path: Path, plan: Plan) -> Path:
    """Write one run with the real ledger, telemetry and summary code at chosen times."""
    path.mkdir(parents=True)
    ledger = path / "ledger"
    ensure_ledger(ledger, audit=True)
    pid = plan.problem.problem_id
    minimize = plan.problem.verifier.direction is MetricDirection.MINIMIZE
    best = plan.fallback if plan.problem.baseline_metric is None else plan.problem.baseline_metric
    summary = FleetSummary(stop_reason=plan.stop)
    run_id, process = "fleet-" + sha256_text(str(path))[:12], sha256_text(f"p{path}")[:8]
    with TelemetryStore(path / "telemetry.sqlite") as store:

        def emit(kind: str, at: float, **payload: object) -> None:
            store.append(
                run_id,
                kind=FLEET_EVENT_KINDS[kind],
                tick=max(0, int(at)),
                ts_ms=int((START + at) * 1000),
                payload={"event": kind, **project_fleet_payload(kind, payload)},
            )

        def emit_leg(kind: str, at: float, leg: str, **payload: object) -> None:
            emit(kind, at, rollout_id=leg, problem_id=pid, **payload)

        emit(
            "run.lifecycle",
            0,
            phase="started",
            max_budget_usd=plan.cap,
            problems=[pid],
            gap_tracking=1,
        )
        for index, item in enumerate(plan.episodes):
            summary.episodes_started += 1
            summary.episodes_finished += 1
            summary.cost_usd += item.cost
            leg = f"{run_id}-{process}-{index:06d}"
            emit_leg(
                "llm.turn",
                item.at,
                leg,
                turn=0,
                cost_usd=item.cost,
                cost_source=item.source,
            )
            key, attempt_id = "no_patch", None
            seed = summary.legs[-1].attempt_id if item.seeded else None
            if index < plan.broken:
                key = "worker_error"
            elif item.screened:
                key = "screen_rejected"
                emit_leg(
                    "witness.screen",
                    item.at,
                    leg,
                    attempt_id=sha256_text(f"{path}{index}"),
                    patch_sha256=sha256_text(_sample_patch(value=item.patch)),
                    escalated=False,
                )
            elif item.score is not None or item.verdict is not Verdict.PASS:
                attempt, recorded = _submit(ledger, plan, item, index, START + item.at, seed)
                key, attempt_id = recorded.receipt.verdict.value, attempt.attempt_id
                summary.submitted += 1
                if recorded.promoted:
                    emit(
                        "frontier.update",
                        item.at,
                        **frontier_event(
                            problem_id=pid,
                            best_metric=item.score,
                            best_attempt_id=attempt.attempt_id,
                            marginal_delta=recorded.marginal_delta,
                            step=summary.promoted + 1,
                        ),
                    )
                    summary.promoted += 1
                    assert item.score is not None
                    best = item.score
                receipt = recorded.receipt
                emit_leg(
                    "oracle.verdict",
                    item.at,
                    leg,
                    attempt_id=attempt.attempt_id,
                    receipt_id=receipt.receipt_id,
                    verdict=key,
                    metric_value=receipt.metric_value,
                    evidence_level=int(receipt.evidence_level),
                    security_acceptance=receipt.security_acceptance,
                    replicates=item.replicates + len(item.others) + (item.second is not None),
                    promoted=recorded.promoted,
                    median=recorded.candidate.metric if recorded.candidate else None,
                )
            summary.errors += item.errored or key in ("worker_error", "error", "timeout")
            summary.scan_timeouts += item.scan_timeout
            summary.verdicts[key] = summary.verdicts.get(key, 0) + 1
            record = LegRecord(
                leg_id=leg,
                attempt_id=attempt_id,
                parent_attempt_id=seed,
                seed_attempt_id=seed,
                seed_score=None,
                leg_best=None,
                improved=False,
                spent_usd=item.cost,
                stop_reason=key,
                hint_tier=None,
                handoff="code",
            )
            summary.legs.append(record)
            emit("leg.completed", item.at, problem_id=pid, **record.model_dump())
        assert best is None or minimize or best >= (plan.problem.baseline_metric or best)
        summary.best[pid] = best
        if plan.admission is not None:
            summary.witness_admission_enabled = True
            summary.witness_queue_wait_ms, summary.witness_verify_wall_ms = plan.admission
            summary.witness_admission_runs = 2
            for part in (0.25, 0.75):
                timing = AdmissionTiming("verify", pid, 1, "verify", outcome="ok")
                timing.queue_wait_ms = part * plan.admission[0]
                timing.verify_wall_ms = part * plan.admission[1]
                emit("witness.admission", plan.length, problem_id=pid, **timing.to_payload())
        final = summary.to_dict()
        emit("run.lifecycle", plan.length, phase="finished", summary=final)
    status = {
        "schema": "swarmlab.fleet-status.v1",
        "run_id": run_id,
        "started_at": datetime.fromtimestamp(START, UTC).isoformat(),
        "updated_at": datetime.fromtimestamp(START + plan.length, UTC).isoformat(),
        "concurrency": 2,
        "mode": "episodes",
        "episodes_target": plan.target or max(1, len(plan.episodes)),
        **({"evidence_floor": plan.floor} if plan.floor else {}),
        "budget": {"cap_usd": plan.cap, "spent_usd": summary.cost_usd + plan.unexplained},
        "summary": final,
    }
    (path / "status.json").write_text(json.dumps(status))
    (path / "status.json.runs").mkdir()
    (path / "status.json.runs" / f"{process}.json").write_text(json.dumps(status))
    (path / "fleet_runner.log").write_text(plan.log + json.dumps(final, sort_keys=True) + "\n")
    return path


class approx:
    """Typed ``pytest.approx`` for one float."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, float | int) and math.isclose(other, self.value, rel_tol=1e-9)

    def __hash__(self) -> int:
        return hash(self.value)


type Plans = Callable[[str, int], Plan]


def study(root: Path, plans: Plans, blocks: int = 1) -> list[RunInput]:
    return [
        RunInput(f"b{i}", arm, write_run(root / f"b{i}" / arm, plans(arm, i)))
        for i in range(blocks)
        for arm in ARMS
    ]


def run_of(report: Report, arm: str, block: str = "b0") -> RunReport:
    return next(r for r in report.runs if (r.arm, r.block) == (arm, block))


def comparison(report: Report, metric: str, first: str = "solo", second: str = "swarm") -> Any:
    return next(
        c for c in report.comparisons if (c.metric, c.first, c.second) == (metric, first, second)
    )


def tree(root: Path) -> dict[str, tuple[str, int]]:
    return {
        str(p.relative_to(root)): (
            hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "dir",
            p.lstat().st_mtime_ns,
        )
        for p in sorted(root.rglob("*"))
    }


def test_signed_scores_under_unpinned_keys_are_reported(tmp_path: Path) -> None:
    def plans(arm: str, block: int) -> Plan:
        score = 0.5 if _make_problem().verifier.direction is MetricDirection.MINIMIZE else 1.5
        return Plan([Episode(score, replicates=1, signed=arm == "solo")])

    inputs = study(tmp_path, plans)
    report = analyze(inputs)
    assert run_of(report, "solo").promotions == 1
    assert [w for w in report.warnings if "not pinned: 1 scored receipts" in w]
    pinned = analyze(inputs, trusted_pubkeys=(WITNESS_KEY.public_key_hex,))
    assert run_of(pinned, "solo").promotions == 1
    assert not [w for w in pinned.warnings if "not pinned" in w]
    # Neither a foreign key nor an unsigned receipt supports a promotion once keys are pinned.
    assert run_of(pinned, "swarm").promotions is None
    assert run_of(analyze(inputs, trusted_pubkeys=("ab" * 32,)), "solo").promotions is None


# ---------------------------------------------------------------------------
# Real writers end to end
# ---------------------------------------------------------------------------


class MeteredChat(ScriptedChatClient):
    """Charges the budget meter for each turn, as OpenAICompatibleLLMClient does."""

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        assert budget is not None and budget.reserve(0.01)
        reply = super().complete(messages, tools=tools, budget=budget)
        budget.settle(0.01, reply.usage.cost_usd)
        return reply


def _fleet(
    root: Path,
    values: Sequence[str],
    *,
    timed_out: bool = False,
    replicates: int = 1,
    own_output: bool = False,
) -> None:
    """Run the real FleetRunner with in-memory workers and the operator's output flags.

    With ``own_output`` every check prints something different, as a benchmark does, so each has
    a receipt of its own whether or not receipts name their Witness run.
    """
    problem = _make_problem()
    work = StubWorker("work", "d1", problem.base_sha)
    witness = StubWorker("verify", "d2", problem.base_sha)
    checks = count()

    def verify(cmd: str, patch: str) -> tuple[int, str, bool, bool]:
        value = float(patch.rsplit("VALUE = ", 1)[1])
        if timed_out and cmd != "screen":
            return 124, "", True, True
        note = {"check": str(next(checks))} if own_output else {}
        return 0, json.dumps({"score": value / 10} | note), False, True

    witness.verify_handler = verify
    clients = {"work": work, "verify": witness}

    def chat(index: int) -> MeteredChat:
        work.diff_text = _sample_patch(value=values[index])
        return MeteredChat(
            [
                _tool_turn("bash", {"cmd": "true"}),
                _tool_turn("finish", {"summary": "done"}, "second"),
            ]
        )

    config = FleetConfig(
        tasks=(FleetTask(problem, RepoSource(repo_path="/repo"), PatchGuardGate()),),
        worker_urls=tuple(clients),
        llm_factory=chat,
        ledger_root=root / "ledger",
        concurrency=1,
        episodes=len(values),
        require_worker_token=False,
        witness_host="verify",
        witness_admission_dir=root.parent / f"admission-{root.name}",
        witness_screen=WitnessScreenPolicy(("screen",)),
        min_witness_replicates=replicates,
        telemetry_db=root / "telemetry.sqlite",
        status_path=root / "status.json",
        journal_dir=root / "journals",
        run_id=f"fleet-{root.name}",
    )
    pool = NodePool(
        list(clients),
        witness_host="verify",
        client_factory=lambda url: cast(RemoteWorkerClient, clients[url]),
    )
    summary = FleetRunner(config, pool=pool).run()
    (root / "fleet_runner.log").write_text(
        "fleet status on http://127.0.0.1:1/api/state\n"
        + json.dumps(summary.to_dict(), sort_keys=True)
        + "\n"
    )


@pytest.mark.slow
def test_reads_runs_written_by_the_real_fleet_runner(tmp_path: Path) -> None:
    root = tmp_path / "solo-vs-swarm-1"
    root.mkdir()
    # 9 is screened out: it is no better than the promoted score by then.
    for arm, values in zip(ARMS, (["8"], ["7", "9", "9"], ["6", "5"]), strict=True):
        _fleet(root / arm, values)
    before = tree(root)
    inputs, warnings = cd.discover_runs([root])
    # The Witness admission directories next to the arms are not arms.
    assert len(warnings) == 3 and all("no run artifacts" in text for text in warnings)
    report = analyze(inputs, warnings=warnings)
    assert tree(root) == before
    assert [r.arm for r in report.runs] == list(ARMS)
    for run in report.runs:
        assert run.usable and not run.warnings, (run.exclusions, run.warnings)
        assert run.run_id == f"fleet-{run.arm}" and run.cost_basis == "pricing"
        assert run.metrics["score_per_dollar"].value is not None
        wait = run.metrics["witness_wait_fraction"].value
        assert wait is not None and 0 < wait < 1
        assert run.exec_journal is not None and run.exec_journal["exec_unknown"] == 0
        assert run.exec_journal["files"] == run.episodes_finished
        assert run.exec_journal["exec_started"] == run.exec_journal["exec_completed"] > 0
    solo, swarm, notes = report.runs
    assert [r.metrics["best_score"].value for r in report.runs] == [0.8, 0.7, 0.5]
    assert swarm.metrics["duplicate_patch_rate"].detail == {"repeats": 1, "proposals": 3}
    assert solo.recorded_spend_usd == approx(0.002)
    assert (solo.frontier, swarm.frontier, notes.frontier) == ("censored", "censored", "reached")
    reached = notes.metrics["time_to_frontier_s"].value
    assert reached is not None and notes.elapsed_s is not None and 0 <= reached <= notes.elapsed_s
    assert report.winner is None


@pytest.mark.slow
def test_real_timeout_and_swapped_ledger_do_not_pair(tmp_path: Path) -> None:
    for arm in (*ARMS, "other"):
        _fleet(tmp_path / arm, ["6"], timed_out=arm == "swarm")
    inputs = [RunInput("b0", arm, tmp_path / arm) for arm in ARMS]
    (tmp_path / "solo" / "telemetry.sqlite").unlink()
    report = analyze(inputs)
    assert run_of(report, "solo").usable and run_of(report, "swarm-notes").usable
    assert run_of(report, "swarm").exclusions == (
        "errors or timeouts left the run without usable evidence",
    )
    assert comparison(report, "best_score", "solo", "swarm-notes").pairs == 1
    _replace_ledger(tmp_path / "solo", tmp_path / "other")
    report = analyze(inputs)
    expected = "ledger does not hold exactly the attempts this run submitted"
    assert expected in run_of(report, "solo").exclusions
    assert comparison(report, "best_score", "solo", "swarm-notes").pairs == 0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", list(MetricDirection))
def test_direction_time_and_censoring(tmp_path: Path, direction: MetricDirection) -> None:
    problem = _make_problem(direction=direction)
    sign = 1 if direction is MetricDirection.MAXIMIZE else -1

    def plans(arm: str, _: int) -> Plan:
        gains = {"solo": [0.1], "swarm": [0.1, 0.3], "swarm-notes": [0.3]}[arm]
        return Plan(
            [
                Episode(1 + sign * gain, patch=str(i), at=20.0 * (i + 1))
                for i, gain in enumerate(gains)
            ],
            problem=problem,
        )

    report = analyze(study(tmp_path, plans))
    solo, swarm, notes = (run_of(report, arm) for arm in ARMS)
    assert report.direction == direction.value
    assert solo.frontier_target == approx(1 + sign * 0.3)
    assert (solo.frontier, solo.censored_at_s) == ("censored", 100.0)
    assert solo.metrics["time_to_frontier_s"].value is None
    assert "censored" in (solo.metrics["time_to_frontier_s"].reason or "")
    assert swarm.metrics["time_to_frontier_s"].value == 40.0
    assert notes.metrics["time_to_frontier_s"].value == 20.0
    assert solo.metrics["score_per_dollar"].value == approx(1.0)
    assert notes.metrics["score_per_dollar"].value == approx(3.0)
    assert comparison(report, "best_score").mean_advantage == approx(-0.2)
    time = comparison(report, "time_to_frontier_s")
    assert (time.first_better, time.second_better, time.mean_advantage) == (0, 1, None)
    assert report.arms[0].frontier_censored == 1
    assert "censored" in cd.render_markdown(report)


def test_order_hidden_by_censoring_is_a_tie(tmp_path: Path) -> None:
    def plans(arm: str, _: int) -> Plan:
        if arm == "solo":  # Stopped at 30 s, before the other arm got there at 60 s.
            return Plan([Episode(0.9, at=5)], length=30)
        return Plan([Episode(0.5, at=60)])

    time = comparison(analyze(study(tmp_path, plans)), "time_to_frontier_s")
    assert (time.first_better, time.second_better, time.ties) == (0, 0, 1)


def test_budget_curve_and_matched_spend(tmp_path: Path) -> None:
    def plans(arm: str, _: int) -> Plan:
        if arm == "solo":
            return Plan([Episode(0.9, cost=0.1)])
        return Plan([Episode(0.8, "3", cost=0.1), Episode(0.4, "4", at=30, cost=0.4)])

    report = analyze(study(tmp_path, plans))
    swarm = run_of(report, "swarm")
    assert [(round(p.spent_usd, 6), p.best_score) for p in swarm.score_vs_budget] == [
        (0.0, 1.0),
        (0.1, 0.8),
        (0.5, 0.4),
        (0.5, 0.4),
    ]
    # Compared at the 0.1 USD that the cheapest arm spent, not at the end.
    assert swarm.metrics["score_at_matched_spend"].value == 0.8
    assert run_of(report, "solo").metrics["score_at_matched_spend"].value == 0.9


def test_duplicate_and_dead_end_rates(tmp_path: Path) -> None:
    fail = Verdict.FAIL

    def plans(arm: str, _: int) -> Plan:
        if arm != "solo":
            return Plan([Episode(None)])
        return Plan(
            [
                Episode(0.5, "2"),
                Episode(None, "7", screened=True),
                Episode(None, "7", screened=True),
                Episode(None, "3", verdict=fail, reason="assert 12 failed at 0xabc"),
                Episode(None, "4", verdict=fail, reason="assert 99 failed at 0xdef"),
                Episode(None, "5", verdict=fail),
                Episode(None, "6", verdict=fail),
                Episode(None, "8", verdict=Verdict.TIMEOUT, reason="slow"),
                Episode(None, "9", verdict=Verdict.TIMEOUT, reason="slow"),
                Episode(None),
            ]
        )

    report = analyze(study(tmp_path, plans))
    metrics = run_of(report, "solo").metrics
    assert metrics["duplicate_patch_rate"].detail == {"repeats": 1, "proposals": 9}
    # Unexplained failures of different patches, and timeouts, are not known dead ends.
    assert metrics["dead_end_repeat_rate"].detail == {"repeats": 1, "dead_ends": 4, "episodes": 10}
    assert metrics["dead_end_repeat_rate"].value == 0.1
    quiet = run_of(report, "swarm").metrics
    assert quiet["duplicate_patch_rate"].value is None
    assert quiet["duplicate_patch_rate"].reason == "no patch was proposed"
    assert quiet["dead_end_repeat_rate"].value == 0


def test_witness_wait_is_null_without_timings(tmp_path: Path) -> None:
    timings = {"solo": None, "swarm": (30.0, 10.0), "swarm-notes": (0.0, 0.0)}
    report = analyze(study(tmp_path, lambda arm, _: Plan(admission=timings[arm])))
    waits = [run_of(report, arm).metrics["witness_wait_fraction"] for arm in ARMS]
    assert [w.value for w in waits] == [None, 0.75, None]
    assert "witness-admission-dir" in (waits[0].reason or "")
    assert waits[2].reason == "no Witness call was made"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("held", "reserved ceiling"),
        ("unknown-source", "reserved ceiling"),
        ("unexplained", "disagree"),
        ("no-telemetry", "cost source unknown"),
        ("no-status", "cannot be ruled out"),
        ("free", "spend is zero"),
    ],
)
def test_unknown_cost_makes_dollar_metrics_null(tmp_path: Path, change: str, reason: str) -> None:
    def plans(arm: str, _: int) -> Plan:
        if arm != "solo":
            return Plan()
        source = {"held": "held", "unknown-source": "", "free": "free"}.get(change, "pricing")
        return Plan(
            [Episode(source=source, cost=0.0 if change == "free" else 0.1)],
            unexplained=0.2 if change == "unexplained" else 0.0,
        )

    inputs = study(tmp_path, plans)
    drop = {"no-telemetry": "telemetry.sqlite", "no-status": "status.json"}.get(change)
    if drop:
        (inputs[0].path / drop).unlink()
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.metrics["score_per_dollar"].value is None
    assert reason in (solo.metrics["score_per_dollar"].reason or "")
    assert solo.metrics["best_score"].value == 0.5
    assert solo.recorded_spend_usd == (0.0 if change == "free" else 0.1)
    if change != "free":
        assert solo.metrics["score_at_matched_spend"].value is None
        # The other two arms still share a spend of their own.
        assert run_of(report, "swarm").metrics["score_at_matched_spend"].value == 0.5


def test_replicate_time_needs_telemetry(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(replicates=3)]))
    assert run_of(analyze(inputs), "solo").metrics["time_to_frontier_s"].value == 10.0
    (inputs[0].path / "telemetry.sqlite").unlink()
    time = run_of(analyze(inputs), "solo").metrics["time_to_frontier_s"]
    assert time.value is None and "repeats an earlier receipt" in (time.reason or "")


@pytest.mark.parametrize("same_base", [True, False])
def test_arm_without_submissions_is_described_but_not_paired(
    tmp_path: Path, same_base: bool
) -> None:
    other = _make_problem(base_sha="a" * 40 if same_base else "b" * 40)
    report = analyze(
        study(
            tmp_path,
            lambda arm, _: Plan([Episode(None)], problem=other) if arm == "solo" else Plan(),
        )
    )
    solo = run_of(report, "solo")
    # Nothing recorded can tell the two cases apart, so neither may pair.
    assert solo.usable and solo.problem_sha256 is None and solo.problem_id == other.problem_id
    assert solo.metrics["best_score"].value == 1.0 and solo.frontier == "censored"
    result = comparison(report, "best_score")
    assert result.pairs == 0 and "holds no problem spec" in result.unpaired[0].reason
    assert comparison(report, "best_score", "swarm", "swarm-notes").pairs == 1


# ---------------------------------------------------------------------------
# Pairing and statistics
# ---------------------------------------------------------------------------


def _scores(better: str | None, blocks: int, tmp: Path) -> Report:
    def plans(arm: str, block: int) -> Plan:
        base = 0.5 + block / 100
        return Plan([Episode(base - 0.1 if arm == better else base)])

    return analyze(study(tmp, plans, blocks))


def test_winner_needs_eight_blocks_and_both_comparisons(tmp_path: Path) -> None:
    report = _scores("swarm", 8, tmp_path / "eight")
    result = comparison(report, "best_score")
    # Two-sided exact sign flip: 2/256, then Holm over three comparisons.
    assert result.p_value == 2 / 256 and result.p_holm == approx(3 * 2 / 256)
    assert result.conclusion == "difference_detected" and result.winner == "swarm"
    assert result.mean_advantage == approx(-0.1)
    low, high = result.bootstrap_ci95
    assert low <= -0.1 + 1e-9 and high >= -0.1 - 1e-9 and high < 0
    tie = comparison(report, "best_score", "solo", "swarm-notes")
    assert (tie.p_value, tie.p_holm, tie.conclusion) == (1, 1, "no_significant_difference")
    assert report.winner == "swarm"
    speed = comparison(report, "time_to_frontier_s")
    assert speed.exploratory and speed.conclusion == "difference_detected" and speed.winner is None

    few = _scores("swarm", 7, tmp_path / "seven")
    assert few.winner is None
    for item in few.comparisons:
        assert item.conclusion == "insufficient_pairs"
        assert item.p_value is item.p_holm is item.winner is item.bootstrap_ci95 is None
    assert "no overall winner" in cd.render_markdown(few)


def test_many_episodes_in_one_run_are_one_observation(tmp_path: Path) -> None:
    def plans(arm: str, _: int) -> Plan:
        step = 0.02 if arm == "swarm" else 0.01
        return Plan([Episode(1 - step * i, str(i), at=i) for i in range(1, 21)])

    report = analyze(study(tmp_path, plans))
    assert {c.pairs for c in report.comparisons if c.metric != "witness_wait_fraction"} == {1}
    assert {c.conclusion for c in report.comparisons} == {"insufficient_pairs"}


def test_missing_arm_is_unpaired_and_withholds_the_result(tmp_path: Path) -> None:
    def plans(arm: str, block: int) -> Plan:
        return Plan([Episode(0.4 if arm == "swarm" else 0.5 + block / 100)])

    inputs = study(tmp_path, plans, 9)
    # Drop solo from b0 and swarm from b8. Equal run counts must not be zipped together.
    kept = [i for i in inputs if (i.block, i.arm) not in {("b0", "solo"), ("b8", "swarm")}]
    result = comparison(analyze(kept), "best_score")
    assert result.pairs == 7 and {u.block for u in result.unpaired} == {"b0", "b8"}
    kept = [i for i in inputs if (i.block, i.arm) != ("b0", "solo")]
    report = analyze(kept)
    result = comparison(report, "best_score")
    assert result.pairs == 8 and result.p_value is not None
    assert result.conclusion == "withheld" and result.winner is report.winner is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"cap": 9.0}, "budget cap"),
        ({"problem": _make_problem(base_sha="b" * 40)}, "problem spec"),
        ({"floor": "replicated", "episodes": [Episode(None, verdict=Verdict.FAIL)]}, "floor"),
        ({"floor": "imaginary"}, "floor is not known"),
    ],
)
def test_runs_must_match_to_pair(tmp_path: Path, change: dict[str, Any], reason: str) -> None:
    report = analyze(study(tmp_path, lambda arm, _: Plan(**change) if arm == "swarm" else Plan()))
    result = comparison(report, "best_score")
    assert result.pairs == 0 and reason in result.unpaired[0].reason
    assert comparison(report, "best_score", "solo", "swarm-notes").pairs == 1


def test_different_fallback_baselines_do_not_pair(tmp_path: Path) -> None:
    problem = _make_problem(baseline_metric=None)

    def plans(arm: str, _: int) -> Plan:
        return Plan(problem=problem, fallback=2.0 if arm == "swarm" else 1.0)

    report = analyze(study(tmp_path, plans))
    solo, swarm = run_of(report, "solo"), run_of(report, "swarm")
    assert (solo.baseline_score, swarm.baseline_score) == (1.0, 2.0)
    assert solo.problem_sha256 == swarm.problem_sha256
    assert "baseline" in comparison(report, "best_score").unpaired[0].reason
    assert comparison(report, "best_score", "solo", "swarm-notes").pairs == 1


@pytest.mark.parametrize(
    ("change", "excluded"),
    [
        ({"stop": "board integrity failure"}, "stopped before"),
        ({"stop": "signal 15"}, "stopped before"),
        ({"stop": ""}, "stopped before"),
        ({"target": 5}, "do not match the episode target"),
        ({"broken": 1}, "without usable evidence"),
        ({"episodes": []}, "no episode finished"),
        ({"episodes": [Episode(None, verdict=Verdict.TIMEOUT)]}, "without usable evidence"),
        ({"episodes": [Episode(None, verdict=Verdict.ERROR)]}, "without usable evidence"),
        ({"episodes": [Episode(None, screened=True, scan_timeout=True)]}, "without usable"),
        ({"episodes": [Episode(0.3, at=200)]}, "after the run ended"),
        ({"episodes": [Episode(0.3, at=-60)]}, "before the run started"),
        ({"episodes": [Episode(None, verdict=Verdict.FAIL)]}, None),
        # The runner counts an error here, but the submitted patch was still judged.
        ({"episodes": [Episode(errored=True)]}, None),
        ({"stop": "cluster budget exhausted", "target": 5}, None),
        ({"stop": "budget exhausted before first call", "target": 5}, None),
        ({"broken": 1, "episodes": [Episode(), Episode(0.4, "3")]}, None),
    ],
)
def test_abnormal_runs_are_described_but_never_paired(
    tmp_path: Path, change: dict[str, Any], excluded: str | None
) -> None:
    report = analyze(
        study(tmp_path, lambda arm, _: Plan(**change) if arm == "solo" else Plan(), blocks=8)
    )
    solo = run_of(report, "solo")
    assert solo.metrics["best_score"].value is not None
    result = comparison(report, "best_score")
    if excluded is None:
        assert solo.usable and result.pairs == 8
    else:
        assert any(excluded in text for text in solo.exclusions)
        assert result.pairs == 0 and result.winner is report.winner is None


@pytest.mark.parametrize("submitted", [False, True])
def test_copied_runs_without_telemetry_are_not_pairs(tmp_path: Path, submitted: bool) -> None:
    def plans(arm: str, block: int) -> Plan:
        score = {"solo": 0.6 if submitted else None, "swarm": 0.4}.get(arm, 0.6)
        return Plan([Episode(score)])

    inputs = study(tmp_path, plans, blocks=8)
    (inputs[0].path / "telemetry.sqlite").unlink()
    for item in inputs[3::3]:
        shutil.rmtree(item.path)
        shutil.copytree(inputs[0].path, item.path)
    report = analyze(inputs)
    copies = [run for run in report.runs if run.arm == "solo"]
    assert all("same evidence" in " ".join(run.exclusions) for run in copies)
    assert comparison(report, "best_score").pairs == 0 and report.winner is None


def test_copies_that_kept_different_files_are_still_copies(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(None)]), blocks=2)
    first, second = inputs[0].path, inputs[3].path
    shutil.rmtree(second)
    shutil.copytree(first, second)
    (first / "telemetry.sqlite").unlink()
    (second / "status.json").unlink()
    report = analyze(inputs)
    for block in ("b0", "b1"):
        assert any("same evidence" in t for t in run_of(report, "solo", block).exclusions)
    assert run_of(report, "swarm").usable


def test_ledger_without_the_submitted_attempts_is_excluded(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    (run / "telemetry.sqlite").unlink()
    shutil.rmtree(run / "ledger")
    ensure_ledger(run / "ledger", audit=True)
    assert any("exactly the attempts" in t for t in run_of(analyze(inputs), "solo").exclusions)


def test_run_without_leg_ids_has_no_identity(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(None)]))
    run = inputs[0].path
    (run / "telemetry.sqlite").unlink()
    (run / "status.json").unlink()
    _edit_log(run, legs=[])
    assert any("every episode" in t for t in run_of(analyze(inputs), "solo").exclusions)


def _replace_ledger(run: Path, other: Path) -> None:
    shutil.rmtree(run / "ledger")
    shutil.move(other / "ledger", run / "ledger")


@pytest.mark.parametrize("telemetry", [True, False])
@pytest.mark.parametrize("case", ["extra", "swapped", "both"])
def test_ledger_from_another_run_is_excluded(tmp_path: Path, case: str, telemetry: bool) -> None:
    silent = _make_problem(base_sha="b" * 40)

    def plans(arm: str, _: int) -> Plan:
        if case == "extra" and arm == "solo":
            return Plan([Episode(None)], problem=silent)
        return Plan()

    inputs = study(tmp_path, plans)
    run = inputs[0].path
    if not telemetry:
        (run / "telemetry.sqlite").unlink()
    if case == "both":  # The run's own attempt is there, and so is a foreign one.
        _submit(run / "ledger", Plan(), Episode(None, "9", verdict=Verdict.FAIL), 7, START + 20)
    else:  # Same best score, count and problem as the run it is swapped into.
        failed = [Episode(None, verdict=Verdict.FAIL)] if case == "extra" else [Episode()]
        _replace_ledger(run, write_run(tmp_path / "other", Plan(failed)))
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert any("exactly the attempts" in text for text in solo.exclusions)
    assert comparison(report, "best_score").pairs == 0
    assert comparison(report, "best_score", "swarm", "swarm-notes").pairs == 1


def test_every_publication_and_receipt_must_be_accounted_for(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    copy = "INSERT INTO batches SELECT 2, 'again', problem_id, attempt_id, receipt_ids, "
    _edit_db(
        inputs[0].path / "ledger/ledger.sqlite3",
        copy
        + """replace(replace(decision, '"promoted": true', '"promoted": false'),
        '"reference": 1.0', '"reference": 0.5') FROM batches""",
    )
    # A receipt for the same attempt that no publication names.
    ledger = inputs[1].path / "ledger/ledger.sqlite3"
    _submit(ledger.parent, Plan(), Episode(0.4), 0, START + 10)
    _edit_db(ledger, "DELETE FROM batches WHERE seq=2")
    report = analyze(inputs)
    assert any("exactly the attempts" in t for t in run_of(report, "solo").exclusions)
    assert run_of(report, "swarm").metrics["best_score"].value is None
    assert all(c.pairs == 0 for c in report.comparisons if c.metric == "best_score")


def test_screened_attempts_need_not_be_published(tmp_path: Path) -> None:
    report = analyze(
        study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(None, "7", screened=True)]))
    )
    assert run_of(report, "solo").usable and comparison(report, "best_score").pairs == 1


@pytest.mark.parametrize("same_id", [True, False])
@pytest.mark.parametrize("source", ["started", "finished", "snapshots"])
def test_second_process_in_the_directory_is_excluded(
    tmp_path: Path, source: str, same_id: bool
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan(), blocks=8)
    for item in inputs[::3]:
        if source == "snapshots":
            (item.path / "telemetry.sqlite").unlink()
            (item.path / "status.json.runs" / "0123abcd.json").write_text("{}")
            continue
        final = json.loads((item.path / "fleet_runner.log").read_text())
        extra = {"max_budget_usd": 5.0} if source == "started" else {"summary": final}
        with TelemetryStore(item.path / "telemetry.sqlite") as store:
            store.append(
                store.run_ids()[0] if same_id else "next-run",
                kind="run.lifecycle",
                tick=0,
                ts_ms=int((START + 120) * 1000),
                payload={"event": "run.lifecycle", "phase": source, **extra},
            )
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.metrics["best_score"].value == 0.5
    assert any("process" in text for text in solo.exclusions)
    assert comparison(report, "best_score").pairs == 0 and report.winner is None


def test_one_process_must_be_shown_not_assumed(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    (run / "telemetry.sqlite").rename(tmp_path / "kept")
    # One snapshot whose id matches the episodes stands in for telemetry.
    assert comparison(analyze(inputs), "best_score").pairs == 1
    snapshot = next((run / "status.json.runs").iterdir())
    snapshot.rename(snapshot.with_name("0123abcd.json"))
    assert any("do not belong" in t for t in run_of(analyze(inputs), "solo").exclusions)
    shutil.rmtree(run / "status.json.runs")
    assert any("only one process" in t for t in run_of(analyze(inputs), "solo").exclusions)
    # A damaged file may hide a restart, unlike one that was never written.
    (run / "telemetry.sqlite").write_bytes(b"junk")
    assert any("present but unusable" in t for t in run_of(analyze(inputs), "solo").exclusions)
    shutil.copy(tmp_path / "kept", run / "telemetry.sqlite")
    assert comparison(analyze(inputs), "best_score").pairs == 1


def test_episodes_of_two_processes_are_a_restart(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(None)]))
    run = inputs[0].path
    # Only the log is left, so nothing but the leg ids can show the second process.
    for name in ("telemetry.sqlite", "status.json"):
        (run / name).unlink()
    shutil.rmtree(run / "status.json.runs")
    legs = json.loads((run / "fleet_runner.log").read_text())["legs"]
    legs[1]["leg_id"] = legs[1]["leg_id"][:-15] + "0123abcd-000001"
    _edit_log(run, legs=legs)
    assert any("restarted" in text for text in run_of(analyze(inputs), "solo").exclusions)


def _rewrite_telemetry(run: Path, change: Callable[[SwarmEvent], dict[str, Any] | None]) -> None:
    """Store the same events again with some fields changed. None drops the event."""
    db = run / "telemetry.sqlite"
    with TelemetryStore(db) as store:
        events = list(store.iter_events(store.run_ids()[0]))
    db.unlink()
    with TelemetryStore(db) as store:
        for event in events:
            changes = change(event)
            if changes is None:
                continue
            fields: dict[str, Any] = {
                "run_id": event.run_id,
                "kind": event.kind,
                "tick": event.tick,
                "ts_ms": event.ts_ms,
                "payload": event.payload,
            }
            store.append(**(fields | changes))


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("late-turn", "after the run ended"),
        ("bad-cap", "present but unusable"),
        ("no-finish", "one start to one finish"),
        ("late-event", "one start to one finish"),
        ("other-id", "episodes do not belong"),
    ],
)
def test_telemetry_must_cover_this_run_and_nothing_else(
    tmp_path: Path, case: str, reason: str
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    db = inputs[0].path / "telemetry.sqlite"
    if case == "no-finish":  # The log still holds a clean final summary.
        _edit_db(db, "DELETE FROM events WHERE seq=(SELECT MAX(seq) FROM events)")
    elif case == "late-event":
        with TelemetryStore(db) as store:
            store.append(
                store.run_ids()[0],
                kind="llm.turn",
                tick=100,
                ts_ms=int((START + 100) * 1000),
                payload={"event": "llm.turn", "cost_usd": 0.0, "cost_source": "free"},
            )
    else:

        def change(event: SwarmEvent) -> dict[str, Any] | None:
            if case == "late-turn" and event.kind == "llm.turn":
                return {"ts_ms": event.ts_ms + 200_000}
            if case == "bad-cap" and event.payload.get("phase") == "started":
                return {"payload": event.payload | {"max_budget_usd": "5"}}
            return {"run_id": "other-run"} if case == "other-id" else {}

        _rewrite_telemetry(inputs[0].path, change)
    report = analyze(inputs)
    assert any(reason in text for text in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0


def test_late_receipt_is_found_without_telemetry(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=200)]))
    (inputs[0].path / "telemetry.sqlite").unlink()
    assert "evidence is dated after the run ended" in run_of(analyze(inputs), "solo").exclusions


def test_second_run_id_without_events_is_a_restart(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    _edit_db(inputs[0].path / "telemetry.sqlite", "INSERT INTO runs VALUES ('next-run', 1)")
    assert any("several run ids" in t for t in run_of(analyze(inputs), "solo").exclusions)


def test_malformed_fallback_baseline_is_not_an_absent_one(tmp_path: Path) -> None:
    problem = _make_problem(baseline_metric=None)
    inputs = study(tmp_path, lambda _a, _b: Plan(problem=problem, fallback=1.0))
    assert comparison(analyze(inputs), "best_score").pairs == 1
    for item in inputs[:2]:
        _edit_db(
            item.path / "ledger/ledger.sqlite3",
            """UPDATE batches SET decision=replace(decision, '"reference": 1.0', '"reference": "1"')""",
        )
    report = analyze(inputs)
    assert "ledger: unreadable or invalid" in run_of(report, "solo").warnings
    assert comparison(report, "best_score").pairs == 0


def test_run_without_a_clock_is_excluded(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    (inputs[0].path / "telemetry.sqlite").unlink()
    (inputs[0].path / "status.json").unlink()
    solo = run_of(analyze(inputs), "solo")
    assert "run start or end time is not recorded" in solo.exclusions


def test_unusable_snapshots_block_pairing_despite_telemetry(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    snapshots = inputs[0].path / "status.json.runs"
    (snapshots / "0123abcd.json").symlink_to(snapshots)
    report = analyze(inputs)
    assert any("snapshots are unusable" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0


@pytest.mark.parametrize(
    ("changes", "pairs"),
    [
        ({"episodes_target": "5"}, 0),
        ({"episodes_target": None}, 0),
        ({"episodes_target": 0}, 0),
        ({"episodes_target": True}, 0),
        ({"mode": None}, 0),
        ({"episodes_target": 1}, 0),
        ({"mode": "daemon"}, 0),
        ({"mode": "daemon", "episodes_target": None}, 1),
    ],
)
def test_episode_target_must_be_valid(tmp_path: Path, changes: dict[str, Any], pairs: int) -> None:
    # A daemon has no target. It ends on its budget, or it is excluded for its stop reason.
    two = [Episode(), Episode(None)]
    inputs = study(tmp_path, lambda _a, _b: Plan(two, stop="cluster budget exhausted"))
    _edit_status(inputs[0].path, lambda status: status.update(changes), both=True)
    report = analyze(inputs)
    assert run_of(report, "solo").usable is bool(pairs)
    assert comparison(report, "best_score").pairs == pairs


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"started_at": "2020-01-01T00:00:00"}, "status: unreadable"),
        ({"started_at": "2099-01-01T00:00:00+00:00"}, "contradict each other"),
        ({"updated_at": "2020-01-01T00:00:00+00:00"}, "contradict each other"),
        ({"budget": {"cap_usd": "5", "spent_usd": 0.1}}, "status: unreadable"),
    ],
)
def test_bad_clock_or_budget_blocks_pairing(
    tmp_path: Path, changes: dict[str, Any], expected: str
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    _edit_status(inputs[0].path, lambda status: status.update(changes))
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert any(expected in text for text in (*solo.exclusions, *solo.warnings))
    assert comparison(report, "best_score").pairs == 0


@pytest.mark.parametrize("field", ["errors", "verdicts", "timeout", "submitted", "legs"])
def test_summary_must_account_for_every_episode(tmp_path: Path, field: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(None)]))
    run = inputs[0].path
    (run / "telemetry.sqlite").unlink()
    (run / "fleet_runner.log").unlink()

    def edit(status: dict[str, Any]) -> None:
        summary = status["summary"]
        bad: dict[str, object] = {
            "errors": 3,
            "verdicts": {"pass": 2},
            "timeout": {"timeout": 1, "no_patch": 1},  # The runner would count an error.
            "submitted": 0,
            "legs": summary["legs"][:1],
        }
        summary["verdicts" if field == "timeout" else field] = bad[field]

    _edit_status(run, edit, both=True)
    solo = run_of(analyze(inputs), "solo")
    assert any("account for every episode" in text for text in solo.exclusions)


@pytest.mark.parametrize(
    ("best", "reason"),
    [
        ({"two-stage-test": 0.5, "second": 1.0}, "same single problem"),
        ({}, "same single problem"),
        ({"second": 0.5}, "same single problem"),
    ],
)
def test_run_must_name_the_problem_in_its_ledger(
    tmp_path: Path, best: dict[str, float], reason: str
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    (run / "telemetry.sqlite").unlink()
    (run / "fleet_runner.log").unlink()
    _edit_status(run, lambda status: status["summary"].update(best=best), both=True)
    report = analyze(inputs)
    assert any(reason in text for text in run_of(report, "solo").exclusions)
    assert comparison(report, "duplicate_patch_rate").pairs == 0


def test_excluded_run_does_not_set_the_target_or_spend(tmp_path: Path) -> None:
    def plans(arm: str, _: int) -> Plan:
        if arm == "solo":
            return Plan([Episode(0.1, cost=0.01)], stop="board integrity failure")
        return Plan([Episode(0.8), Episode(0.5, "3", at=30)])

    report = analyze(study(tmp_path, plans))
    swarm = run_of(report, "swarm")
    assert swarm.frontier_target == 0.5 and swarm.frontier == "reached"
    assert swarm.metrics["score_at_matched_spend"].value == 0.5


def _at(seconds: float) -> str:
    return datetime.fromtimestamp(START + seconds, UTC).isoformat()


@pytest.mark.parametrize(
    ("start", "end", "at", "reason"),
    [
        (0, 10, 80, "after the run ended"),  # The clocks overlap, the receipt fits only one.
        (0, 75, 80, "after the run ended"),  # Close enough for delivery lag, but not for this.
        (0, 105, 10, None),  # The final status was written 5 s after the finish was queued.
        (0, 140, 10, None),  # The same, too late to know how long the run was.
        (0, 105, 103, "after the run ended"),  # Within the status clock, after the finish.
        (5, 100, 50, "contradict each other"),
        (50, 20, 10, "contradict each other"),
        (0, 75, 70, None),  # Telemetry was delivered 25 s late.
        (0, 60, 10, None),  # Delivered 40 s late: the run counts, its times do not.
        (-300, 100, 10, None),  # The same for a runner that was slow to start work.
    ],
)
def test_evidence_must_fit_every_clock(
    tmp_path: Path, start: float, end: float, at: float, reason: str | None
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=at)]))
    times = {"started_at": _at(start), "updated_at": _at(end)}
    _edit_status(inputs[0].path, lambda status: status.update(times), both=True)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.metrics["best_score"].value == 0.5
    assert comparison(report, "best_score").pairs == int(reason is None)
    if reason is None:
        assert solo.usable
        reached = solo.metrics["time_to_frontier_s"]
        timed = start == 0 and 60 < end < 140
        assert reached.value == (at if timed else None)
        assert comparison(report, "time_to_frontier_s").pairs == int(timed)
        assert timed or "too far apart" in (reached.reason or "")
    else:
        assert any(reason in text for text in solo.exclusions)


@pytest.mark.parametrize("replicates", [1, 2])
def test_late_start_event_is_not_the_start_of_the_run(tmp_path: Path, replicates: int) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=10, replicates=replicates)]))

    def delay(event: SwarmEvent) -> dict[str, Any]:
        """A consumer that is blocked until 15 s stamps everything queued before then late."""
        return {"ts_ms": max(event.ts_ms, int((START + 15) * 1000))}

    _rewrite_telemetry(inputs[0].path, delay)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.usable and solo.elapsed_s == 100
    assert comparison(report, "best_score").pairs == 1
    reached = solo.metrics["time_to_frontier_s"]
    if replicates == 1:  # The receipt itself is dated.
        assert reached.value == 10
    else:
        assert reached.value is None and "delivered late" in (reached.reason or "")
    # Without a status there is no other start, and no pairing either.
    (inputs[0].path / "status.json").unlink()
    report = analyze(inputs)
    assert run_of(report, "solo").metrics["time_to_frontier_s"].value is None
    assert comparison(report, "best_score").pairs == 0


@pytest.mark.slow
def test_real_runner_with_a_blocked_telemetry_consumer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finishing = threading.Event()
    get, emit = queue.Queue[Any].get, _TelemetryWriter.emit

    def blocked_get(self: Any, *args: Any, **kwargs: Any) -> Any:
        item = get(self, *args, **kwargs)
        if threading.current_thread().name == "fleet-telemetry" and not finishing.is_set():
            assert finishing.wait(60)
            time.sleep(1.2)
        return item

    def watched_emit(self: Any, kind: str, payload: dict[str, object], **ids: Any) -> None:
        emit(self, kind, payload, **ids)
        if payload.get("phase") == "finished":
            finishing.set()

    inputs = [RunInput("b0", arm, tmp_path / arm) for arm in ARMS]
    for item in inputs[1:]:
        _fleet(item.path, ["6"])
    monkeypatch.setattr(queue.Queue, "get", blocked_get)
    monkeypatch.setattr(_TelemetryWriter, "emit", watched_emit)
    _fleet(inputs[0].path, ["7"])
    monkeypatch.undo()
    with TelemetryStore(inputs[0].path / "telemetry.sqlite") as store:
        started = next(iter(store.iter_events("fleet-solo"))).ts_ms / 1000
    status = json.loads((inputs[0].path / "status.json").read_text())
    assert started > datetime.fromisoformat(status["updated_at"]).timestamp() + 1
    report = analyze(inputs)
    assert run_of(report, "solo").usable and comparison(report, "best_score").pairs == 1


@pytest.mark.slow
def test_real_runner_with_a_delayed_final_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_status = FleetRunner.write_status

    def delayed(self: FleetRunner) -> None:
        if self._phase == "stopped":
            time.sleep(1.3)
        write_status(self)

    inputs = [RunInput("b0", arm, tmp_path / arm) for arm in ARMS]
    for item in inputs[1:]:
        _fleet(item.path, ["6"])
    monkeypatch.setattr(FleetRunner, "write_status", delayed)
    _fleet(inputs[0].path, ["7"])
    monkeypatch.undo()
    with TelemetryStore(inputs[0].path / "telemetry.sqlite") as store:
        finished = list(store.iter_events("fleet-solo"))[-1].ts_ms / 1000
    status = json.loads((inputs[0].path / "status.json").read_text())
    assert datetime.fromisoformat(status["updated_at"]).timestamp() > finished + 1
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.usable and not solo.warnings and solo.frontier == "censored"
    assert comparison(report, "best_score").pairs == 1
    assert comparison(report, "time_to_frontier_s").pairs == 1


@pytest.fixture(scope="module")
def real_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Real runs. In every solo run 7 is promoted, 5 is built on it, and 9 is screened out twice.

    ``solo-repeated`` has two checks per promotion with one shared receipt, as older ledgers do.
    ``solo-distinct`` has two checks per promotion with a receipt and a time each.
    """
    root = tmp_path_factory.mktemp("real")
    _fleet(root / "solo", ["7", "5", "9", "9"])
    _fleet(root / "solo-repeated", ["7", "5", "9", "9"], replicates=2)
    _share_receipts(root / "solo-repeated")
    _fleet(root / "solo-distinct", ["7", "5", "9", "9"], replicates=2, own_output=True)
    for metric in (0.7, 0.5):
        assert len(_checks(root / "solo-repeated", metric)) == 1
        first, last = _checks(root / "solo-distinct", metric)
        assert first.receipt_id != last.receipt_id and first.verified_at < last.verified_at
    for arm in ARMS[1:]:
        _fleet(root / arm, ["6", "9", "9"])
    return root


type Move = Callable[[Path], object]
SHIFT = 20.0


def _move_events(order: Callable[[list[SwarmEvent]], list[SwarmEvent]]) -> Move:
    """Store the same payloads in another order. The delivery times stay where they are."""

    def move(run: Path) -> None:
        with TelemetryStore(run / "telemetry.sqlite") as store:
            events = list(store.iter_events(store.run_ids()[0]))
        moved = order(list(events))
        assert len(moved) == len(events) and moved != events
        _rewrite_telemetry(
            run, lambda e: {"payload": moved[e.seq - 1].payload, "kind": moved[e.seq - 1].kind}
        )

    return move


def _find(events: Sequence[SwarmEvent], episode: int, name: str, phase: str | None = None) -> int:
    """Position of the first such event of an episode."""

    def matches(event: SwarmEvent) -> bool:
        payload = event.payload
        leg = str(payload.get("rollout_id") or payload.get("leg_id"))
        return leg.endswith(f"-{episode:06d}") and payload["event"] == name

    return next(
        i
        for i, event in enumerate(events)
        if matches(event) and phase in (None, event.payload.get("phase"))
    )


def _verdict_after_completion(events: list[SwarmEvent]) -> list[SwarmEvent]:
    verdict = events.pop(_find(events, 0, "oracle.verdict"))
    events.insert(_find(events, 1, "oracle.verdict"), verdict)
    return events


def _verdict_before_turns(events: list[SwarmEvent]) -> list[SwarmEvent]:
    verdict = events.pop(_find(events, 1, "oracle.verdict"))
    events.insert(_find(events, 1, "llm.turn"), verdict)
    return events


def _turn_after_verdict(events: list[SwarmEvent]) -> list[SwarmEvent]:
    turn = events.pop(_find(events, 0, "llm.turn"))
    events.insert(_find(events, 0, "oracle.verdict") + 1, turn)
    return events


def _next_turn_before_verdict(events: list[SwarmEvent]) -> list[SwarmEvent]:
    turn = events.pop(_find(events, 1, "llm.turn"))
    events.insert(_find(events, 0, "oracle.verdict"), turn)
    return events


def _next_session_and_turns_before_verdict(events: list[SwarmEvent]) -> list[SwarmEvent]:
    """The whole session of the seeded episode with its model turns, in order by itself."""
    first = _find(events, 1, "vm.session", "started")
    last = _find(events, 1, "vm.session", "deleted") + 1
    session = events[first:last]
    del events[first:last]
    at = _find(events, 0, "oracle.verdict")
    return [*events[:at], *session, *events[at:]]


def _next_session_start_before_verdict(events: list[SwarmEvent]) -> list[SwarmEvent]:
    """Only the start of that session. Its model turns stay behind the verdict."""
    start = events.pop(_find(events, 1, "vm.session", "started"))
    events.insert(_find(events, 0, "oracle.verdict"), start)
    return events


def _completion_first(events: list[SwarmEvent]) -> list[SwarmEvent]:
    leg = events.pop(_find(events, 0, "leg.completed"))
    events.insert(_find(events, 0, "llm.turn"), leg)
    return events


def _finish_first(events: list[SwarmEvent]) -> list[SwarmEvent]:
    return [events[0], events[-1], *events[1:-1]]


def _start_later(events: list[SwarmEvent]) -> list[SwarmEvent]:
    return [events[1], events[0], *events[2:]]


def _move_stamp(name: str, by: float, phase: str | None = None, episode: int | None = None) -> Move:
    """Shift the delivery time of one kind of event."""

    def change(event: SwarmEvent) -> dict[str, Any]:
        payload = event.payload
        if payload["event"] != name or phase not in (None, payload.get("phase")):
            return {}
        if episode is not None and not payload["rollout_id"].endswith(f"-{episode:06d}"):
            return {}
        return {"ts_ms": event.ts_ms + int(by * 1000)}

    return lambda run: _rewrite_telemetry(run, change)


def _later_tail(run: Path) -> None:
    """The queue stalls at the last promotion and never catches up with the status clock."""
    with TelemetryStore(run / "telemetry.sqlite") as store:
        events = list(store.iter_events(store.run_ids()[0]))
    at = events[_find(events, 1, "oracle.verdict")].seq
    _rewrite_telemetry(run, lambda e: {"ts_ms": e.ts_ms + (20_000 if e.seq >= at else 0)})


def _batches(run: Path) -> list[list[VerificationReceipt]]:
    """Receipts of every batch, in the order of the checks and with repeats."""
    with sqlite3.connect(run / "ledger/ledger.sqlite3") as db:
        rows = db.execute("SELECT id, body FROM records WHERE kind='receipts'").fetchall()
        batches = db.execute("SELECT receipt_ids FROM batches ORDER BY seq").fetchall()
    db.close()
    receipts = {key: VerificationReceipt.model_validate_json(body) for key, body in rows}
    return [[receipts[key] for key in json.loads(ids)] for (ids,) in batches]


def _checks(run: Path, metric: float) -> list[VerificationReceipt]:
    """Distinct receipts of the one batch with this score, in the order of the checks."""
    (batch,) = [batch for batch in _batches(run) if batch[0].metric_value == metric]
    return list({receipt.receipt_id: receipt for receipt in batch}.values())


def _share_receipts(run: Path) -> None:
    """Store equal checks the way ledgers did before receipts named their Witness run.

    Their receipts were identical, so one record stood for all of them, with the first time.
    """
    renamed: dict[str, str] = {}
    with sqlite3.connect(run / "ledger/ledger.sqlite3") as db:
        for batch in _batches(run):
            raw = batch[0].model_dump(mode="json")
            draft = VerificationReceipt.model_validate(
                {key: value for key, value in raw.items() if key not in ("run_id", "request_nonce")}
            )
            shared = draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})
            old = {receipt.receipt_id for receipt in batch}
            renamed |= dict.fromkeys(old, shared.receipt_id)
            db.executemany(
                "DELETE FROM records WHERE kind='receipts' AND id=?", [(k,) for k in old]
            )
            db.execute(
                "INSERT INTO records VALUES ('receipts', ?, ?)",
                (shared.receipt_id, LedgerStore.encode(shared)),
            )
            db.execute(
                "UPDATE batches SET receipt_ids=? WHERE attempt_id=?",
                (json.dumps([shared.receipt_id] * len(batch)), shared.attempt_id),
            )
    db.close()

    def rename(event: SwarmEvent) -> dict[str, Any]:
        named = event.payload.get("receipt_id")
        return {"payload": event.payload | {"receipt_id": renamed[named]}} if named else {}

    _rewrite_telemetry(run, rename)


def _move_receipt(
    metric: float, when: Callable[[Path, float], float], check: int | None = None
) -> Move:
    """Change only when one check was made, which its receipt id does not cover."""

    def move(run: Path) -> None:
        checks = _checks(run, metric)
        assert check is not None or len(checks) == 1
        receipt = checks[check or 0]
        moved = datetime.fromtimestamp(when(run, receipt.verified_at.timestamp()), UTC)
        body = LedgerStore.encode(receipt.model_copy(update={"verified_at": moved}))
        with sqlite3.connect(run / "ledger/ledger.sqlite3") as db:
            db.execute("UPDATE records SET body=? WHERE id=?", (body, receipt.receipt_id))
        db.close()

    return move


def _beside(metric: float, check: int, by: float) -> Callable[[Path, float], float]:
    """A time close to that of another check."""
    return lambda run, _: _checks(run, metric)[check].verified_at.timestamp() + by


def _run_start(run: Path, _: float) -> float:
    status = json.loads((run / "status.json").read_text())
    return datetime.fromisoformat(status["started_at"]).timestamp()


def _run_end(run: Path, _: float) -> float:
    status = json.loads((run / "status.json").read_text())
    return datetime.fromisoformat(status["updated_at"]).timestamp()


def _drop_verdicts(run: Path) -> None:
    _rewrite_telemetry(run, lambda e: None if e.payload["event"] == "oracle.verdict" else {})


def _move_attempt(run: Path) -> None:
    _edit_db(
        run / "ledger/ledger.sqlite3",
        """UPDATE records SET body=replace(body, '"created_at":"2', '"created_at":"1')
        WHERE kind='attempts'""",
    )


def _swap_batches(run: Path) -> None:
    _edit_db(
        run / "ledger/ledger.sqlite3",
        "UPDATE batches SET seq=-1 WHERE seq=1",
        "UPDATE batches SET seq=1 WHERE seq=2",
        "UPDATE batches SET seq=2 WHERE seq=-1",
    )


def _move_status(key: str, by: float, *, own: bool = False) -> Move:
    """Shift one time in status.json, or in the copy that the process kept."""

    def move(run: Path) -> None:
        path = _own(run) if own else run / "status.json"
        status = json.loads(path.read_text())
        moved = datetime.fromisoformat(status[key]).timestamp() + by
        status[key] = datetime.fromtimestamp(moved, UTC).isoformat()
        path.write_text(json.dumps(status))

    return move


def _reverse_log_legs(run: Path) -> None:
    legs = json.loads((run / "fleet_runner.log").read_text().splitlines()[-1])
    _set_log(run, json.dumps(legs | {"legs": legs["legs"][::-1]}))


def _without_snapshot(move: Move) -> Move:
    def both(run: Path) -> None:
        shutil.rmtree(run / "status.json.runs")
        move(run)

    return both


def _then(first: Move, second: Move) -> Move:
    def both(run: Path) -> None:
        first(run)
        second(run)

    return both


# What to move, in which run, and what has to happen: "excluded", "ledger" when the ledger is
# refused, "unchanged", or the metrics that are withheld. "either" depends on how long the first
# episode took: its receipt sets no metric, and is withheld only if it moves by over a second.
SPEND, TIME = "score_at_matched_spend", "time_to_frontier_s"
MOVES: dict[str, tuple[str, Move, str | set[str]]] = {
    # Ledger.
    "receipt-to-run-start": ("solo", _move_receipt(0.5, _run_start), {TIME}),
    "seed-receipt-to-run-start": ("solo", _move_receipt(0.7, _run_start), "either"),
    "receipt-to-run-end": ("solo", _move_receipt(0.5, _run_end), "excluded"),
    "seed-receipt-to-run-end": ("solo", _move_receipt(0.7, _run_end), "excluded"),
    "seed-receipt-to-run-end-without-verdicts": (
        "solo",
        _then(_drop_verdicts, _move_receipt(0.7, _run_end)),
        {TIME, SPEND},
    ),
    "repeated-receipt-to-run-start": ("solo-repeated", _move_receipt(0.5, _run_start), {TIME}),
    # The two checks of a promotion, each with its own receipt.
    "last-check-to-run-start": ("solo-distinct", _move_receipt(0.5, _run_start, -1), {TIME}),
    "last-check-before-first": (
        "solo-distinct",
        _move_receipt(0.5, _beside(0.5, 0, -0.01), -1),
        {TIME},
    ),
    "last-check-to-run-end": ("solo-distinct", _move_receipt(0.5, _run_end, -1), "excluded"),
    "first-check-to-run-start": ("solo-distinct", _move_receipt(0.5, _run_start, 0), {TIME}),
    "first-check-earlier": (
        "solo-distinct",
        _move_receipt(0.5, lambda _, old: old - 0.2, 0),
        "unchanged",
    ),
    "first-check-after-last": (
        "solo-distinct",
        _move_receipt(0.5, _beside(0.5, -1, 0.01), 0),
        {TIME},
    ),
    "first-check-to-run-end": ("solo-distinct", _move_receipt(0.5, _run_end, 0), "excluded"),
    "seed-last-check-to-run-start": ("solo-distinct", _move_receipt(0.7, _run_start, -1), {TIME}),
    "seed-first-check-after-last": (
        "solo-distinct",
        _move_receipt(0.7, _beside(0.7, -1, 0.01), 0),
        {TIME},
    ),
    "censored-receipt-to-run-start": ("swarm", _move_receipt(0.6, _run_start), "either"),
    "attempt-created": ("solo", _move_attempt, "ledger"),
    "publication-order": ("solo", _swap_batches, "ledger"),
    # Status and its snapshot.
    "status-start-earlier": ("solo", _move_status("started_at", -SHIFT), "excluded"),
    "status-start-later": ("solo", _move_status("started_at", 2), "excluded"),
    "status-end-earlier": ("swarm", _move_status("updated_at", -SHIFT), "excluded"),
    "status-end-slightly-earlier": ("swarm", _move_status("updated_at", -0.5), "bounded"),
    "status-end-later": ("swarm", _move_status("updated_at", SHIFT), {TIME}),
    "status-end-later-when-reached": ("solo", _move_status("updated_at", SHIFT), {TIME}),
    "snapshot-start": ("solo", _move_status("started_at", -SHIFT, own=True), "excluded"),
    "snapshot-end-earlier": ("swarm", _move_status("updated_at", -SHIFT, own=True), "unchanged"),
    "snapshot-end-later": ("swarm", _move_status("updated_at", SHIFT, own=True), "unchanged"),
    "only-status-start-earlier": (
        "solo",
        _without_snapshot(_move_status("started_at", -SHIFT)),
        {TIME},
    ),
    "only-status-start-later": (
        "solo",
        _without_snapshot(_move_status("started_at", 2)),
        "excluded",
    ),
    "only-status-end-later": (
        "swarm",
        _without_snapshot(_move_status("updated_at", SHIFT)),
        {TIME},
    ),
    # Delivery times.
    "start-event-earlier": ("solo", _move_stamp("run.lifecycle", -SHIFT, "started"), "excluded"),
    "start-event-later": ("solo", _move_stamp("run.lifecycle", SHIFT, "started"), "excluded"),
    "finish-event-earlier": ("swarm", _move_stamp("run.lifecycle", -SHIFT, "finished"), "excluded"),
    "finish-event-later": ("swarm", _move_stamp("run.lifecycle", SHIFT, "finished"), "unchanged"),
    "finish-event-far-later": ("swarm", _move_stamp("run.lifecycle", 40, "finished"), {TIME}),
    "verdict-event-earlier": ("solo", _move_stamp("oracle.verdict", -SHIFT), "excluded"),
    "verdict-event-later": ("solo", _move_stamp("oracle.verdict", 1.5, episode=0), "unchanged"),
    "repeated-verdict-event-later": (
        "solo-repeated",
        _move_stamp("oracle.verdict", 1.5, episode=1),
        {TIME},
    ),
    "repeated-queue-stalls": ("solo-repeated", _later_tail, {TIME}),
    # The last check has its own receipt, so the delivery of the verdict sets no time.
    "distinct-verdict-event-later": (
        "solo-distinct",
        _move_stamp("oracle.verdict", 1.5, episode=1),
        "unchanged",
    ),
    "distinct-queue-stalls": ("solo-distinct", _later_tail, "unchanged"),
    "turn-event-times": ("solo", _move_stamp("llm.turn", 0.5), "unchanged"),
    # Event order.
    "verdict-after-completion": ("solo", _move_events(_verdict_after_completion), {SPEND}),
    "verdict-before-turns": ("solo", _move_events(_verdict_before_turns), "excluded"),
    "turn-after-verdict": ("solo", _move_events(_turn_after_verdict), {SPEND}),
    "next-turn-before-verdict": ("solo", _move_events(_next_turn_before_verdict), {SPEND}),
    "next-session-with-turns-before-verdict": (
        "solo",
        _move_events(_next_session_and_turns_before_verdict),
        {SPEND},
    ),
    # Session starts are bounded only within their own episode. They feed no metric.
    "next-session-start-before-verdict": (
        "solo",
        _move_events(_next_session_start_before_verdict),
        "unchanged",
    ),
    "session-start-before-run-start": (
        "solo",
        _move_stamp("vm.session", -60, "started", 0),
        "unchanged",
    ),
    "completion-first": ("solo", _move_events(_completion_first), {SPEND}),
    "finish-first": ("solo", _move_events(_finish_first), "excluded"),
    "start-later": ("solo", _move_events(_start_later), "unchanged"),
    "leg-order-in-the-log": ("solo", _reverse_log_legs, "excluded"),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", MOVES)
def test_no_time_or_order_can_move_a_result_alone(
    tmp_path: Path, real_runs: Path, case: str
) -> None:
    where, move, expected = MOVES[case]
    solo = where if where.startswith("solo") else "solo"
    for arm in (solo, *ARMS[1:]):
        shutil.copytree(real_runs / arm, tmp_path / arm)
    inputs = [RunInput("b0", arm, tmp_path / (solo if arm == "solo" else arm)) for arm in ARMS]
    before = analyze(inputs)
    arm = "solo" if where == solo else where
    old = run_of(before, arm)
    assert all(run.usable and not run.warnings for run in before.runs)
    assert old.metrics[SPEND].value is not None
    assert old.frontier == ("reached" if arm == "solo" else "censored")
    move(tmp_path / where)
    after = analyze(inputs)
    new = run_of(after, arm)
    if expected == "excluded":
        assert not new.usable and new.exclusions
        assert comparison(after, "best_score", "solo", "swarm").pairs == 0
        return
    if expected == "ledger":
        assert any(text.startswith("ledger: ") for text in new.warnings)
        assert new.metrics["best_score"].value is None
        assert comparison(after, "best_score", "solo", "swarm").pairs == 0
        return
    assert new.usable, new.exclusions
    assert comparison(after, "best_score", "solo", "swarm").pairs == 1
    changed = {name for name, metric in new.metrics.items() if metric != old.metrics[name]}
    if expected == "bounded":  # Inside the slack: allowed to move by no more than the slack.
        assert old.elapsed_s is not None and new.elapsed_s is not None
        assert not changed and abs(new.elapsed_s - old.elapsed_s) <= 0.501
        return
    if expected == "either":
        assert changed <= {TIME}
    else:
        assert changed == (set() if expected == "unchanged" else expected)
    assert all(new.metrics[name].value is None and new.metrics[name].reason for name in changed)
    if TIME in changed:
        assert new.frontier == "unavailable" and new.censored_at_s is None
    else:
        assert (new.frontier, new.censored_at_s) == (old.frontier, old.censored_at_s)
    if new.elapsed_s != old.elapsed_s:
        assert new.elapsed_s is None and new.warnings
    others = [run for run in after.runs if run.arm != arm]
    if SPEND not in changed:
        assert others == [run for run in before.runs if run.arm != arm]


@pytest.mark.parametrize("replicates", [1, 2])
def test_late_finish_event_leaves_the_last_replicate_undated(
    tmp_path: Path, replicates: int
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=10, replicates=replicates)]))
    _edit_status(inputs[0].path, lambda s: s.update(updated_at=_at(95)), both=True)
    solo = run_of(analyze(inputs), "solo")
    assert solo.usable and solo.elapsed_s == 95
    assert solo.metrics["time_to_frontier_s"].value == (10 if replicates == 1 else None)


def test_delivery_times_alone_do_not_time_a_run(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    (inputs[0].path / "status.json").unlink()
    solo = run_of(analyze(inputs, target=0.5), "solo")
    assert solo.usable and solo.elapsed_s is None
    assert "only delivery times" in (solo.metrics["time_to_frontier_s"].reason or "")


def test_receipt_must_precede_the_telemetry_finish_too(tmp_path: Path) -> None:
    """The final status came later, and no event but the finish shows that the receipt is late."""
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=103)]))
    run = inputs[0].path
    _edit_status(run, lambda s: s.update(updated_at=_at(105)), both=True)

    def change(event: SwarmEvent) -> dict[str, Any] | None:
        if event.payload["event"] == "oracle.verdict":
            return None
        return {"ts_ms": min(event.ts_ms, int((START + 100) * 1000))}

    _rewrite_telemetry(run, change)
    assert run_of(analyze(inputs), "solo").exclusions == ("evidence is dated after the run ended",)


@pytest.mark.parametrize(("age", "pairs"), [(5.0, 1), (60.0, 0)])
def test_attempt_must_be_created_during_the_run(tmp_path: Path, age: float, pairs: int) -> None:
    report = analyze(
        study(tmp_path, lambda arm, _: Plan([Episode(age=age if arm == "solo" else 0.0)]))
    )
    assert comparison(report, "best_score").pairs == pairs
    early = "evidence is dated before the run started" in run_of(report, "solo").exclusions
    assert early is (pairs == 0)


@pytest.mark.parametrize("seeded", [True, False])
def test_mid_run_stall_shows_when_the_next_attempt_builds_on_it(
    tmp_path: Path, seeded: bool
) -> None:
    child = Episode(None, "4", at=20, verdict=Verdict.FAIL, seeded=seeded)
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=10, replicates=2), child]))

    def stall(event: SwarmEvent) -> dict[str, Any]:
        """Everything queued between 10 s and 25 s is delivered at 25 s."""
        late = START + 10 <= event.ts_ms / 1000 <= START + 25
        return {"ts_ms": int((START + 25) * 1000)} if late else {}

    _rewrite_telemetry(inputs[0].path, stall)
    solo = run_of(analyze(inputs), "solo")
    reached = solo.metrics["time_to_frontier_s"]
    assert solo.usable
    if seeded:  # The child was created at 20 s, so its seed was judged before that.
        assert reached.value is None and "delivered late" in (reached.reason or "")
    else:  # Nothing in the records shows this stall. The report says so.
        assert reached.value == 25
        assert any("make that time late" in note for note in analyze(inputs).notes)


def test_receipt_before_the_status_start_is_refused_without_telemetry(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(at=10)]))
    (inputs[0].path / "telemetry.sqlite").unlink()
    _edit_status(inputs[0].path, lambda s: s.update(started_at=_at(50)), both=True)
    assert "evidence is dated before the run started" in run_of(analyze(inputs), "solo").exclusions


def test_event_must_carry_its_own_sequence_number(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    swap = "CASE seq WHEN 2 THEN 3 ELSE 2 END"
    _edit_db(
        inputs[0].path / "telemetry.sqlite",
        "CREATE TABLE copy AS SELECT * FROM events WHERE seq IN (2, 3)",
        "DELETE FROM events WHERE seq IN (2, 3)",
        f"INSERT INTO events SELECT run_id, {swap}, tick, kind, event_json, event_sha256 FROM copy",
    )
    report = analyze(inputs)
    assert any("telemetry is present but unusable" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0


def test_backwards_status_clock_is_refused_without_telemetry(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    (run / "telemetry.sqlite").unlink()
    times = {"started_at": _at(50), "updated_at": _at(20)}
    _edit_status(run, lambda status: status.update(times), both=True)
    solo = run_of(analyze(inputs), "solo")
    assert any("contradict each other" in text for text in solo.exclusions)
    assert solo.elapsed_s is None


def _own(run: Path) -> Path:
    return next((run / "status.json.runs").iterdir())


@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": "other"},
        {"started_at": _at(-20)},
        {"mode": "daemon", "episodes_target": None},
        {"episodes_target": 5},
        {"budget": {"cap_usd": 9.0, "spent_usd": 0.1}},
        {"budget": {"cap_usd": 5.0, "spent_usd": 0.7}},
        {"evidence_floor": "replicated"},
        {"concurrency": 7},
    ],
)
@pytest.mark.parametrize("telemetry", [True, False])
def test_status_must_agree_with_the_process_snapshot(
    tmp_path: Path, changes: dict[str, Any], telemetry: bool
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    _own(run).write_text(json.dumps(json.loads(_own(run).read_text()) | changes))
    if not telemetry:
        (run / "telemetry.sqlite").unlink()
    report = analyze(inputs)
    assert any("contradict each other" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0


@pytest.mark.parametrize("telemetry", [True, False])
@pytest.mark.parametrize("text", ["junk", "{}", "[]"])
def test_snapshot_proves_nothing_unless_it_is_valid(
    tmp_path: Path, text: str, telemetry: bool
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    _own(run).write_text(text)
    if not telemetry:
        (run / "telemetry.sqlite").unlink()
    report = analyze(inputs)
    assert any("snapshots are unusable" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0


@pytest.mark.parametrize(
    "case",
    ["stale", "stale-foreign", "stale-attempt", "stale-problem", "final-differs", "stop-differs"],
)
def test_stale_snapshot_is_not_read_as_final(tmp_path: Path, case: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(None)]))
    own = _own(inputs[0].path)
    status = json.loads(own.read_text())
    summary = status["summary"]
    # The state after the first episode, which a slower thread may write last.
    summary.update(episodes_finished=1, legs=summary["legs"][:1], stop_reason="")
    summary.update(verdicts={"pass": 1}, cost_usd=0.1, best={"two-stage-test": 1.0})
    status["budget"]["spent_usd"] = 0.1
    if case != "final-differs":
        status["updated_at"] = _at(50)
    if case == "stale-foreign":
        summary["legs"][0]["leg_id"] = "fleet-other-0123abcd-000000"
    if case == "stale-attempt":
        summary["legs"][0]["attempt_id"] = "b" * 64
    if case == "stale-problem":
        summary["best"] = {"another": 1.0}
    if case == "stop-differs":
        status = json.loads(own.read_text())
        status["summary"]["stop_reason"] = "cluster budget exhausted"
    own.write_text(json.dumps(status))
    report = analyze(inputs)
    assert comparison(report, "best_score").pairs == int(case == "stale")
    assert run_of(report, "solo").episodes_finished == 2


@pytest.mark.parametrize("telemetry", [True, False])
@pytest.mark.parametrize("actual", [Verdict.TIMEOUT, Verdict.ERROR, Verdict.REJECTED_HOSTILE])
def test_summary_verdicts_must_match_the_ledger(
    tmp_path: Path, actual: Verdict, telemetry: bool
) -> None:
    def plans(arm: str, _: int) -> Plan:
        return Plan([Episode(None, verdict=actual if arm == "solo" else Verdict.FAIL)])

    inputs = study(tmp_path, plans)
    run = inputs[0].path
    claim = {"errors": 0, "verdicts": {"fail": 1}}
    _edit_status(run, lambda status: status["summary"].update(claim), both=True)
    _edit_log(run, **claim)
    if telemetry:

        def change(event: SwarmEvent) -> dict[str, Any]:
            if event.payload.get("phase") != "finished":
                return {}
            return {"payload": event.payload | {"summary": event.payload["summary"] | claim}}

        _rewrite_telemetry(run, change)
    else:
        (run / "telemetry.sqlite").unlink()
    report = analyze(inputs)
    assert any("disagree about the verdicts" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0
    # Honest failures are ordinary results.
    assert comparison(report, "best_score", "swarm", "swarm-notes").pairs == 1


def test_mixed_episodes_match_their_ledger(tmp_path: Path) -> None:
    mixed = [
        Episode(0.8),
        Episode(None, "4", verdict=Verdict.FAIL),
        Episode(None, "5", verdict=Verdict.TIMEOUT),
        Episode(None, "6", screened=True),
        Episode(None),
    ]
    report = analyze(study(tmp_path, lambda _a, _b: Plan(mixed)))
    solo = run_of(report, "solo")
    assert solo.usable and (solo.episodes_broken, solo.attempts_submitted) == (1, 3)
    assert comparison(report, "best_score").pairs == 1


def test_median_receipt_is_the_one_the_verdict_names(tmp_path: Path) -> None:
    """Three checks with different scores: the runner reports the middle one, not the first."""
    problem = _make_problem()

    def submit(root: Path, scores: Sequence[float]) -> str:
        ensure_ledger(root / "ledger", audit=True)
        _, recorded = _submit(
            root / "ledger", Plan(), Episode(scores[0], others=scores[1:]), 0, START
        )
        with cd._open_dir(root) as pinned:
            ledger = cd._read_ledger(pinned, EvidenceLevel.LIMITED)
        ((_, publication),) = ledger.publications
        assert publication.event["receipt_id"] == recorded.receipt.receipt_id
        assert publication.event["median"] == recorded.candidate.metric
        return recorded.receipt.receipt_id

    assert problem.baseline_metric == 1.0
    assert submit(tmp_path / "a", [0.3, 0.5, 0.4]) != submit(tmp_path / "b", [0.4, 0.5, 0.3])


@pytest.mark.parametrize(
    ("others", "alone"),
    [
        ((0.4, 0.6), True),  # The median is the score of the first check.
        ((0.5, 0.4), True),  # The second repeats the first, the last does not.
        ((0.4, 0.5), False),  # The last repeats the first, so its time is not stored.
    ],
)
def test_promotion_is_dated_by_its_last_check(
    tmp_path: Path, others: Sequence[float], alone: bool
) -> None:
    episode = Episode(0.5, others=others, gap=3, at=20)
    inputs = study(tmp_path, lambda _a, _b: Plan([episode]))
    solo = run_of(analyze(inputs), "solo")
    assert solo.usable and solo.metrics["best_score"].value == 0.5
    assert solo.metrics["time_to_frontier_s"].value == 20
    (inputs[0].path / "telemetry.sqlite").unlink()
    time = run_of(analyze(inputs), "solo").metrics["time_to_frontier_s"]
    assert time.value == (20 if alone else None)
    assert alone or "repeats an earlier receipt" in (time.reason or "")


def test_batch_verdict_is_the_first_one_that_is_not_a_pass(tmp_path: Path) -> None:
    mixed = [Episode(0.8), Episode(0.5, "3", second=Verdict.TIMEOUT)]
    report = analyze(study(tmp_path, lambda _a, _b: Plan(mixed)))
    solo = run_of(report, "solo")
    assert solo.usable and solo.episodes_broken == 1
    assert solo.metrics["best_score"].value == 0.8
    assert comparison(report, "best_score").pairs == 1


@pytest.mark.parametrize("changes", [{"errors": 1}, {"infra_error": True}])
def test_log_and_telemetry_must_agree_about_errors(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    _edit_log(inputs[0].path, **changes)
    report = analyze(inputs)
    assert any("disagree about the outcome" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score").pairs == 0


def test_hidden_breakage_shows_in_the_legs(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(None)] * 2, broken=2))
    claim = {"errors": 0, "verdicts": {"no_patch": 2}}
    for item in inputs:
        (item.path / "telemetry.sqlite").unlink()
        (item.path / "fleet_runner.log").unlink()
        _edit_status(item.path, lambda status: status["summary"].update(claim), both=True)
    solo = run_of(analyze(inputs), "solo")
    assert any("account for every episode" in text for text in solo.exclusions)


@pytest.mark.parametrize(
    "case", ["verdict", "score", "too-early", "problem", "episode", "journal", "repeated"]
)
def test_other_records_must_tell_the_same_story(tmp_path: Path, case: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(0.4, "3", at=20)]))
    run = inputs[0].path
    first: list[dict[str, Any]] = []

    def change(event: SwarmEvent) -> dict[str, Any]:
        payload = event.payload
        if payload["event"] == "oracle.verdict":
            first.append(payload)
            if case == "verdict":
                return {"payload": payload | {"verdict": "fail"}}
            if case == "score":
                return {"payload": payload | {"median": 0.1}}
            if case == "too-early":
                return {"ts_ms": event.ts_ms - 5000}
            if case == "repeated":
                return {"payload": first[0]}
        elif case == "problem" and payload.get("phase") == "started":
            return {"payload": payload | {"problems": ["another"]}}
        elif case == "episode" and payload["event"] == "llm.turn":
            return {"payload": payload | {"rollout_id": "fleet-other-0123abcd-000000"}}
        return {}

    if case == "journal":
        (run / "journals").mkdir()
        (run / "journals" / "fleet-other-0123abcd-000000.jsonl").write_text("")
    else:
        _rewrite_telemetry(run, change)
    report = analyze(inputs)
    assert not run_of(report, "solo").usable
    assert comparison(report, "best_score").pairs == 0


OTHER_LEG = "fleet-other-0123abcd-000000"


@pytest.mark.parametrize(
    ("kind", "changes"),
    [
        ("llm.turn", {"problem_id": "another"}),
        ("llm.turn", {"attempt_id": "b" * 64}),
        ("witness.screen", {"problem_id": "another"}),
        ("witness.screen", {"rollout_id": OTHER_LEG}),
        ("oracle.verdict", {"problem_id": "another"}),
        ("oracle.verdict", {"rollout_id": "LAST"}),
        ("oracle.verdict", {"receipt_id": "f" * 64}),
        ("oracle.verdict", {"metric_value": 0.1}),
        ("oracle.verdict", {"median": 0.1}),
        ("oracle.verdict", {"evidence_level": 4}),
        ("oracle.verdict", {"security_acceptance": False}),
        ("oracle.verdict", {"replicates": 3}),
        ("oracle.verdict", {"promoted": False}),
        ("leg.completed", {"problem_id": "another"}),
        ("leg.completed", {"leg_id": OTHER_LEG}),
        ("leg.completed", {"attempt_id": "b" * 64}),
        ("leg.completed", {"stop_reason": "worker_error"}),
        ("leg.completed", {"seed_attempt_id": "b" * 64, "parent_attempt_id": "b" * 64}),
        ("leg.completed", {"parent_attempt_id": "b" * 64}),
        ("frontier.update", {"problem_id": "another"}),
        ("frontier.update", {"best_attempt_id": "b" * 64}),
    ],
)
def test_one_wrong_identifier_in_an_event_blocks_the_pair(
    tmp_path: Path, kind: str, changes: dict[str, Any]
) -> None:
    episodes = [Episode(0.4), Episode(None, "7", screened=True)]
    inputs = study(tmp_path, lambda _a, _b: Plan(episodes))
    run = inputs[0].path
    last = json.loads((run / "status.json").read_text())["summary"]["legs"][-1]["leg_id"]
    changes = {key: last if value == "LAST" else value for key, value in changes.items()}
    assert comparison(analyze(inputs), "best_score").pairs == 1
    _rewrite_telemetry(
        run, lambda e: {"payload": e.payload | changes} if e.payload["event"] == kind else {}
    )
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert not solo.usable and solo.metrics["best_score"].value == 0.4
    assert comparison(report, "best_score").pairs == 0


@pytest.mark.parametrize("case", ["clean", "second-attempt", "second-episode", "parent", "niche"])
def test_each_identity_rule_works_alone(tmp_path: Path, case: str) -> None:
    """Every id used here exists or is unique, so only one rule can notice the conflict."""
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(None)]))
    run = inputs[0].path
    legs = json.loads((run / "status.json").read_text())["summary"]["legs"]
    attempt = legs[0]["attempt_id"]

    def change(event: SwarmEvent) -> dict[str, Any]:
        payload = event.payload
        episode = payload.get("rollout_id")
        if payload["event"] == "llm.turn":
            if case == "second-attempt" and episode == legs[0]["leg_id"]:
                return {"payload": payload | {"attempt_id": "b" * 64}}
            if case == "second-episode" and episode == legs[1]["leg_id"]:
                return {"payload": payload | {"attempt_id": attempt}}
        if payload["event"] == "leg.completed" and case == "parent":
            return {"payload": payload | {"parent_attempt_id": attempt}}
        if payload["event"] == "frontier.update":
            niche = {"event": "niche.inserted", "problem_id": payload["problem_id"]}
            return {"payload": niche | {"attempt_id": "b" * 64 if case == "niche" else attempt}}
        return {}

    _rewrite_telemetry(run, change)
    assert comparison(analyze(inputs), "best_score").pairs == int(case == "clean")


@pytest.mark.parametrize("source", ["log", "status"])
def test_one_wrong_seed_in_a_summary_blocks_the_pair(tmp_path: Path, source: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    legs = json.loads((run / "status.json").read_text())["summary"]["legs"]
    legs[0] |= {"seed_attempt_id": "b" * 64, "parent_attempt_id": "b" * 64}
    if source == "log":
        _edit_log(run, legs=legs)
    else:  # The only summary left, so nothing contradicts it but the ledger.
        (run / "telemetry.sqlite").unlink()
        (run / "fleet_runner.log").unlink()
        _edit_status(run, lambda status: status["summary"].update(legs=legs), both=True)
    assert comparison(analyze(inputs), "best_score").pairs == 0


@pytest.mark.parametrize("case", ["event", "log", "turns-moved"])
def test_spend_per_episode_must_agree(tmp_path: Path, case: str) -> None:
    """The total alone cannot show that spend moved between episodes, which bends the curve."""
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(cost=0.1), Episode(None, cost=0.3)]))
    run = inputs[0].path
    legs = json.loads((run / "status.json").read_text())["summary"]["legs"]

    def change(event: SwarmEvent) -> dict[str, Any]:
        payload = event.payload
        first = payload.get("rollout_id") == legs[0]["leg_id"]
        if case == "event" and payload["event"] == "leg.completed":
            return {"payload": payload | {"spent_usd": 50.0}}
        if case == "turns-moved" and payload["event"] == "llm.turn":
            return {"payload": payload | {"cost_usd": 0.3 if first else 0.1}}
        return {}

    if case == "log":
        _edit_log(run, legs=[legs[0] | {"spent_usd": 50.0}, legs[1]])
    else:
        _rewrite_telemetry(run, change)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.usable and comparison(report, "best_score").pairs == 1
    assert "what an episode spent" in (solo.metrics["score_per_dollar"].reason or "")
    assert solo.metrics["score_at_matched_spend"].value is None


@pytest.mark.parametrize(
    ("case", "value"),
    [("clean", 0.25), ("dropped", 0.25), ("more", None), ("extra", None), ("less", None)],
)
def test_witness_wait_events_must_fit_the_totals(
    tmp_path: Path, case: str, value: float | None
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan(admission=(100.0, 300.0)))
    run = inputs[0].path
    kept: list[SwarmEvent] = []

    def change(event: SwarmEvent) -> dict[str, Any] | None:
        if event.payload["event"] != "witness.admission":
            return {}
        kept.append(event)
        if case == "dropped" and len(kept) == 1:
            return None
        if case in ("more", "less"):
            wait = 999.0 if case == "more" else 1.0
            return {"payload": event.payload | {"queue_wait_ms": wait}}
        return {}

    _rewrite_telemetry(run, change)
    if case == "extra":  # More calls than the totals cover.
        timing = {"queue_wait_ms": 100, "verify_wall_ms": 300, "runs": 1}
        _edit_log(run, witness_admission=timing)
        _edit_status(
            run, lambda status: status["summary"].update(witness_admission=timing), both=True
        )

        def finish(event: SwarmEvent) -> dict[str, Any]:
            if event.payload.get("phase") != "finished":
                return {}
            summary = event.payload["summary"] | {"witness_admission": timing}
            return {"payload": event.payload | {"summary": summary}}

        _rewrite_telemetry(run, finish)
    solo = run_of(analyze(inputs), "solo")
    wait = solo.metrics["witness_wait_fraction"]
    assert solo.usable and wait.value == value
    assert value is not None or "contradict the final summary" in (wait.reason or "")


def test_ledger_parent_must_be_the_seed(tmp_path: Path) -> None:
    for arm in ARMS:
        _seeded_run(tmp_path / arm, wrong=arm == "solo")
    report = analyze([RunInput("b0", arm, tmp_path / arm) for arm in ARMS])
    assert any("which episode submitted" in t for t in run_of(report, "solo").exclusions)
    assert comparison(report, "best_score", "swarm", "swarm-notes").pairs == 1


def _seeded_run(path: Path, *, wrong: bool) -> None:
    """Two submissions, the second seeded by the first. ``wrong`` loses that in the legs."""
    write_run(path, Plan([Episode(0.8), Episode(0.5, "3", at=30, seeded=True)]))
    if not wrong:
        return

    def drop(raw: dict[str, Any]) -> dict[str, Any]:
        none = {"seed_attempt_id": None, "parent_attempt_id": None}
        return raw | {"legs": [leg | none for leg in raw["legs"]]}

    def change(event: SwarmEvent) -> dict[str, Any] | None:
        if event.payload["event"] == "leg.completed":
            return None
        if event.payload.get("phase") == "finished":
            return {"payload": event.payload | {"summary": drop(event.payload["summary"])}}
        return {}

    _rewrite_telemetry(path, change)
    _edit_log(path, **drop(json.loads((path / "fleet_runner.log").read_text())))
    _edit_status(path, lambda status: status.update(summary=drop(status["summary"])), both=True)


def test_absent_optional_fields_are_not_conflicts(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(0.7, "3", at=30)]))
    clean = run_of(analyze(inputs), "solo")
    optional = {"problem_id", "rollout_id", "receipt_id", "metric_value", "evidence_level"}
    optional |= {"security_acceptance", "replicates", "problems", "turn"}

    def strip(event: SwarmEvent) -> dict[str, Any] | None:
        payload = event.payload
        if payload["event"] == "leg.completed" or payload.get("promoted") is False:
            return None
        return {"payload": {k: v for k, v in payload.items() if k not in optional}}

    _rewrite_telemetry(inputs[0].path, strip)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.usable and comparison(report, "best_score").pairs == 1
    # A lost verdict that promoted nothing leaves the curve and spend as they were.
    assert solo.metrics == clean.metrics and solo.score_vs_budget == clean.score_vs_budget


@pytest.mark.parametrize(
    ("turns", "ordered"),
    [((0, 1), True), ((0, None), True), ((1, None), True), ((None, 3), True), ((1, 0), False)],
)
def test_model_turns_must_be_in_order(
    tmp_path: Path, turns: tuple[int | None, int | None], ordered: bool
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(cost=0.1), Episode(None, cost=0.1)]))
    run = inputs[0].path
    legs = json.loads((run / "status.json").read_text())["summary"]["legs"]
    # Give both turns to the first episode, which keeps every total but moves its spend.
    with TelemetryStore(run / "telemetry.sqlite") as store:
        events = list(store.iter_events(store.run_ids()[0]))
    at = next(i for i, e in enumerate(events) if e.payload["event"] == "llm.turn")
    first = events[at].payload | {"cost_usd": 0.05, "turn": turns[0]}
    (run / "telemetry.sqlite").unlink()
    with TelemetryStore(run / "telemetry.sqlite") as store:
        for index, event in enumerate(events):
            same: dict[str, Any] = {"tick": event.tick, "ts_ms": event.ts_ms, "kind": event.kind}
            payload = event.payload
            if index == at:
                store.append(event.run_id, payload=first, **same)
                payload = first | {"turn": turns[1]}
            store.append(event.run_id, payload=payload, **same)
    assert legs[0]["spent_usd"] == 0.1
    solo = run_of(analyze(inputs), "solo")
    assert solo.usable and bool(solo.score_vs_budget) is ordered
    assert ordered or "out of order" in (solo.score_vs_budget_reason or "")


def test_fields_listed_as_unchecked_change_nothing(tmp_path: Path) -> None:
    """Holds the module docstring to its claim that these fields are never read."""
    episodes = [
        Episode(0.5),
        Episode(None, "4", verdict=Verdict.FAIL, reason="assert 1"),
        Episode(None, "7", screened=True),
    ]
    inputs = study(tmp_path, lambda _a, _b: Plan(episodes, admission=(1.0, 3.0)))
    before = cd.render_json(analyze(inputs))
    run = inputs[0].path
    leg = {"leg_best": 0.01, "seed_score": 9.0, "improved": True}
    leg |= {"hint_tier": "bold", "handoff": "code+notes"}
    counters = {"passed": 9, "rejected": 9, "promoted": 9, "deferred": 9}
    counters["consecutive_scan_timeouts"] = 9

    def summary(raw: dict[str, Any]) -> dict[str, Any]:
        timing = raw["witness_admission"] | {"timeouts": 9, "retries_429": 9}
        legs = [item | leg for item in raw["legs"]]
        return raw | counters | {"legs": legs, "witness_admission": timing}

    unread: dict[str, dict[str, Any]] = {
        "leg.completed": leg | {"metric": 0.01, "promoted": True, "replicates": 9, "stalls": 9},
        "frontier.update": {"value": 0.01, "best_metric": 0.01, "marginal_delta": 9.0, "step": 77},
        "oracle.verdict": {"marginal_delta": 9.0, "reward": 9.0, "witness_node": "elsewhere"},
        "llm.turn": {"spend_provenance": "estimated", "turn_index": 9, "prompt_tokens": 9},
        "witness.admission": {"slot": 9, "vm_wall_ms": 9.0, "stage": "screen", "value": 9.0},
        "witness.screen": {"metric": 0.01, "reference": 9.0, "passed": True, "value": 9.0},
        "run.lifecycle": {"concurrency": 99, "nodes": 99, "healthy_nodes": 99},
    }

    def change(event: SwarmEvent) -> dict[str, Any]:
        payload = event.payload | unread[event.payload["event"]]
        if payload.get("phase") == "finished":
            payload["summary"] = summary(payload["summary"])
        ids = {"node_id": "x", "vm_id": "x", "agent_id": "x", "cohort": "x", "model_id": "x"}
        return {"payload": payload, "tick": event.tick + 9, "kind": "metric.sample", **ids}

    _rewrite_telemetry(run, change)
    _edit_log(run, **summary(json.loads((run / "fleet_runner.log").read_text())))
    _edit_status(
        run,
        lambda status: status.update(
            summary=summary(status["summary"]),
            nodes=[],
            cluster_state={},
            best_scope="x",
        ),
        both=True,
    )
    _edit_db(
        run / "ledger/ledger.sqlite3",
        """UPDATE batches SET decision=replace(decision, '"duplicate": false', '"duplicate": true')""",
    )
    assert cd.render_json(analyze(inputs)) == before


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("clean", None),
        ("escalated-dropped", None),
        ("rejected-dropped", "missing screened"),
        ("digest", "differs from the one"),
        ("not-escalated", "differs from the one"),
        ("twice", "exactly one episode"),
        ("no-episode", "exactly one episode"),
        ("escalated-rejection", "how its episode ended"),
    ],
)
def test_contradictory_screens_withhold_the_duplicate_rate(
    tmp_path: Path, case: str, reason: str | None
) -> None:
    episodes = [Episode(0.5), Episode(None, "7", screened=True), Episode(0.4, "3", at=30)]
    inputs = study(tmp_path, lambda _a, _b: Plan(episodes))
    run = inputs[0].path

    def change(event: SwarmEvent) -> dict[str, Any] | None:
        payload = event.payload
        if payload["event"] != "witness.screen":
            return {}
        if payload["escalated"]:
            if case == "escalated-dropped":
                return None
            if case == "digest":
                return {"payload": payload | {"patch_sha256": "a" * 64}}
            if case == "not-escalated":
                return {"payload": payload | {"escalated": False}}
            if case == "no-episode":
                return {"payload": {k: v for k, v in payload.items() if k != "rollout_id"}}
        elif case == "rejected-dropped":
            return None
        elif case == "escalated-rejection":
            return {"payload": payload | {"escalated": True}}
        return {}

    _screen_submissions(run, twice=case == "twice")
    _rewrite_telemetry(run, change)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    rate = solo.metrics["duplicate_patch_rate"]
    assert solo.usable and comparison(report, "best_score").pairs == 1
    if reason is None:
        assert rate.detail == {"repeats": 0, "proposals": 3}
    else:
        assert rate.value is None and reason in (rate.reason or "")
        assert comparison(report, "duplicate_patch_rate").pairs == 0


def _screen_submissions(run: Path, *, twice: bool = False) -> None:
    """Add the escalated screen that precedes each verdict when the runner screens."""
    db = run / "telemetry.sqlite"
    ledger = sqlite3.connect(run / "ledger/ledger.sqlite3")
    rows = ledger.execute("SELECT id, body FROM records WHERE kind='attempts'").fetchall()
    ledger.close()
    digests = {key: sha256_text(json.loads(body)["patch_diff"]) for key, body in rows}
    with TelemetryStore(db) as store:
        events = list(store.iter_events(store.run_ids()[0]))
    db.unlink()
    with TelemetryStore(db) as store:
        for event in events:
            same: dict[str, Any] = {"tick": event.tick, "ts_ms": event.ts_ms}
            if event.payload["event"] == "oracle.verdict":
                screen = {key: event.payload[key] for key in ("rollout_id", "problem_id")}
                screen |= {"event": "witness.screen", "attempt_id": event.payload["attempt_id"]}
                screen |= {"patch_sha256": digests[screen["attempt_id"]], "escalated": True}
                for _ in range(1 + twice):
                    store.append(event.run_id, kind="metric.sample", payload=screen, **same)
            store.append(event.run_id, kind=event.kind, payload=event.payload, **same)


def test_screen_before_a_failed_submission(tmp_path: Path) -> None:
    """A patch that was screened, then lost to an error, counts only when its screen is there."""
    episodes = [Episode(0.5), Episode(None, "2", screened=True)]
    inputs = study(tmp_path, lambda _a, _b: Plan(episodes))
    run = inputs[0].path
    claim = {"verdicts": {"pass": 1, "worker_error": 1}, "errors": 1}

    def fail(raw: dict[str, Any]) -> dict[str, Any]:
        return (
            raw
            | claim
            | {"legs": [raw["legs"][0], raw["legs"][1] | {"stop_reason": "worker_error"}]}
        )

    def change(event: SwarmEvent) -> dict[str, Any]:
        payload = event.payload
        if payload.get("phase") == "finished":
            return {"payload": payload | {"summary": fail(payload["summary"])}}
        if payload["event"] == "witness.screen":
            return {"payload": payload | {"escalated": True}}
        if payload["event"] == "leg.completed" and payload["attempt_id"] is None:
            return {"payload": payload | {"stop_reason": "worker_error"}}
        return {}

    _rewrite_telemetry(run, change)
    _edit_log(run, **fail(json.loads((run / "fleet_runner.log").read_text())))
    _edit_status(run, lambda status: status.update(summary=fail(status["summary"])), both=True)
    solo = run_of(analyze(inputs), "solo")
    assert solo.usable
    assert solo.metrics["duplicate_patch_rate"].detail == {"repeats": 1, "proposals": 2}

    def lose_screen(event: SwarmEvent) -> dict[str, Any]:
        """Leave only the announcement, as when every screen event was dropped."""
        if event.payload["event"] != "witness.screen":
            return {}
        return {"payload": event.payload | {"event": "oracle.started"}}

    _rewrite_telemetry(run, lose_screen)
    rate = run_of(analyze(inputs), "solo").metrics["duplicate_patch_rate"]
    assert rate.value is None and "missing screened" in (rate.reason or "")
    (run / "telemetry.sqlite").unlink()
    rate = run_of(analyze(inputs), "solo").metrics["duplicate_patch_rate"]
    assert rate.value is None and "need telemetry" in (rate.reason or "")


def test_dropped_verdict_event_costs_the_curve_not_the_pair(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    _rewrite_telemetry(
        inputs[0].path, lambda e: None if e.payload["event"] == "oracle.verdict" else {}
    )
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.usable and solo.score_vs_budget == ()
    assert solo.score_vs_budget_reason == "a promotion is missing from telemetry"
    assert comparison(report, "best_score").pairs == 1
    assert comparison(report, "score_at_matched_spend").pairs == 0
    assert any("leaves no gap" in note for note in report.notes)
    assert any("not authenticated" in note for note in report.notes)


def test_ledger_decisions_must_follow_from_each_other(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(), Episode(0.4, "3")]))
    _edit_db(
        inputs[0].path / "ledger/ledger.sqlite3",
        """UPDATE batches SET decision=replace(decision, '"reference": 0.5', '"reference": 0.7')""",
    )
    report = analyze(inputs)
    assert any("score to beat" in text for text in run_of(report, "solo").warnings)
    assert comparison(report, "best_score").pairs == 0


THIRD_ARMS = [
    "absent",
    "excluded",
    "no-submission",
    "other-base",
    "other-cap",
    "other-floor",
    "other-baseline",
    "unknown-floor",
    "missing-status",
    "missing-ledger",
    "unknown-cost",
    "no-curve",
]


@pytest.mark.parametrize("case", THIRD_ARMS)
def test_third_arm_never_moves_a_healthy_pair(tmp_path: Path, case: str) -> None:
    problem = _make_problem(baseline_metric=None)

    def plans(arm: str, _: int) -> Plan:
        if arm != "solo":
            last = 0.5 if arm == "swarm" else 0.6
            return Plan([Episode(0.8), Episode(last, "3", at=30)], problem=problem, fallback=1.0)
        plan = Plan([Episode(0.1, cost=0.01)], problem=problem, fallback=1.0)
        if case == "excluded":
            plan.stop = "board integrity failure"
        elif case == "no-submission":
            plan.episodes, plan.fallback = [Episode(None, cost=0.01)], 0.1
        elif case == "other-base":
            plan.problem = _make_problem(baseline_metric=None, base_sha="b" * 40)
        elif case == "other-cap":
            plan.cap = 9.0
        elif case == "other-floor":
            plan.episodes, plan.floor = (
                [Episode(None, cost=0.01, verdict=Verdict.FAIL)],
                "replicated",
            )
        elif case == "other-baseline":
            plan.fallback = 2.0
        elif case == "unknown-floor":
            plan.floor = "junk"
        elif case == "unknown-cost":
            plan.episodes = [Episode(0.9, cost=0.01, source="held")]
        elif case == "no-curve":
            plan.episodes = [Episode(0.9, cost=0.01)]
        return plan

    inputs = study(tmp_path, plans)
    run = inputs[0].path
    if case == "missing-status":
        (run / "status.json").unlink()
    elif case == "missing-ledger":
        shutil.rmtree(run / "ledger")
    elif case == "no-curve":  # Its spend is known, but not its score at any spend.
        _rewrite_telemetry(run, lambda e: None if e.payload["event"] == "oracle.verdict" else {})
    report = analyze(inputs[1:] if case == "absent" else inputs, arms=ARMS)
    swarm, notes = run_of(report, "swarm"), run_of(report, "swarm-notes")
    assert (swarm.frontier_target, notes.frontier_target) == (0.5, 0.5)
    assert (swarm.frontier, notes.frontier) == ("reached", "censored")
    spend = "score_at_matched_spend"
    assert (swarm.metrics[spend].value, notes.metrics[spend].value) == (0.5, 0.6)
    assert swarm.metrics[spend].detail == {"spend_usd": 0.2}
    for metric in ("best_score", "time_to_frontier_s", spend):
        assert comparison(report, metric, "swarm", "swarm-notes").pairs == 1
    assert comparison(report, spend).pairs == 0


def test_one_arm_does_not_set_a_shared_target_alone(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    (inputs[0].path / "status.json").unlink()
    _edit_log(inputs[2].path, best={"two-stage-test": 0.1})  # Conflicting, so not usable.
    swarm = run_of(analyze(inputs), "swarm")
    assert (swarm.frontier, swarm.frontier_target) == ("unavailable", None)
    assert swarm.metrics["score_at_matched_spend"].value is None
    assert swarm.metrics["best_score"].value == 0.5


def test_no_submissions_and_broken_episodes_are_prominent(tmp_path: Path) -> None:
    def plans(arm: str, _: int) -> Plan:
        if arm == "solo":
            return Plan([Episode(None)])
        return Plan([Episode(), Episode(0.4, "3")], broken=int(arm == "swarm"))

    report = analyze(study(tmp_path, plans))
    data, page = json.loads(cd.render_json(report)), cd.render_markdown(report)
    assert len(data["notices"]) == 1 and "submitted nothing in 1 of 1 runs" in data["notices"][0]
    assert "Newer runs record problem_digest in status.json" in data["notices"][0]
    assert "can contradict a spec but not replace one" in data["notices"][0]
    assert any("problem_digest in status.json" in note for note in data["notes"])
    assert "problem\\_digest in status.json" in page
    assert data["arms"][0]["runs_without_submission"] == 1
    assert page.index("**No submissions:** solo") < page.index("## Arms")
    assert "solo submitted nothing" in comparison(report, "best_score").unpaired[0].reason
    paired = comparison(report, "best_score", "swarm", "swarm-notes")
    assert paired.pairs == 1
    assert (paired.first_episodes, paired.second_episodes) == (cd.Episodes(1, 2), cd.Episodes(0, 2))
    assert data["comparisons"][2]["first_episodes"] == {"broken": 1, "total": 2}
    assert "| 1 / 2 vs 0 / 2 |" in page
    assert "| Broken / total episodes, all runs | 0 / 1 | 1 / 2 | 0 / 2 |" in page


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_exact_statistics_match_full_enumeration() -> None:
    deltas = [-2.0, 5.0, 3.0, -6.0, -1.0, 5.0, 0.0, -3.0]
    total = abs(sum(deltas))
    flips = [
        abs(sum(s * d for s, d in zip(signs, deltas, strict=True))) >= total
        for signs in product((-1, 1), repeat=8)
    ]
    exact = cd.Method("exact", 8)
    assert cd._sign_flip(deltas) == (sum(flips) / len(flips), exact)
    assert cd._sign_flip([0.0] * 8) == (1.0, exact)
    # Reference values from an independent count over all 8**8 ordered resamples.
    assert cd._bootstrap(deltas) == ((-2.375, 2.625), exact)
    small = [0.0, 1.0, 5.0, -2.0, 3.0]
    means = sorted(sum(picks) / 5 for picks in product(small, repeat=5))
    size = len(means)
    ends = means[math.ceil(size / 40) - 1], means[math.ceil(size * 39 / 40) - 1]
    assert cd._bootstrap(small) == (ends, cd.Method("exact", 5))


def test_simulated_statistics_are_seeded_and_labelled() -> None:
    limit = cd.SIGN_FLIP_EXACT_MAX
    assert cd._sign_flip([1.0] * limit) == (2 / 2**limit, cd.Method("exact", limit))
    assert cd._sign_flip([1.0] * limit + [0.0])[1].kind == "exact"
    assert cd._sign_flip([1.0] * (limit + 1))[1].kind == "simulated"
    p, method = cd._sign_flip([1.0] * 40)
    assert method == cd.Method("simulated", 40, cd.SIGN_FLIP_DRAWS, cd.SEED)
    # Every draw misses the extreme here, so only the plus-one is left. This also pins the
    # draw count that paired_test uses but does not export.
    assert p == 2 / (cd.SIGN_FLIP_DRAWS + 1)
    size = cd.BOOTSTRAP_EXACT_MAX + 1
    deltas = [float(i % 4) for i in range(size)]
    interval, method = cd._bootstrap(deltas)
    assert method == cd.Method("simulated", size, cd.BOOTSTRAP_DRAWS, cd.SEED)
    assert interval == cd._bootstrap(deltas)[0] and interval[0] < 1.4 < interval[1]


def test_reports_name_the_method(tmp_path: Path) -> None:
    def plans(arm: str, block: int) -> Plan:
        return Plan([Episode(0.5 - (block + 1) / 100 if arm == "swarm" else 0.5)])

    inputs = study(tmp_path, plans, blocks=11)
    report = analyze(inputs[:24])
    result = comparison(report, "best_score")
    low, high = result.bootstrap_ci95
    # Unequal differences, so an interval that is only the mean cannot pass.
    assert low < result.mean_advantage < high < 0
    row = json.loads(cd.render_json(report))["comparisons"][0]
    exact = {"kind": "exact", "pairs": 8, "draws": None, "seed": None}
    assert row["p_method"] == row["bootstrap_method"] == exact
    assert "| p exact; interval exact |" in cd.render_markdown(report)
    report = analyze(inputs)
    row = json.loads(cd.render_json(report))["comparisons"][0]
    assert row["p_method"]["kind"] == "exact"
    assert row["bootstrap_method"] == {"kind": "simulated", "pairs": 11, "draws": 2000, "seed": 0}
    assert "p exact; interval simulated (2000 draws, seed 0)" in cd.render_markdown(report)


def test_holm_counts_untested_comparisons() -> None:
    assert cd._holm([0.01, 0.04, 0.03]) == [approx(0.03), approx(0.06), approx(0.06)]
    assert cd._holm([0.01, None, None]) == [0.03, None, None]
    assert cd._holm([None, 0.6, 0.5]) == [None, 1.0, 1.0]


# ---------------------------------------------------------------------------
# Damaged, unfinished and hostile inputs
# ---------------------------------------------------------------------------


def _edit_db(path: Path, *statements: str) -> None:
    db = sqlite3.connect(path)
    for statement in statements:
        db.execute(statement)
    db.commit()
    db.close()


def _set_log(run: Path, text: str) -> None:
    (run / "fleet_runner.log").write_text(text)


DAMAGE: list[tuple[Callable[[Path], object], str]] = [
    (lambda r: (r / "ledger/ledger.sqlite3").write_bytes(b"junk"), "ledger: unreadable"),
    (lambda r: (r / "ledger/ledger.sqlite3").write_bytes(b""), "ledger: database is empty"),
    (lambda r: shutil.rmtree(r / "ledger"), "ledger: no ledger database"),
    (
        lambda r: _edit_db(
            r / "ledger/ledger.sqlite3",
            "UPDATE records SET body=replace(body,'0.5','0.1') WHERE kind='receipts'",
        ),
        "ledger: ",
    ),
    (
        lambda r: _edit_db(
            r / "ledger/ledger.sqlite3", "UPDATE meta SET value='9' WHERE key='schema'"
        ),
        "unsupported ledger schema",
    ),
    (
        lambda r: (r / "ledger/ledger.sqlite3-journal").write_bytes(b""),
        "not closed cleanly",
    ),
]


@pytest.mark.parametrize(("damage", "expected"), DAMAGE)
def test_unusable_ledger_is_missing_data(
    tmp_path: Path, damage: Callable[[Path], object], expected: str
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    damage(inputs[0].path)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert any(expected in text for text in solo.warnings), solo.warnings
    for name in ("best_score", "duplicate_patch_rate", "dead_end_repeat_rate"):
        assert solo.metrics[name].value is None and solo.metrics[name].reason
    assert comparison(report, "best_score").pairs == 0


def test_promotion_that_contradicts_receipts_is_refused(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(1.5)]))
    _edit_db(
        inputs[0].path / "ledger/ledger.sqlite3",
        """UPDATE batches SET decision=replace(decision,'"promoted": false','"promoted": true')""",
    )
    solo = run_of(analyze(inputs), "solo")
    assert any("not supported by its receipts" in text for text in solo.warnings)


def _edit_status(
    run: Path, edit: Callable[[dict[str, Any]], object], *, both: bool = False
) -> None:
    """Edit the shared status.json, and with ``both`` the copy its process kept."""
    for path in [run / "status.json", *((run / "status.json.runs").iterdir() if both else ())]:
        status = json.loads(path.read_text())
        edit(status)
        path.write_text(json.dumps(status))


def _edit_log(run: Path, **changes: object) -> None:
    _set_log(run, json.dumps(json.loads((run / "fleet_runner.log").read_text()) | changes))


@pytest.mark.parametrize("field", ["run_id", "episodes_started"])
def test_stale_status_supplies_nothing(tmp_path: Path, field: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())

    def edit(status: dict[str, Any]) -> None:
        if field == "run_id":
            status["run_id"] = "other"
        else:
            status["summary"]["episodes_started"] = 99

    _edit_status(inputs[0].path, edit)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert "status: not the final snapshot of this run" in solo.warnings
    assert solo.concurrency is None and solo.metrics["score_per_dollar"].value is None
    assert "evidence floor is not known" in comparison(report, "best_score").unpaired[0].reason


def test_omitted_floor_is_the_default_only_without_a_board(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    assert comparison(analyze(inputs), "best_score").pairs == 1
    _edit_status(inputs[0].path, lambda status: status.update(board={}), both=True)
    assert "floor" in comparison(analyze(inputs), "best_score").unpaired[0].reason
    # The board section repeats the floor.
    floors: dict[str, Any] = {"evidence_floor": "limited", "board": {"evidence_floor": "limited"}}
    _edit_status(inputs[0].path, lambda status: status.update(floors), both=True)
    assert comparison(analyze(inputs), "best_score").pairs == 1
    floors["board"] = {"evidence_floor": "replicated"}
    _edit_status(inputs[0].path, lambda status: status.update(floors), both=True)
    report = analyze(inputs)
    assert comparison(report, "best_score").pairs == 0
    assert "status: two different evidence floors" in run_of(report, "solo").warnings
    _edit_status(inputs[0].path, lambda status: status.pop("evidence_floor"), both=True)
    _edit_status(inputs[0].path, lambda status: status.update(board={}), both=True)
    # Two unknown floors are not a match either.
    _edit_status(inputs[1].path, lambda status: status.update(board={}), both=True)
    assert "floor" in comparison(analyze(inputs), "best_score").unpaired[0].reason


@pytest.mark.parametrize(
    "bad",
    [
        {"stop_reason": []},
        {"cost_usd": "0.1"},
        {"episodes_finished": True},
        {"legs": [1]},
        {"verdicts": []},
        {"best": {"p": "x"}},
        {"witness_admission": 3},
    ],
)
def test_invalid_log_summary_is_skipped(tmp_path: Path, bad: dict[str, object]) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    _edit_log(run, **bad)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert "fleet_runner.log: skipped a final summary with invalid fields." in solo.warnings
    assert solo.usable and comparison(report, "best_score").pairs == 1
    (run / "telemetry.sqlite").unlink()
    (run / "status.json").unlink()
    assert "no final summary" in run_of(analyze(inputs), "solo").exclusions[0]


@pytest.mark.parametrize(
    ("changes", "metric"),
    [
        (
            {"witness_admission": {"queue_wait_ms": 297, "verify_wall_ms": 3, "runs": 2}},
            "witness_wait",
        ),
        ({"verdicts": {"pass": 1, "screen_rejected": 1}}, "duplicate_patch"),
        ({"best": {"two-stage-test": 0.1}}, "best_score"),
    ],
)
def test_conflicting_sources_make_the_metric_unavailable(
    tmp_path: Path, changes: dict[str, object], metric: str
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan(admission=(1.0, 3.0)))
    clean = run_of(analyze(inputs), "solo").metrics
    _edit_log(inputs[0].path, **changes)
    solo = run_of(analyze(inputs), "solo")
    hit = {name for name in clean if solo.metrics[name].value != clean[name].value}
    assert any(name.startswith(metric) for name in hit)
    assert all("disagree" in (solo.metrics[name].reason or "") for name in hit)
    if metric != "best_score":
        assert len(hit) == 1


def test_journal_budget_counts_bytes_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    journals = inputs[0].path / "journals"
    journals.mkdir()
    line = json.dumps({"event": "exec_started"}) + "\n"
    (journals / "a.jsonl").write_text(line + "torn")
    solo = run_of(analyze(inputs), "solo")
    assert solo.exec_journal is not None and solo.exec_journal["exec_started"] == 1
    assert any("partial" in text for text in solo.warnings)
    (journals / "a.jsonl").write_text("torn")
    solo = run_of(analyze(inputs), "solo")
    assert solo.exec_journal is None and "journals: no readable events" in solo.warnings

    for index in range(5):
        (journals / f"{index}.jsonl").write_bytes(b"x" * 100)
    monkeypatch.setattr(cd, "MAX_JOURNAL_BYTES", 164)
    limits: list[int] = []
    tail = cd._tail

    def counted(name: str, parent: int, limit: int) -> tuple[bytes, bool]:
        if name.endswith(".jsonl"):
            limits.append(limit)
        return tail(name, parent, limit)

    monkeypatch.setattr(cd, "_tail", counted)
    solo = run_of(analyze(inputs), "solo")
    assert limits == [164, 64]
    assert solo.exec_journal is None
    assert "journals: execution journals are over the size limit" in solo.warnings


@pytest.mark.parametrize(
    "case",
    ["unfinished", "restarted", "resumed", "damaged-log", "gap", "tampered", "copied", "idle"],
)
def test_run_integrity(tmp_path: Path, case: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    db = run / "telemetry.sqlite"
    text = (run / "fleet_runner.log").read_text()
    if case == "unfinished":
        _set_log(run, "")
        _edit_db(db, "DELETE FROM events WHERE seq=(SELECT MAX(seq) FROM events)")
    elif case == "restarted":
        _set_log(run, text * 2)
    elif case == "resumed":
        with TelemetryStore(db) as store:
            store.append(
                store.run_ids()[0],
                kind="run.lifecycle",
                tick=200,
                ts_ms=int((START + 200) * 1000),
                payload={"event": "run.lifecycle", "phase": "started", "max_budget_usd": 5.0},
            )
    elif case == "damaged-log":
        _set_log(run, text.replace('"cost_usd": 0.1', '"cost_usd": NaN'))
    elif case == "gap":
        _edit_db(db, "DELETE FROM events WHERE seq=2")
    elif case == "tampered":
        _edit_db(db, """UPDATE events SET event_json=replace(event_json,'0.1','0.0')""")
    elif case == "copied":
        shutil.rmtree(run)
        shutil.copytree(inputs[1].path, run)
    else:
        idle = FleetSummary(stop_reason="busy", infrastructure_error="busy").to_dict()
        _set_log(run, json.dumps(idle) + "\n" + text)
    report = analyze(inputs)
    solo = run_of(report, "solo")
    if case == "idle":  # A refused start is not a second run.
        assert solo.usable
    elif case == "damaged-log":  # Telemetry still holds the same final summary.
        assert solo.usable and "fleet_runner.log: skipped 1 damaged JSON lines." in solo.warnings
    elif case in ("gap", "tampered"):
        assert any(t.startswith("telemetry: ") for t in solo.warnings)
        assert solo.metrics["score_per_dollar"].value is None
    else:
        word = {
            "unfinished": "no final summary",
            "restarted": "restarted",
            "resumed": "restarted",
            "copied": "same evid",
        }
        assert any(word[case] in text for text in solo.exclusions)
        assert comparison(report, "best_score").pairs == 0
        assert run_of(report, "swarm").usable is (case != "copied")


def test_non_finite_and_oversized_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    status = inputs[0].path / "status.json"
    status.write_text(status.read_text().replace('"cap_usd": 5.0', '"cap_usd": NaN'))
    assert "status: unreadable or invalid" in run_of(analyze(inputs), "solo").warnings
    monkeypatch.setattr(cd, "MAX_ROWS", 1)
    solo = run_of(analyze(inputs), "solo")
    assert "ledger: database is over the row limit" in solo.warnings
    monkeypatch.setattr(cd, "MAX_DB_BYTES", 10)
    solo = run_of(analyze(inputs), "solo")
    assert "telemetry: database is over the size limit" in solo.warnings


def test_sqlite_without_deserialize_is_missing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    opened: list[Connection] = []

    class Connection:
        """What the analyzer needs of a connection from a build without deserialize."""

        closed = False

        def close(self) -> None:
            self.closed = True

    def connect(*_: object, **__: object) -> Connection:
        opened.append(Connection())
        return opened[-1]

    monkeypatch.setattr(sqlite3, "connect", connect)
    report = analyze(inputs)
    for arm in ARMS:
        warnings = run_of(report, arm).warnings
        assert "ledger: sqlite3 build lacks deserialize support" in warnings
        assert "telemetry: sqlite3 build lacks deserialize support" in warnings
    assert comparison(report, "best_score").pairs == 0 and report.winner is None
    assert opened and all(db.closed for db in opened)


def test_directory_listing_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("c", "a", "b"):
        (tmp_path / name).touch()
    with cd._open_dir(tmp_path) as directory:
        monkeypatch.setattr(cd, "MAX_ENTRIES", 2)
        with pytest.raises(ValueError, match="too many entries"):
            cd._entries(directory)
        # Stopping early does not leave the shared descriptor part way through.
        monkeypatch.setattr(cd, "MAX_ENTRIES", 3)
        assert cd._entries(directory) == (["a", "b", "c"], 0)


def test_symlinks_are_refused(tmp_path: Path) -> None:
    root = tmp_path / "solo-vs-swarm-1"
    inputs = study(tmp_path / "data", lambda _a, _b: Plan())
    for item in inputs:
        shutil.copytree(item.path, root / item.arm)
    real = root / "solo" / "telemetry.sqlite"
    real.rename(tmp_path / "elsewhere")
    real.symlink_to(tmp_path / "elsewhere")
    (root / "extra-arm").symlink_to(inputs[0].path)
    found, warnings = cd.discover_runs([root])
    assert [item.arm for item in found] == list(ARMS) and "ignored 1 symlinks" in warnings[0]
    solo = run_of(analyze(found), "solo", root.name)
    assert "telemetry: path contains a symlink" in solo.warnings
    link = tmp_path / "link"
    link.symlink_to(root)
    with pytest.raises(AnalysisInputError, match="symlink"):
        cd.discover_runs([link])
    report = analyze([RunInput("b", "solo", link / "solo"), *(found[1:])])
    assert not run_of(report, "solo", "b").usable


@pytest.mark.parametrize(
    ("name", "source"),
    [("ledger", "ledger"), ("status.json.runs", "snapshots"), ("journals", "journals")],
)
def test_symlinked_directory_inside_a_run_is_refused(
    tmp_path: Path, name: str, source: str
) -> None:
    inputs = study(tmp_path / "data", lambda _a, _b: Plan())
    run = inputs[0].path
    (run / "journals").mkdir()
    (run / name).rename(tmp_path / "elsewhere")
    (run / name).symlink_to(tmp_path / "elsewhere")
    solo = run_of(analyze(inputs), "solo")
    assert f"{source}: path contains a symlink" in solo.warnings


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("ledger/ledger.sqlite3", "ledger"),
        ("telemetry.sqlite", "telemetry"),
        ("status.json", "status"),
        ("fleet_runner.log", "log"),
        ("journals/a.jsonl", "journals"),
    ],
)
@pytest.mark.parametrize("kind", ["fifo", "directory"])
def test_only_regular_files_are_read(tmp_path: Path, name: str, source: str, kind: str) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    path = inputs[0].path / name
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    if kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    before = len(os.listdir("/dev/fd"))
    solo = run_of(analyze(inputs), "solo")
    assert f"{source}: not a regular file" in solo.warnings
    assert len(os.listdir("/dev/fd")) <= before


def test_swapped_directory_does_not_redirect_a_read(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda arm, _: Plan([Episode(0.5 if arm == "solo" else 0.4)]))
    run, other = inputs[0].path, inputs[1].path
    with cd._open_dir(run) as pinned:
        run.rename(tmp_path / "moved")
        run.symlink_to(other)
        ledger = cd._read_ledger(pinned, EvidenceLevel.LIMITED)
        assert cd._read_telemetry(pinned).run_id == "fleet-" + sha256_text(str(run))[:12]
    assert [p.score for p in ledger.promotions] == [0.5]
    with pytest.raises(cd._Unavailable, match="symlink"), cd._open_dir(run):
        pass


@pytest.mark.parametrize("start", [[1, 1, 3], [-1, 1, 3], [0, 2, 3], [1, 2, 3]])
def test_telemetry_must_be_numbered_from_one_without_repeats(
    tmp_path: Path, start: list[int]
) -> None:
    """The number of events equals the last sequence number in every case."""
    inputs = study(tmp_path, lambda _a, _b: Plan())
    db = sqlite3.connect(inputs[0].path / "telemetry.sqlite")
    rows = db.execute("SELECT event_json FROM events ORDER BY seq").fetchall()
    # The real table has constraints that a damaged or forged one may lack.
    db.execute("DROP TABLE events")
    db.execute("CREATE TABLE events (run_id, seq, tick, kind, event_json, event_sha256)")
    for seq, (body,) in zip([*start, *range(4, len(rows) + 1)], rows, strict=True):
        event = json.loads(body) | {"seq": seq}
        del event["event_sha256"]
        digest = canonical_sha256(event)
        db.execute(
            "INSERT INTO events VALUES (?, ?, 0, 'x', ?, ?)",
            (event["run_id"], seq, json.dumps(event | {"event_sha256": digest}), digest),
        )
    db.commit()
    db.close()
    report = analyze(inputs)
    solo = run_of(report, "solo")
    if start == [1, 2, 3]:  # The rebuilt table itself is no obstacle.
        assert solo.usable and not solo.warnings
        return
    assert "telemetry: telemetry has missing events" in solo.warnings
    assert not solo.usable and comparison(report, "best_score").pairs == 0


@pytest.mark.parametrize("source", ["decision", "event", "log", "journal", "status"])
def test_repeated_json_keys_are_refused(tmp_path: Path, source: str) -> None:
    """The last value is the true one, so a lenient parser would notice nothing."""
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    warning = f"{source}: unreadable or invalid"
    if source == "decision":
        _edit_db(
            run / "ledger/ledger.sqlite3",
            """UPDATE batches SET decision='{"promoted": false, ' || substr(decision, 2)""",
        )
        warning = "ledger: unreadable or invalid"
    elif source == "event":
        _edit_db(
            run / "telemetry.sqlite",
            """UPDATE events SET event_json='{"run_id": "x", ' || substr(event_json, 2)""",
        )
        warning = "telemetry: unreadable or invalid"
    elif source == "log":
        _set_log(run, '{"cost_usd": 9, ' + (run / "fleet_runner.log").read_text()[1:])
        warning = "fleet_runner.log: skipped 1 damaged JSON lines."
    elif source == "journal":
        (run / "journals").mkdir()
        (run / "journals/a.jsonl").write_text('{"event": "x", "event": "exec_started"}\n')
        warning = "journals: no readable events"
    else:
        path = run / "status.json"
        path.write_text('{"run_id": "x", ' + path.read_text()[1:])
    assert warning in run_of(analyze(inputs), "solo").warnings


@pytest.mark.parametrize(
    ("status", "snapshot", "reason"),
    [
        (None, None, None),
        ("same", "same", None),
        ("same", None, None),
        (None, "same", None),
        ("other", "other", "does not match the problem in the ledger"),
        ("other", None, "does not match the problem in the ledger"),
        (None, "other", "does not match the problem in the ledger"),
        ("same", "other", "contradict each other"),
        ("other", "same", "contradict each other"),
    ],
)
def test_problem_digest_must_match_when_recorded(
    tmp_path: Path, status: str | None, snapshot: str | None, reason: str | None
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    run = inputs[0].path
    # Computed as FleetRunner._problem_digest does.
    digests = {
        "same": canonical_sha256(_make_problem().model_dump(mode="json")),
        "other": canonical_sha256(_make_problem(base_sha="b" * 40).model_dump(mode="json")),
    }
    for path, choice in ((run / "status.json", status), (_own(run), snapshot)):
        if choice:
            raw = json.loads(path.read_text()) | {"problem_digest": digests[choice]}
            path.write_text(json.dumps(raw))
    report = analyze(inputs)
    solo = run_of(report, "solo")
    assert solo.usable is (reason is None), solo.exclusions
    assert reason is None or any(reason in text for text in solo.exclusions)
    assert comparison(report, "best_score").pairs == int(reason is None)


@pytest.mark.parametrize(("digest", "pairs"), [(None, 1), ("x", 0), ("A" * 64, 0), (7, 0), ("", 0)])
def test_malformed_problem_digest_is_not_an_absent_one(
    tmp_path: Path, digest: object, pairs: int
) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan())
    _edit_status(inputs[0].path, lambda raw: raw.update(problem_digest=digest), both=True)
    report = analyze(inputs)
    assert comparison(report, "best_score").pairs == pairs
    assert any(t.startswith("status: ") for t in run_of(report, "solo").warnings) is not pairs


def test_untrusted_text_is_scrubbed_and_escaped(tmp_path: Path) -> None:
    home = "/" + "home/someone/private"
    key = "s" + "k-" + "a1B2" * 8
    stop = f"# <img src=x> | [x](http://evil.test) @all `{key}` {home}\n## fake"
    marker = "log line that must not be quoted"
    inputs = study(tmp_path, lambda _a, _b: Plan(stop=stop, log=f"{marker} {key}\n"))
    renamed = [RunInput(f"# {i.block}|x", f"<b>{i.arm}</b>", i.path) for i in inputs]
    report = analyze(renamed)
    text, page = cd.render_json(report), cd.render_markdown(report)
    for output in (text, page):
        assert key not in output and home not in output and marker not in output
        assert str(tmp_path) not in output
    assert report.runs[0].stop_reason and "REDACTED" in report.runs[0].stop_reason
    assert "<b>" not in page and "&lt;b&gt;solo" in page and "# b0\\|x" in page
    headings = [line for line in page.splitlines() if line.lstrip("- ").startswith("#")]
    assert headings == [
        "# Three-arm coordination report",
        "## Arms",
        "## Paired comparisons",
        "## Runs",
        "## Missing or limited data",
        "## Definitions",
        "## Limits",
    ]
    assert cd._clean(" " * 20_000 + key) == "[text too long]"
    assert cd._clean(key[:5] + "\u200b" + key[5:]) == "[REDACTED:api_key]"
    assert cd._md("[a](http://b) @c www.d") == "\\[a\\](http:&#47;&#47;b) &#64;c www&#46;d"


# ---------------------------------------------------------------------------
# Discovery and command line
# ---------------------------------------------------------------------------


def test_discovery_pairs_replicates_by_name(tmp_path: Path) -> None:
    root = tmp_path / "solo-vs-swarm-2"
    for arm in ARMS:
        for name in ("r1", "r2"):
            (root / arm / name).mkdir(parents=True)
            (root / arm / name / "status.json").write_text("{}")
    (root / "solo" / "r3").mkdir()
    found, _ = cd.discover_runs([root])
    assert {(r.block, r.arm) for r in found if r.arm == "solo"} == {
        (f"solo-vs-swarm-2/r{i}", "solo") for i in (1, 2, 3)
    }
    report = analyze(found)
    missing = comparison(report, "best_score").unpaired
    assert missing[-1].reason == "block has no run for one of the arms"


@pytest.mark.parametrize("layout", ["empty-arms", "no-arms", "replicates"])
def test_empty_block_withholds_the_winner(tmp_path: Path, layout: str) -> None:
    def plans(arm: str, block: int) -> Plan:
        return Plan([Episode((0.4 if arm == "swarm" else 0.5) + block / 100)])

    study(tmp_path, plans, 8)
    roots = [tmp_path / f"b{i}" for i in range(8)]
    found, warnings = cd.discover_runs(roots)
    assert not warnings and analyze(found).winner == "swarm"
    empty = tmp_path / "b8"
    empty.mkdir()
    for arm in ARMS if layout != "no-arms" else ():
        (empty / arm / ("r1" if layout == "replicates" else "")).mkdir(parents=True)
    found, warnings = cd.discover_runs([*roots, empty])
    assert warnings == ["b8: no run artifacts, so this block cannot be paired."]
    report = analyze(found, warnings=warnings)
    result = comparison(report, "best_score")
    assert (result.pairs, [u.block for u in result.unpaired]) == (8, ["b8"])
    assert result.conclusion == "withheld" and result.winner is report.winner is None
    # Arms that no root shows can be named.
    found, _ = cd.discover_runs([empty], ARMS)
    assert [(run.block, run.arm) for run in found] == [("b8", arm) for arm in ARMS]


@pytest.fixture(scope="module")
def script() -> Any:
    spec = importlib.util.spec_from_file_location("analyze_ab_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("ancestor", "contains a symlink"),
        ("dotdot", "must not contain '..'"),
        ("exists", "already exists"),
        ("dangling", "already exists"),
        ("inside", "outside the run directories"),
        ("missing", "does not exist"),
        ("same", "name the same file"),
    ],
)
def test_unsafe_output_paths_are_refused(
    tmp_path: Path, script: Any, capsys: pytest.CaptureFixture[str], case: str, message: str
) -> None:
    study(tmp_path / "data", lambda _a, _b: Plan())
    root, out = tmp_path / "data" / "b0", tmp_path / "out"
    (out / "real" / "deep").mkdir(parents=True)
    (out / "link").symlink_to(out / "real")
    (out / "old.md").write_text("keep")
    (out / "dangling.md").symlink_to(out / "nowhere")
    bad = {
        "ancestor": out / "link" / "deep" / "a.md",
        "dotdot": out / "real" / ".." / "a.md",
        "exists": out / "old.md",
        "dangling": out / "dangling.md",
        "inside": root / "solo" / "a.md",
        "missing": out / "none" / "a.md",
        "same": out / "a.json",
    }[case]
    before = tree(tmp_path)
    # The first output is fine, but is not written without the second.
    with pytest.raises(SystemExit) as stop:
        script.main([str(root), "--json", str(out / "a.json"), "--markdown", str(bad)])
    assert stop.value.code == 2 and message in capsys.readouterr().err
    assert tree(tmp_path) == before


@pytest.mark.parametrize("call", ["fsync", "link"])
@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_failed_write_leaves_no_output(
    tmp_path: Path,
    script: Any,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    error: type[BaseException],
) -> None:
    study(tmp_path / "data", lambda _a, _b: Plan())
    out = tmp_path / "out"
    out.mkdir()
    args = [str(tmp_path / "data" / "b0")]
    args += ["--json", str(out / "a.json"), "--markdown", str(out / "a.md")]
    real, calls = getattr(os, call), count(1)

    def fail_second(*a: Any, **k: Any) -> Any:
        if next(calls) == 2:
            raise error
        return real(*a, **k)

    with monkeypatch.context() as patch:
        patch.setattr(os, call, fail_second)
        with pytest.raises(SystemExit if error is OSError else error):
            script.main(args)
    assert os.listdir(out) == []
    assert script.main(args) == 0
    assert sorted(os.listdir(out)) == ["a.json", "a.md"]
    assert all(path.stat().st_mode & 0o777 == 0o644 for path in out.iterdir())


@pytest.mark.parametrize("nth", [1, 2])
def test_interrupt_right_after_a_link_leaves_no_output(
    tmp_path: Path, script: Any, monkeypatch: pytest.MonkeyPatch, nth: int
) -> None:
    study(tmp_path / "data", lambda _a, _b: Plan())
    out = tmp_path / "out"
    out.mkdir()
    link, calls = os.link, count(1)
    seen: list[bool] = []

    def link_then_interrupt(src: str, dst: str, **kwargs: Any) -> None:
        link(src, dst, **kwargs)
        if next(calls) == nth:
            seen.append((out / dst).exists())
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", link_then_interrupt)
    args = ["--json", str(out / "a.json"), "--markdown", str(out / "a.md")]
    with pytest.raises(KeyboardInterrupt):
        script.main([str(tmp_path / "data" / "b0"), *args])
    assert seen == [True]
    assert os.listdir(out) == []  # Neither outputs nor temporary files.


def test_rollback_keeps_a_file_it_did_not_write(
    tmp_path: Path, script: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    study(tmp_path / "data", lambda _a, _b: Plan())
    out = tmp_path / "out"
    out.mkdir()

    def interrupted(_src: str, dst: str, **_: Any) -> None:
        (out / dst).write_text("theirs")
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", interrupted)
    with pytest.raises(KeyboardInterrupt):
        script.main([str(tmp_path / "data" / "b0"), "--json", str(out / "a.json")])
    assert os.listdir(out) == ["a.json"] and (out / "a.json").read_text() == "theirs"


def test_output_that_appears_late_is_not_overwritten(
    tmp_path: Path, script: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    study(tmp_path / "data", lambda _a, _b: Plan())
    out = tmp_path / "out"
    out.mkdir()

    def late(*args: Any, **kwargs: Any) -> Report:
        (out / "a.md").write_text("theirs")
        return analyze(*args, **kwargs)

    monkeypatch.setattr(script, "analyze", late)
    args = ["--json", str(out / "a.json"), "--markdown", str(out / "a.md")]
    with pytest.raises(SystemExit):
        script.main([str(tmp_path / "data" / "b0"), *args])
    assert os.listdir(out) == ["a.md"] and (out / "a.md").read_text() == "theirs"


def test_input_errors(tmp_path: Path) -> None:
    runs = [RunInput("b", arm, tmp_path / arm) for arm in ARMS]
    for bad, options in (
        (runs[:2], {}),
        ([*runs, runs[0]], {}),
        (runs, {"arms": ("solo", "swarm", "other")}),
        (runs, {"target": math.inf}),
    ):
        with pytest.raises(AnalysisInputError):
            analyze(bad, **cast(Any, options))
    with pytest.raises(AnalysisInputError, match="same name"):
        cd.discover_runs([tmp_path / "a" / "x", tmp_path / "b" / "x"])


@pytest.mark.slow
def test_cli_is_deterministic_and_read_only(tmp_path: Path) -> None:
    root = tmp_path / "solo-vs-swarm-3"
    for item in study(tmp_path / "data", lambda _a, _b: Plan(admission=(1.0, 3.0))):
        shutil.copytree(item.path, root / item.arm)
    before = tree(root)

    def cli(*args: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONHASHSEED": str(len(args))},
        )

    first = cli(root, "--json", tmp_path / "a.json", "--markdown", tmp_path / "a.md")
    assert (first.returncode, first.stdout, first.stderr) == (0, "", "")
    assert "forgery that changes every record" in cli("--help").stdout
    second = cli(root, "--json", tmp_path / "b.json")
    assert second.returncode == 0
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert cli(root).stdout == (tmp_path / "a.md").read_text()
    data = json.loads((tmp_path / "a.json").read_text())
    assert data["schema"] == "swarmlab.coord-diagnostics.v1" and data["winner"] is None
    for bad in (
        ("--json", tmp_path / "a.json"),
        ("--json", root / "solo" / "out.json"),
        ("--target", "nan"),
    ):
        result = cli(root, *bad)
        assert result.returncode == 2 and "Traceback" not in result.stderr
    assert tree(root) == before


def _salvage_study(
    tmp_path: Path,
    ports: int,
    *,
    failed: bool = False,
    merges: int = 0,
    fallback: bool = False,
    skipped: int = 0,
) -> list[RunInput]:
    """The last episode works across two promotions and may port after each one."""
    swarm_plan = Plan(
        [
            Episode(0.9, cost=0.125),
            Episode(0.8, "3", at=20, cost=0.125),
            Episode(None if failed else 0.4, "4", at=30, cost=0.375, seeded=not failed),
        ]
    )
    inputs = study(
        tmp_path, lambda arm, _: swarm_plan if arm == "swarm" else Plan([Episode(0.7, cost=0.5)])
    )
    db = inputs[1].path / "telemetry.sqlite"
    with TelemetryStore(db) as store:
        events = list(store.iter_events(store.run_ids()[0]))
    turn = events.pop(_find(events, 2, "llm.turn"))
    leg = events[_find(events, 2, "leg.completed")]
    counters = {
        "stale_patches_saved": 1,
        "stale_port_attempted": ports,
        "stale_port_succeeded": 0 if failed or fallback else ports,
        "stale_rebase_merged": merges,
        "stale_skipped_dominated": int(fallback),
    }
    db.unlink()
    with TelemetryStore(db) as store:

        def emit(at: SwarmEvent, name: str, **fields: object) -> None:
            payload = {"rollout_id": turn.payload["rollout_id"], **fields}
            store.append(
                at.run_id,
                kind=FLEET_EVENT_KINDS[name],
                tick=at.tick,
                ts_ms=at.ts_ms,
                payload={"event": name, **project_fleet_payload(name, payload)},
            )

        for event in events:
            if event.payload["event"] == "frontier.update" and event.tick == 10:
                emit(event, "vm.session", phase="started")
                emit(
                    event, "llm.turn", turn=0, cost_usd=0.375 - ports * 0.125, cost_source="pricing"
                )
                emit(event, "vm.session", phase="deleted")
            if event.tick == 20 and event.payload["event"] == "llm.turn" and ports == 2:
                emit(event, "llm.turn", turn=1 + skipped, cost_usd=0.125, cost_source="pricing")
            if event.tick == 30 and event.payload["event"] == (
                "leg.completed" if failed else "frontier.update"
            ):
                if ports:
                    emit(
                        event,
                        "llm.turn",
                        turn=ports + skipped,
                        cost_usd=0.125,
                        cost_source="pricing",
                    )
                if not failed:
                    emit(event, "oracle.started", attempt_id=leg.payload["attempt_id"])
                    emit(
                        event,
                        "witness.screen",
                        attempt_id=leg.payload["attempt_id"],
                        patch_sha256=sha256_text(_sample_patch(value="4")),
                        escalated=True,
                    )
            payload = event.payload | counters if event == leg else event.payload
            store.append(
                event.run_id, kind=event.kind, tick=event.tick, ts_ms=event.ts_ms, payload=payload
            )
    return inputs


@pytest.mark.parametrize(
    "case",
    [
        "failed-port",
        "rebase",
        "port",
        "two-ports",
        "skip-one",
        "two-ports-skip-one",
        "merge-then-fallback",
        "unused-merge",
    ],
)
def test_salvage_spend_order(tmp_path: Path, case: str) -> None:
    ports = {
        "failed-port": 1,
        "port": 1,
        "two-ports": 2,
        "skip-one": 1,
        "two-ports-skip-one": 2,
        "merge-then-fallback": 1,
    }.get(case, 0)
    failed = case == "failed-port"
    # A merge (even unused) or a successful port replaces the turn check:
    # no turn of this episode is compared with any seed verdict. A failed
    # call can also leave a spare allowance for a misplaced session turn.
    fallback = case in ("merge-then-fallback", "unused-merge")
    inputs = _salvage_study(
        tmp_path,
        ports,
        failed=failed,
        merges=int(case == "rebase" or fallback),
        fallback=fallback,
        skipped=int(case.endswith("skip-one")),
    )
    report = analyze(inputs)
    swarm = run_of(report, "swarm")
    assert swarm.usable
    expected = [(0.0, 1.0), (0.5 - ports * 0.125, 0.9), (0.5 if ports else 0.625, 0.8)]
    if not failed:
        expected.append((0.625, 0.4))
    expected.append((0.625, 0.8 if failed else 0.4))
    assert [(p.spent_usd, p.best_score) for p in swarm.score_vs_budget] == expected
    assert swarm.metrics["score_at_matched_spend"].value == (0.8 if ports else 0.9)
    assert run_of(report, "solo").metrics["score_at_matched_spend"].value == 0.7


@pytest.mark.parametrize(
    "case",
    [
        "too-many",
        "unnumbered",
        "repeat",
        "gap",
        "skip-two",
        "lower",
        "no-session-turn",
        "lost-completion",
        "no-attempt-count",
        "attempt-only",
        "seed-after-screen",
        "after-start",
        "after-verdict",
        "before-session",
        "seed-after-start",
        "no-salvage",
        "missing",
        "negative",
        "float",
        "bool",
        "contradiction",
        "zero",
    ],
)
def test_damaged_salvage_order(tmp_path: Path, case: str) -> None:
    early_check = case in ("seed-after-start", "seed-after-screen")
    ports = 0 if early_check or case == "no-salvage" else 2
    # An unseeded failed port isolates the completion check from seed order.
    failed = case in ("lost-completion", "no-attempt-count")
    inputs = _salvage_study(
        tmp_path,
        1 if failed else ports,
        failed=failed,
        merges=int(early_check),
        skipped=2 if case == "skip-two" else 0,
    )
    run = inputs[1].path

    def move(events: list[SwarmEvent]) -> list[SwarmEvent]:
        if early_check:
            name = "witness.screen" if case == "seed-after-screen" else "oracle.started"
            start = events.pop(_find(events, 2, name))
            events.insert(_find(events, 1, "oracle.verdict"), start)
        elif case == "before-session":
            start = events.pop(_find(events, 2, "vm.session", "started"))
            events.insert(_find(events, 2, "llm.turn") + 1, start)
        else:
            turn = events.pop(_find(events, 2, "oracle.started") - 1)
            target = "oracle.started" if case == "after-start" else "oracle.verdict"
            events.insert(_find(events, 2, target) + 1, turn)
        return events

    def damage(event: SwarmEvent) -> dict[str, Any] | None:
        payload = event.payload.copy()
        if str(payload.get("rollout_id")).endswith("-000002") and payload.get("turn") == 0:
            if case == "lower":
                payload["turn"] = 2
            if case == "no-session-turn":
                return None
        if case == "no-session-turn" and payload.get("turn") in (1, 2):
            # Keep the cost totals intact and start at zero after deletion.
            payload.update(turn=payload["turn"] - 1, cost_usd=0.1875)
        if payload.get("turn") == 2:
            if case == "unnumbered":
                del payload["turn"]
            elif case in ("repeat", "gap"):
                payload["turn"] = 1 if case == "repeat" else 3
        if payload.get("stale_port_attempted"):
            if case == "lost-completion":
                return None
            if case == "no-attempt-count":
                del payload["stale_port_attempted"]
            elif case == "attempt-only":
                payload["stale_port_succeeded"] = 0
            elif case == "missing":
                del payload["stale_rebase_merged"]
            elif case in ("negative", "float", "bool"):
                payload["stale_rebase_merged"] = {"negative": -1, "float": 0.0, "bool": False}[case]
            elif case == "contradiction":
                payload["stale_port_succeeded"] = 3
            elif case in ("too-many", "zero"):
                payload["stale_port_succeeded"] = payload["stale_port_attempted"] = int(
                    case == "too-many"
                )
                payload["stale_rebase_merged"] = 1
        return {"payload": payload}

    if early_check or case in ("before-session", "after-start", "after-verdict"):
        if case == "seed-after-screen":
            _rewrite_telemetry(
                run, lambda e: None if e.payload["event"] == "oracle.started" else {}
            )
        _move_events(move)(run)
    elif case != "no-salvage":
        _rewrite_telemetry(run, damage)
    swarm = run_of(analyze(inputs), "swarm")
    assert swarm.usable and not swarm.score_vs_budget
    assert "out of order" in (swarm.score_vs_budget_reason or "")
    assert swarm.metrics["score_at_matched_spend"].value is None


def test_a_run_without_gap_tracking_is_used_with_a_warning(tmp_path: Path) -> None:
    inputs = study(tmp_path, lambda _a, _b: Plan([Episode(0.5)]))
    _rewrite_telemetry(
        inputs[0].path,
        lambda event: {"payload": {k: v for k, v in event.payload.items() if k != "gap_tracking"}},
    )
    report = analyze(inputs)
    assert all(run.usable for run in report.runs)
    warned = [run.arm for run in report.runs if any("gap tracking" in w for w in run.warnings)]
    assert warned == [inputs[0].arm]
