"""Regression schedules through the public board, loop and arena APIs."""

import threading
from pathlib import Path

import pytest

from swarmlab.contracts import (
    Attempt,
    BoardTask,
    LedgerStore,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
)
from swarmlab.harness import ModelProposal, ResearchLoop, ScriptedAdapter, TaskBoard, TaskBoardError
from swarmlab.harness.arena import ArenaConfig, ArenaParticipant, ArenaRunner, BenchmarkTaskEntry
from test_repair_loop import _dummy_problem, _make_receipt, _proposal, _RecordingAdapter


def test_wrong_file_cannot_replace_claim(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("a", "p", "one", "one")
    board.create_task("b", "p", "two", "two")
    initial = board.claim_task("b", "alice")
    path = board.tasks_dir / "a.yaml"
    path.write_text(path.read_text().replace("task_id: a", "task_id: b"))
    with pytest.raises(TaskBoardError, match="mismatch"):
        board.claim_task("a", "bob")
    assert board.load_task("b") == initial
    with pytest.raises(TaskBoardError, match="mismatch"):
        board.ready_tasks()


def proposal(score: float) -> ModelProposal:
    return _proposal(str(score), f"diff --git a/src/demo.dfy b/src/demo.dfy\n+{score}\n")


def verify(problem: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
    return _make_receipt(
        problem, attempt, verdict=Verdict.PASS, metric_value=float(attempt.hypothesis)
    )


def test_snapshot_parent_not_moving_comparison() -> None:
    a, b = [
        _RecordingAdapter(ScriptedAdapter([proposal(x), proposal(y)]))
        for x, y in [(1, 3), (2, 2.5)]
    ]
    result = ArenaRunner(ArenaConfig()).run_task(
        BenchmarkTaskEntry(_dummy_problem(), verify),
        [ArenaParticipant("a", a), ArenaParticipant("b", b)],
    )
    _, snapshot, improved, last = result.outcomes
    assert snapshot.attempt.attempt_id in b.contexts[1]
    assert improved.attempt.attempt_id not in b.contexts[1]
    assert last.attempt.parent_attempt_id == snapshot.attempt.attempt_id
    assert not last.promoted and result.best_metric == 3


class Blocked:
    model_info = proposal(1).model

    def __init__(self) -> None:
        self.calls = 0
        self.resume = threading.Event()

    def propose(
        self, problem: ProblemSpec, frontier_context: str, task: BoardTask | None = None
    ) -> ModelProposal:
        self.calls += 1
        assert self.resume.wait(10)
        return proposal(1)


def test_budget_abandons_adapter() -> None:
    adapter = Blocked()
    try:
        outcomes = ResearchLoop(verify, attempt_timeout_seconds=0.1).run_budget(
            _dummy_problem(), adapter, "a", 2
        )
        assert adapter.calls == len(outcomes) == 1
        assert outcomes[0].timed_out_phase == "proposal"
    finally:
        adapter.resume.set()


def test_arena_quarantines_by_identity() -> None:
    adapter = Blocked()
    active = [
        ArenaParticipant("a", adapter),
        ArenaParticipant("alias", adapter),
        ArenaParticipant("b", ScriptedAdapter([proposal(2), proposal(3)])),
    ]
    try:
        result = ArenaRunner(ArenaConfig(attempt_timeout_seconds=0.1)).run_task(
            BenchmarkTaskEntry(_dummy_problem(), verify), active
        )
        assert adapter.calls == 1
        assert [o.attempt.contributor_id for o in result.outcomes] == ["a", "b", "b"]
    finally:
        adapter.resume.set()


def test_suite_stops_before_adapter_reuse(tmp_path: Path) -> None:
    adapter = Blocked()
    ledger = LedgerStore(tmp_path)
    try:
        with pytest.raises(RuntimeError, match=r"alice.*one"):
            ArenaRunner(ArenaConfig(attempt_timeout_seconds=0.1)).run_suite(
                [BenchmarkTaskEntry(_dummy_problem(i), verify) for i in ("one", "two")],
                [ArenaParticipant("alice", adapter)],
                ledger=ledger,
                pack_id="p",
            )
        assert adapter.calls == 1
        assert [r.verdict for r in ledger.list_receipts("one")] == [Verdict.TIMEOUT]
    finally:
        adapter.resume.set()
