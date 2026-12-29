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
from swarmlab.harness.arena import (
    ArenaConfig,
    ArenaParticipant,
    ArenaRunner,
    BenchmarkTaskEntry,
    TaskBenchmarkResult,
)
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
        result = ArenaRunner(ArenaConfig(attempt_timeout_seconds=1.0)).run_task(
            BenchmarkTaskEntry(_dummy_problem(), verify), active
        )
        assert adapter.calls == 1
        assert result.outcomes[0].timed_out_phase == "proposal"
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


def test_repair_after_late_verifier(tmp_path: Path) -> None:
    resume = threading.Event()
    finished = threading.Event()
    entered = threading.Event()
    ledger = LedgerStore(tmp_path)
    problem = _dummy_problem()
    ledger.save_problem(problem)

    def delayed(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        if attempt.hypothesis == "9":
            entered.set()
            try:
                assert resume.wait(10)
                return verify(spec, attempt)
            finally:
                finished.set()
        return verify(spec, attempt)

    try:
        out = ResearchLoop(delayed, attempt_timeout_seconds=1.0, max_repair_turns=2).run_budget(
            problem, ScriptedAdapter([proposal(9), proposal(2)]), "a", 1, ledger=ledger
        )
        assert entered.is_set() and not finished.is_set()
    finally:
        resume.set()
    assert finished.wait(5)
    assert [(x.timed_out_phase, x.promoted) for x in out] == [("verification", False), (None, True)]
    assert sorted(r.verdict.value for r in ledger.list_receipts(problem.problem_id)) == [
        "pass",
        "timeout",
    ]


def test_unsolved_only_with_capped_failures() -> None:
    def mixed(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        if attempt.contributor_id == "b":
            return _make_receipt(spec, attempt, verdict=Verdict.FAIL, failure_reason="failed")
        return verify(spec, attempt)

    a = ScriptedAdapter([proposal(1)])
    b = ScriptedAdapter([proposal(i) for i in range(4)])
    out = ArenaRunner(ArenaConfig(graft_unsolved_only=True, max_repair_turns=2)).run_task(
        BenchmarkTaskEntry(_dummy_problem(), mixed),
        [ArenaParticipant("a", a), ArenaParticipant("b", b)],
    )
    assert out.total_attempts == 5 and out.total_repair_turns == 2
    assert out.outcomes[3].attempt.parent_attempt_id == out.outcomes[0].attempt.attempt_id


def test_strict_budget_promotion() -> None:
    adapter = _RecordingAdapter(ScriptedAdapter([proposal(v) for v in (2, 2, 1, 3)]))
    out = ResearchLoop(verify).run_budget(_dummy_problem(), adapter, "a", 4)
    assert [x.promoted for x in out] == [True, False, False, True]
    assert all(x.attempt.parent_attempt_id == out[0].attempt.attempt_id for x in out[1:])


def test_task_transitions_and_dependencies(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("t", "p", "t", "t", depends_on=["d"])
    with pytest.raises(TaskBoardError, match="missing task"):
        board.complete_task("t", "alice")
    board.create_task("d", "p", "d", "d")
    with pytest.raises(TaskBoardError, match="unfinished"):
        board.claim_task("t", "alice")
    board.complete_task("d", "alice")
    with pytest.raises(TaskBoardError, match="Cannot release"):
        board.release_task("d")
    board.claim_task("t", "alice")
    with pytest.raises(TaskBoardError, match="cannot be claimed"):
        board.claim_task("t", "bob")
    with pytest.raises(TaskBoardError, match="claimed by"):
        board.complete_task("t", "bob")
    board.release_task("t")
    assert board.claim_task("t", "bob").claimed_by == "bob"


def test_effective_last_precheck_preserves_saved_submission(tmp_path: Path) -> None:
    from swarmlab.contracts import HarnessPolicy
    from swarmlab.harness.live_agent import AgentLimits, DiffResult
    from test_harness_policy_live_wiring import VALID_DIFF, PolicyAwareClient, _agent
    from test_two_stage_witness import StubWorker, _make_problem, _tool_turn

    class Edits(StubWorker):
        reads = 0

        def diff(self, session_id: str) -> DiffResult:
            self.reads += 1
            if self.reads <= (2 if cap == 5 else 1):
                return super().diff(session_id)
            return DiffResult(
                base_sha=self.base_sha,
                diff=VALID_DIFF.replace("app.py", "verify_full.py"),
                changed_files=("verify_full.py",),
            )

    spec = _make_problem().model_copy(update={"frozen_paths": ("verify_full.py",)})
    for cap in (2, 5):
        client = PolicyAwareClient(
            [_tool_turn("finish", {"summary": i}) for i in ("first", "last")]
        )
        out = _agent(
            tmp_path / str(cap),
            client,
            problem=spec,
            policy=HarnessPolicy(
                continue_after_pass=True,
                refinement_turns=1,
                max_turns=cap,
                turn0_brief_enabled=False,
            ),
            limits=AgentLimits(max_turns=cap, harness_profile="v2"),
            worker=Edits("work", "d-work", spec.base_sha, diff_text=VALID_DIFF),
        ).run()
        assert out.turns == 2 and out.refinement_turns_used == 1
        assert out.frozen_finish_bounced == (cap == 5)
        assert out.status == "submitted" and out.attempt and out.attempt.patch_diff == VALID_DIFF


def _claim(root: Path, who: str) -> None:
    try:
        TaskBoard(root).claim_task("t", who)
    except TaskBoardError:
        raise SystemExit(3) from None


def _exit_holding(root: Path) -> None:
    import os

    with TaskBoard(root)._task_lock("t"):
        os._exit(7)


def test_process_ownership_survives_lock_holder_exit(tmp_path: Path) -> None:
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    board = TaskBoard(tmp_path)
    board.create_task("t", "p", "title", "description")
    workers = [ctx.Process(target=_claim, args=(tmp_path, name)) for name in ("alice", "bob")]
    for w in workers:
        w.start()
    for w in workers:
        w.join(20)
    assert {w.exitcode for w in workers} == {0, 3}
    owner = board.load_task("t").claimed_by
    assert owner in ("alice", "bob")
    child = ctx.Process(target=_exit_holding, args=(tmp_path,))
    child.start()
    child.join(20)
    assert child.exitcode == 7
    assert board.complete_task("t", owner).claimed_by == owner


@pytest.mark.parametrize("status", ["blocked", "claimed"])
def test_imported_tasks_require_release(tmp_path: Path, status: str) -> None:
    from swarmlab.contracts import TaskStatus

    board = TaskBoard(tmp_path)
    board.create_task("imported", "p", "t", "d", status=TaskStatus(status))
    with pytest.raises(TaskBoardError):
        board.complete_task("imported", "a")
    board.release_task("imported")
    assert board.complete_task("imported", "a").claimed_by == "a"


def test_first_pass_establishes_reference_without_delta() -> None:
    problem = _dummy_problem().model_copy(update={"baseline_metric": None})
    out = ResearchLoop(verify).run_budget(
        problem, ScriptedAdapter([proposal(-2), proposal(-3)]), "a", 2
    )
    assert [(v.promoted, v.marginal_delta) for v in out] == [(True, 0.0), (False, 0.0)]
    assert out[1].attempt.parent_attempt_id == out[0].attempt.attempt_id


def _arena(
    config: ArenaConfig, problem: ProblemSpec, **scores: tuple[float, ...]
) -> tuple[dict[str, _RecordingAdapter], TaskBenchmarkResult]:
    adapters = {
        name: _RecordingAdapter(ScriptedAdapter([proposal(x) for x in values]))
        for name, values in scores.items()
    }
    result = ArenaRunner(config).run_task(
        BenchmarkTaskEntry(problem, verify),
        [ArenaParticipant(name, adapter) for name, adapter in adapters.items()],
    )
    return adapters, result


def test_grafting_disabled() -> None:
    adapters, result = _arena(
        ArenaConfig(enable_grafting=False), _dummy_problem(), a=(1, 3), b=(2, 4)
    )
    assert result.total_attempts == 2
    assert [len(adapter.contexts) for adapter in adapters.values()] == [1, 1]


def test_arena_baseline_is_first_reference() -> None:
    problem = _dummy_problem().model_copy(update={"baseline_metric": 5.0})
    _, result = _arena(ArenaConfig(), problem, a=(1, 3), b=(2, 4))
    assert result.total_attempts == 4 and result.best_metric == 5.0
    assert not result.frontier_improved and result.best_attempt_id is None
    assert not any(turn.promoted for turn in result.outcomes)


def test_graft_context_metric_and_last_round_only() -> None:
    adapters, _ = _arena(
        ArenaConfig(grafting_rounds=2), _dummy_problem(), a=(1, 3, 1), b=(2, 2.5, 1)
    )
    _, second, third = adapters["b"].contexts
    assert "Current best metric: 2.0" in second.splitlines()
    assert "Current best metric: 3.0" in third.splitlines()
    summaries = [line for line in third.splitlines() if line.startswith("- contributor=")]
    assert len(summaries) == 2
    assert "metric=3 " in summaries[0] and "metric=2.5 " in summaries[1]


def test_episode_reference_and_parent() -> None:
    parent = "b" * 64
    episode = ResearchLoop(verify).run_repair_episode(
        _dummy_problem(), ScriptedAdapter([proposal(1)]), "a", 2.0, parent_attempt_id=parent
    )
    assert not episode.final.promoted
    assert episode.final.attempt.parent_attempt_id == parent


def test_budget_initial_best() -> None:
    outcomes = ResearchLoop(verify).run_budget(
        _dummy_problem(), ScriptedAdapter([proposal(1), proposal(3)]), "a", 2, initial_best=2.0
    )
    assert [turn.promoted for turn in outcomes] == [False, True]
    assert outcomes[1].marginal_delta == 1.0


def test_failed_receipt_with_metric_is_not_promoted() -> None:
    def fail(problem: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        return _make_receipt(
            problem, attempt, verdict=Verdict.FAIL, metric_value=9.0, failure_reason="failed"
        )

    (outcome,) = ResearchLoop(fail).run_budget(
        _dummy_problem(), ScriptedAdapter([proposal(1)]), "a", 1
    )
    assert outcome.receipt.metric_value == 9.0
    assert not outcome.promoted and outcome.marginal_delta == 0.0


def test_second_participant_solves_first_repeats() -> None:
    def mixed(problem: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        if attempt.contributor_id == "b":
            return verify(problem, attempt)
        return _make_receipt(problem, attempt, verdict=Verdict.FAIL, failure_reason="failed")

    result = ArenaRunner(ArenaConfig(graft_unsolved_only=True, max_repair_turns=1)).run_task(
        BenchmarkTaskEntry(_dummy_problem(), mixed),
        [
            ArenaParticipant(name, ScriptedAdapter([proposal(1), proposal(2)]))
            for name in ("a", "b")
        ],
    )
    assert [turn.attempt.contributor_id for turn in result.outcomes] == ["a", "b", "a"]


def test_open_task_with_owner_cannot_be_claimed(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("t", "p", "t", "d")
    path = board.tasks_dir / "t.yaml"
    path.write_text(path.read_text().replace("claimed_by: null", "claimed_by: alice"))
    assert board.load_task("t").claimed_by == "alice"
    with pytest.raises(TaskBoardError, match="cannot be claimed"):
        board.claim_task("t", "bob")
    assert board.load_task("t").claimed_by == "alice"


def test_budget_prompt_names_recorded_parent() -> None:
    adapter = _RecordingAdapter(ScriptedAdapter([proposal(1), proposal(2)]))
    first, second = ResearchLoop(verify).run_budget(_dummy_problem(), adapter, "a", 2)
    assert second.attempt.parent_attempt_id == first.attempt.attempt_id
    assert f"best_attempt_id={second.attempt.parent_attempt_id}" in adapter.contexts[1].splitlines()


def test_existing_task_refused_before_new_title_is_validated(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("t", "p", "t", "d")
    with pytest.raises(FileExistsError):
        board.create_task("t", "p", "", "d")


def test_blank_contributor_refused_before_lookup(tmp_path: Path) -> None:
    with pytest.raises(TaskBoardError, match="non-empty"):
        TaskBoard(tmp_path).claim_task("absent", " ")


def test_unscheduled_adapter_refused() -> None:
    from swarmlab.core.harness_turns import Schedule

    scheduled = ScriptedAdapter([proposal(1)])
    other = ScriptedAdapter([proposal(2)])
    with pytest.raises(ValueError, match="not scheduled"):
        ResearchLoop(verify).run_scheduled_episode(
            Schedule((id(scheduled),), 1, 1), _dummy_problem(), other, "a", None, None, None, None
        )
    assert other.remaining == 1
