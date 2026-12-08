"""Tests for git-native YAML TaskBoard."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from swarmlab.contracts import TaskStatus
from swarmlab.harness import TaskBoard, TaskBoardError


def test_create_load_and_list_tasks(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    assert board.list_tasks() == []
    assert board.ready_tasks() == []

    t1 = board.create_task(
        task_id="task-01",
        problem_id="prob-a",
        title="Baseline benchmark",
        description="Run baseline verification.",
        tags=("baseline", "cpu"),
    )
    t2 = board.create_task(
        task_id="task-02",
        problem_id="prob-b",
        title="Profile hotspot",
        description="Capture flamegraph for inner loop.",
    )

    assert (tmp_path / "board" / "tasks" / "task-01.yaml").exists()
    assert board.load_task("task-01") == t1
    assert [t.task_id for t in board.list_tasks()] == ["task-01", "task-02"]
    assert [t.task_id for t in board.list_tasks(problem_id="prob-a")] == ["task-01"]
    assert [t.task_id for t in board.list_tasks(status=TaskStatus.OPEN)] == ["task-01", "task-02"]
    assert board.list_tasks(status=TaskStatus.CLAIMED) == []

    # Duplicate creation is rejected.
    with pytest.raises(FileExistsError):
        board.create_task("task-01", "prob-a", "Dup", "Dup description")

    # Missing task raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        board.load_task("does-not-exist")

    assert t2.status is TaskStatus.OPEN


def test_dependency_gating_ready_claim_and_complete(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task(
        task_id="step-1",
        problem_id="prob-a",
        title="Prepare dataset",
        description="Generate deterministic fixtures.",
    )
    board.create_task(
        task_id="step-2",
        problem_id="prob-a",
        title="Run ablation",
        description="Depends on step-1 completing first.",
        depends_on=("step-1",),
    )
    board.create_task(
        task_id="step-orphan",
        problem_id="prob-a",
        title="Orphan dependency",
        description="Depends on missing task.",
        depends_on=("nonexistent-dep",),
    )

    # Only step-1 is ready; step-2 and step-orphan are gated.
    assert [t.task_id for t in board.ready_tasks()] == ["step-1"]

    with pytest.raises(TaskBoardError, match="unfinished dependency"):
        board.claim_task("step-2", "agent-a")

    with pytest.raises(TaskBoardError, match="missing task"):
        board.claim_task("step-orphan", "agent-a")

    # Claiming step-1 is not enough to unblock step-2; step-1 must be COMPLETED.
    claimed_1 = board.claim_task("step-1", "agent-a")
    assert claimed_1.status is TaskStatus.CLAIMED
    assert claimed_1.claimed_by == "agent-a"
    assert board.ready_tasks() == []

    with pytest.raises(TaskBoardError, match="unfinished dependency"):
        board.claim_task("step-2", "agent-b")

    # Complete step-1 -> step-2 becomes ready and claimable.
    completed_1 = board.complete_task("step-1", "agent-a")
    assert completed_1.status is TaskStatus.COMPLETED
    assert [t.task_id for t in board.ready_tasks()] == ["step-2"]

    claimed_2 = board.claim_task("step-2", "agent-b")
    assert claimed_2.status is TaskStatus.CLAIMED
    assert claimed_2.claimed_by == "agent-b"

    completed_2 = board.complete_task("step-2", "agent-b")
    assert completed_2.status is TaskStatus.COMPLETED
    assert board.ready_tasks() == []


def test_double_claim_release_and_completion_guards(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("t-guard", "prob-a", "Guarded task", "Verify lifecycle transitions.")

    board.claim_task("t-guard", "agent-1")

    # Double claim rejected (both same and different contributor).
    with pytest.raises(TaskBoardError, match="cannot be claimed"):
        board.claim_task("t-guard", "agent-1")
    with pytest.raises(TaskBoardError, match="cannot be claimed"):
        board.claim_task("t-guard", "agent-2")

    # Another contributor cannot complete someone else's claimed task.
    with pytest.raises(TaskBoardError, match="claimed by"):
        board.complete_task("t-guard", "agent-2")

    # Releasing returns task to OPEN and clears claimed_by.
    released = board.release_task("t-guard")
    assert released.status is TaskStatus.OPEN
    assert released.claimed_by is None
    assert [t.task_id for t in board.ready_tasks()] == ["t-guard"]

    # Now agent-2 can claim and complete it.
    board.claim_task("t-guard", "agent-2")
    board.complete_task("t-guard", "agent-2")

    # Completed task cannot be re-claimed, re-completed, or released.
    with pytest.raises(TaskBoardError, match="cannot be claimed"):
        board.claim_task("t-guard", "agent-3")
    with pytest.raises(TaskBoardError, match="already completed"):
        board.complete_task("t-guard", "agent-2")
    with pytest.raises(TaskBoardError, match="Cannot release completed"):
        board.release_task("t-guard")


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "..",
        "../escape",
        "../../etc/passwd",
        "/etc/passwd",
        "nested/task",
        "nested\\task",
        "a..b",
        ".hidden",
        "UPPERCASE",
        "task\x00null",
    ],
)
def test_path_traversal_and_invalid_task_ids_rejected(tmp_path: Path, bad_id: str) -> None:
    board = TaskBoard(tmp_path)

    with pytest.raises(TaskBoardError, match="Invalid task_id"):
        board.create_task(bad_id, "prob-a", "Bad", "Should be rejected")
    with pytest.raises(TaskBoardError, match="Invalid task_id"):
        board.load_task(bad_id)
    with pytest.raises(TaskBoardError, match="Invalid task_id"):
        board.claim_task(bad_id, "agent-1")
    with pytest.raises(TaskBoardError, match="Invalid task_id"):
        board.complete_task(bad_id, "agent-1")
    with pytest.raises(TaskBoardError, match="Invalid task_id"):
        board.release_task(bad_id)
    with pytest.raises(TaskBoardError, match="Invalid task_id"):
        board.create_task("valid-task", "prob-a", "Bad dep", "Desc", depends_on=(bad_id,))


def test_self_dependency_rejected(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    with pytest.raises(TaskBoardError, match="cannot depend on itself"):
        board.create_task("loop-task", "prob-a", "Self dep", "Desc", depends_on=("loop-task",))


def _run_concurrently(workers: int, target: Callable[[int], None]) -> None:
    """Start ``workers`` threads released together by a barrier and join them all."""
    barrier = threading.Barrier(workers)

    def _runner(index: int) -> None:
        barrier.wait(timeout=10.0)
        target(index)

    threads = [threading.Thread(target=_runner, args=(i,)) for i in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
    assert not any(thread.is_alive() for thread in threads)


def _stray_files(board: TaskBoard) -> list[str]:
    return sorted(p.name for p in board.tasks_dir.iterdir() if p.suffix != ".yaml")


def test_concurrent_claim_has_exactly_one_winner(tmp_path: Path) -> None:
    workers = 16
    for round_index in range(5):
        root = tmp_path / f"round-{round_index}"
        TaskBoard(root).create_task("race-task", "prob-a", "Race", "Only one claimant wins.")
        winners: list[str] = []
        losers: list[str] = []
        unexpected: list[BaseException] = []
        guard = threading.Lock()

        def _claim(
            index: int,
            root: Path = root,
            winners: list[str] = winners,
            losers: list[str] = losers,
            unexpected: list[BaseException] = unexpected,
            guard: threading.Lock = guard,
        ) -> None:
            agent = f"agent-{index}"
            try:
                # A separate TaskBoard per thread models independent processes.
                TaskBoard(root).claim_task("race-task", agent)
            except TaskBoardError as exc:
                with guard:
                    losers.append(str(exc))
            except BaseException as exc:
                with guard:
                    unexpected.append(exc)
            else:
                with guard:
                    winners.append(agent)

        _run_concurrently(workers, _claim)

        assert unexpected == []
        assert len(winners) == 1
        assert len(losers) == workers - 1
        assert all("cannot be claimed" in message for message in losers)
        board = TaskBoard(root)
        final = board.load_task("race-task")
        assert final.status is TaskStatus.CLAIMED
        assert final.claimed_by == winners[0]
        assert _stray_files(board) == []


def test_concurrent_create_has_exactly_one_winner_and_no_clobber(tmp_path: Path) -> None:
    workers = 16
    winners: list[int] = []
    losers: list[int] = []
    unexpected: list[BaseException] = []
    guard = threading.Lock()

    def _create(index: int) -> None:
        try:
            TaskBoard(tmp_path).create_task(
                "dup-task", "prob-a", f"Title {index}", f"Description {index}"
            )
        except FileExistsError:
            with guard:
                losers.append(index)
        except BaseException as exc:
            with guard:
                unexpected.append(exc)
        else:
            with guard:
                winners.append(index)

    _run_concurrently(workers, _create)

    assert unexpected == []
    assert len(winners) == 1
    assert len(losers) == workers - 1
    board = TaskBoard(tmp_path)
    final = board.load_task("dup-task")
    # The stored file is the winner's content, never a later creator's.
    assert final.title == f"Title {winners[0]}"
    assert final.description == f"Description {winners[0]}"
    assert [t.task_id for t in board.list_tasks()] == ["dup-task"]
    assert _stray_files(board) == []


def test_create_does_not_overwrite_existing_claimed_task(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("keep-task", "prob-a", "Original", "Original description")
    board.claim_task("keep-task", "agent-1")
    with pytest.raises(FileExistsError, match="already exists"):
        board.create_task("keep-task", "prob-a", "Replacement", "Replacement description")
    kept = board.load_task("keep-task")
    assert kept.title == "Original"
    assert kept.status is TaskStatus.CLAIMED
    assert kept.claimed_by == "agent-1"
    assert _stray_files(board) == []


def test_concurrent_claim_and_release_never_corrupts_task(tmp_path: Path) -> None:
    board = TaskBoard(tmp_path)
    board.create_task("churn-task", "prob-a", "Churn", "Mixed transitions stay consistent.")
    unexpected: list[BaseException] = []
    guard = threading.Lock()

    def _churn(index: int) -> None:
        local = TaskBoard(tmp_path)
        for _ in range(20):
            try:
                if index % 2 == 0:
                    local.claim_task("churn-task", f"agent-{index}")
                else:
                    local.release_task("churn-task")
                local.load_task("churn-task")
            except TaskBoardError:
                continue
            except BaseException as exc:
                with guard:
                    unexpected.append(exc)
                return

    _run_concurrently(8, _churn)

    assert unexpected == []
    final = board.load_task("churn-task")
    assert (final.status is TaskStatus.CLAIMED) == (final.claimed_by is not None)
    assert final.status in (TaskStatus.OPEN, TaskStatus.CLAIMED)
    assert _stray_files(board) == []
