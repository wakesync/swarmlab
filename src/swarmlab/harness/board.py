"""Git-native YAML task board backed by board/tasks/<task_id>.yaml."""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import tempfile
from collections.abc import Generator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import yaml

from swarmlab.contracts import BoardTask, TaskStatus
from swarmlab.core.task_ownership import Operation, Task, decide

_TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")


class TaskBoardError(ValueError):
    """Raised when a task board invariant or validation check fails."""


class TaskBoard:
    """One-file-per-task git-native YAML coordination board."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._tasks_dir = root / "board" / "tasks"

    @property
    def root(self) -> Path:
        return self._root

    @property
    def tasks_dir(self) -> Path:
        return self._tasks_dir

    def _validate_task_id(self, task_id: str) -> str:
        if (
            not task_id
            or "/" in task_id
            or "\\" in task_id
            or "\x00" in task_id
            or ".." in task_id
            or not _TASK_ID_RE.fullmatch(task_id)
        ):
            raise TaskBoardError(f"Invalid task_id: {task_id!r}")
        return task_id

    def _task_path(self, task_id: str) -> Path:
        valid_id = self._validate_task_id(task_id)
        base_resolved = self._tasks_dir.resolve()
        candidate = (base_resolved / f"{valid_id}.yaml").resolve()
        if candidate.parent != base_resolved:
            raise TaskBoardError(f"Task path escapes board directory: {task_id!r}")
        return self._tasks_dir / f"{valid_id}.yaml"

    @property
    def _locks_dir(self) -> Path:
        return self._root / "board" / ".locks"

    @contextlib.contextmanager
    def _task_lock(self, task_id: str) -> Generator[None]:
        """Hold an exclusive OS lock serializing read/check/write on one task."""
        valid_id = self._validate_task_id(task_id)
        self._locks_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._locks_dir / f"{valid_id}.lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    @staticmethod
    def _serialize(task: BoardTask) -> bytes:
        payload = task.model_dump(mode="json")
        return yaml.safe_dump(payload, sort_keys=False).encode("utf-8")

    def _write_tmp(self, data: bytes) -> Path:
        """Write ``data`` to a unique fsynced temp file inside the tasks directory."""
        self._tasks_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self._tasks_dir, prefix=".pending-", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            try:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
        return tmp_path

    def _write_task(self, task: BoardTask) -> Path:
        """Atomically replace an existing task file. Caller must hold the task lock."""
        path = self._task_path(task.task_id)
        tmp_path = self._write_tmp(self._serialize(task))
        try:
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return path

    def _publish_new_task(self, task: BoardTask) -> Path:
        """Atomically create a task file, failing if it already exists (no clobber)."""
        path = self._task_path(task.task_id)
        tmp_path = self._write_tmp(self._serialize(task))
        try:
            os.link(tmp_path, path)
        except FileExistsError:
            raise FileExistsError(f"Task already exists: {task.task_id}") from None
        finally:
            tmp_path.unlink(missing_ok=True)
        return path

    def load_task(self, task_id: str) -> BoardTask:
        """Load and validate a single task by ID."""
        path = self._task_path(task_id)
        if not path.exists():
            raise FileNotFoundError(f"Task not found: {task_id}")
        raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TaskBoardError(f"Task file is not a YAML mapping: {path.name}")
        task = BoardTask.model_validate(cast(dict[str, object], raw))
        if task.task_id != task_id:
            raise TaskBoardError(f"Task ID mismatch in {path.name!r}")
        return task

    def list_tasks(
        self,
        status: TaskStatus | None = None,
        problem_id: str | None = None,
    ) -> list[BoardTask]:
        """List board tasks sorted by task_id, optionally filtered by status and problem_id."""
        if not self._tasks_dir.exists():
            return []
        tasks: list[BoardTask] = []
        for path in sorted(self._tasks_dir.glob("*.yaml")):
            task = self.load_task(path.stem)
            if status is not None and task.status is not status:
                continue
            if problem_id is not None and task.problem_id != problem_id:
                continue
            tasks.append(task)
        return tasks

    def create_task(
        self,
        task_id: str,
        problem_id: str,
        title: str,
        description: str,
        *,
        depends_on: Sequence[str] = (),
        tags: Sequence[str] = (),
        status: TaskStatus = TaskStatus.OPEN,
        created_at: datetime | None = None,
    ) -> BoardTask:
        """Create and persist a new BoardTask YAML file."""
        valid_id = self._validate_task_id(task_id)
        validated_deps: list[str] = []
        for dep_id in depends_on:
            valid_dep = self._validate_task_id(dep_id)
            if valid_dep == valid_id:
                raise TaskBoardError(f"Task cannot depend on itself: {valid_id!r}")
            validated_deps.append(valid_dep)

        path = self._task_path(valid_id)
        initial = decide(Task("present" if path.exists() else "missing"), "create", initial=status)
        if initial.reason:
            raise FileExistsError(f"Task already exists: {valid_id}")

        now = created_at if created_at is not None else datetime.now(UTC)
        task = BoardTask(
            task_id=valid_id,
            problem_id=problem_id,
            title=title,
            description=description,
            status=TaskStatus(initial.task.status),
            claimed_by=None,
            depends_on=tuple(validated_deps),
            tags=tuple(tags),
            created_at=now,
            updated_at=now,
        )
        self._publish_new_task(task)
        return task

    def _dependency_error(self, task: BoardTask) -> str | None:
        for dep_id in task.depends_on:
            try:
                dep_task = self.load_task(dep_id)
            except FileNotFoundError:
                return f"Task {task.task_id!r} depends on missing task {dep_id!r}"
            if dep_task.status is not TaskStatus.COMPLETED:
                return (
                    f"Task {task.task_id!r} blocked by unfinished dependency "
                    f"{dep_id!r} (status={dep_task.status.value})"
                )
        return None

    def claim_task(self, task_id: str, contributor_id: str) -> BoardTask:
        """Claim an open task whose dependencies are all completed."""
        return self._transition(task_id, "claim", contributor_id.strip())

    def complete_task(self, task_id: str, contributor_id: str) -> BoardTask:
        """Complete an open task directly or finish one's own claim."""
        return self._transition(task_id, "complete", contributor_id.strip())

    def release_task(self, task_id: str) -> BoardTask:
        """Administratively reopen any nonterminal task."""
        return self._transition(task_id, "release", None)

    def _transition(self, task_id: str, op: Operation, actor: str | None) -> BoardTask:
        if actor == "":
            raise TaskBoardError("contributor_id must be non-empty")
        with self._task_lock(task_id):
            task = self.load_task(task_id)
            state = Task(task.status, task.claimed_by)
            decision = decide(state, op, actor)
            dependency_error = None
            if decision.reason == "read":
                dependency_error = self._dependency_error(task)
                decision = decide(state, op, actor, dependencies=dependency_error is None)
            if decision.reason:
                messages = {
                    "terminal": f"Cannot release completed task {task_id!r}",
                    "unavailable": f"Task {task_id!r} cannot be claimed (status={task.status.value}, claimed_by={task.claimed_by!r})",
                    "completed": f"Task {task_id!r} is already completed",
                    "blocked": f"Task {task_id!r} is blocked and cannot be completed",
                    "foreign": f"Task {task_id!r} is claimed by {task.claimed_by!r}, not {actor!r}",
                }
                raise TaskBoardError(
                    dependency_error or messages.get(decision.reason, decision.reason)
                )
            updated = task.model_copy(
                update={
                    "status": TaskStatus(decision.task.status),
                    "claimed_by": decision.task.owner,
                    "updated_at": datetime.now(UTC),
                }
            )
            self._write_task(updated)
            return updated

    def ready_tasks(self, problem_id: str | None = None) -> list[BoardTask]:
        """Return all open tasks whose dependencies exist and are completed."""
        all_tasks = self.list_tasks()
        by_id = {task.task_id: task for task in all_tasks}
        ready: list[BoardTask] = []
        for task in all_tasks:
            if task.status is not TaskStatus.OPEN:
                continue
            if problem_id is not None and task.problem_id != problem_id:
                continue
            deps_done = all(
                dep_id in by_id and by_id[dep_id].status is TaskStatus.COMPLETED
                for dep_id in task.depends_on
            )
            if deps_done:
                ready.append(task)
        return ready
