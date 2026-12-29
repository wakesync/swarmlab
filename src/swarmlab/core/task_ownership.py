"""One serialized operation on a git-native task, not an ownership lease."""

from dataclasses import dataclass
from typing import Literal

type Operation = Literal["create", "claim", "complete", "release"]


@dataclass(frozen=True)
class Task:
    status: str = "missing"
    owner: str | None = None


@dataclass(frozen=True)
class Decision:
    task: Task
    reason: str = ""


def decide(
    task: Task,
    op: Operation,
    actor: str | None = None,
    *,
    dependencies: bool | None = None,
    initial: str = "open",
) -> Decision:
    """Unknown dependencies request a read only after local guards succeed."""
    if op == "create":
        return Decision(Task(initial)) if task.status == "missing" else Decision(task, "exists")
    if task.status == "missing":
        return Decision(task, "missing")
    if op == "release":
        return Decision(task, "terminal") if task.status == "completed" else Decision(Task("open"))
    if not actor:
        return Decision(task, "empty")
    if op == "claim":
        if task.status != "open" or task.owner is not None:
            return Decision(task, "unavailable")
    elif task.status == "completed":
        return Decision(task, "completed")
    elif task.status == "blocked":
        return Decision(task, "blocked")
    elif task.status == "claimed" and task.owner != actor:
        return Decision(task, "foreign")
    if dependencies is None:
        return Decision(task, "read")
    if not dependencies:
        return Decision(task, "unfinished")
    return Decision(Task("claimed" if op == "claim" else "completed", actor))
