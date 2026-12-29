"""Bounded local schedule. One input settles one admitted attempt.

Adapter keys are run-local identities, not contributor names. The read-only
parent advances at round boundaries; the comparison metric moves immediately.
"""

from dataclasses import dataclass, replace
from math import isfinite
from operator import index
from typing import Literal

type Result = Literal["proposal", "verification", "fail", "pass"]


@dataclass(frozen=True)
class Turn:
    result: Result
    attempt: str
    metric: float | None = None
    delta: float = 0.0

    def promotes(self, reference: float | None) -> bool:
        return (
            self.result == "pass"
            and self.metric is not None
            and isfinite(self.metric)
            and (reference is None or self.delta > 0)
        )


@dataclass(frozen=True)
class Schedule:
    adapters: tuple[int, ...]
    rounds: int
    cap: int
    unsolved_only: bool = False
    round_no: int = 1
    index: int = 0
    used: int = 0
    abandoned: frozenset[int] = frozenset()
    solved: frozenset[int] = frozenset()
    metric: float | None = None
    winner: str | None = None
    parent: str | None = None

    def __post_init__(self) -> None:
        # Preserve range()'s integral bounds when using a cursor instead.
        if not self.adapters or index(self.rounds) < 0 or index(self.cap) < 1:
            raise ValueError("invalid schedule bounds")

    @property
    def done(self) -> bool:
        return self.round_no > self.rounds

    def settle(self, turn: Turn) -> "Schedule":
        if self.done:
            return self
        if turn.result in ("fail", "verification") and self.used + 1 < self.cap:
            return replace(self, used=self.used + 1)
        abandoned = self.abandoned
        solved = self.solved
        if turn.result == "proposal":
            abandoned = abandoned | {self.adapters[self.index]}
        elif turn.result == "pass" and self.unsolved_only:
            solved = solved | {self.index}
        promoted = turn.promotes(self.metric)
        winner = turn.attempt if promoted else self.winner
        metric = turn.metric if promoted else self.metric
        # Eligibility only decreases, so a single scan suffices even for a
        # very large configured budget. Never walk empty rounds.
        index = self.index + 1
        for _ in self.adapters:
            i = index % len(self.adapters)
            if self.adapters[i] not in abandoned and i not in solved:
                break
            index += 1
        else:
            return replace(
                self,
                round_no=self.rounds + 1,
                index=0,
                used=0,
                abandoned=abandoned,
                solved=solved,
                metric=metric,
                winner=winner,
            )
        wrapped = index >= len(self.adapters)
        return replace(
            self,
            round_no=self.round_no + int(wrapped),
            index=index % len(self.adapters),
            used=0,
            abandoned=abandoned,
            solved=solved,
            metric=metric,
            winner=winner,
            parent=winner if wrapped else self.parent,
        )
