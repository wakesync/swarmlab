"""Rank abstraction for the production repair and arena scheduler."""

from collections.abc import Iterable
from pathlib import Path

import pytest

from swarmlab.core.harness_turns import Schedule, Turn
from test_itf_task_ownership import Fields, Model

MODES = ("arena", "alias", "unsolved")


def inputs(x: Schedule | None) -> Iterable[str]:
    return MODES if x is None else ("proposal", "verification", "fail", "low", "high", "invalid")


def apply(x: Schedule | None, e: str) -> tuple[bool, Schedule | None]:
    if x is None:
        return True, Schedule((0, 0 if e == "alias" else 1), 2, 2, e == "unsolved")
    if e in ("proposal", "verification", "fail"):
        turn = Turn(e, "")
    else:
        metric = {"low": 1, "high": 2, "invalid": float("nan")}[e]
        turn = Turn(
            "pass",
            str(metric),
            metric,
            max(0, metric - (x.metric or 0)) if x.metric is not None else 0,
        )
    post = x.settle(turn)
    return post is not x, post


def fields(x: Schedule | None) -> Fields:
    mode = (
        ""
        if x is None
        else "unsolved"
        if x.unsolved_only
        else "alias"
        if x.adapters[0] == x.adapters[1]
        else "arena"
    )
    state = x or Schedule((0, 1), 2, 2)
    assert state.metric == (int(state.winner) if state.winner else None)
    return {
        "mode": mode,
        "roundNo": state.round_no,
        "i": state.index,
        "used": state.used,
        "a": state.adapters[0] in state.abandoned,
        "b": state.adapters[1] in state.abandoned,
        "solvedA": 0 in state.solved,
        "solvedB": 1 in state.solved,
        "best": int(state.winner or 0),
        "parent": int(state.parent or 0),
    }


MODEL = Model[Schedule | None]("harness_turns", None, fields, inputs, apply)


def test_parity(tmp_path: Path) -> None:
    print(MODEL.parity(tmp_path))


def test_replay(tmp_path: Path) -> None:
    MODEL.replay(tmp_path)


@pytest.mark.parametrize(
    ("fault", "inv"),
    [
        ("extra", "slots"),
        ("forget", "quarantine"),
        ("split", "alias"),
        ("repeatSolved", "solved"),
        ("regress", "promotion"),
        ("move", "parent"),
        ("skipSecond", "cursor"),
        ("lateRetry", "terminal"),
    ],
)
def test_fault(tmp_path: Path, fault: str, inv: str) -> None:
    MODEL.reject(tmp_path, fault, inv)
