"""Complete bounded GPU successor parity, ITF replay and isolated controls."""

import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from swarmlab.core.gpu_slots import Slots
from swarmlab.core.itf import load_itf_trace, replay_itf_trace
from swarmlab.sandbox.gpu_slot_pool import GpuPoolExhausted, GpuSlotPool, parse_gpu_device_specs
from test_itf_task_ownership import Fields, Model

START = Slots(((2, 4), (7, 8)))
REQUESTS = {"one": (1, 0), "large": (1, 8), "two": (2, 0), "twoLarge": (2, 8), "oversize": (1, 9)}
GROUPS = {"A": (2,), "B": (7,), "Pair": (2, 7)}
INDICES = {"A": 2, "B": 7, "X": 8}
RELEASES = {mode + key: group for mode in ("clean", "dirty") for key, group in GROUPS.items()}
MARKS = {"mark" + key: index for key, index in INDICES.items()}
CLEARS = {"clear" + key: index for key, index in INDICES.items()}


def inputs(_: Slots) -> Iterable[str]:
    return (*REQUESTS, *RELEASES, *MARKS, *CLEARS)


def apply(state: Slots, event: str) -> tuple[bool, Slots]:
    if event in REQUESTS:
        post, group = state.reserve(*REQUESTS[event])
        if group:
            assert post.groups - state.groups == {group}
        return bool(group), post
    try:
        if event in RELEASES:
            return True, state.release(RELEASES[event], event.startswith("dirty"), "fault")
        if event in MARKS:
            return True, state.mark(MARKS[event], " manual ")
        if event in CLEARS:
            return True, state.clear(CLEARS[event])
    except ValueError as exc:
        if event in RELEASES:
            assert str(exc) == "unknown, forged or released GPU lease"
        elif event in MARKS:
            assert str(exc) == "unknown GPU"
        else:
            assert str(exc) == "unknown or leased GPU"
        return False, state
    raise AssertionError(event)


def fields(state: Slots) -> Fields:
    assert state.inventory == START.inventory
    assert state.groups <= set(GROUPS.values())
    assert sum(map(len, state.groups)) == len(state.active)
    faults = dict(state.quarantine)
    assert len(faults) == len(state.quarantine) and faults.keys() <= {2, 7}
    return {
        "a": 2 in state.active,
        "b": 7 in state.active,
        "pair": (2, 7) in state.groups,
        "qa": faults.get(2, ""),
        "qb": faults.get(7, ""),
    }


MODEL = Model("gpu_slot_pool_lifecycle", START, fields, inputs, apply)
CONTROLS = {
    "reuseDirty": "inv_reserve",
    "partial": "inv_refusal",
    "splitLease": "inv_release",
    "forgetDirty": "inv_teardown",
    "skipActive": "inv_quarantine",
    "clearLive": "inv_clear",
}
WITNESSES = (
    "paired",
    "independent",
    "filtered",
    "exhausted",
    "splitDenied",
    "dirtyPairReleased",
    "markedLive",
    "clearDenied",
    "restored",
)


def test_parity(tmp_path: Path) -> None:
    # Active devices can only have manual marks. Counting both insertion
    # orders: 13 idle, 8 per singleton, 5 each for pair and independent.
    assert MODEL.parity(tmp_path) == (39, 39 * 17)


def test_replay(tmp_path: Path) -> None:
    MODEL.replay(tmp_path)


@pytest.mark.parametrize("step", ["step", *CONTROLS])
def test_gpu_invariants(tmp_path: Path, step: str) -> None:
    declared = re.findall(r"\bval (inv_\w+)\s*=", MODEL.spec.read_text())
    assert sorted(declared) == sorted(CONTROLS.values())
    path = tmp_path / "fault.json"
    extra = ["--witnesses", *WITNESSES] if step == "step" else [f"--out-itf={path}"]
    env = dict(os.environ, NO_COLOR="1")
    env.pop("FORCE_COLOR", None)
    proc = subprocess.run(
        [
            "quint",
            "run",
            str(MODEL.spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=2000",
            "--max-steps=40",
            "--verbosity=1",
            f"--step={step}",
            "--invariants",
            *declared,
            *extra,
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        check=False,
    )
    if step == "step":
        assert proc.returncode == 0 and "[ok] No violation found" in proc.stdout, proc.stdout
        reached = re.findall(
            r"^(\w+) was witnessed in [1-9]\d* trace\(s\) out of 2000 explored",
            proc.stdout,
            re.MULTILINE,
        )
        assert set(reached) == set(WITNESSES), proc.stdout
    else:
        assert proc.returncode == 1 and "[violation]" in proc.stdout, proc.stdout
        assert re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE) == [
            CONTROLS[step]
        ], proc.stdout
        text = path.read_text()
        final = len(load_itf_trace(text)) - 1
        with pytest.raises(ValueError, match=rf"step {final}:"):
            replay_itf_trace(MODEL, text)


@pytest.mark.parametrize("source", ["uuid.uuid4", "time.monotonic"])
def test_reserve_failure_leaves_pool_unchanged(source: str) -> None:
    pool = GpuSlotPool(parse_gpu_device_specs(["2"]))
    before = pool.health_snapshot()
    with (
        patch(f"swarmlab.sandbox.gpu_slot_pool.{source}", side_effect=OSError("unavailable")),
        pytest.raises(OSError, match="unavailable"),
    ):
        pool.reserve()
    assert pool.health_snapshot() == before
    assert not pool._slots.active
    assert not pool._leases
    pool.release(pool.reserve())


def test_pool_lease_reuse_and_overlapping_quarantine() -> None:
    pool = GpuSlotPool(parse_gpu_device_specs(["7:GPU-7:B:8", "2:GPU-2:A:4"]))
    old = pool.reserve(2)
    pool.release(old)
    current = pool.reserve(2)
    assert pool.health_snapshot()["active_gpu_slots"] == 2
    for invalid in (old, replace(current)):
        with pytest.raises(ValueError, match=r"^unknown, forged or released GPU lease$"):
            pool.release(invalid, dirty=True)
    pool.quarantine(7, " check ")
    with pytest.raises(ValueError, match=r"^unknown or leased GPU$"):
        pool.clear_quarantine(7)
    pool.release(current)
    assert pool.health_snapshot()["quarantined_gpus"] == {7: "check"}
    with pytest.raises(GpuPoolExhausted, match=r"^no suitable GPU slots$"):
        pool.reserve(2)
    pool.quarantine(2, "inspect")
    pool.quarantine(7, "recheck")
    marked = cast(dict[int, str], pool.health_snapshot()["quarantined_gpus"])
    assert list(marked.items()) == [(7, "recheck"), (2, "inspect")]
    pool.clear_quarantine(7)
    pool.clear_quarantine(2)
    pool.release(pool.reserve(2), dirty=True)
    dirty = cast(dict[int, str], pool.health_snapshot()["quarantined_gpus"])
    assert list(dirty.items()) == [(2, "unclean release"), (7, "unclean release")]
