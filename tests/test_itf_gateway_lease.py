"""Bounded relation equality, Rust ITF replay and host claim integration."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster.gateway_lease import GatewayLeaseError, GatewaySlotBusyError, GatewaySlotPool
from swarmlab.core.gateway_lease import Event, Lifecycle, Slot
from swarmlab.core.itf import replay_itf_trace
from test_gateway_lease import FakeAuthority, StubChat


def invariants(s: Slot) -> dict[str, bool]:
    return {
        "inv_pin": not s.pins or (s.phase != "free" and s.pinned == s.generation),
        "inv_fence": s.writer in (0, s.generation),
        "inv_once": s.charges == int("a" in s.keys) + int("b" in s.keys),
        "inv_bound": 0 <= s.pins <= 2,
        "inv_stop": not s.stopped or s.phase == ("closing" if s.pins else "free"),
    }


def test_parity(tmp_path: Path) -> None:
    machine = Lifecycle()
    pending = [Slot()]
    seen: set[Slot] = set()
    sources: list[str] = []
    expected: list[dict[Event, object]] = []
    while pending:
        s = pending.pop()
        if s in seen:
            continue
        seen.add(s)
        checks = invariants(s)
        assert all(checks.values()), (s, checks)
        fields = cast(dict[str, object], machine.project(s)["s"])
        sources.append("{" + ",".join(f"{k}: {json.dumps(v)}" for k, v in fields.items()) + "}")
        edges: dict[Event, object] = {}
        for event in machine.actions(s):
            target = machine.step(s, event)
            # Refusals return the original object; repeated stop is accepted even if equal.
            edges[event] = {"accepted": target is not s, "post": machine.project(target)["s"]}
            pending.append(target)
        expected.append(edges)
    assert any(s.generation == 2 and s.stopped and s.pins == 2 and s.charges == 2 for s in seen)

    # Evaluate the protocol's complete event domain at every source, not sampled edges.
    oracle = tmp_path / SPEC.name
    oracle.write_text(
        SPEC.read_text().rsplit("}", 1)[0]
        + """
      var rows: List[Set[{event: Event, result: {accepted: bool, post: Slot}}]]
      action exportRows = all {
        s' = empty,
        rows' = SOURCES
      }
      action hold = all {s' = s, rows' = rows}
    }
    """.replace(
            "SOURCES",
            "[" + ",".join(sources) + '].foldl([], (acc, x) => acc.append(relation(x, "none")))',
        )
    )
    path = tmp_path / "rows.json"
    assert (
        simulate(
            "--init=exportRows",
            "--step=hold",
            "--max-samples=1",
            f"--out-itf={path}",
            spec=oracle,
            steps=1,
        )
        == 0
    )
    rows = json.loads(
        path.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
    )["states"][0]["rows"]
    for source, edges, row in zip(sources, expected, rows, strict=True):
        actual = {
            (r["event"]["op"], r["event"]["g"], r["event"]["key"]): r["result"] for r in row["#set"]
        }
        assert len(actual) == len(row["#set"])
        assert actual == edges, source


SPEC = Path(__file__).resolve().parents[1] / "specs/quint/gateway_lease_lifecycle.qnt"


def simulate(*args: str, spec: Path = SPEC, steps: int = 40) -> int:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    return subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            f"--max-steps={steps}",
            "--verbosity=0",
            *args,
        ],
        timeout=90,
        check=False,
    ).returncode


def test_replay(tmp_path: Path) -> None:
    assert (
        simulate("--max-samples=100", "--n-traces=100", f"--out-itf={tmp_path}/trace_{{seq}}.json")
        == 0
    )
    traces = list(tmp_path.glob("*.json"))
    assert len(traces) == 100
    states: list[Slot] = []
    for path in traces:
        replay_itf_trace(Lifecycle(), path.read_text(), visit=states.append)
    assert len(states) == 4100
    assert any(s.charges == 2 for s in states)
    assert any(s.generation == 2 for s in states)


@pytest.mark.parametrize(
    ("fault", "inv"),
    [
        ("steal", "pin"),
        ("stale", "fence"),
        ("duplicate", "once"),
        ("overflow", "bound"),
        ("leak", "stop"),
    ],
)
def test_mutant(tmp_path: Path, fault: str, inv: str) -> None:
    path = tmp_path / "fault.json"
    assert (
        simulate(
            "--max-samples=2000", f"--step={fault}", f"--invariant=inv_{inv}", f"--out-itf={path}"
        )
        == 1
    )
    valid: list[Slot] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(Lifecycle(), path.read_text(), visit=valid.append)
    assert len(valid) >= 3


def test_reassignment_fences_old_handles() -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="r", max_slots=1, max_attempts_per_slot=2)
    old = pool.acquire("x", "first")
    assert pool.release(old)
    lease = pool.acquire("x", "second")
    assert pool.is_active(lease)
    assert not pool.release(old)
    with pytest.raises(GatewayLeaseError), pool.attempt(old):
        pytest.fail("stale lease admitted")


def test_distinct_clients_share_turn_accounting() -> None:
    pool = GatewaySlotPool(FakeAuthority(), run_id="r")
    lease = pool.acquire("x", "first")
    for _ in range(2):
        pool.chat_client(
            lease, lambda token, headers: StubChat(headers=headers, token=token)
        ).complete([])
    assert pool.completed_turns(lease) == 1


def test_stop_holds_claim_until_final_pin_drains() -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="r", max_slots=1, max_attempts_per_slot=2)
    lease = pool.acquire("x", "first")
    with pytest.raises(GatewaySlotBusyError):
        pool.acquire("y", "third")
    other = GatewaySlotPool(authority, run_id="r")
    with pool.attempt(lease):
        with pool.attempt(lease):
            with pytest.raises(GatewaySlotBusyError), pool.attempt(lease):
                pytest.fail("excess pin admitted")
            pool.stop()
            pool.stop()
            assert not pool.active_leases()
        with pytest.raises(GatewaySlotBusyError):
            other.acquire("x", "third")
    fresh = other.acquire("x", "third")
    assert other.release(fresh)
    with pytest.raises(GatewayLeaseError):
        pool.acquire("x", "fourth")
