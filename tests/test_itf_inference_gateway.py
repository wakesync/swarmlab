"""Compare every bounded gateway edge, including refusals, with evaluated Quint."""

import json
import shutil
import subprocess
from dataclasses import asdict
from itertools import batched
from pathlib import Path

import pytest

from swarmlab.core.inference_gateway import Lifecycle, Server
from swarmlab.core.itf import replay_itf_trace

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/inference_gateway_lifecycle.qnt"
FAULTS = {
    "overflow": "permit",
    "stale": "auth",
    "ignoreHeld": "budget",
    "late": "charge",
    "redispatch": "replay",
    "obsolete": "publish",
    "recycle": "retire",
}


def invariants(s: Server) -> dict[str, bool]:
    own = s.phase in ("held", "sent") and not (s.lane == "reset" and s.revision == "reset")
    return {
        "permit": 0 <= s.active <= 1
        and (s.lane != "listener" or not s.stopped or s.active <= s.status),
        "auth": s.lane != "auth" or s.revision == "same" or not (s.held or s.calls or s.used),
        "budget": 0 <= s.held <= 3
        and s.held == s.rival + (1 if s.lane == "retry" and s.used == 2 else 2) * own,
        "charge": s.used == s.receipts,
        "replay": s.cache == "empty" or s.phase not in ("leased", "held", "sent"),
        "publish": s.phase != "finished"
        or s.cache != "hit"
        or (s.generation == s.lease and s.reply in ("ok", "over")),
        "retire": not s.lapsed or s.lease != s.generation,
    }


def simulate(*args: str, spec: Path = SPEC, steps: int = 40) -> int:
    quint = shutil.which("quint")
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


def test_parity(tmp_path: Path) -> None:
    machine = Lifecycle()
    pending = [machine.initial()]
    seen: dict[Server, dict[str, object]] = {}
    while pending:
        s = pending.pop()
        if s in seen:
            continue
        assert all(invariants(s).values()), s
        edges: dict[str, object] = {}
        for e in machine.actions(s):
            t = machine.step(s, e)
            edges[e] = {"accepted": t is not s, "post": asdict(t)}
            pending.append(t)
        seen[s] = edges
    assert any(s.stopped and s.used for s in seen)
    assert any(s.calls == 2 and s.used == 3 for s in seen)
    assert any(s.generation == 2 and s.lease == 0 and s.phase == "finished" for s in seen)
    assert any(not s.member and s.phase == "finished" and s.calls == 1 for s in seen)
    assert any(not s.member and s.phase == "done" and s.status == 200 for s in seen)
    assert any(s.rival and not s.used and s.phase == "charged" for s in seen)
    oracle = tmp_path / SPEC.name
    path = tmp_path / "rows.json"
    for chunk in batched(seen, 64):
        sources = [
            "{" + ",".join(f"{k}: {json.dumps(v)}" for k, v in asdict(x).items()) + "}"
            for x in chunk
        ]
        oracle.write_text(
            SPEC.read_text().rsplit("}", 1)[0]
            + """
          var rows: List[Set[{event:str,result:Result}]]
          action exportRows = all { s' = empty,
            rows' = [SOURCES].foldl([], (acc,x) => acc.append(relation(x,"none"))) }
          action hold = all {s' = s, rows' = rows}
        }
        """.replace("SOURCES", ",".join(sources))
        )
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
        for source, row in zip(chunk, rows, strict=True):
            actual = {item["event"]: item["result"] for item in row["#set"]}
            assert len(actual) == len(row["#set"])
            assert json.dumps(actual, sort_keys=True) == json.dumps(seen[source], sort_keys=True), (
                source
            )


def test_replay(tmp_path: Path) -> None:
    assert (
        simulate("--max-samples=100", "--n-traces=100", f"--out-itf={tmp_path}/trace_{{seq}}.json")
        == 0
    )
    traces = list(tmp_path.glob("*.json"))
    assert len(traces) == 100
    states: list[Server] = []
    for path in traces:
        replay_itf_trace(Lifecycle(), path.read_text(), visit=states.append)
    assert len(states) == 4100
    assert {s.lane for s in states} == {"start", *Lifecycle().actions(Server())}


@pytest.mark.parametrize(("fault", "target"), FAULTS.items())
def test_mutant(tmp_path: Path, fault: str, target: str) -> None:
    path = tmp_path / "fault.json"
    assert (
        simulate(
            "--max-samples=2000",
            f"--step={fault}",
            f"--out-itf={path}",
            "--invariants",
            *(f"inv_{name}" for name in FAULTS.values()),
        )
        == 1
    )
    valid: list[Server] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(Lifecycle(), path.read_text(), visit=valid.append)
    states = json.loads(
        path.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
    )["states"]
    assert len(valid) == len(states) - 1
    last = Server(**states[-1]["s"])
    assert [k for k, v in invariants(last).items() if not v] == [target]
