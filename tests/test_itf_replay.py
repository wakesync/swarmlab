"""Real seeded traces, with coverage measured on the files actually replayed."""

import json
import subprocess
from pathlib import Path

import pytest

from swarmlab.core.itf import load_itf_trace, replay_itf_trace
from swarmlab.core.rlvr_session import Lifecycle


def test_quint_parity(tmp_path: Path) -> None:
    spec = Path(__file__).resolve().parents[1] / "specs/quint/rlvr_session_lifecycle.qnt"
    subprocess.run(
        [
            "quint",
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=100",
            "--max-steps=40",
            "--n-traces=100",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = sorted(tmp_path.glob("*.json"))
    assert len(paths) == 100
    seen: set[str] = set()
    for path in paths:
        text = path.read_text()
        replay_itf_trace(Lifecycle(), text)
        rows = json.loads(text)["states"]
        assert len(rows) == 41
        for row in rows:
            s = row["s"]
            phases = {env["phase"] for _, env in s["env"]["#map"]}
            if "scored" in phases:
                seen.add("scored")
            if s["status"] == "serving" and s["closing"]["#set"] and "scoring" in phases:
                seen.add("closeDuringScore")
            if s["status"] == "stopping" and phases & {"creating", "created"}:
                seen.add("stopDuringCreate")
            if s["status"] == "stopped":
                seen.add("stopped")
    assert seen == {"scored", "closeDuringScore", "stopDuringCreate", "stopped"}
    broken = json.loads(paths[0].read_text())
    broken["states"][2]["s"]["slots"]["#map"][0][1] = {"#bigint": "99"}
    with pytest.raises(ValueError, match="step 2: s"):
        replay_itf_trace(Lifecycle(), json.dumps(broken))


def test_nested_values() -> None:
    def decode(value: object) -> object:
        return load_itf_trace(json.dumps({"vars": ["x"], "states": [{"x": value}]}))[0]["x"]

    assert decode({"#set": [{"#tup": [1, {"a": True}]}, 2]}) == decode(
        {"#set": [2, {"#tup": [{"#bigint": "1"}, {"a": True}]}]}
    )
    assert decode(True) != decode(1)
    for bad in ({"#map": [[1, 2], [1, 3]]}, {"#bigint": "1.2"}, {"#unknown": [1]}):
        with pytest.raises(ValueError):
            decode(bad)
