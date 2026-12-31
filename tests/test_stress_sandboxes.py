from __future__ import annotations

import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

spec = spec_from_file_location("stress", Path(__file__).parents[1] / "scripts/stress_sandboxes.py")
assert spec and spec.loader
stress: Any = module_from_spec(spec)
spec.loader.exec_module(stress)


@pytest.fixture
def host() -> dict[str, float]:
    return stress.simulate(dict(phase="inventory", counts=[1]))[0]


def test_shapes(host: dict[str, float]) -> None:
    assert stress.REFERENCE.charge == 3072
    assert stress.ledger(host, 50)["required_mib"] == 206 * 1024
    with pytest.raises(ValueError):
        stress.ledger(host, 51)
    assert stress.S.charge == 1152
    assert stress.ledger(host, 16, 151, stress.S)["tmpfs_mib"] == 115.5546875 * 1024
    assert stress.ledger(host, 10, 157, stress.S)["tmpfs_mib"] == 118.6015625 * 1024
    with pytest.raises(ValueError, match="tmpfs"):
        stress.ledger(host, 0, 167, stress.S)
    for active, asleep in [(17, 0), (0, 158), (11, 157)]:
        with pytest.raises(ValueError):
            stress.ledger(host, active, asleep, stress.S)


@pytest.mark.parametrize("key", stress.INVENTORY)
def test_missing(host: dict[str, float], key: str) -> None:
    del host[key]
    with pytest.raises(KeyError):
        stress.ledger(host, 50)


@pytest.mark.parametrize("key", (*stress.MINIMUM, *stress.READY, *stress.BLOCKERS))
def test_preflight(host: dict[str, float], key: str) -> None:
    host[key] = 1 if key in stress.BLOCKERS else host[key] - 1
    with pytest.raises(ValueError):
        stress.ledger(host, 50)


@pytest.mark.parametrize(
    ("key", "value"),
    [("available_mib", 210943), ("tmpfs_free_mib", 41983), ("tmpfs_used_mib", 79 * 1024)],
)
def test_budget(host: dict[str, float], key: str, value: int) -> None:
    host[key] = value
    with pytest.raises(ValueError):
        stress.ledger(host, 50)


def test_offline(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("subprocess.run") as run, patch("socket.socket") as network:
        for args in ([], ["--simulate"], ["--dry-run"]):
            assert stress.main(args) == 0
            receipt = json.loads(capsys.readouterr().out)
            assert not receipt["live"] and receipt["passed"]
            digest = receipt.pop("sha256")
            assert (
                hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest() == digest
            )
            stages = receipt["stages"]
            assert [s["resident"] for s in stages] == [50, 150, 300]
            assert stages[0]["counts"] == [9, 9, 8, 8, 8, 8]
            for stage in stages:
                assert set(stress.COUNTERS) <= stage.keys()
                assert stage["executing"] < stage["resident"]
                assert stage["verified_episodes_per_s"] == 0 < stage["completed_turns_per_s"]
                assert len(stage["inventory"]) == len(stage["cleanup"]) == 6
                assert all(set(stress.METRICS) <= row.keys() for row in stage["run"])
        for args in (["--live"], ["--executor", "ssh"], ["--live", "--dry-run"]):
            with pytest.raises(SystemExit):
                stress.main(args)
        run.assert_not_called()
        network.assert_not_called()


@pytest.mark.parametrize(
    ("phase", "key", "value"),
    [
        *(("cleanup", key, 1) for key in stress.LEAKS),
        ("inventory", "ksm", 1),
        ("run", "quarantined", 14),
        ("run", "peak_tmpfs_mib", 120 * 1024),
        ("run", "guest", 512),
        ("run", "p95_ms", 2001),
        ("run", "error_rate", 0.001),
        ("run", "p99_ms", float("nan")),
        ("run", "timeout", 0),
    ],
)
def test_abort(phase: str, key: str, value: float) -> None:
    calls: list[str] = []

    def faulty(req: dict[str, Any]) -> list[dict[str, float]]:
        calls.append(req["phase"])
        rows = stress.simulate(req)
        rows[0]["secret"] = 123456789
        if req["phase"] == phase:
            if key == "timeout":
                raise TimeoutError("8.8.8.8 secret")
            rows[-1][key] = value
        return rows

    receipt = stress.ladder(live=True, executor=faulty)
    assert not receipt["passed"] and len(receipt["stages"]) == 1
    assert receipt["stages"][0]["failed_gate"] == phase
    assert calls == (["inventory"] if phase == "inventory" else ["inventory", "run", "cleanup"])
    text = json.dumps(receipt, allow_nan=False)
    assert "secret" not in text and "8.8.8.8" not in text
