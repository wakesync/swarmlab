from __future__ import annotations

import hashlib
import json
import sys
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
    with pytest.raises(ValueError):
        stress.ledger(host, 1, 1)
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
    with patch("subprocess.Popen") as run, patch("socket.socket") as network:
        for args in ([], ["--simulate"], ["--dry-run"]):
            assert stress.main(args) == 0
            receipt = json.loads(capsys.readouterr().out)
            assert not receipt["live"] and receipt["passed"]
            digest = receipt.pop("sha256")
            canonical = json.dumps(receipt, sort_keys=True, allow_nan=False)
            assert "robot-swarm" not in canonical
            assert hashlib.sha256(canonical.encode()).hexdigest() == digest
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
        ("run", "p99_ms", float("inf")),
        ("run", "error_rate", False),
        ("cleanup", "node_index", 0),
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
    assert "secret" not in text and "8.8.8.8" not in text and "robot-swarm" not in text


def test_overflow() -> None:
    def driver(req: dict[str, Any]) -> list[dict[str, float]]:
        rows = stress.simulate(req)
        if req["phase"] == "run":
            for row in rows:
                row["completed_turns_per_s"] = 1e308
        return rows

    receipt = stress.ladder(live=True, executor=driver)
    assert not receipt["passed"] and receipt["stages"][0]["failed_gate"] == "run"
    assert "Infinity" not in json.dumps(receipt, allow_nan=False)


def test_mount(host: dict[str, float]) -> None:
    host.update(tmpfs_used_mib=1024, available_mib=206 * 1024)
    budget = stress.ledger(host, 50)
    req = dict(phase="run", seconds=600, counts=[50], baseline_mib=[1024])
    row = stress.simulate(req)[0]
    assert row["peak_tmpfs_mib"] == budget["tmpfs_mib"] == 42 * 1024
    assert stress.passes(row, host, 50, 600)
    host["available_mib"] -= 1
    with pytest.raises(ValueError):
        stress.ledger(host, 50)
    assert not stress.passes(row, host, 50, 600)
    host["available_mib"] += 1
    host["tmpfs_total_mib"] = 56 * 1024
    assert not stress.passes(row, host, 50, 600)


def test_write_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch("os.replace", side_effect=OSError("disk full")),
        pytest.raises(SystemExit) as exit_info,
    ):
        stress.main(["--output", str(tmp_path / "receipt")])
    captured = capsys.readouterr()
    assert exit_info.value.code == 2 and "disk full" in captured.err
    receipt = json.loads(captured.out)
    assert receipt["passed"] and len(receipt["stages"]) == 3
    digest = receipt.pop("sha256")
    canonical = json.dumps(receipt, sort_keys=True, allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == digest
    assert not list(tmp_path.iterdir())


def test_invalid_output_skips_driver(tmp_path: Path) -> None:
    output = tmp_path / "missing" / "receipt"
    with patch.object(stress, "invoke") as driver, pytest.raises(SystemExit) as exit_info:
        stress.main(["--live", "--executor", sys.executable, "--output", str(output)])
    assert exit_info.value.code == 2
    driver.assert_not_called()


def test_invoke_failures(tmp_path: Path) -> None:
    driver = tmp_path / "driver"
    driver.write_text("#!/bin/sh\ncat >/dev/null\nexit 7\n")
    driver.chmod(0o700)
    req = {"phase": "inventory"}
    with pytest.raises(ValueError, match="driver failed"):
        stress.invoke(str(driver), req)
    driver.write_text("#!/bin/sh\ncat >/dev/null\necho 12345\n")
    with patch.object(stress, "LIMIT", 4), pytest.raises(ValueError, match="output too large"):
        stress.invoke(str(driver), req)
    driver.write_text("#!/bin/sh\nexec sleep 10\n")
    with patch("select.select", return_value=([], [], [])), pytest.raises(TimeoutError):
        stress.invoke(str(driver), req)


def test_live_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "receipt"
    args = ["--live", "--executor", sys.executable, "--output", str(output)]

    def driver(path: str, req: dict[str, Any]) -> list[dict[str, float]]:
        assert path == sys.executable and req["nodes"][0] == "robot-swarm-1"
        return stress.simulate(req)

    with patch.object(stress, "invoke", side_effect=driver) as mock:
        assert stress.main(args) == 0
    text = capsys.readouterr().out
    assert output.read_text() == text and "robot-swarm" not in text
    receipt = json.loads(text)
    assert receipt["live"] and receipt["nodes"][0] == "node-01"
    assert receipt["stages"][-1]["run_id"] == mock.call_args.args[1]["run_id"]
    digest = receipt.pop("sha256")
    canonical = json.dumps(receipt, sort_keys=True, allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == digest
    link = tmp_path / "link"
    link.symlink_to(output)
    with pytest.raises(SystemExit):
        stress.main(["--output", str(link)])
    assert link.is_symlink() and output.read_text() == text
    with pytest.raises(SystemExit):
        stress.main(["--live", "--executor", "ssh"])
