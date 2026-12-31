"""Synthetic local artifacts and normalized public receipts only."""

import hashlib
import io
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

Data = dict[str, Any]
v = SimpleNamespace(**runpy.run_path(str(Path(__file__).parents[1] / "scripts/vast_preflight.py")))


@pytest.fixture
def manifest(tmp_path: Path) -> Data:
    rows: list[Data] = []
    for i in range(48):
        name = f"model-{i}.safetensors"
        content = bytes([i, 0])
        (tmp_path / name).write_bytes(content)
        rows.append(dict(path=name, bytes=2, sha256=hashlib.sha256(content).hexdigest()))
    data = {"shards": rows}
    v.publish_stage(tmp_path, json.dumps(data).encode(), total=96)
    return data


def test_stage(tmp_path: Path, manifest: Data) -> None:
    raw = json.dumps(manifest).encode()
    v.verify_stage(tmp_path, raw, total=96)
    with pytest.raises(ValueError):
        v.validate_manifest(raw)
    shard = tmp_path / "model-47.safetensors"
    for content in (b"/", b"/x"):
        shard.write_bytes(content)
        with pytest.raises(ValueError):
            v.verify_stage(tmp_path, raw, total=96)
    shard.rename(tmp_path / "other")
    shard.symlink_to("other")
    with pytest.raises(OSError):
        v.verify_stage(tmp_path, raw, total=96)
    (tmp_path / ".complete").unlink()
    with pytest.raises(FileNotFoundError):
        v.verify_stage(tmp_path, raw, total=96)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("path", "../outside"),
        ("path", "model-1.safetensors"),
        ("bytes", True),
        ("bytes", 0),
        ("sha256", "x" * 64),
    ],
)
def test_manifest(manifest: Data, field: str, bad: object) -> None:
    manifest["shards"][0][field] = bad
    with pytest.raises(ValueError):
        v.validate_manifest(json.dumps(manifest).encode(), total=96)


def test_strict() -> None:
    for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b" " * (v.LIMIT + 1)):
        with pytest.raises(ValueError):
            v.parse(raw)
    with pytest.raises(ValueError):
        v.validate_manifest(b'{"shards":[]}', total=0)


def test_cache(tmp_path: Path) -> None:
    key = (580, "abcdef123456", 4, 4)
    assert v.cache_key(*key) == "sm120-580-abcdef123456-tp4-ep4.tar.gz"
    (tmp_path / v.cache_key(*key)).write_bytes(b"cache")
    v.verify_cache(tmp_path, hashlib.sha256(b"cache").hexdigest(), *key)
    with pytest.raises(ValueError):
        v.verify_cache(tmp_path, "0" * 64, *key)
    with pytest.raises(ValueError):
        v.cache_key(580, "../invalid", 8, 8)


def offers(n: int = 4) -> list[Data]:
    return [
        dict(
            machine_id=i,
            verified=True,
            gpu_name="RTX PRO 6000",
            gpu_ram_gib=96,
            num_gpus=n,
            cpu_ram_gib=320 if n == 4 else 384,
            disk_bw_mbps=2000,
            inet_down_mbps=1500,
            reliability=0.97,
            pcie_gen=4,
            pcie_gbps=31,
            hourly_usd=5,
        )
        for i in range(1, 4)
    ]


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("gpu_name", "RTX 6000D"),
        ("gpu_ram_gib", 84),
        ("verified", 1),
        ("num_gpus", 2),
        ("cpu_ram_gib", 319),
        ("disk_bw_mbps", 1999),
        ("inet_down_mbps", 1499),
        ("reliability", 0.969),
        ("pcie_gen", 3),
        ("pcie_gen", 4.0),
        ("host_id", True),
        ("machine_id", True),
        ("hourly_usd", 5.01),
        ("machine_id", 1),
    ],
)
def test_rejections(key: str, bad: object) -> None:
    rows = offers()
    rows[-1][key] = bad
    result = v.evaluate_market(rows, 5)
    assert result["status"] == "NO_GO" and result["offers"][-1]["reasons"] == [key]


def test_market() -> None:
    rows = offers(8)
    result = v.evaluate_market(rows, 5)
    assert result["status"] == "READY" and result["offers"][0]["warnings"] == ["pcie_bandwidth"]
    assert v.evaluate_market(rows[:2], 5)["status"] == "NO_GO"
    rows[0]["cpu_ram_gib"] = 383
    assert v.evaluate_market(rows, 5)["status"] == "NO_GO"
    rows[0]["cpu_ram_gib"] = 192
    assert v.evaluate_market(rows, 5, hbm=True)["status"] == "READY"


POLICY = {"cap_usd": 25, "max_wall_s": 100}
LIVE: Data = dict(projected_spend_usd=19.99, elapsed_s=99, paused_idle_hours=23.9)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("projected_spend_usd", 20),
        ("elapsed_s", 100),
        ("paused_idle_hours", 24),
        ("elapsed_s", float("nan")),
        ("elapsed_s", -1),
        ("elapsed_s", None),
    ],
)
def test_watchdog(key: str, bad: object) -> None:
    delete = Mock()
    assert v.watchdog(POLICY, LIVE)["action"] == "CONTINUE"
    result = v.watchdog(POLICY, {**LIVE, key: bad}, terminator=delete)
    expected = ["invalid_input"] if isinstance(bad, float) and math.isnan(bad) else [key]
    assert result["action"] == "TERMINATE" and result["reasons"] == expected
    delete.assert_not_called()
    v.watchdog(POLICY, {}, execute=True, terminator=delete)
    delete.assert_called_once_with()


def test_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    delete = Mock()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"{}")))
    assert v.main(["--watchdog", "--execute"], terminator=delete) == 1
    delete.assert_called_once_with()


@pytest.fixture
def evidence(manifest: Data) -> Data:
    envelope = dict(cap_usd=25, shape=4, hbm=False, stop_epoch=100, max_hourly_usd=5)
    data: Data = dict(
        **envelope,
        approval=dict(**envelope, decision="GO", by="Shadow", channel="cc-inference"),
        active=dict(modal=0, vast=0, aws=0),
        parity=dict(six_on_main=True, witness="OFFLINE_PASS"),
        prep_green=True,
        r2_verified=True,
        manifest=manifest,
        offers=offers(),
        breaker_micro_usd=25000000,
        watchdog_armed=True,
    )

    return data


def test_preflight(tmp_path: Path, evidence: Data) -> None:
    data = evidence

    def check(snapshot: Data) -> Data:
        return v.evaluate_preflight(snapshot, tmp_path, clock=lambda: 99, total=96)

    assert check(data)["status"] == "GO"
    for key, gate in [
        ("active", "zero_paid"),
        ("parity", "cluster_parity"),
        ("prep_green", "prep"),
        ("manifest", "r2"),
        ("offers", "market"),
        ("watchdog_armed", "dual_switch"),
        ("approval", "approval"),
    ]:
        result = check({k: x for k, x in data.items() if k != key})
        assert result["status"] == "NO_GO" and gate in result["reasons"]
    for key in ("shape", "cap_usd", "stop_epoch", "hbm", "max_hourly_usd"):
        assert check({**data, "approval": {**data["approval"], key: 123}})["status"] == "NO_GO"
    secret = "sk-" + "canary" * 8
    result = check({**data, "token": secret})
    assert result["status"] == "NO_GO" and secret not in str(result)


def test_stale(tmp_path: Path, manifest: Data) -> None:
    manifest["shards"].reverse()
    with pytest.raises(ValueError):
        v.verify_stage(tmp_path, json.dumps(manifest).encode(), total=96)


def test_confinement(tmp_path: Path) -> None:
    root = tmp_path / "dir"
    root.mkdir()
    file = root / "file"
    file.write_bytes(b"a")
    digest = hashlib.sha256(b"a").hexdigest()
    for name in ("", ".", "..", "../dir/file", "dir\\file", str(file), None):
        with pytest.raises(ValueError):
            v.check_file(root, name, digest)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(OSError):
        v.check_file(link / "dir", "file", digest)
    (root / "alias").hardlink_to(file)
    with pytest.raises(ValueError):
        v.check_file(root, "file", digest)
    os.mkfifo(root / "pipe")
    with pytest.raises(ValueError):
        v.check_file(root, "pipe", digest)


def test_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "file"
    file.write_bytes(b"a")
    digest = hashlib.sha256(b"a").hexdigest()
    before = file.stat()

    def append(fd: int) -> os.stat_result:
        with file.open("ab") as stream:
            stream.write(b"b")
        return before

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", append)
        with pytest.raises(ValueError):
            v.check_file(tmp_path, "file", digest)


def test_topology() -> None:
    rows = offers()
    for row, suffix in zip(rows, [" blackwell", " S", " WS"], strict=True):
        row["gpu_name"] += suffix
        row["pcie_gen"] = 5
    result = v.evaluate_market(rows, 5)
    assert result["status"] == "READY" and result["offers"][0]["warnings"] == ["pcie_bandwidth"]
    assert v.evaluate_market(rows[:2] + offers(8)[2:], 5)["status"] == "NO_GO"
    for row in rows:
        row["host_id"] = 7
    assert v.evaluate_market(rows, 5)["status"] == "NO_GO"
    with pytest.raises(ValueError):
        v.evaluate_market(rows, 5, shape=4.0)


def test_limits() -> None:
    policy = dict(**POLICY, idle_disk_max_hours=23.1)
    policy["max_wall_s"] = 1.1
    assert v.watchdog(policy, dict(LIVE, elapsed_s=1.1, paused_idle_hours=23.1))["reasons"] == [
        "elapsed_s",
        "paused_idle_hours",
    ]
    for reserve in (0.19, 1):
        assert (
            v.watchdog(dict(POLICY, teardown_reserve_fraction=reserve), LIVE)["action"]
            == "TERMINATE"
        )
    assert v.watchdog(POLICY, LIVE, execute=True)["action"] == "CONTINUE"
    assert v.watchdog(POLICY, LIVE, execute=1)["action"] == "TERMINATE"


SECRET = "sk-" + "canary" * 8


def test_invalid_watchdog() -> None:
    for policy, telemetry in [
        (None, LIVE),
        (POLICY, None),
        (dict(POLICY, extra=1), LIVE),
        (POLICY, dict(LIVE, extra=1)),
        (POLICY, dict(LIVE, elapsed_s=SECRET)),
    ]:
        result = v.watchdog(policy, telemetry)
        assert result["action"] == "TERMINATE" and SECRET not in str(result)


def stdin(monkeypatch: pytest.MonkeyPatch, data: Data) -> None:
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(data).encode())))


def test_execution(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for callback in (
        None,
        Mock(side_effect=RuntimeError(SECRET)),
        Mock(return_value=None),
        Mock(return_value=False),
        Mock(return_value=1),
        Mock(return_value=True),
    ):
        stdin(monkeypatch, dict(policy=POLICY, telemetry=dict(LIVE, elapsed_s=100)))
        assert v.main(["--watchdog", "--execute"], terminator=callback) == 1
        out, err = capsys.readouterr()
        assert SECRET not in out + err
        success = callback is not None and callback.return_value is True
        reasons = ["elapsed_s"]
        if not success:
            reasons.append("terminator_unavailable" if callback is None else "terminator_failed")
        assert json.loads(out) == dict(action="TERMINATE", executed=success, reasons=reasons)
    stdin(monkeypatch, dict(policy=POLICY, telemetry=LIVE, extra=SECRET))
    assert v.main(["--watchdog"]) == 1
    assert json.loads(capsys.readouterr().out)["action"] == "TERMINATE"


def test_flags(capsys: pytest.CaptureFixture[str]) -> None:
    for args in (
        [],
        ["--stage", ""],
        ["--stage", ".", "--execute"],
        ["--stage", ".", "--watchdog"],
        ["--watchdog", "--" + SECRET],
    ):
        with pytest.raises(SystemExit) as exc:
            v.main(args)
        assert exc.value.code == 2 and capsys.readouterr().err == "invalid arguments\n"


def test_expiry(tmp_path: Path, evidence: Data, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 99

    def verify(*args: Any, **kwargs: Any) -> None:
        nonlocal now
        v.verify_stage(*args, **kwargs)
        now = 100

    monkeypatch.setitem(v.evaluate_preflight.__globals__, "verify_stage", verify)
    assert v.evaluate_preflight(evidence, tmp_path, clock=lambda: now, total=96)["reasons"] == [
        "approval"
    ]


def test_envelope(tmp_path: Path, evidence: Data) -> None:
    def check(data: Any) -> str:
        return str(v.evaluate_preflight(data, tmp_path, clock=lambda: 99, total=96)["status"])

    assert check([]) == "NO_GO"
    for channel in ("cc-swarmlab", "cc-inference"):
        evidence["approval"]["channel"] = channel
        assert check(evidence) == "GO"
    for key in ("active", "parity"):
        assert check({**evidence, key: dict(evidence[key], extra=True)}) == "NO_GO"
    for key, value in [("shape", 4.0), ("cap_usd", 25.0), ("channel", "other")]:
        assert check(dict(evidence, approval={**evidence["approval"], key: value})) == "NO_GO"
    for changes in [
        dict(stop_epoch=14500),
        dict(stop_epoch=10**40),
        dict(max_hourly_usd=26),
        dict(hbm=True),
    ]:
        assert (
            check({**evidence, **changes, "approval": {**evidence["approval"], **changes}})
            == "NO_GO"
        )
    evidence["offers"][0]["note"] = "cc-swarmlab"
    assert check(evidence) == "NO_GO"


def test_stage_cli(
    tmp_path: Path,
    evidence: Data,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from functools import partial

    monkeypatch.setitem(
        v.main.__globals__, "evaluate_preflight", partial(v.evaluate_preflight, total=96)
    )
    for stop, code, status in [(int(time.time()) + 300, 0, "GO"), (1, 1, "NO_GO")]:
        evidence["stop_epoch"] = evidence["approval"]["stop_epoch"] = stop
        stdin(monkeypatch, evidence)
        assert v.main(["--stage", str(tmp_path)]) == code
        assert json.loads(capsys.readouterr().out)["status"] == status
