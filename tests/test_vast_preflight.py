"""Synthetic local artifacts and normalized public receipts only."""

import hashlib
import io
import json
import runpy
import sys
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
    assert result["action"] == "TERMINATE" and result["reasons"] == [key]
    delete.assert_not_called()
    v.watchdog(POLICY, {}, execute=True, terminator=delete)
    delete.assert_called_once_with()


def test_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    delete = Mock()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"{}")))
    assert v.main(["--watchdog", "--execute"], terminator=delete) == 1
    delete.assert_called_once_with()


def test_preflight(tmp_path: Path, manifest: Data) -> None:
    envelope = dict(cap_usd=25, shape=4, hbm=False, stop_epoch=100)
    data: Data = dict(
        **envelope,
        approval=dict(**envelope, decision="GO", by="Shadow", channel="cc-inference"),
        active=dict(modal=0, vast=0, aws=0),
        parity=dict(six_on_main=True, witness="OFFLINE_PASS"),
        prep_green=True,
        r2_verified=True,
        manifest=manifest,
        offers=offers(),
        max_hourly_usd=5,
        breaker_micro_usd=25000000,
        watchdog_armed=True,
    )

    def check(snapshot: Data) -> Data:
        return v.evaluate_preflight(snapshot, tmp_path, now=99, total=96)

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
    for key in envelope:
        assert check({**data, "approval": {**data["approval"], key: 123}})["status"] == "NO_GO"
    secret = "sk-" + "canary" * 8
    result = check({**data, "token": secret})
    assert result["status"] == "NO_GO" and secret not in str(result)
