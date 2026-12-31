"""Offline hub CLI contracts. No system executables or network required."""

import base64
import json
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

main = runpy.run_path(str(Path(__file__).parents[1] / "scripts/wg_peer_manager.py"))["main"]
ACTIVE = ("WARMING", "READY", "DRAINING", "PREEMPTING")


def encoded(n: int) -> str:
    return base64.b64encode(bytes([n]) * 32).decode()


class Hub:
    def __init__(self, root: Path):
        self.state = root / "registry"
        self.calls: list[list[str]] = []
        self.tables: list[str] = []

    def run(self, argv: list[str], payload: str) -> str:
        self.calls.append(argv)
        if argv == ["wg", "genkey"]:
            return encoded(99)
        if argv == ["wg", "pubkey"]:
            if payload != encoded(99) + "\n":
                raise ValueError
            return encoded(98)
        if argv == ["nft", "-f", "-"]:
            self.tables.append(payload)
        return ""

    def invoke(self, action: str, instance: str, *extra: str, apply: bool = True) -> int:
        args = [action, "--state-file", str(self.state)]
        if instance:
            args.extend(["--instance-id", instance])
        if apply:
            args.append("--apply")
        return main([*args, *extra], runner=self.run)

    def add(self, n: int, *extra: str) -> int:
        return self.invoke("allocate", str(n), "--public-key", encoded(n), *extra)

    def peers(self) -> list[dict[str, str]]:
        return json.loads(self.state.read_bytes())["peers"]


@pytest.fixture
def hub(tmp_path: Path) -> Hub:
    return Hub(tmp_path)


def test_pool(hub: Hub) -> None:
    with ThreadPoolExecutor(5) as executor:
        assert list(executor.map(hub.add, range(1, 22))) == [0] * 21
    assert [p["peer_ip"] for p in hub.peers()] == [f"10.77.0.{i}/32" for i in range(200, 221)]
    assert hub.add(22) == 1
    freed = next(p["peer_ip"] for p in hub.peers() if p["instance_id"] == "1")
    assert hub.invoke("remove", "1") == 0
    assert hub.add(22) == 0
    assert hub.peers()[-1]["peer_ip"] == freed


def test_duplicates(hub: Hub) -> None:
    assert hub.add(1) == 0
    assert hub.add(1) == 1
    assert hub.invoke("allocate", "other", "--public-key", encoded(1)) == 1
    assert hub.add(2, "--peer-ip", "10.77.0.200/32") == 1
    assert len(hub.calls) == 2


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--peer-ip", "10.77.0.199/32"),
        ("--peer-ip", "10.77.0.221/32"),
        ("--peer-ip", "10.77.0.200/24"),
        ("--public-key", "!" * 44),
        ("--public-key", "YWJj"),
        ("--interface", "wg0;true"),
        ("--instance-id", "../bad"),
        ("--endpoint", "example.org:65536"),
        ("--endpoint", "x;id:80"),
        ("--endpoint", "999.999.999.999:80"),
    ],
)
def test_invalid(hub: Hub, option: str, value: str) -> None:
    assert hub.add(1, option, value) == 1
    assert not hub.calls and not hub.state.exists()


def test_links(hub: Hub, tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing")
    assert hub.invoke("allocate", "x", "--private-key-out", str(link)) == 1
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    assert hub.invoke("allocate", "x", "--private-key-out", str(alias / "key")) == 1
    hub.state.symlink_to(link)
    assert hub.add(1) == 1
    assert not hub.calls


def test_rules_and_lifecycle(hub: Hub) -> None:
    for i, state in enumerate((*ACTIVE, "STOPPED", "LOST"), 1):
        assert hub.add(i) == 0
        assert hub.invoke("reconcile-state", str(i), "--lifecycle-state", state) == 0
    assert [p["lifecycle_state"] for p in hub.peers()] == list(ACTIVE)
    table = hub.tables[-1]
    assert "flush table inet swarmlab_gpu_peers" in table and "flush ruleset" not in table
    assert "10.77.0.204/32" not in table
    clients = "{ 10.77.0.1, 10.77.0.2, 10.77.0.3, 10.77.0.4, 10.77.0.5, 10.77.0.6, 10.77.0.10 }"
    for line in table.splitlines():
        if line.endswith(" accept"):
            assert clients in line
            assert "ct direction reply ct state established,related" in line or (
                f"ip saddr {clients} tcp dport 8000 ct direction original" in line
            )
    for n in range(200, 204):
        ip = f"10.77.0.{n}/32"
        assert table.count(f"ip saddr {ip} drop") == table.count(f"ip daddr {ip} drop") == 3
        assert table.count(f"ip daddr {ip} ip saddr {clients} tcp dport 8000") == 2
    assert sum(call[-1] == "remove" for call in hub.calls) == 2
    before = hub.calls.copy()
    assert hub.invoke("remove", "5") == 0
    assert hub.calls == before


def test_receipts(hub: Hub, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ("allocate", "x", "--endpoint", "pod.example:51820")
    for _ in range(2):
        assert hub.invoke(*args, "--public-key", encoded(1), apply=False) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first == second and "pod.example" not in first
    assert json.loads(first)["commands"][0] == ["nft", "-f", "-"]
    assert not hub.calls and not hub.state.exists()
    out = tmp_path / "key"
    assert hub.invoke(*args, "--private-key-out", str(out)) == 0
    assert hub.invoke("status", "", apply=False) == 0
    assert hub.invoke("allocate", "y", "--private-key-out", str(out)) == 1
    assert out.read_text().strip() == encoded(99)
    assert hub.peers()[0]["public_key"] == encoded(98)
    for path in (out, hub.state):
        assert path.stat().st_mode & 0o777 == 0o600
    captured = capsys.readouterr()
    assert "pod.example" not in captured.out + captured.err
    assert encoded(99) not in captured.out + captured.err + hub.state.read_text() + str(hub.calls)
    assert hub.calls[2][0] == "nft" and hub.calls[3][:2] == ["wg", "set"]
