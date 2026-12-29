"""Boundary regressions for sandbox support modules."""

import os
import subprocess
from pathlib import Path

import pytest

from swarmlab.sandbox import (
    _bounded as b,
)
from swarmlab.sandbox import (
    checkpoint,
    envoy_config,
    scan,
)
from swarmlab.sandbox import (
    flashprove_mirror as mirror,
)
from swarmlab.sandbox import (
    gpu_slot_pool as gpu,
)
from swarmlab.sandbox import (
    host_telemetry as telemetry,
)
from swarmlab.sandbox import (
    rep_isolation as rep,
)
from swarmlab.sandbox import (
    snapshot_tiers as tiers,
)
from swarmlab.sandbox import (
    ticket_checker as checker,
)
from swarmlab.sandbox import (
    ticket_verifier as verifier,
)


@pytest.mark.parametrize("kind", ["fifo", "symlink"])
def test_special_file(tmp_path: Path, kind: str) -> None:
    p = tmp_path / "env"
    if kind == "fifo":
        os.mkfifo(p)
    else:
        p.symlink_to(tmp_path / "missing")
    with pytest.raises((OSError, ValueError)):
        verifier._load_env(p)
    with pytest.raises(FileExistsError):
        b.publish(p, b"x")
    fd = b.directory(tmp_path)
    try:
        with pytest.raises((OSError, ValueError)):
            telemetry._read(fd, p.name)
    finally:
        os.close(fd)
    assert list(tmp_path.iterdir()) == [p]


def test_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "file"
    b.publish(p, b"123")
    assert p.stat().st_mode & 0o777 == 0o644 and b.read(p, 3) == b"123"
    with pytest.raises(ValueError):
        b.read(p, 2)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(OSError):
        b.read(link / "file")
    monkeypatch.setattr(b, "MAX_ENTRIES", 1)
    with pytest.raises(ValueError):
        b.entries(tmp_path)


def test_json() -> None:
    n = b.MAX_JSON_DEPTH
    assert b.loads("[" * n + '"["' + "]" * n)
    for data in ("[" * (n + 1) + "]" * (n + 1), "NaN", "1e999", '{"x":0,"x":1}'):
        with pytest.raises(ValueError):
            b.loads(data)


def test_process(monkeypatch: pytest.MonkeyPatch) -> None:
    assert b.run(["true"], input=b"x" * 100000).returncode == 0
    with pytest.raises(subprocess.TimeoutExpired):
        b.run(["sleep", "2"], timeout=0.02)
    monkeypatch.setattr(b, "MAX_PIPE_BYTES", 2)
    assert b.run(["printf", "ok"]).stdout == b"ok"
    for cmd in ("printf abc", "printf abc >&2"):
        with pytest.raises(ValueError):
            b.run(["sh", "-c", cmd])


def test_policy_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        envoy_config.generate(ports={80: True})
    assert envoy_config.generate(ports={80: 65535})
    with pytest.raises(mirror.FlashProveMirrorError):
        mirror.MirrorBudget(max_stage_seconds=float("inf"))
    with pytest.raises(gpu.GpuDiscoveryError):
        gpu.parse_nvidia_smi_csv("x" * (gpu.MAX_GPU_BYTES + 1))
    with pytest.raises(rep.RepIsolationError):
        rep.stage_mutated_artifact(
            tmp_path, tmp_path / "x", b"", max_sidecar_bytes=rep.MAX_SIDECAR_BYTES + 1
        )
    with pytest.raises(checker.TicketCheckError, match="timeout"):
        checker.validate_request(
            checker.TicketCheckRequest("a" * 40, ("pytest",), command_timeout_seconds=True)
        )
    monkeypatch.setenv("SWARMLAB_SCAN_SECONDS", "nan")
    with pytest.raises(scan.ScanError):
        scan.bounded(len, "x")
    monkeypatch.setenv("SWARMLAB_SCAN_SECONDS", "10")
    monkeypatch.setattr(scan, "MAX_SCAN_BYTES", 1)
    with pytest.raises(scan.ScanError):
        scan.bounded(len, "x")


def test_store(tmp_path: Path) -> None:
    tmp_path.chmod(0o700)
    with pytest.raises(ValueError):
        tiers.SnapshotStore(
            tmp_path, tiers.Limits(True, 1, 1, 1, 1), bytes(32), verify_volatile=lambda _: True
        )
    store = tiers.SnapshotStore(
        tmp_path,
        tiers.Limits(1000000, 100000, 100000, 1000, 1000),
        bytes(32),
        verify_volatile=lambda _: True,
        initialize=True,
    )
    engine = checkpoint.LocalCheckpointEngine(store)
    with pytest.raises(tiers.IntegrityError):
        engine._shape(checkpoint.Image(b"a", b"b", b"c", True, 1, "layout"))
    tiers.write(tmp_path / "snapshot", b"abc")
    assert tiers.read(tmp_path / "snapshot", 3) == b"abc"
    with pytest.raises(tiers.IntegrityError):
        tiers.read(tmp_path / "snapshot", 2)
