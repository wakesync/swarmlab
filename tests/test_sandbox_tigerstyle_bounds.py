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


def test_process() -> None:
    assert b.run(["true"], input=b"x" * 100000).returncode == 0
    with pytest.raises(subprocess.TimeoutExpired):
        b.run(["sleep", "2"], timeout=0.02)
    assert b.run(["printf", "ok"], max_pipe_bytes=2).stdout == b"ok"
    for cmd in ("printf abc", "printf abc >&2"):
        with pytest.raises(ValueError):
            b.run(["sh", "-c", cmd], max_pipe_bytes=2)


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
    orphan = tmp_path / ".pending-stale"
    orphan.touch()
    with store.transaction():
        assert not orphan.exists()
    engine = checkpoint.LocalCheckpointEngine(store)
    with pytest.raises(tiers.IntegrityError):
        engine._shape(checkpoint.Image(b"a", b"b", b"c", True, 1, "layout"))
    tiers.write(tmp_path / "snapshot", b"abc")
    assert tiers.read(tmp_path / "snapshot", 3) == b"abc"
    with pytest.raises(tiers.IntegrityError):
        tiers.read(tmp_path / "snapshot", 2)


def test_publish_and_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(os, "fsync", calls.append)
    link = tmp_path / "tmpdir"
    link.symlink_to(tmp_path)
    monkeypatch.setenv("TMPDIR", str(link))
    root = link / "workspace"
    parent = root / "search" / "dest"
    parent.mkdir(parents=True)
    parent.parent.chmod(0o311)
    try:
        b.publish(parent / "file", b"ok", root=root)
        assert not calls and b.read(parent / "file", root=root) == b"ok"
        b.publish(parent / "ledger", b"ok", durable=True, root=root)
        assert len(calls) == 2
        (root / "redirect").symlink_to(parent)
        with pytest.raises(OSError):
            b.read(root / "redirect" / "file", root=root)
    finally:
        parent.parent.chmod(0o700)
    for path in (Path("."), Path("..")):
        with pytest.raises(ValueError, match="unsafe path"):
            b.open_file(path)
        with pytest.raises(ValueError, match="unsafe path"):
            b.publish(path, b"")
    with pytest.raises(ValueError, match="capture_output"):
        b.run(["true"], capture_output=False)


def test_cleanup_reusable(tmp_path: Path) -> None:
    base = tmp_path / "reps"
    with rep.isolated_rep_env(base) as workspace:
        fd = b.directory(workspace.tmp_dir)
        try:
            for _ in range(4097):
                os.mkdir("d", dir_fd=fd)
                child = os.open("d", b.DIR, dir_fd=fd)
                os.close(fd)
                fd = child
        finally:
            os.close(fd)
    with rep.isolated_rep_env(base) as fresh:
        assert fresh.tmp_dir.is_dir()


def test_batch_framing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    (tmp_path / "payload").write_bytes(bytes(256))
    git("add", "payload")
    git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    sha = git("rev-parse", "HEAD")
    monkeypatch.setattr(checker, "MAX_TREE_BYTES", 256)
    monkeypatch.setattr(b, "MAX_PIPE_BYTES", 256)
    native = b.run

    def limited(args: tuple[str, ...], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        limit = kwargs.get("max_pipe_bytes", 256)
        assert isinstance(limit, int)
        if "cat-file" in args:
            assert 256 < limit <= 256 + b.MAX_ENTRIES * 128
        data = kwargs.get("input")
        assert data is None or isinstance(data, bytes)
        return native(args, cwd=tmp_path, input=data, max_pipe_bytes=limit)

    monkeypatch.setattr(b, "run", limited)
    assert checker._load_base(tmp_path, sha)[0].data == bytes(256)
    monkeypatch.setattr(checker, "MAX_TREE_BYTES", 255)
    with pytest.raises(ValueError, match="tree too large"):
        checker._load_base(tmp_path, sha)


def test_public_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise ValueError("limit")

    with pytest.raises(gpu.GpuDiscoveryError):
        gpu.discover_nvidia_gpus(fail)
    monkeypatch.setattr(b, "run", fail)
    sha = "a" * 40
    with pytest.raises(mirror.FlashProveMirrorError):
        mirror.build_narrow_mirror(tmp_path, tmp_path / "out", base_sha=sha)
    tmp_path.chmod(0o755)
    monkeypatch.setattr(b, "entries", fail)
    manifest = mirror.MirrorManifest(sha, 1, 1, "", 0, (), ())
    with pytest.raises(mirror.FlashProveMirrorError, match="read failed"):
        mirror.verify_narrow_mirror(tmp_path, manifest, base_sha=sha)


def test_gpu_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert gpu.parse_gpu_device_specs.__doc__
    monkeypatch.setattr(gpu, "MAX_GPU_ENTRIES", 2)
    with pytest.raises(ValueError, match="too many GPUs"):
        gpu.parse_gpu_device_specs(["0,1,2"])
    monkeypatch.setattr(gpu, "MAX_GPU_BYTES", 2)
    with pytest.raises(ValueError, match="oversized"):
        gpu.parse_gpu_device_specs(["0", "11"])


def test_parent_scan_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan, "MAX_SCAN_BYTES", 256)
    with pytest.raises(scan.ScanError) as error:
        scan.bounded(bytes, 512)
    assert str(error.value.__cause__) == "command output exceeds limit"
