"""Tests for the offline Firecracker manifest check.

The images and binaries are short synthetic files, not a bootable guest. The VM configuration
comes from the code that builds it for real VMs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from runpy import run_path
from typing import Any, cast

import pytest
from pydantic import BaseModel

from swarmlab.cluster import rootfs_manifest as rm
from swarmlab.cluster import worker_daemon
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession
from swarmlab.sandbox.openswarm import OpenSwarmJailedRunner, OpenSwarmRunnerConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_rootfs_manifest.py"
main = cast(Callable[[list[str]], int], run_path(str(SCRIPT))["main"])
EXT4 = b"\0" * 1080 + b"\x53\xef" + b"ext4 image" * 200
SQUASHFS = b"hsqs" + b"squashfs image" * 200
FILES = {
    "kernel": "vmlinux",
    "rootfs": "rootfs.ext4",
    "firecracker": "firecracker",
    "jailer": "jailer",
}


class _RecordingVM:
    """Stands in for a session, so that ``boot`` runs without a VM and its requests are kept."""

    kernel = rootfs = Path("unused")
    vcpus, mem_mib, guest_cid = 2, 2048, 3

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def stage_readonly(self, src: Path, name: str) -> None:
        assert name in FILES.values()

    def api(self, method: str, path: str, payload: dict[str, Any]) -> None:
        assert method == "PUT"
        self.requests.append((path, payload))


def boot_config() -> dict[str, Any]:
    vm = _RecordingVM()
    FirecrackerInteractiveSession.boot(cast(FirecrackerInteractiveSession, vm))
    config: dict[str, Any] = {"drives": [], "network-interfaces": []}
    for path, payload in vm.requests:
        resource = path.split("/")[1]
        if resource == "drives":
            config["drives"].append(payload)
        elif resource != "actions":
            config[resource] = payload
    return config


def write_trusted(path: Path, text: str) -> None:
    """Write a file that is not group-writable, whatever the umask is."""
    path.write_text(text)
    path.chmod(0o644)


@dataclass
class Bundle:
    root: Path
    config: dict[str, Any] = field(default_factory=boot_config)
    manifest: dict[str, Any] = field(default_factory=dict[str, Any])
    pins: dict[str, Any] = field(default_factory=dict[str, Any])

    @property
    def images(self) -> Path:
        return self.root / "images"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def pins_path(self) -> Path:
        return self.root / "trusted" / "pins.json"

    def seal(self) -> None:
        """Write the config and manifest and pin what is on disk now."""
        write_trusted(self.images / "vm-config.json", json.dumps(self.config))
        for role, entry in self.manifest["artifacts"].items():
            data = (self.images / entry["file"]).read_bytes()
            entry.update(sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
            self.pins["sha256"][role] = entry["sha256"]
        self.write_manifest(json.dumps(self.manifest))

    def write_manifest(self, text: str) -> None:
        write_trusted(self.manifest_path, text)
        self.pins["sha256"]["manifest"] = hashlib.sha256(text.encode()).hexdigest()
        self.write_pins()

    def write_pins(self) -> None:
        write_trusted(self.pins_path, json.dumps(self.pins))

    def verify(self) -> rm.Report:
        return rm.verify(self.manifest_path, self.pins_path, self.images)

    def problems(self) -> dict[str, str]:
        return {check.id: check.status for check in self.verify().failing}

    def argv(self) -> list[str]:
        out = self.root / "out"
        out.mkdir(exist_ok=True)
        return [
            *("--manifest", str(self.manifest_path)),
            *("--pins", str(self.pins_path)),
            *("--artifacts", str(self.images)),
            *("--out", str(out)),
        ]


@pytest.fixture
def bundle(tmp_path: Path) -> Bundle:
    made = Bundle(tmp_path)
    made.images.mkdir()
    made.pins_path.parent.mkdir()
    for role, name in FILES.items():
        path = made.images / name
        path.write_bytes(EXT4 if role == "rootfs" else f"{role} bytes".encode())
        path.chmod(0o755 if role in ("firecracker", "jailer") else 0o644)
    made.manifest = {
        "schema": rm.MANIFEST_SCHEMA,
        "firecracker_version": "1.10.1",
        "network_isolated": True,
        "guest_uid": 1000,
        "guest_gid": 1000,
        "jailer_enabled": True,
        "jailer_uid": 60000,
        "jailer_gid": 60000,
        "artifacts": {role: {"file": name} for role, name in FILES.items()},
    }
    made.manifest["artifacts"]["config"] = {"file": "vm-config.json"}
    made.manifest["artifacts"]["rootfs"]["format"] = "ext4"
    made.pins = {"schema": rm.PINS_SCHEMA, "firecracker_version": "1.10.1", "sha256": {}}
    made.seal()
    return made


def test_config_sent_by_boot_is_accepted_and_the_work_drive_reported(bundle: Bundle) -> None:
    report = bundle.verify()
    assert report.failing == [] and report.verdict == "SECURITY_ACCEPTED"
    assert {check.id for check in report.checks} == rm.REQUIRED_CHECKS
    assert (report.facts["root_drives"], report.facts["writable_other_drives"]) == (1, 1)
    assert any("writable" in warning for warning in report.warnings)
    assert any("vsock" in warning for warning in report.warnings)


def test_config_built_by_the_openswarm_runner_is_accepted(bundle: Bundle) -> None:
    config = OpenSwarmRunnerConfig(
        kernel_path=bundle.images / "vmlinux", rootfs_path=bundle.images / "rootfs.ext4"
    )
    bundle.config = OpenSwarmJailedRunner(config).build_firecracker_vm_config()
    bundle.seal()
    report = bundle.verify()
    assert report.verdict == "SECURITY_ACCEPTED" and report.warnings == []
    # The same names in another directory are other files.
    for other, failing in (
        (replace(config, kernel_path=bundle.root / "vmlinux"), "kernel.path"),
        (replace(config, rootfs_path=bundle.root / "rootfs.ext4"), "root_drive.path"),
    ):
        bundle.config = OpenSwarmJailedRunner(other).build_firecracker_vm_config()
        bundle.seal()
        assert bundle.problems() == {failing: "VIOLATION"}


def test_default_limits_are_the_worker_daemon_limits() -> None:
    request = cast(type[BaseModel], vars(worker_daemon)["_Verify"])
    schema = request.model_json_schema()["properties"]
    assert schema["vcpus"]["maximum"] == rm.DEFAULT_MAX_VCPU_COUNT
    assert schema["mem_mib"]["minimum"] == rm.MIN_MEM_SIZE_MIB
    # The request schema allows opt-in larger workers; the daemon enforces its own cap.
    assert schema["mem_mib"]["maximum"] == 32768
    params = inspect.signature(worker_daemon.ClusterWorkerDaemon).parameters
    assert params["max_mem_mib"].default == rm.DEFAULT_MAX_MEM_SIZE_MIB


def test_squashfs_and_wrong_format(bundle: Bundle) -> None:
    (bundle.images / "rootfs.ext4").write_bytes(SQUASHFS)
    bundle.seal()
    assert bundle.problems() == {"rootfs.format": "VIOLATION"}
    bundle.manifest["artifacts"]["rootfs"]["format"] = "squashfs"
    bundle.seal()
    assert bundle.verify().verdict == "SECURITY_ACCEPTED"
    (bundle.images / "rootfs.ext4").write_bytes(EXT4)
    bundle.seal()
    assert bundle.problems() == {"rootfs.format": "VIOLATION"}


@pytest.mark.parametrize("role", ["config", *FILES])
def test_changed_file_is_refused_even_if_the_manifest_follows(bundle: Bundle, role: str) -> None:
    trusted = json.loads(bundle.pins_path.read_text())
    path = bundle.images / bundle.manifest["artifacts"][role]["file"]
    path.write_bytes(path.read_bytes() + b" ")
    assert bundle.problems()[f"artifact.{role}"] == "VIOLATION"
    # Digests copied into the manifest by an attacker prove nothing.
    bundle.config["machine-config"]["vcpu_count"] = 1 if role == "config" else 2
    bundle.seal()
    assert bundle.verify().verdict == "SECURITY_ACCEPTED"
    bundle.pins = trusted
    bundle.write_pins()
    problems = bundle.problems()
    assert problems["manifest.digest"] == problems[f"artifact.{role}"] == "VIOLATION"


@pytest.mark.parametrize("change", [{"size_bytes": 1}, {"sha256": "0" * 64}])
def test_manifest_digest_and_size_must_match_the_file(
    bundle: Bundle, change: dict[str, Any]
) -> None:
    bundle.manifest["artifacts"]["kernel"] |= change
    bundle.write_manifest(json.dumps(bundle.manifest))
    assert bundle.problems() == {"artifact.kernel": "VIOLATION"}


ROOT_DRIVE, WORK_DRIVE = boot_config()["drives"]
NIC = {"iface_id": "eth0", "host_dev_name": "tap0"}


@pytest.mark.parametrize(
    ("change", "failing"),
    [
        (
            {"drives": [ROOT_DRIVE | {"is_read_only": False}]},
            "root_drive.read_only drives.pinned_files_read_only",
        ),
        (
            {"drives": [WORK_DRIVE]},
            "root_drive.single root_drive.read_only root_drive.path",
        ),
        (
            {"drives": [ROOT_DRIVE, WORK_DRIVE | {"is_root_device": True}]},
            "root_drive.single root_drive.read_only root_drive.path",
        ),
        ({"drives": [ROOT_DRIVE, ROOT_DRIVE | {"drive_id": "b"}]}, "root_drive.single"),
        ({"drives": [ROOT_DRIVE | {"path_on_host": "work.ext4"}]}, "root_drive.path"),
        ({"drives": [ROOT_DRIVE, WORK_DRIVE | {"drive_id": "rootfs"}]}, "drives.unique_ids"),
        (
            {"drives": [ROOT_DRIVE, WORK_DRIVE | {"path_on_host": "./x/../rootfs.ext4"}]},
            "drives.pinned_files_read_only",
        ),
        ({"network-interfaces": [NIC]}, "network.interfaces"),
        ({"mmds-config": {"network_interfaces": []}}, "network.metadata"),
        ({"machine-config": {"vcpu_count": 0, "mem_size_mib": 2048}}, "shape.vcpu_count"),
        ({"machine-config": {"vcpu_count": 9, "mem_size_mib": 2048}}, "shape.vcpu_count"),
        ({"machine-config": {"vcpu_count": 2, "mem_size_mib": 127}}, "shape.mem_size_mib"),
        ({"machine-config": {"vcpu_count": 2, "mem_size_mib": 8193}}, "shape.mem_size_mib"),
        ({"boot-source": {"kernel_image_path": "other", "boot_args": ""}}, "kernel.path"),
        ({"boot-source": {"kernel_image_path": "vmlinux", "boot_args": "ro rw"}}, "boot_args.root"),
        (
            {"boot-source": {"kernel_image_path": "vmlinux", "boot_args": "root=/dev/vdb"}},
            "boot_args.root",
        ),
        (
            {"boot-source": {"kernel_image_path": "vmlinux", "boot_args": '"root=/dev/vdb"'}},
            "config",
        ),
        ({"drives": [ROOT_DRIVE | {"is_read_only": 1}]}, "config"),
        ({"balloon": {}}, "config"),
    ],
)
def test_config_violations(bundle: Bundle, change: dict[str, Any], failing: str) -> None:
    bundle.config |= change
    bundle.seal()
    assert bundle.problems() == dict.fromkeys(failing.split(), "VIOLATION")
    assert bundle.verify().verdict == "REFUSED"


@pytest.mark.parametrize("role", ["config", *FILES])
def test_no_pinned_file_may_be_attached_writable(bundle: Bundle, role: str) -> None:
    name = bundle.manifest["artifacts"][role]["file"]
    bundle.config["drives"][1]["path_on_host"] = name
    bundle.seal()
    assert bundle.problems() == {"drives.pinned_files_read_only": "VIOLATION"}


@pytest.mark.parametrize(
    ("change", "failing", "verdict"),
    [
        ({"guest_uid": 0}, {"guest.uid": "VIOLATION"}, "REFUSED"),
        ({"guest_gid": 0}, {"guest.gid": "VIOLATION"}, "REFUSED"),
        ({"guest_uid": -1}, {"manifest": "VIOLATION"}, "REFUSED"),
        ({"guest_uid": True}, {"manifest": "VIOLATION"}, "REFUSED"),
        ({"jailer_uid": 0}, {"jailer.uid": "VIOLATION"}, "REFUSED"),
        ({"jailer_gid": 0}, {"jailer.gid": "VIOLATION"}, "REFUSED"),
        ({"jailer_uid": None}, {"jailer.uid": "MISSING"}, "INCOMPLETE"),
        ({"jailer_gid": None}, {"jailer.gid": "MISSING"}, "INCOMPLETE"),
        ({"firecracker_version": "1.10.2"}, {"firecracker.version": "VIOLATION"}, "REFUSED"),
        ({"jailer_enabled": False}, {"jailer.enabled": "DEV_ONLY"}, "DEV_ONLY"),
        ({"network_isolated": False}, {"network.isolated": "DEV_ONLY"}, "DEV_ONLY"),
    ],
)
def test_manifest_policy(
    bundle: Bundle, change: dict[str, Any], failing: dict[str, str], verdict: str
) -> None:
    bundle.manifest |= change
    bundle.seal()
    assert (bundle.problems(), bundle.verify().verdict) == (failing, verdict)


def test_violation_outranks_missing_which_outranks_dev_only(bundle: Bundle) -> None:
    bundle.manifest |= {"jailer_enabled": False, "network_isolated": False}
    bundle.config["network-interfaces"] = [NIC]
    bundle.seal()
    assert bundle.problems()["network.interfaces"] == "DEV_ONLY"
    assert bundle.verify().verdict == "DEV_ONLY"
    (bundle.images / "vmlinux").unlink()
    assert bundle.verify().verdict == "INCOMPLETE"
    bundle.manifest["guest_uid"] = 0
    bundle.write_manifest(json.dumps(bundle.manifest))
    assert bundle.verify().verdict == "REFUSED"


def test_pins_may_raise_the_shape_limits(bundle: Bundle) -> None:
    # scripts/run_commit_golf_swarm.py gives its Witness 24 GiB.
    bundle.config["machine-config"]["mem_size_mib"] = 24 * 1024
    bundle.seal()
    assert bundle.problems() == {"shape.mem_size_mib": "VIOLATION"}
    bundle.pins["max_mem_size_mib"] = 24 * 1024
    bundle.write_pins()
    assert bundle.verify().verdict == "SECURITY_ACCEPTED"
    good = bundle.pins
    for change in ({"max_vcpu_count": 33}, {"max_mem_size_mib": (1 << 20) + 1}):
        bundle.pins = good | change
        bundle.write_pins()
        assert bundle.problems() == {"pins": "VIOLATION"}


def test_missing_evidence_is_incomplete(bundle: Bundle) -> None:
    del bundle.config["network-interfaces"]
    bundle.seal()
    assert bundle.problems() == {"config": "MISSING"}
    bundle.config = boot_config()
    bundle.seal()
    del bundle.pins["sha256"]["jailer"]
    bundle.write_pins()
    assert bundle.problems() == {"artifact.jailer": "MISSING"}
    (bundle.images / "vmlinux").unlink()
    assert bundle.problems()["artifact.kernel"] == "MISSING"
    assert bundle.verify().verdict == "INCOMPLETE"
    bundle.pins_path.unlink()
    assert bundle.problems() == {"pins": "MISSING"}


def test_a_skipped_check_cannot_be_accepted(bundle: Bundle) -> None:
    checks = bundle.verify().checks
    for skipped in checks:
        report = rm.Report([check for check in checks if check != skipped])
        assert report.verdict == "INCOMPLETE", skipped.id
    assert rm.Report().verdict == "INCOMPLETE"


@pytest.mark.parametrize(
    "text",
    [
        '{"schema": NaN}',
        '{"schema": -Infinity}',
        '{"guest_uid": 1e999}',
        '{"guest_uid": 1, "guest_uid": 2}',
        '{"guest_uid": ' + "9" * 400 + "}",
        '{"guest_uid": ' + "9" * 5000 + "}",
        "[" * 60_000,
        '{"a":' * 10_000,
        "[]",
        "",
        '{"\\ud800": 1}',
    ],
)
def test_strict_json(bundle: Bundle, text: str) -> None:
    good = bundle.manifest_path.read_text()
    bundle.write_manifest(text)
    assert bundle.problems() == {"manifest": "VIOLATION"}
    # The same value inside an otherwise good document.
    if "guest_uid" in text:
        value = text.removeprefix('{"guest_uid": ').removesuffix("}")
        bundle.write_manifest(good.replace('"guest_uid": 1000', f'"guest_uid": {value}'))
        assert bundle.problems() == {"manifest": "VIOLATION"}
    write_trusted(bundle.pins_path, text)
    assert bundle.problems() == {"pins": "VIOLATION"}


def test_invalid_utf8_and_oversized_json(bundle: Bundle) -> None:
    bundle.pins_path.write_bytes(b'{"schema": "\xff"}')
    assert bundle.problems() == {"pins": "VIOLATION"}
    bundle.pins_path.write_bytes(b" " * (rm.MAX_JSON_BYTES + 1))
    assert bundle.verify().failing[0].detail == "file exceeds the size limit"


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory", "socket"])
@pytest.mark.parametrize("target", ["pins", "manifest", "artifact.rootfs"])
def test_only_regular_files_are_read(
    bundle: Bundle, kind: str, target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = {
        "pins": bundle.pins_path,
        "manifest": bundle.manifest_path,
        "artifact.rootfs": bundle.images / "rootfs.ext4",
    }[target]
    moved = path.rename(path.with_name("moved"))
    if kind == "symlink":
        path.symlink_to(moved)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "directory":
        path.mkdir()
    else:
        monkeypatch.chdir(path.parent)  # Socket paths must be short.
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path.name)
    found = {check.id: check for check in bundle.verify().failing}[target]
    assert found.status == "VIOLATION"
    if kind in ("fifo", "directory"):
        assert found.detail == "not a regular file"


@pytest.mark.parametrize(
    ("path", "detail"),
    [
        (".", "not a regular file"),
        ("/", "not a regular file"),
        ("..", "path contains '..'"),
        ("/tmp/..", "path contains '..'"),
        ("/no/such/dir/..", "path contains '..'"),
        ("/no/such/../file.json", "path contains '..'"),
    ],
)
@pytest.mark.parametrize("target", ["pins", "manifest"])
def test_paths_that_name_no_file_are_refused_not_missing(
    bundle: Bundle, target: str, path: str, detail: str, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = {"pins": bundle.pins_path, "manifest": bundle.manifest_path, target: Path(path)}
    report = rm.verify(paths["manifest"], paths["pins"], bundle.images)
    assert report.failing == [rm.Check(target, "VIOLATION", detail)]
    assert report.verdict == "REFUSED"
    argv = bundle.argv()
    argv[argv.index(f"--{target}") + 1] = path
    assert main(argv) == 1
    assert json.loads(capsys.readouterr().out) == {
        "failing": {target: "VIOLATION"},
        "verdict": "REFUSED",
    }


def test_parent_components_in_directories_are_refused(bundle: Bundle) -> None:
    argv = bundle.argv()
    for directory in (bundle.root / "absent" / "..", bundle.images / ".." / "images"):
        report = rm.verify(bundle.manifest_path, bundle.pins_path, directory)
        artifacts = [check for check in report.checks if check.id.startswith("artifact.")]
        assert len(artifacts) == len(rm.MAX_BYTES)
        assert {(c.status, c.detail) for c in artifacts} == {("VIOLATION", "path contains '..'")}
        assert report.verdict == "REFUSED"
        with pytest.raises(ValueError):
            rm.publish(report, directory)
        assert main([*argv[:-1], str(directory)]) == 4
    assert list((bundle.root / "out").iterdir()) == []


def test_symlinked_directory_is_refused(bundle: Bundle) -> None:
    link = bundle.root / "link"
    link.symlink_to(bundle.images)
    report = rm.verify(bundle.manifest_path, bundle.pins_path, link)
    assert {c.status for c in report.failing} == {"VIOLATION"}
    with pytest.raises((OSError, ValueError)):
        rm.publish(report, link)


@pytest.mark.parametrize(
    ("role", "mode"),
    [("kernel", 0o664), ("kernel", 0o646), ("firecracker", 0o644), ("jailer", 0o644)],
)
def test_file_modes(bundle: Bundle, role: str, mode: int) -> None:
    (bundle.images / FILES[role]).chmod(mode)
    assert bundle.problems() == {f"artifact.{role}": "VIOLATION"}


def test_files_of_another_user_are_refused(bundle: Bundle, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.geteuid() == 0:
        pytest.skip("files owned by root are always trusted")
    other = os.geteuid() + 1
    monkeypatch.setattr(rm.os, "geteuid", lambda: other)
    assert bundle.verify().failing[0].detail == "file owner not permitted"


def test_files_owned_by_the_jailer_user_are_refused(bundle: Bundle) -> None:
    if os.geteuid() == 0:
        pytest.skip("root cannot be the jailer user")
    bundle.manifest["jailer_uid"] = os.geteuid()
    bundle.seal()
    assert bundle.problems()["artifact.kernel"] == "VIOLATION"


@pytest.mark.parametrize("change", ["grow", "shrink", "rewrite"])
def test_change_during_the_read_is_refused(
    bundle: Bundle, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = bundle.images / "rootfs.ext4"
    inode, real_read = path.stat().st_ino, os.read
    done: list[bool] = []

    def read(fd: int, size: int) -> bytes:
        data = real_read(fd, size)
        if not done and os.fstat(fd).st_ino == inode:
            done.append(True)
            if change == "grow":
                with path.open("ab") as handle:
                    handle.write(b"more")
            elif change == "shrink":
                os.truncate(path, 10)
            else:
                stat = path.stat()
                path.write_bytes(b"x" * stat.st_size)
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return data

    monkeypatch.setattr(rm.os, "read", read)
    report = bundle.verify()
    assert done
    assert {c.id: c.detail for c in report.failing} == {
        "artifact.rootfs": "file changed while it was read"
    }


def test_large_image_is_hashed_in_chunks_up_to_the_limit(
    bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = bundle.images / "rootfs.ext4"
    os.truncate(path, 5 << 20)
    bundle.seal()
    sizes: list[int] = []
    real_read = os.read

    def read(fd: int, size: int) -> bytes:
        sizes.append(size)
        return real_read(fd, size)

    monkeypatch.setattr(rm.os, "read", read)
    assert bundle.verify().verdict == "SECURITY_ACCEPTED"
    assert max(sizes) == 1 << 20
    monkeypatch.setitem(rm.MAX_BYTES, "rootfs", (5 << 20) - 1)
    assert bundle.problems() == {"artifact.rootfs": "VIOLATION"}


@pytest.mark.parametrize("name", ["../vmlinux", "/etc/passwd", "a/b", "..", "", "a\n"])
def test_artifact_names_cannot_leave_the_directory(bundle: Bundle, name: str) -> None:
    bundle.manifest["artifacts"]["kernel"]["file"] = name
    bundle.write_manifest(json.dumps(bundle.manifest))
    assert bundle.problems() == {"manifest": "VIOLATION"}


def test_receipts_repeat_no_input_text(bundle: Bundle) -> None:
    hostile = "\x1b[31m|<b>secret</b>`\n# x"
    bundle.manifest[hostile] = hostile
    bundle.seal()
    first = bundle.verify()
    del bundle.manifest[hostile]
    bundle.config["drives"][1][hostile] = 1
    bundle.seal()
    for report in (first, bundle.verify()):
        assert report.verdict == "REFUSED"
        text = rm.render_json(report) + rm.render_markdown(report)
        assert "secret" not in text and "\x1b" not in text and str(bundle.root) not in text
        assert "unknown" in text


def test_cli_receipts_are_deterministic_and_never_replaced(
    bundle: Bundle, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, out = bundle.argv(), bundle.root / "out"
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {"failing": {}, "verdict": "SECURITY_ACCEPTED"}
    assert sorted(p.name for p in out.iterdir()) == [rm.RECEIPT_JSON, rm.RECEIPT_MARKDOWN]
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    receipt = json.loads(first[rm.RECEIPT_JSON])
    assert receipt["vm_observed"] is False and "security_acceptance" not in receipt
    markdown = first[rm.RECEIPT_MARKDOWN]
    assert receipt["markdown_sha256"] == hashlib.sha256(markdown).hexdigest()
    assert 0 < markdown.index(b"Not valid on its own") < markdown.index(b"Verdict")
    for text in first.values():
        assert b"not security_acceptance on a Witness receipt" in text

    assert main(argv) == 4
    assert "already exists" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    (out / rm.RECEIPT_MARKDOWN).unlink()
    assert main(argv) == 4
    assert "incomplete" in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == [rm.RECEIPT_JSON]
    (out / rm.RECEIPT_JSON).unlink()
    assert main(argv) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


# Runs the CLI and kills the process, with no chance to clean up, at the second link.
KILL_BETWEEN_LINKS = """
import os, runpy, signal, sys
real, calls = os.link, []
def link(*args, **kwargs):
    if calls:
        os.kill(os.getpid(), signal.SIGKILL)
    calls.append(1)
    real(*args, **kwargs)
os.link = link
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_killed_between_the_links_leaves_no_valid_receipt(
    bundle: Bundle, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, out = bundle.argv(), bundle.root / "out"
    killed = subprocess.run(
        [sys.executable, "-B", "-c", KILL_BETWEEN_LINKS, str(SCRIPT), *argv],
        capture_output=True,
        timeout=60,
    )
    assert (killed.returncode, killed.stdout) == (-signal.SIGKILL, b"")
    left = {p.name: p.read_bytes() for p in out.iterdir()}
    assert [name for name in left if not name.startswith(".")] == [rm.RECEIPT_MARKDOWN]
    assert left[rm.RECEIPT_MARKDOWN].splitlines()[2].startswith(b"**Not valid on its own.**")

    # A retry changes nothing and tells the operator what to do.
    assert main(argv) == 4
    message = capsys.readouterr().err
    assert "incomplete" in message and "delete" in message and str(bundle.root) not in message
    assert {p.name: p.read_bytes() for p in out.iterdir()} == left
    (out / rm.RECEIPT_MARKDOWN).unlink()
    assert main(argv) == 0


def test_failure_at_the_second_link_removes_the_first(
    bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv, real_link = bundle.argv(), os.link
    placed: list[str] = []

    def link(src: str, dst: str, **kwargs: Any) -> None:
        if placed:
            raise OSError
        real_link(src, dst, **kwargs)
        placed.append(dst)

    monkeypatch.setattr(rm.os, "link", link)
    assert main(argv) == 4
    assert placed == [rm.RECEIPT_MARKDOWN]
    assert list((bundle.root / "out").iterdir()) == []


def test_cli_exit_codes(bundle: Bundle, capsys: pytest.CaptureFixture[str]) -> None:
    def run() -> int:
        for path in (bundle.root / "out").glob("*"):
            path.unlink()
        return main(bundle.argv())

    bundle.manifest["jailer_enabled"] = False
    bundle.seal()
    assert run() == 5
    bundle.manifest["guest_uid"] = 0
    bundle.seal()
    assert run() == 1
    bundle.pins_path.unlink()
    assert run() == 3
    assert main([*bundle.argv()[:-1], str(bundle.root / "absent")]) == 4
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(["--manifest", "x", "--secret-option"])
    assert exc.value.code == 2
    assert "secret" not in capsys.readouterr().err
