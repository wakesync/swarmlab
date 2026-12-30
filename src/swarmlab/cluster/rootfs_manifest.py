"""Offline check of a Firecracker guest manifest and its files against trusted pins.

This is a static check. It never starts or observes a VM. The verdict ``SECURITY_ACCEPTED``
means that the manifest, the VM configuration and the files meet the policy below. It is not
the ``security_acceptance`` flag on a Witness receipt, which needs a VM that really ran under
the jailer and was torn down cleanly. Never use this verdict to set that flag.

Three JSON files take part. The pins and manifest formats are new, and nothing in this repo
writes any of the three files yet:

- Pins (``swarmlab.firecracker-pins/v1``), the trust root: the Firecracker version and the
  SHA-256 of the manifest and of every file. Keep it apart from the files it pins. It may also
  set ``max_vcpu_count`` and ``max_mem_size_mib``. The defaults are the worker daemon's limits.
- Manifest (``swarmlab.firecracker-manifest/v1``): what Firecracker's own configuration cannot
  say (version, jailer, guest user, ``network_isolated``), and the file name, ``sha256`` and
  ``size_bytes`` of each artifact, as in the ``artifacts`` map of the rootfs build scripts.
- Config, pinned like any other artifact: a Firecracker configuration file with the fields that
  ``OpenSwarmJailedRunner.build_firecracker_vm_config`` returns and
  ``FirecrackerInteractiveSession.boot`` sends. Network interfaces and MMDS are also understood,
  so that they can be refused by name. Any other field is refused, so the longer reply of
  ``GET /vm/config`` does not fit without editing.

Artifacts are single file names inside one directory. The config must refer to the kernel and
root image by that name, as in a jail, or by its absolute path in that directory. Files must meet
the daemon's trust rules: regular, owned by root or the current user, and not writable by group
or others. Check images that no VM is starting from: linking one changes its ctime, which counts
as a change during the read.

The version, jailer and guest user are declarations that the pin owner reviewed, not
measurements. A file can also change after it was checked.

The receipt is a pair of files. The Markdown is written first and the JSON last, as the record
that completes the pair. A receipt counts only if both files exist and ``markdown_sha256`` in the
JSON is the SHA-256 of the Markdown file. A process killed in between leaves the Markdown alone,
and perhaps a hidden temporary file. Neither counts. A later run never completes or replaces such
a remnant: it refuses until the operator removes it or chooses another directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.telemetry.limits import directory_fd

MANIFEST_SCHEMA = "swarmlab.firecracker-manifest/v1"
PINS_SCHEMA = "swarmlab.firecracker-pins/v1"
RECEIPT_SCHEMA = "swarmlab.firecracker-manifest-receipt/v1"
RECEIPT_JSON = "rootfs-manifest-receipt.json"
RECEIPT_MARKDOWN = "rootfs-manifest-receipt.md"

# The request limits in worker_daemon.py. Pins may raise the upper ones.
MIN_MEM_SIZE_MIB = 128
DEFAULT_MAX_MEM_SIZE_MIB = 8192
DEFAULT_MAX_VCPU_COUNT = 8

MAX_JSON_BYTES = 64 * 1024
MAX_BYTES = {
    "config": MAX_JSON_BYTES,
    "firecracker": 256 << 20,
    "jailer": 256 << 20,
    "kernel": 256 << 20,
    "rootfs": 64 << 30,
}
MAX_DRIVES = 64
MAX_INTERFACES = 64
MAX_TEXT_CHARS = 256
MAX_RECEIPT_BYTES = 1 << 20
_CHUNK_BYTES = 1 << 20
_HEAD_BYTES = 2048

Status = Literal["PASS", "VIOLATION", "MISSING", "DEV_ONLY"]
Verdict = Literal["SECURITY_ACCEPTED", "DEV_ONLY", "INCOMPLETE", "REFUSED"]

# SECURITY_ACCEPTED needs a PASS for every one of these, so a skipped check cannot pass.
REQUIRED_CHECKS = frozenset(
    {
        "pins",
        "manifest",
        "manifest.digest",
        "config",
        *(f"artifact.{role}" for role in MAX_BYTES),
        "rootfs.format",
        "firecracker.version",
        "kernel.path",
        "root_drive.single",
        "root_drive.read_only",
        "root_drive.path",
        "drives.unique_ids",
        "drives.pinned_files_read_only",
        "boot_args.root",
        "network.isolated",
        "network.interfaces",
        "network.metadata",
        "guest.uid",
        "guest.gid",
        "shape.vcpu_count",
        "shape.mem_size_mib",
        "jailer.enabled",
        "jailer.uid",
        "jailer.gid",
    }
)

NOTES = (
    "Static check of a manifest and files. No VM was started or observed.",
    "SECURITY_ACCEPTED here is not security_acceptance on a Witness receipt and must not set it.",
    "The Firecracker version, jailer and guest user are pinned declarations, not measurements.",
    "Files can change after this check.",
)

_Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
_HostPath = Annotated[str, Field(pattern=r"^[ -~]{1,4096}$")]
_Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Version = Annotated[str, Field(pattern=r"^[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}$")]
_UInt32 = Annotated[int, Field(ge=0, le=2**32 - 2)]
_Size = Annotated[int, Field(ge=0, le=2**63 - 1)]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class _PinnedDigests(_Strict):
    manifest: _Sha256
    config: _Sha256
    kernel: _Sha256
    rootfs: _Sha256
    firecracker: _Sha256
    jailer: _Sha256 | None = None


class _Pins(_Strict):
    schema_id: Literal["swarmlab.firecracker-pins/v1"] = Field(alias="schema")
    firecracker_version: _Version
    sha256: _PinnedDigests
    max_vcpu_count: int = Field(default=DEFAULT_MAX_VCPU_COUNT, ge=1, le=32)
    max_mem_size_mib: int = Field(default=DEFAULT_MAX_MEM_SIZE_MIB, ge=MIN_MEM_SIZE_MIB, le=1 << 20)


class _Artifact(_Strict):
    file: _Name
    sha256: _Sha256
    size_bytes: _Size


class _Rootfs(_Artifact):
    format: Literal["ext4", "squashfs"]


class _Artifacts(_Strict):
    config: _Artifact
    kernel: _Artifact
    rootfs: _Rootfs
    firecracker: _Artifact
    jailer: _Artifact | None = None


class _Manifest(_Strict):
    schema_id: Literal["swarmlab.firecracker-manifest/v1"] = Field(alias="schema")
    firecracker_version: _Version
    network_isolated: bool
    guest_uid: _UInt32
    guest_gid: _UInt32
    jailer_enabled: bool
    jailer_uid: _UInt32 | None = None
    jailer_gid: _UInt32 | None = None
    artifacts: _Artifacts


class _BootSource(_Strict):
    kernel_image_path: _HostPath
    # Printable ASCII without quotes, which the kernel would strip from a parameter.
    boot_args: str = Field(pattern=r"^[ !#-&(-~]{0,2048}$")


class _Drive(_Strict):
    drive_id: _Name
    path_on_host: _HostPath
    is_root_device: bool
    is_read_only: bool


class _MachineConfig(_Strict):
    vcpu_count: _UInt32
    mem_size_mib: _UInt32
    smt: bool = False
    track_dirty_pages: bool = False


class _Interface(_Strict):
    iface_id: _Name
    host_dev_name: _Name
    guest_mac: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)


class _Mmds(_Strict):
    network_interfaces: list[str] = Field(max_length=MAX_INTERFACES)
    version: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    ipv4_address: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)


class _Vsock(_Strict):
    guest_cid: _UInt32
    uds_path: _Name


class _Config(_Strict):
    boot_source: _BootSource = Field(alias="boot-source")
    drives: list[_Drive] = Field(max_length=MAX_DRIVES)
    machine_config: _MachineConfig = Field(alias="machine-config")
    # Required even when empty: a missing list is missing evidence, not isolation.
    network_interfaces: list[_Interface] = Field(
        alias="network-interfaces", max_length=MAX_INTERFACES
    )
    mmds_config: _Mmds | None = Field(default=None, alias="mmds-config")
    vsock: _Vsock | None = None


# Only these names may be repeated in a report. Any other key is somebody else's text.
_FIELD_NAMES = frozenset(
    info.alias or name
    for model in (*_Strict.__subclasses__(), _Rootfs)
    for name, info in model.model_fields.items()
)


@dataclass(frozen=True)
class Check:
    id: str
    status: Status
    detail: str


@dataclass
class Report:
    """The result. It holds only fixed text, numbers, booleans, digests and the version."""

    checks: list[Check] = field(default_factory=list[Check])
    facts: dict[str, str | int | bool] = field(default_factory=dict[str, str | int | bool])
    warnings: list[str] = field(default_factory=list[str])

    @property
    def verdict(self) -> Verdict:
        statuses = {check.status for check in self.checks}
        if "VIOLATION" in statuses:
            return "REFUSED"
        if "MISSING" in statuses:
            return "INCOMPLETE"
        if "DEV_ONLY" in statuses:
            return "DEV_ONLY"
        passed = {check.id for check in self.checks}
        return "SECURITY_ACCEPTED" if passed >= REQUIRED_CHECKS else "INCOMPLETE"

    @property
    def failing(self) -> list[Check]:
        return [check for check in self.checks if check.status != "PASS"]

    def rule(self, check_id: str, ok: bool, problem: str, status: Status = "VIOLATION") -> None:
        self.checks.append(
            Check(check_id, "PASS", "ok") if ok else Check(check_id, status, problem)
        )

    def attempt[T](self, check_id: str, step: Callable[[], T]) -> T | None:
        """Run a step that raises ``_Problem``. Only a returned value records a PASS."""
        try:
            value = step()
        except _Problem as exc:
            self.checks.append(Check(check_id, exc.status, exc.detail))
            return None
        self.checks.append(Check(check_id, "PASS", "ok"))
        return value


class IncompleteReceiptError(FileExistsError):
    """Only one file of an earlier receipt exists."""


class _Problem(Exception):
    def __init__(self, status: Status, detail: str) -> None:
        super().__init__(detail)
        self.status: Status = status
        self.detail = detail


@dataclass(frozen=True)
class _File:
    sha256: str
    size: int
    head: bytes


def _directory(path: Path) -> AbstractContextManager[int]:
    """Open a directory without following a symlink in any component."""
    absolute = path.absolute()
    return directory_fd(Path(absolute.anchor), absolute.relative_to(absolute.anchor))


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
        st.st_mode,
        st.st_uid,
        st.st_gid,
    )


def _hash(
    directory: Path,
    name: str,
    limit: int,
    *,
    keep: int = _HEAD_BYTES,
    executable: bool = False,
    jailer_uid: int | None = None,
) -> _File:
    """Hash one file from one descriptor, keeping its first ``keep`` bytes."""
    # Before any open, so that a bad path is never reported as a missing file.
    if ".." in (*directory.parts, name):
        raise _Problem("VIOLATION", "path contains '..'")
    if name in ("", "."):  # Path(".") and Path("/") have no name.
        raise _Problem("VIOLATION", "not a regular file")
    try:
        with _directory(directory) as parent:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            fd = os.open(name, flags, dir_fd=parent)
        try:
            before = os.fstat(fd)
            _require_trusted(before, executable=executable, jailer_uid=jailer_uid)
            if before.st_size > limit:
                raise _Problem("VIOLATION", "file exceeds the size limit")
            hasher, head, total = hashlib.sha256(), b"", 0
            # One byte past the first size is enough to notice a growing file.
            while chunk := os.read(fd, min(_CHUNK_BYTES, before.st_size + 1 - total)):
                hasher.update(chunk)
                head += chunk[: keep - len(head)]
                total += len(chunk)
                if total > before.st_size:
                    break
            if total != before.st_size or _identity(before) != _identity(os.fstat(fd)):
                raise _Problem("VIOLATION", "file changed while it was read")
            return _File(hasher.hexdigest(), total, head)
        finally:
            os.close(fd)
    except (FileNotFoundError, PermissionError):
        raise _Problem("MISSING", "file is missing or not readable") from None
    except (OSError, ValueError):
        raise _Problem("VIOLATION", "path is a symlink or cannot be read safely") from None


def _require_trusted(st: os.stat_result, *, executable: bool, jailer_uid: int | None) -> None:
    """The rules ``sandbox/firecracker.py`` applies to the artifacts it boots."""
    if not stat.S_ISREG(st.st_mode):
        raise _Problem("VIOLATION", "not a regular file")
    if st.st_uid not in {0, os.geteuid()} or st.st_uid == jailer_uid:
        raise _Problem("VIOLATION", "file owner not permitted")
    if st.st_mode & 0o022:
        raise _Problem("VIOLATION", "file is writable by group or others")
    if executable and not st.st_mode & 0o100:
        raise _Problem("VIOLATION", "file is not executable by its owner")


def _parse[T: _Strict](model: type[T], raw: bytes) -> T:
    """Parse strict JSON. No field is a float, so ``1e999`` fails like any other float."""
    try:
        return model.model_validate(loads_strict_json(raw.decode("utf-8")))
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False, include_context=False)
        absent = all(error["type"] == "missing" for error in errors)
        where = sorted({_location(error["loc"]) for error in errors})[:5]
        raise _Problem(
            "MISSING" if absent else "VIOLATION",
            ("missing" if absent else "invalid") + " field: " + ", ".join(where),
        ) from None
    except (ValueError, RecursionError):
        raise _Problem("VIOLATION", "not strict JSON") from None


def _location(loc: tuple[int | str, ...]) -> str:
    parts = [str(p) if isinstance(p, int) or p in _FIELD_NAMES else "unknown" for p in loc]
    return ".".join(parts) or "document"


def _has_format(head: bytes, name: str) -> bool:
    # ext2 and ext3 share the ext4 magic number.
    return head[:4] == b"hsqs" if name == "squashfs" else head[1080:1082] == b"\x53\xef"


def verify(manifest_path: Path, pins_path: Path, artifacts_dir: Path) -> Report:
    """Check everything that can be checked and report every problem found."""
    report = Report()

    def read(path: Path) -> _File:
        return _hash(path.parent, path.name, MAX_JSON_BYTES, keep=MAX_JSON_BYTES)

    def read_pins() -> _Pins:
        source = read(pins_path)
        report.facts["pins_sha256"] = source.sha256
        return _parse(_Pins, source.head)

    pins = report.attempt("pins", read_pins)
    if pins is None:
        return report

    def read_manifest() -> _Manifest:
        source = read(manifest_path)
        report.facts["manifest_sha256"] = source.sha256
        report.rule(
            "manifest.digest", source.sha256 == pins.sha256.manifest, "SHA-256 differs from the pin"
        )
        return _parse(_Manifest, source.head)

    manifest = report.attempt("manifest", read_manifest)
    if manifest is None:
        return report

    config_raw = _check_artifacts(report, manifest, pins, artifacts_dir)
    _check_manifest(report, manifest, pins)
    if config_raw is not None:
        config = report.attempt("config", lambda: _parse(_Config, config_raw))
        if config is not None:
            _check_config(report, config, manifest, pins, artifacts_dir.absolute())
    return report


def _check_artifacts(
    report: Report, manifest: _Manifest, pins: _Pins, directory: Path
) -> bytes | None:
    """Hash every artifact. Returns the config bytes, which are the bytes that were hashed."""
    entries, digests = manifest.artifacts, pins.sha256
    artifacts: list[tuple[str, _Artifact | None, str | None]] = [
        ("config", entries.config, digests.config),
        ("kernel", entries.kernel, digests.kernel),
        ("rootfs", entries.rootfs, digests.rootfs),
        ("firecracker", entries.firecracker, digests.firecracker),
    ]
    if manifest.jailer_enabled:
        artifacts.append(("jailer", entries.jailer, digests.jailer))
    found = {
        role: report.attempt(
            f"artifact.{role}",
            partial(_check_artifact, report, directory, role, entry, pin, manifest.jailer_uid),
        )
        for role, entry, pin in artifacts
    }
    config = found["config"]
    return None if config is None else config.head


def _check_artifact(
    report: Report,
    directory: Path,
    role: str,
    entry: _Artifact | None,
    pin: str | None,
    jailer_uid: int | None,
) -> _File:
    if entry is None or pin is None:
        raise _Problem("MISSING", "no manifest entry or no pin")
    found = _hash(
        directory,
        entry.file,
        MAX_BYTES[role],
        keep=MAX_JSON_BYTES if role == "config" else _HEAD_BYTES,
        executable=role in ("firecracker", "jailer"),
        jailer_uid=jailer_uid,
    )
    report.facts[f"{role}_sha256"] = found.sha256
    report.facts[f"{role}_size_bytes"] = found.size
    if isinstance(entry, _Rootfs):
        report.rule(
            "rootfs.format",
            _has_format(found.head, entry.format),
            "image does not have the declared format",
        )
    if found.sha256 != pin:
        raise _Problem("VIOLATION", "SHA-256 differs from the pin")
    if (found.sha256, found.size) != (entry.sha256, entry.size_bytes):
        raise _Problem("VIOLATION", "SHA-256 or size differs from the manifest")
    return found


def _check_manifest(report: Report, manifest: _Manifest, pins: _Pins) -> None:
    report.facts.update(
        firecracker_version=pins.firecracker_version,
        max_vcpu_count=pins.max_vcpu_count,
        max_mem_size_mib=pins.max_mem_size_mib,
        guest_uid=manifest.guest_uid,
        guest_gid=manifest.guest_gid,
        jailer_enabled=manifest.jailer_enabled,
        network_isolated=manifest.network_isolated,
    )
    report.rule(
        "firecracker.version",
        manifest.firecracker_version == pins.firecracker_version,
        "version differs from the pin",
    )
    report.rule("guest.uid", manifest.guest_uid > 0, "guest runs as root")
    report.rule("guest.gid", manifest.guest_gid > 0, "guest runs in the root group")
    report.rule("network.isolated", manifest.network_isolated, "not isolated", "DEV_ONLY")
    report.rule("jailer.enabled", manifest.jailer_enabled, "jailer is off", "DEV_ONLY")
    if manifest.jailer_enabled:
        for name, value in (("uid", manifest.jailer_uid), ("gid", manifest.jailer_gid)):
            status: Status = "MISSING" if value is None else "VIOLATION"
            report.rule(f"jailer.{name}", bool(value), f"jailer {name} is missing or 0", status)


def _paths(directory: Path, artifact: _Artifact) -> tuple[str, str]:
    return artifact.file, str(directory / artifact.file)


def _check_config(
    report: Report, config: _Config, manifest: _Manifest, pins: _Pins, directory: Path
) -> None:
    drives, machine = config.drives, config.machine_config
    roots = [drive for drive in drives if drive.is_root_device]
    others = [drive for drive in drives if not drive.is_root_device]
    writable = sum(not drive.is_read_only for drive in others)
    entries = manifest.artifacts
    pinned = {entries.config.file, entries.kernel.file, entries.rootfs.file}
    pinned.add(entries.firecracker.file)
    if entries.jailer is not None:
        pinned.add(entries.jailer.file)

    report.facts.update(
        vcpu_count=machine.vcpu_count,
        mem_size_mib=machine.mem_size_mib,
        network_interfaces=len(config.network_interfaces),
        root_drives=len(roots),
        other_drives=len(others),
        writable_other_drives=writable,
        vsock=config.vsock is not None,
    )
    if writable:
        report.warnings.append(
            "Drives other than the root are writable. Their contents are not pinned or checked."
        )
    if config.vsock is not None:
        report.warnings.append("The guest has a vsock channel to the host.")

    report.rule(
        "kernel.path",
        config.boot_source.kernel_image_path in _paths(directory, entries.kernel),
        "config boots a kernel other than the pinned file",
    )
    report.rule("root_drive.single", len(roots) == 1, "need exactly one root drive")
    report.rule(
        "root_drive.read_only",
        bool(roots) and all(drive.is_read_only for drive in roots),
        "root drive is missing or writable",
    )
    report.rule(
        "root_drive.path",
        bool(roots)
        and all(drive.path_on_host in _paths(directory, entries.rootfs) for drive in roots),
        "root drive is not the pinned rootfs",
    )
    # Firecracker replaces a drive when a second one has the same ID.
    report.rule(
        "drives.unique_ids",
        len({drive.drive_id for drive in drives}) == len(drives),
        "two drives share an ID",
    )
    report.rule(
        "drives.pinned_files_read_only",
        # By name alone, so that no other spelling of the directory hides a pinned file.
        not any(
            not drive.is_read_only and PurePosixPath(drive.path_on_host).name in pinned
            for drive in drives
        ),
        "a pinned file is attached writable",
    )
    # Firecracker adds root= itself. A second one could select the writable work drive.
    report.rule(
        "boot_args.root",
        not any(
            arg == "rw" or arg.startswith("root=") for arg in config.boot_source.boot_args.split()
        ),
        "boot arguments override the root device or mount it writable",
    )
    network: Status = "VIOLATION" if manifest.network_isolated else "DEV_ONLY"
    report.rule(
        "network.interfaces", not config.network_interfaces, "network interface present", network
    )
    report.rule("network.metadata", config.mmds_config is None, "metadata service present", network)
    report.rule(
        "shape.vcpu_count",
        1 <= machine.vcpu_count <= pins.max_vcpu_count,
        "vcpu_count is out of bounds",
    )
    report.rule(
        "shape.mem_size_mib",
        MIN_MEM_SIZE_MIB <= machine.mem_size_mib <= pins.max_mem_size_mib,
        "mem_size_mib is out of bounds",
    )


def render_json(report: Report) -> str:
    """The record that completes the pair. It names the exact Markdown it belongs to."""
    payload = {
        "markdown_sha256": hashlib.sha256(render_markdown(report).encode("utf-8")).hexdigest(),
        "schema": RECEIPT_SCHEMA,
        "verdict": report.verdict,
        "vm_observed": False,
        "checks": [
            {"id": check.id, "status": check.status, "detail": check.detail}
            for check in sorted(report.checks, key=lambda check: check.id)
        ],
        "facts": report.facts,
        "warnings": report.warnings,
        "notes": NOTES,
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(report: Report) -> str:
    lines = [
        "# Firecracker manifest check",
        "",
        f"**Not valid on its own.** This page counts only together with `{RECEIPT_JSON}`, and only "
        "if `markdown_sha256` in that file is the SHA-256 of this one.",
        "",
        f"Verdict: **{report.verdict}**",
        "",
    ]
    lines += [f"- {note}" for note in NOTES]
    lines += [f"- Warning: {warning}" for warning in report.warnings]
    lines += ["", "| Check | Status | Detail |", "| --- | --- | --- |"]
    lines += [
        f"| `{check.id}` | {check.status} | {check.detail} |"
        for check in sorted(report.checks, key=lambda check: check.id)
    ]
    lines += ["", "| Fact | Value |", "| --- | --- |"]
    lines += [f"| `{key}` | `{json.dumps(report.facts[key])}` |" for key in sorted(report.facts)]
    return "\n".join(lines) + "\n"


def _exists(parent: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _link_new(parent: int, name: str, data: bytes) -> None:
    if len(data) > MAX_RECEIPT_BYTES:
        raise ValueError("receipt exceeds the size limit")
    temp = f".{name}.{secrets.token_hex(16)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(temp, flags, 0o644, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
    finally:
        with suppress(OSError):
            os.unlink(temp, dir_fd=parent)


def publish(report: Report, directory: Path) -> None:
    """Write the Markdown, then the JSON that completes it. Never replaces a file."""
    documents = ((RECEIPT_MARKDOWN, render_markdown(report)), (RECEIPT_JSON, render_json(report)))
    with _directory(directory) as parent:
        # Two lookups, not a listing: the directory may hold any number of other files.
        existing = [name for name, _ in documents if _exists(parent, name)]
        if existing:
            raise IncompleteReceiptError if len(existing) == 1 else FileExistsError
        placed: list[str] = []
        try:
            for name, text in documents:
                _link_new(parent, name, text.encode("utf-8"))
                placed.append(name)
                # Each name is durable before the next, so the JSON never outlives the Markdown.
                os.fsync(parent)
        except BaseException:
            for name in reversed(placed):
                with suppress(OSError):
                    os.unlink(name, dir_fd=parent)
            raise
