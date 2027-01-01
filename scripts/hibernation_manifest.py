#!/usr/bin/env python3
"""Generate and verify pinned Firecracker hibernation manifests and guest files.

    python3 -B scripts/hibernation_manifest.py generate \\
        --kernel /path/to/vmlinux --rootfs /path/to/rootfs.ext4 \\
        --firecracker /path/to/firecracker --out /path/to/hibernation-manifest.json
    python3 -B scripts/hibernation_manifest.py verify \\
        --manifest /path/to/hibernation-manifest.json \\
        --kernel /path/to/vmlinux --rootfs /path/to/rootfs.ext4 \\
        --firecracker /path/to/firecracker
    python3 -B scripts/hibernation_manifest.py install-guest --tree /mnt/rootfs

Produces and checks the exact JSON manifest schema loaded by
``swarmlab.cluster.worker_daemon.load_hibernation_manifest`` and represented by
``swarmlab.sandbox.hibernation_adapter.Manifest``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import selectors
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from swarmlab.cluster.worker_daemon import load_hibernation_manifest  # noqa: E402
from swarmlab.sandbox.hibernation_adapter import Manifest  # noqa: E402

DEFAULT_AGENT_VERSION = "swarm-vsock-agent-hibernation-v1"
DEFAULT_HELPER_SOURCE = ROOT / "scripts" / "ticket_rootfs" / "swarm_hibernation_helper.py"
DEFAULT_AGENT_SOURCE = ROOT / "scripts" / "ticket_rootfs" / "swarm_vsock_agent.py"
DEFAULT_INIT_SOURCE = ROOT / "scripts" / "ticket_rootfs" / "swarm-guest-init"

GUEST_HELPER_RELPATH = "usr/local/sbin/swarm-hibernation-helper"
GUEST_AGENT_RELPATH = "usr/local/bin/swarm-vsock-agent"
GUEST_INIT_RELPATH = "sbin/swarm-guest-init"
GUEST_INIT_USRMERGE_RELPATH = "usr/sbin/swarm-guest-init"
GUEST_PYTHON3_RELPATH = "usr/bin/python3"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_DEBUGFS_TYPE_MODE_RE = re.compile(r"\bType:\s*(\S+)\s+Mode:\s*0?([0-7]+)\b")
_DEBUGFS_OWNER_SIZE_RE = re.compile(r"\bUser:\s*(\d+)\s+Group:\s*(\d+)\b.*?\bSize:\s*(\d+)\b")
_CHUNK_BYTES = 1 << 20
_MAX_VERSION_BYTES = 4096
_MAX_STAT_BYTES = 16384
_MAX_HELPER_BYTES = 1 << 20
_MAX_STDERR_BYTES = 16384
_MAX_SYMLINK_HOPS = 40
_EXT4_MAGIC_OFFSET = 1080
_EXT4_MAGIC = b"\x53\xef"
_USRMERGE_TARGETS = frozenset({"usr/sbin", "/usr/sbin", "./usr/sbin"})


@dataclass(frozen=True)
class RootfsHelperInfo:
    """Validated metadata and digest of the helper embedded inside an ext4 rootfs."""

    sha256: str
    uid: int
    gid: int
    mode: int
    size: int


def _require_canonical_no_symlink(path: Path, label: str) -> Path:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"hibernation {label} path must be absolute without '..'")
    if path.is_symlink():
        raise ValueError(f"hibernation {label} must not be a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"hibernation {label} unavailable") from exc
    if resolved != path:
        raise ValueError(f"hibernation {label} path must be canonical")
    return resolved


def _open_trusted_regular_fd(
    path: Path,
    label: str,
    *,
    allow_group_write: bool = False,
    require_executable: bool = False,
) -> tuple[Path, int, os.stat_result]:
    canonical = _require_canonical_no_symlink(path, label)
    try:
        fd = os.open(canonical, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"hibernation {label} unreadable") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise ValueError(f"hibernation {label} must be a non-empty regular file")
        if st.st_uid not in (0, os.geteuid()):
            raise ValueError(f"hibernation {label} has untrusted owner")
        forbidden_mode = 0o002 if allow_group_write else 0o022
        if bool(st.st_mode & forbidden_mode):
            raise ValueError(f"hibernation {label} must not be group- or world-writable")
        if require_executable and not bool(st.st_mode & 0o111):
            raise ValueError(f"hibernation {label} must be executable")
        return canonical, fd, st
    except Exception:
        os.close(fd)
        raise


def sha256_trusted_file(
    path: Path,
    label: str,
    *,
    allow_group_write: bool = False,
    require_executable: bool = False,
) -> str:
    """Hash a regular, canonical, non-symlink file with strict ownership/mode checks."""
    _, fd, _ = _open_trusted_regular_fd(
        path,
        label,
        allow_group_write=allow_group_write,
        require_executable=require_executable,
    )
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            while chunk := stream.read(_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _read_trusted_file_bytes(
    path: Path,
    label: str,
    *,
    max_bytes: int,
    allow_group_write: bool = False,
) -> tuple[Path, bytes, str]:
    """Read and hash a trusted regular file atomically from one file descriptor."""
    canonical, fd, st = _open_trusted_regular_fd(
        path,
        label,
        allow_group_write=allow_group_write,
    )
    try:
        if st.st_size > max_bytes:
            raise ValueError(f"hibernation {label} exceeds maximum size ({max_bytes} bytes)")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"hibernation {label} exceeds maximum size ({max_bytes} bytes)")
        return canonical, data, hashlib.sha256(data).hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _run_bounded(
    argv: list[str],
    *,
    max_stdout: int,
    max_stderr: int,
    timeout: float,
    env: dict[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> tuple[int, bytes, bytes]:
    """Run a subprocess with strict streaming stdout/stderr byte limits and total timeout."""
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        pass_fds=pass_fds,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_buf = bytearray()
    err_buf = bytearray()
    deadline = time.monotonic() + timeout
    sel = selectors.DefaultSelector()
    try:
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
        sel.register(proc.stdout, selectors.EVENT_READ, ("stdout", out_buf, max_stdout))
        sel.register(proc.stderr, selectors.EVENT_READ, ("stderr", err_buf, max_stderr))
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(argv, timeout)
            events = sel.select(timeout=remaining)
            if not events:
                raise subprocess.TimeoutExpired(argv, timeout)
            for key, _ in events:
                stream_name, buf, limit = cast(tuple[str, bytearray, int], key.data)
                try:
                    chunk = os.read(key.fd, min(65536, limit + 1 - len(buf)))
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    raise
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                buf.extend(chunk)
                if len(buf) > limit:
                    raise ValueError(f"subprocess {stream_name} exceeded {limit} bytes")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(argv, timeout)
        rc = proc.wait(timeout=remaining)
        return rc, bytes(out_buf), bytes(err_buf)
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(OSError):
            proc.wait(timeout=5.0)
        raise
    finally:
        sel.close()
        proc.stdout.close()
        proc.stderr.close()


def _validate_version_token(value: str, label: str) -> str:
    if not value or value != value.strip() or not value.isprintable():
        raise ValueError(f"hibernation manifest requires valid {label}")
    return value


def detect_firecracker_version(firecracker: Path) -> str:
    """Validate the Firecracker binary before running ``firecracker --version``."""
    _, fd, _ = _open_trusted_regular_fd(firecracker, "firecracker", require_executable=True)
    try:
        # Execute the checked inode, not a second lookup of a replaceable path.
        rc, stdout_bytes, _ = _run_bounded(
            [f"/proc/self/fd/{fd}", "--version"],
            pass_fds=(fd,),
            max_stdout=_MAX_VERSION_BYTES,
            max_stderr=_MAX_STDERR_BYTES,
            timeout=10.0,
        )
    finally:
        os.close(fd)
    if rc != 0:
        raise ValueError(f"firecracker --version exited with status {rc}")
    stdout = stdout_bytes.decode("utf-8", errors="replace")
    first_line = stdout.splitlines()[0] if stdout else ""
    parts = first_line.split()
    if len(parts) < 2:
        raise ValueError("unable to parse firecracker --version output")
    return _validate_version_token(parts[1], "firecracker_version")


def _find_debugfs() -> str:
    search_path = os.environ.get("PATH", "") + ":/usr/sbin:/sbin"
    tool = shutil.which("debugfs", path=search_path)
    if tool is None:
        raise RuntimeError("debugfs (e2fsprogs) is required to inspect ext4 rootfs")
    return tool


def _parse_debugfs_stat(text: str, guest_path: str) -> tuple[str, int, int, int, int]:
    type_match = _DEBUGFS_TYPE_MODE_RE.search(text)
    owner_match = _DEBUGFS_OWNER_SIZE_RE.search(text)
    if type_match is None or owner_match is None:
        raise ValueError(f"{guest_path} missing or unreadable inside rootfs")
    inode_type = type_match.group(1)
    mode = int(type_match.group(2), 8)
    uid = int(owner_match.group(1))
    gid = int(owner_match.group(2))
    size = int(owner_match.group(3))
    return inode_type, mode, uid, gid, size


def _debugfs_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "") + ":/usr/sbin:/sbin",
        "LC_ALL": "C.UTF-8",
        "PAGER": "cat",
    }


def inspect_rootfs_helper(rootfs: Path) -> RootfsHelperInfo:
    """Validate existence, regular-file type, root ownership, strict mode, and digest."""
    debugfs = _find_debugfs()
    canonical, fd, st = _open_trusted_regular_fd(rootfs, "rootfs")
    try:
        if st.st_size < _EXT4_MAGIC_OFFSET + 2:
            raise ValueError("rootfs image is not a valid ext4 filesystem")
        magic = os.pread(fd, 2, _EXT4_MAGIC_OFFSET)
        if magic != _EXT4_MAGIC:
            raise ValueError("rootfs image is not a valid ext4 filesystem")
    finally:
        os.close(fd)

    env = _debugfs_env()
    # Verify every parent directory along /usr/local/sbin is a real root-owned
    # non-group/world-writable directory (never a symlink).
    for parent_dir in ("/usr", "/usr/local", "/usr/local/sbin"):
        rc, out_bytes, _ = _run_bounded(
            [debugfs, "-R", f"stat {parent_dir}", str(canonical)],
            max_stdout=_MAX_STAT_BYTES,
            max_stderr=_MAX_STDERR_BYTES,
            timeout=30.0,
            env=env,
        )
        if rc != 0:
            raise ValueError(f"debugfs stat failed for {parent_dir}")
        inode_type, mode, uid, _, _ = _parse_debugfs_stat(
            out_bytes.decode("utf-8", errors="replace"), parent_dir
        )
        if inode_type != "directory":
            raise ValueError(f"{parent_dir} inside rootfs must be a directory, got {inode_type}")
        if uid != 0:
            raise ValueError(f"{parent_dir} inside rootfs must be owned by uid 0, got {uid}")
        if mode & 0o022:
            raise ValueError(f"{parent_dir} inside rootfs must not be group- or world-writable")

    helper_guest_path = f"/{GUEST_HELPER_RELPATH}"
    rc, stat_out, _ = _run_bounded(
        [debugfs, "-R", f"stat {helper_guest_path}", str(canonical)],
        max_stdout=_MAX_STAT_BYTES,
        max_stderr=_MAX_STDERR_BYTES,
        timeout=30.0,
        env=env,
    )
    if rc != 0:
        raise ValueError(f"debugfs stat failed for {helper_guest_path}")
    inode_type, mode, uid, gid, size = _parse_debugfs_stat(
        stat_out.decode("utf-8", errors="replace"), helper_guest_path
    )
    if inode_type != "regular":
        raise ValueError(
            f"{helper_guest_path} inside rootfs must be a regular file, got {inode_type}"
        )
    if uid != 0 or gid != 0:
        raise ValueError(f"{helper_guest_path} inside rootfs must be owned by 0:0, got {uid}:{gid}")
    if (mode & 0o7077) != 0 or (mode & 0o500) != 0o500:
        raise ValueError(
            f"{helper_guest_path} inside rootfs has unsafe mode {oct(mode)} (require 0700/0500)"
        )
    if size <= 0 or size > _MAX_HELPER_BYTES:
        raise ValueError(
            f"{helper_guest_path} inside rootfs has invalid size {size} (limit {_MAX_HELPER_BYTES})"
        )

    rc, helper_bytes, _ = _run_bounded(
        [debugfs, "-R", f"cat {helper_guest_path}", str(canonical)],
        max_stdout=_MAX_HELPER_BYTES,
        max_stderr=_MAX_STDERR_BYTES,
        timeout=30.0,
        env=env,
    )
    if rc != 0:
        raise ValueError(f"debugfs cat failed for {helper_guest_path}")
    if len(helper_bytes) != size:
        raise ValueError(
            f"{helper_guest_path} extracted byte count ({len(helper_bytes)}) != inode size ({size})"
        )
    return RootfsHelperInfo(
        sha256=hashlib.sha256(helper_bytes).hexdigest(),
        uid=uid,
        gid=gid,
        mode=mode,
        size=size,
    )


def extract_rootfs_helper_sha256(rootfs: Path) -> str:
    """Inspect and hash ``/usr/local/sbin/swarm-hibernation-helper`` inside an ext4 rootfs."""
    return inspect_rootfs_helper(rootfs).sha256


def build_manifest(
    *,
    kernel: Path,
    rootfs: Path,
    firecracker: Path,
    firecracker_version: str,
    helper: Path | None = DEFAULT_HELPER_SOURCE,
    agent_version: str = DEFAULT_AGENT_VERSION,
    inspect_rootfs_helper_flag: bool = True,
) -> Manifest:
    """Compute a pinned ``Manifest`` from canonical host artifacts and guest helper."""
    fc_ver = _validate_version_token(firecracker_version, "firecracker_version")
    ag_ver = _validate_version_token(agent_version, "agent_version")
    kernel_sha = sha256_trusted_file(kernel, "kernel")
    rootfs_sha = sha256_trusted_file(rootfs, "rootfs")
    firecracker_sha = sha256_trusted_file(firecracker, "firecracker", require_executable=True)

    source_helper_sha: str | None = None
    if helper is not None:
        source_helper_sha = sha256_trusted_file(
            helper, "privileged_reseed_helper", allow_group_write=True
        )

    if inspect_rootfs_helper_flag:
        embedded_sha = extract_rootfs_helper_sha256(rootfs)
        if source_helper_sha is not None and not hmac.compare_digest(
            embedded_sha, source_helper_sha
        ):
            raise ValueError("embedded rootfs helper digest does not match helper source")
        helper_sha = embedded_sha
    else:
        if source_helper_sha is None:
            raise ValueError(
                "helper path is required when rootfs helper inspection is explicitly skipped"
            )
        helper_sha = source_helper_sha

    return Manifest(
        kernel=kernel_sha,
        rootfs=rootfs_sha,
        firecracker=firecracker_sha,
        firecracker_version=fc_ver,
        agent_version=ag_ver,
        privileged_reseed_helper=helper_sha,
    )


def manifest_to_dict(manifest: Manifest) -> dict[str, str]:
    """Serialize ``Manifest`` into the exact dict layout expected on disk."""
    raw = asdict(manifest)
    if manifest.privileged_reseed_helper is None:
        raise ValueError("hibernation manifest requires pinned privileged_reseed_helper")
    return {str(key): str(value) for key, value in raw.items()}


def write_manifest(manifest: Manifest, out: Path, *, mode: int = 0o600) -> Path:
    """Atomically write a deterministic sorted JSON manifest with strict permissions."""
    if not out.is_absolute() or ".." in out.parts:
        raise ValueError("manifest output path must be absolute without '..'")
    if out.is_symlink():
        raise ValueError("manifest output path must not be a symlink")
    if mode & 0o022:
        raise ValueError("manifest mode must not allow group or world write")
    parent = _require_canonical_no_symlink(out.parent, "manifest directory")
    payload = (json.dumps(manifest_to_dict(manifest), indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    tmp_name = f".{out.name}.{secrets.token_hex(8)}.tmp"
    tmp_path = parent / tmp_name
    fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, parent / out.name)
    except Exception:
        if fd >= 0:
            os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return parent / out.name


def verify_manifest(
    *,
    manifest_path: Path,
    kernel: Path,
    rootfs: Path,
    firecracker: Path,
    helper: Path | None = None,
    inspect_rootfs_helper: bool = True,
) -> tuple[Manifest | None, list[str]]:
    """Verify a pinned hibernation manifest against on-disk artifacts (fail-closed)."""
    errors: list[str] = []
    try:
        manifest = load_hibernation_manifest(manifest_path)
    except ValueError as exc:
        return None, [str(exc)]

    for name, value in (
        ("kernel", manifest.kernel),
        ("rootfs", manifest.rootfs),
        ("firecracker", manifest.firecracker),
        ("privileged_reseed_helper", manifest.privileged_reseed_helper),
    ):
        if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
            errors.append(f"manifest requires 64-hex {name}")
    for name, value in (
        ("firecracker_version", manifest.firecracker_version),
        ("agent_version", manifest.agent_version),
    ):
        try:
            _validate_version_token(value, name)
        except ValueError as exc:
            errors.append(str(exc))

    checks: list[tuple[str, Path, str | None, bool, bool]] = [
        ("kernel", kernel, manifest.kernel, False, False),
        ("rootfs", rootfs, manifest.rootfs, False, False),
        ("firecracker", firecracker, manifest.firecracker, False, True),
    ]
    if helper is not None:
        checks.append(
            ("privileged_reseed_helper", helper, manifest.privileged_reseed_helper, True, False)
        )

    for label, path, expected, allow_group_write, require_executable in checks:
        try:
            actual = sha256_trusted_file(
                path,
                label,
                allow_group_write=allow_group_write,
                require_executable=require_executable,
            )
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if expected is None or not hmac.compare_digest(actual, expected):
            errors.append(f"{label} digest mismatch against pinned manifest")

    if inspect_rootfs_helper:
        try:
            embedded = extract_rootfs_helper_sha256(rootfs)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            errors.append(f"rootfs helper inspection failed: {exc}")
        else:
            expected_helper = manifest.privileged_reseed_helper
            if expected_helper is None or not hmac.compare_digest(embedded, expected_helper):
                errors.append("embedded rootfs helper digest mismatch against pinned manifest")

    return manifest, errors


def _resolve_init_relpath(root: Path) -> str:
    """Resolve init target relpath, supporting Debian/Ubuntu usrmerge sbin -> usr/sbin."""
    sbin = root / "sbin"
    if sbin.is_symlink():
        raw_target = os.readlink(sbin)
        if raw_target not in _USRMERGE_TARGETS:
            raise ValueError(f"symlink rejected inside target rootfs: {sbin} -> {raw_target}")
        for part in ("usr", "usr/sbin"):
            if (root / part).is_symlink():
                raise ValueError(f"symlink rejected inside usrmerge target rootfs: {root / part}")
        return GUEST_INIT_USRMERGE_RELPATH
    return GUEST_INIT_RELPATH


def _preflight_guest_python3(root: Path) -> None:
    """Walk guest symlinks without resolving absolute targets against the host."""
    pending = GUEST_PYTHON3_RELPATH.split("/")
    current = root
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if current == root:
                raise ValueError("/usr/bin/python3 escapes target rootfs")
            current = current.parent
            continue
        candidate = current / part
        try:
            mode = candidate.lstat().st_mode
            if stat.S_ISLNK(mode):
                hops += 1
                if hops > _MAX_SYMLINK_HOPS:
                    raise ValueError("/usr/bin/python3 symlink loop")
                target = os.readlink(candidate)
                if target.startswith("/"):
                    current = root
                pending = target.split("/") + pending
                continue
        except OSError as exc:
            raise ValueError("missing or unreadable guest /usr/bin/python3") from exc
        if pending and not stat.S_ISDIR(mode):
            raise ValueError("invalid directory in guest /usr/bin/python3 path")
        current = candidate
    mode = current.lstat().st_mode
    if not stat.S_ISREG(mode) or not mode & 0o111:
        raise ValueError("guest /usr/bin/python3 must be an executable regular file")


def _preflight_dest_path(base: Path, relpath: Path) -> Path:
    """Validate destination path components without mutating the filesystem."""
    cur = base
    parts = relpath.parts
    for idx, part in enumerate(parts):
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink rejected inside target rootfs: {cur}")
        is_last = idx == len(parts) - 1
        if cur.exists():
            if is_last:
                if not cur.is_file():
                    raise ValueError(f"target path is not a regular file: {cur}")
            elif not cur.is_dir():
                raise ValueError(f"target parent component is not a directory: {cur}")
    return cur


def _validate_bash_syntax(path: Path) -> None:
    rc, _, err = _run_bounded(
        ["bash", "-n", str(path)],
        max_stdout=_MAX_STDERR_BYTES,
        max_stderr=_MAX_STDERR_BYTES,
        timeout=10.0,
    )
    if rc != 0:
        msg = err.decode("utf-8", errors="replace").strip()
        raise ValueError(f"bash syntax check failed for {path.name}: {msg or rc}")


def install_guest_files(
    tree_root: Path,
    *,
    helper_src: Path = DEFAULT_HELPER_SOURCE,
    agent_src: Path = DEFAULT_AGENT_SOURCE,
    init_src: Path = DEFAULT_INIT_SOURCE,
    chown_root: bool = False,
) -> dict[str, str]:
    """Preflight, install, and syntax/digest-verify the 3 guest hibernation files."""
    root = _require_canonical_no_symlink(tree_root, "rootfs tree")
    if not root.is_dir():
        raise ValueError("rootfs tree must be an existing directory")

    # Phase 1: Preflight guest /usr/bin/python3, init layout, ALL sources,
    # syntax, digests, and destination paths BEFORE creating any directories
    # or modifying any file on disk.
    _preflight_guest_python3(root)
    init_relpath = _resolve_init_relpath(root)
    specs = (
        (GUEST_HELPER_RELPATH, helper_src, 0o700, "python"),
        (GUEST_AGENT_RELPATH, agent_src, 0o755, "python"),
        (init_relpath, init_src, 0o755, "bash"),
    )

    prepared: list[tuple[str, Path, bytes, str, int, str]] = []
    for rel_str, src_path, mode, kind in specs:
        canonical_src, data, expected_sha = _read_trusted_file_bytes(
            src_path, rel_str, max_bytes=_MAX_HELPER_BYTES, allow_group_write=True
        )
        if kind == "python":
            ast.parse(data.decode("utf-8"), filename=str(canonical_src))
        else:
            _validate_bash_syntax(canonical_src)
        dest = _preflight_dest_path(root, Path(rel_str))
        prepared.append((rel_str, dest, data, expected_sha, mode, kind))

    # Phase 2: Atomic installation after all preflight checks passed.
    digests: dict[str, str] = {}
    for rel_str, dest, data, expected_sha, mode, kind in prepared:
        rel = Path(rel_str)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _preflight_dest_path(root, rel)
        tmp = dest.with_name(f".{dest.name}.{secrets.token_hex(6)}.new")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, mode)
        try:
            with os.fdopen(fd, "wb") as stream:
                fd = -1
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if chown_root:
                os.chown(tmp, 0, 0)
            os.chmod(tmp, mode)
            os.replace(tmp, dest)
        except Exception:
            if fd >= 0:
                os.close(fd)
            if tmp.exists():
                tmp.unlink()
            raise

        if kind == "python":
            ast.parse(dest.read_text(encoding="utf-8"), filename=str(dest))
        else:
            _validate_bash_syntax(dest)

        actual_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise RuntimeError(f"installed digest mismatch for {rel_str}")
        digests[rel_str] = actual_sha
    return digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate a pinned hibernation manifest JSON")
    gen.add_argument("--kernel", type=Path, required=True)
    gen.add_argument("--rootfs", type=Path, required=True)
    gen.add_argument("--firecracker", type=Path, required=True)
    gen.add_argument("--helper", type=Path, default=DEFAULT_HELPER_SOURCE)
    gen.add_argument("--firecracker-version", type=str, default=None)
    gen.add_argument("--agent-version", type=str, default=DEFAULT_AGENT_VERSION)
    gen.add_argument("--out", type=Path, default=None)
    gen_inspect = gen.add_mutually_exclusive_group()
    gen_inspect.add_argument(
        "--inspect-rootfs-helper",
        dest="inspect_rootfs_helper",
        action="store_true",
        default=True,
        help="inspect embedded ext4 rootfs helper via debugfs (default)",
    )
    gen_inspect.add_argument(
        "--skip-rootfs-helper-inspection",
        dest="inspect_rootfs_helper",
        action="store_false",
        help="skip ext4 debugfs inspection of embedded helper (offline fixtures only)",
    )

    ver = sub.add_parser("verify", help="verify a pinned hibernation manifest against artifacts")
    ver.add_argument("--manifest", type=Path, required=True)
    ver.add_argument("--kernel", type=Path, required=True)
    ver.add_argument("--rootfs", type=Path, required=True)
    ver.add_argument("--firecracker", type=Path, required=True)
    ver.add_argument("--helper", type=Path, default=None)
    ver_inspect = ver.add_mutually_exclusive_group()
    ver_inspect.add_argument(
        "--inspect-rootfs-helper",
        dest="inspect_rootfs_helper",
        action="store_true",
        default=True,
        help="inspect embedded ext4 rootfs helper via debugfs (default)",
    )
    ver_inspect.add_argument(
        "--skip-rootfs-helper-inspection",
        dest="inspect_rootfs_helper",
        action="store_false",
        help="skip ext4 debugfs inspection of embedded helper (offline fixtures only)",
    )

    inst = sub.add_parser(
        "install-guest", help="install reviewed guest hibernation files into a rootfs tree"
    )
    inst.add_argument("--tree", type=Path, required=True)
    inst.add_argument("--helper", type=Path, default=DEFAULT_HELPER_SOURCE)
    inst.add_argument("--agent", type=Path, default=DEFAULT_AGENT_SOURCE)
    inst.add_argument("--init", type=Path, default=DEFAULT_INIT_SOURCE)
    inst.add_argument("--chown-root", action="store_true")

    args = parser.parse_args(argv)
    if not getattr(args, "inspect_rootfs_helper", True):
        print("WARNING: offline fixture only, skipping rootfs helper inspection", file=sys.stderr)
    if args.command == "generate":
        fc_version = (
            args.firecracker_version
            if args.firecracker_version is not None
            else detect_firecracker_version(args.firecracker)
        )
        manifest = build_manifest(
            kernel=args.kernel,
            rootfs=args.rootfs,
            firecracker=args.firecracker,
            firecracker_version=fc_version,
            helper=args.helper,
            agent_version=args.agent_version,
            inspect_rootfs_helper_flag=args.inspect_rootfs_helper,
        )
        if args.out is not None:
            write_manifest(manifest, args.out)
        print(json.dumps(manifest_to_dict(manifest), indent=2, sort_keys=True))
        return 0

    if args.command == "verify":
        manifest_obj, errors = verify_manifest(
            manifest_path=args.manifest,
            kernel=args.kernel,
            rootfs=args.rootfs,
            firecracker=args.firecracker,
            helper=args.helper,
            inspect_rootfs_helper=args.inspect_rootfs_helper,
        )
        payload: dict[str, object] = {
            "ok": not errors,
            "errors": errors,
            "rootfs_helper_inspected": bool(args.inspect_rootfs_helper),
            "manifest": manifest_to_dict(manifest_obj)
            if manifest_obj is not None and manifest_obj.privileged_reseed_helper is not None
            else None,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if not errors else 1

    digests = install_guest_files(
        args.tree,
        helper_src=args.helper,
        agent_src=args.agent,
        init_src=args.init,
        chown_root=args.chown_root,
    )
    print(json.dumps({"ok": True, "installed": digests}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
