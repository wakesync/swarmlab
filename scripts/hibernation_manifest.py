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
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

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

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_CHUNK_BYTES = 1 << 20
_MAX_VERSION_BYTES = 4096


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


def sha256_trusted_file(path: Path, label: str, *, allow_group_write: bool = False) -> str:
    """Hash a regular, canonical, non-symlink file with strict ownership/mode checks."""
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
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            while chunk := stream.read(_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _validate_version_token(value: str, label: str) -> str:
    if not value or value != value.strip() or not value.isprintable():
        raise ValueError(f"hibernation manifest requires valid {label}")
    return value


def detect_firecracker_version(firecracker: Path) -> str:
    """Read the version token printed by ``firecracker --version``."""
    canonical = _require_canonical_no_symlink(firecracker, "firecracker")
    done = subprocess.run(
        [str(canonical), "--version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    first_line = done.stdout[:_MAX_VERSION_BYTES].splitlines()[0] if done.stdout else ""
    parts = first_line.split()
    if len(parts) < 2:
        raise ValueError("unable to parse firecracker --version output")
    return _validate_version_token(parts[1], "firecracker_version")


def build_manifest(
    *,
    kernel: Path,
    rootfs: Path,
    firecracker: Path,
    firecracker_version: str,
    helper: Path = DEFAULT_HELPER_SOURCE,
    agent_version: str = DEFAULT_AGENT_VERSION,
) -> Manifest:
    """Compute a pinned ``Manifest`` from canonical host artifacts and guest helper."""
    fc_ver = _validate_version_token(firecracker_version, "firecracker_version")
    ag_ver = _validate_version_token(agent_version, "agent_version")
    return Manifest(
        kernel=sha256_trusted_file(kernel, "kernel"),
        rootfs=sha256_trusted_file(rootfs, "rootfs"),
        firecracker=sha256_trusted_file(firecracker, "firecracker"),
        firecracker_version=fc_ver,
        agent_version=ag_ver,
        privileged_reseed_helper=sha256_trusted_file(
            helper, "privileged_reseed_helper", allow_group_write=True
        ),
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


def extract_rootfs_helper_sha256(rootfs: Path) -> str:
    """Hash ``/usr/local/sbin/swarm-hibernation-helper`` inside an ext4 image via debugfs."""
    debugfs = shutil.which("debugfs")
    if debugfs is None:
        raise RuntimeError("debugfs (e2fsprogs) is required to inspect ext4 rootfs")
    canonical = _require_canonical_no_symlink(rootfs, "rootfs")
    done = subprocess.run(
        [debugfs, "-R", f"cat /{GUEST_HELPER_RELPATH}", str(canonical)],
        capture_output=True,
        timeout=30,
        check=True,
    )
    if not done.stdout:
        raise ValueError(f"/{GUEST_HELPER_RELPATH} missing or empty inside rootfs")
    return hashlib.sha256(done.stdout).hexdigest()


def verify_manifest(
    *,
    manifest_path: Path,
    kernel: Path,
    rootfs: Path,
    firecracker: Path,
    helper: Path | None = None,
    inspect_rootfs_helper: bool = False,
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

    checks: list[tuple[str, Path, str | None, bool]] = [
        ("kernel", kernel, manifest.kernel, False),
        ("rootfs", rootfs, manifest.rootfs, False),
        ("firecracker", firecracker, manifest.firecracker, False),
    ]
    if helper is not None:
        checks.append(("privileged_reseed_helper", helper, manifest.privileged_reseed_helper, True))

    for label, artifact_path, expected, allow_group_write in checks:
        try:
            actual = sha256_trusted_file(artifact_path, label, allow_group_write=allow_group_write)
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


def _ensure_no_symlink_components(base: Path, relpath: Path) -> Path:
    cur = base
    for part in relpath.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink rejected inside target rootfs: {cur}")
    return cur


def install_guest_files(
    tree_root: Path,
    *,
    helper_src: Path = DEFAULT_HELPER_SOURCE,
    agent_src: Path = DEFAULT_AGENT_SOURCE,
    init_src: Path = DEFAULT_INIT_SOURCE,
    chown_root: bool = False,
) -> dict[str, str]:
    """Install and syntax/digest-verify the 3 guest hibernation files into a rootfs tree."""
    root = _require_canonical_no_symlink(tree_root, "rootfs tree")
    if not root.is_dir():
        raise ValueError("rootfs tree must be an existing directory")

    specs = (
        (GUEST_HELPER_RELPATH, helper_src, 0o700, "python"),
        (GUEST_AGENT_RELPATH, agent_src, 0o755, "python"),
        (GUEST_INIT_RELPATH, init_src, 0o755, "bash"),
    )
    digests: dict[str, str] = {}
    for rel_str, src_path, mode, kind in specs:
        expected_sha = sha256_trusted_file(src_path, rel_str, allow_group_write=True)
        data = src_path.read_bytes()
        rel = Path(rel_str)
        dest = _ensure_no_symlink_components(root, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _ensure_no_symlink_components(root, rel.parent)
        tmp = dest.with_name(f".{dest.name}.{secrets.token_hex(6)}.new")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, mode)
        try:
            with os.fdopen(fd, "wb") as stream:
                fd = -1
                stream.write(data)
                stream.flush()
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
            subprocess.run(["bash", "-n", str(dest)], check=True, timeout=10)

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

    ver = sub.add_parser("verify", help="verify a pinned hibernation manifest against artifacts")
    ver.add_argument("--manifest", type=Path, required=True)
    ver.add_argument("--kernel", type=Path, required=True)
    ver.add_argument("--rootfs", type=Path, required=True)
    ver.add_argument("--firecracker", type=Path, required=True)
    ver.add_argument("--helper", type=Path, default=None)
    ver.add_argument("--inspect-rootfs-helper", action="store_true")

    inst = sub.add_parser(
        "install-guest", help="install reviewed guest hibernation files into a rootfs tree"
    )
    inst.add_argument("--tree", type=Path, required=True)
    inst.add_argument("--helper", type=Path, default=DEFAULT_HELPER_SOURCE)
    inst.add_argument("--agent", type=Path, default=DEFAULT_AGENT_SOURCE)
    inst.add_argument("--init", type=Path, default=DEFAULT_INIT_SOURCE)
    inst.add_argument("--chown-root", action="store_true")

    args = parser.parse_args(argv)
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
