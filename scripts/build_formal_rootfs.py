#!/usr/bin/env python3
"""Build the locked, offline Firecracker formal-verification rootfs (v1).

    python3 -B scripts/build_formal_rootfs.py --check
    python3 -B scripts/build_formal_rootfs.py --dry-run
    python3 -B scripts/build_formal_rootfs.py --plan-json
    python3 -B scripts/build_formal_rootfs.py --verify-manifest path/to/manifest.json
    python3 -B scripts/build_formal_rootfs.py --fetch-pinned --out .build/formal-rootfs
    python3 -B scripts/build_formal_rootfs.py --source-from-host --out .build/formal-rootfs

Packages pinned offline Dafny + Z3 + Lean 4 (v4.14.0) + Lake + Python 3 into
``swarmlab-formal-rootfs-v1.ext4`` with zero runtime network dependencies inside
the Firecracker guest. ``--dry-run`` and ``--plan-json`` emit the deterministic
toolchain version and SHA-256 lock manifest without Docker, root, or loop mounts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, cast

ROOT = Path(__file__).resolve().parents[1]
RECIPE = Path("scripts/formal_rootfs")
LOCK_RELPATH = RECIPE / "toolchain_lock.json"
IMAGE = "swarmlab-formal-rootfs-v1.ext4"
PACKAGES = "debian-packages.txt"

SCHEMA = "swarmlab.formal-rootfs/v1"
PLAN_SCHEMA = "swarmlab.formal-rootfs-plan/v1"
LOCK_SCHEMA = "swarmlab.formal-rootfs-lock/v1"

EXPECTED_LEAN_TOOLCHAIN = "leanprover/lean4:v4.14.0"
EXPECTED_LEAN_VERSION = "v4.14.0"
REQUIRED_PYTHON_PACKAGES = ("pydantic", "pyyaml")
ARCHIVE_TOOLCHAINS = ("dafny", "z3", "lean4")

INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "scripts/build_formal_rootfs.py",
    "scripts/ticket_rootfs/swarm_vsock_agent.py",
    *(
        f"{RECIPE}/{name}"
        for name in (
            "Dockerfile",
            "formal_selfcheck.py",
            "guest.env",
            "swarm-guest-init",
            "toolchain_lock.json",
        )
    ),
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SNAPSHOT_RE = re.compile(r"//snapshot\.debian\.org/archive/[a-z-]+/(\d{8}T\d{6}Z)$")


class FormalRootfsError(ValueError):
    """Raised when formal rootfs pins, archives, host toolchains, or manifests fail validation."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def input_digests(root: Path) -> dict[str, str]:
    return {name: sha256_file(root / name) for name in INPUTS}


def recipe_key(digests: Mapping[str, str]) -> str:
    payload = json.dumps([SCHEMA, dict(digests)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        raw = path.read_text(encoding="utf-8")
        parsed: object = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise FormalRootfsError(f"cannot read {label} ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise FormalRootfsError(f"{label} must be a JSON object")
    return cast(dict[str, object], parsed)


def load_toolchain_lock(root: Path) -> dict[str, object]:
    """Load and strictly validate ``scripts/formal_rootfs/toolchain_lock.json``."""
    lock = _load_json_object(root / LOCK_RELPATH, "toolchain_lock.json")
    if lock.get("schema") != LOCK_SCHEMA:
        raise FormalRootfsError(
            f"toolchain_lock.json schema mismatch: {lock.get('schema')!r} != {LOCK_SCHEMA!r}"
        )
    if lock.get("image_name") != IMAGE:
        raise FormalRootfsError(
            f"toolchain_lock.json image_name mismatch: {lock.get('image_name')!r} != {IMAGE!r}"
        )
    epoch = lock.get("source_date_epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise FormalRootfsError("toolchain_lock.json source_date_epoch must be a positive int")
    base_image = lock.get("base_image")
    if not isinstance(base_image, str) or "@sha256:" not in base_image:
        raise FormalRootfsError("toolchain_lock.json base_image must be pinned by sha256 digest")
    _, _, base_digest = base_image.partition("@")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", base_digest):
        raise FormalRootfsError("toolchain_lock.json base_image digest is invalid")
    snapshot = lock.get("debian_snapshot")
    if not isinstance(snapshot, str) or not re.fullmatch(r"\d{8}T\d{6}Z", snapshot):
        raise FormalRootfsError("toolchain_lock.json debian_snapshot must be YYYYMMDDTHHMMSSZ")

    toolchains_obj = lock.get("toolchains")
    if not isinstance(toolchains_obj, dict):
        raise FormalRootfsError("toolchain_lock.json missing toolchains mapping")
    toolchains = cast(dict[str, object], toolchains_obj)

    for name in ARCHIVE_TOOLCHAINS:
        entry_obj = toolchains.get(name)
        if not isinstance(entry_obj, dict):
            raise FormalRootfsError(f"toolchain_lock.json missing toolchain entry: {name}")
        entry = cast(dict[str, object], entry_obj)
        sha = entry.get("sha256")
        url = entry.get("url")
        archive_name = entry.get("archive_name")
        size = entry.get("size_bytes")
        version = entry.get("version")
        if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
            raise FormalRootfsError(f"toolchain_lock.json {name}.sha256 must be 64-char hex")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise FormalRootfsError(f"toolchain_lock.json {name}.url must be https://")
        if not isinstance(archive_name, str) or not archive_name or "/" in archive_name:
            raise FormalRootfsError(f"toolchain_lock.json {name}.archive_name is invalid")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise FormalRootfsError(f"toolchain_lock.json {name}.size_bytes must be positive int")
        if not isinstance(version, str) or not version:
            raise FormalRootfsError(f"toolchain_lock.json {name}.version must be non-empty")

    lean4 = cast(dict[str, object], toolchains["lean4"])
    if lean4.get("version") != EXPECTED_LEAN_VERSION:
        raise FormalRootfsError(
            f"toolchain_lock.json lean4.version must be {EXPECTED_LEAN_VERSION!r}, "
            f"got {lean4.get('version')!r}"
        )
    if lean4.get("toolchain") != EXPECTED_LEAN_TOOLCHAIN:
        raise FormalRootfsError(
            f"toolchain_lock.json lean4.toolchain must be {EXPECTED_LEAN_TOOLCHAIN!r}, "
            f"got {lean4.get('toolchain')!r}"
        )

    py_obj = toolchains.get("python3")
    if not isinstance(py_obj, dict):
        raise FormalRootfsError("toolchain_lock.json missing toolchain entry: python3")
    py = cast(dict[str, object], py_obj)
    uv_sha = py.get("uv_sha256")
    if not isinstance(uv_sha, str) or not _HEX64_RE.fullmatch(uv_sha):
        raise FormalRootfsError("toolchain_lock.json python3.uv_sha256 must be 64-char hex")
    return lock


def base_images(dockerfile: str) -> dict[str, str]:
    """External base images by reference, each with its digest (empty when unpinned)."""
    images: dict[str, str] = {}
    stages = {"scratch"}
    has_source_arg = bool(re.search(r"(?m)^\s*ARG\s+SOURCE_STAGE=fetch\s*$", dockerfile))
    pattern = r"(?mi)^\s*FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$"
    for match in re.finditer(pattern, dockerfile):
        ref = match[1]
        alias = match[2]
        if (
            ref == "source-${SOURCE_STAGE}"
            and has_source_arg
            and {"source-fetch", "source-staged"} <= stages
        ):
            if alias:
                stages.add(alias)
            continue
        name, _, digest = ref.partition("@")
        if name not in stages:
            images[name] = digest
        if alias:
            stages.add(alias)
    return images


def dockerfile_add_pins(dockerfile: str) -> dict[str, str]:
    """Extract ``url -> sha256`` from every ``ADD --checksum=sha256:...`` line."""
    flat = re.sub(r"\\\n\s*", " ", dockerfile)
    pins: dict[str, str] = {}
    pattern = re.compile(
        r"^\s*ADD\s+--checksum=sha256:([0-9a-f]{64})\s+(https://\S+)\s+\S+\s*$",
        re.IGNORECASE,
    )
    for line in flat.splitlines():
        match = pattern.match(line)
        if match:
            pins[match[2]] = match[1]
    return pins


def _python_packages(root: Path) -> dict[str, str]:
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    packages = cast(list[dict[str, object]], lock["package"])
    return {str(pkg["name"]): str(pkg["version"]) for pkg in packages if "version" in pkg}


def check_recipe(root: Path) -> list[str]:
    """Report every unpinned download, drift, or missing input."""
    missing = [name for name in INPUTS if not (root / name).is_file()]
    if missing:
        return [f"missing input: {name}" for name in missing]

    problems: list[str] = []
    try:
        lock = load_toolchain_lock(root)
    except FormalRootfsError as exc:
        return [str(exc)]

    dockerfile = (root / RECIPE / "Dockerfile").read_text(encoding="utf-8")
    images = base_images(dockerfile)
    if not images:
        problems.append("Dockerfile: no base image")
    problems += [
        f"Dockerfile: base image {name} is not pinned by digest"
        for name, digest in images.items()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ]

    lock_base_name, _, lock_base_digest = str(lock["base_image"]).partition("@")
    if images.get(lock_base_name) != lock_base_digest:
        problems.append(
            f"Dockerfile: base image mismatch with toolchain_lock.json ({lock['base_image']})"
        )

    epoch = cast(int, lock["source_date_epoch"])
    if f"SOURCE_DATE_EPOCH={epoch}" not in dockerfile:
        problems.append(
            f"Dockerfile: SOURCE_DATE_EPOCH does not match toolchain_lock.json ({epoch})"
        )
    if f"/out/{IMAGE}" not in dockerfile:
        problems.append(f"Dockerfile: missing expected output image /out/{IMAGE}")

    flat = re.sub(r"\\\n\s*", " ", dockerfile)

    if not re.search(
        r"^\s*RUN\s+--network=none\s+[^\n#]*\bformal-selfcheck\s+--allow-host\s*$",
        flat,
        re.MULTILINE,
    ):
        problems.append("Dockerfile: missing offline formal-selfcheck RUN --network=none")
    for line in flat.splitlines():
        if re.match(r"^\s*add\s", line, re.IGNORECASE) and not re.search(
            r"\s--checksum=sha256:[0-9a-f]{64}\s", line
        ):
            problems.append("Dockerfile: ADD without a sha256 checksum")
        if re.search(r"\b(?:curl|wget|git\s+clone|urllib|requests\.get)\b", line, re.I):
            problems.append("Dockerfile: unchecked download")
        if "pip install" in line and "--require-hashes" not in line:
            problems.append("Dockerfile: pip install without --require-hashes")
        if "uv sync" in line and "--locked" not in line:
            problems.append("Dockerfile: uv sync without --locked")
        if re.search(r"npm (?:install|i)\b", line):
            problems.append("Dockerfile: use npm ci, not npm install")

    expected_snapshot = str(lock["debian_snapshot"])
    apt_urls = re.findall(r"\bdeb(?:-src)?\s+(?:\[[^\]]*\]\s*)?([a-z][a-z0-9+.-]*:\S+)", flat)
    if not apt_urls:
        problems.append("Dockerfile: no Debian snapshot sources found")
    for url in apt_urls:
        snap_match = _SNAPSHOT_RE.search(url)
        if not snap_match:
            problems.append("Dockerfile: Debian archive is not a dated snapshot")
        elif snap_match[1] != expected_snapshot:
            problems.append(
                f"Dockerfile: Debian snapshot {snap_match[1]} != lock {expected_snapshot}"
            )

    add_pins = dockerfile_add_pins(dockerfile)
    toolchains = cast(dict[str, dict[str, object]], lock["toolchains"])
    for name in ARCHIVE_TOOLCHAINS:
        entry = toolchains[name]
        url = str(entry["url"])
        expected_sha = str(entry["sha256"])
        actual_sha = add_pins.get(url)
        if actual_sha is None:
            problems.append(f"Dockerfile: missing pinned ADD for {name} ({url})")
        elif actual_sha != expected_sha:
            problems.append(f"Dockerfile: {name} sha256 mismatch ({actual_sha} != {expected_sha})")

    py_lock = toolchains["python3"]
    uv_pin = f"uv=={py_lock['uv_version']} --hash=sha256:{py_lock['uv_sha256']}"
    if uv_pin not in dockerfile:
        problems.append(f"Dockerfile: missing pinned uv requirement ({uv_pin})")

    lean_pack_lock_path = root / "problems" / "lean4-proof-mini" / "lock.json"
    if lean_pack_lock_path.is_file():
        lean_pack_lock = _load_json_object(lean_pack_lock_path, "lean4-proof-mini/lock.json")
        if lean_pack_lock.get("lean_toolchain") != toolchains["lean4"]["toolchain"]:
            problems.append(
                "toolchain_lock.json lean4.toolchain drifts from problems/lean4-proof-mini/lock.json"
            )

    guest_env_lines = (root / RECIPE / "guest.env").read_text(encoding="utf-8").splitlines()
    guest_env = dict(line.split("=", 1) for line in guest_env_lines if "=" in line)
    for key, required_val in (
        ("UV_OFFLINE", "1"),
        ("ELAN_HOME", "/nonexistent"),
        ("LEAN_TOOLCHAIN", EXPECTED_LEAN_TOOLCHAIN),
        ("DOTNET_SYSTEM_GLOBALIZATION_INVARIANT", "1"),
        ("DOTNET_CLI_TELEMETRY_OPTOUT", "1"),
    ):
        if guest_env.get(key) != required_val:
            problems.append(f"guest.env: expected {key}={required_val}")

    locked = _python_packages(root)
    problems += [
        f"uv.lock: missing {name}" for name in REQUIRED_PYTHON_PACKAGES if not locked.get(name)
    ]
    return problems


def verify_archive_sha256(
    path: Path, expected_sha256: str, expected_size: int | None = None
) -> str:
    """Fail-closed SHA-256 and byte-size check for a staged or fetched archive."""
    if not _HEX64_RE.fullmatch(expected_sha256):
        raise FormalRootfsError(f"invalid expected sha256: {expected_sha256!r}")
    if not path.is_file():
        raise FormalRootfsError(f"archive missing: {path}")
    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise FormalRootfsError(
            f"archive size mismatch for {path.name}: got {actual_size}, expected {expected_size}"
        )
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256:
        raise FormalRootfsError(
            f"archive SHA-256 mismatch for {path.name}: got {actual_sha}, expected {expected_sha256}"
        )
    return actual_sha


def _default_url_opener(url: str) -> BinaryIO:
    request = urllib.request.Request(url, headers={"User-Agent": "swarmlab-formal-rootfs/1"})
    return cast(BinaryIO, urllib.request.urlopen(request, timeout=300))


def fetch_pinned_archives(
    lock: Mapping[str, object],
    dest_dir: Path,
    *,
    opener: Callable[[str], BinaryIO] | None = None,
) -> dict[str, Path]:
    """Download (or reuse cached) pinned archives and verify SHA-256 + size fail-closed."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    open_url = _default_url_opener if opener is None else opener
    toolchains = cast(dict[str, dict[str, object]], lock["toolchains"])
    fetched: dict[str, Path] = {}

    for name in ARCHIVE_TOOLCHAINS:
        entry = toolchains[name]
        archive_name = str(entry["archive_name"])
        url = str(entry["url"])
        expected_sha = str(entry["sha256"])
        expected_size = cast(int, entry["size_bytes"])
        target = dest_dir / archive_name

        if target.is_file():
            verify_archive_sha256(target, expected_sha, expected_size)
            fetched[name] = target
            continue

        part = dest_dir / f".{archive_name}.part.{os.getpid()}"
        try:
            hasher = hashlib.sha256()
            written = 0
            with open_url(url) as stream, part.open("wb") as out:
                while chunk := stream.read(1024 * 1024):
                    hasher.update(chunk)
                    out.write(chunk)
                    written += len(chunk)
            actual_sha = hasher.hexdigest()
            if written != expected_size:
                raise FormalRootfsError(
                    f"fetched {archive_name} size mismatch: got {written}, expected {expected_size}"
                )
            if actual_sha != expected_sha:
                raise FormalRootfsError(
                    f"fetched {archive_name} SHA-256 mismatch: got {actual_sha}, expected {expected_sha}"
                )
            part.chmod(0o644)
            part.replace(target)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        fetched[name] = target

    return fetched


def _run_version(
    binary: Path,
    *,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
) -> str:
    cmd = (str(binary), "--version")
    if runner is not None:
        done = runner(cmd)
    else:
        done = subprocess.run(
            list(cmd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={
                "PATH": os.environ.get("PATH", os.defpath),
                "HOME": os.environ.get("HOME", "/tmp"),
                "TMPDIR": "/tmp",
                "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
                "DOTNET_NOLOGO": "1",
                "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT": "1",
                "ELAN_HOME": "/nonexistent",
            },
        )
    output = (done.stdout + "\n" + done.stderr).strip()
    if done.returncode != 0:
        raise FormalRootfsError(f"{binary} --version failed (rc={done.returncode}): {output[:240]}")
    return output


def _discover_host_dafny_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve(strict=True)
    found = shutil.which("dafny")
    if not found:
        raise FormalRootfsError("cannot locate host dafny binary; pass --host-dafny-dir")
    return Path(found).resolve(strict=True).parent


def _discover_host_z3_bin(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve(strict=True)
    found = shutil.which("z3")
    if not found:
        raise FormalRootfsError("cannot locate host z3 binary; pass --host-z3-bin")
    return Path(found).resolve(strict=True)


def _discover_host_lean_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve(strict=True)
    elan_dir = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.14.0"
    if (elan_dir / "bin" / "lean").is_file() and (elan_dir / "bin" / "lake").is_file():
        return elan_dir.resolve(strict=True)
    found = shutil.which("lean")
    if not found:
        raise FormalRootfsError("cannot locate host Lean v4.14.0 toolchain; pass --host-lean-dir")
    candidate = Path(found).resolve(strict=True).parents[1]
    if not (candidate / "bin" / "lake").is_file():
        raise FormalRootfsError(
            "resolved host lean is not a full Lean v4.14.0 toolchain directory; pass --host-lean-dir"
        )
    return candidate


def resolve_host_toolchains(
    lock: Mapping[str, object],
    *,
    host_dafny_dir: Path | None = None,
    host_z3_bin: Path | None = None,
    host_lean_dir: Path | None = None,
    host_sha256_lock: Path | None = None,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, dict[str, object]]:
    """Locate host Dafny, Z3, and Lean 4.14.0 toolchains and validate pinned versions and SHAs."""
    toolchains = cast(dict[str, dict[str, object]], lock["toolchains"])
    try:
        dafny_dir = _discover_host_dafny_dir(host_dafny_dir)
        z3_bin = _discover_host_z3_bin(host_z3_bin)
        lean_dir = _discover_host_lean_dir(host_lean_dir)
    except OSError as exc:
        raise FormalRootfsError(f"host toolchain path invalid: {exc}") from exc

    dafny_bin = dafny_dir / "dafny"
    lean_bin = lean_dir / "bin" / "lean"
    lake_bin = lean_dir / "bin" / "lake"
    for label, path in (
        ("dafny", dafny_bin),
        ("z3", z3_bin),
        ("lean", lean_bin),
        ("lake", lake_bin),
    ):
        if not path.is_file():
            raise FormalRootfsError(f"host {label} binary not found at {path}")

    digests = {
        "dafny": sha256_file(dafny_bin),
        "z3": sha256_file(z3_bin),
        "lean": sha256_file(lean_bin),
        "lake": sha256_file(lake_bin),
    }

    if host_sha256_lock is not None:
        expected_lock = _load_json_object(host_sha256_lock, "host_sha256_lock")
        for key, actual_sha in digests.items():
            expected_sha = expected_lock.get(key)
            if not isinstance(expected_sha, str) or not _HEX64_RE.fullmatch(expected_sha):
                raise FormalRootfsError(
                    f"host_sha256_lock missing valid 64-char sha256 for {key!r}"
                )
            if actual_sha != expected_sha:
                raise FormalRootfsError(
                    f"host binary SHA-256 mismatch for {key}: got {actual_sha}, expected {expected_sha}"
                )

    dafny_ver = _run_version(dafny_bin, runner=runner)
    z3_ver = _run_version(z3_bin, runner=runner)
    lean_ver = _run_version(lean_bin, runner=runner)
    lake_ver = _run_version(lake_bin, runner=runner)

    if str(toolchains["dafny"]["version_prefix"]) not in dafny_ver:
        raise FormalRootfsError(
            f"host dafny version mismatch: expected {toolchains['dafny']['version_prefix']!r}, "
            f"got {dafny_ver!r}"
        )
    if str(toolchains["z3"]["version_prefix"]) not in z3_ver:
        raise FormalRootfsError(
            f"host z3 version mismatch: expected {toolchains['z3']['version_prefix']!r}, "
            f"got {z3_ver!r}"
        )
    if str(toolchains["lean4"]["version_prefix"]) not in lean_ver:
        raise FormalRootfsError(
            f"host lean version mismatch: expected {toolchains['lean4']['version_prefix']!r}, "
            f"got {lean_ver!r}"
        )
    if str(toolchains["lean4"]["lake_version_substring"]) not in lake_ver:
        raise FormalRootfsError(
            f"host lake version mismatch: expected {toolchains['lean4']['lake_version_substring']!r}, "
            f"got {lake_ver!r}"
        )

    return {
        "dafny": {
            "source_dir": str(dafny_dir),
            "binary_sha256": digests["dafny"],
            "version_output": dafny_ver.splitlines()[0],
        },
        "z3": {
            "source_bin": str(z3_bin),
            "binary_sha256": digests["z3"],
            "version_output": z3_ver.splitlines()[0],
        },
        "lean4": {
            "source_dir": str(lean_dir),
            "lean_binary_sha256": digests["lean"],
            "lake_binary_sha256": digests["lake"],
            "version_output": lean_ver.splitlines()[0],
            "lake_version_output": lake_ver.splitlines()[0],
        },
    }


def _write_deterministic_tar(
    source_root: Path,
    dest_tar: Path,
    *,
    source_date_epoch: int,
    prefix: str = "",
) -> str:
    """Create a deterministic tar archive with sorted entries, normalized owner, and fixed mtime."""

    def _normalize(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = 0
        info.gid = 0
        info.uname = "root"
        info.gname = "root"
        info.mtime = source_date_epoch
        return info

    entries: list[Path] = []
    if source_root.is_file():
        entries = [source_root]
    else:
        for current, dirs, files in os.walk(source_root, followlinks=False):
            dirs.sort()
            files.sort()
            cur_path = Path(current)
            for name in dirs:
                entries.append(cur_path / name)
            for name in files:
                entries.append(cur_path / name)

    with tarfile.open(dest_tar, "w", format=tarfile.GNU_FORMAT) as archive:
        for item in entries:
            if source_root.is_file():
                arcname = f"{prefix}/{item.name}" if prefix else item.name
            else:
                rel = item.relative_to(source_root).as_posix()
                arcname = f"{prefix}/{rel}" if prefix else rel
            archive.add(item, arcname=arcname, recursive=False, filter=_normalize)

    dest_tar.chmod(0o644)
    return sha256_file(dest_tar)


def package_host_toolchains(
    resolved: Mapping[str, Mapping[str, object]],
    staged_dir: Path,
    *,
    source_date_epoch: int,
) -> dict[str, str]:
    """Package validated host toolchains into deterministic tarballs for Docker staging."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    return {
        "dafny.tar": _write_deterministic_tar(
            Path(str(resolved["dafny"]["source_dir"])),
            staged_dir / "dafny.tar",
            source_date_epoch=source_date_epoch,
        ),
        "z3.tar": _write_deterministic_tar(
            Path(str(resolved["z3"]["source_bin"])),
            staged_dir / "z3.tar",
            source_date_epoch=source_date_epoch,
            prefix="bin",
        ),
        "lean4.tar": _write_deterministic_tar(
            Path(str(resolved["lean4"]["source_dir"])),
            staged_dir / "lean4.tar",
            source_date_epoch=source_date_epoch,
        ),
    }


def build_plan(
    root: Path,
    *,
    source_mode: str = "fetch-pinned",
    host_resolved: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Build the deterministic dry-run / plan-json lock manifest without Docker or root."""
    if problems := check_recipe(root):
        raise FormalRootfsError("; ".join(problems))
    lock = load_toolchain_lock(root)
    digests = input_digests(root)
    locked_py = _python_packages(root)
    dockerfile = (root / RECIPE / "Dockerfile").read_text(encoding="utf-8")
    plan: dict[str, object] = {
        "schema": PLAN_SCHEMA,
        "image_name": IMAGE,
        "source_mode": source_mode,
        "network_policy": "offline-sealed",
        "source_date_epoch": lock["source_date_epoch"],
        "debian_snapshot": lock["debian_snapshot"],
        "recipe_key": recipe_key(digests),
        "inputs": digests,
        "base_images": base_images(dockerfile),
        "toolchains": lock["toolchains"],
        "python_packages": {name: locked_py[name] for name in REQUIRED_PYTHON_PACKAGES},
        "guest_selfcheck": "/usr/local/bin/formal-selfcheck",
    }
    if host_resolved is not None:
        plan["host_toolchains"] = {
            k: {key: value for key, value in v.items() if not key.startswith("source_")}
            for k, v in host_resolved.items()
        }
    return plan


def build_manifest(
    root: Path,
    image: Path,
    packages: Path,
    *,
    source_mode: str,
    staged_digests: Mapping[str, str] | None = None,
    host_resolved: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Build the final published rootfs manifest over built ext4 and package list artifacts."""
    plan = build_plan(root, source_mode=source_mode, host_resolved=host_resolved)
    result: dict[str, object] = {
        **plan,
        "schema": SCHEMA,
        "artifacts": {
            path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in (image, packages)
        },
    }
    if staged_digests is None and source_mode == "fetch-pinned":
        staged_digests = pinned_archives(plan)
    if staged_digests is not None:
        result["staged_archives"] = dict(staged_digests)
    return result


def pinned_archives(plan: Mapping[str, object]) -> dict[str, str]:
    tools = cast(dict[str, dict[str, str]], plan["toolchains"])
    return {
        "dafny.zip": tools["dafny"]["sha256"],
        "z3.zip": tools["z3"]["sha256"],
        "lean4.tar.zst": tools["lean4"]["sha256"],
    }


def _verify_host(data: Mapping[str, object], lock_path: Path | None) -> list[str]:
    fields = {
        "dafny": {"binary_sha256": "dafny", "version_output": ""},
        "z3": {"binary_sha256": "z3", "version_output": ""},
        "lean4": {
            "lean_binary_sha256": "lean",
            "lake_binary_sha256": "lake",
            "version_output": "",
            "lake_version_output": "",
        },
    }
    host = data.get("host_toolchains")
    if not isinstance(host, dict) or set(cast(dict[str, object], host)) != set(fields):
        return ["invalid host_toolchains"]
    digests: dict[str, object] = {}
    for tool, keys in fields.items():
        entry = cast(dict[str, object], host)[tool]
        if not isinstance(entry, dict) or set(cast(dict[str, object], entry)) != set(keys):
            return [f"invalid host_toolchains.{tool}"]
        for field, name in keys.items():
            value = cast(dict[str, object], entry)[field]
            if not isinstance(value, str) or not value.strip():
                return [f"invalid host_toolchains.{tool}.{field}"]
            if name:
                digests[name] = value
    if data.get("schema") == SCHEMA:
        staged = data.get("staged_archives")
        if not isinstance(staged, dict) or set(cast(dict[str, object], staged)) != {
            "dafny.tar",
            "lean4.tar",
            "z3.tar",
        }:
            return ["invalid staged_archives"]
        digests.update(cast(dict[str, object], staged))
    try:
        trusted = _load_json_object(lock_path, "host SHA lock") if lock_path else digests
    except FormalRootfsError as exc:
        return [str(exc)]
    return [
        f"invalid or mismatched host SHA-256: {name}"
        for name, sha in digests.items()
        if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha) or trusted.get(name) != sha
    ]


def verify_manifest_data(
    root: Path,
    manifest_data: Mapping[str, object],
    *,
    artifacts_dir: Path | None = None,
    require_artifacts: bool = False,
    host_sha256_lock: Path | None = None,
) -> list[str]:
    """Fail-closed verification of a manifest or plan JSON against pinned repo state."""
    problems = check_recipe(root)
    if problems:
        return problems

    expected_plan = build_plan(
        root, source_mode=str(manifest_data.get("source_mode", "fetch-pinned"))
    )
    schema = manifest_data.get("schema")
    if manifest_data.get("source_mode") not in ("source-from-host", "fetch-pinned"):
        problems.append("unknown source_mode")
    if manifest_data.get("guest_selfcheck") != expected_plan["guest_selfcheck"]:
        problems.append("guest_selfcheck mismatch")
    keys = set(expected_plan)
    if manifest_data.get("source_mode") == "source-from-host":
        keys.add("host_toolchains")
        problems.extend(_verify_host(manifest_data, host_sha256_lock))
    elif host_sha256_lock is not None:
        problems.append("host SHA lock requires source-from-host")
    if schema == SCHEMA:
        keys.update(("artifacts", "staged_archives"))
        if manifest_data.get("source_mode") == "fetch-pinned" and manifest_data.get(
            "staged_archives"
        ) != pinned_archives(expected_plan):
            problems.append("staged archive SHA-256 mismatch")
    if set(manifest_data) != keys:
        problems.append("unexpected or missing manifest keys")
    if require_artifacts and artifacts_dir is None:
        problems.append("artifact verification requires artifacts_dir")
    if schema not in (SCHEMA, PLAN_SCHEMA):
        problems.append(f"unexpected manifest schema: {schema!r}")
    if manifest_data.get("image_name") != IMAGE:
        problems.append(f"image_name mismatch: {manifest_data.get('image_name')!r} != {IMAGE!r}")
    if manifest_data.get("network_policy") != "offline-sealed":
        problems.append(
            f"network_policy must be 'offline-sealed', got {manifest_data.get('network_policy')!r}"
        )
    if manifest_data.get("source_date_epoch") != expected_plan["source_date_epoch"]:
        problems.append("source_date_epoch mismatch")
    if manifest_data.get("debian_snapshot") != expected_plan["debian_snapshot"]:
        problems.append("debian_snapshot mismatch")
    if manifest_data.get("recipe_key") != expected_plan["recipe_key"]:
        problems.append(
            f"recipe_key mismatch: {manifest_data.get('recipe_key')!r} != {expected_plan['recipe_key']!r}"
        )
    if manifest_data.get("inputs") != expected_plan["inputs"]:
        problems.append("inputs digest map mismatch")
    if manifest_data.get("base_images") != expected_plan["base_images"]:
        problems.append("base_images digest map mismatch")
    if manifest_data.get("toolchains") != expected_plan["toolchains"]:
        problems.append("toolchains version/SHA lock mismatch")
    if manifest_data.get("python_packages") != expected_plan["python_packages"]:
        problems.append("python_packages mismatch")

    if schema == SCHEMA or require_artifacts:
        artifacts_obj = manifest_data.get("artifacts")
        if not isinstance(artifacts_obj, dict):
            problems.append("manifest missing artifacts mapping")
            return problems
        artifacts = cast(dict[str, object], artifacts_obj)
        if set(artifacts) != {IMAGE, PACKAGES}:
            problems.append("unexpected artifact entries")
        for name in (IMAGE, PACKAGES):
            entry_obj = artifacts.get(name)
            if not isinstance(entry_obj, dict):
                problems.append(f"manifest missing artifact entry: {name}")
                continue
            entry = cast(dict[str, object], entry_obj)
            if set(entry) != {"sha256", "size_bytes"}:
                problems.append(f"unexpected artifact fields: {name}")
            sha = entry.get("sha256")
            size = entry.get("size_bytes")
            if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
                problems.append(f"manifest artifact {name} has invalid sha256")
                continue
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                problems.append(f"manifest artifact {name} has invalid size_bytes")
                continue
            if artifacts_dir is not None:
                art_path = artifacts_dir / name
                if art_path.is_file() and not art_path.is_symlink():
                    try:
                        verify_archive_sha256(art_path, sha, size)
                    except FormalRootfsError as exc:
                        problems.append(str(exc))
                elif require_artifacts:
                    problems.append(f"missing artifact file: {art_path}")

        if artifacts_dir is not None:
            sums_path = artifacts_dir / "SHA256SUMS"
            if not sums_path.is_file() or sums_path.is_symlink():
                return [*problems, "missing SHA256SUMS"]
            try:
                lines = sums_path.read_text(encoding="utf-8").splitlines()
                published = artifacts_dir / "manifest.json"
                if (
                    published.is_symlink()
                    or not published.is_file()
                    or _load_json_object(published, "manifest") != manifest_data
                ):
                    problems.append("published manifest mismatch")
                names = {IMAGE, PACKAGES, "manifest.json"}
                expected = {
                    f"{sha256_file(path)}  {name}"
                    for name in names
                    if (path := artifacts_dir / name).is_file() and not path.is_symlink()
                }
                if (
                    len(lines) != len(names)
                    or set(lines) != expected
                    or len(expected) != len(names)
                ):
                    problems.append("SHA256SUMS mismatch or malformed entries")
            except (OSError, UnicodeError, FormalRootfsError) as exc:
                problems.append(f"cannot verify SHA256SUMS: {exc}")

    return problems


def stage_context(root: Path, context: Path) -> None:
    """Copy recipe inputs with normalized 0644 permissions for reproducible Docker COPY."""
    for name in INPUTS:
        dest = context / Path(name).name
        shutil.copyfile(root / name, dest)
        dest.chmod(0o644)


def build_image(
    root: Path,
    dest: Path,
    *,
    no_cache: bool,
    source_stage: str,
    staged_dir: Path | None = None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="formal-rootfs-ctx-") as temp:
        context = Path(temp)
        stage_context(root, context)
        if staged_dir is not None:
            shutil.copytree(staged_dir, context / "staged")
        else:
            (context / "staged").mkdir()
        subprocess.run(
            [
                "docker",
                "buildx",
                "build",
                "--platform=linux/amd64",
                "--provenance=false",
                "--target=artifact",
                f"--build-arg=SOURCE_STAGE={source_stage}",
                *(["--no-cache"] if no_cache else []),
                f"--output=type=local,dest={dest}",
                str(context),
            ],
            check=True,
        )


def build(
    root: Path,
    out: Path,
    *,
    source_mode: str,
    verify_reproducible: bool,
    cache_dir: Path | None = None,
    host_dafny_dir: Path | None = None,
    host_z3_bin: Path | None = None,
    host_lean_dir: Path | None = None,
    host_sha256_lock: Path | None = None,
) -> dict[str, object]:
    """Build ``swarmlab-formal-rootfs-v1.ext4`` and publish verified receipts atomically."""
    if problems := check_recipe(root):
        raise FormalRootfsError("\n".join(problems))
    lock = load_toolchain_lock(root)
    epoch = cast(int, lock["source_date_epoch"])
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".formal-rootfs-", dir=out.parent) as temp:
        temp_path = Path(temp)
        staged_dir = temp_path / "staged"
        staged_dir.mkdir()
        staged_digests: dict[str, str] = {}
        host_resolved: dict[str, dict[str, object]] | None = None

        if source_mode == "source-from-host":
            if host_sha256_lock is None:
                raise FormalRootfsError(
                    "host build requires --host-sha256-lock with binary and *.tar digests"
                )
            host_resolved = resolve_host_toolchains(
                lock,
                host_dafny_dir=host_dafny_dir,
                host_z3_bin=host_z3_bin,
                host_lean_dir=host_lean_dir,
                host_sha256_lock=host_sha256_lock,
            )
            staged_digests = package_host_toolchains(
                host_resolved, staged_dir, source_date_epoch=epoch
            )
            trusted = _load_json_object(host_sha256_lock, "host SHA lock")
            if any(trusted.get(name) != digest for name, digest in staged_digests.items()):
                raise FormalRootfsError("host toolchain archive SHA-256 mismatch")
            source_stage = "staged"
        else:
            archive_dir = cache_dir.resolve() if cache_dir is not None else (temp_path / "cache")
            fetched = fetch_pinned_archives(lock, archive_dir)
            mapping = {
                "dafny": "dafny.zip",
                "z3": "z3.zip",
                "lean4": "lean4.tar.zst",
            }
            for key, staged_name in mapping.items():
                dest_file = staged_dir / staged_name
                shutil.copyfile(fetched[key], dest_file)
                dest_file.chmod(0o644)
                pins = cast(dict[str, dict[str, str]], lock["toolchains"])
                staged_digests[staged_name] = verify_archive_sha256(dest_file, pins[key]["sha256"])
            source_stage = "staged"

        stage = temp_path / "first"
        build_image(
            root,
            stage,
            no_cache=verify_reproducible,
            source_stage=source_stage,
            staged_dir=staged_dir,
        )
        result = build_manifest(
            root,
            stage / IMAGE,
            stage / PACKAGES,
            source_mode=source_mode,
            staged_digests=staged_digests,
            host_resolved=host_resolved,
        )
        if verify_reproducible:
            second = temp_path / "second"
            build_image(
                root,
                second,
                no_cache=True,
                source_stage=source_stage,
                staged_dir=staged_dir,
            )
            second_result = build_manifest(
                root,
                second / IMAGE,
                second / PACKAGES,
                source_mode=source_mode,
                staged_digests=staged_digests,
                host_resolved=host_resolved,
            )
            if second_result != result:
                raise RuntimeError("two clean builds differ, refusing to publish")

        text = json.dumps(result, indent=2, sort_keys=True) + "\n"
        (stage / "manifest.json").write_text(text, encoding="utf-8")
        names = (PACKAGES, "manifest.json", IMAGE)
        sums = "".join(f"{sha256_file(stage / name)}  {name}\n" for name in names)
        (stage / "SHA256SUMS").write_text(sums, encoding="utf-8")
        for path in stage.iterdir():
            path.chmod(0o444)
        stage.chmod(0o755)
        stage.rename(out)
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate pins, build nothing")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="validate pins and emit toolchain/SHA lock plan JSON without Docker or root",
    )
    mode.add_argument(
        "--plan-json",
        action="store_true",
        help="emit deterministic toolchain/SHA lock plan JSON without Docker or root",
    )
    mode.add_argument(
        "--verify-manifest",
        type=Path,
        metavar="MANIFEST_JSON",
        help="verify a manifest.json or plan JSON fail-closed against pinned locks",
    )
    mode.add_argument("--out", type=Path, help="new directory for the image and receipts")

    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--fetch-pinned",
        action="store_true",
        help="fetch upstream release archives and verify SHA-256 against toolchain_lock.json",
    )
    source.add_argument(
        "--source-from-host",
        action="store_true",
        help="stage version- and SHA-verified toolchains from local host paths",
    )

    parser.add_argument(
        "--plan-out", type=Path, help="optional output path for --dry-run/--plan-json"
    )
    parser.add_argument(
        "--cache-dir", type=Path, help="optional archive cache dir for --fetch-pinned"
    )
    parser.add_argument("--host-dafny-dir", type=Path, help="explicit host Dafny install directory")
    parser.add_argument("--host-z3-bin", type=Path, help="explicit host Z3 binary path")
    parser.add_argument("--host-lean-dir", type=Path, help="explicit host Lean 4 v4.14.0 directory")
    parser.add_argument(
        "--host-sha256-lock",
        type=Path,
        help="trusted JSON SHA256 map for dafny,z3,lean,lake and dafny.tar,z3.tar,lean4.tar (required for host builds)",
    )
    parser.add_argument(
        "--check-artifacts",
        action="store_true",
        help="with --verify-manifest, require sibling ext4 and package files to exist and match SHA-256",
    )
    parser.add_argument(
        "--verify-reproducible", action="store_true", help="build twice and compare"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    source_mode = "source-from-host" if args.source_from_host else "fetch-pinned"

    if args.verify_manifest is not None:
        manifest_path = cast(Path, args.verify_manifest).resolve()
        try:
            data = _load_json_object(manifest_path, "manifest")
        except FormalRootfsError as exc:
            sys.stderr.write(f"FAIL {exc}\n")
            return 1
        problems = verify_manifest_data(
            ROOT,
            data,
            artifacts_dir=manifest_path.parent,
            require_artifacts=bool(args.check_artifacts),
            host_sha256_lock=args.host_sha256_lock,
        )
        if problems:
            sys.stderr.write("\n".join(problems) + "\n")
            return 1
        sys.stdout.write(f"PASS formal rootfs manifest {data.get('recipe_key')}\n")
        return 0

    if problems := check_recipe(ROOT):
        sys.stderr.write("\n".join(problems) + "\n")
        return 1

    if args.check:
        sys.stdout.write(f"PASS formal rootfs recipe {recipe_key(input_digests(ROOT))}\n")
        return 0

    if args.dry_run or args.plan_json:
        try:
            host_resolved = None
            if args.source_from_host:
                lock = load_toolchain_lock(ROOT)
                host_resolved = resolve_host_toolchains(
                    lock,
                    host_dafny_dir=args.host_dafny_dir,
                    host_z3_bin=args.host_z3_bin,
                    host_lean_dir=args.host_lean_dir,
                    host_sha256_lock=args.host_sha256_lock,
                )
            plan = build_plan(ROOT, source_mode=source_mode, host_resolved=host_resolved)
        except FormalRootfsError as exc:
            sys.stderr.write(f"FAIL {exc}\n")
            return 1
        rendered = json.dumps(plan, indent=2, sort_keys=True) + "\n"
        if args.plan_out is not None:
            plan_out = cast(Path, args.plan_out).resolve()
            plan_out.parent.mkdir(parents=True, exist_ok=True)
            plan_out.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return 0

    out = cast(Path, args.out).resolve()
    if out.exists():
        sys.stderr.write(f"FAIL --out already exists: {out}\n")
        return 2
    try:
        result = build(
            ROOT,
            out,
            source_mode=source_mode,
            verify_reproducible=bool(args.verify_reproducible),
            cache_dir=args.cache_dir,
            host_dafny_dir=args.host_dafny_dir,
            host_z3_bin=args.host_z3_bin,
            host_lean_dir=args.host_lean_dir,
            host_sha256_lock=args.host_sha256_lock,
        )
    except (FormalRootfsError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.stderr.write(f"FAIL {exc}\n")
        return 1
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
