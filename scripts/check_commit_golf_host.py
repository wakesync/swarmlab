#!/usr/bin/env python3
"""Check whether this host can boot the commit.golf Witness. Changes nothing.

    sudo python3 -B scripts/check_commit_golf_host.py --rootfs IMAGE.ext4 \\
        --kernel VMLINUX --kernel-sha256 HEX --ramdisk DIR

It prints one JSON report. Exit 0 means every check passed, 1 means at least one failed.
It starts no VM, so it cannot prove that the guest boots or which Landlock ABI it has.
The worker measures the ABI in the guest before each commit.golf verification.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from check_commit_golf_rootfs import CHECK_ERRORS, ImageTree, build_report
from run_commit_golf_swarm import STAGE_MIB, WITNESS_MEM_MIB, WORK_MIB
from swarmlab.sandbox.firecracker import (
    DEFAULT_CGROUP_ROOT,
    FIRECRACKER,
    JAILER,
    validate_kernel,
)
from swarmlab.sandbox.openswarm import HOST_PATH

# Worker defaults: VM overhead, free host memory, checkout staging and free ramdisk space.
SPARE_MEM_MIB = 256 + 1024 + 512
SPARE_DISK_MIB = 512 + 512
VSOCK_MODULES = ("vsock", "vmw_vsock_virtio_transport_common", "vmw_vsock_virtio_transport")
_RELEASE_RE = re.compile(rb"Linux version (\d+\.\d+[0-9A-Za-z.+~_-]*) \(")


class HostProblem(ValueError):
    """One prerequisite is not met."""


def kernel_release(kernel: Path) -> str:
    """Release name inside an uncompressed x86 or arm64 kernel image."""
    with kernel.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        if raw[:4] != b"\x7fELF" and raw[56:60] != b"ARM\x64":
            raise HostProblem("not an uncompressed kernel; run extract-vmlinux on the vmlinuz file")
        match = _RELEASE_RE.search(raw)
        if match is None:
            raise HostProblem("the image contains no Linux version text")
        return match[1].decode("ascii")


def check_kernel(kernel: Path, sha256: str) -> str:
    validate_kernel(kernel, sha256)
    return f"Linux {kernel_release(kernel)}, SHA-256 matches"


def check_vsock(kernel: Path, rootfs: Path, boot: Path = Path("/boot")) -> str:
    """A kernel with vsock as a module needs its three modules inside the image."""
    release = kernel_release(kernel)
    config = boot / f"config-{release}"
    if config.is_file() and re.search(
        r"^CONFIG_VIRTIO_VSOCKETS=y$", config.read_text(encoding="utf-8"), re.MULTILINE
    ):
        return "vsock is built into the kernel"
    tree = ImageTree(rootfs)
    modules = f"/lib/modules/{release}"
    folder = f"{modules}/kernel/net/vmw_vsock"
    missing = [
        name
        for name in VSOCK_MODULES
        if not any(tree.is_file(f"{folder}/{name}.ko{end}") for end in ("", ".zst", ".xz", ".gz"))
    ]
    if missing:
        raise HostProblem(
            "vsock is not known to be built in, and the image has no module "
            f"{', '.join(missing)} in {folder}"
        )
    if not tree.is_file(f"{modules}/modules.dep.bin"):
        raise HostProblem(f"the image has no {modules}/modules.dep.bin; run depmod for it")
    if tree.executable("/usr/sbin/modprobe") is None:
        raise HostProblem("the image has no modprobe (package kmod)")
    return f"the image has the vsock modules for {release}"


def check_rootfs(rootfs: Path) -> str:
    report = build_report(rootfs)
    if report["target_kind"] != "rootfs_image":
        raise HostProblem("--rootfs must be an ext4 image file")
    if not report["ready"]:
        raise HostProblem(f"check_commit_golf_rootfs.py fails: {report['remediation']}")
    return "all static rootfs checks pass"


def check_host() -> str:
    if os.geteuid() != 0:
        raise HostProblem("run as root, like the worker with the jailer")
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        raise HostProblem("/dev/kvm is missing or not accessible")
    for binary in (FIRECRACKER, JAILER):
        if not os.access(binary, os.X_OK):
            raise HostProblem(f"{binary} is missing or not executable")
    for tool in ("mke2fs", "git"):
        if shutil.which(tool, path=HOST_PATH) is None:
            raise HostProblem(f"{tool} is not installed")
    if not (DEFAULT_CGROUP_ROOT / "cgroup.controllers").is_file():
        raise HostProblem("cgroup v2 is not mounted")
    return "KVM, Firecracker, jailer, tools and cgroup v2 are present"


def check_memory(meminfo: Path = Path("/proc/meminfo")) -> str:
    match = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo.read_text(), re.MULTILINE)
    free = int(match[1]) >> 10 if match else 0
    need = WITNESS_MEM_MIB + SPARE_MEM_MIB
    if free < need:
        raise HostProblem(f"{free} MiB of memory available, need {need}")
    return f"{free} MiB of memory available"


def check_disk(ramdisk: Path, rootfs: Path, kernel: Path) -> str:
    """The worker keeps its own copy of the image, so it needs the full image size again."""
    if not ramdisk.is_dir():
        raise HostProblem(f"{ramdisk} is not a directory")
    info = os.statvfs(ramdisk)
    if info.f_flag & (os.ST_NODEV | os.ST_NOEXEC):
        raise HostProblem(f"{ramdisk} is mounted nodev or noexec, so the jailer cannot use it")
    free = (info.f_bavail * info.f_frsize) >> 20
    copies = (rootfs.stat().st_size + kernel.stat().st_size) >> 20
    need = copies + STAGE_MIB + WORK_MIB + SPARE_DISK_MIB
    if free < need:
        raise HostProblem(f"{free} MiB free in {ramdisk}, need {need} for the first verification")
    return f"{free} MiB free in {ramdisk}, need {need}"


def run_checks(checks: Sequence[tuple[str, Callable[[], str]]]) -> dict[str, object]:
    rows: list[dict[str, str]] = []
    for name, check in checks:
        try:
            rows.append({"name": name, "status": "pass", "detail": check()})
        except (*CHECK_ERRORS, ValueError, RuntimeError) as exc:
            rows.append({"name": name, "status": "fail", "detail": str(exc)})
    return {
        "kind": "swarmlab.commit_golf_host_readiness.v1",
        "ready": all(row["status"] == "pass" for row in rows),
        "checks": rows,
        "not_checked": [
            "the guest boots and the vsock agent answers",
            "the Landlock ABI of the booted guest",
            "the baseline score and that two replays agree",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a commit.golf Witness host. Read-only.")
    parser.add_argument("--rootfs", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--kernel-sha256", required=True)
    parser.add_argument("--ramdisk", type=Path, required=True, help="--ramdisk of the worker")
    args = parser.parse_args(argv)
    rootfs, kernel, ramdisk = args.rootfs, args.kernel, args.ramdisk
    report = run_checks(
        (
            ("host", check_host),
            ("memory", check_memory),
            ("disk", lambda: check_disk(ramdisk, rootfs, kernel)),
            ("kernel", lambda: check_kernel(kernel, args.kernel_sha256)),
            ("vsock", lambda: check_vsock(kernel, rootfs)),
            ("rootfs", lambda: check_rootfs(rootfs)),
        )
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
