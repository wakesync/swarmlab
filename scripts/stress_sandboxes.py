"""Offline resident ladder. --live --executor PATH selects a trusted fleet driver.

Driver reads one JSON request on stdin, returns six numeric objects in node order
on stdout with zero-based node_index (see simulate). available_mib is inventory
MemAvailable and must cover workload plus all reserves. peak_memory_mib is
workload-only, excluding reserves. peak_tmpfs_mib is reservation-inclusive
whole-mount peak usage including
inventory tmpfs_used_mib, 16 GiB shared reserve and workload tmpfs.
Inventory uses MiB rounded conservatively;
uid/gid conflicts count IDs in the requested inclusive pool. Run must enforce
local pressure/abort gates, synchronize steady windows after ramp, and return
worst-window metrics and resource peaks. Cleanup drains only this run ID and
reports residuals after re-inventory, even on partial startup. No shell or
implicit SSH configuration. Simulation is a fixture, never benchmark evidence.
"""

import argparse
import hashlib
import json
import math
import os
import secrets
import select
import signal
import stat
import subprocess
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, NamedTuple

G = 1024
NODES = tuple(f"node-{i:02}" for i in range(1, 7))
LIMIT = 1024 * 1024
RESERVES = (32 + 16 + 8) * G
LADDER = ((50, 600), (150, 1200), (300, 3600))
type Row = dict[str, int | float]
type Request = dict[str, Any]
type Executor = Callable[[Request], list[Row]]


class Shape(NamedTuple):
    vcpu: int
    guest: int
    work: int
    active: int
    sleep: int
    logical: int

    @property
    def charge(self) -> int:
        return self.guest + self.work + 512


REFERENCE = Shape(2, 2048, 512, 50, 0, 50)
S = Shape(1, 512, 128, 16, 157, 167)
MINIMUM = dict(
    pids_max=4096,
    tasks_max=4096,
    free_pids=8192,
    nofile=16384,
    free_handles=32768,
    free_ports=8192,
    cgroup_slots=64,
)
READY = (
    "kvm",
    "artifacts",
    "guest_ready",
    "raid_healthy",
    "cgroup2",
    "cpu",
    "memory",
    "pids",
    "io",
    "storage_ready",
    "exclusive",
)
BLOCKERS = ("ksm", "swap_bytes", "raid_resync", "uid_conflicts", "gid_conflicts")
INVENTORY = (
    *MINIMUM,
    *READY,
    *BLOCKERS,
    "available_mib",
    "tmpfs_total_mib",
    "tmpfs_used_mib",
    "tmpfs_free_mib",
)
COUNTERS = (
    "resident",
    "executing",
    "sleeping",
    "waking",
    "quarantined",
    "completed_turns_per_s",
    "verified_episodes_per_s",
)
METRICS = (
    *COUNTERS,
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "error_rate",
    "peak_memory_mib",
    "peak_tmpfs_mib",
    "peak_cgroups",
    "peak_pids",
    "fatal_events",
    "steady_seconds",
    "vcpu",
    "guest",
    "work",
)
LEAKS = (
    "jails",
    "cgroups",
    "tmpfs_bytes",
    "quarantined",
    "orphans",
    "uid_locks",
    "leases",
    "sessions",
    "pins",
    "loops",
    "thin_devices",
)
FIELDS = {"inventory": INVENTORY, "run": METRICS, "cleanup": LEAKS}


def checked(row: Row, phase: str) -> Row:
    # Project onto a numeric allowlist before recording anything from the driver.
    result: Row = {}
    for key in FIELDS[phase]:
        value = row[key]
        if type(value) is not int and not (
            type(value) is float and key.endswith(("_ms", "_per_s", "_rate"))
        ):
            raise ValueError(key)
        if not math.isfinite(value) or value < 0:
            raise ValueError(key)
        result[key] = value
    return result


def ledger(host: Row, live: int, asleep: int = 0, shape: Shape = REFERENCE) -> Row:
    h = checked(host, "inventory")
    if (
        any(h[k] != 1 for k in READY)
        or any(h[k] for k in BLOCKERS)
        or any(h[k] < v for k, v in MINIMUM.items())
    ):
        raise ValueError("readiness")
    if shape not in (REFERENCE, S) or any(type(n) is not int or n < 0 for n in (live, asleep)):
        raise ValueError("shape")
    staging = 2 * G if shape == S else 0
    images = asleep * 648
    mount = 16 * G + staging + images + live * shape.work
    total = mount + h["tmpfs_used_mib"]
    ram = RESERVES + staging + images + live * shape.charge
    if total >= 120 * G or total * 4 >= h["tmpfs_total_mib"] * 3 or mount > h["tmpfs_free_mib"]:
        raise ValueError("tmpfs")
    if (
        ram > h["available_mib"]
        or live > shape.active
        or asleep > shape.sleep
        or live + asleep > shape.logical
    ):
        raise ValueError("capacity")
    return dict(required_mib=ram, tmpfs_mib=total, vcpu=live * shape.vcpu)


def simulate(request: Request) -> list[Row]:
    rows: list[Row] = []
    for i, n in enumerate(request["counts"]):
        if request["phase"] == "inventory":
            rows.append(
                {
                    **MINIMUM,
                    **dict.fromkeys(READY, 1),
                    **dict.fromkeys(BLOCKERS, 0),
                    "available_mib": 257638,
                    "tmpfs_total_mib": 160 * G,
                    "tmpfs_used_mib": 0,
                    "tmpfs_free_mib": 160 * G,
                }
            )
        elif request["phase"] == "cleanup":
            rows.append(dict.fromkeys(LEAKS, 0))
        else:
            rows.append(
                dict(
                    resident=n,
                    executing=math.ceil(n / 20),
                    sleeping=0,
                    waking=0,
                    quarantined=0,
                    completed_turns_per_s=n / 60,
                    verified_episodes_per_s=0,
                    p50_ms=500,
                    p95_ms=700,
                    p99_ms=900,
                    error_rate=0,
                    peak_memory_mib=n * REFERENCE.charge,
                    peak_tmpfs_mib=request.get("baseline_mib", [0] * 6)[i] + 16 * G + n * 512,
                    peak_cgroups=n,
                    peak_pids=n * 8,
                    fatal_events=0,
                    steady_seconds=request["seconds"],
                    vcpu=2,
                    guest=2048,
                    work=512,
                )
            )
        rows[-1]["node_index"] = i
    return rows


def passes(m: Row, h: Row, n: int, seconds: int) -> bool:
    return (
        m["resident"] == n
        and m["executing"] <= n
        and not m["sleeping"]
        and not m["waking"]
        and m["quarantined"] < 14
        and not m["fatal_events"]
        and m["steady_seconds"] >= seconds
        and (m["vcpu"], m["guest"], m["work"]) == REFERENCE[:3]
        and m["completed_turns_per_s"] >= 0.95 * n / 60
        and m["error_rate"] < 0.001
        and 0 < m["p50_ms"] <= m["p95_ms"] <= 2000
        and m["p95_ms"] <= m["p99_ms"] <= 5000
        and 0 < m["peak_memory_mib"] <= h["available_mib"] - RESERVES
        and h["available_mib"] >= RESERVES + n * REFERENCE.charge
        and h["tmpfs_used_mib"] + 16 * G + n * REFERENCE.work <= m["peak_tmpfs_mib"] < 120 * G
        and m["peak_tmpfs_mib"] * 4 < h["tmpfs_total_mib"] * 3
        and n <= m["peak_cgroups"] <= 64
        and n <= m["peak_pids"] < 0.8 * min(h["pids_max"], h["tasks_max"], h["free_pids"])
    )


def ladder(
    *,
    live: bool = False,
    executor: Executor | None = None,
    offline_barrier: Callable[[int], bool] | None = None,
) -> Request:
    if live != (executor is not None) or (live and offline_barrier is not None):
        raise ValueError("live requires an explicit driver")
    driver = executor if executor is not None else simulate
    stages: list[Request] = []
    receipt: Request = dict(
        live=live, seed=2312, nodes=NODES, shape=REFERENCE._asdict(), stages=stages, passed=False
    )
    receipt["run_id"] = secrets.token_hex(16) if live else "simulation"
    for target, seconds in LADDER:
        counts = [target // 6 + int(i < target % 6) for i in range(6)]
        stage: Request = dict(target=target, counts=counts, seconds=seconds, passed=False)
        stages.append(stage)
        request: Request = dict(
            nodes=tuple(f"robot-swarm-{i}" for i in range(1, 7)),
            counts=counts,
            seconds=seconds,
            seed=2312,
            shape=REFERENCE._asdict(),
            uid_gid_range=[60000, 60255],
            creates_per_second=2,
            run_id=secrets.token_hex(16) if live else str(target),
        )

        stage["run_id"] = request["run_id"]

        def collect(phase: str, req: Request = request, record: Request = stage) -> list[Row]:
            raw = driver({**req, "phase": phase})
            rows: list[Row] = []
            for i, row in enumerate(raw):
                if type(row["node_index"]) is not int or row["node_index"] != i:
                    raise ValueError("node order")
                rows.append(checked(row, phase))
            record[phase] = [dict(node=k, **r) for k, r in zip(NODES, rows, strict=True)]
            return rows

        gate = "inventory"
        try:
            hosts = collect(gate)
            stage["budgets"] = [
                dict(node=k, **ledger(h, n)) for k, h, n in zip(NODES, hosts, counts, strict=True)
            ]
            request["baseline_mib"] = [h["tmpfs_used_mib"] for h in hosts]
            gate = "run"
            try:
                metrics = collect(gate)
                for key in COUNTERS:
                    total = sum(m[key] for m in metrics)
                    if not math.isfinite(total):
                        raise ValueError(key)
                    stage[key] = total
                ok = all(
                    passes(m, h, n, seconds) for m, h, n in zip(metrics, hosts, counts, strict=True)
                )
                if offline_barrier is not None:
                    ok = ok and not stage["quarantined"] and offline_barrier(target)
            finally:
                gate = "cleanup"
                if any(any(r.values()) for r in collect(gate)):
                    raise ValueError("leak")
                gate = "run"
            if not ok:
                raise ValueError("sla")
        except Exception:
            stage["failed_gate"] = gate
            break
        stage["passed"] = True
    else:
        receipt["passed"] = True
    canonical = json.dumps(receipt, sort_keys=True, allow_nan=False)
    receipt["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return receipt


@contextmanager
def output_directory(path: Path) -> Generator[int]:
    if not path.name or path.name == "..":
        raise ValueError("invalid receipt output")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor or ".", flags)
    try:
        for part in path.parent.parts:
            if part == path.anchor:
                continue
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        with suppress(FileNotFoundError):
            info = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("unsafe output target")
        yield directory
    finally:
        os.close(directory)


def persist(path: Path, data: bytes) -> None:
    if len(data) > LIMIT:
        raise ValueError("invalid receipt output")
    with output_directory(path) as directory:
        temp = secrets.token_hex(16)
        create = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(temp, create, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(fd)
            os.replace(temp, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            os.unlink(temp, dir_fd=directory)
            raise
        with suppress(OSError):
            os.fsync(directory)


def invoke(path: str, req: Request) -> list[Row]:
    deadline = time.monotonic() + (req["seconds"] + 180 if req["phase"] == "run" else 120)
    payload = json.dumps(req, allow_nan=False).encode()
    with subprocess.Popen(
        [path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as proc:
        try:
            assert proc.stdin and proc.stdout
            with proc.stdin:
                proc.stdin.write(payload)
            output = bytearray()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                    raise TimeoutError
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                if len(output) + len(chunk) > LIMIT:
                    raise ValueError("driver output too large")
                output.extend(chunk)
            if proc.wait(timeout=deadline - time.monotonic()):
                raise ValueError("driver failed")
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            raise
    return json.loads(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--simulate", "--dry-run", action="store_true")
    parser.add_argument("--executor")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.live != bool(args.executor):
        parser.error("--live and --executor must be supplied together")

    if args.live and not (
        os.path.dirname(args.executor)
        and os.path.isfile(args.executor)
        and os.access(args.executor, os.X_OK)
    ):
        parser.error("expected executable file path")

    if args.output:
        try:
            with output_directory(args.output):
                pass
        except (ValueError, OSError) as exc:
            parser.error(f"invalid receipt output: {exc}")

    def driver(req: Request) -> list[Row]:
        return invoke(args.executor, req)

    receipt = ladder(live=args.live, executor=driver if args.live else None)
    text = json.dumps(receipt, sort_keys=True, allow_nan=False)
    print(text, flush=True)
    if args.output:
        try:
            persist(args.output, (text + "\n").encode())
        except (ValueError, OSError) as exc:
            parser.error(f"cannot safely write receipt: {exc}")
    return int(not receipt["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
