"""Offline resident ladder. --live --executor PATH selects a trusted fleet driver.

Driver reads one JSON request on stdin, returns six numeric objects in node order
on stdout (see simulate for schema). Inventory uses MiB rounded conservatively;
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
import secrets
import subprocess
from collections.abc import Callable
from typing import Any, NamedTuple

G = 1024
NODES = tuple(f"robot-swarm-{i}" for i in range(1, 7))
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
    ram = (32 + 16 + 8) * G + staging + images + live * shape.charge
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
    for n in request["counts"]:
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
                    peak_tmpfs_mib=n * 512,
                    peak_cgroups=n,
                    peak_pids=n * 8,
                    fatal_events=0,
                    steady_seconds=request["seconds"],
                    vcpu=2,
                    guest=2048,
                    work=512,
                )
            )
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
        and 0 < m["peak_memory_mib"] <= h["available_mib"] - 32 * G
        and 0 < m["peak_tmpfs_mib"] < min(120 * G, h["tmpfs_total_mib"] * 0.75)
        and n <= m["peak_cgroups"] <= 64
        and n <= m["peak_pids"] < 0.8 * min(h["pids_max"], h["tasks_max"], h["free_pids"])
    )


def ladder(*, live: bool = False, executor: Executor | None = None) -> Request:
    if live != (executor is not None):
        raise ValueError("live requires an explicit driver")
    driver = executor if executor is not None else simulate
    stages: list[Request] = []
    receipt: Request = dict(
        live=live, seed=2312, nodes=NODES, shape=REFERENCE._asdict(), stages=stages, passed=False
    )
    for target, seconds in LADDER:
        counts = [target // 6 + int(i < target % 6) for i in range(6)]
        stage: Request = dict(target=target, counts=counts, seconds=seconds, passed=False)
        stages.append(stage)
        request: Request = dict(
            nodes=NODES,
            counts=counts,
            seconds=seconds,
            seed=2312,
            shape=REFERENCE._asdict(),
            uid_gid_range=[60000, 60255],
            creates_per_second=2,
            run_id=secrets.token_hex(16) if live else str(target),
        )

        def collect(phase: str, req: Request = request, record: Request = stage) -> list[Row]:
            rows = [checked(r, phase) for r in driver({**req, "phase": phase})]
            if len(rows) != 6:
                raise ValueError("missing node")
            record[phase] = rows
            return rows

        gate = "inventory"
        try:
            hosts = collect(gate)
            stage["budgets"] = [ledger(h, n) for h, n in zip(hosts, counts, strict=True)]
            gate = "run"
            try:
                metrics = collect(gate)
                for key in COUNTERS:
                    stage[key] = sum(m[key] for m in metrics)
                ok = all(
                    passes(m, h, n, seconds) for m, h, n in zip(metrics, hosts, counts, strict=True)
                )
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
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--simulate", "--dry-run", action="store_true")
    parser.add_argument("--executor")
    args = parser.parse_args(argv)
    if args.live != bool(args.executor):
        parser.error("--live and --executor must be supplied together")

    def invoke(req: Request) -> list[Row]:
        result = subprocess.run(
            [args.executor],
            input=json.dumps(req),
            text=True,
            capture_output=True,
            check=True,
            timeout=req["seconds"] + 180 if req["phase"] == "run" else 120,
        )
        return json.loads(result.stdout)

    receipt = ladder(live=args.live, executor=invoke if args.live else None)
    print(json.dumps(receipt, sort_keys=True))
    return int(not receipt["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
