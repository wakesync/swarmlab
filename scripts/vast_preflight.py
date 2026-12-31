"""Offline normalized public evidence JSON on stdin. Pass --stage DIR or --watchdog.

Trusted callers attest parity, prep, R2 readback and approval provenance. Publish
.complete by atomic rename after staging, containing marker(manifest) bytes.
Watchdog input has policy and telemetry objects. No provider client exists.
"""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from swarmlab.contracts.mission_control import assert_public_safe

Data = dict[str, Any]
TOTAL = 510_296_708_312
LIMIT = 1 << 20
INVALID = (ValueError, OSError, KeyError, TypeError, RecursionError, OverflowError)


def require(ok: object) -> None:
    if not ok:
        raise ValueError("invalid evidence")


def unique(pairs: list[tuple[str, Any]]) -> Data:
    require(len(dict(pairs)) == len(pairs))
    return dict(pairs)


def finite(text: str) -> float:
    value = float(text)
    require(math.isfinite(value))
    return value


def parse(raw: bytes) -> Data:
    require(len(raw) <= LIMIT)
    data: Any = json.loads(
        raw.decode(), object_pairs_hook=unique, parse_constant=finite, parse_float=finite
    )
    require(type(data) is dict)
    return data


def number(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def validate_manifest(raw: bytes, *, total: int = TOTAL) -> Data:
    data = parse(raw)
    require(data.keys() == {"shards"})
    rows: list[Data] = data["shards"]
    require(type(rows) is list and len(rows) == 48)
    seen: set[str] = set()
    size = 0
    for row in rows:
        require(type(row) is dict and row.keys() == {"path", "bytes", "sha256"})
        name = row["path"]
        require(
            isinstance(name, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", name)
            and name not in seen
        )
        seen.add(name)
        require(type(row["bytes"]) is int and row["bytes"] > 0)
        require(isinstance(row["sha256"], str) and re.fullmatch("[a-fA-F0-9]{64}", row["sha256"]))
        size += row["bytes"]
    require(size == total)
    return data


def marker(data: Data) -> bytes:
    return (
        hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
        .hexdigest()
        .encode()
    )


def check_file(root: Path, name: str, digest: str, size: int | None = None) -> None:
    require(re.fullmatch("[a-fA-F0-9]{64}", digest))
    require(not any(p.is_symlink() for p in (root, *root.parents)))
    with os.fdopen(
        os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1)
        require(0 < before.st_size <= 1 << 30 if size is None else before.st_size == size)
        h = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            block = stream.read(min(remaining, LIMIT))
            require(block)
            remaining -= len(block)
            h.update(block)
        require(
            h.hexdigest() == digest.lower()
            and before.st_ctime_ns == os.fstat(stream.fileno()).st_ctime_ns
        )


def publish_stage(root: Path, raw: bytes, *, total: int = TOTAL) -> None:
    """Verify an exclusively owned staging tree before atomic publication."""
    data = validate_manifest(raw, total=total)
    for row in data["shards"]:
        check_file(root, row["path"], row["sha256"], row["bytes"])
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as pending:
        path = Path(pending.name)
        try:
            pending.write(marker(data))
            pending.flush()
            os.fsync(pending.fileno())
            path.replace(root / ".complete")
        finally:
            path.unlink(missing_ok=True)


def verify_stage(root: Path, raw: bytes, *, total: int = TOTAL) -> None:
    data = validate_manifest(raw, total=total)
    expected = hashlib.sha256(marker(data)).hexdigest()
    check_file(root, ".complete", expected, 64)
    for row in data["shards"]:
        check_file(root, row["path"], row["sha256"], row["bytes"])
    check_file(root, ".complete", expected, 64)


def cache_key(driver_major: int, image_digest_12: str, tp: int, ep: int) -> str:
    require(type(driver_major) is int and 0 < driver_major < 10000)
    require(re.fullmatch("[a-f0-9]{12}", image_digest_12))
    require(type(tp) is type(ep) is int and tp == ep and tp in (4, 8))
    return f"sm120-{driver_major}-{image_digest_12}-tp{tp}-ep{ep}.tar.gz"


def verify_cache(
    root: Path, digest: str, driver_major: int, image_digest_12: str, tp: int, ep: int
) -> None:
    check_file(root, cache_key(driver_major, image_digest_12, tp, ep), digest)


def evaluate_market(
    offers: list[Data], max_hourly_usd: Any, *, shape: int | None = None, hbm: bool = False
) -> Data:
    """Normalized bundles with per-card GiB and all-in hourly USD."""
    require(type(offers) is list and len(offers) <= 2048 and type(hbm) is bool)
    seen: set[int] = set()
    details: list[Data] = []
    for index, o in enumerate(offers):
        require(type(o) is dict)
        n = o.get("num_gpus")
        host = o.get("machine_id")
        price = o.get("hourly_usd", -1)
        checks: dict[str, bool] = {
            "verified": o.get("verified") is True,
            "machine_id": type(host) is int and host > 0 and host not in seen,
            "gpu_name": o.get("gpu_name") == "RTX PRO 6000",
            "num_gpus": type(n) is int
            and n in (4, 8)
            and (not hbm or n == 8)
            and (shape is None or n == shape),
            "hourly_usd": number(price) and number(max_hourly_usd) and 0 < price <= max_hourly_usd,
        }
        floors = {
            "gpu_ram_gib": 95,
            "cpu_ram_gib": 192 if hbm else 384 if n == 8 else 320,
            "disk_bw_mbps": 2000,
            "inet_down_mbps": 1500,
            "reliability": 0.97,
            "pcie_gen": 4,
        }
        for key, floor in floors.items():
            checks[key] = number(o.get(key)) and floor <= o[key] <= {
                "gpu_ram_gib": 96,
                "reliability": 1,
            }.get(key, math.inf)
        errors = [k for k, v in checks.items() if not v]
        if not errors:
            seen.add(o["machine_id"])
        slow = o.get("pcie_gen") == 4 and (not number(o.get("pcie_gbps")) or o["pcie_gbps"] < 32)
        details.append(
            dict(index=index, reasons=errors, warnings=["pcie_bandwidth"] if slow else [])
        )
    return dict(status="READY" if len(seen) >= 3 else "NO_GO", matching=len(seen), offers=details)


def watchdog(
    policy: Data,
    telemetry: Data,
    *,
    execute: bool = False,
    terminator: Callable[[], None] | None = None,
) -> Data:
    cap = policy.get("cap_usd", -1)
    wall = policy.get("max_wall_s", -1)
    reserve = policy.get("teardown_reserve_fraction", 0.20)
    idle = policy.get("idle_disk_max_hours", 24)
    reasons: list[str] = []
    if not (
        all(number(x) and x > 0 for x in (cap, wall, reserve, idle)) and reserve < 1 and idle <= 24
    ):
        reasons.append("policy")
    else:
        limit = Decimal(str(cap)) * (1 - Decimal(str(reserve)))
        for key, threshold in [
            ("projected_spend_usd", limit),
            ("elapsed_s", wall),
            ("paused_idle_hours", idle),
        ]:
            value = telemetry.get(key)
            if not number(value) or Decimal(str(value)) >= threshold:
                reasons.append(key)
    if execute is True:
        if not callable(terminator):
            raise ValueError("terminator required")
        if reasons:
            terminator()
    return dict(
        action="TERMINATE" if reasons else "CONTINUE",
        reasons=reasons,
        executed=execute is True and bool(reasons),
    )


def evaluate_preflight(data: Data, stage: Path, *, now: int, total: int = TOTAL) -> Data:
    try:
        assert_public_safe(data)
        require(
            data.keys()
            <= {
                "active",
                "parity",
                "prep_green",
                "manifest",
                "r2_verified",
                "offers",
                "max_hourly_usd",
                "shape",
                "hbm",
                "cap_usd",
                "stop_epoch",
                "breaker_micro_usd",
                "watchdog_armed",
                "approval",
            }
        )
        active = data.get("active", {})
        parity = data.get("parity", {})
        approval = data.get("approval", {})
        require(all(type(x) is dict for x in (active, parity, approval)))
        shape = data.get("shape")
        cap = data.get("cap_usd")
        stop = data.get("stop_epoch")
        hbm = data.get("hbm", False)
        market = evaluate_market(
            data.get("offers", []), data.get("max_hourly_usd"), shape=shape, hbm=hbm
        )
        staged = False
        try:
            verify_stage(stage, json.dumps(data["manifest"]).encode(), total=total)
            staged = data.get("r2_verified") is True
        except INVALID:
            pass
        gates = {
            "zero_paid": all(
                type(active.get(k)) is int and active[k] == 0 for k in ("modal", "vast", "aws")
            ),
            "cluster_parity": parity.get("six_on_main") is True
            and parity.get("witness") in ("GO", "OFFLINE_PASS"),
            "prep": data.get("prep_green") is True,
            "r2": staged,
            "market": market["status"] == "READY",
            "dual_switch": type(cap) is int
            and cap in (25, 100, 300)
            and type(data.get("breaker_micro_usd")) is int
            and data["breaker_micro_usd"] == cap * 1000000
            and data.get("watchdog_armed") is True,
            "approval": type(shape) is int
            and shape in (4, 8)
            and type(stop) is int
            and stop > now
            and approval
            == dict(
                decision="GO",
                by="Shadow",
                channel=approval.get("channel"),
                shape=shape,
                hbm=hbm,
                cap_usd=cap,
                stop_epoch=stop,
            )
            and approval.get("channel") in ("cc-swarmlab", "cc-inference")
            and type(approval.get("hbm")) is bool
            and type(approval.get("stop_epoch")) is int,
        }
        reasons = [k for k, v in gates.items() if not v]
        report = dict(status="NO_GO" if reasons else "GO", reasons=reasons, market=market)
        assert_public_safe(report)
        return report
    except INVALID:
        return dict(status="NO_GO", reasons=["invalid_input"])


def main(argv: list[str] | None = None, *, terminator: Callable[[], None] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--watchdog", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.watchdog:
            try:
                data: Data = parse(sys.stdin.buffer.read(LIMIT + 1))
                require(type(data.get("policy")) is dict and type(data.get("telemetry")) is dict)
            except INVALID:
                data = {"policy": {}, "telemetry": {}}
            result = watchdog(
                data["policy"], data["telemetry"], execute=args.execute, terminator=terminator
            )
        else:
            require(args.stage and not args.execute)
            result = evaluate_preflight(
                parse(sys.stdin.buffer.read(LIMIT + 1)), args.stage, now=int(time.time())
            )
        assert_public_safe(result)
    except INVALID:
        result = {"status": "NO_GO", "reasons": ["invalid_input"]}
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("status") == "GO" or result.get("action") == "CONTINUE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
