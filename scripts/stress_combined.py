"""Offline control only. --seconds is minimum real gateway load per simulated stage.

RSS covers the whole local process including the generator. Short controls report
no warmed comparison. Simulation times are never evidence of fleet capacity.
"""

import argparse
import json
import math
import os
import secrets
import stat
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress_gateway as gw
import stress_sandboxes as sb
from swarmlab.contracts.mission_control import assert_public_safe


@dataclass(frozen=True)
class Evidence:
    sessions: int
    steady_seconds: int
    passed: bool
    simulated: bool
    warmed: bool
    run_id: str


def graduate(first: Evidence | None = None, confirmation: Evidence | None = None) -> bool:
    """Only independently reviewed, measured target runs qualify, in order."""
    return (
        isinstance(first, Evidence)
        and isinstance(confirmation, Evidence)
        and all(
            type(r.run_id) is str
            and bool(r.run_id.strip())
            and r.run_id == r.run_id.strip()
            and type(r.sessions) is int
            and r.sessions == 1000
            and r.passed is True
            and r.simulated is False
            and r.warmed is True
            and type(r.steady_seconds) is int
            and r.steady_seconds >= minimum
            for r, minimum in ((first, 21600), (confirmation, 86400))
        )
        and first.run_id != confirmation.run_id
    )


def approval_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate approval field")
    return fields


MAX_APPROVAL_BYTES = 64 * 1024


def reject_constant(_: str) -> None:
    raise ValueError


def read_approval(path: Path) -> object:
    try:
        with sb.output_directory(path) as directory:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_APPROVAL_BYTES:
                    raise ValueError
                data = stream.read(MAX_APPROVAL_BYTES + 1)
                if len(data) > MAX_APPROVAL_BYTES:
                    raise ValueError
        return json.loads(
            data.decode("utf-8"),
            parse_float=Decimal,
            parse_constant=reject_constant,
            object_pairs_hook=approval_fields,
        )
    except (OSError, ValueError, InvalidOperation, RecursionError):
        # ValueError includes UnicodeDecodeError and JSONDecodeError. Drop the context.
        pass
    raise ValueError("invalid approval")


class Campaign:
    """Single target, serialized, no retries. No provider transport is installed.

    Approval JSON binds authorization_ref, provider, model and seat_id to
    automation=true and the exact max_live_usd and max_live_requests caps.
    Pricing and quota must come from a separately trusted policy.
    """

    def __init__(
        self,
        policy: gw.LiveInterlockPolicy,
        *,
        allow_live: bool = False,
        max_live_usd: Decimal = Decimal(0),
        max_live_requests: int = 0,
        approval_receipt: Path | None = None,
    ):
        if not (
            allow_live is True
            and type(max_live_usd) is Decimal
            and max_live_usd.is_finite()
            and 0 < max_live_usd <= 5
            and type(max_live_requests) is int
            and 0 < max_live_requests <= 300
            and isinstance(approval_receipt, Path)
            and type(policy.budget_cap_usd) is Decimal
            and policy.budget_cap_usd.is_finite()
            and type(policy.max_calls_per_provider) is int
            and type(policy.retries) is int
            and type(policy.max_input_tokens) is int
            and type(policy.max_output_tokens) is int
            and type(policy.max_inflight_per_seat) is int
            and policy.budget_cap_usd == max_live_usd
            and policy.max_calls_per_provider == max_live_requests
            and len(policy.target_models) == 1
            and policy.retries == 0
        ):
            raise ValueError("live disabled")
        self.provider, self.model = policy.target_models[0]
        raw = read_approval(approval_receipt)
        if type(raw) is not dict:
            raise ValueError("invalid approval")
        doc = cast(dict[str, Any], raw)
        if (
            doc.get("automation") is not True
            or not all(
                type(doc.get(k)) is str and doc[k].strip()
                for k in ("authorization_ref", "provider", "model", "seat_id")
            )
            or doc
            != dict(
                authorization_ref=policy.authorization_ref,
                provider=self.provider,
                model=self.model,
                seat_id=doc["seat_id"],
                automation=True,
                max_live_usd=max_live_usd,
                max_live_requests=max_live_requests,
            )
            or type(doc["max_live_requests"]) is not int
            or type(doc["max_live_usd"]) is bool
        ):
            raise ValueError("invalid approval")
        self.seat = str(doc["seat_id"])
        self.guard = gw.LiveBudgetGuard(policy)
        self.remaining = int(max_live_usd * 1000000)
        self.lock = threading.Lock()
        self.stopped = False

    def dispatch(self, send: Callable[[], tuple[int, int | None, int | None]]) -> None:
        with self.lock:
            if self.stopped:
                raise ValueError("campaign halted")
            self.stopped = True
            reservation = self.guard.reserve_call(
                provider=self.provider,
                model=self.model,
                seat_id=self.seat,
                prompt_text="control",
                input_tokens=1024,
                max_output_tokens=128,
            )
            cost = int(
                (reservation.reserved_usd * 1000000).to_integral_value(rounding=ROUND_CEILING)
            )
            if not 0 < cost <= self.remaining:
                raise ValueError("budget exhausted")
            self.remaining -= cost
            status, prompt, completion = send()
            self.guard.settle_call(
                reservation,
                status_code=status,
                prompt_tokens=prompt,
                completion_tokens=completion,
                telemetry_present=prompt is not None and completion is not None,
            )
            if (
                self.guard.halted
                or type(status) is not int
                or status != 200
                or prompt is None
                or completion is None
            ):
                raise ValueError("campaign halted")
            self.stopped = False


def rss() -> int:
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


@dataclass
class Control:
    target: int
    completed: int = 0
    pending_status: int = 0
    conflict_status: int = 0
    evicted_status: int = 0
    oracle_passed: bool = False
    extra_calls: int = 0
    double_charged: int = 0
    leaked_permits: int = 0
    fd_before: int = 0
    fd_after: int = 0
    rss_delta: int = 0
    warmed_peaks: list[int] = field(default_factory=list[int])
    histogram_ms: list[int] = field(default_factory=lambda: [0] * 6)
    p95_upper_ms: int = 0
    censored_ms: list[int] = field(default_factory=list[int])
    elapsed_ms: int = 0
    failed: bool = False

    def passed(self) -> bool:
        peaks = self.warmed_peaks
        return (
            not self.failed
            and not self.censored_ms
            and self.completed >= self.target
            and self.completed == sum(self.histogram_ms)
            and self.oracle_passed
            and (self.pending_status, self.conflict_status, self.evicted_status) == (425, 409, 410)
            and not (self.extra_calls or self.double_charged or self.leaked_permits)
            and self.target > 0
            and 0 < self.p95_upper_ms <= 100
            and self.fd_before > 0
            and self.fd_after <= 1.05 * self.fd_before
            and self.rss_delta <= 2 << 30
            and all(type(p) is int and p > 0 for p in peaks)
            and (len(peaks) < 2 or max(peaks) * 100 < 105 * peaks[0])
        )


BOUNDS = (1, 5, 10, 50, 100, 5001)


def control(target: int, seconds: float) -> Control:
    result = Control(target)
    result.fd_before = len(os.listdir("/proc/self/fd"))
    baseline = rss()
    start = time.monotonic()
    peaks: dict[int, int] = {}

    def observe(ms: float) -> None:
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise ValueError("invalid latency")
        bucket = next(i for i, b in enumerate(BOUNDS) if ms <= b)
        result.histogram_ms[bucket] += 1
        window = int((time.monotonic() - start) // 300)
        current = rss()
        peaks[window] = max(peaks.get(window, 0), current)
        result.rss_delta = max(result.rss_delta, current - baseline)

    try:
        metrics = gw.offline_control(target, seconds, observe)
        for key in (
            "completed",
            "pending_status",
            "conflict_status",
            "evicted_status",
            "oracle_passed",
            "extra_calls",
            "double_charged",
            "leaked_permits",
        ):
            setattr(result, key, metrics[key])
        cumulative = 0
        for bound, count in zip(BOUNDS, result.histogram_ms, strict=True):
            cumulative += count
            if cumulative * 100 >= 95 * result.completed:
                result.p95_upper_ms = bound
                break
        result.warmed_peaks = [peaks[i] for i in range(1, int((time.monotonic() - start) // 300))]
    except TimeoutError as error:
        result.censored_ms.append(
            int(error.args[0]) if error.args and type(error.args[0]) is int else 5000
        )
    except Exception:
        result.failed = True
    result.elapsed_ms = int((time.monotonic() - start) * 1000)
    result.fd_after = len(os.listdir("/proc/self/fd"))
    return result


def soak(seconds: float = 0) -> sb.Request:
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid duration")
    controls: list[sb.Request] = []

    def barrier(target: int) -> bool:
        result = control(target, seconds)
        controls.append(dict(**asdict(result), passed=result.passed()))
        return result.passed()

    ladder = sb.ladder(offline_barrier=barrier)
    stages: list[sb.Request] = []
    for stage in ladder["stages"]:
        summary = {k: stage[k] for k in ("target", "passed", *sb.COUNTERS) if k in stage}
        for phase in ("run", "cleanup"):
            summary[phase] = [sb.checked(row, phase) for row in stage.get(phase, [])]
        stages.append(summary)
    return dict(
        simulated=True,
        allow_live=False,
        max_live_usd=0,
        max_live_requests=0,
        ready_1000=graduate(),
        passed=ladder["passed"] and len(controls) == len(sb.LADDER),
        stages=stages,
        controls=controls,
        bounds_ms=list(BOUNDS),
    )


_KEYS = (
    set(Control.__annotations__)
    | set(sb.METRICS)
    | set(sb.LEAKS)
    | set(
        [
            "simulated",
            "allow_live",
            "max_live_usd",
            "max_live_requests",
            "ready_1000",
            "passed",
            "stages",
            "controls",
            "bounds_ms",
            "run",
            "cleanup",
        ]
    )
)


def canonical(receipt: sb.Request) -> bytes:
    # No free text, even in keys. Generic leak scanners cannot identify arbitrary daemon IDs.
    def check(value: object) -> None:
        if type(value) is dict:
            for key, item in cast(dict[str, object], value).items():
                if type(key) is not str or key not in _KEYS:
                    raise ValueError
                check(item)
        elif type(value) is list:
            for entry in cast(list[object], value):
                check(entry)
        elif type(value) not in (bool, int, float):
            raise ValueError

    try:
        if type(receipt) is not dict:
            raise ValueError
        assert_public_safe(receipt)
        check(receipt)
        return json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    except Exception:
        raise ValueError("unsafe receipt") from None


def write_receipt(path: Path, receipt: sb.Request) -> None:
    data = canonical(receipt)
    if len(data) > sb.LIMIT:
        raise ValueError("invalid receipt output")
    with sb.output_directory(path) as directory:
        temp = secrets.token_hex(16)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(temp, flags, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(fd)
            os.link(temp, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            os.unlink(temp, dir_fd=directory)
        os.fsync(directory)


def parse_usd(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("invalid decimal") from None


def parse_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("invalid seconds") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("invalid seconds")
    return seconds


def parse_requests(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("invalid request count") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seconds", type=parse_seconds, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--max-live-usd", type=parse_usd, default=Decimal(0))
    parser.add_argument("--max-live-requests", type=parse_requests, default=0)
    parser.add_argument("--approval-receipt", type=Path)
    args = parser.parse_args(argv)
    if args.allow_live or args.max_live_usd or args.max_live_requests or args.approval_receipt:
        parser.error("live disabled: no trusted pricing, quotas or transport configured")
    if args.output:
        try:
            with sb.output_directory(args.output) as directory:
                try:
                    os.stat(args.output.name, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    parser.error("receipt output already exists")
        except (OSError, ValueError):
            parser.error("invalid receipt output")
    receipt = soak(args.seconds)
    if args.output:
        write_receipt(args.output, receipt)
    else:
        print(canonical(receipt).decode())
    return int(not receipt["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
