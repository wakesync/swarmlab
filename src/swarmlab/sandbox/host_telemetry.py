"""Best-effort host observations. Never use these to decide acceptance."""

import ctypes
import errno
import logging
import os
import platform
import struct
import sys
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from types import TracebackType
from typing import Self

from swarmlab.contracts.models import HostTelemetry

logger = logging.getLogger(__name__)

Target = tuple[int, int, Path, Path, str, str]
_EVENTS = {
    "instructions": (0, 1),
    "cycles": (0, 0),
    "l1i_read_misses": (3, 0x10001),
    "llc_read_misses": (3, 0x10002),
    "branch_instructions": (0, 4),
    "branch_misses": (0, 5),
}
_RESET, _ENABLE, _DISABLE = 0x2403, 0x2400, 0x2401


@cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.syscall.argtypes = [
        ctypes.c_long,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    return libc


def _open_event(tid: int, kind: int, config: int) -> int:
    number = {"x86_64": 298, "aarch64": 241}.get(platform.machine())
    if sys.platform != "linux" or not number:
        raise OSError(errno.ENOSYS, "unsupported platform")
    # PERF_ATTR_SIZE_VER0: both time fields; disabled and exclude_host only.
    attr = struct.pack("=II5Q16x", kind, 64, config, 0, 0, 3, 1 | (1 << 19))
    fd = int(_libc().syscall(number, attr, tid, -1, -1, 8))  # PERF_FLAG_FD_CLOEXEC
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    return fd


def _control(fd: int, op: int) -> None:
    import fcntl

    fcntl.ioctl(fd, op, 0)


def _read(directory: int, name: str) -> str:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("oversized observation")
    return data.decode(errors="replace")


def _snapshot(directory: int) -> dict[str, int]:
    def lines(name: str) -> list[str]:
        try:
            return _read(directory, name).splitlines()
        except (OSError, ValueError) as exc:
            logger.debug("cgroup telemetry read skipped for %s: %s", name, exc)
            return []

    result: dict[str, int] = {}
    for name, keys in (
        ("cpu.stat", ("usage_usec", "user_usec", "system_usec", "nr_throttled", "throttled_usec")),
        ("memory.events", ("oom", "oom_kill")),
    ):
        for line in lines(name):
            match line.split():
                case [key, value] if key in keys and value.isdecimal():
                    field = f"cpu_{key}" if name == "cpu.stat" else f"memory_{key}_events"
                    result[field] = int(value)
                case _:
                    pass
    for name in ("memory.peak", "memory.current"):
        values = lines(name)
        if values and values[0].isdecimal():
            result["memory_peak_bytes"] = int(values[0])
            break
    try:
        io = _read(directory, "io.stat")
    except (OSError, ValueError) as exc:
        logger.debug("cgroup telemetry read skipped for io.stat: %s", exc)
    else:
        result["io_read_bytes"] = result["io_write_bytes"] = 0
        for line in io.splitlines():
            for item in line.split()[1:]:
                key, _, value = item.partition("=")
                if key in ("rbytes", "wbytes") and value.isdecimal():
                    field = "io_read_bytes" if key == "rbytes" else "io_write_bytes"
                    result[field] += int(value)
    for resource in ("cpu", "memory", "io"):
        for line in lines(f"{resource}.pressure"):
            if line.startswith("some "):
                for item in line.split()[1:]:
                    if item.startswith("total=") and item[6:].isdecimal():
                        result[f"psi_{resource[:3]}_some_usec"] = int(item[6:])
    return result


def _metrics(events: list[tuple[str, int]]) -> dict[str, object]:
    counts: dict[str, int | None] = {}
    coverage: float | None = None
    for name, fd in events:
        raw, enabled, running = struct.unpack("=QQQ", os.read(fd, 24))
        previous = counts.setdefault(name, 0)
        if not enabled:  # Idle vCPU, not PMU starvation.
            continue
        coverage = min(1.0 if coverage is None else coverage, running / enabled)
        if not running or previous is None:
            counts[name] = None
        else:
            counts[name] = previous + (round(raw * enabled / running) if running < enabled else raw)

    def ratio(top: str, bottom: str, factor: int = 1) -> float | None:
        a, b = counts.get(top), counts.get(bottom)
        return a * factor / b if a is not None and b else None

    rate = ratio("branch_misses", "branch_instructions")
    available = any(value is not None for value in counts.values())
    if coverage is None and events:
        coverage = 1.0
    return {
        **counts,
        "pmu_available": available,
        "pmu_unavailable_reason": None if available else "not scheduled",
        "pmu_scope": "guest_only" if available else "none",
        "pmu_min_coverage": coverage,
        "pmu_multiplexed": coverage is not None and coverage < 1,
        "ipc": ratio("instructions", "cycles"),
        "l1i_mpki": ratio("l1i_read_misses", "instructions", 1000),
        "llc_mpki": ratio("llc_read_misses", "instructions", 1000),
        "branch_miss_rate": min(rate, 1.0) if rate is not None else None,
    }


def detect_telemetry_anomalies(
    telemetry: HostTelemetry, *, vm_wall_ms: float | None = None, verdict_passed: bool = False
) -> tuple[str, ...]:
    tags: list[str] = []
    if verdict_passed and telemetry.pmu_available and telemetry.instructions == 0:
        tags.append("zero_guest_instructions")
    if telemetry.memory_oom_kill_events:
        tags.append("cgroup_oom_kill")
    # Flag stalls above 20% of elapsed wall time and coverage below half.
    if vm_wall_ms and vm_wall_ms > 0 and (telemetry.psi_cpu_some_usec or 0) > vm_wall_ms * 200:
        tags.append("high_host_cpu_psi")
    if telemetry.pmu_min_coverage is not None and telemetry.pmu_min_coverage < 0.5:
        tags.append("pmu_low_coverage")
    return tuple(tags)


class HostTelemetryCollector:
    """Observe one jailed VM; ``enable_pmu=False`` keeps only cgroup and PSI deltas."""

    def __init__(
        self,
        target: Target | None,
        *,
        proc: Path = Path("/proc"),
        enable_pmu: bool = True,
    ) -> None:
        self.target = target
        self.proc = proc
        self.enable_pmu = enable_pmu
        self.stack = ExitStack()
        self.directory: int | None = None
        self.before: dict[str, int] = {}
        self.events: list[tuple[str, int]] = []
        reason = "unavailable" if enable_pmu else "disabled"
        # An attach failure overrides "disabled": it also explains missing cgroup data.
        self.fields: dict[str, object] = {} if enable_pmu else {"pmu_unavailable_reason": reason}
        self.telemetry = HostTelemetry(pmu_unavailable_reason=reason)

    def _failure(self, error: Exception) -> None:
        reason = type(error).__name__
        if isinstance(error, OSError) and error.errno:
            reason = errno.errorcode.get(error.errno, reason)
        self.fields["pmu_unavailable_reason"] = reason

    def _attach(self, target: Target) -> None:
        pid, start, path, root, parent, vm = target
        if (
            pid <= 0
            or not root.is_absolute()
            or path != root / parent / vm
            or any(not p or p in (".", "..") or "/" in p for p in (parent, vm))
            or root.resolve(strict=True) != root
        ):
            raise ValueError("invalid target")
        directory = None
        for component in (root, parent, vm):
            directory = os.open(component, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            self.stack.callback(os.close, directory)
        assert directory is not None
        process = self.proc / str(pid)

        def validate(cg: int) -> None:
            with (process / "stat").open("rb") as stat:
                observed = int(stat.read(4096).rsplit(b")", 1)[1].split()[19])
            if observed != start or str(pid) not in _read(cg, "cgroup.procs").split():
                raise ProcessLookupError(errno.ESRCH, "stale VMM")

        validate(directory)
        self.directory = directory
        if not self.enable_pmu:
            return
        tasks = process / "task"
        threads: list[Path] = []
        for task in tasks.iterdir():
            try:
                if task.name.isdecimal() and (task / "comm").read_bytes().startswith(b"fc_vcpu"):
                    threads.append(task)
            except OSError as exc:
                logger.debug("skipping unreadable vCPU task entry %s: %s", task, exc)
        self.fields["pmu_vcpu_threads"] = len(threads)
        if not threads:
            raise ProcessLookupError(errno.ESRCH, "no vCPU")
        pending: list[tuple[str, int]] = []
        with ExitStack() as opened:
            for task in threads:
                for name, event in _EVENTS.items():
                    fd = _open_event(int(task.name), *event)
                    opened.callback(os.close, fd)
                    pending.append((name, fd))
                if not (task / "comm").read_bytes().startswith(b"fc_vcpu"):
                    raise ProcessLookupError(errno.ESRCH, "stale thread")
            validate(directory)  # All FDs still disabled until identity is reconfirmed.
            self.stack.enter_context(opened.pop_all())
        self.events = pending

    def __enter__(self) -> Self:
        try:
            self._start()
        except BaseException:
            try:
                self.stack.close()
            except OSError as close_exc:
                logger.warning("host telemetry cleanup failed during __enter__: %s", close_exc)
            raise
        return self

    def _start(self) -> None:
        try:
            if sys.platform != "linux" or not self.target:
                raise OSError(errno.ENODEV, "no jailed target")
            self._attach(self.target)
        except Exception as exc:
            logger.debug("host telemetry attach failed: %s: %s", type(exc).__name__, exc)
            self._failure(exc)
        try:
            if self.directory is not None:
                self.before = _snapshot(self.directory)
            for _, fd in self.events:
                _control(fd, _RESET)
                _control(fd, _ENABLE)
        except Exception as exc:
            logger.warning("host telemetry start failed: %s: %s", type(exc).__name__, exc)
            self.events.clear()
            self._failure(exc)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if self.events:
                try:
                    for _, fd in self.events:
                        _control(fd, _DISABLE)
                    self.fields.update(_metrics(self.events))
                except Exception as exc:
                    logger.warning(
                        "host telemetry PMU disable/read failed: %s: %s",
                        type(exc).__name__,
                        exc,
                    )
                    self._failure(exc)
            if self.directory is not None:
                after = _snapshot(self.directory)
                self.fields["cgroup_available"] = bool(after)
                for key, value in after.items():
                    if key == "memory_peak_bytes":
                        self.fields[key] = max(self.before.get(key, 0), value)
                    elif key in self.before:
                        self.fields[key] = max(0, value - self.before[key])
            self.telemetry = HostTelemetry.model_validate(self.fields)
        except Exception as exc:
            # Observability must not replace a guest result or exception.
            logger.warning(
                "host telemetry collection failed during __exit__: %s: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
        finally:
            try:
                self.stack.close()
            except OSError as exc:
                logger.warning("host telemetry FD cleanup failed during __exit__: %s", exc)
