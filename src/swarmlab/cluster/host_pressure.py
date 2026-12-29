"""Bounded, non-blocking Linux PSI and load average host pressure sampler.

Reads ``/proc/pressure/{cpu,memory,io}`` (and optional cgroup v2 pressure files)
plus ``/proc/loadavg`` using pure stdlib non-blocking bounded reads, and maps
the metrics into deterministic integer basis points (``0..10000``) plus a
boolean ``saturated`` signal for spread scheduling.
"""

from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

__all__ = [
    "MAX_PRESSURE_BPS",
    "MAX_PROC_READ_BYTES",
    "HostPressureSnapshot",
    "compute_host_pressure",
    "parse_host_pressure",
    "sample_host_pressure",
    "sample_memory_io_psi",
]

MAX_PRESSURE_BPS = 10000
MAX_PROC_READ_BYTES = 4096
MAX_VCPUS = 65536
MAX_WIRE_KEYS = 64
_DECIMAL_RE = re.compile(r"[0-9]{1,20}(?:\.[0-9]{1,20})?")

_PSI_PERCENT_KEYS: tuple[str, ...] = (
    "cpu_some_avg10",
    "cpu_some_avg60",
    "mem_some_avg10",
    "mem_full_avg10",
    "io_some_avg10",
    "io_full_avg10",
)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool)")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _require_finite_nonneg_float(
    value: object,
    name: str,
    *,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite float (overflow)") from exc
    if not math.isfinite(as_float) or as_float < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    if maximum is not None and as_float > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return as_float


def _clamp_psi_pct(value: object, name: str) -> float:
    raw = _require_finite_nonneg_float(value, name)
    return min(100.0, raw)


@dataclass(frozen=True)
class HostPressureSnapshot:
    """Point-in-time host PSI and load pressure summary."""

    available: bool
    cpu_some_avg10: float = 0.0
    cpu_some_avg60: float = 0.0
    mem_some_avg10: float = 0.0
    mem_full_avg10: float = 0.0
    io_some_avg10: float = 0.0
    io_full_avg10: float = 0.0
    load1: float = 0.0
    vcpus: int = 1
    pressure_bps: int = 0
    saturated: bool = False

    def __post_init__(self) -> None:
        _require_bool(self.available, "available")
        _require_finite_nonneg_float(self.cpu_some_avg10, "cpu_some_avg10", maximum=100.0)
        _require_finite_nonneg_float(self.cpu_some_avg60, "cpu_some_avg60", maximum=100.0)
        _require_finite_nonneg_float(self.mem_some_avg10, "mem_some_avg10", maximum=100.0)
        _require_finite_nonneg_float(self.mem_full_avg10, "mem_full_avg10", maximum=100.0)
        _require_finite_nonneg_float(self.io_some_avg10, "io_some_avg10", maximum=100.0)
        _require_finite_nonneg_float(self.io_full_avg10, "io_full_avg10", maximum=100.0)
        _require_finite_nonneg_float(self.load1, "load1")
        _require_int(self.vcpus, "vcpus", minimum=1, maximum=MAX_VCPUS)
        _require_int(self.pressure_bps, "pressure_bps", minimum=0, maximum=MAX_PRESSURE_BPS)
        _require_bool(self.saturated, "saturated")
        if not self.available:
            if self.pressure_bps != 0:
                raise ValueError("pressure_bps must be 0 when available is false")
            if self.saturated:
                raise ValueError("saturated must be false when available is false")

    def to_dict(self) -> dict[str, object]:
        """Serialize into the canonical ``/v1/health`` ``host_pressure`` wire shape."""
        return {
            "available": self.available,
            "cpu_some_avg10": self.cpu_some_avg10,
            "cpu_some_avg60": self.cpu_some_avg60,
            "mem_some_avg10": self.mem_some_avg10,
            "mem_full_avg10": self.mem_full_avg10,
            "io_some_avg10": self.io_some_avg10,
            "io_full_avg10": self.io_full_avg10,
            "load1": self.load1,
            "vcpus": self.vcpus,
            "pressure_bps": self.pressure_bps,
            "saturated": self.saturated,
        }


def compute_host_pressure(
    *,
    available: bool,
    cpu_some_avg10: float = 0.0,
    cpu_some_avg60: float = 0.0,
    mem_some_avg10: float = 0.0,
    mem_full_avg10: float = 0.0,
    io_some_avg10: float = 0.0,
    io_full_avg10: float = 0.0,
    load1: float = 0.0,
    vcpus: int = 1,
) -> HostPressureSnapshot:
    """Compute exact integer ``pressure_bps`` (0..10000) and ``saturated`` flag."""
    avail = _require_bool(available, "available")
    vcpus_clean = _require_int(vcpus, "vcpus", minimum=1, maximum=MAX_VCPUS)
    load1_clean = _require_finite_nonneg_float(load1, "load1")

    if not avail:
        return HostPressureSnapshot(
            available=False,
            cpu_some_avg10=0.0,
            cpu_some_avg60=0.0,
            mem_some_avg10=0.0,
            mem_full_avg10=0.0,
            io_some_avg10=0.0,
            io_full_avg10=0.0,
            load1=load1_clean,
            vcpus=vcpus_clean,
            pressure_bps=0,
            saturated=False,
        )

    cpu_some = _clamp_psi_pct(cpu_some_avg10, "cpu_some_avg10")
    cpu_some_60 = _clamp_psi_pct(cpu_some_avg60, "cpu_some_avg60")
    mem_some = _clamp_psi_pct(mem_some_avg10, "mem_some_avg10")
    mem_full = _clamp_psi_pct(mem_full_avg10, "mem_full_avg10")
    io_some = _clamp_psi_pct(io_some_avg10, "io_some_avg10")
    io_full = _clamp_psi_pct(io_full_avg10, "io_full_avg10")

    mem_full_bps = min(MAX_PRESSURE_BPS, round(mem_full * 200))
    cpu_some_bps = min(MAX_PRESSURE_BPS, round(cpu_some * 100))
    mem_some_bps = min(MAX_PRESSURE_BPS, round(mem_some * 125))
    io_full_bps = min(MAX_PRESSURE_BPS, round(io_full * 150))
    io_some_bps = min(MAX_PRESSURE_BPS, round(io_some * 75))
    try:
        load_ratio = load1_clean / vcpus_clean
    except OverflowError:
        load_ratio = 0.0
    # Clamp excess before scaling so huge finite load1 (e.g. 1e308) cannot overflow float to inf.
    load_excess = min(MAX_PRESSURE_BPS / 4000.0, max(0.0, load_ratio - 0.85))
    load_bps = min(MAX_PRESSURE_BPS, round(load_excess * 4000))

    pressure_bps = max(
        mem_full_bps,
        cpu_some_bps,
        mem_some_bps,
        io_full_bps,
        io_some_bps,
        load_bps,
    )
    saturated = (
        (mem_full >= 25.0) or (cpu_some >= 80.0) or (io_full >= 50.0) or (pressure_bps >= 8000)
    )

    return HostPressureSnapshot(
        available=True,
        cpu_some_avg10=cpu_some,
        cpu_some_avg60=cpu_some_60,
        mem_some_avg10=mem_some,
        mem_full_avg10=mem_full,
        io_some_avg10=io_some,
        io_full_avg10=io_full,
        load1=load1_clean,
        vcpus=vcpus_clean,
        pressure_bps=pressure_bps,
        saturated=saturated,
    )


def _read_bounded_text(path: Path) -> str | None:
    """Non-blocking, symlink-safe, strictly bounded read of a procfs or cgroup file.

    These files report ``st_size == 0``, so only the bytes read can show an oversized one.
    That is refused: a cut line could still parse as a smaller number.
    """
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
    except (OSError, ValueError):
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        chunks: list[bytes] = []
        remaining = MAX_PROC_READ_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    if remaining <= 0:
        return None
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError:
        return None


def _parse_decimal(raw: str) -> float | None:
    """The kernel prints plain decimals. ``float`` alone would also take ``1_0`` or ``nan``."""
    return float(raw) if _DECIMAL_RE.fullmatch(raw) else None


def _parse_psi_float(raw: str) -> float | None:
    val = _parse_decimal(raw)
    return None if val is None else min(100.0, val)


def _parse_psi_text(text: str) -> tuple[float, float, float] | None:
    """Parse Linux PSI file into ``(some_avg10, some_avg60, full_avg10)``.

    Returns ``None`` if the file is malformed, repeats a line or key, or lacks a
    valid ``some avg10`` entry. Missing ``full`` lines (normal for ``/proc/pressure/cpu`` on older
    kernels) default ``full_avg10`` to ``0.0``.
    """
    some_avg10: float | None = None
    some_avg60: float | None = None
    full_avg10: float = 0.0
    saw_full = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        kind = parts[0]
        if kind not in {"some", "full"}:
            return None
        if saw_full if kind == "full" else some_avg10 is not None:
            return None
        kv: dict[str, str] = {}
        for token in parts[1:]:
            if "=" not in token:
                return None
            key, val = token.split("=", 1)
            if key in kv:
                return None
            kv[key] = val
        if kind == "some":
            if "avg10" not in kv:
                return None
            parsed_10 = _parse_psi_float(kv["avg10"])
            if parsed_10 is None:
                return None
            some_avg10 = parsed_10
            if "avg60" in kv:
                parsed_60 = _parse_psi_float(kv["avg60"])
                if parsed_60 is None:
                    return None
                some_avg60 = parsed_60
            else:
                some_avg60 = 0.0
        else:
            if "avg10" not in kv:
                return None
            parsed_full_10 = _parse_psi_float(kv["avg10"])
            if parsed_full_10 is None:
                return None
            full_avg10 = parsed_full_10
            saw_full = True

    if some_avg10 is None:
        return None
    return (some_avg10, 0.0 if some_avg60 is None else some_avg60, full_avg10 if saw_full else 0.0)


def _read_psi_file(path: Path) -> tuple[float, float, float] | None:
    text = _read_bounded_text(path)
    if text is None:
        return None
    return _parse_psi_text(text)


def _read_load1(path: Path) -> float:
    text = _read_bounded_text(path)
    if text is None:
        return 0.0
    tokens = text.split()
    if not tokens:
        return 0.0
    val = _parse_decimal(tokens[0])
    return 0.0 if val is None else val


def _merge_psi(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
) -> tuple[float, float, float] | None:
    if a is None:
        return b
    if b is None:
        return a
    return (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))


def sample_host_pressure(
    *,
    proc_root: Path | str = Path("/proc"),
    cgroup_dir: Path | str | None = None,
    vcpus: int | None = None,
) -> HostPressureSnapshot:
    """Sample host PSI and 1-minute load average without blocking or subprocesses.

    Degrades cleanly to ``available=False, pressure_bps=0, saturated=False``
    when ``/proc/pressure/*`` (and optional ``cgroup_dir``) are missing,
    unreadable, or encounter an unexpected sampling or parsing error.
    """
    explicit_vcpus = (
        None if vcpus is None else _require_int(vcpus, "vcpus", minimum=1, maximum=MAX_VCPUS)
    )
    try:
        proc_path = Path(proc_root)
        vcpu_count = (
            min(MAX_VCPUS, max(1, os.cpu_count() or 1))
            if explicit_vcpus is None
            else explicit_vcpus
        )

        pressure_dir = proc_path / "pressure"
        cpu_psi = _read_psi_file(pressure_dir / "cpu")
        mem_psi = _read_psi_file(pressure_dir / "memory")
        io_psi = _read_psi_file(pressure_dir / "io")

        if cgroup_dir is not None:
            cg_path = Path(cgroup_dir)
            cpu_psi = _merge_psi(cpu_psi, _read_psi_file(cg_path / "cpu.pressure"))
            mem_psi = _merge_psi(mem_psi, _read_psi_file(cg_path / "memory.pressure"))
            io_psi = _merge_psi(io_psi, _read_psi_file(cg_path / "io.pressure"))

        load1 = _read_load1(proc_path / "loadavg")
        available = any(item is not None for item in (cpu_psi, mem_psi, io_psi))

        if not available:
            return compute_host_pressure(
                available=False,
                load1=load1,
                vcpus=vcpu_count,
            )

        return compute_host_pressure(
            available=True,
            cpu_some_avg10=cpu_psi[0] if cpu_psi is not None else 0.0,
            cpu_some_avg60=cpu_psi[1] if cpu_psi is not None else 0.0,
            mem_some_avg10=mem_psi[0] if mem_psi is not None else 0.0,
            mem_full_avg10=mem_psi[2] if mem_psi is not None else 0.0,
            io_some_avg10=io_psi[0] if io_psi is not None else 0.0,
            io_full_avg10=io_psi[2] if io_psi is not None else 0.0,
            load1=load1,
            vcpus=vcpu_count,
        )
    except Exception:
        return HostPressureSnapshot(
            available=False,
            vcpus=1 if explicit_vcpus is None else explicit_vcpus,
        )


def sample_memory_io_psi(
    proc_root: Path | str = Path("/proc"),
) -> tuple[float, float, float] | None:
    """Return avg10 ``(memory some, io some, io full)``, or None unless both files parse.

    ``sample_host_pressure`` reports a missing file as zero pressure. Hibernation must
    treat it as missing telemetry instead.
    """
    pressure_dir = Path(proc_root) / "pressure"
    mem_psi = _read_psi_file(pressure_dir / "memory")
    io_psi = _read_psi_file(pressure_dir / "io")
    if mem_psi is None or io_psi is None:
        return None
    return mem_psi[0], io_psi[0], io_psi[2]


def parse_host_pressure(raw: object) -> tuple[int, bool]:
    """Strictly validate a worker ``/v1/health`` ``host_pressure`` object.

    Returns ``(pressure_bps, saturated)``. Explicit ``None``/``null``,
    contradictory ``available: false`` payloads (non-zero ``pressure_bps`` or
    ``saturated: true``), and malformed payloads (wrong types, booleans as ints,
    NaN/Inf, out-of-range values) raise ``ValueError``. Legacy workers that omit
    the ``host_pressure`` key entirely are defaulted at the health-payload
    boundary.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("host_pressure must be a JSON object")
    raw_map = cast(Mapping[object, object], raw)
    if len(raw_map) > MAX_WIRE_KEYS:
        raise ValueError(f"host_pressure must have at most {MAX_WIRE_KEYS} keys")
    if not all(isinstance(k, str) for k in raw_map):
        raise ValueError("host_pressure keys must be strings")
    obj = cast(Mapping[str, object], raw_map)

    available = True
    if "available" in obj:
        available = _require_bool(obj["available"], "host_pressure.available")

    for key in _PSI_PERCENT_KEYS:
        if key in obj:
            _require_finite_nonneg_float(obj[key], f"host_pressure.{key}", maximum=100.0)
    if "load1" in obj:
        _require_finite_nonneg_float(obj["load1"], "host_pressure.load1")
    if "vcpus" in obj:
        _require_int(obj["vcpus"], "host_pressure.vcpus", minimum=1, maximum=MAX_VCPUS)

    if not available:
        if "pressure_bps" in obj:
            unavailable_bps = _require_int(
                obj["pressure_bps"],
                "host_pressure.pressure_bps",
                minimum=0,
                maximum=MAX_PRESSURE_BPS,
            )
            if unavailable_bps != 0:
                raise ValueError("host_pressure.pressure_bps must be 0 when available is false")
        if "saturated" in obj:
            unavailable_sat = _require_bool(obj["saturated"], "host_pressure.saturated")
            if unavailable_sat:
                raise ValueError("host_pressure.saturated must be false when available is false")
        return (0, False)

    if "pressure_bps" not in obj:
        raise ValueError("host_pressure.pressure_bps is required when available is true")
    if "saturated" not in obj:
        raise ValueError("host_pressure.saturated is required when available is true")

    pressure_bps = _require_int(
        obj["pressure_bps"],
        "host_pressure.pressure_bps",
        minimum=0,
        maximum=MAX_PRESSURE_BPS,
    )
    saturated = _require_bool(obj["saturated"], "host_pressure.saturated")
    return (pressure_bps, saturated)
