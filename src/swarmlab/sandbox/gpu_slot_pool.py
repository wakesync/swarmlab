"""Process-local GPU admission and per-launch device selectors (not a device ACL).

For non-passthrough Firecracker, quarantine only exposed leases with failed or
unverified teardown (including wedged runners), never preflight errors or clean timeouts.
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from swarmlab.sandbox import _bounded as bounds


class GpuDiscoveryError(RuntimeError):
    pass


class GpuPoolExhausted(RuntimeError):
    pass


MAX_GPU_ENTRIES = 4096
MAX_GPU_BYTES = 1 << 20
MAX_GPU_NUMBER = 2**31 - 1


def _natural(value: int, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= MAX_GPU_NUMBER:
        raise ValueError(f"expected integer >= {minimum}")


@dataclass(frozen=True)
class GpuDeviceSpec:
    index: int
    uuid: str
    name: str
    vram_mib: int
    compute_capability: str = ""
    pci_bus_id: str = ""

    def __post_init__(self) -> None:
        _natural(self.index)
        _natural(self.vram_mib, 1)
        for text in (self.uuid, self.name, self.compute_capability, self.pci_bus_id):
            if type(text) is not str or (text and not text.isprintable()):
                raise ValueError("invalid GPU metadata")
        if not self.name.strip() or not re.fullmatch(r"[A-Za-z0-9_.-]+", self.uuid):
            raise ValueError("invalid GPU name or UUID")
        if self.pci_bus_id and not re.fullmatch(
            r"(?:[\da-fA-F]{4,8}:)?[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7]", self.pci_bus_id, re.ASCII
        ):
            raise ValueError("invalid PCI bus ID")
        if self.compute_capability and not re.fullmatch(r"[0-9]+\.[0-9]+", self.compute_capability):
            raise ValueError("invalid compute capability")

    @property
    def selector(self) -> str:
        return (
            self.uuid
            if re.fullmatch("GPU-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", self.uuid)
            else str(self.index)
        )


def _validated(devices: Sequence[GpuDeviceSpec]) -> tuple[GpuDeviceSpec, ...]:
    if (
        not devices
        or len(devices) > MAX_GPU_ENTRIES
        or len({d.index for d in devices}) != len(devices)
        or len({d.uuid.lower() for d in devices}) != len(devices)
    ):
        raise ValueError("empty or duplicate GPU inventory")
    return tuple(sorted(devices, key=lambda d: d.index))


def _number(text: str) -> int:
    if not re.fullmatch("[0-9]+", text):
        raise ValueError("invalid GPU number")
    return int(text)


def parse_nvidia_smi_csv(stdout: str) -> tuple[GpuDeviceSpec, ...]:
    devices: list[GpuDeviceSpec] = []
    try:
        if len(stdout) > MAX_GPU_BYTES or len(stdout.encode()) > MAX_GPU_BYTES:
            raise ValueError("inventory too large")
        for row in csv.reader(io.StringIO(stdout), skipinitialspace=True, strict=True):
            index, uid, name, mem, cap, bus = (v.strip(" ") for v in row)
            device = GpuDeviceSpec(_number(index), uid, name, _number(mem), cap, bus)
            if device.selector != uid or not uid.startswith("GPU-") or not cap or not bus:
                raise ValueError("incomplete GPU inventory")
            if len(devices) >= MAX_GPU_ENTRIES:
                raise ValueError("too many GPUs")
            devices.append(device)
        return _validated(devices)
    except (ValueError, csv.Error, TypeError) as exc:
        raise GpuDiscoveryError("invalid nvidia-smi output") from exc


def discover_nvidia_gpus(
    runner: Callable[..., subprocess.CompletedProcess[str]] = bounds.run,
) -> tuple[GpuDeviceSpec, ...]:
    try:
        result = runner(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,compute_cap,pci.bus_id",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        result.check_returncode()
        return parse_nvidia_smi_csv(result.stdout)
    except GpuDiscoveryError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise GpuDiscoveryError("nvidia-smi discovery failed") from exc


def parse_gpu_device_specs(raw_specs: Sequence[str]) -> tuple[GpuDeviceSpec, ...]:
    """Bare indices use a conservative 1 MiB placeholder, not an inferred capacity."""
    if len(raw_specs) > MAX_GPU_ENTRIES:
        raise ValueError("oversized inventory")
    total = 0
    devices: list[GpuDeviceSpec] = []
    for raw in raw_specs:
        if len(raw) > MAX_GPU_BYTES:
            raise ValueError("oversized inventory")
        total += len(raw.encode())
        if total > MAX_GPU_BYTES:
            raise ValueError("oversized inventory")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
            raise ValueError("control character in GPU specification")
        for spec in raw.split(","):
            if len(devices) >= MAX_GPU_ENTRIES:
                raise ValueError("too many GPUs")
            parts = spec.strip(" ").split(":", 5)
            index = _number(parts[0])
            if len(parts) == 1:
                devices.append(GpuDeviceSpec(index, f"index-{index}", "unknown", 1))
            else:
                _, uid, name, mem, cap, bus = ([*parts, "", ""])[:6]
                devices.append(GpuDeviceSpec(index, uid, name, _number(mem), cap, bus))
    return _validated(devices)


@dataclass(frozen=True)
class GpuLease:
    lease_id: str
    devices: tuple[GpuDeviceSpec, ...]
    acquired_at: float
    owner: str


class GpuSlotPool:
    def __init__(self, devices: Sequence[GpuDeviceSpec]) -> None:
        self._devices = _validated(devices)
        self._indices = {d.index for d in self._devices}
        self._lock = threading.Lock()
        self._active: dict[int, GpuLease] = {}
        self._quarantine: dict[int, str] = {}

    def _free(self, minimum: int) -> list[GpuDeviceSpec]:
        return [
            d
            for d in self._devices
            if d.index not in self._active
            and d.index not in self._quarantine
            and d.vram_mib >= minimum
        ]

    def reserve(self, count: int = 1, *, min_vram_mib: int = 0, owner: str = "") -> GpuLease:
        _natural(count, 1)
        _natural(min_vram_mib)
        with self._lock:
            devices = tuple(self._free(min_vram_mib)[:count])
            if len(devices) != count:
                raise GpuPoolExhausted("no suitable GPU slots")
            lease = GpuLease(uuid.uuid4().hex, devices, time.monotonic(), owner)
            for d in devices:
                self._active[d.index] = lease
            return lease

    def _check(self, lease: GpuLease) -> None:
        if not lease.devices or any(self._active.get(d.index) is not lease for d in lease.devices):
            raise ValueError("unknown, forged or released GPU lease")

    def release(
        self, lease: GpuLease, *, dirty: bool = False, fault_reason: str | None = None
    ) -> None:
        """Only the original live lease is accepted. Duplicate releases raise ValueError."""
        with self._lock:
            self._check(lease)
            for d in lease.devices:
                if dirty:
                    self._quarantine[d.index] = fault_reason or "unclean release"
                del self._active[d.index]

    def quarantine(self, index: int, reason: str) -> None:
        _natural(index)
        if type(reason) is not str or not reason.isprintable() or not reason.strip():
            raise ValueError("invalid quarantine reason")
        with self._lock:
            if index not in self._indices:
                raise ValueError("unknown GPU")
            self._quarantine[index] = reason.strip()

    def clear_quarantine(self, index: int) -> None:
        """Operator only, after reset and hardware validation."""
        _natural(index)
        with self._lock:
            if index not in self._indices or index in self._active:
                raise ValueError("unknown or leased GPU")
            self._quarantine.pop(index, None)

    def isolation_env(self, lease: GpuLease) -> dict[str, str]:
        with self._lock:
            self._check(lease)
        visible = ",".join(d.selector for d in lease.devices)
        return {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": visible,
            "NVIDIA_VISIBLE_DEVICES": visible,
            "SWARMLAB_GPU_INDICES": ",".join(str(d.index) for d in lease.devices),
            "SWARMLAB_GPU_UUIDS": ",".join(d.uuid for d in lease.devices),
        }

    def oci_cdi_devices(self, lease: GpuLease) -> tuple[str, ...]:
        with self._lock:
            self._check(lease)
        return tuple(f"nvidia.com/gpu={d.selector}" for d in lease.devices)

    def supports_vram(self, minimum: int) -> bool:
        _natural(minimum)
        return any(d.vram_mib >= minimum for d in self._devices)

    def health_snapshot(self, *, min_vram_mib: int = 0) -> dict[str, object]:
        _natural(min_vram_mib)
        with self._lock:
            return dict(
                gpu_slots=len(self._devices),
                available_gpu_slots=len(self._free(min_vram_mib)),
                active_gpu_slots=len(self._active),
                quarantined_gpu_slots=len(self._quarantine),
                quarantined_gpus=self._quarantine.copy(),
                gpu_devices=[asdict(d) for d in self._devices],
            )
