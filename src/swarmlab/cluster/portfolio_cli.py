"""Runnable 24/7 portfolio supervisor daemon CLI and authenticated HTTP control server.

Composes ``WorkerRegistry``, ``WorkerHealthPoller``, ``RouterHeadroomProbe``, and
``PortfolioSupervisor`` into a Layer-2 daemon process with declarative JSON
manifests, pluggable dispatch runners, atomic state persistence, and a bounded
local/cluster HTTP control plane.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hmac
import ipaddress
import json
import math
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import FrameType
from typing import Any, cast
from urllib.parse import urlsplit

from swarmlab.cluster.portfolio_daemon import (
    DispatchedSlot,
    PortfolioSupervisor,
    RouterHeadroomProbe,
    RouterHeadroomSnapshot,
    SupervisorTickResult,
    WorkerHealthPoller,
)
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.cluster.service_guard import BoundedThreadingHTTPServer, is_loopback_host
from swarmlab.core.portfolio import HillSpec, InferenceTier, PoolHeadroom

__all__ = [
    "MAX_CONTROL_BODY_BYTES",
    "MAX_MANIFEST_BYTES",
    "DispatchExecutor",
    "DryRunDispatchRunner",
    "HillConfig",
    "PortfolioControlServer",
    "PortfolioDaemonApp",
    "PortfolioManifest",
    "SubprocessDispatchRunner",
    "WorkerBootstrap",
    "build_parser",
    "load_manifest",
    "main",
]

MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_CONTROL_BODY_BYTES = 64 * 1024
DEFAULT_CONTROL_MAX_CONNECTIONS = 32
DEFAULT_WORKER_TOKEN_ENV = "SWARMLAB_WORKER_TOKEN"
DEFAULT_CONTROL_TOKEN_ENV = "SWARMLAB_CONTROL_TOKEN"
DEFAULT_ROUTER_TOKEN_ENV = "SWARMLAB_ROUTER_TOKEN"

_MANIFEST_KEYS = frozenset(
    {
        "hills",
        "workers",
        "router_url",
        "worker_ttl_s",
        "poll_interval_s",
        "tick_interval_s",
        "safety_margin",
    }
)
_HILL_KEYS = frozenset(
    {
        "hill_id",
        "problem_id",
        "required_hardware",
        "required_tags",
        "inference_tier",
        "min_slots",
        "max_slots",
        "priority",
        "paused",
        "stall_pause_threshold",
        "problem_path",
        "repo_path",
        "ledger_dir",
        "extra_args",
    }
)
_WORKER_KEYS = frozenset(
    {
        "worker_id",
        "url",
        "hardware",
        "tags",
        "max_slots",
        "witness_only",
        "metadata",
    }
)
_VALID_TIERS: frozenset[str] = frozenset({"frontier", "oss", "any"})


def _reject_nonfinite(token: str) -> object:
    raise ValueError(f"non-finite JSON constant not permitted: {token!r}")


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    raw = cast(Mapping[object, object], value)
    if not all(isinstance(k, str) for k in raw):
        raise ValueError(f"{name} keys must be strings")
    return cast(Mapping[str, object], raw)


def _check_allowed_keys(obj: Mapping[str, object], allowed: frozenset[str], name: str) -> None:
    extra = set(obj.keys()) - allowed
    if extra:
        raise ValueError(f"{name} contains unsupported keys: {sorted(extra)}")


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _require_optional_path_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _require_nonempty_str(value, name)


def _require_str_no_nul(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL bytes")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool)")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _require_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return result


def _require_tags(value: object, name: str) -> frozenset[str]:
    if isinstance(value, frozenset):
        items: Sequence[object] | frozenset[object] = cast(frozenset[object], value)
    elif isinstance(value, (list, tuple)):
        items = cast(Sequence[object], value)
    else:
        raise ValueError(f"{name} must be a list of strings")
    tags: set[str] = set()
    for item in items:
        tags.add(_require_nonempty_str(item, f"{name} item"))
    return frozenset(tags)


def _require_extra_args(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list of strings")
    return tuple(
        _require_str_no_nul(item, f"{name} item") for item in cast(Sequence[object], value)
    )


def _require_metadata(value: object, name: str) -> dict[str, str]:
    mapping = _require_mapping(value, name)
    clean: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(v, str):
            raise ValueError(f"{name} values must be strings")
        clean[k] = v
    return clean


def _require_inference_tier(value: object, name: str) -> InferenceTier:
    if not isinstance(value, str) or value not in _VALID_TIERS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_TIERS)}, got {value!r}")
    return cast(InferenceTier, value)


def _validate_http_url(value: object, name: str = "url") -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty http or https URL")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value) or "\\" in value:
        raise ValueError(f"{name} must not contain whitespace, control characters, or backslashes")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"{name} scheme must be http or https, got {parts.scheme!r}")
    if not parts.hostname:
        raise ValueError(f"{name} must include a valid hostname")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{name} must not embed credentials")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"{name} has invalid port: {exc}") from exc
    if port == 0:
        raise ValueError(f"{name} port must not be 0")
    return value


def _validate_control_token(token: object) -> bytes | None:
    if token is None:
        return None
    if not isinstance(token, str) or not token or token != token.strip():
        raise ValueError("control token must be a non-empty string without surrounding whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in token):
        raise ValueError("control token must not contain control characters")
    return token.encode("utf-8")


@dataclass(frozen=True)
class HillConfig:
    """Declarative configuration and dispatch metadata for one optimization hill."""

    hill_id: str
    problem_id: str
    required_hardware: str = "cpu"
    required_tags: frozenset[str] = frozenset()
    inference_tier: InferenceTier = "any"
    min_slots: int = 0
    max_slots: int = 8
    priority: int = 1
    paused: bool = False
    stall_pause_threshold: int = 12
    problem_path: str | None = None
    repo_path: str | None = None
    ledger_dir: str | None = None
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str(self.hill_id, "hill_id")
        _require_nonempty_str(self.problem_id, "problem_id")
        _require_nonempty_str(self.required_hardware, "required_hardware")
        tags = _require_tags(self.required_tags, "required_tags")
        object.__setattr__(self, "required_tags", tags)
        _require_inference_tier(self.inference_tier, "inference_tier")
        min_slots = _require_int(self.min_slots, "min_slots", minimum=0)
        max_slots = _require_int(self.max_slots, "max_slots", minimum=0)
        if max_slots < min_slots:
            raise ValueError(f"max_slots ({max_slots}) must be >= min_slots ({min_slots})")
        _require_int(self.priority, "priority", minimum=1, maximum=100)
        _require_bool(self.paused, "paused")
        _require_int(self.stall_pause_threshold, "stall_pause_threshold", minimum=1)
        _require_optional_path_str(self.problem_path, "problem_path")
        _require_optional_path_str(self.repo_path, "repo_path")
        _require_optional_path_str(self.ledger_dir, "ledger_dir")
        args = _require_extra_args(self.extra_args, "extra_args")
        object.__setattr__(self, "extra_args", args)
        # Verify HillSpec construction eagerly so manifest errors surface on load.
        self.to_hill_spec()

    def to_hill_spec(self) -> HillSpec:
        """Build a validated Layer-0 ``HillSpec`` from this configuration."""
        return HillSpec(
            hill_id=self.hill_id,
            problem_id=self.problem_id,
            required_hardware=self.required_hardware,
            required_tags=self.required_tags,
            min_slots=self.min_slots,
            max_slots=self.max_slots,
            priority=self.priority,
            paused=self.paused,
            stall_pause_threshold=self.stall_pause_threshold,
            inference_tier=self.inference_tier,
        )


def _validate_metadata_pairs(value: object) -> tuple[tuple[str, str], ...]:
    if isinstance(value, Mapping):
        meta_dict = _require_metadata(cast(object, value), "metadata")
        return tuple(sorted(meta_dict.items()))
    if isinstance(value, tuple):
        pairs: list[tuple[str, str]] = []
        for item in cast(tuple[object, ...], value):
            if not isinstance(item, tuple):
                raise ValueError("metadata entries must be (str, str) pairs")
            pair = cast(tuple[object, ...], item)
            if len(pair) != 2 or not isinstance(pair[0], str) or not isinstance(pair[1], str):
                raise ValueError("metadata entries must be (str, str) pairs")
            pairs.append((pair[0], pair[1]))
        return tuple(sorted(pairs))
    raise ValueError("metadata must be a mapping or tuple of (str, str) pairs")


def _validate_tuple_of[T](value: object, item_type: type[T], name: str) -> tuple[T, ...]:
    if not isinstance(value, tuple):
        raise ValueError(f"{name} must be a tuple of {item_type.__name__}")
    items: list[T] = []
    for entry in cast(tuple[object, ...], value):
        if not isinstance(entry, item_type):
            raise ValueError(f"{name} entries must be {item_type.__name__} instances")
        items.append(entry)
    return tuple(items)


@dataclass(frozen=True)
class WorkerBootstrap:
    """Declarative bootstrap entry for an initially known cluster worker."""

    worker_id: str
    url: str
    hardware: str = "cpu"
    tags: frozenset[str] = frozenset()
    max_slots: int = 1
    witness_only: bool = False
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str(self.worker_id, "worker_id")
        _validate_http_url(self.url, "url")
        _require_nonempty_str(self.hardware, "hardware")
        tags = _require_tags(self.tags, "tags")
        object.__setattr__(self, "tags", tags)
        _require_int(self.max_slots, "max_slots", minimum=0)
        _require_bool(self.witness_only, "witness_only")
        object.__setattr__(self, "metadata", _validate_metadata_pairs(self.metadata))
        self.to_worker_record()

    def to_worker_record(self, *, last_heartbeat_s: float = 0.0) -> WorkerRecord:
        """Build a validated ``WorkerRecord`` for registry bootstrap."""
        return WorkerRecord(
            worker_id=self.worker_id,
            url=self.url,
            hardware=self.hardware,
            tags=self.tags,
            max_slots=self.max_slots,
            active_slots=0,
            witness_only=self.witness_only,
            draining=False,
            last_heartbeat_s=last_heartbeat_s,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class PortfolioManifest:
    """Validated declarative manifest for a 24/7 portfolio supervisor daemon."""

    hills: tuple[HillConfig, ...]
    workers: tuple[WorkerBootstrap, ...] = ()
    router_url: str | None = None
    worker_ttl_s: float = 60.0
    poll_interval_s: float = 15.0
    tick_interval_s: float = 5.0
    safety_margin: int = 0

    def __post_init__(self) -> None:
        hills = _validate_tuple_of(self.hills, HillConfig, "hills")
        seen_hills: set[str] = set()
        for hill in hills:
            if hill.hill_id in seen_hills:
                raise ValueError(f"duplicate hill_id in manifest: {hill.hill_id!r}")
            seen_hills.add(hill.hill_id)

        workers = _validate_tuple_of(self.workers, WorkerBootstrap, "workers")
        seen_workers: set[str] = set()
        for worker in workers:
            if worker.worker_id in seen_workers:
                raise ValueError(f"duplicate worker_id in manifest: {worker.worker_id!r}")
            seen_workers.add(worker.worker_id)

        if self.router_url is not None:
            _validate_http_url(self.router_url, "router_url")
        object.__setattr__(
            self, "worker_ttl_s", _require_positive_float(self.worker_ttl_s, "worker_ttl_s")
        )
        object.__setattr__(
            self,
            "poll_interval_s",
            _require_positive_float(self.poll_interval_s, "poll_interval_s"),
        )
        object.__setattr__(
            self,
            "tick_interval_s",
            _require_positive_float(self.tick_interval_s, "tick_interval_s"),
        )
        _require_int(self.safety_margin, "safety_margin", minimum=0)


def _read_bounded_regular_file(path: Path | str, *, max_bytes: int, label: str) -> bytes:
    source = Path(path)
    if source.is_symlink():
        raise ValueError(f"refusing symlink {label} path: {source}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(source, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"refusing symlink {label} path: {source}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} path must be a regular file: {source}")
        if st.st_size > max_bytes:
            raise ValueError(f"{label} file exceeds maximum size ({max_bytes} bytes)")
        handle = os.fdopen(fd, "rb")
        fd = -1
        with handle:
            raw = handle.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(f"{label} file exceeds maximum size ({max_bytes} bytes)")
    return raw


def _parse_hill_config(entry: object, index: int) -> HillConfig:
    data = _require_mapping(entry, f"hills[{index}]")
    _check_allowed_keys(data, _HILL_KEYS, f"hills[{index}]")
    if "hill_id" not in data:
        raise ValueError(f"hills[{index}] missing required key 'hill_id'")
    if "problem_id" not in data:
        raise ValueError(f"hills[{index}] missing required key 'problem_id'")
    return HillConfig(
        hill_id=_require_nonempty_str(data["hill_id"], f"hills[{index}].hill_id"),
        problem_id=_require_nonempty_str(data["problem_id"], f"hills[{index}].problem_id"),
        required_hardware=_require_nonempty_str(
            data.get("required_hardware", "cpu"), f"hills[{index}].required_hardware"
        ),
        required_tags=_require_tags(data.get("required_tags", []), f"hills[{index}].required_tags"),
        inference_tier=_require_inference_tier(
            data.get("inference_tier", "any"), f"hills[{index}].inference_tier"
        ),
        min_slots=_require_int(data.get("min_slots", 0), f"hills[{index}].min_slots", minimum=0),
        max_slots=_require_int(data.get("max_slots", 8), f"hills[{index}].max_slots", minimum=0),
        priority=_require_int(
            data.get("priority", 1), f"hills[{index}].priority", minimum=1, maximum=100
        ),
        paused=_require_bool(data.get("paused", False), f"hills[{index}].paused"),
        stall_pause_threshold=_require_int(
            data.get("stall_pause_threshold", 12),
            f"hills[{index}].stall_pause_threshold",
            minimum=1,
        ),
        problem_path=_require_optional_path_str(
            data.get("problem_path"), f"hills[{index}].problem_path"
        ),
        repo_path=_require_optional_path_str(data.get("repo_path"), f"hills[{index}].repo_path"),
        ledger_dir=_require_optional_path_str(data.get("ledger_dir"), f"hills[{index}].ledger_dir"),
        extra_args=_require_extra_args(data.get("extra_args", ()), f"hills[{index}].extra_args"),
    )


def _parse_worker_bootstrap(entry: object, index: int) -> WorkerBootstrap:
    data = _require_mapping(entry, f"workers[{index}]")
    _check_allowed_keys(data, _WORKER_KEYS, f"workers[{index}]")
    if "worker_id" not in data:
        raise ValueError(f"workers[{index}] missing required key 'worker_id'")
    if "url" not in data:
        raise ValueError(f"workers[{index}] missing required key 'url'")
    meta = _require_metadata(data.get("metadata", {}), f"workers[{index}].metadata")
    return WorkerBootstrap(
        worker_id=_require_nonempty_str(data["worker_id"], f"workers[{index}].worker_id"),
        url=_validate_http_url(data["url"], f"workers[{index}].url"),
        hardware=_require_nonempty_str(data.get("hardware", "cpu"), f"workers[{index}].hardware"),
        tags=_require_tags(data.get("tags", []), f"workers[{index}].tags"),
        max_slots=_require_int(data.get("max_slots", 1), f"workers[{index}].max_slots", minimum=0),
        witness_only=_require_bool(
            data.get("witness_only", False), f"workers[{index}].witness_only"
        ),
        metadata=tuple(sorted(meta.items())),
    )


def load_manifest(path: Path | str) -> PortfolioManifest:
    """Strictly load and validate a bounded JSON portfolio manifest."""
    raw = _read_bounded_regular_file(path, max_bytes=MAX_MANIFEST_BYTES, label="manifest")
    try:
        decoded: object = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"malformed manifest JSON: {exc}") from exc

    root = _require_mapping(decoded, "manifest")
    _check_allowed_keys(root, _MANIFEST_KEYS, "manifest")

    if "hills" not in root or not isinstance(root["hills"], list):
        raise ValueError("manifest must contain a 'hills' list")
    raw_hills = cast(list[object], root["hills"])
    hills = tuple(_parse_hill_config(entry, idx) for idx, entry in enumerate(raw_hills))

    raw_workers_obj = root.get("workers", [])
    if not isinstance(raw_workers_obj, list):
        raise ValueError("manifest 'workers' must be a list")
    raw_workers = cast(list[object], raw_workers_obj)
    workers = tuple(_parse_worker_bootstrap(entry, idx) for idx, entry in enumerate(raw_workers))

    raw_router = root.get("router_url")
    router_url = (
        None if raw_router is None else _validate_http_url(raw_router, "manifest.router_url")
    )
    return PortfolioManifest(
        hills=hills,
        workers=workers,
        router_url=router_url,
        worker_ttl_s=_require_positive_float(
            root.get("worker_ttl_s", 60.0), "manifest.worker_ttl_s"
        ),
        poll_interval_s=_require_positive_float(
            root.get("poll_interval_s", 15.0), "manifest.poll_interval_s"
        ),
        tick_interval_s=_require_positive_float(
            root.get("tick_interval_s", 5.0), "manifest.tick_interval_s"
        ),
        safety_margin=_require_int(
            root.get("safety_margin", 0), "manifest.safety_margin", minimum=0
        ),
    )


class DispatchExecutor(ABC):
    """Pluggable dispatch adapter compatible with ``PortfolioSupervisor``."""

    @abstractmethod
    def dispatch(self, hill_id: str, worker_id: str, url: str) -> None:
        """Start or record one dispatched rollout slot and return promptly."""

    def begin_tick(self) -> None:
        """Prepare per-tick slot-to-epoch correlation before ``supervisor.tick()``."""
        return None

    def bind_tick_slots(self, slots: Sequence[DispatchedSlot]) -> None:
        """Bind exact ``DispatchedSlot`` worker epochs after ``supervisor.tick()``."""
        del slots
        return None

    def abort_tick(self) -> None:
        """Release any pending per-tick correlation handles if a tick aborts."""
        return None

    def in_flight_count(self) -> int:
        """Return count of currently tracked asynchronous dispatches."""
        return 0

    def wait_all(self, timeout_s: float | None = None) -> bool:
        """Wait for all tracked dispatches to finish; return True if idle."""
        del timeout_s
        return True

    def shutdown(self, timeout_s: float = 5.0) -> None:
        """Stop accepting dispatches and reap any tracked background work."""
        del timeout_s
        return None

    def __call__(self, hill_id: str, worker_id: str, url: str) -> None:
        self.dispatch(hill_id, worker_id, url)


class DryRunDispatchRunner(DispatchExecutor):
    """Records dispatches in memory without launching external processes."""

    def __init__(self, *, epoch_resolver: Callable[[str], int | None] | None = None) -> None:
        self._lock = threading.Lock()
        self._epoch_resolver = epoch_resolver
        self._records: list[DispatchedSlot] = []
        self._pending_indices: list[int] | None = None

    @property
    def records(self) -> tuple[DispatchedSlot, ...]:
        with self._lock:
            return tuple(self._records)

    def begin_tick(self) -> None:
        with self._lock:
            self._pending_indices = []

    def dispatch(self, hill_id: str, worker_id: str, url: str) -> None:
        with self._lock:
            epoch = (
                None
                if self._pending_indices is not None or self._epoch_resolver is None
                else self._epoch_resolver(worker_id)
            )
            idx = len(self._records)
            self._records.append(DispatchedSlot(hill_id, worker_id, url, worker_epoch=epoch))
            if self._pending_indices is not None:
                self._pending_indices.append(idx)

    def bind_tick_slots(self, slots: Sequence[DispatchedSlot]) -> None:
        with self._lock:
            pending = self._pending_indices
            self._pending_indices = None
            if pending is None:
                return
            for idx, slot in zip(pending, slots, strict=True):
                self._records[idx] = slot

    def abort_tick(self) -> None:
        with self._lock:
            pending = self._pending_indices
            self._pending_indices = None
            if pending is not None and self._epoch_resolver is not None:
                for idx in pending:
                    rec = self._records[idx]
                    self._records[idx] = DispatchedSlot(
                        rec.hill_id,
                        rec.worker_id,
                        rec.url,
                        worker_epoch=self._epoch_resolver(rec.worker_id),
                    )


@dataclass
class _TrackedSubprocess:
    hill_id: str
    worker_id: str
    url: str
    proc: subprocess.Popen[bytes]
    bound: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    worker_epoch: int | None = None
    terminated_by_shutdown: bool = False
    reaper: threading.Thread | None = None


def _default_fleet_argv(hill: HillConfig, worker_id: str, worker_url: str) -> list[str]:
    del worker_id
    argv = [
        sys.executable,
        "-m",
        "swarmlab.cluster.fleet_runner",
        "--worker",
        worker_url,
        "--episodes",
        "1",
        "--concurrency",
        "1",
    ]
    if hill.problem_path is not None:
        argv.extend(["--problem", hill.problem_path])
    if hill.repo_path is not None:
        argv.extend(["--repo-path", hill.repo_path])
    if hill.ledger_dir is not None:
        argv.extend(["--ledger", hill.ledger_dir])
    if hill.extra_args:
        argv.extend(hill.extra_args)
    return argv


def _render_command_template(
    template: Sequence[str],
    hill: HillConfig,
    worker_id: str,
    worker_url: str,
) -> list[str]:
    replacements: dict[str, str] = {
        "{hill_id}": hill.hill_id,
        "{problem_id}": hill.problem_id,
        "{worker_id}": worker_id,
        "{worker_url}": worker_url,
        "{problem_path}": hill.problem_path or "",
        "{repo_path}": hill.repo_path or "",
        "{ledger_dir}": hill.ledger_dir or "",
    }
    rendered: list[str] = []
    for token in template:
        out = token
        for placeholder, value in replacements.items():
            if placeholder in out:
                out = out.replace(placeholder, value)
        rendered.append(out)
    if hill.extra_args:
        rendered.extend(hill.extra_args)
    return rendered


class SubprocessDispatchRunner(DispatchExecutor):
    """Launches single-episode subprocesses without a shell and reaps them asynchronously.

    Each child process is tracked by a daemon reaper thread that waits for exact
    ``worker_epoch`` binding from ``DispatchedSlot`` before reporting episode
    completion to the supervisor, ensuring generation-safe slot release.
    """

    def __init__(
        self,
        hills: Mapping[str, HillConfig],
        on_complete: Callable[[str, bool, str, int | None], None],
        *,
        command_builder: Callable[[HillConfig, str, str], Sequence[str]] | None = None,
        command_template: Sequence[str] | None = None,
        epoch_resolver: Callable[[str], int | None] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if command_builder is not None and command_template is not None:
            raise ValueError("specify at most one of command_builder or command_template")
        if command_template is not None:
            if not command_template:
                raise ValueError("command_template must be non-empty")
            for token in command_template:
                _require_str_no_nul(token, "command_template item")
        self._hills: dict[str, HillConfig] = dict(hills)
        self._on_complete = on_complete
        self._command_builder = command_builder
        self._command_template = None if command_template is None else tuple(command_template)
        self._epoch_resolver = epoch_resolver
        self._extra_env = None if env is None else dict(env)
        self._lock = threading.Lock()
        self._shutting_down = False
        self._active: list[_TrackedSubprocess] = []
        self._pending_tick: list[_TrackedSubprocess] | None = None
        self._completion_errors: list[str] = []

    @property
    def completion_errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._completion_errors)

    def _build_argv(self, hill_id: str, worker_id: str, url: str) -> list[str]:
        hill = self._hills.get(hill_id)
        if hill is None:
            raise ValueError(f"unknown hill_id for dispatch: {hill_id!r}")
        if self._command_builder is not None:
            raw_argv = list(self._command_builder(hill, worker_id, url))
        elif self._command_template is not None:
            raw_argv = _render_command_template(self._command_template, hill, worker_id, url)
        else:
            raw_argv = _default_fleet_argv(hill, worker_id, url)
        if not raw_argv:
            raise ValueError("dispatch command argv must be non-empty")
        return [_require_str_no_nul(arg, "argv item") for arg in raw_argv]

    def begin_tick(self) -> None:
        with self._lock:
            self._pending_tick = []

    def dispatch(self, hill_id: str, worker_id: str, url: str) -> None:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("subprocess dispatcher is shutting down")
            in_tick = self._pending_tick is not None

        argv = self._build_argv(hill_id, worker_id, url)
        child_env: dict[str, str] | None = None
        if self._extra_env is not None:
            child_env = dict(os.environ)
            child_env.update(self._extra_env)

        proc: subprocess.Popen[bytes] = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
            env=child_env,
        )
        handle = _TrackedSubprocess(hill_id=hill_id, worker_id=worker_id, url=url, proc=proc)
        if not in_tick:
            handle.worker_epoch = (
                None if self._epoch_resolver is None else self._epoch_resolver(worker_id)
            )
            handle.bound.set()

        with self._lock:
            if self._shutting_down:
                # Shutdown raced with Popen; reap immediately without reporting.
                handle.terminated_by_shutdown = True
                handle.bound.set()
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise RuntimeError("subprocess dispatcher is shutting down")
            self._active.append(handle)
            if self._pending_tick is not None:
                self._pending_tick.append(handle)

        reaper = threading.Thread(
            target=self._reap,
            args=(handle,),
            name=f"swarmlab-reaper-{hill_id}-{worker_id}",
            daemon=True,
        )
        handle.reaper = reaper
        reaper.start()

    def bind_tick_slots(self, slots: Sequence[DispatchedSlot]) -> None:
        with self._lock:
            pending = self._pending_tick
            self._pending_tick = None
        if pending is None:
            return
        if len(pending) != len(slots):
            # Fall back to best-effort per-handle binding so no reaper ever stalls.
            for idx, handle in enumerate(pending):
                if idx < len(slots):
                    handle.worker_epoch = slots[idx].worker_epoch
                elif self._epoch_resolver is not None:
                    handle.worker_epoch = self._epoch_resolver(handle.worker_id)
                handle.bound.set()
            return
        for handle, slot in zip(pending, slots, strict=True):
            handle.worker_epoch = slot.worker_epoch
            handle.bound.set()

    def abort_tick(self) -> None:
        with self._lock:
            pending = self._pending_tick
            self._pending_tick = None
        if pending is None:
            return
        for handle in pending:
            if self._epoch_resolver is not None:
                handle.worker_epoch = self._epoch_resolver(handle.worker_id)
            handle.bound.set()

    def _reap(self, handle: _TrackedSubprocess) -> None:
        try:
            rc = handle.proc.wait()
            handle.bound.wait()
            with self._lock:
                skip_report = handle.terminated_by_shutdown
            if not skip_report:
                try:
                    self._on_complete(
                        handle.hill_id,
                        rc == 0,
                        handle.worker_id,
                        handle.worker_epoch,
                    )
                except Exception as exc:
                    with self._lock:
                        self._completion_errors.append(
                            f"{handle.hill_id}/{handle.worker_id}: {exc!r}"
                        )
        finally:
            with self._lock, contextlib.suppress(ValueError):
                self._active.remove(handle)
            handle.done.set()

    def in_flight_count(self) -> int:
        with self._lock:
            return len(self._active)

    def wait_all(self, timeout_s: float | None = None) -> bool:
        deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
        while True:
            with self._lock:
                snapshot = list(self._active)
            if not snapshot:
                return True
            for handle in snapshot:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining is not None and remaining <= 0.0 and not handle.done.is_set():
                    return False
                handle.done.wait(timeout=remaining)

    def shutdown(self, timeout_s: float = 5.0) -> None:
        timeout = _require_positive_float(timeout_s, "timeout_s")
        with self._lock:
            self._shutting_down = True
            pending = self._pending_tick
            self._pending_tick = None
            active = list(self._active)

        if pending is not None:
            for handle in pending:
                handle.terminated_by_shutdown = True
                handle.bound.set()

        for handle in active:
            handle.terminated_by_shutdown = True
            handle.bound.set()
            if handle.proc.poll() is None:
                with contextlib.suppress(OSError):
                    handle.proc.terminate()

        deadline = time.monotonic() + timeout
        for handle in active:
            remaining = max(0.0, deadline - time.monotonic())
            if handle.proc.poll() is None:
                try:
                    handle.proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        handle.proc.kill()
                    with contextlib.suppress(OSError):
                        handle.proc.wait(timeout=2.0)

        for handle in active:
            if handle.reaper is not None and handle.reaper is not threading.current_thread():
                remaining = max(0.05, deadline - time.monotonic())
                handle.reaper.join(timeout=remaining)


class _DualStackControlHTTPServer(BoundedThreadingHTTPServer):
    """``BoundedThreadingHTTPServer`` supporting IPv4 or IPv6 bind addresses."""

    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        max_connections: int,
    ) -> None:
        host = address[0]
        try:
            if ipaddress.ip_address(host).version == 6:
                self.address_family = socket.AF_INET6
        except ValueError:
            pass
        super().__init__(address, handler, max_connections=max_connections)


class _HTTPError(Exception):
    def __init__(self, status: int, message: str, *, headers: Mapping[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = dict(headers) if headers else {}


class PortfolioControlServer:
    """Authenticated local/cluster HTTP control server for ``PortfolioDaemonApp``."""

    def __init__(
        self,
        app: PortfolioDaemonApp,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        control_token: str | None = None,
        max_connections: int = DEFAULT_CONTROL_MAX_CONNECTIONS,
    ) -> None:
        clean_host = _require_nonempty_str(host, "host")
        clean_port = _require_int(port, "port", minimum=0, maximum=65535)
        token_bytes = _validate_control_token(control_token)
        if token_bytes is None and not is_loopback_host(clean_host):
            raise ValueError(
                f"refusing non-loopback control server bind ({clean_host!r}) without a control token"
            )
        self._app = app
        self._host = clean_host
        self._requested_port = clean_port
        self._token_bytes = token_bytes
        self._max_connections = _require_int(max_connections, "max_connections", minimum=1)
        self._httpd: _DualStackControlHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        with self._lock:
            if self._httpd is None:
                return self._requested_port
            return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host_part = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host_part}:{self.port}"

    def _check_auth(self, handler: BaseHTTPRequestHandler) -> bool:
        expected = self._token_bytes
        if expected is None:
            return True
        header_token = handler.headers.get("X-Swarmlab-Control-Token")
        auth_header = handler.headers.get("Authorization")
        bearer_token: str | None = None
        if auth_header is not None:
            if not auth_header.startswith("Bearer "):
                return False
            bearer_token = auth_header[7:]
        if header_token is None and bearer_token is None:
            return False
        if header_token is not None and not hmac.compare_digest(
            header_token.encode("utf-8"), expected
        ):
            return False
        return not (
            bearer_token is not None
            and not hmac.compare_digest(bearer_token.encode("utf-8"), expected)
        )

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        control = self
        app = self._app

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(
                self,
                status: int,
                payload: Mapping[str, object],
                *,
                extra_headers: Mapping[str, str] | None = None,
            ) -> None:
                raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                if extra_headers:
                    for key, val in extra_headers.items():
                        self.send_header(key, val)
                self.end_headers()
                self.wfile.write(raw)

            def _require_auth(self) -> None:
                if not control._check_auth(self):
                    raise _HTTPError(
                        401,
                        "unauthorized",
                        headers={"WWW-Authenticate": "Bearer"},
                    )

            def _read_json_body(self) -> Mapping[str, object]:
                content_type = self.headers.get("Content-Type", "")
                media_type = content_type.split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    raise _HTTPError(415, "Content-Type must be application/json")
                if "Transfer-Encoding" in self.headers:
                    raise _HTTPError(400, "Transfer-Encoding is not supported")
                lengths = self.headers.get_all("Content-Length") or []
                if len(lengths) != 1:
                    raise _HTTPError(411, "single Content-Length header required")
                try:
                    size = int(lengths[0].strip())
                except ValueError as exc:
                    raise _HTTPError(400, "invalid Content-Length header") from exc
                if size < 0:
                    raise _HTTPError(400, "negative Content-Length header")
                if size > MAX_CONTROL_BODY_BYTES:
                    raise _HTTPError(
                        413,
                        f"request body exceeds maximum size ({MAX_CONTROL_BODY_BYTES} bytes)",
                    )
                if size == 0:
                    raise _HTTPError(400, "empty JSON body")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise _HTTPError(400, "truncated request body")
                try:
                    parsed: object = json.loads(
                        raw.decode("utf-8"), parse_constant=_reject_nonfinite
                    )
                except (
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    ValueError,
                    RecursionError,
                ) as exc:
                    raise _HTTPError(400, f"malformed JSON body: {exc}") from exc
                try:
                    return _require_mapping(parsed, "body")
                except ValueError as exc:
                    raise _HTTPError(400, str(exc)) from exc

            def _dispatch(self, method: str) -> tuple[int, Mapping[str, object]]:
                path = urlsplit(self.path).path
                if path == "/v1/health":
                    if method != "GET":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "GET"})
                    return 200, app.health_snapshot()
                if path == "/v1/status":
                    if method != "GET":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "GET"})
                    self._require_auth()
                    return 200, app.status_snapshot()
                if path == "/v1/workers/register":
                    if method != "POST":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "POST"})
                    self._require_auth()
                    return 200, app.control_register_worker(self._read_json_body())
                if path == "/v1/workers/drain":
                    if method != "POST":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "POST"})
                    self._require_auth()
                    return 200, app.control_drain_worker(self._read_json_body())
                if path == "/v1/workers/deregister":
                    if method != "POST":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "POST"})
                    self._require_auth()
                    return 200, app.control_deregister_worker(self._read_json_body())
                if path == "/v1/hills/pause":
                    if method != "POST":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "POST"})
                    self._require_auth()
                    return 200, app.control_pause_hill(self._read_json_body())
                if path == "/v1/episodes/complete":
                    if method != "POST":
                        raise _HTTPError(405, "method not allowed", headers={"Allow": "POST"})
                    self._require_auth()
                    return 200, app.control_complete_episode(self._read_json_body())
                raise _HTTPError(404, f"unknown route: {path}")

            def _handle(self, method: str) -> None:
                try:
                    code, payload = self._dispatch(method)
                except _HTTPError as exc:
                    self._send_json(
                        exc.status,
                        {"ok": False, "error": exc.message},
                        extra_headers=exc.headers,
                    )
                    return
                except KeyError as exc:
                    self._send_json(404, {"ok": False, "error": f"not found: {exc.args[0]!r}"})
                    return
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except Exception:
                    self._send_json(500, {"ok": False, "error": "internal server error"})
                    return
                self._send_json(code, payload)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

            def do_PUT(self) -> None:
                self._handle("PUT")

            def do_DELETE(self) -> None:
                self._handle("DELETE")

        return Handler

    def start(self) -> None:
        with self._lock:
            if self._httpd is not None:
                return
            httpd = _DualStackControlHTTPServer(
                (self._host, self._requested_port),
                self._make_handler(),
                max_connections=self._max_connections,
            )
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="swarmlab-portfolio-control",
                daemon=True,
            )
            self._httpd = httpd
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
        if httpd is not None:
            httpd.shutdown()
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=5.0)
            httpd.server_close()

    close = stop

    def __enter__(self) -> PortfolioControlServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


class PortfolioDaemonApp:
    """Runnable 24/7 portfolio supervisor daemon composing registry, poller, probe, and HTTP control."""

    def __init__(
        self,
        manifest: PortfolioManifest,
        *,
        state_path: Path | str | None = None,
        tick_interval_s: float | None = None,
        poll_interval_s: float | None = None,
        worker_ttl_s: float | None = None,
        router_url: str | None = None,
        worker_token: str | None = None,
        router_token: str | None = None,
        control_token: str | None = None,
        bind_host: str = "127.0.0.1",
        control_port: int | None = None,
        dry_run: bool = False,
        registry: WorkerRegistry | None = None,
        health_poller: WorkerHealthPoller | None = None,
        headroom_probe: Callable[[], PoolHeadroom] | None = None,
        dispatcher: DispatchExecutor | None = None,
        stop_event: threading.Event | None = None,
        clock: Callable[[], float] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        self.manifest = manifest
        self.state_path = None if state_path is None else Path(state_path)
        self.tick_interval_s = (
            manifest.tick_interval_s
            if tick_interval_s is None
            else _require_positive_float(tick_interval_s, "tick_interval_s")
        )
        self.poll_interval_s = (
            manifest.poll_interval_s
            if poll_interval_s is None
            else _require_positive_float(poll_interval_s, "poll_interval_s")
        )
        self.worker_ttl_s = (
            manifest.worker_ttl_s
            if worker_ttl_s is None
            else _require_positive_float(worker_ttl_s, "worker_ttl_s")
        )
        effective_router_url = manifest.router_url if router_url is None else router_url
        self.router_url = (
            None
            if effective_router_url is None
            else _validate_http_url(effective_router_url, "router_url")
        )
        self.dry_run = _require_bool(dry_run, "dry_run")
        self._clock = time.time if clock is None else clock
        self._monotonic = time.monotonic if monotonic_clock is None else monotonic_clock
        self.stop_event = threading.Event() if stop_event is None else stop_event

        self._tick_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self._ticks = 0
        self._last_tick: SupervisorTickResult | None = None
        self._last_poll_mono: float | None = None
        self._state_dirty = False
        self._closed = False

        self.hills_by_id: dict[str, HillConfig] = {h.hill_id: h for h in manifest.hills}
        self.registry = WorkerRegistry() if registry is None else registry
        boot_now = self._clock()
        for worker_cfg in manifest.workers:
            if self.registry.get(worker_cfg.worker_id) is None:
                self.registry.register(worker_cfg.to_worker_record(), now=boot_now)

        self.poller = (
            health_poller
            if health_poller is not None
            else WorkerHealthPoller(self.registry, worker_token=worker_token)
        )

        if dispatcher is not None:
            self.dispatcher: DispatchExecutor = dispatcher
        elif self.dry_run:
            self.dispatcher = DryRunDispatchRunner(epoch_resolver=self.registry.epoch)
        else:
            self.dispatcher = SubprocessDispatchRunner(
                self.hills_by_id,
                self._on_subprocess_complete,
                epoch_resolver=self.registry.epoch,
            )

        effective_probe: Callable[[], PoolHeadroom]
        if headroom_probe is not None:
            effective_probe = headroom_probe
        elif self.router_url is not None:
            effective_probe = RouterHeadroomProbe(
                self.router_url,
                safety_margin=manifest.safety_margin,
                bearer_token=router_token,
            )
        else:
            effective_probe = self._unconstrained_headroom

        self.supervisor = PortfolioSupervisor(
            self.registry,
            self.dispatcher,
            health_poller=None,
            headroom_probe=effective_probe,
            worker_ttl_s=self.worker_ttl_s,
        )

        if self.state_path is not None and self.state_path.exists():
            self.supervisor.load_state(self.state_path, replace=True)

        existing_ids = {h.hill_id for h in self.supervisor.list_hills()}
        for hill_cfg in manifest.hills:
            if hill_cfg.hill_id not in existing_ids:
                self.supervisor.register_hill(hill_cfg.to_hill_spec())

        self.control_server: PortfolioControlServer | None = None
        if control_port is not None:
            self.control_server = PortfolioControlServer(
                self,
                host=bind_host,
                port=control_port,
                control_token=control_token,
            )

    def _unconstrained_headroom(self) -> PoolHeadroom:
        cap = sum(w.max_slots for w in self.registry.list_workers())
        return PoolHeadroom(cap, cap)

    def _mark_dirty(self) -> None:
        with self._meta_lock:
            self._state_dirty = True

    def _consume_dirty(self) -> bool:
        with self._meta_lock:
            was_dirty = self._state_dirty
            self._state_dirty = False
            return was_dirty

    def _on_subprocess_complete(
        self,
        hill_id: str,
        improved: bool,
        worker_id: str,
        worker_epoch: int | None,
    ) -> None:
        self.supervisor.record_episode_outcome(
            hill_id,
            improved=improved,
            worker_id=worker_id,
            worker_epoch=worker_epoch,
            release_slot=True,
        )
        self._mark_dirty()

    @property
    def ticks(self) -> int:
        with self._meta_lock:
            return self._ticks

    @property
    def last_tick(self) -> SupervisorTickResult | None:
        with self._meta_lock:
            return self._last_tick

    def start(self) -> None:
        if self.control_server is not None:
            self.control_server.start()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run_tick(
        self,
        *,
        now: float | None = None,
        force_poll: bool = False,
        headroom: PoolHeadroom | RouterHeadroomSnapshot | None = None,
    ) -> SupervisorTickResult:
        with self._tick_lock:
            ts = self._clock() if now is None else now
            mono = self._monotonic()
            should_poll = force_poll or (
                self._last_poll_mono is None
                or (mono - self._last_poll_mono) >= self.poll_interval_s
            )
            if should_poll:
                self.poller.poll(now=ts)
                self._last_poll_mono = mono

            before_hills = tuple(self.supervisor.list_hills())
            self.dispatcher.begin_tick()
            try:
                result = self.supervisor.tick(now=ts, headroom=headroom)
            except BaseException:
                self.dispatcher.abort_tick()
                raise
            self.dispatcher.bind_tick_slots(result.dispatched_slots)

            after_hills = tuple(self.supervisor.list_hills())
            changed = bool(result.dispatched) or (before_hills != after_hills)
            with self._meta_lock:
                self._ticks += 1
                self._last_tick = result
                dirty = self._state_dirty or changed
                if dirty and self.state_path is not None:
                    self._state_dirty = False
            if dirty and self.state_path is not None:
                self.supervisor.save_state(self.state_path)
            return result

    def run(self, *, once: bool = False, max_ticks: int | None = None) -> int:
        _require_bool(once, "once")
        if max_ticks is not None:
            _require_int(max_ticks, "max_ticks", minimum=1)
        self.start()
        try:
            if once:
                self.run_tick(force_poll=True)
                return 0
            completed = 0
            while not self.stop_event.is_set():
                self.run_tick(force_poll=(completed == 0))
                completed += 1
                if max_ticks is not None and completed >= max_ticks:
                    break
                self.stop_event.wait(timeout=self.tick_interval_s)
            return 0
        finally:
            self.close()

    def close(self) -> None:
        with self._meta_lock:
            if self._closed:
                return
            self._closed = True
        self.stop_event.set()
        if self.control_server is not None:
            self.control_server.stop()
        self.poller.close()
        self.dispatcher.shutdown()
        if self.state_path is not None:
            self.supervisor.save_state(self.state_path)

    def __enter__(self) -> PortfolioDaemonApp:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- Control server operations --

    def health_snapshot(self) -> dict[str, object]:
        now = self._clock()
        snaps = self.registry.snapshot(now=now, ttl_s=self.worker_ttl_s)
        hills = self.supervisor.list_hills()
        return {
            "ok": True,
            "ticks": self.ticks,
            "healthy_workers": sum(1 for snap in snaps if snap.capability.healthy),
            "active_slots": sum(h.active_slots for h in hills),
        }

    def status_snapshot(self) -> dict[str, object]:
        now = self._clock()
        snaps = self.registry.snapshot(now=now, ttl_s=self.worker_ttl_s)
        hills = self.supervisor.list_hills()
        last = self.last_tick
        last_tick_obj: dict[str, object] | None = None
        if last is not None:
            last_tick_obj = {
                "ts": last.timestamp_s,
                "dispatched_count": len(last.dispatched),
                "errors": list(last.dispatch_errors),
                "headroom": {
                    "frontier_slots": last.headroom.frontier_slots,
                    "oss_slots": last.headroom.oss_slots,
                },
            }
        return {
            "ok": True,
            "ticks": self.ticks,
            "hills": [
                {
                    "hill_id": h.hill_id,
                    "problem_id": h.problem_id,
                    "required_hardware": h.required_hardware,
                    "required_tags": sorted(h.required_tags),
                    "active_slots": h.active_slots,
                    "min_slots": h.min_slots,
                    "max_slots": h.max_slots,
                    "priority": h.priority,
                    "inference_tier": h.inference_tier,
                    "consecutive_stalls": h.consecutive_stalls,
                    "recent_improvements": h.recent_improvements,
                    "paused": h.paused,
                    "effective_paused": h.is_paused,
                }
                for h in hills
            ],
            "workers": [
                {
                    "worker_id": s.record.worker_id,
                    "url": s.record.url,
                    "hardware": s.record.hardware,
                    "tags": sorted(s.record.tags),
                    "healthy": s.capability.healthy,
                    "draining": s.record.draining,
                    "witness_only": s.record.witness_only,
                    "active_slots": s.record.active_slots,
                    "max_slots": s.record.max_slots,
                    "epoch": s.epoch,
                }
                for s in snaps
            ],
            "last_tick": last_tick_obj,
        }

    def control_register_worker(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(body, _WORKER_KEYS, "register body")
        if "worker_id" not in body:
            raise ValueError("worker_id is required")
        if "url" not in body:
            raise ValueError("url is required")
        record = WorkerRecord(
            worker_id=_require_nonempty_str(body["worker_id"], "worker_id"),
            url=_validate_http_url(body["url"], "url"),
            hardware=_require_nonempty_str(body.get("hardware", "cpu"), "hardware"),
            tags=_require_tags(body.get("tags", []), "tags"),
            max_slots=_require_int(body.get("max_slots", 1), "max_slots", minimum=0),
            witness_only=_require_bool(body.get("witness_only", False), "witness_only"),
            metadata=_require_metadata(body.get("metadata", {}), "metadata"),
        )
        stored = self.registry.register(record, now=self._clock())
        epoch = self.registry.epoch(stored.worker_id)
        return {"ok": True, "worker_id": stored.worker_id, "epoch": epoch}

    def control_drain_worker(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(body, frozenset({"worker_id", "draining", "reason"}), "drain body")
        if "worker_id" not in body:
            raise ValueError("worker_id is required")
        worker_id = _require_nonempty_str(body["worker_id"], "worker_id")
        draining = _require_bool(body.get("draining", True), "draining")
        raw_reason = body.get("reason", "")
        if not isinstance(raw_reason, str):
            raise ValueError("reason must be a string")
        if draining:
            if not self.registry.mark_draining(worker_id, reason=raw_reason):
                raise KeyError(worker_id)
        else:
            updated = False
            for _ in range(3):
                existing = self.registry.get(worker_id)
                if existing is None:
                    raise KeyError(worker_id)
                try:
                    updated = self.registry.heartbeat(
                        worker_id,
                        draining=False,
                        now=existing.last_heartbeat_s,
                    )
                    break
                except ValueError:
                    continue
            if not updated:
                raise KeyError(worker_id)
        return {"ok": True, "worker_id": worker_id, "draining": draining}

    def control_deregister_worker(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(body, frozenset({"worker_id"}), "deregister body")
        if "worker_id" not in body:
            raise ValueError("worker_id is required")
        worker_id = _require_nonempty_str(body["worker_id"], "worker_id")
        removed = self.registry.deregister(worker_id)
        released = self.supervisor.release_worker(worker_id)
        if not removed and released == 0:
            raise KeyError(worker_id)
        if released > 0:
            self._mark_dirty()
        return {
            "ok": True,
            "worker_id": worker_id,
            "deregistered": removed,
            "released_slots": released,
        }

    def control_pause_hill(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(body, frozenset({"hill_id", "paused"}), "pause body")
        if "hill_id" not in body:
            raise ValueError("hill_id is required")
        hill_id = _require_nonempty_str(body["hill_id"], "hill_id")
        paused = _require_bool(body.get("paused", True), "paused")
        if paused:
            self.supervisor.pause_hill(hill_id)
        else:
            self.supervisor.resume_hill(hill_id)
        self._mark_dirty()
        return {"ok": True, "hill_id": hill_id, "paused": paused}

    def control_complete_episode(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(
            body,
            frozenset({"hill_id", "improved", "worker_id", "worker_epoch", "release_slot"}),
            "episode complete body",
        )
        if "hill_id" not in body:
            raise ValueError("hill_id is required")
        if "improved" not in body:
            raise ValueError("improved is required")
        hill_id = _require_nonempty_str(body["hill_id"], "hill_id")
        improved = _require_bool(body["improved"], "improved")
        raw_wid = body.get("worker_id")
        worker_id = None if raw_wid is None else _require_nonempty_str(raw_wid, "worker_id")
        raw_epoch = body.get("worker_epoch")
        worker_epoch = (
            None if raw_epoch is None else _require_int(raw_epoch, "worker_epoch", minimum=1)
        )
        release_slot = _require_bool(body.get("release_slot", True), "release_slot")
        self.supervisor.record_episode_outcome(
            hill_id,
            improved=improved,
            worker_id=worker_id,
            worker_epoch=worker_epoch,
            release_slot=release_slot,
        )
        self._mark_dirty()
        hill = self.supervisor.get_hill(hill_id)
        return {
            "ok": True,
            "hill_id": hill_id,
            "improved": improved,
            "active_slots": hill.active_slots,
            "consecutive_stalls": hill.consecutive_stalls,
            "recent_improvements": hill.recent_improvements,
        }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the 24/7 portfolio supervisor daemon."""
    parser = argparse.ArgumentParser(
        prog="swarmlab.cluster.portfolio_cli",
        description="Run the 24/7 SwarmLab multi-hill portfolio supervisor daemon.",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to declarative JSON portfolio manifest.",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=None,
        help="Optional atomic JSON state file loaded on startup and saved on state changes/shutdown.",
    )
    parser.add_argument(
        "--tick-s",
        type=float,
        default=None,
        help="Override manifest tick interval in seconds.",
    )
    parser.add_argument(
        "--poll-s",
        type=float,
        default=None,
        help="Override manifest worker health poll interval in seconds.",
    )
    parser.add_argument(
        "--worker-ttl-s",
        type=float,
        default=None,
        help="Override manifest worker heartbeat TTL in seconds.",
    )
    parser.add_argument(
        "--router-url",
        default=None,
        help="Override manifest router /status URL for inference headroom probing.",
    )
    parser.add_argument(
        "--worker-token-env",
        default=DEFAULT_WORKER_TOKEN_ENV,
        help=f"Env var holding worker health auth token (default: {DEFAULT_WORKER_TOKEN_ENV}).",
    )
    parser.add_argument(
        "--control-token-env",
        default=DEFAULT_CONTROL_TOKEN_ENV,
        help=f"Env var holding control server auth token (default: {DEFAULT_CONTROL_TOKEN_ENV}).",
    )
    parser.add_argument(
        "--bind-host",
        default="127.0.0.1",
        help="Bind host for the HTTP control server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=None,
        help="Bind port for the HTTP control server (0 for ephemeral; omit to disable).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="Run a single poll + tick (+ optional state save) and exit 0.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Record dispatches without launching external episode subprocesses.",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Stop cleanly after N scheduling ticks (for bounded/integration runs).",
    )
    return parser


def _env_token(env_name: str | None) -> str | None:
    if not env_name:
        return None
    raw = os.environ.get(env_name)
    if raw is None or raw == "":
        return None
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python3 -m swarmlab.cluster.portfolio_cli``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest_path = cast(Path, args.manifest)
    state_path = cast(Path | None, args.state_path)
    tick_s = cast(float | None, args.tick_s)
    poll_s = cast(float | None, args.poll_s)
    worker_ttl_s = cast(float | None, args.worker_ttl_s)
    router_url = cast(str | None, args.router_url)
    worker_token_env = cast(str | None, args.worker_token_env)
    control_token_env = cast(str | None, args.control_token_env)
    bind_host = cast(str, args.bind_host)
    control_port = cast(int | None, args.control_port)
    once = cast(bool, args.once)
    dry_run = cast(bool, args.dry_run)
    max_ticks = cast(int | None, args.max_ticks)

    if max_ticks is not None and max_ticks < 1:
        sys.stderr.write("error: --max-ticks must be >= 1\n")
        return 2

    stop_event = threading.Event()
    try:
        manifest = load_manifest(manifest_path)
        app = PortfolioDaemonApp(
            manifest,
            state_path=state_path,
            tick_interval_s=tick_s,
            poll_interval_s=poll_s,
            worker_ttl_s=worker_ttl_s,
            router_url=router_url,
            worker_token=_env_token(worker_token_env),
            router_token=_env_token(DEFAULT_ROUTER_TOKEN_ENV),
            control_token=_env_token(control_token_env),
            bind_host=bind_host,
            control_port=control_port,
            dry_run=dry_run,
            stop_event=stop_event,
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    installed: dict[signal.Signals, Any] = {}

    def _on_signal(_signum: int, _frame: FrameType | None) -> None:
        stop_event.set()

    on_main_thread = threading.current_thread() is threading.main_thread()
    try:
        if on_main_thread:
            for sig in (signal.SIGINT, signal.SIGTERM):
                installed[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)
        return app.run(once=once, max_ticks=max_ticks)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    finally:
        for sig, previous in installed.items():
            signal.signal(sig, previous)


if __name__ == "__main__":
    raise SystemExit(main())
