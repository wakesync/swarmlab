"""Runnable 24/7 portfolio supervisor daemon CLI and authenticated HTTP control server.

Composes ``WorkerRegistry``, ``WorkerHealthPoller``, ``RouterHeadroomProbe``, and
``PortfolioSupervisor`` into a Layer-2 daemon process with declarative JSON
manifests, pluggable dispatch runners, atomic state persistence, and a bounded
local/cluster HTTP control plane.

Control-plane authentication scope:
    ``GET /v1/health`` is intentionally unauthenticated for liveness/load-balancer
    probes and exposes only coarse aggregate counters (``ok``, ``ticks``,
    ``healthy_workers``, ``active_slots``) with no tokens, URLs, worker IDs, or
    hill configuration. All other endpoints require authentication when a control
    token is configured (and non-loopback binds require a >=16-byte token via
    ``service_guard.require_safe_bind``).
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hmac
import io
import ipaddress
import json
import logging
import math
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from dataclasses import replace as _replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import FrameType, MappingProxyType
from typing import Any, BinaryIO, cast
from urllib.parse import urlsplit

from swarmlab.cluster import fleet_runner
from swarmlab.cluster.portfolio_daemon import (
    MAX_STATE_BYTES,
    DispatchedSlot,
    PortfolioSupervisor,
    RouterHeadroomProbe,
    RouterHeadroomSnapshot,
    SupervisorTickResult,
    WorkerHealthPoller,
    adjust_headroom_for_active_rollouts,
)
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.cluster.service_guard import BoundedThreadingHTTPServer, require_safe_bind
from swarmlab.cluster.witness_admission import (
    DEFAULT_WITNESS_ADMISSION_LIMIT,
    DEFAULT_WITNESS_ADMISSION_TIMEOUT_S,
    WitnessAdmissionGate,
)
from swarmlab.cluster.worker_daemon import resolve_build_sha
from swarmlab.core.portfolio import (
    HillSpec,
    InferenceTier,
    PoolHeadroom,
    allocate_portfolio,
    validate_track_id,
)

__all__ = [
    "DEFAULT_DRAIN_TIMEOUT_S",
    "MAX_CHILD_STDERR_BYTES",
    "MAX_CHILD_STDOUT_BYTES",
    "MAX_CONTROL_BODY_BYTES",
    "MAX_MANIFEST_BYTES",
    "ControlConflictError",
    "ControlNotFoundError",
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
    "parse_episode_improved",
    "parse_episode_infra_error",
    "validate_default_fleet_argv",
]

_LOGGER = logging.getLogger(__name__)

MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_CONTROL_BODY_BYTES = 64 * 1024
MAX_CHILD_STDOUT_BYTES = 64 * 1024
MAX_CHILD_STDERR_BYTES = 8 * 1024
DEFAULT_DRAIN_TIMEOUT_S = 30.0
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
        "witness_admission_dir",
        "witness_admission_limit",
        "witness_admission_timeout_s",
        "track_floors",
    }
)
_HILL_KEYS = frozenset(
    {
        "hill_id",
        "track_id",
        "problem_id",
        "required_hardware",
        "required_tags",
        "inference_tier",
        "min_slots",
        "max_slots",
        "priority",
        "paused",
        "stall_pause_threshold",
        "infra_error_pause_threshold",
        "problem_path",
        "repo_path",
        "ledger_dir",
        "model",
        "max_budget_usd",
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
_EMPTY_TRACK_FLOORS: Mapping[str, int] = MappingProxyType({})


class ControlNotFoundError(Exception):
    """Raised when a control-plane target (worker or hill) does not exist."""


class ControlConflictError(Exception):
    """Raised when a control-plane mutation conflicts with active reservation state."""


def _reject_nonfinite(token: str) -> object:
    raise ValueError(f"non-finite JSON constant not permitted: {token!r}")


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key not permitted: {key!r}")
        out[key] = value
    return out


def _loads_strict_json(text: str) -> object:
    return json.loads(
        text,
        parse_constant=_reject_nonfinite,
        object_pairs_hook=_no_duplicate_keys_hook,
    )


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


def _require_optional_track_id(value: object, name: str) -> str | None:
    if value is None:
        return None
    return validate_track_id(value, name)


def _require_track_floors(value: object, name: str) -> Mapping[str, int]:
    mapping = _require_mapping(value, name)
    clean: dict[str, int] = {}
    for raw_tid, raw_floor in mapping.items():
        tid = validate_track_id(raw_tid, f"{name} key")
        clean[tid] = _require_int(raw_floor, f"{name}[{tid!r}]", minimum=0)
    return MappingProxyType(dict(sorted(clean.items())))


def _require_nonneg_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return result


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


def _validate_control_token(host: str, token: object) -> bytes | None:
    clean_token: str | None = None
    if token is not None:
        if not isinstance(token, str) or not token or token != token.strip():
            raise ValueError(
                "control token must be a non-empty string without surrounding whitespace"
            )
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in token):
            raise ValueError("control token must not contain control characters")
        clean_token = token
    return require_safe_bind(
        host,
        clean_token,
        service="portfolio control server",
    )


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
    model: str | None = None
    max_budget_usd: float | None = None
    extra_args: tuple[str, ...] = ()
    infra_error_pause_threshold: int = 5
    track_id: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.hill_id, "hill_id")
        _require_optional_track_id(self.track_id, "track_id")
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
        _require_int(self.infra_error_pause_threshold, "infra_error_pause_threshold", minimum=0)
        _require_int(self.stall_pause_threshold, "stall_pause_threshold", minimum=1)
        _require_optional_path_str(self.problem_path, "problem_path")
        _require_optional_path_str(self.repo_path, "repo_path")
        _require_optional_path_str(self.ledger_dir, "ledger_dir")
        _require_optional_path_str(self.model, "model")
        if self.max_budget_usd is not None:
            object.__setattr__(
                self,
                "max_budget_usd",
                _require_positive_float(self.max_budget_usd, "max_budget_usd"),
            )
        args = _require_extra_args(self.extra_args, "extra_args")
        object.__setattr__(self, "extra_args", args)
        # Verify HillSpec construction eagerly so manifest errors surface on load.
        self.to_hill_spec()

    @property
    def effective_track_id(self) -> str:
        """Resolved track identifier, defaulting to ``hill_id`` when omitted."""
        return self.hill_id if self.track_id is None else self.track_id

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
            infra_error_pause_threshold=self.infra_error_pause_threshold,
            stall_pause_threshold=self.stall_pause_threshold,
            inference_tier=self.inference_tier,
            track_id=self.track_id,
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
    witness_admission_dir: str | None = None
    witness_admission_limit: int = DEFAULT_WITNESS_ADMISSION_LIMIT
    witness_admission_timeout_s: float = DEFAULT_WITNESS_ADMISSION_TIMEOUT_S
    track_floors: Mapping[str, int] = field(default_factory=lambda: _EMPTY_TRACK_FLOORS)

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

        clean_floors = _require_track_floors(self.track_floors, "track_floors")
        known_tracks = {hill.effective_track_id for hill in hills}
        for tid in clean_floors:
            if tid not in known_tracks:
                raise ValueError(f"track_floors contains unknown track_id: {tid!r}")
        total_floors = sum(clean_floors.values())
        if total_floors > 0:
            total_hill_max_slots = sum(hill.max_slots for hill in hills)
            if total_floors > total_hill_max_slots:
                raise ValueError(
                    f"sum of track_floors ({total_floors}) exceeds total hill max_slots "
                    f"({total_hill_max_slots})"
                )
            if any(not worker.witness_only for worker in workers):
                rollout_worker_slots = sum(
                    worker.max_slots for worker in workers if not worker.witness_only
                )
                if total_floors > rollout_worker_slots:
                    raise ValueError(
                        f"sum of track_floors ({total_floors}) exceeds total rollout worker "
                        f"slots ({rollout_worker_slots})"
                    )
        object.__setattr__(self, "track_floors", clean_floors)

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
        object.__setattr__(
            self,
            "witness_admission_dir",
            _require_optional_path_str(self.witness_admission_dir, "witness_admission_dir"),
        )
        _require_int(self.witness_admission_limit, "witness_admission_limit", minimum=1)
        timeout_val = _require_positive_float(
            self.witness_admission_timeout_s, "witness_admission_timeout_s"
        )
        if timeout_val > 86400.0:
            raise ValueError("witness_admission_timeout_s must be <= 86400")
        object.__setattr__(self, "witness_admission_timeout_s", timeout_val)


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
        infra_error_pause_threshold=_require_int(
            data.get("infra_error_pause_threshold", 5),
            f"hills[{index}].infra_error_pause_threshold",
            minimum=0,
        ),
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
        model=_require_optional_path_str(data.get("model"), f"hills[{index}].model"),
        max_budget_usd=(
            None
            if data.get("max_budget_usd") is None
            else _require_positive_float(
                data.get("max_budget_usd"), f"hills[{index}].max_budget_usd"
            )
        ),
        extra_args=_require_extra_args(data.get("extra_args", ()), f"hills[{index}].extra_args"),
        track_id=_require_optional_track_id(data.get("track_id"), f"hills[{index}].track_id"),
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
        decoded: object = _loads_strict_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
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
    raw_track_floors = root.get("track_floors")
    track_floors: Mapping[str, int] = (
        _EMPTY_TRACK_FLOORS
        if raw_track_floors is None
        else _require_track_floors(raw_track_floors, "manifest.track_floors")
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
        witness_admission_dir=_require_optional_path_str(
            root.get("witness_admission_dir"), "manifest.witness_admission_dir"
        ),
        witness_admission_limit=_require_int(
            root.get("witness_admission_limit", DEFAULT_WITNESS_ADMISSION_LIMIT),
            "manifest.witness_admission_limit",
            minimum=1,
        ),
        witness_admission_timeout_s=_require_positive_float(
            root.get("witness_admission_timeout_s", DEFAULT_WITNESS_ADMISSION_TIMEOUT_S),
            "manifest.witness_admission_timeout_s",
        ),
        track_floors=track_floors,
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

    def shutdown(self, timeout_s: float = 5.0) -> tuple[DispatchedSlot, ...]:
        """Stop accepting dispatches, reap tracked work, and return uncompleted slots."""
        del timeout_s
        return ()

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
    stdout_file: BinaryIO
    stderr_file: BinaryIO
    bound: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    worker_epoch: int | None = None
    dispatch_id: str | None = None
    terminated_by_shutdown: bool = False
    reporting: bool = False
    outcome_reported: bool = False
    reaper: threading.Thread | None = None


_WITNESS_ADMISSION_FLAGS = (
    "--witness-admission-dir",
    "--witness-admission-limit",
    "--witness-admission-timeout-s",
    "--witness-admission-group",
)


def _default_fleet_argv(
    hill: HillConfig,
    worker_id: str,
    worker_url: str,
    *,
    witness_admission_dir: str | None = None,
    witness_admission_limit: int = DEFAULT_WITNESS_ADMISSION_LIMIT,
    witness_admission_timeout_s: float = DEFAULT_WITNESS_ADMISSION_TIMEOUT_S,
) -> list[str]:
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
    if hill.model is not None:
        argv.extend(["--model", hill.model])
    if hill.max_budget_usd is not None:
        argv.extend(["--max-budget-usd", str(hill.max_budget_usd)])
    if hill.extra_args:
        if witness_admission_dir is not None:
            for arg in hill.extra_args:
                if any(
                    arg == flag or arg.startswith(f"{flag}=") for flag in _WITNESS_ADMISSION_FLAGS
                ):
                    raise ValueError(
                        f"hill {hill.hill_id!r} extra_args cannot set {arg!r} when "
                        "portfolio witness_admission_dir is enabled"
                    )
        argv.extend(hill.extra_args)
    if witness_admission_dir is not None:
        argv.extend(
            [
                "--witness-admission-dir",
                witness_admission_dir,
                "--witness-admission-limit",
                str(witness_admission_limit),
                "--witness-admission-timeout-s",
                str(witness_admission_timeout_s),
                "--witness-admission-group",
                hill.effective_track_id,
            ]
        )
    return argv


def validate_default_fleet_argv(
    hill: HillConfig,
    *,
    witness_admission_dir: str | None = None,
    witness_admission_limit: int = DEFAULT_WITNESS_ADMISSION_LIMIT,
    witness_admission_timeout_s: float = DEFAULT_WITNESS_ADMISSION_TIMEOUT_S,
) -> list[str]:
    """Validate that a hill's default ``fleet_runner`` argv satisfies its CLI parser.

    Requires ``problem_path`` and ``ledger_dir`` on ``hill`` and parses the
    effective built flags (including ``model``, ``max_budget_usd``, and
    ``extra_args``) against ``fleet_runner.build_parser().parse_args(...)``.
    Raises ``ValueError`` on any missing or invalid arguments so misconfigured
    manifests fail fast at daemon startup before scheduling begins.
    """
    if hill.problem_path is None:
        raise ValueError(
            f"hill {hill.hill_id!r} requires 'problem_path' for default fleet_runner dispatch"
        )
    if hill.ledger_dir is None:
        raise ValueError(
            f"hill {hill.hill_id!r} requires 'ledger_dir' for default fleet_runner dispatch"
        )
    argv = _default_fleet_argv(
        hill,
        "startup-check",
        "http://127.0.0.1:18910",
        witness_admission_dir=witness_admission_dir,
        witness_admission_limit=witness_admission_limit,
        witness_admission_timeout_s=witness_admission_timeout_s,
    )
    flags = argv[3:]
    parser = fleet_runner.build_parser()
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            parser.parse_args(flags)
    except SystemExit as exc:
        detail = (
            err_buf.getvalue().strip()
            or out_buf.getvalue().strip()
            or f"fleet_runner exited with code {exc.code}"
        )
        raise ValueError(
            f"hill {hill.hill_id!r} default fleet_runner argv failed validation: {detail}"
        ) from None
    return argv


def _render_command_template(
    template: Sequence[str],
    hill: HillConfig,
    worker_id: str,
    worker_url: str,
) -> list[str]:
    replacements: dict[str, str] = {
        "{hill_id}": hill.hill_id,
        "{track_id}": hill.effective_track_id,
        "{problem_id}": hill.problem_id,
        "{worker_id}": worker_id,
        "{worker_url}": worker_url,
        "{problem_path}": hill.problem_path or "",
        "{repo_path}": hill.repo_path or "",
        "{ledger_dir}": hill.ledger_dir or "",
        "{model}": hill.model or "",
        "{max_budget_usd}": "" if hill.max_budget_usd is None else str(hill.max_budget_usd),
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


def _read_bounded_tail(fh: BinaryIO, max_bytes: int) -> bytes:
    fh.seek(0, os.SEEK_END)
    size = fh.tell()
    start = max(0, size - max_bytes)
    fh.seek(start)
    return fh.read(max_bytes)


def _extract_outcome_marker(obj: Mapping[str, object]) -> bool | None:
    """Inspect a parsed JSON summary dict for an explicit improvement outcome.

    Returns ``True``/``False`` when an explicit marker is present, or ``None``
    when the object carries no outcome fields.
    """
    if "improved" in obj and isinstance(obj["improved"], bool):
        return obj["improved"]
    if "promoted" in obj:
        promoted = obj["promoted"]
        if type(promoted) is int:
            return promoted > 0
    raw_summary = obj.get("summary")
    if isinstance(raw_summary, Mapping):
        summary = cast(Mapping[str, object], raw_summary)
        if "improved" in summary and isinstance(summary["improved"], bool):
            return summary["improved"]
        if "promoted" in summary:
            promoted = summary["promoted"]
            if type(promoted) is int:
                return promoted > 0
    return None


def parse_episode_improved(returncode: int, stdout_tail: bytes) -> bool:
    """Determine whether a finished episode improved the hill from exit code and stdout.

    Outcome contract:
    - ``returncode != 0`` -> ``False`` (always).
    - ``returncode == 0`` with a structured JSON summary line (such as
      ``fleet_runner.main()``'s trailing ``summary.to_dict()`` JSON line or a
      custom command JSON line) containing explicit ``"improved": true`` or
      integer ``"promoted" > 0`` (at top-level or under ``"summary"``) -> ``True``.
    - ``returncode == 0`` with ``"improved": false``, ``"promoted": 0``, or no
      structured positive improvement marker -> ``False`` (fail-closed; exit 0
      alone never counts as an improvement).
    """
    if returncode != 0:
        return False
    text = stdout_tail.decode("utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if not line.startswith("{"):
            continue
        try:
            parsed: object = json.loads(line, parse_constant=_reject_nonfinite)
        except (json.JSONDecodeError, ValueError, RecursionError):
            continue
        if isinstance(parsed, dict):
            marker = _extract_outcome_marker(cast(Mapping[str, object], parsed))
            if marker is not None:
                return marker
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed_whole: object = json.loads(stripped, parse_constant=_reject_nonfinite)
        except (json.JSONDecodeError, ValueError, RecursionError):
            return False
        if isinstance(parsed_whole, dict):
            marker = _extract_outcome_marker(cast(Mapping[str, object], parsed_whole))
            if marker is not None:
                return marker
    return False


class _Backpressure(str):
    """Only a typed fleet summary, never raw subprocess stderr, can defer a slot."""


def parse_episode_infra_error(returncode: int, stdout_tail: bytes) -> str | None:
    """Only trust the fleet's trailing summary, not incidental JSON in earlier logs."""
    if returncode != 0:
        return f"subprocess exited with rc={returncode}"
    try:
        summary = _loads_strict_json(stdout_tail.rstrip().rpartition(b"\n")[2].decode())
    except (ValueError, RecursionError):
        return None
    if isinstance(summary, dict):
        obj = cast(dict[str, object], summary)
        if obj.get("infra_error") is True:
            reason = obj.get("infra_error_reason")
            if isinstance(reason, str) and reason in fleet_runner.BACKPRESSURE_REASONS:
                return _Backpressure(reason)
            return reason if isinstance(reason, str) and reason else "infrastructure_error"
    return None


def _terminate_and_reap(proc: subprocess.Popen[bytes], *, timeout_s: float = 1.0) -> None:
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.terminate()
    if proc.poll() is None:
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError):
                proc.wait(timeout=2.0)


class SubprocessDispatchRunner(DispatchExecutor):
    """Launches single-episode subprocesses without a shell and reaps them asynchronously.

    Each child process writes stdout and stderr to unlinked temporary files
    (avoiding ``PIPE`` buffer deadlocks while preserving bounded tails) and is
    tracked by a daemon reaper thread that waits for exact ``(worker_epoch,
    dispatch_id)`` binding from ``DispatchedSlot`` before reporting episode
    completion to the supervisor.

    Episode improvement is parsed strictly via :func:`parse_episode_improved`:
    non-zero exits report infrastructure errors with bounded stderr via
    ``on_error`` when configured, otherwise they report ``improved=False``.
    Exit code 0 requires an explicit structured JSON summary
    marker (``"improved": true`` or integer ``"promoted" > 0``).
    """

    def __init__(
        self,
        hills: Mapping[str, HillConfig],
        on_complete: Callable[[str, bool, str, int | None, str | None], None],
        *,
        on_error: Callable[[str, str, int | None, str | None, str], None] | None = None,
        command_builder: Callable[[HillConfig, str, str], Sequence[str]] | None = None,
        command_template: Sequence[str] | None = None,
        epoch_resolver: Callable[[str], int | None] | None = None,
        env: Mapping[str, str] | None = None,
        witness_admission_dir: str | None = None,
        witness_admission_limit: int = DEFAULT_WITNESS_ADMISSION_LIMIT,
        witness_admission_timeout_s: float = DEFAULT_WITNESS_ADMISSION_TIMEOUT_S,
    ) -> None:
        if witness_admission_dir and (command_builder is not None or command_template is not None):
            raise ValueError("Witness admission requires default fleet dispatch")
        if command_builder is not None and command_template is not None:
            raise ValueError("specify at most one of command_builder or command_template")
        if command_template is not None:
            if not command_template:
                raise ValueError("command_template must be non-empty")
            for token in command_template:
                _require_str_no_nul(token, "command_template item")
        self._witness_admission_dir = _require_optional_path_str(
            witness_admission_dir, "witness_admission_dir"
        )
        self._witness_admission_limit = _require_int(
            witness_admission_limit, "witness_admission_limit", minimum=1
        )
        self._witness_admission_timeout_s = _require_positive_float(
            witness_admission_timeout_s, "witness_admission_timeout_s"
        )
        if self._witness_admission_timeout_s > 86400.0:
            raise ValueError("witness_admission_timeout_s must be <= 86400")
        self._hills: dict[str, HillConfig] = dict(hills)
        if command_builder is None and command_template is None:
            for hill in self._hills.values():
                validate_default_fleet_argv(
                    hill,
                    witness_admission_dir=self._witness_admission_dir,
                    witness_admission_limit=self._witness_admission_limit,
                    witness_admission_timeout_s=self._witness_admission_timeout_s,
                )
        self._on_complete = on_complete
        self._on_error = on_error
        self._command_builder = command_builder
        self._command_template = None if command_template is None else tuple(command_template)
        self._epoch_resolver = epoch_resolver
        self._extra_env = None if env is None else dict(env)
        self._lock = threading.Lock()
        self._shutting_down = False
        self._active: list[_TrackedSubprocess] = []
        self._pending_tick: list[_TrackedSubprocess] | None = None
        self._completion_errors: deque[str] = deque(maxlen=50)
        self._recent_stderr_tails: deque[tuple[str, str, int, str]] = deque(maxlen=64)

    @property
    def completion_errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._completion_errors)

    @property
    def recent_stderr_tails(self) -> tuple[tuple[str, str, int, str], ...]:
        with self._lock:
            return tuple(self._recent_stderr_tails)

    def _build_argv(self, hill_id: str, worker_id: str, url: str) -> list[str]:
        hill = self._hills.get(hill_id)
        if hill is None:
            raise ValueError(f"unknown hill_id for dispatch: {hill_id!r}")
        if self._command_builder is not None:
            raw_argv = list(self._command_builder(hill, worker_id, url))
        elif self._command_template is not None:
            raw_argv = _render_command_template(self._command_template, hill, worker_id, url)
        else:
            raw_argv = _default_fleet_argv(
                hill,
                worker_id,
                url,
                witness_admission_dir=self._witness_admission_dir,
                witness_admission_limit=self._witness_admission_limit,
                witness_admission_timeout_s=self._witness_admission_timeout_s,
            )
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

        with contextlib.ExitStack() as temp_stack:
            stdout_file: BinaryIO = temp_stack.enter_context(tempfile.TemporaryFile(mode="w+b"))
            stderr_file: BinaryIO = temp_stack.enter_context(tempfile.TemporaryFile(mode="w+b"))
            proc: subprocess.Popen[bytes] = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                shell=False,
                env=child_env,
            )
            handle = _TrackedSubprocess(
                hill_id=hill_id,
                worker_id=worker_id,
                url=url,
                proc=proc,
                stdout_file=stdout_file,
                stderr_file=stderr_file,
            )
            reaper = threading.Thread(
                target=self._reap,
                args=(handle,),
                name=f"swarmlab-reaper-{hill_id}-{worker_id}",
                daemon=True,
            )
            handle.reaper = reaper

            # Transactional registration: only append to _active / _pending_tick
            # AFTER reaper.start() succeeds so a Thread.start() failure can never
            # leak an unmanaged child or shift positional slot binding.
            reaper_started = False
            try:
                with self._lock:
                    if self._shutting_down:
                        raise RuntimeError("subprocess dispatcher is shutting down")
                    reaper.start()
                    reaper_started = True
                    if not in_tick:
                        handle.worker_epoch = (
                            None
                            if self._epoch_resolver is None
                            else self._epoch_resolver(worker_id)
                        )
                        handle.bound.set()
                    self._active.append(handle)
                    if self._pending_tick is not None:
                        self._pending_tick.append(handle)
            except BaseException:
                if not reaper_started:
                    _terminate_and_reap(proc)
                raise
            # Transfer temp file ownership to the running reaper thread.
            temp_stack.pop_all()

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
                    handle.dispatch_id = slots[idx].dispatch_id
                elif self._epoch_resolver is not None:
                    handle.worker_epoch = self._epoch_resolver(handle.worker_id)
                handle.bound.set()
            return
        for handle, slot in zip(pending, slots, strict=True):
            handle.worker_epoch = slot.worker_epoch
            handle.dispatch_id = slot.dispatch_id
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
        stdout_tail = b""
        stderr_tail_text = ""
        rc = -1
        try:
            rc = handle.proc.wait()
            with contextlib.suppress(OSError):
                stdout_tail = _read_bounded_tail(handle.stdout_file, MAX_CHILD_STDOUT_BYTES)
            if rc != 0:
                with contextlib.suppress(OSError):
                    raw_err = _read_bounded_tail(handle.stderr_file, MAX_CHILD_STDERR_BYTES)
                    stderr_tail_text = raw_err.decode("utf-8", errors="replace").strip()
                with self._lock:
                    self._recent_stderr_tails.append(
                        (handle.hill_id, handle.worker_id, rc, stderr_tail_text)
                    )
                if stderr_tail_text:
                    _LOGGER.warning(
                        "episode subprocess failed hill=%s worker=%s rc=%d stderr_tail=%s",
                        handle.hill_id,
                        handle.worker_id,
                        rc,
                        stderr_tail_text,
                    )
                else:
                    _LOGGER.warning(
                        "episode subprocess failed hill=%s worker=%s rc=%d",
                        handle.hill_id,
                        handle.worker_id,
                        rc,
                    )
            handle.bound.wait()
            with self._lock:
                if handle.terminated_by_shutdown:
                    should_report = False
                else:
                    handle.reporting = True
                    should_report = True
            if should_report:
                improved = parse_episode_improved(rc, stdout_tail)
                infra_reason = parse_episode_infra_error(rc, stdout_tail)
                try:
                    if infra_reason is not None and self._on_error is not None:
                        self._on_error(
                            handle.hill_id,
                            handle.worker_id,
                            handle.worker_epoch,
                            handle.dispatch_id,
                            infra_reason if rc == 0 else stderr_tail_text or infra_reason,
                        )
                    else:
                        self._on_complete(
                            handle.hill_id,
                            improved,
                            handle.worker_id,
                            handle.worker_epoch,
                            handle.dispatch_id,
                        )
                except Exception as exc:
                    with self._lock:
                        self._completion_errors.append(
                            f"{handle.hill_id}/{handle.worker_id}: {exc!r}"[:1024]
                        )
                else:
                    with self._lock:
                        handle.outcome_reported = True
        finally:
            with contextlib.suppress(OSError):
                handle.stdout_file.close()
            with contextlib.suppress(OSError):
                handle.stderr_file.close()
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

    def shutdown(self, timeout_s: float = 5.0) -> tuple[DispatchedSlot, ...]:
        timeout = _require_positive_float(timeout_s, "timeout_s")
        with self._lock:
            self._shutting_down = True
            pending = self._pending_tick
            self._pending_tick = None
            active = list(self._active)
            if pending is not None:
                for handle in pending:
                    if not handle.reporting and not handle.outcome_reported:
                        handle.terminated_by_shutdown = True
                        handle.bound.set()
            for handle in active:
                if not handle.reporting and not handle.outcome_reported:
                    handle.terminated_by_shutdown = True
                    handle.bound.set()

        for handle in active:
            if handle.terminated_by_shutdown and handle.proc.poll() is None:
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

        cancelled: list[DispatchedSlot] = []
        with self._lock:
            for handle in active:
                if not handle.outcome_reported:
                    cancelled.append(
                        DispatchedSlot(
                            hill_id=handle.hill_id,
                            worker_id=handle.worker_id,
                            url=handle.url,
                            worker_epoch=handle.worker_epoch,
                            dispatch_id=handle.dispatch_id,
                        )
                    )
        return tuple(cancelled)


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
    """Authenticated local/cluster HTTP control server for ``PortfolioDaemonApp``.

    Bind safety and token length (>=16 bytes) are enforced via
    :func:`swarmlab.cluster.service_guard.require_safe_bind`.

    Authentication scope:
        ``GET /v1/health`` is intentionally unauthenticated for load-balancer
        and supervisor liveness probes and returns only coarse aggregate counts
        (``ok``, ``ticks``, ``healthy_workers``, ``active_slots``). All other
        routes (``/v1/status`` and all ``POST`` mutating routes) require a
        matching token via ``X-Swarmlab-Control-Token`` or ``Authorization:
        Bearer`` whenever a control token is configured.
    """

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
        token_bytes = _validate_control_token(clean_host, control_token)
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
                raw_len = lengths[0].strip()
                if not raw_len or not (raw_len.isascii() and raw_len.isdigit()):
                    raise _HTTPError(400, "invalid Content-Length header")
                size = int(raw_len)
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
                    parsed: object = _loads_strict_json(raw.decode("utf-8"))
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
                    # Intentionally unauthenticated liveness endpoint: coarse aggregate counts only.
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
                except ControlNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                    return
                except ControlConflictError as exc:
                    self._send_json(409, {"ok": False, "error": str(exc)})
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


def _parse_worker_mutations_from_state(
    path: Path,
) -> tuple[dict[str, WorkerRecord], dict[str, str], set[str]]:
    raw = _read_bounded_regular_file(path, max_bytes=MAX_MANIFEST_BYTES, label="state")
    try:
        decoded = _loads_strict_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"malformed state JSON: {exc}") from exc
    root = _require_mapping(decoded, "state")
    raw_muts = root.get("worker_mutations")
    if raw_muts is None:
        return {}, {}, set()
    muts = _require_mapping(raw_muts, "state.worker_mutations")
    _check_allowed_keys(
        muts,
        frozenset({"registered", "drained", "deregistered"}),
        "state.worker_mutations",
    )
    registered: dict[str, WorkerRecord] = {}
    raw_reg = muts.get("registered", [])
    if not isinstance(raw_reg, list):
        raise ValueError("state.worker_mutations.registered must be a list")
    for idx, entry in enumerate(cast(list[object], raw_reg)):
        wb = _parse_worker_bootstrap(entry, idx)
        if wb.worker_id in registered:
            raise ValueError(f"duplicate worker_id in saved worker_mutations: {wb.worker_id!r}")
        registered[wb.worker_id] = wb.to_worker_record(last_heartbeat_s=0.0)

    drained: dict[str, str] = {}
    raw_drained = muts.get("drained", {})
    for wid, reason in _require_mapping(raw_drained, "state.worker_mutations.drained").items():
        clean_wid = _require_nonempty_str(wid, "drained worker_id")
        if not isinstance(reason, str):
            raise ValueError("drained reason must be a string")
        drained[clean_wid] = reason

    deregistered: set[str] = set()
    raw_dereg = muts.get("deregistered", [])
    if not isinstance(raw_dereg, list):
        raise ValueError("state.worker_mutations.deregistered must be a list")
    for item in cast(list[object], raw_dereg):
        deregistered.add(_require_nonempty_str(item, "deregistered worker_id"))

    return registered, drained, deregistered


class _TrackAwarePortfolioSupervisor(PortfolioSupervisor):
    """PortfolioSupervisor subclass enforcing optional track floors and rollback-safe state.

    Rollback compatibility note:
        Older ``PortfolioSupervisor.load_state`` builds ``HillSpec(**fields)`` and
        rejects unknown keys such as ``track_id``. To preserve rollback safety for
        legacy and default-track manifests, ``save_state`` omits ``track_id`` when it
        is ``None`` or equal to ``hill_id``. When distinct explicit ``track_id``
        values are configured, operators should back up state files before rollout.
    """

    def __init__(
        self,
        registry: WorkerRegistry,
        dispatcher: Callable[[str, str, str], object],
        *,
        health_poller: WorkerHealthPoller | None = None,
        headroom_probe: Callable[[], PoolHeadroom] | None = None,
        worker_ttl_s: float = 60.0,
        track_floors: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(
            registry,
            dispatcher,
            health_poller=health_poller,
            headroom_probe=headroom_probe,
            worker_ttl_s=worker_ttl_s,
        )
        self._track_floors: Mapping[str, int] = (
            _EMPTY_TRACK_FLOORS
            if not track_floors
            else MappingProxyType(dict(sorted(track_floors.items())))
        )

    def tick(
        self,
        now: float | None = None,
        *,
        headroom: PoolHeadroom | RouterHeadroomSnapshot | None = None,
    ) -> SupervisorTickResult:
        if not self._track_floors:
            return super().tick(now=now, headroom=headroom)

        with self._ticks:
            if self.poller:
                self.poller.poll(now)

            router_snapshot: RouterHeadroomSnapshot | None = None
            raw_headroom: PoolHeadroom | None = None
            if headroom is None:
                if isinstance(self.probe, RouterHeadroomProbe):
                    router_snapshot = self.probe.probe_snapshot()
                    if router_snapshot is None:
                        raw_headroom = self.probe.fallback
                elif self.probe is not None:
                    raw_headroom = self.probe()
                else:
                    raw_headroom = PoolHeadroom(0, 0)
            elif isinstance(headroom, RouterHeadroomSnapshot):
                router_snapshot = headroom
            else:
                raw_headroom = headroom

            ts = time.time() if now is None else _require_nonneg_float(now, "now")
            with self._lock:
                snapshots = self.registry.snapshot(now=ts, ttl_s=self.worker_ttl_s)
                by_id = {s.record.worker_id: s for s in snapshots}
                self._reclaim_stale_workers_locked(by_id)

                if router_snapshot is not None:
                    f_active, o_active, a_active = self._tracked_rollouts_by_tier_locked()
                    effective_headroom = adjust_headroom_for_active_rollouts(
                        router_snapshot,
                        frontier_active=f_active,
                        oss_active=o_active,
                        any_active=a_active,
                    )
                else:
                    assert raw_headroom is not None
                    effective_headroom = raw_headroom

                tracked: Counter[str] = Counter()
                for (_, worker, _), count in self._slots.items():
                    tracked[worker] += count
                workers = [
                    s.capability.with_tracked(tracked[s.record.worker_id]) for s in snapshots
                ]
                plan = allocate_portfolio(
                    self._hills.values(),
                    workers,
                    effective_headroom,
                    track_floors=self._track_floors,
                )
                self._tick_seq += 1
                tick_num = self._tick_seq
                batch: list[DispatchedSlot] = []
                for h, placements in sorted(plan.assignments.items()):
                    for w, n in sorted(placements.items()):
                        if not n:
                            continue
                        snap = by_id[w]
                        self._slots[h, w, snap.epoch] += n
                        self._worker_identities[w] = (
                            snap.epoch,
                            snap.record.metadata.get("daemon_id", ""),
                        )
                        hill = self._hills[h]
                        self._hills[h] = _replace(hill, active_slots=hill.active_slots + n)
                        for _ in range(n):
                            self._dispatch_seq += 1
                            did = f"d-{tick_num}-{self._dispatch_seq}"
                            self._reservations[did] = (h, w, snap.epoch)
                            batch.append(
                                DispatchedSlot(
                                    h,
                                    w,
                                    snap.record.url,
                                    snap.epoch,
                                    dispatch_id=did,
                                )
                            )

            sent: list[tuple[str, str, str]] = []
            sent_slots: list[DispatchedSlot] = []
            errors: list[str] = []
            processed = 0
            try:
                for item in batch:
                    if item.dispatch_id is None:
                        processed += 1
                        continue
                    with self._lock:
                        reservation = self._reservations.get(item.dispatch_id)
                        hill = self._hills.get(item.hill_id)
                        if (
                            reservation is None
                            or reservation[2] != self.registry.epoch(item.worker_id)
                            or hill is None
                            or hill.is_paused
                        ):
                            if reservation is not None:
                                self._consume_reservation_locked(item.dispatch_id)
                            processed += 1
                            continue
                    try:
                        self.dispatcher(item.hill_id, item.worker_id, item.url)
                    except Exception as exc:
                        tail = repr(exc)
                        with self._lock:
                            if item.dispatch_id in self._reservations:
                                self._consume_reservation_locked(item.dispatch_id)
                            self._record_infra_error_locked(item.hill_id, tail)
                        errors.append(f"{item.hill_id}/{item.worker_id}: {exc!r}")
                        processed += 1
                    else:
                        sent.append((item.hill_id, item.worker_id, item.url))
                        sent_slots.append(item)
                        processed += 1
            finally:
                if processed < len(batch):
                    with self._lock:
                        for pending_item in batch[processed:]:
                            self._release(
                                pending_item.hill_id,
                                pending_item.worker_id,
                                worker_epoch=pending_item.worker_epoch,
                                dispatch_id=pending_item.dispatch_id,
                            )

            return SupervisorTickResult(
                plan,
                tuple(sent),
                tuple(errors),
                effective_headroom,
                sum(w.healthy for w in workers),
                ts,
                dispatched_slots=tuple(sent_slots),
            )

    def save_state(
        self,
        path: Path | str,
        *,
        extra: Mapping[str, object] | None = None,
    ) -> Path:
        target = Path(path)
        if target.is_symlink():
            raise ValueError(f"refusing to overwrite symlink state path: {target}")
        if target.exists() and target.is_dir():
            raise ValueError(f"state path is a directory: {target}")
        reserved_keys = frozenset(
            {
                "version",
                "hills",
                "slots",
                "reservations",
                "worker_daemon_ids",
                "worker_epochs",
            }
        )
        extra_map: Mapping[str, object] | None = None
        if extra is not None:
            extra_map = _require_mapping(extra, "extra")
            overlap = set(extra_map.keys()) & reserved_keys
            if overlap:
                raise ValueError(f"extra state keys collide with reserved keys: {sorted(overlap)}")
        with self._lock:
            slot_rows = [
                [h, w, n, ep]
                for (h, w, ep), n in sorted(
                    self._slots.items(),
                    key=lambda kv: (kv[0][0], kv[0][1], -1 if kv[0][2] is None else kv[0][2]),
                )
            ]
            reservation_rows = [
                [did, h, w, ep] for did, (h, w, ep) in sorted(self._reservations.items())
            ]
            serialized_hills: list[dict[str, object]] = []
            for h in self._hills.values():
                row: dict[str, object] = dict(asdict(h), required_tags=sorted(h.required_tags))
                if h.track_id is None or h.track_id == h.hill_id:
                    row.pop("track_id", None)
                serialized_hills.append(row)
            state: dict[str, object] = {
                "version": 1,
                "hills": serialized_hills,
                "slots": slot_rows,
                "reservations": reservation_rows,
                "worker_daemon_ids": {
                    w: daemon_id
                    for w, (_, daemon_id) in sorted(self._worker_identities.items())
                    if daemon_id
                },
                "worker_epochs": {
                    w: epoch
                    for w, (epoch, _) in sorted(self._worker_identities.items())
                    if epoch is not None
                },
            }
            if extra_map is not None:
                state.update(extra_map)
        raw = json.dumps(state).encode("utf-8")
        if len(raw) > MAX_STATE_BYTES:
            raise ValueError("state too large")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            if target.is_symlink():
                raise ValueError(f"refusing to overwrite symlink state path: {target}")
            if target.exists() and target.is_dir():
                raise ValueError(f"state path is a directory: {target}")
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return target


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
        drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
        router_url: str | None = None,
        witness_admission_dir: str | Path | None = None,
        witness_admission_limit: int | None = None,
        witness_admission_timeout_s: float | None = None,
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
        self.drain_timeout_s = _require_positive_float(drain_timeout_s, "drain_timeout_s")
        effective_router_url = manifest.router_url if router_url is None else router_url
        self.router_url = (
            None
            if effective_router_url is None
            else _validate_http_url(effective_router_url, "router_url")
        )
        raw_adm_dir = (
            manifest.witness_admission_dir
            if witness_admission_dir is None
            else str(witness_admission_dir)
        )
        self.witness_admission_dir = _require_optional_path_str(
            raw_adm_dir, "witness_admission_dir"
        )
        self.witness_admission_limit = _require_int(
            manifest.witness_admission_limit
            if witness_admission_limit is None
            else witness_admission_limit,
            "witness_admission_limit",
            minimum=1,
        )
        self.witness_admission_timeout_s = _require_positive_float(
            manifest.witness_admission_timeout_s
            if witness_admission_timeout_s is None
            else witness_admission_timeout_s,
            "witness_admission_timeout_s",
        )
        if self.witness_admission_dir:
            if dispatcher is not None:
                raise ValueError("Witness admission requires default fleet dispatch")
            try:
                WitnessAdmissionGate(
                    self.witness_admission_dir, limit=self.witness_admission_limit
                ).preflight()
            except OSError as exc:
                raise ValueError(f"Witness admission directory unusable: {exc}") from exc
        if self.witness_admission_timeout_s > 86400.0:
            raise ValueError("witness_admission_timeout_s must be <= 86400")
        self.dry_run = _require_bool(dry_run, "dry_run")
        self._clock = time.time if clock is None else clock
        self._monotonic = time.monotonic if monotonic_clock is None else monotonic_clock
        self.stop_event = threading.Event() if stop_event is None else stop_event

        self._tick_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self._ticks = 0
        self._tick_errors = 0
        self._last_tick_error: str | None = None
        self._last_tick: SupervisorTickResult | None = None
        self._last_poll_mono: float | None = None
        self._poll_requested = False
        self._state_version = 0
        self._saved_version = 0
        self._closed = False

        self._registered_workers: dict[str, WorkerRecord] = {}
        self._drained_workers: dict[str, str] = {}
        self._deregistered_workers: set[str] = set()

        self.hills_by_id: dict[str, HillConfig] = {h.hill_id: h for h in manifest.hills}
        self._manifest_worker_ids: frozenset[str] = frozenset(w.worker_id for w in manifest.workers)
        self.registry = (
            WorkerRegistry(expected_build_sha=resolve_build_sha()) if registry is None else registry
        )

        # Load persisted worker mutations (if any) before reconciling workers so
        # HTTP register/drain/deregister mutations survive restart while keeping
        # manifest updates authoritative for manifest-defined workers.
        has_state_file = self.state_path is not None and (
            self.state_path.exists() or self.state_path.is_symlink()
        )
        if has_state_file and self.state_path is not None:
            saved_reg, saved_drained, saved_dereg = _parse_worker_mutations_from_state(
                self.state_path
            )
            self._registered_workers = saved_reg
            self._drained_workers = saved_drained
            self._deregistered_workers = saved_dereg

        # Register manifest bootstrap workers as awaiting their first health probe
        # (last_heartbeat_s=0.0) so dead manifest workers never receive tick-1 work
        # before passing a health check.
        for worker_cfg in manifest.workers:
            if worker_cfg.worker_id in self._deregistered_workers:
                continue
            if self.registry.get(worker_cfg.worker_id) is None:
                self.registry.register(worker_cfg.to_worker_record(), now=0.0)

        for wid, rec in sorted(self._registered_workers.items()):
            if wid in self._deregistered_workers or wid in self._manifest_worker_ids:
                continue
            if self.registry.get(wid) is None:
                self.registry.register(rec, now=0.0)

        for wid, reason in sorted(self._drained_workers.items()):
            if self.registry.get(wid) is not None:
                self.registry.mark_draining(wid, reason=reason)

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
                on_error=self._on_subprocess_error,
                epoch_resolver=self.registry.epoch,
                witness_admission_dir=self.witness_admission_dir,
                witness_admission_limit=self.witness_admission_limit,
                witness_admission_timeout_s=self.witness_admission_timeout_s,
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

        self.supervisor: PortfolioSupervisor = _TrackAwarePortfolioSupervisor(
            self.registry,
            self.dispatcher,
            health_poller=None,
            headroom_probe=effective_probe,
            worker_ttl_s=self.worker_ttl_s,
            track_floors=manifest.track_floors,
        )

        if has_state_file and self.state_path is not None:
            self.supervisor.load_state(self.state_path, replace=True)
            # A newly started daemon process owns zero live child processes: clear
            # all restored slot reservations while preserving runtime progress counters.
            self.supervisor.clear_reservations()

        # Manifest is the source of truth for the active hill set and static policy.
        self.supervisor.reconcile_hills([hill_cfg.to_hill_spec() for hill_cfg in manifest.hills])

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
            self._state_version += 1

    @property
    def is_state_dirty(self) -> bool:
        with self._meta_lock:
            return self._state_version > self._saved_version

    def _worker_mutations_extra(self) -> dict[str, object]:
        with self._meta_lock:
            return {
                "worker_mutations": {
                    "registered": [
                        {
                            "worker_id": rec.worker_id,
                            "url": rec.url,
                            "hardware": rec.hardware,
                            "tags": sorted(rec.tags),
                            "max_slots": rec.max_slots,
                            "witness_only": rec.witness_only,
                            "metadata": dict(sorted(rec.metadata.items())),
                        }
                        for _, rec in sorted(self._registered_workers.items())
                    ],
                    "drained": dict(sorted(self._drained_workers.items())),
                    "deregistered": sorted(self._deregistered_workers),
                }
            }

    def _persist_state_if_needed(self, *, force: bool = False) -> None:
        if self.state_path is None or self.dry_run:
            return
        with self._meta_lock:
            target_version = self._state_version
            if not force and target_version <= self._saved_version:
                return
        self.supervisor.save_state(self.state_path, extra=self._worker_mutations_extra())
        with self._meta_lock:
            self._saved_version = max(self._saved_version, target_version)

    def _on_subprocess_error(
        self,
        hill_id: str,
        worker_id: str,
        worker_epoch: int | None,
        dispatch_id: str | None,
        stderr_tail: str,
    ) -> None:
        self._on_subprocess_complete(
            hill_id, False, worker_id, worker_epoch, dispatch_id, stderr_tail=stderr_tail
        )

    def _on_subprocess_complete(
        self,
        hill_id: str,
        improved: bool,
        worker_id: str,
        worker_epoch: int | None,
        dispatch_id: str | None = None,
        *,
        stderr_tail: str | None = None,
    ) -> None:
        applied = self.supervisor.record_episode_outcome(
            hill_id,
            improved=improved,
            errored=stderr_tail is not None,
            backpressure=isinstance(stderr_tail, _Backpressure),
            stderr_tail=stderr_tail if stderr_tail is not None else "",
            worker_id=worker_id,
            worker_epoch=worker_epoch,
            dispatch_id=dispatch_id,
            release_slot=True,
        )
        if applied:
            self._mark_dirty()

    @property
    def ticks(self) -> int:
        with self._meta_lock:
            return self._ticks

    @property
    def tick_errors(self) -> int:
        with self._meta_lock:
            return self._tick_errors

    @property
    def last_tick_error(self) -> str | None:
        with self._meta_lock:
            return self._last_tick_error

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
            with self._meta_lock:
                poll_requested = self._poll_requested
                self._poll_requested = False
            should_poll = (
                force_poll
                or poll_requested
                or self._last_poll_mono is None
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

            if self.dry_run:
                # Release simulated reservations immediately without fabricating
                # stall/improvement outcomes so multi-tick dry runs never starve.
                for slot in result.dispatched_slots:
                    with contextlib.suppress(KeyError):
                        self.supervisor.release_slot(
                            slot.hill_id,
                            worker_id=slot.worker_id,
                            worker_epoch=slot.worker_epoch,
                            dispatch_id=slot.dispatch_id,
                        )

            after_hills = tuple(self.supervisor.list_hills())
            changed = (not self.dry_run) and (
                bool(result.dispatched) or (before_hills != after_hills)
            )
            with self._meta_lock:
                self._ticks += 1
                self._last_tick = result
                if changed:
                    self._state_version += 1
            self._persist_state_if_needed()
            return result

    def _drain_active_dispatches(self, timeout_s: float) -> bool:
        deadline = self._monotonic() + timeout_s
        while not self.stop_event.is_set() and self.dispatcher.in_flight_count() > 0:
            remaining = deadline - self._monotonic()
            if remaining <= 0.0:
                return False
            if self.dispatcher.wait_all(timeout_s=min(0.1, remaining)):
                return True
        return self.dispatcher.in_flight_count() == 0

    def run(
        self,
        *,
        once: bool = False,
        max_ticks: int | None = None,
        drain_timeout_s: float | None = None,
    ) -> int:
        _require_bool(once, "once")
        if max_ticks is not None:
            _require_int(max_ticks, "max_ticks", minimum=1)
        effective_drain = (
            self.drain_timeout_s
            if drain_timeout_s is None
            else _require_positive_float(drain_timeout_s, "drain_timeout_s")
        )
        self.start()
        try:
            if once:
                self.run_tick(force_poll=True)
                self._drain_active_dispatches(effective_drain)
                return 0
            completed = 0
            while not self.stop_event.is_set():
                try:
                    self.run_tick(force_poll=(completed == 0))
                except Exception as exc:
                    _LOGGER.warning("portfolio tick failed (will retry): %s", exc, exc_info=True)
                    with self._meta_lock:
                        self._tick_errors += 1
                        self._last_tick_error = repr(exc)
                completed += 1
                if max_ticks is not None and completed >= max_ticks:
                    break
                self.stop_event.wait(timeout=self.tick_interval_s)
            if max_ticks is not None:
                self._drain_active_dispatches(effective_drain)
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
        with self._tick_lock:
            cancelled = self.dispatcher.shutdown()
            for slot in cancelled:
                with contextlib.suppress(KeyError):
                    self.supervisor.release_slot(
                        slot.hill_id,
                        worker_id=slot.worker_id,
                        worker_epoch=slot.worker_epoch,
                        dispatch_id=slot.dispatch_id,
                    )
            if self.state_path is not None and not self.dry_run:
                self._persist_state_if_needed(force=True)

    def __enter__(self) -> PortfolioDaemonApp:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- Control server operations --

    def health_snapshot(self) -> dict[str, object]:
        """Return coarse unauthenticated liveness counters (no secrets or topology details)."""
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
        hills_by_track: dict[str, list[HillSpec]] = {}
        for h in hills:
            hills_by_track.setdefault(h.effective_track_id, []).append(h)
        return {
            "ok": True,
            "ticks": self.ticks,
            "witness_admission": {
                "enabled": self.witness_admission_dir is not None,
                "dir": self.witness_admission_dir,
                "limit": self.witness_admission_limit,
                "timeout_s": self.witness_admission_timeout_s,
            },
            "track_floors": dict(sorted(self.manifest.track_floors.items())),
            "tracks": [
                {
                    "track_id": tid,
                    "floor_slots": self.manifest.track_floors.get(tid, 0),
                    "active_slots": sum(h.active_slots for h in track_hills),
                    "hill_ids": [h.hill_id for h in track_hills],
                    "witness_admission_group": tid,
                }
                for tid, track_hills in sorted(hills_by_track.items())
            ],
            "recent_completion_errors": (
                list(self.dispatcher.completion_errors)
                if isinstance(self.dispatcher, SubprocessDispatchRunner)
                else []
            ),
            "hills": [
                {
                    "hill_id": h.hill_id,
                    "track_id": h.effective_track_id,
                    "problem_id": h.problem_id,
                    "required_hardware": h.required_hardware,
                    "required_tags": sorted(h.required_tags),
                    "active_slots": h.active_slots,
                    "min_slots": h.min_slots,
                    "max_slots": h.max_slots,
                    "priority": h.priority,
                    "inference_tier": h.inference_tier,
                    "consecutive_stalls": h.consecutive_stalls,
                    "infra_error_pause_threshold": h.infra_error_pause_threshold,
                    "consecutive_infra_errors": h.consecutive_infra_errors,
                    "infra_error_count": h.infra_error_count,
                    "backpressure_count": h.backpressure_count,
                    "backpressure_streak": h.backpressure_streak,
                    "backpressure_reason": h.backpressure_reason,
                    "circuit_open": h.circuit_open,
                    "pause_reason": h.pause_reason,
                    "recent_stderr_tails": list(h.recent_stderr_tails),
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
                    "pressure_bps": s.record.pressure_bps,
                    "pressure_saturated": s.record.pressure_saturated,
                    "build_sha": s.record.build_sha,
                    "sha_mismatch": s.sha_mismatch,
                    "epoch": s.epoch,
                }
                for s in snaps
            ],
            "reservations": [
                {
                    "dispatch_id": r.dispatch_id,
                    "hill_id": r.hill_id,
                    "worker_id": r.worker_id,
                    "worker_epoch": r.worker_epoch,
                }
                for r in self.supervisor.list_reservations()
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
        prev_epoch = self.registry.epoch(record.worker_id)
        # Register with now=0.0 so HTTP-registered workers must pass a health probe
        # before becoming eligible for dispatch, matching manifest and restored workers.
        stored = self.registry.register(record, now=0.0)
        epoch = self.registry.epoch(stored.worker_id)
        if prev_epoch is not None and epoch != prev_epoch:
            self.supervisor.release_worker(stored.worker_id)
        with self._meta_lock:
            self._deregistered_workers.discard(stored.worker_id)
            self._drained_workers.pop(stored.worker_id, None)
            self._registered_workers[stored.worker_id] = stored
            self._poll_requested = True
        self._mark_dirty()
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
                raise ControlNotFoundError(f"unknown worker_id: {worker_id!r}")
            with self._meta_lock:
                self._drained_workers[worker_id] = raw_reason
        else:
            updated = False
            for _ in range(3):
                existing = self.registry.get(worker_id)
                if existing is None:
                    raise ControlNotFoundError(f"unknown worker_id: {worker_id!r}")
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
                raise ControlNotFoundError(f"unknown worker_id: {worker_id!r}")
            with self._meta_lock:
                self._drained_workers.pop(worker_id, None)
        self._mark_dirty()
        return {"ok": True, "worker_id": worker_id, "draining": draining}

    def control_deregister_worker(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(body, frozenset({"worker_id"}), "deregister body")
        if "worker_id" not in body:
            raise ValueError("worker_id is required")
        worker_id = _require_nonempty_str(body["worker_id"], "worker_id")
        removed = self.registry.deregister(worker_id)
        released = self.supervisor.release_worker(worker_id)
        if not removed and released == 0:
            raise ControlNotFoundError(f"unknown worker_id: {worker_id!r}")
        with self._meta_lock:
            self._registered_workers.pop(worker_id, None)
            self._drained_workers.pop(worker_id, None)
            if worker_id in self._manifest_worker_ids:
                self._deregistered_workers.add(worker_id)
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
        try:
            if paused:
                self.supervisor.pause_hill(hill_id)
            else:
                self.supervisor.resume_hill(hill_id)
        except KeyError as exc:
            raise ControlNotFoundError(f"unknown hill_id: {hill_id!r}") from exc
        self._mark_dirty()
        return {"ok": True, "hill_id": hill_id, "paused": paused}

    def control_complete_episode(self, body: Mapping[str, object]) -> dict[str, object]:
        _check_allowed_keys(
            body,
            frozenset({"hill_id", "improved", "worker_id", "worker_epoch", "dispatch_id"}),
            "episode complete body",
        )
        if "hill_id" not in body:
            raise ValueError("hill_id is required")
        if "improved" not in body:
            raise ValueError("improved is required")
        if "worker_id" not in body:
            raise ValueError("worker_id is required")
        if "worker_epoch" not in body:
            raise ValueError("worker_epoch is required")
        if "dispatch_id" not in body:
            raise ValueError("dispatch_id is required")
        hill_id = _require_nonempty_str(body["hill_id"], "hill_id")
        improved = _require_bool(body["improved"], "improved")
        worker_id = _require_nonempty_str(body["worker_id"], "worker_id")
        worker_epoch = _require_int(body["worker_epoch"], "worker_epoch", minimum=1)
        dispatch_id = _require_nonempty_str(body["dispatch_id"], "dispatch_id")
        try:
            applied = self.supervisor.record_episode_outcome(
                hill_id,
                improved=improved,
                worker_id=worker_id,
                worker_epoch=worker_epoch,
                dispatch_id=dispatch_id,
                release_slot=True,
            )
        except KeyError as exc:
            raise ControlNotFoundError(f"unknown hill_id: {hill_id!r}") from exc
        if not applied:
            raise ControlConflictError(
                "stale, duplicate, or unmatched episode reservation for "
                f"hill={hill_id!r} worker={worker_id!r} epoch={worker_epoch} "
                f"dispatch_id={dispatch_id!r}"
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
        "--witness-admission-dir",
        type=Path,
        default=None,
        help=(
            "Override manifest shared directory for cross-process flock Witness admission "
            "leases across all hills."
        ),
    )
    parser.add_argument(
        "--witness-admission-limit",
        type=int,
        default=None,
        help=(
            "Override global concurrent Witness verification cap per verify host "
            f"(default: {DEFAULT_WITNESS_ADMISSION_LIMIT})."
        ),
    )
    parser.add_argument(
        "--witness-admission-timeout-s",
        type=float,
        default=None,
        help=(
            "Override maximum Witness admission wait timeout in seconds "
            f"(default: {DEFAULT_WITNESS_ADMISSION_TIMEOUT_S})."
        ),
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
    parser.add_argument(
        "--drain-timeout-s",
        type=float,
        default=DEFAULT_DRAIN_TIMEOUT_S,
        help=(
            "Max seconds to wait for active dispatched children to finish before shutdown "
            f"on bounded (--once / --max-ticks) runs (default: {DEFAULT_DRAIN_TIMEOUT_S})."
        ),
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
    witness_admission_dir = cast(Path | None, args.witness_admission_dir)
    witness_admission_limit = cast(int | None, args.witness_admission_limit)
    witness_admission_timeout_s = cast(float | None, args.witness_admission_timeout_s)
    worker_token_env = cast(str | None, args.worker_token_env)
    control_token_env = cast(str | None, args.control_token_env)
    bind_host = cast(str, args.bind_host)
    control_port = cast(int | None, args.control_port)
    once = cast(bool, args.once)
    dry_run = cast(bool, args.dry_run)
    max_ticks = cast(int | None, args.max_ticks)
    drain_timeout_s = cast(float, args.drain_timeout_s)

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
            drain_timeout_s=drain_timeout_s,
            router_url=router_url,
            witness_admission_dir=witness_admission_dir,
            witness_admission_limit=witness_admission_limit,
            witness_admission_timeout_s=witness_admission_timeout_s,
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
