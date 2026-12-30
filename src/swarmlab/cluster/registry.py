"""Thread-safe dynamic worker registry with TTL health, drain, and atomic snapshots."""

from __future__ import annotations

import json
import logging
import math
import os as os  # Re-exported: callers patch file primitives through this module.
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from swarmlab.core.portfolio import HibernationCapacity, WorkerCapability

from ._ops_bounded import check_target, loads_json, read_file, write_file

logger = logging.getLogger(__name__)

SNAPSHOT_SCHEMA_VERSION = 1
MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_FUTURE_SKEW_S = 5.0
MAX_WORKERS = 16_384
MAX_AFFINITIES = 65_536
MAX_WORKER_SLOTS = 1 << 20
MAX_NAME_CHARS = 1024
MAX_URL_CHARS = 4096
MAX_REASON_CHARS = 4096
MAX_TAGS = 256
MAX_METADATA_ENTRIES = 256
MAX_STORAGE_TIERS = 64
# The registry adds these itself. A full record must still accept a heartbeat or a drain.
_OWN_METADATA_KEYS = frozenset({"daemon_id", "drain_reason"})
_BUILD_SHA_MAX_LEN = 128
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$", re.ASCII)


class _UnsetType:
    __slots__ = ()


_UNSET = _UnsetType()


def _require_instance[T](value: object, expected: type[T], name: str) -> T:
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be a {expected.__name__}")
    return value


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding whitespace")
    if len(value) > MAX_NAME_CHARS:
        raise ValueError(f"{name} must be at most {MAX_NAME_CHARS} characters")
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


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_nonneg_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(as_float) or as_float < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return as_float


def _require_tags(value: object, name: str) -> frozenset[str]:
    if not isinstance(value, frozenset):
        raise ValueError(f"{name} must be a frozenset[str]")
    entries = cast(frozenset[object], value)
    if len(entries) > MAX_TAGS:
        raise ValueError(f"{name} must have at most {MAX_TAGS} entries")
    return frozenset(_require_nonempty_str(entry, f"{name} entries") for entry in entries)


def _require_metadata(value: object, name: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a dict[str, str]")
    raw_dict = cast(dict[object, object], value)
    if len(raw_dict.keys() - _OWN_METADATA_KEYS) > MAX_METADATA_ENTRIES:
        raise ValueError(f"{name} must have at most {MAX_METADATA_ENTRIES} entries")
    clean: dict[str, str] = {}
    for key, val in raw_dict.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError(f"{name} keys and values must be strings")
        clean[key] = val
    return clean


def _require_optional_build_sha(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None")
    if (
        not value
        or value != value.strip()
        or len(value) > _BUILD_SHA_MAX_LEN
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise ValueError(
            f"{name} must be a non-empty string without whitespace or control characters "
            f"(max {_BUILD_SHA_MAX_LEN} chars)"
        )
    return value


def parse_worker_build_sha(health_payload: object) -> str | None:
    """Parse ``build_sha`` from a worker ``/v1/health`` JSON object.

    Backwards-compatible with older workers that omit ``build_sha`` (returns ``None``)
    and workers that explicitly report ``build_sha: null`` (returns ``None``).
    Rejects malformed non-string, empty, or control-character values.
    """
    if not isinstance(health_payload, Mapping):
        raise ValueError("health_payload must be a mapping")
    payload = cast(Mapping[object, object], health_payload)
    if "build_sha" not in payload:
        return None
    return _require_optional_build_sha(payload["build_sha"], "build_sha")


_HIBERNATION_KEYS = (
    "worker_epoch",
    "max_active_exec_slots",
    "active_exec_slots",
    "max_hibernated_session_slots",
    "hibernated_session_slots",
    "max_logical_sessions",
    "logical_sessions",
    "wake_queue_depth",
    "admissible_new",
)


def parse_hibernation_v1(health_payload: object) -> HibernationCapacity | None:
    """Parse ``hibernation_v1`` from ``/v1/health``. Absent means no oversubscription.

    Raises ``ValueError`` for anything malformed, inconsistent or of another version.
    Unknown extra keys are ignored so a worker can add fields within version 1.
    """
    if not isinstance(health_payload, Mapping):
        raise ValueError("health_payload must be a mapping")
    payload = cast(Mapping[object, object], health_payload)
    if "hibernation_v1" not in payload:
        return None
    raw = payload["hibernation_v1"]
    if not isinstance(raw, Mapping):
        raise ValueError("hibernation_v1 must be a JSON object")
    obj = cast(Mapping[object, object], raw)
    if _require_int(obj.get("version"), "hibernation_v1.version") != 1:
        raise ValueError("unsupported hibernation_v1.version")
    tiers = obj.get("tier_free_bytes")
    if not isinstance(tiers, Mapping):
        raise ValueError("hibernation_v1.tier_free_bytes must be a JSON object")
    if len(cast(Mapping[object, object], tiers)) > MAX_STORAGE_TIERS:
        raise ValueError("hibernation_v1.tier_free_bytes has too many tiers")
    for tier, free in cast(Mapping[object, object], tiers).items():
        _require_nonempty_str(tier, "hibernation_v1.tier_free_bytes key")
        _require_int(free, "hibernation_v1.tier_free_bytes", maximum=(1 << 53) - 1)
    counts = {key: _require_int(obj.get(key), f"hibernation_v1.{key}") for key in _HIBERNATION_KEYS}
    return HibernationCapacity(
        **counts,
        pressure_mode=_require_str(obj.get("pressure_mode"), "hibernation_v1.pressure_mode"),
    )


def _serialize_hibernation(capacity: HibernationCapacity) -> dict[str, object]:
    return {"version": 1, "tier_free_bytes": {}, **asdict(capacity)}


def is_build_sha_mismatch(
    worker_sha: str | None,
    expected_sha: str | None,
    *,
    treat_missing_as_mismatch: bool = False,
) -> bool:
    """Return True if ``worker_sha`` drifts from ``expected_sha``.

    When ``expected_sha`` is ``None``, drift detection is disabled (returns ``False``).
    When ``worker_sha`` is ``None`` (legacy worker or unavailable git metadata),
    returns ``False`` by default unless ``treat_missing_as_mismatch=True``.
    Hex SHAs of at least 7 characters support case-insensitive prefix matching
    (for example ``c4cd10e`` matches ``c4cd10e...``).
    """
    worker_clean = _require_optional_build_sha(worker_sha, "worker_sha")
    expected_clean = _require_optional_build_sha(expected_sha, "expected_sha")
    _require_bool(treat_missing_as_mismatch, "treat_missing_as_mismatch")
    if expected_clean is None:
        return False
    if worker_clean is None:
        return treat_missing_as_mismatch
    if worker_clean == expected_clean:
        return False
    if _HEX_SHA_RE.fullmatch(worker_clean) and _HEX_SHA_RE.fullmatch(expected_clean):
        w = worker_clean.lower()
        e = expected_clean.lower()
        return not (w.startswith(e) or e.startswith(w))
    return True


def _validate_worker_url(url: object) -> str:
    if not isinstance(url, str) or not url:
        raise ValueError("url must be a non-empty http or https URL")
    if len(url) > MAX_URL_CHARS:
        raise ValueError(f"url must be at most {MAX_URL_CHARS} characters")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("url must not contain whitespace or control characters")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"url scheme must be http or https, got {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError("url must include a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("url must not embed credentials")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"url has invalid port: {exc}") from exc
    return url


def _is_fresh(
    last_heartbeat_s: float,
    now: float,
    ttl_s: float,
    *,
    max_future_skew_s: float = DEFAULT_MAX_FUTURE_SKEW_S,
) -> bool:
    """Return True iff ``last_heartbeat_s`` is neither stale nor excessively in the future.

    Accepts slight forward clock skew up to ``max_future_skew_s`` seconds, while
    failing closed (unhealthy) on severely future-skewed or spoofed timestamps.
    """
    age = now - last_heartbeat_s
    return -max_future_skew_s <= age <= ttl_s


@dataclass(frozen=True)
class WorkerRecord:
    """Registered worker metadata and live capacity state."""

    worker_id: str
    url: str
    hardware: str
    tags: frozenset[str] = frozenset()
    max_slots: int = 1
    active_slots: int = 0
    witness_only: bool = False
    draining: bool = False
    last_heartbeat_s: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict[str, str])
    pressure_bps: int = 0
    pressure_saturated: bool = False
    build_sha: str | None = None
    hibernation: HibernationCapacity | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.worker_id, "worker_id")
        _validate_worker_url(self.url)
        _require_nonempty_str(self.hardware, "hardware")
        _require_tags(self.tags, "tags")
        max_slots = _require_int(self.max_slots, "max_slots", minimum=0, maximum=MAX_WORKER_SLOTS)
        active_slots = _require_int(self.active_slots, "active_slots", minimum=0)
        if active_slots > max_slots:
            raise ValueError(f"active_slots ({active_slots}) must be <= max_slots ({max_slots})")
        _require_bool(self.witness_only, "witness_only")
        _require_bool(self.draining, "draining")
        ts = _require_nonneg_float(self.last_heartbeat_s, "last_heartbeat_s")
        meta = _require_metadata(self.metadata, "metadata")
        _require_int(self.pressure_bps, "pressure_bps", minimum=0, maximum=10000)
        _require_bool(self.pressure_saturated, "pressure_saturated")
        _require_optional_build_sha(self.build_sha, "build_sha")
        if self.hibernation is not None:
            _require_instance(self.hibernation, HibernationCapacity, "hibernation")
        object.__setattr__(self, "last_heartbeat_s", ts)
        object.__setattr__(self, "metadata", meta)

    @property
    def free_slots(self) -> int:
        return self.to_capability(healthy=True).free_slots

    def has_sha_mismatch(
        self,
        expected_build_sha: str | None,
        *,
        treat_missing_as_mismatch: bool = False,
    ) -> bool:
        """Return True if this worker's ``build_sha`` drifts from ``expected_build_sha``."""
        return is_build_sha_mismatch(
            self.build_sha,
            expected_build_sha,
            treat_missing_as_mismatch=treat_missing_as_mismatch,
        )

    def to_capability(self, *, healthy: bool) -> WorkerCapability:
        return WorkerCapability(
            worker_id=self.worker_id,
            hardware=self.hardware,
            tags=self.tags,
            max_slots=self.max_slots,
            active_slots=self.active_slots,
            draining=self.draining,
            healthy=healthy,
            witness_only=self.witness_only,
            pressure_bps=self.pressure_bps,
            pressure_saturated=self.pressure_saturated,
            hibernation=self.hibernation,
        )


def _clone_record(record: WorkerRecord) -> WorkerRecord:
    return replace(record, metadata=dict(record.metadata))


def _serialize_record(record: WorkerRecord) -> dict[str, object]:
    return {
        "worker_id": record.worker_id,
        "url": record.url,
        "hardware": record.hardware,
        "tags": sorted(record.tags),
        "max_slots": record.max_slots,
        "active_slots": record.active_slots,
        "witness_only": record.witness_only,
        "draining": record.draining,
        "last_heartbeat_s": record.last_heartbeat_s,
        "metadata": dict(sorted(record.metadata.items())),
        "pressure_bps": record.pressure_bps,
        "pressure_saturated": record.pressure_saturated,
        "build_sha": record.build_sha,
        **(
            {"hibernation_v1": _serialize_hibernation(record.hibernation)}
            if record.hibernation is not None
            else {}
        ),
    }


def _deserialize_record(payload: object) -> WorkerRecord:
    if not isinstance(payload, dict):
        raise ValueError("snapshot worker entry must be a JSON object")
    obj = cast(dict[object, object], payload)
    required_keys = {
        "worker_id",
        "url",
        "hardware",
        "tags",
        "max_slots",
        "active_slots",
        "witness_only",
        "draining",
        "last_heartbeat_s",
        "metadata",
    }
    missing = required_keys - set(obj.keys())
    if missing:
        raise ValueError(f"snapshot worker entry missing required keys: {sorted(missing)}")

    raw_tags = obj["tags"]
    if not isinstance(raw_tags, list):
        raise ValueError("snapshot worker tags must be a list of strings")
    # WorkerRecord bounds the count. Convert here only what is hashable.
    tags = frozenset(
        _require_nonempty_str(item, "snapshot worker tags entries")
        for item in cast(list[object], raw_tags)
    )

    raw_meta = _require_metadata(obj["metadata"], "metadata")
    pressure_bps = (
        _require_int(obj["pressure_bps"], "pressure_bps", minimum=0, maximum=10000)
        if "pressure_bps" in obj
        else 0
    )
    pressure_saturated = (
        _require_bool(obj["pressure_saturated"], "pressure_saturated")
        if "pressure_saturated" in obj
        else False
    )
    build_sha = (
        _require_optional_build_sha(obj["build_sha"], "build_sha") if "build_sha" in obj else None
    )

    return WorkerRecord(
        worker_id=_require_nonempty_str(obj["worker_id"], "worker_id"),
        url=_validate_worker_url(obj["url"]),
        hardware=_require_nonempty_str(obj["hardware"], "hardware"),
        tags=tags,
        max_slots=_require_int(obj["max_slots"], "max_slots", minimum=0),
        active_slots=_require_int(obj["active_slots"], "active_slots", minimum=0),
        witness_only=_require_bool(obj["witness_only"], "witness_only"),
        draining=_require_bool(obj["draining"], "draining"),
        last_heartbeat_s=_require_nonneg_float(obj["last_heartbeat_s"], "last_heartbeat_s"),
        metadata=raw_meta,
        pressure_bps=pressure_bps,
        pressure_saturated=pressure_saturated,
        build_sha=build_sha,
        hibernation=parse_hibernation_v1(cast(Mapping[object, object], obj)),
    )


def _write_state_file(target: Path, data: bytes) -> Path:
    """Atomically replace ``target`` via a fsynced temp file, refusing symlinks."""
    return write_file(target, data, max_bytes=MAX_SNAPSHOT_BYTES, what="snapshot")


def _read_state_file(source: Path) -> dict[object, object]:
    """Read one bounded JSON object, refusing symlinks and non-regular files."""
    raw_bytes = read_file(source, max_bytes=MAX_SNAPSHOT_BYTES, what="snapshot")
    try:
        parsed = loads_json(raw_bytes)
    except ValueError as exc:
        raise ValueError(f"corrupt snapshot JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("snapshot root must be a JSON object")
    return cast(dict[object, object], parsed)


@dataclass(frozen=True)
class WorkerSnapshot:
    """Consistent point-in-time view of one registered worker."""

    record: WorkerRecord
    capability: WorkerCapability
    epoch: int
    sha_mismatch: bool = False


class WorkerRegistry:
    """Thread-safe registry for heterogeneous cluster workers."""

    def __init__(self, *, expected_build_sha: str | None = None) -> None:
        self._lock = threading.RLock()
        self._workers: dict[str, WorkerRecord] = {}
        self._epochs: dict[str, int] = {}
        self._next_epoch = 0
        self._expected_build_sha = _require_optional_build_sha(
            expected_build_sha, "expected_build_sha"
        )

    @property
    def expected_build_sha(self) -> str | None:
        """Expected coordinator build SHA used to detect worker drift, or None."""
        return self._expected_build_sha

    def _bump_epoch_locked(self, worker_id: str) -> int:
        self._next_epoch += 1
        self._epochs[worker_id] = self._next_epoch
        return self._next_epoch

    def register(self, record: WorkerRecord, now: float | None = None) -> WorkerRecord:
        """Idempotently register or update a worker.

        When ``now`` is omitted, the registry samples ``time.time()`` inside the
        registry lock so concurrent calls are lock-ordered and caller-supplied
        timestamps cannot spoof future liveness. Pass an explicit ``now`` for
        deterministic tests or replay.
        """
        _require_instance(record, WorkerRecord, "record")
        explicit_ts = None if now is None else _require_nonneg_float(now, "now")

        with self._lock:
            ts = time.time() if explicit_ts is None else explicit_ts
            existing = self._workers.get(record.worker_id)
            if existing is None and len(self._workers) >= MAX_WORKERS:
                raise ValueError(f"registry is full ({MAX_WORKERS} workers)")
            stored = replace(record, last_heartbeat_s=ts, metadata=dict(record.metadata))
            self._workers[stored.worker_id] = stored
            if (
                existing is None
                or existing.url != stored.url
                or existing.metadata.get("daemon_id") != stored.metadata.get("daemon_id")
            ):
                self._bump_epoch_locked(stored.worker_id)
            prev_mismatch = existing is not None and existing.has_sha_mismatch(
                self._expected_build_sha
            )
            updated_mismatch = stored.has_sha_mismatch(self._expected_build_sha)
            if updated_mismatch and (
                not prev_mismatch or existing is None or existing.build_sha != stored.build_sha
            ):
                logger.warning(
                    "worker build_sha mismatch on register: worker_id=%s build_sha=%s expected_build_sha=%s",
                    stored.worker_id,
                    stored.build_sha,
                    self._expected_build_sha,
                )
            return _clone_record(stored)

    def heartbeat(
        self,
        worker_id: str,
        *,
        active_slots: int | None = None,
        max_slots: int | None = None,
        draining: bool | None = None,
        witness_only: bool | None = None,
        daemon_id: str | None = None,
        pressure_bps: int | None = None,
        pressure_saturated: bool | None = None,
        build_sha: str | _UnsetType | None = _UNSET,
        hibernation: HibernationCapacity | _UnsetType | None = _UNSET,
        expected_epoch: int | None = None,
        clamp_active: bool = False,
        now: float | None = None,
    ) -> bool:
        """Refresh a worker's heartbeat timestamp and optional live state atomically.

        When ``now`` is omitted, ``time.time()`` is sampled inside the registry
        lock so concurrent heartbeats cannot race and overwrite a newer timestamp
        with an older one. When an explicit ``now`` is supplied, timestamps
        moving backwards past the worker's existing ``last_heartbeat_s`` raise
        ``ValueError``.

        Optional ``draining``, ``witness_only``, and ``daemon_id`` updates are
        applied atomically inside the lock only if ``worker_id`` is still
        registered (and matches ``expected_epoch`` when provided). Omitting a
        field preserves its current registry value, except ``build_sha``: when
        omitted, ``build_sha`` is preserved only if ``daemon_id`` did not change
        (a daemon replacement clears stale predecessor ``build_sha`` to ``None``),
        and passing ``build_sha=None`` explicitly clears any stored ``build_sha``.
        ``hibernation`` follows the same rule.
        If ``daemon_id`` changes from a previously recorded value, the worker's
        registration epoch advances so supervisors detect process restarts.
        """
        _require_nonempty_str(worker_id, "worker_id")
        if active_slots is not None:
            _require_int(active_slots, "active_slots", minimum=0)
        if max_slots is not None:
            _require_int(max_slots, "max_slots", minimum=0)
        if draining is not None:
            _require_bool(draining, "draining")
        if witness_only is not None:
            _require_bool(witness_only, "witness_only")
        if daemon_id is not None:
            _require_nonempty_str(daemon_id, "daemon_id")
        if pressure_bps is not None:
            _require_int(pressure_bps, "pressure_bps", minimum=0, maximum=10000)
        if pressure_saturated is not None:
            _require_bool(pressure_saturated, "pressure_saturated")
        if not isinstance(build_sha, _UnsetType):
            _require_optional_build_sha(build_sha, "build_sha")
        if expected_epoch is not None:
            _require_int(expected_epoch, "expected_epoch", minimum=1)
        _require_bool(clamp_active, "clamp_active")
        if (
            not clamp_active
            and active_slots is not None
            and max_slots is not None
            and active_slots > max_slots
        ):
            raise ValueError(f"active_slots ({active_slots}) must be <= max_slots ({max_slots})")
        explicit_ts = None if now is None else _require_nonneg_float(now, "now")

        with self._lock:
            existing = self._workers.get(worker_id)
            if existing is None:
                return False
            if expected_epoch is not None and self._epochs.get(worker_id) != expected_epoch:
                return False
            if explicit_ts is not None:
                if explicit_ts < existing.last_heartbeat_s:
                    raise ValueError(
                        "heartbeat timestamp cannot move backwards "
                        f"({explicit_ts} < {existing.last_heartbeat_s})"
                    )
                ts = explicit_ts
            else:
                ts = time.time()
            new_max = existing.max_slots if max_slots is None else max_slots
            new_active = existing.active_slots if active_slots is None else active_slots
            if clamp_active:
                new_active = min(new_max, new_active)
            meta = dict(existing.metadata)
            daemon_changed = False
            if daemon_id is not None:
                prev_daemon = existing.metadata.get("daemon_id")
                if prev_daemon and prev_daemon != daemon_id:
                    daemon_changed = True
                meta["daemon_id"] = daemon_id
            prev_mismatch = existing.has_sha_mismatch(self._expected_build_sha)
            if isinstance(build_sha, _UnsetType):
                next_build_sha: str | None = None if daemon_changed else existing.build_sha
            else:
                next_build_sha = build_sha
            if isinstance(hibernation, _UnsetType):
                next_hibernation = None if daemon_changed else existing.hibernation
            else:
                next_hibernation = hibernation
            updated = replace(
                existing,
                active_slots=new_active,
                max_slots=new_max,
                draining=existing.draining if draining is None else draining,
                witness_only=existing.witness_only if witness_only is None else witness_only,
                last_heartbeat_s=ts,
                metadata=meta,
                pressure_bps=existing.pressure_bps if pressure_bps is None else pressure_bps,
                pressure_saturated=(
                    existing.pressure_saturated
                    if pressure_saturated is None
                    else pressure_saturated
                ),
                build_sha=next_build_sha,
                hibernation=next_hibernation,
            )
            self._workers[worker_id] = updated
            if daemon_changed:
                self._bump_epoch_locked(worker_id)
            updated_mismatch = updated.has_sha_mismatch(self._expected_build_sha)
            if updated_mismatch and (not prev_mismatch or existing.build_sha != updated.build_sha):
                logger.warning(
                    "worker build_sha mismatch on heartbeat: worker_id=%s build_sha=%s expected_build_sha=%s",
                    worker_id,
                    updated.build_sha,
                    self._expected_build_sha,
                )
            return True

    def mark_draining(self, worker_id: str, reason: str = "") -> bool:
        """Mark a worker draining to stop new assignments while preserving active slots."""
        _require_nonempty_str(worker_id, "worker_id")
        if len(_require_str(reason, "reason")) > MAX_REASON_CHARS:
            raise ValueError(f"reason must be at most {MAX_REASON_CHARS} characters")

        with self._lock:
            existing = self._workers.get(worker_id)
            if existing is None:
                return False
            meta = dict(existing.metadata)
            if reason:
                meta["drain_reason"] = reason
            self._workers[worker_id] = replace(existing, draining=True, metadata=meta)
            return True

    def deregister(self, worker_id: str) -> bool:
        """Remove a worker from the registry."""
        _require_nonempty_str(worker_id, "worker_id")
        with self._lock:
            self._epochs.pop(worker_id, None)
            return self._workers.pop(worker_id, None) is not None

    def epoch(self, worker_id: str) -> int | None:
        """Return the current registration epoch for a registered worker, or None."""
        _require_nonempty_str(worker_id, "worker_id")
        with self._lock:
            return self._epochs.get(worker_id)

    def get(self, worker_id: str) -> WorkerRecord | None:
        """Fetch a cloned record for a registered worker, or None."""
        _require_nonempty_str(worker_id, "worker_id")
        with self._lock:
            rec = self._workers.get(worker_id)
            return None if rec is None else _clone_record(rec)

    def list_workers(self) -> list[WorkerRecord]:
        """Return all registered workers ordered by worker_id."""
        with self._lock:
            return [_clone_record(self._workers[wid]) for wid in sorted(self._workers)]

    def snapshot(
        self,
        now: float | None = None,
        ttl_s: float = 60.0,
        *,
        max_future_skew_s: float = DEFAULT_MAX_FUTURE_SKEW_S,
    ) -> list[WorkerSnapshot]:
        """Return consistent record, capability, and epoch snapshots under one lock."""
        explicit_ts = None if now is None else _require_nonneg_float(now, "now")
        ttl = _require_nonneg_float(ttl_s, "ttl_s")
        skew = _require_nonneg_float(max_future_skew_s, "max_future_skew_s")
        with self._lock:
            ts = time.time() if explicit_ts is None else explicit_ts
            return [
                WorkerSnapshot(
                    record=_clone_record(rec),
                    capability=rec.to_capability(
                        healthy=_is_fresh(rec.last_heartbeat_s, ts, ttl, max_future_skew_s=skew)
                    ),
                    epoch=self._epochs[wid],
                    sha_mismatch=rec.has_sha_mismatch(self._expected_build_sha),
                )
                for wid in sorted(self._workers)
                for rec in (self._workers[wid],)
            ]

    def mismatched_workers(
        self,
        expected_build_sha: str | None = None,
        *,
        include_missing: bool = False,
    ) -> list[WorkerRecord]:
        """Return registered workers whose ``build_sha`` drifts from the expected SHA.

        Uses ``expected_build_sha`` if provided, otherwise falls back to the
        registry's configured ``expected_build_sha``. Legacy workers with
        ``build_sha=None`` are excluded unless ``include_missing=True``.
        """
        expected = (
            _require_optional_build_sha(expected_build_sha, "expected_build_sha")
            if expected_build_sha is not None
            else self._expected_build_sha
        )
        _require_bool(include_missing, "include_missing")
        if expected is None:
            return []
        with self._lock:
            return [
                _clone_record(rec)
                for wid in sorted(self._workers)
                if (rec := self._workers[wid]).has_sha_mismatch(
                    expected,
                    treat_missing_as_mismatch=include_missing,
                )
            ]

    def active_workers(
        self,
        now: float | None = None,
        ttl_s: float = 60.0,
        *,
        include_witness_only: bool = True,
        max_future_skew_s: float = DEFAULT_MAX_FUTURE_SKEW_S,
    ) -> list[WorkerRecord]:
        """Return non-draining workers with a fresh heartbeat within ``ttl_s``.

        Includes ``witness_only`` workers by default (unlike ``match``, which
        excludes witness-only workers by default since it selects rollout targets).
        Pass ``include_witness_only=False`` to filter them out.
        """
        explicit_ts = None if now is None else _require_nonneg_float(now, "now")
        ttl = _require_nonneg_float(ttl_s, "ttl_s")
        _require_bool(include_witness_only, "include_witness_only")
        skew = _require_nonneg_float(max_future_skew_s, "max_future_skew_s")
        with self._lock:
            ts = time.time() if explicit_ts is None else explicit_ts
            return [
                _clone_record(rec)
                for wid in sorted(self._workers)
                if not (rec := self._workers[wid]).draining
                and (include_witness_only or not rec.witness_only)
                and _is_fresh(rec.last_heartbeat_s, ts, ttl, max_future_skew_s=skew)
            ]

    def capabilities(
        self,
        now: float | None = None,
        ttl_s: float = 60.0,
        *,
        max_future_skew_s: float = DEFAULT_MAX_FUTURE_SKEW_S,
    ) -> list[WorkerCapability]:
        """Convert all registered workers to Layer-0 ``WorkerCapability`` snapshots.

        Returns every registered worker (including stale, draining, and
        ``witness_only`` workers) with ``healthy`` evaluated via the shared
        heartbeat freshness predicate so Layer-0 ``allocate_portfolio`` can apply
        rollout eligibility uniformly.
        """
        explicit_ts = None if now is None else _require_nonneg_float(now, "now")
        ttl = _require_nonneg_float(ttl_s, "ttl_s")
        skew = _require_nonneg_float(max_future_skew_s, "max_future_skew_s")
        with self._lock:
            ts = time.time() if explicit_ts is None else explicit_ts
            return [
                rec.to_capability(
                    healthy=_is_fresh(rec.last_heartbeat_s, ts, ttl, max_future_skew_s=skew)
                )
                for wid in sorted(self._workers)
                for rec in (self._workers[wid],)
            ]

    def match(
        self,
        hardware: str,
        *,
        required_tags: frozenset[str] = frozenset(),
        min_free_slots: int = 1,
        now: float | None = None,
        ttl_s: float = 60.0,
        include_witness_only: bool = False,
        max_future_skew_s: float = DEFAULT_MAX_FUTURE_SKEW_S,
    ) -> list[WorkerRecord]:
        """Return healthy, non-draining workers matching hardware, tags, and free capacity.

        Excludes ``witness_only`` workers by default (unlike ``active_workers``,
        which includes them by default). Pass ``include_witness_only=True`` to
        include witness-only workers (for example when selecting verification
        targets). Results are ordered by ``free_slots`` descending, tie-broken
        by ``worker_id``.
        """
        _require_nonempty_str(hardware, "hardware")
        _require_tags(required_tags, "required_tags")
        _require_int(min_free_slots, "min_free_slots", minimum=0)
        _require_bool(include_witness_only, "include_witness_only")
        explicit_ts = None if now is None else _require_nonneg_float(now, "now")
        ttl = _require_nonneg_float(ttl_s, "ttl_s")
        skew = _require_nonneg_float(max_future_skew_s, "max_future_skew_s")

        with self._lock:
            ts = time.time() if explicit_ts is None else explicit_ts
            matched = [
                _clone_record(rec)
                for rec in self._workers.values()
                if not rec.draining
                and (include_witness_only or not rec.witness_only)
                and _is_fresh(rec.last_heartbeat_s, ts, ttl, max_future_skew_s=skew)
                and rec.hardware == hardware
                and required_tags <= rec.tags
                and rec.free_slots >= min_free_slots
            ]
        matched.sort(key=lambda r: (-r.free_slots, r.worker_id))
        return matched

    def save_snapshot(self, path: Path | str) -> Path:
        """Atomically persist registry state to a JSON file via temp file + os.replace.

        Clones records under the registry lock, then encodes, enforces
        ``MAX_SNAPSHOT_BYTES``, writes, fsyncs, and replaces the target outside
        the lock. If the serialized payload exceeds ``MAX_SNAPSHOT_BYTES``,
        raises ``ValueError`` before touching or replacing the target file.
        """
        target = Path(path)
        check_target(target, "snapshot")

        with self._lock:
            snapshot_records = [_clone_record(self._workers[wid]) for wid in sorted(self._workers)]

        payload = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "workers": [_serialize_record(rec) for rec in snapshot_records],
        }
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        data = (text + "\n").encode("utf-8")
        return _write_state_file(target, data)

    def load_snapshot(self, path: Path | str) -> int:
        """Load registry state from a JSON snapshot, rejecting symlinks and corrupt files.

        Snapshot restoration preserves each worker's persisted ``last_heartbeat_s``
        verbatim rather than resetting timestamps to current wall time. Workers
        restored from an old snapshot whose ``last_heartbeat_s`` is older than
        ``ttl_s`` (or skewed into the future beyond ``max_future_skew_s``) fail
        safe as unhealthy until they send a fresh heartbeat.
        """
        root = _read_state_file(Path(path))

        version = root.get("schema_version")
        if type(version) is not int or version != SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"unsupported snapshot schema_version: {version!r}")

        raw_workers = root.get("workers")
        if not isinstance(raw_workers, list):
            raise ValueError("snapshot workers field must be a list")
        entries = cast(list[object], raw_workers)
        if len(entries) > MAX_WORKERS:
            raise ValueError(f"snapshot must have at most {MAX_WORKERS} workers")

        loaded: dict[str, WorkerRecord] = {}
        for entry in entries:
            record = _deserialize_record(entry)
            if record.worker_id in loaded:
                raise ValueError(f"duplicate worker_id in snapshot: {record.worker_id}")
            loaded[record.worker_id] = record

        with self._lock:
            self._workers = loaded
            self._epochs = {}
            for wid in sorted(loaded):
                self._bump_epoch_locked(wid)
                rec = loaded[wid]
                if self._expected_build_sha is not None and rec.has_sha_mismatch(
                    self._expected_build_sha
                ):
                    logger.warning(
                        "worker build_sha mismatch on load_snapshot: worker_id=%s build_sha=%s expected_build_sha=%s",
                        rec.worker_id,
                        rec.build_sha,
                        self._expected_build_sha,
                    )
        return len(loaded)

    @classmethod
    def from_snapshot(
        cls,
        path: Path | str,
        *,
        expected_build_sha: str | None = None,
    ) -> WorkerRegistry:
        """Create a new WorkerRegistry initialized from a snapshot file.

        Preserves persisted ``last_heartbeat_s`` values verbatim (see
        ``load_snapshot``).
        """
        registry = cls(expected_build_sha=expected_build_sha)
        registry.load_snapshot(path)
        return registry


class SessionAffinityLost(LookupError):
    """The session has no live owner. Callers must not retry it on another worker."""


@dataclass(frozen=True)
class SessionAffinity:
    """Which worker incarnation owns one session.

    ``op_seq`` orders ``last_committed_op``: it grows with every committed operation.
    """

    attempt_id: str
    session_id: str
    worker_id: str
    worker_epoch: int
    lease_epoch: int
    expires_at_s: float
    last_committed_op: str | None = None
    op_seq: int = 0

    def __post_init__(self) -> None:
        for name in ("attempt_id", "session_id", "worker_id"):
            _require_nonempty_str(getattr(self, name), name)
        _require_int(self.worker_epoch, "worker_epoch", minimum=1, maximum=(1 << 53) - 1)
        _require_int(self.lease_epoch, "lease_epoch", maximum=(1 << 53) - 1)
        expires = _require_nonneg_float(self.expires_at_s, "expires_at_s")
        object.__setattr__(self, "expires_at_s", expires)
        if self.last_committed_op is not None:
            _require_nonempty_str(self.last_committed_op, "last_committed_op")
        _require_int(self.op_seq, "op_seq", maximum=(1 << 53) - 1)
        if self.op_seq and self.last_committed_op is None:
            raise ValueError("op_seq requires last_committed_op")


class SessionAffinityStore:
    """Durable session ownership, written to disk before each mutation returns.

    Records name a worker, never a URL. Endpoints come only from the ``WorkerRegistry``.
    """

    def __init__(self, registry: WorkerRegistry, path: Path | str) -> None:
        self._registry = registry
        self._path = Path(path)
        self._lock = threading.Lock()
        self._records: dict[tuple[str, str], SessionAffinity] = {}
        if self._path.is_symlink() or self._path.exists():
            self._load()

    def _load(self) -> None:
        root = _read_state_file(self._path)
        if _require_int(root.get("schema_version"), "affinity schema_version") != 1:
            raise ValueError("unsupported affinity schema_version")
        rows = root.get("affinities")
        if not isinstance(rows, list):
            raise ValueError("affinities must be a list")
        entries = cast(list[object], rows)
        if len(entries) > MAX_AFFINITIES:
            raise ValueError(f"at most {MAX_AFFINITIES} affinities")
        for row in entries:
            if not isinstance(row, dict):
                raise ValueError("affinity entry must be a JSON object")
            try:
                record = SessionAffinity(**cast(dict[str, Any], row))
            except TypeError as exc:
                raise ValueError("affinity entry has missing or unknown fields") from exc
            key = (record.attempt_id, record.session_id)
            if key in self._records:
                raise ValueError("duplicate affinity entry")
            self._records[key] = record

    @staticmethod
    def _encode(records: dict[tuple[str, str], SessionAffinity]) -> bytes:
        payload = {
            "schema_version": 1,
            "affinities": [asdict(records[key]) for key in sorted(records)],
        }
        return json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")

    def _commit_locked(self, records: dict[tuple[str, str], SessionAffinity], data: bytes) -> None:
        _write_state_file(self._path, data)
        self._records = records

    def bind(self, record: SessionAffinity, *, now: float | None = None) -> None:
        """Record or advance ownership. Refuses stale epochs and live handoffs.

        A live lease never gets shorter and its committed operation never goes back. Only
        ``release`` ends ownership early, once the owner's teardown is confirmed.
        """
        _require_instance(record, SessionAffinity, "record")
        ts = time.time() if now is None else _require_nonneg_float(now, "now")
        worker = self._registry.get(record.worker_id)
        if worker is None or worker.hibernation is None:
            raise ValueError("worker is not registered with hibernation capacity")
        if worker.hibernation.worker_epoch != record.worker_epoch:
            raise ValueError("stale worker_epoch")
        if record.expires_at_s <= ts:
            raise ValueError("affinity is already expired")
        owner = (record.worker_id, record.worker_epoch)
        key = (record.attempt_id, record.session_id)
        with self._lock:
            current = self._records.get(key)
            if current is not None and ts < current.expires_at_s:
                if (current.worker_id, current.worker_epoch) != owner:
                    raise ValueError("session is still owned by another worker incarnation")
                if record.lease_epoch < current.lease_epoch:
                    raise ValueError("stale lease_epoch")
                if record.expires_at_s < current.expires_at_s:
                    raise ValueError("update would shorten a live lease")
                if record.op_seq < current.op_seq or (
                    record.op_seq == current.op_seq
                    and current.last_committed_op is not None
                    and record.last_committed_op != current.last_committed_op
                ):
                    raise ValueError("update would roll back last_committed_op")
            records = {**self._records, key: record}
            data = self._encode(records)
            if len(records) > MAX_AFFINITIES or len(data) > MAX_SNAPSHOT_BYTES:
                # Expired sessions already resolve as lost, so only they may be dropped.
                records = {k: r for k, r in records.items() if ts < r.expires_at_s}
                if len(records) > MAX_AFFINITIES:
                    raise ValueError(f"at most {MAX_AFFINITIES} live affinities")
                data = self._encode(records)
            self._commit_locked(records, data)

    def resolve(
        self, attempt_id: str, session_id: str, *, now: float | None = None
    ) -> tuple[SessionAffinity, str]:
        """Return the owner and its registered URL, or raise ``SessionAffinityLost``."""
        ts = time.time() if now is None else _require_nonneg_float(now, "now")
        with self._lock:
            record = self._records.get((attempt_id, session_id))
        if record is None or ts >= record.expires_at_s:
            raise SessionAffinityLost("session unknown or expired")
        worker = self._registry.get(record.worker_id)
        if worker is None or worker.hibernation is None:
            raise SessionAffinityLost("owning worker is not registered")
        if worker.hibernation.worker_epoch != record.worker_epoch:
            raise SessionAffinityLost("owning worker restarted")
        return record, worker.url

    def release(self, attempt_id: str, session_id: str) -> bool:
        with self._lock:
            records = dict(self._records)
            if records.pop((attempt_id, session_id), None) is None:
                return False
            self._commit_locked(records, self._encode(records))
            return True
