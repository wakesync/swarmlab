"""Thread-safe dynamic worker registry with TTL health, drain, and atomic snapshots."""

from __future__ import annotations

import errno
import json
import math
import os
import stat
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from swarmlab.core.portfolio import WorkerCapability

SNAPSHOT_SCHEMA_VERSION = 1
MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_FUTURE_SKEW_S = 5.0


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
    as_float = float(value)
    if not math.isfinite(as_float) or as_float < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return as_float


def _require_tags(value: object, name: str) -> frozenset[str]:
    if not isinstance(value, frozenset):
        raise ValueError(f"{name} must be a frozenset[str]")
    tags: set[str] = set()
    for entry in cast(frozenset[object], value):
        if not isinstance(entry, str) or not entry or entry != entry.strip():
            raise ValueError(
                f"{name} entries must be non-empty strings without surrounding whitespace"
            )
        tags.add(entry)
    return frozenset(tags)


def _require_metadata(value: object, name: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a dict[str, str]")
    raw_dict = cast(dict[object, object], value)
    clean: dict[str, str] = {}
    for key, val in raw_dict.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError(f"{name} keys and values must be strings")
        clean[key] = val
    return clean


def _validate_worker_url(url: object) -> str:
    if not isinstance(url, str) or not url:
        raise ValueError("url must be a non-empty http or https URL")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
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

    def __post_init__(self) -> None:
        _require_nonempty_str(self.worker_id, "worker_id")
        _validate_worker_url(self.url)
        _require_nonempty_str(self.hardware, "hardware")
        _require_tags(self.tags, "tags")
        max_slots = _require_int(self.max_slots, "max_slots", minimum=0)
        active_slots = _require_int(self.active_slots, "active_slots", minimum=0)
        if active_slots > max_slots:
            raise ValueError(f"active_slots ({active_slots}) must be <= max_slots ({max_slots})")
        _require_bool(self.witness_only, "witness_only")
        _require_bool(self.draining, "draining")
        ts = _require_nonneg_float(self.last_heartbeat_s, "last_heartbeat_s")
        meta = _require_metadata(self.metadata, "metadata")
        _require_int(self.pressure_bps, "pressure_bps", minimum=0, maximum=10000)
        _require_bool(self.pressure_saturated, "pressure_saturated")
        object.__setattr__(self, "last_heartbeat_s", ts)
        object.__setattr__(self, "metadata", meta)

    @property
    def free_slots(self) -> int:
        return self.max_slots - self.active_slots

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
    tags: set[str] = set()
    for item in cast(list[object], raw_tags):
        if not isinstance(item, str) or not item or item != item.strip():
            raise ValueError(
                "snapshot worker tags entries must be non-empty strings without surrounding whitespace"
            )
        tags.add(item)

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

    return WorkerRecord(
        worker_id=_require_nonempty_str(obj["worker_id"], "worker_id"),
        url=_validate_worker_url(obj["url"]),
        hardware=_require_nonempty_str(obj["hardware"], "hardware"),
        tags=frozenset(tags),
        max_slots=_require_int(obj["max_slots"], "max_slots", minimum=0),
        active_slots=_require_int(obj["active_slots"], "active_slots", minimum=0),
        witness_only=_require_bool(obj["witness_only"], "witness_only"),
        draining=_require_bool(obj["draining"], "draining"),
        last_heartbeat_s=_require_nonneg_float(obj["last_heartbeat_s"], "last_heartbeat_s"),
        metadata=raw_meta,
        pressure_bps=pressure_bps,
        pressure_saturated=pressure_saturated,
    )


@dataclass(frozen=True)
class WorkerSnapshot:
    """Consistent point-in-time view of one registered worker."""

    record: WorkerRecord
    capability: WorkerCapability
    epoch: int


class WorkerRegistry:
    """Thread-safe registry for heterogeneous cluster workers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._workers: dict[str, WorkerRecord] = {}
        self._epochs: dict[str, int] = {}
        self._next_epoch = 0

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
            stored = replace(record, last_heartbeat_s=ts, metadata=dict(record.metadata))
            self._workers[stored.worker_id] = stored
            if (
                existing is None
                or existing.url != stored.url
                or existing.metadata.get("daemon_id") != stored.metadata.get("daemon_id")
            ):
                self._bump_epoch_locked(stored.worker_id)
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
        field preserves its current registry value. If ``daemon_id`` changes
        from a previously recorded value, the worker's registration epoch
        advances so supervisors detect process restarts.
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
            )
            self._workers[worker_id] = updated
            if daemon_changed:
                self._bump_epoch_locked(worker_id)
            return True

    def mark_draining(self, worker_id: str, reason: str = "") -> bool:
        """Mark a worker draining to stop new assignments while preserving active slots."""
        _require_nonempty_str(worker_id, "worker_id")
        _require_str(reason, "reason")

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
                )
                for wid in sorted(self._workers)
                for rec in (self._workers[wid],)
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
        if target.is_symlink():
            raise ValueError(f"refusing to overwrite symlink snapshot path: {target}")
        if target.exists() and target.is_dir():
            raise ValueError(f"snapshot path is a directory: {target}")

        with self._lock:
            snapshot_records = [_clone_record(self._workers[wid]) for wid in sorted(self._workers)]

        payload = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "workers": [_serialize_record(rec) for rec in snapshot_records],
        }
        data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if len(data) > MAX_SNAPSHOT_BYTES:
            raise ValueError(
                f"snapshot payload exceeds maximum size ({len(data)} > {MAX_SNAPSHOT_BYTES} bytes)"
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            try:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

        try:
            if target.is_symlink():
                raise ValueError(f"refusing to overwrite symlink snapshot path: {target}")
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        return target

    def load_snapshot(self, path: Path | str) -> int:
        """Load registry state from a JSON snapshot, rejecting symlinks and corrupt files.

        Snapshot restoration preserves each worker's persisted ``last_heartbeat_s``
        verbatim rather than resetting timestamps to current wall time. Workers
        restored from an old snapshot whose ``last_heartbeat_s`` is older than
        ``ttl_s`` (or skewed into the future beyond ``max_future_skew_s``) fail
        safe as unhealthy until they send a fresh heartbeat.
        """
        source = Path(path)
        if source.is_symlink():
            raise ValueError(f"refusing symlink snapshot path: {source}")

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(source, flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"refusing symlink snapshot path: {source}") from exc
            raise

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"snapshot path must be a regular file: {source}")
            if st.st_size > MAX_SNAPSHOT_BYTES:
                raise ValueError(f"snapshot file exceeds maximum size ({MAX_SNAPSHOT_BYTES} bytes)")
            handle = os.fdopen(fd, "rb")
            fd = -1
            with handle:
                raw_bytes = handle.read(MAX_SNAPSHOT_BYTES + 1)
        finally:
            if fd >= 0:
                os.close(fd)

        if len(raw_bytes) > MAX_SNAPSHOT_BYTES:
            raise ValueError(f"snapshot file exceeds maximum size ({MAX_SNAPSHOT_BYTES} bytes)")

        try:
            parsed: object = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt snapshot JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ValueError("snapshot root must be a JSON object")
        root = cast(dict[object, object], parsed)

        version = root.get("schema_version")
        if isinstance(version, bool) or version != SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"unsupported snapshot schema_version: {version!r}")

        raw_workers = root.get("workers")
        if not isinstance(raw_workers, list):
            raise ValueError("snapshot workers field must be a list")

        loaded: dict[str, WorkerRecord] = {}
        for entry in cast(list[object], raw_workers):
            record = _deserialize_record(entry)
            if record.worker_id in loaded:
                raise ValueError(f"duplicate worker_id in snapshot: {record.worker_id}")
            loaded[record.worker_id] = record

        with self._lock:
            self._workers = loaded
            self._epochs = {}
            for wid in sorted(loaded):
                self._bump_epoch_locked(wid)
        return len(loaded)

    @classmethod
    def from_snapshot(cls, path: Path | str) -> WorkerRegistry:
        """Create a new WorkerRegistry initialized from a snapshot file.

        Preserves persisted ``last_heartbeat_s`` values verbatim (see
        ``load_snapshot``).
        """
        registry = cls()
        registry.load_snapshot(path)
        return registry
