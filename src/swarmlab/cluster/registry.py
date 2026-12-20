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


def _require_instance[T](value: object, expected: type[T], name: str) -> T:
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be a {expected.__name__}")
    return value


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool)")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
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
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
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

    def __post_init__(self) -> None:
        _require_nonempty_str(self.worker_id, "worker_id")
        _validate_worker_url(self.url)
        _require_nonempty_str(self.hardware, "hardware")
        _require_tags(self.tags, "tags")
        _require_int(self.max_slots, "max_slots", minimum=0)
        _require_int(self.active_slots, "active_slots", minimum=0)
        _require_bool(self.witness_only, "witness_only")
        _require_bool(self.draining, "draining")
        ts = _require_nonneg_float(self.last_heartbeat_s, "last_heartbeat_s")
        meta = _require_metadata(self.metadata, "metadata")
        object.__setattr__(self, "last_heartbeat_s", ts)
        object.__setattr__(self, "metadata", meta)

    @property
    def free_slots(self) -> int:
        return max(0, self.max_slots - self.active_slots)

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
        )


def _clone_record(record: WorkerRecord) -> WorkerRecord:
    return replace(record, metadata=dict(record.metadata))


def _resolve_now(now: float | None) -> float:
    if now is None:
        return time.time()
    return _require_nonneg_float(now, "now")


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
        if not isinstance(item, str) or not item.strip():
            raise ValueError("snapshot worker tags entries must be non-empty strings")
        tags.add(item)

    raw_meta = _require_metadata(obj["metadata"], "metadata")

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
    )


class WorkerRegistry:
    """Thread-safe registry for heterogeneous cluster workers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._workers: dict[str, WorkerRecord] = {}

    def register(self, record: WorkerRecord, now: float | None = None) -> WorkerRecord:
        """Idempotently register or update a worker."""
        _require_instance(record, WorkerRecord, "record")
        if now is not None:
            ts = _require_nonneg_float(now, "now")
        elif record.last_heartbeat_s > 0.0:
            ts = record.last_heartbeat_s
        else:
            ts = time.time()

        stored = replace(record, last_heartbeat_s=ts, metadata=dict(record.metadata))
        with self._lock:
            self._workers[stored.worker_id] = stored
        return _clone_record(stored)

    def heartbeat(
        self,
        worker_id: str,
        *,
        active_slots: int | None = None,
        max_slots: int | None = None,
        now: float | None = None,
    ) -> bool:
        """Refresh a worker's heartbeat timestamp and optional slot counts."""
        _require_nonempty_str(worker_id, "worker_id")
        if active_slots is not None:
            _require_int(active_slots, "active_slots", minimum=0)
        if max_slots is not None:
            _require_int(max_slots, "max_slots", minimum=0)
        ts = _resolve_now(now)

        with self._lock:
            existing = self._workers.get(worker_id)
            if existing is None:
                return False
            updated = replace(
                existing,
                active_slots=existing.active_slots if active_slots is None else active_slots,
                max_slots=existing.max_slots if max_slots is None else max_slots,
                last_heartbeat_s=ts,
                metadata=dict(existing.metadata),
            )
            self._workers[worker_id] = updated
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
            return self._workers.pop(worker_id, None) is not None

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

    def active_workers(
        self,
        now: float | None = None,
        ttl_s: float = 60.0,
    ) -> list[WorkerRecord]:
        """Return non-draining workers whose last heartbeat is within ttl_s."""
        ts = _resolve_now(now)
        ttl = _require_nonneg_float(ttl_s, "ttl_s")
        with self._lock:
            return [
                _clone_record(rec)
                for wid in sorted(self._workers)
                if not (rec := self._workers[wid]).draining and (ts - rec.last_heartbeat_s) <= ttl
            ]

    def capabilities(
        self,
        now: float | None = None,
        ttl_s: float = 60.0,
    ) -> list[WorkerCapability]:
        """Convert all registered workers to Layer-0 WorkerCapability records."""
        ts = _resolve_now(now)
        ttl = _require_nonneg_float(ttl_s, "ttl_s")
        with self._lock:
            return [
                rec.to_capability(healthy=(ts - rec.last_heartbeat_s) <= ttl)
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
    ) -> list[WorkerRecord]:
        """Return healthy, non-draining workers matching hardware/tags and free capacity.

        Results are ordered by most free slots descending, tie-broken by worker_id.
        """
        _require_nonempty_str(hardware, "hardware")
        _require_tags(required_tags, "required_tags")
        _require_int(min_free_slots, "min_free_slots", minimum=0)
        _require_bool(include_witness_only, "include_witness_only")
        ts = _resolve_now(now)
        ttl = _require_nonneg_float(ttl_s, "ttl_s")

        with self._lock:
            matched = [
                _clone_record(rec)
                for rec in self._workers.values()
                if not rec.draining
                and (include_witness_only or not rec.witness_only)
                and (ts - rec.last_heartbeat_s) <= ttl
                and rec.hardware == hardware
                and required_tags <= rec.tags
                and rec.free_slots >= min_free_slots
            ]
        matched.sort(key=lambda r: (-r.free_slots, r.worker_id))
        return matched

    def save_snapshot(self, path: Path | str) -> Path:
        """Atomically persist registry state to a JSON file via temp file + os.replace."""
        target = Path(path)
        if target.is_symlink():
            raise ValueError(f"refusing to overwrite symlink snapshot path: {target}")
        if target.exists() and target.is_dir():
            raise ValueError(f"snapshot path is a directory: {target}")

        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "schema_version": SNAPSHOT_SCHEMA_VERSION,
                "workers": [_serialize_record(self._workers[wid]) for wid in sorted(self._workers)],
            }
            data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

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
        """Load registry state from a JSON snapshot, rejecting symlinks and corrupt files."""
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
            with os.fdopen(fd, "rb") as handle:
                raw_bytes = handle.read(MAX_SNAPSHOT_BYTES + 1)
            fd = -1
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
        return len(loaded)

    @classmethod
    def from_snapshot(cls, path: Path | str) -> WorkerRegistry:
        """Create a new WorkerRegistry initialized from a snapshot file."""
        registry = cls()
        registry.load_snapshot(path)
        return registry
