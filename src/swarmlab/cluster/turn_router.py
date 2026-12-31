"""Host-only backend generations and bounded authenticated completion replay."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlsplit

from swarmlab.core import inference_gateway as protocol

type Reply = tuple[int, dict[str, str], bytes, str | None]
type CacheKey = tuple[str, str, str]


class RoutingError(ValueError):
    def __init__(self, status: int, label: str) -> None:
        super().__init__(label)
        self.status = status


class BackendError(ValueError):
    """A refused pool change. Messages are fixed text and never repeat caller input."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.label = message.replace(" ", "_")


@dataclass(frozen=True)
class Lease:
    name: str
    origin: str
    generation: int


def route(names: Iterable[str], key: tuple[str | None, str | None]) -> str | None:
    """Rendezvous choice: removing a name moves only the keys which that name had won."""

    def weight(name: str) -> tuple[bytes, str]:
        framed = json.dumps(["swarmlab-backend-route/v1", *key, name]).encode()
        return hashlib.sha256(framed).digest(), name

    return max(names, key=weight, default=None)


def _routing_key(session_key: str | None, prefix_hash: str | None) -> tuple[str | None, str | None]:
    if session_key is not None and (
        not 1 <= len(session_key) <= 256 or not session_key.isprintable()
    ):
        raise ValueError("session_key must be 1 to 256 printable characters")
    if prefix_hash is not None:
        prefix_hash = prefix_hash.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", prefix_hash):
            raise ValueError("prefix_hash must be a SHA-256 hex digest")
    return session_key, prefix_hash


def _public_origin(url: str) -> str:
    """Scheme, host and port. The configured default URL may carry userinfo or a path."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "invalid"
    return f"{parsed.scheme}://{parsed.netloc.rpartition('@')[2]}"


def complete_json(raw: bytes) -> bool:
    try:
        data: Any = json.loads(raw)
        if type(data) is not dict or "error" in data:
            return False
        choices: Any = cast("dict[str, Any]", data).get("choices")
        if not isinstance(choices, list):
            return False
        entries = cast("list[object]", choices)
        for entry in entries:
            if not isinstance(entry, dict):
                return False
            choice = cast("dict[str,object]", entry)
            raw_message = choice.get("message")
            if not isinstance(raw_message, dict):
                return False
            message = cast("dict[str,object]", raw_message)
            finish = choice.get("finish_reason")
            if message.get("role") != "assistant":
                return False
            if finish == "stop" and isinstance(message.get("content"), str):
                continue
            if (
                finish == "tool_calls"
                and isinstance(message.get("tool_calls"), list)
                and message["tool_calls"]
            ):
                continue
            if (
                finish == "function_call"
                and isinstance(message.get("function_call"), dict)
                and message["function_call"]
            ):
                continue
            if finish != "content_filter":
                return False
        return bool(entries)
    except (ValueError, RecursionError):
        return False


class _SlotReplay:
    def __init__(self) -> None:
        # Each identity is bound only while pending, cached or recently evicted.
        self.pending: dict[CacheKey, str] = {}
        self.completed: OrderedDict[CacheKey, tuple[str, Reply, int]] = OrderedDict()
        self.evicted: OrderedDict[CacheKey, tuple[str, float]] = OrderedDict()
        self.cached_bytes = 0


class TurnRouter:
    TOMBSTONE_SECONDS = 3600

    def __init__(self, default_url: str, allowed: frozenset[str], max_slots: int = 1024) -> None:
        self.lock = threading.RLock()
        self.allowed = allowed
        self.backends = {"default": (Lease("default", default_url, 0), True)}
        # New registrations start here, so a reused name never repeats a leased
        # generation. One number suffices however many names come and go.
        self._generation_floor = 0
        if not 1 <= max_slots <= 4096:
            raise ValueError("replay requires between 1 and 4096 tracked slots")
        # Reserve disjoint shares even for slots that have not made their first request.
        self.max_slots = max_slots
        self.slot_entries = min(4096, 16384 // max_slots)
        self.slot_bytes = min(64 << 20, (512 << 20) // max_slots)
        self.slot_pending = min(256, 4096 // max_slots)
        self.slot_tombstones = min(4096, 65536 // max_slots)
        self._slots: dict[str, _SlotReplay] = {}

    def add_backend(self, name: str, origin: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise BackendError(400, "invalid backend identifier")
        try:
            parsed = urlsplit(origin)
            port = parsed.port
        except ValueError:
            raise BackendError(400, "invalid backend origin") from None
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or "?" in origin  # urlsplit hides an empty query or fragment.
            or "#" in origin
            or not origin.isascii()
            or not origin.isprintable()
            or any(ch.isspace() for ch in origin)  # urlsplit strips leading spaces.
            or "\\" in origin
            or "%" in origin
        ):
            raise BackendError(400, "invalid backend origin")
        if port == 0:
            raise BackendError(400, "invalid backend port")
        try:
            local = ipaddress.ip_address(parsed.hostname).is_loopback
        except ValueError:
            local = False
        if not local and origin not in self.allowed:
            raise BackendError(403, "backend origin not allowlisted")
        with self.lock:
            if name in self.backends:
                raise BackendError(409, "duplicate backend")
            if len(self.backends) >= 256:
                raise BackendError(409, "backend pool full")
            self.backends[name] = (Lease(name, origin, self._generation_floor), False)

    def check_lease(self, lease: Lease) -> None:
        with self.lock:
            if self.backends.get(lease.name) != (lease, True):
                raise RoutingError(503, "backend_preempted")

    def transition(self, name: str, ready: bool) -> None:
        with self.lock:
            if name not in self.backends:
                raise BackendError(404, "unknown backend")
            lease, current = self.backends[name]
            if current != ready:
                self.backends[name] = (Lease(name, lease.origin, lease.generation + 1), ready)

    def retire_backend(self, name: str) -> bool:
        """Fence and remove a backend, ready or drained. Cached replies stay replayable.

        Returns True, or raises BackendError for an unknown name and for "default",
        which holds the configured upstream and can only be drained.
        """
        with self.lock:
            if name == "default":
                raise BackendError(409, "default backend is reserved")
            if name not in self.backends:
                raise BackendError(404, "unknown backend")
            lease, ready = self.backends.pop(name)
            self._generation_floor = max(
                self._generation_floor, protocol.retire(lease.generation, ready)
            )
            return True

    def backend_snapshot(self) -> list[dict[str, object]]:
        """Pool state in registration order, without credentials from the default URL."""
        with self.lock:
            return [
                {
                    "name": lease.name,
                    "origin": _public_origin(lease.origin),
                    "ready": ready,
                    "generation": lease.generation,
                }
                for lease, ready in self.backends.values()
            ]

    def lease(self, session_key: str | None = None, *, prefix_hash: str | None = None) -> Lease:
        """Pin a ready backend: the first one without a key, else the rendezvous choice.

        Both keys are hashed together. A session keeps its backend for one prompt
        prefix, and sessions that share a prefix still spread over the pool.
        """
        key = _routing_key(session_key, prefix_hash)
        with self.lock:
            ready = {name: lease for name, (lease, up) in self.backends.items() if up}
            name = next(iter(ready), None) if key == (None, None) else route(ready, key)
            if name is not None:
                return ready[name]
        raise RoutingError(503, "no_ready_backend")

    @contextmanager
    def claim(self, key: CacheKey | None, fingerprint: str) -> Generator[Reply | None]:
        if key is None:
            yield None
            return
        with self.lock:
            slot = self._slots.get(key[0])
            if slot is None:
                if len(self._slots) >= self.max_slots:
                    raise RoutingError(503, "turn_slot_capacity_exhausted")
                slot = self._slots[key[0]] = _SlotReplay()
            now = time.monotonic()
            while slot.evicted and next(iter(slot.evicted.values()))[1] <= now:
                slot.evicted.popitem(last=False)
            hit = slot.completed.get(key)
            tombstone = slot.evicted.get(key)
            existing = hit[0] if hit else tombstone[0] if tombstone else slot.pending.get(key)
            decision = protocol.claim(
                existing is None or existing == fingerprint,
                tombstone is not None,
                hit is not None,
                key in slot.pending or len(slot.pending) >= self.slot_pending,
            )
            if decision == 200:
                assert hit is not None
                slot.completed.move_to_end(key)
            elif decision:
                raise RoutingError(
                    decision,
                    {
                        409: "turn_key_payload_mismatch",
                        410: "turn_replay_window_expired",
                        425: "turn_pending",
                    }[decision],
                )
            else:
                hit = None
                slot.pending[key] = fingerprint
        try:
            yield hit[1] if hit else None
        finally:
            if not hit:
                with self.lock:
                    slot.pending.pop(key, None)
                    if not (slot.pending or slot.completed or slot.evicted):
                        del self._slots[key[0]]

    def _remember_eviction(self, slot: _SlotReplay, key: CacheKey, fingerprint: str) -> None:
        slot.evicted[key] = (fingerprint, time.monotonic() + self.TOMBSTONE_SECONDS)
        if len(slot.evicted) > self.slot_tombstones:
            slot.evicted.popitem(last=False)

    def finish(self, lease: Lease, key: CacheKey | None, reply: Reply) -> Reply:
        with self.lock:
            current = self.backends.get(lease.name) == (lease, True)
            candidate = key is not None and 200 <= reply[0] < 300 and reply[3] is None
            complete = (
                current
                and candidate
                and reply[0] == 200
                and not any(k.lower() == "content-range" for k in reply[1])
                and complete_json(reply[2])
            )
            size = (
                len(reply[2]) + sum(len(k) + len(v) for k, v in reply[1].items()) if complete else 0
            )
            decision = protocol.finish(current, candidate, complete, size <= self.slot_bytes)
            if decision == "backend_preempted":
                raise RoutingError(503, decision)
            if decision == "pass":
                return reply
            if decision == "incomplete_completion":
                raise RoutingError(502, decision)
            assert key is not None
            slot = self._slots[key[0]]
            if decision == "completion_exceeds_cache_limit":
                self._remember_eviction(slot, key, slot.pending[key])
                raise RoutingError(502, "completion_exceeds_cache_limit")
            while (
                len(slot.completed) >= self.slot_entries
                or slot.cached_bytes + size > self.slot_bytes
            ):
                expired, (bound, _, removed) = slot.completed.popitem(last=False)
                self._remember_eviction(slot, expired, bound)
                slot.cached_bytes -= removed
            slot.completed[key] = (slot.pending[key], reply, size)
            slot.cached_bytes += size
            return reply
