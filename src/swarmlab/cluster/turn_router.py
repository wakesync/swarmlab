"""Host-only backend generations and bounded authenticated completion replay."""

from __future__ import annotations

import ipaddress
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlsplit

type Reply = tuple[int, dict[str, str], bytes, str | None]
type CacheKey = tuple[str, str, str]


class RoutingError(ValueError):
    def __init__(self, status: int, label: str) -> None:
        super().__init__(label)
        self.status = status


@dataclass(frozen=True)
class Lease:
    name: str
    origin: str
    generation: int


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


class TurnRouter:
    def __init__(self, default_url: str, allowed: frozenset[str]) -> None:
        self.lock = threading.RLock()
        self.allowed = allowed
        self.backends = {"default": (Lease("default", default_url, 0), True)}
        self.completed: OrderedDict[CacheKey, tuple[str, Reply, int]] = OrderedDict()
        self.pending: dict[CacheKey, str] = {}
        # Keep bounded fingerprints after body eviction. Never re-bill an evicted key.
        self.bindings: dict[CacheKey, str] = {}
        self.evicted: set[CacheKey] = set()
        self.cached_bytes = 0

    def add_backend(self, name: str, origin: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("invalid backend identifier")
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.fragment
            or parsed.query
            or not origin.isascii()
            or not origin.isprintable()
            or "\\" in origin
            or "%" in origin
        ):
            raise ValueError("invalid backend origin")
        port = parsed.port
        if port == 0:
            raise ValueError("invalid backend port")
        try:
            local = ipaddress.ip_address(parsed.hostname).is_loopback
        except ValueError:
            local = False
        if not local and origin not in self.allowed:
            raise ValueError("backend origin not allowlisted")
        with self.lock:
            if name in self.backends or len(self.backends) >= 256:
                raise ValueError("duplicate backend or pool full")
            self.backends[name] = (Lease(name, origin, 0), False)

    def check_lease(self, lease: Lease) -> None:
        with self.lock:
            if self.backends.get(lease.name) != (lease, True):
                raise RoutingError(503, "backend_preempted")

    def transition(self, name: str, ready: bool) -> None:
        with self.lock:
            lease, _ = self.backends[name]
            self.backends[name] = (Lease(name, lease.origin, lease.generation + 1), ready)

    def lease(self) -> Lease:
        with self.lock:
            for lease, ready in self.backends.values():
                if ready:
                    return lease
        raise RoutingError(503, "no_ready_backend")

    @contextmanager
    def claim(self, key: CacheKey | None, fingerprint: str) -> Generator[Reply | None]:
        if key is None:
            yield None
            return
        with self.lock:
            hit = self.completed.get(key)
            existing = self.bindings.get(key)
            if existing is not None and existing != fingerprint:
                raise RoutingError(409, "turn_key_payload_mismatch")
            if key in self.evicted:
                raise RoutingError(410, "turn_replay_window_expired")
            if existing is None and len(self.bindings) >= 65536:
                raise RoutingError(503, "turn_identity_capacity_exhausted")
            if hit:
                self.completed.move_to_end(key)
            else:
                if key in self.pending or len(self.pending) >= 256:
                    raise RoutingError(425, "turn_pending")
                self.pending[key] = fingerprint
                self.bindings[key] = fingerprint
        try:
            yield hit[1] if hit else None
        finally:
            if not hit:
                with self.lock:
                    self.pending.pop(key, None)

    def finish(self, lease: Lease, key: CacheKey | None, reply: Reply) -> Reply:
        with self.lock:
            if self.backends.get(lease.name) != (lease, True):
                raise RoutingError(503, "backend_preempted")
            if key is None or not 200 <= reply[0] < 300 or reply[3] is not None:
                return reply
            if (
                reply[0] != 200
                or any(k.lower() == "content-range" for k in reply[1])
                or not complete_json(reply[2])
            ):
                raise RoutingError(502, "incomplete_completion")
            size = len(reply[2]) + sum(len(k) + len(v) for k, v in reply[1].items())
            if size > 64 << 20:
                raise RoutingError(502, "completion_exceeds_cache_limit")
            while len(self.completed) >= 4096 or self.cached_bytes + size > 64 << 20:
                expired, (_, _, removed) = self.completed.popitem(last=False)
                self.evicted.add(expired)
                self.cached_bytes -= removed
            self.completed[key] = (self.pending[key], reply, size)
            self.cached_bytes += size
            return reply
