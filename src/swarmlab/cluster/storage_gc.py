"""Client for the worker daemon's authenticated ``POST /v1/gc`` endpoint.

Nothing is deleted here. The worker picks its own managed roots and sweeps them with
``sandbox.storage_hygiene``, so no path ever crosses this boundary.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import islice
from threading import Thread

from swarmlab.harness.live_agent import RemoteWorkerClient, WorkerError

from ._ops_bounded import Connections, check_tree

MAX_GC_WORKERS = 1024
MAX_GC_URL_CHARS = 4096
MAX_GC_TOKEN_CHARS = 4096
MAX_GC_TIMEOUT_S = 3600.0
MAX_GC_MIN_AGE_S = 10 * 365 * 86400.0
MAX_GC_RESPONSE_BYTES = 4 << 20
# Lets an ordinary socket timeout report itself before the wall clock limit does.
GC_DEADLINE_GRACE_S = 5.0
# Time for a cut request to unwind. Only a name lookup, connect or TLS handshake can outlast it.
GC_JOIN_GRACE_S = 5.0


def _finite(value: object, name: str, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    # Compare before converting: a huge int does not fit a float.
    if not 0 <= value <= maximum or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and between 0 and {maximum}")
    return float(value)


def _check_options(dry_run: object, min_age_s: object) -> None:
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a bool")
    if min_age_s is not None:
        _finite(min_age_s, "min_age_s", MAX_GC_MIN_AGE_S)


class WorkerGcClient(RemoteWorkerClient):
    def __init__(
        self, base_url: str, *, token: str, timeout_s: float, max_response_bytes: int
    ) -> None:
        super().__init__(
            base_url, token=token, timeout_s=timeout_s, max_response_bytes=max_response_bytes
        )
        self.connections = Connections()
        self._opener = self.connections.opener()

    def gc(self, *, dry_run: bool = True, min_age_s: float | None = None) -> dict[str, object]:
        _check_options(dry_run, min_age_s)
        payload: dict[str, object] = {"dry_run": dry_run}
        if min_age_s is not None:
            payload["min_age_s"] = min_age_s
        return self._request("POST", "/v1/gc", payload)


def _collect(
    client: WorkerGcClient, *, dry_run: bool, min_age_s: float | None, deadline_s: float
) -> dict[str, object]:
    """One worker's reply, or an error row. The socket timeout alone never ends a slow trickle."""
    late: dict[str, object] = {
        "ok": False,
        "error": "worker gc deadline exceeded, the sweep may still be running",
    }
    replies: list[dict[str, object]] = []

    def call() -> None:
        reply: dict[str, object]
        try:
            with client.connections.cut_after(deadline_s):
                reply = client.gc(dry_run=dry_run, min_age_s=min_age_s)
            check_tree(reply)
        except TimeoutError:
            reply = late
        except WorkerError as exc:
            reply = {"ok": False, "error": str(exc)}
        except Exception as exc:
            # Nothing may escape the thread, where it would look like a missed deadline.
            reply = {"ok": False, "error": f"worker response rejected: {type(exc).__name__}"}
        replies.append(reply)

    thread = Thread(target=call, name="swarmlab-worker-gc", daemon=True)
    thread.start()
    # At the deadline the socket is cut, which ends the thread and closes its connection.
    thread.join(deadline_s + GC_JOIN_GRACE_S)
    return replies[0] if replies else late


def collect_workers(
    urls: Iterable[str],
    *,
    token: str,
    dry_run: bool = True,
    min_age_s: float | None = None,
    timeout_s: float = 300.0,
) -> tuple[list[dict[str, object]], bool]:
    """Ask each worker in turn; one unreachable worker never stops the rest."""
    # Validate every option and URL before the first request can delete anything.
    _check_options(dry_run, min_age_s)
    if _finite(timeout_s, "timeout_s", MAX_GC_TIMEOUT_S) == 0:
        raise ValueError("timeout_s must be positive")
    if len(token) > MAX_GC_TOKEN_CHARS or any(ord(c) < 32 or ord(c) == 127 for c in token):
        raise ValueError("invalid worker token")
    targets = list(islice(urls, MAX_GC_WORKERS + 1))
    if len(targets) > MAX_GC_WORKERS:
        raise ValueError(f"at most {MAX_GC_WORKERS} workers per call")
    if any(len(url) > MAX_GC_URL_CHARS for url in targets):
        raise ValueError("worker URL is too long")
    clients = [
        WorkerGcClient(
            url, token=token, timeout_s=timeout_s, max_response_bytes=MAX_GC_RESPONSE_BYTES
        )
        for url in targets
    ]
    results: list[dict[str, object]] = []
    ok = True
    for client in clients:
        reply = _collect(
            client,
            dry_run=dry_run,
            min_age_s=min_age_s,
            deadline_s=timeout_s + GC_DEADLINE_GRACE_S,
        )
        ok = ok and reply.get("ok") is True
        # Last, so that a reply cannot name another worker.
        results.append({**reply, "worker": client.base_url})
    return results, ok
