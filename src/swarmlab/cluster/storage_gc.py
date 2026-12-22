"""Client for the worker daemon's authenticated ``POST /v1/gc`` endpoint."""

from __future__ import annotations

from collections.abc import Iterable

from swarmlab.harness.live_agent import RemoteWorkerClient, WorkerError


class WorkerGcClient(RemoteWorkerClient):
    def gc(self, *, dry_run: bool = True, min_age_s: float | None = None) -> dict[str, object]:
        payload: dict[str, object] = {"dry_run": dry_run}
        if min_age_s is not None:
            payload["min_age_s"] = min_age_s
        return self._request("POST", "/v1/gc", payload)


def collect_workers(
    urls: Iterable[str],
    *,
    token: str,
    dry_run: bool = True,
    min_age_s: float | None = None,
    timeout_s: float = 300.0,
) -> tuple[list[dict[str, object]], bool]:
    """Ask each worker in turn; one unreachable worker never stops the rest."""
    # Validate every URL before the first request can delete anything.
    clients = [WorkerGcClient(url, token=token, timeout_s=timeout_s) for url in urls]
    results: list[dict[str, object]] = []
    ok = True
    for client in clients:
        try:
            reply = client.gc(dry_run=dry_run, min_age_s=min_age_s)
        except WorkerError as exc:
            reply = {"ok": False, "error": str(exc)}
        ok = ok and reply.get("ok") is True
        results.append({"worker": client.base_url, **reply})
    return results, ok
