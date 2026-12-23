"""Ticket-only worker roster and clean Firecracker check boundary."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from threading import BoundedSemaphore

from swarmlab.cluster.ticket_agent import (
    DEFAULT_PRODUCTION_EXTRA_CHECKS,
    RemoteWorkerSessionFactory,
    TicketSession,
    validate_write_path,
)
from swarmlab.cluster.ticket_store import Entry, TicketStore
from swarmlab.contracts.work_ticket import WorkTicket
from swarmlab.harness.live_agent import RemoteWorkerClient, RepoSource, ToolResult, VMShape
from swarmlab.sandbox.protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest
from swarmlab.sandbox.ticket_checker import (
    TicketCheckResult,
    request_for_ticket,
    run_base_check,
    run_patch_check,
)


def validate_worker(host: str, tags: Sequence[str] = ()) -> None:
    if host not in {f"robot-swarm-{i}" for i in range(1, 6)} or any(
        "witness" in t.lower() for t in tags
    ):
        raise ValueError("Witness or unknown worker refused")


class _ScopedSession:
    def __init__(self, inner: TicketSession, entry: Entry, store: TicketStore):
        self.inner = inner
        self.owned = entry.ticket.owned_files
        self.store = store
        self.session_id = inner.session_id

    @property
    def closed(self) -> bool:
        return self.inner.closed

    def close(self) -> None:
        self.inner.close()

    def guard(self) -> None:
        if self.store.is_stopped():
            self.close()
            raise RuntimeError("STOP")

    def diff(self) -> str:
        self.guard()
        try:
            return self.inner.diff()
        except Exception:
            self.close()
            raise

    def execute_tool(
        self, name: str, args: Mapping[str, object], *, call_id: str | None = None, turn: int = 0
    ) -> ToolResult:
        self.guard()
        if name not in ("read_file", "search", "finish", "write_file") or (
            name == "write_file" and validate_write_path(args.get("path"), self.owned)[1]
        ):
            return ToolResult(name, False, "refused: use scoped file tools only", None, 0)
        try:
            return self.inner.execute_tool(name, args, call_id=call_id, turn=turn)
        except Exception:
            self.close()
            raise


class FirecrackerTicketSessionFactory:
    """Use the daemon's pinned checkout, vsock toolbox and durable VM bindings."""

    def __init__(
        self,
        host: str,
        source: RepoSource,
        store: TicketStore,
        *,
        token: str,
        tags: Sequence[str] = (),
    ):
        validate_worker(host, tags)
        if not token.strip():
            raise ValueError("ticket daemon token required")
        self.store = store
        self.remote = RemoteWorkerSessionFactory(
            RemoteWorkerClient(f"http://{host}:18910", token=token),
            source,
            store=store,
            shape=VMShape(mem_mib=4096, work_mib=2048, use_snapshot=False, bridge_gateway=False),
        )

    def open(
        self, entry: Entry, *, session_key: str, journal_path: Path | None = None
    ) -> TicketSession:
        if self.store.is_stopped():
            raise RuntimeError("STOP")
        session = _ScopedSession(
            self.remote.open(entry, session_key=session_key, journal_path=journal_path),
            entry,
            self.store,
        )
        session.guard()
        return session

    def cleanup(self, keys: Sequence[str]) -> None:
        for key in keys:
            if self.store.remote_session_id(key):
                if not self.remote.cleanup_session(self.store, key):
                    raise RuntimeError("VM deletion not confirmed")
            else:
                self.store.cleaned(key)


class CheckedBackend:
    def __init__(self, backend: ExecutionBackend, store: TicketStore, limit: int):
        if not 1 <= limit <= 5:
            raise ValueError("expected 1..5 checks")
        self.backend = backend
        self.sandbox_kind = backend.sandbox_kind
        self.security_acceptance = backend.security_acceptance
        self.slots = BoundedSemaphore(limit)
        self.store = store

    def is_available(self) -> bool:
        return not self.store.is_stopped() and self.backend.is_available()

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        with self.slots:
            if self.store.is_stopped():
                raise RuntimeError("STOP")
            return self.backend.run(request)


def make_ticket_check_runner(
    repo: Path, backend: ExecutionBackend, store: TicketStore
) -> Callable[[WorkTicket, str | None], TicketCheckResult]:
    def check(ticket: WorkTicket, patch: str | None = None) -> TicketCheckResult:
        if store.is_stopped():
            raise RuntimeError("STOP")
        if patch is None:
            # run_base_check repeats both check and proof three times internally.
            return run_base_check(repo, request_for_ticket(ticket), backend)
        return run_patch_check(
            repo,
            ticket,
            patch,
            backend,
            extra_checks=DEFAULT_PRODUCTION_EXTRA_CHECKS,
            cancel_check=store.is_stopped,
        )

    return check
