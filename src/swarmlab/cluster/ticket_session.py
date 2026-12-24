"""Ticket-only worker roster and clean Firecracker check boundary."""

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore

from swarmlab.cluster.ticket_agent import (
    DEFAULT_PRODUCTION_EXTRA_CHECKS,
    RemoteWorkerSessionFactory,
    TicketSession,
    safe_scrub,
    validate_write_path,
)
from swarmlab.cluster.ticket_git import run_git
from swarmlab.cluster.ticket_store import Entry, TicketStore
from swarmlab.contracts.work_ticket import TicketKind, WorkTicket
from swarmlab.harness.live_agent import (
    RemoteWorkerClient,
    RepoSource,
    ToolResult,
    VMShape,
    WorkerError,
)
from swarmlab.sandbox.protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest
from swarmlab.sandbox.ticket_checker import (
    CheckTool,
    TicketCheckResult,
    parse_check_command,
    request_for_ticket,
    run_base_check,
    run_patch_check,
)

_MAX_OBSERVATION = 8000
_MAX_BASH_SECONDS = 120
_CLEANUP_ROUNDS = 3
_CLEANUP_WAIT_SECONDS = 0.5
# Checks run in local jailed VMs that end with their call, so these are never bound.
_LOCAL_VM = re.compile(r"vm/[^/]+/[0-9]+/(?:check|recheck/[0-9a-f]+)")


def validate_worker(host: str, tags: Sequence[str] = ()) -> None:
    if host not in {f"robot-swarm-{i}" for i in range(1, 6)} or any(
        "witness" in t.lower() for t in tags
    ):
        raise ValueError("Witness or unknown worker refused")


class _ScopedSession:
    """STOP and write scope around one offline VM.

    ``bash`` may touch any file in the VM. Only the diff leaves it, and the agent refuses a
    diff that changes anything outside the ticket's files.
    """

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
        if (
            name in {"write_file", "edit_file"}
            and validate_write_path(args.get("path"), self.owned)[1]
        ):
            return ToolResult(name, False, "refused: write only the ticket's files", None, 0)
        if name == "bash":
            command = args.get("cmd", args.get("command"))
            if isinstance(command, str) and "\0" in command:
                return ToolResult(name, False, "error: bash command contains NUL byte", None, 0)
            limit = args.get("timeout_s")
            if type(limit) is not int or not 1 <= limit <= _MAX_BASH_SECONDS:
                limit = _MAX_BASH_SECONDS
            args = {**args, "timeout_s": limit}
        try:
            result = self.inner.execute_tool(name, args, call_id=call_id, turn=turn)
        except Exception:
            self.close()
            raise
        return replace(result, observation=safe_scrub(result.observation, limit=_MAX_OBSERVATION))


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
        self.host = host
        self.store = store
        self.worker = RemoteWorkerClient(f"http://{host}:18910", token=token)
        self.remote = RemoteWorkerSessionFactory(
            self.worker,
            source,
            store=store,
            shape=VMShape(mem_mib=4096, work_mib=2048, use_snapshot=False, bridge_gateway=False),
            max_observation_chars=_MAX_OBSERVATION,
            exec_timeout_s=_MAX_BASH_SECONDS,
            expected_node=host,
        )

    def check_worker(self) -> None:
        """Ask the daemon who it is, so a wrong address cannot reach the Witness.

        Every refusal has status 403: no VM exists yet, so the caller has none to clean up.
        """
        try:
            health = self.worker.health()
        except (WorkerError, OSError) as exc:
            raise WorkerError(
                f"worker health check failed: {str(exc) or type(exc).__name__}", status=403
            ) from exc
        if (
            not health.ok
            or health.node != self.host
            or health.exclusive_verify
            or health.witness_only
            or any("witness" in tag.lower() for tag in health.tags)
        ):
            raise WorkerError("unhealthy, Witness or unknown worker refused", status=403)

    def open(
        self, entry: Entry, *, session_key: str, journal_path: Path | None = None
    ) -> TicketSession:
        if self.store.is_stopped():
            raise RuntimeError("STOP")
        self.check_worker()
        session = _ScopedSession(
            self.remote.open(entry, session_key=session_key, journal_path=journal_path),
            entry,
            self.store,
        )
        session.guard()
        return session

    def cleanup(
        self, keys: Sequence[str], *, live: bool = False, restart: bool = False
    ) -> tuple[str, ...]:
        """Try to delete every VM. Return the keys that still need it.

        An unbound agent VM may be mid-creation, or its creation may have failed without an
        answer. It stays pending until ``restart``, when no old request can still be running.
        ``live`` means writers are still running: try each VM once and leave local checks alone.
        A busy VM is tried again shortly after.
        """
        waiting: list[str] = []
        unbound: list[str] = []
        for key in keys:
            if self.store.remote_session_id(key):
                waiting.append(key)
            elif restart or (not live and _LOCAL_VM.fullmatch(key)):
                self.store.cleaned(key)
            else:
                unbound.append(key)
        for attempt in range(1 if live else _CLEANUP_ROUNDS):
            if waiting and attempt:
                time.sleep(_CLEANUP_WAIT_SECONDS)
            waiting = [key for key in waiting if not self._delete(key)]
        return tuple(sorted([*waiting, *unbound]))

    def _delete(self, key: str) -> bool:
        try:
            return self.remote.cleanup_session(self.store, key)
        except (OSError, RuntimeError):
            return False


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


def creates_check_target(repo: Path, ticket: WorkTicket) -> bool:
    """True if the check names a test file that is absent on base and the ticket's to create."""
    command = parse_check_command(ticket.check)
    if (
        ticket.kind not in (TicketKind.BUGFIX, TicketKind.NEW_TEST)
        or command.tool is not CheckTool.PYTEST
    ):
        return False
    paths = set(command.paths)
    listing = run_git(
        repo, "--literal-pathspecs", "ls-tree", "-z", "--name-only", ticket.base_sha, "--", *paths
    )
    missing = paths - set(listing.decode().split("\0"))
    return bool(missing) and missing.issubset(ticket.owned_files)


def make_ticket_check_runner(
    repo: Path, backend: ExecutionBackend, store: TicketStore
) -> Callable[[WorkTicket, str | None], TicketCheckResult]:
    def check(ticket: WorkTicket, patch: str | None = None) -> TicketCheckResult:
        if store.is_stopped():
            raise RuntimeError("STOP")
        if patch is None:
            # run_base_check repeats both check and proof three times internally.
            is_new = creates_check_target(repo, ticket)
            return run_base_check(
                repo, request_for_ticket(ticket, check_target_is_new=is_new), backend
            )
        return run_patch_check(
            repo,
            ticket,
            patch,
            backend,
            extra_checks=DEFAULT_PRODUCTION_EXTRA_CHECKS,
            cancel_check=store.is_stopped,
        )

    return check
