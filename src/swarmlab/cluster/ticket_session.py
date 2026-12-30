"""Ticket-only worker roster and clean Firecracker check boundary."""

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore

from swarmlab.cluster._ticket_bounded import (
    is_str,
    require_bounded_str,
    require_finite_float,
    require_int,
)
from swarmlab.cluster.ticket_agent import (
    DEFAULT_PRODUCTION_EXTRA_CHECKS,
    RemoteWorkerSessionFactory,
    TicketSession,
    safe_scrub,
    validate_write_path,
)
from swarmlab.cluster.ticket_git import is_commit_sha, run_git
from swarmlab.cluster.ticket_store import Entry, TicketStore
from swarmlab.contracts.work_ticket import TicketKind, WorkTicket, is_repository_path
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

MAX_OBSERVATION_CHARS = 8000
MAX_BASH_SECONDS = 120
MAX_BASH_COMMAND_BYTES = 256 * 1024
MAX_CLEANUP_ROUNDS = 3
MAX_CLEANUP_KEYS = 4096
MAX_CLEANUP_WAIT_SECONDS = 60.0
MAX_CHECK_CONCURRENCY = 5
MAX_DIFF_BYTES = 4 * 1024 * 1024
MAX_CHECK_PATHS = 256
MAX_WORKER_TAGS = 64
MAX_TOKEN_BYTES = 4096
MAX_TOOL_TURNS = 10_000

_MAX_OBSERVATION = MAX_OBSERVATION_CHARS
_MAX_BASH_SECONDS = MAX_BASH_SECONDS
_CLEANUP_ROUNDS = MAX_CLEANUP_ROUNDS
_CLEANUP_WAIT_SECONDS = 0.5
# Checks run in local jailed VMs that end with their call, so these are never bound.
_LOCAL_VM = re.compile(r"vm/[^/]+/[0-9]+/(?:check|recheck/[0-9a-f]+)")


def validate_worker(host: str, tags: Sequence[str] = ()) -> None:
    if not is_str(host) or len(tags) > MAX_WORKER_TAGS:
        raise ValueError("Witness or unknown worker refused")
    for tag in tags:
        if not is_str(tag) or "\x00" in tag:
            raise ValueError("Witness or unknown worker refused")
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
            text = self.inner.diff()
            if not is_str(text) or len(text.encode("utf-8")) > MAX_DIFF_BYTES:
                raise ValueError(f"diff exceeds {MAX_DIFF_BYTES} bytes")
            return text
        except Exception:
            self.close()
            raise

    def execute_tool(
        self, name: str, args: Mapping[str, object], *, call_id: str | None = None, turn: int = 0
    ) -> ToolResult:
        self.guard()
        require_int(turn, "turn", min_value=0, max_value=MAX_TOOL_TURNS)
        if (
            name in {"write_file", "edit_file"}
            and validate_write_path(args.get("path"), self.owned)[1]
        ):
            return ToolResult(name, False, "refused: write only the ticket's files", None, 0)
        if name == "bash":
            command = args.get("cmd", args.get("command"))
            if isinstance(command, str):
                if "\0" in command:
                    return ToolResult(name, False, "error: bash command contains NUL byte", None, 0)
                try:
                    cmd_bytes = len(command.encode("utf-8"))
                except UnicodeEncodeError:
                    return ToolResult(
                        name, False, "error: bash command contains invalid UTF-8", None, 0
                    )
                if cmd_bytes > MAX_BASH_COMMAND_BYTES:
                    return ToolResult(
                        name,
                        False,
                        f"error: bash command exceeds {MAX_BASH_COMMAND_BYTES} bytes",
                        None,
                        0,
                    )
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
        require_bounded_str(token, "token", max_bytes=MAX_TOKEN_BYTES, allow_newlines=False)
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
        if len(keys) > MAX_CLEANUP_KEYS:
            raise ValueError(f"cleanup key count exceeds {MAX_CLEANUP_KEYS}")
        wait_s = require_finite_float(
            _CLEANUP_WAIT_SECONDS,
            "cleanup_wait_seconds",
            min_value=0.0,
            max_value=MAX_CLEANUP_WAIT_SECONDS,
        )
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
                time.sleep(wait_s)
            waiting = [key for key in waiting if not self._delete(key)]
        return tuple(sorted([*waiting, *unbound]))

    def _delete(self, key: str) -> bool:
        try:
            return self.remote.cleanup_session(self.store, key)
        except (OSError, RuntimeError):
            return False


class CheckedBackend:
    def __init__(self, backend: ExecutionBackend, store: TicketStore, limit: int):
        require_int(limit, "limit", min_value=1, max_value=MAX_CHECK_CONCURRENCY)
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
    if not is_commit_sha(ticket.base_sha):
        raise ValueError("invalid ticket base SHA")
    command = parse_check_command(ticket.check)
    if (
        ticket.kind not in (TicketKind.BUGFIX, TicketKind.NEW_TEST)
        or command.tool is not CheckTool.PYTEST
    ):
        return False
    paths = sorted(set(command.paths))
    if not paths:
        return False
    if len(paths) > MAX_CHECK_PATHS or any(not is_repository_path(p) for p in paths):
        raise ValueError("invalid check target paths")
    listing = run_git(
        repo, "--literal-pathspecs", "ls-tree", "-z", "--name-only", ticket.base_sha, "--", *paths
    )
    missing = set(paths) - set(listing.decode().split("\0"))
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
