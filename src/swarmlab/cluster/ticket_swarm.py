"""Bounded ticket waves. Only a human can land a published batch."""

import logging
import re
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

from swarmlab.cluster._ticket_bounded import require_int
from swarmlab.cluster.ticket_agent import (
    TicketAgent,
    TicketAttemptResult,
    TicketAttemptStatus,
    safe_scrub,
)
from swarmlab.cluster.ticket_batch import (
    Batch,
    BatchBuilder,
    BatchStatus,
    BatchVerdict,
    BatchVerifier,
    current_batches,
)
from swarmlab.cluster.ticket_git import fetch_main_head, is_commit_sha
from swarmlab.cluster.ticket_metrics import MetricsReport, build_report
from swarmlab.cluster.ticket_publisher import PublishStatus, PullRequests, TicketPublisher
from swarmlab.cluster.ticket_review import (
    Reviewer,
    TicketReviewer,
    current_candidate,
    is_strong,
    model_family,
    recheck,
    same_lineage,
    submit_candidate,
)
from swarmlab.cluster.ticket_session import (
    CheckedBackend,
    FirecrackerTicketSessionFactory,
    make_ticket_check_runner,
)
from swarmlab.cluster.ticket_store import Entry, State, TicketStore, lint_admission
from swarmlab.contracts.models import SandboxKind
from swarmlab.contracts.work_ticket import TicketKind, WorkTicket
from swarmlab.harness.live_agent import ChatClient
from swarmlab.sandbox.protocol import ExecutionBackend, ExecutionRequest
from swarmlab.sandbox.ticket_checker import GUEST_PYTHON, TicketCheckResult, TicketCheckStatus

MAX_AGENTS = 8
BASE_CHECK_TRIES = 3
# Also the most the guest agent accepts for one command.
MAX_GATE_TIMEOUT_SECONDS = 3600
MAX_GATE_CPUS = 16
MAX_GATE_DETAIL_CHARS = 4000
MAX_ADMIT_TICKETS = 1000
MAX_SWARM_STEPS = 10_000
MAX_WAIT_POLLS = 864_000
_MAX_GATE_DETAIL = MAX_GATE_DETAIL_CHARS
_GATE_LINE = re.compile(
    r"^\[gate:[^\]\n]+\] (?P<verdict>PASSED|FAILED|INFRA_FAIL) \([0-9.]+s\)", re.MULTILINE
)
_GATE_FAILURE = re.compile(r"^\[gate:[^\]\n]+\] (?:FAILED|INFRA_FAIL) ", re.MULTILINE)


def _base_check(
    store: TicketStore, ticket: WorkTicket, check: Callable[[WorkTicket], TicketCheckResult]
) -> TicketCheckResult | None:
    """Run the base check, again on infrastructure errors. None means the run stopped."""
    result: TicketCheckResult | None = None
    for _ in range(BASE_CHECK_TRIES):
        if store.is_stopped():
            return None
        try:
            result = check(ticket)
        except RuntimeError:
            if store.is_stopped():
                return None
            raise
        if result.status is not TicketCheckStatus.INFRA_ERROR:
            break
    return None if store.is_stopped() else result


def base_refusal(ticket: WorkTicket, result: TicketCheckResult) -> str:
    """Why a writer must not start on this base, or an empty string if it may.

    The writer adds the tests, so before a patch a proof may be missing, and an existing test
    file may miss the mutations. A bug whose proof already passes is gone.
    """
    allowed = {TicketCheckStatus.OK}
    if ticket.kind in (TicketKind.BUGFIX, TicketKind.NEW_TEST):
        allowed.add(TicketCheckStatus.PROOF_PENDING)
    if ticket.kind is TicketKind.NEW_TEST:
        allowed.add(TicketCheckStatus.MUTATION_SURVIVED)
    if result.status not in allowed:
        return f"base check refused: {result.status}: {safe_scrub(result.reason, limit=1000)}"
    # A check file the ticket has yet to create runs nothing, so there is nothing to attest.
    nothing_ran = (
        result.status is TicketCheckStatus.PROOF_PENDING
        and result.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        and all(run.exit_code is None for run in result.runs)
    )
    if result.base_sha != ticket.base_sha or not (result.security_acceptance or nothing_ran):
        return "base check refused: no accepted sandbox run on this base"
    return ""


def lint_new_tickets(
    store: TicketStore,
    tickets: Sequence[WorkTicket],
    open_pr_files: Sequence[str] = (),
    frozen: Sequence[str] = (),
) -> None:
    """Lint new tickets together with the ones already in the store."""
    if len(tickets) > MAX_ADMIT_TICKETS:
        raise ValueError(f"ticket batch exceeds {MAX_ADMIT_TICKETS} tickets")
    # Drafts of these tickets are left over from an interrupted admission.
    entries = [e for e in store.entries() if not (e.state == State.DRAFT and e.ticket in tickets)]
    if errors := lint_admission(entries, tickets, open_pr_files, frozen):
        raise ValueError("\n".join(f"{e.ticket}: {e.code}: {e.field}: {e.message}" for e in errors))


def admit_tickets(
    store: TicketStore,
    tickets: Sequence[WorkTicket],
    check: Callable[[WorkTicket], TicketCheckResult],
    *,
    open_pr_files: Sequence[str] = (),
    frozen: Sequence[str] = (),
) -> None:
    """Check every ticket on its base, then add them all at once, as ready or held.

    An infrastructure error adds nothing, so the same tickets can be admitted again.
    """
    lint_new_tickets(store, tickets, open_pr_files, frozen)
    refusals: dict[str, str] = {}
    for ticket in tickets:
        result = _base_check(store, ticket, check)
        if result is None:
            return
        if result.status is TicketCheckStatus.INFRA_ERROR:
            raise RuntimeError(f"{ticket.id}: {result.reason}; no ticket was admitted, try again")
        refusals[ticket.id] = base_refusal(ticket, result)
    try:
        store.admit(tickets, refusals, open_pr_files, frozen)
    except ValueError:
        if not store.is_stopped():
            raise


def requeue_ticket(
    store: TicketStore,
    entry: Entry,
    main_sha: str,
    check: Callable[[WorkTicket], TicketCheckResult],
) -> None:
    """Give a held or stranded draft ticket a fresh start on current main."""
    if not is_commit_sha(main_sha):
        raise ValueError("main_sha must be a full commit SHA")
    if entry.state not in (State.HELD, State.DRAFT):
        raise ValueError(f"{entry.ticket.id}: only held or draft tickets can be requeued")
    ticket = replace(entry.ticket, base_sha=main_sha)
    result = _base_check(store, ticket, check)
    if result is None:
        raise ValueError("run stopped")
    if result.status is TicketCheckStatus.INFRA_ERROR:
        raise RuntimeError(f"{ticket.id}: {result.reason}; not requeued, try again")
    if refusal := base_refusal(ticket, result):
        raise ValueError(f"{ticket.id}: {refusal}")
    if entry.ticket.base_sha != main_sha:
        entry = store.rebase(entry, main_sha)
    store.requeue(entry)


class GuestGate:
    """Runs the full gate in a jailed VM. Only a gate that says FAILED blames the tickets.

    ``cpus`` is how many vCPUs ``backend`` gives the VM. From two up, gates run in parallel.
    """

    def __init__(
        self,
        backend: ExecutionBackend,
        timeout_seconds: int = MAX_GATE_TIMEOUT_SECONDS,
        cpus: int = 1,
    ):
        require_int(
            timeout_seconds, "gate timeout", min_value=1, max_value=MAX_GATE_TIMEOUT_SECONDS
        )
        require_int(cpus, "gate CPUs", min_value=1, max_value=MAX_GATE_CPUS)
        self.cpus = cpus
        self.backend = backend
        self.timeout_seconds = timeout_seconds

    def verify(self, checkout: Path, head_sha: str, tickets: Sequence[WorkTicket]) -> BatchVerdict:
        if not is_commit_sha(head_sha):
            return self._unverified("gate head_sha is not a full commit SHA")
        # The guest's own limit per gate must not end a slow suite before this one does.
        # Runners drop unknown request variables, so the command sets it.
        limit = f"SWARMLAB_GATE_TIMEOUT_SECONDS={self.timeout_seconds}"
        jobs = ("--jobs", str(self.cpus)) if self.cpus > 1 else ()
        command = ("/usr/bin/env", limit, GUEST_PYTHON, "scripts/gate.py", *jobs)
        request = ExecutionRequest(checkout, command, self.timeout_seconds, {})
        try:
            out = self.backend.run(request)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            return self._unverified(f"gate did not run: {exc}")
        if out.timed_out:
            return self._unverified(f"gate timed out after {self.timeout_seconds}s\n{out.stdout}")
        if not out.security_acceptance or out.is_truncated:
            return self._unverified("gate output was cut or not attested")
        if out.returncode == 0:
            return BatchVerdict(True, "guest gate passed")
        verdicts = {m["verdict"] for m in _GATE_LINE.finditer(out.stdout)}
        # Leave out the gates that passed.
        failure = _GATE_FAILURE.search(out.stdout)
        summary = "\n".join((out.stdout[failure.start() :] if failure else out.stdout, out.stderr))
        if "FAILED" not in verdicts or "INFRA_FAIL" in verdicts:
            return self._unverified(f"gate broke with exit code {out.returncode}\n{summary}")
        return BatchVerdict(False, safe_scrub(summary, limit=_MAX_GATE_DETAIL).strip())

    @staticmethod
    def _unverified(detail: str) -> BatchVerdict:
        return BatchVerdict(False, safe_scrub(detail, limit=_MAX_GATE_DETAIL).strip(), True)


def report_for(store: TicketStore) -> MetricsReport:
    end = store.clock()
    return build_report(
        store, started_at=min((r.at for r in store.records()), default=end), ended_at=end
    )


class TicketSwarmCoordinator:
    """One exclusive owner per run directory. A step drains one bounded wave."""

    def __init__(
        self,
        store: TicketStore,
        repo: Path,
        sessions: FirecrackerTicketSessionFactory,
        backend: ExecutionBackend,
        writer: ChatClient,
        reviewers: Sequence[Reviewer],
        prs: PullRequests,
        *,
        strong_writer: ChatClient | None = None,
        max_agents: int = 5,
        max_checks: int = 2,
        gate_timeout_seconds: int = MAX_GATE_TIMEOUT_SECONDS,
        gate_backend: ExecutionBackend | None = None,
        gate_cpus: int = 1,
        verifier: BatchVerifier | None = None,
        max_steps: int = MAX_SWARM_STEPS,
    ):
        """``strong_writer`` takes sensitive tickets and third attempts.

        Without one, those tickets are held unless ``writer`` is itself a strong model.
        ``gate_backend`` runs the full gate, in VMs with ``gate_cpus`` vCPUs. By default the
        gate uses ``backend``.
        """
        require_int(max_agents, "max_agents", min_value=1, max_value=MAX_AGENTS)
        require_int(max_steps, "max_steps", min_value=1, max_value=MAX_SWARM_STEPS)
        if strong_writer is not None and not is_strong(strong_writer.model_info.model_name):
            raise ValueError("the strong writer must be a strong model")
        self.store = store
        self.repo = repo
        self.sessions = sessions
        self.max_agents = max_agents
        self.max_steps = max_steps
        self.backend = CheckedBackend(backend, store, max_checks)
        self.check = make_ticket_check_runner(repo, self.backend, store)
        self.writer = writer.model_info.model_name
        model_family(self.writer)
        self.agent = TicketAgent(store, repo, writer, sessions, self.backend)
        self.strong_writer: str | None = None
        self.strong_agent: TicketAgent | None = None
        if strong_writer is not None:
            self.strong_writer = strong_writer.model_info.model_name
            self.strong_agent = TicketAgent(store, repo, strong_writer, sessions, self.backend)
        elif is_strong(self.writer):
            self.strong_writer, self.strong_agent = self.writer, self.agent
        self.reviewer = TicketReviewer(store, repo, reviewers)
        self.published: set[str] = set()
        # VMs whose deletion is not confirmed yet.
        self.uncleaned: tuple[str, ...] = ()

        def main() -> str:
            return fetch_main_head(repo)

        self.main = main
        gate = verifier or GuestGate(
            self.backend if gate_backend is None else CheckedBackend(gate_backend, store, 1),
            gate_timeout_seconds,
            gate_cpus,
        )
        self.builder = BatchBuilder(store, repo, gate, main)
        self.publisher = TicketPublisher(store, repo, prs, main)
        self._recover()

    def _recover(self) -> None:
        store = self.store
        recovery = store.recover(restart=True)
        self.uncleaned = self.sessions.cleanup(recovery.sessions, restart=True)
        if recovery.stopped:
            return
        # A ticket with an unsettled push cannot be retried, and settling may move it.
        self.publisher.reconcile_pushes()
        for e in store.entries():
            if e.state == State.LEASED:
                store.retry(e, "writer interrupted", infrastructure=True)
            elif e.state == State.CHECKING and not any(
                r.generation == e.generation
                for r in store.records("candidate", ticket_id=e.ticket.id)
            ):
                store.retry(
                    e, "check interrupted before candidate persistence", infrastructure=True
                )
            elif e.state == State.REVIEW and current_candidate(store, e) is None:
                store.retry(e, "submission interrupted", infrastructure=True)
        self.uncleaned = self.sessions.cleanup(store.recover().sessions, restart=True)

    def _write(self, e: Entry) -> None:
        if self.store.is_stopped():
            return
        agent, model = self.agent, self.writer
        if e.strong:
            if self.strong_agent is None or self.strong_writer is None:
                raise RuntimeError("strong ticket claimed without a strong writer")
            agent, model = self.strong_agent, self.strong_writer
        result = agent.run_attempt(e)
        if result.status == TicketAttemptStatus.REVIEW:
            self._submit(result, model)

    def _submit(self, result: TicketAttemptResult, model: str) -> None:
        if not result.patch or not result.check_result:
            raise RuntimeError("missing checked patch")
        current = next(x for x in self.store.entries() if x.ticket.id == result.ticket_id)
        served = result.served_models or (model,)
        if not all(same_lineage(model, name) for name in served):
            # Reviewer independence depends on who really wrote the patch.
            self.store.retry(
                current, f"route for {model} served another model", infrastructure=True
            )
            return
        submit_candidate(
            self.store,
            self.repo,
            current,
            result.patch,
            result.check_result,
            writer_model=min(served, key=is_strong),
        )

    def _publish(self, batch: Batch) -> None:
        """Publish once per process, not again on every wave while a human decides."""
        if batch.id in self.published or self.store.is_stopped():
            return
        if self.publisher.publish_batch(batch).status is PublishStatus.PUBLISHED:
            self.published.add(batch.id)

    def _prepare(self) -> str | None:
        """Move the next tickets to current main and return it, or None if none can start."""
        store = self.store
        if self.strong_agent is None:
            for e in store.entries():
                if e.state == State.READY and e.strong:
                    store.hold(e, "needs a strong writer")
        waiting = store.claimable()
        if not waiting or store.is_stopped():
            return None
        main = self.main()
        stale = [e for e in waiting[: self.max_agents] if e.ticket.base_sha != main]
        with ThreadPoolExecutor(self.max_agents) as pool:
            for job in [pool.submit(self._rebase, e, main) for e in stale]:
                job.result()
        return main

    def _rebase(self, e: Entry, main: str) -> None:
        """Repeat the base check on ``main``. After an infrastructure error the ticket waits."""
        ticket = replace(e.ticket, base_sha=main)
        result = _base_check(self.store, ticket, self.check_base)
        if result is None or result.status is TicketCheckStatus.INFRA_ERROR:
            return
        moved = self.store.rebase(e, main)
        if refusal := base_refusal(ticket, result):
            self.store.hold(moved, f"main moved: {refusal}")

    def check_base(self, ticket: WorkTicket) -> TicketCheckResult:
        return self.check(ticket, None)

    def step(self) -> bool:
        store = self.store
        try:
            if store.is_stopped():
                return False
            before = store.entries()
            for batch in current_batches(store):
                if store.is_stopped():
                    return False
                if self.builder.refresh(batch).status == BatchStatus.READY:
                    self._publish(batch)
            main = self._prepare()
            if main:
                self.sessions.check_worker()
            # Claim the whole wave first, so a ticket that fails at once waits for the next one.
            wave: list[Entry] = []
            while main and len(wave) < self.max_agents and (e := store.claim(base_sha=main)):
                wave.append(e)
            pool = ThreadPoolExecutor(self.max_agents)
            timed_out = False
            try:
                jobs: list[Future[None]] = [pool.submit(self._write, e) for e in wave]
                for _ in range(MAX_WAIT_POLLS):
                    if not wait(jobs, timeout=0.1).not_done:
                        break
                    if store.is_stopped():
                        self.sessions.cleanup(store.stop_all().sessions, live=True)
                else:
                    timed_out = True
                    logging.getLogger(__name__).error(
                        "Wave wait poll limit exceeded (%d polls); stopping run",
                        MAX_WAIT_POLLS,
                    )
                    self.sessions.cleanup(store.stop_all().sessions, live=True)
                    raise RuntimeError("wave wait poll limit exceeded")
                for job in jobs:
                    job.result()
            finally:
                pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
            for e in store.entries():
                if store.is_stopped():
                    return False
                if e.state == State.CHECKING:
                    recheck(store, self.repo, e, self.check)
                elif e.state == State.REVIEW:
                    self.reviewer.review(e)
            if not store.is_stopped() and any(
                e.state in (State.MERGE_READY, State.BATCHED) for e in store.entries()
            ):
                built = self.builder.build()
                if built.status == BatchStatus.UNVERIFIED and built.detail:
                    logging.getLogger(__name__).error(
                        "Batch gate unavailable: %s",
                        safe_scrub(built.detail, limit=_MAX_GATE_DETAIL),
                    )
                if built.batch and built.status == BatchStatus.READY:
                    self._publish(built.batch)
            return before != store.entries()
        except (RuntimeError, ValueError):
            # The store and the sandbox refuse work already under way when STOP arrives.
            if not store.is_stopped():
                raise
            return False
        finally:
            self.uncleaned = self.sessions.cleanup(store.recover().sessions)

    def run(self) -> MetricsReport:
        for _ in range(self.max_steps):
            if not self.step():
                return report_for(self.store)
        raise RuntimeError(f"swarm exceeded {self.max_steps} steps")

    def unfinished(self) -> tuple[str, ...]:
        """Tickets that an outage left behind. Include holds caused by infrastructure."""
        published = {t for batch in current_batches(self.store) for t in batch.tickets}
        startable = {e.ticket.id for e in self.store.claimable()}
        settled = (State.HELD, State.FAILED, State.MERGED)
        return tuple(
            f"{e.ticket.id} ({e.state.value})"
            for e in self.store.entries()
            if (e.state not in settled or (e.state == State.HELD and e.infra >= 3))
            and not (e.state == State.READY and e.ticket.id not in startable)
            and not (e.state == State.BATCHED and e.ticket.id in published)
        )
