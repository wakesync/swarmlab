"""Bounded ticket waves. Only a human can land a published batch."""

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

from swarmlab.cluster.ticket_agent import TicketAgent, TicketAttemptStatus
from swarmlab.cluster.ticket_batch import (
    BatchBuilder,
    BatchStatus,
    BatchVerdict,
    BatchVerifier,
    current_batches,
)
from swarmlab.cluster.ticket_git import fetch_main_head
from swarmlab.cluster.ticket_metrics import MetricsReport, build_report
from swarmlab.cluster.ticket_publisher import PullRequests, TicketPublisher
from swarmlab.cluster.ticket_review import (
    Reviewer,
    TicketReviewer,
    current_candidate,
    recheck,
    submit_candidate,
)
from swarmlab.cluster.ticket_session import (
    CheckedBackend,
    FirecrackerTicketSessionFactory,
    make_ticket_check_runner,
)
from swarmlab.cluster.ticket_store import Entry, State, TicketStore
from swarmlab.contracts.work_ticket import WorkTicket, lint_tickets
from swarmlab.harness.live_agent import ChatClient
from swarmlab.sandbox.protocol import ExecutionBackend, ExecutionRequest
from swarmlab.sandbox.ticket_checker import GUEST_PYTHON, TicketCheckResult


def admit_tickets(
    store: TicketStore,
    tickets: Sequence[WorkTicket],
    check: Callable[[WorkTicket], TicketCheckResult],
    *,
    open_pr_files: Sequence[str] = (),
    frozen: Sequence[str] = (),
) -> None:
    report = lint_tickets(tickets, open_pr_files=open_pr_files, extra_frozen_paths=frozen)
    if not report.ok:
        raise ValueError(report.errors)
    results: dict[str, TicketCheckResult] = {}
    for ticket in tickets:
        if store.is_stopped():
            return
        results[ticket.id] = check(ticket)
    if store.is_stopped():
        return
    store.seed(tickets, open_pr_files)
    for e in store.entries():
        if e.ticket.id not in results:
            continue
        result = results[e.ticket.id]
        if result.ok and result.security_acceptance and result.base_sha == e.ticket.base_sha:
            store.advance(e, State.READY)
        else:
            store.hold(e, f"base check refused: {result.status}")


class GuestGate:
    def __init__(self, backend: ExecutionBackend):
        self.backend = backend

    def verify(self, checkout: Path, head_sha: str, tickets: Sequence[WorkTicket]) -> BatchVerdict:
        out = self.backend.run(
            ExecutionRequest(checkout, (GUEST_PYTHON, "scripts/gate.py"), 1800, {})
        )
        if not out.security_acceptance or out.timed_out or out.is_truncated:
            return BatchVerdict(False, "unverified gate", True)
        return BatchVerdict(out.returncode == 0, "guest gate")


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
        max_agents: int = 5,
        max_checks: int = 2,
        verifier: BatchVerifier | None = None,
    ):
        if max_agents < 1:
            raise ValueError("positive agent limit required")
        self.store = store
        self.repo = repo
        self.sessions = sessions
        self.max_agents = max_agents
        self.backend = CheckedBackend(backend, store, max_checks)
        self.check = make_ticket_check_runner(repo, self.backend, store)
        self.writer = writer.model_info.model_name
        self.agent = TicketAgent(store, repo, writer, sessions, self.backend)
        self.reviewer = TicketReviewer(store, repo, reviewers)

        def main() -> str:
            return fetch_main_head(repo)

        self.builder = BatchBuilder(store, repo, verifier or GuestGate(self.backend), main)
        self.publisher = TicketPublisher(store, repo, prs, main)
        recovery = store.recover(restart=True)
        sessions.cleanup(recovery.sessions)
        if not recovery.stopped:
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
            sessions.cleanup(store.recover().sessions)
            if recovery.pushes:
                self.publisher.reconcile_pushes()

    def _write(self, e: Entry) -> None:
        if self.store.is_stopped():
            return
        result = self.agent.run_attempt(e)
        if result.status == TicketAttemptStatus.REVIEW and not self.store.is_stopped():
            if not result.patch or not result.check_result:
                raise RuntimeError("missing checked patch")
            current = next(x for x in self.store.entries() if x.ticket.id == e.ticket.id)
            submit_candidate(
                self.store,
                self.repo,
                current,
                result.patch,
                result.check_result,
                writer_model=self.writer,
            )

    def step(self) -> bool:
        store = self.store
        try:
            if store.is_stopped():
                return False
            before = store.entries()
            for batch in current_batches(store):
                if store.is_stopped():
                    return False
                if (
                    self.builder.refresh(batch).status == BatchStatus.READY
                    and not store.is_stopped()
                ):
                    self.publisher.publish_batch(batch)
            with ThreadPoolExecutor(self.max_agents) as pool:
                jobs: list[Future[None]] = []
                for _ in range(self.max_agents):
                    if store.is_stopped() or not (entry := store.claim()):
                        break
                    jobs.append(pool.submit(self._write, entry))
                while wait(jobs, timeout=0.1).not_done:
                    if store.is_stopped():
                        self.sessions.cleanup(store.stop_all().sessions)
                for job in jobs:
                    job.result()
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
                if built.batch and built.status == BatchStatus.READY and not store.is_stopped():
                    self.publisher.publish_batch(built.batch)
            return before != store.entries()
        finally:
            self.sessions.cleanup(store.recover().sessions)

    def run(self) -> MetricsReport:
        while self.step():
            pass
        return report_for(self.store)
