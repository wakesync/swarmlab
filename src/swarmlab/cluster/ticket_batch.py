"""Batch approved tickets on current main and isolate the ones that break a batch.

Nothing here runs a patch: the injected ``BatchVerifier`` does, in a VM or through CI.
Nothing here writes to main either. A batch is a new ``batch/<id>`` branch, and the
builder only learns that a human merged it by looking at main.

Use one builder per run. Batches are journaled, so ``current_batches`` finds them after a
restart. A batch interrupted before it passed is never publishable: the next ``build``
returns its tickets to merge-ready.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Protocol, cast

from swarmlab.cluster._ticket_bounded import require_bounded_str, require_int
from swarmlab.cluster.ticket_agent import safe_scrub
from swarmlab.cluster.ticket_git import (
    commit_patches,
    create_branch,
    fresh_checkout,
    is_commit_sha,
    landed_in,
)
from swarmlab.cluster.ticket_review import ApprovalError, approved_candidate
from swarmlab.cluster.ticket_store import Entry, State, TicketStore, overlap
from swarmlab.contracts.work_ticket import WorkTicket

__all__ = [
    "MAX_BATCH_PATCH_BYTES",
    "MAX_BATCH_SIZE",
    "MAX_FEEDBACK_CHARS",
    "MAX_ISOLATE_VERIFICATIONS",
    "Batch",
    "BatchBuilder",
    "BatchResult",
    "BatchStatus",
    "BatchVerdict",
    "BatchVerifier",
    "batch_commits",
    "batch_entries",
    "batch_landed",
    "current_batches",
    "settle_batch",
]

MAX_BATCH_SIZE = 32
MAX_BATCH_PATCH_BYTES = 16 * 1024 * 1024
MAX_FEEDBACK_CHARS = 4000
MAX_ISOLATE_VERIFICATIONS = 2 * MAX_BATCH_SIZE + 4
_MAX_FEEDBACK = MAX_FEEDBACK_CHARS


@dataclass(frozen=True)
class Batch:
    id: str
    base_sha: str
    head_sha: str
    tickets: tuple[str, ...]
    verified: bool = False

    @property
    def branch(self) -> str:
        return f"batch/{self.id}"


@dataclass(frozen=True)
class BatchVerdict:
    """``infrastructure`` marks a failed run that says nothing about the tickets."""

    ok: bool
    detail: str = ""
    infrastructure: bool = False


class BatchVerifier(Protocol):
    """Runs the full gate on a checkout of ``head_sha``, inside a VM or through CI."""

    def verify(
        self, checkout: Path, head_sha: str, tickets: Sequence[WorkTicket]
    ) -> BatchVerdict: ...


class BatchStatus(StrEnum):
    # The batch passed and is waiting for a human.
    READY = "ready"
    MERGED = "merged"
    # Main moved. The tickets went back to checking on the new commit.
    STALE = "stale"
    # No ticket could be batched, or every batched ticket was ejected.
    EMPTY = "empty"
    # The verifier broke or the run stopped, so nothing was decided.
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class BatchResult:
    status: BatchStatus
    batch: Batch | None = None
    ejected: tuple[str, ...] = ()
    # Passed alone but not together with the others. Back in merge-ready.
    deferred: tuple[str, ...] = ()
    # Sent back to checking because main moved or an approval was not valid.
    rechecking: tuple[str, ...] = ()
    detail: str = ""


class _MainMovedError(Exception):
    pass


class _UnverifiedError(Exception):
    pass


def batch_commits(store: TicketStore, entries: Sequence[Entry]) -> list[tuple[str, str]]:
    """One ``(message, patch)`` per ticket. Raises ``ApprovalError`` if any is unapproved."""
    if len(entries) > MAX_BATCH_SIZE:
        raise ValueError(f"batch exceeds {MAX_BATCH_SIZE} tickets")
    commits: list[tuple[str, str]] = []
    total_patch_bytes = 0
    for entry in entries:
        candidate, approvals = approved_candidate(store, entry)
        patch_bytes = len(candidate.patch.encode("utf-8"))
        total_patch_bytes += patch_bytes
        if total_patch_bytes > MAX_BATCH_PATCH_BYTES:
            raise ValueError(f"batch patch payload exceeds {MAX_BATCH_PATCH_BYTES} bytes")
        lines = [
            f"{entry.ticket.id}: {' '.join(entry.ticket.goal.split())}",
            "",
            f"Ticket: {entry.ticket.id}",
            f"Patch-SHA256: {candidate.patch_sha256}",
            f"Verdict: {candidate.verdict_digest}",
            *(f"Reviewed-by-model: {a.reviewer_model} {a.digest}" for a in approvals),
        ]
        commits.append(("\n".join(lines) + "\n", candidate.patch))
    return commits


def _parse_batch_record(body: dict[str, object]) -> Batch:
    batch_id = require_bounded_str(body.get("id"), "batch.id", max_bytes=64, allow_newlines=False)
    base_sha = body.get("base_sha")
    head_sha = body.get("head_sha")
    if not (
        isinstance(base_sha, str)
        and is_commit_sha(base_sha)
        and isinstance(head_sha, str)
        and is_commit_sha(head_sha)
    ):
        raise ValueError("corrupted batch journal record: invalid commit SHA")
    raw_tickets = body.get("tickets")
    if not isinstance(raw_tickets, list):
        raise ValueError("corrupted batch journal record: invalid tickets")
    ticket_items = cast(list[object], raw_tickets)
    if not 1 <= len(ticket_items) <= MAX_BATCH_SIZE:
        raise ValueError("corrupted batch journal record: invalid tickets")
    tickets: list[str] = []
    for item in ticket_items:
        if not isinstance(item, str) or not item or "\x00" in item:
            raise ValueError("corrupted batch journal record: invalid tickets")
        tickets.append(item)
    verified = body.get("verified")
    if type(verified) is not bool:
        raise ValueError("corrupted batch journal record: invalid verified flag")
    return Batch(batch_id, base_sha, head_sha, tuple(tickets), verified)


def _latest_batches(store: TicketStore, state: State = State.BATCHED) -> dict[str, Batch]:
    """The newest batch of every ticket that is in ``state`` now."""
    latest: dict[str, Batch] = {}
    for record in store.records("batch"):
        latest[record.ticket_id] = _parse_batch_record(record.body)
    current = {e.ticket.id for e in store.entries() if e.state is state}
    return {ticket: batch for ticket, batch in latest.items() if ticket in current}


def current_batches(store: TicketStore) -> tuple[Batch, ...]:
    """Verified batches that still hold at least one batched ticket."""
    return tuple(dict.fromkeys(b for b in _latest_batches(store).values() if b.verified))


def batch_entries(store: TicketStore, batch: Batch) -> list[Entry]:
    """Entries batched in exactly this batch now, in commit order."""
    latest = _latest_batches(store)
    entries = {e.ticket.id: e for e in store.entries()}
    return [entries[t] for t in batch.tickets if latest.get(t) == batch]


def batch_landed(store: TicketStore, batch: Batch) -> bool:
    """True if every ticket of exactly this batch is already recorded as merged."""
    merged = _latest_batches(store, State.MERGED)
    return bool(batch.tickets) and all(merged.get(t) == batch for t in batch.tickets)


def settle_batch(store: TicketStore, repo: Path, batch: Batch, main_sha: str) -> bool:
    """Settle a batch after main moved to ``main_sha``. Return True if main took it.

    Its tickets all become merged, or all go back for a new check and review.
    """
    if not (
        is_commit_sha(main_sha) and is_commit_sha(batch.base_sha) and is_commit_sha(batch.head_sha)
    ):
        raise ValueError("settle_batch requires full commit SHAs")
    entries = batch_entries(store, batch)
    if not entries:
        return False
    paths = sorted({path for e in entries for path in e.ticket.owned_files})
    landed = landed_in(repo, batch.base_sha, batch.head_sha, main_sha, paths)
    if landed:
        store.record_merged(entries)
    else:
        store.return_batch_to_checking(entries, main_sha)
    return landed


class BatchBuilder:
    def __init__(
        self,
        store: TicketStore,
        repo: Path,
        verifier: BatchVerifier,
        main_head: Callable[[], str],
        *,
        max_batch_size: int = 4,
    ) -> None:
        """``main_head`` returns current main. Its commit must exist in ``repo``."""
        self._max = require_int(
            max_batch_size, "max_batch_size", min_value=1, max_value=MAX_BATCH_SIZE
        )
        self._store = store
        self._repo = repo
        self._verifier = verifier
        self._main_head = main_head

    def build(self) -> BatchResult:
        """Build and verify one batch from the merge-ready tickets."""
        try:
            self._release_interrupted()
            main = self._main()
            chosen, rechecking = self._select(main)
            if not chosen:
                status = BatchStatus.STALE if rechecking else BatchStatus.EMPTY
                return BatchResult(status, rechecking=rechecking)
            result = self._isolate(chosen, main)
            return replace(result, rechecking=(*rechecking, *result.rechecking))
        except ValueError:
            if self._store.is_stopped():
                return BatchResult(BatchStatus.UNVERIFIED, detail="run stopped")
            raise

    def refresh(self, batch: Batch) -> BatchResult:
        """See whether main took the batch or moved without it."""
        if batch_landed(self._store, batch):
            return BatchResult(BatchStatus.MERGED, batch)
        entries = batch_entries(self._store, batch)
        if not entries:
            raise ValueError("batch is not current")
        main = self._main()
        if main == batch.base_sha:
            return BatchResult(BatchStatus.READY, batch)
        if settle_batch(self._store, self._repo, batch, main):
            return BatchResult(BatchStatus.MERGED, batch)
        return BatchResult(BatchStatus.STALE, batch, rechecking=tuple(e.ticket.id for e in entries))

    def _main(self) -> str:
        sha = self._main_head()
        if not is_commit_sha(sha):
            raise ValueError("main head is not a full commit SHA")
        return sha

    def _entries(self, ids: Sequence[str]) -> list[Entry]:
        entries = {e.ticket.id: e for e in self._store.entries()}
        return [entries[ticket] for ticket in ids]

    def _release_interrupted(self) -> None:
        for ticket, batch in _latest_batches(self._store).items():
            if not batch.verified:
                self._store.advance(self._entries([ticket])[0], State.MERGE_READY)

    def _select(self, main: str) -> tuple[list[str], tuple[str, ...]]:
        """Pick disjoint approved tickets. Send every stale or unapproved one to checking."""
        entries = self._store.entries()
        merged = {e.ticket.id for e in entries if e.state is State.MERGED}
        pushing = {p.ticket_id for p in self._store.pushes() if p.status == "open"}
        chosen: list[Entry] = []
        rechecking: list[str] = []
        for entry in entries:
            if entry.state is not State.MERGE_READY or entry.ticket.id in pushing:
                continue
            try:
                if entry.ticket.base_sha != main:
                    raise ApprovalError("main moved")
                approved_candidate(self._store, entry)
            except ApprovalError:
                self._store.return_batch_to_checking([entry], main)
                rechecking.append(entry.ticket.id)
                continue
            taken = [path for other in chosen for path in other.ticket.owned_files]
            if (
                len(chosen) < self._max
                and merged.issuperset(entry.ticket.depends_on)
                and not any(overlap(a, b) for a in entry.ticket.owned_files for b in taken)
            ):
                chosen.append(entry)
        return [e.ticket.id for e in chosen], tuple(rechecking)

    def _isolate(self, chosen: list[str], main: str) -> BatchResult:
        ejected: list[str] = []
        deferred: list[str] = []
        # Commits are deterministic, so one group of tickets is never verified twice.
        verdicts: dict[str, BatchVerdict] = {}
        try:
            batch, verdict = self._attempt(chosen, main, verdicts)
            if not verdict.ok:
                alone = {t: self._verify([t], main, verdicts) for t in chosen}
                for ticket, single in alone.items():
                    if not single.ok:
                        self._eject(ticket, batch, single.detail)
                        ejected.append(ticket)
                rest = [t for t in chosen if t not in ejected]
                if not rest:
                    return BatchResult(BatchStatus.EMPTY, ejected=tuple(ejected))
                if ejected:
                    batch, verdict = self._attempt(rest, main, verdicts)
                if not verdict.ok:
                    # Each passes alone, so keep the largest prefix that works together.
                    keep: list[str] = []
                    for ticket in rest:
                        if self._verify([*keep, ticket], main, verdicts).ok:
                            keep.append(ticket)
                        else:
                            deferred.append(ticket)
                    for entry in self._entries(deferred):
                        self._store.advance(entry, State.MERGE_READY)
                    batch, verdict = self._attempt(keep, main, verdicts)
            if self._main() != main:
                raise _MainMovedError
            batch = replace(batch, verified=True)
            self._record(batch)
            return BatchResult(BatchStatus.READY, batch, tuple(ejected), tuple(deferred))
        except _MainMovedError:
            moved = [
                e for e in self._entries(chosen) if e.state in (State.BATCHED, State.MERGE_READY)
            ]
            if moved:
                self._store.return_batch_to_checking(moved, self._main())
            return BatchResult(
                BatchStatus.STALE,
                ejected=tuple(ejected),
                rechecking=tuple(e.ticket.id for e in moved),
                detail="main moved",
            )
        except _UnverifiedError as exc:
            if not self._store.is_stopped():
                self._release_interrupted()
            return BatchResult(
                BatchStatus.UNVERIFIED,
                ejected=tuple(ejected),
                deferred=tuple(deferred),
                detail=str(exc),
            )

    def _record(self, batch: Batch) -> None:
        self._store.batch(
            self._entries(batch.tickets),
            {
                "id": batch.id,
                "base_sha": batch.base_sha,
                "head_sha": batch.head_sha,
                "tickets": list(batch.tickets),
                "verified": batch.verified,
            },
        )

    def _attempt(
        self, tickets: Sequence[str], main: str, verdicts: dict[str, BatchVerdict]
    ) -> tuple[Batch, BatchVerdict]:
        """Create the batch branch, record it as unverified, then verify it."""
        commits = batch_commits(self._store, self._entries(tickets))
        head = commit_patches(self._repo, main, commits)
        batch = Batch(head[:16], main, head, tuple(tickets))
        create_branch(self._repo, batch.branch, head)
        self._record(batch)
        return batch, self._verify(tickets, main, verdicts)

    def _verify(
        self, tickets: Sequence[str], main: str, verdicts: dict[str, BatchVerdict]
    ) -> BatchVerdict:
        entries = self._entries(tickets)
        head = commit_patches(self._repo, main, batch_commits(self._store, entries))
        if head in verdicts:
            return verdicts[head]
        if len(verdicts) >= MAX_ISOLATE_VERIFICATIONS:
            raise _UnverifiedError("batch verification budget exceeded")
        if self._store.is_stopped():
            raise _UnverifiedError("run stopped")
        if self._main() != main:
            raise _MainMovedError
        with fresh_checkout(self._repo, head) as checkout:
            verdict = self._verifier.verify(checkout, head, [e.ticket for e in entries])
        if type(verdict.ok) is not bool or type(verdict.infrastructure) is not bool:
            raise _UnverifiedError("verifier returned malformed verdict")
        if not verdict.ok and verdict.infrastructure:
            raise _UnverifiedError(safe_scrub(verdict.detail, limit=_MAX_FEEDBACK))
        verdicts[head] = verdict
        return verdict

    def _eject(self, ticket: str, batch: Batch, detail: str) -> None:
        """Return one ticket to its writer, or hold it when its attempts are spent."""
        entry = self._entries([ticket])[0]
        detail = safe_scrub(detail, limit=_MAX_FEEDBACK).strip() or "no detail given"
        self._store.append(entry, "batch_failed", {"batch": batch.id, "detail": detail})
        self._store.retry(entry, f"full gate failed for this ticket alone on main: {detail}")
