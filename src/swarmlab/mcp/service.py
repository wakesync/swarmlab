"""Bounty service behind the six MCP tools. Knows nothing about JSON-RPC."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import secrets
import shlex
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ModelInfo,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_marginal_delta,
    compute_receipt_id,
    max_evidence_level,
    sha256_text,
)
from swarmlab.contracts.frontier import is_real_base
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.mcp.attested import AttestedEval, attested_ok
from swarmlab.mcp.models import (
    BountySpec,
    ClaimLeaseArgs,
    CommitPatchArgs,
    GetReceiptArgs,
    LeaderboardArgs,
    Limits,
    ListBountiesArgs,
    McpError,
    SubmitPatchArgs,
)
from swarmlab.mcp.prescreen import canonical_patch, commit_hash, patch_sha256, screen_patch
from swarmlab.mcp.receipts import (
    McpReceipt,
    load_or_create_key,
    log_improvement,
    seal_receipt,
    verify_receipt,
)
from swarmlab.mcp.store import MAX_QUORUM_BYTES, Lease, McpStore, Submission
from swarmlab.mcp.witness import WitnessBackend

DATABASE_FILE = "mcp.sqlite3"
SCORING_RULE = (
    "Natural log of the improvement over the current best: log(old/new) when minimizing, "
    "log(new/old) when maximizing. Splitting an improvement does not raise its total. "
    "Results that do not beat the current best score 0."
)
COMMIT_RULE = (
    "commit_hash = lowercase hex sha256(patch + '|' + nonce + '|' + lease_id + '|' + "
    "contributor_id). Encode as UTF-8, use LF line endings and end the patch with a newline. "
    "Use a fresh random nonce of 32 to 128 characters from A-Z a-z 0-9 _ -."
)

# Why a call ends without a result of its own: no free Witness place, all workers are busy, or
# another call has moved the submission on, so its attempt count is not the one this call saw.
Deferral = Literal["no_place", "busy", "stale"]


class DepositLedger(Protocol):
    """Anti-Sybil hook, asked before each lease and each submission.

    Optional additional accounting for registered contributors.
    """

    def refusal(self, contributor_id: str, action: str) -> str | None:
        """Return a reason to refuse, or None to allow."""
        ...


class NoDeposit:
    def refusal(self, contributor_id: str, action: str) -> str | None:
        del contributor_id, action
        return None


class _WrongReplicateCount(Exception):
    """Reject a waiting quorum before constructing any receipt models."""


class _WaitingQuorum(BaseModel):
    """All replicates of a timed result that waits for an earlier commitment.

    They are checked again when it settles, so no stored summary has to be trusted. This must
    not parse as one receipt: older servers would settle that without the other replicates.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    quorum_version: int = Field(strict=True, ge=1, le=1)
    replicates: tuple[VerificationReceipt, ...]

    @field_validator("replicates", mode="before")
    @classmethod
    def check_count(cls, value: object, info: ValidationInfo) -> object:
        if not isinstance(value, list):
            return value
        items = cast(list[object], value)
        if isinstance(info.context, int) and len(items) != info.context:
            raise _WrongReplicateCount
        return items


# The writer adds the compact envelope and a comma between each pair of receipts.
_ENVELOPE_BYTES = len(_WaitingQuorum(quorum_version=1, replicates=()).model_dump_json().encode())


def _quorum_problem(samples: Sequence[VerificationReceipt]) -> str | None:
    """Why these replicates are not independent measurements of the same thing, or None."""
    if len({(r.environment_digest, r.sandbox_kind) for r in samples}) > 1:
        return "the Witness replicates ran in different environments"
    if sum(len(r.model_dump_json().encode()) for r in samples) > MAX_QUORUM_BYTES:
        return "the Witness replicates are too large"
    # The content ID leaves out the time, so equal replays without any identity share one. That
    # is no proof of a duplicate, and without a signature they support at most LIMITED.
    if all(r.run_id is r.request_nonce is r.signature_hex is None for r in samples):
        return None
    for ids in ([r.run_id for r in samples], [r.request_nonce for r in samples]):
        names = [(value or "").strip() for value in ids]
        if not all(names):
            return "a Witness replicate has no run or nonce"
        if len(set(names)) != len(names):
            return "duplicate Witness run or nonce"
    return None


def _median(samples: Sequence[VerificationReceipt], bounty: BountySpec) -> VerificationReceipt:
    """The replicate that gives the metric, as its Witness signed it."""
    maximize = bounty.direction.value == "maximize"
    ordered = sorted(samples, key=lambda r: r.metric_value or 0, reverse=maximize)
    return ordered[len(ordered) // 2]


def iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


class BountyService:
    # Shared by all service instances in this process. Serialize registration
    # with reclamation so a snapshot cannot miss a newly started worker.
    _workers_lock = threading.Lock()
    _slot_cond = threading.Condition(_workers_lock)
    _active_workers: ClassVar[set[str]] = set()
    _in_flight_submissions: ClassVar[dict[str, int]] = {}

    def __init__(
        self,
        state_dir: Path,
        bounties: Sequence[BountySpec],
        witness: WitnessBackend,
        *,
        principal: str | None = "operator",
        limits: Limits | None = None,
        deposits: DepositLedger | None = None,
        attested_runner_keys: Iterable[str] = (),
        clock: Callable[[], float] = time.time,
    ) -> None:
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._limits = limits or Limits()
        self._key = load_or_create_key(state_dir)
        self.store = McpStore(
            state_dir / DATABASE_FILE,
            self._key.public_key_hex,
            running_lease_ttl_s=self._limits.running_lease_ttl_s,
        )
        self._bounties = {b.bounty_id: b for b in bounties}
        for bounty in bounties:
            self.store.add_bounty(bounty)
        self._witness = witness
        self._deposits = deposits or NoDeposit()
        # A key this server can sign with must never vouch for attested evals.
        self._runner_keys = frozenset(attested_runner_keys) - {self._key.public_key_hex}
        # None is only for trusted, in-process multi-user callers.
        self.principal = principal
        self._clock = clock
        self._scheduled: set[str] = set()
        # Synchronous submit_patch(background=False) failures at a given attempt count
        # stay caller-retried on this instance until recover(), background submit, or a
        # peer/reclaim advances the row.
        self._sync_failed: dict[str, int] = {}
        self._closed = False
        # A thread cannot be killed, so a Witness call that ignores its deadline keeps its
        # place until it returns. Both sets hold worker IDs. Nothing blocks under this lock.
        self._checking: set[str] = set()
        self._calls: set[str] = set()
        self._calls_lock = threading.Lock()
        self._schedule_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=self._limits.workers)

    def close(self) -> None:
        with self._schedule_lock:
            self._closed = True
        self._pool.shutdown(wait=True)

    def _full(self) -> bool:
        """Whether all Witness places are taken. Needs ``_calls_lock``."""
        return len(self._checking | self._calls) >= self._limits.max_witness_checks

    def _take_place(self, worker: str) -> bool:
        with self._calls_lock:
            if self._full():
                return False
            # close() waits for the pool. Do not start checks that will probably hang too.
            if self._closed and self._calls - self._checking:
                return False
            self._checking.add(worker)
            return True

    def _end_check(self, worker: str) -> None:
        with self._calls_lock:
            self._checking.discard(worker)

    def _place_free(self) -> bool:
        """Whether to try again after a deferral for lack of a place.

        A request that came while the submission still counted as scheduled or in flight
        skipped it. So ask only after that mark is removed.
        """
        # _workers_lock hides the short-lived place of a job that finds all workers busy.
        with self._workers_lock, self._calls_lock:
            return not self._closed and not self._full()

    @property
    def public_key_hex(self) -> str:
        return self._key.public_key_hex

    def _schedule_locked(self, submission: Submission) -> None:
        if self._closed:
            return
        # Also if a job for an older attempt is scheduled: it starts this one when it ends.
        self._forget_failure(submission)
        if submission.submission_id in self._scheduled:
            return
        self._pool.submit(self._process, submission)
        self._scheduled.add(submission.submission_id)

    def _forget_failure(self, seen: Submission) -> None:
        """Allow retries of the attempt the caller saw, not of a later synchronous failure.

        Needs ``_schedule_lock``.
        """
        if self._sync_failed.get(seen.submission_id, 0) <= seen.witness_attempts:
            self._sync_failed.pop(seen.submission_id, None)

    def _schedule(self, submission: Submission) -> None:
        # Retries must not multiply executor entries or bypass backoff.
        with self._schedule_lock:
            self._schedule_locked(submission)

    def _dispatch_queued(self, only: str | None = None) -> None:
        """Schedule the queued submissions that may start now, or just the one with this ID."""
        exhausted: list[Submission] = []
        with self._schedule_lock:
            if self._closed:
                return
            if self.store.running_count() >= self._limits.workers:
                return
            # Snapshot queued rows and in-flight submissions under _schedule_lock
            # (strict lock order: _schedule_lock -> _workers_lock -> SQLite) so a
            # stale snapshot can never prune or bypass a concurrent sync failure.
            queued = self.store.queued()
            queued_attempts = {sub.submission_id: sub.witness_attempts for sub in queued}
            with self._workers_lock:
                in_flight = set(self._in_flight_submissions)
            for sid, failed_attempts in list(self._sync_failed.items()):
                if sid in in_flight:
                    continue
                if queued_attempts.get(sid) != failed_attempts:
                    self._sync_failed.pop(sid, None)
            for sub in queued:
                if sub.bounty_id not in self._bounties or only not in (None, sub.submission_id):
                    continue
                if sub.submission_id in in_flight:
                    continue
                if sub.witness_attempts >= self._limits.max_witness_attempts:
                    self._sync_failed.pop(sub.submission_id, None)
                    exhausted.append(sub)
                    continue
                failed_attempts = self._sync_failed.get(sub.submission_id)
                if sub.submission_id in self._scheduled or (
                    failed_attempts is not None and failed_attempts >= sub.witness_attempts
                ):
                    continue
                self._schedule_locked(sub)
        for sub in exhausted:
            self._finalize(sub, "queued", Verdict.ERROR, None, "Witness crash limit reached")

    def expire(self, *, dispatch: bool = True) -> None:
        now = self._clock()
        self.store.expire(now)
        with self._workers_lock:
            reclaimed = self.store.reclaim(
                now,
                active_worker_ids=self._active_workers,
                bounties=self._bounties,
                running_lease_ttl_s=self._limits.running_lease_ttl_s,
            )
        for sub in reclaimed:
            if sub.bounty_id not in self._bounties:
                continue
            if sub.witness_attempts >= self._limits.max_witness_attempts:
                self._finalize(sub, "queued", Verdict.ERROR, None, "Witness crash limit reached")
            elif dispatch:
                self._schedule(sub)
        self._settle()
        if dispatch:
            self._dispatch_queued()

    def recover(self) -> int:
        """Finish submissions that were queued when an earlier process stopped."""
        self.expire(dispatch=False)
        pending = [s for s in self.store.queued() if s.bounty_id in self._bounties]
        with self._schedule_lock:
            for submission in pending:
                self._forget_failure(submission)
        for submission in pending:
            # Not through the pool: its jobs also retry the checks that failed here.
            while self._run_witness_once(submission)[1] == "no_place" and self._place_free():
                pass
        self._settle()
        return len(pending)

    def _check_contributor_policy(self, contributor_id: str, action: str) -> None:
        # The ID is published on the leaderboard, so it must not carry a credential.
        if detect_credential(contributor_id):
            raise McpError("invalid_contributor", "contributor_id looks like a credential")
        if self._deposits.refusal(contributor_id, action) is not None:
            raise McpError("deposit_required", f"the deposit ledger refused this {action}")

    def _allow(self, contributor_id: str, action: str, hourly: int) -> None:
        if detect_credential(contributor_id):
            raise McpError("invalid_contributor", "contributor_id looks like a credential")
        self.store.charge_quota(contributor_id, action, hourly, self._clock())
        if self._deposits.refusal(contributor_id, action) is not None:
            raise McpError("deposit_required", f"the deposit ledger refused this {action}")

    def list_bounties(self, args: ListBountiesArgs) -> dict[str, object]:
        self.expire()
        best = self.store.current_best()
        return {
            "receipt_public_key_hex": self.public_key_hex,
            "bounties": [
                {
                    "bounty_id": b.bounty_id,
                    "title": b.problem.title,
                    "description": b.problem.description,
                    "domain": b.domain,
                    "direction": "min" if b.direction.value == "minimize" else "max",
                    "metric": b.problem.verifier.metric_key,
                    "baseline": b.baseline,
                    "current_best": best[b.bounty_id],
                    "allowed_paths": list(b.problem.allowed_paths),
                    "frozen_paths": list(b.problem.frozen_paths),
                    "scoring": SCORING_RULE,
                }
                for b in self._bounties.values()
                if args.domain is None or args.domain == b.domain
            ],
        }

    def claim_lease(self, args: ClaimLeaseArgs) -> dict[str, object]:
        if self.principal is not None and self.principal != args.contributor_id:
            raise McpError("unauthorized", "contributor not registered for this service")
        bounty = self._bounties.get(args.bounty_id)
        if bounty is None:
            raise McpError("unknown_bounty", "no such bounty")
        self._allow(args.contributor_id, "claim", self._limits.claims_per_hour)
        now = self._clock()
        lease = Lease(
            lease_id=f"lease_{secrets.token_hex(24)}",
            bounty_id=bounty.bounty_id,
            contributor_id=args.contributor_id,
            state="leased",
            expires_at=now + self._limits.lease_seconds,
        )
        self.expire()
        self.store.claim(lease, now, self._limits)
        return {
            "lease_id": lease.lease_id,
            "bounty_id": bounty.bounty_id,
            "expires_at": iso_utc(lease.expires_at),
            "base_sha": bounty.problem.base_sha,
            "base_files": dict(bounty.base_files),
            "allowed_paths": list(bounty.problem.allowed_paths),
            "frozen_paths": list(bounty.problem.frozen_paths),
            "max_patch_bytes": self._limits.max_patch_bytes,
            "local_check_cmd": bounty.local_check_cmd,
            "commit_instructions": COMMIT_RULE,
            "note": "Keep lease_id private until you have submitted: it authorizes the submission.",
        }

    def commit_patch(self, args: CommitPatchArgs) -> dict[str, object]:
        if self.principal is not None and self.principal != args.contributor_id:
            raise McpError("unauthorized", "contributor not registered for this service")
        recorded = self.store.commit(
            args.lease_id,
            args.contributor_id,
            args.commit_hash,
            self._clock(),
            self._limits.reveal_seconds,
        )
        return {"lease_id": args.lease_id, "status": "committed", "newly_recorded": recorded}

    def submit_patch(self, args: SubmitPatchArgs, *, background: bool = False) -> dict[str, object]:
        if self.principal is not None and self.principal != args.contributor_id:
            raise McpError("unauthorized", "contributor not registered for this service")
        self.expire()
        # Check ownership first, so a stranger cannot use up someone else's quota here.
        lease = self.store.require_lease(args.lease_id, args.contributor_id, self._clock())
        if lease.state in ("leased", "committed"):
            self._check_contributor_policy(args.contributor_id, "submission")
        patch = canonical_patch(args.patch_diff)
        submission = self.store.reveal(
            args.lease_id,
            args.contributor_id,
            commit_hash(patch, args.nonce, args.lease_id, args.contributor_id),
            patch_sha256(patch),
            f"sub_{secrets.token_hex(24)}",
            self._clock(),
            hourly_limit=self._limits.submissions_per_hour,
        )
        bounty = self._bounties.get(submission.bounty_id)
        if bounty is None:
            raise McpError("unknown_bounty", "this server no longer offers the bounty")
        if background:
            if submission.state == "revealed":
                screen = screen_patch(patch, bounty.problem, self._limits.max_patch_bytes)
                if not screen.ok:
                    # The patch text is not stored: it may contain someone's credential.
                    submission = self._finalize(
                        submission, "revealed", Verdict.REJECTED_HOSTILE, None, screen.reason
                    )
                    self._settle()
                    return self._status(submission)
                attempt = self._attempt(submission, bounty, patch)
                self.store.enqueue(
                    submission, attempt.model_dump_json(), self._limits, self._clock()
                )
                submission = self._reload(submission)
            if submission.state == "queued":
                self._schedule(submission)
            return self._status(submission)

        deferral: Deferral | None = None
        with self._workers_lock:
            self._in_flight_submissions[submission.submission_id] = (
                self._in_flight_submissions.get(submission.submission_id, 0) + 1
            )
        try:
            if submission.state == "revealed":
                screen = screen_patch(patch, bounty.problem, self._limits.max_patch_bytes)
                if not screen.ok:
                    # The patch text is not stored: it may contain someone's credential.
                    submission = self._finalize(
                        submission, "revealed", Verdict.REJECTED_HOSTILE, None, screen.reason
                    )
                    self._settle()
                    return self._status(submission)
                attempt = self._attempt(submission, bounty, patch)
                self.store.enqueue(
                    submission, attempt.model_dump_json(), self._limits, self._clock()
                )
                submission = self._reload(submission)
            if submission.state == "queued":
                seen = submission
                submission, deferral = self._run_witness_once(seen, caller_retries=True)
                if deferral in ("no_place", "busy"):
                    # The retry is accepted for later. After an error it is not: the mark stays,
                    # and the caller has to ask again. A check that starts clears it itself.
                    with self._schedule_lock:
                        self._forget_failure(seen)
            return self._status(submission)
        finally:
            with self._workers_lock:
                remaining = self._in_flight_submissions.get(submission.submission_id, 1) - 1
                if remaining <= 0:
                    self._in_flight_submissions.pop(submission.submission_id, None)
                else:
                    self._in_flight_submissions[submission.submission_id] = remaining
            if deferral == "no_place" and self._place_free():
                self._dispatch_queued(submission.submission_id)

    def get_receipt(self, args: GetReceiptArgs) -> dict[str, object]:
        self.expire()
        found = self.store.find(submission_id=args.submission_id, receipt_id=args.receipt_id)
        if found is None:
            raise McpError("not_found", "no such submission or receipt")
        return self._status(found)

    def leaderboard(self, args: LeaderboardArgs) -> dict[str, object]:
        self.expire()
        if args.track == "open_arena":
            return {
                "track": "open_arena",
                "ranks": "contributors, by verified frontier improvement",
                "rows": [asdict(row) for row in self.store.open_arena(args.limit)],
            }
        records: list[AttestedEval] = []
        for raw in self.store.attested_json() if self._runner_keys else ():
            try:
                record = AttestedEval.model_validate_json(raw)
            except ValidationError:
                continue
            # Checked again on every read, so a row edited in the database is dropped.
            if attested_ok(record, self._runner_keys):
                records.append(record)
        records.sort(key=lambda r: (-r.log_improvement_score, r.model_id, r.record_id))
        return {
            "track": "attested_evals",
            "ranks": "models, from evals signed by a SwarmLab runner; MCP submissions never count",
            "rows": [record.model_dump(mode="json") for record in records[: args.limit]],
        }

    def _reload(self, submission: Submission) -> Submission:
        found = self.store.find(submission_id=submission.submission_id)
        assert found is not None
        return found

    def _status(self, submission: Submission) -> dict[str, object]:
        receipt = submission.receipt
        with self._calls_lock:
            full = self._full()
        waiting: dict[str, object] = {}
        if full and submission.state == "queued":
            waiting["waiting_reason"] = (
                "all Witness places are taken; ask again to start the check once one is free"
            )
        return waiting | {
            "submission_id": submission.submission_id,
            "status": submission.state,
            "receipt": None if receipt is None else receipt.model_dump(mode="json"),
            "signature_valid": receipt is not None and verify_receipt(receipt, self.public_key_hex),
            "receipt_public_key_hex": self.public_key_hex,
        }

    @staticmethod
    def _attempt(submission: Submission, bounty: BountySpec, patch: str) -> Attempt:
        draft = Attempt(
            attempt_id="0" * 64,
            problem_id=bounty.bounty_id,
            base_sha=bounty.problem.base_sha,
            contributor_id=submission.contributor_id,
            # An MCP client can claim to be any model, so nothing is recorded as fact.
            model=ModelInfo(family="unattested", model_name="unattested"),
            hypothesis="MCP submission",
            patch_diff=patch,
            created_at=datetime.fromtimestamp(submission.revealed_at, UTC),
            metadata={"submission_id": submission.submission_id},
        )
        return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})

    def _process(self, submission: Submission) -> None:
        try:
            deferral = self._retry(submission)
        finally:
            with self._schedule_lock:
                self._scheduled.discard(submission.submission_id)
        if deferral in (None, "stale"):
            self._dispatch_queued()
        elif deferral == "no_place" and self._place_free():
            self._dispatch_queued(submission.submission_id)

    def _retry(self, submission: Submission) -> Deferral | None:
        attempts = 0
        while attempts < self._limits.max_witness_attempts:
            if attempts:
                time.sleep(
                    min(10.0, self._limits.retry_delay_ms / 1000 * 2 ** min(attempts - 1, 16))
                )
            submission, deferral = self._run_witness_once(submission)
            if deferral is not None:
                return deferral
            if submission.state != "queued":
                return None
            attempts += 1
        return None

    def _run_witness(self, submission: Submission) -> Submission:
        result, _ = self._run_witness_once(submission)
        return result

    def _run_witness_once(
        self, submission: Submission, *, caller_retries: bool = False
    ) -> tuple[Submission, Deferral | None]:
        """Verify a queued submission, or return why there is no result for this attempt.

        With ``caller_retries``, a failed attempt waits for its caller (``_sync_failed``).
        """
        worker = f"{os.getpid()}:{secrets.token_hex(16)}"
        if submission.bounty_id not in self._bounties:
            return self._reload(submission), None
        if submission.witness_attempts >= self._limits.max_witness_attempts:
            return (
                self._finalize(
                    submission, "queued", Verdict.ERROR, None, "Witness crash limit reached"
                ),
                None,
            )
        spec = self._bounties[submission.bounty_id]
        ttl = spec.verification_seconds
        with self._workers_lock:
            self._in_flight_submissions[submission.submission_id] = (
                self._in_flight_submissions.get(submission.submission_id, 0) + 1
            )
        try:
            while True:
                with self._workers_lock:
                    # Stay queued instead of failing: the submission is not at fault. Do not
                    # wait here: a stuck call may never return.
                    if not self._take_place(worker):
                        return self._reload(submission), "no_place"
                    self._active_workers.add(worker)
                    outcome = self.store.claim_submission(
                        submission, worker, self._clock(), ttl, max_running=self._limits.workers
                    )
                    if outcome == "started":
                        break
                    self._active_workers.discard(worker)
                    self._end_check(worker)
                    if outcome == "not_queued":
                        return self._reload(submission), "stale"
                    # Wait only for a worker of this process in this database. If one has just
                    # finished, fewer are running than allowed: then try again.
                    running = self.store.running_workers()
                    if self._closed or (
                        len(running) >= self._limits.workers and not running & self._active_workers
                    ):
                        return self._reload(submission), "busy"
                    self._slot_cond.wait(timeout=0.05)
            with self._schedule_lock:
                self._forget_failure(submission)
            after = self._run_registered(submission, spec, worker, ttl, caller_retries)
            # A failure of this check adds one attempt. More are from checks that came later.
            overtaken = after.witness_attempts > submission.witness_attempts + 1
            return after, "stale" if overtaken else None
        finally:
            self._end_check(worker)
            with self._workers_lock:
                self._active_workers.discard(worker)
                remaining = self._in_flight_submissions.get(submission.submission_id, 1) - 1
                if remaining <= 0:
                    self._in_flight_submissions.pop(submission.submission_id, None)
                else:
                    self._in_flight_submissions[submission.submission_id] = remaining
                self._slot_cond.notify_all()

    def _run_registered(
        self,
        submission: Submission,
        spec: BountySpec,
        worker: str,
        ttl: int,
        caller_retries: bool,
    ) -> Submission:
        submission = self._reload(submission)
        if submission.worker_id != worker:
            return submission
        if self.store.settled(submission):
            return self._finalize(
                submission, "running", Verdict.FAIL, None, "duplicate: patch already settled"
            )
        deadline = time.monotonic() + ttl
        heartbeat_ttl = min(ttl, self._limits.running_lease_ttl_s)
        stop = threading.Event()
        fenced = threading.Event()
        beat_interval = min(30.0, heartbeat_ttl / 3)
        last_beat_clock = (
            submission.heartbeat_at if submission.heartbeat_at is not None else self._clock()
        )
        last_beat_mono = time.monotonic()

        def beat() -> None:
            nonlocal last_beat_clock, last_beat_mono
            while not stop.wait(beat_interval):
                now_mono = time.monotonic()
                if now_mono >= deadline:
                    return
                now_clock = self._clock()
                if (
                    now_clock - last_beat_clock >= heartbeat_ttl
                    or now_mono - last_beat_mono >= heartbeat_ttl
                ):
                    fenced.set()
                    return
                try:
                    ok = self.store.heartbeat(submission.lease_id, worker, now_clock)
                except sqlite3.OperationalError:
                    logging.getLogger(__name__).warning("Witness heartbeat failed", exc_info=True)
                    if (
                        self._clock() - last_beat_clock >= heartbeat_ttl
                        or time.monotonic() - last_beat_mono >= heartbeat_ttl
                    ):
                        fenced.set()
                        return
                else:
                    if ok is False:
                        fenced.set()
                        return
                    last_beat_clock = now_clock
                    last_beat_mono = time.monotonic()

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            outcome = self._verify(submission, spec, worker, deadline, fenced, caller_retries)
        finally:
            stop.set()
            thread.join()
            self._settle()
        if outcome.state == "pending":
            return self._reload(outcome)
        return outcome

    def _settle(self) -> None:
        position = 0
        # Later commitments wait for the next pass, or steady traffic could keep this one going.
        last = self.store.last_commitment()
        # Always move on, so rows that stay pending cannot hide the ones behind them.
        while batch := self.store.pending(position, last):
            position = batch[-1][0]
            for _, sub, raw in batch:
                bounty = self._bounties.get(sub.bounty_id)
                if bounty is None:
                    continue
                attempt = self._stored_attempt(sub)
                try:
                    samples = self._waiting_samples(raw, bounty)
                except _WrongReplicateCount:
                    reason = "unreadable stored result: wrong number of replicates; submit it again"
                    self._finalize(sub, "pending", Verdict.ERROR, None, reason)
                    continue
                if attempt is None or not samples:
                    # Left pending, it would hold back all later results for the bounty.
                    reason = "unreadable stored result"
                    self._finalize(sub, "pending", Verdict.ERROR, None, reason)
                    continue
                # The same rules as in _verify. The row can be older than they are, or edited.
                refusals = (self._refusal(sample, attempt, bounty) for sample in samples)
                refusal = next((found for found in refusals if found is not None), None)
                if refusal is None and bounty.timed:
                    reason = _quorum_problem(samples)
                    refusal = None if reason is None else (Verdict.ERROR, None, reason)
                if refusal is not None:
                    self._finalize(sub, "pending", *refusal)
                else:
                    median = _median(samples, bounty)
                    self._finalize(sub, "pending", Verdict.PASS, median, None, samples)

    @staticmethod
    def _stored_attempt(submission: Submission) -> Attempt | None:
        """The attempt in the database, or None if it is unreadable or not for this submission."""
        try:
            attempt = Attempt.model_validate_json(submission.attempt_json or "")
            digest = patch_sha256(attempt.patch_diff)
        except (ValidationError, McpError):
            return None
        same = (submission.submission_id, submission.patch_sha256)
        return attempt if (attempt.metadata.get("submission_id"), digest) == same else None

    @staticmethod
    def _waiting_samples(raw: str, bounty: BountySpec) -> tuple[VerificationReceipt, ...]:
        """The receipts of a waiting result, or none if it is unreadable."""
        if bounty.timed:
            count = bounty.min_replicates
            limit = MAX_QUORUM_BYTES + _ENVELOPE_BYTES + count - 1
            if len(raw) > limit or len(raw.encode()) > limit:
                return ()
            with contextlib.suppress(ValidationError):
                return _WaitingQuorum.model_validate_json(raw, context=count).replicates
            # Older servers parked only the median. Never treat it as a full quorum.
            with contextlib.suppress(ValidationError):
                VerificationReceipt.model_validate_json(raw)
                raise _WrongReplicateCount
            return ()
        with contextlib.suppress(ValidationError):
            return (VerificationReceipt.model_validate_json(raw),)
        return ()

    def _refusal(
        self, witnessed: VerificationReceipt, attempt: Attempt, bounty: BountySpec
    ) -> tuple[Verdict, VerificationReceipt | None, str | None] | None:
        """How this receipt ends the check, or None if it is an accepted PASS."""
        if reason := self._witness_problem(witnessed, attempt, bounty):
            return Verdict.ERROR, None, reason
        if witnessed.verdict is not Verdict.PASS:
            return witnessed.verdict, witnessed, witnessed.failure_reason
        if bounty.executes_code and not witnessed.security_acceptance:
            return Verdict.ERROR, witnessed, "sandbox not accepted"
        return None

    def _verify(
        self,
        submission: Submission,
        bounty: BountySpec,
        worker: str,
        deadline: float,
        fenced: threading.Event,
        caller_retries: bool,
    ) -> Submission:
        attempt = self._stored_attempt(submission)
        if attempt is None:
            return self._finalize(
                submission, "running", Verdict.ERROR, None, "unreadable stored attempt"
            )
        problem = bounty.verification_problem
        required = bounty.min_replicates if bounty.timed else 1
        samples: list[VerificationReceipt] = []
        for _ in range(required):
            # Only the pool worker may mutate the ledger. A backend ignoring its
            # timeout cannot hold the slot or publish a late result.
            result: Future[VerificationReceipt] = Future()
            done = threading.Event()

            def invoke(
                target: Future[VerificationReceipt] = result, finished: threading.Event = done
            ) -> None:
                try:
                    target.set_result(self._witness(problem, attempt))
                except Exception as exc:
                    target.set_exception(exc)
                finally:
                    # Before the event: the next replicate uses the same worker ID.
                    with self._calls_lock:
                        self._calls.discard(worker)
                    finished.set()

            # The call cannot end before it is counted, and a failed start is not counted.
            with self._calls_lock:
                threading.Thread(target=invoke, daemon=True).start()
                self._calls.add(worker)
            while not done.is_set():
                if fenced.is_set():
                    return self._reload(submission)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self._finalize(
                        submission,
                        "running",
                        Verdict.ERROR,
                        None,
                        "Witness deadline exceeded",
                        allow_deadline_timeout=True,
                    )
                done.wait(timeout=min(remaining, 0.05))
            if fenced.is_set():
                return self._reload(submission)
            try:
                witnessed = result.result(timeout=0)
                if time.monotonic() >= deadline:
                    raise TimeoutError
            except Exception:
                if fenced.is_set():
                    return self._reload(submission)
                if time.monotonic() >= deadline:
                    return self._finalize(
                        submission,
                        "running",
                        Verdict.ERROR,
                        None,
                        "Witness deadline exceeded",
                        allow_deadline_timeout=True,
                    )
                tries = self.store.note_witness_failure(submission)
                if tries < self._limits.max_witness_attempts:
                    # One step: whoever sees the queued attempt can clear its mark, for good.
                    with self._schedule_lock:
                        if self.store.requeue(submission) and caller_retries:
                            self._sync_failed[submission.submission_id] = tries
                    return self._reload(submission)
                return self._finalize(
                    submission, "running", Verdict.ERROR, None, "the Witness failed repeatedly"
                )
            try:
                witnessed = VerificationReceipt.model_validate(witnessed.model_dump(), strict=True)
            except ValidationError:
                return self._finalize(
                    submission, "running", Verdict.ERROR, None, "invalid Witness receipt"
                )
            if refusal := self._refusal(witnessed, attempt, bounty):
                return self._finalize(submission, "running", *refusal)
            samples.append(witnessed)
            if bounty.timed and (reason := _quorum_problem(samples)):
                return self._finalize(submission, "running", Verdict.ERROR, None, reason)
        if fenced.is_set():
            return self._reload(submission)
        if len(samples) < required:
            return self._finalize(
                submission, "running", Verdict.ERROR, None, "insufficient Witness quorum replicates"
            )
        median = _median(samples, bounty)
        return self._finalize(submission, "running", Verdict.PASS, median, None, samples)

    @staticmethod
    def _witness_problem(
        witnessed: VerificationReceipt, attempt: Attempt, bounty: BountySpec
    ) -> str | None:
        """Why a Witness receipt cannot be trusted for this attempt, or None."""
        metric = witnessed.metric_value
        # Check this first: a non-finite number cannot be hashed.
        if not all(math.isfinite(v) for v in (metric or 0.0, *witnessed.metrics.values())):
            return "the Witness metric cannot be scored"
        if (
            witnessed.attempt_id != attempt.attempt_id
            or witnessed.problem_id != bounty.bounty_id
            or {witnessed.replayed_from_base_sha, attempt.base_sha} != {bounty.problem.base_sha}
            or not is_real_base(bounty.problem.base_sha)
            or witnessed.receipt_id != compute_receipt_id(witnessed)
        ):
            return "the Witness receipt does not match this submission"
        if witnessed.evidence_level > max_evidence_level(
            witnessed.verdict, witnessed.sandbox_kind, witnessed.security_acceptance
        ):
            return "the Witness receipt claims too much evidence"
        # attempt_id is not signed. A proof belongs to the patch and command that it names.
        command = sha256_text(shlex.join(bounty.problem.verifier.command))
        if witnessed.patch_sha256 not in (
            None,
            sha256_text(attempt.patch_diff),
        ) or witnessed.command_sha256 not in (None, command):
            return "the Witness receipt is for another patch or verifier command"
        if not receipt_evidence_supported(witnessed):
            return "the Witness receipt has no valid proof for its evidence level"
        if witnessed.verdict is Verdict.PASS and (metric is None or metric <= 0.0):
            return "the Witness metric cannot be scored"
        return None

    def _finalize(
        self,
        submission: Submission,
        old_state: str,
        verdict: Verdict,
        witnessed: VerificationReceipt | None,
        reason: str | None,
        samples: Sequence[VerificationReceipt] = (),
        *,
        allow_deadline_timeout: bool = False,
    ) -> Submission:
        bounty = self._bounties[submission.bounty_id]
        verified_at = iso_utc(self._clock())
        # A timed result promises only what all of its replicates support.
        samples = samples or (() if witnessed is None else (witnessed,))
        level = min((r.evidence_level for r in samples), default=EvidenceLevel.UNTESTED)
        accepted = bool(samples) and all(r.security_acceptance for r in samples)
        evidence = None
        if witnessed is not None and verdict is Verdict.PASS:
            stored = (
                _WaitingQuorum(quorum_version=1, replicates=tuple(samples))
                if bounty.timed
                else witnessed
            )
            evidence = stored.model_dump_json()

        def build(best: float, eligible: bool) -> McpReceipt:
            metric = witnessed.metric_value if witnessed is not None else None
            delta = (
                compute_marginal_delta(bounty.direction, best, metric)
                if metric is not None
                else 0.0
            )
            scored = (
                eligible
                and metric is not None
                and verdict is Verdict.PASS
                and delta > 0.0
                and (not bounty.executes_code or accepted)
                and (not bounty.timed or delta > best * bounty.noise_floor_ratio)
            )
            return seal_receipt(
                McpReceipt(
                    track="open_arena",
                    receipt_version=1,
                    receipt_id="0" * 64,
                    submission_id=submission.submission_id,
                    bounty_id=submission.bounty_id,
                    lease_id=submission.lease_id,
                    contributor_id=submission.contributor_id,
                    commit_hash=submission.commit_hash,
                    patch_sha256=submission.patch_sha256,
                    verdict=verdict,
                    baseline_metric=best,
                    candidate_metric=metric,
                    marginal_delta=delta if scored else 0.0,
                    log_improvement_score=(
                        log_improvement(bounty.direction, best, metric)
                        if scored and metric is not None
                        else 0.0
                    ),
                    witness_receipt_id=None if witnessed is None else witnessed.receipt_id,
                    sandbox_kind=None if witnessed is None else witnessed.sandbox_kind,
                    security_acceptance=accepted,
                    evidence_level=level,
                    failure_reason=reason,
                    verified_at_utc=verified_at,
                    public_key_hex="0" * 64,
                    signature_b64="",
                ),
                self._key,
            )

        return self.store.finalize(
            submission,
            old_state,
            bounty,
            build,
            evidence,
            self._clock(),
            running_lease_ttl_s=self._limits.running_lease_ttl_s,
            allow_deadline_timeout=allow_deadline_timeout,
        )
