"""Signed-board wiring for the fleet: findings, receipt-backed FAILURE dead ends, reads.

Every fleet episode gets a coordinator slot lease and an ephemeral board slot
bound to the episode's ``(run, node, cohort, agent, vm)`` identity. The run,
cohort, agent and vm ids are the exact values the DVR stream uses. The board
node id equals the DVR node id whenever that id is already a coordinator slug;
otherwise (for example an IP or FQDN with dots) it is an injective slug of it,
and the DVR projection of board posts carries the original DVR node id, so
``BOARD_POST`` and ``VM_LIFECYCLE`` events for one VM always agree.

Before the first prompt the agent receives the board posts its cohort scope can
see. Every returned post has already passed Ed25519 verification against the
run pubkey inside :meth:`BoardStore.read_posts` (there is no unsigned read
path). :meth:`FleetBoard.read_notes` checks the page again at the adapter
boundary, so a replaced or bypassed store layer cannot hand the agent unsigned
or foreign-key posts. A store opened with the wrong key is refused earlier, at
bind time, by the persisted run pubkey.

Verification proves authorship and integrity of each returned post, not
completeness: anyone with write access to the board database can delete posts
(including FAILURE dead ends) and later readers proceed without them. The
board database must therefore stay coordinator-private.

After the Witness verdict:

- ``FINDING`` (agent, unverified): the agent's own hypothesis, posted through
  its slot token so it is rate limited and attributed to that agent. Skipped
  for ``rejected_hostile`` attempts so text that tried to cheat the verifier is
  never rebroadcast.
- ``FAILURE`` (coordinator projection, receipt-backed): a terminal scientific
  dead end, posted only for Witness verdicts ``fail`` / ``rejected_hostile`` /
  ``rejected_vacuous``. Infrastructure outcomes (``error``, ``timeout``,
  worker/LLM errors) are not scientific evidence and are never posted. The
  coordinator signature attests the receipt fields only; the agent hypothesis
  is quoted as untrusted text and omitted entirely for ``rejected_hostile``.

Both are scoped to the fleet cohort's ``board_scope`` so an ``isolated``
control cohort sees neither other agents' findings nor coordinator dead ends.
Rendered notes escape square brackets in bodies, so note text cannot forge the
``- [KIND #seq origin]`` structure the formatter adds.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from swarmlab.contracts import Attempt, Verdict, VerificationReceipt
from swarmlab.contracts.cohort import BoardScope, CohortRole

from .board import (
    BoardError,
    BoardIntegrityError,
    BoardPost,
    BoardStore,
    verify_page,
)
from .coordinator import CoordinatorStateStore, ShardPlacement
from .ed25519 import Ed25519KeyPair

__all__ = [
    "FAILURE_VERDICTS",
    "BoardEpisode",
    "FleetBoard",
    "FleetBoardConfig",
    "board_node_id",
    "board_slug",
    "format_board_notes",
]

FAILURE_VERDICTS = frozenset({Verdict.FAIL, Verdict.REJECTED_HOSTILE, Verdict.REJECTED_VACUOUS})
FINDINGS_CHANNEL = "findings"
FAILURES_CHANNEL = "dead-ends"
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_HYPOTHESIS_CHARS = 400
_REASON_CHARS = 200
_NOTE_CHARS = 280
# Whole-note budget for the rendered list. Stays below the 4000-char bound the
# prompt sanitizer applies, so that bound never cuts a note in the middle.
_NOTES_BUDGET = 3500
_COORDINATOR = "coordinator"

type Sanitizer = Callable[[str, int], str]


def board_slug(text: str, limit: int = 64) -> str:
    """Coordinator slug (``^[a-z0-9][a-z0-9_-]*$``) for run, node, and cohort ids."""
    slug = _SLUG_RE.sub("-", text.lower()).strip("-_") or "x"
    if not slug[0].isalnum():
        slug = "n" + slug
    return slug[:limit]


def board_node_id(node_id: str) -> str:
    """Coordinator node id for a DVR node id: identity when valid, else an injective slug.

    Distinct DVR node ids (``10.0.0.1`` vs ``10-0-0-1``) never share a board node.
    """
    if len(node_id) <= 128 and board_slug(node_id, 128) == node_id:
        return node_id
    digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:12]
    return f"{board_slug(node_id, 115)}-{digest}"


@dataclass(frozen=True)
class FleetBoardConfig:
    """Board database + trusted run key for one fleet cohort.

    ``db_path`` holds both the coordinator lease tables and the signed board.
    ``keypair`` must be stable across restarts of the same run (the board binds
    the first pubkey it sees); tests pass a fixed seed.
    """

    db_path: Path
    keypair: Ed25519KeyPair = field(repr=False)
    cohort_id: str = "fleet"
    board_scope: BoardScope = "shared"
    role: CohortRole = "researcher"
    read_limit: int = 12
    lease_ttl_s: float = 4 * 3600.0
    min_post_interval_seconds: float = 0.0
    max_slots_per_node: int = 64

    def __post_init__(self) -> None:
        if board_slug(self.cohort_id) != self.cohort_id:
            raise ValueError("cohort_id must match ^[a-z0-9][a-z0-9_-]*$")
        if not 1 <= self.read_limit <= 100:
            raise ValueError("read_limit must be in [1, 100]")
        if not self.lease_ttl_s > 0:
            raise ValueError("lease_ttl_s must be positive")
        if not 1 <= self.max_slots_per_node <= 512:
            raise ValueError("max_slots_per_node must be in [1, 512]")


@dataclass
class BoardEpisode:
    """One episode's lease + board slot. ``token`` is never logged or emitted.

    ``node_id`` is the DVR node id; ``board_node_id`` is the coordinator slug
    the lease, slot and signed posts carry (equal when the DVR id is a slug).
    """

    lease_id: str
    agent_id: str
    vm_id: str
    node_id: str
    cohort_id: str
    token: str = field(repr=False)
    board_node_id: str = ""
    posts: list[BoardPost] = field(default_factory=list[BoardPost])


def _escape_structure(text: str) -> str:
    """Make note text unable to forge the ``- [KIND #seq origin]`` prefix."""
    return text.replace("[", "(").replace("]", ")")


def format_board_notes(posts: tuple[BoardPost, ...], sanitize: Sanitizer) -> str:
    """Compact, length-bounded note list; bodies are re-sanitized as untrusted text.

    Each body is sanitized, bounded to ``_NOTE_CHARS`` and stripped of square
    brackets. Whole notes are kept newest first until ``_NOTES_BUDGET`` is
    reached, then rendered in ascending seq order; no note is ever cut.
    """
    kept: list[str] = []
    used = 0
    for post in sorted(posts, key=lambda p: p.seq, reverse=True):
        kind = "FAILURE" if "failure" in post.tags else "FINDING"
        if "milestone" in post.tags:
            kind = "MILESTONE"
        origin = _COORDINATOR if post.agent_id == _COORDINATOR else "agent"
        # Collapse again after sanitizing: the truncation marker adds newlines.
        body = sanitize(" ".join(post.body.split()), _NOTE_CHARS)
        body = _escape_structure(" ".join(body.split()))
        line = f"- [{kind} #{post.seq} {origin}] {body}"
        cost = len(line) + (1 if kept else 0)
        if used + cost > _NOTES_BUDGET:
            break
        kept.append(line)
        used += cost
    kept.reverse()
    return "\n".join(kept)


class FleetBoard:
    """Thread-safe lease + signed-board adapter shared by all fleet worker slots."""

    def __init__(self, config: FleetBoardConfig, run_id: str, sanitize: Sanitizer) -> None:
        # Validate, never normalize: two distinct fleet run ids must never share a board.
        if len(run_id) > 64 or board_slug(run_id) != run_id:
            raise ValueError("board run_id must match ^[a-z0-9][a-z0-9_-]*$ (max 64 chars)")
        self._config = config
        self._sanitize = sanitize
        self.run_id = run_id
        self._lock = threading.Lock()
        self._placed: set[str] = set()
        self._coord = CoordinatorStateStore(config.db_path)
        try:
            self._board = BoardStore(
                config.db_path,
                run_id=self.run_id,
                keypair=config.keypair,
                min_post_interval_seconds=config.min_post_interval_seconds,
            )
        except BaseException:
            self._coord.close()
            raise

    @property
    def store(self) -> BoardStore:
        return self._board

    @property
    def pubkey_hex(self) -> str:
        return self._config.keypair.public_key_hex

    def close(self) -> None:
        self._board.close()
        self._coord.close()

    # -- episode lifecycle -------------------------------------------------

    def _ensure_placement(self, node_id: str) -> None:
        with self._lock:
            if node_id in self._placed:
                return
            self._coord.register_placements(
                [
                    ShardPlacement(
                        run_id=self.run_id,
                        node_id=node_id,
                        cohort_id=self._config.cohort_id,
                        slot_start=0,
                        slot_count=self._config.max_slots_per_node,
                        estimated_ram_gib=1.0,
                        budget_cap_micros=0,
                        cgroup_cpu_weight=100,
                        cgroup_cpu_quota_pct=100,
                    )
                ]
            )
            self._placed.add(node_id)

    def open_episode(
        self, *, lease_id: str, agent_id: str, vm_id: str, node_id: str, slot_index: int
    ) -> BoardEpisode:
        """Lease ``slot_index`` on ``node_id`` and bind a board slot token to it.

        ``lease_id``, ``agent_id`` and ``vm_id`` must be unique per episode
        across restarts of the run (the fleet runner embeds a per-process
        generation in all three).
        """
        node = board_node_id(node_id)
        if slot_index >= self._config.max_slots_per_node:
            raise ValueError("slot_index exceeds max_slots_per_node")
        self._ensure_placement(node)
        self._coord.acquire_lease(
            lease_id=lease_id,
            run_id=self.run_id,
            node_id=node,
            slot_index=slot_index,
            cohort_id=self._config.cohort_id,
            agent_id=agent_id,
            vm_id=vm_id,
            expires_at=datetime.now(UTC) + timedelta(seconds=self._config.lease_ttl_s),
        )
        try:
            token = self._board.register_slot(
                lease_id=lease_id,
                agent_id=agent_id,
                vm_id=vm_id,
                cohort_id=self._config.cohort_id,
                node_id=node,
                board_scope=self._config.board_scope,
                role=self._config.role,
            )
        except BaseException:
            self._coord.release_lease(lease_id, state="failed")
            raise
        return BoardEpisode(
            lease_id=lease_id,
            agent_id=agent_id,
            vm_id=vm_id,
            node_id=node_id,
            cohort_id=self._config.cohort_id,
            token=token,
            board_node_id=node,
        )

    def close_episode(self, episode: BoardEpisode, *, failed: bool = False) -> None:
        revoke_error: Exception | None = None
        try:
            self._board.revoke_slot(episode.token)
        except Exception as exc:
            revoke_error = exc
            raise
        finally:
            try:
                self._coord.release_lease(
                    episode.lease_id, state="failed" if failed else "released"
                )
            except Exception as exc:
                if revoke_error is not None:
                    exc.add_note(f"revoke_slot also failed: {revoke_error!r}")
                raise

    # -- reads -------------------------------------------------------------

    def read_notes(self, episode: BoardEpisode) -> tuple[BoardPost, ...]:
        """Scope-filtered posts for ``episode``, verified against the trusted run key.

        The store verifies every post; the page is checked again here so the
        adapter never trusts the store layer it was handed. Raises
        :class:`BoardIntegrityError` when any post fails verification.
        """
        posts = self._board.read_posts(episode.token, limit=self._config.read_limit)
        if any(post.run_id != self.run_id for post in posts) or not verify_page(
            posts, self.pubkey_hex
        ):
            raise BoardIntegrityError("board page failed verification against trusted key")
        return posts

    def notes_text(self, posts: tuple[BoardPost, ...]) -> str:
        return format_board_notes(posts, self._sanitize)

    # -- writes ------------------------------------------------------------

    def post_finding(self, episode: BoardEpisode, attempt: Attempt) -> BoardPost | None:
        """Agent-attributed, unverified hypothesis note for a submitted attempt."""
        hypothesis = self._sanitize(" ".join(attempt.hypothesis.split()), _HYPOTHESIS_CHARS)
        if not hypothesis.strip():
            return None
        body = f"finding (unverified) attempt {attempt.attempt_id[:16]}: {hypothesis}"
        try:
            post = self._board.post_message(
                episode.token, body, channel=FINDINGS_CHANNEL, tags=("finding",)
            )
        except BoardError:
            return None
        episode.posts.append(post)
        return post

    def post_failure(
        self, episode: BoardEpisode, attempt: Attempt, receipt: VerificationReceipt
    ) -> BoardPost | None:
        """Coordinator-signed, receipt-backed dead end; ``None`` for non-terminal verdicts."""
        if receipt.verdict not in FAILURE_VERDICTS:
            return None
        reason = self._sanitize(" ".join((receipt.failure_reason or "").split()), _REASON_CHARS)
        parts = [
            f"dead end: attempt {attempt.attempt_id[:16]}",
            f"verdict={receipt.verdict.value}",
            f"receipt {receipt.receipt_id[:16]}",
        ]
        if receipt.metric_value is not None:
            parts.append(f"metric={receipt.metric_value}")
        if reason:
            parts.append(f"reason={reason}")
        body = " ".join(parts)
        if receipt.verdict is not Verdict.REJECTED_HOSTILE:
            # The coordinator signs the receipt fields, not the agent's prose: quote it.
            hypothesis = self._sanitize(" ".join(attempt.hypothesis.split()), _HYPOTHESIS_CHARS)
            if hypothesis.strip():
                quoted = hypothesis.replace('"', "'")
                body += f' untrusted_agent_hypothesis="{quoted}"'
        post = self._board.post_coordinator_note(
            body,
            channel=FAILURES_CHANNEL,
            tags=("failure", receipt.verdict.value.replace("_", "-")),
            cohort_id=self._config.cohort_id,
            board_scope=self._config.board_scope,
            node_id=episode.board_node_id or board_node_id(episode.node_id),
        )
        episode.posts.append(post)
        return post
