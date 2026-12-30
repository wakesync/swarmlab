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

Reads stay inside one run by default. ``FleetBoardConfig(cross_run=True)`` lets a
run also read unpinned posts that other runs left in the same database under the
same cohort, board scope and signing key, so one-episode processes can share
memory. Every such process needs the same persistent key: a run that generates
its own key can neither read nor contribute memory. ``isolated`` readers get
nothing in this mode.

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
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from swarmlab.contracts import Attempt, Verdict, VerificationReceipt
from swarmlab.contracts.cohort import BoardScope, CohortRole
from swarmlab.core import cluster_coordinator as core

from .board import (
    DEFAULT_MAX_BODY_CHARS,
    BoardError,
    BoardIntegrityError,
    BoardPost,
    BoardStore,
    BoardValidationError,
    verify_cross_run_page,
    verify_page,
)
from .coordinator import CoordinatorStateStore, ShardPlacement
from .ed25519 import Ed25519KeyPair

__all__ = [
    "BOARD_KIND_FILTERS",
    "FAILURE_VERDICTS",
    "MILESTONES_CHANNEL",
    "BoardEpisode",
    "BoardKindFilter",
    "FleetBoard",
    "FleetBoardConfig",
    "board_node_id",
    "board_slug",
    "build_failure_signature",
    "extract_diff_paths",
    "format_board_notes",
    "format_board_notes_with_posts",
    "summarize_diff_hunks",
]

FAILURE_VERDICTS = frozenset(map(Verdict, core.EVIDENCE_VERDICTS["failure"]))
FINDINGS_CHANNEL = "findings"
FAILURES_CHANNEL = "dead-ends"
MILESTONES_CHANNEL = "milestones"
type BoardKindFilter = Literal["all", "finding", "failure", "frontier"]
BOARD_KIND_FILTERS: tuple[BoardKindFilter, ...] = ("all", "finding", "failure", "frontier")
_KIND_TO_TAG: dict[BoardKindFilter, str | None] = {
    "all": None,
    "finding": "finding",
    "failure": "failure",
    "frontier": "frontier",
}
_MAX_SQLITE_INT = (1 << 63) - 1
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_HYPOTHESIS_CHARS = 400
_MILESTONE_HYPOTHESIS_CHARS = 200
_REASON_CHARS = 200
_NOTE_CHARS = 280
_MILESTONE_NOTE_CHARS = 560
_DIFF_SUMMARY_CHARS = 320
_FAILURE_SIG_CHARS = 96
# Whole-note budget for the rendered list. Stays below the 4000-char bound the
# prompt sanitizer applies, so that bound never cuts a note in the middle.
_NOTES_BUDGET = 3500
_NOTES_BYTE_BUDGET = 4096
_COORDINATOR = "coordinator"
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_DIFF_SUMMARY_RE = re.compile(r'\s*diff_summary="[^"]*"')
_SAFE_DIFF_PATH_RE = re.compile(r"^[A-Za-z0-9._/@+-]+$")
_FAILURE_CATEGORIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("frozen",), "frozen_path"),
    (("outside allowed", "allowed_paths", "disallowed path"), "outside_allowed_paths"),
    (("vacuous", "anti-vacuity", "anti_vacuity", "mutant"), "vacuous_proof"),
    (("hostile", "cheat", "tamper"), "hostile_submission"),
    (("patch", "apply"), "patch_apply"),
    (("syntaxerror", "syntax error"), "syntax_error"),
    (("typeerror", "type error"), "type_error"),
    (("assertionerror", "assertion"), "assertion_error"),
    (("importerror", "modulenotfounderror"), "import_error"),
    (("compile", "build failed"), "compile_error"),
    (("metric", "json"), "metric_parse"),
    (("timeout", "timed out"), "timeout"),
    (("nonzero", "exit code", "exited"), "verifier_nonzero"),
)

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
    the first pubkey it sees); tests pass a fixed seed. ``cross_run`` opts in to
    reading other runs' posts from the same cohort, scope and key.
    """

    db_path: Path
    keypair: Ed25519KeyPair = field(repr=False)
    cohort_id: str = "fleet"
    board_scope: BoardScope = "isolated"
    role: CohortRole = "researcher"
    read_limit: int = 12
    lease_ttl_s: float = 4 * 3600.0
    min_post_interval_seconds: float = 0.0
    max_slots_per_node: int = 64
    cross_run: bool = False

    def __post_init__(self) -> None:
        if type(self.cross_run) is not bool:
            raise ValueError("cross_run must be a bool")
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


def _evidence(kind: str, attempt: Attempt, receipt: VerificationReceipt) -> core.Evidence:
    return core.Evidence(
        kind=kind,
        attempt=(attempt.attempt_id, attempt.problem_id),
        receipt=(receipt.attempt_id, receipt.problem_id),
        verdict=receipt.verdict.value,
    )


def _escape_structure(text: str) -> str:
    """Make note text unable to forge the ``- [KIND #seq origin]`` prefix."""
    return text.replace("[", "(").replace("]", ")")


def _validate_worker_path(path: str) -> str | None:
    """Reject unsupported names without changing repo-relative path identity."""
    if (
        not path
        or len(path) > 80
        or path.startswith("/")
        or not _SAFE_DIFF_PATH_RE.fullmatch(path)
        or any(part in ("", ".", "..", ".git") for part in path.split("/"))
    ):
        return None
    return path


def extract_diff_paths(
    patch_diff: str, changed_paths: Sequence[str] = (), *, max_paths: int = 8
) -> tuple[str, ...]:
    """Use only worker-reported paths, never agent-controlled patch content."""
    found: set[str] = set()
    for raw in changed_paths:
        cleaned = _validate_worker_path(raw)
        if cleaned is not None:
            found.add(cleaned)
    return tuple(sorted(found)[: max(0, max_paths)])


@dataclass
class _DiffFileStats:
    added: int = 0
    removed: int = 0
    hunks: list[str] = field(default_factory=list[str])


def summarize_diff_hunks(
    patch_diff: str,
    sanitize: Sanitizer,
    *,
    allowed_paths: Sequence[str] | None = None,
    max_chars: int = _DIFF_SUMMARY_CHARS,
) -> str:
    """Build a tightly length-bounded, sanitized per-file hunk overview from a diff."""
    if not patch_diff.strip() or max_chars <= 0:
        return ""
    if allowed_paths is not None and not allowed_paths:
        return ""
    file_stats: dict[str, _DiffFileStats] = {}
    current: str | None = None
    in_hunk = False
    for line in patch_diff.split("\n"):
        if line.startswith("diff --git"):
            in_hunk = False
            current = None
            match = _DIFF_GIT_RE.fullmatch(line)
            if match and _validate_worker_path(match.group(1)) is not None:
                target = _validate_worker_path(match.group(2))
                if target is not None and (allowed_paths is None or target in allowed_paths):
                    current = target
            if current is not None and current not in file_stats:
                file_stats[current] = _DiffFileStats()
            continue
        # Only diff --git establishes a file. Header-like hunk lines are edits.
        if line.startswith("@@"):
            in_hunk = True
        if not in_hunk:
            continue
        if current is None or current not in file_stats:
            continue
        stats = file_stats[current]
        if line.startswith("@@"):
            if len(stats.hunks) < 3:
                stats.hunks.append(" ".join(line.split())[:48])
        elif line.startswith("+"):
            stats.added += 1
        elif line.startswith("-"):
            stats.removed += 1
    if not file_stats:
        return ""
    segments: list[str] = []
    for path in sorted(file_stats)[:6]:
        stats = file_stats[path]
        hunk_str = " ".join(stats.hunks)
        if hunk_str:
            segments.append(f"{path} (+{stats.added}/-{stats.removed} {hunk_str})")
        else:
            segments.append(f"{path} (+{stats.added}/-{stats.removed})")
    if len(file_stats) > 6:
        segments.append(f"(+{len(file_stats) - 6} files)")
    raw = "; ".join(segments)
    cleaned = sanitize(" ".join(raw.split()), max_chars)
    cleaned = _escape_structure(" ".join(cleaned.split())).replace('"', "'")
    return cleaned[:max_chars]


def build_failure_signature(
    attempt: Attempt, receipt: VerificationReceipt, sanitize: Sanitizer
) -> str:
    """Build a normalized, sanitized dead-end signature (verdict:category:files).

    Never includes raw agent hypotheses, host paths, or secrets.
    """
    verdict = receipt.verdict.value
    reason_clean = sanitize(" ".join((receipt.failure_reason or "").split()), _REASON_CHARS)
    reason_lower = reason_clean.lower()
    category = ""
    for keywords, label in _FAILURE_CATEGORIES:
        if any(kw in reason_lower for kw in keywords):
            # "patch" + "apply" requires patch context so normal words do not collide.
            if label == "patch_apply" and not (
                "patch" in reason_lower
                and any(w in reason_lower for w in ("apply", "fail", "reject"))
            ):
                continue
            category = label
            break
    if not category:
        tokens = [
            tok
            for tok in re.findall(r"[a-z][a-z0-9_-]{1,20}", reason_lower)
            if tok not in ("redacted", "home_path", "private_ip", "api_key", "error", "the", "and")
        ]
        category = "_".join(tokens[:4]) if tokens else "unknown"
    paths = extract_diff_paths(attempt.patch_diff, attempt.changed_paths, max_paths=4)
    files_part = ",".join(paths) if paths else "none"
    sig = f"{verdict}:{category}:{files_part}"
    sig = sanitize(" ".join(sig.split()), _FAILURE_SIG_CHARS)
    sig = _escape_structure(sig).replace('"', "").replace(" ", "_")
    return sig[:_FAILURE_SIG_CHARS]


def _clamp_board_body(body: str) -> str:
    if len(body) <= DEFAULT_MAX_BODY_CHARS:
        return body
    return body[: DEFAULT_MAX_BODY_CHARS - 3].rstrip() + "..."


def format_board_notes_with_posts(
    posts: tuple[BoardPost, ...],
    sanitize: Sanitizer,
    *,
    strip_diff_summary: bool = False,
    oldest_first: bool = False,
    max_chars: int = _NOTES_BUDGET,
    max_bytes: int = _NOTES_BYTE_BUDGET,
) -> tuple[str, tuple[BoardPost, ...]]:
    """Render whole notes newest-first by default or as a cursor prefix within char/byte caps, returning rendered text + kept posts."""
    kept_lines: list[str] = []
    kept_posts: list[BoardPost] = []
    used_chars = 0
    used_bytes = 0
    for post in sorted(posts, key=lambda p: p.seq, reverse=not oldest_first):
        kind = "FAILURE" if "failure" in post.tags else "FINDING"
        if "milestone" in post.tags:
            kind = "MILESTONE"
        origin = _COORDINATOR if post.agent_id == _COORDINATOR else "agent"
        raw_body = _DIFF_SUMMARY_RE.sub("", post.body) if strip_diff_summary else post.body
        note_limit = _MILESTONE_NOTE_CHARS if "milestone" in post.tags else _NOTE_CHARS
        # Sanitize before collapsing whitespace so line-start prompt labels
        # (\nSYSTEM:, \nASSISTANT:) are neutralized first, then collapse again
        # because the truncation marker adds newlines.
        body = " ".join(sanitize(raw_body, note_limit).split())
        body = _escape_structure(body)
        line = f"- [{kind} #{post.seq} {origin}] {body}"
        sep = 1 if kept_lines else 0
        char_cost = len(line) + sep
        byte_cost = len(line.encode("utf-8")) + sep
        if used_chars + char_cost > max_chars or used_bytes + byte_cost > max_bytes:
            break
        kept_lines.append(line)
        kept_posts.append(post)
        used_chars += char_cost
        used_bytes += byte_cost
    if not oldest_first:
        kept_lines.reverse()
        kept_posts.reverse()
    return "\n".join(kept_lines), tuple(kept_posts)


def format_board_notes(posts: tuple[BoardPost, ...], sanitize: Sanitizer) -> str:
    """Compact, length-bounded note list; bodies are re-sanitized as untrusted text.

    Each body is sanitized, bounded to ``_NOTE_CHARS`` (or ``_MILESTONE_NOTE_CHARS``
    for milestones) and stripped of square brackets. Whole notes are kept newest
    first until ``_NOTES_BUDGET`` is reached, then rendered in ascending seq order;
    no note is ever cut.
    """
    return format_board_notes_with_posts(posts, sanitize)[0]


class FleetBoard:
    """Thread-safe lease + signed-board adapter shared by all fleet worker slots."""

    def __init__(
        self,
        config: FleetBoardConfig,
        run_id: str,
        sanitize: Sanitizer,
        *,
        epoch: int | None = None,
    ) -> None:
        # Validate, never normalize: two distinct fleet run ids must never share a board.
        if len(run_id) > 64 or board_slug(run_id) != run_id:
            raise ValueError("board run_id must match ^[a-z0-9][a-z0-9_-]*$ (max 64 chars)")
        self._config = config
        self._sanitize = sanitize
        self.run_id = run_id
        self._lock = threading.Lock()
        self._placed: set[str] = set()
        self._coord = CoordinatorStateStore(config.db_path, run_id=self.run_id, epoch=epoch)
        try:
            self._board = BoardStore(
                config.db_path,
                run_id=self.run_id,
                keypair=config.keypair,
                min_post_interval_seconds=config.min_post_interval_seconds,
                epoch=self._coord.epoch,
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

    def _memory_cohort(self) -> str | None:
        return self._config.cohort_id if self._config.cross_run else None

    def _verify_read(self, posts: tuple[BoardPost, ...]) -> None:
        """Re-check a store page at the adapter boundary; raise on any untrusted post."""
        cohort = self._memory_cohort()
        if cohort is None:
            valid = all(post.run_id == self.run_id for post in posts) and verify_page(
                posts, self.pubkey_hex
            )
        else:
            scope = self._config.board_scope
            valid = all(
                post.run_id == self.run_id or post.board_scope == scope for post in posts
            ) and verify_cross_run_page(
                posts, self.pubkey_hex, run_id=self.run_id, cohort_id=cohort
            )
        if not valid:
            raise BoardIntegrityError("board page failed verification against trusted key")

    def read_notes(self, episode: BoardEpisode) -> tuple[BoardPost, ...]:
        """Scope-filtered posts for ``episode``, verified against the trusted run key.

        The store verifies every post; the page is checked again here so the
        adapter never trusts the store layer it was handed. Raises
        :class:`BoardIntegrityError` when any post fails verification.
        """
        if self._config.cross_run and self._config.board_scope == "isolated":
            return ()
        posts = self._board.read_posts(
            episode.token,
            limit=self._config.read_limit,
            cross_run=self._config.cross_run,
            cohort_id=self._memory_cohort(),
        )
        self._verify_read(posts)
        return posts

    def read_notes_since(
        self,
        episode: BoardEpisode,
        after_seq: int = 0,
        kind: BoardKindFilter = "all",
        *,
        limit: int | None = None,
    ) -> tuple[BoardPost, ...]:
        """Scope-filtered posts with ``seq > after_seq``, verified against the trusted key.

        Preserves strict fail-closed verification against ``self.pubkey_hex`` and
        ``self.run_id`` (or the cohort, for other runs' posts under ``cross_run``).
        For ``isolated`` scope, returns ``()`` (zero peer posts).
        """
        if type(after_seq) is not int or not 0 <= after_seq <= _MAX_SQLITE_INT:
            raise BoardValidationError(f"after_seq must be an int in [0, {_MAX_SQLITE_INT}]")
        if kind not in _KIND_TO_TAG:
            raise BoardValidationError(
                f"invalid kind filter: {kind!r}; expected one of {', '.join(_KIND_TO_TAG)}"
            )
        if self._config.board_scope == "isolated":
            return ()
        effective_limit = self._config.read_limit if limit is None else limit
        tag = _KIND_TO_TAG[kind]
        posts = self._board.read_posts(
            episode.token,
            tag=tag,
            since_seq=after_seq,
            limit=effective_limit,
            cross_run=self._config.cross_run,
            cohort_id=self._memory_cohort(),
        )
        self._verify_read(posts)
        if any(post.seq <= after_seq for post in posts):
            raise BoardIntegrityError("board store returned post at or before cursor")
        if tag is not None and any(tag not in post.tags for post in posts):
            raise BoardIntegrityError("board store returned post outside requested kind filter")
        return posts

    def render_notes(
        self,
        posts: tuple[BoardPost, ...],
        *,
        strip_diff_summary: bool = False,
        oldest_first: bool = False,
    ) -> tuple[str, tuple[BoardPost, ...]]:
        """Render verified posts within the char/byte cap and return the kept posts."""
        return format_board_notes_with_posts(
            posts, self._sanitize, strip_diff_summary=strip_diff_summary, oldest_first=oldest_first
        )

    def notes_text(self, posts: tuple[BoardPost, ...]) -> str:
        return format_board_notes(posts, self._sanitize)

    # -- writes ------------------------------------------------------------

    def post_finding(self, episode: BoardEpisode, attempt: Attempt) -> BoardPost | None:
        """Agent-attributed, unverified hypothesis note for a submitted attempt."""
        hypothesis = " ".join(self._sanitize(attempt.hypothesis, _HYPOTHESIS_CHARS).split())
        if not hypothesis.strip():
            return None
        body = _clamp_board_body(
            f"finding (unverified) attempt {attempt.attempt_id[:16]}: {hypothesis}"
        )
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
        """Coordinator-signed, receipt-backed dead end.

        ``None`` for non-terminal verdicts and for a receipt of another attempt or problem.
        Raises :class:`BoardError` when the episode's slot is stale or the same dead end
        was already posted within the duplicate window.
        """
        evidence = _evidence("failure", attempt, receipt)
        if not core.evidence_matches(evidence):
            return None
        signature = build_failure_signature(attempt, receipt, self._sanitize)
        reason = self._sanitize(" ".join((receipt.failure_reason or "").split()), _REASON_CHARS)
        parts = [
            f"dead end: attempt {attempt.attempt_id[:16]}",
            f"verdict={receipt.verdict.value}",
            f"failure_signature={signature}",
            f"receipt {receipt.receipt_id[:16]}",
        ]
        if receipt.metric_value is not None:
            parts.append(f"metric={receipt.metric_value}")
        if reason:
            parts.append(f"reason={reason}")
        body = " ".join(parts)
        if receipt.verdict is not Verdict.REJECTED_HOSTILE:
            # The coordinator signs the receipt fields, not the agent's prose: quote it.
            hypothesis = " ".join(self._sanitize(attempt.hypothesis, _HYPOTHESIS_CHARS).split())
            if hypothesis.strip():
                quoted = hypothesis.replace('"', "'")
                body += f' untrusted_agent_hypothesis="{quoted}"'
        body = _clamp_board_body(body)
        post = self._board.post_receipt_note(
            episode.token,
            body,
            evidence=evidence,
            channel=FAILURES_CHANNEL,
            tags=("failure", receipt.verdict.value.replace("_", "-")),
        )
        episode.posts.append(post)
        return post

    def post_frontier_improvement(
        self,
        episode: BoardEpisode,
        attempt: Attempt,
        receipt: VerificationReceipt,
        *,
        prev_best_metric: float | None = None,
        replicate_median: float | None = None,
        include_diff_summary: bool = False,
    ) -> BoardPost | None:
        """Coordinator-signed frontier milestone digest for a verified improvement.

        Records verified ``attempt_id``, ``receipt_id``, ``metric_value``, delta vs
        ``prev_best_metric``, and deterministic touched file paths. Includes a tightly
        bounded sanitized diff summary and quoted untrusted hypothesis ONLY when
        ``include_diff_summary=True`` and the board scope is not ``isolated``.
        Mismatched receipts, stale slots and repeats are handled as in :meth:`post_failure`.
        """
        evidence = _evidence("frontier", attempt, receipt)
        if (
            not core.evidence_matches(evidence)
            or receipt.metric_value is None
            or not math.isfinite(receipt.metric_value)
        ):
            return None
        metric = receipt.metric_value if replicate_median is None else replicate_median
        if not math.isfinite(metric):
            return None
        parts = [
            f"frontier milestone: attempt {attempt.attempt_id[:16]}",
            f"receipt {receipt.receipt_id[:16]}",
            f"metric={metric:g}",
        ]
        if prev_best_metric is not None and math.isfinite(prev_best_metric):
            delta = metric - prev_best_metric
            parts.append(f"raw_delta={delta:+g}")
            parts.append(f"prev_best={prev_best_metric:g}")
        else:
            parts.append("prev_best=none")
        paths = extract_diff_paths(attempt.patch_diff, attempt.changed_paths, max_paths=8)
        body = " ".join(parts)
        truncated = False
        files = ""
        for path in paths:
            candidate = f"{files},{path}" if files else path
            if len(candidate) > 120:
                truncated = True
                break
            files = candidate
        if files:
            body += f" files={files}"
        if include_diff_summary and self._config.board_scope != "isolated":
            summary = summarize_diff_hunks(
                attempt.patch_diff, self._sanitize, allowed_paths=paths, max_chars=4096
            )
            hypothesis = " ".join(self._sanitize(attempt.hypothesis, 4096).split())
            quoted = _escape_structure(hypothesis).replace('"', "'")
            for label, value, cap in (
                ("diff_summary", summary, 125),
                ("untrusted_agent_hypothesis", quoted, _MILESTONE_HYPOTHESIS_CHARS),
            ):
                if value:
                    available = min(cap, _MILESTONE_NOTE_CHARS - len(body) - len(label) - 8)
                    truncated |= len(value) > available
                    if available > 0:
                        body += f' {label}="{value[:available]}"'
        if truncated:
            body += " ..."
        post = self._board.post_receipt_note(
            episode.token,
            body,
            evidence=evidence,
            channel=MILESTONES_CHANNEL,
            tags=("milestone", "frontier"),
        )
        episode.posts.append(post)
        return post
