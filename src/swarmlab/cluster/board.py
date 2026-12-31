"""Run-scoped SQLite WAL signed agent message board and slot registry.

Reads stay inside one ``run_id`` unless a caller opts in with ``cross_run=True``
and its own ``cohort_id``. The signed payload of every post already binds its
cohort, so cross-run reads need no schema or signature change.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import math
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Generator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.contracts.board import (
    BoardAuthError,
    BoardError,
    BoardIntegrityError,
    BoardRateLimitError,
    BoardValidationError,
    RunnerReplacedError,
)
from swarmlab.contracts.cohort import BoardScope, CohortRole
from swarmlab.contracts.models import Verdict
from swarmlab.contracts.sqlite_cleanup import TransactionGuard
from swarmlab.core import cluster_coordinator as core

from .coordinator import RUNNER_EPOCHS, require_runner, runner_row
from .ed25519 import Ed25519KeyPair, generate_keypair, verify

_BOARD_POST_DOMAIN = "swarmlab:board-post:v2"
_GENESIS = "0" * 64
_CHANNEL_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
MAX_BOARD_READ_LIMIT = 100
DEFAULT_MAX_BODY_CHARS = 1200
DEFAULT_MIN_POST_INTERVAL_SECONDS = 15.0
DEFAULT_DUPLICATE_WINDOW_SECONDS = 300.0
_MAX_TAGS_PER_POST = 16
_MAX_SQLITE_INT = (1 << 63) - 1


_KNOWN_VERDICTS: frozenset[str] = frozenset(verdict.value for verdict in Verdict)


def _require_evidence(evidence: object) -> None:
    """Raise unless ``evidence`` is a complete ``core.Evidence``, whatever the caller typed."""

    def named(value: object) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def identity(value: object) -> bool:
        if not isinstance(value, tuple):
            return False
        parts = cast(tuple[object, ...], value)
        return len(parts) == 2 and all(named(part) for part in parts)

    if (
        not isinstance(evidence, core.Evidence)
        or not (named(evidence.kind) and named(evidence.verdict))
        or evidence.kind not in core.EVIDENCE_VERDICTS
        or evidence.verdict not in _KNOWN_VERDICTS
        or not (identity(evidence.attempt) and identity(evidence.receipt))
    ):
        raise BoardValidationError("receipt note requires complete receipt evidence")


class SlotIdentity(BaseModel):
    """Server-bound agent identity associated with an ephemeral slot token."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=64)
    agent_id: str = Field(min_length=1, max_length=128)
    vm_id: str = Field(min_length=1, max_length=128)
    cohort_id: str = Field(min_length=1, max_length=64)
    node_id: str = Field(min_length=1, max_length=128)
    board_scope: BoardScope
    role: CohortRole


class BoardPost(BaseModel):
    """Coordinator-signed message board entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int = Field(strict=True, ge=1)
    prev_post_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=64)
    created_at: str = Field(min_length=1, max_length=64)
    agent_id: str = Field(min_length=1, max_length=128)
    vm_id: str = Field(min_length=1, max_length=128)
    cohort_id: str = Field(min_length=1, max_length=64)
    node_id: str = Field(min_length=1, max_length=128)
    role: CohortRole
    board_scope: BoardScope
    channel: str = Field(min_length=1, max_length=64)
    tags: tuple[str, ...] = ()
    body: str = Field(min_length=1, max_length=DEFAULT_MAX_BODY_CHARS)
    pinned: bool = False
    sig_hex: str = Field(min_length=128, max_length=128)
    pubkey_hex: str = Field(min_length=64, max_length=64)


def _ensure_utf8_text(text: str, field_name: str) -> str:
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise BoardValidationError(f"{field_name} contains invalid UTF-8 characters") from exc
    return text


def _token_digest(raw_token: str) -> str:
    return hashlib.sha256(_ensure_utf8_text(raw_token, "token").encode("utf-8")).hexdigest()


def _normalize_body(body: str) -> str:
    return " ".join(body.split()).lower()


def _canonical_post_bytes(
    *,
    seq: int,
    prev_post_sha256: str,
    run_id: str,
    created_at: str,
    agent_id: str,
    vm_id: str,
    cohort_id: str,
    node_id: str,
    role: CohortRole,
    board_scope: BoardScope,
    channel: str,
    tags: Sequence[str],
    body: str,
    pinned: bool,
) -> bytes:
    payload: dict[str, object] = {
        "domain": _BOARD_POST_DOMAIN,
        "prev_post_sha256": prev_post_sha256,
        "seq": seq,
        "run_id": run_id,
        "created_at": created_at,
        "agent_id": agent_id,
        "vm_id": vm_id,
        "cohort_id": cohort_id,
        "node_id": node_id,
        "role": role,
        "board_scope": board_scope,
        "channel": channel,
        "tags": list(tags),
        "body": body,
        "pinned": pinned,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def verify_post(post: BoardPost, pubkey_hex: str) -> bool:
    """Verify a single BoardPost Ed25519 signature against pubkey_hex fail-closed."""
    try:
        expected_pub = bytes.fromhex(pubkey_hex)
        post_pub = bytes.fromhex(post.pubkey_hex)
        sig = bytes.fromhex(post.sig_hex)
    except ValueError:
        return False
    if len(expected_pub) != 32 or not hmac.compare_digest(post_pub, expected_pub):
        return False
    message = _canonical_post_bytes(
        seq=post.seq,
        prev_post_sha256=post.prev_post_sha256,
        run_id=post.run_id,
        created_at=post.created_at,
        agent_id=post.agent_id,
        vm_id=post.vm_id,
        cohort_id=post.cohort_id,
        node_id=post.node_id,
        role=post.role,
        board_scope=post.board_scope,
        channel=post.channel,
        tags=post.tags,
        body=post.body,
        pinned=post.pinned,
    )
    return verify(expected_pub, message, sig)


def verify_page(posts: Sequence[BoardPost], pubkey_hex: str) -> bool:
    """Verify ordered individual signatures; a filtered page does not prove completeness."""
    if not posts:
        return True
    prev_seq = 0
    expected_run_id = posts[0].run_id
    for post in posts:
        if post.seq <= prev_seq:
            return False
        if post.run_id != expected_run_id:
            return False
        if not verify_post(post, pubkey_hex):
            return False
        prev_seq = post.seq
    return True


def verify_cross_run_page(
    posts: Sequence[BoardPost], pubkey_hex: str, *, run_id: str, cohort_id: str
) -> bool:
    """Verify an ordered page of ``run_id`` posts plus other runs' posts from ``cohort_id``.

    Every post must carry a valid signature by ``pubkey_hex``. A post from another run
    must also be an unpinned post of the same signed cohort. Like :func:`verify_page`,
    this does not prove completeness.
    """
    prev_seq = 0
    for post in posts:
        if post.seq <= prev_seq:
            return False
        if post.run_id != run_id and (post.cohort_id != cohort_id or post.pinned):
            return False
        if not verify_post(post, pubkey_hex):
            return False
        prev_seq = post.seq
    return True


class BoardCheckpoint(BaseModel):
    """Run head to retain via a trusted channel, independently of the history being checked."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    run_id: str
    post_count: int = Field(ge=0)
    head_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def post_digest(post: BoardPost) -> str:
    """Canonical SHA-256 hex digest of a signed BoardPost envelope (content + signature)."""
    envelope = json.dumps(post.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(envelope.encode("ascii")).hexdigest()


_post_digest = post_digest


def verify_chain(posts: Sequence[BoardPost], pubkey_hex: str, checkpoint: BoardCheckpoint) -> bool:
    """Verify complete history against a trusted checkpoint, not a tip supplied by a peer."""
    if len(posts) != checkpoint.post_count or not verify_page(posts, pubkey_hex):
        return False
    digest = _GENESIS
    for post in posts:
        if post.run_id != checkpoint.run_id or post.prev_post_sha256 != digest:
            return False
        digest = _post_digest(post)
    return digest == checkpoint.head_sha256


class BoardStore:
    """Signed board in the coordinator's lease database, with one writer owner per run.

    spectator_token grants operator-only raw all-cohort access, not a public spectator feed.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        run_id: str,
        keypair: Ed25519KeyPair | None = None,
        min_post_interval_seconds: float = DEFAULT_MIN_POST_INTERVAL_SECONDS,
        max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
        duplicate_window_seconds: float = DEFAULT_DUPLICATE_WINDOW_SECONDS,
        clock: Callable[[], float] | None = None,
        utc_now: Callable[[], datetime] | None = None,
        spectator_token: str | None = None,
        epoch: int | None = None,
    ) -> None:
        _ensure_utf8_text(run_id, "run_id")
        if not run_id.strip() or len(run_id) > 64:
            raise BoardValidationError("run_id must be 1..64 non-blank characters")
        if isinstance(min_post_interval_seconds, bool) or not (
            math.isfinite(min_post_interval_seconds) and min_post_interval_seconds >= 0.0
        ):
            raise BoardValidationError("min_post_interval_seconds must be finite and >= 0")
        if type(max_body_chars) is not int or not 1 <= max_body_chars <= DEFAULT_MAX_BODY_CHARS:
            raise BoardValidationError(f"max_body_chars must be in [1, {DEFAULT_MAX_BODY_CHARS}]")
        if isinstance(duplicate_window_seconds, bool) or not (
            math.isfinite(duplicate_window_seconds) and duplicate_window_seconds >= 0.0
        ):
            raise BoardValidationError("duplicate_window_seconds must be finite and >= 0")

        self.run_id = run_id
        self._keypair = keypair if keypair is not None else generate_keypair()
        self._min_post_interval_seconds = min_post_interval_seconds
        self._max_body_chars = max_body_chars
        self._duplicate_window_seconds = duplicate_window_seconds
        self._clock = clock if clock is not None else time.time
        self._utc_now = utc_now if utc_now is not None else (lambda: datetime.now(UTC))
        self._spectator_digest: str | None = None
        if spectator_token is not None:
            cleaned = spectator_token.strip()
            if not cleaned:
                raise BoardValidationError("spectator_token cannot be blank")
            self._spectator_digest = _token_digest(cleaned)

        self._epoch = epoch
        self._db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._transactions = TransactionGuard()
        self._conn = sqlite3.connect(
            str(db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema_and_bind_key()

    @property
    def pubkey_hex(self) -> str:
        return self._keypair.public_key_hex

    @contextlib.contextmanager
    def _transaction(self, *, write: bool = True, opening: bool = False) -> Generator[None]:
        with self._lock:
            self._transactions.check_idle(self._conn)
            try:
                self._conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if opening:
                    self._conn.execute(RUNNER_EPOCHS)
                    if self._epoch is None:
                        self._epoch = runner_row(self._conn, self.run_id)[0]
                if write:
                    require_runner(self._conn, self.run_id, self._epoch)
                yield
                self._conn.execute("COMMIT")
            except BaseException as cause:
                self._transactions.undo(self._conn, cause)
                raise

    _write_tx = _transaction

    def _init_schema_and_bind_key(self) -> None:
        with self._write_tx(opening=True):
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS board_meta ("
                "run_id TEXT PRIMARY KEY, pubkey_hex TEXT NOT NULL, post_count INTEGER NOT NULL "
                f"DEFAULT 0, head_sha256 TEXT NOT NULL DEFAULT '{_GENESIS}')"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS slots ("
                "token_sha256 TEXT PRIMARY KEY, run_id TEXT NOT NULL, agent_id TEXT NOT NULL, "
                "vm_id TEXT NOT NULL, cohort_id TEXT NOT NULL, node_id TEXT NOT NULL, "
                "board_scope TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL, "
                "lease_id TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0)"
            )
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_slots_active_agent "
                "ON slots(run_id, agent_id) WHERE revoked = 0"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS posts ("
                "seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, "
                "created_at TEXT NOT NULL, event_ts REAL NOT NULL, agent_id TEXT NOT NULL, "
                "vm_id TEXT NOT NULL, cohort_id TEXT NOT NULL, node_id TEXT NOT NULL, "
                "role TEXT NOT NULL, board_scope TEXT NOT NULL, channel TEXT NOT NULL, "
                "tags_json TEXT NOT NULL, body TEXT NOT NULL, body_norm_sha256 TEXT NOT NULL, "
                "prev_post_sha256 TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0, "
                "sig_hex TEXT NOT NULL, pubkey_hex TEXT NOT NULL)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS post_tags ("
                "seq INTEGER NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (seq, tag))"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_post_tags_tag_seq ON post_tags(tag, seq)"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_posts_run_seq ON posts(run_id, seq)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_posts_agent_time ON posts(run_id, agent_id, event_ts)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_posts_agent_dup "
                "ON posts(run_id, agent_id, body_norm_sha256, event_ts)"
            )
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(board_meta)")}
            if "head_sha256" not in columns:
                raise BoardValidationError(
                    "legacy unsigned-link history: archive it and start a fresh run"
                )
            lease_schema = {
                row["name"]: row["type"]
                for row in self._conn.execute("PRAGMA table_info(slot_leases)")
            }
            if lease_schema.get("expires_at") != "REAL":
                raise BoardValidationError(
                    "initialize the coordinator first, using the same database"
                )
            meta_row = self._conn.execute(
                "SELECT pubkey_hex FROM board_meta WHERE run_id = ?",
                (self.run_id,),
            ).fetchone()
            if meta_row is None:
                self._conn.execute(
                    "INSERT INTO board_meta (run_id, pubkey_hex) VALUES (?, ?)",
                    (self.run_id, self._keypair.public_key_hex),
                )
            else:
                stored_pub = str(meta_row["pubkey_hex"])
                if not hmac.compare_digest(stored_pub, self._keypair.public_key_hex):
                    raise BoardValidationError("board keypair does not match persisted run pubkey")
            # Reopening a run's board revokes every token issued before it, and no peer's.
            before = core.State(self._clock(), tokens=self._load_tokens("revoked = 0"))
            self._store_revocations(before, core.transition(before, core.Reopen(self.run_id)).state)

    # -- reducer state: load the rows an event can touch, persist only the difference

    def _load_tokens(self, where: str, params: Sequence[object] = ()) -> tuple[core.Token, ...]:
        rows = self._conn.execute(
            f"SELECT token_sha256, lease_id, run_id, agent_id, revoked FROM slots WHERE {where}",
            tuple(params),
        ).fetchall()
        return tuple(
            core.Token(
                token_id=str(row["token_sha256"]),
                lease_id=str(row["lease_id"]),
                run=str(row["run_id"]),
                agent=str(row["agent_id"]),
                revoked=bool(row["revoked"]),
            )
            for row in rows
        )

    def _load_leases(self, lease_ids: Sequence[str]) -> tuple[core.Lease, ...]:
        found: list[core.Lease] = []
        for lease_id in dict.fromkeys(lease_ids):
            row = self._conn.execute(
                "SELECT * FROM slot_leases WHERE lease_id = ?", (lease_id,)
            ).fetchone()
            if row is not None:
                found.append(
                    core.Lease(
                        lease_id=lease_id,
                        who=core.Identity(
                            run=str(row["run_id"]),
                            node=str(row["node_id"]),
                            cohort=str(row["cohort_id"]),
                            agent=str(row["agent_id"]),
                            vm=str(row["vm_id"]),
                        ),
                        slot=int(row["slot_index"]),
                        acquired=float(row["acquired_at"]),
                        expires=float(row["expires_at"]),
                        state=str(row["state"]),
                    )
                )
        return tuple(found)

    def _store_revocations(self, before: core.State, after: core.State) -> None:
        # Indexed once: a reopen can revoke every token of the run under the write lock.
        latest = {token.token_id: token for token in after.tokens}
        for token in before.tokens:
            current = latest.get(token.token_id)
            if current is not None and current.revoked and not token.revoked:
                self._conn.execute(
                    "UPDATE slots SET revoked = 1 WHERE token_sha256 = ?", (token.token_id,)
                )

    def _load_board(self, author: str, digest: str) -> core.Board:
        """Chain length plus the author's latest post and latest post with this digest.

        Those two rows decide the interval and duplicate checks for any history.
        """
        rows = self._conn.execute(
            "SELECT * FROM (SELECT seq, body_norm_sha256, event_ts FROM posts "
            "WHERE run_id = ? AND agent_id = ? AND pinned = 0 AND body_norm_sha256 = ? "
            "ORDER BY event_ts DESC LIMIT 1) "
            "UNION SELECT * FROM (SELECT seq, body_norm_sha256, event_ts FROM posts "
            "WHERE run_id = ? AND agent_id = ? AND pinned = 0 ORDER BY seq DESC LIMIT 1) "
            "ORDER BY seq",
            (self.run_id, author, digest, self.run_id, author),
        ).fetchall()
        return core.Board(
            self.run_id,
            count=self.checkpoint().post_count,
            posts=tuple(
                core.Post(author, str(row["body_norm_sha256"]), float(row["event_ts"]))
                for row in rows
            ),
        )

    def checkpoint(self) -> BoardCheckpoint:
        """Capture from coordinator state, never infer a checkpoint from a candidate page."""
        with self._lock:
            row = self._conn.execute(
                "SELECT run_id,post_count,head_sha256 FROM board_meta WHERE run_id=?",
                (self.run_id,),
            ).fetchone()
        return BoardCheckpoint.model_validate(dict(row))

    def close(self) -> None:
        with self._lock:
            self._transactions.close(self._conn)

    def __enter__(self) -> BoardStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def register_slot(
        self,
        *,
        lease_id: str,
        agent_id: str,
        vm_id: str,
        cohort_id: str,
        node_id: str,
        board_scope: BoardScope,
        role: CohortRole,
        slot_token: str | None = None,
    ) -> str:
        """Register an ephemeral VM slot token bound to a unique active agent_id in this run."""
        if agent_id == "coordinator" or vm_id == "coordinator":
            # Reserved for coordinator-signed posts; no slot may ever author as it.
            raise BoardValidationError("agent_id and vm_id 'coordinator' are reserved")
        try:
            identity = SlotIdentity(
                run_id=self.run_id,
                agent_id=_ensure_utf8_text(agent_id, "agent_id"),
                vm_id=_ensure_utf8_text(vm_id, "vm_id"),
                cohort_id=_ensure_utf8_text(cohort_id, "cohort_id"),
                node_id=_ensure_utf8_text(node_id, "node_id"),
                board_scope=board_scope,
                role=role,
            )
        except ValidationError as exc:
            raise BoardValidationError(f"invalid slot identity: {exc}") from exc
        if slot_token is None:
            raw_token = f"swarmlab-board-{secrets.token_urlsafe(24)}"
        else:
            raw_token = slot_token.strip()
            if not raw_token or raw_token != slot_token:
                raise BoardValidationError("slot_token cannot be empty or have outer whitespace")
        digest = _token_digest(raw_token)
        if self._spectator_digest is not None and hmac.compare_digest(
            digest, self._spectator_digest
        ):
            raise BoardValidationError("slot_token cannot match spectator_token")
        now_iso = self._utc_now().astimezone(UTC).isoformat().replace("+00:00", "Z")
        try:
            with self._write_tx():
                tokens = self._load_tokens(
                    "(run_id = ? AND agent_id = ? AND revoked = 0) OR token_sha256 = ?",
                    (self.run_id, agent_id, digest),
                )
                before = core.State(
                    self._clock(),
                    leases=self._load_leases([lease_id, *(t.lease_id for t in tokens)]),
                    tokens=tokens,
                )
                who = core.Identity(self.run_id, node_id, cohort_id, agent_id, vm_id)
                decision = core.transition(before, core.Bind(digest, lease_id, who))
                if decision.outcome == "no_lease":
                    raise BoardValidationError("slot identity requires a matching active lease")
                if not decision.accepted:
                    raise BoardValidationError(
                        "slot_token or active agent_id is already registered in this run"
                    )
                self._store_revocations(before, decision.state)
                self._conn.execute(
                    "INSERT INTO slots (token_sha256, run_id, agent_id, vm_id, cohort_id, "
                    "node_id, board_scope, role, created_at, lease_id, revoked) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                    (
                        digest,
                        identity.run_id,
                        identity.agent_id,
                        identity.vm_id,
                        identity.cohort_id,
                        identity.node_id,
                        identity.board_scope,
                        identity.role,
                        now_iso,
                        lease_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise BoardValidationError(
                "slot_token or active agent_id is already registered in this run"
            ) from exc
        return raw_token

    def revoke_slot(self, slot_token: str) -> bool:
        """Revoke an active slot token immediately so it can no longer post or read."""
        if not slot_token or not slot_token.strip():
            return False
        digest = _token_digest(slot_token.strip())
        return self._revoke("token_sha256 = ?", digest, core.Revoke(self.run_id, token_id=digest))

    def revoke_agent(self, agent_id: str) -> bool:
        """Revoke all active slot tokens for an agent_id in this run."""
        return self._revoke("agent_id = ?", agent_id, core.Revoke(self.run_id, agent=agent_id))

    def _revoke(self, where: str, key: str, event: core.Revoke) -> bool:
        with contextlib.suppress(RunnerReplacedError), self._write_tx():
            before = core.State(self._clock(), tokens=self._load_tokens(where, (key,)))
            decision = core.transition(before, event)
            self._store_revocations(before, decision.state)
            return decision.accepted
        return False

    def resolve_slot(self, slot_token: str) -> SlotIdentity | None:
        """Resolve an active ephemeral slot token to its server-bound SlotIdentity."""
        if not slot_token or not slot_token.strip():
            return None
        try:
            digest = _token_digest(slot_token.strip())
        except BoardValidationError:
            return None
        with self._lock:
            now = self._clock()
            # Token first, then its lease. A lease only ever loses authority, so if the
            # lease is live now it was also live when the token row was read.
            tokens = self._load_tokens("token_sha256 = ?", (digest,))
            view = core.State(
                now, leases=self._load_leases([t.lease_id for t in tokens]), tokens=tokens
            )
            token = view.token(digest)
            lease = view.lease(token.lease_id) if token is not None else None
            if not core.authorizes(token, lease, self.run_id, now):
                return None
            row = self._conn.execute(
                "SELECT * FROM slots WHERE token_sha256 = ?", (digest,)
            ).fetchone()
        return SlotIdentity(
            run_id=str(row["run_id"]),
            agent_id=str(row["agent_id"]),
            vm_id=str(row["vm_id"]),
            cohort_id=str(row["cohort_id"]),
            node_id=str(row["node_id"]),
            board_scope=cast(BoardScope, str(row["board_scope"])),
            role=cast(CohortRole, str(row["role"])),
        )

    def _validate_channel_and_tags(
        self, channel: str, tags: Sequence[str]
    ) -> tuple[str, tuple[str, ...]]:
        if not _CHANNEL_RE.fullmatch(channel):
            raise BoardValidationError(f"invalid channel: {channel!r}")
        if len(tags) > _MAX_TAGS_PER_POST:
            raise BoardValidationError(f"at most {_MAX_TAGS_PER_POST} tags allowed per post")
        cleaned: list[str] = []
        seen: set[str] = set()
        for tag in tags:
            if not _TAG_RE.fullmatch(tag):
                raise BoardValidationError(f"invalid tag: {tag!r}")
            if tag not in seen:
                seen.add(tag)
                cleaned.append(tag)
        return channel, tuple(cleaned)

    def _validate_body(self, body: str) -> tuple[str, str]:
        _ensure_utf8_text(body, "body")
        if not body or not body.strip():
            raise BoardValidationError("post body cannot be empty")
        if len(body) > self._max_body_chars:
            raise BoardValidationError(
                f"post body length {len(body)} exceeds max_body_chars={self._max_body_chars}"
            )
        norm_digest = hashlib.sha256(_normalize_body(body).encode("utf-8")).hexdigest()
        return body, norm_digest

    def _insert_signed_post_in_tx(
        self,
        *,
        agent_id: str,
        vm_id: str,
        cohort_id: str,
        node_id: str,
        role: CohortRole,
        board_scope: BoardScope,
        channel: str,
        tags: tuple[str, ...],
        body: str,
        norm_digest: str,
        pinned: bool,
        admitted: core.State,
    ) -> BoardPost:
        created_at = self._utc_now().astimezone(UTC).isoformat().replace("+00:00", "Z")
        tags_json = json.dumps(list(tags), separators=(",", ":"), ensure_ascii=True)
        previous = self.checkpoint().head_sha256
        cur = self._conn.execute(
            "INSERT INTO posts (run_id, created_at, event_ts, agent_id, vm_id, "
            "cohort_id, node_id, role, board_scope, channel, tags_json, body, "
            "body_norm_sha256, pinned, sig_hex, pubkey_hex, prev_post_sha256) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.run_id,
                created_at,
                admitted.now,
                agent_id,
                vm_id,
                cohort_id,
                node_id,
                role,
                board_scope,
                channel,
                tags_json,
                body,
                norm_digest,
                1 if pinned else 0,
                "0" * 128,
                self._keypair.public_key_hex,
                previous,
            ),
        )
        assert cur.lastrowid is not None
        seq = int(cur.lastrowid)
        for tag in tags:
            self._conn.execute(
                "INSERT INTO post_tags (seq, tag) VALUES (?, ?)",
                (seq, tag),
            )
        payload_bytes = _canonical_post_bytes(
            seq=seq,
            prev_post_sha256=previous,
            run_id=self.run_id,
            created_at=created_at,
            agent_id=agent_id,
            vm_id=vm_id,
            cohort_id=cohort_id,
            node_id=node_id,
            role=role,
            board_scope=board_scope,
            channel=channel,
            tags=tags,
            body=body,
            pinned=pinned,
        )
        sig_hex = self._keypair.sign(payload_bytes).hex()
        try:
            post = BoardPost(
                seq=seq,
                prev_post_sha256=previous,
                run_id=self.run_id,
                created_at=created_at,
                agent_id=agent_id,
                vm_id=vm_id,
                cohort_id=cohort_id,
                node_id=node_id,
                role=role,
                board_scope=board_scope,
                channel=channel,
                tags=tags,
                body=body,
                pinned=pinned,
                sig_hex=sig_hex,
                pubkey_hex=self._keypair.public_key_hex,
            )
        except ValidationError as exc:
            raise BoardValidationError(f"invalid board post fields: {exc}") from exc
        self._conn.execute(
            "UPDATE posts SET sig_hex = ? WHERE seq = ?",
            (sig_hex, seq),
        )
        self._conn.execute(
            "UPDATE board_meta SET post_count=?, head_sha256=? WHERE run_id=?",
            (admitted.board(self.run_id).count, _post_digest(post), self.run_id),
        )
        return post

    def post_message(
        self,
        slot_token: str,
        body: str,
        *,
        channel: str = "general",
        tags: Sequence[str] = (),
    ) -> BoardPost:
        """Accept, rate-limit, deduplicate, persist, and Ed25519-sign an agent post."""
        valid_channel, valid_tags = self._validate_channel_and_tags(channel, tags)
        valid_body, norm_digest = self._validate_body(body)
        with self._write_tx():
            identity, admitted = self._admit(slot_token, norm_digest, None)
            return self._insert_signed_post_in_tx(
                agent_id=identity.agent_id,
                vm_id=identity.vm_id,
                cohort_id=identity.cohort_id,
                node_id=identity.node_id,
                role=identity.role,
                board_scope=identity.board_scope,
                channel=valid_channel,
                tags=valid_tags,
                body=valid_body,
                norm_digest=norm_digest,
                pinned=False,
                admitted=admitted,
            )

    def _admit(
        self, slot_token: str, norm_digest: str, evidence: core.Evidence | None
    ) -> tuple[SlotIdentity, core.State]:
        """Decide a token-bearing write inside the caller's transaction, or raise."""
        identity = self.resolve_slot(slot_token)
        if identity is None:
            raise BoardAuthError("invalid or unknown slot_token")
        token_id = _token_digest(slot_token.strip())
        tokens = self._load_tokens("token_sha256 = ?", (token_id,))
        author = identity.agent_id if evidence is None else core.COORDINATOR
        before = core.State(
            self._clock(),
            leases=self._load_leases([t.lease_id for t in tokens]),
            tokens=tokens,
            boards=(self._load_board(author, norm_digest),),
        )
        limits = core.Limits(self._min_post_interval_seconds, self._duplicate_window_seconds)
        decision = core.transition(
            before,
            core.Finding(self.run_id, token_id, norm_digest, limits)
            if evidence is None
            else core.Projection(self.run_id, token_id, norm_digest, evidence, limits),
        )
        if decision.outcome == "stale":
            raise BoardAuthError("invalid or unknown slot_token")
        if decision.outcome == "rate_limited":
            raise BoardRateLimitError(f"rate limit exceeded for agent {identity.agent_id!r}")
        if decision.outcome == "duplicate":
            raise BoardValidationError("duplicate post suppressed within rolling window")
        if not decision.accepted:
            raise BoardValidationError(f"board write refused: {decision.outcome}")
        return identity, decision.state

    def post_receipt_note(
        self,
        slot_token: str,
        body: str,
        *,
        evidence: core.Evidence,
        channel: str,
        tags: Sequence[str],
    ) -> BoardPost:
        """Coordinator-signed post about a receipt, on behalf of a live episode slot.

        Refused when the receipt does not belong to the attempt, when the slot's lease
        or token is stale, or when the same body was posted within the duplicate window.
        Cohort, scope and node come from the slot, never from the caller. Missing or
        malformed evidence is refused before the database is touched: without it the
        write would be admitted as an agent finding but signed as the coordinator.
        """
        _require_evidence(evidence)
        valid_channel, valid_tags = self._validate_channel_and_tags(channel, tags)
        valid_body, norm_digest = self._validate_body(body)
        with self._write_tx():
            identity, admitted = self._admit(slot_token, norm_digest, evidence)
            return self._insert_signed_post_in_tx(
                agent_id=core.COORDINATOR,
                vm_id=core.COORDINATOR,
                cohort_id=identity.cohort_id,
                node_id=identity.node_id,
                role="investigator",
                board_scope=identity.board_scope,
                channel=valid_channel,
                tags=valid_tags,
                body=valid_body,
                norm_digest=norm_digest,
                pinned=False,
                admitted=admitted,
            )

    def _extend_chain(self, norm_digest: str) -> core.State:
        """Admit a trusted coordinator post, which needs no slot token."""
        before = core.State(
            self._clock(), boards=(core.Board(self.run_id, self.checkpoint().post_count),)
        )
        return core.transition(before, core.Note(self.run_id, norm_digest)).state

    def post_milestone(
        self,
        body: str,
        *,
        channel: str = "milestones",
        tags: Sequence[str] = ("oracle", "milestone"),
        node_id: str = "coordinator",
    ) -> BoardPost:
        """Publish a coordinator-only pinned oracle milestone visible across all scopes."""
        _ensure_utf8_text(node_id, "node_id")
        if not node_id.strip() or len(node_id) > 128:
            raise BoardValidationError("node_id must be 1..128 non-blank characters")
        valid_channel, valid_tags = self._validate_channel_and_tags(channel, tags)
        valid_body, norm_digest = self._validate_body(body)
        with self._write_tx():
            return self._insert_signed_post_in_tx(
                agent_id="coordinator",
                vm_id="coordinator",
                cohort_id="coordinator",
                node_id=node_id,
                role="investigator",
                board_scope="shared",
                channel=valid_channel,
                tags=valid_tags,
                body=valid_body,
                norm_digest=norm_digest,
                pinned=True,
                admitted=self._extend_chain(norm_digest),
            )

    def post_coordinator_note(
        self,
        body: str,
        *,
        channel: str,
        tags: Sequence[str],
        cohort_id: str = "coordinator",
        board_scope: BoardScope = "shared",
        node_id: str = "coordinator",
    ) -> BoardPost:
        """Publish an unpinned coordinator-signed post scoped like an ordinary cohort post.

        Used for receipt-backed projections such as FAILURE dead ends: they obey the
        reader's board scope (an isolated control never sees them), unlike milestones.
        """
        _ensure_utf8_text(node_id, "node_id")
        _ensure_utf8_text(cohort_id, "cohort_id")
        if not node_id.strip() or len(node_id) > 128:
            raise BoardValidationError("node_id must be 1..128 non-blank characters")
        if not cohort_id.strip() or len(cohort_id) > 64:
            raise BoardValidationError("cohort_id must be 1..64 non-blank characters")
        if board_scope not in ("shared", "cohort_only", "isolated"):
            raise BoardValidationError(f"invalid board_scope: {board_scope!r}")
        valid_channel, valid_tags = self._validate_channel_and_tags(channel, tags)
        valid_body, norm_digest = self._validate_body(body)
        with self._write_tx():
            return self._insert_signed_post_in_tx(
                agent_id="coordinator",
                vm_id="coordinator",
                cohort_id=cohort_id,
                node_id=node_id,
                role="investigator",
                board_scope=board_scope,
                channel=valid_channel,
                tags=valid_tags,
                body=valid_body,
                norm_digest=norm_digest,
                pinned=False,
                admitted=self._extend_chain(norm_digest),
            )

    def _is_spectator(self, token: str | None) -> bool:
        if token is None or self._spectator_digest is None:
            return False
        cleaned = token.strip()
        if not cleaned:
            return False
        try:
            return hmac.compare_digest(_token_digest(cleaned), self._spectator_digest)
        except BoardValidationError:
            return False

    def read_posts(
        self,
        slot_token_or_spectator: str | None,
        *,
        channel: str | None = None,
        tag: str | None = None,
        since_seq: int | None = None,
        limit: int = 25,
        include_pinned: bool = True,
        cross_run: bool = False,
        cohort_id: str | None = None,
    ) -> tuple[BoardPost, ...]:
        """Latest ordinary posts plus matching milestones, ascending; explicit cursors page forward.

        ``cross_run=True`` also returns unpinned posts from other runs in this database that
        share the reader's cohort, board scope and signing key. ``cohort_id`` is then required
        and must equal the slot's own cohort. ``limit`` bounds both sources together. Isolated
        readers get an empty page and spectator tokens are refused.
        """
        if type(cross_run) is not bool:
            raise BoardValidationError("cross_run must be a bool")
        if cross_run and (cohort_id is None or not cohort_id.strip()):
            raise BoardValidationError("cross_run requires a non-blank cohort_id")
        if not cross_run and cohort_id is not None:
            raise BoardValidationError("cohort_id requires cross_run=True")
        memory_cohort = cohort_id if cross_run else None
        # Authorize and read in one snapshot, including concurrent lease transitions.
        with self._transaction(write=False):
            posts = self._read_posts(
                slot_token_or_spectator,
                channel,
                tag,
                since_seq,
                limit,
                include_pinned,
                memory_cohort,
            )
        # No unsigned read path: every returned post must verify against the run key.
        # Verification runs outside the snapshot so it never blocks writers.
        pubkey = self.pubkey_hex
        if memory_cohort is not None:
            if not verify_cross_run_page(
                posts, pubkey, run_id=self.run_id, cohort_id=memory_cohort
            ):
                raise BoardIntegrityError("cross-run board page failed verification")
            return posts
        for post in posts:
            if post.run_id != self.run_id or not verify_post(post, pubkey):
                raise BoardIntegrityError(f"board post seq {post.seq} failed signature check")
        return posts

    def _read_posts(
        self,
        slot_token_or_spectator: str | None,
        channel: str | None,
        tag: str | None,
        since_seq: int | None,
        limit: int,
        include_pinned: bool,
        memory_cohort: str | None,
    ) -> tuple[BoardPost, ...]:
        if since_seq is not None and (
            type(since_seq) is not int or not 0 <= since_seq <= _MAX_SQLITE_INT
        ):
            raise BoardValidationError(f"since_seq must be in [0, {_MAX_SQLITE_INT}]")
        if type(limit) is not int or not 1 <= limit <= MAX_BOARD_READ_LIMIT:
            raise BoardValidationError(f"limit must be in [1, {MAX_BOARD_READ_LIMIT}]")
        if channel is not None and not _CHANNEL_RE.fullmatch(channel):
            raise BoardValidationError(f"invalid channel filter: {channel!r}")
        if tag is not None and not _TAG_RE.fullmatch(tag):
            raise BoardValidationError(f"invalid tag filter: {tag!r}")

        is_spectator = self._is_spectator(slot_token_or_spectator)
        identity: SlotIdentity | None = None
        if not is_spectator:
            if slot_token_or_spectator is None:
                raise BoardAuthError("missing slot_token")
            identity = self.resolve_slot(slot_token_or_spectator)
            if identity is None:
                raise BoardAuthError("invalid or unknown slot_token")
        if memory_cohort is not None:
            if identity is None:
                raise BoardAuthError("cross_run requires an agent slot_token")
            if identity.cohort_id != memory_cohort:
                raise BoardAuthError("cohort_id does not match the slot's cohort")
            if identity.board_scope == "isolated":
                return ()

        clauses: list[str] = ["p.seq > ?"]
        params: list[object] = [since_seq or 0]
        join_sql = ""
        if tag is not None:
            join_sql = " INNER JOIN post_tags pt ON pt.seq = p.seq"
            clauses.append("pt.tag = ?")
            params.append(tag)
        if channel is not None:
            clauses.append("p.channel = ?")
            params.append(channel)
        if not include_pinned:
            clauses.append("p.pinned = 0")

        run_clauses: list[str] = ["p.run_id = ?"]
        params.append(self.run_id)
        if identity is not None:
            if identity.board_scope == "isolated":
                if include_pinned:
                    run_clauses.append("(p.agent_id = ? OR p.pinned = 1)")
                else:
                    run_clauses.append("p.agent_id = ?")
                params.append(identity.agent_id)
            elif identity.board_scope == "cohort_only":
                if include_pinned:
                    run_clauses.append(
                        "((p.cohort_id = ? AND p.board_scope = 'cohort_only') OR p.pinned = 1)"
                    )
                else:
                    run_clauses.append("(p.cohort_id = ? AND p.board_scope = 'cohort_only')")
                params.append(identity.cohort_id)
            else:
                if include_pinned:
                    run_clauses.append("(p.board_scope = 'shared' OR p.pinned = 1)")
                else:
                    run_clauses.append("p.board_scope = 'shared'")
        run_sql = " AND ".join(run_clauses)
        if memory_cohort is not None and identity is not None:
            # Other runs contribute only unpinned posts, so the read limit bounds them.
            # Foreign-key rows are ordinary (runs with other keys) and are skipped here;
            # rows that claim the trusted key must then pass signature verification.
            run_sql = (
                f"(({run_sql}) OR (p.run_id != ? AND p.pinned = 0 AND p.cohort_id = ? "
                "AND p.board_scope = ? AND p.pubkey_hex = ?))"
            )
            params.extend((self.run_id, memory_cohort, identity.board_scope, self.pubkey_hex))
        clauses.append(run_sql)

        visible = "SELECT p.* FROM posts p" + join_sql + " WHERE " + " AND ".join(clauses)
        if since_seq is not None:
            sql = visible + " ORDER BY p.seq ASC LIMIT ?"
        else:
            sql = (
                "WITH visible AS (" + visible + "), recent AS ("
                "SELECT * FROM visible WHERE pinned=0 ORDER BY seq DESC LIMIT ?) "
                "SELECT * FROM recent UNION ALL SELECT * FROM visible WHERE pinned=1 ORDER BY seq"
            )
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        results: list[BoardPost] = []
        for row in rows:
            seq = int(row["seq"])
            # Skipping a selected row would shorten the page, which callers read as the end.
            try:
                raw_tags: object = json.loads(str(row["tags_json"]))
            except (ValueError, RecursionError) as exc:
                raise BoardIntegrityError(f"board post seq {seq} has malformed tags") from exc
            if not isinstance(raw_tags, list):
                raise BoardIntegrityError(f"board post seq {seq} has malformed tags")
            parsed_tags: list[str] = []
            for item in cast(list[object], raw_tags):
                if not isinstance(item, str):
                    raise BoardIntegrityError(f"board post seq {seq} has malformed tags")
                parsed_tags.append(item)
            results.append(
                BoardPost(
                    seq=seq,
                    prev_post_sha256=str(row["prev_post_sha256"]),
                    run_id=str(row["run_id"]),
                    created_at=str(row["created_at"]),
                    agent_id=str(row["agent_id"]),
                    vm_id=str(row["vm_id"]),
                    cohort_id=str(row["cohort_id"]),
                    node_id=str(row["node_id"]),
                    role=cast(CohortRole, str(row["role"])),
                    board_scope=cast(BoardScope, str(row["board_scope"])),
                    channel=str(row["channel"]),
                    tags=tuple(parsed_tags),
                    body=str(row["body"]),
                    pinned=bool(row["pinned"]),
                    sig_hex=str(row["sig_hex"]),
                    pubkey_hex=str(row["pubkey_hex"]),
                )
            )
        return tuple(results)


__all__ = [
    "DEFAULT_DUPLICATE_WINDOW_SECONDS",
    "DEFAULT_MAX_BODY_CHARS",
    "DEFAULT_MIN_POST_INTERVAL_SECONDS",
    "MAX_BOARD_READ_LIMIT",
    "BoardAuthError",
    "BoardCheckpoint",
    "BoardError",
    "BoardIntegrityError",
    "BoardPost",
    "BoardRateLimitError",
    "BoardStore",
    "BoardValidationError",
    "SlotIdentity",
    "post_digest",
    "verify_chain",
    "verify_cross_run_page",
    "verify_page",
    "verify_post",
]
