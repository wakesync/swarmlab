"""Hash-chained audit ledger for RSI promotions (Loop 1 policies, Loop 2 checkpoints).

What it proves
    Each entry's SHA-256 covers every field, including the previous entry's digest. The
    file alone is enough to detect an edited field, reordering, a duplicate, a gap, or a
    deletion before the last entry, unless the later digests were recomputed too.

What it cannot prove alone
    The ledger is unsigned. A cut tail, an older copy put back, or a rewrite with
    recomputed digests is itself a valid chain. Detecting those needs a :class:`LedgerHead`
    (entry count and digest) that the reader already trusts and keeps somewhere the ledger's
    writer cannot change. ``verify_ledger`` without one returns ``trusted_head=None``: the
    chain is consistent, nothing more. With one, entries up to that head are fixed, but
    entries after it are only as good as the bare chain. Signing belongs to
    ``swarmlab.cluster``, which this layer may not import.

What it records without checking
    Artifact, held-out receipt and decision hashes, the rights lane and the time are the
    caller's claims. This module never sees the files behind the hashes and classifies
    nothing. Only the ``green`` lane is accepted. The lanes are defined in
    ``swarmlab.rlvr.distill``, which this layer may not import. ``recorded_at`` is not used
    for ordering, because one wrong clock reading would block every later append. Order
    comes from ``sequence``. Held-out scores, task IDs and text have no field to go in.

One ledger per loop
    A file holds one loop and one ledger ID, both bound into every digest and the genesis
    parent. The loops run independently, so a shared chain would make them compete for one
    lock and let damage in one stop the other. The cost is that nothing here orders entries
    across loops or notices a held-out receipt reused in a different ledger.

Rules, applied identically on append and on verify
    - A promotion names the artifact it replaces, which must be the current one. The first
      entry may name a starting artifact from outside the ledger, or none.
    - A promotion's artifact must be new to the ledger. Going back needs a ``rollback``
      entry whose ``returns_to`` is the digest of an earlier entry for that artifact. A
      starting artifact has no entry to return to, so record it as the first entry if a
      rollback to it may be needed.
    - A held-out receipt belongs to one artifact, and a decision to one entry.

When a ledger is full
    Appends are refused after ``MAX_ENTRIES``. Nothing rotates automatically:

    1. Archive the full file together with its final head.
    2. Start a new file under a new ledger ID. If the current artifact may need to be a
       rollback target, make it entry 1, with the receipt and decision that justified it.
    3. Record the handoff outside both files: old ledger ID, final head, current artifact,
       new ledger ID and first new head.

    Replay and rollback history do not carry over. The new ledger cannot tell that an
    artifact, receipt or decision was used in the old one, or roll back to an old entry.

Format: UTF-8 JSON Lines, one canonical JSON object per line, each ending in a newline.

No loop writes this ledger yet. The loops' own state files are being written elsewhere, and
this module assumes nothing about them. ``swarmlab.rsi.promotion_gate`` is the existing
decision writer. It can list several held-out reports, while an entry has one receipt hash,
so a caller with several must hash one receipt that covers them all.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Generator, Mapping
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, cast

from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.core.srps_harness_rsi import (
    validate_ledger_entry_transition,
    validate_trusted_head_prefix,
)

__all__ = [
    "MAX_ENTRIES",
    "MAX_LEDGER_BYTES",
    "MAX_LINE_BYTES",
    "SCHEMA_VERSION",
    "EntryDraft",
    "EntryKind",
    "EntryRefused",
    "LedgerDamaged",
    "LedgerEntry",
    "LedgerError",
    "LedgerHead",
    "LedgerReport",
    "LedgerUnreadable",
    "Loop",
    "Reason",
    "append_entry",
    "verify_ledger",
]

SCHEMA_VERSION: Final = 1
MAX_ENTRIES: Final = 10_000
MAX_LINE_BYTES: Final = 2_048
MAX_LEDGER_BYTES: Final = MAX_ENTRIES * (MAX_LINE_BYTES + 1)

_ENTRY_DOMAIN: Final = b"swarmlab:rsi-promotion-entry:v1"
_GENESIS_DOMAIN: Final = b"swarmlab:rsi-promotion-genesis:v1"
_GREEN: Final = "green"
_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}")
_LEDGER_ID_RE: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_HEAD_RE: Final = re.compile(r"([1-9][0-9]{0,8}):([0-9a-f]{64})")
# Values that mean "there was nothing to hash": all zeros, and SHA-256 of no bytes.
_PLACEHOLDER_DIGESTS: Final = frozenset({"0" * 64, hashlib.sha256(b"").hexdigest()})


class Loop(StrEnum):
    POLICY = "loop1_policy"
    CHECKPOINT = "loop2_checkpoint"


class EntryKind(StrEnum):
    PROMOTION = "promotion"
    ROLLBACK = "rollback"


_ARTIFACT_KINDS: Final[dict[Loop, str]] = {
    Loop.POLICY: "policy",
    Loop.CHECKPOINT: "student_checkpoint",
}


class Reason(StrEnum):
    """Fixed failure reasons. None of them carries ledger content."""

    # The file could not be read.
    PARENT_REFERENCE = "path_has_parent_reference"
    DIRECTORY_PATH = "path_names_a_directory"
    MISSING = "ledger_missing"
    SYMLINK = "ledger_is_symlink"
    PARENT_NOT_DIRECTORY = "parent_is_symlink_or_not_directory"
    NOT_REGULAR = "ledger_not_regular_file"
    IO_ERROR = "ledger_io_error"
    # The bytes are not a well-formed ledger.
    FILE_TOO_LARGE = "ledger_too_large"
    TOO_MANY_ENTRIES = "too_many_entries"
    EMPTY = "ledger_empty"
    TORN = "torn_last_line"
    BLANK_LINE = "blank_line"
    LINE_TOO_LONG = "line_too_long"
    INVALID_JSON = "invalid_json"
    DUPLICATE_KEY = "duplicate_key"
    SCHEMA = "unsupported_schema_version"
    WRONG_FIELDS = "missing_or_unknown_field"
    INVALID_FIELD = "invalid_field_value"
    NON_CANONICAL = "non_canonical_encoding"
    # The chain does not hold.
    ENTRY_DIGEST = "entry_digest_mismatch"
    WRONG_LEDGER = "wrong_ledger_id"
    WRONG_LOOP = "wrong_loop"
    SEQUENCE = "sequence_mismatch"
    PARENT = "parent_digest_mismatch"
    # The entry breaks a promotion rule.
    RIGHTS = "rights_lane_not_green"
    RECEIPT_MISSING = "holdout_receipt_missing"
    RECEIPT_REPLAYED = "holdout_receipt_replayed"
    DECISION_REPLAYED = "decision_replayed"
    PREVIOUS_ARTIFACT = "previous_artifact_mismatch"
    ARTIFACT_REUSED = "artifact_already_recorded"
    ROLLBACK_TARGET = "invalid_rollback_target"
    # The chain holds but contradicts what the caller already knew.
    SHORTER = "shorter_than_trusted_head"
    DIVERGES = "diverges_from_trusted_head"
    EXISTS = "ledger_exists_but_no_trusted_head_given"


class LedgerError(Exception):
    """A fixed reason and, where one applies, the 1-based entry number."""

    def __init__(self, reason: Reason, entry: int | None = None) -> None:
        super().__init__(reason, entry)
        self.reason = reason
        self.entry = entry

    def __str__(self) -> str:
        where = "ledger" if self.entry is None else f"entry {self.entry}"
        return f"{where}: {self.reason.value}"


class LedgerUnreadable(LedgerError):
    """The file is missing, not a plain file, or could not be read."""


class LedgerDamaged(LedgerError):
    """The ledger is malformed, breaks a rule, or contradicts the trusted head."""


class EntryRefused(LedgerError):
    """The new entry may not be appended. The ledger was not changed."""


class _Break(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LedgerHead:
    """Entry count and last entry digest. Written as ``COUNT:DIGEST``."""

    count: int
    digest: str

    def __post_init__(self) -> None:
        # An empty ledger is not a usable anchor: any rewrite would extend it.
        if _HEAD_RE.fullmatch(str(self)) is None or self.count > MAX_ENTRIES:
            raise ValueError("a ledger head is COUNT:DIGEST with a count of at least 1")

    def __str__(self) -> str:
        return f"{self.count}:{self.digest}"

    @classmethod
    def parse(cls, text: str) -> LedgerHead:
        match = _HEAD_RE.fullmatch(text)
        if match is None:
            raise ValueError("a ledger head is COUNT:DIGEST with a count of at least 1")
        return cls(int(match[1]), match[2])


@dataclass(frozen=True, kw_only=True)
class EntryDraft:
    """What the caller claims about one promotion or rollback."""

    kind: EntryKind
    artifact_sha256: str
    previous_artifact_sha256: str | None
    holdout_receipt_sha256: str
    decision_sha256: str
    rights_lane: str
    recorded_at: datetime
    returns_to: str | None = None


@dataclass(frozen=True, kw_only=True)
class LedgerEntry:
    """One stored line. The field names are the JSON keys."""

    schema_version: int
    ledger_id: str
    loop: Loop
    sequence: int
    parent_digest: str
    kind: EntryKind
    artifact_kind: str
    artifact_sha256: str
    previous_artifact_sha256: str | None
    holdout_receipt_sha256: str
    decision_sha256: str
    rights_lane: str
    recorded_at: str
    returns_to: str | None
    entry_digest: str


_FIELDS: Final = frozenset(field.name for field in fields(LedgerEntry))


@dataclass(frozen=True)
class LedgerReport:
    """A consistent chain. Only entries up to ``trusted_head`` are anchored."""

    entries: tuple[LedgerEntry, ...]
    trusted_head: LedgerHead | None

    @property
    def head(self) -> LedgerHead:
        return LedgerHead(len(self.entries), self.entries[-1].entry_digest)


def _hash(domain: bytes, content: Mapping[str, object]) -> str:
    return hashlib.sha256(domain + b"\0" + canonical_json_bytes(content)).hexdigest()


def _entry_digest(content: Mapping[str, object]) -> str:
    return _hash(_ENTRY_DOMAIN, {k: v for k, v in content.items() if k != "entry_digest"})


def _format_time(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("naive datetime")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise _Break(Reason.DUPLICATE_KEY)
    return out


def _refuse_constant(_token: str) -> object:
    raise _Break(Reason.INVALID_JSON)


def _digest(value: object) -> str:
    if (
        not isinstance(value, str)
        or _DIGEST_RE.fullmatch(value) is None
        or value in _PLACEHOLDER_DIGESTS
    ):
        raise _Break(Reason.INVALID_FIELD)
    return value


def _optional_digest(value: object) -> str | None:
    return None if value is None else _digest(value)


def _parse_line(line: bytes) -> LedgerEntry:
    """Decode one line, accepting only the exact bytes an append would have written."""
    if not line:
        raise _Break(Reason.BLANK_LINE)
    if len(line) > MAX_LINE_BYTES:
        raise _Break(Reason.LINE_TOO_LONG)
    try:
        parsed = cast(
            object,
            json.loads(
                line.decode("utf-8"),
                object_pairs_hook=_unique_pairs,
                parse_constant=_refuse_constant,
            ),
        )
    except (ValueError, RecursionError):
        raise _Break(Reason.INVALID_JSON) from None
    if not isinstance(parsed, dict):
        raise _Break(Reason.INVALID_JSON)
    raw = cast(dict[str, object], parsed)

    version = raw.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise _Break(Reason.SCHEMA)
    if raw.keys() != _FIELDS:
        raise _Break(Reason.WRONG_FIELDS)
    if raw["rights_lane"] != _GREEN:
        raise _Break(Reason.RIGHTS)
    receipt = raw["holdout_receipt_sha256"]
    if receipt is None or (
        isinstance(receipt, str) and (not receipt or receipt in _PLACEHOLDER_DIGESTS)
    ):
        raise _Break(Reason.RECEIPT_MISSING)

    ledger_id, sequence, recorded_at = raw["ledger_id"], raw["sequence"], raw["recorded_at"]
    if not isinstance(ledger_id, str) or _LEDGER_ID_RE.fullmatch(ledger_id) is None:
        raise _Break(Reason.INVALID_FIELD)
    if type(sequence) is not int or not isinstance(recorded_at, str):
        raise _Break(Reason.INVALID_FIELD)
    try:
        loop, kind = Loop(raw["loop"]), EntryKind(raw["kind"])
        time_is_canonical = _format_time(datetime.fromisoformat(recorded_at)) == recorded_at
    except (ValueError, OverflowError):
        raise _Break(Reason.INVALID_FIELD) from None
    if not time_is_canonical or raw["artifact_kind"] != _ARTIFACT_KINDS[loop]:
        raise _Break(Reason.INVALID_FIELD)

    entry = LedgerEntry(
        schema_version=version,
        ledger_id=ledger_id,
        loop=loop,
        sequence=sequence,
        parent_digest=_digest(raw["parent_digest"]),
        kind=kind,
        artifact_kind=_ARTIFACT_KINDS[loop],
        artifact_sha256=_digest(raw["artifact_sha256"]),
        previous_artifact_sha256=_optional_digest(raw["previous_artifact_sha256"]),
        holdout_receipt_sha256=_digest(receipt),
        decision_sha256=_digest(raw["decision_sha256"]),
        rights_lane=_GREEN,
        recorded_at=recorded_at,
        returns_to=_optional_digest(raw["returns_to"]),
        entry_digest=_digest(raw["entry_digest"]),
    )
    if canonical_json_bytes(asdict(entry)) != line:
        raise _Break(Reason.NON_CANONICAL)
    return entry


class _Chain:
    """Entries accepted so far. Append and verify both go through :meth:`accept`."""

    def __init__(self, ledger_id: str, loop: Loop) -> None:
        if _LEDGER_ID_RE.fullmatch(ledger_id) is None:
            raise ValueError("ledger_id must match [a-z0-9][a-z0-9._-]{0,63}")
        self.ledger_id = ledger_id
        self.loop = Loop(loop)
        self.entries: list[LedgerEntry] = []
        self.tip = _hash(
            _GENESIS_DOMAIN,
            {"ledger_id": ledger_id, "loop": self.loop, "schema_version": SCHEMA_VERSION},
        )
        self._artifact_by_entry: dict[str, str] = {}
        self._artifacts: set[str] = set()
        self._artifact_by_receipt: dict[str, str] = {}
        self._decisions: set[str] = set()

    def accept(self, line: bytes) -> None:
        entry = _parse_line(line)
        if entry.entry_digest != _entry_digest(asdict(entry)):
            raise _Break(Reason.ENTRY_DIGEST)
        if entry.ledger_id != self.ledger_id:
            raise _Break(Reason.WRONG_LEDGER)
        if entry.loop is not self.loop:
            raise _Break(Reason.WRONG_LOOP)
        self._check_rules(entry)

        if not self.entries and entry.previous_artifact_sha256 is not None:
            self._artifacts.add(entry.previous_artifact_sha256)
        self.entries.append(entry)
        self.tip = entry.entry_digest
        self._artifact_by_entry[entry.entry_digest] = entry.artifact_sha256
        self._artifacts.add(entry.artifact_sha256)
        self._artifact_by_receipt[entry.holdout_receipt_sha256] = entry.artifact_sha256
        self._decisions.add(entry.decision_sha256)

    def _check_rules(self, entry: LedgerEntry) -> None:
        reason_map = {
            "rights": Reason.RIGHTS,
            "sequence": Reason.SEQUENCE,
            "parent": Reason.PARENT,
            "previous_artifact": Reason.PREVIOUS_ARTIFACT,
            "rollback_target": Reason.ROLLBACK_TARGET,
            "artifact_reused": Reason.ARTIFACT_REUSED,
            "receipt_replayed": Reason.RECEIPT_REPLAYED,
            "decision_replayed": Reason.DECISION_REPLAYED,
        }
        failure = validate_ledger_entry_transition(
            sequence=entry.sequence,
            expected_sequence=len(self.entries) + 1,
            parent_digest=entry.parent_digest,
            expected_parent=self.tip,
            rights_lane=entry.rights_lane,
            green_lane=_GREEN,
            kind=entry.kind.value,
            artifact_sha256=entry.artifact_sha256,
            previous_artifact_sha256=entry.previous_artifact_sha256,
            current_artifact=self.entries[-1].artifact_sha256 if self.entries else None,
            returns_to=entry.returns_to,
            artifact_by_entry=self._artifact_by_entry,
            seen_artifacts=self._artifacts,
            receipt_artifact=self._artifact_by_receipt.get(entry.holdout_receipt_sha256),
            decision_seen=entry.decision_sha256 in self._decisions,
        )
        if failure is not None:
            raise _Break(reason_map[failure])

    def load(self, data: bytes, trusted_head: LedgerHead | None) -> None:
        """Accept a whole file, then hold it to the trusted head if there is one."""
        if not data:
            raise LedgerDamaged(Reason.EMPTY)
        *lines, tail = data.split(b"\n", MAX_ENTRIES)
        if b"\n" in tail:
            raise LedgerDamaged(Reason.TOO_MANY_ENTRIES)
        for number, line in enumerate(lines, 1):
            try:
                self.accept(line)
            except _Break as found:
                raise LedgerDamaged(found.reason, number) from None
        if tail:
            raise LedgerDamaged(Reason.TORN, len(lines) + 1)
        if trusted_head is None:
            return
        digest_at = (
            self.entries[trusted_head.count - 1].entry_digest
            if len(self.entries) >= trusted_head.count
            else None
        )
        prefix_err = validate_trusted_head_prefix(
            entry_count=len(self.entries),
            trusted_count=trusted_head.count,
            digest_at_trusted=digest_at,
            trusted_digest=trusted_head.digest,
        )
        if prefix_err == "shorter":
            raise LedgerDamaged(Reason.SHORTER, len(self.entries) + 1)
        if prefix_err == "diverges":
            raise LedgerDamaged(Reason.DIVERGES, trusted_head.count)


def _unreadable(exc: OSError) -> LedgerUnreadable:
    reasons = {
        errno.ENOENT: Reason.MISSING,
        errno.ELOOP: Reason.SYMLINK,
        errno.ENOTDIR: Reason.PARENT_NOT_DIRECTORY,
    }
    return LedgerUnreadable(reasons.get(exc.errno or 0, Reason.IO_ERROR))


@contextlib.contextmanager
def _open_parent(path: Path | str) -> Generator[tuple[int, str]]:
    """Yield the ledger's directory, opened without following any symlink, and its file name.

    ``..`` is refused, not collapsed: after a symlink it names a different directory from
    the one the text suggests. A path ending in ``/`` or ``/.`` can only name a directory, so
    it is refused before ``Path`` drops that ending and leaves the name of a file. A caller
    who passes a ``Path`` has already lost the ending, and it cannot be checked here.
    """
    flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    if os.fspath(path).rpartition("/")[2] in {"", "."}:
        raise LedgerUnreadable(Reason.DIRECTORY_PATH)
    try:
        target = Path(path).absolute()
        if ".." in target.parts:
            raise LedgerUnreadable(Reason.PARENT_REFERENCE)
        dir_fd = os.open(target.anchor, flags)
        try:
            for part in target.parent.parts[1:]:
                child = os.open(part, flags, dir_fd=dir_fd)
                os.close(dir_fd)
                dir_fd = child
        except BaseException:
            os.close(dir_fd)
            raise
    except OSError as exc:
        raise _unreadable(exc) from None
    try:
        yield dir_fd, target.name
    finally:
        os.close(dir_fd)


def _read(dir_fd: int, name: str) -> tuple[bytes, int]:
    """Return the ledger's bytes and permission bits."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise _unreadable(exc) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise LedgerUnreadable(Reason.NOT_REGULAR)
        data = bytearray()
        while chunk := os.read(fd, 1 << 20):
            data += chunk
            if len(data) > MAX_LEDGER_BYTES:
                raise LedgerDamaged(Reason.FILE_TOO_LARGE)
        return bytes(data), stat.S_IMODE(info.st_mode)
    except OSError as exc:
        raise _unreadable(exc) from None
    finally:
        os.close(fd)


def _replace(dir_fd: int, name: str, data: bytes, mode: int) -> None:
    """Swap in the new file. The old one stays whole until the rename.

    Only the staging file created here is ever removed. A name already taken, by a crashed
    append or by anything else, is left alone and another is tried. So is the ledger's own
    name, which must not exist half-written.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    while True:
        staging = f".promotion-ledger-{secrets.token_hex(16)}.tmp"
        if staging == name:
            continue
        try:
            fd = os.open(staging, flags, 0o600, dir_fd=dir_fd)
            break
        except FileExistsError:
            continue
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        os.replace(staging, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(staging, dir_fd=dir_fd)
        raise
    os.fsync(dir_fd)


def _seal_draft(chain: _Chain, draft: EntryDraft) -> bytes:
    try:
        content: dict[str, object] = {
            **{field.name: getattr(draft, field.name) for field in fields(draft)},
            "schema_version": SCHEMA_VERSION,
            "ledger_id": chain.ledger_id,
            "loop": chain.loop,
            "sequence": len(chain.entries) + 1,
            "parent_digest": chain.tip,
            "artifact_kind": _ARTIFACT_KINDS[chain.loop],
            "recorded_at": _format_time(draft.recorded_at),
        }
        content["entry_digest"] = _entry_digest(content)
        return canonical_json_bytes(content)
    except (ValueError, OverflowError):
        raise _Break(Reason.INVALID_FIELD) from None


def append_entry(
    path: Path | str,
    draft: EntryDraft,
    *,
    ledger_id: str,
    loop: Loop,
    trusted_head: LedgerHead | None,
) -> LedgerHead:
    """Verify the ledger, append one entry, and return the new head for safekeeping.

    ``trusted_head`` is the last head the caller kept. ``None`` means "this ledger does not
    exist yet", and is refused if it does. Otherwise a ledger that was cut short or deleted
    would be extended as if nothing had happened, and its new head would look trustworthy.
    The ledger may have grown past ``trusted_head``.

    Pass ``path`` as the string you were given. One ending in ``/`` or ``/.`` is refused, but
    ``Path`` silently drops that ending. The same goes for :func:`verify_ledger`.

    Writers are serialized by an exclusive ``flock`` on the containing directory, which must
    be on a local filesystem. The directory is locked rather than the ledger because each
    append replaces the file. Waiting for the lock has no time limit, and one lock covers
    every ledger in the directory. A caller with a deadline should give each ledger its own
    directory, or run the append in a process it can stop.

    After an ``OSError`` or a killed process the write is uncertain: the file is either the
    old ledger or the complete new one, and a visible new entry may not be durable yet. Do
    not retry blindly. Verify against ``trusted_head`` and look for this draft's
    ``decision_sha256`` in the entries after it. For a first append there is no head to verify
    against, so check whether the file exists and holds exactly this entry. A killed append
    can leave a ``.promotion-ledger-*.tmp`` file, which is never reused or removed. The name
    alone does not make a file safe to delete, because a real ledger may match it. Delete one
    by hand only while no writer is running and once you know it is not a ledger in use.
    """
    chain = _Chain(ledger_id, loop)
    with _open_parent(path) as (parent_fd, name):
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
        dir_fd = os.open(".", flags, dir_fd=parent_fd)
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX)
            try:
                data, mode = _read(dir_fd, name)
            except LedgerUnreadable as exc:
                if exc.reason is not Reason.MISSING or trusted_head is not None:
                    raise
                data, mode = b"", 0o600
            else:
                if trusted_head is None:
                    raise EntryRefused(Reason.EXISTS)
                chain.load(data, trusted_head)
            number = len(chain.entries) + 1
            if number > MAX_ENTRIES:
                raise EntryRefused(Reason.TOO_MANY_ENTRIES, number)
            try:
                line = _seal_draft(chain, draft)
                chain.accept(line)
            except _Break as found:
                raise EntryRefused(found.reason, number) from None
            _replace(dir_fd, name, data + line + b"\n", mode)
            return LedgerHead(number, chain.tip)
        finally:
            os.close(dir_fd)


def verify_ledger(
    path: Path | str,
    *,
    ledger_id: str,
    loop: Loop,
    trusted_head: LedgerHead | None,
) -> LedgerReport:
    """Check every entry, and the trusted head if given. Raise :class:`LedgerError` on a break.

    With ``trusted_head=None`` a returned report means only that the chain is consistent with
    itself. It does not rule out a cut tail, an older copy, or a full rewrite. Pass ``path`` as
    a string, for the reason given in :func:`append_entry`.
    """
    chain = _Chain(ledger_id, loop)
    with _open_parent(path) as (dir_fd, name):
        data, _ = _read(dir_fd, name)
    chain.load(data, trusted_head)
    return LedgerReport(tuple(chain.entries), trusted_head)
