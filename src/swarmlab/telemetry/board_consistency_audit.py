"""Offline consistency of one to eight signed arena-snapshot-v1 files, oldest first per pack.

Use one pin per problem (pack ID and problem ID) for the whole series.
Every snapshot must match the pin for each problem it lists. When a pack
changes, split only that pack's snapshots at the change. Keep other packs
whole. This advice applies to snapshots with one pack. A signed snapshot
with several packs cannot be split by pack without a new signature.
Audit each part with its own pin and, if using --receipts, only its own
receipts. A refusal from using one pin across versions does not show that
any board is invalid. This tool does not compare versions. There are no
checks for order, removals or regressions between separate runs. If a pack
returns to an earlier pin, one run with that pin still compares the verified
snapshots before and after the change. It skips the snapshots that fail the
pin check and refuses the series.

Use the real board_signer wire format, not an unsigned ranked export. Supply board
and Witness keys and Arena verifier pins independently. This auditor defines two
optional sidecars (no dedicated writer): an unsigned, externally SHA-256 pinned
JSON object with held_out and never_train arrays of task, canonical or family IDs,
and a JSON array of VerificationReceipt objects, one per distinct published
receipt across the series. Host telemetry is
unsigned and removed by the board writer. The certificate is unsigned too.
Prefer pack-qualified IDs: bare names like records match across packs. Compare
last segments, folding hyphens to underscores, with optional pack or ID prefix.
Require Firecracker and by default VERIFIED_ORACLE evidence. A missing manifest
or partial receipt array is incomplete. Malformed or contradictory evidence is
refused; extra receipts are refused unless a snapshot is unreadable.
Identical patches under multiple handles are warnings, not proof of copying.

No sequence, milestone, promotion flag or per-entry wrapper signature exists.
Only displayed leaders are compared. One snapshot cannot show order or regression.
A receipt missing from the next supplied snapshot of its pack is incomplete, even
if the leader holds or improves: there is no withdrawal marker to explain it.
A worse leader is still refused. Warn about newly listed receipts verified before
the previous snapshot of that pack.
The board signer alone vouches for attribution, evidence level, sandbox kind
and dates. Unsupplied snapshots, replay,
false clocks, copying, incorrect pins and omissions from the deny lists cannot be
detected. No independent verifier command or base commit policy is applied.
Failed publication may leave a hidden private .audit-* staging directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

from swarmlab.contracts import EvidenceLevel, SandboxKind, VerificationReceipt, canonical_json_bytes
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.telemetry.arena_board_verifier import (
    MAX_BYTES,
    MAX_ENTRIES,
    PROBLEM_ID_PATTERN,
    SNAPSHOT_DOMAIN,
    Pin,
    Refused,
    verify_board,
)

MAX_BOARDS = 8
MAX_RECEIPTS_BYTES = MAX_BYTES * 4
EXIT = {"CONSISTENT": 0, "REFUSED": 1, "INCOMPLETE": 2}
LIMITS = (
    "Unsigned certificate. Supply trusted board and Witness keys, pack/problem pins and "
    "an independently pinned unsigned held-out and never-train list. No check of list "
    "completeness, verifier command or base commit against external policy.",
    "Prefer pack-qualified IDs: bare names match across packs. Compare last segments, "
    "folding hyphens to underscores, with optional pack or ID prefix.",
    "Require Firecracker and the stated evidence floor. An absent manifest or partial receipt "
    "bundle is incomplete. Contradictions override missing evidence.",
    "Board signature covers all entries; Witness signatures cover execution, not attempt ID, "
    "contributor, evidence level, sandbox kind or dates. Unsigned host telemetry is ignored in sidecars. "
    "Shared patches do not prove copying.",
    "No sequence, milestone, promotion flag or separate entry signature. Require increasing "
    "snapshot times per pack and non-regressing rank one per observed pack/problem; ties allowed. "
    "No withdrawal marker: removed rows are incomplete and a worse leader is refused. "
    "Late additions are warnings. One snapshot cannot establish order or regression. Cannot detect "
    "snapshots not supplied, stale replay or false clocks.",
    "Rows are one-based input positions (0 for a general finding). For removals, "
    "the row is in the prior snapshot. Receipt mismatches refer to the sidecar.",
)
type Record = dict[str, Any]


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("invalid audit input")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _float(token: str) -> float:
    value = float(token)
    _require(math.isfinite(value) and Decimal(token) == Decimal(str(value)))
    return value


def _load(data: bytes, limit: int = MAX_BYTES) -> Any:
    _require(0 < len(data) <= limit)
    text = data.decode("utf-8")
    loads_strict_json(text)  # Duplicate keys and non-standard constants.
    # Check decimal tokens before rounding can hide an edit to signed data.
    return json.loads(text, parse_float=_float)


type Denials = set[tuple[str, str]]


def _parts(name: str) -> tuple[str, str]:
    pieces = name.replace("-", "_").split(":")
    return pieces[0] if len(pieces) > 1 else "", pieces[-1]


def _restricted(denied: Denials, pack: str, problem: str) -> bool:
    prefix, task = _parts(problem)
    return any((scope, task) in denied for scope in ("", pack.replace("-", "_"), prefix))


def _deny(data: bytes, expected: str) -> Denials:
    _require(_digest(data) == expected)
    obj = _load(data)
    _require(type(obj) is dict and set(obj) == {"held_out", "never_train"})
    denied: Denials = set()
    for name in ("held_out", "never_train"):
        ids = obj[name]
        _require(type(ids) is list and len(ids) <= 4096)
        for task in cast(list[str], ids):
            _require(
                type(task) is str
                and len(task) <= 128
                and bool(re.fullmatch(PROBLEM_ID_PATTERN, task))
            )
            denied.add(_parts(task))
    return denied


_BAD = (ValueError, TypeError, KeyError, OverflowError, RecursionError, InvalidOperation)


@contextmanager
def _at_row(number: int) -> Generator[None]:
    try:
        yield
    except _BAD:
        raise Refused(number, "invalid row") from None


def _check_board(
    data: bytes, key: bytes, witnesses: Sequence[bytes], pins: Sequence[Pin], floor: EvidenceLevel
) -> tuple[list[tuple[str, str, VerificationReceipt]], Record]:
    raw: Record = _load(data)
    keys = tuple(dict.fromkeys((key, *witnesses)))
    try:
        ranked_data = verify_board(data, trusted_keys=keys, pins=pins, evidence_floor=floor)
    except Refused as exc:
        if not str(exc).endswith(": ineligible receipt") or floor == EvidenceLevel.UNTESTED:
            raise
        # Authenticate the entire board before diagnosing low evidence. Each row
        # below the requested floor still earns a refusal in audit().
        ranked_data = verify_board(
            data, trusted_keys=keys, pins=pins, evidence_floor=EvidenceLevel.UNTESTED
        )
    ranked: Record = json.loads(ranked_data)
    # verify_board accepts any trusted key in either role. Narrow both roles here.
    signature = bytes.fromhex(raw.pop("signature_hex"))
    entries: list[Record] = raw["entries"]
    raw["entries"] = sorted(entries, key=lambda e: e["receipt"]["receipt_id"])
    _require(verify(key, SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(raw), signature))
    verified: list[tuple[str, str, VerificationReceipt]] = []
    for number, entry in enumerate(entries, 1):
        with _at_row(number):
            r = entry["receipt"]
            _require(bytes.fromhex(r["signer_pubkey_hex"]) in witnesses)
            _require(
                r["host_telemetry"] is None
                and r["failure_reason"] is None
                and r["allow_unsandboxed_reason"] is None
            )
            # Require the writer's full receipt shape, without coercion or omitted defaults.
            encoded = canonical_json_bytes(r)
            parsed = VerificationReceipt.model_validate_json(encoded, strict=True)
            _require(encoded == canonical_json_bytes(parsed.model_dump(mode="json")))
            _require(parsed.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER)
            verified.append((entry["pack_id"], entry["contributor"], parsed))
    return verified, ranked


def _receipt_ids(data: bytes, published: dict[str, bytes], *, partial: bool = False) -> set[str]:
    items = _load(data, MAX_RECEIPTS_BYTES)
    _require(type(items) is list and len(items) <= MAX_ENTRIES * MAX_BOARDS)
    seen: set[str] = set()
    for number, item in enumerate(cast(list[Record], items), 1):
        with _at_row(number):
            _require(type(item) is dict)
            encoded = canonical_json_bytes(item)
            receipt = VerificationReceipt.model_validate_json(encoded, strict=True)
            # LedgerStore encodes UTC as +00:00; the board writer uses Z. Accept both
            # real encodings but no changed numbers or silently defaulted fields.
            _require(
                encoded
                in (
                    canonical_json_bytes(receipt),
                    canonical_json_bytes(receipt.model_dump(mode="json")),
                )
            )
            _require(receipt.receipt_id not in seen)
            seen.add(receipt.receipt_id)
            # Exact equality to the authenticated receipt checks the execution signature,
            # pass, acceptance, metric and all board-only bindings as well.
            public = receipt.model_copy(update={"host_telemetry": None})
            if not partial or receipt.receipt_id in published:
                _require(published.get(receipt.receipt_id) == canonical_json_bytes(public))
    return seen


def _row_number(exc: Exception) -> int:
    # Refused carries no separate index attribute. Never forward its message.
    match = re.match(r"entry ([0-9]+):", str(exc)) if isinstance(exc, Refused) else None
    return int(match[1]) if match else 0


def audit(
    boards: Sequence[bytes | None],
    *,
    board_key: bytes,
    witness_keys: Sequence[bytes],
    pins: Sequence[Pin],
    manifest: bytes | None = None,
    manifest_sha256: str | None = None,
    receipts: bytes | None = None,
    evidence_floor: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    unreadable_manifest: bool = False,
    unreadable_receipts: bool = False,
) -> Record:
    """Refusals dominate missing evidence. Findings contain only fixed codes and indices."""
    _require(1 <= len(boards) <= MAX_BOARDS)
    _require(type(evidence_floor) is EvidenceLevel)
    findings: list[Record] = []

    def note(level: str, code: str, index: int = 0, row: int = 0, *, prior: int = 0) -> None:
        finding: Record = dict(level=level, code=code, snapshot=index, row=row)
        if prior:
            finding["prior_snapshot"] = prior
        findings.append(finding)

    denied: Denials = set()
    if unreadable_manifest:
        note("incomplete", "unreadable_manifest")
    elif manifest is None and manifest_sha256 is None:
        note("incomplete", "missing_split_manifest")
    elif manifest is None or manifest_sha256 is None:
        note("refusal", "unpaired_manifest_pin")
    else:
        try:
            denied = _deny(manifest, manifest_sha256)
        except _BAD:
            note("refusal", "invalid_manifest")

    # Last supplied snapshot per pack: time, input index, receipt to source row.
    history: dict[str, tuple[int, int, dict[str, int]]] = {}
    attribution: dict[str, str] = {}
    attempts: dict[str, tuple[str, str, float]] = {}
    authors: dict[str, str] = {}
    published: dict[str, bytes] = {}
    locations: dict[str, tuple[int, int]] = {}
    executions: dict[str, str] = {}
    best: dict[tuple[str, str], float] = {}
    comparisons = 0
    summaries: list[Record] = []
    for index, data in enumerate(boards, 1):
        if data is None:
            summaries.append(dict(sha256=None, verified=False))
            note("incomplete", "unreadable_snapshot", index)
            continue
        summary: Record = dict(sha256=_digest(data), verified=False)
        summaries.append(summary)
        try:
            verified, ranked = _check_board(data, board_key, witness_keys, pins, evidence_floor)
        except _BAD as exc:
            note("refusal", "invalid_board", index, _row_number(exc))
            continue
        now = ranked["snapshot_time"]
        summary.update(verified=True, snapshot_time=now, entries=ranked["count"])
        current: dict[str, dict[str, int]] = {}
        for number, (pack, contributor, r) in enumerate(verified, 1):
            problem, patch, rid = r.problem_id, r.patch_sha256, r.receipt_id
            # Guaranteed by verify_board and its required Witness signature.
            assert patch is not None and r.metric_value is not None and r.signature_hex is not None
            previous, _, prior_rows = history.get(pack, (-1, 0, {}))
            if pack not in current and now <= previous:
                note("refusal", "snapshot_order", index)
            current.setdefault(pack, {})[rid] = number
            locations.setdefault(rid, (index, number))
            if (
                previous >= 0
                and rid not in prior_rows
                and r.verified_at < datetime.fromtimestamp(previous, UTC)
            ):
                note("warning", "late_receipt", index, number)
            if r.evidence_level < evidence_floor:
                note("refusal", "below_evidence_floor", index, number)
            if _restricted(denied, pack, problem):
                note("refusal", "restricted_task", index, number)
            binding = (problem, patch, r.metric_value)
            if attempts.setdefault(r.attempt_id, binding) != binding:
                note("refusal", "attempt_conflict", index, number)
            if rid in attribution and attribution[rid] != contributor:
                note("warning", "attribution_changed", index, number)
            elif rid not in attribution and authors.setdefault(patch, contributor) != contributor:
                note("warning", "patch_multiple_contributors", index, number)
            attribution[rid] = contributor
            # The Witness signature does not bind attempt_id, and receipt_id
            # excludes verified_at and duration. Check both across snapshots.
            if executions.setdefault(r.signature_hex, rid) != rid:
                note("refusal", "execution_rebound", index, number)
            encoded = canonical_json_bytes(r)
            if published.setdefault(rid, encoded) != encoded:
                note("refusal", "receipt_changed", index, number)
        for pack, rows in current.items():
            if pack in history:
                _, prior_index, prior_rows = history[pack]
                for rid, number in prior_rows.items():
                    if rid not in rows:
                        # Unexplained omission: never certify it as consistent.
                        note("incomplete", "row_removed", index, number, prior=prior_index)
            history[pack] = (now, index, rows)
        leaders: set[tuple[str, str]] = set()
        for row in ranked["rows"]:
            pair = (row["pack_id"], row["problem_id"])
            if row["rank"] != 1 or pair in leaders:
                continue
            leaders.add(pair)
            metric = row["metric"]
            if pair in best:
                comparisons += 1
                worse = (
                    metric > best[pair] if row["direction"] == "minimize" else metric < best[pair]
                )
                if worse:
                    note(
                        "refusal",
                        "frontier_regression",
                        index,
                        current[row["pack_id"]][row["receipt_id"]],
                    )
                    continue
            best[pair] = metric

    if unreadable_receipts:
        note("incomplete", "unreadable_receipts")
    elif receipts is not None:
        try:
            supplied = _receipt_ids(receipts, published, partial=None in boards)
            for rid, location in locations.items():
                if rid not in supplied:
                    note("incomplete", "missing_receipts", *location)
        except _BAD as exc:
            note("refusal", "receipt_mismatch", row=_row_number(exc))
    levels = {f["level"] for f in findings}
    verdict = (
        "REFUSED"
        if "refusal" in levels
        else "INCOMPLETE"
        if "incomplete" in levels
        else "CONSISTENT"
    )
    return dict(
        verdict=verdict,
        evidence_floor=evidence_floor.name,
        findings=findings,
        snapshots=summaries,
        frontier_comparisons=comparisons,
        manifest_sha256=None if manifest is None else _digest(manifest),
        receipts_sha256=None if receipts is None else _digest(receipts),
        policy_sha256=_digest(
            canonical_json_bytes(
                [
                    board_key.hex(),
                    [k.hex() for k in witness_keys],
                    pins,
                    manifest_sha256,
                    evidence_floor,
                ]
            )
        ),
        limits=LIMITS,
    )


def render(report: Record) -> dict[str, bytes]:
    lines = [
        f"# Arena audit: {report['verdict']}",
        "",
        f"Evidence floor: {report['evidence_floor']}",
        f"Frontier comparisons: {report['frontier_comparisons']}",
        "",
    ]
    for i, summary in enumerate(report["snapshots"], 1):
        lines.append(f"- Snapshot {i}: `{summary['sha256']}` verified: {summary['verified']}")
    for field in ("policy_sha256", "manifest_sha256", "receipts_sha256"):
        lines.append(f"- {field}: `{report[field] or 'not supplied'}`")
    lines.extend(["", "## Findings (0 means no specific snapshot or row)", ""])
    lines.extend(
        f"- {f['level']}: {f['code']} (snapshot {f['snapshot']}, row {f['row']}"
        + (f" of prior snapshot {f['prior_snapshot']}" if "prior_snapshot" in f else "")
        + ")"
        for f in report["findings"]
    )
    lines.extend(["", "## Scope", "", *LIMITS, ""])
    return {
        "audit.json": canonical_json_bytes(report) + b"\n",
        "AUDIT.md": "\n".join(lines).encode(),
    }


_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK


@contextmanager
def _parent(path: Path) -> Generator[int]:
    _require(bool(path.name) and ".." not in path.parts and "\0" not in str(path))
    fd = os.open(path.anchor or ".", _DIR)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def read_input(path: Path, limit: int = MAX_BYTES) -> bytes:
    with _parent(path) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            info = os.fstat(fd)
            _require(stat.S_ISREG(info.st_mode) and info.st_size <= limit)
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(limit + 1)
            _require(len(data) == info.st_size and os.fstat(fd).st_mtime_ns == info.st_mtime_ns)
            return data
        finally:
            os.close(fd)


def publish(output: Path, report: Record) -> None:
    """Linux, trusted output parent. Never remove a potentially replaced staging name."""
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError
        stage = ".audit-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, _DIR, dir_fd=parent)
        try:
            for name, data in render(report).items():
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as dest:
                    dest.write(data)
                    dest.flush()
                    os.fsync(dest.fileno())
            os.fsync(folder)
            _require(
                os.path.samestat(
                    os.fstat(folder), os.stat(stage, dir_fd=parent, follow_symlinks=False)
                )
            )
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
