"""Offline stability check for ledger VerificationReceipt JSON, not promotion authority.

The caller claims one pack per batch and task_id == signed problem_id. Candidate
means signed patch_sha256. PASS means repeatability, not benchmark success or
trusted sandbox provenance. Daemon identities are not physical host identities;
no kernel version is recorded. Only hashes of caller and task labels enter the reports.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import stat
from collections import Counter, defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median

from swarmlab.adapters.eval_client import unique_json_object
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.contracts.models import (
    VerificationReceipt,
    signed_outcome_for,
    verify_receipt_signature,
)

MAX_RECEIPTS = 1024
MAX_BYTES = 256 * 1024
MAX_BATCH_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class Limits:
    """Exact primary score by default; tolerate up to 2x scheduling noise in wall time.

    Relative spread = range / abs(mean); relative variance = population variance
    / mean**2. Nonconstant scores with zero mean always drift. For a timing-based
    primary score, explicitly choose both tolerances for the benchmark.
    """

    relative_spread: float = 0.0
    relative_variance: float = 0.0
    wall_ratio: float = 2.0

    def __post_init__(self) -> None:
        for value in (self.relative_spread, self.relative_variance, self.wall_ratio):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid limit")
        if self.wall_ratio < 1:
            raise ValueError("invalid wall ratio")


@contextmanager
def _directory(path: Path) -> Generator[int]:
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    if ".." in path.parts:
        raise ValueError("parent traversal")
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path, remaining: int) -> bytes:
    limit = min(MAX_BYTES, remaining)
    with _directory(path.parent) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("not regular")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(limit + 1)
        finally:
            os.close(fd)
    if len(raw) > limit:
        raise ValueError("receipt budget exceeded")
    return raw


def _publish(parent: int, name: str, data: bytes) -> None:
    tmp = ".audit-" + secrets.token_hex(16)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
        os.link(tmp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
    finally:
        os.unlink(tmp, dir_fd=parent)
    os.fsync(parent)


def _integer(token: str) -> int:
    if len(token.lstrip("-")) > 19:
        raise ValueError("oversized integer")
    return int(token)


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite number")
    return value


def _parse(raw: bytes) -> VerificationReceipt:
    # Reject duplicate keys and overflow before Pydantic. Strict JSON mode
    # accepts wire datetimes and enum values but not numeric strings or bools.
    try:
        obj: object = json.loads(
            raw.decode("utf-8"),
            parse_constant=_number,
            parse_float=_number,
            parse_int=_integer,
            object_pairs_hook=unique_json_object,
        )
        return VerificationReceipt.model_validate_json(
            json.dumps(obj, allow_nan=False), strict=True
        )
    except (ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid receipt") from exc


@dataclass(frozen=True)
class Group:
    task_id_sha256: str
    candidate_sha256: str
    command_sha256: list[str]
    replayed_from_base_sha_sha256: list[str]
    environment_digest_sha256: list[str]
    security_acceptance: list[bool]
    signature_sha256: list[str]
    consistent_outcome: str | None
    verified_rows: int
    distinct_nonces: int
    daemons: int
    signing_keys: int
    outcomes: dict[str, int]
    scores: int
    score_min: float | None
    score_max: float | None
    signed_wall_count: int
    findings: list[str]


@dataclass(frozen=True)
class Report:
    status: str
    caller_pack_id_sha256: str
    limits: Limits
    receipts: int
    unverified_verdicts: dict[str, int]
    findings: list[str]
    groups: list[Group]
    scope: str = (
        "Caller claims pack and task mapping (task_id = problem_id). "
        "Candidate = patch_sha256. Score = metric_value. Signed wall = verify_wall_s "
        "or median timing_samples_s. VM duration_seconds is unsigned. "
        "Host identity and kernel version unavailable; daemon count is not host count. "
        "Unverified verdict counts are unsigned claims. PASS measures stability only. "
        "Cannot detect omitted receipts or check command or base against a pack lock. "
        "Base and environment hashes cover UTF-8 text; signature hashes cover raw bytes. "
        "The report is complete only with audit.md matching the audit.json hash."
    )

    @property
    def exit_code(self) -> int:
        if self.status == "PASS":
            return 0
        return 3 if self.findings == ["NOT_ENOUGH_REPLAYS"] else 1

    def write(self, directory: Path) -> None:
        """Publish each report once in an existing directory, Markdown last."""
        data = json.dumps(asdict(self), allow_nan=False, sort_keys=True, indent=2) + "\n"
        lines = [
            f"# Witness audit: {self.status} (stability only)",
            "",
            f"`audit.json` SHA-256: `{sha256_text(data)}`",
            "",
            self.scope,
            "",
            f"Receipts: {self.receipts}. Unverified: {sum(self.unverified_verdicts.values())}.",
            f"Findings: {', '.join(self.findings) or 'none'}.",
            "",
            f"Limits: relative spread {self.limits.relative_spread}, relative variance "
            f"{self.limits.relative_variance}, wall ratio {self.limits.wall_ratio}.",
            "",
            "| Task hash | Candidate | Nonces | Daemons | Consistent outcome | Pass / fail / timeout | Signed walls | Findings |",
            "|---|---|---:|---:|---|---|---:|---|",
        ]
        for group in self.groups:
            counts = " / ".join(str(group.outcomes.get(k, 0)) for k in ("pass", "fail", "timeout"))
            lines.append(
                f"| `{group.task_id_sha256}` | `{group.candidate_sha256}` | "
                f"{group.distinct_nonces} | {group.daemons} | {group.consistent_outcome or 'mixed'} | {counts} | "
                f"{group.signed_wall_count} | {', '.join(group.findings) or 'none'} |"
            )
        with _directory(directory) as parent:
            # Avoid a partial pair on ordinary collisions. link remains the exclusive
            # publication primitive even if another publisher races this check.
            for name in ("audit.md", "audit.json"):
                try:
                    os.stat(name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise FileExistsError("report already exists")
            _publish(parent, "audit.json", data.encode())
            _publish(parent, "audit.md", ("\n".join(lines) + "\n").encode())


def _score_checks(scores: list[Fraction], limits: Limits) -> list[str]:
    if not scores or min(scores) == max(scores):
        return []
    mean = sum(scores, Fraction()) / len(scores)
    variance = sum(((s - mean) ** 2 for s in scores), Fraction()) / len(scores)
    flags: list[str] = []
    if max(scores) - min(scores) > Fraction(limits.relative_spread) * abs(mean):
        flags.append("SCORE_SPREAD")
    if variance > Fraction(limits.relative_variance) * mean * mean:
        flags.append("SCORE_VARIANCE")
    return flags


def _compare(task: str, patch: str, rows: list[VerificationReceipt], limits: Limits) -> Group:
    # Fractions avoid overflow, underflow and order-dependent cancellation.
    flags: list[str] = []
    outcomes = Counter(signed_outcome_for(r.verdict) for r in rows)
    distinct_nonces = len({r.request_nonce for r in rows})
    if distinct_nonces < 2:
        flags.append("NOT_ENOUGH_REPLAYS")
    if "pass" in outcomes and "fail" in outcomes:
        flags.append("FLAKY_VERDICT")
    if "timeout" in outcomes:
        flags.append("TIMEOUT")
    if len({r.command_sha256 for r in rows}) > 1:
        flags.append("COMMAND_MISMATCH")
    if len({r.replayed_from_base_sha for r in rows}) > 1:
        flags.append("BASE_MISMATCH")
    if len({r.environment_digest for r in rows}) > 1:
        flags.append("ENVIRONMENT_SKEW")
    if len({r.security_acceptance for r in rows}) > 1:
        flags.append("SECURITY_ACCEPTANCE_SKEW")
    if len({r.hostile_set_sha256 for r in rows}) > 1:
        flags.append("HOSTILE_SET_SKEW")
    scores = [Fraction(r.metric_value) for r in rows if r.metric_value is not None]
    if scores and len(scores) != len(rows):
        flags.append("SCORE_COVERAGE_SKEW")
    flags.extend(_score_checks(scores, limits))
    wall: list[Fraction] = []
    for r in rows:
        if "verify_wall_s" in r.metrics:
            wall.append(Fraction(r.metrics["verify_wall_s"]))
        elif r.timing_samples_s:
            wall.append(median([Fraction(x) for x in r.timing_samples_s]))
    if wall and len(wall) != len(rows):
        flags.append("WALL_COVERAGE_SKEW")
    ratio = Fraction(limits.wall_ratio)
    if wall and (min(wall) <= 0 or max(wall) > min(wall) * ratio):
        flags.append("SIGNED_WALL_OUTLIER")
    durations = [Fraction(r.duration_seconds) for r in rows]
    if max(durations) > min(durations) * ratio:
        flags.append("UNSIGNED_DURATION_OUTLIER")
    return Group(
        task_id_sha256=sha256_text(task),
        candidate_sha256=patch,
        command_sha256=sorted({r.command_sha256 for r in rows if r.command_sha256}),
        replayed_from_base_sha_sha256=sorted({sha256_text(r.replayed_from_base_sha) for r in rows}),
        environment_digest_sha256=sorted({sha256_text(r.environment_digest) for r in rows}),
        security_acceptance=sorted({r.security_acceptance for r in rows}),
        signature_sha256=sorted(
            {
                hashlib.sha256(bytes.fromhex(r.signature_hex)).hexdigest()
                for r in rows
                if r.signature_hex
            }
        ),
        consistent_outcome=next(iter(outcomes)) if len(outcomes) == 1 else None,
        verified_rows=len(rows),
        distinct_nonces=distinct_nonces,
        daemons=len({r.daemon_id for r in rows}),
        signing_keys=len({r.signer_pubkey_hex for r in rows}),
        outcomes={key: n for key, n in outcomes.items() if key is not None},
        scores=len(scores),
        score_min=float(min(scores)) if scores else None,
        score_max=float(max(scores)) if scores else None,
        signed_wall_count=len(wall),
        findings=sorted(flags),
    )


def audit(
    paths: Sequence[Path], *, pack_id: str, pins: Mapping[str, str], limits: Limits = Limits()
) -> Report:
    """Require exact daemon-to-public-key pins, not just registry membership."""
    if not pack_id.strip() or not pins or len(paths) > MAX_RECEIPTS or len(pins) > MAX_RECEIPTS:
        raise ValueError("invalid audit configuration")
    for daemon, key in pins.items():
        if not daemon.strip() or not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("invalid daemon pin")
    rows: dict[tuple[str, str], list[VerificationReceipt]] = defaultdict(list)
    flags: set[str] = set()
    unverified: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    runs: set[tuple[str, str]] = set()
    remaining = MAX_BATCH_BYTES
    for path in paths:
        raw = _read(path, remaining)
        remaining -= len(raw)
        r = _parse(raw)
        for label, value in (
            ("UNSIGNED_RECEIPT_ID", r.receipt_id),
            ("NONCE", r.request_nonce),
            ("SIGNATURE", r.signature_hex),
        ):
            if value is not None:
                if (label, value) in seen:
                    flags.add("DUPLICATE_" + label)
                seen.add((label, value))
        if not receipt_id_matches_content(r):
            flags.add("UNSIGNED_RECEIPT_ID_MISMATCH")
        if signed_outcome_for(r.verdict) is None:
            unverified[r.verdict.value] += 1
            flags.add("UNSIGNED_VERDICT")
            continue
        if not (
            r.daemon_id
            and r.run_id
            and pins.get(r.daemon_id) == r.signer_pubkey_hex
            and r.patch_sha256
            and verify_receipt_signature(r, trusted_pubkeys=pins, require_signed=True)
        ):
            unverified[r.verdict.value] += 1
            flags.add("SIGNATURE_REFUSED")
            continue
        # worker_daemon._verify_jailed uses a fresh VM ID per verification.
        # Require equivalent run separation from external one-shot runners.
        run = (r.daemon_id, r.run_id)
        if run in runs:
            flags.add("DUPLICATE_DAEMON_RUN")
        runs.add(run)
        rows[r.problem_id, r.patch_sha256].append(r)
    groups = [_compare(task, patch, group, limits) for (task, patch), group in sorted(rows.items())]
    if not paths:
        flags.add("NOT_ENOUGH_REPLAYS")
    for group in groups:
        flags.update(group.findings)
    return Report(
        "DRIFT_DETECTED" if flags else "PASS",
        sha256_text(pack_id),
        limits,
        len(paths),
        dict(unverified),
        sorted(flags),
        groups,
    )
