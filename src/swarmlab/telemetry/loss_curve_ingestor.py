"""Build the loss-curve and decision-inbox page from run artifacts.

Input files:

- ``--episodes``: JSONL, one :class:`Episode` per attempt, in the order the attempts ran. Each
  row holds the cost of that attempt alone. The ingestor adds the costs up, failures included.
- ``--receipts``: JSONL, one Witness ``VerificationReceipt`` per line. A row names its receipt
  in ``receipt_id``, and its ``point_id`` is then the receipt's ``attempt_id``.
- ``--inbox``: one JSON object with the fields of ``DecisionInbox``: ``items``, ``capacity``.
- ``--apply-receipts``: JSONL, one :class:`AppliedReceipt` per line, oldest first. ``receipt``
  is the object that the page copied.

Evidence:

- A receipt decides the score, verdict and evidence level. A row that claims otherwise is refused.
- With ``--receipts``, every named receipt must be in the file and every receipt in the file must
  be named by one row, so a receipt cannot be left out unnoticed.
- Without a receipt in hand, a pass is self-reported. It can be at most E2 LIMITED and cannot
  claim an accepted sandbox. Rows above that are refused, not lowered.
- Without ``--receipts``, two rows still cannot name the same receipt.
- Receipt ids must match their content. Every signature present must be valid, whatever the
  verdict. Evidence above E2 and an accepted sandbox need one. Without ``--witness-pubkey`` that
  shows the receipt is intact, not who signed it, and the page says so. With it, every pass must be signed, and every
  signature must come from a trusted key. Unsigned failures are allowed: they claim no score.
- The signature covers the patch digest, not the attempt id. Attempts are not an input here, so
  the link between the two is not checked.

A cost that is absent or null was not metered. It is never read as zero, and must then be absent
from the whole series. A negative cost is refused even where it rounds to zero.
Any problem refuses the whole input: nothing is skipped or repaired.
Errors name the input, the line and a fixed reason, and never repeat file content.

Decision receipts are unsigned. Whoever writes the ``--apply-receipts`` file decides, so it needs
the same protection as the decisions themselves.

No clock is read. The page date is ``--as-of``, by default the latest time in the inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from swarmlab.contracts import (
    EvidenceLevel,
    Verdict,
    VerificationReceipt,
    receipt_id_matches_content,
)
from swarmlab.contracts.invariants import receipt_supported_by
from swarmlab.telemetry.limits import read_artifact
from swarmlab.telemetry.loss_curve_inbox import (
    MAX_ARMS,
    MAX_POINTS,
    MAX_POINTS_PER_SERIES,
    Cost,
    DashboardError,
    DecisionInbox,
    DecisionItem,
    DecisionReceipt,
    Evidence,
    FrontierPoint,
    FrontierSeries,
    Id,
    Label,
    LossCurveDashboard,
    MetricSpec,
    Note,
    RunKind,
    Score,
    Time,
    apply_receipt,
    export_dashboard,
)
from swarmlab.telemetry.phase1_packager import MAX_JSON_BYTES, strict_object

MAX_FILES = 16  # Per option.
MAX_EPISODE_FILE_BYTES = 8 * 1024 * 1024
MAX_EPISODE_LINE_BYTES = 16 * 1024
MAX_RECEIPT_FILE_BYTES = 32 * 1024 * 1024
MAX_RECEIPT_LINE_BYTES = 256 * 1024
MAX_LOG_FILE_BYTES = 4 * 1024 * 1024
MAX_LOG_LINE_BYTES = 8 * 1024
MAX_LOG_LINES = 2048

_HEX64 = re.compile(r"[0-9a-f]{64}")


class IngestError(DashboardError):
    """The artifacts cannot be shown honestly. The message never repeats file content."""


# Rows ----------------------------------------------------------------------


class _Row(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class EpisodeKind(StrEnum):
    REPEAT = "repeat"
    TRANSFER = "transfer"


_RUN_KIND = {
    EpisodeKind.REPEAT: RunKind.REPEAT_TASK,
    EpisodeKind.TRANSFER: RunKind.TRANSFER,
}


def _not_negative(value: object) -> object:
    # -1e-500 is read as -0.0, which is not below zero. Only the sign still shows what it was.
    if isinstance(value, float) and math.copysign(1.0, value) < 0:
        raise ValueError("a cost cannot be negative")
    return value


AttemptCost = Annotated[Cost, BeforeValidator(_not_negative)]


class Episode(_Row):
    """One attempt. Costs are for this attempt alone, not cumulative."""

    point_id: Id
    arm_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")]
    run_kind: EpisodeKind
    metric: MetricSpec
    verdict: Verdict
    model_version: Label = "unspecified"
    problem_id: Id | None = None
    score: Score | None = None
    evidence_level: Evidence | None = None
    security_acceptance: bool | None = None
    receipt_id: Id | None = None
    usd: AttemptCost | None = None
    wall_s: AttemptCost | None = None
    tokens: Annotated[int, Field(ge=0, le=10**15)] | None = None
    recorded_at: Time | None = None
    note: Note = ""


class AppliedReceipt(_Row):
    """A decision receipt copied from the page, and when it was applied."""

    at: Time
    receipt: dict[str, object]
    note: Note = ""


# Reading -------------------------------------------------------------------


def _reason(error: ValidationError, *models: type[BaseModel]) -> str:
    """Field names of ``models`` and fixed messages. An unknown key is input, so not repeated."""
    known = {name for model in models for name in model.model_fields}
    details = error.errors(include_url=False, include_input=False, include_context=False)
    reasons = set[str]()
    for detail in details:
        name = detail["loc"][0] if detail["loc"] else None
        where = f"{name}: " if name in known else ""
        reasons.add(where + detail["msg"].removeprefix("Value error, "))
    return "; ".join(sorted(reasons)[:4])


def _decode[M: BaseModel](model: type[M], data: bytes, where: str) -> tuple[M, dict[str, object]]:
    """The validated record, and the plain object it came from."""
    try:
        # Refuses duplicate keys and infinities, which pydantic accepts.
        raw = strict_object(data, where)
    except ValueError as error:
        raise IngestError(str(error)) from None
    try:
        return model.model_validate_json(data, strict=True), raw
    except ValidationError as error:
        raise IngestError(f"{where}: {_reason(error, model)}") from None
    except OverflowError:  # Pydantic lets this one out of a validator.
        raise IngestError(f"{where}: a time or number is out of range") from None


def _parse[M: BaseModel](model: type[M], data: bytes, where: str) -> M:
    return _decode(model, data, where)[0]


def _read(path: Path, limit: int, role: str) -> bytes:
    try:
        return read_artifact(path.parent, Path(path.name), limit)
    except OSError:
        raise IngestError(f"{role}: unreadable") from None
    except ValueError as error:
        raise IngestError(f"{role}: {error}") from None


def _lines(
    data: bytes, role: str, *, max_lines: int, max_bytes: int
) -> Iterator[tuple[str, bytes]]:
    """Each line with its position. A blank line is not JSON, so the parser refuses it."""
    if not data:
        return
    body = data.removesuffix(b"\n")
    if body.count(b"\n") >= max_lines:
        raise IngestError(f"{role}: more than {max_lines} lines")
    for number, line in enumerate(body.split(b"\n"), 1):
        where = f"{role} line {number}"
        if len(line) > max_bytes:
            raise IngestError(f"{where}: longer than {max_bytes} bytes")
        yield where, line


def parse_episodes(data: bytes, role: str = "episodes") -> tuple[Episode, ...]:
    lines = _lines(data, role, max_lines=MAX_POINTS, max_bytes=MAX_EPISODE_LINE_BYTES)
    episodes = tuple(_parse(Episode, line, where) for where, line in lines)
    if not episodes:
        raise IngestError(f"{role}: no records")
    return episodes


def parse_receipts(data: bytes, role: str = "receipts") -> tuple[VerificationReceipt, ...]:
    """Decode receipts and check that each id matches the content. Signatures come later."""
    receipts = list[VerificationReceipt]()
    lines = _lines(data, role, max_lines=MAX_POINTS, max_bytes=MAX_RECEIPT_LINE_BYTES)
    for where, line in lines:
        receipt, raw = _decode(VerificationReceipt, line, where)
        # Pydantic reads a JSON boolean as an evidence level, even in strict mode.
        if isinstance(raw.get("evidence_level"), bool):
            raise IngestError(f"{where}: evidence_level is a boolean")
        if receipt.verified_at.utcoffset() is None:
            raise IngestError(f"{where}: verified_at has no timezone")
        try:
            receipt.verified_at.astimezone(UTC)
        except OverflowError:
            raise IngestError(f"{where}: verified_at is out of range") from None
        # A huge JSON integer becomes infinity here. The id covers every number but the duration.
        if not math.isfinite(receipt.duration_seconds):
            raise IngestError(f"{where}: duration_seconds is not finite")
        try:
            matches = receipt_id_matches_content(receipt)
        except ValueError:
            raise IngestError(f"{where}: a number is not finite") from None
        if not matches:
            raise IngestError(f"{where}: receipt_id does not match the content")
        receipts.append(receipt)
    return tuple(receipts)


def parse_receipt_log(data: bytes, role: str = "apply-receipts") -> tuple[AppliedReceipt, ...]:
    lines = _lines(data, role, max_lines=MAX_LOG_LINES, max_bytes=MAX_LOG_LINE_BYTES)
    return tuple(_parse(AppliedReceipt, line, where) for where, line in lines)


# Curves --------------------------------------------------------------------


def _index_receipts(
    receipts: Iterable[VerificationReceipt], pubkeys: Sequence[str]
) -> dict[str, VerificationReceipt]:
    if not all(_HEX64.fullmatch(key) for key in pubkeys):
        raise IngestError("witness-pubkey: expected 64 lowercase hex characters")
    index, nonces = dict[str, VerificationReceipt](), set[str]()
    for number, receipt in enumerate(receipts, 1):
        where = f"receipt {number}"
        if receipt.receipt_id in index:
            raise IngestError(f"{where}: duplicate receipt_id")
        # One signed replay cannot back two attempts under different receipt ids.
        if receipt.request_nonce is not None:
            if receipt.request_nonce in nonces:
                raise IngestError(f"{where}: reuses the Witness replay of another receipt")
            nonces.add(receipt.request_nonce)
        needed = (
            receipt.security_acceptance
            or receipt.evidence_level > EvidenceLevel.LIMITED
            or (bool(pubkeys) and receipt.verdict is Verdict.PASS)
        )
        signed = receipt.signature_hex is not None
        if (needed and not signed) or not receipt_supported_by(receipt, tuple(pubkeys) or None):
            raise IngestError(f"{where}: no valid Witness signature")
        index[receipt.receipt_id] = receipt
    return index


def unpinned_note(receipts: Iterable[VerificationReceipt], pubkeys: Sequence[str]) -> Iterator[str]:
    """A note for the page if evidence above E2 rests on signatures by keys nobody named."""
    count = sum(receipt.evidence_level > EvidenceLevel.LIMITED for receipt in receipts)
    if count and not pubkeys:
        yield f"Witness keys are not pinned: {count} receipts above E2 are signed by unchecked keys."


def _check_claims(row: Episode, receipt: VerificationReceipt, where: str) -> None:
    claims: tuple[tuple[str, object, object], ...] = (
        ("point_id", row.point_id, receipt.attempt_id),
        ("verdict", row.verdict, receipt.verdict),
        ("problem_id", row.problem_id, receipt.problem_id),
        ("score", row.score, receipt.metric_value),
        ("evidence_level", row.evidence_level, receipt.evidence_level),
        ("security_acceptance", row.security_acceptance, receipt.security_acceptance),
    )
    for name, claimed, actual in claims:
        if claimed is not None and claimed != actual:
            raise IngestError(f"{where}: {name} disagrees with the receipt")


@dataclass
class _Series:
    """Rows of one arm, model and run kind, with the costs added up so far."""

    first: Episode
    points: list[FrontierPoint] = field(default_factory=list[FrontierPoint])
    usd: list[float] = field(default_factory=list[float])
    wall_s: list[float] = field(default_factory=list[float])
    tokens: int = 0
    problem_id: str | None = None
    last_time: datetime | None = None
    pubkeys: tuple[str, ...] = ()

    def add(self, row: Episode, receipt: VerificationReceipt | None, where: str) -> None:
        if len(self.points) >= MAX_POINTS_PER_SERIES:
            raise IngestError(f"{where}: more than {MAX_POINTS_PER_SERIES} attempts in one series")
        if row.recorded_at is not None:
            if self.last_time is not None and row.recorded_at < self.last_time:
                raise IngestError(f"{where}: recorded_at goes back within its series")
            self.last_time = row.recorded_at
        for axis in ("usd", "wall_s", "tokens"):
            if (getattr(row, axis) is None) != (getattr(self.first, axis) is None):
                raise IngestError(f"{where}: {axis} is metered for only part of its series")
        # A correctly rounded sum of the whole prefix, so no error builds up and it never falls.
        self.usd.append(row.usd or 0.0)
        self.wall_s.append(row.wall_s or 0.0)
        self.tokens += row.tokens or 0
        usd = None if row.usd is None else math.fsum(self.usd)
        wall_s = None if row.wall_s is None else math.fsum(self.wall_s)
        tokens = None if row.tokens is None else self.tokens
        try:
            if receipt is not None:
                point = FrontierPoint.from_receipt(
                    receipt,
                    usd=usd,
                    wall_s=wall_s,
                    tokens=tokens,
                    note=row.note,
                    trusted_pubkeys=self.pubkeys or None,
                )
            else:
                point = FrontierPoint(
                    point_id=row.point_id,
                    verdict=row.verdict,
                    score=row.score,
                    evidence_level=row.evidence_level or EvidenceLevel.UNTESTED,
                    receipt_id=row.receipt_id,
                    usd=usd,
                    wall_s=wall_s,
                    tokens=tokens,
                    note=row.note,
                )
        except ValidationError as error:
            raise IngestError(f"{where}: {_reason(error, FrontierPoint)}") from None
        except DashboardError as error:
            raise IngestError(f"{where}: {error}") from None
        self.points.append(point)

    def build(self) -> FrontierSeries:
        row, kind = self.first, _RUN_KIND[self.first.run_kind]
        # Model names can hold characters that ids cannot, so the id carries a digest.
        model = hashlib.sha256(row.model_version.encode()).hexdigest()[:8]
        try:
            return FrontierSeries(
                series_id=f"{row.arm_id}:{kind.value}:{model}",
                run_kind=kind,
                ablation_group=row.arm_id,
                model_version=row.model_version,
                metric=row.metric,
                points=tuple(self.points),
            )
        except ValidationError as error:
            raise IngestError(f"a series: {_reason(error, FrontierSeries)}") from None


def build_series(
    episodes: Sequence[Episode],
    receipts: Sequence[VerificationReceipt] | None = None,
    *,
    witness_pubkeys: Sequence[str] = (),
) -> tuple[FrontierSeries, ...]:
    """Group attempts into curves, in order of first appearance.

    ``receipts=None`` means there are none to check against. An empty sequence means the file was
    empty, so any row that names a receipt is refused.
    """
    if len(episodes) > MAX_POINTS:
        raise IngestError(f"episodes: more than {MAX_POINTS} attempts")
    if receipts is not None and len(receipts) > MAX_POINTS:
        raise IngestError(f"receipts: more than {MAX_POINTS} records")
    index = _index_receipts(receipts or (), witness_pubkeys)
    groups = dict[tuple[EpisodeKind, str, str], _Series]()
    metrics = dict[EpisodeKind, MetricSpec]()
    problem_kinds = dict[str, EpisodeKind]()
    points, used, arms = set[str](), set[str](), set[tuple[str, str]]()
    for number, row in enumerate(episodes, 1):
        where = f"episode {number}"
        if row.point_id in points:
            raise IngestError(f"{where}: duplicate point_id")
        points.add(row.point_id)

        metric = metrics.setdefault(row.run_kind, row.metric)
        if row.metric.direction is not metric.direction:
            raise IngestError(f"{where}: {row.run_kind.value} rows mix metric directions")
        if row.metric != metric:
            raise IngestError(f"{where}: {row.run_kind.value} rows mix metrics")

        receipt = None
        if row.receipt_id is not None:
            if row.receipt_id in used:
                raise IngestError(f"{where}: its receipt is already used")
            used.add(row.receipt_id)
            receipt = index.get(row.receipt_id)
            if receipts is not None and receipt is None:
                raise IngestError(f"{where}: its receipt is not in the receipts")
        if row.verdict is not Verdict.PASS and row.score is not None:
            raise IngestError(f"{where}: only a pass has a verified score")
        if receipt is not None:
            _check_claims(row, receipt, where)
        elif row.security_acceptance or (row.evidence_level or 0) > EvidenceLevel.LIMITED:
            raise IngestError(f"{where}: evidence above E2 LIMITED needs its Witness receipt")

        arms.add((row.arm_id, row.model_version))
        if len(arms) > MAX_ARMS:
            raise IngestError(f"{where}: more than {MAX_ARMS} pairs of arm and model version")
        key = (row.run_kind, row.arm_id, row.model_version)
        group = groups.setdefault(key, _Series(row, pubkeys=tuple(witness_pubkeys)))
        problem = receipt.problem_id if receipt is not None else row.problem_id
        if problem is not None:
            if problem_kinds.setdefault(problem, row.run_kind) is not row.run_kind:
                raise IngestError(f"{where}: one problem is both repeat and transfer")
            if row.run_kind is EpisodeKind.REPEAT:
                if group.problem_id not in (None, problem):
                    raise IngestError(f"{where}: a repeat series holds more than one problem")
                group.problem_id = problem
        group.add(row, receipt, where)
    if receipts is not None and len(used) != len(index):
        raise IngestError(f"receipts: {len(index) - len(used)} not named by any episode")
    return tuple(group.build() for group in groups.values())


# Decisions -----------------------------------------------------------------


def apply_receipt_log(inbox: DecisionInbox, log: Sequence[AppliedReceipt]) -> DecisionInbox:
    """Apply copied receipts in order. The first stale, replayed or late one refuses the log."""
    last: datetime | None = None
    for number, entry in enumerate(log, 1):
        where = f"decision receipt {number}"
        if last is not None and entry.at < last:
            raise IngestError(f"{where}: older than the one before it")
        last = entry.at
        try:
            inbox = apply_receipt(inbox, json.dumps(entry.receipt), at=entry.at, note=entry.note)
        except ValidationError as error:
            reason = _reason(error, DecisionReceipt, DecisionItem, DecisionInbox)
            raise IngestError(f"{where}: {reason}") from None
        except ValueError as error:
            raise IngestError(f"{where}: {error}") from None
    return inbox


# Dashboard -----------------------------------------------------------------


def _times(
    episodes: Iterable[Episode],
    receipts: Iterable[VerificationReceipt],
    inbox: DecisionInbox,
) -> Iterator[datetime]:
    yield from (row.recorded_at for row in episodes if row.recorded_at is not None)
    yield from (receipt.verified_at for receipt in receipts)
    for item in inbox.items:  # Applied receipts are already in last_transition_ts.
        yield item.last_transition_ts or item.created_at


def _files(paths: Sequence[Path], limit: int, role: str) -> Iterator[tuple[str, bytes]]:
    if len(paths) > MAX_FILES:
        raise IngestError(f"{role}: more than {MAX_FILES} files")
    for number, path in enumerate(paths, 1):
        name = f"{role} file {number}"
        yield name, _read(path, limit, name)


def ingest(
    episodes: Sequence[Path],
    *,
    title: str,
    source: str,
    receipts: Sequence[Path] = (),
    inbox: Path | None = None,
    receipt_log: Path | None = None,
    as_of: datetime | None = None,
    witness_pubkeys: Sequence[str] = (),
) -> LossCurveDashboard:
    """Read every artifact and return a validated dashboard, or refuse all of them."""
    if receipt_log is not None and inbox is None:
        raise IngestError("apply-receipts: needs an inbox")
    if witness_pubkeys and not receipts:
        raise IngestError("witness-pubkey: needs receipts")

    rows = list[Episode]()
    for role, data in _files(episodes, MAX_EPISODE_FILE_BYTES, "episodes"):
        rows += parse_episodes(data, role)
    proofs = list[VerificationReceipt]()
    for role, data in _files(receipts, MAX_RECEIPT_FILE_BYTES, "receipts"):
        proofs += parse_receipts(data, role)
    series = build_series(rows, proofs if receipts else None, witness_pubkeys=witness_pubkeys)

    decisions = DecisionInbox()
    if inbox is not None:
        decisions = _parse(DecisionInbox, _read(inbox, MAX_JSON_BYTES, "inbox"), "inbox")
    if receipt_log is not None:
        log = _read(receipt_log, MAX_LOG_FILE_BYTES, "apply-receipts")
        decisions = apply_receipt_log(decisions, parse_receipt_log(log))

    latest = max(_times(rows, proofs, decisions), default=None)
    if as_of is None:
        as_of = latest
    if as_of is None:
        raise IngestError("as-of: no input holds a time, so it must be given")
    if as_of.utcoffset() is None:
        raise IngestError("as-of: needs a timezone")
    if latest is not None and as_of < latest:
        raise IngestError("as-of: earlier than the latest time in the inputs")
    try:
        return LossCurveDashboard(
            title=title,
            source=" ".join([source, *unpinned_note(proofs, witness_pubkeys)]),
            as_of=as_of,
            series=series,
            inbox=decisions,
        )
    except ValidationError as error:
        raise IngestError(f"dashboard: {_reason(error, LossCurveDashboard)}") from None
    except OverflowError:
        raise IngestError("as-of: out of range") from None


# Command line --------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m swarmlab.telemetry.loss_curve_ingestor",
        description="Build the static loss-curve and decision-inbox page from run artifacts.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        nargs="+",
        required=True,
        metavar="JSONL",
        help="attempts, in the order they ran",
    )
    parser.add_argument(
        "--receipts",
        type=Path,
        nargs="+",
        default=[],
        metavar="JSONL",
        help="Witness receipts of those attempts",
    )
    parser.add_argument("--inbox", type=Path, metavar="JSON", help="decision inbox")
    parser.add_argument(
        "--apply-receipts", type=Path, metavar="JSONL", help="copied decision receipts, in order"
    )
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="HEX",
        help="trusted Witness key, 64 lowercase hex; passes must then be signed by one of them",
    )
    parser.add_argument("--title", required=True)
    parser.add_argument("--source", required=True, help="where the numbers come from")
    parser.add_argument(
        "--as-of",
        type=datetime.fromisoformat,
        metavar="TIME",
        help="page date with timezone, by default the latest time in the inputs",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="must not exist yet")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        board = ingest(
            args.episodes,
            title=args.title,
            source=args.source,
            receipts=args.receipts,
            inbox=args.inbox,
            receipt_log=args.apply_receipts,
            as_of=args.as_of,
            witness_pubkeys=args.witness_pubkey,
        )
        export_dashboard(board, args.out_dir)
    except OSError:
        sys.stderr.write("error: the output cannot be written\n")
        return 1
    except ValueError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
