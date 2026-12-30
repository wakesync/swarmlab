"""Offline rights audit, matched SFT experiment and candidate sampling diagnostics."""

import contextlib
import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.frontier import is_real_base
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.contracts.models import (
    SandboxKind,
    Verdict,
    VerificationReceipt,
    receipt_evidence_supported,
)
from swarmlab.contracts.open_weight import is_closed_model, open_identity
from swarmlab.harness._secret_guard import detect_in_object
from swarmlab.rlvr._bounded import (
    fsync_dir_nofollow,
    is_finite_number,
    loads_strict_json,
    open_bounded_regular_stream,
    read_bounded_bytes,
    scandir_bounded_paths,
    write_new_file_nofollow,
)

Row = dict[str, Any]

MAX_EVENT_FILE_BYTES = 1 << 30
MAX_EVENT_ROWS = 1_000_000
MAX_CORPUS_FILE_BYTES = 64 << 20
MAX_CORPUS_TOTAL_BYTES = 256 << 20
MAX_CORPUS_TOTAL_ROWS = 500_000
MAX_FILE_BYTES = MAX_CORPUS_FILE_BYTES
MAX_LINE_BYTES = 16 << 20
MAX_ROWS = MAX_CORPUS_TOTAL_ROWS
MAX_DIR_ENTRIES = 100_000
MAX_RECEIPT_BYTES = 8 << 20
MAX_RECEIPT_TOTAL_BYTES = 256 << 20
MAX_RECEIPT_TOTAL_ROWS = 500_000


class _InputBudget:
    """Cumulative byte and row budget across multi-file directory scans."""

    def __init__(self, *, max_bytes: int, max_rows: int) -> None:
        self.max_bytes = max_bytes
        self.max_rows = max_rows
        self.bytes_read = 0
        self.rows_read = 0

    def remaining_bytes(self) -> int:
        return max(0, self.max_bytes - self.bytes_read)

    def remaining_rows(self) -> int:
        return max(0, self.max_rows - self.rows_read)

    def consume_bytes(self, count: int) -> None:
        self.bytes_read += count
        if self.bytes_read > self.max_bytes:
            raise ValueError(
                f"aggregate input exceeds maximum byte budget ({self.max_bytes} bytes)"
            )

    def consume_row(self) -> None:
        self.rows_read += 1
        if self.rows_read > self.max_rows:
            raise ValueError(f"aggregate input exceeds maximum row budget ({self.max_rows} rows)")


class DataRightsLane(StrEnum):
    GREEN = "green"
    AMBER = "amber"
    RED = "red"


def _concrete(x: object) -> bool:
    return (
        isinstance(x, str)
        and x.strip().lower() not in ("", "unknown", "null", "none", "n/a")
        and not x.strip().lower().startswith("tier:")
    )


def _json(obj: object) -> str:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    )


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _metadata(row: Row) -> Row:
    meta: object = row.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    return cast(Row, meta)


def _fields(row: Row) -> Row:
    meta = _metadata(row)
    if any(k in row and _json(row[k]) != _json(v) for k, v in meta.items()):
        raise ValueError("conflicting metadata")
    return {**meta, **row}


def _key(value: object) -> str:
    return str(value).strip().casefold()


def canonical_problem_id(row: Row) -> str | None:
    """Return ``pack:task`` when the row names its pack, else the bare ID.

    Packs reuse short task names, so ``ledger`` alone does not name one task.
    Every identifier present must name the same task, so none can hide another.
    A prefix on either ID names the pack when no pack field does.
    """
    data = _fields(row)
    for key in ("pack_id", "pack", "problem_id", "task_id"):
        if data.get(key) is not None and (
            not _concrete(data[key]) or not all(p.strip() for p in data[key].split(":", 1))
        ):
            raise ValueError(f"invalid {key}")
    packs = {_key(data[k]) for k in ("pack_id", "pack") if data.get(k) is not None}
    names = [_key(data[k]) for k in ("problem_id", "task_id") if data.get(k) is not None]
    if len(packs) > 1:
        raise ValueError("conflicting pack_id")
    if not names:
        return None
    prefixes = {name.partition(":")[0].strip() for name in names if ":" in name}
    if packs and prefixes - packs:
        raise ValueError("conflicting pack_id and problem_id")
    tasks = {name.partition(":")[2].strip() if ":" in name else name for name in names}
    if len(prefixes) > 1 or len(tasks) > 1:
        raise ValueError("conflicting problem_id and task_id")
    pack = next(iter(packs | prefixes), None)
    task = tasks.pop()
    return f"{pack}:{task}" if pack else task


def classify_data_rights(row: Row) -> DataRightsLane:
    parts: list[Row] = [row, _metadata(row)]
    for part in parts:
        messages = part.get("messages")
        if isinstance(messages, list) and any(
            isinstance(msg, dict) and is_closed_model(cast(Row, msg).get("model", ""))
            for msg in cast(list[object], messages)
        ):
            return DataRightsLane.RED
        if part.get("rights_class") == "closed_frontier_quarantined" or any(
            is_closed_model(part.get(k, ""))
            for k in (
                "served_model",
                "provider_model",
                "model_id",
                "provider",
                "provenance",
                "teacher_model",
                "teacher",
                "model",
                "source_model",
                "base_model",
            )
        ):
            return DataRightsLane.RED
    data = _fields(row)
    if (
        data.get("rights_class") == "open_weight_oss"
        and data.get("provider_model_verified") is True
        and (served := open_identity(data.get("served_model"))) is not None
        and served == open_identity(data.get("provider_model"))
    ):
        return DataRightsLane.GREEN
    return DataRightsLane.AMBER


_IDS = ("attempt_id", "request_id", "episode_id")
_VERIFIED = "provider_model_verified"


def _request_ids(data: Row) -> list[str]:
    """Return every router request the row names, or raise if the list is unusable."""
    single = data.get("request_id")
    listed: object = data.get("request_ids")
    if listed is None:
        return [str(single)] if _concrete(single) else []
    if not isinstance(listed, list) or not listed:
        raise ValueError("invalid request_ids")
    ids = cast(list[object], listed)
    if not all(map(_concrete, ids)) or len(set(ids)) != len(ids):
        raise ValueError("invalid request_ids")
    if single is not None and single not in ids:
        raise ValueError("request_id missing from request_ids")
    return cast(list[str], ids)


def _request_claims(rows: list[Row]) -> Counter[str]:
    """Count the rows naming each request. Unusable rows are reported elsewhere."""
    claims: Counter[str] = Counter()
    for row in rows:
        try:
            claims.update(_request_ids(_fields(row)))
        except ValueError:
            continue
    return claims


_EventIndex = dict[tuple[str, str], list[Row]]


def _index_events(events: list[Row]) -> _EventIndex:
    index: _EventIndex = {}
    for event in events:
        evidence = _fields(event)
        # A failed upstream call contributed no text, so it attests nothing. An event with
        # no integer status stays indexed, so that it blocks the rows it names.
        status = evidence.get("http")
        if type(status) is int and status != 200:
            continue
        for key in _IDS:
            if _concrete(evidence.get(key)):
                index.setdefault((key, evidence[key]), []).append(evidence)
    return index


def _attestation_gaps(row: Row, index: _EventIndex, claims: Counter[str]) -> list[str]:
    """Name every reason the trusted events do not attest this row.

    ``claims`` counts the rows of the whole corpus that name each request.
    """
    data = _fields(row)
    try:
        requests = _request_ids(data)
    except ValueError as exc:
        return [str(exc)]
    listed = data.get("request_ids") is not None
    by_request = [index.get(("request_id", r), []) for r in requests]
    by_attempt = [
        event
        for key in ("attempt_id", "episode_id")
        if _concrete(data.get(key))
        for event in index.get((key, data[key]), [])
    ]
    matches = [event for events in by_request for event in events] + by_attempt
    gaps: set[str] = set()
    if any(claims[r] > 1 for r in requests):
        gaps.add("request_id reused by another row")
    if not matches:
        return sorted(gaps | {"no router event"})
    if not all(by_request):
        gaps.add("request without router event")
    try:
        turns = len(_assistants(data))
    except ValueError as exc:
        gaps.add(str(exc))
        turns = 0
    if (requests or not by_attempt) and len(requests) < turns:
        gaps.add("assistant turn without request_id")
    for event in matches:
        if type(event.get("http")) is not int:
            gaps.add("router event without HTTP status")
        owners = [k for k in ("attempt_id", "episode_id") if event.get(k) is not None]
        if not owners:
            gaps.add("router event without attempt_id or episode_id")
        for key in owners:
            if data.get(key) is None:
                gaps.add(f"missing {key} recorded by router")
            elif data[key] != event[key]:
                gaps.add(f"contradictory {key}")
        if (
            not listed
            and "request_id" in data
            and "request_id" in event
            and data["request_id"] != event["request_id"]
        ):
            gaps.add("contradictory request_id")
        if event.get(_VERIFIED, True) is not True:
            gaps.add("router could not verify provider_model")
        if classify_data_rights(event) == DataRightsLane.RED:
            gaps.add("closed frontier event")
        for key in ("served_model", "provider_model", "rights_class"):
            if not _concrete(data.get(key)) or data[key] != event.get(key):
                gaps.add(f"mismatched {key}")
    return sorted(gaps)


def _enrich(
    rows: list[Row], index: _EventIndex, claims: Counter[str]
) -> tuple[list[Row], Counter[str]]:
    result: list[Row] = []
    outcomes: Counter[str] = Counter()
    for row in rows:
        gaps = _attestation_gaps(row, index, claims)
        outcomes.update(gaps or ["attested"])
        enriched = row.copy()
        enriched.pop(_VERIFIED, None)
        if "metadata" in row:
            enriched["metadata"] = {**_metadata(row), _VERIFIED: not gaps}
        else:
            enriched[_VERIFIED] = not gaps
        result.append(enriched)
    return result, outcomes


def enrich_provenance_from_router_events(
    rows: list[Row], router_events_or_attestations: list[Row]
) -> list[Row]:
    """Recompute verification from independently trusted JSONL, never from corpus flags.

    Require a shared ID and exact checkpoint and rights strings. Each event must have
    an integer ``http`` status and name its attempt or episode, and the row must carry
    every such identifier unchanged. Ambiguous evidence fails closed.

    Every request the row names needs a successful event and belongs to that row alone.
    A row that names requests needs at least one per assistant turn. Other events of the
    same attempt, such as a reply lost to a client timeout, must name the same checkpoint
    and rights.
    """
    return _enrich(rows, _index_events(router_events_or_attestations), _request_claims(rows))[0]


_WitnessKey = tuple[str, str, str]


def witness_binding(row: Row) -> _WitnessKey:
    """Bind exact patch bytes, assignment and attempt, never a claimed digest."""
    data = _fields(row)
    problem = canonical_problem_id(row)
    # Leakage checks fold case; receipt identities must not. Preserve exact bare
    # fleet IDs, and require the literal scoped ID for pack assignments.
    if problem and ":" not in problem:
        problem = data.get("problem_id", data.get("task_id"))
    if problem and any(
        data.get(k) not in (None, problem, problem.partition(":")[2] if ":" in problem else problem)
        for k in ("problem_id", "task_id")
    ):
        raise ValueError("inexact Witness problem")
    attempt = data.get("attempt_id", data.get("episode_id"))
    diff = data.get("diff", data.get("patch", data.get("patch_diff")))
    if (
        not problem
        or not isinstance(attempt, str)
        or not attempt.strip()
        or data.get("episode_id", attempt) != attempt
        or not isinstance(diff, str)
        or not diff.strip()
        or any(data.get(k, diff) != diff for k in ("patch", "patch_diff"))
    ):
        raise ValueError("missing or conflicting Witness binding")
    digest = _hash(diff)
    if data.get("patch_sha256", digest) != digest:
        raise ValueError("incorrect patch digest")
    return problem, attempt, digest


def witness_messages_sha256(row: Row) -> str | None:
    """Both receipt digest names cover ordered, canonical assistant message objects."""
    data = _fields(row)
    if "messages" not in data:
        return None
    turns = _assistants({"messages": data["messages"]})
    if not turns:
        raise ValueError("missing assistant answer")
    return _hash(_json(turns))


def _answer_matches_patch(row: Row, digest: str) -> bool:
    # A message digest alone cannot establish that the answer was replayed.
    turns = _assistants({"messages": _fields(row)["messages"]})
    answer = turns[-1].get("content")
    if not isinstance(answer, str):
        return False
    if _hash(answer) == digest:
        return True
    header, _, body = answer.partition("\n")
    return (
        header in ("```", "```diff", "```patch")
        and body.rstrip("\n").endswith("\n```")
        and _hash(body.rstrip("\n")[:-3]) == digest
    )


_WitnessIndex = dict[_WitnessKey, list[VerificationReceipt]]


def _witness_index(receipts: Path | Sequence[Row | VerificationReceipt]) -> _WitnessIndex:
    records: Sequence[Row | VerificationReceipt]
    if isinstance(receipts, Path):
        if _safe(receipts).is_dir():
            receipts_dir = _safe(receipts / "receipts")
            if receipts_dir.exists():
                paths = scandir_bounded_paths(
                    receipts_dir,
                    max_entries=MAX_DIR_ENTRIES,
                    suffix=".json",
                    refuse_dir_symlinks=True,
                    refuse_entry_symlinks=True,
                )
            else:
                paths = []
            loaded: list[Row] = []
            receipt_budget = _InputBudget(
                max_bytes=MAX_RECEIPT_TOTAL_BYTES, max_rows=MAX_RECEIPT_TOTAL_ROWS
            )
            for p in paths:
                remaining_bytes = receipt_budget.remaining_bytes()
                per_receipt_cap = min(MAX_RECEIPT_BYTES, remaining_bytes)
                try:
                    raw_bytes = read_bounded_bytes(
                        p, max_bytes=per_receipt_cap, refuse_ancestor_symlinks=True
                    )
                except ValueError as exc:
                    if remaining_bytes < MAX_RECEIPT_BYTES and "exceeds maximum" in str(exc):
                        raise ValueError(
                            f"aggregate input exceeds maximum byte budget ({receipt_budget.max_bytes} bytes)"
                        ) from exc
                    raise
                receipt_budget.consume_bytes(len(raw_bytes))
                receipt_budget.consume_row()
                parsed = loads_strict_json(raw_bytes.decode("utf-8"), object_pairs_hook=_unique)
                if not isinstance(parsed, dict):
                    raise ValueError("expected JSON object")
                loaded.append(cast(Row, parsed))
            records = loaded
        else:
            records = read_rows(receipts)
    else:
        records = receipts
    index: _WitnessIndex = {}
    for record in records:
        raw = record.model_dump() if isinstance(record, VerificationReceipt) else record
        r = VerificationReceipt.model_validate(raw)
        if type(raw.get("security_acceptance")) is not bool or not receipt_id_matches_content(r):
            raise ValueError("invalid Witness receipt ID")
        if r.patch_sha256:
            index.setdefault((r.problem_id, r.attempt_id, r.patch_sha256), []).append(r)
    return index


def _attest_witness(row: Row, index: _WitnessIndex) -> Row:
    clean = dict(row)
    if "metadata" in clean:
        clean["metadata"] = dict(_metadata(row))
    for fields in (clean, _metadata(clean)):
        for key in (
            "witness_verified",
            "witness_receipt_id",
            "witness_patch_sha256",
            "witness_rejection_reason",
        ):
            fields.pop(key, None)
    clean["witness_verified"] = False
    try:
        binding = witness_binding(clean)
    except ValueError:
        return clean
    records = index.get(binding, [])
    verdicts = {r.verdict for r in records}
    if Verdict.PASS in verdicts and len(verdicts) > 1:
        clean["witness_rejection_reason"] = "conflicting PASS and non-PASS receipts"
        return clean
    try:
        digest = witness_messages_sha256(clean)
    except ValueError:
        return clean
    base = _fields(clean).get("base_sha")
    if any(value != digest for r in records for value in r.metadata.values()):
        return clean
    for r in records:
        isolated = r.sandbox_kind is SandboxKind.BWRAP or (
            r.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER and r.security_acceptance
        )
        if not isolated or r.allow_unsandboxed_reason is not None or r.verdict is not Verdict.PASS:
            continue
        if digest and not _answer_matches_patch(clean, binding[2]):
            continue
        if not is_real_base(r.replayed_from_base_sha) or base not in (
            None,
            r.replayed_from_base_sha,
        ):
            continue
        if not receipt_evidence_supported(r):
            continue  # It claims a signature or a level above LIMITED without valid proof.
        clean.update(
            witness_verified=True, witness_receipt_id=r.receipt_id, witness_patch_sha256=binding[2]
        )
        break
    return clean


def attest_witness_receipts(
    rows: list[Row], receipts: Path | Sequence[Row | VerificationReceipt]
) -> list[Row]:
    """Only use independently trusted receipts. Content IDs do not authenticate issuers.

    A signature must be valid, but no key is pinned: it does not show who signed. A receipt
    must be for the patch of its row and, if the row names one, for its base. The verifier
    command is not compared, because a row holds no problem record.
    """
    index = _witness_index(receipts)
    return [_attest_witness(row, index) for row in rows]


def attest_corpus_witness(source: Path, receipts: Path, out: Path) -> Row:
    index = _witness_index(receipts)
    _safe(source)
    src_mode = os.lstat(source).st_mode
    if stat.S_ISREG(src_mode):
        files = [source]
    elif stat.S_ISDIR(src_mode):
        files = scandir_bounded_paths(
            source,
            max_entries=MAX_DIR_ENTRIES,
            suffix=".jsonl",
            refuse_dir_symlinks=True,
            refuse_entry_symlinks=True,
        )
    else:
        raise ValueError("expected regular file or directory")
    if not files:
        raise ValueError("no JSONL inputs")
    budget = _InputBudget(max_bytes=MAX_CORPUS_TOTAL_BYTES, max_rows=MAX_CORPUS_TOTAL_ROWS)
    splits = {
        p.name: [
            _attest_witness(row, index)
            for row in read_rows(
                p,
                max_bytes=MAX_CORPUS_FILE_BYTES,
                max_rows=MAX_CORPUS_TOTAL_ROWS,
                _budget=budget,
            )
        ]
        for p in files
    }
    count = sum(row["witness_verified"] for rows in splits.values() for row in rows)
    return _publish(out, splits, dict(attested=count), "witness_report.json")


def enrich_corpus(source: Path, events: Path, out: Path) -> Row:
    """Publish enriched splits. The report counts attested rows and each gap found."""
    index = _index_events(
        read_rows(events, max_bytes=MAX_EVENT_FILE_BYTES, max_rows=MAX_EVENT_ROWS)
    )
    jsonl_files = scandir_bounded_paths(
        _safe(source),
        max_entries=MAX_DIR_ENTRIES,
        suffix=".jsonl",
        refuse_dir_symlinks=True,
        refuse_entry_symlinks=True,
    )
    budget = _InputBudget(max_bytes=MAX_CORPUS_TOTAL_BYTES, max_rows=MAX_CORPUS_TOTAL_ROWS)
    inputs = {
        path.name: read_rows(
            path,
            max_bytes=MAX_CORPUS_FILE_BYTES,
            max_rows=MAX_CORPUS_TOTAL_ROWS,
            _budget=budget,
        )
        for path in jsonl_files
    }
    claims = _request_claims([row for rows in inputs.values() for row in rows])
    splits: dict[str, list[Row]] = {}
    outcomes: Counter[str] = Counter()
    for name, rows in inputs.items():
        splits[name], found = _enrich(rows, index, claims)
        outcomes.update(found)
    if not splits:
        raise ValueError("no JSONL inputs")
    attested = outcomes.pop("attested", 0)
    return _publish(
        out,
        splits,
        dict(
            attested=attested,
            unattested=sum(map(len, splits.values())) - attested,
            attestation_gaps=dict(outcomes),
        ),
        "enrichment.json",
    )


def _safe(path: Path) -> Path:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink refused")
    return path


def _unique(items: list[tuple[str, Any]]) -> Row:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON keys")
    return dict(items)


def read_rows(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_rows: int | None = None,
    max_line_bytes: int | None = None,
    _budget: _InputBudget | None = None,
) -> list[Row]:
    file_limit = MAX_FILE_BYTES if max_bytes is None else max_bytes
    row_limit = MAX_ROWS if max_rows is None else max_rows
    line_limit = MAX_LINE_BYTES if max_line_bytes is None else max_line_bytes
    effective_file_limit = file_limit
    budget_byte_limited = False
    if _budget is not None:
        remaining = _budget.remaining_bytes()
        if remaining < effective_file_limit:
            effective_file_limit = remaining
            budget_byte_limited = True
    try:
        stream = open_bounded_regular_stream(
            _safe(path),
            max_bytes=effective_file_limit,
            refuse_ancestor_symlinks=False,
        )
    except ValueError as exc:
        if _budget is not None and budget_byte_limited and "exceeds maximum size" in str(exc):
            raise ValueError(
                f"aggregate input exceeds maximum byte budget ({_budget.max_bytes} bytes)"
            ) from exc
        raise
    rows: list[Row] = []
    file_bytes = 0
    with stream:
        while line := stream.readline(line_limit + 1):
            if len(line) > line_limit:
                raise ValueError(f"JSONL line exceeds {line_limit} bytes")
            file_bytes += len(line)
            if file_bytes > file_limit:
                raise ValueError(f"JSONL exceeds {file_limit} bytes")
            if _budget is not None:
                _budget.consume_bytes(len(line))
            if len(rows) >= row_limit:
                raise ValueError(f"JSONL exceeds {row_limit} rows")
            if _budget is not None:
                _budget.consume_row()
            obj: object = loads_strict_json(line.decode("utf8"), object_pairs_hook=_unique)
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object")
            rows.append(cast(Row, obj))
    return rows


def _publish(out: Path, splits: dict[str, list[Row]], report: Row, name: str) -> Row:
    """Write only into a fresh directory atomically; the report is the completion marker."""
    _safe(out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    blobs: dict[str, str] = {}
    for filename, rows in splits.items():
        if detect_in_object(rows):
            raise ValueError("secret in output")
        blobs[filename] = "".join(_json(row) + "\n" for row in rows)
    report["splits"] = {k: {"rows": len(splits[k]), "sha256": _hash(v)} for k, v in blobs.items()}
    report["sha256"] = _hash(_json(report))
    if detect_in_object(report):
        raise ValueError("secret in report")
    blobs[name] = _json(report) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    _safe(out.parent)
    with TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir(mode=0o755)
        for filename, text in blobs.items():
            write_new_file_nofollow(stage, filename, text.encode("utf8"), mode=0o644)
        fsync_dir_nofollow(stage)
        atomic_place_new(stage, out)
        with contextlib.suppress(OSError):
            fsync_dir_nofollow(out.parent)
    return report


def _assistants(row: Row) -> list[Row]:
    result: list[Row] = []
    for key in ("messages", "prompt", "chosen", "rejected"):
        messages: Any = row.get(key, [])
        if isinstance(messages, list):
            if not all(isinstance(m, dict) for m in cast(list[object], messages)):
                raise ValueError("expected message objects")
            result.extend(m for m in cast(list[Row], messages) if m.get("role") == "assistant")
    return result


def _reasoning(m: Row) -> str:
    text = m.get("reasoning_content")
    return text.strip() if isinstance(text, str) else ""


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _answer(m: Row) -> str:
    """Return the normalized answer text, whether stored as a string or text parts."""
    content: object = m.get("content")
    if isinstance(content, list):
        parts = [cast(Row, p).get("text") for p in cast(list[object], content) if type(p) is dict]
        content = " ".join(p for p in parts if isinstance(p, str))
    return _fold(content) if isinstance(content, str) else ""


def _tool_calls(m: Row) -> list[object]:
    """Return normalized non-empty tool calls with a concrete call name."""
    found: object = m.get("tool_calls")
    if not isinstance(found, list) or not found:
        return []
    calls: list[object] = []
    for call in cast(list[object], found):
        # Call IDs differ between copies of one call.
        if not isinstance(call, dict):
            continue
        raw = cast(Row, call)
        if "function" in raw:
            fn = raw.get("function")
            if not isinstance(fn, dict) or not _concrete(cast(Row, fn).get("name")):
                continue
        elif not _concrete(raw.get("name")):
            continue
        calls.append({k: v for k, v in raw.items() if k != "id"})
    return calls


def _has_assistant_output(m: Row) -> bool:
    return bool(_answer(m) or _tool_calls(m))


def _answers(turns: list[Row]) -> set[str]:
    """Fingerprint each answer, ignoring prompts. Tool-only rows use their calls."""
    if texts := {_answer(m) for m in turns} - {""}:
        return {_hash(text) for text in texts}
    calls = [call for m in turns for call in _tool_calls(m)]
    if not calls:
        raise ValueError("empty assistant turn")
    return {_hash(_json(["tool_calls", calls]))}


def filter_distillation_corpus(source: Path, out: Path) -> Row:
    """Audit all input turns, preserving source splits for public_distill."""
    counts = {lane.value: 0 for lane in DataRightsLane}
    families: set[str] = set()
    turns = reasoned = 0
    splits: dict[str, list[Row]] = {}
    jsonl_files = scandir_bounded_paths(
        _safe(source),
        max_entries=MAX_DIR_ENTRIES,
        suffix=".jsonl",
        refuse_dir_symlinks=True,
        refuse_entry_symlinks=True,
    )
    budget = _InputBudget(max_bytes=MAX_CORPUS_TOTAL_BYTES, max_rows=MAX_CORPUS_TOTAL_ROWS)
    for path in jsonl_files:
        clean: list[Row] = []
        for row in read_rows(
            path,
            max_bytes=MAX_CORPUS_FILE_BYTES,
            max_rows=MAX_CORPUS_TOTAL_ROWS,
            _budget=budget,
        ):
            lane = classify_data_rights(row)
            counts[lane.value] += 1
            if lane == DataRightsLane.GREEN:
                clean.append(row)
            family = _fields(row).get("problem_family")
            if _concrete(family):
                families.add(str(family))
            for m in _assistants(row):
                turns += 1
                reasoned += bool(_reasoning(m))
        splits[path.name] = clean
    if not splits:
        raise ValueError("no JSONL inputs")
    return _publish(
        out,
        splits,
        dict(
            policy="public_distill",
            counts=counts,
            unique_problem_families=len(families),
            assistant_turns=turns,
            reasoning_pct=100 * reasoned / turns if turns else None,
        ),
        "audit.json",
    )


def _content_hash(row: Row) -> str:
    messages: object = row.get("messages")
    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(m, dict) for m in cast(list[object], messages))
    ):
        raise ValueError("expected messages")
    return _hash(_json([m.get("content") for m in cast(list[Row], messages)]))


_LINEAGE = ("root_attempt_id", "attempt_id", "parent_attempt_id", "episode_id")


def validate_splits(
    train: list[Row], held_out_repo: list[Row], held_out_harness: list[Row]
) -> None:
    """Fail if any identity crosses splits.

    Problems are compared as ``pack:task``, ignoring the pack's ``-vN`` suffix, so two
    packs may reuse a task name. A bare ID matches that task in every pack because its
    pack is unknown. All other identifiers, including ``problem_family``, are compared
    as written and are never scoped by pack.
    """
    owners: dict[tuple[str, str], int] = {}
    problems: dict[str, dict[str | None, set[int]]] = {}
    for i, rows in enumerate((train, held_out_repo, held_out_harness)):
        for row in rows:
            data = _fields(row)
            for key in ("problem_family", "repo_id", "root_attempt_id", "harness_id"):
                if not _concrete(data.get(key)):
                    raise ValueError(f"missing {key}")
            if problem := canonical_problem_id(row):
                head, sep, tail = problem.partition(":")
                pack = re.sub(r"-v\d+$", "", head) if sep else None
                claims = problems.setdefault(tail if sep else head, {})
                for other, splits in claims.items():
                    if (other == pack or other is None or pack is None) and splits - {i}:
                        raise ValueError("problem_id leakage")
                claims.setdefault(pack, set()).add(i)
            for request in _request_ids(data):
                if owners.setdefault(("request", request), i) != i:
                    raise ValueError("request_id leakage")
            for key in (
                "problem_family",
                "repo_id",
                "harness_id",
                *_LINEAGE,
                "split_key",
                "record_id",
            ):
                if data.get(key) is None:
                    continue
                if not _concrete(data[key]):
                    raise ValueError(f"invalid {key}")
                value = _key(data[key])
                if key == "repo_id":
                    value = (
                        re.sub(
                            r"^(?:git@github\.com:|(?:ssh://git@|https?://)?(?:www\.)?github\.com/)",
                            "",
                            value,
                        )
                        .rstrip("/")
                        .removesuffix(".git")
                    )
                    if not value:
                        raise ValueError("invalid repo_id")
                namespace = "attempt" if key in _LINEAGE else key
                if owners.setdefault((namespace, value), i) != i:
                    raise ValueError(f"{key} leakage")
            if owners.setdefault(("content", _content_hash(data)), i) != i:
                raise ValueError("message content leakage")


class AblationInputError(ValueError):
    """Every unusable input. ``problems`` holds file, 1-based row, field and reason."""

    def __init__(self, problems: list[Row]) -> None:
        self.problems = problems
        shown = "; ".join("{file}:{row} {field}: {reason}".format(**p) for p in problems[:20])
        more = f"; and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__(f"{len(problems)} invalid ablation inputs: {shown}{more}")


def _rights_gaps(row: Row) -> list[tuple[str, str]]:
    lane = classify_data_rights(row)
    if lane == DataRightsLane.GREEN:
        return []
    if lane == DataRightsLane.RED:
        return [("rights_class", "closed frontier provenance")]
    data = _fields(row)
    gaps: list[tuple[str, str]] = []
    if data.get("rights_class") != "open_weight_oss":
        gaps.append(("rights_class", "expected open_weight_oss"))
    if data.get(_VERIFIED) is not True:
        gaps.append((_VERIFIED, "no router attestation, run enrich-provenance"))
    served, provider = (open_identity(data.get(k)) for k in ("served_model", "provider_model"))
    if served is None:
        gaps.append(("served_model", "missing or not a known open checkpoint"))
    if provider is None or (served is not None and served != provider):
        gaps.append(("provider_model", "missing, unknown or different from served_model"))
    return gaps


def training_marker(row: Row) -> str | None:
    """Read both locations before flattening so a false flag cannot mask a true one."""
    for part in (row, _metadata(row)):
        for key in ("never_train", "eval_only"):
            if part.get(key, False) is not False:
                return key
        if _key(part.get("split")) == "held_out":
            return "split"
    return None


def _row_gaps(
    row: Row, arm: str | None, index: _EventIndex, claims: Counter[str]
) -> list[tuple[str, str]]:
    """List missing fields and attestations. ``arm`` is None for held-out rows.

    The row's own ``provider_model_verified`` is necessary but never sufficient: the
    trusted events are checked again here.
    """
    try:
        data = _fields(row)
        gaps = _rights_gaps(row)
    except ValueError as exc:
        return [("row", str(exc))]
    gaps += [("router_events", gap) for gap in _attestation_gaps(row, index, claims)]
    turns: list[Row] = []
    try:
        _content_hash(data)
        turns = _assistants(data)
        if not turns:
            gaps.append(("messages", "no assistant turn"))
        elif any(not _has_assistant_output(m) for m in turns):
            gaps.append(("messages", "empty assistant turn"))
    except ValueError as exc:
        gaps.append(("messages", str(exc)))
    for key in ("problem_family", "repo_id", "root_attempt_id", "harness_id"):
        if not _concrete(data.get(key)):
            gaps.append((key, "missing"))
    for key, read in (("problem_id", canonical_problem_id), ("request_ids", _request_ids)):
        try:
            if not read(data):
                gaps.append((key, "missing"))
        except ValueError as exc:
            gaps.append((key, str(exc)))
    if arm is None:
        return gaps
    if marker := training_marker(row):
        gaps.append((marker, "held-out row in a training arm"))
    count = data.get("token_count")
    if type(count) is not int or count <= 0:
        gaps.append(("token_count", "missing or not a positive integer"))
    if data.get("token_count_method", "student_tokenizer") != "student_tokenizer":
        gaps.append(("token_count_method", "expected student_tokenizer"))
    if arm == "swarmlab_verified":
        if data.get("witness_verified") is not True:
            gaps.append(("witness_verified", "expected true from the Witness"))
        if not any(map(_reasoning, turns)):
            gaps.append(("reasoning_content", "missing"))
    if arm == "unverified_matched" and data.get("witness_verified") is not False:
        gaps.append(("witness_verified", "expected explicit false"))
    return gaps


def _check_arm_overlap(arms: dict[str, list[Row]]) -> int:
    """Refuse a sample that reaches two arms. Return the number of convergent rows.

    Two arms never share an attempt, episode or router request. Rows collide when any
    assistant answer is the same, ignoring case and whitespace. Prompts are not compared,
    so editing one cannot hide a copy. Colliding rows must be separate generations:

    1. both name router request IDs, which the first rule makes disjoint;
    2. every assistant turn in both rows has reasoning;
    3. both have the same number of assistant turns;
    4. they have no reasoning in common, ignoring case and whitespace.

    So a copied trace, a copy with its reasoning removed, and a copy without request
    IDs are all refused. Independent solutions of a task with one obvious fix are
    kept, and the manifest counts them.
    """
    owners: dict[tuple[str, str], str] = {}
    traces: dict[str, list[tuple[str, bool, list[str]]]] = {}
    convergent = 0
    for arm, rows in arms.items():
        for row in rows:
            data = _fields(row)
            requests = _request_ids(data)
            ids = [("attempt", k, _key(data[k])) for k in _LINEAGE if data.get(k) is not None]
            ids += [("request", "request_id", r) for r in requests]
            for namespace, name, value in ids:
                if owners.setdefault((namespace, value), arm) != arm:
                    raise ValueError(f"overlapping arm lineage: {name}")
            turns = _assistants(data)
            thoughts = [_fold(_reasoning(m)) for m in turns]
            separable = bool(requests) and all(thoughts)
            answers = _answers(turns)
            others = [p for a in answers for p in traces.get(a, []) if p[0] != arm]
            for _, peer_separable, peer_thoughts in others:
                if (
                    not separable
                    or not peer_separable
                    or len(thoughts) != len(peer_thoughts)
                    or not set(thoughts).isdisjoint(peer_thoughts)
                ):
                    raise ValueError("overlapping arm content")
            convergent += bool(others)
            for answer in answers:
                traces.setdefault(answer, []).append((arm, separable, thoughts))
    return convergent


_ARM_FILES = {
    "openfrontier": "openfrontier.jsonl",
    "swarmlab_verified": "sft_train.jsonl",
    "unverified_matched": "unverified.jsonl",
}


def build_ablation(
    source: Path, events: Path, out: Path, student: str, seed: int = 0, receipts: Path | None = None
) -> Row:
    """Require enriched, pre-matched SFT files with exact student chat-template token_count values.

    ``events`` is the trusted router JSONL. Every row is attested against it again.
    All row problems are reported together in one ``AblationInputError``. See
    ``validate_splits`` for the leakage rule and ``_check_arm_overlap`` for arms.
    """
    if not open_identity(student):
        raise ValueError("invalid student")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    index = _index_events(
        read_rows(events, max_bytes=MAX_EVENT_FILE_BYTES, max_rows=MAX_EVENT_ROWS)
    )
    inputs: dict[str, list[Row]] = {}
    problems: list[Row] = []
    roles: list[tuple[str, str | None]] = [(file, arm) for arm, file in _ARM_FILES.items()]
    roles += [("held_out_repo.jsonl", None), ("held_out_harness.jsonl", None)]
    budget = _InputBudget(max_bytes=MAX_CORPUS_TOTAL_BYTES, max_rows=MAX_CORPUS_TOTAL_ROWS)
    for file, _ in roles:
        path = _safe(source / file)
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            inputs[file] = []
        else:
            if not stat.S_ISREG(mode):
                raise ValueError(f"expected regular file: {file}")
            inputs[file] = read_rows(
                path,
                max_bytes=MAX_CORPUS_FILE_BYTES,
                max_rows=MAX_CORPUS_TOTAL_ROWS,
                _budget=budget,
            )
        if not inputs[file]:
            problems.append(dict(file=file, row=0, field="file", reason="missing or empty"))
    claims = _request_claims([row for rows in inputs.values() for row in rows])
    if receipts is not None:
        verified = _ARM_FILES["swarmlab_verified"]
        try:
            inputs[verified] = attest_witness_receipts(inputs[verified], receipts)
        except (ValueError, OSError) as exc:
            raise AblationInputError(
                [dict(file=verified, row=0, field="receipts", reason="invalid Witness receipts")]
            ) from exc
    for file, arm in roles:
        for number, row in enumerate(inputs[file], 1):
            problems.extend(
                dict(file=file, row=number, field=field, reason=reason)
                for field, reason in _row_gaps(row, arm, index, claims)
            )
    if problems:
        raise AblationInputError(problems)
    arms = {arm: inputs[file] for arm, file in _ARM_FILES.items()}
    convergent = _check_arm_overlap(arms)
    families = [{_key(_fields(r)["problem_family"]) for r in rows} for rows in arms.values()]
    if any(found != families[0] for found in families):
        raise ValueError("unmatched problem families")
    budgets = {(len(rows), sum(_fields(r)["token_count"] for r in rows)) for rows in arms.values()}
    if len(budgets) != 1:
        raise ValueError("unmatched budgets")
    repo, harness = inputs["held_out_repo.jsonl"], inputs["held_out_harness.jsonl"]
    validate_splits([row for rows in arms.values() for row in rows], repo, harness)
    splits: dict[str, list[Row]] = {"arm_base.jsonl": []}
    for arm, rows in arms.items():
        splits[f"arm_{arm}.jsonl"] = sorted(rows, key=lambda r: _hash(_json([seed, r])))
    splits.update({"held_out_repo.jsonl": repo, "held_out_harness.jsonl": harness})
    return _publish(
        out,
        splits,
        dict(
            randomization=seed,
            student=student,
            training_budget=budgets.pop()[1],
            convergent_answer_rows=convergent,
        ),
        "manifest.json",
    )


def triage_example(row: Row) -> Row:
    data = _fields(row)
    label = data.get("witness_passed")
    problem_id = canonical_problem_id(row)
    if type(label) is not bool or problem_id is None:
        raise ValueError("missing Witness label or problem")
    messages = _assistants(row)
    chars = sum(len(_reasoning(m)) for m in messages)
    patches: list[str] = []
    for key in ("diff", "patch_diff"):
        patch = data.get(key, "")
        if not isinstance(patch, str):
            raise ValueError(f"invalid {key}")
        if patch and patch not in patches:
            patches.append(patch)
    lines = "\n".join(patches).splitlines()
    features = dict(
        diff_lines=sum(
            line.startswith(("+", "-")) and not line.startswith(("+++ ", "--- ")) for line in lines
        ),
        files_touched=sum(line.startswith("diff --git ") for line in lines)
        or sum(line.startswith("+++ ") for line in lines),
        has_reasoning=bool(chars),
        reasoning_chars=chars,
        tool_calls=sum(len(m.get("tool_calls") or []) for m in messages),
        local_screen_passed=data.get("local_screen_passed"),
        problem_id=problem_id,
        turns=len(messages),
    )
    return dict(features=features, label=int(label))


def build_triage_dataset(source: Path, out: Path) -> Row:
    jsonl_files = scandir_bounded_paths(
        _safe(source),
        max_entries=MAX_DIR_ENTRIES,
        suffix=".jsonl",
        refuse_dir_symlinks=True,
        refuse_entry_symlinks=True,
    )
    budget = _InputBudget(max_bytes=MAX_CORPUS_TOTAL_BYTES, max_rows=MAX_CORPUS_TOTAL_ROWS)
    examples = [
        triage_example(r)
        for path in jsonl_files
        for r in read_rows(
            path,
            max_bytes=MAX_CORPUS_FILE_BYTES,
            max_rows=MAX_CORPUS_TOTAL_ROWS,
            _budget=budget,
        )
        if "witness_passed" in _fields(r)
    ]
    if not examples:
        raise ValueError("no explicit Witness outcomes")
    return _publish(
        out,
        {"triage.jsonl": examples},
        {"positives": sum(r["label"] for r in examples)},
        "triage.json",
    )


def should_audit_discard(candidate_id: str, audit_rate: float, seed: int) -> bool:
    if (
        not _concrete(candidate_id)
        or not is_finite_number(audit_rate)
        or not 0 <= float(audit_rate) <= 1
        or type(seed) is not int
    ):
        raise ValueError("invalid sampling inputs")
    return int(_hash(_json([seed, candidate_id])), 16) < audit_rate * 2**256


def evaluate_triage(
    rows: list[Row], audit_rate: float, seed: int, *, total_positives: int | None = None
) -> Row:
    """HT totals. FNR is design-unbiased with known positive count, else a ratio estimate.

    Savings are net of audit cost. Supply every decision, with outcomes for all
    kept and hash-selected discards. Choose seed independently before scoring.
    """
    if not is_finite_number(audit_rate) or not 0 < float(audit_rate) <= 1 or type(seed) is not int:
        raise ValueError("positive audit rate required")
    seen: set[str] = set()
    kept = audits = observed = discarded = 0
    missed = saved = 0.0
    for r in rows:
        cid = r["candidate_id"]
        selected = should_audit_discard(cid, audit_rate, seed)
        if cid in seen or type(r.get("discarded")) is not bool:
            raise ValueError("invalid decision")
        seen.add(cid)
        discarded += r["discarded"]
        observed += r.get("witness_passed") is True
        if r["discarded"] and not selected:
            continue
        if type(r.get("witness_passed")) is not bool:
            raise ValueError("missing Witness check")
        if not r["discarded"]:
            kept += r["witness_passed"]
            continue
        audits += 1
        raw_seconds: object = r["pin_seconds"]
        if not is_finite_number(raw_seconds):
            raise ValueError("invalid cost")
        seconds = float(raw_seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid cost")
        missed += r["witness_passed"] / audit_rate
        saved += seconds * (1 / audit_rate - 1)
    if total_positives is not None and (
        type(total_positives) is not int or total_positives < observed
    ):
        raise ValueError("invalid total_positives")
    evidence = not discarded or audits > 0
    ht = missed / total_positives if evidence and total_positives else None
    ratio = missed / (kept + missed) if evidence and kept + missed else None
    return dict(
        audits=audits,
        estimated_false_negatives=missed,
        fnr=ratio if total_positives is None else ht,
        ht_fnr=ht,
        ratio_fnr=ratio,
        fnr_method="ratio" if total_positives is None else "ht",
        pin_seconds_saved=saved,
    )
