"""Offline trace releases. Harness operations are injected by the CLI composition root."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts import (
    LedgerStore,
    MetricDirection,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    canonical_sha256,
)
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.preferences import preference_lines
from swarmlab.telemetry.artifacts import decode_gzip
from swarmlab.telemetry.flusher import (
    MAX_BUNDLE_BYTES,
    MAX_DECOMPRESSED_CHUNK_BYTES,
    bundle_run_dir,
    flush_bundle,
    load_and_verify_bundle,
)
from swarmlab.telemetry.limits import bounded
from swarmlab.telemetry.schema import DetailLevel, EventKind
from swarmlab.telemetry.scrubber import TelemetryScrubError, scrub_value, summary_id
from swarmlab.telemetry.store import TelemetryStore

INDEX = "bundle_manifest.json"
MAX_TRACE_FILES = 100_000
MAX_TRACE_DEPTH = 8
MAX_TRACE_TRAJECTORIES = 50_000
MAX_CLEAN_DEPTH = 64
MAX_DECOMPRESSED_TOTAL_BYTES = MAX_BUNDLE_BYTES
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
Scrub = Callable[[str], tuple[str, int]]
Export = Callable[[LedgerStore, list[TrajectoryRecord], Path], dict[str, int]]


class FileInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    sha256: str
    bytes: int = Field(ge=0)


class TraceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal[1] = 1
    run_id: str
    detail_level: DetailLevel
    dvr_detail_level: DetailLevel | None
    dataset_detail_level: Literal["full", "omitted"]
    directions: dict[str, MetricDirection]
    ledger_scope: dict[str, str]
    counts: dict[str, int]
    files: dict[str, FileInfo]
    manifest_sha256: str = ""

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json", exclude={"manifest_sha256"}))


def _info(data: bytes) -> FileInfo:
    return FileInfo(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def _require_safe_id(value: str, label: str) -> str:
    if type(value) is not str or ".." in value or not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def _require_artifact(data: Mapping[str, bytes], name: str) -> bytes:
    body = data.get(name)
    if body is None:
        raise ValueError(f"missing artifact: {name}")
    return body


def _snapshot(root: Path) -> dict[str, bytes]:
    if "\x00" in str(root) or root.is_symlink() or not root.is_dir():
        raise ValueError("invalid root")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        root_fd = os.open(root, dir_flags)
    except OSError:
        raise ValueError("invalid root") from None
    result: dict[str, bytes] = {}
    remaining = MAX_BUNDLE_BYTES
    visited = 0

    def walk(folder_fd: int, prefix: str, depth: int) -> None:
        nonlocal remaining, visited
        with os.scandir(folder_fd) as entries:
            for entry in entries:
                visited += 1
                if visited > MAX_TRACE_FILES:
                    raise ValueError("bundle too large")
                name = entry.name
                st = os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
                rel = f"{prefix}/{name}" if prefix else name
                if stat.S_ISLNK(st.st_mode):
                    raise ValueError("symlink")
                if stat.S_ISDIR(st.st_mode):
                    if depth >= MAX_TRACE_DEPTH:
                        raise ValueError("bundle too deep")
                    child_fd = os.open(name, dir_flags, dir_fd=folder_fd)
                    try:
                        walk(child_fd, rel, depth + 1)
                    finally:
                        os.close(child_fd)
                elif stat.S_ISREG(st.st_mode):
                    fd = os.open(name, file_flags, dir_fd=folder_fd)
                    try:
                        info = os.fstat(fd)
                        if not stat.S_ISREG(info.st_mode):
                            raise ValueError("not a regular file")
                        if info.st_size > remaining:
                            raise ValueError("bundle too large")
                        stream = os.fdopen(fd, "rb")
                    except BaseException:
                        os.close(fd)
                        raise
                    with stream:
                        body = bounded(stream, remaining)
                    if len(body) != info.st_size:
                        raise ValueError("file changed")
                    remaining -= len(body)
                    result[rel] = body
                else:
                    raise ValueError("not a regular file")

    try:
        walk(root_fd, "", 0)
    finally:
        os.close(root_fd)
    return result


def _clean(value: Any, scrub: Scrub, secrets: Sequence[str]) -> Any:
    def visit(x: Any, depth: int) -> Any:
        if depth > MAX_CLEAN_DEPTH:
            raise ValueError("nested value depth exceeded")
        if type(x) is str:
            return scrub(x)[0]
        if type(x) is list:
            return [visit(i, depth + 1) for i in cast(list[Any], x)]
        if type(x) is dict:
            items = cast(dict[str, Any], x)
            out = {scrub(k)[0]: visit(v, depth + 1) for k, v in items.items()}
            if len(out) != len(items):
                raise ValueError("key collision")
            return out
        return x

    return visit(scrub_value(value, secrets), 0)


class UnsupportedRename(ValueError):
    """Exclusive atomic placement is unavailable."""


class EmptySelection(ValueError):
    """No trajectories selected without explicit opt-in."""

    def __init__(self) -> None:
        super().__init__(
            "empty trace selection; pass allow_empty=True (--allow-empty) to permit an empty release"
        )


class SummaryNode(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    trajectory_id: str = Field(pattern="^[a-f0-9]{64}$")
    attempt_id: str = Field(pattern="^[a-f0-9]{64}$")
    problem_id: str = Field(pattern="^[a-f0-9]{64}$")
    parent_attempt_id: str | None = Field(pattern="^[a-f0-9]{64}$")
    receipt_id: str | None = Field(pattern="^[a-f0-9]{64}$")
    verdict: Verdict
    metric_value: float | None
    reward_scalar: float


def _anon(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _node(row: TrajectoryRecord, parent: str | None, summary: bool) -> dict[str, Any]:
    node = row.model_dump(mode="json", exclude={"steps", "patch_diff", "recorded_at", "scrubbed"})
    node["parent_attempt_id"] = parent
    if summary:
        return {
            k: _anon(node[k]) if k.endswith("_id") and node[k] is not None else node[k]
            for k in SummaryNode.model_fields
        }
    return node


def _check_release(
    m: TraceManifest,
    data: dict[str, bytes],
    refs: list[dict[str, Any]],
    *,
    allow_empty: bool = False,
) -> set[str]:
    summary = m.detail_level == DetailLevel.SUMMARY_ONLY
    if m.dataset_detail_level != ("omitted" if summary else "full"):
        raise ValueError("dataset detail mismatch")
    scope = m.ledger_scope
    problem = scope.get("problem_id")
    if scope != {"mode": "all_problems"} and (
        not problem
        or scope != {"mode": "problem", "problem_id": problem}
        or (summary and not re.fullmatch("[a-f0-9]{64}", problem))
    ):
        raise ValueError("invalid scope")
    lineage_obj = loads_strict_json(_require_artifact(data, "lineage.json").decode("utf-8"))
    if not isinstance(lineage_obj, dict):
        raise ValueError("invalid lineage")
    lineage = cast(dict[str, Any], lineage_obj)
    nodes_obj = lineage.get("trajectories")
    if type(nodes_obj) is not list or lineage != {"trajectories": nodes_obj, "events": refs}:
        raise ValueError("invalid lineage")
    nodes = cast(list[dict[str, Any]], nodes_obj)
    if len(nodes) > MAX_TRACE_TRAJECTORIES:
        raise ValueError("trajectory count budget exceeded")
    if not nodes and not allow_empty:
        raise EmptySelection
    if problem and any(n["problem_id"] != problem for n in nodes):
        raise ValueError("scope mismatch")
    if len({n["trajectory_id"] for n in nodes}) != len(nodes):
        raise ValueError("duplicate trajectory")
    expected = {"README.md", "lineage.json", INDEX}
    counts = dict(
        rlvr_rows=0, sft_rows=0, dpo_pairs=0, receipts=0, patches=0, lineage_nodes=len(nodes)
    )
    if summary:
        if m.directions:
            raise ValueError("unexpected summary directions")
        for node in nodes:
            SummaryNode.model_validate_json(canonical_json_bytes(node))
        summary_id("run_id", m.run_id, verify=True)
        if _require_artifact(data, "README.md") != _summary_card(counts).encode():
            raise ValueError("invalid summary card")
    else:
        expected.update(f"datasets/{k}.jsonl" for k in ("rlvr", "sft", "dpo"))
        rlvr_lines = _require_artifact(data, "datasets/rlvr.jsonl").splitlines()
        sft_lines = _require_artifact(data, "datasets/sft.jsonl").splitlines()
        if len(rlvr_lines) > MAX_TRACE_TRAJECTORIES or len(sft_lines) > MAX_TRACE_TRAJECTORIES:
            raise ValueError("trajectory count budget exceeded")
        rows = [TrajectoryRecord.model_validate_json(line) for line in rlvr_lines]
        improving = [r for r in rows if r.verdict == Verdict.PASS and r.reward_scalar > 1]
        if improving != [TrajectoryRecord.model_validate_json(line) for line in sft_lines]:
            raise ValueError("SFT mismatch")
        if len(rows) != len(nodes):
            raise ValueError("trajectory mismatch")
        for row, node in zip(rows, nodes, strict=True):
            if node != _node(row, node["parent_attempt_id"], False):
                raise ValueError("trajectory mismatch")
            if row.receipt_id:
                _require_safe_id(row.receipt_id, "receipt_id")
                path = f"receipts/{row.receipt_id}.json"
                expected.add(path)
                receipt = VerificationReceipt.model_validate_json(_require_artifact(data, path))
                if (
                    receipt.receipt_id,
                    receipt.attempt_id,
                    receipt.problem_id,
                    receipt.verdict,
                    receipt.metric_value,
                    receipt.replayed_from_base_sha,
                ) != (
                    row.receipt_id,
                    row.attempt_id,
                    row.problem_id,
                    row.verdict,
                    row.metric_value,
                    row.base_sha,
                ):
                    raise ValueError("receipt mismatch")
            if row.verdict == Verdict.PASS:
                _require_safe_id(row.attempt_id, "attempt_id")
                path = f"patches/{row.attempt_id}.diff"
                expected.add(path)
                if not row.receipt_id or _require_artifact(data, path) != row.patch_diff.encode():
                    raise ValueError("patch mismatch")
        if m.directions.keys() != {r.problem_id for r in rows}:
            raise ValueError("direction scope mismatch")
        pairs = preference_lines(rows, m.directions)
        if _require_artifact(data, "datasets/dpo.jsonl") != b"".join(
            line.encode() + b"\n" for line in pairs
        ):
            raise ValueError("DPO mismatch")
        counts.update(
            rlvr_rows=len(rows),
            sft_rows=len(improving),
            dpo_pairs=len(pairs),
            receipts=sum(k.startswith("receipts/") for k in expected),
            patches=sum(k.startswith("patches/") for k in expected),
        )
        if _require_artifact(data, "README.md") != _card(m.run_id, rows, counts).encode():
            raise ValueError("invalid dataset card")
    if counts != m.counts:
        raise ValueError("counts mismatch")
    return expected


def verify_trace(
    root: Path,
    scrub: Scrub,
    secrets: Sequence[str] = (),
    *,
    allow_empty: bool = False,
    expected_directions: Mapping[str, MetricDirection] | None = None,
) -> tuple[TraceManifest, dict[str, bytes]]:
    """Return only the bytes actually checked, never reopen files for upload.

    Offline DPO checks use manifest directions, not original ledger specs. Supply
    the complete trusted expected_directions map or pin a trusted manifest_sha256
    to authenticate directions. Summary releases declare an empty map.
    """
    data = _snapshot(root)
    index_bytes = _require_artifact(data, INDEX)
    loads_strict_json(index_bytes.decode("utf-8"))
    m = TraceManifest.model_validate_json(index_bytes)
    if m.digest() != m.manifest_sha256 or canonical_json_bytes(m) != index_bytes:
        raise ValueError("invalid manifest")
    if expected_directions is not None and m.directions != dict(expected_directions):
        raise ValueError("direction mismatch")
    bundle_run_dir(root, m.run_id)
    if m.files != {k: _info(v) for k, v in data.items() if k != INDEX}:
        raise ValueError("file inventory mismatch")
    expected: set[str] = set()
    refs: list[dict[str, Any]] = []
    if m.dvr_detail_level is not None:
        dvr = load_and_verify_bundle(root / "dvr", m.run_id)
        if dvr.manifest.detail_level != m.dvr_detail_level or (
            m.detail_level == DetailLevel.SUMMARY_ONLY and m.dvr_detail_level != m.detail_level
        ):
            raise ValueError("detail mismatch")
        refs = [
            {"kind": e.kind.value, "seq": e.seq, "event_sha256": e.event_sha256}
            for e in dvr.events
            if e.kind in (EventKind.BOARD_POST, EventKind.FRONTIER_UPDATE)
        ]
        for relative, body in dvr.artifacts.items():
            name = f"dvr/runs/{m.run_id}/{relative}"
            if _require_artifact(data, name) != body:
                raise ValueError("DVR mismatch")
            expected.add(name)
    expected.update(_check_release(m, data, refs, allow_empty=allow_empty))
    if expected != data.keys():
        raise ValueError("unexpected artifacts")
    decompressed_budget = MAX_DECOMPRESSED_TOTAL_BYTES
    for name, body in data.items():
        if name.endswith(".gz"):
            raw = decode_gzip(body, min(MAX_DECOMPRESSED_CHUNK_BYTES, decompressed_budget))
            decompressed_budget -= len(raw)
            text = raw.decode("utf-8")
        else:
            text = body.decode("utf-8")
        if _clean(text, scrub, secrets) != text:
            raise TelemetryScrubError("sensitive text")
        if name.endswith((".json", ".jsonl", ".gz")):
            for line in text.splitlines() if name.endswith((".jsonl", ".ndjson.gz")) else [text]:
                value = loads_strict_json(line)
                if _clean(value, scrub, secrets) != value:
                    raise TelemetryScrubError("sensitive JSON")
    return m, data


def _summary_card(counts: dict[str, int]) -> str:
    return f"""---
license: mit
pretty_name: SwarmLab summary
---
# SwarmLab summary

Lineage IDs and `ledger_scope.problem_id` are unsalted SHA-256 pseudonyms, not secrets.
Short public slugs can be guessed and hashed.

Counts: {json.dumps(counts, sort_keys=True)}
"""


def _card(run: str, rows: list[TrajectoryRecord], counts: dict[str, int]) -> str:
    verdicts = Counter(r.verdict.value for r in rows)
    rewards = Counter("above 1" if r.reward_scalar > 1 else "1 or below" for r in rows)
    return f"""---
license: mit
pretty_name: SwarmLab research traces
tags: [rlvr, dpo, sft]
configs:
- config_name: default
  data_files: datasets/rlvr.jsonl
---
# SwarmLab run {run}

Counts: {json.dumps(counts, sort_keys=True)}

Verdicts: {json.dumps(verdicts, sort_keys=True)}. Rewards: {json.dumps(rewards, sort_keys=True)}.

## Schema and provenance

`datasets/rlvr.jsonl` contains trajectory records (model, tool steps, patch, verdict and reward).
`sft.jsonl` selects PASS with reward above 1. `dpo.jsonl` pairs chosen and rejected
responses to the same prompt by the problem's metric direction.
`lineage.json` links source IDs to parent attempts, receipts, metrics.
`events` lists DVR board and frontier event references, not per-trajectory joins.
`patches/` holds PASS diffs. `receipts/` holds scrubbed Witness records. IDs identify
original ledger content, not redacted bytes. Check bundle_manifest.json for release hashes.
Only original Witness evidence can attest replay. This dataset and DVR are not attestations.
Offline verification cannot confirm `parent_attempt_id` edges without the attempt ledger.
Offline verification checks `datasets/dpo.jsonl` against manifest-declared metric directions,
not the original ledger specs. To authenticate directions, pin a trusted `manifest_sha256`
or supply trusted problem directions to `verify_trace` via `expected_directions`.
The ledger selection is independent of the DVR run.
"""


def build_trace(
    ledger: Path,
    out: Path,
    run_id: str,
    level: DetailLevel,
    db: Path | None,
    problem: str | None,
    secrets: Sequence[str],
    scrub: Scrub,
    export: Export,
    *,
    all_problems: bool = False,
    allow_empty: bool = False,
    dvr_level: DetailLevel | None = None,
) -> TraceManifest:
    if out.exists() or out.is_symlink() or ledger.is_symlink() or not ledger.is_dir():
        raise ValueError("invalid directory")
    if db is not None and db.is_symlink():
        raise ValueError("symlinked database")
    bundle_run_dir(out.parent, run_id)
    if _clean(run_id, scrub, secrets) != run_id:
        raise TelemetryScrubError("sensitive run identifier")
    if bool(problem) == all_problems or problem == "":
        raise ValueError("invalid scope")
    summary = level == DetailLevel.SUMMARY_ONLY
    projection = dvr_level or level
    if summary and projection != level:
        raise ValueError("invalid projection")
    store = LedgerStore(ledger)
    store.validate_lineage(problem)
    selected = store.list_trajectories(problem)
    if len(selected) > MAX_TRACE_TRAJECTORIES:
        raise ValueError("trajectory count budget exceeded")
    if not selected and not allow_empty:
        raise EmptySelection
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "release"
        root.mkdir()
        for folder in () if summary else ("receipts", "patches", "datasets"):
            (root / folder).mkdir(parents=True)
        public = (
            summary_id("run_id", run_id)
            if summary or (db and projection == DetailLevel.SUMMARY_ONLY)
            else run_id
        )
        refs: list[dict[str, Any]] = []
        if db is not None:
            if not db.is_file():
                raise ValueError("missing database")
            with TelemetryStore(db) as events:
                runtime, note = events.provenance(run_id)
                flush_bundle(
                    events.iter_events(run_id),
                    root / "dvr",
                    run_id,
                    detail_level=projection,
                    extra_secrets=secrets,
                    source_runtime=runtime,
                    openswarm_attestation_note=note,
                )
            verified = load_and_verify_bundle(root / "dvr", public)
            refs = [
                {"kind": e.kind.value, "seq": e.seq, "event_sha256": e.event_sha256}
                for e in verified.events
                if e.kind in (EventKind.BOARD_POST, EventKind.FRONTIER_UPDATE)
            ]
        rows: list[TrajectoryRecord] = []
        nodes: list[dict[str, Any]] = []
        for raw in selected:
            attempt = store.load_attempt(raw.attempt_id)
            if attempt.problem_id != raw.problem_id or attempt.base_sha != raw.base_sha:
                raise ValueError("attempt mismatch")
            if raw.receipt_id:
                receipt = store.load_receipt(raw.receipt_id)
                if (
                    receipt.attempt_id,
                    receipt.problem_id,
                    receipt.verdict,
                    receipt.metric_value,
                    receipt.replayed_from_base_sha,
                ) != (raw.attempt_id, raw.problem_id, raw.verdict, raw.metric_value, raw.base_sha):
                    raise ValueError("receipt mismatch")
                if not summary:
                    _require_safe_id(receipt.receipt_id, "receipt_id")
                    (root / "receipts" / f"{receipt.receipt_id}.json").write_bytes(
                        canonical_json_bytes(
                            _clean(receipt.model_dump(mode="json"), scrub, secrets)
                        )
                    )
            elif raw.verdict == Verdict.PASS:
                raise ValueError("unverified PASS")
            row = TrajectoryRecord.model_validate(
                _clean(raw.model_dump(mode="json"), scrub, secrets)
            )
            if row.verdict == Verdict.PASS:
                if raw.patch_diff not in (attempt.patch_diff, scrub(attempt.patch_diff)[0]):
                    raise ValueError("patch mismatch")
                patch = row.patch_diff
                if not summary:
                    _require_safe_id(attempt.attempt_id, "attempt_id")
                    (root / "patches" / f"{attempt.attempt_id}.diff").write_text(
                        patch, encoding="utf-8"
                    )
            rows.append(row)
            nodes.append(_node(raw if summary else row, attempt.parent_attempt_id, summary))
        counts = dict(
            rlvr_rows=0, sft_rows=0, dpo_pairs=0, receipts=0, patches=0, lineage_nodes=len(nodes)
        )
        if not summary:
            exported = export(store, rows, root / "datasets")
            counts.update(
                rlvr_rows=exported["rlvr"],
                sft_rows=exported["sft"],
                dpo_pairs=exported["dpo"],
                receipts=len(list((root / "receipts").iterdir())),
                patches=len(list((root / "patches").iterdir())),
            )
        (root / "lineage.json").write_bytes(
            canonical_json_bytes({"trajectories": nodes, "events": refs})
        )
        (root / "README.md").write_text(
            _summary_card(counts) if summary else _card(public, rows, counts), encoding="utf-8"
        )
        m = TraceManifest(
            run_id=public,
            detail_level=level,
            dvr_detail_level=projection if db else None,
            dataset_detail_level="omitted" if summary else "full",
            directions={}
            if summary
            else {
                p: store.load_problem(p).verifier.direction for p in {r.problem_id for r in rows}
            },
            ledger_scope={"mode": "problem", "problem_id": _anon(problem) if summary else problem}
            if problem
            else {"mode": "all_problems"},
            counts=counts,
            files={k: _info(v) for k, v in _snapshot(root).items()},
        )
        m.manifest_sha256 = m.digest()
        (root / INDEX).write_bytes(canonical_json_bytes(m))
        verify_trace(root, scrub, secrets, allow_empty=allow_empty)
        try:
            atomic_place_new(root, out)
        except OSError as exc:
            if exc.errno in (errno.ENOTSUP, errno.ENOSYS):
                raise UnsupportedRename(
                    "unsupported platform for atomic non-clobbering rename"
                ) from exc
            raise
        return m
