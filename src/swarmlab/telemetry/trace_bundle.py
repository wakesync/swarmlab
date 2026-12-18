"""Offline trace releases. Harness operations are injected by the CLI composition root."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts import (
    LedgerStore,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    canonical_sha256,
)
from swarmlab.telemetry.flusher import bundle_run_dir, flush_bundle, load_and_verify_bundle
from swarmlab.telemetry.schema import DetailLevel, EventKind
from swarmlab.telemetry.scrubber import scrub_value, summary_id
from swarmlab.telemetry.store import TelemetryStore

INDEX = "bundle_manifest.json"
Scrub = Callable[[str], tuple[str, int]]
Export = Callable[[LedgerStore, list[TrajectoryRecord], Path], dict[str, int]]


class FileInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sha256: str
    bytes: int = Field(ge=0)


class TraceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    run_id: str
    detail_level: DetailLevel
    counts: dict[str, int]
    files: dict[str, FileInfo]
    manifest_sha256: str = ""

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json", exclude={"manifest_sha256"}))


def _info(data: bytes) -> FileInfo:
    return FileInfo(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def _snapshot(root: Path) -> dict[str, bytes]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid root")
    result: dict[str, bytes] = {}
    for entry in root.iterdir():
        if entry.is_symlink():
            raise ValueError("symlink")
        if entry.is_dir():
            result.update({f"{entry.name}/{k}": v for k, v in _snapshot(entry).items()})
        elif entry.is_file():
            result[entry.name] = entry.read_bytes()
        else:
            raise ValueError("not a regular file")
    return result


def _clean(value: Any, scrub: Scrub, secrets: Sequence[str]) -> Any:
    def visit(x: Any) -> Any:
        if type(x) is str:
            return scrub(x)[0]
        if type(x) is list:
            return [visit(i) for i in cast(list[Any], x)]
        if type(x) is dict:
            items = cast(dict[str, Any], x)
            out = {scrub(k)[0]: visit(v) for k, v in items.items()}
            if len(out) != len(items):
                raise ValueError("key collision")
            return out
        return x

    return visit(scrub_value(value, secrets))


def verify_trace(
    root: Path, scrub: Scrub, secrets: Sequence[str] = ()
) -> tuple[TraceManifest, dict[str, bytes]]:
    """Return only the bytes actually checked, never reopen files for upload."""
    data = _snapshot(root)
    m = TraceManifest.model_validate_json(data[INDEX])
    if m.digest() != m.manifest_sha256 or canonical_json_bytes(m) != data[INDEX]:
        raise ValueError("invalid manifest")
    bundle_run_dir(root, m.run_id)
    if m.files != {k: _info(v) for k, v in data.items() if k != INDEX}:
        raise ValueError("file inventory mismatch")
    expected = {
        "README.md",
        "lineage.json",
        INDEX,
        *(f"datasets/{k}.jsonl" for k in ("rlvr", "sft", "dpo")),
    }
    if (root / "dvr").exists():
        dvr = load_and_verify_bundle(root / "dvr", m.run_id)
        if dvr.manifest.detail_level != m.detail_level:
            raise ValueError("detail mismatch")
        for relative, body in dvr.artifacts.items():
            name = f"dvr/runs/{m.run_id}/{relative}"
            if data[name] != body:
                raise ValueError("DVR mismatch")
            expected.add(name)
    for name, body in data.items():
        if name not in expected and not re.fullmatch(
            r"(receipts/[0-9a-f]{64}\.json|patches/[0-9a-f]{64}\.diff)", name
        ):
            raise ValueError("unexpected path")
        if (
            name.startswith("receipts/")
            and VerificationReceipt.model_validate_json(body).receipt_id != Path(name).stem
        ):
            raise ValueError("receipt mismatch")
        text = (gzip.decompress(body) if name.endswith(".gz") else body).decode()
        if _clean(text, scrub, secrets) != text:
            raise ValueError("sensitive text")
        if name.endswith((".json", ".jsonl", ".gz")):
            for line in text.splitlines() if name.endswith((".jsonl", ".ndjson.gz")) else [text]:
                value = json.loads(line)
                if _clean(value, scrub, secrets) != value:
                    raise ValueError("sensitive JSON")
    if not expected <= data.keys():
        raise ValueError("missing artifacts")
    return m, data


def _card(run: str, rows: list[TrajectoryRecord], counts: dict[str, int]) -> str:
    verdicts = Counter(r.verdict.value for r in rows)
    rewards = Counter("above 1" if r.reward_scalar > 1 else "1 or below" for r in rows)
    return f"""---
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
`lineage.json` links source IDs to parent attempts, receipts, metrics and optional DVR event references.
`patches/` holds PASS diffs. `receipts/` holds scrubbed Witness records. IDs identify
original ledger content, not redacted bytes. Check bundle_manifest.json for release hashes.
Only original Witness evidence can attest replay. This dataset and DVR are not attestations.
Detail level controls DVR only. The ledger selection is independent of the DVR run.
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
) -> TraceManifest:
    if out.exists() or out.is_symlink() or not ledger.is_dir():
        raise ValueError("invalid directory")
    bundle_run_dir(out.parent, run_id)
    if _clean(run_id, scrub, secrets) != run_id:
        raise ValueError("sensitive run identifier")
    store = LedgerStore(ledger)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "release"
        for folder in ("receipts", "patches", "datasets"):
            (root / folder).mkdir(parents=True)
        public = summary_id("run_id", run_id) if level == DetailLevel.SUMMARY_ONLY else run_id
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
                    detail_level=level,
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
        for raw in store.list_trajectories(problem):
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
                (root / "receipts" / f"{receipt.receipt_id}.json").write_bytes(
                    canonical_json_bytes(_clean(receipt.model_dump(mode="json"), scrub, secrets))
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
                (root / "patches" / f"{attempt.attempt_id}.diff").write_text(
                    patch, encoding="utf-8"
                )
            rows.append(row)
            nodes.append(
                dict(
                    row.model_dump(
                        mode="json", exclude={"steps", "patch_diff", "recorded_at", "scrubbed"}
                    ),
                    parent_attempt_id=attempt.parent_attempt_id,
                )
            )
        counts = export(store, rows, root / "datasets")
        counts.update(
            receipts=len(list((root / "receipts").iterdir())),
            patches=len(list((root / "patches").iterdir())),
        )
        (root / "lineage.json").write_bytes(
            canonical_json_bytes({"trajectories": nodes, "events": refs})
        )
        (root / "README.md").write_text(_card(public, rows, counts), encoding="utf-8")
        m = TraceManifest(
            run_id=public,
            detail_level=level,
            counts=counts,
            files={k: _info(v) for k, v in _snapshot(root).items()},
        )
        m.manifest_sha256 = m.digest()
        (root / INDEX).write_bytes(canonical_json_bytes(m))
        verify_trace(root, scrub, secrets)
        os.rename(root, out)
        return m
