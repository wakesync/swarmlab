"""Import a ``dmarzzz/OpenSwarm`` public run export as SwarmEvent v1 telemetry.

Input is a development run directory (``manifest.json``, ``events.jsonl``,
optional ``inputs.jsonl``, ``final.json``, ``replay.json``, ``spend.jsonl``).
The mapping follows the SwarmLab OpenSwarm interop spec, section 5:

- ``manifest.json`` must declare ``recordFormat {"name": "openswarm-run",
  "version": 1}`` and bind ``events.jsonl`` (and every other consumed file it
  lists) by SHA-256. Mismatches fail closed before any transformation.
- ``task.post`` ``open`` -> ``run.lifecycle`` ``started``. ``close`` is a world
  observation (``arena.signal``), never success. ``run.lifecycle`` ``finished``
  is emitted only from a terminal ``final.json``, carrying the replay status
  from ``replay.json`` verbatim; no oracle result is invented.
- ``task.post`` ``msg`` -> ``arena.signal`` message metadata only (no text):
  a standalone import has no coordinator-authenticated board roster.
- other ``task.post``, ``task.refused``, ``task.frame``, ``task.frame.dropped``,
  ``score`` -> ``arena.signal`` with scalar numeric/boolean data only. Scores
  never become ``oracle.verdict``.
- ``spend.jsonl`` settled rows -> ``llm.turn`` with token/latency metadata.
  Start rows are not completed turns. No USD, refusal, or stop reason is invented.
- Unknown kinds and malformed rows are counted. Over-budget inputs abort the import.

``seq`` is allocated by SwarmLab, never copied from upstream ``seq`` or ``n``;
upstream numbers are preserved under ``payload["source"]``. ``tick`` is game
milliseconds. ``ts_ms`` is ``open.t + event.t`` when ``inputs.jsonl`` carries the
open clock; otherwise it is game milliseconds and ``source.clock`` says so.
Gateway spend receipts carry absolute ``at_ms`` timestamps: ``ts_ms`` preserves
``at_ms`` verbatim, and ``tick`` is derived as ``max(0, at_ms - open.t)`` when
the sealed open clock is available (or ``0`` when unaligned without an explicit
relative ``t``).

Public exports drive DVR playback only. They are not OpenSwarm Witness replay
evidence, and every bundle produced here says so in ``openswarm_attestation_note``.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.telemetry.flusher import bundle_run_dir, flush_bundle
from swarmlab.telemetry.limits import read_artifact
from swarmlab.telemetry.schema import (
    OPENSWARM_ATTESTATION_NOTE,
    RUN_ID_PATTERN,
    DetailLevel,
    EventKind,
    RunManifest,
    SourceRuntime,
)
from swarmlab.telemetry.scrubber import SPEND_PROVENANCE
from swarmlab.telemetry.store import TelemetryStore

__all__ = [
    "MAX_ROW_BYTES",
    "OPENSWARM_ATTESTATION_NOTE",
    "OpenSwarmImportError",
    "OpenSwarmImportReport",
    "import_openswarm_bundle",
    "import_openswarm_export",
]

MAX_IMPORT_LINE_BYTES = MAX_ROW_BYTES = 1 << 20
MAX_IMPORT_FILE_BYTES = 16 << 20
MAX_IMPORT_TOTAL_BYTES = 32 << 20
MAX_IMPORT_EVENTS = 50000
MAX_IMPORT_ROWS = 200000
MAX_MANIFEST_FILES = 256
MAX_INT64 = (1 << 63) - 1
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(RUN_ID_PATTERN)
_RECORD_FORMAT = {"name": "openswarm-run", "version": 1}
_ARENA_KINDS = frozenset({"task.post", "task.refused", "task.frame", "task.frame.dropped", "score"})
_WORLD_ACTORS = frozenset({"", "world", "engine", "system", "host"})
_SPEND_START_STATUSES = frozenset({"start", "started", "pending", "begin"})
_CONSUMED_FILES = ("events.jsonl", "inputs.jsonl", "spend.jsonl", "final.json", "replay.json")


class OpenSwarmImportError(ValueError):
    """Raised when an export is not a sealed, supported OpenSwarm run record."""


@dataclass
class OpenSwarmImportReport:
    """Counts of imported, mapped, and skipped source rows."""

    run_id: str
    imported: int = 0
    by_kind: Counter[str] = field(default_factory=Counter[str])
    skipped: Counter[str] = field(default_factory=Counter[str])
    clock: str = "game_ms"
    finished: bool = False

    def to_json(self) -> dict[str, Any]:
        """JSON-ready summary."""
        return {
            "run_id": self.run_id,
            "imported": self.imported,
            "by_kind": dict(sorted(self.by_kind.items())),
            "skipped": dict(sorted(self.skipped.items())),
            "clock": self.clock,
            "finished": self.finished,
            "openswarm_attestation_note": OPENSWARM_ATTESTATION_NOTE,
        }


@dataclass(frozen=True)
class _Draft:
    kind: EventKind
    tick: int
    ts_ms: int
    payload: dict[str, Any]
    agent_id: str | None = None
    model_id: str | None = None


def _capture(root: Path, name: str, limit: int) -> tuple[bytes, str]:
    digest = hashlib.sha256()
    try:
        raw = read_artifact(root, Path(name), limit, digest.update)
    except ValueError as exc:
        raise OpenSwarmImportError(str(exc)) from None
    return raw, digest.hexdigest()


def _loads_strict(raw: bytes) -> object:
    return loads_strict_json(raw.decode("utf-8"))


def _manifest_digests(manifest: Mapping[str, Any]) -> dict[str, str]:
    raw: object = manifest.get("files")
    out: dict[str, str] = {}
    entries: list[tuple[str, object]] = []
    if isinstance(raw, Mapping):
        mapping = cast("Mapping[object, object]", raw)
        if len(mapping) > MAX_MANIFEST_FILES:
            raise OpenSwarmImportError("manifest file count budget exceeded")
        entries = [(str(k), v) for k, v in mapping.items()]
    elif isinstance(raw, list):
        items = cast("list[object]", raw)
        if len(items) > MAX_MANIFEST_FILES:
            raise OpenSwarmImportError("manifest file count budget exceeded")
        for item in items:
            if isinstance(item, Mapping):
                entry = cast("Mapping[str, object]", item)
                path = entry.get("path")
                if not isinstance(path, str):
                    raise OpenSwarmImportError("invalid sealed file entry")
                entries.append((path, entry))
            else:
                raise OpenSwarmImportError("invalid sealed file entry")
    else:
        raise OpenSwarmImportError("invalid sealed files section")
    for name, value in entries:
        digest: object = value
        if isinstance(value, Mapping):
            digest = cast("Mapping[str, object]", value).get("sha256")
        if (
            not isinstance(digest, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name)
            or name in out
        ):
            raise OpenSwarmImportError("invalid sealed file entry")
        normalized = digest.removeprefix("sha256:").lower()
        if not _SHA256_HEX_RE.fullmatch(normalized):
            raise OpenSwarmImportError("invalid sealed file digest")
        out[name] = normalized
    return out


def _load_manifest(export_dir: Path) -> dict[str, bytes]:
    raw, _ = _capture(export_dir, "manifest.json", min(1 << 20, MAX_IMPORT_TOTAL_BYTES))
    try:
        manifest: object = _loads_strict(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise OpenSwarmImportError("manifest.json is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise OpenSwarmImportError("manifest.json must be a JSON object")
    data = cast("dict[str, Any]", manifest)
    if data.get("recordFormat") != _RECORD_FORMAT:
        raise OpenSwarmImportError("manifest.json does not declare recordFormat openswarm-run v1")
    digests = _manifest_digests(data)
    if "events.jsonl" not in digests:
        raise OpenSwarmImportError("manifest.json does not bind events.jsonl by SHA-256")
    sealed: dict[str, bytes] = {}
    remaining = MAX_IMPORT_TOTAL_BYTES - len(raw)
    for name, digest in digests.items():
        body, actual = _capture(export_dir, name, min(MAX_IMPORT_FILE_BYTES, remaining))
        remaining -= len(body)
        if actual != digest:
            raise OpenSwarmImportError("export file does not match its manifest SHA-256")
        if name in _CONSUMED_FILES:
            sealed[name] = body
    return sealed


def _iter_rows(
    body: bytes, report: OpenSwarmImportReport, label: str
) -> Iterator[tuple[int, dict[str, Any], str]]:
    with io.BytesIO(body) as handle:
        index = -1
        while raw := handle.readline(MAX_IMPORT_LINE_BYTES + 1):
            index += 1
            if index >= MAX_IMPORT_ROWS:
                raise OpenSwarmImportError("import row budget exceeded")
            if len(raw) > MAX_IMPORT_LINE_BYTES:
                raise OpenSwarmImportError("row byte budget exceeded")
            line = raw.strip()
            if not line:
                continue
            try:
                row: object = _loads_strict(line)
            except (UnicodeDecodeError, ValueError):
                report.skipped[f"{label}:malformed"] += 1
                continue
            if not isinstance(row, dict):
                report.skipped[f"{label}:malformed"] += 1
                continue
            yield index, cast("dict[str, Any]", row), hashlib.sha256(line).hexdigest()


def _int_field(row: Mapping[str, Any], name: str) -> int | None:
    value: object = row.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not -(1 << 63) <= value <= MAX_INT64:
        return None
    return value


def _nonneg_int(row: Mapping[str, Any], name: str) -> int | None:
    value = _int_field(row, name)
    if value is None or value < 0:
        return None
    return value


def _str_field(row: Mapping[str, Any], name: str) -> str | None:
    value: object = row.get(name)
    return value if isinstance(value, str) and value else None


def _open_clock(report: OpenSwarmImportReport, sealed: Mapping[str, bytes]) -> int | None:
    if "inputs.jsonl" not in sealed:
        return None
    for _, row, _ in _iter_rows(sealed["inputs.jsonl"], report, "inputs"):
        if row.get("k") == "open":
            t = _int_field(row, "t")
            if t is not None and t >= 0:
                return t
    return None


def _source(path: str, index: int, row_sha: str, **extra: Any) -> dict[str, Any]:
    return {"path": path, "row": index, "row_sha256": row_sha, **extra}


def _agent(actor: str | None) -> str | None:
    if actor is None or actor.lower() in _WORLD_ACTORS:
        return None
    return actor


def _map_event(
    index: int, row: dict[str, Any], row_sha: str, open_t: int | None, clock: str
) -> tuple[_Draft | None, str | None]:
    kind = _str_field(row, "kind")
    t = _nonneg_int(row, "t")
    if kind is None or t is None:
        return None, "events:malformed"
    if kind not in _ARENA_KINDS:
        return None, "events:unknown_kind"
    data: object = row.get("data")
    data_map: Mapping[str, Any] = (
        cast("Mapping[str, Any]", data) if isinstance(data, Mapping) else {}
    )
    data_type: object = data_map.get("type")
    source = _source(
        "events.jsonl",
        index,
        row_sha,
        n=_int_field(row, "n"),
        seq=_int_field(row, "seq"),
        t=t,
        kind=kind,
        clock=clock,
    )
    actor = _str_field(row, "actor")
    ts_ms = t + open_t if open_t is not None else t
    if ts_ms > MAX_INT64:
        return None, "events:malformed"
    if kind == "task.post" and data_type == "open":
        return _Draft(
            EventKind.RUN_LIFECYCLE,
            t,
            ts_ms,
            {"phase": "started", "source": source, "dropped_field_count": len(data_map) - 1},
        ), None
    payload: dict[str, Any] = {"signal": kind, "source": source}
    if kind == "task.post":
        if data_type in ("msg", "close", "action"):
            payload["signal"] = f"task.post.{data_type}"
        else:
            payload["unknown_subtype_count"] = 1
        if data_type == "msg":
            chars: object = data_map.get("chars")
            text: object = data_map.get("text")
            if isinstance(chars, int) and not isinstance(chars, bool):
                if not 0 <= chars <= MAX_INT64:
                    return None, "events:malformed"
                msg_chars: int | None = chars
            else:
                msg_chars = len(text) if isinstance(text, str) else None
            payload["message"] = {
                "chars": msg_chars,
                "has_recipient": data_map.get("to") is not None,
            }
    allowed = {"type"} if kind == "task.post" else set[str]()
    if kind == "task.post" and data_type == "msg":
        allowed.update(("chars", "to", "text"))
    else:
        metrics: dict[str, Any] = {}
        for key in {"score": ("points", "score"), "task.frame": ("frame", "step")}.get(kind, ()):
            value = data_map.get(key)
            if type(value) is int or (
                kind == "score" and type(value) is float and math.isfinite(value)
            ):
                metrics[key] = value
                allowed.add(key)
        payload["data"] = metrics
    payload["dropped_field_count"] = len(data_map.keys() - allowed)
    return _Draft(EventKind.ARENA_SIGNAL, t, ts_ms, payload, agent_id=_agent(actor)), None


def _map_spend(
    index: int, row: dict[str, Any], row_sha: str, open_t: int | None, clock: str
) -> tuple[_Draft | None, str | None]:
    status = _str_field(row, "status")
    if status is not None and status.lower() in _SPEND_START_STATUSES:
        return None, "spend:start_row"
    code = _int_field(row, "status")
    # Development spend records omit phase but include final usage and latency.
    usage_receipt = (
        "phase" not in row
        and code == 200
        and row.get("basis") == "usage"
        and all(
            type(row.get(key)) is int and row[key] >= 0
            for key in ("input_tokens", "output_tokens", "ms")
        )
    )
    if not (
        ((code is not None and 200 <= code < 300) or status in ("settled", "ok", "completed"))
        and (row.get("phase") in ("settled", "completed") or usage_receipt)
        and row.get("basis") in ("usage", "mock")
        and row.get("error") is None
    ):
        return None, "spend:not_settled"
    has_at_ms = "at_ms" in row
    has_rel_t = "t" in row
    at_ms = _int_field(row, "at_ms")
    rel_t = _int_field(row, "t")
    if (has_at_ms and (at_ms is None or at_ms < 0)) or (has_rel_t and (rel_t is None or rel_t < 0)):
        return None, "spend:malformed"
    if at_ms is not None:
        ts_ms = at_ms
        spend_clock = "absolute_ms"
        if rel_t is not None:
            tick = rel_t
            tick_clock = "game_ms"
        elif open_t is not None:
            tick = max(0, at_ms - open_t)
            tick_clock = "derived_from_open_ms"
        else:
            tick = 0
            tick_clock = "unaligned"
    elif rel_t is not None:
        tick = rel_t
        ts_ms = rel_t + open_t if open_t is not None else rel_t
        if ts_ms > MAX_INT64:
            return None, "spend:malformed"
        spend_clock = clock
        tick_clock = "game_ms"
    else:
        return None, "spend:malformed"
    payload: dict[str, Any] = {}
    for src, dst in (
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("cached_tokens", "cached_tokens"),
        ("ms", "latency_ms"),
    ):
        if src in row and row[src] is not None:
            value = _nonneg_int(row, src)
            if value is None:
                return None, "spend:malformed"
            payload[dst] = value
    if "cost_usd" in row and row["cost_usd"] is not None:
        cost = row["cost_usd"]
        if (type(cost) is int and 0 <= cost <= MAX_INT64) or (
            type(cost) is float and math.isfinite(cost) and cost >= 0.0
        ):
            payload["cost_usd"] = cost
        else:
            return None, "spend:malformed"
    if row.get("spend_provenance") in SPEND_PROVENANCE:
        payload["spend_provenance"] = row["spend_provenance"]
    provenance = {
        name: row[name]
        for name in ("request", "call", "ns", "basis", "status", "route", "at_ms")
        if isinstance(row.get(name), str | int) and not isinstance(row.get(name), bool)
    }
    if rel_t is not None:
        provenance["t"] = rel_t
    payload["source"] = _source(
        "spend.jsonl",
        index,
        row_sha,
        clock=spend_clock,
        tick_clock=tick_clock,
        **provenance,
    )
    return (
        _Draft(
            EventKind.LLM_TURN,
            tick,
            ts_ms,
            payload,
            agent_id=_agent(_str_field(row, "agent")),
            model_id=_str_field(row, "model"),
        ),
        None,
    )


def _load_json_object(body: bytes) -> dict[str, Any]:
    try:
        value: object = _loads_strict(body)
    except (UnicodeDecodeError, ValueError) as exc:
        raise OpenSwarmImportError("invalid sealed JSON object") from exc
    if not isinstance(value, dict):
        raise OpenSwarmImportError("invalid sealed JSON object")
    return cast("dict[str, Any]", value)


def _drafts(export_dir: Path, report: OpenSwarmImportReport) -> list[_Draft]:
    sealed = _load_manifest(export_dir)
    open_t = _open_clock(report, sealed)
    clock = "absolute_ms" if open_t is not None else "game_ms"
    report.clock = clock
    drafts: list[_Draft] = []
    for index, row, row_sha in _iter_rows(sealed["events.jsonl"], report, "events"):
        draft, skip = _map_event(index, row, row_sha, open_t, clock)
        if draft is None:
            report.skipped[skip or "events:unmapped"] += 1
        else:
            if len(drafts) >= MAX_IMPORT_EVENTS:
                raise OpenSwarmImportError("import event budget exceeded")
            drafts.append(draft)
    spend_rows = (
        _iter_rows(sealed["spend.jsonl"], report, "spend") if "spend.jsonl" in sealed else iter(())
    )
    for index, row, row_sha in spend_rows:
        draft, skip = _map_spend(index, row, row_sha, open_t, clock)
        if draft is None:
            report.skipped[skip or "spend:unmapped"] += 1
        else:
            if len(drafts) >= MAX_IMPORT_EVENTS:
                raise OpenSwarmImportError("import event budget exceeded")
            drafts.append(draft)
    # Stable merge by game time: source order is preserved within each stream.
    drafts.sort(key=lambda item: item.tick)

    final = _load_json_object(sealed["final.json"]) if "final.json" in sealed else None
    if final is not None and final.get("state") == "closed":
        if len(drafts) >= MAX_IMPORT_EVENTS:
            raise OpenSwarmImportError("import event budget exceeded")
        replay = _load_json_object(sealed["replay.json"]) if "replay.json" in sealed else None
        last_tick = drafts[-1].tick if drafts else 0
        last_ts = last_tick + open_t if open_t is not None else last_tick
        if last_ts > MAX_INT64:
            raise OpenSwarmImportError("timestamp overflow in final event")
        replay_status: dict[str, Any] = {}
        if replay is not None:
            match_val: object = replay.get("match")
            if type(match_val) is bool:
                replay_status["match"] = match_val
            for key in ("events", "inputs"):
                count_val = _nonneg_int(replay, key)
                if count_val is not None:
                    replay_status[key] = count_val
        drafts.append(
            _Draft(
                EventKind.RUN_LIFECYCLE,
                last_tick,
                last_ts,
                {
                    "phase": "finished",
                    "replay": replay_status,
                    "replay_present": replay is not None,
                    "source": {"path": "final.json", "clock": clock},
                },
            )
        )
        report.finished = True
    return drafts


def import_openswarm_export(
    export_dir: Path | str, store: TelemetryStore, run_id: str
) -> OpenSwarmImportReport:
    """Map a sealed OpenSwarm export into ``store`` under ``run_id``.

    SwarmLab allocates ``seq``; importing into a run that already has events is
    refused so source rows are never interleaved or duplicated.
    """
    if type(run_id) is not str or not _RUN_ID_RE.fullmatch(run_id):
        raise OpenSwarmImportError("invalid run_id")
    root = Path(export_dir)
    if store.latest_seq(run_id) != 0:
        raise OpenSwarmImportError("run already has events; refusing to re-import")
    report = OpenSwarmImportReport(run_id=run_id)
    drafts = _drafts(root, report)
    with store.atomic_import(run_id, SourceRuntime.OPENSWARM_NATIVE, OPENSWARM_ATTESTATION_NOTE):
        for draft in drafts:
            store.append(
                run_id,
                kind=draft.kind,
                tick=draft.tick,
                ts_ms=draft.ts_ms,
                payload=draft.payload,
                agent_id=draft.agent_id,
                model_id=draft.model_id,
            )
            report.imported += 1
            report.by_kind[draft.kind.value] += 1
    return report


def import_openswarm_bundle(
    export_dir: Path | str,
    run_id: str,
    out_dir: Path | str,
    *,
    detail_level: DetailLevel | str = DetailLevel.SUMMARY_ONLY,
    max_events_per_chunk: int = 5000,
    extra_secrets: Sequence[str] = (),
) -> tuple[RunManifest, OpenSwarmImportReport]:
    """Import an export straight into a scrubbed DVR bundle under ``out_dir``."""
    bundle_run_dir(out_dir, run_id)
    with TelemetryStore(":memory:") as store:
        report = import_openswarm_export(export_dir, store, run_id)
        manifest = flush_bundle(
            store.iter_events(run_id),
            out_dir,
            run_id,
            detail_level=detail_level,
            source_runtime=SourceRuntime.OPENSWARM_NATIVE,
            max_events_per_chunk=max_events_per_chunk,
            extra_secrets=extra_secrets,
            openswarm_attestation_note=OPENSWARM_ATTESTATION_NOTE,
        )
    return manifest, report
