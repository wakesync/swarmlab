"""Telemetry firehose: schema, scrubber, WAL store, flusher, R2 publisher, OpenSwarm importer."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import sqlite3
import ssl
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

import swarmlab.telemetry.flusher as flusher
import swarmlab.telemetry.openswarm_importer as importer
from swarmlab.cli import main
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256
from swarmlab.telemetry import (
    IMMUTABLE_CACHE_CONTROL,
    MANIFEST_CACHE_CONTROL,
    OPENSWARM_ATTESTATION_NOTE,
    BundleVerificationError,
    DetailLevel,
    EventKind,
    OpenSwarmImportError,
    PublishError,
    R2Publisher,
    RunManifest,
    S3Config,
    SourceRuntime,
    SwarmEvent,
    TelemetryScrubError,
    TelemetryStore,
    TelemetryStoreError,
    UrllibTransport,
    build_event,
    bundle_run_dir,
    event_leak_count,
    find_leaks,
    flush_bundle,
    import_openswarm_bundle,
    import_openswarm_export,
    load_and_verify_bundle,
    project_event_for_export,
    scrub_telemetry_text,
    sign_v4,
)
from swarmlab.telemetry.schema import compute_manifest_sha256

# Hostile fixtures are assembled at runtime so no secret-shaped literal lives in source.
ANTHROPIC_KEY = "sk" + "-ant-" + "api03-" + "A" * 24
OPENAI_KEY = "sk" + "-proj-" + "B" * 24
GH_TOKEN = "gh" + "p_" + "C" * 30
AWS_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
GOOGLE_KEY = "AI" + "za" + "D" * 30
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdef"
JWT = "eyJ" + "hbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0In0" + "." + "c2lnbmF0dXJlX2hlcmU"
PEM = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEow\n-----END " + "RSA PRIVATE KEY-----"
HOME_PATH = "/" + "home" + "/alice/project/secret.txt"
MAC_PATH = "/" + "Users" + "/bob/Desktop"
DONOR_KEY = "donorkey-" + "Zq9" * 8
HOSTILE_STRINGS = (
    ANTHROPIC_KEY,
    OPENAI_KEY,
    GH_TOKEN,
    AWS_KEY,
    GOOGLE_KEY,
    SLACK_TOKEN,
    JWT,
    PEM,
    HOME_PATH,
    MAC_PATH,
    "Bearer " + "x" * 20,
    "password=hunter2hunter2",
    "https://user:pa55word@example.com/x",
    "ops@example.org",
    "10.77.0.12",
    "10.88.3.4:8080",
    "127.0.0.1",
    "169.254.169.254",
    "192.168.1.20",
    "172.16.4.4",
    DONOR_KEY,
)


@pytest.mark.parametrize("clock", ["game_ms", "derived_from_open_ms", "unaligned", "untrusted"])
def test_summary_tick_clock(clock: str) -> None:
    event = build_event(
        run_id="run-1",
        seq=1,
        tick=0,
        ts_ms=0,
        kind=EventKind.LLM_TURN,
        payload={"source": {"tick_clock": clock}},
    )
    public = project_event_for_export(event, DetailLevel.SUMMARY_ONLY)
    assert public.tick == 0
    assert public.payload["source"] == ({} if clock == "untrusted" else {"tick_clock": clock})


def _event(seq: int = 1, kind: EventKind = EventKind.TOOL_EXEC, **payload: Any) -> SwarmEvent:
    return build_event(
        run_id="run-1",
        seq=seq,
        tick=seq * 10,
        ts_ms=1_700_000_000_000 + seq,
        kind=kind,
        payload=payload,
        node_id="node-a",
        vm_id=f"vm-{seq % 3}",
        agent_id=f"agent-{seq % 5}",
        cohort="robot-swarm-1",
        model_id="mock-model",
    )


def _store_with_events(path: Path, run_id: str = "run-1", count: int = 7) -> TelemetryStore:
    store = TelemetryStore(path)
    kinds = list(EventKind)
    for i in range(count):
        kind = kinds[i % len(kinds)]
        payload: dict[str, Any] = {"i": i, "note": f"step {i}"}
        if kind is EventKind.VM_LIFECYCLE:
            payload = {"state": "ready"}
        if kind is EventKind.TOOL_EXEC:
            payload = {"tool": "bash", "command": "cat " + HOME_PATH, "exit_code": 0}
        store.append(
            run_id,
            kind=kind,
            tick=i,
            ts_ms=1000 + i,
            payload=payload,
            node_id="node-a",
            vm_id=f"vm-{i % 2}",
            agent_id=f"agent-{i % 3}",
            cohort="robot-swarm-1",
        )
    return store


# ---------------------------------------------------------------- schema


def test_build_event_hash_is_canonical_and_validated() -> None:
    event = _event(payload_key="v")
    expected = canonical_sha256(event.model_dump(mode="json", exclude={"event_sha256"}))
    assert event.event_sha256 == expected
    assert event.schema_version == 1
    tampered = {**event.model_dump(mode="json"), "tick": 999}
    with pytest.raises(ValidationError):
        SwarmEvent.model_validate(tampered)
    with pytest.raises(ValidationError):
        SwarmEvent.model_validate({**event.model_dump(mode="json"), "extra": 1})


@pytest.mark.parametrize(
    "overrides",
    [{"seq": 0}, {"tick": -1}, {"ts_ms": -5}, {"run_id": "../escape"}, {"run_id": ""}],
)
def test_event_bounds(overrides: dict[str, Any]) -> None:
    fields: dict[str, Any] = {
        "run_id": "run-1",
        "seq": 1,
        "tick": 0,
        "ts_ms": 0,
        "kind": "llm.turn",
    }
    with pytest.raises(ValidationError):
        build_event(**{**fields, **overrides})


def test_event_kinds_cover_spec() -> None:
    assert {
        "run.lifecycle",
        "vm.lifecycle",
        "llm.turn",
        "tool.exec",
        "board.post",
        "oracle.verdict",
        "frontier.update",
        "metric.sample",
    } <= {kind.value for kind in EventKind}
    assert {r.value for r in SourceRuntime} == {
        "swarmlab_firecracker",
        "openswarm_native",
        "synthetic",
    }


def test_manifest_digest_and_consistency() -> None:
    manifest = RunManifest.build(
        run_id="run-1",
        detail_level=DetailLevel.FULL,
        source_runtime=SourceRuntime.SYNTHETIC,
        event_count=0,
    )
    assert manifest.scrubbed is True
    assert manifest.codec == "gzip"
    data = manifest.model_dump(mode="json")
    with pytest.raises(ValidationError):
        RunManifest.model_validate({**data, "event_count": 3})
    with pytest.raises(ValidationError):
        RunManifest.model_validate({**data, "scrubbed": False})


@settings(max_examples=60, deadline=None)
@given(
    payload=st.dictionaries(
        st.text(min_size=1, max_size=8),
        st.one_of(st.integers(), st.text(max_size=20), st.booleans(), st.none()),
        max_size=6,
    ),
    seq=st.integers(min_value=1, max_value=10**9),
)
def test_property_event_hash_deterministic(payload: dict[str, Any], seq: int) -> None:
    first = build_event(run_id="r", seq=seq, tick=0, ts_ms=0, kind="metric.sample", payload=payload)
    second = build_event(
        run_id="r", seq=seq, tick=0, ts_ms=0, kind="metric.sample", payload=dict(payload)
    )
    assert first.event_sha256 == second.event_sha256
    reparsed = SwarmEvent.model_validate_json(first.model_dump_json())
    assert reparsed == first


# ---------------------------------------------------------------- scrubber


@pytest.mark.parametrize("secret", HOSTILE_STRINGS)
def test_scrubber_redacts_every_hostile_string(secret: str) -> None:
    text = f"prefix {secret} suffix"
    scrubbed, count = scrub_telemetry_text(text, extra_secrets=(DONOR_KEY[:12],))
    assert count >= 1
    assert "REDACTED" in scrubbed
    assert find_leaks(scrubbed, (DONOR_KEY[:12],)) == 0
    assert scrub_telemetry_text(scrubbed, (DONOR_KEY[:12],)) == (scrubbed, 0)


def test_scrubber_keeps_public_addresses_and_plain_text() -> None:
    text = "public 8.8.8.8 and 10.5 metric 1.0.0.1 version 3.10.77.1"
    assert scrub_telemetry_text(text) == (text, 0)


def test_donor_secret_prefix_redacted_and_short_secret_rejected() -> None:
    scrubbed, _ = scrub_telemetry_text("key " + DONOR_KEY + "tail", (DONOR_KEY[:10],))
    assert DONOR_KEY[:10] not in scrubbed
    with pytest.raises(TelemetryScrubError):
        scrub_telemetry_text("x", ("abc",))


def test_full_projection_deep_scrubs_and_rehashes() -> None:
    event = _event(
        kind=EventKind.LLM_TURN,
        prompt="use " + ANTHROPIC_KEY,
        nested={"paths": [HOME_PATH, {"ip": "10.77.1.2"}], HOME_PATH: 1},
        api_key="opaque-value-without-pattern",
        prompt_tokens=10,
    )
    projected = project_event_for_export(event, DetailLevel.FULL)
    dumped = json.dumps(projected.model_dump(mode="json"))
    for leaked in (ANTHROPIC_KEY, HOME_PATH, "10.77.1.2", "opaque-value-without-pattern"):
        assert leaked not in dumped
    assert projected.payload["prompt_tokens"] == 10
    assert projected.event_sha256 != event.event_sha256
    assert event_leak_count(projected) == 0
    SwarmEvent.model_validate(projected.model_dump(mode="json"))


def test_summary_only_drops_raw_content_fail_closed() -> None:
    tool = _event(
        kind=EventKind.TOOL_EXEC,
        tool="bash",
        category="shell",
        exit_code=1,
        duration_ms=42,
        command="echo innocuous",
        stdout="anything at all",
        stderr="boom",
    )
    projected = project_event_for_export(tool, "summary_only")
    assert projected.payload == {
        "tool": "bash",
        "category": "shell",
        "exit_code": 1,
        "duration_ms": 42,
    }
    llm = _event(
        kind=EventKind.LLM_TURN,
        prompt="a secret plan",
        response="the answer",
        prompt_tokens=5,
        completion_tokens=7,
        cached_tokens=1,
        latency_ms=12,
        cost_usd=0.01,
        stop_reason="end_turn",
        refusal_detected=False,
        stop_reason_detail={"raw": "nested smuggle"},
    )
    projected_llm = project_event_for_export(llm, DetailLevel.SUMMARY_ONLY)
    assert set(projected_llm.payload) == {
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "latency_ms",
        "cost_usd",
        "stop_reason",
        "refusal_detected",
    }
    smuggle = _event(kind=EventKind.TOOL_EXEC, tool={"cmd": "rm"}, exit_code=0)
    assert project_event_for_export(smuggle, "summary_only").payload == {"exit_code": 0}
    # Allowlisted string fields are still scrubbed.
    sneaky = _event(kind=EventKind.TOOL_EXEC, tool="run " + GH_TOKEN)
    assert "tool" not in project_event_for_export(sneaky, "summary_only").payload


def test_summary_only_scrubs_other_kinds() -> None:
    board = _event(kind=EventKind.BOARD_POST, text="see " + HOME_PATH)
    projected = project_event_for_export(board, DetailLevel.SUMMARY_ONLY)
    assert "text" not in projected.payload


def test_identity_fields_with_secrets_fail_closed() -> None:
    event = build_event(
        run_id="run-1", seq=1, tick=0, ts_ms=0, kind="llm.turn", agent_id="ops@example.org"
    )
    with pytest.raises(TelemetryScrubError):
        project_event_for_export(event, DetailLevel.FULL)


def test_unsupported_and_colliding_payloads_fail_closed() -> None:
    deep: dict[str, Any] = {}
    cursor = deep
    for _ in range(80):
        cursor["d"] = {}
        cursor = cursor["d"]
    with pytest.raises(TelemetryScrubError):
        project_event_for_export(_event(kind=EventKind.METRIC_SAMPLE, deep=deep), "full")
    colliding = _event(kind=EventKind.METRIC_SAMPLE, **{"10.77.0.1": 1, "10.77.0.2": 2})
    with pytest.raises(TelemetryScrubError):
        project_event_for_export(colliding, "full")


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    filler=st.text(alphabet=st.characters(codec="ascii", categories=("L", "N", "Zs")), max_size=30),
    picks=st.lists(st.sampled_from(HOSTILE_STRINGS), min_size=1, max_size=4),
    level=st.sampled_from(list(DetailLevel)),
    kind=st.sampled_from(list(EventKind)),
)
def test_property_projection_never_leaks(
    filler: str, picks: list[str], level: DetailLevel, kind: EventKind
) -> None:
    # Tokens are delimited by whitespace: a secret glued inside an alphanumeric run is
    # ambiguous by design (boundary lookarounds avoid redacting words like "task-").
    text = f" {filler} ".join(picks)
    event = _event(
        kind=kind,
        tool=text,
        stop_reason=text,
        body={"inner": [text, filler]},
        command=text,
    )
    projected = project_event_for_export(event, level, (DONOR_KEY[:12],))
    dumped = json.dumps(projected.model_dump(mode="json"))
    for secret in picks:
        assert secret not in dumped
    assert event_leak_count(projected, (DONOR_KEY[:12],)) == 0


# ---------------------------------------------------------------- store


def test_store_wal_pragmas_and_monotonic_seq(tmp_path: Path) -> None:
    with TelemetryStore(tmp_path / "t.db") as store:
        assert str(store.pragma("journal_mode")).lower() == "wal"
        assert store.pragma("synchronous") == 1
        assert store.pragma("foreign_keys") == 1
        with pytest.raises(TelemetryStoreError):
            store.pragma("user_version")
        a = store.append("run-a", kind="metric.sample", tick=0, ts_ms=0)
        b = store.append("run-b", kind="metric.sample", tick=0, ts_ms=0)
        c = store.append("run-a", kind=EventKind.LLM_TURN, tick=1, ts_ms=1, payload={"x": 1})
        assert (a.seq, b.seq, c.seq) == (1, 1, 2)
        assert store.latest_seq("run-a") == 2
        assert store.latest_seq("missing") == 0
        assert store.count_events("run-a") == 2
        assert [e.seq for e in store.iter_events("run-a", after_seq=1)] == [2]
        assert [e.seq for e in store.iter_events("run-a", limit=1)] == [1]
        assert store.run_ids() == ("run-a", "run-b")
        with pytest.raises(TelemetryStoreError):
            list(store.iter_events("run-a", after_seq=-1))
        with pytest.raises(TelemetryStoreError):
            list(store.iter_events("run-a", limit=-1))
        mirror = tmp_path / "mirror" / "a.ndjson"
        assert store.export_ndjson("run-a", mirror) == 2
        assert len(mirror.read_text(encoding="utf-8").splitlines()) == 2


def test_store_rolls_back_invalid_append(tmp_path: Path) -> None:
    with TelemetryStore(tmp_path / "t.db") as store:
        with pytest.raises(ValidationError):
            store.append("run-a", kind="metric.sample", tick=-1, ts_ms=0)
        assert store.latest_seq("run-a") == 0
        assert store.append("run-a", kind="metric.sample", tick=0, ts_ms=0).seq == 1


def test_store_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    with TelemetryStore(path) as store:
        store.append("run-a", kind="metric.sample", tick=0, ts_ms=0, payload={"v": 1})
        store._conn.execute("UPDATE events SET event_json = replace(event_json, '1}', '2}')")
        with pytest.raises(TelemetryStoreError):
            list(store.iter_events("run-a"))


def test_store_concurrent_writers_no_gaps(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    TelemetryStore(path).close()
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            with TelemetryStore(path) as store:
                for i in range(25):
                    store.append("run-x", kind="metric.sample", tick=i, ts_ms=i)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    with TelemetryStore(path) as store:
        assert [e.seq for e in store.iter_events("run-x")] == list(range(1, 101))


@settings(max_examples=25, deadline=None)
@given(runs=st.lists(st.sampled_from(["r1", "r2", "r3"]), min_size=1, max_size=40))
def test_property_seq_monotonic_per_run(runs: list[str]) -> None:
    with TelemetryStore(":memory:") as store:
        seen: dict[str, list[int]] = {}
        for i, run in enumerate(runs):
            seen.setdefault(run, []).append(
                store.append(run, kind="metric.sample", tick=i, ts_ms=i).seq
            )
        for run, seqs in seen.items():
            assert seqs == list(range(1, len(seqs) + 1))
            assert store.latest_seq(run) == len(seqs)


# ---------------------------------------------------------------- flusher


def test_flush_layout_determinism_and_verify(tmp_path: Path) -> None:
    store = _store_with_events(tmp_path / "t.db", count=11)
    events = list(store.iter_events("run-1"))
    store.close()
    first = flush_bundle(events, tmp_path / "a", "run-1", max_events_per_chunk=4)
    second = flush_bundle(events, tmp_path / "b", "run-1", max_events_per_chunk=4)
    assert first == second
    assert first.event_count == 11
    assert [c.event_count for c in first.chunks] == [4, 4, 3]
    assert first.chunks[0].path == f"chunks/000001-{first.chunks[0].sha256}.ndjson.gz"
    assert first.keyframes[-1].path == f"keyframes/000003-{first.keyframes[-1].sha256}.json.gz"
    for name in ("a", "b"):
        run_dir = bundle_run_dir(tmp_path / name, "run-1")
        assert (run_dir / "manifest.json").is_file()
    for ref in first.chunks:
        a = (bundle_run_dir(tmp_path / "a", "run-1") / ref.path).read_bytes()
        b = (bundle_run_dir(tmp_path / "b", "run-1") / ref.path).read_bytes()
        assert a == b
        assert hashlib.sha256(a).hexdigest() == ref.sha256
        assert gzip.decompress(a).count(b"\n") == ref.event_count
    verified = load_and_verify_bundle(tmp_path / "a", "run-1")
    assert [e.seq for e in verified.events] == list(range(1, 12))
    assert verified.keyframes[-1].seq == 11
    assert verified.keyframes[-1].vms
    dumped = json.dumps([e.model_dump(mode="json") for e in verified.events])
    assert HOME_PATH not in dumped
    assert "command" not in dumped


def test_flush_reflush_removes_stale_chunks(tmp_path: Path) -> None:
    events = [_event(seq=i, kind=EventKind.METRIC_SAMPLE, v=i) for i in range(1, 7)]
    flush_bundle(events, tmp_path, "run-1", max_events_per_chunk=1)
    manifest = flush_bundle(events, tmp_path, "run-1", max_events_per_chunk=3)
    chunks = sorted(p.name for p in (bundle_run_dir(tmp_path, "run-1") / "chunks").iterdir())
    assert chunks == [Path(ref.path).name for ref in manifest.chunks]
    load_and_verify_bundle(tmp_path, "run-1")


def test_flush_keyframe_board_tail_and_frontier(tmp_path: Path) -> None:
    events = [_event(seq=i, kind=EventKind.BOARD_POST, text=f"post {i}") for i in range(1, 41)] + [
        _event(seq=41, kind=EventKind.FRONTIER_UPDATE, problem_id="p1", value=1.5),
        _event(seq=42, kind=EventKind.RUN_LIFECYCLE, phase="finished"),
    ]
    manifest = flush_bundle(events, tmp_path, "run-1", detail_level="full")
    snapshot = load_and_verify_bundle(tmp_path, "run-1").keyframes[0]
    assert len(snapshot.board_tail) == 32
    assert snapshot.board_tail[-1]["seq"] == 40
    assert snapshot.frontier["p1"]["value"] == 1.5
    assert snapshot.run_state["phase"] == "finished"
    assert manifest.detail_level is DetailLevel.FULL


def test_flush_rejects_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_events_per_chunk"):
        flush_bundle([], tmp_path, "run-1", max_events_per_chunk=0)
    with pytest.raises(ValueError, match="strictly increasing"):
        flush_bundle([_event(seq=2), _event(seq=1)], tmp_path, "run-1")
    foreign = build_event(run_id="other", seq=1, tick=0, ts_ms=0, kind="llm.turn")
    with pytest.raises(ValueError, match="different run"):
        flush_bundle([foreign], tmp_path, "run-1")
    empty = flush_bundle([], tmp_path, "run-1")
    assert empty.event_count == 0
    assert load_and_verify_bundle(tmp_path, "run-1").events == ()


@settings(
    max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    count=st.integers(min_value=1, max_value=30),
    chunk=st.integers(min_value=1, max_value=10),
)
def test_property_flush_byte_identical(tmp_path: Path, count: int, chunk: int) -> None:
    events = [_event(seq=i, kind=EventKind.METRIC_SAMPLE, v=i * 3) for i in range(1, count + 1)]
    first = flush_bundle(events, tmp_path / "x", "run-1", max_events_per_chunk=chunk)
    raw_first = (bundle_run_dir(tmp_path / "x", "run-1") / "manifest.json").read_bytes()
    second = flush_bundle(events, tmp_path / "x", "run-1", max_events_per_chunk=chunk)
    raw_second = (bundle_run_dir(tmp_path / "x", "run-1") / "manifest.json").read_bytes()
    assert first == second
    assert raw_first == raw_second
    assert len(first.chunks) == -(-count // chunk)


def _tamper(tmp_path: Path, relative: str, data: bytes) -> None:
    (bundle_run_dir(tmp_path, "run-1") / relative).write_bytes(data)


def test_verify_detects_tampering(tmp_path: Path) -> None:
    events = [_event(seq=i, kind=EventKind.METRIC_SAMPLE, v=i) for i in range(1, 5)]
    manifest = flush_bundle(events, tmp_path, "run-1", max_events_per_chunk=2)
    chunk = manifest.chunks[0].path
    original = (bundle_run_dir(tmp_path, "run-1") / chunk).read_bytes()
    _tamper(tmp_path, chunk, original + b"x")
    with pytest.raises(BundleVerificationError, match="digest"):
        load_and_verify_bundle(tmp_path, "run-1")
    _tamper(tmp_path, chunk, original)
    _tamper(tmp_path, manifest.keyframes[1].path, b"junk")
    with pytest.raises(BundleVerificationError):
        load_and_verify_bundle(tmp_path, "run-1")
    flush_bundle(events, tmp_path, "run-1", max_events_per_chunk=2)
    manifest_path = bundle_run_dir(tmp_path, "run-1") / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["event_count"] = 5
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="invalid manifest"):
        load_and_verify_bundle(tmp_path, "run-1")
    manifest_path.unlink()
    with pytest.raises(BundleVerificationError, match="missing"):
        load_and_verify_bundle(tmp_path, "run-1")
    with pytest.raises(BundleVerificationError):
        load_and_verify_bundle(tmp_path, "nope")


def test_verify_rejects_forged_but_rehashed_leak(tmp_path: Path) -> None:
    """An attacker who rehashes everything still cannot ship an unscrubbed event."""
    flush_bundle([_event(seq=1, kind=EventKind.METRIC_SAMPLE, v=1)], tmp_path, "run-1")
    run_dir = bundle_run_dir(tmp_path, "run-1")
    leaky = build_event(
        run_id="run-1", seq=1, tick=0, ts_ms=0, kind="metric.sample", payload={"p": HOME_PATH}
    )
    line = json.dumps(leaky.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    body = flusher._gzip((line + "\n").encode("utf-8"))
    path = f"chunks/000001-{hashlib.sha256(body).hexdigest()}.ndjson.gz"
    (run_dir / path).write_bytes(body)
    manifest = RunManifest.model_validate_json((run_dir / "manifest.json").read_bytes())
    chunk = manifest.chunks[0].model_copy(
        update={"path": path, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}
    )
    forged = RunManifest.build(
        run_id="run-1",
        detail_level=manifest.detail_level,
        source_runtime=manifest.source_runtime,
        event_count=1,
        chunks=(chunk,),
        keyframes=manifest.keyframes,
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(forged.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(BundleVerificationError, match="unscrubbed"):
        load_and_verify_bundle(tmp_path, "run-1")


# ---------------------------------------------------------------- R2 publisher


AWS_EXAMPLE_KEY_ID = "AK" + "IAIOSFODNN7EXAMPLE"
AWS_EXAMPLE_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize(
    ("url", "extra", "signed", "signature"),
    [
        (
            "https://examplebucket.s3.amazonaws.com/test.txt",
            {"Range": "bytes=0-9"},
            "host;range;x-amz-content-sha256;x-amz-date",
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
        ),
        (
            "https://examplebucket.s3.amazonaws.com/?lifecycle",
            {},
            "host;x-amz-content-sha256;x-amz-date",
            "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543",
        ),
        (
            "https://examplebucket.s3.amazonaws.com/?max-keys=2&prefix=J",
            {},
            "host;x-amz-content-sha256;x-amz-date",
            "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7",
        ),
    ],
)
def test_sigv4_aws_reference_vectors(
    url: str, extra: dict[str, str], signed: str, signature: str
) -> None:
    headers = {
        "Host": "examplebucket.s3.amazonaws.com",
        "x-amz-date": "20130524T000000Z",
        "x-amz-content-sha256": EMPTY_SHA,
        **extra,
    }
    auth = sign_v4(
        method="GET",
        url=url,
        headers=headers,
        payload_sha256=EMPTY_SHA,
        access_key_id=AWS_EXAMPLE_KEY_ID,
        secret_access_key=AWS_EXAMPLE_SECRET,
        region="us-east-1",
        amz_date="20130524T000000Z",
    )
    assert auth == (
        f"AWS4-HMAC-SHA256 Credential={AWS_EXAMPLE_KEY_ID}/20130524/us-east-1/s3/aws4_request, "
        f"SignedHeaders={signed}, Signature={signature}"
    )


class _RecordingTransport:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, str], bytes]] = []
        self.fail_on = fail_on

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]:
        self.calls.append((method, url, dict(headers), body))
        if self.fail_on is not None and url.endswith(self.fail_on):
            return 503, b"busy"
        return 200, b""


def _config(prefix: str = "dvr") -> S3Config:
    return S3Config(
        endpoint="https://" + "a" * 32 + ".r2.cloudflarestorage.com",
        bucket="swarm-telemetry",
        access_key_id="test-access",
        secret_access_key="test-secret-value",
        prefix=prefix,
    )


def test_publisher_uploads_immutable_first_manifest_last(tmp_path: Path) -> None:
    events = [_event(seq=i, kind=EventKind.METRIC_SAMPLE, v=i) for i in range(1, 6)]
    manifest = flush_bundle(events, tmp_path, "run-1", max_events_per_chunk=2)
    transport = _RecordingTransport()
    publisher = R2Publisher(
        _config(), transport=transport, clock=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    )
    result = publisher.publish_bundle(tmp_path, "run-1")
    assert result.index_bytes_sha256 == hashlib.sha256(transport.calls[-1][3]).hexdigest()
    assert RunManifest.model_validate_json(transport.calls[-1][3]) == manifest
    assert result.uploaded_keys[-1] == "dvr/runs/run-1/manifest.json"
    assert len(result.uploaded_keys) == 3 + 3 + 1
    for method, url, headers, body in transport.calls[:-1]:
        assert method == "PUT"
        assert url.startswith(_config().endpoint + "/swarm-telemetry/dvr/runs/")
        assert headers["cache-control"] == IMMUTABLE_CACHE_CONTROL
        assert headers["x-amz-content-sha256"] == hashlib.sha256(body).hexdigest()
        assert headers["x-amz-date"] == "20260102T030405Z"
        assert headers["authorization"].startswith(
            "AWS4-HMAC-SHA256 Credential=test-access/20260102/auto/s3/aws4_request"
        )
    last_headers = transport.calls[-1][2]
    assert last_headers["cache-control"] == MANIFEST_CACHE_CONTROL
    assert "test-secret-value" not in json.dumps([c[2] for c in transport.calls])


def test_publisher_stops_before_manifest_on_failure(tmp_path: Path) -> None:
    flush_bundle([_event(seq=1, kind=EventKind.METRIC_SAMPLE)], tmp_path, "run-1")
    transport = _RecordingTransport(fail_on=".json.gz")
    with pytest.raises(PublishError, match=r"^upload failed$"):
        R2Publisher(_config(""), transport=transport).publish_bundle(tmp_path, "run-1")
    assert not any(url.endswith("manifest.json") for _, url, _, _ in transport.calls)


def test_publisher_refuses_unverified_bundle(tmp_path: Path) -> None:
    transport = _RecordingTransport()
    with pytest.raises(BundleVerificationError):
        R2Publisher(_config(), transport=transport).publish_bundle(tmp_path, "run-1")
    assert transport.calls == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint": "http://insecure.example"},
        {"endpoint": "https://user:pass@example.org"},
        {"endpoint": "https://example.org?x=y"},
        {"endpoint": "https://example.org#x"},
        {"endpoint": "https://acct.example/path"},
        {"bucket": "a/b"},
        {"access_key_id": ""},
    ],
)
def test_s3_config_validation(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        replace(_config(), **kwargs)
    assert "secret" not in repr(replace(_config(), secret_access_key="zzzsecret"))


# ---------------------------------------------------------------- OpenSwarm importer


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _make_export(root: Path, *, seal: tuple[str, ...] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        root / "inputs.jsonl",
        [
            {"seq": 1, "t": 1_700_000_000_000, "k": "open"},
            {"seq": 2, "t": 5, "k": "act", "agent": "local/agent-1", "body": {"x": 1}},
        ],
    )
    events: list[Any] = [
        {"n": 1, "seq": 1, "t": 0, "actor": "world", "kind": "task.post", "data": {"type": "open"}},
        {
            "n": 2,
            "seq": 2,
            "t": 5,
            "actor": "local/agent-1",
            "kind": "task.post",
            "data": {"type": "msg", "channel": "c", "to": "x", "text": "key " + OPENAI_KEY},
        },
        {
            "n": 3,
            "seq": 2,
            "t": 5,
            "actor": "local/agent-1",
            "kind": "score",
            "data": {"points": 3, "label": "free text " + HOME_PATH},
        },
        {"n": 4, "seq": 3, "t": 9, "actor": "world", "kind": "mystery.kind", "data": {}},
        {"n": 5, "seq": 3, "t": 9, "actor": "local/agent-2", "kind": "task.refused"},
        {
            "n": 6,
            "seq": 4,
            "t": 12,
            "actor": "world",
            "kind": "task.post",
            "data": {"type": "close"},
        },
        "not-an-object",
    ]
    _write_jsonl(root / "events.jsonl", events)
    with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{broken json\n")
    _write_jsonl(
        root / "spend.jsonl",
        [
            {
                "at_ms": 1_700_000_000_004,
                "agent": "local/agent-1",
                "model": "m-1",
                "status": "start",
            },
            {
                "at_ms": 1_700_000_000_007,
                "agent": "local/agent-1",
                "model": "m-1",
                "input_tokens": 100,
                "output_tokens": 20,
                "cached_tokens": 5,
                "ms": 300,
                "status": "ok",
                "phase": "settled",
                "basis": "usage",
                "request": "req-1",
                "prompt": "hidden prompt " + ANTHROPIC_KEY,
            },
        ],
    )
    (root / "final.json").write_text(
        json.dumps({"state": "closed", "closeReason": "time limit"}), encoding="utf-8"
    )
    (root / "replay.json").write_text(
        json.dumps({"match": True, "events": 6, "inputs": 2, "world": "w"}), encoding="utf-8"
    )
    names = seal or ("events.jsonl", "inputs.jsonl", "spend.jsonl", "final.json", "replay.json")
    files = {
        name: {"sha256": "sha256:" + hashlib.sha256((root / name).read_bytes()).hexdigest()}
        for name in names
    }
    manifest = {"recordFormat": {"name": "openswarm-run", "version": 1}, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_openswarm_import_mapping(tmp_path: Path) -> None:
    export = _make_export(tmp_path / "export")
    with TelemetryStore(tmp_path / "t.db") as store:
        report = import_openswarm_export(export, store, "os-run")
        events = list(store.iter_events("os-run"))
        with pytest.raises(OpenSwarmImportError, match="already has events"):
            import_openswarm_export(export, store, "os-run")
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    kinds = [e.kind for e in events]
    assert kinds[0] is EventKind.RUN_LIFECYCLE
    assert events[0].payload["phase"] == "started"
    assert kinds[-1] is EventKind.RUN_LIFECYCLE
    assert events[-1].payload["phase"] == "finished"
    assert events[-1].payload["replay"] == {"match": True, "events": 6, "inputs": 2}
    assert EventKind.ORACLE_VERDICT not in kinds
    assert EventKind.BOARD_POST not in kinds
    assert report.clock == "absolute_ms"
    assert events[0].ts_ms == 1_700_000_000_000
    llm = [e for e in events if e.kind is EventKind.LLM_TURN]
    assert len(llm) == 1
    assert llm[0].tick == 7
    assert llm[0].ts_ms == 1_700_000_000_007
    assert llm[0].payload["prompt_tokens"] == 100
    assert llm[0].payload["latency_ms"] == 300
    assert "cost_usd" not in llm[0].payload
    assert llm[0].agent_id == "local/agent-1"
    assert llm[0].model_id == "m-1"
    msg = next(e for e in events if e.payload.get("signal") == "task.post.msg")
    assert "text" not in json.dumps(msg.payload["message"])
    assert msg.payload["source"]["n"] == 2
    score = next(e for e in events if e.payload.get("signal") == "score")
    assert score.payload["data"] == {"points": 3}
    close = next(e for e in events if e.payload.get("signal") == "task.post.close")
    assert close.kind is EventKind.ARENA_SIGNAL
    assert llm[0].seq < close.seq < events[-1].seq
    assert events[-1].tick == 12
    assert events[-1].ts_ms == 1_700_000_000_012
    assert report.skipped["events:malformed"] == 2
    assert report.skipped["events:unknown_kind"] == 1
    assert report.skipped["spend:start_row"] == 1
    assert report.finished is True
    assert report.to_json()["openswarm_attestation_note"] == OPENSWARM_ATTESTATION_NOTE


def test_openswarm_import_bundle_is_scrubbed_and_noted(tmp_path: Path) -> None:
    export = _make_export(tmp_path / "export")
    manifest, report = import_openswarm_bundle(export, "os-run", tmp_path / "out")
    assert manifest.source_runtime is SourceRuntime.OPENSWARM_NATIVE
    assert manifest.openswarm_attestation_note == OPENSWARM_ATTESTATION_NOTE
    assert "Witness" in (manifest.openswarm_attestation_note or "")
    verified = load_and_verify_bundle(tmp_path / "out", manifest.run_id)
    dumped = json.dumps([e.model_dump(mode="json") for e in verified.events])
    for leaked in (OPENAI_KEY, ANTHROPIC_KEY, HOME_PATH, "hidden prompt"):
        assert leaked not in dumped
    assert len(verified.events) == report.imported


def test_openswarm_unsealed_optional_files_ignored(tmp_path: Path) -> None:
    export = _make_export(tmp_path / "export", seal=("events.jsonl",))
    with TelemetryStore(":memory:") as store:
        report = import_openswarm_export(export, store, "os-run")
        kinds = [e.kind for e in store.iter_events("os-run")]
    assert report.clock == "game_ms"
    assert EventKind.LLM_TURN not in kinds
    assert report.finished is False


def test_openswarm_import_fails_closed(tmp_path: Path) -> None:
    export = _make_export(tmp_path / "export")
    with (export / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with TelemetryStore(":memory:") as store, pytest.raises(OpenSwarmImportError, match="SHA"):
        import_openswarm_export(export, store, "os-run")
    (export / "manifest.json").write_text(json.dumps({"recordFormat": {"name": "x"}}))
    with TelemetryStore(":memory:") as store, pytest.raises(OpenSwarmImportError, match="v1"):
        import_openswarm_export(export, store, "os-run")
    (export / "manifest.json").write_text("{nope")
    with TelemetryStore(":memory:") as store, pytest.raises(OpenSwarmImportError, match="JSON"):
        import_openswarm_export(export, store, "os-run")
    (export / "manifest.json").write_text(
        json.dumps({"recordFormat": {"name": "openswarm-run", "version": 1}, "files": []})
    )
    with TelemetryStore(":memory:") as store, pytest.raises(OpenSwarmImportError, match="bind"):
        import_openswarm_export(export, store, "os-run")
    with TelemetryStore(":memory:") as store, pytest.raises(OpenSwarmImportError, match="missing"):
        import_openswarm_export(tmp_path / "nothing", store, "os-run")


def test_openswarm_list_style_manifest(tmp_path: Path) -> None:
    export = _make_export(tmp_path / "export")
    digest = hashlib.sha256((export / "events.jsonl").read_bytes()).hexdigest()
    (export / "manifest.json").write_text(
        json.dumps(
            {
                "recordFormat": {"name": "openswarm-run", "version": 1},
                "files": [{"path": "events.jsonl", "sha256": digest}],
            }
        )
    )
    with TelemetryStore(":memory:") as store:
        assert import_openswarm_export(export, store, "os-run").imported > 0


# ---------------------------------------------------------------- CLI


def test_cli_flush_verify_import(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "t.db"
    _store_with_events(db, count=9).close()
    out = tmp_path / "bundle"
    assert (
        main(
            [
                "telemetry",
                "flush",
                "--db",
                str(db),
                "--run-id",
                "run-1",
                "--out",
                str(out),
                "--chunk-size",
                "4",
            ]
        )
        == 0
    )
    flushed = json.loads(capsys.readouterr().out)
    assert flushed["chunks"] == 3
    assert flushed["detail_level"] == "summary_only"
    assert main(["telemetry", "verify", "--bundle", str(out), "--run-id", "run-1"]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["ok"] is True
    assert verified["manifest_sha256"] == flushed["manifest_sha256"]

    export = _make_export(tmp_path / "export")
    assert (
        main(
            [
                "telemetry",
                "import-openswarm",
                "--export-dir",
                str(export),
                "--run-id",
                "os-run",
                "--out",
                str(out),
                "--detail-level",
                "full",
            ]
        )
        == 0
    )
    imported = json.loads(capsys.readouterr().out)
    assert imported["finished"] is True
    assert main(["telemetry", "verify", "--bundle", str(out), "--run-id", "os-run"]) == 0


def test_cli_telemetry_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = str(tmp_path / "o")
    assert (
        main(["telemetry", "flush", "--db", str(tmp_path / "x.db"), "--run-id", "r", "--out", out])
        == 1
    )
    TelemetryStore(tmp_path / "empty.db").close()
    assert (
        main(
            [
                "telemetry",
                "flush",
                "--db",
                str(tmp_path / "empty.db"),
                "--run-id",
                "r",
                "--out",
                out,
            ]
        )
        == 1
    )
    assert main(["telemetry", "verify", "--bundle", out, "--run-id", "r"]) == 1
    assert (
        main(["telemetry", "import-openswarm", "--export-dir", out, "--run-id", "r", "--out", out])
        == 1
    )
    assert "error:" in capsys.readouterr().err
    assert main(["telemetry"]) != 0


@pytest.mark.parametrize("run_id", ["../escape", "ok..bad", ".hidden", "nested/id", "x" * 129])
def test_invalid_empty_run_never_creates_output(tmp_path: Path, run_id: str) -> None:
    out = tmp_path / "out"
    with pytest.raises(BundleVerificationError):
        flush_bundle([], out, run_id)
    assert not out.exists()


@pytest.mark.parametrize(
    "relative", [".", "runs", "runs/run-1", "runs/run-1/chunks", "runs/run-1/keyframes"]
)
def test_bundle_rejects_symlink_components(tmp_path: Path, relative: str) -> None:
    out = tmp_path / "out"
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = out / relative
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        flush_bundle([_event()], out, "run-1")
    with pytest.raises(BundleVerificationError):
        load_and_verify_bundle(out, "run-1")
    assert not list(target.iterdir())


@pytest.mark.parametrize("kind", list(EventKind))
def test_summary_all_kinds_fail_closed(kind: EventKind) -> None:
    event = _event(
        kind=kind,
        unknown="private text",
        step="private",
        exit_code=True,
        latency_ms="12",
        state="not_public",
        verdict="not_public",
        stop_reason="not_public",
        cost_usd=1.25,
        spend_provenance="reported",
    )
    assert project_event_for_export(event, "summary_only").payload == (
        {"cost_usd": 1.25, "spend_provenance": "reported"} if kind is EventKind.LLM_TURN else {}
    )


def _rewrite_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


@pytest.mark.parametrize(
    "change",
    ["last_seq", "first_tick", "missing_frame", "fold", "projection", "missing_note", "leaky_note"],
)
def test_verify_replays_export_contract(tmp_path: Path, change: str) -> None:
    directory = bundle_run_dir(tmp_path, "run-1")
    manifest = flush_bundle(
        [_event(stdout="private text")], tmp_path, "run-1", detail_level="full"
    ).model_dump(mode="json")
    if change in ("first_tick", "last_seq"):
        manifest["chunks"][0][change] += 1
    elif change == "missing_frame":
        manifest["keyframes"] = []
    elif change == "projection":
        manifest["detail_level"] = "summary_only"
    elif change == "missing_note":
        manifest["source_runtime"] = "openswarm_native"
    elif change == "leaky_note":
        manifest["openswarm_attestation_note"] = HOME_PATH
    else:
        ref = manifest["keyframes"][0]
        snapshot = json.loads(gzip.decompress((directory / ref["path"]).read_bytes()))
        snapshot["run_state"] = {"unearned": 1}
        body = flusher._gzip(canonical_json_bytes(snapshot))
        digest = hashlib.sha256(body).hexdigest()
        ref.update(path=f"keyframes/000001-{digest}.json.gz", sha256=digest, bytes=len(body))
        (directory / ref["path"]).write_bytes(body)
    _rewrite_manifest(directory, manifest)
    with pytest.raises(BundleVerificationError):
        load_and_verify_bundle(tmp_path, "run-1")


def test_failed_replacement_preserves_previous_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = flush_bundle([_event(kind=EventKind.RUN_LIFECYCLE, phase="started")], tmp_path, "run-1")
    write = flusher._write_atomic

    def fail(root: Path, relative: Path, data: bytes) -> None:
        if relative.name == "manifest.json":
            raise OSError("interrupted")
        write(root, relative, data)

    with monkeypatch.context() as patch:
        patch.setattr(flusher, "_write_atomic", fail)
        with pytest.raises(OSError):
            flush_bundle(
                [_event(kind=EventKind.RUN_LIFECYCLE, phase="finished")], tmp_path, "run-1"
            )
    assert load_and_verify_bundle(tmp_path, "run-1").manifest == old
    new = flush_bundle([_event(kind=EventKind.RUN_LIFECYCLE, phase="finished")], tmp_path, "run-1")
    assert old.chunks[0].path != new.chunks[0].path
    assert old.keyframes[0].path != new.keyframes[0].path


def test_publish_uses_only_verified_snapshot(tmp_path: Path) -> None:
    flush_bundle([_event()], tmp_path, "run-1")
    snapshot = load_and_verify_bundle(tmp_path, "run-1").artifacts
    uploaded: dict[str, bytes] = {}

    def transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]:
        if not uploaded:
            for relative in snapshot:
                (bundle_run_dir(tmp_path, "run-1") / relative).unlink()
        uploaded[url.split("/run-1/")[1]] = body
        return 200, b""

    receipt = R2Publisher(_config(), transport).publish_bundle(tmp_path, "run-1")
    assert uploaded == snapshot
    assert receipt.index_bytes_sha256 == hashlib.sha256(uploaded["manifest.json"]).hexdigest()


def test_import_parses_sealed_bytes_and_counts_unknown_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _make_export(tmp_path / "export")
    path = export / "events.jsonl"
    _write_jsonl(
        path,
        [{"kind": "task.post", "t": 0, "data": {"type": "private-subtype", "private-key": True}}],
    )
    meta = json.loads((export / "manifest.json").read_bytes())
    meta["files"]["events.jsonl"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (export / "manifest.json").write_text(json.dumps(meta))
    capture = importer._load_manifest

    def swap(root: Path) -> dict[str, bytes]:
        sealed = capture(root)
        path.write_text("{}\n")
        return sealed

    monkeypatch.setattr(importer, "_load_manifest", swap)
    with TelemetryStore(":memory:") as store:
        import_openswarm_export(export, store, "os-run")
        signal = next(store.iter_events("os-run")).payload
        assert signal["unknown_subtype_count"] == signal["dropped_field_count"] == 1
        assert "private" not in json.dumps(signal)


def test_bounded_reads_and_atomic_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flush_bundle([_event(output="x" * 10000)], tmp_path, "run-1", detail_level="full")
    monkeypatch.setattr(flusher, "MAX_DECOMPRESSED_CHUNK_BYTES", 1000)
    with pytest.raises(BundleVerificationError, match="budget"):
        load_and_verify_bundle(tmp_path, "run-1")
    export = _make_export(tmp_path / "export")
    with TelemetryStore(":memory:") as store:
        for name in ("MAX_IMPORT_LINE_BYTES", "MAX_IMPORT_EVENTS", "MAX_IMPORT_TOTAL_BYTES"):
            with monkeypatch.context() as patch:
                patch.setattr(importer, name, 1)
                with pytest.raises(OpenSwarmImportError, match="budget"):
                    import_openswarm_export(export, store, "os-run")
            assert store.count_events("os-run") == 0
        store._conn.execute(
            "CREATE TRIGGER stop BEFORE INSERT ON events WHEN NEW.seq=2 BEGIN SELECT RAISE(ABORT, 'stop'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            import_openswarm_export(export, store, "os-run")
        assert store.count_events("os-run") == 0


def test_invalid_manifest_never_prints_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flush_bundle([], tmp_path, "run-1")
    marker = "PRIVATE-MARKER-123"
    _tamper(tmp_path, "manifest.json", json.dumps({marker: marker, "event_count": marker}).encode())
    with pytest.raises(BundleVerificationError) as caught:
        load_and_verify_bundle(tmp_path, "run-1")
    assert marker not in str(caught.value)
    assert main(["telemetry", "verify", "--bundle", str(tmp_path), "--run-id", "run-1"]) == 1
    stderr = capsys.readouterr().err
    assert "invalid manifest" in stderr and marker not in stderr


def test_opaque_summary_and_cli_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    marker = "previously-unknown-sensitive-slug"
    event = build_event(
        run_id=marker,
        seq=1,
        tick=0,
        ts_ms=0,
        kind="board.post",
        payload={"post_id": marker, "channel": marker},
        node_id=marker,
        vm_id=marker,
        agent_id=marker,
        cohort=marker,
        model_id=marker,
    )
    manifest = flush_bundle([event], tmp_path, marker)
    verified = load_and_verify_bundle(tmp_path, manifest.run_id)
    assert manifest.run_id != marker
    assert not (tmp_path / "runs" / marker).exists()
    assert verified.events == (project_event_for_export(event, "summary_only"),)
    assert (
        marker not in verified.events[0].model_dump_json() + verified.keyframes[0].model_dump_json()
    )
    for db_exists in (False, True):
        db = tmp_path / marker
        if db_exists:
            TelemetryStore(db).close()
        assert (
            main(
                ["telemetry", "flush", "--db", str(db), "--run-id", marker, "--out", str(tmp_path)]
            )
            == 1
        )
        assert marker not in capsys.readouterr().err


def test_attestation_cannot_carry_text(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="attestation"):
        flush_bundle(
            [],
            tmp_path,
            "run-1",
            source_runtime="openswarm_native",
            openswarm_attestation_note="unknown-slug",
        )
    manifest = flush_bundle([], tmp_path, "run-1").model_dump(mode="json")
    manifest.update(source_runtime="openswarm_native", openswarm_attestation_note="unknown-slug")
    _rewrite_manifest(bundle_run_dir(tmp_path, "run-1"), manifest)
    with pytest.raises(BundleVerificationError):
        load_and_verify_bundle(tmp_path, "run-1")


def test_verification_accepts_other_compressors_and_caps_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical_gzip = flusher._gzip

    def alternate(raw: bytes) -> bytes:
        canonical = canonical_gzip(raw)
        stored = gzip.compress(raw, compresslevel=0, mtime=0)
        assert stored[10:] != canonical[10:]
        return canonical[:10] + stored[10:]

    with monkeypatch.context() as patch:
        patch.setattr(flusher, "_gzip", alternate)
        flush_bundle([_event()], tmp_path, "run-1")
    assert len(load_and_verify_bundle(tmp_path, "run-1").events) == 1
    monkeypatch.setattr(flusher, "MAX_VERIFIED_EVENTS", 0)
    with pytest.raises(BundleVerificationError, match="event budget"):
        load_and_verify_bundle(tmp_path, "run-1")


@pytest.mark.parametrize("offset,value", [(3, 8), (4, 1), (8, 42), (9, 3)])
def test_bad_gzip_header_prevents_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: int, value: int
) -> None:
    canonical_gzip = flusher._gzip

    def bad_header(raw: bytes) -> bytes:
        data = bytearray(canonical_gzip(raw))
        data[offset] = value
        return bytes(data)

    monkeypatch.setattr(flusher, "_gzip", bad_header)
    flush_bundle([_event()], tmp_path, "run-1")
    transport = _RecordingTransport()
    with pytest.raises(BundleVerificationError, match="gzip header"):
        R2Publisher(_config(), transport=transport).publish_bundle(tmp_path, "run-1")
    assert not transport.calls


def test_flush_output_error_hides_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "private-filename.db"
    _store_with_events(db).close()
    args = ["telemetry", "flush", "--db", str(db), "--run-id", "run-1", "--out", str(db)]
    assert main(args) == 1
    assert capsys.readouterr().err == "error: telemetry filesystem operation failed\n"
    export = _make_export(tmp_path / "export")
    import_args = [
        "telemetry",
        "import-openswarm",
        "--export-dir",
        str(export),
        "--run-id",
        "run-1",
        "--out",
        str(db),
    ]
    assert main(import_args) == 1
    assert capsys.readouterr().err == "error: telemetry filesystem operation failed\n"


@pytest.mark.parametrize("state", [None, "open", "pending", "closed"])
def test_import_requires_settlement_and_persists_provenance(
    tmp_path: Path, state: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    open_epoch = 1791949195638
    close_tick = 50180
    receipt_at_ms = 1791949195871
    export = _make_export(tmp_path / "export")
    _write_jsonl(
        export / "inputs.jsonl",
        [{"seq": 1, "t": open_epoch, "k": "open"}],
    )
    _write_jsonl(
        export / "events.jsonl",
        [
            {
                "n": 1,
                "seq": 1,
                "t": 0,
                "actor": "world",
                "kind": "task.post",
                "data": {"type": "open"},
            },
            {
                "n": 2,
                "seq": 2,
                "t": close_tick,
                "actor": "world",
                "kind": "task.post",
                "data": {"type": "close"},
            },
        ],
    )
    (export / "final.json").write_text(json.dumps({"state": state} if state else {}))
    statuses = [None, "pending", "in-flight", "failed", 500, True, 201, "settled", "completed"]
    rows = [{"at_ms": open_epoch + n, "status": status} for n, status in enumerate(statuses)]
    _write_jsonl(
        export / "spend.jsonl",
        [
            *rows,
            {"at_ms": open_epoch + 20, "status": 200, "phase": "dispatched"},
            {"at_ms": open_epoch + 21, "status": 200, "basis": "upstream_error"},
            {"at_ms": open_epoch + 22, "status": 200, "phase": "settled"},
            # OpenSwarm bc9164b collector fixture nanocodex-5-60s/spend.jsonl.
            {
                "at_ms": receipt_at_ms,
                "agent": "local/agent-2",
                "request": "local/agent-2-9",
                "route": "/v1/responses",
                "model": "gpt-6-luna",
                "status": 200,
                "input_tokens": 6910,
                "output_tokens": 211,
                "cached_tokens": 0,
                "usd": 0.0007965,
                "basis": "usage",
                "ms": 4480,
            },
        ],
    )
    meta = json.loads((export / "manifest.json").read_bytes())
    for name in ("inputs.jsonl", "events.jsonl", "final.json", "spend.jsonl"):
        meta["files"][name]["sha256"] = hashlib.sha256((export / name).read_bytes()).hexdigest()
    (export / "manifest.json").write_text(json.dumps(meta))
    db = tmp_path / "data.db"
    with TelemetryStore(db) as store:
        report = import_openswarm_export(export, store, "input")
        assert report.finished == (state == "closed")
        imported = list(store.iter_events("input"))
        llm_events = [e for e in imported if e.kind is EventKind.LLM_TURN]
        assert len(llm_events) == 1
        assert llm_events[0].tick == 233
        assert llm_events[0].ts_ms == receipt_at_ms
        close_event = next(e for e in imported if e.payload.get("signal") == "task.post.close")
        assert close_event.tick == close_tick
        assert close_event.ts_ms == open_epoch + close_tick
        assert llm_events[0].seq < close_event.seq
        if state == "closed":
            assert imported[-1].kind is EventKind.RUN_LIFECYCLE
            assert imported[-1].payload["phase"] == "finished"
            assert imported[-1].tick == close_tick
            assert imported[-1].ts_ms == open_epoch + close_tick
    assert (
        main(["telemetry", "flush", "--db", str(db), "--run-id", "input", "--out", str(tmp_path)])
        == 0
    )
    public = json.loads(capsys.readouterr().out)["run_id"]
    manifest = load_and_verify_bundle(tmp_path, public).manifest
    assert manifest.source_runtime is SourceRuntime.OPENSWARM_NATIVE
    assert manifest.openswarm_attestation_note == OPENSWARM_ATTESTATION_NOTE
    with TelemetryStore(db) as store:
        store._conn.execute("DELETE FROM run_provenance")
        with pytest.raises(TelemetryStoreError, match="unrecorded"):
            store.provenance("input")


def test_openswarm_spend_clock_edge_cases(tmp_path: Path) -> None:
    open_epoch = 1791949195638
    close_tick = 50180
    receipt_at_ms = 1791949195871

    # 1. Without sealed inputs.jsonl (open_t is None), absolute at_ms stays on ts_ms
    # and tick stays at 0 so the receipt sorts before close without distorting finish.
    export_no_inputs = _make_export(
        tmp_path / "no-inputs", seal=("events.jsonl", "spend.jsonl", "final.json")
    )
    _write_jsonl(
        export_no_inputs / "events.jsonl",
        [
            {
                "n": 1,
                "seq": 1,
                "t": 0,
                "actor": "world",
                "kind": "task.post",
                "data": {"type": "open"},
            },
            {
                "n": 2,
                "seq": 2,
                "t": close_tick,
                "actor": "world",
                "kind": "task.post",
                "data": {"type": "close"},
            },
        ],
    )
    _write_jsonl(
        export_no_inputs / "spend.jsonl",
        [
            {
                "at_ms": receipt_at_ms,
                "agent": "local/agent-2",
                "model": "gpt-6-luna",
                "status": 200,
                "input_tokens": 100,
                "output_tokens": 10,
                "ms": 50,
                "basis": "usage",
            },
            {
                "t": 120,
                "agent": "local/agent-3",
                "model": "gpt-6-luna",
                "status": 200,
                "phase": "settled",
                "basis": "usage",
                "input_tokens": 50,
                "output_tokens": 5,
                "ms": 20,
            },
            {
                "at_ms": True,
                "status": 200,
                "phase": "settled",
                "basis": "usage",
                "input_tokens": 1,
                "output_tokens": 1,
                "ms": 1,
            },
        ],
    )
    meta = json.loads((export_no_inputs / "manifest.json").read_bytes())
    for name in ("events.jsonl", "spend.jsonl"):
        meta["files"][name]["sha256"] = hashlib.sha256(
            (export_no_inputs / name).read_bytes()
        ).hexdigest()
    (export_no_inputs / "manifest.json").write_text(json.dumps(meta))
    with TelemetryStore(":memory:") as store:
        report = import_openswarm_export(export_no_inputs, store, "unaligned-run")
        events = list(store.iter_events("unaligned-run"))
    assert report.clock == "game_ms"
    assert report.skipped["spend:malformed"] == 1
    llm = [e for e in events if e.kind is EventKind.LLM_TURN]
    close_ev = next(e for e in events if e.payload.get("signal") == "task.post.close")
    assert [(e.tick, e.ts_ms) for e in llm] == [(0, receipt_at_ms), (120, 120)]
    assert llm[0].payload["source"]["clock"] == "absolute_ms"
    assert llm[0].payload["source"]["tick_clock"] == "unaligned"
    assert events[0].kind is EventKind.RUN_LIFECYCLE and events[0].payload["phase"] == "started"
    assert llm[-1].seq < close_ev.seq < events[-1].seq
    assert events[-1].tick == close_tick and events[-1].ts_ms == close_tick

    # 2. Pre-open clock skew clamps tick to 0 while keeping absolute ts_ms and finish intact.
    export_skew = _make_export(tmp_path / "skew")
    _write_jsonl(export_skew / "inputs.jsonl", [{"seq": 1, "t": open_epoch, "k": "open"}])
    _write_jsonl(
        export_skew / "events.jsonl",
        [
            {
                "n": 1,
                "seq": 1,
                "t": 0,
                "actor": "world",
                "kind": "task.post",
                "data": {"type": "open"},
            },
            {
                "n": 2,
                "seq": 2,
                "t": close_tick,
                "actor": "world",
                "kind": "task.post",
                "data": {"type": "close"},
            },
        ],
    )
    _write_jsonl(
        export_skew / "spend.jsonl",
        [
            {
                "at_ms": open_epoch - 8,
                "agent": "local/agent-2",
                "model": "gpt-6-luna",
                "status": 200,
                "input_tokens": 100,
                "output_tokens": 10,
                "ms": 50,
                "basis": "usage",
            },
        ],
    )
    meta_skew = json.loads((export_skew / "manifest.json").read_bytes())
    for name in ("inputs.jsonl", "events.jsonl", "spend.jsonl"):
        meta_skew["files"][name]["sha256"] = hashlib.sha256(
            (export_skew / name).read_bytes()
        ).hexdigest()
    (export_skew / "manifest.json").write_text(json.dumps(meta_skew))
    with TelemetryStore(":memory:") as store:
        import_openswarm_export(export_skew, store, "skew-run")
        skew_events = list(store.iter_events("skew-run"))
    skew_llm = next(e for e in skew_events if e.kind is EventKind.LLM_TURN)
    skew_close = next(e for e in skew_events if e.payload.get("signal") == "task.post.close")
    assert skew_events[0].payload["phase"] == "started"
    assert skew_llm.tick == 0
    assert skew_llm.ts_ms == open_epoch - 8
    assert skew_llm.seq < skew_close.seq < skew_events[-1].seq
    assert skew_events[-1].tick == close_tick
    assert skew_events[-1].ts_ms == open_epoch + close_tick


def test_custom_origin_requires_both_options() -> None:
    config = _config()
    assert config.access_key_id not in repr(config) and config.secret_access_key not in repr(config)
    host = "s3.example.org"
    custom = {"allow_custom_endpoint": True, "trusted_endpoint_hosts": (host,)}
    assert replace(config, endpoint="https://" + host, **custom).host == host
    for options in ({}, {"allow_custom_endpoint": True}, {"trusted_endpoint_hosts": (host,)}):
        with pytest.raises(ValueError):
            replace(config, endpoint="https://" + host, **options)
    for denied in ("127.0.0.1", "169.254.169.254", "10.1.2.3", "localhost", "[::1]"):
        with pytest.raises(ValueError):
            replace(
                config,
                endpoint="https://" + denied,
                allow_custom_endpoint=True,
                trusted_endpoint_hosts=(denied,),
            )


@pytest.mark.parametrize("mode", ["private", "redirect", "deadline", "success"])
def test_direct_transport_boundary(
    mode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    host = _config().host
    connected: list[str] = []
    closed: list[bool] = []
    keylog = tmp_path / "keylog"
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog))
    monkeypatch.setenv("HTTPS_PROXY", "http://forbidden.invalid")

    async def resolve(_loop: Any, name: str, port: int, **kwargs: Any) -> Any:
        assert name == host and port == 443
        ip = "127.0.0.1" if mode == "private" else "1.1.1.1"
        return [(2, 1, 6, "", (ip, port))]

    class Peer:
        transport: Any

        def __init__(self) -> None:
            self.transport = self
            self.lines = iter(
                [
                    b"HTTP/1.1 302 Found\r\n" if mode == "redirect" else b"HTTP/1.1 200 OK\r\n",
                    b"\r\n",
                ]
            )

        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

        async def readline(self) -> bytes:
            if mode == "deadline":
                await asyncio.sleep(5)
            return next(self.lines)

        def abort(self) -> None:
            closed.append(True)

    async def connect(address: str, port: int, **kwargs: Any) -> Any:
        assert address == "1.1.1.1" and kwargs["server_hostname"] == host
        context = kwargs["ssl"]
        assert context.keylog_filename is None and not keylog.exists()
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        assert context.verify_flags & ssl.VERIFY_X509_STRICT
        assert context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
        connected.append(address)
        return Peer(), Peer()

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", resolve)
    monkeypatch.setattr(asyncio, "open_connection", connect)
    transport = UrllibTransport(timeout_seconds=0.2)
    start = time.monotonic()
    if mode == "success":
        assert transport("PUT", _config().endpoint, {}, b"") == (200, b"")
    else:
        with pytest.raises(PublishError, match=r"^upload failed$"):
            transport("PUT", _config().endpoint, {}, b"")
    assert time.monotonic() - start < 2
    assert len(connected) == len(closed) == int(mode != "private")
