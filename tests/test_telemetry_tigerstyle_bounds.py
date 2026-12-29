"""TigerStyle explicit-bounds and fail-closed regression tests for telemetry modules."""

from __future__ import annotations

import errno
import gzip
import hashlib
import io
import json
import os
import sqlite3
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    canonical_json_bytes,
    canonical_sha256,
    compute_receipt_id,
)
from swarmlab.telemetry import (
    artifacts,
    flusher,
    limits,
    trace_bundle,
)
from swarmlab.telemetry import openswarm_importer as importer
from swarmlab.telemetry import store as store_mod
from swarmlab.telemetry.artifacts import BundleVerificationError
from swarmlab.telemetry.flusher import (
    bundle_run_dir,
    flush_bundle,
    fold_keyframe,
    load_and_verify_bundle,
)
from swarmlab.telemetry.limits import bounded, confined, read_artifact
from swarmlab.telemetry.openswarm_importer import OpenSwarmImportError, import_openswarm_export
from swarmlab.telemetry.schema import DetailLevel, EventKind, SourceRuntime, build_event
from swarmlab.telemetry.store import TelemetryStore, TelemetryStoreError
from swarmlab.telemetry.trace_bundle import INDEX, SummaryNode, build_trace, verify_trace


def _noop_scrub(text: str) -> tuple[str, int]:
    return text, 0


def _dummy_export(
    _ledger: LedgerStore, _rows: list[TrajectoryRecord], _out: Path
) -> dict[str, int]:
    return {"rlvr": 0, "sft": 0, "dpo": 0}


def _make_openswarm_dir(
    root: Path,
    *,
    events_bytes: bytes = b'{"n":1,"seq":1,"t":0,"actor":"world","kind":"task.post","data":{"type":"open"}}\n',
    extra_files: dict[str, bytes] | None = None,
    manifest_raw: bytes | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    files_map: dict[str, bytes] = {"events.jsonl": events_bytes}
    if extra_files:
        files_map.update(extra_files)
    for name, body in files_map.items():
        (root / name).write_bytes(body)
    if manifest_raw is None:
        manifest = {
            "recordFormat": {"name": "openswarm-run", "version": 1},
            "files": {
                name: {"sha256": hashlib.sha256(body).hexdigest()}
                for name, body in files_map.items()
            },
        }
        manifest_raw = json.dumps(manifest).encode("utf-8")
    (root / "manifest.json").write_bytes(manifest_raw)
    return root


# ---------------------------------------------------------------- limits.py


@pytest.mark.parametrize("bad_limit", [-2, -1, True, False, limits.MAX_READ_LIMIT_BYTES + 1])
def test_limits_bounded_rejects_invalid_limit(bad_limit: Any) -> None:
    stream = io.BytesIO(b"secret-payload")
    with pytest.raises(ValueError, match="invalid byte limit"):
        bounded(stream, bad_limit)
    # Critical: negative limit (-2) must NEVER call stream.read(-1) and consume data.
    assert stream.tell() == 0


def test_limits_confined_rejects_nul_and_excessive_depth(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid or symlinked"):
        confined(tmp_path, Path("bad\x00name"))
    deep = Path(*("a" for _ in range(limits.MAX_PATH_DEPTH + 1)))
    with pytest.raises(ValueError, match="depth exceeded"):
        confined(tmp_path, deep)


def test_limits_read_artifact_rejects_bad_limit_empty_name_oversized_and_fifo(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "data.bin"
    sample.write_bytes(b"0123456789")
    with pytest.raises(ValueError, match="invalid byte limit"):
        read_artifact(tmp_path, Path("data.bin"), -2)
    with pytest.raises(ValueError, match="invalid byte limit"):
        read_artifact(tmp_path, Path("data.bin"), True)
    with pytest.raises(ValueError, match="invalid artifact path"):
        read_artifact(tmp_path, Path("."), 16)
    with pytest.raises(ValueError, match="budget exceeded"):
        read_artifact(tmp_path, Path("data.bin"), 4)

    fifo = tmp_path / "pipe.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="non-regular artifact"):
        read_artifact(tmp_path, Path("pipe.fifo"), 16)


def test_limits_read_artifact_directory_does_not_leak_fds(tmp_path: Path) -> None:
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    fd_dir = Path("/proc/self/fd") if Path("/proc/self/fd").exists() else Path("/dev/fd")
    baseline = len(os.listdir(fd_dir))
    for _ in range(16):
        with pytest.raises(ValueError, match="non-regular artifact"):
            read_artifact(tmp_path, Path("subdir"), 1024)
    assert len(os.listdir(fd_dir)) == baseline


# ---------------------------------------------------------------- store.py


def test_store_rejects_symlink_and_nul_paths(tmp_path: Path) -> None:
    real_db = tmp_path / "real.db"
    with TelemetryStore(real_db):
        pass
    link_db = tmp_path / "link.db"
    link_db.symlink_to(real_db)
    with pytest.raises(TelemetryStoreError, match="symlinked"):
        TelemetryStore(link_db)

    # Symlinked parent directory (e.g. run-dir symlink or macOS /tmp -> /private/tmp)
    # is resolved cleanly, while a symlinked target file inside it is still rejected.
    real_dir = tmp_path / "dir"
    real_dir.mkdir()
    link_dir = tmp_path / "linkdir"
    link_dir.symlink_to(real_dir)
    with TelemetryStore(link_dir / "t.db") as store:
        store.append("run-a", kind=EventKind.METRIC_SAMPLE, tick=0, ts_ms=0, payload={"ok": 1})
        assert store.count_events("run-a") == 1
        exported = link_dir / "out.ndjson"
        assert store.export_ndjson("run-a", exported) == 1
        assert stat.S_IMODE(exported.stat().st_mode) == 0o600
    assert (real_dir / "t.db").is_file()

    nested_link_db = real_dir / "nested-link.db"
    nested_link_db.symlink_to(real_db)
    with pytest.raises(TelemetryStoreError, match="symlinked"):
        TelemetryStore(link_dir / "nested-link.db")

    with pytest.raises(TelemetryStoreError, match="invalid store path"):
        TelemetryStore(str(tmp_path / "bad\x00.db"))


def test_store_wal_retry_is_bounded_and_closes_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = False
    attempts = 0

    class _BusyConn:
        def execute(self, _sql: str) -> Any:
            nonlocal attempts
            attempts += 1
            exc = sqlite3.OperationalError("database is locked")
            exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise exc

        def close(self) -> None:
            nonlocal closed
            closed = True

    def _connect(*_args: Any, **_kwargs: Any) -> _BusyConn:
        return _BusyConn()

    def _noop_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(store_mod, "MAX_WAL_RETRIES", 3)
    monkeypatch.setattr(store_mod.sqlite3, "connect", _connect)
    monkeypatch.setattr(store_mod.time, "sleep", _noop_sleep)
    with pytest.raises(sqlite3.OperationalError):
        TelemetryStore(tmp_path / "busy.db")
    assert attempts == 3
    assert closed


def test_store_atomic_import_and_append_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TelemetryStore(tmp_path / "t.db") as store:
        with (
            pytest.raises(TelemetryStoreError, match="invalid run_id"),
            store.atomic_import("../evil", SourceRuntime.SYNTHETIC, None),
        ):
            pass
        with (
            pytest.raises(TelemetryStoreError, match="invalid source runtime"),
            store.atomic_import("run-1", cast(Any, "synthetic"), None),
        ):
            pass
        with pytest.raises(TelemetryStoreError, match="out of bounds"):
            store.append("run-1", kind=EventKind.METRIC_SAMPLE, tick=True, ts_ms=0)
        with pytest.raises(TelemetryStoreError, match="out of bounds"):
            store.append("run-1", kind=EventKind.METRIC_SAMPLE, tick=0, ts_ms=False)
        with pytest.raises(TelemetryStoreError, match="out of bounds"):
            store.append(
                "run-1", kind=EventKind.METRIC_SAMPLE, tick=store_mod.MAX_INT64 + 1, ts_ms=0
            )
        assert store.run_ids() == ()

        monkeypatch.setattr(store_mod, "MAX_EVENT_JSON_BYTES", 512)
        with pytest.raises(TelemetryStoreError, match="byte limit"):
            store.append(
                "run-1",
                kind=EventKind.METRIC_SAMPLE,
                tick=0,
                ts_ms=0,
                payload={"blob": "x" * 1024},
            )
        assert store.run_ids() == ()
        assert store.count_events("run-1") == 0


def test_store_iter_events_validates_bounds_columns_and_strict_json(tmp_path: Path) -> None:
    with TelemetryStore(tmp_path / "t.db") as store:
        ev_a = store.append(
            "run-a", kind=EventKind.METRIC_SAMPLE, tick=1, ts_ms=10, payload={"x": 1}
        )
        store.append("run-b", kind=EventKind.METRIC_SAMPLE, tick=2, ts_ms=20, payload={"x": 2})

        for bad in (True, False, -1, store_mod.MAX_INT64 + 1):
            with pytest.raises(TelemetryStoreError):
                list(store.iter_events("run-a", after_seq=cast(Any, bad)))
            with pytest.raises(TelemetryStoreError):
                list(store.iter_events("run-a", limit=cast(Any, bad)))

        # Cross-run row transplant: event_json and event_sha256 match each other,
        # but belong to run-a instead of run-b.
        store._conn.execute(
            "UPDATE events SET event_json = ?, event_sha256 = ? WHERE run_id = 'run-b' AND seq = 1",
            (canonical_json_bytes(ev_a.model_dump(mode="json")).decode("utf-8"), ev_a.event_sha256),
        )
        with pytest.raises(TelemetryStoreError, match="columns do not match"):
            list(store.iter_events("run-b"))

        # Duplicate JSON key inside stored event_json must fail closed.
        dup_json = canonical_json_bytes(ev_a.model_dump(mode="json")).decode("utf-8")
        dup_json = dup_json.replace('"tick":1', '"tick":99,"tick":1', 1)
        store._conn.execute(
            "UPDATE events SET event_json = ? WHERE run_id = 'run-a' AND seq = 1",
            (dup_json,),
        )
        with pytest.raises(TelemetryStoreError, match="invalid stored event JSON"):
            list(store.iter_events("run-a"))


def test_store_iter_events_snapshot_semantics_during_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "ITER_BATCH_SIZE", 2)
    with TelemetryStore(tmp_path / "snap.db") as store:
        for i in range(5):
            store.append("run-a", kind=EventKind.METRIC_SAMPLE, tick=i, ts_ms=i, payload={"i": i})

        # Appending on the same connection during multi-batch iteration stops at the
        # initial snapshot boundary (seq 1..5) and does not yield newly appended events.
        seen: list[int] = []
        for ev in store.iter_events("run-a"):
            seen.append(ev.seq)
            store.append(
                "run-a",
                kind=EventKind.METRIC_SAMPLE,
                tick=100 + ev.seq,
                ts_ms=100 + ev.seq,
                payload={"added": ev.seq},
            )
        assert seen == [1, 2, 3, 4, 5]
        assert store.count_events("run-a") == 10

        # Snapshot upper bound is also captured eagerly at iter_events() call time.
        pending_iter = store.iter_events("run-a")
        store.append("run-a", kind=EventKind.METRIC_SAMPLE, tick=200, ts_ms=200)
        assert [ev.seq for ev in pending_iter] == list(range(1, 11))
        assert store.count_events("run-a") == 11


def test_store_iter_events_two_connections_no_busy_snapshot(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_two_conn.db"
    total_rows = 3000
    with TelemetryStore(db_path) as store_a, TelemetryStore(db_path) as store_b:
        with store_a.atomic_import("run-wal", SourceRuntime.SYNTHETIC, None):
            for i in range(total_rows):
                store_a.append(
                    "run-wal",
                    kind=EventKind.METRIC_SAMPLE,
                    tick=i,
                    ts_ms=i,
                    payload={"i": i},
                )

        seen_seqs: list[int] = []
        ev_b: Any = None
        ev_a: Any = None
        for event in store_a.iter_events("run-wal"):
            seen_seqs.append(event.seq)
            if event.seq == 5:
                ev_b = store_b.append(
                    "run-wal",
                    kind=EventKind.METRIC_SAMPLE,
                    tick=10_000,
                    ts_ms=10_000,
                    payload={"writer": "b"},
                )
                ev_a = store_a.append(
                    "run-wal",
                    kind=EventKind.METRIC_SAMPLE,
                    tick=10_001,
                    ts_ms=10_001,
                    payload={"writer": "a"},
                )

        assert seen_seqs == list(range(1, total_rows + 1))
        assert ev_b is not None and ev_b.seq == total_rows + 1
        assert ev_a is not None and ev_a.seq == total_rows + 2
        assert store_a.count_events("run-wal") == total_rows + 2
        assert store_b.latest_seq("run-wal") == total_rows + 2

        # Multi-batch keyset iteration with after_seq + limit respects exact bounds.
        sliced = [ev.seq for ev in store_a.iter_events("run-wal", after_seq=100, limit=1500)]
        assert sliced == list(range(101, 1601))


def test_store_export_ndjson_is_atomic_and_refuses_symlinks(tmp_path: Path) -> None:
    with TelemetryStore(tmp_path / "t.db") as store:
        store.append("run-a", kind=EventKind.METRIC_SAMPLE, tick=0, ts_ms=0, payload={"n": 1})
        store.append("run-a", kind=EventKind.METRIC_SAMPLE, tick=1, ts_ms=1, payload={"n": 2})

        good_out = tmp_path / "good.ndjson"
        assert store.export_ndjson("run-a", good_out) == 2
        assert stat.S_IMODE(good_out.stat().st_mode) == 0o600

        victim = tmp_path / "victim.txt"
        victim.write_text("keep-me", encoding="utf-8")
        link = tmp_path / "export-link.ndjson"
        link.symlink_to(victim)
        with pytest.raises(TelemetryStoreError, match="symlinked"):
            store.export_ndjson("run-a", link)
        assert victim.read_text(encoding="utf-8") == "keep-me"

        # Tamper row 2 so streaming fails mid-export; pre-existing target must stay intact
        # and no temp file may be left behind.
        out = tmp_path / "out.ndjson"
        out.write_text("previous-good\n", encoding="utf-8")
        store._conn.execute(
            "UPDATE events SET event_json = replace(event_json, '2}', '9}') WHERE seq = 2"
        )
        with pytest.raises(TelemetryStoreError):
            store.export_ndjson("run-a", out)
        assert out.read_text(encoding="utf-8") == "previous-good\n"
        assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out.ndjson.")]


# ---------------------------------------------------------------- flusher.py


def test_flusher_parameter_bounds_and_orphan_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev1 = build_event(run_id="run-1", seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    ev2 = build_event(run_id="run-1", seq=2, tick=1, ts_ms=1, kind=EventKind.METRIC_SAMPLE)

    for bad_chunk in (0, -1, True, False, flusher.MAX_VERIFIED_EVENTS + 1):
        with pytest.raises(ValueError, match="max_events_per_chunk"):
            flush_bundle([ev1], tmp_path, "run-1", max_events_per_chunk=cast(Any, bad_chunk))

    with pytest.raises(ValueError, match="extra_secrets"):
        flush_bundle([ev1], tmp_path, "run-1", extra_secrets="raw-string-not-seq")

    # Flush a good generation first, then fail while writing manifest for a replacement.
    old = flush_bundle([ev1], tmp_path, "run-1", detail_level="full")
    real_write = flusher._write_atomic

    def fail_on_manifest(root: Path, relative: Path, data: bytes) -> None:
        if relative.name == flusher.MANIFEST_NAME:
            raise OSError("disk full")
        real_write(root, relative, data)

    with monkeypatch.context() as patch:
        patch.setattr(flusher, "_write_atomic", fail_on_manifest)
        with pytest.raises(OSError, match="disk full"):
            flush_bundle([ev1, ev2], tmp_path, "run-1", detail_level="full")

    # Previous generation intact AND zero orphan chunks/keyframes left on disk!
    run_dir = bundle_run_dir(tmp_path, "run-1")
    assert load_and_verify_bundle(tmp_path, "run-1").manifest == old
    assert [p.name for p in (run_dir / "chunks").iterdir()] == [Path(old.chunks[0].path).name]
    assert [p.name for p in (run_dir / "keyframes").iterdir()] == [Path(old.keyframes[0].path).name]

    # Failure while writing a keyframe (before manifest publication is attempted)
    # must also clean up the newly written chunk.
    def fail_on_keyframe(root: Path, relative: Path, data: bytes) -> None:
        if relative.parent.name == "keyframes":
            raise OSError("keyframe write failed")
        real_write(root, relative, data)

    with monkeypatch.context() as patch:
        patch.setattr(flusher, "_write_atomic", fail_on_keyframe)
        with pytest.raises(OSError, match="keyframe write failed"):
            flush_bundle([ev1, ev2], tmp_path, "run-1", detail_level="full")

    assert load_and_verify_bundle(tmp_path, "run-1").manifest == old
    assert [p.name for p in (run_dir / "chunks").iterdir()] == [Path(old.chunks[0].path).name]
    assert [p.name for p in (run_dir / "keyframes").iterdir()] == [Path(old.keyframes[0].path).name]


@pytest.mark.parametrize(
    ("run_id", "exc_factory", "expected_exc"),
    [
        ("run-eio", lambda: OSError(errno.EIO, "dir fsync EIO"), OSError),
        ("run-ki", KeyboardInterrupt, KeyboardInterrupt),
    ],
)
def test_flusher_preserves_new_artifacts_if_manifest_replace_already_succeeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_id: str,
    exc_factory: Any,
    expected_exc: type[BaseException],
) -> None:
    ev1 = build_event(run_id=run_id, seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    ev2 = build_event(run_id=run_id, seq=2, tick=1, ts_ms=1, kind=EventKind.METRIC_SAMPLE)
    flush_bundle([ev1], tmp_path, run_id, detail_level="full")

    real_replace = artifacts.os.replace
    real_fsync = artifacts.os.fsync
    manifest_replaced = False

    def spy_replace(src: Any, dst: Any, **kwargs: Any) -> None:
        nonlocal manifest_replaced
        real_replace(src, dst, **kwargs)
        if dst == flusher.MANIFEST_NAME:
            manifest_replaced = True

    def fail_dir_fsync_after_manifest(fd: int) -> None:
        if manifest_replaced and stat.S_ISDIR(os.fstat(fd).st_mode):
            raise exc_factory()
        real_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(artifacts.os, "replace", spy_replace)
        patch.setattr(artifacts.os, "fsync", fail_dir_fsync_after_manifest)
        with pytest.raises(expected_exc):
            flush_bundle([ev1, ev2], tmp_path, run_id, detail_level="full")

    assert manifest_replaced
    # New manifest is live on disk, so its chunks/keyframes MUST NOT have been deleted.
    verified = load_and_verify_bundle(tmp_path, run_id)
    assert verified.manifest.event_count == 2
    assert [e.seq for e in verified.events] == [1, 2]


def test_flusher_preserves_new_artifacts_when_post_failure_manifest_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev1 = build_event(run_id="run-unreadable", seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    ev2 = build_event(run_id="run-unreadable", seq=2, tick=1, ts_ms=1, kind=EventKind.METRIC_SAMPLE)
    flush_bundle([ev1], tmp_path, "run-unreadable", detail_level="full")

    real_write = flusher._write_atomic
    real_read_state = flusher._read_manifest_state
    calls = 0

    def fail_after_manifest_replace(root: Path, relative: Path, data: bytes) -> None:
        real_write(root, relative, data)
        if relative.name == flusher.MANIFEST_NAME:
            raise OSError(errno.EIO, "post-replace error")

    def unreadable_second_read(root: Path, run: Path) -> tuple[str, bytes | None]:
        nonlocal calls
        calls += 1
        if calls >= 2:
            return ("unknown", None)
        return real_read_state(root, run)

    with monkeypatch.context() as patch:
        patch.setattr(flusher, "_write_atomic", fail_after_manifest_replace)
        patch.setattr(flusher, "_read_manifest_state", unreadable_second_read)
        with pytest.raises(OSError, match="post-replace error"):
            flush_bundle([ev1, ev2], tmp_path, "run-unreadable", detail_level="full")

    # Because manifest state could not be confirmed unchanged, new artifacts stay intact.
    verified = load_and_verify_bundle(tmp_path, "run-unreadable")
    assert verified.manifest.event_count == 2
    assert [e.seq for e in verified.events] == [1, 2]


def test_flusher_transient_eio_on_existing_chunk_stat_preserves_committed_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "run-eio-stat"
    ev1 = build_event(run_id=run_id, seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    ev2 = build_event(run_id=run_id, seq=2, tick=1, ts_ms=1, kind=EventKind.METRIC_SAMPLE)
    old = flush_bundle([ev1], tmp_path, run_id, detail_level="full", max_events_per_chunk=1)
    existing_chunk_name = Path(old.chunks[0].path).name

    real_stat = flusher.os.stat
    real_write = flusher._write_atomic
    stat_failed = False

    def transient_eio_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        nonlocal stat_failed
        if not stat_failed and path == existing_chunk_name:
            stat_failed = True
            raise OSError(errno.EIO, "transient stat EIO")
        return real_stat(path, *args, **kwargs)

    def fail_chunk_write(root: Path, relative: Path, data: bytes) -> None:
        if relative.name == existing_chunk_name:
            raise OSError(errno.EIO, "write_atomic failed")
        real_write(root, relative, data)

    with monkeypatch.context() as patch:
        patch.setattr(flusher.os, "stat", transient_eio_stat)
        patch.setattr(flusher, "_write_atomic", fail_chunk_write)
        with pytest.raises(OSError) as exc_info:
            flush_bundle([ev1, ev2], tmp_path, run_id, detail_level="full", max_events_per_chunk=1)
        assert exc_info.value.errno == errno.EIO

    assert stat_failed
    verified = load_and_verify_bundle(tmp_path, run_id)
    assert verified.manifest == old
    assert [e.seq for e in verified.events] == [1]


def test_flusher_emfile_on_existing_chunk_stat_and_enospc_keyframe_preserves_committed_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "run-emfile-stat"
    ev1 = build_event(run_id=run_id, seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    ev2 = build_event(run_id=run_id, seq=2, tick=1, ts_ms=1, kind=EventKind.METRIC_SAMPLE)
    old = flush_bundle([ev1], tmp_path, run_id, detail_level="full", max_events_per_chunk=1)
    existing_chunk_name = Path(old.chunks[0].path).name

    real_stat = flusher.os.stat
    real_write = flusher._write_atomic
    stat_failed = False

    def transient_emfile_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        nonlocal stat_failed
        if not stat_failed and path == existing_chunk_name:
            stat_failed = True
            raise OSError(errno.EMFILE, "too many open files")
        return real_stat(path, *args, **kwargs)

    def fail_keyframe_enospc(root: Path, relative: Path, data: bytes) -> None:
        if relative.parent.name == "keyframes":
            raise OSError(errno.ENOSPC, "no space left on device")
        real_write(root, relative, data)

    with monkeypatch.context() as patch:
        patch.setattr(flusher.os, "stat", transient_emfile_stat)
        patch.setattr(flusher, "_write_atomic", fail_keyframe_enospc)
        with pytest.raises(OSError) as exc_info:
            flush_bundle([ev1, ev2], tmp_path, run_id, detail_level="full", max_events_per_chunk=1)
        assert exc_info.value.errno == errno.EMFILE

    assert stat_failed
    verified = load_and_verify_bundle(tmp_path, run_id)
    assert verified.manifest == old
    assert [e.seq for e in verified.events] == [1]


def test_flusher_cleanup_created_never_unlinks_prior_manifest_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "run-belt-suspenders"
    ev1 = build_event(run_id=run_id, seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    ev2 = build_event(run_id=run_id, seq=2, tick=1, ts_ms=1, kind=EventKind.METRIC_SAMPLE)
    old = flush_bundle([ev1], tmp_path, run_id, detail_level="full", max_events_per_chunk=1)

    real_write = flusher._write_atomic

    def fail_keyframe_enospc(root: Path, relative: Path, data: bytes) -> None:
        if relative.parent.name == "keyframes":
            raise OSError(errno.ENOSPC, "no space left on device")
        real_write(root, relative, data)

    def _always_false(_root: Path, _rel: Path) -> bool:
        return False

    # Even if _artifact_exists is forced to return False, prior-manifest protection
    # prevents committed chunk/keyframe artifacts from ever being unlinked.
    with monkeypatch.context() as patch:
        patch.setattr(flusher, "_artifact_exists", _always_false)
        patch.setattr(flusher, "_write_atomic", fail_keyframe_enospc)
        with pytest.raises(OSError) as exc_info:
            flush_bundle([ev1, ev2], tmp_path, run_id, detail_level="full", max_events_per_chunk=1)
        assert exc_info.value.errno == errno.ENOSPC

    verified = load_and_verify_bundle(tmp_path, run_id)
    assert verified.manifest == old

    # Direct _cleanup_created check: removes genuine orphans, never unlinks protected paths.
    run_dir = bundle_run_dir(tmp_path, run_id)
    orphan_rel = f"chunks/000099-{'f' * 64}.ndjson.gz"
    (run_dir / orphan_rel).write_bytes(b"orphan")
    protected = flusher._manifest_artifact_paths((run_dir / flusher.MANIFEST_NAME).read_bytes())
    flusher._cleanup_created(
        tmp_path,
        run_dir.relative_to(tmp_path),
        [old.chunks[0].path, orphan_rel],
        protected=protected,
    )
    assert not (run_dir / orphan_rel).exists()
    assert load_and_verify_bundle(tmp_path, run_id).manifest == old


def test_flusher_handles_over_4096_vm_agent_episodes(tmp_path: Path) -> None:
    episode_count = 4200
    events = [
        build_event(
            run_id="run-long-fleet",
            seq=i,
            tick=i,
            ts_ms=i * 10,
            kind=EventKind.VM_LIFECYCLE,
            vm_id=f"vm-{i:05d}",
            agent_id=f"agent-{i:05d}",
            cohort="c0",
            payload={"state": "stopped"},
        )
        for i in range(1, episode_count + 1)
    ]
    manifest = flush_bundle(events, tmp_path, "run-long-fleet", detail_level="full")
    assert manifest.event_count == episode_count
    verified = load_and_verify_bundle(tmp_path, "run-long-fleet")
    assert len(verified.events) == episode_count
    assert len(verified.keyframes[-1].vms) == episode_count
    assert len(verified.keyframes[-1].cohorts["c0"]["agents"]) == episode_count


def test_flusher_clear_previous_stops_before_deleting_when_stale_limit_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev = build_event(run_id="run-stale", seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    manifest = flush_bundle([ev], tmp_path, "run-stale", detail_level="full")
    run_dir = bundle_run_dir(tmp_path, "run-stale")
    chunks_dir = run_dir / "chunks"
    extra = [f"{i:06d}-{'0' * 64}.ndjson.gz" for i in range(2, 5)]
    for name in extra:
        (chunks_dir / name).write_bytes(b"stale")
    before = sorted(p.name for p in chunks_dir.iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(flusher, "MAX_STALE_ARTIFACTS", 2)
        with pytest.raises(BundleVerificationError, match="stale artifact directory limit"):
            flusher._clear_previous(
                tmp_path, run_dir.relative_to(tmp_path), {manifest.chunks[0].path}
            )
    # Budget exceeded before deletion: zero files removed.
    assert sorted(p.name for p in chunks_dir.iterdir()) == before


def test_flusher_fold_keyframe_and_verify_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev = build_event(run_id="run-1", seq=1, tick=0, ts_ms=0, kind=EventKind.METRIC_SAMPLE)
    for bad_idx in (0, -1, True, flusher.MAX_VERIFIED_EVENTS + 1):
        with pytest.raises(ValueError, match="keyframe index"):
            fold_keyframe("run-1", cast(Any, bad_idx), [ev])

    monkeypatch.setattr(flusher, "MAX_KEYFRAME_VMS", 2)
    vm_events = [
        build_event(
            run_id="run-1", seq=i, tick=i, ts_ms=i, kind=EventKind.VM_LIFECYCLE, vm_id=f"vm-{i}"
        )
        for i in range(1, 4)
    ]
    with pytest.raises(ValueError, match="vm cardinality"):
        fold_keyframe("run-1", 1, vm_events)

    # Deep nesting in _iter_strings raises ValueError instead of RecursionError.
    nested: Any = "leaf"
    for _ in range(flusher.MAX_STRING_DEPTH + 5):
        nested = [nested]
    with pytest.raises(ValueError, match="nesting depth"):
        list(flusher._iter_strings(nested))

    # Duplicate JSON key in manifest.json fails closed as BundleVerificationError.
    flush_bundle([ev], tmp_path, "run-1", detail_level="full")
    manifest_path = bundle_run_dir(tmp_path, "run-1") / flusher.MANIFEST_NAME
    dup_manifest = manifest_path.read_text(encoding="utf-8").replace(
        '"codec": "gzip"', '"codec": "gzip", "codec": "gzip"', 1
    )
    manifest_path.write_text(dup_manifest, encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="invalid manifest"):
        load_and_verify_bundle(tmp_path, "run-1")


# ---------------------------------------------------------------- openswarm_importer.py


def test_openswarm_importer_rejects_bad_run_id_and_manifest_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _make_openswarm_dir(tmp_path / "good")
    with (
        TelemetryStore(":memory:") as store,
        pytest.raises(OpenSwarmImportError, match="invalid run_id"),
    ):
        import_openswarm_export(export, store, "../escape")

    # Duplicate JSON key inside manifest.json["files"] must fail closed.
    events_body = b'{"n":1,"seq":1,"t":0,"kind":"task.post","data":{"type":"open"}}\n'
    sha = hashlib.sha256(events_body).hexdigest()
    dup_manifest = (
        '{"recordFormat":{"name":"openswarm-run","version":1},'
        f'"files":{{"events.jsonl":"{"0" * 64}","events.jsonl":"{sha}"}}}}'
    ).encode()
    dup_dir = _make_openswarm_dir(
        tmp_path / "dup", events_bytes=events_body, manifest_raw=dup_manifest
    )
    with (
        TelemetryStore(":memory:") as store,
        pytest.raises(OpenSwarmImportError, match="not valid JSON"),
    ):
        import_openswarm_export(dup_dir, store, "os-dup")

    # Non-hex digest rejected before reading any file.
    bad_digest_manifest = json.dumps(
        {
            "recordFormat": {"name": "openswarm-run", "version": 1},
            "files": {"events.jsonl": "not-a-hex-digest"},
        }
    ).encode("utf-8")
    bad_dir = _make_openswarm_dir(
        tmp_path / "baddig", events_bytes=events_body, manifest_raw=bad_digest_manifest
    )
    with (
        TelemetryStore(":memory:") as store,
        pytest.raises(OpenSwarmImportError, match="invalid sealed file digest"),
    ):
        import_openswarm_export(bad_dir, store, "os-baddig")

    # Manifest file count budget enforced.
    monkeypatch.setattr(importer, "MAX_MANIFEST_FILES", 1)
    two_files_dir = _make_openswarm_dir(
        tmp_path / "two",
        extra_files={"final.json": b'{"state":"closed"}'},
    )
    with (
        TelemetryStore(":memory:") as store,
        pytest.raises(OpenSwarmImportError, match="file count budget"),
    ):
        import_openswarm_export(two_files_dir, store, "os-two")


def test_openswarm_importer_row_budget_and_field_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Blank/malformed line flood must hit MAX_IMPORT_ROWS instead of scanning millions of lines.
    flood_dir = _make_openswarm_dir(tmp_path / "flood", events_bytes=b"\n" * 10)
    with monkeypatch.context() as patch:
        patch.setattr(importer, "MAX_IMPORT_ROWS", 5)
        with (
            TelemetryStore(":memory:") as store,
            pytest.raises(OpenSwarmImportError, match="row budget"),
        ):
            import_openswarm_export(flood_dir, store, "os-flood")

    # Negative tokens/cost, bool cost, duplicate-key rows, and NaN rows must be rejected/skipped.
    spend_lines = (
        b'{"status":"settled","phase":"settled","basis":"usage","t":1,"input_tokens":-5,"ms":1}\n'
        b'{"status":"settled","phase":"settled","basis":"usage","t":2,"cost_usd":-0.1}\n'
        b'{"status":"settled","phase":"settled","basis":"usage","t":3,"cost_usd":true}\n'
        b'{"status":"settled","phase":"settled","basis":"usage","t":4,"cost_usd":NaN}\n'
        b'{"status":"settled","status":"settled","phase":"settled","basis":"usage","t":5}\n'
    )
    events_lines = (
        b'{"n":1,"seq":1,"t":0,"actor":"world","kind":"task.post","data":{"type":"open"}}\n'
        b'{"n":2,"seq":2,"t":1,"actor":"a1","kind":"task.post","data":{"type":"msg","chars":-1}}\n'
    )
    strict_dir = _make_openswarm_dir(
        tmp_path / "strict",
        events_bytes=events_lines,
        extra_files={
            "spend.jsonl": spend_lines,
            "final.json": b'{"state":"closed"}',
            "replay.json": b'{"match":1,"events":true,"inputs":-3}',
        },
    )
    with TelemetryStore(":memory:") as store:
        report = import_openswarm_export(strict_dir, store, "os-strict")
        events = list(store.iter_events("os-strict"))
    assert report.skipped["spend:malformed"] == 5
    assert report.skipped["events:malformed"] == 1
    finished = [e for e in events if e.payload.get("phase") == "finished"]
    assert len(finished) == 1
    # Non-bool match, bool events, and negative inputs are all excluded.
    assert finished[0].payload["replay"] == {}

    # Non-object final.json must fail closed rather than being silently ignored.
    bad_final_dir = _make_openswarm_dir(
        tmp_path / "badfinal",
        extra_files={"final.json": b"[]"},
    )
    with (
        TelemetryStore(":memory:") as store,
        pytest.raises(OpenSwarmImportError, match="invalid sealed JSON object"),
    ):
        import_openswarm_export(bad_final_dir, store, "os-badfinal")


# ---------------------------------------------------------------- trace_bundle.py


def test_trace_bundle_snapshot_bounds_and_fifo_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    os.mkfifo(bundle / "trap.fifo")
    with pytest.raises(ValueError, match="not a regular file"):
        verify_trace(bundle, _noop_scrub)

    # Empty directory flood must be bounded by MAX_TRACE_FILES.
    dir_flood = tmp_path / "dir-flood"
    dir_flood.mkdir()
    for i in range(6):
        (dir_flood / f"d{i}").mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(trace_bundle, "MAX_TRACE_FILES", 4)
        with pytest.raises(ValueError, match="bundle too large"):
            verify_trace(dir_flood, _noop_scrub)

    # Missing bundle_manifest.json must raise ValueError (not KeyError).
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="missing artifact"):
        verify_trace(empty, _noop_scrub)


def test_trace_bundle_strict_json_zip_bound_and_summary_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError):
        SummaryNode.model_validate(
            {
                "trajectory_id": "a" * 64,
                "attempt_id": "b" * 64,
                "problem_id": "c" * 64,
                "parent_attempt_id": None,
                "receipt_id": None,
                "verdict": Verdict.PASS,
                "metric_value": float("nan"),
                "reward_scalar": 1.0,
            }
        )

    # _clean enforces MAX_CLEAN_DEPTH instead of RecursionError.
    with monkeypatch.context() as patch:
        patch.setattr(trace_bundle, "MAX_CLEAN_DEPTH", 4)
        deep: Any = "x"
        for _ in range(6):
            deep = [deep]
        with pytest.raises(ValueError, match="depth exceeded"):
            trace_bundle._clean(deep, _noop_scrub, ())

    # Duplicate key in lineage.json fails closed during verify_trace.
    bundle = tmp_path / "dup-lineage"
    bundle.mkdir()
    lineage_bytes = b'{"trajectories":[],"trajectories":[],"events":[]}'
    readme_bytes = trace_bundle._summary_card(
        {
            "dpo_pairs": 0,
            "lineage_nodes": 0,
            "patches": 0,
            "receipts": 0,
            "rlvr_rows": 0,
            "sft_rows": 0,
        }
    ).encode("utf-8")
    (bundle / "lineage.json").write_bytes(lineage_bytes)
    (bundle / "README.md").write_bytes(readme_bytes)
    run_id = "r" * 64
    manifest_fields: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "detail_level": "summary_only",
        "dvr_detail_level": None,
        "dataset_detail_level": "omitted",
        "directions": {},
        "ledger_scope": {"mode": "all_problems"},
        "counts": {
            "dpo_pairs": 0,
            "lineage_nodes": 0,
            "patches": 0,
            "receipts": 0,
            "rlvr_rows": 0,
            "sft_rows": 0,
        },
        "files": {
            "README.md": {
                "sha256": hashlib.sha256(readme_bytes).hexdigest(),
                "bytes": len(readme_bytes),
            },
            "lineage.json": {
                "sha256": hashlib.sha256(lineage_bytes).hexdigest(),
                "bytes": len(lineage_bytes),
            },
        },
    }
    manifest_fields["manifest_sha256"] = canonical_sha256(manifest_fields)
    (bundle / INDEX).write_bytes(canonical_json_bytes(manifest_fields))
    with pytest.raises(ValueError, match="duplicate"):
        verify_trace(bundle, _noop_scrub, allow_empty=True)

    # Non-canonical gzip payload is rejected via decode_gzip (not silently inflated by gzip.decompress).
    non_canonical_gz = gzip.compress(b"{}\n", mtime=12345)
    with pytest.raises(BundleVerificationError):
        trace_bundle.decode_gzip(non_canonical_gz, 1024)


def test_trace_bundle_verify_trace_enforces_gzip_budget_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    db_path = tmp_path / "telemetry.db"
    with TelemetryStore(db_path) as store:
        store.append(
            "run-gz",
            kind=EventKind.BOARD_POST,
            tick=1,
            ts_ms=100,
            payload={"body": "A" * 4096},
        )
        store.append(
            "run-gz",
            kind=EventKind.BOARD_POST,
            tick=2,
            ts_ms=200,
            payload={"body": "B" * 4096},
        )

    def _empty_datasets(
        _ledger: LedgerStore, _rows: list[TrajectoryRecord], dataset_dir: Path
    ) -> dict[str, int]:
        for name in ("rlvr.jsonl", "sft.jsonl", "dpo.jsonl"):
            (dataset_dir / name).write_bytes(b"")
        return {"rlvr": 0, "sft": 0, "dpo": 0}

    out = tmp_path / "release-gz"
    build_trace(
        ledger_dir,
        out,
        "run-gz",
        DetailLevel.FULL,
        db_path,
        None,
        (),
        _noop_scrub,
        _empty_datasets,
        all_problems=True,
        allow_empty=True,
    )
    _, data = verify_trace(out, _noop_scrub, allow_empty=True)
    gz_entries = [(name, body) for name, body in data.items() if name.endswith(".gz")]
    assert len(gz_entries) >= 2
    decompressed_sizes = [
        len(trace_bundle.decode_gzip(body, trace_bundle.MAX_DECOMPRESSED_CHUNK_BYTES))
        for _, body in gz_entries
    ]
    total_decompressed = sum(decompressed_sizes)
    assert total_decompressed > decompressed_sizes[0] > 256

    # Single-artifact budget enforcement inside verify_trace() itself.
    with monkeypatch.context() as patch:
        patch.setattr(trace_bundle, "MAX_DECOMPRESSED_TOTAL_BYTES", 256)
        with pytest.raises(BundleVerificationError, match="byte budget exceeded"):
            verify_trace(out, _noop_scrub, allow_empty=True)

    # Cumulative budget enforcement across multiple .gz artifacts inside verify_trace().
    with monkeypatch.context() as patch:
        patch.setattr(trace_bundle, "MAX_DECOMPRESSED_TOTAL_BYTES", total_decompressed - 1)
        with pytest.raises(BundleVerificationError, match="byte budget exceeded"):
            verify_trace(out, _noop_scrub, allow_empty=True)


def test_trace_bundle_build_refuses_symlinks_and_path_traversal_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_ledger = tmp_path / "real-ledger"
    real_ledger.mkdir()
    link_ledger = tmp_path / "link-ledger"
    link_ledger.symlink_to(real_ledger)
    with pytest.raises(ValueError, match="invalid directory"):
        build_trace(
            link_ledger,
            tmp_path / "out-1",
            "run-1",
            DetailLevel.SUMMARY_ONLY,
            None,
            None,
            (),
            _noop_scrub,
            _dummy_export,
            all_problems=True,
            allow_empty=True,
        )

    real_db = tmp_path / "real.db"
    with TelemetryStore(real_db):
        pass
    link_db = tmp_path / "link.db"
    link_db.symlink_to(real_db)
    with pytest.raises(ValueError, match="symlinked database"):
        build_trace(
            real_ledger,
            tmp_path / "out-2",
            "run-1",
            DetailLevel.SUMMARY_ONLY,
            link_db,
            None,
            (),
            _noop_scrub,
            _dummy_export,
            all_problems=True,
            allow_empty=True,
        )

    # Path traversal in attempt_id / receipt_id must be rejected by _require_safe_id and build_trace.
    with pytest.raises(ValueError, match="invalid attempt_id"):
        trace_bundle._require_safe_id("../../../../escape-attempt", "attempt_id")
    with pytest.raises(ValueError, match="invalid receipt_id"):
        trace_bundle._require_safe_id("nested/receipt-id-1234", "receipt_id")

    # End-to-end build_trace check: even if a ledger returns a traversal attempt_id,
    # build_trace refuses it before writing patches/<attempt_id>.diff.
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    model = ModelInfo(family="scripted", model_name="mock-solver", inference_mode="unknown")
    bad_attempt_id = "../../escape-attempt-01"
    problem = ProblemSpec(
        problem_id="toy-problem",
        title="Toy",
        description="Toy problem",
        repo_url="https://example.invalid/repo.git",
        base_sha="a" * 40,
        verifier=VerifierSpec(
            command=("true",),
            direction=MetricDirection.MINIMIZE,
            metric_key="m",
        ),
    )
    attempt = Attempt(
        attempt_id=bad_attempt_id,
        problem_id="toy-problem",
        base_sha="a" * 40,
        patch_diff="diff --git a/x b/x\n",
        contributor_id="alice",
        model=model,
        hypothesis="h",
        created_at=t0,
    )
    receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=bad_attempt_id,
        problem_id="toy-problem",
        verdict=Verdict.PASS,
        metric_value=1.0,
        replayed_from_base_sha="a" * 40,
        sandbox_kind=SandboxKind.DOCKER,
        security_acceptance=False,
        stdout_sha256="a" * 64,
        stderr_sha256="b" * 64,
        duration_seconds=1.0,
        environment_digest="c" * 64,
        verified_at=t0,
    )
    receipt = receipt.model_copy(update={"receipt_id": compute_receipt_id(receipt)})
    traj = TrajectoryRecord(
        trajectory_id="t" * 64,
        attempt_id=bad_attempt_id,
        problem_id="toy-problem",
        base_sha="a" * 40,
        prompt_sha256="d" * 64,
        model=model,
        patch_diff=attempt.patch_diff,
        verdict=Verdict.PASS,
        metric_value=1.0,
        reward_scalar=1.5,
        receipt_id=receipt.receipt_id,
        recorded_at=t0,
    )

    class _TamperedLedger:
        def __init__(self, _root: Path) -> None:
            pass

        def validate_lineage(self, _problem: str | None) -> None:
            return None

        def list_trajectories(self, _problem: str | None) -> list[TrajectoryRecord]:
            return [traj]

        def load_attempt(self, _aid: str) -> Attempt:
            return attempt

        def load_receipt(self, _rid: str) -> VerificationReceipt:
            return receipt

        def load_problem(self, _pid: str) -> ProblemSpec:
            return problem

    monkeypatch.setattr(trace_bundle, "LedgerStore", _TamperedLedger)
    with pytest.raises(ValueError, match="invalid attempt_id"):
        build_trace(
            real_ledger,
            tmp_path / "out-trav",
            "run-1",
            DetailLevel.FULL,
            None,
            None,
            (),
            _noop_scrub,
            _dummy_export,
            all_problems=True,
        )
    assert not (tmp_path / "escape-attempt-01.diff").exists()
