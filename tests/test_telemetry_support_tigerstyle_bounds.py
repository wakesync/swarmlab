"""Boundary and fail-closed tests for the telemetry support modules."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.telemetry import _support_bounded as support
from swarmlab.telemetry import ab_power_audit as power_mod
from swarmlab.telemetry import artifacts, r2_publisher, schema, scrubber
from swarmlab.telemetry import checkpoint as checkpoint_mod
from swarmlab.telemetry import peer_review_attestation as peer
from swarmlab.telemetry import pool_concurrency_audit as pool
from swarmlab.telemetry.artifacts import BundleVerificationError, canonical_gzip, decode_gzip
from swarmlab.telemetry.checkpoint import PATCH_BYTES, RecoveryFiles
from swarmlab.telemetry.flusher import flush_bundle
from swarmlab.telemetry.r2_publisher import PublishError, R2Publisher, S3Config, UrllibTransport
from swarmlab.telemetry.schema import (
    ChunkRef,
    DetailLevel,
    EventKind,
    LegRecord,
    RunManifest,
    SourceRuntime,
    SwarmEvent,
    build_event,
)
from swarmlab.telemetry.scrubber import TelemetryScrubError, scrub_telemetry_text, scrub_value

PILOT = json.dumps({"schema": "ab-power/v1", "design": "paired", "comparisons": ["AB"]})
KEY = keypair_from_seed(bytes([91]) * 32).public_key
BAD_NUMBERS = [True, False, math.nan, math.inf, -math.inf]


@pytest.fixture
def linked_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ``TMPDIR`` that is itself a symlink."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setattr(tempfile, "tempdir", str(link))
    return link


@pytest.fixture
def search_only(tmp_path: Path) -> Iterator[Path]:
    """A writable directory below an ancestor that can be searched but not listed."""
    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    outer.chmod(0o311)
    yield inner
    outer.chmod(0o755)


def nested(depth: int) -> Any:
    value: Any = 0
    for _ in range(depth):
        value = [value]
    return value


def event(**changes: Any) -> SwarmEvent:
    fields: dict[str, Any] = dict(run_id="run-1", seq=1, tick=0, ts_ms=0, kind="metric.sample")
    return build_event(**{**fields, **changes})


def pilot(path: Path) -> Path:
    arm = dict(complete=True, episodes=1, spend_usd=1, spend_basis="router_total_shared_by_tokens")
    blocks = [
        {
            "seed": n,
            "arms": {
                name: {**arm, "best_metric": score, "run_id": f"{name}-{n}"}
                for score, name in enumerate(list(power_mod.ARMS.values())[:2])
            },
        }
        for n in range(2)
    ]
    document = dict(
        schema="ab-power/v1",
        design="paired",
        comparisons=["AB"],
        target_mde=1,
        pilot_span=1,
        pilot_span_basis="predeclared_range",
        stopping="fixed",
        blocks=blocks,
    )
    path.write_text(json.dumps(document))
    return path


# Shared helper


@pytest.mark.parametrize("value", [*BAD_NUMBERS, 10**400, "1", None])
def test_numbers_exclude_booleans_and_non_finite(value: object) -> None:
    assert not support.is_finite(value)
    assert not support.is_int(value, 0, 10)


def test_integer_bounds_are_inclusive() -> None:
    assert [support.is_int(n, 1, 3) for n in range(5)] == [False, True, True, True, False]
    assert support.is_finite(0) and support.is_finite(-1.5)


def test_json_shape_boundaries() -> None:
    support.check_json_shape("[[1]]", depth=2, nodes=3)
    with pytest.raises(ValueError, match="nesting"):
        support.check_json_shape("[[[1]]]", depth=2, nodes=99)
    support.check_json_shape("[1,2,3]", depth=1, nodes=4)
    with pytest.raises(ValueError, match="element"):
        support.check_json_shape("[1,2,3,4]", depth=1, nodes=4)
    # Brackets and commas inside strings do not count, even after escapes.
    support.check_json_shape(json.dumps(['[{,"\\' * 50]), depth=1, nodes=2)
    with pytest.raises(ValueError, match="nesting"):
        support.check_json_shape("]", depth=1, nodes=9)


def test_json_shape_is_linear_on_unterminated_strings() -> None:
    support.check_json_shape('"' + "\\" * 2_000_001, depth=1, nodes=2)
    support.check_json_shape('"a' * 500_001, depth=1, nodes=2)


def test_tree_boundaries() -> None:
    support.check_tree(nested(3), depth=3, nodes=4, chars=0)
    with pytest.raises(ValueError, match="depth"):
        support.check_tree(nested(4), depth=3, nodes=99, chars=0)
    with pytest.raises(ValueError, match="element"):
        support.check_tree([1, 2, 3], depth=3, nodes=3, chars=0)
    support.check_tree({"ab": "c"}, depth=1, nodes=2, chars=3)
    with pytest.raises(ValueError, match="text"):
        support.check_tree({"ab": "cd"}, depth=1, nodes=2, chars=3)
    cycle: list[Any] = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="depth"):
        support.check_tree(cycle, depth=50, nodes=1000, chars=0)


def test_path_depth_boundary() -> None:
    support.check_relative(Path(*["a"] * support.MAX_PATH_DEPTH))
    for bad in (Path(*["a"] * (support.MAX_PATH_DEPTH + 1)), Path("/a"), Path("a/../b"), Path()):
        with pytest.raises(ValueError):
            support.check_relative(bad)


def test_read_boundaries_and_file_types(tmp_path: Path) -> None:
    (tmp_path / "file").write_bytes(b"1234")
    (tmp_path / "link").symlink_to(tmp_path / "file")
    os.mkfifo(tmp_path / "fifo")
    assert support.read_file(tmp_path, Path("file"), 4) == b"1234"
    for name, limit in (("file", 3), ("link", 9), ("fifo", 9), (".", 9), ("absent", 9)):
        with pytest.raises(ValueError):
            support.read_file(tmp_path, Path(name), limit)
    for limit in (True, -1, support.MAX_FILE_BYTES + 1):
        with pytest.raises(ValueError, match="limit"):
            support.read_file(tmp_path, Path("file"), limit)


def test_stable_read_detects_growth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "file"
    target.write_bytes(b"12")
    read = os.read

    def grow(fd: int, size: int) -> bytes:
        block = read(fd, size)
        if block:
            with target.open("ab") as handle:
                handle.write(b"3")
        return block

    monkeypatch.setattr(os, "read", grow)
    with support.open_directory(tmp_path, Path()) as parent, pytest.raises(ValueError):
        support.read_at(parent, "file", 3, stable=True)


def test_failed_write_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(fd: int) -> None:
        raise OSError("disk")

    with support.open_directory(tmp_path, Path()) as parent:
        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail)
            with pytest.raises(OSError, match="disk"):
                support.write_new_at(parent, "new", b"x", 0o600)
        assert not list(tmp_path.iterdir())
        support.write_new_at(parent, "new", b"x", 0o600)
        with pytest.raises(FileExistsError):
            support.write_new_at(parent, "new", b"y", 0o600)
    assert (tmp_path / "new").read_bytes() == b"x"


def test_no_descriptor_leaks(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "fifo")
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(20):
        for name in ("fifo", "absent", "absent/deeper"):
            with pytest.raises(ValueError):
                support.read_file(tmp_path, Path(name), 9)
    assert len(os.listdir("/proc/self/fd")) == before


# Every file-handling module, in the two awkward environments


def _use_checkpoint(base: Path) -> None:
    files = RecoveryFiles(base / "state")
    assert files.patch(files.put_patch(b"patch")) == b"patch"


def _use_pool(base: Path) -> None:
    log = base / "events.jsonl"
    log.write_bytes(b'{"ts": 1700000000, "backend": "a", "http": 200, "latency_ms": 5}\n')
    report = pool.audit(pool.read_log(log), pool.Settings())
    pool.publish(base / "pool", report)
    assert pool.publish(base / "pool", report) == [pool.REPORT_JSON, pool.REPORT_MARKDOWN]


def _use_power(base: Path) -> None:
    assert power_mod.run(pilot(base / "pilot.json"), base / "power") == "UNDERPOWERED"
    assert {p.name for p in (base / "power").iterdir()} == {"POWER.md", "power.json"}


def _use_peer(base: Path) -> None:
    peer.write_reports(base / "peer", {"verdict": "UNREVIEWED"})
    assert len(list((base / "peer").iterdir())) == 2


USERS = [_use_checkpoint, _use_pool, _use_power, _use_peer]


@pytest.mark.parametrize("use", USERS)
def test_symlinked_tmpdir_works(use: Callable[[Path], None], linked_tmp: Path) -> None:
    use(linked_tmp)


@pytest.mark.parametrize("use", USERS)
def test_search_only_ancestor_works(use: Callable[[Path], None], search_only: Path) -> None:
    use(search_only)


@pytest.mark.parametrize("use", USERS)
def test_symlink_below_the_trusted_root_is_refused(
    use: Callable[[Path], None], linked_tmp: Path
) -> None:
    target = linked_tmp / "target"
    target.mkdir()
    (linked_tmp / "inner").symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        use(linked_tmp / "inner")
    assert not [p for p in target.iterdir() if p.name not in ("events.jsonl", "pilot.json")]


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_unnamed_paths_are_refused(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path(name)
    good = pilot(tmp_path / "pilot.json")
    calls: list[Callable[[], object]] = [
        lambda: artifacts.write_atomic(tmp_path, path, b""),
        lambda: RecoveryFiles(tmp_path).write(path, b""),
        lambda: RecoveryFiles(tmp_path).read(path, 1),
        lambda: pool.read_log(path),
        lambda: power_mod.run(path, tmp_path / "out"),
        lambda: power_mod.run(good, path),
        lambda: peer.write_reports(path, {"verdict": "REFUSED"}),
    ]
    for call in calls:
        with pytest.raises(ValueError):
            call()
    assert [p.name for p in tmp_path.iterdir()] == ["pilot.json"]


# artifacts and checkpoint


def test_gzip_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    packed = canonical_gzip(b"12345")
    assert decode_gzip(packed, 5) == b"12345"
    for limit in (4, -1, True, artifacts.MAX_ARTIFACT_BYTES + 1):
        with pytest.raises(BundleVerificationError):
            decode_gzip(packed, limit)
    monkeypatch.setattr(artifacts, "MAX_ARTIFACT_BYTES", 5)
    canonical_gzip(b"12345")
    with pytest.raises(BundleVerificationError):
        canonical_gzip(b"123456")


def test_write_atomic_boundary_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(artifacts, "MAX_ARTIFACT_BYTES", 5)
    artifacts.write_atomic(tmp_path, Path("a"), b"12345")
    with pytest.raises(BundleVerificationError):
        artifacts.write_atomic(tmp_path, Path("a"), b"123456")

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("rename")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="rename"):
        artifacts.write_atomic(tmp_path, Path("a"), b"new")
    assert [p.name for p in tmp_path.iterdir()] == ["a"]
    assert (tmp_path / "a").read_bytes() == b"12345"


def test_immutable_collision(tmp_path: Path) -> None:
    for _ in range(2):
        artifacts.write_atomic(tmp_path, Path("a"), b"one", immutable=True)
    with pytest.raises(BundleVerificationError, match="collision"):
        artifacts.write_atomic(tmp_path, Path("a"), b"two", immutable=True)
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_patch_boundary(tmp_path: Path) -> None:
    files = RecoveryFiles(tmp_path / "state")
    body = b"x" * PATCH_BYTES
    assert files.patch(files.put_patch(body)) == body
    with pytest.raises(ValueError, match="limit"):
        files.put_patch(body + b"x")
    for sha in ("a" * 63, "A" * 64, "a" * 64 + "\n"):
        with pytest.raises(ValueError, match="digest"):
            files.patch(sha)
    with pytest.raises(ValueError):
        files.patch(checkpoint_mod.digest(b"absent"))
    for root in (tmp_path / ".." / "x", Path("a\0b")):
        with pytest.raises(ValueError):
            RecoveryFiles(root)


# schema


@pytest.mark.parametrize("name", ["seq", "tick", "ts_ms"])
def test_event_integers(name: str) -> None:
    assert getattr(event(**{name: schema.MAX_INT64}), name) == schema.MAX_INT64
    for bad in (schema.MAX_INT64 + 1, True, -1):
        with pytest.raises(ValueError):
            event(**{name: bad})


def test_event_payload_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    # The hashed event is one level above its payload.
    event(payload={"x": nested(schema.MAX_PAYLOAD_DEPTH - 2)})
    with pytest.raises(ValueError, match="depth"):
        event(payload={"x": nested(schema.MAX_PAYLOAD_DEPTH - 1)})
    monkeypatch.setattr(schema, "MAX_PAYLOAD_NODES", 100)
    event(payload={"x": [0] * 80})
    with pytest.raises(ValueError, match="element"):
        event(payload={"x": [0] * 100})
    monkeypatch.setattr(schema, "MAX_PAYLOAD_CHARS", 500)
    with pytest.raises(ValueError, match="text"):
        event(payload={"x": "a" * 501})
    for bad in (math.nan, math.inf, "\ud800"):
        with pytest.raises(ValueError):
            event(payload={"x": bad})


def test_identity_boundary() -> None:
    assert event(agent_id="a" * schema.MAX_IDENTITY_CHARS).agent_id
    with pytest.raises(ValueError):
        event(agent_id="a" * (schema.MAX_IDENTITY_CHARS + 1))


def test_manifest_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    def chunk(index: int, **changes: Any) -> ChunkRef:
        fields: dict[str, Any] = dict(
            index=index,
            path=f"chunks/{index:06d}-{'a' * 64}.ndjson.gz",
            first_seq=index,
            last_seq=index,
            first_tick=0,
            last_tick=0,
            event_count=1,
            sha256="a" * 64,
            bytes=1,
        )
        return ChunkRef(**{**fields, **changes})

    def manifest(count: int) -> RunManifest:
        return RunManifest.build(
            run_id="run-1",
            detail_level=DetailLevel.FULL,
            source_runtime=SourceRuntime.SYNTHETIC,
            event_count=count,
            chunks=tuple(chunk(n) for n in range(1, count + 1)),
        )

    chunk(1, bytes=support.MAX_FILE_BYTES)
    for bad in (support.MAX_FILE_BYTES + 1, True, 0):
        with pytest.raises(ValueError):
            chunk(1, bytes=bad)
    monkeypatch.setattr(schema, "MAX_MANIFEST_REFS", 2)
    assert manifest(2).event_count == 2
    with pytest.raises(ValueError, match="reference limit"):
        manifest(3)


def test_leg_record_numbers() -> None:
    fields: dict[str, Any] = dict(
        leg_id="leg",
        attempt_id=None,
        parent_attempt_id=None,
        seed_attempt_id=None,
        seed_score=None,
        leg_best=1.5,
        improved=False,
        spent_usd=0,
        stop_reason="done",
        hint_tier=None,
        handoff="none",
    )
    assert LegRecord(**fields).leg_best == 1.5
    for name in ("seed_score", "leg_best", "spent_usd"):
        for bad in BAD_NUMBERS:
            with pytest.raises(ValueError):
                LegRecord.model_validate({**fields, name: bad})


# scrubber


def test_scrub_text_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scrubber, "MAX_SCRUB_CHARS", 10)
    assert scrub_telemetry_text("a" * 10) == ("a" * 10, 0)
    for call in (scrub_telemetry_text, scrubber.find_leaks, scrub_value):
        with pytest.raises(TelemetryScrubError):
            call("a" * 11)


def test_extra_secret_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scrubber, "MAX_EXTRA_SECRETS", 2)
    monkeypatch.setattr(scrubber, "MAX_EXTRA_SECRET_CHARS", 8)
    assert scrub_telemetry_text("x donor-aa", ["donor-aa", "donor-bb"])[1] == 1
    for bad in (["donor-a", "donor-b", "donor-c"], ["donor-aaa"]):
        with pytest.raises(TelemetryScrubError):
            scrub_telemetry_text("x", bad)
        with pytest.raises(TelemetryScrubError):
            scrubber.event_leak_count(event(), bad)

    def endless() -> Iterator[str]:
        while True:
            yield "donor-a"

    with pytest.raises(TelemetryScrubError):
        scrub_telemetry_text("x", endless())


def test_scrub_value_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    assert scrub_value(nested(64)) == nested(64)
    with pytest.raises(TelemetryScrubError, match="depth"):
        scrub_value(nested(65))
    for bad in (math.nan, math.inf, "\ud800", {"\ud800": 1}, {1: 1}, b"x"):
        with pytest.raises(TelemetryScrubError):
            scrub_value(bad)
    assert scrub_value([True, None, 1, 1.5]) == [True, None, 1, 1.5]
    monkeypatch.setattr(scrubber, "MAX_VALUE_NODES", 4)
    assert scrub_value([1, 2, 3]) == [1, 2, 3]
    with pytest.raises(TelemetryScrubError, match="element"):
        scrub_value([1, 2, 3, 4])


def test_summary_drops_wrong_numbers() -> None:
    def project(kind: EventKind, **payload: Any) -> dict[str, Any]:
        source = event(kind=kind, payload=payload)
        return scrubber.project_event_for_export(source, "summary_only").payload

    assert project(EventKind.METRIC_SAMPLE, step=2**63 - 1, value=1) == {
        "step": 2**63 - 1,
        "value": 1,
    }
    assert project(EventKind.METRIC_SAMPLE, step=2**63, value=True) == {}
    assert project(EventKind.METRIC_SAMPLE, step=True) == {}


# ab_power_audit


def test_power_input_boundaries() -> None:
    level = Fraction(1, 20)
    assert 0 <= power_mod.power(power_mod.MAX_N, level, True, power_mod.GRID) <= 1
    bad: list[tuple[Any, Any, Any]] = [
        (power_mod.MAX_N + 1, level, 5000),
        (True, level, 5000),
        (-1, level, 5000),
        (4, level, power_mod.GRID + 1),
        (4, level, True),
        (4, Fraction(0), 5000),
        (4, Fraction(1), 5000),
        (4, math.nan, 5000),
    ]
    for n, bad_level, q in bad:
        with pytest.raises(ValueError):
            power_mod.power(n, bad_level, True, q)
    assert power_mod.paired_floor(power_mod.MAX_N) > 0
    for count in (power_mod.MAX_N + 1, -1, True):
        with pytest.raises(ValueError):
            power_mod.paired_floor(count)
    assert power_mod.rank_floor([Fraction(n) for n in range(2 * power_mod.MAX_N)]) > 0
    for size in (0, 3, 2 * power_mod.MAX_N + 2):
        with pytest.raises(ValueError):
            power_mod.rank_floor([Fraction(n) for n in range(size)])


@pytest.mark.parametrize(
    "raw",
    [
        b" " * (power_mod.MAX_BYTES + 1),
        b"[" * 17 + b"]" * 17,
        b"[" + b"0," * power_mod.MAX_JSON_NODES + b"0]",
        b"\xff",
        PILOT.encode().replace(b'"paired"', b"true"),
        b'{"schema": NaN}',
        b'{"schema": 1, "schema": 1}',
    ],
)
def test_power_refuses_hostile_json(raw: bytes) -> None:
    with pytest.raises(ValueError):
        power_mod.audit(raw)


def test_power_block_count_boundary(tmp_path: Path) -> None:
    document = json.loads(pilot(tmp_path / "pilot.json").read_bytes())
    empty: dict[str, Any] = {"arms": {}}
    document["blocks"] = [empty] * power_mod.MAX_N
    assert power_mod.audit(json.dumps(document).encode())["verdict"] == "INCOMPLETE"
    document["blocks"] = [empty] * (power_mod.MAX_N + 1)
    with pytest.raises(ValueError):
        power_mod.audit(json.dumps(document).encode())


@pytest.mark.parametrize("module", [power_mod, peer])
def test_failed_publication_removes_staging(
    module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(stage: Path, dest: Path) -> None:
        assert len(list(stage.iterdir())) == 2
        raise OSError("rename")

    monkeypatch.setattr(module, "atomic_place_new", fail)
    source = pilot(tmp_path / "pilot.json")
    with pytest.raises(OSError, match="rename"):
        if module is peer:
            peer.write_reports(tmp_path / "out", {"verdict": "REFUSED"})
        else:
            power_mod.run(source, tmp_path / "out")
    assert [p.name for p in tmp_path.iterdir()] == ["pilot.json"]


# peer_review_attestation


def test_peer_pin_boundaries(tmp_path: Path) -> None:
    def verify(count: int) -> dict[str, Any]:
        return peer.verify_peer_reviews(tmp_path, KEY, reviewer_keys=(KEY,) * count)

    assert verify(peer.MAX_KEYS)["verdict"] == "REFUSED"
    with pytest.raises(ValueError, match="pins"):
        verify(peer.MAX_KEYS + 1)


@pytest.mark.parametrize(
    "raw",
    [
        b"[" * 2 + b"]" * 2,
        b"[" + b"0," * peer.MAX_REVIEW_NODES + b"0]",
        b'{"text":"\\ud800"}',
        b'{"text":NaN}',
        b" " * (peer.MAX_BYTES + 1),
    ],
)
def test_peer_refuses_hostile_review(raw: bytes, tmp_path: Path) -> None:
    review = tmp_path / "review"
    review.write_bytes(raw)
    result = peer.verify_peer_reviews(tmp_path / "bundle", KEY, (review,))
    assert result["verdict"] == "REFUSED" and result["findings"]


def test_peer_report_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(peer, "MAX_REPORT_BYTES", 10)
    with pytest.raises(ValueError, match="report byte limit"):
        peer.write_reports(tmp_path / "out", {"verdict": "REFUSED"})
    assert not list(tmp_path.iterdir())


# pool_concurrency_audit


@pytest.mark.parametrize("name", ["min_requests", "margin", "min_cap", "max_cap"])
@pytest.mark.parametrize("bad", [True, 1.0, math.nan, 10**9 + 1])
def test_pool_setting_types(name: str, bad: Any) -> None:
    changes: dict[str, Any] = {name: bad}
    with pytest.raises(ValueError):
        pool.Settings(**changes)


def test_pool_setting_boundaries() -> None:
    pool.Settings(min_requests=pool.MAX_SETTING, edges=tuple(range(1, pool.MAX_EDGES + 1)))
    bad: list[dict[str, Any]] = [
        {"edges": tuple(range(1, pool.MAX_EDGES + 2))},
        {"edges": (True, 2)},
        {"edges": (1, math.inf)},
        {"strict": 1},
        *({"threshold": value} for value in BAD_NUMBERS),
    ]
    for changes in bad:
        with pytest.raises(ValueError):
            pool.Settings(**changes)


def test_pool_json_boundaries() -> None:
    def corrupt(meta: str) -> int:
        row = '{"ts": 1700000000, "backend": "a", "http": 200, "latency_ms": 5, "meta": %s}\n'
        report = pool.audit((row % meta).encode(), pool.Settings())
        return report["input"]["requests_used"]

    limit = pool.MAX_JSON_DEPTH - 1  # The row itself is one level.
    assert corrupt("[" * limit + "]" * limit) == 1
    assert corrupt("[" * (limit + 1) + "]" * (limit + 1)) == 0
    assert corrupt("[" + "0," * 8000 + "0]") == 1
    assert corrupt("[" + "0," * pool.MAX_JSON_NODES + "0]") == 0
    assert corrupt('"\\ud800"') == 0


# r2_publisher


def config(**changes: Any) -> S3Config:
    base = S3Config(
        endpoint="https://" + "a" * 32 + ".r2.cloudflarestorage.com",
        bucket="bucket",
        access_key_id="test-access",
        secret_access_key="test-value",
    )
    return replace(base, **changes)


class Recorder:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]:
        self.urls.append(url)
        return 200, b""


@pytest.mark.parametrize("bad", [*BAD_NUMBERS, 0, -1, 300.001, "60", None])
def test_transport_deadline(bad: Any) -> None:
    UrllibTransport(300)
    with pytest.raises(ValueError):
        UrllibTransport(bad)


def test_config_boundaries() -> None:
    config(prefix="p" * r2_publisher.MAX_CONFIG_CHARS)
    bad: list[dict[str, Any]] = [
        {"prefix": "p" * (r2_publisher.MAX_CONFIG_CHARS + 1)},
        {"prefix": "a\nb"},
        {"bucket": "\ud800"},
        {"region": None},
        {"trusted_endpoint_hosts": ("h",) * (r2_publisher.MAX_TRUSTED_HOSTS + 1)},
    ]
    for changes in bad:
        with pytest.raises(ValueError):
            config(**changes)


def test_transport_refuses_before_connecting(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no lookup expected")

    monkeypatch.setattr("asyncio.BaseEventLoop.getaddrinfo", resolve)
    monkeypatch.setattr(r2_publisher, "MAX_OBJECT_BYTES", 4)
    seen: list[str] = []
    check = r2_publisher._check_request

    def record(url: str, headers: Mapping[str, str]) -> None:
        seen.append(url)
        check(url, headers)

    monkeypatch.setattr(r2_publisher, "_check_request", record)
    send = UrllibTransport(5)
    url = config().endpoint
    cases: list[tuple[str, dict[str, str], bytes]] = [
        (url, {}, b"12345"),
        (url + "/" + "a" * r2_publisher.MAX_URL_CHARS, {}, b""),
        (url, {f"h{n}": "v" for n in range(r2_publisher.MAX_HEADERS + 1)}, b""),
        (url, {"h": "v" * r2_publisher.MAX_HEADER_CHARS}, b""),
        (url + "/a b", {}, b""),
    ]
    for target, headers, body in cases:
        with pytest.raises(PublishError, match=r"^upload failed$"):
            send("PUT", target, headers, body)
    assert len(seen) == len(cases)


@pytest.mark.parametrize("name", ["MAX_OBJECTS", "MAX_OBJECT_BYTES", "MAX_PUBLISH_BYTES"])
def test_oversized_bundle_uploads_nothing(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flush_bundle([event()], tmp_path, "run-1")
    sent = Recorder()
    publisher = R2Publisher(config(), transport=sent)
    sizes = [p.stat().st_size for p in tmp_path.rglob("*") if p.is_file()]
    exact = {
        "MAX_OBJECTS": len(sizes),
        "MAX_OBJECT_BYTES": max(sizes),
        "MAX_PUBLISH_BYTES": sum(sizes),
    }[name]
    monkeypatch.setattr(r2_publisher, name, exact - 1)
    with pytest.raises(PublishError, match="limits"):
        publisher.publish_bundle(tmp_path, "run-1")
    assert not sent.urls
    monkeypatch.setattr(r2_publisher, name, exact)
    assert len(publisher.publish_bundle(tmp_path, "run-1").uploaded_keys) == len(sizes)


def test_long_keys_and_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flush_bundle([event()], tmp_path, "run-1")
    sent = Recorder()
    with pytest.raises(PublishError, match="key"):
        R2Publisher(config(prefix="p" * 1000), transport=sent).publish_bundle(tmp_path, "run-1")
    assert not sent.urls
    now = iter([0.0, 1.0, float(r2_publisher.MAX_PUBLISH_SECONDS)])
    monkeypatch.setattr(r2_publisher.time, "monotonic", lambda: next(now))
    with pytest.raises(PublishError, match="deadline"):
        R2Publisher(config(), transport=sent).publish_bundle(tmp_path, "run-1")
    assert len(sent.urls) == 1 and not sent.urls[0].endswith("manifest.json")
