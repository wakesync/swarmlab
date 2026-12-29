"""Explicit bounds and fail-closed guards of the cluster ops and runtime support modules."""

from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from swarmlab.cluster import _ops_bounded as ops
from swarmlab.cluster import config as cfg
from swarmlab.cluster import experiments as ex
from swarmlab.cluster import host_pressure as hp
from swarmlab.cluster import portfolio_daemon as pd
from swarmlab.cluster import registry as rg
from swarmlab.cluster import rootfs_manifest as rm
from swarmlab.cluster import service_guard as sg
from swarmlab.cluster import storage_gc as gc
from swarmlab.cluster import workspace_replay as wr
from swarmlab.core.portfolio import HibernationCapacity, HillSpec, PoolHeadroom

URL = "http://127.0.0.1:8080"
TOKEN = "synthetic-worker-token"


def worker(name: str = "w1", **changes: Any) -> rg.WorkerRecord:
    fields: dict[str, Any] = {"url": URL, "hardware": "cpu", "max_slots": 4}
    return rg.WorkerRecord(name, **(fields | changes))


def nested(depth: int) -> bytes:
    return b"[" * depth + b"]" * depth


# -- shared file and JSON boundary ------------------------------------------------


def test_read_file_accepts_the_limit_and_refuses_one_byte_more(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"x" * 10)
    assert ops.read_file(path, max_bytes=10, what="test") == b"x" * 10
    with pytest.raises(ValueError, match="maximum size"):
        ops.read_file(path, max_bytes=9, what="test")
    with pytest.raises(FileNotFoundError):
        ops.read_file(tmp_path / "absent", max_bytes=9, what="test")


def test_read_file_refuses_symlinks_and_special_files_without_leaking(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"{}")
    (tmp_path / "link").symlink_to(tmp_path / "f")
    os.mkfifo(tmp_path / "fifo")
    before = len(os.listdir("/proc/self/fd"))
    for name, error in (("link", "symlink"), ("fifo", "regular file"), (".", "regular file")):
        with pytest.raises(ValueError, match=error):
            ops.read_file(tmp_path / name, max_bytes=9, what="test")
    assert len(os.listdir("/proc/self/fd")) == before


def test_read_file_bounds_a_file_that_reports_no_size() -> None:
    # procfs reports st_size == 0, so only the read itself can enforce the limit.
    assert os.stat("/proc/self/status").st_size == 0
    assert ops.read_file(Path("/proc/self/status"), max_bytes=1 << 16, what="proc")
    with pytest.raises(ValueError, match="maximum size"):
        ops.read_file(Path("/proc/self/status"), max_bytes=8, what="proc")


def test_write_file_is_atomic_private_and_refuses_odd_targets(tmp_path: Path) -> None:
    path = tmp_path / "new" / "f"
    ops.write_file(path, b"one", max_bytes=3, what="test")
    assert path.read_bytes() == b"one" and stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(ValueError, match="maximum size"):
        ops.write_file(path, b"four", max_bytes=3, what="test")
    link, fifo = path.parent / "link", path.parent / "fifo"
    link.symlink_to(path)
    os.mkfifo(fifo)
    for target, error in (
        (link, "symlink"),
        (fifo, "regular file"),
        (path.parent, "directory"),
    ):
        with pytest.raises(ValueError, match=error):
            ops.write_file(target, b"two", max_bytes=3, what="test")
    assert path.read_bytes() == b"one"
    assert {p.name for p in path.parent.iterdir()} == {"f", "link", "fifo"}


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_write_file_failure_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"old")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(ops.os, step, fail)
    with pytest.raises(OSError, match="disk"):
        ops.write_file(path, b"new", max_bytes=3, what="test")
    assert path.read_bytes() == b"old" and [p.name for p in tmp_path.iterdir()] == ["f"]


def test_write_file_directory_sync_is_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, synced = os.fsync, list[bool]()

    def fsync(fd: int) -> None:
        is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        synced.append(is_dir)
        if is_dir:
            raise OSError("not supported")
        real(fd)

    monkeypatch.setattr(ops.os, "fsync", fsync)
    ops.write_file(tmp_path / "f", b"new", max_bytes=3, what="test")
    assert synced == [False, True] and (tmp_path / "f").read_bytes() == b"new"


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a": NaN}',
        b'{"a": -Infinity}',
        b'{"a": 1e999}',
        b'{"a": 1, "a": 2}',
        b"\xff",
        b"{",
        nested(ops.MAX_JSON_DEPTH + 1),
        nested(100_000),
    ],
    ids=[
        "nan",
        "infinity",
        "overflow",
        "duplicate-key",
        "utf8",
        "cut",
        "one-too-deep",
        "very-deep",
    ],
)
def test_loads_json_refuses(raw: bytes) -> None:
    with pytest.raises(ValueError):
        ops.loads_json(raw)


def test_loads_json_and_check_tree_limits() -> None:
    assert ops.loads_json(nested(ops.MAX_JSON_DEPTH)) is not None
    ops.check_tree([1, 2, 3], max_nodes=3)
    with pytest.raises(ValueError, match="too many"):
        ops.check_tree([1, 2, 3, 4], max_nodes=3)
    loop: list[object] = []
    loop.append(loop)
    with pytest.raises(ValueError, match="depth"):
        ops.check_tree(loop)


# -- config -----------------------------------------------------------------------


def roster(path: Path, text: str) -> cfg.ClusterRosterConfig:
    path.write_text(text, encoding="utf-8")
    return cfg.load_cluster_roster(path)


def test_config_yaml_still_supports_ordinary_aliases_and_merges(tmp_path: Path) -> None:
    text = "nodes:\n- &a {node_id: a, host: h, cpu_cores: 2}\n- {<<: *a, node_id: b}\n"
    loaded = roster(tmp_path / "c.yaml", text)
    assert [(n.node_id, n.cpu_cores) for n in loaded.nodes] == [("a", 2), ("b", 2)]


@pytest.mark.parametrize(
    "text",
    [
        "cluster_name: a\ncluster_name: b\nnodes: [{node_id: a, host: h}]\n",
        "nodes: [{node_id: a, host: h, host: i}]\n",
        "nodes: [{node_id: a, host: h, ecc_ram_gib: .inf}]\n",
        "nodes: [{node_id: a, host: h, ecc_ram_gib: .nan}]\n",
        "nodes: [{node_id: a, host: h, cpu_cores: true}]\n",
        "nodes: &n [*n]\n",
        "nodes: " + "[" * 5000,
        "nodes: [" + "*a, " * 5 + "]\n",
        "a: &a [1]\nnodes: [" + "*a, " * (cfg.MAX_CONFIG_ALIASES + 1) + "]\n",
        "- not a mapping\n",
    ],
    ids=[
        "duplicate-key",
        "nested-duplicate-key",
        "infinity",
        "nan",
        "boolean-number",
        "cycle",
        "deep",
        "undefined-alias",
        "too-many-aliases",
        "not-a-mapping",
    ],
)
def test_config_yaml_refuses(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError):
        roster(tmp_path / "c.yaml", text)


@pytest.mark.parametrize("merge", [False, True])
def test_config_yaml_expansion_is_bounded(tmp_path: Path, merge: bool) -> None:
    lines = ["a0: &a0 {k: v}"] if merge else ["a0: &a0 [x, x, x, x, x, x, x, x, x, x]"]
    for i in range(1, 25 if merge else 10):
        refs = ", ".join([f"*a{i - 1}"] * 10)
        lines.append(f"a{i}: &a{i} " + (f"{{<<: [{refs}]}}" if merge else f"[{refs}]"))
    start = time.monotonic()
    with pytest.raises(ValueError):
        roster(tmp_path / "c.yaml", "\n".join(lines) + "\n")
    assert time.monotonic() - start < 20


def test_config_file_boundary(tmp_path: Path) -> None:
    good = tmp_path / "c.json"
    roster(good, '{"nodes": [{"node_id": "a", "host": "h"}]}')
    (tmp_path / "link.json").symlink_to(good)
    with pytest.raises(ValueError, match="symlink"):
        cfg.load_cluster_roster(tmp_path / "link.json")
    with pytest.raises(ValueError, match="duplicate"):
        roster(good, '{"nodes": [], "nodes": [{"node_id": "a", "host": "h"}]}')
    with pytest.raises(ValueError, match="maximum size"):
        roster(good, " " * (cfg.MAX_CONFIG_BYTES + 1))
    with pytest.raises(ValueError, match="extension"):
        roster(tmp_path / "c.toml", "")


@pytest.mark.parametrize(
    "change",
    [
        {"max_deadline_seconds": float("inf")},
        {"upstream_timeout_seconds": float("nan")},
        {"client_socket_timeout_seconds": cfg.MAX_TIMEOUT_S * 2},
        {"bind_port": True},
        {"default_token_budget": 1 << 60},
        {"max_response_body_bytes": cfg.MAX_BODY_BYTES + 1},
        {"max_tracked_slots": cfg.MAX_GATEWAY_SLOTS + 1},
        {"max_telemetry_events": cfg.MAX_TELEMETRY_EVENTS + 1},
        {"allowed_slot_ids": ("s",) * (cfg.MAX_GATEWAY_SLOTS + 1)},
        {"allowed_path_prefixes": ("/a",) * (cfg.MAX_PATH_PREFIXES + 1)},
        {"bind_host": "h" * (cfg.MAX_TEXT_CHARS + 1)},
    ],
)
def test_gateway_config_bounds(change: dict[str, Any]) -> None:
    cfg.InferenceGatewayConfig(upstream_base_url=URL)
    with pytest.raises(ValidationError):
        cfg.InferenceGatewayConfig.model_validate({"upstream_base_url": URL} | change)


# -- experiments ------------------------------------------------------------------


def test_experiment_rows_are_bounded() -> None:
    row: dict[str, Any] = {
        "episode_id": "e",
        "cohort_id": "solo",
        "seed": 0,
        "round_index": 0,
        "passed": False,
        "verified": True,
    }
    ex.EpisodeOutcome.model_validate(row)
    for change in (
        {"episode_id": "e" * (ex.MAX_ID_CHARS + 1)},
        {"round_index": ex.MAX_ROUNDS},
        {"seed": 1 << 70},
        {"metric": float("inf")},
    ):
        with pytest.raises(ValidationError):
            ex.EpisodeOutcome.model_validate(row | change)


def test_verifier_stops_reading_rows_past_the_plan() -> None:
    plan = ex.make_collaborative_lift_plan(agents_per_cohort=1)
    taken = 0

    def rows() -> Generator[ex.EpisodeOutcome]:
        nonlocal taken
        while True:
            yield ex.EpisodeOutcome(
                episode_id=f"e{taken}",
                cohort_id="solo",
                seed=plan.shared_seed,
                round_index=taken % ex.MAX_ROUNDS,
                passed=False,
                verified=True,
            )
            taken += 1

    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(plan, rows())
    assert taken <= ex.MAX_ROUNDS


def test_relay_report_never_follows_a_symlink(tmp_path: Path) -> None:
    config = ex.EvidenceRelayConfig(shard_count=2, agents_per_shard=1, total_agents=2)
    victim = tmp_path / "victim"
    victim.write_text("keep")
    out = tmp_path / "out"
    out.mkdir()
    (out / "evidence-relay.json").symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        ex.run_evidence_relay_offline(config, out)
    assert victim.read_text() == "keep"
    (out / "evidence-relay.json").unlink()
    report = ex.run_evidence_relay_offline(config, out)
    assert (out / "evidence-relay.json").read_text() == report.to_canonical_json()
    assert len(list(out.iterdir())) == 1


# -- host pressure ----------------------------------------------------------------


def psi(tmp_path: Path, text: str) -> hp.HostPressureSnapshot:
    (tmp_path / "pressure").mkdir(exist_ok=True)
    (tmp_path / "pressure" / "memory").write_text(text)
    return hp.sample_host_pressure(proc_root=tmp_path, vcpus=1)


def test_real_procfs_with_zero_size_is_still_read() -> None:
    assert os.stat("/proc/loadavg").st_size == 0
    text = hp._read_bounded_text(Path("/proc/loadavg"))
    assert text is not None and len(text.split()) == 5


def test_oversized_pressure_file_is_unavailable_not_truncated(tmp_path: Path) -> None:
    line = "some avg10=50.00 avg60=1.00 avg300=1.00 total=1\n"
    exact = line + "\n" * (hp.MAX_PROC_READ_BYTES - len(line))
    assert psi(tmp_path, exact).mem_some_avg10 == 50.0
    assert psi(tmp_path, exact + "\n").available is False


@pytest.mark.parametrize(
    "text",
    [
        "some avg10=1_0.0\n",
        "some avg10=1e1\n",
        "some avg10=+1.0\n",
        "some avg10=\u0661.0\n",
        "some avg10=1.0 avg10=99.0\n",
        "some avg10=99.0\nsome avg10=0.0\n",
        "some avg10=1.0\nfull avg10=99.0\nfull avg10=0.0\n",
    ],
)
def test_ambiguous_psi_is_unavailable(tmp_path: Path, text: str) -> None:
    assert psi(tmp_path, text).available is False


def test_pressure_wire_bounds() -> None:
    good: dict[str, object] = {"pressure_bps": 1, "saturated": False}
    assert hp.parse_host_pressure(good) == (1, False)
    for extra in (
        {"vcpus": hp.MAX_VCPUS + 1},
        {f"k{i}": 0 for i in range(hp.MAX_WIRE_KEYS)},
    ):
        with pytest.raises(ValueError):
            hp.parse_host_pressure(good | extra)
    with pytest.raises(ValueError):
        hp.sample_host_pressure(vcpus=hp.MAX_VCPUS + 1)


# -- registry ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"max_slots": rg.MAX_WORKER_SLOTS + 1},
        {"hardware": "h" * (rg.MAX_NAME_CHARS + 1)},
        {"url": URL + "/" + "a" * rg.MAX_URL_CHARS},
        {"url": URL + "/\x7f"},
        {"tags": frozenset(f"t{i}" for i in range(rg.MAX_TAGS + 1))},
        {"metadata": {f"k{i}": "" for i in range(rg.MAX_METADATA_ENTRIES + 1)}},
        {"last_heartbeat_s": 10**400},
    ],
)
def test_worker_record_bounds(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        worker(**change)


def test_full_metadata_still_accepts_a_heartbeat_and_a_drain() -> None:
    reg = rg.WorkerRegistry()
    reg.register(worker(metadata={f"k{i}": "" for i in range(rg.MAX_METADATA_ENTRIES)}))
    assert reg.heartbeat("w1", daemon_id="d1")
    assert reg.mark_draining("w1", "maintenance")
    with pytest.raises(ValueError, match="reason"):
        reg.mark_draining("w1", "r" * (rg.MAX_REASON_CHARS + 1))


def test_full_registry_refuses_new_workers_but_updates_known_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(rg, "MAX_WORKERS", 2)
    reg = rg.WorkerRegistry()
    reg.register(worker("a"))
    reg.register(worker("b"))
    with pytest.raises(ValueError, match="full"):
        reg.register(worker("c"))
    reg.register(worker("a", max_slots=9))
    path = reg.save_snapshot(tmp_path / "s.json")
    monkeypatch.setattr(rg, "MAX_WORKERS", 1)
    with pytest.raises(ValueError, match="at most"):
        reg.load_snapshot(path)
    assert len(reg.list_workers()) == 2


@pytest.mark.parametrize(
    "raw",
    [
        b'{"schema_version": 1.0, "workers": []}',
        b'{"schema_version": 1, "workers": [], "workers": []}',
        b'{"schema_version": 1, "workers": [], "x": NaN}',
        b'{"schema_version": 1, "workers": ' + nested(5000) + b"}",
    ],
    ids=["float-version", "duplicate-key", "nan", "deep"],
)
def test_registry_snapshot_refuses(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "s.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        rg.WorkerRegistry.from_snapshot(path)


def test_registry_snapshot_refuses_a_fifo_without_blocking(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(ValueError, match="regular file"):
        rg.WorkerRegistry.from_snapshot(tmp_path / "fifo")


def test_affinity_store_drops_only_expired_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rg, "MAX_AFFINITIES", 2)
    reg = rg.WorkerRegistry()
    reg.register(worker(hibernation=HibernationCapacity(1, 4, 0, 4, 0, 8, 0, 0, 4)))
    store = rg.SessionAffinityStore(reg, tmp_path / "a.json")

    def bind(session: str, expires: float, now: float) -> None:
        store.bind(rg.SessionAffinity("a", session, "w1", 1, 0, expires), now=now)

    bind("s1", 10.0, 0.0)
    bind("s2", 100.0, 0.0)
    with pytest.raises(ValueError, match="live affinities"):
        bind("s3", 100.0, 5.0)
    assert store.resolve("a", "s1", now=5.0)[1] == URL
    bind("s3", 100.0, 20.0)
    for session in ("s2", "s3"):
        assert store.resolve("a", session, now=20.0)[1] == URL
    assert len(json.loads((tmp_path / "a.json").read_text())["affinities"]) == 2


def test_affinity_store_drops_expired_sessions_at_the_byte_limit(tmp_path: Path) -> None:
    reg = rg.WorkerRegistry()
    reg.register(worker(hibernation=HibernationCapacity(1, 4, 0, 4, 0, 8, 0, 0, 4)))
    path = tmp_path / "a.json"

    def affinity(session: str, expires: float) -> rg.SessionAffinity:
        name = session.ljust(rg.MAX_NAME_CHARS, "x")
        return rg.SessionAffinity("a" * rg.MAX_NAME_CHARS, name, "w1", 1, 0, expires)

    kept = affinity("kept", 90.0)
    size = len(json.dumps(asdict(kept))) + 2
    count = (rg.MAX_SNAPSHOT_BYTES - 64) // size
    assert count < rg.MAX_AFFINITIES // 2
    rows = [asdict(kept)] + [asdict(affinity(f"old{i}-", 10.0)) for i in range(count - 1)]
    path.write_text(json.dumps({"schema_version": 1, "affinities": rows}))
    before = path.read_bytes()
    assert rg.MAX_SNAPSHOT_BYTES - size < len(before) <= rg.MAX_SNAPSHOT_BYTES

    store = rg.SessionAffinityStore(reg, path)
    new = affinity("new", 90.0)
    # Every record is still live, so nothing may make room.
    with pytest.raises(ValueError, match="maximum size"):
        store.bind(new, now=5.0)
    assert path.read_bytes() == before
    assert store.resolve("a" * rg.MAX_NAME_CHARS, rows[1]["session_id"], now=5.0)[1] == URL

    store.bind(new, now=20.0)
    for reader in (store, rg.SessionAffinityStore(reg, path)):
        for record in (kept, new):
            assert reader.resolve(record.attempt_id, record.session_id, now=20.0)[0] == record
    assert len(json.loads(path.read_text())["affinities"]) == 2


# -- portfolio daemon -------------------------------------------------------------


def supervisor(slots: int = 4) -> pd.PortfolioSupervisor:
    reg = rg.WorkerRegistry()
    reg.register(worker(max_slots=slots), now=1.0)

    def dispatch(_hill: str, _worker: str, _url: str) -> None:
        return None

    return pd.PortfolioSupervisor(reg, dispatch)


@pytest.mark.parametrize(
    "build",
    [
        lambda: pd.RouterHeadroomProbe(URL, timeout_s=pd.MAX_TIMEOUT_S + 1),
        lambda: pd.RouterHeadroomProbe(URL, timeout_s=10**400),
        lambda: pd.RouterHeadroomProbe(URL + "/" + "a" * pd.MAX_URL_CHARS),
        lambda: pd.RouterHeadroomProbe(URL, bearer_token="t" * (pd.MAX_TOKEN_CHARS + 1)),
        lambda: pd.RouterHeadroomProbe(URL, safety_margin=pd.MAX_WIRE_SLOTS + 1),
        lambda: pd.WorkerHealthPoller(rg.WorkerRegistry(), max_workers=pd.MAX_POLL_WORKERS + 1),
        lambda: pd.parse_router_snapshot({"pool_limits": {"p": pd.MAX_WIRE_SLOTS + 1}}),
        lambda: pd.parse_router_snapshot(
            {"pool_limits": {f"p{i}": 1 for i in range(pd.MAX_ROUTER_POOLS + 1)}}
        ),
    ],
)
def test_daemon_input_bounds(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        build()


def test_tick_never_tracks_more_slots_than_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pd, "MAX_TRACKED_SLOTS", 3)
    sup = supervisor(slots=10)
    sup.register_hill(HillSpec("h", "p", "cpu", max_slots=10))
    room = PoolHeadroom(10, 10)
    assert len(sup.tick(1.0, headroom=room).dispatched) == 3
    assert not sup.tick(1.0, headroom=room).dispatched
    assert sup.release_slot("h")
    assert len(sup.tick(1.0, headroom=room).dispatched) == 1


class Unreadable(dict[str, object]):
    def __iter__(self) -> Any:
        raise AssertionError("must not iterate")


@pytest.mark.parametrize(
    "key", ["pool_limits", "pool_inflight", "oss_backends", "oss_limits", "oss_inflight"]
)
def test_router_pool_count_is_checked_before_any_pool_is_read(key: str) -> None:
    value: object = {} if key == "oss_backends" else 1
    pools = {f"p{i}": value for i in range(pd.MAX_ROUTER_POOLS)}
    pd.parse_router_snapshot({key: pools})
    # The invalid count shows that no pool value is read first either.
    status: dict[str, object] = {"pool_limits": {"p": -1}}
    status[key] = Unreadable(pools | {"extra": value})
    with pytest.raises(ValueError, match=f"at most {pd.MAX_ROUTER_POOLS} entries"):
        pd.parse_router_snapshot(status)


def test_connections_only_handle_http_and_https() -> None:
    connections = ops.Connections()
    handlers: dict[str, list[object]] = vars(connections.opener())["handle_open"]
    assert {scheme for scheme, found in handlers.items() if connections in found} == {
        "http",
        "https",
    }


@pytest.mark.parametrize(
    ("hills", "room", "expected"),
    [
        ([("o", "oss", 1, 0)], 1, {"o": 1}),
        ([("f", "frontier", 1, 0)], 1, {"f": 1}),
        ([("f", "frontier", 2, 0), ("o", "oss", 1, 0)], 1, {"f": 1}),
        ([("f", "frontier", 1, 0), ("o", "oss", 2, 0)], 1, {"o": 1}),
        ([("f", "frontier", 9, 0), ("o", "oss", 1, 1)], 1, {"o": 1}),
        ([("f", "frontier", 2, 0), ("o", "oss", 1, 0)], 3, {"f": 2, "o": 1}),
        ([("a", "any", 1, 0), ("f", "frontier", 1, 0), ("o", "oss", 1, 0)], 3, None),
    ],
    ids=["oss-only", "frontier-only", "frontier-first", "oss-first", "minimum", "shares", "any"],
)
def test_last_tracked_slots_go_to_the_best_hill_of_any_tier(
    monkeypatch: pytest.MonkeyPatch,
    hills: list[tuple[str, Any, int, int]],
    room: int,
    expected: dict[str, int] | None,
) -> None:
    monkeypatch.setattr(pd, "MAX_TRACKED_SLOTS", room)
    sup = supervisor(slots=10)
    for name, tier, priority, minimum in hills:
        sup.register_hill(
            HillSpec(name, "p", "cpu", inference_tier=tier, priority=priority, min_slots=minimum)
        )
    result = sup.tick(1.0, headroom=PoolHeadroom(room, room))
    assert len(result.dispatched) == room == result.plan.total_allocated
    if expected is not None:
        assert Counter(hill for hill, _, _ in result.dispatched) == expected
    assert not sup.tick(1.0, headroom=PoolHeadroom(room, room)).dispatched


@pytest.mark.parametrize("fill", ["x", "\u00e9"], ids=["ascii", "escaped"])
def test_dispatch_stops_before_the_state_file_is_full(tmp_path: Path, fill: str) -> None:
    reg = rg.WorkerRegistry()
    for i in range(4):
        name = f"w{i}".ljust(256, fill)
        reg.register(worker(name, max_slots=8000, metadata={"daemon_id": "d" * 256}), now=1.0)

    def dispatch(_hill: str, _worker: str, _url: str) -> None:
        return None

    sup = pd.PortfolioSupervisor(reg, dispatch)
    for i in range(2):
        sup.register_hill(HillSpec(f"h{i}".ljust(256, fill), "p", "cpu", max_slots=16_000))
    path = tmp_path / "state.json"
    extra = {"note": "n" * 100_000}
    sup.save_state(path, extra=extra)
    total = 0
    for _ in range(100):
        sent = len(sup.tick(1.0, headroom=PoolHeadroom(32_000, 32_000)).dispatched)
        # Raises if this tick accepted more than the file can hold.
        size = sup.save_state(path, extra=extra).stat().st_size
        assert size <= pd.MAX_STATE_BYTES - pd.STATE_SPARE_BYTES
        if not sent:
            break
        total += sent
    else:
        pytest.fail("dispatch never stopped")
    # The bytes ran out, not the slots, and only the last few were left unused.
    assert 0 < total < pd.MAX_TRACKED_SLOTS
    assert size > pd.MAX_STATE_BYTES - pd.STATE_SPARE_BYTES - 16_384
    restored = pd.PortfolioSupervisor(reg, dispatch)
    assert restored.load_state(path) == 2
    assert restored.active_reservations() == sup.active_reservations()
    assert len(restored.active_reservations()) == total
    assert not restored.tick(1.0, headroom=PoolHeadroom(10, 10)).dispatched
    assert sup.release_slot("h0".ljust(256, fill))


def test_error_texts_never_block_saving_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pd, "MAX_STATE_BYTES", 20_000)
    monkeypatch.setattr(pd, "STATE_SPARE_BYTES", 1_000)
    sup = supervisor()
    sup.register_hill(HillSpec("h", "p", "cpu", max_slots=2))
    sup.record_episode_outcome("h", improved=False, backpressure=True, stderr_tail="\u00e9" * 4096)
    assert len(sup.tick(1.0, headroom=PoolHeadroom(2, 2)).dispatched) == 2
    path = sup.save_state(tmp_path / "state.json")
    restored = supervisor()
    assert restored.load_state(path) == 1
    assert restored.active_reservations() == sup.active_reservations()
    assert restored.get_hill("h").backpressure_count == 1
    assert not restored.get_hill("h").backpressure_reason
    assert sup.get_hill("h").backpressure_reason


def test_hill_count_and_stderr_tail_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    sup = supervisor()
    sup.register_hill(HillSpec("h", "p", "cpu"))
    sup.record_episode_outcome("h", improved=False, backpressure=True, stderr_tail="x" * 100_000)
    assert len(sup.get_hill("h").backpressure_reason) == pd.MAX_STDERR_TAIL_CHARS
    monkeypatch.setattr(pd, "MAX_HILLS", 1)
    with pytest.raises(ValueError, match="hills"):
        sup.register_hill(HillSpec("i", "p", "cpu"))


@pytest.mark.parametrize(
    "extra", [{"x": float("nan")}, {"x": json.loads(nested(40))}], ids=["nan", "deep"]
)
def test_save_state_never_replaces_a_good_file_with_an_unloadable_one(
    tmp_path: Path, extra: dict[str, object]
) -> None:
    sup = supervisor()
    path = sup.save_state(tmp_path / "state.json")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        sup.save_state(path, extra=extra)
    assert path.read_bytes() == before and len(list(tmp_path.iterdir())) == 1


def test_load_state_refuses_a_slot_count_that_would_expand(tmp_path: Path) -> None:
    sup = supervisor()
    sup.register_hill(HillSpec("h", "p", "cpu", max_slots=4))
    sup.tick(1.0, headroom=PoolHeadroom(4, 4))
    path = sup.save_state(tmp_path / "state.json")
    state = json.loads(path.read_text())
    del state["reservations"]
    count = pd.MAX_TRACKED_SLOTS + 1
    state["slots"][0][2] = state["hills"][0]["active_slots"] = count
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="reserved slots"):
        supervisor().load_state(path)


def test_load_state_ignores_huge_dispatch_sequence_numbers(tmp_path: Path) -> None:
    sup = supervisor()
    sup.register_hill(HillSpec("h", "p", "cpu", max_slots=1))
    sup.tick(1.0, headroom=PoolHeadroom(1, 1))
    path = sup.save_state(tmp_path / "state.json")
    state = json.loads(path.read_text())
    # isdigit() accepts a superscript that int() refuses.
    for name in ("d-1-\u00b2", "d-1-" + "9" * 900):
        state["reservations"][0][0] = name
        path.write_text(json.dumps(state))
        restored = supervisor()
        assert restored.load_state(path) == 1 and list(restored.active_reservations()) == [name]


@contextmanager
def trickle(head: bytes, drip: bytes) -> Generator[str]:
    """Send ``head``, then ``drip`` again and again, faster than any socket timeout."""
    stop = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10)

        def serve() -> None:
            conn, _ = server.accept()
            with conn:
                conn.recv(65536)
                try:
                    conn.sendall(head)
                    while not stop.wait(0.02):
                        conn.sendall(drip)
                except OSError:
                    return

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.getsockname()[1]}"
        finally:
            stop.set()
            thread.join(10)


SLOW_REPLIES = {
    "header": (b"HTTP/1.1 200 OK\r\nX-Slow: ", b"a"),
    "body": (b"HTTP/1.1 200 OK\r\nContent-Length: 9999\r\n\r\n{}", b" "),
    "chunk-size": (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n", b"0"),
    "complete-but-open": (b'HTTP/1.1 200 OK\r\n\r\n{"ok": true}', b" "),
}
# Only the gc client reads the body of an error reply.
SLOW_GC_REPLIES = SLOW_REPLIES | {
    "error-body": (b"HTTP/1.1 500 Error\r\nContent-Length: 9999\r\n\r\n{}", b" "),
}


@pytest.mark.parametrize(("head", "drip"), SLOW_REPLIES.values(), ids=SLOW_REPLIES)
def test_fetch_deadline_covers_every_part_of_a_reply(head: bytes, drip: bytes) -> None:
    with trickle(head, drip) as url:
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            pd._fetch(url, 0.3)
        assert time.monotonic() - start < 5


# -- rootfs manifest --------------------------------------------------------------


def test_vm_config_lists_are_bounded() -> None:
    drive = {"drive_id": "d", "path_on_host": "x", "is_root_device": False, "is_read_only": True}
    nic = {"iface_id": "i", "host_dev_name": "t"}
    config: dict[str, Any] = {
        "boot-source": {"kernel_image_path": "k", "boot_args": ""},
        "drives": [drive] * rm.MAX_DRIVES,
        "machine-config": {"vcpu_count": 1, "mem_size_mib": 128},
        "network-interfaces": [nic] * rm.MAX_INTERFACES,
    }
    rm._parse(rm._Config, json.dumps(config).encode())
    for key in ("drives", "network-interfaces"):
        raw = json.dumps(config | {key: config[key] * 2}).encode()
        with pytest.raises(rm._Problem, match=key):
            rm._parse(rm._Config, raw)


def test_receipt_publication_ignores_neighbours_and_refuses_oversize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def listdir(*_args: object) -> list[str]:
        raise AssertionError("unbounded listing")

    (tmp_path / "other").touch()
    with monkeypatch.context() as patch:
        patch.setattr(rm.os, "listdir", listdir)
        patch.setattr(rm, "MAX_RECEIPT_BYTES", 10)
        with pytest.raises(ValueError, match="size limit"):
            rm.publish(rm.Report(), tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["other"]
    # A dangling symlink still occupies the name.
    (tmp_path / rm.RECEIPT_JSON).symlink_to(tmp_path / "absent")
    with monkeypatch.context() as patch:
        patch.setattr(rm.os, "listdir", listdir)
        with pytest.raises(rm.IncompleteReceiptError):
            rm.publish(rm.Report(), tmp_path)
        (tmp_path / rm.RECEIPT_JSON).unlink()
        rm.publish(rm.Report(), tmp_path)
    assert len(list(tmp_path.iterdir())) == 3


# -- service guard ----------------------------------------------------------------


def test_service_tokens_are_bounded() -> None:
    longest = "t" * sg.MAX_SERVICE_TOKEN_BYTES
    token = sg.require_safe_bind("0.0.0.0", longest, service="test")
    assert sg.bearer_ok("Bearer " + longest, token)
    assert not sg.bearer_ok("Bearer " + longest + "t", token)
    assert not sg.bearer_ok("Bearer \ud800", token)
    with pytest.raises(ValueError, match="at most"):
        sg.require_safe_bind("127.0.0.1", longest + "t", service="test")


@pytest.mark.parametrize("bad", [0, True, 1.5, sg.MAX_CONNECTIONS + 1])
def test_connection_limit_is_validated_before_binding(bad: Any) -> None:
    with pytest.raises(ValueError, match="max_connections"):
        sg.BoundedThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler, max_connections=bad)


def test_silent_client_releases_its_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sg, "DEFAULT_SOCKET_TIMEOUT_S", 0.1)
    server = sg.BoundedThreadingHTTPServer(
        ("127.0.0.1", 0), BaseHTTPRequestHandler, max_connections=1
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(
            ("127.0.0.1", int(server.server_address[1])), timeout=10
        ) as client:
            assert client.recv(1) == b""
        end = time.monotonic() + 10
        while server.active_connections and time.monotonic() < end:
            time.sleep(0.01)
        assert server.active_connections == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


# -- storage gc -------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"dry_run": 0},
        {"dry_run": None},
        {"min_age_s": float("nan")},
        {"min_age_s": -1.0},
        {"min_age_s": True},
        {"min_age_s": 10**400},
        {"timeout_s": float("inf")},
        {"timeout_s": 0},
        {"token": "bad\r\ntoken"},
        {"urls": [URL] * (gc.MAX_GC_WORKERS + 1)},
        {"urls": [URL, "file:///etc"]},
        {"urls": [URL + "/" + "a" * gc.MAX_GC_URL_CHARS]},
    ],
)
def test_gc_validates_everything_before_the_first_request(
    monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    def request(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("request sent")

    monkeypatch.setattr(gc.WorkerGcClient, "_request", request)
    options: dict[str, Any] = {"urls": [URL], "token": TOKEN} | change
    with pytest.raises(ValueError):
        gc.collect_workers(options.pop("urls"), **options)


def test_gc_isolates_each_worker_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    replies: list[dict[str, object]] = [
        {"ok": True, "worker": "http://spoofed"},
        {"ok": True, "x": json.loads(nested(100))},
        {"ok": True},
    ]

    def request(*_args: object, **_kwargs: object) -> dict[str, object]:
        return replies.pop(0)

    monkeypatch.setattr(gc.WorkerGcClient, "_request", request)
    results, ok = gc.collect_workers([URL] * 3, token=TOKEN)
    assert not ok and [r["ok"] for r in results] == [True, False, True]
    assert {r["worker"] for r in results} == {URL}


@pytest.mark.parametrize(("head", "drip"), SLOW_GC_REPLIES.values(), ids=SLOW_GC_REPLIES)
def test_gc_deadline_ends_a_trickling_worker(
    monkeypatch: pytest.MonkeyPatch, head: bytes, drip: bytes
) -> None:
    monkeypatch.setattr(gc, "GC_DEADLINE_GRACE_S", 0.1)
    clients: list[gc.WorkerGcClient] = []
    real = gc.WorkerGcClient.gc

    def spy(client: gc.WorkerGcClient, **options: Any) -> dict[str, object]:
        clients.append(client)
        return real(client, **options)

    monkeypatch.setattr(gc.WorkerGcClient, "gc", spy)
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(3):
        with trickle(head, drip) as url:
            start = time.monotonic()
            results, ok = gc.collect_workers([url], token=TOKEN, timeout_s=0.3)
            assert time.monotonic() - start < 4
            # The server is still sending, so only the client can have ended these.
            names = {thread.name for thread in threading.enumerate()}
            assert not names & {"swarmlab-worker-gc", "swarmlab-fetch-deadline"}
            body = clients[-1].connections.body
            assert body is not None and body.fileno() == -1
        assert not ok and "deadline" in str(results[0]["error"])
    assert len(clients) == 3
    # Fewer is fine: an earlier test's garbage may be collected meanwhile.
    assert len(os.listdir("/proc/self/fd")) <= before


# -- workspace replay -------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "work/../x",
        "/work/x",
        "work/.git/x",
        "work//x",
        "work/" + "a" * 256,
        "work/" + "a/" * wr.MAX_WORKSPACE_DEPTH + "x",
        "other/x",
    ],
    ids=["parent", "absolute", "hidden", "empty-part", "long-name", "deep", "outside"],
)
def test_workspace_refuses_paths(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError):
        wr.workspace_digest({path: ""})
    with pytest.raises(ValueError):
        wr.WorkspaceOracle(path=path, expected_sha256="0" * 64)
    with pytest.raises(ValueError):
        wr.materialize({path: ""}, tmp_path / "scratch")
    assert not (tmp_path / "scratch").exists()


def test_workspace_size_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wr, "MAX_WORKSPACE", 4)
    monkeypatch.setattr(wr, "MAX_WORKSPACE_FILES", 2)
    wr.workspace_digest({"work/a": "\u00e9", "work/b": "\u00e9"})
    for tree in ({"work/a": "\u00e9" * 3}, {f"work/{i}": "" for i in range(3)}):
        with pytest.raises(ValueError, match="size limit"):
            wr.workspace_digest(tree)
        with pytest.raises(ValueError, match="size limit"):
            wr.apply_delta(tree, b"")
    with pytest.raises(ValueError, match="patch size"):
        wr.apply_delta({}, b"x" * (wr.MAX_DELTA_BYTES + 1))


def test_materialize_refuses_symlinks_and_existing_directories(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "keep").touch()
    (tmp_path / "link").symlink_to(real)
    for scratch in (real, tmp_path / "link", tmp_path / "link" / "new"):
        with pytest.raises((OSError, ValueError)):
            wr.materialize({"work/a": "x"}, scratch)
    assert [p.name for p in real.iterdir()] == ["keep"]


def test_failed_materialize_cleans_up_without_following_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").touch()
    scratch = tmp_path / "scratch"
    real = wr.RecoveryFiles.write

    def write(files: wr.RecoveryFiles, relative: Path, data: bytes) -> None:
        if relative.name == "b":
            (scratch / "work" / "escape").symlink_to(outside)
            raise OSError("disk full")
        real(files, relative, data)

    monkeypatch.setattr(wr.RecoveryFiles, "write", write)
    with pytest.raises(OSError, match="disk full"):
        wr.materialize({"work/a": "x", "work/b": "y"}, scratch)
    assert not scratch.exists() and (outside / "keep").exists()


def test_failed_materialize_leaves_a_swapped_directory_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "scratch"

    def write(*_args: object, **_kwargs: object) -> None:
        scratch.rename(tmp_path / "moved")
        scratch.mkdir()
        (scratch / "keep").touch()
        raise OSError("disk full")

    monkeypatch.setattr(wr.RecoveryFiles, "write", write)
    with pytest.raises(OSError, match="disk full"):
        wr.materialize({"work/a": "x"}, scratch)
    assert (scratch / "keep").exists()
