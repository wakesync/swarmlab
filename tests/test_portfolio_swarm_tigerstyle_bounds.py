"""Explicit bounds and fail-closed guards of the portfolio supervisor and the research swarm."""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster import _ops_bounded as ops
from swarmlab.cluster import portfolio_cli as pc
from swarmlab.cluster import portfolio_daemon as pd
from swarmlab.cluster import research_swarm as rs
from swarmlab.cluster.registry import MAX_METADATA_ENTRIES, MAX_TAGS, WorkerRegistry
from swarmlab.core.portfolio import HillSpec, PoolHeadroom
from swarmlab.harness.live_agent import BudgetMeter, ChatCompletion, LLMUsage
from test_research_scrape_tickets import Fake, ticket

URL = "http://127.0.0.1:18910"
HUGE = 10**400
BAD_NUMBERS: list[object] = [True, "1", 0, -1, math.nan, math.inf, -math.inf, HUGE]


def ignore(*_args: object) -> None:
    """A dispatcher or completion callback without effect."""


def hill(**fields: Any) -> pc.HillConfig:
    settings: dict[str, Any] = {"hill_id": "h", "problem_id": "p"}
    settings.update(fields)
    return pc.HillConfig(**settings)


def manifest_of(**fields: Any) -> pc.PortfolioManifest:
    return pc.PortfolioManifest(hills=(), **fields)


def worker_of(**fields: Any) -> pc.WorkerBootstrap:
    return pc.WorkerBootstrap("w", URL, **fields)


def text_of(size: int) -> str:
    return "a" * size


def one_long_arg(size: int) -> tuple[str, ...]:
    return ("a" * size,)


def many_args(size: int) -> tuple[str, ...]:
    return ("a",) * size


def many_tags(size: int) -> frozenset[str]:
    return frozenset(map(str, range(size)))


def many_pairs(size: int) -> tuple[tuple[str, str], ...]:
    return tuple((str(index), "v") for index in range(size))


def write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value))
    return path


def make_app(
    manifest: pc.PortfolioManifest | None = None, **options: Any
) -> tuple[pc.PortfolioDaemonApp, WorkerRegistry]:
    registry = WorkerRegistry()
    settings: dict[str, Any] = {"dispatcher": pc.DryRunDispatchRunner()}
    settings.update(options)
    app = pc.PortfolioDaemonApp(
        manifest or pc.PortfolioManifest(hills=(pc.HillConfig("h1", "p1", max_slots=1),)),
        registry=registry,
        health_poller=pd.WorkerHealthPoller(registry, probe=lambda _w: {"ok": True}),
        headroom_probe=lambda: PoolHeadroom(4, 4),
        **settings,
    )
    return app, registry


# -- manifest and configuration -----------------------------------------------------


@pytest.mark.parametrize("value", BAD_NUMBERS)
@pytest.mark.parametrize(
    "name", ["worker_ttl_s", "poll_interval_s", "tick_interval_s", "witness_admission_timeout_s"]
)
def test_manifest_seconds_are_finite_positive_and_capped(name: str, value: object) -> None:
    fields = cast(dict[str, Any], {name: value})
    with pytest.raises(ValueError, match=name):
        pc.PortfolioManifest(hills=(), **fields)
    fields[name] = pd.MAX_TIMEOUT_S * 1.01
    with pytest.raises(ValueError, match="<= 86400"):
        pc.PortfolioManifest(hills=(), **fields)
    fields[name] = int(pd.MAX_TIMEOUT_S)
    assert math.isclose(getattr(pc.PortfolioManifest(hills=(), **fields), name), 86400.0)


@pytest.mark.parametrize("value", [*BAD_NUMBERS, pc.MAX_BUDGET_USD + 1])
def test_hill_budget_is_finite_positive_and_capped(value: object) -> None:
    with pytest.raises(ValueError, match="max_budget_usd"):
        pc.HillConfig("h", "p", max_budget_usd=cast(float, value))


@pytest.mark.parametrize(
    ("build", "name", "limit"),
    [
        (hill, "max_slots", pd.MAX_WIRE_SLOTS),
        (hill, "stall_pause_threshold", pd.MAX_WIRE_INT),
        (worker_of, "max_slots", pd.MAX_WIRE_SLOTS),
        (manifest_of, "safety_margin", pd.MAX_WIRE_SLOTS),
        (manifest_of, "witness_admission_limit", pc.MAX_WITNESS_ADMISSION_LIMIT),
    ],
)
def test_counts_accept_the_limit_and_refuse_one_more(
    build: Callable[..., object], name: str, limit: int
) -> None:
    build(**{name: limit})
    with pytest.raises(ValueError, match="must be <="):
        build(**{name: limit + 1})
    with pytest.raises(ValueError, match="integer"):
        build(**{name: True})


@pytest.mark.parametrize(
    ("build", "name", "sized", "limit"),
    [
        (hill, "hill_id", text_of, pd.MAX_NAME_CHARS),
        (hill, "ledger_dir", text_of, pc.MAX_PATH_CHARS),
        (hill, "extra_args", one_long_arg, pc.MAX_TEXT_CHARS),
        (hill, "extra_args", many_args, pc.MAX_EXTRA_ARGS),
        (hill, "required_tags", many_tags, MAX_TAGS),
        (worker_of, "metadata", many_pairs, MAX_METADATA_ENTRIES),
    ],
)
def test_names_and_lists_accept_the_limit_and_refuse_one_more(
    build: Callable[..., object], name: str, sized: Callable[[int], object], limit: int
) -> None:
    build(**{name: sized(limit)})
    with pytest.raises(ValueError, match="at most"):
        build(**{name: sized(limit + 1)})


def test_metadata_pairs_are_counted_before_they_are_read() -> None:
    with pytest.raises(ValueError, match="at most 256"):
        worker_of(metadata=(0,) * (MAX_METADATA_ENTRIES + 1))


def test_manifest_counts_hills_before_parsing_them(tmp_path: Path) -> None:
    path = write(tmp_path / "m.json", {"hills": [0] * (pd.MAX_HILLS + 1)})
    with pytest.raises(ValueError, match="at most 4096"):
        pc.load_manifest(path)


@pytest.mark.parametrize("raw", ["[" * 40 + "]" * 40, "1e999", '{"a":1,"a":2}', "NaN", "\ud800"])
def test_manifest_and_state_refuse_hostile_json(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "m.json"
    path.write_bytes(f'{{"hills": [], "x": {raw}}}'.encode("utf-8", "surrogatepass"))
    with pytest.raises(ValueError, match="malformed manifest"):
        pc.load_manifest(path)
    with pytest.raises(ValueError, match="malformed state"):
        make_app(state_path=path)


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--tick-s", "nan"),
        ("--poll-s", "inf"),
        ("--worker-ttl-s", "86401"),
        ("--drain-timeout-s", "1e300"),
        ("--drain-timeout-s", "0"),
        ("--witness-admission-timeout-s", "-1"),
        ("--witness-admission-limit", "1000000"),
        ("--max-ticks", "0"),
        ("--max-ticks", str(1 << 60)),
        ("--control-port", "65536"),
    ],
)
def test_cli_refuses_bad_numbers_with_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    path = write(tmp_path / "m.json", {"hills": []})
    assert pc.main(["--manifest", str(path), "--once", "--dry-run", flag, value]) == 2
    assert capsys.readouterr().err.startswith("error: ")


# -- supervisor state ---------------------------------------------------------------


def test_supervisor_refuses_hills_it_could_not_release() -> None:
    supervisor = pd.PortfolioSupervisor(WorkerRegistry(), ignore)
    long = HillSpec("h" * (pd.MAX_NAME_CHARS + 1), "p", "cpu")
    big = HillSpec("h", "p", "cpu", max_slots=pd.MAX_WIRE_INT + 1)
    for spec in (long, big):
        with pytest.raises(ValueError):
            supervisor.register_hill(spec)
        with pytest.raises(ValueError):
            supervisor.reconcile_hills([spec])
    assert supervisor.list_hills() == []


def test_load_state_refuses_a_huge_counter(tmp_path: Path) -> None:
    supervisor = pd.PortfolioSupervisor(WorkerRegistry(), ignore)
    supervisor.register_hill(HillSpec("h", "p", "cpu"))
    path = supervisor.save_state(tmp_path / "state.json")
    state = json.loads(path.read_bytes())
    state["hills"][0]["infra_error_count"] = 1 << 60
    write(path, state)
    with pytest.raises(ValueError, match="infra_error_count"):
        supervisor.load_state(path, replace=True)


def test_counters_stop_at_the_largest_value_that_loads(tmp_path: Path) -> None:
    top = pd.MAX_WIRE_INT
    counters = {
        "consecutive_stalls": top - 1,
        "consecutive_infra_errors": top - 1,
        "infra_error_count": top - 1,
        "backpressure_count": top - 1,
        "backpressure_streak": top - 1,
    }
    supervisor = pd.PortfolioSupervisor(WorkerRegistry(), ignore)
    for name in ("stall", "error", "busy"):
        supervisor.register_hill(HillSpec(name, "p", "cpu", **cast(dict[str, Any], counters)))
    for _ in range(2):
        supervisor.record_episode_outcome("stall", improved=False)
        supervisor.record_episode_outcome("error", improved=False, errored=True)
        supervisor.record_episode_outcome("busy", improved=False, backpressure=True)
    assert supervisor.get_hill("stall").consecutive_stalls == top
    error, busy = supervisor.get_hill("error"), supervisor.get_hill("busy")
    assert (error.consecutive_infra_errors, error.infra_error_count) == (top, top)
    assert (busy.backpressure_count, busy.backpressure_streak) == (top, top)
    path = supervisor.save_state(tmp_path / "state.json")
    restored = pd.PortfolioSupervisor(WorkerRegistry(), ignore)
    assert restored.load_state(path) == 3
    assert restored.list_hills() == supervisor.list_hills()


@pytest.mark.parametrize(
    ("before", "after"),
    [(0o600, 0o600), (0o400, 0o400), (0o644, 0o600), (0o000, 0o000), (0o044, 0o000)],
)
def test_replaced_files_are_never_widened(tmp_path: Path, before: int, after: int) -> None:
    state, job = tmp_path / "state.json", tmp_path / "job.json"
    for path in (state, job):
        path.write_text("old")
        path.chmod(before)
    pd.PortfolioSupervisor(WorkerRegistry(), ignore).save_state(state)
    rs.write_private(job, "new")
    assert [stat.S_IMODE(p.stat().st_mode) for p in (state, job)] == [after, after]
    for path in (state, job):
        path.chmod(0o600)
    assert job.read_text() == "new" and json.loads(state.read_bytes())["version"] == 1


def test_worker_changes_cannot_outgrow_the_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pc, "MAX_REGISTER_STATE_BYTES", 600)
    monkeypatch.setattr(pc, "MAX_DRAIN_STATE_BYTES", 900)
    path = tmp_path / "state.json"
    app, registry = make_app(state_path=path)
    with app:
        app.control_register_worker({"worker_id": "w1", "url": URL})
        with pytest.raises(pc.ControlConflictError, match="600 bytes"):
            app.control_register_worker(
                {"worker_id": "w2", "url": URL, "metadata": {"note": "x" * 600}}
            )
        assert registry.get("w2") is None
        # A drain stops work, so it still fits where a registration does not.
        app.control_drain_worker({"worker_id": "w1", "reason": "r" * 500})
        with pytest.raises(pc.ControlConflictError, match="900 bytes"):
            app.control_drain_worker({"worker_id": "w1", "reason": "r" * 1000})
        worker = registry.get("w1")
        assert worker is not None and worker.metadata["drain_reason"] == "r" * 500
        # Whatever shrinks the state is always accepted.
        monkeypatch.setattr(pc, "MAX_DRAIN_STATE_BYTES", 1)
        app.control_drain_worker({"worker_id": "w1", "draining": False})
        app.control_deregister_worker({"worker_id": "w1"})
    assert json.loads(path.read_bytes())["worker_mutations"]["registered"] == []


class Reserving(pc.DispatchExecutor):
    """Leaves every dispatched slot reserved."""

    def dispatch(self, hill_id: str, worker_id: str, url: str) -> None:
        del hill_id, worker_id, url


def state_bytes(app: pc.PortfolioDaemonApp) -> int:
    return len(json.dumps(app.supervisor._state_locked(diagnostics=False)))


def crowded_app(
    path: Path, target: int, *workers: pc.WorkerBootstrap
) -> tuple[pc.PortfolioDaemonApp, WorkerRegistry]:
    """An app whose hills and reservations alone fill the state file to about ``target``."""
    problem = "p" * pd.MAX_NAME_CHARS
    hills = tuple(pc.HillConfig(f"h{i}", problem, max_slots=1) for i in range(4))
    app, registry = make_app(
        pc.PortfolioManifest(hills=hills, workers=workers),
        state_path=path,
        dispatcher=Reserving(),
    )
    app.control_register_worker({"worker_id": "w1", "url": URL, "max_slots": 4})
    app.run_tick(force_poll=True)
    assert len(app.supervisor.active_reservations()) == 4
    start = state_bytes(app)
    app.supervisor.register_hill(HillSpec("x0000", problem, "cpu", paused=True))
    row = state_bytes(app) - start
    for index in range(1, (target - start) // row):
        app.supervisor.register_hill(HillSpec(f"x{index:04}", problem, "cpu", paused=True))
    assert target - 3000 < state_bytes(app) <= target
    return app, registry


def test_register_counts_hills_and_reservations(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    app, registry = crowded_app(path, pc.MAX_REGISTER_TOTAL_BYTES - 10_000)
    big = {"worker_id": "w2", "url": URL, "metadata": {"note": "x" * 60_000}}
    with app:
        with pytest.raises(pc.ControlConflictError, match="no room"):
            app.control_register_worker(big)
        assert registry.get("w2") is None
        # The same worker again adds nothing, and a small one still fits.
        app.control_register_worker({"worker_id": "w1", "url": URL, "max_slots": 4})
        app.control_register_worker({"worker_id": "w3", "url": URL})
        app._persist_state_if_needed(force=True)
        saved = json.loads(path.read_bytes())
        assert [w["worker_id"] for w in saved["worker_mutations"]["registered"]] == ["w1", "w3"]
        assert len(saved["reservations"]) == 4


def test_registering_a_deregistered_manifest_worker_frees_its_marker(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    name, other = "m" * pd.MAX_NAME_CHARS, "n" * pd.MAX_NAME_CHARS
    cap = pc.MAX_REGISTER_TOTAL_BYTES
    app, registry = crowded_app(path, cap - 10_000, pc.WorkerBootstrap(name, URL))
    with app:
        app.control_deregister_worker({"worker_id": name})
        w1 = {"worker_id": "w1", "url": URL, "max_slots": 4}
        app.control_register_worker({**w1, "metadata": {"note": ""}})
        used = state_bytes(app) + len(json.dumps(app._worker_mutations_extra()))
        # Too little room for another long name, unless an old one goes away.
        app.control_register_worker({**w1, "metadata": {"note": "x" * (cap - used - 600)}})
        with pytest.raises(pc.ControlConflictError, match="no room"):
            # This one is just as large, but the marker of the first one stays.
            app.control_register_worker({"worker_id": other, "url": URL})
        app.control_register_worker({"worker_id": name, "url": URL})
        assert registry.get(name) is not None and registry.get(other) is None
        app._persist_state_if_needed(force=True)
    saved = json.loads(path.read_bytes())["worker_mutations"]
    assert saved["deregistered"] == []
    assert [w["worker_id"] for w in saved["registered"]] == [name, "w1"]


def test_drain_counts_hills_and_reservations(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    app, registry = crowded_app(path, pc.MAX_DRAIN_TOTAL_BYTES - 3000)
    with app:
        # Past the limit for registrations, a drain still fits.
        with pytest.raises(pc.ControlConflictError, match="no room"):
            app.control_register_worker({"worker_id": "w2", "url": URL})
        with pytest.raises(pc.ControlConflictError, match="no room"):
            # Each of these characters takes six bytes.
            app.control_drain_worker({"worker_id": "w1", "reason": "\u00e9" * 4000})
        worker = registry.get("w1")
        assert worker is not None and not worker.draining
        app.control_drain_worker({"worker_id": "w1", "reason": "r"})
        app._persist_state_if_needed(force=True)
    assert path.stat().st_size <= pd.MAX_STATE_BYTES
    assert json.loads(path.read_bytes())["worker_mutations"]["drained"] == {"w1": "r"}


def test_full_state_refuses_a_change_over_http(tmp_path: Path) -> None:
    app, registry = crowded_app(tmp_path / "state.json", pc.MAX_REGISTER_TOTAL_BYTES)
    with app, pc.PortfolioControlServer(app) as server:
        body = json.dumps({"worker_id": "w2", "url": URL, "metadata": {"n": "x" * 9000}})
        request = (
            f"POST /v1/workers/register HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n"
            f"Content-Type: application/json\r\n\r\n{body}"
        )
        with socket.create_connection((server.host, server.port), timeout=10.0) as sock:
            sock.sendall(request.encode())
            assert sock.recv(100).split(b" ")[1] == b"409"
        assert registry.get("w2") is None


def test_an_admitted_change_is_charged_before_the_next_save() -> None:
    supervisor = pd.PortfolioSupervisor(WorkerRegistry(), ignore)
    before = supervisor._room_locked([])
    extra = {"note": "x" * (3 * 1024 * 1024)}
    assert supervisor.admit_extra(extra, previous={}, max_bytes=pd.MAX_STATE_BYTES)
    assert supervisor._room_locked([]) < before
    too_big = {"note": "x" * pd.MAX_STATE_BYTES}
    assert not supervisor.admit_extra(too_big, previous=extra, max_bytes=pd.MAX_STATE_BYTES)
    # The same size cannot be saved either, but a smaller one is always progress.
    assert not supervisor.admit_extra(too_big, previous=too_big, max_bytes=pd.MAX_STATE_BYTES)
    worse = {"note": "x" * (pd.MAX_STATE_BYTES + 1)}
    assert supervisor.admit_extra(too_big, previous=worse, max_bytes=1)


def test_dry_run_keeps_only_the_newest_records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc, "MAX_DRY_RUN_RECORDS", 3)
    runner = pc.DryRunDispatchRunner()
    for index in range(5):
        runner.dispatch(f"h{index}", "w", URL)
    assert [r.hill_id for r in runner.records] == ["h2", "h3", "h4"]
    runner.begin_tick()
    runner.dispatch("h5", "w", URL)
    runner.bind_tick_slots([pd.DispatchedSlot("h5", "w", URL, 7, "d-1-1")])
    assert runner.records[-1].dispatch_id == "d-1-1"
    runner.begin_tick()
    assert len(runner.records) == 3


# -- episode subprocesses -----------------------------------------------------------


def run_child(code: str, **options: Any) -> tuple[list[bool], list[str], float]:
    done: list[bool] = []
    errors: list[str] = []
    runner = pc.SubprocessDispatchRunner(
        {"h": pc.HillConfig("h", "p")},
        lambda _h, improved, _w, _e, _d: done.append(improved),
        on_error=lambda _h, _w, _e, _d, text: errors.append(text),
        command_template=(sys.executable, "-c", code),
        **options,
    )
    started = time.monotonic()
    try:
        runner.dispatch("h", "w", URL)
        assert runner.wait_all(timeout_s=20.0)
    finally:
        runner.shutdown()
    return done, errors, time.monotonic() - started


def test_child_past_its_deadline_is_stopped_and_never_counts_as_improved() -> None:
    # It prints a success marker and exits 0 on SIGTERM. The limit must still win.
    code = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "print('{\"improved\": true}', flush=True)\n"
        "time.sleep(60)"
    )
    done, errors, elapsed = run_child(code, episode_timeout_s=1.5)
    assert done == [] and errors == ["episode_timeout"] and elapsed < 15


def test_child_that_floods_its_output_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc, "MAX_CHILD_OUTPUT_BYTES", 1000)
    monkeypatch.setattr(pc, "CHILD_POLL_S", 0.05)
    code = "import sys, time; sys.stderr.write('x' * 5000); sys.stderr.flush(); time.sleep(60)"
    done, errors, elapsed = run_child(code)
    assert done == [] and len(errors) == 1 and elapsed < 15
    assert errors[0].startswith("xxx") and errors[0].endswith("\nepisode_output_limit")


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_child_that_floods_and_exits_at_once_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch, stream: str
) -> None:
    monkeypatch.setattr(pc, "MAX_CHILD_OUTPUT_BYTES", 1000)
    code = (
        f"import sys; sys.{stream}.write('x' * 5000 + chr(10)); sys.{stream}.flush()\n"
        "print('{\"improved\": true}')"
    )
    assert run_child(code)[:2] == ([], ["episode_output_limit"])


def test_output_written_while_the_group_is_stopped_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "MAX_CHILD_OUTPUT_BYTES", 1000)
    real = pc._signal_group

    def flood_then_signal(proc: subprocess.Popen[bytes], sig: signal.Signals) -> None:
        # Stands in for a descendant that writes after the size check at the exit.
        if sig == signal.SIGKILL:
            (handle,) = runner._active
            os.write(handle.stderr_file.fileno(), b"x" * 5000)
        real(proc, sig)

    monkeypatch.setattr(pc, "_signal_group", flood_then_signal)
    done: list[bool] = []
    errors: list[str] = []
    runner = pc.SubprocessDispatchRunner(
        {"h": pc.HillConfig("h", "p")},
        lambda _h, improved, _w, _e, _d: done.append(improved),
        on_error=lambda _h, _w, _e, _d, text: errors.append(text),
        command_template=(sys.executable, "-c", "print('{\"improved\": true}')"),
    )
    try:
        runner.dispatch("h", "w", URL)
        assert runner.wait_all(timeout_s=20.0)
    finally:
        runner.shutdown()
    assert (done, errors) == ([], ["episode_output_limit"])


@pytest.mark.parametrize("reason", ["timeout", "output", "output_after_exit", "exit", "shutdown"])
def test_stopping_a_child_also_stops_its_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    monkeypatch.setattr(pc, "MAX_CHILD_OUTPUT_BYTES", 1000)
    monkeypatch.setattr(pc, "CHILD_POLL_S", 0.05)
    pid_file = tmp_path / "pid"
    # It holds stdout and stderr open, and only SIGKILL stops it.
    grandchild = (
        "import os, pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1] + '.tmp').write_text(str(os.getpid()))\n"
        "os.rename(sys.argv[1] + '.tmp', sys.argv[1])\n"
        "time.sleep(60)"
    )
    child = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {grandchild!r}, sys.argv[1]])\n"
        "while not os.path.exists(sys.argv[1]): time.sleep(0.01)\n"
        "if sys.argv[2].startswith('output'): print('x' * 5000, flush=True)\n"
        "if sys.argv[2] == 'exit': print('{\"improved\": true}', flush=True)\n"
        "if not sys.argv[2].endswith('exit'): time.sleep(60)"
    )
    done: list[bool] = []
    errors: list[str] = []
    runner = pc.SubprocessDispatchRunner(
        {"h": pc.HillConfig("h", "p")},
        lambda _h, improved, _w, _e, _d: done.append(improved),
        on_error=lambda _h, _w, _e, _d, text: errors.append(text),
        command_template=(sys.executable, "-c", child, str(pid_file), reason),
        episode_timeout_s=5.0 if reason == "timeout" else 60.0,
    )
    try:
        runner.dispatch("h", "w", URL)
        deadline = time.monotonic() + 20
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if reason == "shutdown":
            assert len(runner.shutdown()) == 1
        assert runner.wait_all(timeout_s=20.0)
    finally:
        runner.shutdown()
    pid = int(pid_file.read_text())
    try:
        with pytest.raises(ProcessLookupError):
            # SIGKILL was sent. Leave init some time to reap the orphan.
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                os.kill(pid, 0)
                time.sleep(0.01)
    except BaseException:
        os.kill(pid, signal.SIGKILL)
        raise
    limit = "episode_timeout" if reason == "timeout" else "episode_output_limit"
    assert errors == ([] if reason in ("exit", "shutdown") else [limit])
    # A normal exit keeps its own result.
    assert done == ([True] if reason == "exit" else [])


def test_child_within_its_limits_is_reported_as_before() -> None:
    assert run_child("print('{\"promoted\": 1}')", episode_timeout_s=15.0)[:2] == ([True], [])
    assert run_child("import sys; sys.exit('broken')")[:2] == ([], ["broken"])


@pytest.mark.parametrize("value", [*BAD_NUMBERS, pd.MAX_TIMEOUT_S + 1])
def test_episode_timeout_is_validated(value: object) -> None:
    with pytest.raises(ValueError, match="episode_timeout_s"):
        pc.SubprocessDispatchRunner({}, ignore, episode_timeout_s=cast(float, value))


class Stuck:
    """A child in an uninterruptible kernel call: it survives SIGKILL. It has no real pid."""

    killed = False

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float) -> int:
        raise subprocess.TimeoutExpired("stuck", timeout)


def test_terminate_and_reap_gives_up_on_a_child_that_survives_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It must send SIGKILL and then return, although the child is still there."""
    monkeypatch.setattr(pc, "CHILD_KILL_WAIT_S", 0.01)
    child = Stuck()
    pc._terminate_and_reap(cast("subprocess.Popen[bytes]", child), timeout_s=0.01)
    assert child.killed


def test_shutdown_frees_the_reaper_of_a_child_that_survives_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "CHILD_KILL_WAIT_S", 0.01)
    child = Stuck()

    def spawn(*_args: object, **_options: object) -> Stuck:
        return child

    runner = pc.SubprocessDispatchRunner(
        {"h": pc.HillConfig("h", "p")}, ignore, command_template=("x",)
    )
    with monkeypatch.context() as patched:
        patched.setattr(pc.subprocess, "Popen", spawn)
        runner.dispatch("h", "w", URL)
    (handle,) = runner._active
    assert len(runner.shutdown(timeout_s=0.01)) == 1
    # The episode may run for a day, but its reaper must not.
    assert handle.done.wait(pc.CHILD_POLL_S)
    assert child.killed and runner.in_flight_count() == 0
    assert handle.stdout_file.closed and handle.stderr_file.closed


def test_shutdown_kills_children_that_ignore_sigterm(tmp_path: Path) -> None:
    code = (
        "import pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "time.sleep(60)"
    )
    names = iter(["a", "b"])
    runner = pc.SubprocessDispatchRunner(
        {"h": pc.HillConfig("h", "p")},
        ignore,
        command_builder=lambda _h, _w, _u: (
            sys.executable,
            "-c",
            code,
            str(tmp_path / next(names)),
        ),
    )
    runner.dispatch("h", "w", URL)
    runner.dispatch("h", "w", URL)
    deadline = time.monotonic() + 15
    while len(list(tmp_path.iterdir())) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(list(tmp_path.iterdir())) == 2
    assert len(runner.shutdown(timeout_s=0.2)) == 2
    assert runner.wait_all(timeout_s=5.0)


@pytest.mark.parametrize(
    "line",
    [
        b'{"improved": false, "improved": true}',
        b'{"improved": true, "x": 1e999}',
        b'{"improved": true, "x": ' + b"[" * 40 + b"]" * 40 + b"}",
    ],
)
def test_ambiguous_episode_summary_is_not_an_improvement(line: bytes) -> None:
    assert not pc.parse_episode_improved(0, line)
    assert pc.parse_episode_improved(0, b'{"improved": true}')


def test_command_length_is_bounded() -> None:
    runner = pc.SubprocessDispatchRunner(
        {"h": pc.HillConfig("h", "p")},
        ignore,
        command_builder=lambda _h, _w, _u: ["x"] * (pc.MAX_ARGV_ITEMS + 1),
    )
    with pytest.raises(ValueError, match="at most"):
        runner.dispatch("h", "w", URL)
    assert runner.in_flight_count() == 0


# -- control server -----------------------------------------------------------------


def test_control_server_cuts_a_request_that_trickles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc, "CONTROL_REQUEST_TIMEOUT_S", 0.5)
    app, _ = make_app(control_port=0)
    with app:
        server = app.control_server
        assert server is not None
        with socket.create_connection((server.host, server.port), timeout=5.0) as sock:
            sock.sendall(b"GET /v1/health HTTP/1.1\r\n")
            started = time.monotonic()
            cut = False
            # Each byte restarts the socket timeout of the handler.
            while not cut and time.monotonic() - started < 5:
                try:
                    sock.sendall(b"X")
                    sock.settimeout(0.05)
                    cut = sock.recv(1) == b""
                except TimeoutError:
                    continue
                except OSError:
                    cut = True
            assert cut


def test_control_server_that_cannot_start_can_be_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _ = make_app()
    server = pc.PortfolioControlServer(app)
    real = threading.Thread.start

    def fail(thread: threading.Thread) -> None:
        if thread.name == "swarmlab-portfolio-control":
            raise RuntimeError("no threads")
        real(thread)

    closed: list[bool] = []
    real_close = pc.BoundedThreadingHTTPServer.server_close

    def close(httpd: pc.BoundedThreadingHTTPServer) -> None:
        closed.append(True)
        real_close(httpd)

    monkeypatch.setattr(threading.Thread, "start", fail)
    monkeypatch.setattr(pc.BoundedThreadingHTTPServer, "server_close", close)
    with pytest.raises(RuntimeError, match="no threads"):
        server.start()
    # Counting descriptors would not do: garbage collection also closes the socket.
    assert closed == [True]
    stopper = threading.Thread(target=server.stop, daemon=True)
    stopper.start()
    stopper.join(5.0)
    assert not stopper.is_alive()
    app.close()


# -- research jobs ------------------------------------------------------------------


class Scripted(Fake):
    """Replies with fixed text instead of a valid finding."""

    reply = ""

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        assert budget is not None and budget.reserve(0.25)
        budget.settle(0.25, 0.25)
        usage = LLMUsage(1, 1, 2, 0.25, "pricing")
        return ChatCompletion(self.reply, (), usage, "stop", 0, "scripted")


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ('{"summary": NaN}', "non_finite_number"),
        ('{"summary": "s", "x": 1e999}', "reply_limits"),
        ('{"summary": "s", "x": ' + "[" * 40 + "]" * 40 + "}", "reply_limits"),
        pytest.param("[" * 200_000, "reply_limits", id="recursion"),
        ('{"summary": "s", "urls": [' + "0," * rs.MAX_REPLY_NODES + "0]}", "reply_limits"),
        (" " * (rs.MAX_REPLY_CHARS + 1), "reply_too_large"),
    ],
)
def test_model_replies_are_bounded(tmp_path: Path, reply: str, error: str) -> None:
    fake = Scripted(tmp_path)
    fake.reply = reply
    assert fake.run(ticket()).error == error


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"max_budget_usd": rs.MAX_JOB_BUDGET_USD * 2}, "budget_limit"),
        ({"max_agents": rs.MAX_JOB_AGENTS + 1}, "agent_limit"),
    ],
)
def test_ticket_ceilings_stop_the_job_before_any_request(
    tmp_path: Path, change: dict[str, object], error: str
) -> None:
    fake = Fake(tmp_path)
    assert fake.run(ticket(False, **change)).error == error
    assert fake.requests == [] and fake.calls == []


def test_job_deadline_stops_before_the_next_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rs, "MAX_JOB_S", 0.0)
    fake = Fake(tmp_path)
    assert fake.run(ticket()).error == "job_deadline"
    assert fake.requests == [] and fake.calls == []


def test_job_deadline_with_a_queued_link_ends_the_job(tmp_path: Path) -> None:
    class Late(Fake):
        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
        ) -> ChatCompletion:
            answer = super().complete(messages, tools=tools, budget=budget)
            job.deadline = 0.0
            return answer

    fake = Late(tmp_path)
    fake.links = ["https://example.org/next"]
    request = ticket(allowed_domains=("example.org",))
    rs.private_directory(fake.root, parents=True)
    job = rs._Job(request, fake.root, fake, None)
    raised: list[BaseException] = []

    def run() -> None:
        try:
            job.execute(lambda _host, _port: ("93.184.216.34",), fake)
        except BaseException as exc:
            raised.append(exc)

    # In a thread, so that a queue that never empties fails the test instead of hanging it.
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(20.0)
    assert not thread.is_alive()
    assert [str(exc) for exc in raised] == ["job_deadline"]
    assert fake.requests == ["https://example.org/catalog"] and job.skipped == {}


def test_overlong_link_is_skipped(tmp_path: Path) -> None:
    fake = Fake(tmp_path)
    fake.links = ["https://example.org/" + "a" * rs.MAX_URL_CHARS]
    receipt = fake.run(ticket(allowed_domains=("example.org",)))
    assert receipt.passed and receipt.fetches == 1
    assert [link.reason for link in receipt.skipped_links] == ["url_too_long"]


@pytest.mark.parametrize(
    ("target", "error"), [("fetch_log.jsonl", "log_mismatch"), ("blobs", "blob_mismatch")]
)
def test_evidence_behind_a_symlink_is_refused(tmp_path: Path, target: str, error: str) -> None:
    class Swapped(Fake):
        def analyze(self, receipt_id: str) -> dict[str, object]:
            path = self.root / target
            path = next(path.iterdir()) if path.is_dir() else path
            # The bytes stay the same, so only the symlink itself can be refused.
            path.symlink_to(path.rename(tmp_path / "moved"))
            return super().analyze(receipt_id)

    assert Swapped(tmp_path).run(ticket()).error == error


def test_nested_escapes_end_and_fail_closed() -> None:
    raw = "\\u005c" + "u005c" * 5000 + "n"
    started = time.monotonic()
    assert rs._echoed(raw, "synthetic-key")
    assert time.monotonic() - started < 5
    assert not rs._echoed("plain \\n text", "synthetic-key")


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_failed_private_write_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    path = tmp_path / "receipt.json"
    rs.write_private(path, "old")

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ops.os, step, interrupt)
    with pytest.raises(KeyboardInterrupt):
        rs.write_private(path, "new")
    assert path.read_text() == "old" and list(tmp_path.iterdir()) == [path]


def test_private_writes_are_bounded_and_need_a_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rs, "MAX_FILE_BYTES", 4)
    path = tmp_path / "log"
    with pytest.raises(OSError, match="too large"):
        rs.write_private(path, "abcde", append=True)
    assert not path.exists()
    rs.write_private(path, "ab", append=True)
    rs.write_private(path, "cd", append=True)
    with pytest.raises(OSError, match="too large"):
        rs.write_private(path, "e", append=True)
    with pytest.raises(ValueError, match="maximum size"):
        rs.write_private(path, "abcde")
    assert path.read_text() == "abcd"
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        for append in (False, True):
            with pytest.raises((OSError, ValueError), match="regular file"):
                rs.write_private(fifo, "x", append=append)
    finally:
        os.close(reader)
    with pytest.raises(FileNotFoundError):
        rs.write_private(tmp_path / "absent" / "f", "x")
    assert not (tmp_path / "absent").exists()


def test_private_directory_depth_is_bounded(tmp_path: Path) -> None:
    with pytest.raises(rs.JobError, match="path_too_deep"):
        rs.private_directory(tmp_path.joinpath(*["d"] * rs.MAX_PATH_PARTS), parents=True)
    assert list(tmp_path.iterdir()) == []
