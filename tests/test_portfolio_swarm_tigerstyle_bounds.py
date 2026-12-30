"""Explicit bounds and fail-closed guards of the portfolio supervisor and the research swarm."""

from __future__ import annotations

import json
import math
import os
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


@pytest.mark.parametrize(("before", "after"), [(0o600, 0o600), (0o400, 0o400), (0o644, 0o600)])
def test_replaced_files_are_never_widened(tmp_path: Path, before: int, after: int) -> None:
    state, job = tmp_path / "state.json", tmp_path / "job.json"
    for path in (state, job):
        path.write_text("old")
        path.chmod(before)
    pd.PortfolioSupervisor(WorkerRegistry(), ignore).save_state(state)
    rs.write_private(job, "new")
    assert job.read_text() == "new" and json.loads(state.read_bytes())["version"] == 1
    assert [stat.S_IMODE(p.stat().st_mode) for p in (state, job)] == [after, after]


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


def test_child_within_its_limits_is_reported_as_before() -> None:
    assert run_child("print('{\"promoted\": 1}')", episode_timeout_s=15.0)[:2] == ([True], [])
    assert run_child("import sys; sys.exit('broken')")[:2] == ([], ["broken"])


@pytest.mark.parametrize("value", [*BAD_NUMBERS, pd.MAX_TIMEOUT_S + 1])
def test_episode_timeout_is_validated(value: object) -> None:
    with pytest.raises(ValueError, match="episode_timeout_s"):
        pc.SubprocessDispatchRunner({}, ignore, episode_timeout_s=cast(float, value))


def test_an_unkillable_child_does_not_escape_the_reaper() -> None:
    class Stuck:
        killed = False

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float) -> int:
            raise subprocess.TimeoutExpired("stuck", timeout)

    child = Stuck()
    pc._terminate_and_reap(cast("subprocess.Popen[bytes]", child), timeout_s=0.01)
    assert child.killed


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
