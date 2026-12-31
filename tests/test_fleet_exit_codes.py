"""P2-BUG-08: a fleet that stops because something broke must not look like a success.

Every case goes through ``main()`` with a real ledger. Only the fault itself is injected.
"""

from __future__ import annotations

import ast
import json
import os
import signal
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster import fleet_runner
from swarmlab.cluster.fleet_board import FleetBoard
from swarmlab.cluster.fleet_runner import FleetRunner, FleetSummary
from swarmlab.contracts.board import BoardIntegrityError
from swarmlab.contracts.ledger_db import SnapshotLockTimeoutError
from swarmlab.harness.live_agent import LiveMicroVMAgent, LiveRunOutcome
from swarmlab.sandbox.scan import SCAN_TIMEOUT
from test_fleet_deferral import Trace, is_witness, is_worker
from test_fleet_deferral import async_runner as async_runner
from test_fleet_dvr_board import _board_config
from test_gateway_lease import StubChat, fake_pool, fleet_config
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers
from test_run1_staging import _fleet_args
from test_runner_takeover import _interrupt

ERRORS = "too many consecutive errors"
SECRET = "SECRET /srv/patch"
Main = Callable[[FleetRunner], tuple[int, dict[str, Any], str]]


@pytest.fixture
def run_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Main:
    def call(runner: FleetRunner) -> tuple[int, dict[str, Any], str]:
        monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=runner._config))
        monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
        capsys.readouterr()
        code = fleet_runner.main(_fleet_args(tmp_path))
        out, err = capsys.readouterr()
        assert SECRET not in out + err
        return code, json.loads(out) if out else {}, err

    return call


def make(
    tmp_path: Path, llm: Callable[[int], Any] = lambda i: StubChat(), **kw: Any
) -> FleetRunner:
    return FleetRunner(fleet_config(tmp_path, None, llm_factory=llm, **kw), pool=fake_pool())


def fail(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError(SECRET)


def stops(runner: FleetRunner) -> list[str]:
    """Every requested stop reason, in order."""
    seen: list[str] = []
    stop = runner.stop

    def traced(reason: str = "stopped", **kwargs: Any) -> None:
        seen.append(reason)
        stop(reason, **kwargs)

    runner.stop = traced
    return seen


def is_failure(result: tuple[int, dict[str, Any], str], reason: str) -> None:
    code, summary, err = result
    assert (code, summary["stop_reason"], err) == (1, reason, f"error: {reason}\n")


@pytest.mark.parametrize("daemon", [False, True])
def test_error_limit(tmp_path: Path, run_main: Main, daemon: bool) -> None:
    episodes = None if daemon else 5
    runner = make(tmp_path, fail, episodes=episodes, daemon=daemon, max_consecutive_errors=2)
    result = run_main(runner)
    is_failure(result, ERRORS)
    assert result[1] == runner.summary.to_dict()
    assert result[1]["errors"] == result[1]["episodes_finished"] == 2


def test_success_below_the_limit(tmp_path: Path, run_main: Main) -> None:
    def llm(index: int) -> Any:
        return fail() if index == 0 else StubChat()

    code, summary, err = run_main(make(tmp_path, llm, episodes=2, max_consecutive_errors=2))
    assert (code, summary["stop_reason"], err) == (0, "episodes complete", "")
    assert summary["errors"] == 1 and summary["episodes_finished"] == 2


@pytest.mark.parametrize("stronger", ["overrun", "replaced", "jail"])
def test_stronger_reasons_keep_their_rank(tmp_path: Path, run_main: Main, stronger: str) -> None:
    def llm(_: int) -> Any:
        if stronger == "overrun":
            assert runner.budget.reserve(0.1)
            runner.budget.settle(0.1, 0.9)
        elif stronger == "replaced":
            FleetRunner(runner._config, pool=fake_pool())._board_start()
        return fail()

    runner = make(tmp_path, llm, episodes=5, max_consecutive_errors=1)
    seen = stops(runner)
    if stronger == "jail":
        account = runner._account

        def then_jail(*args: Any, **kwargs: Any) -> None:
            account(*args, **kwargs)
            runner.stop(fleet_runner._JAIL_ERROR)

        runner._account = then_jail
    result = run_main(runner)
    assert seen[0] == ERRORS and runner.summary.errors == 1
    if stronger == "jail":
        assert result == (2, {}, f"error: {fleet_runner._JAIL_ERROR}\n")
    else:
        reason = "cluster budget overrun" if stronger == "overrun" else "runner replaced"
        is_failure(result, reason)


@pytest.mark.parametrize("end", ["cluster budget exhausted", f"signal {int(signal.SIGTERM)}"])
def test_ordinary_ends(tmp_path: Path, run_main: Main, end: str) -> None:
    def llm(_: int) -> Any:
        if end.startswith("signal"):
            os.kill(os.getpid(), signal.SIGTERM)
            assert runner._stop.wait(10)
        else:
            assert runner.budget.reserve(1.0)
            runner.budget.settle(1.0, 1.0)
        return StubChat()

    runner = make(tmp_path, llm, episodes=5)
    code, summary, err = run_main(runner)
    assert (code, summary["stop_reason"], err) == (0, end, "")
    assert summary["episodes_finished"] == 1


def test_backpressure_at_the_limit(tmp_path: Path, run_main: Main) -> None:
    llm = Mock(side_effect=SnapshotLockTimeoutError("busy"))
    code, summary, err = run_main(make(tmp_path, llm, episodes=3, max_consecutive_errors=1))
    assert (code, summary["stop_reason"], err) == (0, "episodes complete", "")
    assert summary["errors"] == 3 and summary["infra_error_reason"] == "snapshot_lock_timeout"


def test_source_check_timeouts(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timed_out(*_: Any) -> LiveRunOutcome:
        return LiveRunOutcome("screen_rejected", 1, 0.0, 0, 0, screen_reason=SCAN_TIMEOUT)

    monkeypatch.setattr(LiveMicroVMAgent, "run", timed_out)
    result = run_main(make(tmp_path, episodes=5, max_consecutive_errors=2))
    is_failure(result, "too many consecutive source check timeouts")
    assert result[1]["scan_timeouts"] == 2


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (BoardIntegrityError(SECRET), "board integrity failure"),
        (OSError(SECRET), "board unavailable: OSError"),
        (sqlite3.OperationalError(SECRET), "board unavailable: OperationalError"),
    ],
)
@pytest.mark.parametrize("older_timeout", [False, True])
def test_board_failure(
    tmp_path: Path,
    run_main: Main,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    reason: str,
    older_timeout: bool,
) -> None:
    """A lock timeout of an earlier episode must not excuse a broken board."""

    def llm(_: int) -> Any:
        monkeypatch.setattr(FleetBoard, "read_notes", Mock(side_effect=error))
        raise SnapshotLockTimeoutError("busy")

    if not older_timeout:
        monkeypatch.setattr(FleetBoard, "read_notes", Mock(side_effect=error))
    runner = make(tmp_path, llm, episodes=3, board=_board_config(tmp_path))
    is_failure(run_main(runner), reason)
    noted = "snapshot_lock_timeout" if older_timeout else None
    assert runner.summary.infrastructure_error == noted
    assert runner.summary.episodes_finished == int(older_timeout)


def test_locked_board_can_be_retried(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = _board_config(tmp_path)
    runner = make(tmp_path, board=board)
    board_open = runner._board_open

    def locked(*args: Any) -> None:
        assert runner._board is not None
        for store in (runner._board._board, runner._board._coord):
            store._conn.execute("PRAGMA busy_timeout=1")
        with closing(sqlite3.connect(board.db_path)) as other:
            other.execute("BEGIN IMMEDIATE")
            board_open(*args)

    monkeypatch.setattr(runner, "_board_open", locked)
    code, summary, err = run_main(runner)
    assert (code, err) == (0, "")
    assert summary["stop_reason"] == "board unavailable: OperationalError"
    assert summary["infra_error_reason"] == "snapshot_lock_timeout"


@pytest.mark.parametrize("busy_first", [False, True])
def test_the_first_cause_decides(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, busy_first: bool
) -> None:
    """The first reason stays, so only its own error may make it retryable."""
    runner = make(tmp_path)

    def loop(_: int) -> None:
        broken, busy = OSError(SECRET), SnapshotLockTimeoutError("busy")
        for error in (busy, broken) if busy_first else (broken, busy):
            runner.stop(f"board unavailable: {type(error).__name__}", error=error)

    monkeypatch.setattr(runner, "_worker_loop", loop)
    result = run_main(runner)
    if busy_first:
        code, summary, err = result
        assert (code, err) == (0, "")
        assert summary["stop_reason"] == "board unavailable: SnapshotLockTimeoutError"
    else:
        is_failure(result, "board unavailable: OSError")


@pytest.mark.parametrize("busy", [False, True])
def test_board_finalization(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    error = SnapshotLockTimeoutError("busy") if busy else OSError(SECRET)
    monkeypatch.setattr(FleetBoard, "close_episode", Mock(side_effect=error))
    result = run_main(make(tmp_path, board=_board_config(tmp_path)))
    if busy:
        code, summary, err = result
        assert (code, summary["stop_reason"]) == (0, "board finalization failed")
        assert err.endswith("; retry later\n") and err.count("\n") == 1
    else:
        is_failure(result, "board finalization failed")


def test_board_admission_failed(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = make(tmp_path, board=_board_config(tmp_path))
    admit = runner._admit

    def lost(*args: Any) -> bool:
        assert admit(*args)
        return fail()

    monkeypatch.setattr(runner, "_admit", lost)
    is_failure(run_main(runner), "board unavailable: admission failed")


@pytest.mark.parametrize("what", ["worker", "witness", "gateway"])
def test_release_failed(tmp_path: Path, run_main: Main, what: str) -> None:
    runner = Trace(tmp_path).runner(episodes=1)
    slots = runner.gateway_slots
    assert slots is not None
    if what == "gateway":
        slots.release = fail
    else:
        release, chosen = runner.pool.release, is_worker if what == "worker" else is_witness

        def broken(*args: Any, **kwargs: Any) -> None:
            release(*args, **kwargs)
            if chosen(*args, **kwargs):
                fail()

        runner.pool.release = broken
    is_failure(run_main(runner), f"{what} release failed")


def test_scout_worker_failed(tmp_path: Path, run_main: Main) -> None:
    runner = make(tmp_path, episodes=3, scout_episodes=1)
    runner._run_admitted = fail
    is_failure(run_main(runner), "scout worker failed")


def test_agent_submission_failed(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = threading.Thread.start

    def refuse(thread: threading.Thread) -> None:
        if thread.name.startswith("fleet-agent"):
            fail()
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    is_failure(run_main(make(tmp_path)), "agent submission failed")


@pytest.mark.parametrize(
    "reason", ["witness finalization failed", "witness reservation failed", "replay permit failed"]
)
def test_async_witness(async_runner: FleetRunner, run_main: Main, reason: str) -> None:
    if reason == "witness finalization failed":
        async_runner._finish = fail
    elif reason == "witness reservation failed":
        async_runner.pool.wait_for_lane = fail
    else:
        async_runner._capacity.acquire = fail
    is_failure(run_main(async_runner), reason)


def test_crashed_slot_still_raises(tmp_path: Path, run_main: Main) -> None:
    runner = make(tmp_path)
    runner._worker_loop = fail
    with pytest.raises(RuntimeError, match="SECRET"):
        run_main(runner)
    assert runner.summary.stop_reason == "worker slot-00: RuntimeError"


def test_failed_takeover_is_not_a_replacement(tmp_path: Path, run_main: Main) -> None:
    def broken() -> None:
        raise sqlite3.OperationalError("disk I/O error")

    runner = make(tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        _interrupt(patch, "fleet-budget", "before", broken)
        code, summary, err = run_main(runner)
    assert (code, summary) == (2, {}) and err.startswith("error: takeover not confirmed")


# Every stop() argument in the runner. The value says whether the CLI reports a failure.
# None: the caller chooses the reason, and that caller is listed as well.
STOPS: dict[str, bool | None] = {
    "'agent submission failed'": True,
    "'board finalization failed'": True,
    "'board integrity failure'": True,
    "'board integrity failure' if isinstance(exc, BoardIntegrityError) else RUNNER_REPLACED if "
    "isinstance(exc, RunnerReplacedError) else f'{_BOARD_UNAVAILABLE}{type(exc).__name__}'": True,
    "f'{_BOARD_UNAVAILABLE}admission failed'": True,
    "'gateway release failed'": True,
    "'replay permit failed'": True,
    "'scout worker failed'": True,
    "'too many consecutive errors'": True,
    "'too many consecutive source check timeouts'": True,
    "'witness finalization failed'": True,
    "'witness release failed'": True,
    "'witness reservation failed'": True,
    "'worker release failed'": True,
    # Ordinary ends, or reported by main() itself.
    "'budget exhausted before first call'": False,
    "RUNNER_REPLACED": False,
    "_JAIL_ERROR": False,
    "f'signal {signum}'": False,
    # Open: no capacity at the error limit.
    "'gateway slot busy'": False,
    "'gateway slot unavailable'": False,
    "'no independent witness daemon' if healthy_work else 'no healthy worker capacity'": False,
    "reason": None,
}


def test_every_stop_reason_is_classified() -> None:
    """A new stop reason fails here until someone decides whether it is a failure."""
    tree = ast.parse(Path(fleet_runner.__file__).read_text())
    found: dict[str, ast.expr] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("stop", "_stop_on_error", "_defer")
            and node.args
        ):
            found[ast.unparse(node.args[0])] = node.args[0]
    assert found.keys() == STOPS.keys()
    names = {
        "RUNNER_REPLACED": fleet_runner.RUNNER_REPLACED,
        "_JAIL_ERROR": fleet_runner._JAIL_ERROR,
        "_BOARD_UNAVAILABLE": fleet_runner._BOARD_UNAVAILABLE,
        "signum": 15,
        "exc": OSError(),
        "type": type,
    }
    listed: set[str] = set()
    for source, node in found.items():
        if source == "reason":
            continue
        # Of a conditional, the last branch and every literal one.
        parts = [node]
        while isinstance(parts[-1], ast.IfExp):
            last = parts.pop()
            assert isinstance(last, ast.IfExp)
            parts += [last.body, last.orelse]
        for part in parts:
            if isinstance(part, ast.Name) and part.id == "RUNNER_REPLACED":
                continue
            value = eval(compile(ast.Expression(part), "stop", "eval"), dict(names))
            assert FleetSummary(stop_reason=value).failed is STOPS[source], value
            if STOPS[source]:
                listed.add(value)
    assert {r for r in listed if not r.startswith(fleet_runner._BOARD_UNAVAILABLE)} == (
        fleet_runner._FAILURE_REASONS
    )


@pytest.mark.parametrize(
    "reason",
    [
        "",
        "stopped",
        "episodes complete",
        "episodes incomplete",
        "cluster budget exhausted",
        "snapshot_lock_timeout",
        "board unavailable",
        "worker slot-00: RuntimeError",
    ],
)
def test_no_loose_match(reason: str) -> None:
    assert not FleetSummary(stop_reason=reason).failed
