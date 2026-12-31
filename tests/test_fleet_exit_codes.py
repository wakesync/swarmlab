"""P2-BUG-08: a fleet that stops because something broke must not look like a success.

Every case goes through ``main()`` with a real ledger. Only the fault itself is injected.
"""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from swarmlab.cluster import fleet_runner
from swarmlab.cluster.board import BoardStore
from swarmlab.cluster.coordinator import CoordinatorStateStore
from swarmlab.cluster.fleet_board import FleetBoard
from swarmlab.cluster.fleet_runner import FleetRunner, FleetSummary, NodePool
from swarmlab.cluster.portfolio_cli import _Backpressure, parse_episode_infra_error
from swarmlab.contracts.board import BoardIntegrityError
from swarmlab.contracts.ledger_db import (
    LedgerUnavailableError,
    SnapshotLockTimeoutError,
    _translate,
)
from swarmlab.harness.live_agent import LiveMicroVMAgent, LiveRunOutcome
from swarmlab.sandbox.scan import SCAN_TIMEOUT
from test_fleet_deferral import RoomyWorker, Trace, is_witness, is_worker
from test_fleet_deferral import async_runner as async_runner
from test_fleet_dvr_board import _board_config
from test_gateway_lease import StubChat, fake_pool, fleet_config
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers
from test_portfolio_cli import assert_pauses, replay_fleet
from test_run1_staging import _fleet_args
from test_runner_takeover import _interrupt

ERRORS = "too many consecutive errors"
SECRET = "SECRET /srv/patch"
Main = Callable[[FleetRunner], tuple[int, dict[str, Any], str]]


@pytest.fixture
def run_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> Main:
    def call(runner: FleetRunner) -> tuple[int, dict[str, Any], str]:
        monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=runner._config))
        monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
        capsys.readouterr()
        code = fleet_runner.main(_fleet_args(tmp_path))
        out, err = capsys.readouterr()
        assert SECRET not in out + err + caplog.text and out.count("\n") <= 1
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
    *before, last = err.splitlines()
    assert (code, summary["stop_reason"], last) == (1, reason, f"error: {reason}")
    assert all(line.startswith("error: run ended with ") for line in before)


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
    """No agent starts, so every restart is free."""
    llm = Mock(side_effect=SnapshotLockTimeoutError("busy"))
    code, summary, err = run_main(make(tmp_path, llm, episodes=3, max_consecutive_errors=1))
    assert (code, summary["stop_reason"], err) == (0, "episodes complete", "")
    assert summary["errors"] == 3 and summary["infra_error_reason"] == "snapshot_lock_timeout"
    started, hill = replay_fleet(json.dumps(summary) + "\n", err, code, 0)
    assert started == hill.backpressure_count == 8 and not hill.is_paused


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
        (_translate(sqlite3.OperationalError(SECRET)), "board unavailable: LedgerUnavailableError"),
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
    if isinstance(error, LedgerUnavailableError):
        noted = "ledger_unavailable"  # A failure replaces backpressure.
    assert runner.summary.infrastructure_error == noted
    assert runner.summary.episodes_finished == int(older_timeout)


@pytest.mark.parametrize("billed", [False, True])
def test_locked_board_can_be_retried(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, billed: bool
) -> None:
    """Only this process counts, not what the same run ID has paid before."""
    board = _board_config(tmp_path)
    if billed:
        earlier = make(tmp_path, board=board)
        assert earlier.budget.reserve(0.5)
        earlier.budget.settle(0.5, 0.4)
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
    assert runner.budget.spent_usd == (0.4 if billed else 0)


@pytest.mark.parametrize("busy_first", [False, True])
def test_the_first_cause_decides(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, busy_first: bool
) -> None:
    """The first reason stays, but a lock timeout never excuses another error."""
    runner = make(tmp_path)

    def loop(_: int) -> None:
        broken, busy = OSError(SECRET), SnapshotLockTimeoutError("busy")
        for error in (busy, broken) if busy_first else (broken, busy):
            runner.stop(f"board unavailable: {type(error).__name__}", error=error)

    monkeypatch.setattr(runner, "_worker_loop", loop)
    first = "SnapshotLockTimeoutError" if busy_first else "OSError"
    is_failure(run_main(runner), f"board unavailable: {first}")


@pytest.mark.parametrize("hidden", [OSError(SECRET), SnapshotLockTimeoutError("busy")])
def test_failed_cleanup_does_not_hide_the_cause(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, hidden: Exception
) -> None:
    monkeypatch.setattr(BoardStore, "register_slot", Mock(side_effect=hidden))
    busy = Mock(side_effect=SnapshotLockTimeoutError("busy"))
    monkeypatch.setattr(CoordinatorStateStore, "release_lease", busy)
    result = run_main(make(tmp_path, board=_board_config(tmp_path)))
    assert result[0] == int(isinstance(hidden, OSError) and not isinstance(hidden, TimeoutError))
    assert result[1]["stop_reason"] == "board unavailable: SnapshotLockTimeoutError"


@pytest.mark.parametrize("bill", ["none", "open", "settled"])
@pytest.mark.parametrize("busy", [False, True])
def test_board_finalization(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, busy: bool, bill: str
) -> None:
    """After a dispatch a restart pays again, whatever the budget shows."""

    def run(*_: Any) -> LiveRunOutcome:
        if bill != "none":
            assert runner.budget.reserve(0.1)
        if bill == "settled":
            runner.budget.settle(0.1, 0.1)
        return LiveRunOutcome("no_patch", 1, 0.1 if bill == "settled" else 0.0, 0, 0)

    error = SnapshotLockTimeoutError(SECRET) if busy else OSError(SECRET)
    monkeypatch.setattr(FleetBoard, "close_episode", Mock(side_effect=error))
    monkeypatch.setattr(LiveMicroVMAgent, "run", run)
    runner = make(tmp_path, board=_board_config(tmp_path))
    code, summary, err = result = run_main(runner)
    is_failure(result, "board finalization failed")
    assert err.startswith(f"error: run ended with {type(error).__name__}\n")
    if bill == "settled":
        assert_pauses(json.dumps(summary) + "\n", err, code)


def timed_out(reason: str) -> LiveRunOutcome:
    return LiveRunOutcome("worker_error", 1, 0.0, 0, 0, infrastructure_error=reason)


PAID = {
    "snapshot_lock_timeout": "database lock timeout after paid work",
    "witness_admission_timeout": "Witness queue timeout after paid work",
}


@pytest.mark.parametrize("submitted", [False, True])
@pytest.mark.parametrize("reason", list(PAID))
def test_run_that_ends_on_a_timeout(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, reason: str, submitted: bool
) -> None:
    def run(*_: Any) -> LiveRunOutcome:
        runner.summary.submitted += submitted
        return timed_out(reason)

    monkeypatch.setattr(LiveMicroVMAgent, "run", run)
    runner = make(tmp_path, episodes=2, max_consecutive_errors=1)
    result = run_main(runner)
    is_failure(result, PAID[reason])
    assert result[1]["episodes_finished"] == 2  # No early stop.


@pytest.mark.parametrize("reason", list(PAID))
@pytest.mark.parametrize("daemon", [False, True])
def test_run_that_goes_on_after_a_timeout(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, reason: str, daemon: bool
) -> None:
    def run(*_: Any) -> LiveRunOutcome:
        if runner.summary.episodes_finished == 0:
            return timed_out(reason)
        if daemon:
            runner.stop("signal 15")
        return LiveRunOutcome("no_patch", 1, 0.0, 0, 0)

    monkeypatch.setattr(LiveMicroVMAgent, "run", run)
    runner = make(tmp_path, episodes=None if daemon else 2, daemon=daemon)
    code, summary, err = run_main(runner)
    end = "signal 15" if daemon else "episodes complete"
    assert (code, summary["stop_reason"], err) == (0, end, "")
    assert summary["episodes_finished"] == 2
    # Paid, so not neutral for the portfolio either.
    seen = parse_episode_infra_error(code, json.dumps(summary).encode())
    assert seen == f"{reason}_in_paid_run" and not isinstance(seen, _Backpressure)


@pytest.mark.parametrize("reason", list(PAID))
def test_timeout_at_the_budget_cap_is_not_neutral(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """The cap is an ordinary end, but the portfolio still counts the timeout."""

    def run(*_: Any) -> LiveRunOutcome:
        assert runner.budget.reserve(1.0)
        runner.budget.settle(1.0, 1.0)
        return timed_out(reason)

    monkeypatch.setattr(LiveMicroVMAgent, "run", run)
    runner = make(tmp_path)
    code, summary, err = run_main(runner)
    assert (code, summary["stop_reason"], err) == (0, "cluster budget exhausted", "")
    assert_pauses(json.dumps(summary) + "\n", err, code)


def test_early_timeout_in_a_run_that_pays_later(tmp_path: Path, run_main: Main) -> None:
    """The exit code forgets it, but the portfolio counts the run as an error."""

    def llm(index: int) -> Any:
        if index == 0:
            raise SnapshotLockTimeoutError("busy")
        return StubChat()

    code, summary, err = run_main(make(tmp_path, llm, episodes=2))
    assert (code, summary["stop_reason"], err) == (0, "episodes complete", "")
    assert summary["infra_error_reason"] == "snapshot_lock_timeout_in_paid_run"


def test_lock_timeout_inside_the_agent(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch
) -> None:
    busy = Mock(side_effect=SnapshotLockTimeoutError(SECRET))
    monkeypatch.setattr(LiveMicroVMAgent, "run", busy)
    is_failure(run_main(make(tmp_path)), PAID["snapshot_lock_timeout"])


def make_two_slots(tmp_path: Path, llm: Callable[[int], Any], **kw: Any) -> FleetRunner:
    config = fleet_config(tmp_path, None, llm_factory=llm, episodes=2, concurrency=2, **kw)
    urls = ["http://10.0.0.1:1", "http://10.0.0.2:1"]
    return FleetRunner(config, pool=NodePool(urls, client_factory=lambda u: RoomyWorker(u, u[7:])))


@pytest.mark.parametrize("second", [OSError(SECRET), SnapshotLockTimeoutError("busy")])
def test_later_failure_without_an_exception_counts(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, second: Exception
) -> None:
    """One slot stops on a busy board, then the other reaches the error limit or is busy too."""
    admitted = threading.Event()

    def llm(_: int) -> Any:
        admitted.set()
        assert runner._stop.wait(10)
        raise second

    def board_open(own: Any, *_: Any) -> None:
        if own.rollout_id.endswith("1"):
            assert admitted.wait(10)
            raise SnapshotLockTimeoutError("busy")

    runner = make_two_slots(tmp_path, llm, max_consecutive_errors=1)
    monkeypatch.setattr(runner, "_board_open", board_open)
    seen = stops(runner)
    code, summary, err = result = run_main(runner)
    reason = "board unavailable: SnapshotLockTimeoutError"
    assert summary["errors"] == 1 and not runner.summary.paid_work
    if isinstance(second, SnapshotLockTimeoutError):
        assert seen == [reason] and (code, summary["stop_reason"], err) == (0, reason, "")
        assert summary["infra_error_reason"] == "snapshot_lock_timeout"
    else:
        assert seen == [reason, ERRORS]
        is_failure(result, reason)
        assert summary["infra_error_reason"] == "snapshot_lock_timeout_with_failure"


@pytest.mark.parametrize("cleanup", ["clean", "busy", "hard"])
def test_failed_lease_cleanup_after_a_busy_board_read(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, cleanup: str
) -> None:
    busy = Mock(side_effect=SnapshotLockTimeoutError("busy"))
    monkeypatch.setattr(FleetBoard, "read_notes", busy)
    if cleanup != "clean":
        revoke = busy if cleanup == "busy" else Mock(side_effect=OSError(SECRET))
        monkeypatch.setattr(BoardStore, "revoke_slot", revoke)
    code, summary, err = result = run_main(make(tmp_path, board=_board_config(tmp_path)))
    reason = "board unavailable: SnapshotLockTimeoutError"
    wire = parse_episode_infra_error(0, json.dumps(summary).encode())
    if cleanup == "hard":
        is_failure(result, reason)
        assert wire == "snapshot_lock_timeout_with_failure"
        assert not isinstance(wire, _Backpressure)
        assert_pauses(json.dumps(summary) + "\n", err, code)
    else:
        assert (code, summary["stop_reason"], err) == (0, reason, "")
        assert wire == "snapshot_lock_timeout" and isinstance(wire, _Backpressure)


@pytest.mark.parametrize("dispatch_first", [False, True])
def test_the_decision_waits_for_the_other_slot(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, dispatch_first: bool
) -> None:
    ready = threading.Event()  # The paying slot is past its admission.

    def llm(_: int) -> Any:
        if not dispatch_first:
            ready.set()
            assert runner._stop.wait(10) and not runner.summary.paid_work
        return StubChat()

    def run(*_: Any) -> LiveRunOutcome:
        ready.set()
        assert runner._stop.wait(10)
        return LiveRunOutcome("no_patch", 1, 0.0, 0, 0)

    def board_open(own: Any, *_: Any) -> None:
        if own.rollout_id.endswith("1"):
            assert ready.wait(10)
            raise SnapshotLockTimeoutError("busy")

    monkeypatch.setattr(LiveMicroVMAgent, "run", run)
    runner = make_two_slots(tmp_path, llm)
    monkeypatch.setattr(runner, "_board_open", board_open)
    result = run_main(runner)
    is_failure(result, "board unavailable: SnapshotLockTimeoutError")
    assert result[1]["episodes_finished"] == 1


@pytest.mark.parametrize("prior", ["overrun", "replaced", "damaged", "jail"])
def test_stronger_reason_beats_an_escaped_exception(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, prior: str
) -> None:
    def close(*_: Any, **__: Any) -> None:
        if prior == "overrun":
            assert runner.budget.reserve(0.1)
            runner.budget.settle(0.1, 0.9)
        elif prior == "damaged":
            (record,) = runner._config.ledger_root.glob("*.fleet-budget-*.sqlite3")
            with closing(sqlite3.connect(record)) as db:
                db.execute("DELETE FROM budget")
                db.commit()
        else:
            jail = prior == "jail"
            runner.stop(fleet_runner._JAIL_ERROR if jail else fleet_runner.RUNNER_REPLACED)
        raise OSError(SECRET)

    monkeypatch.setattr(FleetBoard, "close_episode", close)
    runner = make(tmp_path, board=_board_config(tmp_path))
    result = run_main(runner)
    if prior == "jail":
        assert result[:2] == (2, {})
        assert result[2].endswith(f"error: {fleet_runner._JAIL_ERROR}\n")
    else:
        reasons = {"overrun": "cluster budget overrun", "replaced": "runner replaced"}
        is_failure(result, reasons.get(prior, "invalid final budget record"))
    escaped = "FleetBudgetError" if prior == "damaged" else "OSError"
    assert f"error: run ended with {escaped}\n" in result[2]


def test_later_exception_is_still_reported(tmp_path: Path, run_main: Main) -> None:
    runner = make(tmp_path, fail, episodes=2, max_consecutive_errors=1)
    board_stop = runner._board_stop

    def broken() -> None:
        board_stop()
        raise LookupError(SECRET)

    runner._board_stop = broken
    result = run_main(runner)
    is_failure(result, ERRORS)
    assert result[2] == f"error: run ended with LookupError\nerror: {ERRORS}\n"


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)])
def test_interrupts_still_propagate(
    tmp_path: Path, run_main: Main, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    monkeypatch.setattr(FleetBoard, "close_episode", Mock(side_effect=error))
    with pytest.raises(type(error)):
        run_main(make(tmp_path, board=_board_config(tmp_path)))


def failing_child(root: Path) -> int:
    """Runs in a new process, so that logging has its default setup."""
    runner = make(root, board=_board_config(root))
    with (
        patch.object(FleetBoard, "close_episode", side_effect=OSError(SECRET)),
        patch.object(fleet_runner, "config_from_args", return_value=runner._config),
        patch.object(fleet_runner, "FleetRunner", return_value=runner),
    ):
        return fleet_runner.main(_fleet_args(root))


def test_real_stderr_has_no_exception_text(tmp_path: Path) -> None:
    code = "import sys, pathlib, test_fleet_exit_codes as t; sys.exit(t.failing_child(pathlib.Path(sys.argv[1])))"
    paths = [str(Path(fleet_runner.__file__).parents[2]), str(Path(__file__).parent)]
    done = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and json.loads(done.stdout)["stop_reason"] in lines[-1]
    assert lines[-1] == "error: board finalization failed"
    assert any(re.fullmatch(r"Board lease \S+ was not closed: OSError", line) for line in lines)
    assert SECRET not in done.stderr and str(tmp_path) not in done.stderr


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
@pytest.mark.parametrize("busy", [False, True])
def test_async_witness(async_runner: FleetRunner, run_main: Main, reason: str, busy: bool) -> None:
    fail = Mock(side_effect=SnapshotLockTimeoutError(SECRET) if busy else RuntimeError(SECRET))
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
            assert fleet_runner._is_failure(value) is STOPS[source], value
            if STOPS[source]:
                listed.add(value)
    assert {r for r in listed if not r.startswith(fleet_runner._BOARD_UNAVAILABLE)} == (
        fleet_runner._FAILURE_REASONS - set(PAID.values())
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
    assert not fleet_runner._is_failure(reason)
    assert FleetSummary(stop_reason=reason, paid_work=True).exit_code() == 0
