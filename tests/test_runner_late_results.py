"""Replacement during a live episode: dispatch, drain and late SQLite publication."""

from __future__ import annotations

import itertools
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.cluster import witness_admission as admission
from swarmlab.contracts import EvidenceLevel, LedgerStore, MetricDirection, ProblemSpec, Verdict
from swarmlab.contracts.ledger_db import transaction
from swarmlab.core import relay
from swarmlab.harness import live_agent as live
from test_live_agent_and_rlvr import (
    WORKER_TOKEN,
    AntiVacuityConfig,
    FakeWorker,
    PatchGuardGate,
    ScriptedChat,
)
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_map_elites_fleet import _make_config, _make_outcome, _stored_archive
from witness_signing import REJECT, WITNESS_KEY

REPLACED = fleet.RUNNER_REPLACED
CUT = "begun verification cut off after a runner replacement: --witness-drain-s"
HOSTILE = PatchGuardGate(AntiVacuityConfig(hostile_commands=(REJECT,)))


class Run:
    """Real agent, git checkouts, budget and ledger. Route only the HTTP transport in process."""

    def __init__(
        self,
        root: Path,
        problem: ProblemSpec,
        mp: pytest.MonkeyPatch,
        *,
        hosts: int = 1,
        lane: bool = False,
        permit: bool = False,
        hostile: bool = False,
        strict: bool = False,
        quorum: int = 1,
        **options: Any,
    ):
        self.sent: list[str] = []
        self.before: Callable[[str], None] = lambda path: None
        self.reply: Callable[[dict[str, Any]], None] = lambda receipt: None
        self.taken = False
        nodes = {
            f"http://127.0.0.1:{8000 + i}": FakeWorker(
                f"worker-{i}", root, jailed_verify=strict, signed=strict
            )
            for i in range(hosts + 1)
        }

        def request(
            client: live.RemoteWorkerClient,
            method: str,
            path: str,
            payload: Mapping[str, object] | None = None,
            **_: Any,
        ) -> dict[str, object]:
            body = dict(payload or {})
            if path == "/v1/verify":
                self.sent.append(str(body["verify_cmd"]))
            self.before(path)
            code, data = nodes[client.base_url].route(method, path, body)
            if code != 200:
                raise live.WorkerError(str(data), status=code)
            if path == "/v1/verify":
                self.reply(data["runner_receipt"])
            return data

        mp.setattr(live.RemoteWorkerClient, "_request", request)
        if lane or permit or hosts > 1 or options.get("async_witness"):
            options["witness_hosts"] = tuple(n.node for n in list(nodes.values())[1:])
        if permit:
            options["witness_admission_dir"] = root / "permits"
        if strict:
            options.update(
                evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
                trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
            )
        task = fleet.FleetTask(problem, live.RepoSource.from_problem(problem))
        if hostile:
            task = replace(task, gate=HOSTILE)
        self.cfg = fleet.FleetConfig(
            tasks=(task,),
            worker_urls=tuple(nodes),
            ledger_root=root / "ledger",
            llm_factory=lambda i: ScriptedChat(i + 3),
            worker_token=WORKER_TOKEN,
            concurrency=1,
            episodes=1,
            min_witness_replicates=quorum,
            **options,
        )
        self.runner = fleet.FleetRunner(self.cfg)
        self.nodes = nodes

    def take(self, *, notice: bool = True) -> None:
        assert not self.taken
        fleet.FleetRunner(self.cfg)._budget.take_over()
        self.taken = True
        if notice:
            self.runner.stop(REPLACED)

    def run(self) -> int:
        summary = self.runner.run()
        assert self.taken and summary.stop_reason == REPLACED
        assert not summary.slot_failures
        return len(LedgerStore(self.cfg.ledger_root).list_receipts())


@pytest.fixture
def start(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Run]:
    def build(**kw: Any) -> Run:
        return Run(tmp_path, request.getfixturevalue("problem"), monkeypatch, **kw)

    return build


@pytest.mark.parametrize("when", ["model_call", "finished", "lane", "permit", "queue", "first_429"])
def test_nothing_is_sent_after_replacement(
    start: Callable[..., Run], monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    r = start(
        lane=when == "lane", permit=when in ("permit", "first_429"), async_witness=when == "queue"
    )
    if when in ("model_call", "finished"):
        complete = ScriptedChat.complete

        def call(chat: ScriptedChat, *args: Any, **kw: Any) -> live.ChatCompletion:
            if chat.calls == 1 and when == "model_call":
                r.take(notice=False)
            result = complete(chat, *args, **kw)
            if chat.calls == 2 and when == "finished":
                r.take(notice=False)
            return result

        monkeypatch.setattr(ScriptedChat, "complete", call)
    elif when == "first_429":

        def refuse(path: str) -> None:
            if path == "/v1/verify" and not r.taken:
                r.take()
                raise live.WorkerError("busy", status=429)

        r.before = refuse
    else:
        target, name = {
            "lane": (r.runner._pool, "wait_for_lane"),
            "permit": (admission.WitnessAdmissionGate, "acquire"),
            "queue": (r.runner._capacity, "acquire"),
        }[when]
        original = getattr(target, name)

        def intercepted(*args: Any, **kw: Any) -> Any:
            r.take(notice=when == "queue")
            return original(*args, **kw)

        monkeypatch.setattr(target, name, intercepted)
    assert r.run() == 0
    assert len(r.sent) == int(when == "first_429")
    if when != "model_call":
        assert list((r.cfg.ledger_root / "submitted-patches").glob("*"))


@pytest.mark.parametrize("when", ["screen", "first", "hostile", "replicate"])
@pytest.mark.parametrize("queued", [False, True])
def test_replaced_during_verification(start: Callable[..., Run], when: str, queued: bool) -> None:
    screen = live.WitnessScreenPolicy(("python3", "check.py")) if when == "screen" else None
    r = start(quorum=3, async_witness=queued, hostile=when == "hostile", witness_screen=screen)

    def at_reply(_: dict[str, Any]) -> None:
        if len(r.sent) == (2 if when in ("hostile", "replicate") else 1):
            r.take()

    r.reply = at_reply
    assert r.run() == 3
    assert len(r.sent) == {"screen": 4, "hostile": 6}.get(when, 3)


@pytest.mark.parametrize("notice", ["tick", "reserve", "board_open", "finalization", "errors"])
def test_every_notice_keeps_running_verifications(
    start: Callable[..., Run], notice: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = start(quorum=3, hosts=2)
    a = r.runner
    visible: list[bool] = []
    signal = a._stop.set

    def publish_stop() -> None:
        visible.append(a._replaced)
        signal()

    monkeypatch.setattr(a._stop, "set", publish_stop)

    def notice_first(_: dict[str, Any]) -> None:
        if r.taken:
            return
        if notice == "board_open":

            def stale(*_: Any) -> None:
                r.take(notice=False)
                raise fleet.RunnerReplacedError(REPLACED)

            monkeypatch.setattr(a, "_board_open", stale)
            a.run_episode(1, "slot-01")
        else:
            r.take(notice=False)
            if notice == "tick":
                a._status_ticker(Mock(wait=Mock(side_effect=[False, True])))
            elif notice == "reserve":
                assert not a._budget.reserve(0.01)
                a._budget_stop_check()
            elif notice == "finalization":
                a.stop("board finalization failed")
            else:
                a.stop("too many consecutive errors")
        assert a._replaced and a._stop.is_set() and not a._cancel_replay.is_set()

    r.reply = notice_first
    assert r.run() == len(r.sent) == 3
    assert visible and all(visible)


def test_failed_status_write_cannot_hide_replacement(
    start: Callable[..., Run],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    r = start(witness_drain_s=0.5)
    release, returned = threading.Event(), threading.Event()
    ticker = r.runner._status_ticker
    write = r.runner.write_status
    failed = threading.Event()
    detected_at: list[float] = []

    def broken_status() -> None:
        if threading.current_thread().name == "fleet-status":
            if r.runner._replaced and not detected_at:
                detected_at.append(time.monotonic())
            failed.set()
            raise OSError("snapshot unavailable")
        write()

    def rapid_ticks(stop: threading.Event) -> None:
        # Only shorten the five-second interval, not the drain deadline.
        def wait(_seconds: float) -> bool:
            return stop.wait(0.025)

        ticker(Mock(wait=wait))

    def silent(path: str) -> None:
        if path == "/v1/verify":
            assert failed.wait(3)  # At least one failed tick before takeover.
            r.take(notice=False)
            release.wait(5)
            returned.set()
            raise live.WorkerError("disconnected")

    monkeypatch.setattr(r.runner, "_status_ticker", rapid_ticks)
    monkeypatch.setattr(r.runner, "write_status", broken_status)
    r.before = silent
    try:
        assert r.run() == 0
        assert detected_at and time.monotonic() - detected_at[0] < 2  # Includes teardown.
        assert not returned.is_set()
        assert caplog.text.count(CUT) == 1
    finally:
        release.set()
        if r.taken:
            assert returned.wait(3)


@pytest.mark.parametrize("mode", ["inline", "lane", "async", "admission", "health"])
def test_silent_witness_ends_at_the_limit(
    start: Callable[..., Run],
    mode: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = start(
        lane=mode == "lane",
        async_witness=mode == "async",
        permit=mode == "admission",
        quorum=3,
        witness_drain_s=0.5,
    )
    release, entered, returned = threading.Event(), threading.Event(), threading.Event()

    def block() -> None:
        r.take()
        entered.set()
        release.wait(5)
        returned.set()
        raise live.WorkerError("disconnected")

    if mode == "health":
        # Only the second preflight, not an unrelated pool health probe.
        original = fleet._DispatchedWitness.health

        def health(client: fleet._DispatchedWitness) -> live.WorkerHealth:
            if r.sent:
                block()
            return original(client)

        monkeypatch.setattr(fleet._DispatchedWitness, "health", health)
    else:

        def silent(path: str) -> None:
            if path == "/v1/verify":
                block()

        r.before = silent
    try:
        assert r.run() == 0
        assert entered.is_set() and not returned.is_set()
        assert CUT in caplog.text
    finally:
        release.set()
        if entered.is_set():
            assert returned.wait(3)


@pytest.mark.parametrize("mode", ["429", "failover", "unhealthy_strict"])
def test_failing_witnesses_end_at_the_eighth_unit(
    start: Callable[..., Run], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    strict = mode == "unhealthy_strict"
    r = start(
        quorum=3,
        permit=mode == "429",
        hosts=1 if mode == "429" else 12,
        strict=strict,
        hostile=strict,
    )
    monkeypatch.setattr(admission, "time", Mock(wraps=time, sleep=Mock()))
    reservations: list[str] = []
    acquire = r.runner._pool.acquire_witness

    def count(*args: Any, **kw: Any) -> fleet.NodeState | None:
        witness = acquire(*args, **kw)
        if r.taken and witness:
            reservations.append(witness.url)
        return witness

    monkeypatch.setattr(r.runner._pool, "acquire_witness", count)

    def fail(path: str) -> None:
        if path != "/v1/verify":
            return
        if not r.taken and len(r.sent) == (2 if strict else 1):
            r.take()
            for node in r.nodes.values():
                node.jailed_verify = False
        elif r.taken and len(r.sent) < 12:
            raise live.WorkerError("busy", status=429 if mode == "429" else 503)

    r.before = fail
    assert r.run() == 0
    assert (len(r.sent), len(reservations)) == {
        "429": (9, 0),
        "failover": (5, 3),
        "unhealthy_strict": (2, 7),
    }[mode]


class Clock:
    offset = 0.0

    def monotonic(self) -> float:
        return time.monotonic() + self.offset

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(fleet, "time", clock)
    return clock


def _quorum(start: Callable[..., Run], clock: Clock, step: float) -> int:
    r = start(quorum=3, witness_drain_s=300)

    def advance(_: dict[str, Any]) -> None:
        if not r.taken:
            r.take()
        clock.offset += step

    r.reply = advance
    receipts = r.run()
    assert len(r.sent) == 3
    return receipts


def test_quorum_just_inside_the_limit(start: Callable[..., Run], clock: Clock) -> None:
    assert _quorum(start, clock, 95) == 3


def test_quorum_just_outside_the_limit(start: Callable[..., Run], clock: Clock) -> None:
    assert _quorum(start, clock, 105) == 0


@pytest.mark.parametrize("when", ["timer", "late_timer", "last_replicate"])
def test_reply_after_the_limit_is_not_accepted(
    start: Callable[..., Run],
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    last = 3 if when == "last_replicate" else 1
    r = start(quorum=last)

    def first(_: dict[str, Any]) -> None:
        if not r.taken:
            r.take()

    r.reply = first

    def ready(fs: list[Future[Any]], timeout: float) -> Any:
        result = wait(fs, timeout=timeout)
        if (
            result.done
            and len(r.sent) == last
            and isinstance(fs[0].result(), live.RemoteVerifyResult)
        ):
            # Future is ready; witness_rpc has not yet accepted the raw reply.
            clock.offset += 400
            if when != "late_timer":
                r.runner._cancel_waiters()
        return result

    monkeypatch.setattr(live, "wait", ready)
    assert r.run() == 0
    assert clock.offset == 400 and CUT in caplog.text


def _busy_commit(monkeypatch: pytest.MonkeyPatch, on_busy: Callable[[], None]) -> list[int]:
    """One busy COMMIT, not a retry of the whole submission."""
    tries: list[int] = []

    def busy() -> None:
        tries.append(1)
        if len(tries) == 1:
            on_busy()
            exc = sqlite3.OperationalError("busy")
            exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise exc

    def tx(root: Path, **kw: Any) -> Any:
        if kw.get("write") and kw.get("check"):
            kw["before_commit"] = busy
        return transaction(root, **kw)

    monkeypatch.setattr(live, "transaction", tx)
    return tries


def test_limit_keeps_a_completed_attempt(
    start: Callable[..., Run], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r = start()
    r.reply = lambda _: r.take()
    tries = _busy_commit(monkeypatch, r.runner._cancel_waiters)
    assert r.run() == 1
    assert len(tries) == 2 and CUT not in caplog.text


@pytest.mark.parametrize("when", ["before", "after_the_limit"])
def test_forced_stop_still_cancels(
    start: Callable[..., Run],
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    r = start()
    r.reply = lambda _: r.take()

    def force() -> None:
        if when == "after_the_limit":
            r.runner._cancel_waiters()
        r.runner.stop("signal 9", cancel_replays=True)

    tries = _busy_commit(monkeypatch, force)
    assert r.run() == 0
    assert len(tries) == 1 and CUT not in caplog.text


def test_ledger_wait_between_replicates_ends_at_the_limit(
    start: Callable[..., Run], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r = start(quorum=3, witness_futility_stop=True)

    def first(_: dict[str, Any]) -> None:
        if not r.taken:
            r.take()

    r.reply = first

    def tx(root: Path, **kw: Any) -> Any:
        if len(r.sent) == 2 and kw.get("check") and not kw.get("write"):
            r.runner._cancel_waiters()
        return transaction(root, **kw)

    monkeypatch.setattr(live, "transaction", tx)
    assert r.run() == 0
    assert len(r.sent) == 2 and CUT in caplog.text


def test_static_rejection_after_replacement_cannot_publish(
    start: Callable[..., Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = start()
    verify = live.verify_with_remote_witness
    publish = Mock(wraps=live.record_live_attempt)
    monkeypatch.setattr(live, "record_live_attempt", publish)

    def reject(*args: Any, **kw: Any) -> Any:
        r.take(notice=False)
        kw["gate"] = Mock(
            hostile_commands=(),
            inspect=Mock(
                return_value=live.GateDecision(False, Verdict.REJECTED_HOSTILE, "static rejection")
            ),
        )
        return verify(*args, **kw)

    monkeypatch.setattr(live, "verify_with_remote_witness", reject)
    assert r.run() == 0 and not r.sent
    publish.assert_called_once()


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "no_escalation",
        "failed",
        "futility",
        "screen_only",
        "factory_error",
        "replica_rejection",
        "hostile",
    ],
)
def test_completion_is_marked_once(
    start: Callable[..., Run], monkeypatch: pytest.MonkeyPatch, archive: bool, case: str
) -> None:
    screen = live.WitnessScreenPolicy(("python3", "check.py")) if case == "screen_only" else None
    r = start(
        niche_archive=archive,
        quorum=4,
        witness_futility_stop=True,
        witness_screen=screen,
        hostile=case == "hostile",
    )
    marks: list[int] = []

    def mark(own: fleet._Admission, name: str, value: object) -> None:
        if name == "complete" and value:
            marks.append(len(r.sent))
        object.__setattr__(own, name, value)

    monkeypatch.setattr(fleet._Admission, "__setattr__", mark)

    def reply(receipt: dict[str, Any]) -> None:
        if not r.taken:
            r.take()
        if case in ("failed", "screen_only") or (case == "replica_rejection" and len(r.sent) == 2):
            receipt["exit_code"] = 1
        if case == "no_escalation" or (case == "futility" and len(r.sent) > 1):
            receipt["stdout"] = '{"score": 0}'

    r.reply = reply
    if case == "factory_error":
        factory = Mock(side_effect=ValueError("descriptor failed"))
        monkeypatch.setattr(r.runner, "_niche_update", factory)
        if not archive:
            # The disabled archive still supplies the completion factory to the harness.
            original = live.LiveMicroVMAgent.__init__

            def init(agent: live.LiveMicroVMAgent, *args: Any, **kw: Any) -> None:
                kw["niche_update"] = factory
                original(agent, *args, **kw)

            monkeypatch.setattr(live.LiveMicroVMAgent, "__init__", init)
    tries = _busy_commit(monkeypatch, lambda: None)
    receipts = r.run()
    if case in ("screen_only", "factory_error"):
        assert len(r.sent) == (1 if case == "screen_only" else 4)
        assert not marks and not tries and receipts == 0
    else:
        expected = {"failed": 1, "no_escalation": 1, "replica_rejection": 2, "futility": 3}.get(
            case, 4
        )
        assert receipts == expected
        assert marks == [len(r.sent)] == [expected * (2 if case == "hostile" else 1)]
        assert len(tries) == 2


@pytest.mark.parametrize("case", ["after_cut", "in_time", "not_begun", "forced"])
def test_cut_message(
    start: Callable[..., Run],
    case: str,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    r = start(lane=case == "not_begun")

    def reply(_: dict[str, Any]) -> None:
        r.take()
        if case == "after_cut":
            clock.offset += 400
        elif case == "forced":
            r.runner.stop("signal", cancel_replays=True)

    if case == "not_begun":
        original = r.runner._pool.wait_for_lane

        def lane(*args: Any, **kw: Any) -> Any:
            r.take()
            clock.offset += 400
            return original(*args, **kw)

        monkeypatch.setattr(r.runner._pool, "wait_for_lane", lane)
    else:
        r.reply = reply
    assert r.run() == int(case == "in_time")
    assert caplog.text.count(CUT + " 300 reached; raise it if your checks run longer") == int(
        case == "after_cut"
    )


@pytest.mark.parametrize("case", ["raising_handler", "timer_start_fails"])
def test_cancellation_survives_logging(
    start: Callable[..., Run], case: str, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = start()
    observed: list[bool] = []
    if case == "timer_start_fails":
        monkeypatch.setattr(
            threading.Timer, "start", Mock(side_effect=RuntimeError("timer unavailable"))
        )

    def broken(message: str, *args: Any) -> None:
        if CUT in message % args:
            observed.append(r.runner._cancel_replay.is_set())
        raise RuntimeError("log sink")

    monkeypatch.setattr(logging.getLogger(fleet.__name__), "error", broken)

    def reply(_: dict[str, Any]) -> None:
        r.take()
        clock.offset += 400

    r.reply = reply
    assert r.run() == 0
    assert observed == [True]
    assert (r.runner._drain_timer is None) == (case == "timer_start_fails")


def test_replacement_flag_never_clears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    a = fleet.FleetRunner(cfg)
    a._budget.take_over()
    read, resume = threading.Event(), threading.Event()
    replaced = a._budget.replaced

    def paused() -> bool:
        result = replaced()
        if not read.is_set():
            assert not result
            read.set()
            assert resume.wait(5)
        return result

    monkeypatch.setattr(a._budget, "replaced", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(a._is_replaced)
        try:
            assert read.wait(5)
            fleet.FleetRunner(cfg)._budget.take_over()
            assert a._is_replaced()
            deadline = a._drain_end
        finally:
            resume.set()
        assert old.result(timeout=5) and a._replaced and a._drain_end == deadline


REASONS = ("signal 15", "signal 9", REPLACED, "cluster budget overrun", fleet._JAIL_ERROR)


@pytest.mark.parametrize(("first", "second"), itertools.permutations(REASONS, 2))
def test_reason_order(tmp_path: Path, first: str, second: str) -> None:
    runner = fleet.FleetRunner(_make_config(tmp_path))
    runner._budget.take_over()
    try:
        for reason in (first, second):
            runner.stop(reason, cancel_replays=reason == "signal 9")
        expected = next((rank for rank in reversed(REASONS[2:]) if rank in (first, second)), first)
        assert runner._summary.stop_reason == expected
        assert runner._forced == ("signal 9" in (first, second))
        assert runner._replaced == (REPLACED in (first, second))
    finally:
        if runner._drain_timer:
            runner._drain_timer.cancel()


def _best(cfg: fleet.FleetConfig) -> relay.SeedCandidate:
    seed = live.guarded_frontier(
        cfg.ledger_root,
        cfg.tasks[0].problem,
        cfg.evidence_floor,
        relay.Policy(cfg.min_delta, cfg.noise_floor_ratio, cfg.min_witness_replicates),
        trusted_witness_pubkeys=cfg.trusted_witness_pubkeys,
        require_signed=cfg.require_signed_witness,
    )[0]
    assert seed is not None
    return seed


@pytest.mark.parametrize("case", ["losing", "tied", "failed"])
def test_late_receipts_are_kept(start: Callable[..., Run], case: str) -> None:
    r = start()
    winner: list[str] = []

    def finish_successor(receipt: dict[str, Any]) -> None:
        if r.taken:
            return
        r.taken = True

        def chat(_: int) -> ScriptedChat:
            return ScriptedChat(3 if case == "tied" else 9)

        cfg = replace(r.cfg, llm_factory=chat)
        successor = fleet.FleetRunner(cfg)
        successor.run()
        winner.append(_best(cfg).attempt_id)
        r.runner.stop(REPLACED)
        if case == "failed":
            receipt["exit_code"] = 1

    r.reply = finish_successor
    assert r.run() == 2
    assert [_best(r.cfg).attempt_id] == winner
    receipts = LedgerStore(r.cfg.ledger_root).list_receipts()
    assert sum(x.verdict != Verdict.PASS for x in receipts) == int(case == "failed")


def _publish(cfg: fleet.FleetConfig, case: str, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    a, b = fleet.FleetRunner(cfg), fleet.FleetRunner(cfg)
    a._budget.take_over()
    b._budget.take_over()
    assert a._budget.replaced()
    incumbent: list[str] = []

    def publish_best() -> None:
        incumbent.append("publishing")
        best = _make_outcome(b, "a.rs", 6.0)
        assert best.attempt is not None
        incumbent[0] = best.attempt.attempt_id

    if case == "race":

        def tx(root: Path, **kw: Any) -> Any:
            # After A's read snapshot, immediately before its BEGIN IMMEDIATE.
            if kw.get("write") and not incumbent:
                publish_best()
            return transaction(root, **kw)

        monkeypatch.setattr(live, "transaction", tx)
    else:
        publish_best()
    sign = -1 if cfg.tasks[0].problem.verifier.direction == MetricDirection.MINIMIZE else 1
    score = 6 + sign * {"tie": 0, "min_delta": 0.4, "better": 1}.get(case, -1)
    path = "b.rs" if case in ("full", "empty") else "a.rs"
    patch = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-1\n+late {score}\n"
    late = _make_outcome(a, path, score, patch_diff=patch)
    assert late.attempt is not None
    return incumbent[0], late.attempt.attempt_id


@pytest.mark.parametrize("case", ["worse", "tie", "min_delta", "race", "better"])
@pytest.mark.parametrize("direction", [MetricDirection.MINIMIZE, MetricDirection.MAXIMIZE])
def test_late_result_never_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, direction: MetricDirection
) -> None:
    cfg = _make_config(tmp_path, min_delta=0.5 if case == "min_delta" else 0)
    task = cfg.tasks[0]
    verifier = task.problem.verifier.model_copy(update={"direction": direction})
    cfg = replace(
        cfg, tasks=(replace(task, problem=task.problem.model_copy(update={"verifier": verifier})),)
    )
    best, late = _publish(cfg, case, monkeypatch)
    with transaction(cfg.ledger_root) as db:
        decisions = [
            json.loads(row[0]) for row in db.execute("SELECT decision FROM batches ORDER BY seq")
        ]
    assert len(decisions) == 2 and decisions[1]["reference"] == 6
    assert decisions[1]["promoted"] is (case == "better")
    assert _best(cfg).attempt_id == (late if case == "better" else best)


@pytest.mark.parametrize("case", ["worse", "tie", "race", "full", "empty", "better", "min_delta"])
def test_late_niche_never_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    cfg = _make_config(
        tmp_path,
        niche_max_niches=1 if case == "full" else 2,
        min_delta=0.5 if case == "min_delta" else 0,
    )
    best, late = _publish(cfg, case, monkeypatch)
    entries = _stored_archive(cfg).entries.values()
    assert {e.attempt_id for e in entries} == (
        {late} if case == "better" else {best, late} if case == "empty" else {best}
    )
