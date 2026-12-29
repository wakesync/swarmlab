"""One subprocess of test_dst_rlvr_bridge. Real HTTP, client, ledger and scheduler.

Only the loopback workers, GPU responses, network faults and clock are simulated.
The trace has positional identities, never generated UUIDs, ports or timestamps.
"""

import hashlib
import io
import json
import math
import os
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from email.message import Message
from http.client import BadStatusLine, RemoteDisconnected
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request

import pytest

import test_live_agent_and_rlvr as live
from swarmlab.contracts import ProblemSpec
from swarmlab.rlvr import (
    RLVREnvClient,
    RLVREnvError,
    RLVREnvServer,
    SpotGPUGRPOBridge,
    TokenizedTrajectory,
    VLLMPolicyClient,
    build_grpo_group,
    env_server,
)
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers

WRITE = {"tool": "write_file", "args": {"path": "value.txt", "content": "5\n"}}
READ = {"tool": "read_file", "args": {"path": "value.txt"}}
FINISH = {"tool": "finish", "args": {"summary": "done"}}
FAULTS = ("500", "502", "503", "429", "timeout", "drop", "garbled")


class Clock:
    # EnvSession's reset timestamp uses a default factory bound at import.
    # Round up in that epoch: integral TTL steps stay exact even on a fresh host.
    def __init__(self) -> None:
        self.now = float(math.ceil(time.monotonic()))

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


@pytest.mark.parametrize("start", [482.735085133, 208.701568485])
def test_recent_boot_clock(start: float) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "monotonic", lambda: start)
        clock = Clock()
    assert start <= clock.now < start + 1
    # Seed 0's held operations. Closing skips the subsequent expiry check.
    for duration, closes in ((926, False), (920, True), (931, False), (923, False), (938, False)):
        clock.now += duration
        if not closes:
            touched = clock.monotonic()
            clock.now += 900.0
            assert clock.monotonic() - touched == 900.0
            clock.now += 1
            assert clock.monotonic() - touched == 901.0


@dataclass(frozen=True)
class Case:
    target: str
    fault: str = ""
    after: bool = False
    lose_cleanup: bool = False


def plan(rng: random.Random) -> list[Case]:
    cases = [
        Case(target, fault, after, target not in ("reset", "close") and rng.choice([True, False]))
        for target in ("reset", "policy1", "step1", "policy2", "step2", "score", "close")
        for fault in FAULTS
        for after in ([False, True] if target in ("close", "reset") else [False])
    ]
    cases.extend([Case("score", "drop", True, True), Case("step2", "timeout", True, True)])
    rng.shuffle(cases)
    # Seed-zero regression: a 503 before DELETE does not revoke verified work.
    cases.remove(Case("close", "503"))
    return [Case("close", "503"), Case("read"), *cases, Case("write")]


def fail(fault: str, req: Request) -> None:
    if fault == "garbled":
        raise BadStatusLine("HTTP/")
    if fault == "timeout":
        raise TimeoutError
    if fault == "drop":
        raise RemoteDisconnected("reply dropped")
    raise HTTPError(req.full_url, int(fault), "offline", Message(), None)


@dataclass
class Wire:
    """Faults on either side of delivery, with two tagged GPU replies per rollout."""

    case: Case
    tag: int
    write: bool
    calls: list[str] = field(default_factory=list[str])
    replies: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])

    def inject(self, call: str, req: Request, after: bool) -> None:
        if not after:
            self.calls.append(call)
        if self.case.target == call and self.case.after == after:
            fail(self.case.fault, req)
        if call == "close" and self.case.lose_cleanup and not after:
            fail("503", req)

    def gpu(self, req: Request, *, timeout: float) -> io.BytesIO:
        first = "policy1" not in self.calls
        self.inject("policy1" if first else "policy2", req, False)
        prefix = [1] if first else [1, self.tag, self.tag + 1, self.tag + 2]
        ids = [self.tag, self.tag + 1] if first else [self.tag + 3]
        action = (WRITE if self.write else READ) if first else FINISH
        choice = {
            "message": {"content": json.dumps(action)},
            "token_ids": ids,
            "logprobs": {"content": [{"logprob": -i / 1024} for i in ids]},
        }
        return io.BytesIO(json.dumps({"prompt_token_ids": prefix, "choices": [choice]}).encode())

    def rollout(self, server: RLVREnvServer, patch: pytest.MonkeyPatch) -> TokenizedTrajectory:
        client = RLVREnvClient(server.url, token=live.ENV_TOKEN)
        policy = VLLMPolicyClient("http://gpu.invalid", "toy")
        send = client._opener.open

        def network(req: Request, *, timeout: float) -> io.BytesIO:
            call = "close" if req.get_method() == "DELETE" else req.selector.rsplit("/", 1)[1]
            if call == "step":
                call = "step2" if "step1" in self.calls else "step1"
            self.inject(call, req, False)
            with send(req, timeout=timeout) as response:
                raw = response.read()
            self.replies[call] = json.loads(raw)
            self.inject(call, req, True)
            return io.BytesIO(raw)

        patch.setattr(policy._opener, "open", self.gpu)
        patch.setattr(client._opener, "open", network)
        return SpotGPUGRPOBridge(client, policy).rollout("toy", max_turns=2)


@dataclass
class Barrier:
    entered: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    def hold(self) -> None:
        self.entered.set()
        assert self.release.wait(15)


class WorkerLog:
    """Observe and gate FakeWorker routes, not server transitions or locks."""

    def __init__(
        self, server: RLVREnvServer, workers: list[live.FakeWorker], patch: pytest.MonkeyPatch
    ) -> None:
        self.workers = workers
        # The pool saturates counters at zero, so counters alone miss double frees.
        self.release = Mock(wraps=server._pool.release)
        patch.setattr(server._pool, "release", self.release)
        self.deleted: list[str] = []
        self.calls: list[str] = []
        self.placement: list[tuple[int, str]] = []
        self.fail_once: dict[str, int] = {}
        self.failed_creates = 0
        self.gates: dict[str, Barrier] = {}
        route = live.FakeWorker.route

        def observe(
            worker: live.FakeWorker, method: str, path: str, body: dict[str, Any]
        ) -> tuple[int, dict[str, Any]]:
            name = "delete" if method == "DELETE" else path.rsplit("/", 1)[1]
            if name != "health":
                self.calls.append(name)
                self.placement.append((workers.index(worker), name))
            if name == "delete":
                self.deleted.append(path)
            if name in self.gates:
                self.gates[name].hold()
            if name in self.fail_once:
                if name == "sessions":
                    self.failed_creates += 1
                if name == "delete":
                    # The remote side completed the delete, but its reply failed.
                    assert route(worker, method, path, body)[0] == 200
                return self.fail_once.pop(name), {"error": "injected"}
            return route(worker, method, path, body)

        patch.setattr(live.FakeWorker, "route", observe)

    def drained(self, server: RLVREnvServer) -> None:
        assert not server._envs and not server._reservations and not server.pending_envs
        assert all(not w.sessions for w in self.workers)
        assert all(n.inflight == n.witness_inflight == 0 for n in server._pool.nodes)
        created = sum(w.created for w in self.workers)
        assert len(self.deleted) == len(set(self.deleted)) == created
        pairs = created + self.failed_creates
        assert self.release.call_count == 2 * pairs
        assert (
            sum(bool(call.kwargs.get("witness")) for call in self.release.call_args_list) == pairs
        )


def expected_tokens(target: str, tag: int) -> tuple[int, ...]:
    if target in ("reset", "policy1"):
        return ()
    if target in ("step1", "policy2"):
        return (1, tag, tag + 1)
    return (1, tag, tag + 1, tag + 2, tag + 3)


def check_group(
    rows: list[TokenizedTrajectory], rewards: list[float | None], ids: list[tuple[int, ...]]
) -> list[object]:
    group = build_grpo_group(rows)
    # Toy task: a write beats the fixed baseline (2), a read has no diff (0).
    # Standardized binary outcomes have closed forms based only on the counts.
    wins, draws = rewards.count(2.0), rewards.count(0.0)
    assert wins and draws
    trace: list[object] = []
    for row, adv, reward, tokens in zip(
        group.trajectories, group.advantages, rewards, ids, strict=True
    ):
        assert row.token_ids == tokens
        assert row.loss_mask == (0, 1, 1, 0, 1)[: len(tokens)]
        assert row.sampling_logprobs == tuple(
            0 if i in (0, 3) else -t / 1024 for i, t in enumerate(tokens)
        )
        assert row.reward == reward and row.trainable == (reward is not None)
        if reward is None:
            assert adv is None
        else:
            expected = math.sqrt(draws / wins) if reward else -math.sqrt(wins / draws)
            assert adv is not None and math.isclose(adv, expected, rel_tol=1e-12)
        trace.append(
            (row.token_ids, row.loss_mask, row.sampling_logprobs, row.reward, adv, row.stop_reason)
        )
    return trace


def campaign(
    server: RLVREnvServer, log: WorkerLog, clock: Clock, rng: random.Random
) -> list[object]:
    trace: list[object] = []
    rows: list[TokenizedTrajectory] = []
    rewards: list[float | None] = []
    ids: list[tuple[int, ...]] = []
    for index, case in enumerate(plan(rng)):
        wire = Wire(
            case,
            10 + 5 * index,
            index == 0
            or case.target == "write"
            or (case.target != "read" and rng.choice([False, True])),
        )
        before = log.calls.count("verify")
        with pytest.MonkeyPatch.context() as patch:
            row = wire.rollout(server, patch)
        target = case.target
        assert target in ("read", "write") or target in wire.calls, (case, wire.calls)
        valid = target in ("read", "write", "close")
        reward = (2.0 if wire.write else 0.0) if valid else None
        assert row.reward == reward and row.trainable == valid, (case, wire.calls, row.stop_reason)
        if not valid:
            assert row.stop_reason == (
                "policy_error" if target.startswith("policy") else "infrastructure_error"
            )
        if case.lose_cleanup:
            assert wire.calls[-1] == "close"
        if valid or (target == "score" and case.after):
            score = wire.replies["score"]
            assert score["env_id"] == wire.replies["reset"]["env_id"]
            assert score["learning_reward"] == (2 if wire.write else 0)
        orphan = (
            (target == "reset" and case.after)
            or (target == "close" and not case.after)
            or case.lose_cleanup
        )
        if target == "reset":
            assert wire.calls == ["reset"]
        else:
            assert wire.calls.count("close") == 1
        if orphan:
            eid = wire.replies["reset"]["env_id"]
            assert set(server._envs) == {eid}
            if valid:
                assert server.score(eid) == wire.replies["score"]
        expected_verifies = int(wire.write and (valid or (target == "score" and case.after)))
        assert log.calls.count("verify") - before == expected_verifies
        if target == "reset" and case.after:
            clock.now = max(clock.now, float(math.ceil(time.monotonic())))
        clock.now += server._ttl + 1
        reaped = server.reap_stale()
        assert reaped == ([wire.replies["reset"]["env_id"]] if orphan else [])
        assert not server.reap_stale()
        log.drained(server)
        trace.append((target, case.fault, case.after, wire.calls, len(reaped)))
        rows.append(row)
        rewards.append(reward)
        ids.append(expected_tokens(target, wire.tag))
    return trace + check_group(rows, rewards, ids)


def contention(
    server: RLVREnvServer, log: WorkerLog, clock: Clock, rng: random.Random
) -> list[object]:
    """Real lock deadlines decide busy replies; no sleep or guessed scheduling window."""
    log.fail_once["sessions"] = 503
    with pytest.raises(RLVREnvError) as create:
        server.reset("toy")
    assert create.value.status == 502 and log.failed_creates == 1
    log.drained(server)
    server._pool.refresh(force=True)
    eid = cast(str, server.reset("toy")["env_id"])
    log.fail_once["delete"] = 503
    assert server.close(eid)["session_released"] is False
    assert not server.reap_stale()
    log.drained(server)
    server._pool.refresh(force=True)

    pairs = [("step", "score"), ("step", "close"), ("score", "reap"), ("failed", "reap")]
    pairs.append((rng.choice(["step", "score"]), rng.choice(["close", "step"])))
    rng.shuffle(pairs)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for held, other in pairs:
            eid = cast(str, server.reset("toy")["env_id"])
            if held == "score":
                server.step(eid, WRITE)
            if held == "failed":
                log.fail_once["exec"] = 429
            gate = Barrier()
            log.gates = {"verify" if held == "score" else "exec": gate}
            running = (
                pool.submit(server.score, eid)
                if held == "score"
                else pool.submit(server.step, eid, WRITE)
            )
            try:
                assert gate.entered.wait(10)
                clock.now += server._ttl + rng.randint(1, 50)
                snapshot = log.calls.copy()
                if other != "reap":
                    with pytest.raises(RLVREnvError) as busy:
                        if other == "score":
                            server.score(eid)
                        elif other == "step":
                            server.step(eid, READ)
                        else:
                            server.close(eid)
                    assert busy.value.status == 409
                assert not server.reap_stale() and log.calls == snapshot
                if other == "close":
                    with pytest.raises(RLVREnvError) as gone:
                        server.score(eid)
                    assert gone.value.status == 410
            finally:
                gate.release.set()
            if held == "failed":
                with pytest.raises(RLVREnvError) as failed:
                    running.result(timeout=10)
                assert failed.value.status == 502
                assert not server._envs[eid].protocol.call
            elif held == "score":
                assert running.result(timeout=10)["reward"] == 2.0
            else:
                assert running.result(timeout=10)["done"] is False
            if other == "score":
                result = server.score(eid)
                assert result["reward"] == 2.0 and server.score(eid) == result
                assert log.calls[len(snapshot) :] == ["diff", "verify"]
            if other != "close":
                clock.now += server._ttl
                assert not server.reap_stale() and set(server._envs) == {eid}
                clock.now += 1
            assert server.reap_stale() == [eid]
            log.drained(server)
            log.gates.clear()
    return list(pairs)


def race(server: RLVREnvServer, log: WorkerLog, clock: Clock, rng: random.Random) -> list[object]:
    """Overlap two sessions. One drains while the other holds an RPC across a TTL."""
    before = log.calls.count("verify")
    b = cast(str, server.reset("toy")["env_id"])
    server.step(b, WRITE)
    final = server.score(b)
    assert final["env_id"] == b and final["reward"] == 2.0
    assert log.calls.count("verify") == before + 1
    a = cast(str, server.reset("toy")["env_id"])
    guest, delete, verify = Barrier(), Barrier(), Barrier()
    log.gates = {"exec": guest, "delete": delete}
    start = len(log.calls)
    admissions: list[str] = []
    reap_first = rng.choice([False, True])
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            step = pool.submit(server.step, a, WRITE)
            assert guest.entered.wait(10)
            assert server.score(b) == final
            clock.now += server._ttl + rng.randint(1, 50)
            draining = (
                pool.submit(server.reap_stale) if reap_first else pool.submit(server.close, b)
            )
            assert delete.entered.wait(10)
            assert server.pending_envs == 1 and len(server._reservations) == 2
            assert not server.reap_stale()
            for op in rng.sample(["step", "score", "close"], 3):
                with pytest.raises(RLVREnvError) as gone:
                    if op == "step":
                        server.step(b, READ)
                    elif op == "score":
                        server.score(b)
                    else:
                        server.close(b)
                assert gone.value.status == 404
                admissions.append(op)
            guest.release.set()
            assert step.result(timeout=10)["done"] is False
            # Neither the long RPC nor another environment's teardown eats idle time.
            clock.now += server._ttl
            delete.release.set()
            assert not server.reap_stale() and set(server._envs) == {a}
            result = draining.result(timeout=10)
            assert result == (
                [b] if reap_first else {"ok": True, "env_id": b, "session_released": True}
            )
            # Keep a verified orphan for shutdown rather than expiring it. The
            # other witness lane is already reserved by A.
            lost = Wire(Case("close", "drop"), 500, True)
            with pytest.MonkeyPatch.context() as patch:
                assert lost.rollout(server, patch).reward == 2.0
            orphan = lost.replies["reset"]["env_id"]
            assert set(server._envs) == {a, orphan}
            log.gates["verify"] = verify
            scoring = pool.submit(server.score, a)
            assert verify.entered.wait(10)
            clock.now += rng.randint(1, 50)
            assert not server.reap_stale()
            creating = Barrier()
            log.gates["sessions"] = creating
            pending = pool.submit(server.reset, "toy")
            assert creating.entered.wait(10)
            stopping = pool.submit(server.stop)
            assert server._stop.wait(10)
            with pytest.raises(RLVREnvError) as closed:
                server.step(a, READ)
            assert closed.value.status == 410
            # Stop must visit the idle orphan even if its first close is busy.
            stopping.result(timeout=10)
            assert set(server._envs) == {a}
            creating.release.set()
            with pytest.raises(RLVREnvError) as stopped:
                pending.result(timeout=10)
            assert stopped.value.status == 503
            verify.release.set()
            score = scoring.result(timeout=10)
            assert score["env_id"] == a and score["reward"] == 2.0
        finally:
            for gate in log.gates.values():
                gate.release.set()
    assert log.calls[start:] == [
        "exec",
        "delete",
        "sessions",
        "exec",
        "diff",
        "verify",
        "diff",
        "verify",
        "sessions",
        "delete",
        "delete",
        "delete",
    ]
    log.drained(server)
    return [reap_first, admissions, score["reward"], final["reward"], log.calls]


def test_simulate(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = int(os.environ["RLVR_DST_SEED"])
    rng = random.Random(seed)
    clock = Clock()
    monkeypatch.setattr(env_server, "time", clock)
    # Assign stable worker identities in the same order as the pool's URL tie-break.
    workers.sort(key=lambda worker: worker.url)
    for index, worker in enumerate(workers):
        worker.node = f"loopback-{index + 1}"
    server = live._rlvr_server(tmp_path, problem, workers, live.PatchGuardGate())
    # Probe on explicit boundaries, not according to host CPU load.
    server._pool._ttl = 3600
    log = WorkerLog(server, workers, monkeypatch)
    # Start the real HTTP service but schedule reaping explicitly, not on a timer.
    server._pool.refresh(force=True)
    server._thread.start()
    try:
        trace = contention(server, log, clock, rng)
        trace.extend(campaign(server, log, clock, rng))
        trace.extend(race(server, log, clock, rng))
        trace.append(log.placement)
    finally:
        if server._thread.is_alive():
            server.stop()
    # One committed batch per actual verification, including lost score replies.
    db_path = tmp_path / "rlvr-ledger" / "ledger.sqlite3"
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as db:
        assert db.execute("SELECT count(*) FROM batches").fetchone() == (log.calls.count("verify"),)
    digest = hashlib.sha256(json.dumps(trace, allow_nan=False).encode()).hexdigest()
    Path(os.environ["RLVR_DST_OUTPUT"]).write_text(digest)
