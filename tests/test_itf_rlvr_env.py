"""One RLVR environment: Quint relation, replay, and the same decisions on the running server.

The history is an observer written apart from the spec and never read by the reducer.
"""

import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

import test_live_agent_and_rlvr as live
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import ProblemSpec
from swarmlab.contracts.ledger_db import LedgerUnavailableError
from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.rlvr_env import Env, transition
from swarmlab.harness.live_agent import RemoteWorkerClient, WorkerError
from swarmlab.rlvr import (
    RLVREnvClient,
    RLVREnvError,
    RLVREnvServer,
    SpotGPUGRPOBridge,
    TokenizedTurn,
    build_grpo_group,
    env_server,
    verifiers_rollout_adapter,
)
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/rlvr_env_protocol.qnt"
# The server cannot see a lost reply, and both close and stop only mark the environment.
SAME = {"step_lost": "step_ok", "commit_lost": "commit", "stop": "close"}
STEPPED = ("step_ok", "step_lost", "step_finish")
COMMITTED = ("commit", "commit_lost")
ENDS = {
    "guest": STEPPED,
    "diff": ("diff_ok", "diff_final"),
    "verify": ("verified",),
    "publish": COMMITTED,
    "delete": ("deleted",),
}
OPS = (
    *("tick", "step", "score", "fail", "close", "stop", "drain", "reap"),
    *(op for ops in ENDS.values() for op in ops),
)


@dataclass(frozen=True)
class History:
    calls: frozenset[str] = frozenset()
    ran: int = 0
    ended: bool = False
    shut: bool = False
    stopped: bool = False
    idle: bool = False
    verified: int = 0
    commits: int = 0
    deletes: int = 0
    confirmed: bool = False
    lost: str = ""
    repeated: bool = False
    late: bool = False
    forgot: bool = False
    early: bool = False
    reaped: bool = False
    left: bool = False


def observe(h: History, before: Env, op: str, after: Env) -> History:
    """What an accepted event did to the outside world."""
    finished = op == "fail" or op in ENDS.get(before.call, ())
    started = after.call if after.call and (after.call != before.call or not finished) else ""
    if op in ("tick", "close", "stop"):
        started = ""
    calls = h.calls - {before.call if finished else ""} | {started} - {""}
    if op == "tick":
        return replace(h, idle=h.idle or not h.calls)
    if op in ("close", "stop"):
        return replace(h, shut=True, stopped=h.stopped or op == "stop")
    if op in ("drain", "reap"):
        h = replace(h, calls=calls, shut=True, deletes=min(2, h.deletes + 1))
        return replace(h, reaped=True, early=h.early or not h.idle) if op == "reap" else h
    h = replace(h, calls=calls, idle=False)
    if op == "step":
        ran = started == "guest"
        return replace(
            h,
            lost="",
            repeated=h.repeated or (ran and h.lost == "step"),
            late=h.late or (ran and (h.shut or h.ended)),
        )
    if op == "score":
        return replace(
            h,
            lost="",
            ended=True,
            late=h.late or (bool(started) and h.shut),
            forgot=h.forgot or (bool(started) and h.confirmed),
        )
    if op in STEPPED:
        ran_twice = min(2, h.ran + 1)
        ended = h.ended or op == "step_finish" or ran_twice == 2
        return replace(h, ran=ran_twice, ended=ended, lost="step" if op == "step_lost" else h.lost)
    if op in COMMITTED:
        lost = "score" if op == "commit_lost" else h.lost
        return replace(h, commits=min(2, h.commits + 1), confirmed=True, lost=lost)
    if op == "verified":
        return replace(h, verified=min(2, h.verified + 1))
    if op == "diff_final":
        return replace(h, confirmed=True)
    return replace(h, left=h.left or (op == "fail" and before.call == "delete"))


type World = tuple[Env, History]


def invariants(world: World) -> dict[str, bool]:
    s, h = world
    return {
        "inv_one_rpc": len(h.calls) <= 1,
        "inv_no_late_work": not h.late,
        "inv_one_evidence": h.commits <= h.verified <= 1,
        "inv_score_kept": not h.forgot,
        "inv_no_early_reap": not h.early,
        "inv_one_delete": h.deletes == int(not s.registered),
    }


WITNESSES: dict[str, Callable[[Env, History], bool]] = {
    "repeatedStep": lambda s, h: h.repeated,
    "lostScore": lambda s, h: h.lost == "score",
    "ledgerRetry": lambda s, h: s.evidence == "pending" and not s.call and s.registered,
    "closeWaits": lambda s, h: s.closing and s.call in ("diff", "verify", "publish"),
    "stopDuringStep": lambda s, h: h.stopped and s.call == "guest",
    "reaped": lambda s, h: h.reaped,
    "remoteLeft": lambda s, h: h.left,
}
FAULTS = {
    "unlocked": "inv_one_rpc",
    "closing": "inv_no_late_work",
    "thaw": "inv_no_late_work",
    "reverify": "inv_one_evidence",
    "forget": "inv_score_kept",
    "clock": "inv_no_early_reap",
    "twice": "inv_one_delete",
}


class Machine:
    """The production reducer with two turns, plus the observer."""

    def initial(self) -> World:
        return Env(), History()

    def actions(self, state: World) -> Iterable[str]:
        return OPS

    def edge(self, state: World, op: str) -> tuple[bool, World]:
        s, h = state
        out = transition(s, SAME.get(op, op), limit=2)
        return out.accepted, (out.post, observe(h, s, op, out.post) if out.accepted else h)

    def step(self, state: World, action: str) -> World:
        return self.edge(state, action)[1]

    def project(self, state: World) -> dict[str, object]:
        s, h = state
        return {"s": dict(vars(s)), "h": dict(vars(h)) | {"calls": {"#set": sorted(h.calls)}}}


def quint(*args: str, spec: Path = SPEC, steps: int = 40) -> int:
    path = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert path, "Quint not installed"
    command = [path, "run", str(spec), "--backend=rust", "--n-threads=1", "--seed=35"]
    return subprocess.run(
        [*command, f"--max-steps={steps}", "--verbosity=0", *args], timeout=90, check=False
    ).returncode


def literal(value: object) -> str:
    if isinstance(value, dict):
        fields = cast(dict[str, object], value)
        if "#set" in fields:
            return "Set(" + ",".join(map(literal, cast(list[object], fields["#set"]))) + ")"
        return "{" + ",".join(f"{k}: {literal(v)}" for k, v in fields.items()) + "}"
    return json.dumps(value)


def reachable() -> dict[World, dict[str, tuple[bool, World]]]:
    machine = Machine()
    table: dict[World, dict[str, tuple[bool, World]]] = {}
    todo = [machine.initial()]
    while todo:
        state = todo.pop()
        if state in table:
            continue
        table[state] = {op: machine.edge(state, op) for op in OPS}
        todo.extend(post for _, post in table[state].values())
    return table


def test_parity(tmp_path: Path) -> None:
    """Every event at every reachable state: same acceptance and post-state as Quint."""
    table = reachable()
    machine = Machine()
    for state in table:
        checks = invariants(state)
        assert all(checks.values()), (state, checks)
    for name, seen in WITNESSES.items():
        assert any(seen(*state) for state in table), name
    assert len(table) == 635
    assert sum(accepted for row in table.values() for accepted, _ in row.values()) == 1391

    states = list(table)
    for start in range(0, len(states), 100):
        chunk = states[start : start + 100]
        sources = ",".join(literal(machine.project(state)) for state in chunk)
        oracle = tmp_path / SPEC.name
        oracle.write_text(
            SPEC.read_text().rsplit("}", 1)[0]
            + f"""
  var rows: List[Set[Edge]]
  action exportRows = all {{ init, rows' = [{sources}].foldl([],
    (acc, x) => acc.append(relation(x.s, x.h, "none"))) }}
  action hold = all {{ s' = s, h' = h, rows' = rows }}
}}
"""
        )
        out = tmp_path / "rows.json"
        args = ("--init=exportRows", "--step=hold", "--max-samples=1", f"--out-itf={out}")
        assert quint(*args, spec=oracle, steps=1) == 0
        rows = json.loads(
            out.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
        )["states"][0]["rows"]
        assert len(rows) == len(chunk)
        for state, row in zip(chunk, rows, strict=True):
            actual: dict[str, object] = {}
            for edge in row["#set"]:
                edge["h"]["calls"]["#set"].sort()
                assert edge["op"] not in actual
                actual[edge["op"]] = (edge["accepted"], {"s": edge["s"], "h": edge["h"]})
            expected = {op: (ok, machine.project(post)) for op, (ok, post) in table[state].items()}
            assert actual == expected, state


def test_replay(tmp_path: Path) -> None:
    traces = f"--out-itf={tmp_path}/trace_{{seq}}.json"
    assert quint("--max-samples=100", "--n-traces=100", traces) == 0
    paths = sorted(tmp_path.glob("*.json"))
    assert len(paths) == 100
    states: list[World] = []
    for path in paths:
        replay_itf_trace(Machine(), path.read_text(), visit=states.append)
    assert len(states) == 4100
    for name, seen in WITNESSES.items():
        assert any(seen(*state) for state in states), name


@pytest.mark.parametrize(("fault", "invariant"), FAULTS.items())
def test_fault_is_rejected(tmp_path: Path, fault: str, invariant: str) -> None:
    path = tmp_path / "fault.json"
    args = (f"--step={fault}", f"--invariant={invariant}", f"--out-itf={path}")
    assert quint("--max-samples=2000", *args) == 1
    valid: list[World] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(Machine(), path.read_text(), visit=valid.append)
    assert len(valid) >= 2


def test_lost_replies_look_the_same_to_the_server() -> None:
    for (state, _), row in reachable().items():
        for lost, normal in (("step_lost", "step_ok"), ("commit_lost", "commit")):
            assert row[lost][0] == row[normal][0], state
            assert row[lost][1][0] == row[normal][1][0], state


FIVE = {"tool": "write_file", "args": {"path": "value.txt", "content": "5\n"}}
NOOP = {"tool": "bash", "args": {"cmd": "true"}}
FINISH = '{"tool":"finish","args":{"summary":"done"}}'


class Clock:
    """time for env_server only: monotonic moves when a test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(env_server, "time", fake)
    return fake


def make_server(root: Path, problem: ProblemSpec, workers: list[live.FakeWorker]) -> RLVREnvServer:
    return live._rlvr_server(root, problem, workers, PatchGuardGate())


def reset(server: RLVREnvServer) -> str:
    eid = cast(str, server.reset("toy")["env_id"])
    # The field default is the real clock, bound at import. Start on the test's clock.
    server._envs[eid].touched = env_server.time.monotonic()
    return eid


def during(monkeypatch: pytest.MonkeyPatch, name: str, effect: Callable[[], object]) -> None:
    """Run ``effect`` inside one worker call, before the call is made."""
    original = getattr(RemoteWorkerClient, name)

    def call(self: RemoteWorkerClient, *args: Any, **kwargs: Any) -> Any:
        effect()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RemoteWorkerClient, name, call)


# -- the idle clock starts at the end of an operation ----------------------------


def expires_after_ttl(server: RLVREnvServer, eid: str, clock: Clock) -> None:
    assert server.reap_stale() == []
    clock.now += 900
    assert server.reap_stale() == []
    clock.now += 1
    assert server.reap_stale() == [eid]


def test_long_step_is_not_idle(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
) -> None:
    def longer_than_ttl() -> None:
        clock.now += 901

    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        with monkeypatch.context() as patch:
            during(patch, "exec", longer_than_ttl)
            assert server.step(eid, NOOP)["done"] is False
        expires_after_ttl(server, eid, clock)


def test_long_failed_step_is_not_idle(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
) -> None:
    def refused(*args: object, **kwargs: object) -> None:
        clock.now += 901
        raise WorkerError("not started", status=400)

    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        with monkeypatch.context() as patch:
            patch.setattr(RemoteWorkerClient, "exec", refused)
            with pytest.raises(RLVREnvError) as caught:
                server.step(eid, NOOP)
        assert caught.value.status == 502 and server.reap_stale() == []


def test_long_score_can_be_fetched_again(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
) -> None:
    def longer_than_ttl() -> None:
        clock.now += 30_000

    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        server.step(eid, FIVE)
        with monkeypatch.context() as patch:
            during(patch, "verify", longer_than_ttl)
            scored = server.score(eid)
        assert scored["verdict"] == "pass" and server.reap_stale() == []
        clock.now += 800
        assert server.score(eid) == scored
        clock.now += 800  # The repeated score restarted the idle time.
        assert server.reap_stale() == []
        assert sum(len(w.verifies) for w in workers) == 1


@pytest.mark.parametrize("fails", [False, True])
def test_slow_end_of_a_step_is_not_idle(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    fails: bool,
) -> None:
    """Recording the step is still part of it, also when recording raises."""
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        env = server._envs[eid]
        scrub = env_server._scrub

        def slow(*args: Any) -> str:
            assert env.lock.locked() and env.turns == 1
            clock.now += 901
            if fails:
                raise RuntimeError("bug")
            return scrub(*args)

        with monkeypatch.context() as patch:
            patch.setattr(env_server, "_scrub", slow)
            if fails:
                with pytest.raises(RuntimeError):
                    server.step(eid, NOOP)
            else:
                assert server.step(eid, NOOP)["info"] == {
                    "tool": "bash",
                    "ok": True,
                    "exit_code": 0,
                    "turn": 1,
                }
        expires_after_ttl(server, eid, clock)


def test_slow_end_of_a_score_is_not_idle(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
) -> None:
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        server.step(eid, FIVE)
        env = server._envs[eid]
        advance = env.reservation.advance

        def slow(op: str) -> None:
            if op == "finish":
                assert env.protocol.evidence == "scored"  # The last call has already ended.
                clock.now += 901
            advance(op)

        with monkeypatch.context() as patch:
            patch.setattr(env.reservation, "advance", slow)
            assert server.score(eid)["verdict"] == "pass"
        expires_after_ttl(server, eid, clock)


@pytest.mark.parametrize("case", ["empty", "diff", "ledger"])
def test_long_score_without_a_receipt_is_not_idle(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    case: str,
) -> None:
    """An empty diff, a diff that fails with 502 and a ledger that fails with 503."""

    def unavailable(*args: object, **kwargs: object) -> None:
        clock.now += 901
        if case == "diff":
            raise WorkerError("offline", status=502)
        raise LedgerUnavailableError("ledger_unavailable")

    def longer_than_ttl() -> None:
        clock.now += 901

    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        env = server._envs[eid]
        first: dict[str, object] | None = None
        if case != "empty":
            server.step(eid, FIVE)
        with monkeypatch.context() as patch:
            if case == "empty":
                during(patch, "diff", longer_than_ttl)
                first = server.score(eid)
                assert first["status"] == "no_patch" and first["reward"] == 0.0
            else:
                target = RemoteWorkerClient if case == "diff" else env_server
                patch.setattr(
                    target, "diff" if case == "diff" else "record_live_attempt", unavailable
                )
                with pytest.raises(RLVREnvError) as caught:
                    server.score(eid)
                assert caught.value.status == (502 if case == "diff" else 503)
        assert server.reap_stale() == []
        clock.now += 900
        assert server.reap_stale() == []
        pending = env.pending
        assert (pending is not None) == (case == "ledger")
        scored = server.score(eid)
        if case == "empty":
            assert scored == first
        else:
            assert scored["verdict"] == "pass"
            assert sum(len(w.verifies) for w in workers) == 1
        if pending is not None:
            assert scored["receipt_id"] == pending.receipt.receipt_id
        expires_after_ttl(server, eid, clock)


class ReleaseProbe:
    """env.lock that notes the state other threads see from the moment it is free."""

    def __init__(self, env: env_server.EnvSession) -> None:
        self._env = env
        self._inner = env.lock
        self.seen: list[tuple[str, float]] = []

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._inner.acquire(blocking, timeout)

    def release(self) -> None:
        self.seen.append((self._env.protocol.call, self._env.touched))
        self._inner.release()


@pytest.mark.parametrize("name", ["exec", "diff"])
def test_failed_call_is_settled_before_the_lock_is_free(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    name: str,
) -> None:
    """Otherwise the next operation starts first and loses its call to this cleanup."""

    def refused(*args: object, **kwargs: object) -> None:
        clock.now += 901
        raise WorkerError("not started", status=429)

    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        env = server._envs[eid]
        probe = ReleaseProbe(env)
        cast(Any, env).lock = probe
        monkeypatch.setattr(RemoteWorkerClient, name, refused)
        with pytest.raises(RLVREnvError) as caught:
            server.step(eid, NOOP) if name == "exec" else server.score(eid)
        assert caught.value.status == 502
        assert probe.seen == [("", clock.now)]


def test_reaper_checks_again_after_it_got_the_lock(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
) -> None:
    """A step between the reaper's selection and its lock keeps the environment."""
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        clock.now += 901
        close = server._close
        used: list[str] = []

        def used_meanwhile(env_id: str, *, only_if_stale: bool) -> bool:
            server.step(env_id, NOOP)
            used.append(env_id)
            return close(env_id, only_if_stale=only_if_stale)

        with monkeypatch.context() as patch:
            patch.setattr(server, "_close", used_meanwhile)
            assert server.reap_stale() == []
        assert used == [eid]  # It was selected as stale.
        assert eid in server._envs and sum(len(w.sessions) for w in workers) == 1
        expires_after_ttl(server, eid, clock)


def test_closing_environment_is_reaped_at_once(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
) -> None:
    inside, resume = threading.Event(), threading.Event()

    def hold() -> None:
        inside.set()
        assert resume.wait(30)

    during(monkeypatch, "exec", hold)
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        stepper = threading.Thread(target=server.step, args=(eid, NOOP))
        stepper.start()
        try:
            assert inside.wait(30)
            with pytest.raises(RLVREnvError) as busy:
                server.close(eid)
            assert busy.value.status == 409
        finally:
            resume.set()
            stepper.join(30)
        assert server.reap_stale() == [eid]


# -- one lost environment does not abort a batch ---------------------------------


def bridge(server: RLVREnvServer, before: Callable[[], object]) -> SpotGPUGRPOBridge:
    def policy(_: object) -> TokenizedTurn:
        before()
        return TokenizedTurn({"content": FINISH}, (2,), (-0.5,), (1,))

    return SpotGPUGRPOBridge(RLVREnvClient(server.url, token=live.ENV_TOKEN), policy)


def test_full_server_and_reaped_environment_keep_the_group(
    tmp_path: Path, problem: ProblemSpec, workers: list[live.FakeWorker]
) -> None:
    with make_server(tmp_path, problem, workers) as server:
        good = bridge(server, lambda: None).rollout("toy")

        def reap() -> None:
            for env in server._envs.values():
                env.touched -= 10_000
            assert len(server.reap_stale()) == 1

        reaped = bridge(server, reap).rollout("toy")
        server._max_envs = 1
        held = reset(server)
        full = bridge(server, lambda: None).rollout("toy")
        server.close(held)
        with pytest.raises(RLVREnvError) as unknown:
            bridge(server, lambda: None).rollout("absent")
        assert unknown.value.status == 404
    assert good.trainable and good.reward == 0.0
    for lost in (reaped, full):
        assert lost.stop_reason == "infrastructure_error"
        assert lost.reward is None and not lost.trainable
    assert build_grpo_group([reaped, good, full]).advantages == (None, 0, None)


@pytest.mark.parametrize("status", [400, 401, 404, 409, 410, 413, 422, 429, 500, 502, 503])
@pytest.mark.parametrize("call", ["reset", "step", "score"])
def test_adapter_status_contract(call: str, status: int) -> None:
    client = Mock(spec=RLVREnvClient)
    client.reset.return_value = {"env_id": "e", "system_prompt": "s", "observation": "o"}
    client.step.return_value = {"done": True}
    getattr(client, call).side_effect = RLVREnvError("failed", status)
    masked = status >= 500 or status == 429 or (call != "reset" and status in (404, 409, 410))
    if masked:
        row = verifiers_rollout_adapter(client, "toy", lambda _: FINISH)
        assert row["reward"] is None and row["trainable"] is False
        assert cast(dict[str, object], row["info"])["status"] == status
        assert row["env_id"] == (None if call == "reset" else "e")
    else:
        with pytest.raises(RLVREnvError) as caught:
            verifiers_rollout_adapter(client, "toy", lambda _: FINISH)
        assert caught.value.status == status
    assert client.close.call_count == (call != "reset")


# -- every decision of the reducer, seen from outside ----------------------------


@dataclass
class Calls:
    """Remote calls that reached the harness, each with the reducer's call at that time."""

    seen: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])

    def names(self) -> list[str]:
        return [name for name, _ in self.seen]


def watch(server: RLVREnvServer, eid: str, monkeypatch: pytest.MonkeyPatch) -> Calls:
    calls = Calls()
    env = server._envs[eid]
    for method, name in (
        ("exec", "guest"),
        ("diff", "diff"),
        ("verify", "verify"),
        ("delete_session", "delete"),
    ):

        def note(name: str = name) -> None:
            calls.seen.append((name, env.protocol.call))

        during(monkeypatch, method, note)
    record = env_server.record_live_attempt

    def publish(*args: Any, **kwargs: Any) -> Any:
        calls.seen.append(("publish", env.protocol.call))
        return record(*args, **kwargs)

    monkeypatch.setattr(env_server, "record_live_attempt", publish)
    return calls


def test_remote_calls_follow_the_reducer(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        env = server._envs[eid]
        calls = watch(server, eid, monkeypatch)
        assert server.step(eid, FIVE)["done"] is False
        scored = server.score(eid)
        assert scored["verdict"] == "pass" and scored["reward"] == 2.0
        over = server.step(eid, NOOP)
        assert over["done"] is True and over["info"] == {"turn": 1, "error": "episode_done"}
        assert server.score(eid) == scored
        assert server.close(eid)["session_released"] is True
        assert env.protocol == Env(1, True, "", "scored", True, False)
    order = ["guest", "diff", "verify", "publish", "delete"]
    assert calls.seen == [(name, name) for name in order]


def test_failures_keep_evidence_and_free_the_environment(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        server.step(eid, FIVE)
        env = server._envs[eid]
        with monkeypatch.context() as patch:
            patch.setattr(env.toolbox, "execute", Mock(side_effect=RuntimeError("bug")))
            with pytest.raises(RuntimeError):
                server.step(eid, NOOP)
        assert env.protocol == Env(turns=1)
        calls = watch(server, eid, monkeypatch)
        with monkeypatch.context() as patch:
            offline = Mock(side_effect=WorkerError("offline", status=502))
            patch.setattr(RemoteWorkerClient, "diff", offline)
            with pytest.raises(RLVREnvError) as caught:
                server.score(eid)
        assert caught.value.status == 502 and env.protocol == Env(turns=1, frozen=True)
        assert cast(dict[str, object], server.step(eid, NOOP)["info"])["error"] == "episode_done"
        with monkeypatch.context() as patch:
            busy = Mock(side_effect=LedgerUnavailableError("ledger_unavailable"))
            patch.setattr(env_server, "record_live_attempt", busy)
            for _ in range(2):
                with pytest.raises(RLVREnvError) as caught:
                    server.score(eid)
                assert caught.value.status == 503
            keys = [call.kwargs["publication_id"] for call in busy.call_args_list]
        assert env.protocol.evidence == "pending" and env.pending is not None
        assert keys == [env.pending.publication_id] * 2
        assert server.score(eid)["verdict"] == "pass"
        assert calls.names() == ["diff", "verify", "publish"]
        assert sum(len(w.verifies) for w in workers) == 1


@pytest.mark.parametrize("shutdown", ["close", "stop"])
@pytest.mark.parametrize("held", ["exec", "verify"])
def test_shutdown_waits_for_the_running_call(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    held: str,
    shutdown: str,
) -> None:
    inside, resume = threading.Event(), threading.Event()
    results: list[dict[str, object]] = []

    def hold() -> None:
        inside.set()
        assert resume.wait(30)

    server = make_server(tmp_path, problem, workers)
    server.start()
    try:
        eid = reset(server)
        server.step(eid, FIVE)
        env = server._envs[eid]
        calls = watch(server, eid, monkeypatch)
        during(monkeypatch, held, hold)
        act = (lambda: server.score(eid)) if held == "verify" else lambda: server.step(eid, NOOP)
        worker = threading.Thread(target=lambda: results.append(act()))
        worker.start()
        try:
            assert inside.wait(30)
            if shutdown == "stop":
                server.stop()
            else:
                with pytest.raises(RLVREnvError) as busy:
                    server.close(eid)
                assert busy.value.status == 409
            assert env.closing and env.reservation.state.closing
            for refused in (lambda: server.step(eid, NOOP), lambda: server.score(eid)):
                with pytest.raises(RLVREnvError) as gone:
                    refused()
                assert gone.value.status == 410
            assert "delete" not in calls.names()
            assert server.reap_stale() == [] and "delete" not in calls.names()
        finally:
            resume.set()
            worker.join(30)
        assert len(results) == 1
        if shutdown == "close":
            assert server.reap_stale() == [eid]
        assert calls.names().count("delete") == 1 and not env.protocol.registered
        assert not server._envs and all(not w.sessions for w in workers)
    finally:
        if server._thread.is_alive():
            server.stop()


@pytest.mark.parametrize("released", [False, True])
@pytest.mark.parametrize("name", ["step", "score"])
def test_operation_that_got_the_lock_after_close_is_refused(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    name: str,
    released: bool,
) -> None:
    """The check under the registry lock counts, not the earlier lookup.

    The close either finished or gave up on a busy environment that is still registered.
    """
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        env = server._envs[eid]
        calls = watch(server, eid, monkeypatch)
        lookup = server._get

        def closed_meanwhile(env_id: object) -> env_server.EnvSession:
            found = lookup(env_id)
            if released:
                server.close(eid)
            else:
                assert env.lock.acquire(timeout=5)
                with pytest.raises(RLVREnvError, match="retry close"):
                    server.close(eid)
                env.lock.release()
            clock.now += 5
            return found

        before = env.touched
        with monkeypatch.context() as patch:
            patch.setattr(server, "_get", closed_meanwhile)
            with pytest.raises(RLVREnvError, match="environment closed") as gone:
                server.step(eid, NOOP) if name == "step" else server.score(eid)
        assert gone.value.status == 410 and not env.lock.locked()
        assert env.touched == before  # A refused operation is no use of the environment.
        assert calls.names() == (["delete"] if released else [])
        assert server.reap_stale() == ([] if released else [eid])


def test_failed_delete_is_not_repeated(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with make_server(tmp_path, problem, workers) as server:
        eid = reset(server)
        env = server._envs[eid]
        delete = Mock(side_effect=WorkerError("offline"))
        monkeypatch.setattr(RemoteWorkerClient, "delete_session", delete)
        assert server.close(eid)["session_released"] is False
        with pytest.raises(RLVREnvError) as gone:
            server.close(eid)
        assert gone.value.status == 404 and server.reap_stale() == []
        assert delete.call_count == 1 and env.protocol.call == ""
        assert not server._reservations and all(not n.inflight for n in server._pool.nodes)


def test_turn_limit_and_finish_freeze_the_episode(
    tmp_path: Path, problem: ProblemSpec, workers: list[live.FakeWorker]
) -> None:
    with make_server(tmp_path, problem, workers) as server:
        server._limits = live.AgentLimits(max_turns=2)
        first, second = reset(server), reset(server)
        assert server.step(first, NOOP)["done"] is False
        last = server.step(first, NOOP)
        assert last["done"] is True
        assert cast(dict[str, object], last["info"])["truncated"] is True
        done = server.step(second, {"tool": "finish", "args": {"summary": "x"}})
        info = cast(dict[str, object], done["info"])
        assert done["done"] is True and info["finished"] is True and "truncated" not in info
        for eid, turns in ((first, 2), (second, 1)):
            over = cast(dict[str, object], server.step(eid, NOOP)["info"])
            assert over == {"turn": turns, "error": "episode_done"}
        assert server.score(first)["status"] == "no_patch"
        assert server._envs[first].protocol.evidence == "scored"
