"""RLVR environment protocol on the running server: idle clock and lost environments."""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

import test_live_agent_and_rlvr as live
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import ProblemSpec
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
    return cast(str, server.reset("toy")["env_id"])


def during(monkeypatch: pytest.MonkeyPatch, name: str, effect: Callable[[], object]) -> None:
    """Run ``effect`` inside one worker call, before the call is made."""
    original = getattr(RemoteWorkerClient, name)

    def call(self: RemoteWorkerClient, *args: Any, **kwargs: Any) -> Any:
        effect()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RemoteWorkerClient, name, call)


# -- the idle clock starts at the end of an operation ----------------------------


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
        assert server.reap_stale() == []
        clock.now += 900
        assert server.reap_stale() == []
        clock.now += 1
        assert server.reap_stale() == [eid]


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
