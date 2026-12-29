"""Offline bridge tests, using the live-agent loopback worker pair."""

import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import test_live_agent_and_rlvr as live
from swarmlab.contracts import ProblemSpec
from swarmlab.rlvr import (
    RLVREnvClient,
    RLVREnvError,
    SamplingParams,
    SpotGPUGRPOBridge,
    TokenAlignmentError,
    TokenizedTrajectory,
    TokenizedTurn,
    VLLMPolicyClient,
    align_multiturn_tokens,
    build_grpo_group,
    to_skyrl_trajectory,
    to_verifiers_record,
)
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers


@pytest.fixture
def gpu() -> Iterator[tuple[VLLMPolicyClient, list[dict[str, Any]]]]:
    replies: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            assert self.headers["Authorization"] == "Bearer offline"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["return_token_ids"] is True and body["logprobs"] is True
            if not replies:
                self.send_error(503, "private diagnostic")
                return
            reply = replies.pop(0)
            expected = reply.pop("expected", DEFAULTS)
            assert {k: body[k] for k in expected} == expected
            self.send_response(reply.get("status", 200))
            if reply.get("status") == 302:
                self.send_header("Location", "/blocked")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            yield VLLMPolicyClient(url, "toy", token="offline", max_response_bytes=2048), replies
        finally:
            server.shutdown()
            thread.join()


DEFAULTS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
}


def _reply(prompt: list[int], **message: object) -> dict[str, Any]:
    choice = {
        "message": {"role": "assistant", **message},
        "token_ids": [3, 4],
        "logprobs": {"content": [{"logprob": -0.2}, {"logprob": -0.3}]},
    }
    return {"prompt_token_ids": prompt, "choices": [choice]}


def test_rollout(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[live.FakeWorker],
    gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]],
) -> None:
    policy, replies = gpu
    calls = [
        live.tool_call("read_file", path="value.txt"),
        live.tool_call("write_file", path="value.txt", content="6\n"),
    ]
    finish = '{"tool":"finish","args":{"summary":"six"}}'
    replies.append(_reply([1, 2], content=None, tool_calls=calls))
    replies.append(_reply([1, 2, 3, 4, 5, 6], content=finish))
    with live._rlvr_server(tmp_path, problem, workers, live.PatchGuardGate()) as server:
        client = RLVREnvClient(server.url, token=live.ENV_TOKEN)
        bridge = SpotGPUGRPOBridge(client, policy)
        row = bridge.rollout("toy")
        failed = bridge.rollout("toy")
        local = SpotGPUGRPOBridge(
            client, lambda _: TokenizedTurn({"content": finish}, (8,), (-0.5,)), lambda _: (1, 2)
        ).rollout("toy")
        assert client.health()["active_envs"] == 0
    assert local.token_ids == (1, 2, 8)
    assert row.reward == 2 and row.trainable
    assert row.token_ids == (1, 2, 3, 4, 5, 6, 3, 4)
    assert row.loss_mask == (0, 0, 1, 1, 0, 0, 1, 1)
    assert row.sampling_logprobs == (0, 0, -0.2, -0.3, 0, 0, -0.2, -0.3)
    assert [m["role"] for m in row.completion] == ["assistant", "tool", "tool", "assistant"]
    record = to_verifiers_record(row)
    sky = to_skyrl_trajectory(row)
    assert record["prompt_ids"] == [1, 2]
    for key, field in (
        ("completion_ids", "token_ids"),
        ("completion_logprobs", "sampling_logprobs"),
        ("completion_mask", "loss_mask"),
    ):
        values = list(getattr(row, field))
        assert sky[field] == values and record[key] == values[2:]
    assert failed.stop_reason == "policy_error" and not failed.completion
    assert not failed.trainable and failed.reward is None
    assert "private" not in json.dumps([to_verifiers_record(failed), to_skyrl_trajectory(failed)])
    assert build_grpo_group([row, failed, local]).advantages == (1, None, -1)


@pytest.mark.parametrize("bad", [None, {}, {"content": [{"logprob": -1}]}])
def test_bad_response(gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]], bad: object) -> None:
    policy, replies = gpu
    reply = _reply([1], content="x")
    reply["choices"][0]["logprobs"] = bad
    replies.append(reply)
    with pytest.raises(TokenAlignmentError):
        policy([])


@pytest.mark.parametrize("mask", [(0,), (0, True), (0, 2), (0, -1), (1, 1)])
def test_mask(mask: tuple[int, ...]) -> None:
    with pytest.raises(TokenAlignmentError):
        TokenizedTrajectory("x", (1,), (1, 2), (0, -1), mask)


@pytest.mark.parametrize("prob", [True, float("inf"), float("nan"), "1", 0.01])
def test_prob(prob: Any) -> None:
    with pytest.raises(TokenAlignmentError):
        TokenizedTurn({}, (1,), (prob,))


def test_alignment() -> None:
    for ids in ((True,), (-1,), (), (1, 2)):
        with pytest.raises(TokenAlignmentError):
            TokenizedTurn({}, ids, (-1,))
    with pytest.raises(TokenAlignmentError):
        TokenizedTrajectory("x", (1,), (1,), (-1,), (0,))
    turn = TokenizedTurn({}, (2,), (-1,), (1,))
    with pytest.raises(TokenAlignmentError):
        align_multiturn_tokens([turn, replace(turn, prompt_token_ids=(1, 3))])


def test_groups() -> None:
    row = TokenizedTrajectory("x", (1,), (1, 2), (0, -1), (0, 1), 1, True)
    assert build_grpo_group([row]).advantages == (0,)
    assert build_grpo_group([row, row]).advantages == (0, 0)
    assert build_grpo_group([row, replace(row, reward=2)]).advantages == (-1, 1)
    for other in (replace(row, task_id="y"), replace(row, prompt_token_ids=(3,), token_ids=(3, 2))):
        with pytest.raises(TokenAlignmentError):
            build_grpo_group([row, other])
        with pytest.raises(TokenAlignmentError):
            build_grpo_group([row, replace(other, reward=None, trainable=False)])
    assert build_grpo_group([]).advantages == ()
    with pytest.raises(TokenAlignmentError):
        replace(row, reward=None)
    with pytest.raises(TokenAlignmentError):
        replace(row, trainable=False)
    with pytest.raises(TokenAlignmentError):
        replace(row, sampling_logprobs=(0, 0.01))


@pytest.fixture
def env() -> Mock:
    client = Mock(spec=RLVREnvClient)
    client.reset.return_value = {"env_id": "e", "system_prompt": "s", "observation": "o"}
    client.step.return_value = {"done": True}
    client.score.return_value = {
        "env_id": "e",
        "trainable": True,
        "reward": 9,
        "frontier_reward": 9,
        "learning_reward": 2,
    }
    return client


def test_sampling(env: Mock, gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]]) -> None:
    policy, replies = gpu
    with pytest.raises(ValueError):
        SamplingParams(top_k=3)
    policy.sampling_params = SamplingParams(temperature=0.7, processed_logprobs=True)
    expected = {**DEFAULTS, "temperature": 0.7, "logprobs_mode": "processed_logprobs"}
    reply = {**_reply([1], content="x"), "expected": expected}
    replies.extend([reply.copy(), {**reply, "logprobs_mode": "processed_logprobs"}])
    bridge = SpotGPUGRPOBridge(env, policy)
    assert bridge.rollout("x").stop_reason == "policy_error"
    row = bridge.rollout("x")
    assert row.reward == 2 and row.sampling_params == policy.sampling_params


@pytest.mark.parametrize("status", [300, 302, 400, 429, 503, "oversize", "nan"])
def test_policy_failure(
    env: Mock, gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]], status: int | str
) -> None:
    policy, replies = gpu
    reply = _reply([1], content="private")
    if status == "oversize":
        reply["padding"] = "x" * 2049
    elif status == "nan":
        reply["choices"][0]["logprobs"]["content"][0]["logprob"] = float("nan")
    else:
        reply["status"] = status
    replies.extend([reply, _reply([1], content="ok")])
    bridge = SpotGPUGRPOBridge(env, policy)
    row = bridge.rollout("x")
    assert row.stop_reason == "policy_error" and not row.trainable and row.reward is None
    assert "private" not in json.dumps(to_verifiers_record(row))
    assert build_grpo_group([row, row]).advantages == (None, None)
    assert build_grpo_group([row, bridge.rollout("x")]).advantages == (None, 0)


@pytest.mark.parametrize("prompt", [[9], [1, 3, 4]])
def test_drift(
    env: Mock, gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]], prompt: list[int]
) -> None:
    policy, replies = gpu
    env.step.return_value = {"done": False, "observation": "next"}
    replies.extend([_reply([1], content="a"), _reply(prompt, content="b")])
    row = SpotGPUGRPOBridge(env, policy).rollout("x")
    assert row.stop_reason == "token_alignment_error" and row.reward is None
    assert row.token_ids == (1, 3, 4) and len(row.completion) == 1
    env.close.assert_called_once_with("e")


@pytest.mark.parametrize("allow", [True, False])
def test_truncation(
    env: Mock, gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]], allow: bool
) -> None:
    policy, replies = gpu
    env.step.side_effect = [{"done": False}, {"done": True}]
    for prompt, reason in (([1], "length"), ([1, 3, 4, 5], "stop")):
        reply = _reply(prompt, content="a")
        reply["choices"][0]["finish_reason"] = reason
        replies.append(reply)
    row = SpotGPUGRPOBridge(env, policy, train_on_truncated=allow).rollout("x")
    assert row.trainable is allow and row.reward == (2 if allow else None)
    assert row.stop_reason == ("scored" if allow else "truncated")
    info = to_verifiers_record(row)["info"]
    assert info == to_skyrl_trajectory(row)["metadata"]
    assert isinstance(info, dict) and info["finish_reasons"] == ["length", "stop"]
    assert info["sampling_params"] == DEFAULTS


def test_error_sources(env: Mock) -> None:
    bridge = SpotGPUGRPOBridge(env, Mock(side_effect=OSError("private")))
    assert bridge.rollout("x").stop_reason == "policy_error"
    bridge.policy = lambda _: TokenizedTurn({"content": "x"}, (2,), (-1,), (1,))
    env.score.return_value = {"trainable": False}
    assert bridge.rollout("x").stop_reason == "env_untrainable"
    env.score.side_effect = RLVREnvError("offline", 503)
    assert bridge.rollout("x").stop_reason == "infrastructure_error"
    env.score.side_effect = RLVREnvError("bug", 400)
    with pytest.raises(RLVREnvError):
        bridge.rollout("x")
