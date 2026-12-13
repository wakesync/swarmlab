"""Offline bridge tests, using the live-agent loopback worker pair."""

import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import test_live_agent_and_rlvr as live
from swarmlab.contracts import ProblemSpec
from swarmlab.rlvr import (
    RLVREnvClient,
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
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(replies.pop(0)).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            yield VLLMPolicyClient(url, "toy", token="offline"), replies
        finally:
            server.shutdown()
            thread.join()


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


@pytest.mark.parametrize("prob", [True, float("inf"), float("nan"), "1"])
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
