"""Regression tests for policy isolation and request-time sampling metadata."""

from typing import Any
from unittest.mock import Mock

from swarmlab.rlvr import (
    SamplingParams,
    SpotGPUGRPOBridge,
    TokenizedTurn,
    VLLMPolicyClient,
    build_grpo_group,
    to_verifiers_record,
)
from test_rlvr_spot_gpu_bridge import _reply
from test_rlvr_spot_gpu_bridge import env as env
from test_rlvr_spot_gpu_bridge import gpu as gpu


def test_backend_failure_is_local_to_rollout(env: Mock) -> None:
    good = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,))
    bridge = SpotGPUGRPOBridge(env, Mock(side_effect=[RuntimeError("backend"), good]))
    failed = bridge.rollout("x")
    env.close.assert_called_once_with("e")
    healthy = bridge.rollout("x")
    assert failed.stop_reason == "policy_error" and failed.reward is None
    assert not failed.trainable and healthy.trainable
    assert build_grpo_group([failed, healthy]).advantages == (None, 0)


def test_invalid_turn_is_not_prompt_drift(env: Mock) -> None:
    def invalid(_: object) -> TokenizedTurn:
        return TokenizedTurn({"content": "bad"}, (2,), (0.5,), (1,))

    assert SpotGPUGRPOBridge(env, invalid).rollout("x").stop_reason == "policy_error"
    env.step.return_value = {"done": False, "observation": "next"}
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,))
    row = SpotGPUGRPOBridge(env, lambda _: turn).rollout("x")
    assert row.stop_reason == "token_alignment_error"


def test_sampling_snapshot(env: Mock, gpu: tuple[VLLMPolicyClient, list[dict[str, Any]]]) -> None:
    policy, replies = gpu
    first = policy.sampling_params
    second = SamplingParams(top_k=3, processed_logprobs=True)
    replies.append(_reply([1], content="a"))
    replies.append(
        {
            **_reply([1, 3, 4, 5], content="b"),
            "expected": second.payload(),
            "logprobs_mode": "processed_logprobs",
        }
    )

    def step(*args: object, **kwargs: object) -> dict[str, bool]:
        policy.sampling_params = second
        return {"done": not replies}

    env.step.side_effect = step
    row = SpotGPUGRPOBridge(env, policy).rollout("x")
    assert row.trainable and row.sampling_params is None
    assert row.turn_sampling_params == (first, second)
    info = to_verifiers_record(row)["info"]
    assert isinstance(info, dict)
    assert info["turn_sampling_params"] == [first.payload(), second.payload()]
