"""Regression tests for policy isolation and request-time sampling metadata."""

from typing import Any
from unittest.mock import Mock, patch

import pytest

from swarmlab.rlvr import (
    SamplingParams,
    SpotGPUGRPOBridge,
    TokenizedTurn,
    VLLMPolicyClient,
    build_grpo_group,
    to_verifiers_record,
)
from swarmlab.rlvr.env_server import verifiers_rollout_adapter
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


def test_encoder_failure_is_local_to_rollout(env: Mock) -> None:
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,))
    encoder = Mock(side_effect=[RuntimeError("encoder"), (1,)])
    bridge = SpotGPUGRPOBridge(env, lambda _: turn, encode_observation=encoder)
    failed = bridge.rollout("x")
    env.close.assert_called_once_with("e")
    env.step.assert_not_called()
    healthy = bridge.rollout("x")
    assert failed.stop_reason == "observation_encoding_error" and failed.reward is None
    assert not failed.trainable and healthy.trainable
    assert build_grpo_group([failed, healthy]).advantages == (None, 0)


@pytest.mark.parametrize("ids", [[1], (-1,), (1.0,)])
def test_malformed_encoder_ids_are_token_alignment_errors(env: Mock, ids: object) -> None:
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,))
    encoder = Mock(return_value=ids)
    bridge = SpotGPUGRPOBridge(env, lambda _: turn, encode_observation=encoder)
    failed = bridge.rollout("x")
    assert failed.stop_reason == "token_alignment_error"
    env.step.assert_not_called()


def test_later_encoder_failure_exports_only_aligned_turn(env: Mock) -> None:
    env.step.return_value = {"done": False, "observation": "next"}
    params = SamplingParams()
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), sampling_params=params)
    encoder = Mock(side_effect=[(1,), RuntimeError("encoder")])
    bridge = SpotGPUGRPOBridge(env, lambda _: turn, encode_observation=encoder)
    adapter_record: dict[str, object] = {}

    def capture_adapter(*args: Any, **kwargs: Any) -> dict[str, object]:
        adapter_record.update(verifiers_rollout_adapter(*args, **kwargs))
        return adapter_record

    with patch("swarmlab.rlvr.spot_gpu_bridge.verifiers_rollout_adapter", capture_adapter):
        row = bridge.rollout("x")

    env.close.assert_called_once_with("e")
    env.step.assert_called_once()
    assert row.stop_reason == "observation_encoding_error" and not row.trainable
    assert row.turn_sampling_params == (params,)
    record = to_verifiers_record(row)
    assert record["reward"] is None
    assert record["prompt"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "o"},
    ]
    assert record["completion"] == [{"role": "assistant", "content": "ok"}]
    assert record["prompt_ids"] == [1] and record["completion_ids"] == [2]
    info = record["info"]
    assert isinstance(info, dict) and info["stop_reason"] == row.stop_reason
    assert info["error"] == "untrainable rollout"
    adapter_info = adapter_record["info"]
    assert isinstance(adapter_info, dict) and adapter_info["status"] == 503
    assert info["turn_sampling_params"] == [params.payload()]


def _malformed_policy(_: object) -> TokenizedTurn:
    params: Any = {"top_k": 3}
    return TokenizedTurn({"content": "bad"}, (2,), (-0.1,), (1,), sampling_params=params)


def test_turn_rejects_raw_sampling_params() -> None:
    with pytest.raises(TypeError, match="sampling_params"):
        _malformed_policy(())


def test_malformed_sampling_params_fail_at_policy_boundary(env: Mock) -> None:
    failed = SpotGPUGRPOBridge(env, _malformed_policy).rollout("x")
    env.close.assert_called_once_with("e")
    env.step.assert_not_called()
    assert failed.stop_reason == "policy_error" and not failed.trainable
    assert failed.sampling_params is None and failed.turn_sampling_params == ()
    assert to_verifiers_record(failed)["reward"] is None


@pytest.mark.parametrize("callback", ["policy", "encoder"])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_callback_interrupt_propagates(
    env: Mock, callback: str, interrupt: type[BaseException]
) -> None:
    policy = Mock(return_value=TokenizedTurn({"content": "ok"}, (2,), (-0.1,)))
    encoder = Mock(return_value=(1,))
    interrupting = policy if callback == "policy" else encoder
    interrupting.side_effect = interrupt
    with pytest.raises(interrupt):
        SpotGPUGRPOBridge(env, policy, encode_observation=encoder).rollout("x")
    env.close.assert_called_once_with("e")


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


GOOD_SCORE: dict[str, object] = {
    "env_id": "e",
    "trainable": True,
    "reward": 2.0,
    "learning_reward": 2.0,
    "verdict": "pass",
    "status": "scored",
}


@pytest.mark.parametrize(
    "change",
    [
        {"verdict": "error"},
        {"env_id": "other"},
        {"env_id": None},
        {"trainable": 1},
        {"trainable": "true"},
        {"reward": None},
        {"learning_reward": None},
        {"learning_reward": True},
        {"learning_reward": "2"},
        {"learning_reward": float("nan")},
        {"learning_reward": float("inf")},
        {"learning_reward": 10**400},
    ],
)
def test_untrusted_score_is_never_a_reward(env: Mock, change: dict[str, object]) -> None:
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,))
    bridge = SpotGPUGRPOBridge(env, lambda _: turn)
    env.score.return_value = GOOD_SCORE
    good = bridge.rollout("x")
    env.score.return_value = GOOD_SCORE | change
    row = bridge.rollout("x")
    assert good.reward == 2.0 and good.trainable
    assert row.stop_reason == "env_untrainable" and row.reward is None and not row.trainable
    assert build_grpo_group([row, good]).advantages == (None, 0)


@pytest.mark.parametrize("reward", [0.0, -1.0])
def test_fixed_reward_without_a_verdict_is_kept(env: Mock, reward: float) -> None:
    env.score.return_value = GOOD_SCORE | {
        "verdict": None,
        "reward": reward,
        "learning_reward": reward,
    }
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,))
    row = SpotGPUGRPOBridge(env, lambda _: turn).rollout("x")
    assert row.stop_reason == "scored" and row.reward == reward


@pytest.mark.parametrize("allow", [False, True])
def test_aborted_turn_is_untrainable(env: Mock, allow: bool) -> None:
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,), finish_reason="abort")
    row = SpotGPUGRPOBridge(env, lambda _: turn, train_on_truncated=allow).rollout("x")
    assert row.stop_reason == "aborted" and row.reward is None and not row.trainable
