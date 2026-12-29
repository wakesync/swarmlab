"""Regression tests for policy isolation and request-time sampling metadata."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmlab.rlvr import (
    RLVREnvClient,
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


# Every token has its own ID and every sampled ID its own logprob, so a shifted, swapped or
# lost value is visible in the output without a second alignment algorithm.
type Shape = list[tuple[int, int]]
SHAPES = st.lists(st.tuples(st.integers(1, 4), st.integers(1, 4)), min_size=1, max_size=5)


def _logprob_of(token: float) -> float:
    return -token / 1024


def _sample(shape: Shape) -> tuple[list[TokenizedTurn], set[int]]:
    """Turns of (observation, completion) lengths and the set of sampled IDs."""
    turns: list[TokenizedTurn] = []
    sampled: set[int] = set()
    prefix: tuple[int, ...] = ()
    for observed, completed in shape:
        start = len(prefix) + 1
        prompt = prefix + tuple(range(start, start + observed))
        ids = tuple(range(len(prompt) + 1, len(prompt) + 1 + completed))
        turns.append(TokenizedTurn({}, ids, tuple(map(_logprob_of, ids)), prompt))
        sampled |= set(ids)
        prefix = prompt + ids
    return turns, sampled


def _check_pairing(ids: object, probs: object, mask: object, sampled: set[int]) -> None:
    columns = (cast(Sequence[float], column) for column in (ids, probs, mask))
    for token, prob, bit in zip(*columns, strict=True):
        assert bit == (token in sampled)
        assert prob == (_logprob_of(token) if token in sampled else 0)


@settings(max_examples=200, deadline=None)
@given(shape=SHAPES)
def test_tokens_logprobs_and_mask_stay_together(shape: Shape) -> None:
    turns, sampled = _sample(shape)
    row = align_multiturn_tokens(turns, task_id="x")
    total = sum(map(sum, shape))
    assert row.token_ids == tuple(range(1, total + 1))
    assert row.prompt_token_ids == turns[0].prompt_token_ids
    _check_pairing(row.token_ids, row.sampling_logprobs, row.loss_mask, sampled)
    sky, record = to_skyrl_trajectory(row), to_verifiers_record(row)
    _check_pairing(sky["token_ids"], sky["sampling_logprobs"], sky["loss_mask"], sampled)
    ids = record["completion_ids"]
    _check_pairing(ids, record["completion_logprobs"], record["completion_mask"], sampled)
    assert [*row.prompt_token_ids, *cast(list[int], ids)] == list(row.token_ids)


@settings(max_examples=200, deadline=None)
@given(shape=SHAPES.filter(lambda s: len(s) > 1), data=st.data())
def test_any_change_of_the_prefix_is_refused(shape: Shape, data: st.DataObject) -> None:
    turns, _ = _sample(shape)
    index = data.draw(st.integers(1, len(turns) - 1))
    prompt = turns[index].prompt_token_ids
    assert prompt is not None
    before = len(prompt) - shape[index][0]
    at = data.draw(st.integers(0, before - 1))
    changed = data.draw(
        st.sampled_from([(*prompt[:at], 9999, *prompt[at + 1 :]), prompt[:at], None])
    )
    turns[index] = replace(turns[index], prompt_token_ids=changed)
    with pytest.raises(TokenAlignmentError):
        align_multiturn_tokens(turns)


def _group_row(index: int, mask: Sequence[bool], reward: int | None) -> TokenizedTrajectory:
    """A row with its own IDs after the common prompt. Without tokens it failed at once."""
    if not mask:
        return TokenizedTrajectory("x", (), (), (), ())
    ids = tuple(100 * (index + 1) + j for j in range(len(mask)))
    probs = tuple(_logprob_of(i) if bit else 0.0 for i, bit in zip(ids, mask, strict=True))
    bits = (0, *map(int, mask))
    trainable = reward is not None
    return TokenizedTrajectory("x", (1,), (1, *ids), (0.0, *probs), bits, reward, trainable)


def _check_group(rows: Sequence[TokenizedTrajectory], masks: Sequence[Sequence[bool]]) -> None:
    """Expected values come from the index and the mask, not from the rows."""
    for i, (row, mask) in enumerate(zip(rows, masks, strict=True)):
        ids = [100 * (i + 1) + j for j in range(len(mask))]
        assert list(row.token_ids) == ([1, *ids] if mask else [])
        sampled = {token for token, bit in zip(ids, mask, strict=True) if bit}
        _check_pairing(row.token_ids, row.sampling_logprobs, row.loss_mask, sampled)


def test_failed_neighbor_does_not_swap_samples() -> None:
    masks = ([False, True, True], [True, True, False], [True, False, True])
    rows = [_group_row(i, masks[i], reward) for i, reward in enumerate((1, None, -1))]
    batch = build_grpo_group(rows)
    _check_group(batch.trajectories, masks)
    assert batch.advantages == (1, None, -1)


# Two lengths only, so that most groups have rows of equal length with different masks.
MASKS = st.sampled_from([2, 4]).flatmap(
    lambda n: st.lists(st.booleans(), min_size=n, max_size=n).filter(any)
)
SAMPLES = st.tuples(MASKS, st.integers(-50, 50)) | st.tuples(MASKS | st.just([]), st.none())


@settings(max_examples=200, deadline=None)
@given(samples=st.lists(SAMPLES, min_size=1, max_size=8))
def test_failed_samples_never_move_a_reward(
    samples: list[tuple[list[bool], int | None]],
) -> None:
    masks = [mask for mask, _ in samples]
    rewards = [reward for _, reward in samples]
    rows = [_group_row(i, mask, reward) for i, (mask, reward) in enumerate(samples)]
    batch = build_grpo_group(rows)
    _check_group(batch.trajectories, masks)
    assert batch.trajectories == tuple(rows)
    assert [a is None for a in batch.advantages] == [r is None for r in rewards]
    alone = build_grpo_group([row for row in rows if row.trainable]).advantages
    assert tuple(a for a in batch.advantages if a is not None) == alone
    pairs = [(r, a) for r, a in zip(rewards, batch.advantages, strict=True) if r is not None]
    for left, a in pairs:
        for right, b in pairs:
            assert a is not None and b is not None
            assert (a < b) == (left < right) and (a == b) == (left == right)


@settings(max_examples=100, deadline=None)
@given(shape=SHAPES, failed=st.integers(0, 5))
def test_rollout_exports_exactly_the_aligned_turns(shape: Shape, failed: int) -> None:
    """The policy fails at one turn. Earlier turns keep their pairing, without a reward."""
    turns, _ = _sample(shape)
    replies: list[object] = [replace(t, message={"content": "x"}) for t in turns]
    if failed < len(turns):
        replies[failed] = RuntimeError("backend")
    client = Mock(spec=RLVREnvClient)
    client.reset.return_value = {"env_id": "e", "system_prompt": "s", "observation": "o"}
    client.step.side_effect = [
        {"done": i == len(turns) - 1, "observation": "next"} for i in range(len(turns))
    ]
    client.score.return_value = GOOD_SCORE
    row = SpotGPUGRPOBridge(client, Mock(side_effect=replies)).rollout("x")
    kept = align_multiturn_tokens(turns[:failed])
    assert (row.token_ids, row.sampling_logprobs, row.loss_mask) == (
        kept.token_ids,
        kept.sampling_logprobs,
        kept.loss_mask,
    )
    assert row.reward == (2.0 if failed >= len(turns) else None)
    client.close.assert_called_once_with("e")
