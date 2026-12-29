"""A successful rollout must bind the score to the environment it opened."""

from typing import cast
from unittest.mock import Mock

import pytest

from swarmlab.rlvr import SpotGPUGRPOBridge, TokenizedTurn, build_grpo_group
from swarmlab.rlvr.env_server import RLVREnvError, verifiers_rollout_adapter
from swarmlab.rlvr.spot_gpu_bridge import trusted_reward
from test_rlvr_spot_gpu_bridge import env as env


def _turn(_: object) -> TokenizedTurn:
    return TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,))


@pytest.mark.parametrize("binding", [{}, {"env_id": "other"}], ids=["absent", "different"])
def test_score_must_identify_the_open_environment(env: Mock, binding: dict[str, str]) -> None:
    env.score.return_value = {"reward": 1, "learning_reward": 1, "trainable": True, **binding}
    row = SpotGPUGRPOBridge(env, _turn).rollout("toy")
    assert row.stop_reason == "env_untrainable"
    assert not row.trainable and row.reward is None
    assert build_grpo_group([row]).advantages == (None,)


def test_unknown_environment_cannot_supply_a_reward(env: Mock) -> None:
    score: dict[str, object] = {"reward": 1, "learning_reward": 1, "trainable": True}
    assert trusted_reward(score, None) is None
    assert trusted_reward(score | {"env_id": None}, None) is None
    assert trusted_reward(score | {"env_id": "e"}, None) is None
    env.reset.return_value = {"env_id": None, "system_prompt": "s", "observation": "o"}
    env.score.return_value = score | {"env_id": None}
    row = SpotGPUGRPOBridge(env, _turn).rollout("toy")
    assert row.reward is None and not row.trainable


def test_synthetic_error_cannot_supply_a_reward(env: Mock) -> None:
    env.score.side_effect = RLVREnvError("unavailable", 503)
    record = verifiers_rollout_adapter(env, "toy", lambda _: {"content": "ok"})
    info = cast(dict[str, object], record["info"])
    assert record["env_id"] == "e" and "env_id" not in info
    assert info["trainable"] is False and info["reward"] is None
    assert trusted_reward(info, "e") is None
    row = SpotGPUGRPOBridge(env, _turn).rollout("toy")
    assert row.stop_reason == "infrastructure_error"
    assert not row.trainable and row.reward is None
