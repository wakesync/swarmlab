"""Layer 2 RLVR bridge: verified multi-turn environments for external RL trainers."""

from swarmlab.rlvr.env_server import (
    EnvSession,
    RLVREnvClient,
    RLVREnvError,
    RLVREnvServer,
    parse_env_action,
    verifiers_rollout_adapter,
)
from swarmlab.rlvr.spot_gpu_bridge import (
    GRPOGroupBatch,
    SamplingParams,
    SpotGPUGRPOBridge,
    TokenAlignmentError,
    TokenizedTrajectory,
    TokenizedTurn,
    TokenPolicyFn,
    VLLMPolicyClient,
    align_multiturn_tokens,
    build_grpo_group,
    to_skyrl_trajectory,
    to_verifiers_record,
)

__all__ = [
    "EnvSession",
    "GRPOGroupBatch",
    "RLVREnvClient",
    "RLVREnvError",
    "RLVREnvServer",
    "SamplingParams",
    "SpotGPUGRPOBridge",
    "TokenAlignmentError",
    "TokenPolicyFn",
    "TokenizedTrajectory",
    "TokenizedTurn",
    "VLLMPolicyClient",
    "align_multiturn_tokens",
    "build_grpo_group",
    "parse_env_action",
    "to_skyrl_trajectory",
    "to_verifiers_record",
    "verifiers_rollout_adapter",
]
