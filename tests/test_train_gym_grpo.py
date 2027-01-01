"""100% offline CPU tests for scripts/train_gym_grpo.py (V1-E-06 GRPO + arm S trainer)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, cast

import pytest

from swarmlab.contracts.models import EvidenceLevel, Verdict
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import gym_grpo_eval as e
from swarmlab.rlvr import gym_rollout as r
from swarmlab.rlvr import heldout_eval_packs as h
from swarmlab.rlvr.env_server import RLVREnvError
from swarmlab.rlvr.gym_fleet import GymTaskBinding

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA = g.digest("v1e06-grpo-manifest")
SHUFFLE_SEED = 20270101
SCHEDULE_SEED = 20270102

TASKS = h.load_gym_tasks()
TRAIN_TASKS = tuple(sorted(t.problem_id for t in TASKS if not t.held_out))
HELDOUT_TASKS = tuple(sorted(t.problem_id for t in TASKS if t.held_out))
SPLITS = {s: [t.problem_id for t in found] for s, found in h.assign_splits(TASKS).items()}
REPO_TASKS = SPLITS[h.REPO]
HARNESS_TASKS = SPLITS[h.HARNESS]
HELDOUT_SHA = json.loads(h.render_bundle(TASKS)[h.MANIFEST])["sha256"]


def _load_trainer() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "train_gym_grpo", ROOT / "scripts/train_gym_grpo.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


t = _load_trainer()


def _parent_checkpoints() -> dict[int, Any]:
    return {
        seed: t.ParentCheckpoint(
            seed=seed,
            checkpoint_id=f"D-{seed}",
            weights_sha256=g.digest(f"D-{seed}"),
        )
        for seed in e.ARM_SEEDS["D"]
    }


def _make_episode_result(
    *,
    task_id: str,
    reward: float | None = 1.0,
    outcome: r.EpisodeOutcome = r.EpisodeOutcome.WITNESS_VERIFIED,
    policy_failure_kind: r.PolicyFailureKind | None = None,
    score_payload: Mapping[str, object] | None = None,
    with_score_payload: bool = True,
) -> r.EpisodeResult:
    payload: Mapping[str, object] | None
    if not with_score_payload:
        payload = None
    elif score_payload is not None:
        payload = MappingProxyType(dict(score_payload))
    else:
        payload = MappingProxyType(
            {
                "status": "scored" if outcome is r.EpisodeOutcome.WITNESS_VERIFIED else "no_patch",
                "verdict": Verdict.PASS.value if (reward or 0.0) > 0 else Verdict.FAIL.value,
                "reward": reward,
                "learning_reward": reward,
                "verifier_ms": 15,
                "cost_microusd": 4,
            }
        )
    return r.EpisodeResult(
        qualified_id=task_id,
        problem_id="gym-" + g.digest(task_id),
        env_id=f"env-{task_id}",
        prompt_messages=(
            MappingProxyType({"role": "system", "content": "sys"}),
            MappingProxyType({"role": "user", "content": "obs"}),
        ),
        messages=(
            MappingProxyType({"role": "system", "content": "sys"}),
            MappingProxyType({"role": "user", "content": "obs"}),
        ),
        turns=(
            r.PolicyTurn(
                message={"role": "assistant", "content": "done"},
                prompt_token_ids=(1, 2),
                action_token_ids=(10, 11, 12),
                completion_logprobs=(-0.5, -0.4, -0.3),
            ),
        ),
        tool_calls=(),
        score_payload=payload,
        outcome=outcome,
        policy_failure_kind=policy_failure_kind,
        malformed_action_count=0,
        publish_attempts=1,
        finished_by_tool=True,
        truncated=False,
        closed=True,
    )


def _make_validation(
    *,
    classification: r.ScoreClassification = r.ScoreClassification.VERIFIED_PASS,
    verdict: Verdict | None = Verdict.PASS,
    reward: float | None = 1.0,
    valid: bool = True,
    positive_eligible: bool = True,
    invalid_group: bool = False,
    policy_failure_kind: r.PolicyFailureKind | None = None,
) -> r.ScoreValidationResult:
    return r.ScoreValidationResult(
        valid=valid,
        positive_eligible=positive_eligible,
        invalid_group=invalid_group,
        classification=classification,
        policy_failure_kind=policy_failure_kind,
        verdict=verdict,
        reward=reward,
        expected_reward=reward,
        metric_value=1.5 if positive_eligible else None,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE
        if positive_eligible
        else EvidenceLevel.UNTESTED,
        security_acceptance=positive_eligible,
        signature_verified=positive_eligible,
        hostile_verified=positive_eligible,
        distinct_hosts_verified=positive_eligible,
        patch_sha256=g.digest("patch") if positive_eligible else None,
        receipt_id=g.digest("receipt") if positive_eligible else None,
        attempt_id=g.digest("attempt") if positive_eligible else None,
        reasons=() if valid else ("synthetic invalid",),
    )


def _make_sample(
    *,
    task_id: str,
    reward: float | None = 1.0,
    outcome: r.EpisodeOutcome = r.EpisodeOutcome.WITNESS_VERIFIED,
    classification: r.ScoreClassification = r.ScoreClassification.VERIFIED_PASS,
    verdict: Verdict | None = Verdict.PASS,
    valid: bool = True,
    positive_eligible: bool = True,
    invalid_group: bool = False,
    policy_failure_kind: r.PolicyFailureKind | None = None,
    beh_lp: tuple[float, ...] = (0.0, 0.0, -0.5, -0.4, -0.3),
    ref_lp: tuple[float, ...] = (0.0, 0.0, -0.55, -0.45, -0.35),
    gen_mask: tuple[int, ...] = (0, 0, 1, 1, 1),
    generated_tokens: int = 3,
    verifier_ms: int = 15,
    cost_microusd: int = 4,
    score_payload: Mapping[str, object] | None = None,
    with_score_payload: bool = True,
) -> Any:
    ep = _make_episode_result(
        task_id=task_id,
        reward=reward,
        outcome=outcome,
        policy_failure_kind=policy_failure_kind,
        score_payload=score_payload,
        with_score_payload=with_score_payload,
    )
    val = _make_validation(
        classification=classification,
        verdict=verdict,
        reward=reward,
        valid=valid,
        positive_eligible=positive_eligible,
        invalid_group=invalid_group,
        policy_failure_kind=policy_failure_kind,
    )
    return t.EpisodeSample(
        episode_result=ep,
        validation=val,
        behavior_logprobs=beh_lp,
        reference_logprobs=ref_lp,
        generated_mask=gen_mask,
        token_ids=(1, 2, 10, 11, 12)[: len(gen_mask)],
        generated_tokens=generated_tokens,
        verifier_ms=verifier_ms,
        cost_microusd=cost_microusd,
    )


# Protocol alignment and lazy imports ---------------------------------------


def test_protocol_constants_align_with_gym_grpo_eval_and_no_gpu_imports() -> None:
    assert t.GROUPS == e.GROUPS == 64
    assert t.GROUP_SIZE == e.GROUP_SIZE == 8
    assert t.MIN_INFORMATIVE_GROUPS == e.MIN_INFORMATIVE_GROUPS == 16
    assert t.SEEDS == g.SEEDS == e.ARM_SEEDS["G"] == e.ARM_SEEDS["S"] == (1, 2, 3)
    assert t.SHUFFLE_SCHEDULE_VERSION == e.SHUFFLE_SCHEDULE_VERSION == "v1"
    assert t.TRAIN_TASKS_COUNT == 32
    assert t.EPISODES_PER_RUN == 512
    assert t.TOTAL_RUNS == 6
    assert t.TOTAL_EPISODES == 3072
    assert t.TEMPERATURE == 0.8
    assert t.TOP_P == 0.95
    assert t.MAX_TURNS == 8
    assert t.MAX_GENERATED_TOKENS == 2048
    assert t.OPTIMIZER == "AdamW"
    assert t.OPTIMIZER_STEPS_PER_GROUP == 2
    assert t.LR == 1e-6
    assert t.CLIP_RATIO == 0.2
    assert t.KL_COEFF == 0.02
    assert t.GRAD_NORM_CAP == 1.0
    assert t.ADVANTAGE_EPS == 1e-8
    assert t.MAX_INFRA_RETRIES == 1
    assert t.EVALUATION_SHUFFLED is False
    assert t.BEST_CHECKPOINT_SELECTION is False
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert "peft" not in sys.modules


# Plan builder and schedule tests -------------------------------------------


def test_plan_builds_complete_paired_6_run_protocol() -> None:
    parents = _parent_checkpoints()
    cfg = t.plan(
        manifest_sha256=MANIFEST_SHA,
        parent_checkpoints=parents,
        shuffle_seed=SHUFFLE_SEED,
        schedule_seed=SCHEDULE_SEED,
        max_budget_usd=25.0,
        usd_per_hour=5.0,
    )
    body = {k: v for k, v in cfg.items() if k != "plan_sha256"}
    assert cfg["plan_sha256"] == g.digest(g.canonical(body))
    assert cfg["train_tasks"] == list(TRAIN_TASKS)
    assert len(cfg["train_tasks"]) == 32
    assert set(cfg["train_tasks"]).isdisjoint(HELDOUT_TASKS)
    assert cfg["total_runs"] == 6
    assert cfg["total_episodes"] == 3072
    assert cfg["evaluation_shuffled"] is False
    assert cfg["best_checkpoint_selection"] is False
    assert cfg["decoding"] == dict(
        temperature=0.8,
        top_p=0.95,
        max_tokens=2048,
        max_turns=8,
        seed_policy="sha256-v1",
    )
    assert cfg["decoding_sha256"] == e.Decoding(**cfg["decoding"]).sha256
    assert cfg["optimizer"]["name"] == "AdamW"
    assert cfg["optimizer"]["lr"] == 1e-6
    assert cfg["optimizer"]["clip_ratio"] == 0.2
    assert cfg["optimizer"]["kl_coeff"] == 0.02
    assert cfg["optimizer"]["grad_norm_cap"] == 1.0
    assert cfg["optimizer"]["optimizer_steps_per_group"] == 2
    assert cfg["budget"] == dict(max_budget_usd=25.0, usd_per_hour=5.0, max_seconds=18000)

    runs_by_key = {(row["arm"], row["seed"]): row for row in cfg["runs"]}
    assert set(runs_by_key) == {(arm, seed) for arm in ("G", "S") for seed in (1, 2, 3)}

    for seed in (1, 2, 3):
        g_run = runs_by_key["G", seed]
        s_run = runs_by_key["S", seed]
        assert g_run["parent_checkpoint_id"] == f"D-{seed}"
        assert s_run["parent_checkpoint_id"] == f"D-{seed}"
        assert g_run["reference_sha256"] == parents[seed].weights_sha256
        assert s_run["reference_sha256"] == parents[seed].weights_sha256
        # Paired task order and per-episode sampling seeds across G and S of same seed.
        assert g_run["task_schedule"] == s_run["task_schedule"]
        assert g_run["task_schedule_sha256"] == s_run["task_schedule_sha256"]
        assert g_run["sampling_seeds"] == s_run["sampling_seeds"]
        assert g_run["sampling_seeds_sha256"] == s_run["sampling_seeds_sha256"]
        assert len(g_run["task_schedule"]) == 64
        assert sorted(g_run["task_schedule"][:32]) == list(TRAIN_TASKS)
        assert sorted(g_run["task_schedule"][32:]) == list(TRAIN_TASKS)
        assert g_run["task_schedule"][:32] != g_run["task_schedule"][32:]
        assert g_run["shuffle_seed"] is None
        assert g_run["shuffle_schedule_version"] is None
        assert s_run["shuffle_seed"] == SHUFFLE_SEED
        assert s_run["shuffle_schedule_version"] == "v1"
        assert g_run["evaluation_shuffled"] is False
        assert s_run["evaluation_shuffled"] is False

    # Different seeds produce distinct schedules and sampling seeds.
    assert runs_by_key["G", 1]["task_schedule"] != runs_by_key["G", 2]["task_schedule"]
    assert runs_by_key["G", 1]["sampling_seeds"] != runs_by_key["G", 2]["sampling_seeds"]
    # Determinism check.
    assert t.build_task_schedule(TRAIN_TASKS, 1, SCHEDULE_SEED) == tuple(
        runs_by_key["G", 1]["task_schedule"]
    )


def test_plan_refuses_heldout_tasks_partial_runs_and_bad_pins() -> None:
    parents = _parent_checkpoints()

    # Held-out task swapped in must be refused.
    contaminated = [*TRAIN_TASKS[:-1], HELDOUT_TASKS[0]]
    with pytest.raises(ValueError, match="held-out"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            tasks=contaminated,
        )

    # Partial arms refused.
    with pytest.raises(ValueError, match="arms"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            arms=("G",),
        )

    # Partial seeds refused.
    with pytest.raises(ValueError, match="seeds"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            seeds=(1, 2),
        )

    # Episode / step caps below full 6-run protocol refused.
    with pytest.raises(ValueError, match="max_episodes"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            max_episodes=3071,
        )
    with pytest.raises(ValueError, match="max_optimizer_steps"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            max_optimizer_steps=767,
        )

    # Missing seed in parent_checkpoints refused.
    with pytest.raises(ValueError, match="exact seeds"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints={1: parents[1], 2: parents[2]},
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
        )

    # Duplicate reference digest across seeds refused.
    dup_parents = {
        1: parents[1],
        2: t.ParentCheckpoint(
            seed=2, checkpoint_id="D-2", weights_sha256=parents[1].weights_sha256
        ),
        3: parents[3],
    }
    with pytest.raises(ValueError, match="duplicate parent weights_sha256"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=dup_parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
        )

    # Negative or bool shuffle_seed refused.
    with pytest.raises(ValueError):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=-1,
            schedule_seed=SCHEDULE_SEED,
        )
    with pytest.raises(ValueError):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=cast(Any, True),
            schedule_seed=SCHEDULE_SEED,
        )


# Reward normalization and arm G / S assignment -----------------------------


def test_normalize_group_rewards_population_sd_constant_and_refusals() -> None:
    # Exact population SD check: [1, 0, 1, 0, 1, 0, 1, 0] -> mu=0.5, var=0.25, sd=0.5.
    advs, sd, informative = t.normalize_group_rewards([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    assert informative is True
    assert math.isclose(sd, 0.5, rel_tol=0.0, abs_tol=1e-15)
    expected_pos = 0.5 / (0.5 + 1e-8)
    expected_neg = -0.5 / (0.5 + 1e-8)
    for idx, val in enumerate(advs):
        assert math.isclose(val, expected_pos if idx % 2 == 0 else expected_neg, abs_tol=1e-15)
    assert math.isclose(sum(advs), 0.0, abs_tol=1e-12)

    # Verify population SD (divide by N=8), NOT sample SD (divide by N-1=7).
    raw = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mu = 0.25
    pop_sd = math.sqrt((1.75**2 + 7 * 0.25**2) / 8.0)
    advs2, sd2, inf2 = t.normalize_group_rewards(raw)
    assert inf2 is True
    assert math.isclose(sd2, pop_sd, abs_tol=1e-15)
    assert math.isclose(advs2[0], (2.0 - mu) / (pop_sd + 1e-8), abs_tol=1e-15)

    # Constant group detection.
    for const_val in (0.0, -1.0, 1.5):
        c_advs, c_sd, c_inf = t.normalize_group_rewards([const_val] * 8)
        assert c_inf is False
        assert c_sd == 0.0
        assert c_advs == (0.0,) * 8

    # Refusals: wrong length, NaN, Inf, -Inf, bool.
    with pytest.raises(ValueError, match="exactly 8"):
        t.normalize_group_rewards([1.0] * 7)
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="finite"):
            t.normalize_group_rewards([bad, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_assign_group_rewards_g_identity_and_s_exact_permutation() -> None:
    orig = (0.0, 1.0, 0.0, 1.5, -1.0, 0.0, 2.0, 0.0)
    task = TRAIN_TASKS[0]

    g_group = t.assign_group_rewards(
        "G", orig, task_id=task, shuffle_seed=None, seed=1, group_index=7
    )
    assert isinstance(g_group, e.RewardGroup)
    assert g_group.permutation == (0, 1, 2, 3, 4, 5, 6, 7)
    assert g_group.original == orig
    assert g_group.assigned == orig

    with pytest.raises(ValueError, match="must not set shuffle_seed"):
        t.assign_group_rewards("G", orig, task_id=task, shuffle_seed=123, seed=1, group_index=7)

    s_group = t.assign_group_rewards(
        "S", orig, task_id=task, shuffle_seed=SHUFFLE_SEED, seed=1, group_index=7
    )
    expected_perm = e.expected_shuffle_permutation(SHUFFLE_SEED, 1, 7, 8)
    assert s_group.permutation == expected_perm
    assert s_group.original == orig
    assert s_group.assigned == tuple(orig[p] for p in expected_perm)
    assert s_group.assigned != s_group.original

    # Normalization after arm S shuffle permutes advantages cleanly with identical SD.
    adv_orig, sd_orig, inf_orig = t.normalize_group_rewards(s_group.original)
    adv_shuf, sd_shuf, inf_shuf = t.normalize_group_rewards(s_group.assigned)
    assert inf_orig is True and inf_shuf is True
    assert math.isclose(sd_orig, sd_shuf, abs_tol=1e-15)
    assert adv_shuf == tuple(adv_orig[p] for p in expected_perm)

    with pytest.raises(ValueError, match="shuffle_seed"):
        t.assign_group_rewards("S", orig, task_id=task, shuffle_seed=None, seed=1, group_index=7)


# Pure-Python GRPO loss math tests ------------------------------------------


def test_compute_grpo_step_loss_masking_clipping_kl_and_episode_averaging() -> None:
    # 1. Prompt / tool-output masking invariance.
    beh = [(-1.0, -2.0, -0.5, -0.4, -3.0, -0.6), (-4.0, -0.8, -0.7, -5.0)]
    cur = [(-1.0, -2.0, -0.4, -0.5, -3.0, -0.5), (-4.0, -0.7, -0.8, -5.0)]
    ref = [(-1.0, -2.0, -0.6, -0.6, -3.0, -0.7), (-4.0, -0.9, -0.9, -5.0)]
    masks = [[0, 0, 1, 1, 0, 1], [0, 1, 1, 0]]
    advs = [1.0, -1.0]

    base = t.compute_grpo_step_loss(beh, cur, ref, masks, advs)
    # Perturb all masked-out (mask == 0) positions wildly.
    beh_alt = [(999.0, -999.0, -0.5, -0.4, 123.0, -0.6), (-777.0, -0.8, -0.7, 888.0)]
    cur_alt = [(-888.0, 777.0, -0.4, -0.5, -321.0, -0.5), (666.0, -0.7, -0.8, -555.0)]
    ref_alt = [(555.0, -444.0, -0.6, -0.6, 222.0, -0.7), (-333.0, -0.9, -0.9, 111.0)]
    alt = t.compute_grpo_step_loss(beh_alt, cur_alt, ref_alt, masks, advs)
    assert alt == base
    assert base.generated_tokens == 5

    # 2. Exact ratio clipping at 1 +/- 0.2 and Schulman k3 KL penalty with kl_coeff = 0.02.
    # Episode 0: adv = +2.0, ratio = 1.6 -> clipped to 1.2 -> surrogate = 1.2 * 2.0 = 2.4.
    # Episode 1: adv = -2.0, ratio = 0.5 -> clipped to 0.8 -> surrogate = 0.8 * (-2.0) = -1.6.
    # Ref == cur on ep0 (KL = 0); on ep1 ref - cur = 0.5 -> KL = exp(0.5) - 0.5 - 1.
    cur_ep0 = -1.0 + math.log(1.6)
    cur_ep1 = -1.0 + math.log(0.5)
    ref_ep1 = cur_ep1 + 0.5
    clipped = t.compute_grpo_step_loss(
        [[-1.0], [-1.0]],
        [[cur_ep0], [cur_ep1]],
        [[cur_ep0], [ref_ep1]],
        [[1], [1]],
        [2.0, -2.0],
        clip_ratio=0.2,
        kl_coeff=0.02,
    )
    expected_kl1 = math.exp(0.5) - 0.5 - 1.0
    expected_ep0_loss = -2.4
    expected_ep1_loss = 1.6 + 0.02 * expected_kl1
    assert math.isclose(clipped.episode_losses[0], expected_ep0_loss, abs_tol=1e-12)
    assert math.isclose(clipped.episode_losses[1], expected_ep1_loss, abs_tol=1e-12)
    assert math.isclose(clipped.loss, 0.5 * (expected_ep0_loss + expected_ep1_loss), abs_tol=1e-12)
    assert math.isclose(clipped.mean_kl, 0.5 * expected_kl1, abs_tol=1e-12)
    assert clipped.clip_fraction == 1.0
    assert clipped.generated_tokens == 2

    # 3. Per-episode averaging FIRST, then group averaging (equal episode weight regardless of length).
    # Episode 0 has 1 generated token (adv=+1, cur=beh=ref -> loss=-1.0).
    # Episode 1 has 20 generated tokens (adv=-3, cur=beh=ref -> loss=+3.0).
    # Group loss must be (-1.0 + 3.0) / 2 = +1.0, NOT (-1 + 60) / 21.
    unequal = t.compute_grpo_step_loss(
        [[-0.5], [-0.5] * 20],
        [[-0.5], [-0.5] * 20],
        [[-0.5], [-0.5] * 20],
        [[1], [1] * 20],
        [1.0, -3.0],
    )
    assert math.isclose(unequal.loss, 1.0, abs_tol=1e-15)
    assert unequal.mean_kl == 0.0
    assert unequal.clip_fraction == 0.0
    assert unequal.generated_tokens == 21


def test_compute_grpo_step_loss_fails_closed_on_zero_tokens_and_non_finite() -> None:
    # Zero generated tokens (all masked out) fails closed.
    with pytest.raises(ValueError, match="zero generated tokens"):
        t.compute_grpo_step_loss([[-0.5, -0.5]], [[-0.5, -0.5]], [[-0.5, -0.5]], [[0, 0]], [1.0])

    # NaN / Inf / bool in active logprobs fails closed.
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="finite"):
            t.compute_grpo_step_loss([[-0.5]], [[bad]], [[-0.5]], [[1]], [1.0])

    # Non-finite advantage fails closed.
    with pytest.raises(ValueError, match="finite"):
        t.compute_grpo_step_loss([[-0.5]], [[-0.5]], [[-0.5]], [[1]], [float("nan")])

    # Ratio overflow fails closed.
    with pytest.raises(ValueError, match="overflow"):
        t.compute_grpo_step_loss([[-1000.0]], [[1000.0]], [[1000.0]], [[1]], [1.0])

    # Invalid mask bit fails closed.
    with pytest.raises(ValueError, match="0/1"):
        t.compute_grpo_step_loss([[-0.5]], [[-0.5]], [[-0.5]], [[2]], [1.0])


# Witness score classification and gym_rollout integration ------------------


def test_classify_episode_for_grpo_all_outcomes() -> None:
    task = TRAIN_TASKS[0]

    # Verified Witness pass -> accepted.
    s_pass = _make_sample(task_id=task, reward=1.5)
    assert t.classify_episode_for_grpo(s_pass.episode_result, s_pass.validation) == (
        False,
        1.5,
        "verified_pass",
    )

    # Verified Witness fail -> accepted.
    s_fail = _make_sample(
        task_id=task,
        reward=0.0,
        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
        verdict=Verdict.FAIL,
        positive_eligible=False,
    )
    assert t.classify_episode_for_grpo(s_fail.episode_result, s_fail.validation) == (
        False,
        0.0,
        "verified_fail",
    )

    # Deterministic policy failure -> accepted.
    s_pol = _make_sample(
        task_id=task,
        reward=-1.0,
        outcome=r.EpisodeOutcome.POLICY_FAILURE,
        classification=r.ScoreClassification.POLICY_FAILURE,
        verdict=None,
        positive_eligible=False,
        policy_failure_kind=r.PolicyFailureKind.SENSITIVE_PATCH,
    )
    assert t.classify_episode_for_grpo(s_pol.episode_result, s_pol.validation) == (
        False,
        -1.0,
        "policy_failure:sensitive_patch",
    )

    # Witness timeout -> retryable infra (even if validator marked valid=True, invalid_group=False).
    s_timeout = _make_sample(
        task_id=task,
        reward=0.0,
        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
        verdict=Verdict.TIMEOUT,
        positive_eligible=False,
        invalid_group=False,
    )
    retryable, rew, label = t.classify_episode_for_grpo(
        s_timeout.episode_result, s_timeout.validation
    )
    assert retryable is True and rew is None and label == "witness_timeout"

    # invalid_group=True -> retryable infra.
    s_invalid = _make_sample(
        task_id=task,
        reward=None,
        classification=r.ScoreClassification.INVALID,
        verdict=Verdict.ERROR,
        valid=False,
        positive_eligible=False,
        invalid_group=True,
    )
    retryable, rew, label = t.classify_episode_for_grpo(
        s_invalid.episode_result, s_invalid.validation
    )
    assert retryable is True and rew is None and label == "invalid_group"

    # INFRA_ERROR -> retryable infra.
    s_infra = _make_sample(
        task_id=task,
        reward=None,
        outcome=r.EpisodeOutcome.INFRA_ERROR,
        classification=r.ScoreClassification.INVALID,
        verdict=Verdict.ERROR,
        valid=False,
        positive_eligible=False,
        invalid_group=True,
    )
    retryable, rew, label = t.classify_episode_for_grpo(s_infra.episode_result, s_infra.validation)
    assert retryable is True and rew is None and label == "infra_error"


def test_make_gym_rollout_runner_integrates_run_episode_and_refuses_heldout(tmp_path: Path) -> None:
    task_id = TRAIN_TASKS[0]
    problem_id = "gym-" + g.digest(task_id)
    binding = GymTaskBinding(
        qualified_id=task_id,
        problem_id=problem_id,
        pack=task_id.split(":")[0],
        name=task_id.split(":")[1],
        family=task_id.split(":")[1],
        split="train",
        lock_sha256=g.digest("lock"),
        filename="target.py",
        mirror=tmp_path / "mirror",
        base_sha=g.digest("base")[:40],
        source_sha256=g.digest("src"),
        frozen_sha256=g.digest("frozen"),
        mirror_sha256=g.digest("mirror"),
        command=("python3", "-m", "swarmlab.rlvr.gym_verify"),
        metric_key="speedup",
        baseline=1.0,
        direction="maximize",
        replay_seeds=(1, 2),
    )

    class _FakeClient:
        def reset(self, tid: str) -> Mapping[str, object]:
            assert tid == task_id
            return {
                "env_id": "env-1",
                "problem_id": problem_id,
                "system_prompt": "system prompt",
                "observation": "initial observation",
                "max_turns": 8,
            }

        def step(self, env_id: str, action: object) -> Mapping[str, object]:
            assert env_id == "env-1"
            return {"observation": "finished", "done": True, "info": {"finished": True, "ok": True}}

        def score(self, env_id: str) -> Mapping[str, object]:
            assert env_id == "env-1"
            return {
                "env_id": env_id,
                "status": "no_patch",
                "reward": 0.0,
                "learning_reward": 0.0,
                "anti_vacuity": {"checked": False, "state": "not_run"},
                "verifier_ms": 12,
                "cost_microusd": 3,
            }

        def close(self, env_id: str) -> Mapping[str, object]:
            assert env_id == "env-1"
            return {"closed": True}

    def _policy(_messages: Any) -> r.PolicyTurn:
        return r.PolicyTurn(
            message={"role": "assistant", "content": ""},
            action={"tool": "finish", "args": {}},
            prompt_token_ids=(1, 2, 3),
            action_token_ids=(10, 11),
            completion_logprobs=(-0.4, -0.6),
        )

    def _policy_factory(_req: object) -> r.RolloutPolicy:
        return _policy

    runner = t.make_gym_rollout_runner(
        client=_FakeClient(),
        bindings={task_id: binding},
        policy_factory=_policy_factory,
        trusted_witness_pubkeys={"witness-1": "a" * 64},
    )
    req = t.EpisodeRequest(
        arm="G", seed=1, group_index=0, episode_index=0, task_id=task_id, sampling_seed=42
    )
    sample = runner(req)
    assert sample.episode_result.closed is True
    assert sample.validation.valid is True
    assert sample.validation.classification is r.ScoreClassification.POLICY_FAILURE
    assert sample.validation.policy_failure_kind is r.PolicyFailureKind.NO_PATCH
    assert sample.generated_mask == (0, 0, 0, 1, 1)
    assert sample.behavior_logprobs == (0.0, 0.0, 0.0, -0.4, -0.6)
    assert sample.generated_tokens == 2
    assert sample.verifier_ms == 12
    assert sample.cost_microusd == 3

    # Held-out binding refused fail-closed.
    held_binding = replace(binding, split="held_out")
    bad_runner = t.make_gym_rollout_runner(
        client=_FakeClient(),
        bindings={task_id: held_binding},
        policy_factory=_policy_factory,
        trusted_witness_pubkeys={"witness-1": "a" * 64},
    )
    with pytest.raises(t.GRPOAbortError, match="non-train"):
        bad_runner(req)


# End-to-end 64-group x 6-run offline execution + gym_grpo_eval.evaluate ----


def _synthetic_eval_fixture(
    training_runs: list[e.TrainingRun],
) -> tuple[g.Gym, list[e.Row], list[e.Row], list[e.Row]]:
    gym = g.Gym(
        sha=MANIFEST_SHA,
        arms={},
        tasks=sorted(REPO_TASKS + HARNESS_TASKS),
        budget=1,
        heldout_sha=HELDOUT_SHA,
        splits=SPLITS,
    )
    repo_dec: e.Row = dict(
        temperature=0.8, top_p=0.95, max_tokens=2048, max_turns=8, seed_policy="sha256-v1"
    )
    harness_dec: e.Row = {**repo_dec, "max_turns": 1}
    digests = {
        h.REPO: e.Decoding(**repo_dec).sha256,
        h.HARNESS: e.Decoding(**harness_dec).sha256,
    }
    rates = dict(A=8, B=10, C=12, D=18, G=22, S=17)

    run_by_key = {(run.arm, run.seed): run for run in training_runs}
    checkpoints: list[e.Row] = []
    for arm, seeds in e.ARM_SEEDS.items():
        for seed in seeds:
            child = arm in ("G", "S")
            cid = run_by_key[arm, seed].checkpoint_id if child else f"{arm}-{seed}"
            checkpoints.append(
                dict(
                    manifest_sha256=gym.sha,
                    checkpoint_id=cid,
                    arm=arm,
                    seed=seed,
                    weights_sha256=g.digest(cid),
                    repo_decoding=dict(repo_dec),
                    harness_decoding=dict(harness_dec),
                    parent_checkpoint_id=f"D-{seed}" if child else None,
                    reference_sha256=g.digest(f"D-{seed}") if child else None,
                )
            )

    grades: list[e.Row] = []
    evidence: list[e.Row] = []
    for arm, seeds in e.ARM_SEEDS.items():
        for seed in seeds:
            cid = run_by_key[arm, seed].checkpoint_id if arm in ("G", "S") else f"{arm}-{seed}"
            wins = rates[arm]
            for task in gym.tasks:
                split = h.REPO if task in REPO_TASKS else h.HARNESS
                for sample in range(g.SAMPLES):
                    passed = sample < wins
                    key = dict(
                        manifest_sha256=gym.sha,
                        checkpoint_id=cid,
                        arm=arm,
                        seed=seed,
                        task_id=task,
                        sample_index=sample,
                    )
                    tag = f"{arm}-{seed}-{task}-{sample}"
                    grades.append(
                        dict(
                            **key,
                            passed=passed,
                            decoding_sha256=digests[split],
                            generated_tokens=100,
                            verifier_ms=20,
                            cost_microusd=3,
                        )
                    )
                    evidence.append(
                        dict(
                            **key,
                            status="scored",
                            failure_class=None if passed else "witness_fail",
                            verdict="pass" if passed else "fail",
                            backend="openswarm_firecracker",
                            security_acceptance=True,
                            evidence_level=4 if passed else 0,
                            receipt_id=f"receipt-{tag}",
                            attempt_id=f"attempt-{tag}",
                            signer_key_id="witness-1",
                            distinct_hosts_verified=True,
                            hostile_verified=passed,
                            metric_value=(1.0 if task.startswith(h.OSS) else 1.5)
                            if passed
                            else None,
                        )
                    )
    return gym, checkpoints, grades, evidence


def test_run_branch_all_6_runs_pass_gym_grpo_eval_end_to_end(tmp_path: Path) -> None:
    parents = _parent_checkpoints()
    training_runs: list[e.TrainingRun] = []
    seen_orders: dict[tuple[str, int], list[str]] = {}
    seen_sampling_seeds: dict[tuple[str, int], list[tuple[int, int, int]]] = {}

    for arm in ("G", "S"):
        for seed in (1, 2, 3):
            step_calls: list[tuple[int, int]] = []
            ep_seeds: list[tuple[int, int, int]] = []

            def _runner(
                req: Any,
                *,
                _ep_seeds: list[tuple[int, int, int]] = ep_seeds,
            ) -> Any:
                _ep_seeds.append((req.group_index, req.episode_index, req.sampling_seed))
                # Groups 0..15 are constant (all 0.0 -> skipped); groups 16..63 are informative (48 groups).
                if req.group_index < 16:
                    return _make_sample(
                        task_id=req.task_id,
                        reward=0.0,
                        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
                        verdict=Verdict.FAIL,
                        positive_eligible=False,
                    )
                if req.episode_index % 3 == 0:
                    return _make_sample(task_id=req.task_id, reward=1.5)
                if req.episode_index % 3 == 1:
                    return _make_sample(
                        task_id=req.task_id,
                        reward=0.0,
                        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
                        verdict=Verdict.FAIL,
                        positive_eligible=False,
                    )
                return _make_sample(
                    task_id=req.task_id,
                    reward=-1.0,
                    outcome=r.EpisodeOutcome.POLICY_FAILURE,
                    classification=r.ScoreClassification.POLICY_FAILURE,
                    verdict=None,
                    positive_eligible=False,
                    policy_failure_kind=r.PolicyFailureKind.NO_PATCH,
                )

            def _updater(
                upd: Any,
                *,
                _step_calls: list[tuple[int, int]] = step_calls,
            ) -> Any:
                _step_calls.append((upd.group_index, upd.step_index))
                assert upd.clip_ratio == 0.2
                assert upd.kl_coeff == 0.02
                assert upd.grad_norm_cap == 1.0
                assert upd.lr == 1e-6
                # Step 0 has cur == beh; step 1 simulates a policy shift so clipping/KL are exercised.
                shift = 0.0 if upd.step_index == 0 else 0.25
                beh = [s.behavior_logprobs for s in upd.samples]
                cur = [tuple(v + shift for v in s.behavior_logprobs) for s in upd.samples]
                ref = [s.reference_logprobs for s in upd.samples]
                masks = [s.generated_mask for s in upd.samples]
                return t.compute_grpo_step_loss(
                    beh,
                    cur,
                    ref,
                    masks,
                    upd.advantages,
                    clip_ratio=upd.clip_ratio,
                    kl_coeff=upd.kl_coeff,
                )

            branch_dir = tmp_path / f"{arm}-{seed}"
            res = t.run_branch(
                arm=arm,
                seed=seed,
                checkpoint_id=f"{arm}-{seed}",
                parent_checkpoint=parents[seed],
                schedule_seed=SCHEDULE_SEED,
                shuffle_seed=None if arm == "G" else SHUFFLE_SEED,
                episode_runner=_runner,
                group_updater=_updater,
                out_dir=branch_dir,
            )
            assert res.summary["informative_groups"] == 48
            assert res.summary["skipped_constant_groups"] == 16
            assert res.summary["optimizer_steps"] == 96
            assert res.summary["infra_retries"] == 0
            assert res.summary["evaluation_shuffled"] is False
            assert len(step_calls) == 96
            # Constant groups 0..15 skipped BOTH optimizer steps; informative groups 16..63 ran 2 each.
            assert step_calls == [(g_idx, s_idx) for g_idx in range(16, 64) for s_idx in (0, 1)]
            assert len(res.metrics_rows) == 64
            assert all(
                row["optimizer_steps"] == 0 and row["skipped_constant"]
                for row in res.metrics_rows[:16]
            )
            assert all(
                row["optimizer_steps"] == 2 and row["informative"] for row in res.metrics_rows[16:]
            )
            assert all(
                row["mean_clip_fraction"] is not None and row["mean_kl"] >= 0.0
                for row in res.metrics_rows[16:]
            )

            # Verify atomic artifacts on disk.
            jsonl_lines = (branch_dir / "group_metrics.jsonl").read_text().splitlines()
            assert len(jsonl_lines) == 64
            loaded_run = e.TrainingRun.model_validate_json(
                (branch_dir / "training_run.json").read_text()
            )
            assert loaded_run == res.training_run

            training_runs.append(res.training_run)
            seen_orders[arm, seed] = [grp.task_id for grp in res.training_run.groups]
            seen_sampling_seeds[arm, seed] = ep_seeds

    # Verify G and S paired prompt order and sampling seeds for every seed.
    for seed in (1, 2, 3):
        assert seen_orders["G", seed] == seen_orders["S", seed]
        assert seen_sampling_seeds["G", seed] == seen_sampling_seeds["S", seed]

    # End-to-end confirmatory evaluation through gym_grpo_eval.evaluate(...) with ZERO friction.
    gym, checkpoints, grades, evidence = _synthetic_eval_fixture(training_runs)
    report = e.evaluate(gym, checkpoints, grades, evidence, training=training_runs)
    assert report["primary"]["confirmatory_passed"] is True
    assert report["primary"]["stopped_at"] is None
    assert len(report["training"]) == 6
    for entry in report["training"]:
        assert entry["informative_groups"] == 48
        assert entry["constant_groups"] == 16
        if entry["arm"] == "S":
            assert entry["shuffle_seed"] == SHUFFLE_SEED
            assert entry["changed_groups"] > 0
        else:
            assert entry["shuffle_seed"] is None
            assert entry["changed_groups"] == 0


def test_run_branch_aborts_on_fewer_than_16_informative_groups() -> None:
    parents = _parent_checkpoints()
    updater_calls = 0

    def _runner(req: Any) -> Any:
        # Only 15 informative groups (0..14), 49 constant groups (15..63).
        if req.group_index < 15 and req.episode_index == 0:
            return _make_sample(task_id=req.task_id, reward=1.0)
        return _make_sample(
            task_id=req.task_id,
            reward=0.0,
            classification=r.ScoreClassification.VERIFIED_NEGATIVE,
            verdict=Verdict.FAIL,
            positive_eligible=False,
        )

    def _updater(upd: Any) -> Any:
        nonlocal updater_calls
        updater_calls += 1
        return t._default_reference_updater(upd)

    with pytest.raises(t.GRPOAbortError, match="minimum required 16"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_runner,
            group_updater=_updater,
        )
    assert updater_calls == 15 * 2


@pytest.mark.parametrize(
    "failure_mode",
    ["infra_error", "invalid_group", "witness_timeout", "env_exception"],
)
def test_run_branch_bounded_single_infra_retry_recovers_or_aborts(failure_mode: str) -> None:
    parents = _parent_checkpoints()

    def _failing_sample_or_raise(req: Any) -> Any:
        if failure_mode == "env_exception":
            raise RLVREnvError("transient 502", status=502)
        if failure_mode == "witness_timeout":
            return _make_sample(
                task_id=req.task_id,
                reward=0.0,
                classification=r.ScoreClassification.VERIFIED_NEGATIVE,
                verdict=Verdict.TIMEOUT,
                positive_eligible=False,
                invalid_group=False,
            )
        if failure_mode == "invalid_group":
            return _make_sample(
                task_id=req.task_id,
                reward=None,
                classification=r.ScoreClassification.INVALID,
                verdict=Verdict.ERROR,
                valid=False,
                positive_eligible=False,
                invalid_group=True,
            )
        return _make_sample(
            task_id=req.task_id,
            reward=None,
            outcome=r.EpisodeOutcome.INFRA_ERROR,
            classification=r.ScoreClassification.INVALID,
            verdict=Verdict.ERROR,
            valid=False,
            positive_eligible=False,
            invalid_group=True,
        )

    # 1. Single transient failure on attempt=0 recovers on identical replay attempt=1.
    replayed_requests: list[Any] = []

    def _recovering_runner(req: Any) -> Any:
        if req.group_index == 3 and req.episode_index == 5:
            replayed_requests.append(req)
            if req.attempt == 0:
                return _failing_sample_or_raise(req)
        return _make_sample(task_id=req.task_id, reward=1.0 if req.episode_index % 2 == 0 else 0.0)

    res = t.run_branch(
        arm="G",
        seed=1,
        checkpoint_id="G-1",
        parent_checkpoint=parents[1],
        schedule_seed=SCHEDULE_SEED,
        shuffle_seed=None,
        episode_runner=_recovering_runner,
    )
    assert res.summary["infra_retries"] == 1
    assert len(replayed_requests) == 2
    assert replayed_requests[0].attempt == 0 and replayed_requests[1].attempt == 1
    assert replayed_requests[0].task_id == replayed_requests[1].task_id
    assert replayed_requests[0].sampling_seed == replayed_requests[1].sampling_seed

    # 2. Persistent failure on attempt=0 and attempt=1 aborts loudly (never drops or backfills).
    abort_attempts: list[int] = []

    def _persistent_failing_runner(req: Any) -> Any:
        if req.group_index == 2 and req.episode_index == 4:
            abort_attempts.append(req.attempt)
            return _failing_sample_or_raise(req)
        return _make_sample(task_id=req.task_id, reward=1.0 if req.episode_index % 2 == 0 else 0.0)

    with pytest.raises(t.GRPOAbortError, match="identical replay retry"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_persistent_failing_runner,
        )
    assert abort_attempts == [0, 1]


# CLI --plan-only / --dry-run tests -----------------------------------------


def test_cli_plan_only_in_process_and_subprocess_no_pycache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parents_file = tmp_path / "parents.json"
    parents_payload = {
        str(seed): dict(
            seed=seed,
            checkpoint_id=f"D-{seed}",
            weights_sha256=g.digest(f"D-{seed}"),
        )
        for seed in (1, 2, 3)
    }
    parents_file.write_text(json.dumps(parents_payload))

    out_dir = tmp_path / "plan_out"
    rc = t.main(
        [
            "--manifest-sha256",
            MANIFEST_SHA,
            "--parent-checkpoints",
            str(parents_file),
            "--shuffle-seed",
            str(SHUFFLE_SEED),
            "--schedule-seed",
            str(SCHEDULE_SEED),
            "--out",
            str(out_dir),
            "--plan-only",
        ]
    )
    assert rc == 0
    stdout_text = capsys.readouterr().out.strip()
    written_text = (out_dir / "plan.json").read_text().strip()
    assert written_text == stdout_text
    parsed = json.loads(written_text)
    assert parsed["total_runs"] == 6
    assert parsed["total_episodes"] == 3072

    # Symlink output target refused atomically.
    symlink_target = tmp_path / "link_plan.json"
    symlink_target.symlink_to(out_dir / "plan.json")
    with pytest.raises(SystemExit) as exc_info:
        t.main(
            [
                "--manifest-sha256",
                MANIFEST_SHA,
                "--parent-checkpoints",
                str(parents_file),
                "--shuffle-seed",
                str(SHUFFLE_SEED),
                "--schedule-seed",
                str(SCHEDULE_SEED),
                "--out",
                str(symlink_target),
                "--dry-run",
            ]
        )
    assert exc_info.value.code != 0

    # --live without budget caps refused before any GPU import.
    with pytest.raises(SystemExit) as live_exc:
        t.main(
            [
                "--manifest-sha256",
                MANIFEST_SHA,
                "--parent-checkpoints",
                str(parents_file),
                "--shuffle-seed",
                str(SHUFFLE_SEED),
                "--schedule-seed",
                str(SCHEDULE_SEED),
                "--out",
                str(tmp_path / "live_out"),
                "--live",
            ]
        )
    assert live_exc.value.code != 0

    # Subprocess -B smoke test with PYTHONDONTWRITEBYTECODE=1.
    sub_out = tmp_path / "sub_plan.json"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts/train_gym_grpo.py"),
            "--manifest-sha256",
            MANIFEST_SHA,
            "--parent-checkpoints",
            str(parents_file),
            "--shuffle-seed",
            str(SHUFFLE_SEED),
            "--schedule-seed",
            str(SCHEDULE_SEED),
            "--out",
            str(sub_out),
            "--plan-only",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.stdout.strip() == written_text
    assert sub_out.read_text().strip() == written_text
    assert not list((ROOT / "src").rglob("__pycache__"))
    assert not list((ROOT / "tests").rglob("__pycache__"))
