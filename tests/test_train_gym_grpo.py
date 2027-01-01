"""100% offline CPU tests for scripts/train_gym_grpo.py (V1-E-06 GRPO + arm S trainer)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
import types
import uuid
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, cast

import pytest

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger import LedgerStore
from swarmlab.contracts.models import (
    HostileAttestation,
    hostile_set_digest,
    signed_outcome_for,
    witness_receipt_signing_payload,
)
from swarmlab.harness.live_agent import learning_reward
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

WITNESS_KEY = ed25519.keypair_from_seed(b"\x11" * 32)
SESSION_DAEMON_ID = "a" * 32
WITNESS_DAEMON_ID = "b" * 32
SESSION_HOST = "worker-a.internal"
WITNESS_HOST = "worker-b.internal"
HOSTILE_CMD = "python3 -I -m swarmlab.rlvr.gym_verify --hostile-mutant-1"
HOSTILE_REJECT_STDOUT = "SWARMLAB-HOSTILE-V1 REJECT\n"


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


def _parent_checkpoints(adapter_dirs: Mapping[int, Path] | None = None) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for seed in e.ARM_SEEDS["D"]:
        if adapter_dirs is not None:
            adir = adapter_dirs[seed]
            sha = t.hash_adapter_dir(adir)
            out[seed] = t.ParentCheckpoint(
                seed=seed,
                checkpoint_id=f"D-{seed}",
                weights_sha256=sha,
                adapter_path=str(adir),
            )
        else:
            out[seed] = t.ParentCheckpoint(
                seed=seed,
                checkpoint_id=f"D-{seed}",
                weights_sha256=g.digest(f"D-{seed}"),
            )
    return out


def _make_binding(task_id: str, mirror_root: Path) -> GymTaskBinding:
    pid = "gym-" + hashlib.sha256(task_id.encode()).hexdigest()
    pack, _, name = task_id.partition(":")
    filename = f"{name}.py" if pack == h.OSS else "target.py"
    return GymTaskBinding(
        qualified_id=task_id,
        problem_id=pid,
        pack=pack,
        name=name,
        family=name,
        split="train",
        lock_sha256=g.digest("lock"),
        filename=filename,
        mirror=mirror_root / pid,
        base_sha="deadbeef" * 5,
        source_sha256=g.digest("src"),
        frozen_sha256=g.digest("frozen"),
        mirror_sha256=g.digest("mirror"),
        command=("python3", "-I", "-m", "swarmlab.rlvr.gym_verify", pid),
        metric_key="passed" if pack == h.OSS else "speedup",
        baseline=0.0 if pack == h.OSS else 1.0,
        direction=MetricDirection.MAXIMIZE.value,
        replay_seeds=(1, 2),
    )


def _problem_for(binding: GymTaskBinding) -> ProblemSpec:
    return ProblemSpec(
        problem_id=binding.problem_id,
        title=binding.qualified_id,
        description=binding.qualified_id,
        repo_url=str(binding.mirror),
        base_sha=binding.base_sha,
        allowed_paths=(binding.filename,),
        verifier=VerifierSpec(
            command=binding.command,
            metric_key=binding.metric_key,
            direction=MetricDirection(binding.direction),
            parse_mode="json_stdout",
        ),
        baseline_metric=binding.baseline,
    )


def _sample_patch(filename: str = "target.py", tag: str = "fast") -> str:
    return (
        f"diff --git a/{filename} b/{filename}\n"
        f"--- a/{filename}\n"
        f"+++ b/{filename}\n"
        "@@ -1,1 +1,1 @@\n"
        "-return slow(x)\n"
        f"+return {tag}(x)\n"
    )


def _make_signed_witness_bundle(
    binding: GymTaskBinding,
    *,
    verdict: Verdict,
    env_id: str,
    session_node: str = SESSION_HOST,
    witness_node: str = WITNESS_HOST,
    nonce: str | None = None,
    patch_tag: str = "fast",
    cost_microusd: int = 5,
    verifier_ms: int = 20,
    hostile_commands: Sequence[str] = (HOSTILE_CMD,),
) -> tuple[Attempt, bytes, VerificationReceipt, dict[str, object]]:
    patch_diff = _sample_patch(binding.filename, tag=patch_tag)
    draft_attempt = Attempt(
        attempt_id="0" * 64,
        problem_id=binding.problem_id,
        base_sha=binding.base_sha,
        contributor_id="rlvr-test-model",
        model=ModelInfo(family="qwen", model_name="qwen3.5-4b", inference_mode="local_gpu"),
        hypothesis=f"optimize {binding.name}",
        patch_diff=patch_diff,
        changed_paths=(binding.filename,),
        created_at=datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC),
        metadata={
            "harness": "rlvr_env_server.v1",
            "env_id": env_id,
            "session_node": session_node,
            "session_daemon_id": SESSION_DAEMON_ID,
        },
    )
    attempt = draft_attempt.model_copy(update={"attempt_id": compute_attempt_id(draft_attempt)})

    nonce_val = nonce or uuid.uuid4().hex
    run_id = uuid.uuid4().hex
    cmd_sha = sha256_text(shlex.join(binding.command))
    patch_sha = sha256_text(patch_diff)
    metric_value: float | None = (
        (1.0 if binding.pack == h.OSS else 1.5) if verdict is Verdict.PASS else None
    )
    stdout_text = (
        json.dumps({binding.metric_key: metric_value}) + "\n"
        if verdict is Verdict.PASS
        else "fail\n"
    )
    stdout_sha = sha256_text(stdout_text)
    stderr_sha = sha256_text("")
    resolved_metrics = {binding.metric_key: metric_value} if metric_value is not None else {}
    env_digest = "e" * 64

    use_hostile = hostile_commands if verdict is Verdict.PASS else ()
    hostile_cmd_shas = [sha256_text(c) for c in use_hostile]
    hostile_set = hostile_set_digest(hostile_cmd_shas) if hostile_cmd_shas else None

    outcome = signed_outcome_for(verdict)
    assert outcome is not None
    payload = witness_receipt_signing_payload(
        daemon_id=WITNESS_DAEMON_ID,
        run_id=run_id,
        request_nonce=nonce_val,
        base_sha=binding.base_sha,
        patch_sha256=patch_sha,
        command_sha256=cmd_sha,
        environment_digest=env_digest,
        stdout_sha256=stdout_sha,
        stderr_sha256=stderr_sha,
        security_acceptance=True,
        witness_outcome=outcome,
        problem_id=binding.problem_id,
        metric_value=metric_value,
        metrics=resolved_metrics,
        hostile_set_sha256=hostile_set,
    )
    sig_hex = WITNESS_KEY.sign(payload).hex()
    attestations: tuple[HostileAttestation, ...] | None = None
    if hostile_cmd_shas:
        built: list[HostileAttestation] = []
        for idx, hcmd_sha in enumerate(hostile_cmd_shas):
            h_run = f"{run_id}-h-{idx}"
            h_nonce = uuid.uuid4().hex
            h_stdout_sha = sha256_text(HOSTILE_REJECT_STDOUT)
            h_payload = witness_receipt_signing_payload(
                daemon_id=WITNESS_DAEMON_ID,
                run_id=h_run,
                request_nonce=h_nonce,
                base_sha=binding.base_sha,
                patch_sha256=patch_sha,
                command_sha256=hcmd_sha,
                environment_digest=env_digest,
                stdout_sha256=h_stdout_sha,
                stderr_sha256=stderr_sha,
                security_acceptance=True,
                witness_outcome="hostile_rejected_v1",
                problem_id=binding.problem_id,
                hostile_set_sha256=hostile_set,
                hostile_parent_nonce=nonce_val,
            )
            built.append(
                HostileAttestation(
                    command_sha256=hcmd_sha,
                    run_id=h_run,
                    request_nonce=h_nonce,
                    stdout_sha256=h_stdout_sha,
                    stderr_sha256=stderr_sha,
                    signature_hex=WITNESS_KEY.sign(h_payload).hex(),
                )
            )
        attestations = tuple(built)

    draft_receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=binding.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics=resolved_metrics,
        evidence_level=(
            (EvidenceLevel.VERIFIED_ORACLE if use_hostile else EvidenceLevel.LIMITED)
            if verdict is Verdict.PASS
            else EvidenceLevel.UNTESTED
        ),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256=stdout_sha,
        stderr_sha256=stderr_sha,
        duration_seconds=0.25,
        environment_digest=env_digest,
        replayed_from_base_sha=binding.base_sha,
        verified_at=datetime(2027, 1, 1, 12, 0, 5, tzinfo=UTC),
        failure_reason="tests failed" if verdict is Verdict.FAIL else None,
        patch_sha256=patch_sha,
        command_sha256=cmd_sha,
        daemon_id=WITNESS_DAEMON_ID,
        run_id=run_id,
        request_nonce=nonce_val,
        signature_hex=sig_hex,
        signer_pubkey_hex=WITNESS_KEY.public_key_hex,
        hostile_set_sha256=hostile_set,
        hostile_attestations=attestations,
    )
    receipt = draft_receipt.model_copy(update={"receipt_id": compute_receipt_id(draft_receipt)})

    problem = _problem_for(binding)
    computed_reward = learning_reward(problem, receipt, EvidenceLevel.LIMITED)
    score_payload: dict[str, object] = {
        "env_id": env_id,
        "reward": computed_reward,
        "learning_reward": computed_reward,
        "trainable": computed_reward is not None,
        "info": {"frontier_reward": 99.0, "marginal_delta": 12.0, "promoted": True},
        "verdict": receipt.verdict.value,
        "status": "scored",
        "metric_value": receipt.metric_value,
        "metrics": dict(receipt.metrics),
        "evidence_level": int(receipt.evidence_level),
        "security_acceptance": receipt.security_acceptance,
        "attempt_id": attempt.attempt_id,
        "receipt_id": receipt.receipt_id,
        "trajectory_id": "c" * 64,
        "witness_node": witness_node,
        "witness_daemon_id": receipt.daemon_id,
        "witness_environment_digest": receipt.environment_digest,
        "session_node": session_node,
        "session_daemon_id": SESSION_DAEMON_ID,
        "failure_reason": receipt.failure_reason,
        "verifier_ms": verifier_ms,
        "cost_microusd": cost_microusd,
        "anti_vacuity": {
            "checked": True,
            "state": "ok",
            "ok": True,
            "gate_ok": True,
            "gate_verdict": None,
            "patch_guard_rejected": False,
            "vacuous": False,
            "hostile_runs": len(receipt.hostile_attestations or ()),
            "touched_paths": [binding.filename],
            "reason": None,
        },
    }
    return attempt, patch_diff.encode("utf-8"), receipt, score_payload


def _make_episode_result(
    *,
    task_id: str,
    reward: float | None = 1.0,
    outcome: r.EpisodeOutcome = r.EpisodeOutcome.WITNESS_VERIFIED,
    policy_failure_kind: r.PolicyFailureKind | None = None,
    score_payload: Mapping[str, object] | None = None,
    with_score_payload: bool = True,
    turns: tuple[r.PolicyTurn, ...] | None = None,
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
    actual_turns = (
        turns
        if turns is not None
        else (
            r.PolicyTurn(
                message={"role": "assistant", "content": "done"},
                prompt_token_ids=(1, 2),
                action_token_ids=(10, 11, 12),
                completion_logprobs=(-0.5, -0.4, -0.3),
            ),
        )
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
        turns=actual_turns,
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
    signature_verified: bool | None = None,
    distinct_hosts_verified: bool | None = None,
) -> r.ScoreValidationResult:
    is_witness_scored = (
        classification
        in (r.ScoreClassification.VERIFIED_PASS, r.ScoreClassification.VERIFIED_NEGATIVE)
        and verdict in (Verdict.PASS, Verdict.FAIL)
        and valid
        and not invalid_group
    )
    sig_ok = is_witness_scored if signature_verified is None else signature_verified
    hosts_ok = is_witness_scored if distinct_hosts_verified is None else distinct_hosts_verified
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
        security_acceptance=is_witness_scored,
        signature_verified=sig_ok,
        hostile_verified=positive_eligible,
        distinct_hosts_verified=hosts_ok,
        patch_sha256=g.digest("patch") if is_witness_scored else None,
        receipt_id=g.digest("receipt") if is_witness_scored else None,
        attempt_id=g.digest("attempt") if is_witness_scored else None,
        reasons=() if valid else ("invalid",),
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
    mask: tuple[int, ...] = (0, 0, 1, 1, 1),
    token_ids: tuple[int, ...] = (1, 2, 10, 11, 12),
    verifier_ms: int = 15,
    cost_microusd: int | None = 4,
    seed: int = 1,
    reference_sha256: str | None = None,
    with_score_payload: bool = True,
    turns: tuple[r.PolicyTurn, ...] | None = None,
    signature_verified: bool | None = None,
    distinct_hosts_verified: bool | None = None,
) -> Any:
    ep = _make_episode_result(
        task_id=task_id,
        reward=reward,
        outcome=outcome,
        policy_failure_kind=policy_failure_kind,
        with_score_payload=with_score_payload,
        turns=turns,
    )
    val = _make_validation(
        classification=classification,
        verdict=verdict,
        reward=reward,
        valid=valid,
        positive_eligible=positive_eligible,
        invalid_group=invalid_group,
        policy_failure_kind=policy_failure_kind,
        signature_verified=signature_verified,
        distinct_hosts_verified=distinct_hosts_verified,
    )
    return t.EpisodeSample(
        episode_result=ep,
        validation=val,
        behavior_logprobs=beh_lp,
        reference_logprobs=ref_lp,
        generated_mask=mask,
        token_ids=token_ids,
        generated_tokens=sum(mask),
        verifier_ms=verifier_ms,
        cost_microusd=cost_microusd,
        reference_sha256=g.digest(f"D-{seed}") if reference_sha256 is None else reference_sha256,
    )


def _test_grpo_updater(upd: Any) -> Any:
    """Explicit test updater mirroring on-policy step-0 + shifted step-1 updates."""
    shift = 0.0 if upd.step_index == 0 else 0.15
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
        max_ratio_deviation=t.STEP1_RATIO_TOL if upd.step_index == 0 else None,
    )


# Dry-run plan and paired scheduling tests ----------------------------------


def test_plan_is_cpu_only_deterministic_and_pairs_g_and_s() -> None:
    parents = _parent_checkpoints()
    cfg = t.plan(
        manifest_sha256=MANIFEST_SHA,
        parent_checkpoints=parents,
        shuffle_seed=SHUFFLE_SEED,
        schedule_seed=SCHEDULE_SEED,
        max_budget_usd=25.0,
        usd_per_hour=5.0,
    )
    assert cfg["schema_version"] == "swarmlab.train_gym_grpo.plan.v1"
    assert cfg["manifest_sha256"] == MANIFEST_SHA
    assert cfg["student"] == g.STUDENT
    assert cfg["dtype"] == "bfloat16"
    assert cfg["groups"] == 64
    assert cfg["group_size"] == 8
    assert cfg["episodes_per_run"] == 512
    assert cfg["total_runs"] == 6
    assert cfg["total_episodes"] == 3072
    assert cfg["min_informative_groups"] == 16
    assert cfg["max_infra_retries"] == 1
    assert cfg["max_episodes"] == 6144 == t.DEFAULT_MAX_EPISODES
    assert cfg["evaluation_shuffled"] is False
    assert cfg["best_checkpoint_selection"] is False
    assert cfg["train_tasks"] == list(TRAIN_TASKS)
    assert set(cfg["train_tasks"]).isdisjoint(HELDOUT_TASKS)
    assert cfg["decoding"] == dict(
        temperature=0.8,
        top_p=0.95,
        max_tokens=2048,
        max_turns=8,
        seed_policy="sha256-v1",
    )
    assert cfg["optimizer"] == dict(
        name="AdamW",
        lr=1e-6,
        weight_decay=0.0,
        optimizer_steps_per_group=2,
        clip_ratio=0.2,
        kl_coeff=0.02,
        kl_estimator="schulman_k3",
        grad_norm_cap=1.0,
        advantage_eps=1e-8,
        logprob_convention="raw_temperature_1",
        step1_ratio_tol=1e-4,
        zero_token_policy_rule=t.ZERO_TOKEN_POLICY_RULE,
    )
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

    assert runs_by_key["G", 1]["task_schedule"] != runs_by_key["G", 2]["task_schedule"]
    assert runs_by_key["G", 1]["sampling_seeds"] != runs_by_key["G", 2]["sampling_seeds"]
    assert t.build_task_schedule(TRAIN_TASKS, 1, SCHEDULE_SEED) == tuple(
        runs_by_key["G", 1]["task_schedule"]
    )


def test_plan_refuses_heldout_tasks_partial_runs_and_bad_pins() -> None:
    parents = _parent_checkpoints()

    contaminated = [*TRAIN_TASKS[:-1], HELDOUT_TASKS[0]]
    with pytest.raises(ValueError, match="held-out"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            tasks=contaminated,
        )

    with pytest.raises(ValueError, match="arms"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            arms=("G",),
        )

    with pytest.raises(ValueError, match="seeds"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints=parents,
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
            seeds=(1, 2),
        )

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

    with pytest.raises(ValueError, match="exact seeds"):
        t.plan(
            manifest_sha256=MANIFEST_SHA,
            parent_checkpoints={1: parents[1], 2: parents[2]},
            shuffle_seed=SHUFFLE_SEED,
            schedule_seed=SCHEDULE_SEED,
        )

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
    advs, sd, informative = t.normalize_group_rewards([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    assert informative is True
    assert math.isclose(sd, 0.5, rel_tol=0.0, abs_tol=1e-15)
    expected_pos = 0.5 / (0.5 + 1e-8)
    expected_neg = -0.5 / (0.5 + 1e-8)
    for idx, val in enumerate(advs):
        assert math.isclose(val, expected_pos if idx % 2 == 0 else expected_neg, abs_tol=1e-15)
    assert math.isclose(sum(advs), 0.0, abs_tol=1e-12)

    raw = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mu = 0.25
    pop_sd = math.sqrt((1.75**2 + 7 * 0.25**2) / 8.0)
    advs2, sd2, inf2 = t.normalize_group_rewards(raw)
    assert inf2 is True
    assert math.isclose(sd2, pop_sd, abs_tol=1e-15)
    assert math.isclose(advs2[0], (2.0 - mu) / (pop_sd + 1e-8), abs_tol=1e-15)

    for const_val in (0.0, -1.0, 1.5):
        c_advs, c_sd, c_inf = t.normalize_group_rewards([const_val] * 8)
        assert c_inf is False
        assert c_sd == 0.0
        assert c_advs == (0.0,) * 8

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

    adv_orig, sd_orig, inf_orig = t.normalize_group_rewards(s_group.original)
    adv_shuf, sd_shuf, inf_shuf = t.normalize_group_rewards(s_group.assigned)
    assert inf_orig is True and inf_shuf is True
    assert math.isclose(sd_orig, sd_shuf, abs_tol=1e-15)
    assert adv_shuf == tuple(adv_orig[p] for p in expected_perm)

    with pytest.raises(ValueError, match="shuffle_seed"):
        t.assign_group_rewards("S", orig, task_id=task, shuffle_seed=None, seed=1, group_index=7)


# P1-1: Multi-turn cumulative token alignment & mask[0] == 0 enforcement ----


def test_extract_turn_logprobs_multiturn_cumulative_delta_and_refusals() -> None:
    task = TRAIN_TASKS[0]
    # Exact cumulative structure matching tests/test_gym_rollout.py:484-502.
    turns = (
        r.PolicyTurn(
            message={"role": "assistant", "content": "turn 0"},
            prompt_token_ids=(1, 2, 3),
            action_token_ids=(10, 11),
            completion_logprobs=(-0.2, -0.5),
            finish_reason="tool_calls",
        ),
        r.PolicyTurn(
            message={"role": "assistant", "content": "turn 1"},
            prompt_token_ids=(1, 2, 3, 10, 11, 20),
            action_token_ids=(12, 13, 14),
            completion_logprobs=(-0.1, -0.3, -0.4),
            finish_reason="stop",
        ),
        r.PolicyTurn(
            message={"role": "assistant", "content": "turn 2"},
            prompt_token_ids=(1, 2, 3, 10, 11, 20, 12, 13, 14, 21),
            action_token_ids=(15,),
            completion_logprobs=(-0.05,),
            finish_reason="stop",
        ),
    )
    ep = _make_episode_result(task_id=task, turns=turns)
    beh_lp, mask, tok_ids = t.extract_turn_logprobs(ep)
    assert tok_ids == (1, 2, 3, 10, 11, 20, 12, 13, 14, 21, 15)
    assert mask == (0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1)
    assert mask[0] == 0
    assert beh_lp == (0.0, 0.0, 0.0, -0.2, -0.5, 0.0, -0.1, -0.3, -0.4, 0.0, -0.05)

    # Drifting prompt prefix on turn 1 fails closed.
    drifting_turns = (
        turns[0],
        r.PolicyTurn(
            message={"role": "assistant", "content": "drift"},
            prompt_token_ids=(1, 2, 99, 10, 11, 20),
            action_token_ids=(12,),
            completion_logprobs=(-0.1,),
        ),
    )
    with pytest.raises(ValueError, match="prefix mismatch"):
        t.extract_turn_logprobs(_make_episode_result(task_id=task, turns=drifting_turns))

    # Missing prompt_token_ids fails closed (position 0 must be masked prompt).
    no_prompt_turn = (
        r.PolicyTurn(
            message={"role": "assistant", "content": "no prompt"},
            prompt_token_ids=(),
            action_token_ids=(10, 11),
            completion_logprobs=(-0.2, -0.5),
        ),
    )
    with pytest.raises(ValueError, match="missing prompt_token_ids"):
        t.extract_turn_logprobs(_make_episode_result(task_id=task, turns=no_prompt_turn))

    # Missing completion_logprobs NEVER fabricates 0.0; fails closed.
    missing_lp_turn = (
        r.PolicyTurn(
            message={"role": "assistant", "content": "missing lp"},
            prompt_token_ids=(1, 2),
            action_token_ids=(10, 11),
            completion_logprobs=(),
        ),
    )
    with pytest.raises(ValueError, match="completion_logprobs"):
        t.extract_turn_logprobs(_make_episode_result(task_id=task, turns=missing_lp_turn))

    # Empty turns on non-malformed_action fails closed.
    with pytest.raises(ValueError, match="zero turns"):
        t.extract_turn_logprobs(_make_episode_result(task_id=task, turns=()))

    # Empty turns on POLICY_FAILURE:malformed_action returns empty aligned tuples cleanly.
    malformed_ep = _make_episode_result(
        task_id=task,
        outcome=r.EpisodeOutcome.POLICY_FAILURE,
        policy_failure_kind=r.PolicyFailureKind.MALFORMED_ACTION,
        with_score_payload=False,
        turns=(),
    )
    assert t.extract_turn_logprobs(malformed_ep) == ((), (), ())


# Pure-Python GRPO loss math, P1-1 mask[0], P1-3 zero-token, P1-4 step-1 ----


def test_compute_grpo_step_loss_masking_clipping_kl_and_episode_averaging() -> None:
    # 1. Prompt / tool-output masking invariance.
    beh = [(-1.0, -2.0, -0.5, -0.4, -3.0, -0.6), (-4.0, -0.8, -0.7, -5.0)]
    cur = [(-1.0, -2.0, -0.4, -0.5, -3.0, -0.5), (-4.0, -0.7, -0.8, -5.0)]
    ref = [(-1.0, -2.0, -0.6, -0.6, -3.0, -0.7), (-4.0, -0.9, -0.9, -5.0)]
    masks = [[0, 0, 1, 1, 0, 1], [0, 1, 1, 0]]
    advs = [1.0, -1.0]

    base = t.compute_grpo_step_loss(beh, cur, ref, masks, advs)
    beh_alt = [(999.0, -999.0, -0.5, -0.4, 123.0, -0.6), (-777.0, -0.8, -0.7, 888.0)]
    cur_alt = [(-888.0, 777.0, -0.4, -0.5, -321.0, -0.5), (666.0, -0.7, -0.8, -555.0)]
    ref_alt = [(555.0, -444.0, -0.6, -0.6, 222.0, -0.7), (-333.0, -0.9, -0.9, 111.0)]
    alt = t.compute_grpo_step_loss(beh_alt, cur_alt, ref_alt, masks, advs)
    assert alt == base
    assert base.generated_tokens == 5
    assert base.active_episodes == 2

    # 2. Exact ratio clipping at 1 +/- 0.2 and Schulman k3 KL penalty with kl_coeff = 0.02.
    cur_ep0 = -1.0 + math.log(1.6)
    cur_ep1 = -1.0 + math.log(0.5)
    ref_ep1 = cur_ep1 + 0.5
    clipped = t.compute_grpo_step_loss(
        [[0.0, -1.0], [0.0, -1.0]],
        [[0.0, cur_ep0], [0.0, cur_ep1]],
        [[0.0, cur_ep0], [0.0, ref_ep1]],
        [[0, 1], [0, 1]],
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

    # 3. Per-episode averaging FIRST, then active-episode averaging.
    unequal = t.compute_grpo_step_loss(
        [[0.0, -0.5], [0.0, *([-0.5] * 20)]],
        [[0.0, -0.5], [0.0, *([-0.5] * 20)]],
        [[0.0, -0.5], [0.0, *([-0.5] * 20)]],
        [[0, 1], [0, *([1] * 20)]],
        [1.0, -3.0],
    )
    assert math.isclose(unequal.loss, 1.0, abs_tol=1e-15)
    assert unequal.mean_kl == 0.0
    assert unequal.clip_fraction == 0.0
    assert unequal.generated_tokens == 21


def test_compute_grpo_step_loss_mask0_zero_tokens_step1_ratio_and_non_finite() -> None:
    # P1-1: mask[0] == 1 MUST fail closed everywhere.
    with pytest.raises(ValueError, match=r"mask\[0\] must be 0"):
        t.compute_grpo_step_loss([[-0.5]], [[-0.5]], [[-0.5]], [[1]], [1.0])

    # EpisodeSample also refuses mask[0] == 1.
    with pytest.raises(ValueError, match=r"generated_mask\[0\] must be 0"):
        _make_sample(
            task_id=TRAIN_TASKS[0],
            beh_lp=(-0.5,),
            ref_lp=(-0.5,),
            mask=(1,),
            token_ids=(10,),
        )

    # Whole group has zero generated tokens -> fails closed.
    with pytest.raises(ValueError, match="zero generated tokens"):
        t.compute_grpo_step_loss([[0.0, -0.5]], [[0.0, -0.5]], [[0.0, -0.5]], [[0, 0]], [1.0])

    # All episodes with nonzero advantage have 0 generated tokens -> fails closed.
    with pytest.raises(ValueError, match="nonzero advantage"):
        t.compute_grpo_step_loss(
            [(), (0.0, -0.5)],
            [(), (0.0, -0.5)],
            [(), (0.0, -0.5)],
            [(), (0, 1)],
            [1.0, 0.0],
        )

    # P1-3: Zero-token episode alongside active nonzero-advantage episodes contributes 0.0
    # and is excluded from the active-episode objective denominator.
    mixed = t.compute_grpo_step_loss(
        [(), (0.0, -0.5), (0.0, -0.5)],
        [(), (0.0, -0.5), (0.0, -0.5)],
        [(), (0.0, -0.5), (0.0, -0.5)],
        [(), (0, 1), (0, 1)],
        [-1.0, 2.0, -1.0],
    )
    assert mixed.active_episodes == 2
    assert mixed.episode_losses == (0.0, -2.0, 1.0)
    assert math.isclose(mixed.loss, (-2.0 + 1.0) / 2.0, abs_tol=1e-15)
    assert mixed.generated_tokens == 2

    # P1-4: Temperature mismatch on step 1 (T=0.8 behavior logprobs vs raw T=1.0 current)
    # causes |ratio - 1.0| >> 1e-4 and fails closed.
    raw_logits = [2.0, 0.5, -1.0]

    def _log_softmax(vals: Sequence[float], temp: float) -> list[float]:
        scaled = [v / temp for v in vals]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(v - m) for v in scaled))
        return [v - lse for v in scaled]

    raw_lp = _log_softmax(raw_logits, 1.0)[0]
    temp08_lp = _log_softmax(raw_logits, 0.8)[0]
    assert abs(math.exp(raw_lp - temp08_lp) - 1.0) > 1e-2
    with pytest.raises(ValueError, match="step-1 policy ratio mismatch"):
        t.compute_grpo_step_loss(
            [[0.0, temp08_lp]],
            [[0.0, raw_lp]],
            [[0.0, raw_lp]],
            [[0, 1]],
            [1.0],
            max_ratio_deviation=t.STEP1_RATIO_TOL,
        )
    # Matching raw temp-1.0 passes step-1 tolerance cleanly.
    ok_step1 = t.compute_grpo_step_loss(
        [[0.0, raw_lp]],
        [[0.0, raw_lp]],
        [[0.0, raw_lp - 0.1]],
        [[0, 1]],
        [1.0],
        max_ratio_deviation=t.STEP1_RATIO_TOL,
    )
    assert math.isfinite(ok_step1.loss)

    # NaN / Inf / bool in active logprobs fails closed.
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="finite"):
            t.compute_grpo_step_loss([[0.0, -0.5]], [[0.0, bad]], [[0.0, -0.5]], [[0, 1]], [1.0])

    # Non-finite advantage fails closed.
    with pytest.raises(ValueError, match="finite"):
        t.compute_grpo_step_loss(
            [[0.0, -0.5]], [[0.0, -0.5]], [[0.0, -0.5]], [[0, 1]], [float("nan")]
        )

    # Ratio overflow fails closed.
    with pytest.raises(ValueError, match="overflow"):
        t.compute_grpo_step_loss(
            [[0.0, -1000.0]], [[0.0, 1000.0]], [[0.0, 1000.0]], [[0, 1]], [1.0]
        )

    # Invalid mask bit fails closed.
    with pytest.raises(ValueError, match="0/1"):
        t.compute_grpo_step_loss([[0.0, -0.5]], [[0.0, -0.5]], [[0.0, -0.5]], [[0, 2]], [1.0])


# Witness score classification, P1-2 reference scorer, P2-1 Witness controls -


def test_classify_episode_for_grpo_all_outcomes_and_distinct_hosts() -> None:
    task = TRAIN_TASKS[0]

    s_pass = _make_sample(task_id=task, reward=1.5)
    assert t.classify_episode_for_grpo(s_pass.episode_result, s_pass.validation) == (
        False,
        1.5,
        "verified_pass",
    )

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

    # P2-1: Witness-scored PASS or FAIL without distinct_hosts_verified is refused (retryable).
    s_pass_same_host = _make_sample(task_id=task, reward=1.5, distinct_hosts_verified=False)
    assert t.classify_episode_for_grpo(
        s_pass_same_host.episode_result, s_pass_same_host.validation
    ) == (True, None, "distinct_hosts_not_verified")

    s_fail_same_host = _make_sample(
        task_id=task,
        reward=0.0,
        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
        verdict=Verdict.FAIL,
        positive_eligible=False,
        distinct_hosts_verified=False,
    )
    assert t.classify_episode_for_grpo(
        s_fail_same_host.episode_result, s_fail_same_host.validation
    ) == (True, None, "distinct_hosts_not_verified")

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

    # Witness timeout -> retryable infra.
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


def test_make_gym_rollout_runner_mandatory_controls_and_real_signed_witness(
    tmp_path: Path,
) -> None:
    task_id = TRAIN_TASKS[0]
    binding = _make_binding(task_id, tmp_path / "mirrors")
    ref_sha = g.digest("D-1")

    def _const_ref_lp(_toks: tuple[int, ...], mask: tuple[int, ...]) -> tuple[float, ...]:
        return tuple(-0.75 if m else 0.0 for m in mask)

    ref_scorer = t.BoundReferenceScorer(
        reference_sha256=ref_sha,
        fn=_const_ref_lp,
    )
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    store = LedgerStore(ledger_dir)
    resolver = t.make_ledger_artifact_resolver(ledger_dir)
    seen_nonces: set[str] = set()
    pubkeys = {WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex}

    score_queue: list[dict[str, object]] = []
    env_ids: list[str] = []

    class _FakeClient:
        def reset(self, tid: str) -> Mapping[str, object]:
            assert tid == task_id
            env_id = env_ids.pop(0)
            return {
                "env_id": env_id,
                "problem_id": binding.problem_id,
                "system_prompt": "system prompt",
                "observation": "initial observation",
                "max_turns": 8,
            }

        def step(self, env_id: str, action: object) -> Mapping[str, object]:
            return {"observation": "finished", "done": True, "info": {"finished": True, "ok": True}}

        def score(self, env_id: str) -> Mapping[str, object]:
            return score_queue.pop(0)

        def close(self, env_id: str) -> Mapping[str, object]:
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

    client = _FakeClient()

    # P1-2 & P2-1: Refuses missing/mismatched reference_scorer, artifact_resolver, session_host, seen_nonces.
    with pytest.raises(ValueError, match="reference_scorer"):
        t.make_gym_rollout_runner(
            client=client,
            bindings={task_id: binding},
            policy_factory=_policy_factory,
            trusted_witness_pubkeys=pubkeys,
            reference_sha256=ref_sha,
            reference_scorer=cast(Any, None),
            artifact_resolver=resolver,
            session_host=SESSION_HOST,
            seen_nonces=seen_nonces,
        )
    with pytest.raises(ValueError, match="does not match pinned reference_sha256"):
        t.make_gym_rollout_runner(
            client=client,
            bindings={task_id: binding},
            policy_factory=_policy_factory,
            trusted_witness_pubkeys=pubkeys,
            reference_sha256=g.digest("other-D"),
            reference_scorer=ref_scorer,
            artifact_resolver=resolver,
            session_host=SESSION_HOST,
            seen_nonces=seen_nonces,
        )
    with pytest.raises(ValueError, match="artifact_resolver"):
        t.make_gym_rollout_runner(
            client=client,
            bindings={task_id: binding},
            policy_factory=_policy_factory,
            trusted_witness_pubkeys=pubkeys,
            reference_sha256=ref_sha,
            reference_scorer=ref_scorer,
            artifact_resolver=cast(Any, None),
            session_host=SESSION_HOST,
            seen_nonces=seen_nonces,
        )
    with pytest.raises(ValueError, match="session_host"):
        t.make_gym_rollout_runner(
            client=client,
            bindings={task_id: binding},
            policy_factory=_policy_factory,
            trusted_witness_pubkeys=pubkeys,
            reference_sha256=ref_sha,
            reference_scorer=ref_scorer,
            artifact_resolver=resolver,
            session_host="   ",
            seen_nonces=seen_nonces,
        )
    with pytest.raises(ValueError, match="seen_nonces"):
        t.make_gym_rollout_runner(
            client=client,
            bindings={task_id: binding},
            policy_factory=_policy_factory,
            trusted_witness_pubkeys=pubkeys,
            reference_sha256=ref_sha,
            reference_scorer=ref_scorer,
            artifact_resolver=resolver,
            session_host=SESSION_HOST,
            seen_nonces=cast(Any, None),
        )
    with pytest.raises(ValueError, match="require_distinct_hosts"):
        t.make_gym_rollout_runner(
            client=client,
            bindings={task_id: binding},
            policy_factory=_policy_factory,
            trusted_witness_pubkeys=pubkeys,
            reference_sha256=ref_sha,
            reference_scorer=ref_scorer,
            artifact_resolver=resolver,
            session_host=SESSION_HOST,
            seen_nonces=seen_nonces,
            require_distinct_hosts=False,
        )

    runner = t.make_gym_rollout_runner(
        client=client,
        bindings={task_id: binding},
        policy_factory=_policy_factory,
        trusted_witness_pubkeys=pubkeys,
        reference_sha256=ref_sha,
        reference_scorer=ref_scorer,
        artifact_resolver=resolver,
        session_host=SESSION_HOST,
        seen_nonces=seen_nonces,
        expected_hostile_commands={task_id: (HOSTILE_CMD,)},
    )
    req = t.EpisodeRequest(
        arm="G", seed=1, group_index=0, episode_index=0, task_id=task_id, sampling_seed=42
    )

    def unavailable(*_args: Any) -> Any:
        raise t.EpisodeInfraError("ledger unavailable")

    ledger_failure = t.make_gym_rollout_runner(
        client=client,
        bindings={task_id: binding},
        policy_factory=_policy_factory,
        trusted_witness_pubkeys=pubkeys,
        reference_sha256=ref_sha,
        reference_scorer=ref_scorer,
        artifact_resolver=unavailable,
        session_host=SESSION_HOST,
        seen_nonces=seen_nonces,
    )
    env_ids.append("ledger-failure")
    score_queue.append({"cost_microusd": 77})
    with pytest.raises(t.EpisodeInfraError) as failed:
        ledger_failure(req)
    assert failed.value.cost_microusd == 77
    assert failed.value.generated_tokens == 2
    assert failed.value.verifier_ms > 0

    # 1. Real signed Ed25519 Witness PASS through gym_rollout.validate_score + LedgerStore.
    pass_env = "1" * 32
    pass_attempt, _, pass_receipt, pass_payload = _make_signed_witness_bundle(
        binding, verdict=Verdict.PASS, env_id=pass_env, patch_tag="fast_pass"
    )
    store.save_attempt(pass_attempt)
    store.save_receipt(pass_receipt)
    env_ids.append(pass_env)
    score_queue.append(pass_payload)
    pass_sample = runner(req)
    assert pass_sample.validation.valid is True
    assert pass_sample.validation.positive_eligible is True
    assert pass_sample.validation.signature_verified is True
    assert pass_sample.validation.distinct_hosts_verified is True
    assert pass_sample.validation.classification is r.ScoreClassification.VERIFIED_PASS
    assert pass_sample.reference_sha256 == ref_sha
    assert pass_sample.behavior_logprobs == (0.0, 0.0, 0.0, -0.4, -0.6)
    assert pass_sample.reference_logprobs == (0.0, 0.0, 0.0, -0.75, -0.75)
    assert pass_sample.reference_logprobs != pass_sample.behavior_logprobs
    assert pass_receipt.request_nonce in seen_nonces
    assert t.classify_episode_for_grpo(pass_sample.episode_result, pass_sample.validation)[2] == (
        "verified_pass"
    )

    # 2. Real signed Ed25519 Witness FAIL through gym_rollout.validate_score + LedgerStore.
    fail_env = "2" * 32
    fail_attempt, _, fail_receipt, fail_payload = _make_signed_witness_bundle(
        binding, verdict=Verdict.FAIL, env_id=fail_env, patch_tag="fast_fail"
    )
    store.save_attempt(fail_attempt)
    store.save_receipt(fail_receipt)
    env_ids.append(fail_env)
    score_queue.append(fail_payload)
    fail_sample = runner(req)
    assert fail_sample.validation.valid is True
    assert fail_sample.validation.signature_verified is True
    assert fail_sample.validation.distinct_hosts_verified is True
    assert fail_sample.validation.classification is r.ScoreClassification.VERIFIED_NEGATIVE
    assert fail_sample.validation.verdict is Verdict.FAIL
    assert t.classify_episode_for_grpo(fail_sample.episode_result, fail_sample.validation)[2] == (
        "verified_fail"
    )

    # 3. Nonce replay fails closed (invalid_group=True).
    env_ids.append(pass_env)
    score_queue.append(pass_payload)
    replayed_sample = runner(req)
    assert replayed_sample.validation.valid is False
    assert replayed_sample.validation.invalid_group is True

    # 4. Same-host Witness (witness_node == session_host) fails closed on PASS and FAIL.
    same_env = "3" * 32
    same_attempt, _, same_receipt, same_payload = _make_signed_witness_bundle(
        binding,
        verdict=Verdict.PASS,
        env_id=same_env,
        witness_node=SESSION_HOST,
        patch_tag="same_host_pass",
    )
    store.save_attempt(same_attempt)
    store.save_receipt(same_receipt)
    env_ids.append(same_env)
    score_queue.append(same_payload)
    same_host_sample = runner(req)
    assert same_host_sample.validation.distinct_hosts_verified is False
    assert same_host_sample.validation.invalid_group is True

    # 5. Held-out binding refused fail-closed.
    held_binding = replace(binding, split="held_out")
    bad_runner = t.make_gym_rollout_runner(
        client=client,
        bindings={task_id: held_binding},
        policy_factory=_policy_factory,
        trusted_witness_pubkeys=pubkeys,
        reference_sha256=ref_sha,
        reference_scorer=ref_scorer,
        artifact_resolver=resolver,
        session_host=SESSION_HOST,
        seen_nonces=seen_nonces,
    )
    with pytest.raises(t.GRPOAbortError, match="non-train"):
        bad_runner(req)


# P1-3: Zero-token malformed_action regression test in an informative group -


def test_zero_token_malformed_action_participates_in_group_norm_and_active_loss(
    tmp_path: Path,
) -> None:
    task_id = TRAIN_TASKS[0]
    binding = _make_binding(task_id, tmp_path / "mirrors")
    parents = _parent_checkpoints()
    ref_sha = parents[1].weights_sha256

    def _const_ref_lp(_toks: tuple[int, ...], mask: tuple[int, ...]) -> tuple[float, ...]:
        return tuple(-0.7 if m else 0.0 for m in mask)

    ref_scorer = t.BoundReferenceScorer(
        reference_sha256=ref_sha,
        fn=_const_ref_lp,
    )

    class _ZeroTokenMalformedClient:
        def reset(self, tid: str) -> Mapping[str, object]:
            return {
                "env_id": "4" * 32,
                "problem_id": binding.problem_id,
                "system_prompt": "sys",
                "observation": "obs",
                "max_turns": 8,
            }

        def step(self, env_id: str, action: object) -> Mapping[str, object]:
            raise AssertionError("step must not run when >16 tool calls trip malformed_action")

        def score(self, env_id: str) -> Mapping[str, object]:
            raise AssertionError("score must not run when >16 tool calls trip malformed_action")

        def close(self, env_id: str) -> Mapping[str, object]:
            return {"closed": True}

    def _too_many_tools_policy(_messages: Any) -> r.PolicyTurn:
        return r.PolicyTurn(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                    for i in range(17)
                ],
            },
            prompt_token_ids=(1, 2),
            action_token_ids=(10,),
            completion_logprobs=(-0.5,),
        )

    def _too_many_factory(_req: Any) -> r.RolloutPolicy:
        return _too_many_tools_policy

    def _empty_resolver(
        _req: Any, _ep: r.EpisodeResult
    ) -> tuple[Attempt | None, bytes | None, VerificationReceipt | None]:
        return None, None, None

    runner = t.make_gym_rollout_runner(
        client=_ZeroTokenMalformedClient(),
        bindings={task_id: binding},
        policy_factory=_too_many_factory,
        trusted_witness_pubkeys={WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex},
        reference_sha256=ref_sha,
        reference_scorer=ref_scorer,
        artifact_resolver=_empty_resolver,
        session_host=SESSION_HOST,
        seen_nonces=set(),
    )
    malformed_sample = runner(
        t.EpisodeRequest(
            arm="G", seed=1, group_index=0, episode_index=0, task_id=task_id, sampling_seed=99
        )
    )
    assert malformed_sample.episode_result.turns == ()
    assert malformed_sample.generated_tokens == 0
    assert malformed_sample.cost_microusd == 0
    assert malformed_sample.token_ids == ()
    assert malformed_sample.validation.classification is r.ScoreClassification.POLICY_FAILURE
    assert malformed_sample.validation.policy_failure_kind is r.PolicyFailureKind.MALFORMED_ACTION

    # Run a full 64-group branch where episode 0 of every informative group is a zero-token malformed_action.
    observed_active_counts: list[int] = []

    def _branch_runner(req: Any) -> Any:
        if req.episode_index == 0:
            return _make_sample(
                task_id=req.task_id,
                reward=0.0,
                outcome=r.EpisodeOutcome.POLICY_FAILURE,
                classification=r.ScoreClassification.POLICY_FAILURE,
                verdict=None,
                positive_eligible=False,
                policy_failure_kind=r.PolicyFailureKind.MALFORMED_ACTION,
                beh_lp=(),
                ref_lp=(),
                mask=(),
                token_ids=(),
                with_score_payload=False,
                turns=(),
                cost_microusd=0,
            )
        if req.episode_index % 2 == 0:
            return _make_sample(task_id=req.task_id, reward=1.5)
        return _make_sample(
            task_id=req.task_id,
            reward=0.0,
            classification=r.ScoreClassification.VERIFIED_NEGATIVE,
            verdict=Verdict.FAIL,
            positive_eligible=False,
        )

    def _tracking_updater(upd: Any) -> Any:
        metrics = _test_grpo_updater(upd)
        observed_active_counts.append(metrics.active_episodes)
        assert len(upd.reward_group.original) == 8
        assert upd.samples[0].generated_tokens == 0
        assert metrics.episode_losses[0] == 0.0
        assert metrics.episode_kls[0] == 0.0
        return metrics

    res = t.run_branch(
        arm="G",
        seed=1,
        checkpoint_id="G-1",
        parent_checkpoint=parents[1],
        schedule_seed=SCHEDULE_SEED,
        shuffle_seed=None,
        episode_runner=_branch_runner,
        group_updater=_tracking_updater,
        max_cost_microusd=10000,
    )
    assert res.summary["informative_groups"] == 64
    assert observed_active_counts == [7] * 128

    # Non-malformed_action with 0 generated tokens MUST fail closed.
    def _illegal_zero_token_runner(req: Any) -> Any:
        if req.group_index == 0 and req.episode_index == 0:
            return _make_sample(
                task_id=req.task_id,
                reward=1.0,
                beh_lp=(),
                ref_lp=(),
                mask=(),
                token_ids=(),
            )
        return _make_sample(task_id=req.task_id, reward=0.0)

    with pytest.raises(t.GRPOAbortError, match="zero generated tokens refused"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_illegal_zero_token_runner,
            group_updater=_test_grpo_updater,
        )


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


def test_run_branch_requires_explicit_updater_and_reference_sha256() -> None:
    parents = _parent_checkpoints()
    assert not hasattr(t, "_default_reference_updater")

    def _simple_runner(req: Any) -> Any:
        return _make_sample(task_id=req.task_id)

    def _wrong_ref_runner(req: Any) -> Any:
        return _make_sample(task_id=req.task_id, reference_sha256=g.digest("wrong-parent"))

    # Missing group_updater fails closed (TypeError / ValueError).
    with pytest.raises(TypeError):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_simple_runner,
        )
    with pytest.raises(ValueError, match="group_updater is required"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_simple_runner,
            group_updater=cast(Any, None),
        )

    # Mismatched sample.reference_sha256 aborts fail-closed.
    with pytest.raises(t.GRPOAbortError, match="reference_sha256 missing or mismatch"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_wrong_ref_runner,
            group_updater=_test_grpo_updater,
        )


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
                _seed: int = seed,
                _ep_seeds: list[tuple[int, int, int]] = ep_seeds,
            ) -> Any:
                _ep_seeds.append((req.group_index, req.episode_index, req.sampling_seed))
                if req.group_index < 16:
                    return _make_sample(
                        task_id=req.task_id,
                        reward=0.0,
                        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
                        verdict=Verdict.FAIL,
                        positive_eligible=False,
                        seed=_seed,
                    )
                if req.episode_index % 3 == 0:
                    return _make_sample(task_id=req.task_id, reward=1.5, seed=_seed)
                if req.episode_index % 3 == 1:
                    return _make_sample(
                        task_id=req.task_id,
                        reward=0.0,
                        classification=r.ScoreClassification.VERIFIED_NEGATIVE,
                        verdict=Verdict.FAIL,
                        positive_eligible=False,
                        seed=_seed,
                    )
                return _make_sample(
                    task_id=req.task_id,
                    reward=-1.0,
                    outcome=r.EpisodeOutcome.POLICY_FAILURE,
                    classification=r.ScoreClassification.POLICY_FAILURE,
                    verdict=None,
                    positive_eligible=False,
                    policy_failure_kind=r.PolicyFailureKind.NO_PATCH,
                    seed=_seed,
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
                return _test_grpo_updater(upd)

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
            assert res.summary["aborted"] is False
            assert res.summary["informative_groups"] == 48
            assert res.summary["skipped_constant_groups"] == 16
            assert res.summary["optimizer_steps"] == 96
            assert res.summary["infra_retries"] == 0
            assert res.summary["evaluation_shuffled"] is False
            assert len(step_calls) == 96
            assert step_calls == [(g_idx, s_idx) for g_idx in range(16, 64) for s_idx in (0, 1)]
            assert len(res.metrics_rows) == 64

            jsonl_lines = (branch_dir / "group_metrics.jsonl").read_text().splitlines()
            assert len(jsonl_lines) == 64
            loaded_run = e.TrainingRun.model_validate_json(
                (branch_dir / "training_run.json").read_text()
            )
            assert loaded_run == res.training_run

            training_runs.append(res.training_run)
            seen_orders[arm, seed] = [grp.task_id for grp in res.training_run.groups]
            seen_sampling_seeds[arm, seed] = ep_seeds

    for seed in (1, 2, 3):
        assert seen_orders["G", seed] == seen_orders["S", seed]
        assert seen_sampling_seeds["G", seed] == seen_sampling_seeds["S", seed]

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


# P2-2 & P2-3: Exact cost/wall-time caps and abort evidence preservation ----


def test_run_branch_preserves_abort_evidence_on_lt16_informative_groups(tmp_path: Path) -> None:
    parents = _parent_checkpoints()
    updater_calls = 0
    out_dir = tmp_path / "abort_lt16"

    def _runner(req: Any) -> Any:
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
        return _test_grpo_updater(upd)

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
            out_dir=out_dir,
        )
    assert updater_calls == 15 * 2
    assert not (out_dir / "training_run.json").exists()
    summary = json.loads((out_dir / "branch_summary.json").read_text())
    assert summary["aborted"] is True
    assert "minimum required 16" in summary["abort_reason"]
    assert summary["informative_groups"] == 15
    assert summary["skipped_constant_groups"] == 49
    assert summary["completed_groups"] == 64
    reward_log = json.loads((out_dir / "reward_log.json").read_text())
    assert reward_log["aborted"] is True
    assert len(reward_log["groups"]) == 64
    assert len((out_dir / "group_metrics.jsonl").read_text().splitlines()) == 64


def test_run_branch_failed_attempt_cost_missing_cost_and_midgroup_wall_time(
    tmp_path: Path,
) -> None:
    parents = _parent_checkpoints()

    # 1. Failed attempt cost/tokens/verifier_ms are charged BEFORE retry classification.
    def _retry_cost_runner(req: Any) -> Any:
        if req.group_index == 0 and req.episode_index == 0 and req.attempt == 0:
            return _make_sample(
                task_id=req.task_id,
                reward=None,
                classification=r.ScoreClassification.INVALID,
                verdict=Verdict.ERROR,
                valid=False,
                positive_eligible=False,
                invalid_group=True,
                cost_microusd=100,
                verifier_ms=50,
            )
        return _make_sample(
            task_id=req.task_id,
            reward=1.0 if req.episode_index % 2 == 0 else 0.0,
            cost_microusd=10,
            verifier_ms=5,
        )

    res = t.run_branch(
        arm="G",
        seed=1,
        checkpoint_id="G-1",
        parent_checkpoint=parents[1],
        schedule_seed=SCHEDULE_SEED,
        shuffle_seed=None,
        episode_runner=_retry_cost_runner,
        group_updater=_test_grpo_updater,
    )
    # 512 accepted * 10 + 1 failed attempt * 100 = 5220 microusd; 512*5 + 50 = 2610 ms.
    assert res.summary["total_cost_microusd"] == 512 * 10 + 100
    assert res.summary["total_verifier_ms"] == 512 * 5 + 50
    assert res.summary["total_attempted_episodes"] == 513
    assert res.summary["infra_retries"] == 1

    # 2. Failed attempt cost triggers cost cap immediately BEFORE accepting retry.
    cost_abort_dir = tmp_path / "cost_abort"
    with pytest.raises(t.GRPOAbortError, match="cost budget"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_retry_cost_runner,
            group_updater=_test_grpo_updater,
            out_dir=cost_abort_dir,
            max_cost_microusd=105,
        )
    assert not (cost_abort_dir / "training_run.json").exists()
    cost_summary = json.loads((cost_abort_dir / "branch_summary.json").read_text())
    assert cost_summary["aborted"] is True
    assert cost_summary["total_cost_microusd"] == 110
    assert cost_summary["infra_retries"] == 1

    # 3. Missing/malformed cost_microusd (None) fails closed when cost cap is active.
    def _missing_cost_runner(req: Any) -> Any:
        return _make_sample(task_id=req.task_id, cost_microusd=None)

    missing_cost_dir = tmp_path / "missing_cost"
    with pytest.raises(t.GRPOAbortError, match="missing or malformed cost_microusd"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_missing_cost_runner,
            group_updater=_test_grpo_updater,
            out_dir=missing_cost_dir,
            max_cost_microusd=1000,
        )
    assert json.loads((missing_cost_dir / "branch_summary.json").read_text())["aborted"] is True

    # 4. Mid-group wall-time cap triggers after episode 2 (NOT waiting until end of group!).
    now = [0.0]
    episodes_run = 0

    def _slow_episode_runner(req: Any) -> Any:
        nonlocal episodes_run
        episodes_run += 1
        now[0] += 4.0
        return _make_sample(
            task_id=req.task_id,
            reward=1.0 if req.episode_index % 2 == 0 else 0.0,
        )

    wall_abort_dir = tmp_path / "wall_abort"
    with pytest.raises(t.GRPOAbortError, match="wall-time budget"):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=parents[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=_slow_episode_runner,
            group_updater=_test_grpo_updater,
            out_dir=wall_abort_dir,
            max_wall_seconds=10.0,
            clock=lambda: now[0],
        )
    # 3 episodes * 4s = 12s > 10s -> aborted mid-group at episode 2, NEVER ran all 8 episodes!
    assert episodes_run == 3
    wall_summary = json.loads((wall_abort_dir / "branch_summary.json").read_text())
    assert wall_summary["aborted"] is True
    assert wall_summary["aborted_at_group"] == 0
    assert wall_summary["aborted_at_episode"] == 2


@pytest.mark.parametrize(
    "failure_mode",
    ["infra_error", "invalid_group", "witness_timeout", "env_exception"],
)
def test_run_branch_bounded_single_infra_retry_recovers_or_aborts(
    failure_mode: str,
    tmp_path: Path,
) -> None:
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
        group_updater=_test_grpo_updater,
    )
    assert res.summary["infra_retries"] == 1
    assert len(replayed_requests) == 2
    assert replayed_requests[0].attempt == 0 and replayed_requests[1].attempt == 1
    assert replayed_requests[0].task_id == replayed_requests[1].task_id
    assert replayed_requests[0].sampling_seed == replayed_requests[1].sampling_seed

    abort_attempts: list[int] = []
    abort_dir = tmp_path / f"retry_abort_{failure_mode}"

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
            group_updater=_test_grpo_updater,
            out_dir=abort_dir,
        )
    assert abort_attempts == [0, 1]
    assert not (abort_dir / "training_run.json").exists()
    abort_summary = json.loads((abort_dir / "branch_summary.json").read_text())
    assert abort_summary["aborted"] is True
    assert abort_summary["completed_groups"] == 2
    assert abort_summary["infra_retries"] == 1
    assert len((abort_dir / "group_metrics.jsonl").read_text().splitlines()) == 2


# P2-4: Stub-Torch tests for TorchGRPOUpdater and FrozenReferenceScorer -----


@pytest.mark.parametrize("failure", ["zero", "transport", "alarm", "retry", "ledger", "oom"])
def test_abort_evidence_and_attempt_limits(tmp_path: Path, failure: str) -> None:
    calls: list[Any] = []

    def runner(req: Any) -> Any:
        calls.append(req)
        if failure == "zero":
            return _make_sample(
                task_id=req.task_id,
                reward=0.0,
                outcome=r.EpisodeOutcome.POLICY_FAILURE,
                classification=r.ScoreClassification.POLICY_FAILURE,
                verdict=None,
                positive_eligible=False,
                policy_failure_kind=r.PolicyFailureKind.MALFORMED_ACTION,
                beh_lp=(),
                ref_lp=(),
                mask=(),
                token_ids=(),
                with_score_payload=False,
                turns=(),
                cost_microusd=0,
            )
        if failure == "alarm":
            import signal

            previous = signal.signal(signal.SIGALRM, t._wall_interrupt)
            try:
                signal.raise_signal(signal.SIGALRM)
            finally:
                signal.signal(signal.SIGALRM, previous)
        if failure == "oom":
            raise RuntimeError("OOM")
        if failure == "ledger":
            raise t.LedgerIntegrityError("broken")
        raise TimeoutError("transport")

    with pytest.raises((t.GRPOAbortError, RuntimeError, t.LedgerIntegrityError)):
        t.run_branch(
            arm="G",
            seed=1,
            checkpoint_id="G-1",
            parent_checkpoint=_parent_checkpoints()[1],
            schedule_seed=SCHEDULE_SEED,
            shuffle_seed=None,
            episode_runner=runner,
            group_updater=_test_grpo_updater,
            out_dir=tmp_path,
            attempt_limit=1 if failure == "retry" else None,
            max_cost_microusd=None if failure == "retry" else 100,
        )
    summary = json.loads((tmp_path / "branch_summary.json").read_text())
    assert summary["aborted"]
    assert summary["total_attempted_episodes"] == len(calls) == (8 if failure == "zero" else 1)
    assert summary["cost_microusd_known"] == (failure == "zero")
    assert (tmp_path / "group_metrics.jsonl").exists()
    assert (tmp_path / "reward_log.json").exists()
    assert not (tmp_path / "training_run.json").exists()
    assert {
        "zero": "zero generated tokens",
        "transport": "missing cost",
        "alarm": "sigalrm",
        "retry": "max_episodes",
        "ledger": "broken",
        "oom": "OOM",
    }[failure] in summary["abort_reason"]


def test_tokenizer_pin_requires_path() -> None:
    with pytest.raises(ValueError, match="requires --student-tokenizer"):
        t._DefaultTorchLiveBackend(
            config={"student_tokenizer_sha256": MANIFEST_SHA}, student_tokenizer_path=None
        )


def _build_stub_torch() -> tuple[ModuleType, dict[str, Any]]:
    """Minimal pure-Python Torch stub verifying per-episode backward, clip_grad_norm_, and AdamW."""
    state: dict[str, Any] = {
        "next_graph_id": 0,
        "active_episode_graphs": set(),
        "max_simultaneous_episode_graphs": 0,
        "backward_scales": [],
        "clip_calls": [],
        "step_calls": 0,
        "adamw_kwargs": [],
        "inject_nan_grad": False,
    }

    class _FakeTensor:
        def __init__(
            self,
            data: Any,
            *,
            dtype: str = "float32",
            device: str = "cpu",
            requires_grad: bool = False,
            graph_id: int | None = None,
            scale: float = 1.0,
        ) -> None:
            self._data = data
            self.dtype = dtype
            self.device = device
            self.requires_grad = requires_grad
            self.grad: Any = None
            self._graph_id = graph_id
            self._scale = scale
            if graph_id is not None:
                state["active_episode_graphs"].add(graph_id)
                state["max_simultaneous_episode_graphs"] = max(
                    state["max_simultaneous_episode_graphs"],
                    len(state["active_episode_graphs"]),
                )

        @property
        def ndim(self) -> int:
            raw: Any = self._data
            if isinstance(raw, list):
                items = cast(list[Any], raw)
                if items and isinstance(items[0], list):
                    inner = cast(list[Any], items[0])
                    if inner and isinstance(inner[0], list):
                        return 3
                    return 2
                return 1
            return 0

        @property
        def shape(self) -> tuple[int, ...]:
            d: Any = self._data
            dims: list[int] = []
            while isinstance(d, list):
                seq = cast(list[Any], d)
                dims.append(len(seq))
                d = seq[0] if seq else None
            return tuple(dims)

        def float(self) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return _FakeTensor(self._data, dtype=self.dtype, device=self.device)

        def cpu(self) -> _FakeTensor:
            return self

        def tolist(self) -> Any:
            return self._data

        def to(self, dtype: str | None = None) -> _FakeTensor:
            if dtype == "bool":
                return _FakeTensor([bool(x) for x in self._data], dtype="bool", device=self.device)
            if dtype == "float32":
                return _FakeTensor(
                    [float(x) for x in self._data], dtype="float32", device=self.device
                )
            return self

        def requires_grad_(self, flag: bool) -> _FakeTensor:
            self.requires_grad = flag
            return self

        def item(self) -> float | int | bool:
            raw: Any = self._data
            if isinstance(raw, list):
                return cast(float | int | bool, cast(list[Any], raw)[0])
            return cast(float | int | bool, raw)

        def all(self) -> _FakeTensor:
            return _FakeTensor(all(bool(x) for x in self._data), dtype="bool")

        def sum(self) -> _FakeTensor:
            return _FakeTensor(sum(self._data), dtype=self.dtype)

        def mean(self) -> _FakeTensor:
            vals = self._data
            return _FakeTensor(
                sum(vals) / len(vals),
                dtype=self.dtype,
                device=self.device,
                graph_id=self._graph_id,
                scale=self._scale,
            )

        def __getitem__(self, idx: Any) -> _FakeTensor:
            if isinstance(idx, _FakeTensor) and idx.dtype == "bool":
                selected = [v for v, m in zip(self._data, idx._data, strict=True) if m]
                return _FakeTensor(selected, dtype=self.dtype, graph_id=self._graph_id)
            if isinstance(idx, tuple):
                idx_t = cast(tuple[Any, ...], idx)
                if len(idx_t) == 3:
                    return _FakeTensor(
                        [[row for row in batch[idx_t[1]]] for batch in self._data],
                        dtype=self.dtype,
                        graph_id=self._graph_id,
                    )
                if len(idx_t) == 2:
                    return _FakeTensor([batch[idx_t[1]] for batch in self._data], dtype=self.dtype)
            if isinstance(idx, int):
                return _FakeTensor(self._data[idx], dtype=self.dtype)
            return _FakeTensor(self._data[idx], dtype=self.dtype, graph_id=self._graph_id)

        def unsqueeze(self, dim: int) -> _FakeTensor:
            if dim == -1:
                return _FakeTensor([[[x] for x in batch] for batch in self._data], dtype=self.dtype)
            raise NotImplementedError

        def squeeze(self, dim: int) -> _FakeTensor:
            if dim == -1:
                return _FakeTensor(
                    [[x[0] for x in batch] for batch in self._data],
                    dtype=self.dtype,
                    graph_id=self._graph_id,
                )
            if dim == 0:
                return _FakeTensor(self._data[0], dtype=self.dtype, graph_id=self._graph_id)
            raise NotImplementedError

        def gather(self, *, dim: int, index: _FakeTensor) -> _FakeTensor:
            assert dim == -1
            out: list[Any] = []
            for b_logits, b_idx in zip(self._data, index._data, strict=True):
                row: list[Any] = []
                for step_logits, idx_list in zip(b_logits, b_idx, strict=True):
                    row.append([step_logits[idx_list[0]]])
                out.append(row)
            return _FakeTensor(out, dtype=self.dtype, graph_id=self._graph_id)

        def __eq__(self, other: object) -> _FakeTensor:  # type: ignore[override]
            return _FakeTensor([x == other for x in self._data], dtype="bool")

        def __or__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(
                [a or b for a, b in zip(self._data, other._data, strict=True)], dtype="bool"
            )

        def __lt__(self, other: float) -> _FakeTensor:
            return _FakeTensor([x < other for x in self._data], dtype="bool")

        def __gt__(self, other: float) -> _FakeTensor:
            return _FakeTensor([x > other for x in self._data], dtype="bool")

        def __sub__(self, other: Any) -> _FakeTensor:
            if isinstance(other, _FakeTensor):
                return _FakeTensor(
                    [a - b for a, b in zip(self._data, other._data, strict=True)],
                    dtype=self.dtype,
                    graph_id=self._graph_id if self._graph_id is not None else other._graph_id,
                )
            return _FakeTensor(
                [a - float(other) for a in self._data],
                dtype=self.dtype,
                graph_id=self._graph_id,
            )

        def __add__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(
                [a + b for a, b in zip(self._data, other._data, strict=True)],
                dtype=self.dtype,
                graph_id=self._graph_id if self._graph_id is not None else other._graph_id,
            )

        def __neg__(self) -> _FakeTensor:
            return _FakeTensor([-x for x in self._data], dtype=self.dtype, graph_id=self._graph_id)

        def __mul__(self, other: Any) -> _FakeTensor:
            if isinstance(other, _FakeTensor):
                val: Any = other._data
                if isinstance(val, list):
                    val_list = cast(list[Any], val)
                    res: list[Any] = [a * b for a, b in zip(self._data, val_list, strict=True)]
                else:
                    res = [a * val for a in self._data]
                return _FakeTensor(
                    res,
                    dtype=self.dtype,
                    graph_id=self._graph_id if self._graph_id is not None else other._graph_id,
                )
            return _FakeTensor(
                [a * float(other) for a in self._data],
                dtype=self.dtype,
                graph_id=self._graph_id,
            )

        def __rmul__(self, other: float) -> _FakeTensor:
            return self.__mul__(other)

        def __truediv__(self, other: float) -> _FakeTensor:
            return _FakeTensor(
                self._data / float(other),
                dtype=self.dtype,
                graph_id=self._graph_id,
                scale=self._scale / float(other),
            )

        def backward(self) -> None:
            state["backward_scales"].append(self._scale)
            if self._graph_id is not None:
                state["active_episode_graphs"].discard(self._graph_id)
            for p in state.get("params", ()):
                if state["inject_nan_grad"]:
                    p.grad = _FakeTensor([float("nan")])
                else:
                    prev = 0.0 if p.grad is None else float(p.grad._data[0])
                    p.grad = _FakeTensor([prev + self._scale])

    class _FakeAdamW:
        def __init__(self, params: Sequence[_FakeTensor], *, lr: float, weight_decay: float = 0.01):
            state["adamw_kwargs"].append({"lr": lr, "weight_decay": weight_decay})
            self.param_groups: list[dict[str, Any]] = [
                {"params": list(params), "lr": lr, "weight_decay": weight_decay}
            ]

        def zero_grad(self, set_to_none: bool = False) -> None:
            for grp in self.param_groups:
                for p in grp["params"]:
                    p.grad = None if set_to_none else _FakeTensor([0.0])

        def step(self) -> None:
            state["step_calls"] += 1
            for grp in self.param_groups:
                lr = float(grp["lr"])
                for p in grp["params"]:
                    if p.grad is not None:
                        p._data[0] -= lr * float(p.grad._data[0])

    def _clip_grad_norm_(
        params: Sequence[_FakeTensor],
        max_norm: float,
        *,
        error_if_nonfinite: bool = False,
    ) -> float:
        state["clip_calls"].append({"max_norm": max_norm, "error_if_nonfinite": error_if_nonfinite})
        sq = 0.0
        for p in params:
            if p.grad is not None:
                val = float(p.grad._data[0])
                if not math.isfinite(val):
                    if error_if_nonfinite:
                        raise RuntimeError(
                            "The total norm of order 2.0 for gradients is non-finite"
                        )
                    return float("nan")
                sq += val * val
        return math.sqrt(sq)

    def _tensor(data: Any, dtype: str = "float32", device: str = "cpu") -> _FakeTensor:
        return _FakeTensor(data, dtype=dtype, device=device)

    def _as_tensor(data: Any, dtype: str = "float32", device: str = "cpu") -> _FakeTensor:
        if isinstance(data, _FakeTensor):
            return data
        return _FakeTensor(
            list(cast(tuple[Any, ...], data)) if isinstance(data, tuple) else data,
            dtype=dtype,
            device=device,
        )

    def _zeros(n: int, dtype: str = "float32", device: str = "cpu") -> _FakeTensor:
        return _FakeTensor([0.0] * n, dtype=dtype, device=device)

    def _cat(tensors: Sequence[_FakeTensor], dim: int = 0) -> _FakeTensor:
        del dim
        return _FakeTensor(
            [x for ts in tensors for x in ts._data],
            dtype=tensors[-1].dtype,
            graph_id=next((ts._graph_id for ts in tensors if ts._graph_id is not None), None),
        )

    def _stack(tensors: Sequence[_FakeTensor]) -> _FakeTensor:
        return _FakeTensor(
            [ts._data for ts in tensors],
            dtype=tensors[0].dtype,
            graph_id=next((ts._graph_id for ts in tensors if ts._graph_id is not None), None),
        )

    def _isfinite(ts: _FakeTensor) -> _FakeTensor:
        return _FakeTensor([math.isfinite(float(x)) for x in ts._data], dtype="bool")

    def _exp(ts: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(
            [math.exp(float(x)) for x in ts._data], dtype=ts.dtype, graph_id=ts._graph_id
        )

    def _abs(ts: _FakeTensor) -> _FakeTensor:
        return _FakeTensor([abs(float(x)) for x in ts._data], dtype=ts.dtype)

    def _max(ts: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(max(cast(list[float], ts._data)), dtype=ts.dtype)

    def _clamp(
        ts: _FakeTensor, min_val: float | None = None, max_val: float | None = None, **kw: Any
    ) -> _FakeTensor:
        lo = kw.get("min", min_val)
        hi = kw.get("max", max_val)
        out: list[float] = []
        for x in ts._data:
            v = float(x)
            if lo is not None:
                v = max(v, float(lo))
            if hi is not None:
                v = min(v, float(hi))
            out.append(v)
        return _FakeTensor(out, dtype=ts.dtype, graph_id=ts._graph_id)

    def _minimum(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(
            [min(float(x), float(y)) for x, y in zip(a._data, b._data, strict=True)],
            dtype=a.dtype,
            graph_id=a._graph_id if a._graph_id is not None else b._graph_id,
        )

    def _log_softmax(logits: _FakeTensor, *, dim: int = -1) -> _FakeTensor:
        assert dim == -1
        out: list[Any] = []
        for batch in logits._data:
            b_out: list[Any] = []
            for row in batch:
                m = max(row)
                lse = m + math.log(sum(math.exp(v - m) for v in row))
                b_out.append([v - lse for v in row])
            out.append(b_out)
        return _FakeTensor(out, dtype=logits.dtype, graph_id=logits._graph_id)

    mod = types.ModuleType("torch")
    mod.long = "long"  # type: ignore[attr-defined]
    mod.bool = "bool"  # type: ignore[attr-defined]
    mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    mod.tensor = _tensor  # type: ignore[attr-defined]
    mod.as_tensor = _as_tensor  # type: ignore[attr-defined]
    mod.zeros = _zeros  # type: ignore[attr-defined]
    mod.cat = _cat  # type: ignore[attr-defined]
    mod.stack = _stack  # type: ignore[attr-defined]
    mod.isfinite = _isfinite  # type: ignore[attr-defined]
    mod.exp = _exp  # type: ignore[attr-defined]
    mod.abs = _abs  # type: ignore[attr-defined]
    mod.max = _max  # type: ignore[attr-defined]
    mod.clamp = _clamp  # type: ignore[attr-defined]
    mod.minimum = _minimum  # type: ignore[attr-defined]
    mod.log_softmax = _log_softmax  # type: ignore[attr-defined]
    mod.no_grad = nullcontext  # type: ignore[attr-defined]

    optim_mod = types.ModuleType("torch.optim")
    optim_mod.AdamW = _FakeAdamW  # type: ignore[attr-defined]
    mod.optim = optim_mod  # type: ignore[attr-defined]

    nn_mod = types.ModuleType("torch.nn")
    nn_utils_mod = types.ModuleType("torch.nn.utils")
    nn_utils_mod.clip_grad_norm_ = _clip_grad_norm_  # type: ignore[attr-defined]
    nn_mod.utils = nn_utils_mod  # type: ignore[attr-defined]
    mod.nn = nn_mod  # type: ignore[attr-defined]
    mod._FakeTensor = _FakeTensor  # type: ignore[attr-defined]
    return mod, state


def test_torch_grpo_updater_and_frozen_reference_scorer_with_stub_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_torch, state = _build_stub_torch()
    monkeypatch.setitem(sys.modules, "torch", stub_torch)

    def ones_like(ids: Any) -> list[list[int]]:
        return [[1] * len(ids._data[0])]

    cast(Any, stub_torch).ones_like = ones_like

    vocab_logits = [1.5, 0.2, -0.4, -1.0]
    m_max = max(vocab_logits)
    lse = m_max + math.log(sum(math.exp(v - m_max) for v in vocab_logits))
    exact_raw_lps = [v - lse for v in vocab_logits]

    class _FakeModel:
        def __init__(self, *, shift: float = 0.0, requires_grad: bool = True) -> None:
            self.param = stub_torch._FakeTensor([shift], requires_grad=requires_grad)
            self.eval_called = False
            self.train_called = False

        def parameters(self) -> list[Any]:
            return [self.param]

        def eval(self) -> _FakeModel:
            self.eval_called = True
            return self

        def train(self) -> _FakeModel:
            self.train_called = True
            return self

        def __call__(self, *, input_ids: Any, attention_mask: Any, use_cache: bool = False) -> Any:
            assert attention_mask == [[1] * len(input_ids._data[0])]
            del use_cache
            seq = input_ids._data[0]
            bias = float(self.param._data[0])
            rows = [
                [v + (bias if i == 1 else 0.0) for i, v in enumerate(vocab_logits)] for _ in seq
            ]
            gid: int | None = None
            if self.param.requires_grad:
                state["next_graph_id"] += 1
                gid = state["next_graph_id"]
            logits = stub_torch._FakeTensor([rows], graph_id=gid)
            return types.SimpleNamespace(logits=logits)

    # 1. FrozenReferenceScorer freezes parameters, calls eval(), and returns raw temp-1.0 logprobs.
    ref_sha = g.digest("D-1")
    ref_model = _FakeModel(shift=0.2, requires_grad=True)
    ref_scorer = t.FrozenReferenceScorer(ref_model, reference_sha256=ref_sha)
    assert ref_model.eval_called is True
    assert ref_model.param.requires_grad is False
    ref_lps = ref_scorer((0, 1, 2), (0, 1, 1))
    assert len(ref_lps) == 3 and ref_lps[0] == 0.0
    assert all(lp <= 0.0 for lp in ref_lps[1:])

    class Tokenizer:
        eos_token_id = 0

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 3}

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any:
            assert kwargs["return_dict"] is False and kwargs["add_generation_prompt"]
            assert [m["role"] for m in messages] == ["user"]
            return {"input_ids": [0, 1]}

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            assert text == "\n" and not kwargs["add_special_tokens"]
            return [2]

        def decode(self, ids: Any, **kwargs: Any) -> str:
            return "<think>x</think>"

    def generate(**kwargs: Any) -> Any:
        tokens = list(kwargs["input_ids"]._data[0])
        assert kwargs["attention_mask"] == [[1] * len(tokens)]
        assert kwargs["top_k"] == 0 and kwargs["eos_token_id"] == [0, 3]
        return stub_torch._FakeTensor([[*tokens, 1, 3]])

    cast(Any, stub_torch).cuda = types.SimpleNamespace(is_available=lambda: False)
    cast(Any, stub_torch).manual_seed = int
    cast(Any, ref_model).generate = generate
    policy = t._TorchRolloutPolicy(
        torch=stub_torch,
        model=ref_model,
        tokenizer=Tokenizer(),
        request=t.EpisodeRequest("G", 1, 0, 0, TRAIN_TASKS[0], 42),
        max_generated_tokens=4,
    )
    user = {"role": "user", "content": "x"}
    first = policy([user])
    second = policy([user, first.message, user])
    assert policy.exhausted
    assert second.prompt_token_ids == (0, 1, 1, 3, 2, 0, 1)
    episode = _make_sample(task_id=TRAIN_TASKS[0], turns=(first, second)).episode_result
    behavior, mask, ids = t.extract_turn_logprobs(episode)
    reference = ref_scorer(ids, mask)
    assert all(behavior[i] == reference[i] for i, active in enumerate(mask) if active)

    # 2. TorchGRPOUpdater pins weight_decay=0.0, honors request.lr, does per-episode backward
    # with 1 / n_active_episodes scaling, and never retains > 1 graph simultaneously.
    pol_model = _FakeModel(shift=0.0, requires_grad=True)
    state["params"] = [pol_model.param]
    updater = t.TorchGRPOUpdater(pol_model, lr=1e-6, weight_decay=0.0)
    assert state["adamw_kwargs"] == [{"lr": 1e-6, "weight_decay": 0.0}]

    # Non-zero weight_decay refused at init.
    with pytest.raises(ValueError, match=r"weight_decay must be pinned to 0\.0"):
        t.TorchGRPOUpdater(pol_model, lr=1e-6, weight_decay=0.01)

    # Build a group with 2 active episodes + 1 zero-token POLICY_FAILURE:malformed_action.
    active_samples = [
        _make_sample(
            task_id=TRAIN_TASKS[0],
            reward=1.0 if i == 0 else 0.0,
            beh_lp=(0.0, exact_raw_lps[1], exact_raw_lps[2]),
            ref_lp=ref_lps,
            mask=(0, 1, 1),
            token_ids=(0, 1, 2),
        )
        for i in range(2)
    ]
    zero_tok_sample = _make_sample(
        task_id=TRAIN_TASKS[0],
        reward=0.0,
        outcome=r.EpisodeOutcome.POLICY_FAILURE,
        classification=r.ScoreClassification.POLICY_FAILURE,
        verdict=None,
        positive_eligible=False,
        policy_failure_kind=r.PolicyFailureKind.MALFORMED_ACTION,
        beh_lp=(),
        ref_lp=(),
        mask=(),
        token_ids=(),
        with_score_payload=False,
        turns=(),
    )
    reward_group = t.assign_group_rewards(
        "G",
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        task_id=TRAIN_TASKS[0],
        shuffle_seed=None,
        seed=1,
        group_index=0,
    )
    req_step0 = t.GroupUpdateRequest(
        arm="G",
        seed=1,
        group_index=0,
        step_index=0,
        reward_group=reward_group,
        advantages=(1.0, -0.5, -0.5),
        samples=(active_samples[0], active_samples[1], zero_tok_sample),
        lr=2.5e-6,
    )
    metrics0 = updater(req_step0)
    assert metrics0.active_episodes == 2
    assert metrics0.episode_losses[2] == 0.0
    assert state["backward_scales"] == [0.5, 0.5]
    assert state["max_simultaneous_episode_graphs"] == 1
    assert state["clip_calls"][-1] == {"max_norm": 1.0, "error_if_nonfinite": True}
    assert state["step_calls"] == 1
    # Honored request.lr (2.5e-6) explicitly!
    assert updater._optimizer.param_groups[0]["lr"] == 2.5e-6
    assert updater._optimizer.param_groups[0]["weight_decay"] == 0.0
    assert math.isclose(float(pol_model.param._data[0]), -2.5e-6, abs_tol=1e-12)

    # Direct compute_grpo_step_loss_torch check: mask[0] == 1 refused fail-closed.
    with pytest.raises(ValueError, match=r"mask\[0\] must be 0"):
        t.compute_grpo_step_loss_torch(
            [[-0.5]],
            [stub_torch._FakeTensor([-0.5])],
            [[-0.5]],
            [[1]],
            [1.0],
        )

    # 3. Step-1 ratio mismatch (e.g. temperature-mismatched behavior logprobs) fails closed
    # WITHOUT calling optimizer.step() or mutating weights!
    prev_steps = state["step_calls"]
    prev_weight = float(pol_model.param._data[0])
    bad_beh_sample = replace(
        active_samples[0], behavior_logprobs=(0.0, exact_raw_lps[1] - 0.5, exact_raw_lps[2])
    )
    with pytest.raises(ValueError, match="step-1 policy ratio mismatch"):
        updater(replace(req_step0, samples=(bad_beh_sample, active_samples[1], zero_tok_sample)))
    assert state["step_calls"] == prev_steps
    assert float(pol_model.param._data[0]) == prev_weight

    # 4. NaN gradient triggers clip_grad_norm_(error_if_nonfinite=True) BEFORE optimizer.step()!
    state["inject_nan_grad"] = True
    pol_model.param._data[0] = 0.0
    with pytest.raises(RuntimeError, match="non-finite"):
        updater(replace(req_step0, step_index=1))
    assert state["step_calls"] == prev_steps
    assert float(pol_model.param._data[0]) == 0.0
    state["inject_nan_grad"] = False


# P2-5: Symlink refusal in adapter hashing & tampered manifest digest -------


def test_hash_adapter_dir_refuses_symlinks_anywhere(tmp_path: Path) -> None:
    good_dir = tmp_path / "adapter_ok"
    good_dir.mkdir()
    (good_dir / "adapter_config.json").write_text('{"r":16}\n')
    (good_dir / "adapter_model.bin").write_bytes(b"weights-v1")
    digest1 = t.hash_adapter_dir(good_dir)
    assert len(digest1) == 64

    # 1. Symlinked adapter directory itself refused.
    link_dir = tmp_path / "adapter_link"
    link_dir.symlink_to(good_dir)
    with pytest.raises(ValueError, match="symlink"):
        t.hash_adapter_dir(link_dir)

    # 2. Symlinked ancestor directory refused.
    ancestor_link = tmp_path / "ancestor_link"
    ancestor_link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        t.hash_adapter_dir(ancestor_link / "adapter_ok")

    # 3. Symlinked file inside adapter directory refused (never silently skipped!).
    inside_file_dir = tmp_path / "adapter_file_link"
    inside_file_dir.mkdir()
    (inside_file_dir / "adapter_config.json").write_text('{"r":16}\n')
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"secret")
    (inside_file_dir / "evil.bin").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink inside adapter directory"):
        t.hash_adapter_dir(inside_file_dir)

    # 4. Symlinked subdirectory inside adapter directory refused.
    inside_sub_dir = tmp_path / "adapter_sub_link"
    inside_sub_dir.mkdir()
    (inside_sub_dir / "adapter_config.json").write_text('{"r":16}\n')
    (inside_sub_dir / "sub").symlink_to(good_dir)
    with pytest.raises(ValueError, match="symlink inside adapter directory"):
        t.hash_adapter_dir(inside_sub_dir)


def test_resolve_manifest_sha256_recomputes_and_refuses_tampered_manifest(tmp_path: Path) -> None:
    body = {"student": g.STUDENT, "sweep": "v1e06"}
    valid_sha = g.digest(g.canonical(body))

    valid_file = tmp_path / "valid_manifest.json"
    valid_file.write_text(g.canonical({**body, "sha256": valid_sha}))
    assert t._resolve_manifest_sha256(valid_file, None) == valid_sha

    # Tampered body with stale self-reported sha256 MUST fail closed!
    tampered_file = tmp_path / "tampered_manifest.json"
    tampered_file.write_text(g.canonical({**body, "sweep": "tampered", "sha256": valid_sha}))
    with pytest.raises(ValueError, match="manifest sha256 mismatch"):
        t._resolve_manifest_sha256(tampered_file, None)

    # Tampered manifest_sha256 field MUST fail closed!
    tampered_msha = tmp_path / "tampered_msha.json"
    tampered_msha.write_text(
        g.canonical({**body, "sweep": "tampered", "manifest_sha256": valid_sha})
    )
    with pytest.raises(ValueError, match="manifest manifest_sha256 mismatch"):
        t._resolve_manifest_sha256(tampered_msha, None)

    # Wrong student field MUST fail closed!
    bad_student = tmp_path / "bad_student.json"
    bad_body = {"student": "wrong/model", "sweep": "v1e06"}
    bad_student.write_text(g.canonical({**bad_body, "sha256": g.digest(g.canonical(bad_body))}))
    with pytest.raises(ValueError, match="manifest student mismatch"):
        t._resolve_manifest_sha256(bad_student, None)


# P1-5: Full end-to-end --live orchestration on CPU with fake backend -------


def test_offline_qwen_peft_rollout_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch: Any = pytest.importorskip("torch")
    hf: Any = pytest.importorskip("transformers")
    peft: Any = pytest.importorskip("peft")
    tk: Any = pytest.importorskip("tokenizers")
    vocab = {
        token: i
        for i, token in enumerate(
            [
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "x",
                "</think>",
                "system",
                "user",
                "assistant",
            ]
        )
    }
    raw = tk.Tokenizer(tk.models.WordLevel(vocab, unk_token="x"))
    raw.pre_tokenizer = tk.pre_tokenizers.WhitespaceSplit()
    tok = hf.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        chat_template=(
            "{% for m in messages %}{% set text = m.content %}"
            "{% if m.role == 'assistant' and not loop.last %}"
            "{% set text = text.split('</think>')[-1] %}{% endif %}"
            "{{ '<|im_start|>' + m.role + '\\n' + text + '<|im_end|>\\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        ),
    )
    render = tok.apply_chat_template
    renders: list[int] = []

    def chat(messages: Any, **kwargs: Any) -> Any:
        assert kwargs["return_dict"] is False
        assert all(m["role"] != "assistant" for m in messages)
        renders.append(len(messages))
        ids = render(messages, **kwargs)
        return ids if len(renders) == 1 else hf.BatchEncoding({"input_ids": ids})

    tok.apply_chat_template = chat
    base_path = tmp_path / "base"
    adapter = tmp_path / "adapter"
    model = hf.Qwen2ForCausalLM(
        hf.Qwen2Config(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            eos_token_id=0,
            pad_token_id=0,
        )
    )
    model.save_pretrained(base_path)
    lora = peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    peft.get_peft_model(model, lora).save_pretrained(adapter)
    parent = t.ParentCheckpoint(1, "D-1", t.hash_adapter_dir(adapter), str(adapter))
    monkeypatch.setattr(t, "STUDENT", str(base_path))
    # Bypass only the production GPU requirement; load actual checkpoints on CPU.
    backend = t._DefaultTorchLiveBackend.__new__(t._DefaultTorchLiveBackend)
    backend._torch, backend._hf, backend._peft = torch, hf, peft
    backend._device, backend._tokenizer, backend._ref_models = "cpu", tok, {}
    ref = backend.load_reference(parent)
    d = weakref.ref(ref._model)
    handle = backend.fork_branch(arm="G", seed=1, parent_checkpoint=parent, reference_scorer=ref)
    updater = handle.group_updater
    g_model = weakref.ref(updater._model)
    task = TRAIN_TASKS[0]
    request = t.EpisodeRequest("G", 1, 0, 0, task, 42)
    policy = handle.policy_factory(request)
    policy._remaining_tokens = 8
    generate = weakref.WeakMethod(updater._model.generate)
    expected = [3, 4, 5, 2]

    def controlled(**kwargs: Any) -> Any:
        assert kwargs["top_k"] == 0 and kwargs["eos_token_id"] == [0, 2]
        assert kwargs["attention_mask"].all() and (kwargs["input_ids"] == 0).any()
        length = kwargs["input_ids"].shape[1]

        def force(ids: Any, scores: Any) -> Any:
            scores = scores.clone().fill_(-float("inf"))
            scores[:, expected[ids.shape[1] - length]] = 0
            return scores

        method = generate()
        assert method is not None
        result = method(
            **kwargs,
            logits_processor=hf.LogitsProcessorList([force]),
            return_dict_in_generate=True,
            output_logits=True,
        )
        raw_logits = updater._model(
            input_ids=kwargs["input_ids"], attention_mask=kwargs["attention_mask"], use_cache=False
        ).logits[:, -1, :]
        assert (raw_logits.float() - result.logits[0].float()).abs().max().item() == 0.0
        assert result.sequences[0, length:].tolist() == expected
        return result.sequences

    updater._model.generate = controlled

    class Client:
        def reset(self, task_id: str) -> Any:
            return dict(env_id="test", system_prompt="<|endoftext|>", observation="x")

        def step(self, env_id: str, action: object) -> Any:
            return dict(done=False, observation="x", info={"ok": True})

        def score(self, env_id: str) -> Any:
            return dict(status="scored", verdict=Verdict.PASS.value, reward=1.0)

        def close(self, env_id: str) -> Any:
            return {}

    def factory(_req: Any) -> Any:
        return policy

    def validate(*args: Any) -> Any:
        return _make_validation()

    runner = t.make_gym_rollout_runner(
        client=Client(),
        bindings={task: _make_binding(task, tmp_path / "mirrors")},
        policy_factory=factory,
        trusted_witness_pubkeys={WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex},
        reference_sha256=parent.weights_sha256,
        reference_scorer=ref,
        artifact_resolver=validate,
        score_validator=validate,
        session_host=SESSION_HOST,
        seen_nonces=set(),
    )
    sample = runner(request)
    assert renders == [2, 1] and sample.generated_tokens == 8
    assert sample.cost_microusd is None and sample.verifier_ms > 0
    assert all(
        sample.behavior_logprobs[i] == sample.reference_logprobs[i]
        for i, active in enumerate(sample.generated_mask)
        if active
    )
    rewards = t.assign_group_rewards(
        "G", (1.0,) + (0.0,) * 7, task_id=task, shuffle_seed=None, seed=1, group_index=0
    )
    update = t.GroupUpdateRequest("G", 1, 0, 0, rewards, (1.0,), (sample,), lr=0.001)
    params = updater._trainable
    before = [p.detach().clone() for p in params]
    assert updater(update).active_episodes == 1
    assert any(not torch.equal(p, q) for p, q in zip(params, before, strict=True))

    def poison(grad: Any) -> Any:
        return grad * float("nan")

    params[0].register_hook(poison)
    with pytest.raises(RuntimeError, match="non-finite"):
        updater(replace(update, step_index=1))
    handle.close()
    handle.close()
    assert g_model() is None
    shuffled = backend.fork_branch(arm="S", seed=1, parent_checkpoint=parent, reference_scorer=ref)
    shuffled.close()
    shuffled.close()
    backend.release_reference(ref)
    assert d() is None


def test_live_orchestration_end_to_end_on_cpu_with_fake_backend(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Materialize pinned parent D-1, D-2, D-3 adapter directories on disk.
    adapter_dirs: dict[int, Path] = {}
    for seed in (1, 2, 3):
        adir = tmp_path / f"parent_D_{seed}"
        adir.mkdir()
        (adir / "adapter_config.json").write_text(json.dumps({"r": 16, "seed": seed}))
        (adir / "weights.bin").write_bytes(f"parent-D-{seed}".encode())
        adapter_dirs[seed] = adir

    parents = _parent_checkpoints(adapter_dirs)
    parents_file = tmp_path / "parents.json"
    parents_file.write_text(
        json.dumps(
            {
                str(seed): dict(
                    seed=seed,
                    checkpoint_id=parents[seed].checkpoint_id,
                    weights_sha256=parents[seed].weights_sha256,
                    adapter_path=parents[seed].adapter_path,
                )
                for seed in (1, 2, 3)
            }
        )
    )

    pubkeys_file = tmp_path / "witness_pubkeys.json"
    pubkeys_file.write_text(json.dumps({WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex}))

    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    store = LedgerStore(ledger_dir)

    bindings = {tid: _make_binding(tid, tmp_path / "mirrors") for tid in TRAIN_TASKS}

    # Fake env server client that records signed Witness PASS/FAIL receipts into real LedgerStore!
    active_env_map: dict[str, tuple[GymTaskBinding, int]] = {}
    call_counter = [0]

    class _SignedWitnessEnvClient:
        def reset(self, tid: str) -> Mapping[str, object]:
            call_counter[0] += 1
            idx = call_counter[0]
            env_id = f"{idx:032x}"
            binding = bindings[tid]
            active_env_map[env_id] = (binding, idx)
            return {
                "env_id": env_id,
                "problem_id": binding.problem_id,
                "system_prompt": "frozen system",
                "observation": f"solve {tid}",
                "max_turns": 8,
            }

        def step(self, env_id: str, action: object) -> Mapping[str, object]:
            return {"observation": "done", "done": True, "info": {"finished": True, "ok": True}}

        def score(self, env_id: str) -> Mapping[str, object]:
            binding, idx = active_env_map[env_id]
            verdict = Verdict.PASS if (idx % 2 == 0) else Verdict.FAIL
            attempt, _, receipt, score_payload = _make_signed_witness_bundle(
                binding,
                verdict=verdict,
                env_id=env_id,
                patch_tag=f"live_{idx}",
                cost_microusd=2,
                verifier_ms=10,
                hostile_commands=(),
            )
            store.save_attempt(attempt)
            store.save_receipt(receipt)
            return score_payload

        def close(self, env_id: str) -> Mapping[str, object]:
            active_env_map.pop(env_id, None)
            return {"closed": True}

    loaded_refs: list[int] = []
    released_refs: list[int] = []
    forked_branches: list[tuple[str, int]] = []

    def _live_ref_fn(_toks: tuple[int, ...], mask: tuple[int, ...]) -> tuple[float, ...]:
        return tuple(-0.65 if m else 0.0 for m in mask)

    class _FakeLiveBackend:
        def load_reference(self, parent_checkpoint: Any) -> Any:
            loaded_refs.append(parent_checkpoint.seed)
            return t.BoundReferenceScorer(
                reference_sha256=parent_checkpoint.weights_sha256,
                fn=_live_ref_fn,
            )

        def release_reference(self, reference_scorer: Any) -> None:
            del reference_scorer
            released_refs.append(1)

        def fork_branch(
            self,
            *,
            arm: str,
            seed: int,
            parent_checkpoint: Any,
            reference_scorer: Any,
        ) -> Any:
            forked_branches.append((arm, seed))
            step_counter = [0]

            def _policy_factory(_req: Any) -> r.RolloutPolicy:
                def _pol(_msgs: Any) -> r.PolicyTurn:
                    return r.PolicyTurn(
                        message={"role": "assistant", "content": ""},
                        action={"tool": "finish", "args": {}},
                        prompt_token_ids=(1, 2, 3),
                        action_token_ids=(10, 11),
                        completion_logprobs=(-0.4, -0.5),
                    )

                return _pol

            def _updater(upd: Any) -> Any:
                step_counter[0] += 1
                return _test_grpo_updater(upd)

            def _save_adapter(target_dir: Path) -> None:
                assert not (target_dir.parent / "training_run.json").exists()
                target_dir.mkdir(parents=True, exist_ok=False)
                (target_dir / "adapter_config.json").write_text(
                    json.dumps({"arm": arm, "seed": seed, "steps": step_counter[0]})
                )
                (target_dir / "weights.bin").write_bytes(
                    f"trained-{arm}-{seed}-steps-{step_counter[0]}".encode()
                )

            return t.LiveBranchHandle(
                policy_factory=_policy_factory,
                reference_scorer=reference_scorer,
                group_updater=_updater,
                save_adapter=_save_adapter,
            )

    def _make_fake_backend(_cfg: Any, _out: Path, _tok: Path | None) -> _FakeLiveBackend:
        return _FakeLiveBackend()

    live_out = tmp_path / "live_out"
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
            "--max-budget-usd",
            "50.0",
            "--usd-per-hour",
            "5.0",
            "--max-cost-microusd",
            "100000",
            "--witness-pubkeys",
            str(pubkeys_file),
            "--ledger-dir",
            str(ledger_dir),
            "--session-host",
            SESSION_HOST,
            "--out",
            str(live_out),
            "--live",
        ],
        live_backend_factory=_make_fake_backend,
        live_client=_SignedWitnessEnvClient(),
        live_bindings=bindings,
    )
    assert rc == 0
    stdout_manifest = json.loads(capsys.readouterr().out.strip())
    assert stdout_manifest["total_runs"] == 6
    assert stdout_manifest["total_episodes"] == 3072
    assert stdout_manifest["total_optimizer_steps"] == 768
    assert stdout_manifest["total_cost_microusd"] == 3072 * 2
    assert stdout_manifest["unique_witness_nonces"] == 3072
    assert loaded_refs == [1, 2, 3]
    assert len(released_refs) == 3
    assert forked_branches == [("G", 1), ("S", 1), ("G", 2), ("S", 2), ("G", 3), ("S", 3)]

    # Verify manifest hash recomputation and every trained adapter hash on disk.
    manifest_disk = json.loads((live_out / "live_manifest.json").read_text())
    assert manifest_disk == stdout_manifest
    claimed = manifest_disk["sha256"]
    body = {k: v for k, v in manifest_disk.items() if k != "sha256"}
    assert g.digest(g.canonical(body)) == claimed

    for cp in manifest_disk["checkpoints"]:
        saved_dir = Path(cp["adapter_path"])
        assert t.hash_adapter_dir(saved_dir) == cp["weights_sha256"]
        assert cp["weights_sha256"] != cp["reference_sha256"]

    # Verify all 6 persisted TrainingRuns pass gym_grpo_eval.evaluate(...)!
    loaded_runs = [
        e.TrainingRun.model_validate(item)
        for item in json.loads((live_out / "training_runs.json").read_text())
    ]
    assert len(loaded_runs) == 6
    gym, checkpoints, grades, evidence = _synthetic_eval_fixture(loaded_runs)
    # Match fixture parent D and G/S weights/reference_sha256 to actual on-disk digests.
    saved_sha_by_key = {
        (cp["arm"], cp["seed"]): cp["weights_sha256"] for cp in manifest_disk["checkpoints"]
    }
    for ck in checkpoints:
        if ck["arm"] == "D":
            ck["weights_sha256"] = parents[ck["seed"]].weights_sha256
        elif ck["arm"] in ("G", "S"):
            ck["reference_sha256"] = parents[ck["seed"]].weights_sha256
            ck["weights_sha256"] = saved_sha_by_key[ck["arm"], ck["seed"]]
    report = e.evaluate(gym, checkpoints, grades, evidence, training=loaded_runs)
    assert report["primary"]["confirmatory_passed"] is True

    # Reuse the completed branch to isolate post-training save and deadline failures.
    config = json.loads((live_out / "plan.json").read_text())
    summary = json.loads((live_out / "G-1" / "branch_summary.json").read_text())
    now = [0.0]

    def replay(**kwargs: Any) -> Any:
        assert kwargs["defer_publish_training_run"]
        assert kwargs["max_wall_seconds"] == config["budget"]["max_seconds"]
        return t.BranchRunResult(loaded_runs[0], (), summary)

    original_hash = t.hash_adapter_dir

    def hash_after_save(path: Path) -> str:
        if path.name == "adapter":
            if "fail-save" in path.parts:
                raise OSError("save failed")
            now[0] += config["budget"]["max_seconds"] + 1
        return str(original_hash(path))

    with monkeypatch.context() as patch:
        patch.setattr(t, "run_branch", replay)
        patch.setattr(t, "hash_adapter_dir", hash_after_save)
        for failure, error in (("fail-save", OSError), ("deadline", t.GRPOAbortError)):
            failed_out = tmp_path / failure
            with pytest.raises(error):
                t.train_live(
                    config,
                    failed_out,
                    session_host=SESSION_HOST,
                    witness_pubkeys_path=pubkeys_file,
                    ledger_dir=ledger_dir,
                    client=_SignedWitnessEnvClient(),
                    bindings=bindings,
                    live_backend_factory=_make_fake_backend,
                    clock=lambda: now[0],
                )
            assert json.loads((failed_out / "G-1" / "branch_summary.json").read_text())["aborted"]
            assert not list(failed_out.rglob("training_run*.json"))
            assert not (failed_out / "live_manifest.json").exists()

    # Tampered parent adapter directory MUST be refused before live training starts.
    (adapter_dirs[1] / "weights.bin").write_bytes(b"tampered-parent-D-1")
    with pytest.raises(SystemExit) as tamper_exc:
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
                "--max-budget-usd",
                "50.0",
                "--usd-per-hour",
                "5.0",
                "--witness-pubkeys",
                str(pubkeys_file),
                "--ledger-dir",
                str(ledger_dir),
                "--session-host",
                SESSION_HOST,
                "--out",
                str(tmp_path / "live_tampered_out"),
                "--live",
            ],
            live_backend_factory=_make_fake_backend,
            live_client=_SignedWitnessEnvClient(),
            live_bindings=bindings,
        )
    assert tamper_exc.value.code != 0


# CLI --plan-only / --dry-run tests (P3: no fragile __pycache__ assertion) --


def test_cli_plan_only_in_process_and_subprocess(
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

    with pytest.raises(SystemExit):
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
                "--student-tokenizer-sha256",
                MANIFEST_SHA,
                "--plan-only",
            ]
        )
    assert "requires --student-tokenizer" in capsys.readouterr().err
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
    assert parsed["max_episodes"] == 6144
    assert parsed["optimizer"]["weight_decay"] == 0.0
    assert parsed["optimizer"]["logprob_convention"] == "raw_temperature_1"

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

    # --live without required flags refused before any GPU import.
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


# R4 regression tests (P1, P3-1..P3-5) --------------------------------------


def test_train_live_default_max_episodes_survives_transient_503_retry(
    tmp_path: Path,
) -> None:
    adapter_dirs: dict[int, Path] = {}
    for seed in (1, 2, 3):
        adir = tmp_path / f"parent_D_{seed}"
        adir.mkdir()
        (adir / "adapter_config.json").write_text(json.dumps({"r": 16, "seed": seed}))
        (adir / "weights.bin").write_bytes(f"parent-D-{seed}".encode())
        adapter_dirs[seed] = adir

    parents = _parent_checkpoints(adapter_dirs)
    pubkeys_file = tmp_path / "witness_pubkeys.json"
    pubkeys_file.write_text(json.dumps({WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex}))

    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    store = LedgerStore(ledger_dir)
    bindings = {tid: _make_binding(tid, tmp_path / "mirrors") for tid in TRAIN_TASKS}

    def _make_transient_503_client() -> r.EnvClientProtocol:
        active_env_map: dict[str, tuple[GymTaskBinding, int]] = {}
        call_counter = [0]
        injected_503 = [False]

        class _Transient503Client:
            def reset(self, task_id: str) -> Mapping[str, object]:
                call_counter[0] += 1
                idx = call_counter[0]
                env_id = f"{idx:032x}"
                binding = bindings[task_id]
                active_env_map[env_id] = (binding, idx)
                return {
                    "env_id": env_id,
                    "problem_id": binding.problem_id,
                    "system_prompt": "frozen system",
                    "observation": f"solve {task_id}",
                    "max_turns": 8,
                }

            def step(self, env_id: str, action: object) -> Mapping[str, object]:
                del env_id, action
                return {
                    "observation": "done",
                    "done": True,
                    "info": {"finished": True, "ok": True},
                }

            def score(self, env_id: str) -> Mapping[str, object]:
                if not injected_503[0]:
                    injected_503[0] = True
                    raise RLVREnvError("HTTP 503 Service Unavailable")
                binding, idx = active_env_map[env_id]
                verdict = Verdict.PASS if (idx % 2 == 0) else Verdict.FAIL
                attempt, _, receipt, score_payload = _make_signed_witness_bundle(
                    binding,
                    verdict=verdict,
                    env_id=env_id,
                    patch_tag=f"retry503_{idx}",
                    cost_microusd=2,
                    verifier_ms=10,
                    hostile_commands=(),
                )
                store.save_attempt(attempt)
                store.save_receipt(receipt)
                return score_payload

            def close(self, env_id: str) -> Mapping[str, object]:
                active_env_map.pop(env_id, None)
                return {"closed": True}

        return _Transient503Client()

    def _live_ref_fn(_toks: tuple[int, ...], mask: tuple[int, ...]) -> tuple[float, ...]:
        return tuple(-0.65 if m else 0.0 for m in mask)

    class _FakeLiveBackend:
        def load_reference(self, parent_checkpoint: Any) -> Any:
            return t.BoundReferenceScorer(
                reference_sha256=parent_checkpoint.weights_sha256,
                fn=_live_ref_fn,
            )

        def release_reference(self, reference_scorer: Any) -> None:
            del reference_scorer

        def fork_branch(
            self,
            *,
            arm: str,
            seed: int,
            parent_checkpoint: Any,
            reference_scorer: Any,
        ) -> Any:
            del parent_checkpoint
            step_counter = [0]

            def _policy_factory(_req: Any) -> r.RolloutPolicy:
                def _pol(_msgs: Any) -> r.PolicyTurn:
                    return r.PolicyTurn(
                        message={"role": "assistant", "content": ""},
                        action={"tool": "finish", "args": {}},
                        prompt_token_ids=(1, 2, 3),
                        action_token_ids=(10, 11),
                        completion_logprobs=(-0.4, -0.5),
                    )

                return _pol

            def _updater(upd: Any) -> Any:
                step_counter[0] += 1
                return _test_grpo_updater(upd)

            def _save_adapter(target_dir: Path) -> None:
                target_dir.mkdir(parents=True, exist_ok=False)
                (target_dir / "adapter_config.json").write_text(
                    json.dumps({"arm": arm, "seed": seed, "steps": step_counter[0]})
                )
                (target_dir / "weights.bin").write_bytes(
                    f"trained-{arm}-{seed}-steps-{step_counter[0]}".encode()
                )

            return t.LiveBranchHandle(
                policy_factory=_policy_factory,
                reference_scorer=reference_scorer,
                group_updater=_updater,
                save_adapter=_save_adapter,
            )

    def _make_backend(_cfg: Any, _out: Path, _tok: Path | None) -> _FakeLiveBackend:
        return _FakeLiveBackend()

    # 1. Under DEFAULT max_episodes (6144), 1 transient 503 retry completes and publishes all 6 runs.
    default_cfg = t.plan(
        manifest_sha256=MANIFEST_SHA,
        parent_checkpoints=parents,
        shuffle_seed=SHUFFLE_SEED,
        schedule_seed=SCHEDULE_SEED,
        max_budget_usd=50.0,
        usd_per_hour=5.0,
    )
    assert default_cfg["max_episodes"] == 6144 == t.DEFAULT_MAX_EPISODES
    default_out = tmp_path / "live_default_503"
    manifest = t.train_live(
        default_cfg,
        default_out,
        session_host=SESSION_HOST,
        witness_pubkeys_path=pubkeys_file,
        ledger_dir=ledger_dir,
        client=_make_transient_503_client(),
        bindings=bindings,
        live_backend_factory=_make_backend,
    )
    assert manifest["total_runs"] == 6
    assert manifest["total_episodes"] == 3073
    assert manifest["unique_witness_nonces"] == 3072
    assert [cp["checkpoint_id"] for cp in manifest["checkpoints"]] == [
        "G-1",
        "S-1",
        "G-2",
        "S-2",
        "G-3",
        "S-3",
    ]
    assert manifest["checkpoints"][0]["infra_retries"] == 1
    assert sum(int(cp["infra_retries"]) for cp in manifest["checkpoints"]) == 1
    assert (default_out / "live_manifest.json").exists()
    assert (default_out / "training_runs.json").exists()
    for cid in ("G-1", "S-1", "G-2", "S-2", "G-3", "S-3"):
        assert (default_out / cid / "training_run.json").exists()

    # 2. Under an explicit tight max_episodes=3072, the same 1 transient 503 retry aborts cleanly.
    tight_cfg = t.plan(
        manifest_sha256=MANIFEST_SHA,
        parent_checkpoints=parents,
        shuffle_seed=SHUFFLE_SEED,
        schedule_seed=SCHEDULE_SEED,
        max_episodes=t.TOTAL_EPISODES,
        max_budget_usd=50.0,
        usd_per_hour=5.0,
    )
    tight_out = tmp_path / "live_tight_3072"
    with pytest.raises(t.GRPOAbortError, match="max_episodes"):
        t.train_live(
            tight_cfg,
            tight_out,
            session_host=SESSION_HOST,
            witness_pubkeys_path=pubkeys_file,
            ledger_dir=ledger_dir,
            client=_make_transient_503_client(),
            bindings=bindings,
            live_backend_factory=_make_backend,
        )
    assert not (tight_out / "live_manifest.json").exists()
    assert not list(tight_out.rglob("training_run*.json"))


def test_torch_rollout_policy_endoftext_stops_and_tool_response_template_fallback() -> None:
    stub_torch, _ = _build_stub_torch()
    cast(Any, stub_torch).cuda = types.SimpleNamespace(is_available=lambda: False)
    cast(Any, stub_torch).manual_seed = int

    def _ones_like(ids: Any) -> list[list[int]]:
        return [[1] * len(ids._data[0])]

    cast(Any, stub_torch).ones_like = _ones_like

    class TemplateError(Exception):
        pass

    class _FakeModel:
        def __init__(self) -> None:
            self.param = stub_torch._FakeTensor([0.1], requires_grad=True)
            self.seen_eos_token_ids: list[Any] = []

        def parameters(self) -> list[Any]:
            return [self.param]

        def eval(self) -> _FakeModel:
            return self

        def generate(self, **kwargs: Any) -> Any:
            self.seen_eos_token_ids.append(kwargs["eos_token_id"])
            tokens = list(kwargs["input_ids"]._data[0])
            return stub_torch._FakeTensor([[*tokens, 0, 1]])

        def __call__(
            self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False
        ) -> Any:
            del attention_mask, use_cache
            seq_len = len(input_ids._data[0])
            logits = [[0.0, 0.0, 0.0, 0.0] for _ in range(seq_len)]
            return types.SimpleNamespace(logits=stub_torch._FakeTensor([logits]))

    # Qwen3-like tokenizer: eos_token_id is <|im_end|> (1), <|endoftext|> is 0, unk is 99.
    # Standalone <tool_response> without a preceding user query raises TemplateError.
    class _QwenToolResponseTokenizer:
        eos_token_id = 1
        unk_token_id = 99

        def __init__(self, *, corrupt_anchor_prefix: bool = False) -> None:
            self._corrupt = corrupt_anchor_prefix
            self.calls: list[tuple[list[dict[str, object]], bool]] = []

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 1}

        def convert_tokens_to_ids(self, token: str) -> int:
            return {
                "<|im_end|>": 1,
                "<|endoftext|>": 0,
                "<|eot_id|>": 99,  # unk_token_id -> must be ignored
            }.get(token, 99)

        def apply_chat_template(
            self,
            messages: list[dict[str, object]],
            *,
            tokenize: bool = True,
            return_dict: bool = False,
            add_generation_prompt: bool = False,
        ) -> list[int]:
            assert tokenize is True and return_dict is False
            self.calls.append(([dict(m) for m in messages], add_generation_prompt))
            has_non_tool_user = any(
                m["role"] == "user"
                and not (
                    isinstance(m["content"], str)
                    and m["content"].startswith("<tool_response>")
                    and m["content"].endswith("</tool_response>")
                )
                for m in messages
            )
            if not has_non_tool_user:
                raise TemplateError("No user query found in messages.")
            tokens: list[int] = []
            for m in messages:
                if m["role"] == "user" and m["content"] == "":
                    tokens.extend(
                        [2, 0] if not self._corrupt or not add_generation_prompt else [3, 0]
                    )
                elif m["role"] == "assistant" and m["content"] == "":
                    tokens.extend([2, 1])
                elif m["role"] == "user" and str(m["content"]).startswith("<tool_response>"):
                    tokens.extend([3, 2])
                else:
                    tokens.extend([0, 2])
            if add_generation_prompt:
                tokens.append(3)
            return tokens

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            assert text == "\n" and not kwargs["add_special_tokens"]
            return [2]

        def decode(self, ids: Any, **kwargs: Any) -> str:
            del ids, kwargs
            return "tool_call"

    # 1. Verify <|endoftext|> is included in _stops (and unk_token_id excluded) and
    #    turn t > 0 <tool_response> falls back via anchor and strips the exact anchor prefix.
    model = _FakeModel()
    tok = _QwenToolResponseTokenizer()
    policy = t._TorchRolloutPolicy(
        torch=stub_torch,
        model=model,
        tokenizer=tok,
        request=t.EpisodeRequest("G", 1, 0, 0, TRAIN_TASKS[0], 42),
        max_generated_tokens=8,
    )
    assert policy._stops == [1, 0]
    assert policy._end == 1

    user_msg = {"role": "user", "content": "solve task"}
    turn0 = policy([user_msg])
    assert turn0.prompt_token_ids == (0, 2, 3)
    assert model.seen_eos_token_ids == [[1, 0]]

    tool_resp_msg = {"role": "user", "content": "<tool_response>ok</tool_response>"}
    turn1 = policy([user_msg, turn0.message, tool_resp_msg])
    # turn0 full_ids = (0, 2, 3, 0, 1); ends with _end=1; + "\n" (2) + rendered tool_resp (3, 2, 3)
    assert turn1.prompt_token_ids == (0, 2, 3, 0, 1, 2, 3, 2, 3)
    # Confirm anchor fallback actually ran after standalone TemplateError.
    assert len(tok.calls) == 4
    assert tok.calls[1] == ([tool_resp_msg], True)
    assert tok.calls[2] == (
        [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}],
        False,
    )
    assert tok.calls[3] == (
        [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}, tool_resp_msg],
        True,
    )

    # 2. Anchor prefix mismatch MUST fail closed with ValueError.
    bad_tok = _QwenToolResponseTokenizer(corrupt_anchor_prefix=True)
    bad_policy = t._TorchRolloutPolicy(
        torch=stub_torch,
        model=_FakeModel(),
        tokenizer=bad_tok,
        request=t.EpisodeRequest("G", 1, 0, 0, TRAIN_TASKS[0], 42),
        max_generated_tokens=8,
    )
    bad_t0 = bad_policy([user_msg])
    with pytest.raises(ValueError, match="anchor prefix mismatch"):
        bad_policy([user_msg, bad_t0.message, tool_resp_msg])

    # 3. Turn 0 TemplateError (no prior prefix) MUST NOT be swallowed.
    t0_fail_policy = t._TorchRolloutPolicy(
        torch=stub_torch,
        model=_FakeModel(),
        tokenizer=_QwenToolResponseTokenizer(),
        request=t.EpisodeRequest("G", 1, 0, 0, TRAIN_TASKS[0], 42),
        max_generated_tokens=8,
    )
    with pytest.raises(TemplateError, match="No user query found"):
        t0_fail_policy([tool_resp_msg])


def test_extract_payload_cost_and_ms_guards_non_mapping_and_preserves_value_error(
    tmp_path: Path,
) -> None:
    assert t._extract_payload_cost_and_ms(["not-a-mapping"]) == (0, None)
    assert t._extract_payload_cost_and_ms("bad-payload") == (0, None)
    assert t._extract_payload_cost_and_ms(42) == (0, None)
    assert t._extract_payload_cost_and_ms(None) == (0, None)

    task = TRAIN_TASKS[0]
    binding = _make_binding(task, tmp_path / "mirrors")
    ref_sha = g.digest("D-1")

    def _ref_fn(_toks: tuple[int, ...], mask: tuple[int, ...]) -> tuple[float, ...]:
        return tuple(-0.5 if m else 0.0 for m in mask)

    ref_scorer = t.BoundReferenceScorer(reference_sha256=ref_sha, fn=_ref_fn)

    class _NonMappingScoreClient:
        def reset(self, task_id: str) -> Mapping[str, object]:
            del task_id
            return {
                "env_id": "a" * 32,
                "system_prompt": "sys",
                "observation": "obs",
                "max_turns": 8,
            }

        def step(self, env_id: str, action: object) -> Mapping[str, object]:
            del env_id, action
            return {"observation": "done", "done": True, "info": {"finished": True}}

        def score(self, env_id: str) -> Any:
            del env_id
            return ["non", "mapping", "payload"]

        def close(self, env_id: str) -> Mapping[str, object]:
            del env_id
            return {}

    def _policy_factory(_req: Any) -> r.RolloutPolicy:
        def _pol(_msgs: Any) -> r.PolicyTurn:
            return r.PolicyTurn(
                message={"role": "assistant", "content": ""},
                action={"tool": "finish", "args": {}},
                prompt_token_ids=(1, 2),
                action_token_ids=(3, 4),
                completion_logprobs=(-0.4, -0.5),
            )

        return _pol

    def _empty_resolver(_req: Any, _ep: Any) -> tuple[None, None, None]:
        return (None, None, None)

    runner = t.make_gym_rollout_runner(
        client=_NonMappingScoreClient(),
        bindings={task: binding},
        policy_factory=_policy_factory,
        trusted_witness_pubkeys={WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex},
        reference_sha256=ref_sha,
        reference_scorer=ref_scorer,
        artifact_resolver=_empty_resolver,
        session_host=SESSION_HOST,
        seen_nonces=set(),
    )
    with pytest.raises(ValueError) as exc_info:
        runner(t.EpisodeRequest("G", 1, 0, 0, task, 42))
    charge: Any = getattr(exc_info.value, "rollout_charge", None)
    assert isinstance(charge, t.EpisodeInfraError)
    assert charge.generated_tokens == 2
    assert charge.cost_microusd is None
    assert charge.verifier_ms >= 0


def test_torch_updater_and_backend_branch_close_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref

    stub_torch, _ = _build_stub_torch()
    cast(Any, stub_torch).bfloat16 = "bfloat16"
    cast(Any, stub_torch).cuda = types.SimpleNamespace(
        is_available=lambda: False, empty_cache=lambda: None
    )
    monkeypatch.setitem(sys.modules, "torch", stub_torch)

    class _StubModel:
        def __init__(self) -> None:
            self._param = stub_torch._FakeTensor([0.5], requires_grad=True)

        def parameters(self) -> list[Any]:
            return [self._param]

        def to(self, _device: Any) -> _StubModel:
            return self

        def save_pretrained(self, _path: str) -> None:
            return None

    # 1. TorchGRPOUpdater.close() is idempotent and releases model ref.
    m = _StubModel()
    m_ref = weakref.ref(m)
    updater = t.TorchGRPOUpdater(m, lr=1e-6, weight_decay=0.0)
    del m
    updater.close()
    updater.close()
    assert m_ref() is None
    sample = _make_sample(task_id=TRAIN_TASKS[0], reward=1.0)
    reward_group = t.assign_group_rewards(
        "G",
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        task_id=TRAIN_TASKS[0],
        shuffle_seed=None,
        seed=1,
        group_index=0,
    )
    with pytest.raises(RuntimeError, match="closed"):
        updater(t.GroupUpdateRequest("G", 1, 0, 0, reward_group, (1.0,), (sample,)))

    # 2. _DefaultTorchLiveBackend.fork_branch().close() is idempotent and releases model ref.
    adapter_dir = tmp_path / "adapter_d1"
    adapter_dir.mkdir()
    (adapter_dir / "weights.bin").write_bytes(b"d1")
    parent = t.ParentCheckpoint(1, "D-1", t.hash_adapter_dir(adapter_dir), str(adapter_dir))

    created_models: list[weakref.ref[Any]] = []

    class _StubAutoModel:
        @staticmethod
        def from_pretrained(*_args: Any, **_kwargs: Any) -> _StubModel:
            obj = _StubModel()
            created_models.append(weakref.ref(obj))
            return obj

    class _StubPeftModel:
        @staticmethod
        def from_pretrained(_base: Any, *_args: Any, **_kwargs: Any) -> _StubModel:
            obj = _StubModel()
            created_models.append(weakref.ref(obj))
            return obj

    def _noop_seed(_seed: int) -> None:
        return None

    def _zero_ref(_toks: tuple[int, ...], mask: tuple[int, ...]) -> tuple[float, ...]:
        return tuple(0.0 for _ in mask)

    backend = t._DefaultTorchLiveBackend.__new__(t._DefaultTorchLiveBackend)
    backend._torch = stub_torch
    backend._hf = types.SimpleNamespace(set_seed=_noop_seed, AutoModelForCausalLM=_StubAutoModel)
    backend._peft = types.SimpleNamespace(PeftModel=_StubPeftModel)
    backend._device = "cpu"
    backend._tokenizer = object()
    backend._ref_models = {}

    ref_scorer = t.BoundReferenceScorer(
        reference_sha256=parent.weights_sha256,
        fn=_zero_ref,
    )
    handle = backend.fork_branch(
        arm="G", seed=1, parent_checkpoint=parent, reference_scorer=ref_scorer
    )
    handle.close()
    handle.close()
    assert len(created_models) == 2
    assert all(ref() is None for ref in created_models)


def test_cli_help_documents_default_max_episodes_and_max_cost_microusd() -> None:
    help_text = t._build_parser().format_help()
    assert "6144" in help_text
    assert "MAX_INFRA_RETRIES" in help_text
    assert "env_server.py" in help_text
    assert "cost_microusd" in help_text
    assert "fails closed" in help_text
