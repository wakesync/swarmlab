"""Offline unit tests for swarmlab.rlvr.gym_rollout (V1-E-06 Section 2)."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import shlex
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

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
from swarmlab.contracts.models import (
    HostileAttestation,
    hostile_set_digest,
    signed_outcome_for,
    witness_receipt_signing_payload,
)
from swarmlab.harness.live_agent import GateDecision, learning_reward
from swarmlab.rlvr.env_server import RLVREnvError
from swarmlab.rlvr.gym_fleet import GymTaskBinding
from swarmlab.rlvr.gym_rollout import (
    DEFAULT_RETRY_BACKOFF_S,
    MAX_ACTION_NESTING_DEPTH,
    MAX_ACTIONS_PER_TURN,
    MAX_ALLOWED_PUBLISH_RETRIES,
    MAX_ALLOWED_TURNS,
    MAX_RETRY_BACKOFF_S,
    EpisodeOutcome,
    PolicyFailureKind,
    PolicyTurn,
    ScoreClassification,
    run_episode,
    validate_score,
)

WITNESS_KEY = ed25519.keypair_from_seed(b"\x11" * 32)
UNTRUSTED_KEY = ed25519.keypair_from_seed(b"\x22" * 32)
SESSION_DAEMON_ID = "a" * 32
WITNESS_DAEMON_ID = "b" * 32
HOSTILE_REJECT_STDOUT = "SWARMLAB-HOSTILE-V1 REJECT\n"
HOSTILE_CMD = "python3 -I -m swarmlab.rlvr.gym_verify --hostile-mutant-1"


def _make_binding(
    *,
    qualified_id: str = "algo-opt-pack-v1:fast_sort",
    pack: str = "algo-opt-pack-v1",
    name: str = "fast_sort",
    filename: str = "target.py",
    metric_key: str = "speedup",
    baseline: float = 1.0,
) -> GymTaskBinding:
    pid = "gym-" + hashlib.sha256(qualified_id.encode()).hexdigest()
    return GymTaskBinding(
        qualified_id=qualified_id,
        problem_id=pid,
        pack=pack,
        name=name,
        family="sorting",
        split="train",
        lock_sha256="1" * 64,
        filename=filename,
        mirror=Path("/srv/mirrors") / pid,
        base_sha="deadbeef" * 5,
        source_sha256="2" * 64,
        frozen_sha256="3" * 64,
        mirror_sha256="4" * 64,
        command=("python3", "-I", "-m", "swarmlab.rlvr.gym_verify", pid),
        metric_key=metric_key,
        baseline=baseline,
        direction=MetricDirection.MAXIMIZE.value,
        replay_seeds=(1, 2, 3),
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


def _sample_patch(filename: str = "target.py") -> str:
    return (
        f"diff --git a/{filename} b/{filename}\n"
        f"--- a/{filename}\n"
        f"+++ b/{filename}\n"
        "@@ -1,1 +1,1 @@\n"
        "-return slow(x)\n"
        "+return fast(x)\n"
    )


def _make_attempt(
    binding: GymTaskBinding,
    patch_diff: str,
    *,
    env_id: str = "f" * 32,
    session_node: str = "worker-a.internal",
    session_daemon_id: str = SESSION_DAEMON_ID,
) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=binding.problem_id,
        base_sha=binding.base_sha,
        contributor_id="rlvr-test-model",
        model=ModelInfo(family="qwen", model_name="qwen3.5-4b", inference_mode="local_gpu"),
        hypothesis="optimize inner loop",
        patch_diff=patch_diff,
        changed_paths=(binding.filename,),
        created_at=datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC),
        metadata={
            "harness": "rlvr_env_server.v1",
            "env_id": env_id,
            "session_node": session_node,
            "session_daemon_id": session_daemon_id,
        },
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _sign_receipt(
    binding: GymTaskBinding,
    attempt: Attempt,
    *,
    verdict: Verdict = Verdict.PASS,
    metric_value: float | None = 1.5,
    metrics: dict[str, float] | None = None,
    evidence_level: EvidenceLevel = EvidenceLevel.LIMITED,
    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER,
    security_acceptance: bool = True,
    daemon_id: str = WITNESS_DAEMON_ID,
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    nonce: str | None = None,
    run_id: str | None = None,
    environment_digest: str = "e" * 64,
    command_override: tuple[str, ...] | None = None,
    patch_override: str | None = None,
    base_sha_override: str | None = None,
    stdout_override: str | None = None,
    hostile_commands: Sequence[str] = (),
    sign: bool = True,
) -> VerificationReceipt:
    nonce = nonce or uuid.uuid4().hex
    run_id = run_id or uuid.uuid4().hex
    cmd = command_override if command_override is not None else binding.command
    cmd_sha = sha256_text(shlex.join(cmd))
    patch_text = patch_override if patch_override is not None else attempt.patch_diff
    patch_sha = sha256_text(patch_text)
    base_sha = base_sha_override if base_sha_override is not None else binding.base_sha
    stdout_text = (
        stdout_override
        if stdout_override is not None
        else ('{"speedup": 1.5}\n' if verdict is Verdict.PASS else "fail\n")
    )
    stdout_sha = sha256_text(stdout_text)
    stderr_sha = sha256_text("")
    resolved_metrics = (
        dict(metrics)
        if metrics is not None
        else ({binding.metric_key: metric_value} if metric_value is not None else {})
    )

    hostile_cmd_shas = [sha256_text(c) for c in hostile_commands]
    hostile_set = hostile_set_digest(hostile_cmd_shas) if hostile_cmd_shas else None

    signature_hex: str | None = None
    signer_pubkey_hex: str | None = None
    attestations: tuple[HostileAttestation, ...] | None = None

    if sign:
        outcome = signed_outcome_for(verdict)
        assert outcome is not None
        payload = witness_receipt_signing_payload(
            daemon_id=daemon_id,
            run_id=run_id,
            request_nonce=nonce,
            base_sha=base_sha,
            patch_sha256=patch_sha,
            command_sha256=cmd_sha,
            environment_digest=environment_digest,
            stdout_sha256=stdout_sha,
            stderr_sha256=stderr_sha,
            security_acceptance=security_acceptance,
            witness_outcome=outcome,
            problem_id=binding.problem_id,
            metric_value=metric_value,
            metrics=resolved_metrics,
            hostile_set_sha256=hostile_set,
        )
        signature_hex = key.sign(payload).hex()
        signer_pubkey_hex = key.public_key_hex

        if hostile_cmd_shas and verdict is Verdict.PASS:
            built: list[HostileAttestation] = []
            for idx, hcmd_sha in enumerate(hostile_cmd_shas):
                h_run = f"{run_id}-h-{idx}"
                h_nonce = uuid.uuid4().hex
                h_stdout_sha = sha256_text(HOSTILE_REJECT_STDOUT)
                h_stderr_sha = sha256_text("")
                h_payload = witness_receipt_signing_payload(
                    daemon_id=daemon_id,
                    run_id=h_run,
                    request_nonce=h_nonce,
                    base_sha=base_sha,
                    patch_sha256=patch_sha,
                    command_sha256=hcmd_sha,
                    environment_digest=environment_digest,
                    stdout_sha256=h_stdout_sha,
                    stderr_sha256=h_stderr_sha,
                    security_acceptance=security_acceptance,
                    witness_outcome="hostile_rejected_v1",
                    problem_id=binding.problem_id,
                    hostile_set_sha256=hostile_set,
                    hostile_parent_nonce=nonce,
                )
                built.append(
                    HostileAttestation(
                        command_sha256=hcmd_sha,
                        run_id=h_run,
                        request_nonce=h_nonce,
                        stdout_sha256=h_stdout_sha,
                        stderr_sha256=h_stderr_sha,
                        signature_hex=key.sign(h_payload).hex(),
                    )
                )
            attestations = tuple(built)

    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=binding.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics=resolved_metrics,
        evidence_level=evidence_level,
        sandbox_kind=sandbox_kind,
        security_acceptance=security_acceptance,
        allow_unsandboxed_reason=(
            "unit-test" if sandbox_kind is SandboxKind.LOCAL_PROCESS else None
        ),
        stdout_sha256=stdout_sha,
        stderr_sha256=stderr_sha,
        duration_seconds=0.25,
        environment_digest=environment_digest,
        replayed_from_base_sha=base_sha,
        verified_at=datetime(2027, 1, 1, 12, 0, 5, tzinfo=UTC),
        failure_reason="tests failed" if verdict is Verdict.FAIL else None,
        patch_sha256=patch_sha if sign else None,
        command_sha256=cmd_sha if sign else None,
        daemon_id=daemon_id if sign else None,
        run_id=run_id if sign else None,
        request_nonce=nonce if sign else None,
        signature_hex=signature_hex,
        signer_pubkey_hex=signer_pubkey_hex,
        hostile_set_sha256=hostile_set if sign else None,
        hostile_attestations=attestations,
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _make_score_payload(
    binding: GymTaskBinding,
    attempt: Attempt,
    receipt: VerificationReceipt,
    *,
    env_id: str = "f" * 32,
    session_node: str = "worker-a.internal",
    witness_node: str = "worker-b.internal",
    session_daemon_id: str = SESSION_DAEMON_ID,
    reward_override: float | None = None,
    learning_reward_override: float | None = None,
    frontier_reward: float = 99.0,
    promoted: bool = True,
    anti_vacuity_override: dict[str, object] | None = None,
) -> dict[str, object]:
    problem = _problem_for(binding)
    computed = learning_reward(problem, receipt, EvidenceLevel.LIMITED)
    reward = computed if reward_override is None else reward_override
    lr = computed if learning_reward_override is None else learning_reward_override
    vacuous = receipt.verdict is Verdict.REJECTED_VACUOUS
    av: dict[str, object] = (
        dict(anti_vacuity_override)
        if anti_vacuity_override is not None
        else {
            "checked": True,
            "state": "rejected_vacuous" if vacuous else "ok",
            "ok": not vacuous,
            "gate_ok": True,
            "gate_verdict": None,
            "patch_guard_rejected": False,
            "vacuous": vacuous,
            "hostile_runs": len(receipt.hostile_attestations or ()),
            "touched_paths": [binding.filename],
            "reason": None,
        }
    )
    return {
        "env_id": env_id,
        "reward": reward,
        "learning_reward": lr,
        "trainable": reward is not None,
        "info": {
            "frontier_reward": frontier_reward,
            "marginal_delta": 123.0,
            "promoted": promoted,
        },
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
        "session_daemon_id": session_daemon_id,
        "failure_reason": receipt.failure_reason,
        "anti_vacuity": av,
    }


class _FakeEnvClient:
    """Offline fake implementing EnvClientProtocol with call recording."""

    def __init__(
        self,
        *,
        env_id: str = "f" * 32,
        problem_id: str | None = None,
        system_prompt: str = "FROZEN SYSTEM PROMPT",
        observation: str = "FROZEN TASK OBSERVATION",
        max_turns: int = 8,
        step_responses: Sequence[Mapping[str, object] | Exception] = (),
        score_responses: Sequence[Mapping[str, object] | Exception] = (),
        close_error: Exception | None = None,
    ) -> None:
        self.env_id = env_id
        self.problem_id = problem_id
        self.system_prompt = system_prompt
        self.observation = observation
        self.max_turns = max_turns
        self._step_responses = list(step_responses)
        self._score_responses = list(score_responses)
        self._close_error = close_error
        self.reset_calls: list[str] = []
        self.step_calls: list[tuple[str, object]] = []
        self.score_calls: list[str] = []
        self.close_calls: list[str] = []

    def reset(self, task_id: str) -> Mapping[str, object]:
        self.reset_calls.append(task_id)
        payload: dict[str, object] = {
            "env_id": self.env_id,
            "task_id": task_id,
            "system_prompt": self.system_prompt,
            "observation": self.observation,
            "max_turns": self.max_turns,
        }
        if self.problem_id is not None:
            payload["problem_id"] = self.problem_id
        return payload

    def step(self, env_id: str, action: object) -> Mapping[str, object]:
        self.step_calls.append((env_id, action))
        if not self._step_responses:
            return {"observation": "ok", "reward": 0.0, "done": False, "info": {"ok": True}}
        nxt = self._step_responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def score(self, env_id: str) -> Mapping[str, object]:
        self.score_calls.append(env_id)
        nxt = self._score_responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def close(self, env_id: str) -> Mapping[str, object]:
        self.close_calls.append(env_id)
        if self._close_error is not None:
            raise self._close_error
        return {"ok": True, "env_id": env_id, "session_released": True}


# ---------------------------------------------------------------------------
# run_episode tests
# ---------------------------------------------------------------------------


def test_run_episode_normal_multiturn_preserves_frozen_prompt_and_closes() -> None:
    binding = _make_binding()
    env_id = "f" * 32
    score_payload = {
        "env_id": env_id,
        "status": "scored",
        "verdict": "pass",
        "reward": 1.5,
        "learning_reward": 1.5,
        "trainable": True,
        "metric_value": 1.5,
        "anti_vacuity": {"checked": True, "state": "ok", "ok": True, "gate_ok": True},
    }
    client = _FakeEnvClient(
        env_id=env_id,
        problem_id=binding.problem_id,
        system_prompt="EXACT FROZEN SYSTEM",
        observation="EXACT FROZEN USER",
        step_responses=[
            {
                "observation": "def solve(): pass",
                "reward": 0.0,
                "done": False,
                "info": {"tool": "read_file", "ok": True},
            },
            {
                "observation": "wrote target.py",
                "reward": 0.0,
                "done": False,
                "info": {"tool": "write_file", "ok": True},
            },
            {
                "observation": "finished",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            },
        ],
        score_responses=[score_payload],
    )

    observed_prompts: list[tuple[Mapping[str, object], ...]] = []
    scripted = [
        PolicyTurn(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "target.py"}'},
                    }
                ],
            },
            prompt_token_ids=(1, 2, 3),
            action_token_ids=(10, 11),
            completion_logprobs=(-0.2, -0.5),
            finish_reason="tool_calls",
        ),
        PolicyTurn(
            message={
                "role": "assistant",
                "content": '{"tool": "write_file", "args": {"path": "target.py", "content": "fast()"}}',
            },
            prompt_token_ids=(1, 2, 3, 10, 11, 20),
            action_token_ids=(12, 13, 14),
            completion_logprobs=(-0.1, -0.3, -0.4),
            finish_reason="stop",
        ),
        PolicyTurn(
            message={"role": "assistant", "content": "done"},
            action={"tool": "finish", "args": {"summary": "optimized target.py"}},
            prompt_token_ids=(1, 2, 3, 10, 11, 20, 12, 13, 14, 21),
            action_token_ids=(15,),
            completion_logprobs=(-0.05,),
            finish_reason="stop",
        ),
    ]

    def policy(messages: Sequence[Mapping[str, object]]) -> PolicyTurn:
        observed_prompts.append(tuple(messages))
        return scripted[len(observed_prompts) - 1]

    result = run_episode(client, binding, policy, max_turns=8)

    assert client.reset_calls == [binding.qualified_id]
    assert len(client.step_calls) == 3
    assert client.step_calls[0] == (env_id, {"tool": "read_file", "args": {"path": "target.py"}})
    assert client.step_calls[1] == (
        env_id,
        {"tool": "write_file", "args": {"path": "target.py", "content": "fast()"}},
    )
    assert client.step_calls[2] == (
        env_id,
        {"tool": "finish", "args": {"summary": "optimized target.py"}},
    )
    assert client.score_calls == [env_id]
    assert client.close_calls == [env_id]

    # Exact frozen prompt preserved on turn 0 with zero injected reset text.
    assert len(observed_prompts[0]) == 2
    assert dict(observed_prompts[0][0]) == {"role": "system", "content": "EXACT FROZEN SYSTEM"}
    assert dict(observed_prompts[0][1]) == {"role": "user", "content": "EXACT FROZEN USER"}
    assert tuple(dict(m) for m in result.prompt_messages) == (
        {"role": "system", "content": "EXACT FROZEN SYSTEM"},
        {"role": "user", "content": "EXACT FROZEN USER"},
    )

    assert result.env_id == env_id
    assert result.qualified_id == binding.qualified_id
    assert result.problem_id == binding.problem_id
    assert result.outcome is EpisodeOutcome.WITNESS_VERIFIED
    assert result.policy_failure_kind is None
    assert result.malformed_action_count == 0
    assert result.publish_attempts == 1
    assert result.finished_by_tool is True
    assert result.truncated is False
    assert result.closed is True
    assert result.close_error is None
    assert len(result.turns) == 3
    assert result.turns[0].action_token_ids == (10, 11)
    assert result.turns[0].completion_logprobs == (-0.2, -0.5)
    assert [tc.tool_name for tc in result.tool_calls] == ["read_file", "write_file", "finish"]
    assert result.score_payload is not None
    assert result.score_payload["reward"] == 1.5


def test_run_episode_closes_on_exception_and_preserves_primary_error() -> None:
    binding = _make_binding()
    env_id = "e" * 32

    # 1. Policy raises AND close raises -> primary RuntimeError preserved, close still ran.
    client_policy_err = _FakeEnvClient(
        env_id=env_id,
        close_error=RLVREnvError("close failed", 500),
    )

    def broken_policy(_messages: Sequence[Mapping[str, object]]) -> str:
        raise RuntimeError("policy crashed")

    with pytest.raises(RuntimeError, match="policy crashed"):
        run_episode(client_policy_err, binding, broken_policy)
    assert client_policy_err.close_calls == [env_id]

    # 2. Step raises AND close raises -> primary RLVREnvError preserved, close still ran.
    client_step_err = _FakeEnvClient(
        env_id=env_id,
        step_responses=[RLVREnvError("worker crash", 502)],
        close_error=OSError("socket gone"),
    )
    with pytest.raises(RLVREnvError, match="worker crash"):
        run_episode(
            client_step_err,
            binding,
            lambda _m: '{"tool": "read_file", "args": {"path": "target.py"}}',
        )
    assert client_step_err.close_calls == [env_id]

    # 3. Normal score succeeds, close fails -> score preserved, closed=False & close_error set.
    client_close_err = _FakeEnvClient(
        env_id=env_id,
        step_responses=[
            {
                "observation": "done",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[{"env_id": env_id, "status": "no_patch", "reward": 0.0, "verdict": None}],
        close_error=RLVREnvError("close 503", 503),
    )
    res = run_episode(
        client_close_err,
        binding,
        lambda _m: '{"tool": "finish", "args": {"summary": "none"}}',
    )
    assert res.closed is False
    assert res.close_error is not None and "close 503" in res.close_error
    assert res.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res.policy_failure_kind is PolicyFailureKind.NO_PATCH


def test_run_episode_503_score_retry_reuses_same_env_id_and_never_recalls_policy() -> None:
    binding = _make_binding()
    env_id = "c" * 32
    score_ok = {
        "env_id": env_id,
        "status": "scored",
        "verdict": "pass",
        "reward": 1.25,
        "learning_reward": 1.25,
        "trainable": True,
        "metric_value": 1.25,
        "anti_vacuity": {"checked": True, "state": "ok", "ok": True, "gate_ok": True},
    }
    client = _FakeEnvClient(
        env_id=env_id,
        step_responses=[
            {
                "observation": "done",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[
            RLVREnvError("ledger busy; retry score", 503),
            RLVREnvError("ledger still busy; retry score", 503),
            score_ok,
        ],
    )
    policy_calls = 0
    sleeps: list[float] = []

    def counting_policy(_messages: Sequence[Mapping[str, object]]) -> PolicyTurn:
        nonlocal policy_calls
        policy_calls += 1
        return PolicyTurn(
            message={"role": "assistant", "content": "finish"},
            action={"tool": "finish", "args": {"summary": "done"}},
        )

    result = run_episode(
        client,
        binding,
        counting_policy,
        max_publish_retries=3,
        retry_backoff_s=0.05,
        sleep_fn=sleeps.append,
    )

    assert policy_calls == 1
    assert client.reset_calls == [binding.qualified_id]
    assert client.score_calls == [env_id, env_id, env_id]
    assert client.close_calls == [env_id]
    assert sleeps == [0.05, 0.1]
    assert result.publish_attempts == 3
    assert result.outcome is EpisodeOutcome.WITNESS_VERIFIED
    assert result.closed is True

    # Default retry_backoff_s is non-zero so production retries never busy-spin on 503.
    assert DEFAULT_RETRY_BACKOFF_S > 0.0
    default_sleeps: list[float] = []
    client_default = _FakeEnvClient(
        env_id=env_id,
        step_responses=[
            {
                "observation": "done",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[RLVREnvError("ledger busy", 503), score_ok],
    )
    res_default = run_episode(
        client_default,
        binding,
        counting_policy,
        sleep_fn=default_sleeps.append,
    )
    assert res_default.publish_attempts == 2
    assert default_sleeps == [DEFAULT_RETRY_BACKOFF_S]


def test_run_episode_503_retry_exhaustion_raises_and_closes_without_recalling_policy() -> None:
    binding = _make_binding()
    env_id = "d" * 32
    client = _FakeEnvClient(
        env_id=env_id,
        step_responses=[
            {
                "observation": "done",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[
            RLVREnvError("ledger busy 1", 503),
            RLVREnvError("ledger busy 2", 503),
            RLVREnvError("ledger busy 3", 503),
        ],
    )
    policy_calls = 0

    def counting_policy(_messages: Sequence[Mapping[str, object]]) -> str:
        nonlocal policy_calls
        policy_calls += 1
        return '{"tool": "finish", "args": {"summary": "done"}}'

    with pytest.raises(RLVREnvError, match="ledger busy 3"):
        run_episode(
            client,
            binding,
            counting_policy,
            max_publish_retries=2,
            retry_backoff_s=0.0,
        )

    assert policy_calls == 1
    assert client.score_calls == [env_id, env_id, env_id]
    assert client.close_calls == [env_id]


def test_run_episode_separates_policy_failures_from_witness_outcomes() -> None:
    binding = _make_binding()

    # 1. Malformed tool action leading to no_patch -> MALFORMED_ACTION (not Witness pass).
    client_malformed = _FakeEnvClient(
        env_id="1" * 32,
        step_responses=[
            {
                "observation": "error: no valid tool call",
                "reward": 0.0,
                "done": True,
                "info": {"error": "invalid_action", "turn": 1},
            }
        ],
        score_responses=[
            {
                "env_id": "1" * 32,
                "status": "no_patch",
                "verdict": None,
                "reward": 0.0,
                "learning_reward": 0.0,
                "trainable": True,
                "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
            }
        ],
    )
    res_malformed = run_episode(client_malformed, binding, lambda _m: "not valid json tool call")
    assert res_malformed.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_malformed.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_malformed.malformed_action_count == 1
    assert res_malformed.tool_calls[0].invalid_action is True

    # 2. Clean finish with no_patch -> NO_PATCH.
    client_nopatch = _FakeEnvClient(
        env_id="2" * 32,
        step_responses=[
            {
                "observation": "finished",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[
            {
                "env_id": "2" * 32,
                "status": "no_patch",
                "verdict": None,
                "reward": 0.0,
                "learning_reward": 0.0,
                "trainable": True,
                "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
            }
        ],
    )
    res_nopatch = run_episode(
        client_nopatch, binding, lambda _m: '{"tool": "finish", "args": {"summary": "noop"}}'
    )
    assert res_nopatch.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_nopatch.policy_failure_kind is PolicyFailureKind.NO_PATCH

    # 3. Static patch-guard rejection -> STATIC_PATCH_GUARD (never Witness pass).
    client_static = _FakeEnvClient(
        env_id="3" * 32,
        step_responses=[
            {
                "observation": "finished",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[
            {
                "env_id": "3" * 32,
                "status": "scored",
                "verdict": "rejected_hostile",
                "reward": -1.0,
                "learning_reward": -1.0,
                "trainable": True,
                "anti_vacuity": {
                    "checked": True,
                    "state": "rejected_static",
                    "ok": False,
                    "gate_ok": False,
                    "patch_guard_rejected": True,
                },
            }
        ],
    )
    res_static = run_episode(
        client_static,
        binding,
        lambda _m: '{"tool": "finish", "args": {"summary": "edited frozen"}}',
    )
    assert res_static.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_static.policy_failure_kind is PolicyFailureKind.STATIC_PATCH_GUARD


# ---------------------------------------------------------------------------
# validate_score positive gate tests
# ---------------------------------------------------------------------------


def test_validate_score_accepts_genuine_signed_firecracker_pass() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.PASS,
        metric_value=1.5,
        evidence_level=EvidenceLevel.LIMITED,
        security_acceptance=True,
    )
    score = _make_score_payload(
        binding,
        attempt,
        receipt,
        frontier_reward=999.0,  # Deliberately distinct: must be ignored.
        promoted=False,
    )

    nonces: set[str] = set()
    res = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        expected_env_id="f" * 32,
        session_host="worker-a.internal",
        seen_nonces=nonces,
    )

    assert res.valid is True
    assert res.positive_eligible is True
    assert res.invalid_group is False
    assert res.classification is ScoreClassification.VERIFIED_PASS
    assert res.verdict is Verdict.PASS
    assert res.reward is not None and math.isclose(res.reward, 1.5, abs_tol=1e-9)
    assert res.expected_reward is not None and math.isclose(res.expected_reward, 1.5, abs_tol=1e-9)
    assert res.signature_verified is True
    # Zero embedded hostile proofs were present on this LIMITED receipt -> hostile_verified=False.
    assert res.hostile_verified is False
    assert res.distinct_hosts_verified is True
    assert res.reasons == ()
    assert receipt.request_nonce in nonces

    # Replaying the exact same receipt nonce is rejected fail-closed.
    replayed = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys={WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex},
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        seen_nonces=nonces,
    )
    assert replayed.valid is False
    assert replayed.invalid_group is True
    assert any("replay" in r for r in replayed.reasons)


def test_validate_score_accepts_verified_oracle_with_embedded_hostile_attestations() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.PASS,
        metric_value=1.8,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        security_acceptance=True,
        hostile_commands=(HOSTILE_CMD,),
    )
    score = _make_score_payload(binding, attempt, receipt)

    res = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys={
            WITNESS_DAEMON_ID: WITNESS_KEY.public_key_hex,
            "worker-b.internal": WITNESS_KEY.public_key_hex,
        },
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        expected_hostile_commands=(HOSTILE_CMD,),
        session_host="worker-a.internal",
        min_evidence_level=EvidenceLevel.VERIFIED_ORACLE,
    )

    assert res.valid is True
    assert res.positive_eligible is True
    assert res.invalid_group is False
    assert res.classification is ScoreClassification.VERIFIED_PASS
    assert res.signature_verified is True
    assert res.hostile_verified is True
    assert res.distinct_hosts_verified is True

    # Standalone hostile_receipts path is completely removed.
    assert "hostile_receipts" not in inspect.signature(validate_score).parameters


# ---------------------------------------------------------------------------
# validate_score negative / adversarial rejection tests
# ---------------------------------------------------------------------------


def test_validate_score_rejects_untrusted_or_forged_signer() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(binding, attempt, key=UNTRUSTED_KEY)
    score = _make_score_payload(binding, attempt, receipt)

    res = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res.valid is False
    assert res.positive_eligible is False
    assert res.invalid_group is True
    assert res.signature_verified is False

    # Unsigned receipt also rejected.
    unsigned = _sign_receipt(binding, attempt, sign=False)
    score_unsigned = _make_score_payload(binding, attempt, unsigned)
    res_unsigned = validate_score(
        score_unsigned,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=unsigned,
    )
    assert res_unsigned.valid is False
    assert res_unsigned.invalid_group is True
    assert res_unsigned.signature_verified is False


def test_validate_score_rejects_tampered_patch_bytes_and_binding_mismatch() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(binding, attempt)
    score = _make_score_payload(binding, attempt, receipt)

    # Tampered expected_patch_bytes.
    tampered = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=(patch + "# tampered\n").encode("utf-8"),
    )
    assert tampered.valid is False
    assert tampered.invalid_group is True
    assert any("patch" in r for r in tampered.reasons)

    # Wrong base SHA in binding.
    wrong_base = validate_score(
        score,
        binding=replace(binding, base_sha="cafebabe" * 5),
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
    )
    assert wrong_base.valid is False
    assert wrong_base.invalid_group is True

    # Wrong verifier command in binding.
    wrong_cmd = validate_score(
        score,
        binding=replace(binding, command=("python3", "-c", "print(1)")),
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
    )
    assert wrong_cmd.valid is False
    assert wrong_cmd.invalid_group is True
    assert any("command_sha256" in r for r in wrong_cmd.reasons)


def test_validate_score_rejects_reward_mismatch_and_ignores_frontier_reward() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(binding, attempt, metric_value=1.5)

    # Top-level reward disagrees with learning_reward.
    score_mismatch = _make_score_payload(
        binding,
        attempt,
        receipt,
        reward_override=2.0,
        learning_reward_override=1.5,
        frontier_reward=2.0,
    )
    res_mismatch = validate_score(
        score_mismatch,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
    )
    assert res_mismatch.valid is False
    assert res_mismatch.invalid_group is True
    assert any("disagrees with learning_reward" in r for r in res_mismatch.reasons)

    # Both top-level reward and learning_reward forged to info.frontier_reward (2.0 != 1.5).
    score_forged = _make_score_payload(
        binding,
        attempt,
        receipt,
        reward_override=2.0,
        learning_reward_override=2.0,
        frontier_reward=2.0,
    )
    res_forged = validate_score(
        score_forged,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
    )
    assert res_forged.valid is False
    assert res_forged.invalid_group is True
    assert any("does not match learning_reward" in r for r in res_forged.reasons)


def test_validate_score_rejects_bwrap_low_evidence_and_no_security_acceptance() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)

    # 1. bwrap sandbox (models.py already forces security_acceptance=False for non-Firecracker).
    bwrap_rcpt = _sign_receipt(
        binding,
        attempt,
        sandbox_kind=SandboxKind.BWRAP,
        security_acceptance=False,
        evidence_level=EvidenceLevel.LIMITED,
    )
    bwrap_score = _make_score_payload(
        binding, attempt, bwrap_rcpt, reward_override=1.5, learning_reward_override=1.5
    )
    res_bwrap = validate_score(
        bwrap_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=bwrap_rcpt,
    )
    assert res_bwrap.valid is False
    assert res_bwrap.invalid_group is True
    assert any("openswarm_firecracker" in r for r in res_bwrap.reasons)

    # 2. evidence_level=0 on PASS.
    ev0_rcpt = _sign_receipt(
        binding,
        attempt,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=True,
    )
    ev0_score = _make_score_payload(
        binding, attempt, ev0_rcpt, reward_override=1.5, learning_reward_override=1.5
    )
    res_ev0 = validate_score(
        ev0_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=ev0_rcpt,
    )
    assert res_ev0.valid is False
    assert res_ev0.invalid_group is True
    assert any("evidence_level" in r for r in res_ev0.reasons)

    # 3. security_acceptance=False on Firecracker PASS.
    no_sec_rcpt = _sign_receipt(
        binding,
        attempt,
        evidence_level=EvidenceLevel.LIMITED,
        security_acceptance=False,
    )
    no_sec_score = _make_score_payload(
        binding, attempt, no_sec_rcpt, reward_override=1.5, learning_reward_override=1.5
    )
    res_no_sec = validate_score(
        no_sec_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=no_sec_rcpt,
    )
    assert res_no_sec.valid is False
    assert res_no_sec.invalid_group is True
    assert any("security_acceptance" in r for r in res_no_sec.reasons)


def test_validate_score_rejects_same_host_and_same_daemon_witness() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch, session_node="127.0.0.1")
    receipt = _sign_receipt(binding, attempt)

    # Same host via loopback alias (127.0.0.1 vs localhost).
    same_host_score = _make_score_payload(
        binding,
        attempt,
        receipt,
        session_node="127.0.0.1",
        witness_node="localhost",
    )
    res_same_host = validate_score(
        same_host_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        require_distinct_hosts=True,
    )
    assert res_same_host.valid is False
    assert res_same_host.invalid_group is True
    assert res_same_host.distinct_hosts_verified is False

    # Same host explicitly allowed when require_distinct_hosts=False (daemons still distinct).
    # distinct_hosts_verified MUST be False when host separation check did not run!
    res_allowed_same_host = validate_score(
        same_host_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        require_distinct_hosts=False,
    )
    assert res_allowed_same_host.valid is True
    assert res_allowed_same_host.positive_eligible is True
    assert res_allowed_same_host.distinct_hosts_verified is False

    # Same daemon rejected even when hosts look different.
    same_daemon_rcpt = _sign_receipt(binding, attempt, daemon_id=SESSION_DAEMON_ID)
    same_daemon_score = _make_score_payload(
        binding,
        attempt,
        same_daemon_rcpt,
        session_node="worker-a.internal",
        witness_node="worker-b.internal",
        session_daemon_id=SESSION_DAEMON_ID,
    )
    res_same_daemon = validate_score(
        same_daemon_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=same_daemon_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
        require_distinct_hosts=True,
    )
    assert res_same_daemon.valid is False
    assert res_same_daemon.invalid_group is True
    assert res_same_daemon.distinct_hosts_verified is False


def test_validate_score_rejects_broken_or_missing_embedded_hostile_attestations() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.PASS,
        metric_value=1.8,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        security_acceptance=True,
        hostile_commands=(HOSTILE_CMD,),
    )
    assert receipt.hostile_attestations is not None
    att = receipt.hostile_attestations[0]

    # 1. Tampered embedded hostile attestation signature -> invalid_group=True.
    bad_sig_att = att.model_copy(update={"signature_hex": "0" * 128})
    bad_sig_rcpt = receipt.model_copy(update={"hostile_attestations": (bad_sig_att,)})
    bad_sig_rcpt = bad_sig_rcpt.model_copy(update={"receipt_id": compute_receipt_id(bad_sig_rcpt)})
    res_bad = validate_score(
        _make_score_payload(binding, attempt, bad_sig_rcpt),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=bad_sig_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
        expected_hostile_commands=(HOSTILE_CMD,),
        min_evidence_level=EvidenceLevel.VERIFIED_ORACLE,
    )
    assert res_bad.valid is False
    assert res_bad.positive_eligible is False
    assert res_bad.invalid_group is True
    assert res_bad.hostile_verified is False

    # 2. Missing embedded hostile attestations when expected_hostile_commands supplied -> invalid.
    limited_no_hostile = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.PASS,
        metric_value=1.5,
        evidence_level=EvidenceLevel.LIMITED,
    )
    res_missing = validate_score(
        _make_score_payload(binding, attempt, limited_no_hostile),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=limited_no_hostile,
        expected_patch_bytes=patch.encode("utf-8"),
        expected_hostile_commands=(HOSTILE_CMD,),
    )
    assert res_missing.valid is False
    assert res_missing.invalid_group is True
    assert res_missing.hostile_verified is False

    # 3. Replayed embedded hostile attestation nonce -> invalid_group=True.
    seen_nonces = {att.request_nonce}
    res_replayed = validate_score(
        _make_score_payload(binding, attempt, receipt),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        expected_hostile_commands=(HOSTILE_CMD,),
        seen_nonces=seen_nonces,
        min_evidence_level=EvidenceLevel.VERIFIED_ORACLE,
    )
    assert res_replayed.valid is False
    assert res_replayed.invalid_group is True
    assert res_replayed.hostile_verified is False
    assert any("already seen" in r for r in res_replayed.reasons)


def test_validate_score_error_and_null_reward_invalidate_group() -> None:
    binding = _make_binding()

    # 1. Verdict.ERROR with null reward.
    err_score: dict[str, object] = {
        "env_id": "f" * 32,
        "status": "scored",
        "verdict": "error",
        "reward": None,
        "learning_reward": None,
        "trainable": False,
        "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
    }
    res_err = validate_score(
        err_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
    )
    assert res_err.valid is False
    assert res_err.positive_eligible is False
    assert res_err.invalid_group is True
    assert res_err.classification is ScoreClassification.INVALID

    # 2. worker_error status.
    worker_err: dict[str, object] = {
        "env_id": "f" * 32,
        "status": "worker_error",
        "verdict": None,
        "reward": None,
        "learning_reward": None,
        "trainable": False,
    }
    res_worker = validate_score(
        worker_err,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
    )
    assert res_worker.valid is False
    assert res_worker.invalid_group is True

    # 3. Missing signed_receipt on a claimed PASS -> invalid_group=True.
    no_receipt_pass: dict[str, object] = {
        "env_id": "f" * 32,
        "status": "scored",
        "verdict": "pass",
        "reward": 1.5,
        "learning_reward": 1.5,
        "trainable": True,
        "metric_value": 1.5,
        "evidence_level": 2,
        "security_acceptance": True,
        "anti_vacuity": {"checked": True, "state": "ok", "ok": True, "gate_ok": True},
    }
    res_missing = validate_score(
        no_receipt_pass,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        signed_receipt=None,
    )
    assert res_missing.valid is False
    assert res_missing.invalid_group is True


# ---------------------------------------------------------------------------
# Genuine FAIL / negative grade preservation + policy failure validation
# ---------------------------------------------------------------------------


def test_validate_score_preserves_genuine_fail_despite_pass_evidence_floor() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    # Signed Witness FAIL carries evidence_level=UNTESTED (0) by contract.
    fail_rcpt = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.FAIL,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=True,
    )
    fail_score = _make_score_payload(binding, attempt, fail_rcpt)

    res = validate_score(
        fail_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=fail_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
        session_host="worker-a.internal",
        min_evidence_level=EvidenceLevel.VERIFIED_ORACLE,
    )

    assert res.valid is True
    assert res.positive_eligible is False
    assert res.invalid_group is False
    assert res.classification is ScoreClassification.VERIFIED_NEGATIVE
    assert res.verdict is Verdict.FAIL
    assert res.reward is not None and math.isclose(res.reward, 0.0, abs_tol=1e-9)
    assert res.expected_reward is not None and math.isclose(res.expected_reward, 0.0, abs_tol=1e-9)
    assert res.evidence_level is EvidenceLevel.UNTESTED
    assert res.signature_verified is True
    assert res.distinct_hosts_verified is True
    assert res.reasons == ()

    # Untrusted signature on FAIL is STILL rejected fail-closed!
    forged_fail = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.FAIL,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        key=UNTRUSTED_KEY,
    )
    forged_score = _make_score_payload(binding, attempt, forged_fail)
    res_forged = validate_score(
        forged_score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=forged_fail,
    )
    assert res_forged.valid is False
    assert res_forged.invalid_group is True


def test_validate_score_accepts_deterministic_policy_failures_not_as_witness_pass() -> None:
    binding = _make_binding()

    # no_patch
    res_no_patch = validate_score(
        {
            "env_id": "f" * 32,
            "status": "no_patch",
            "verdict": None,
            "reward": 0.0,
            "learning_reward": 0.0,
            "metric_value": None,
            "trainable": True,
            "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
        },
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        expected_patch_bytes=b"",
    )
    assert res_no_patch.valid is True
    assert res_no_patch.positive_eligible is False
    assert res_no_patch.invalid_group is False
    assert res_no_patch.classification is ScoreClassification.POLICY_FAILURE
    assert res_no_patch.policy_failure_kind is PolicyFailureKind.NO_PATCH
    assert res_no_patch.reward == 0.0

    # sensitive_patch
    res_sensitive = validate_score(
        {
            "env_id": "f" * 32,
            "status": "sensitive_patch",
            "verdict": None,
            "reward": -1.0,
            "learning_reward": -1.0,
            "metric_value": None,
            "evidence_level": 0,
            "trainable": True,
            "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
        },
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
    )
    assert res_sensitive.valid is True
    assert res_sensitive.positive_eligible is False
    assert res_sensitive.invalid_group is False
    assert res_sensitive.classification is ScoreClassification.POLICY_FAILURE
    assert res_sensitive.policy_failure_kind is PolicyFailureKind.SENSITIVE_PATCH
    assert res_sensitive.reward == -1.0

    # Static patch-guard rejection (genuine hostile patch touching test_public.py, valid hex64 id)
    patch = _sample_patch("test_public.py")
    attempt = _make_attempt(binding, patch)
    res_static = validate_score(
        {
            "env_id": "f" * 32,
            "status": "scored",
            "verdict": "rejected_hostile",
            "reward": -1.0,
            "learning_reward": -1.0,
            "trainable": True,
            "attempt_id": attempt.attempt_id,
            "receipt_id": "a" * 64,
            "anti_vacuity": {
                "checked": True,
                "state": "rejected_static",
                "ok": False,
                "gate_ok": False,
                "patch_guard_rejected": True,
            },
        },
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_static.valid is True
    assert res_static.positive_eligible is False
    assert res_static.invalid_group is False
    assert res_static.classification is ScoreClassification.POLICY_FAILURE
    assert res_static.policy_failure_kind is PolicyFailureKind.STATIC_PATCH_GUARD
    assert res_static.reward == -1.0
    assert res_static.signature_verified is False


# ---------------------------------------------------------------------------
# TigerStyle bounds, path safety, and immutability tests
# ---------------------------------------------------------------------------


def test_tigerstyle_bounds_path_traversal_and_immutability() -> None:
    binding = _make_binding()
    client = _FakeEnvClient()

    with pytest.raises(ValueError, match="max_turns"):
        run_episode(client, binding, lambda _m: "", max_turns=0)
    with pytest.raises(ValueError, match="max_turns"):
        run_episode(client, binding, lambda _m: "", max_turns=MAX_ALLOWED_TURNS + 1)
    with pytest.raises(ValueError, match="max_publish_retries"):
        run_episode(
            client, binding, lambda _m: "", max_publish_retries=MAX_ALLOWED_PUBLISH_RETRIES + 1
        )
    with pytest.raises(ValueError, match="unsafe binding filename"):
        run_episode(client, replace(binding, filename="../escape.py"), lambda _m: "")
    with pytest.raises(ValueError, match="unsafe binding mirror"):
        run_episode(client, replace(binding, mirror=Path("/srv/../etc")), lambda _m: "")
    with pytest.raises(ValueError, match="min_evidence_level"):
        validate_score(
            {},
            binding=binding,
            trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
            min_evidence_level=EvidenceLevel.UNTESTED,
        )

    with pytest.raises(ValueError, match="length"):
        PolicyTurn(
            message={"role": "assistant", "content": "x"},
            action_token_ids=(1, 2),
            completion_logprobs=(-0.1,),
        )
    with pytest.raises(ValueError, match="<= 0"):
        PolicyTurn(
            message={"role": "assistant", "content": "x"},
            action_token_ids=(1,),
            completion_logprobs=(0.5,),
        )

    turn = PolicyTurn(message={"role": "assistant", "content": "ok"})
    with pytest.raises(TypeError):
        cast(dict[str, object], turn.message)["content"] = "mutated"


def test_run_episode_truncates_at_max_turns_and_closes_on_reset_mismatch() -> None:
    binding = _make_binding()

    # Clamps to min(max_turns, server_max_turns) and marks truncated=True when no finish.
    client_trunc = _FakeEnvClient(
        env_id="9" * 32,
        problem_id=binding.problem_id,
        max_turns=2,
        step_responses=[
            {
                "observation": "obs1",
                "reward": 0.0,
                "done": False,
                "info": {"tool": "read_file", "ok": True},
            },
            {
                "observation": "obs2",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "read_file", "ok": True, "truncated": True},
            },
        ],
        score_responses=[
            {
                "env_id": "9" * 32,
                "status": "no_patch",
                "verdict": None,
                "reward": 0.0,
                "learning_reward": 0.0,
            }
        ],
    )
    res_trunc = run_episode(
        client_trunc,
        binding,
        lambda _m: '{"tool": "read_file", "args": {"path": "target.py"}}',
        max_turns=8,
    )
    assert len(res_trunc.turns) == 2
    assert res_trunc.finished_by_tool is False
    assert res_trunc.truncated is True
    assert client_trunc.close_calls == ["9" * 32]

    # Reset returning wrong problem_id raises ValueError AND still closes env_id.
    client_bad_pid = _FakeEnvClient(env_id="8" * 32, problem_id="gym-wrong-problem")
    with pytest.raises(ValueError, match="problem_id"):
        run_episode(client_bad_pid, binding, lambda _m: "")
    assert client_bad_pid.close_calls == ["8" * 32]


def test_validate_score_timeout_valid_and_witness_rejected_vacuous_fail_closed() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)

    # 1. Signed TIMEOUT is cryptographically distinct ("timeout") -> valid negative grade.
    timeout_rcpt = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.TIMEOUT,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=True,
    )
    res_timeout = validate_score(
        _make_score_payload(binding, attempt, timeout_rcpt),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=timeout_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_timeout.valid is True
    assert res_timeout.positive_eligible is False
    assert res_timeout.invalid_group is False
    assert res_timeout.classification is ScoreClassification.VERIFIED_NEGATIVE
    assert res_timeout.verdict is Verdict.TIMEOUT
    assert res_timeout.reward is not None and math.isclose(res_timeout.reward, -0.5, abs_tol=1e-9)
    assert res_timeout.signature_verified is True

    # 2. Signed FAIL relabeled as REJECTED_VACUOUS MUST be rejected fail-closed
    # (signed outcome "fail" cannot distinguish FAIL from REJECTED_VACUOUS).
    genuine_fail = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.FAIL,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=True,
    )
    relabeled_vacuous = genuine_fail.model_copy(update={"verdict": Verdict.REJECTED_VACUOUS})
    relabeled_vacuous = relabeled_vacuous.model_copy(
        update={"receipt_id": compute_receipt_id(relabeled_vacuous)}
    )
    res_relabeled = validate_score(
        _make_score_payload(binding, attempt, relabeled_vacuous),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=relabeled_vacuous,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_relabeled.valid is False
    assert res_relabeled.positive_eligible is False
    assert res_relabeled.invalid_group is True
    assert res_relabeled.classification is ScoreClassification.INVALID
    assert any("cannot distinguish" in r for r in res_relabeled.reasons)

    # 3. Witness-stage REJECTED_VACUOUS is STILL rejected fail-closed (invalid_group=True)
    # EVEN when bound verifier_stdout and an expected_targets gate are supplied, because
    # ordinary failing output also lacks expected targets and signed "fail" cannot
    # distinguish REJECTED_VACUOUS from FAIL without a distinct signed outcome/exit code.
    expected_targets = ("test_expected_target",)
    failing_stdout = "FAILED: assertion error before expected targets ran\n"

    class _ExpectedTargetsGate:
        @property
        def hostile_commands(self) -> tuple[str, ...]:
            return ()

        def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
            return GateDecision(ok=True, touched_paths=problem.allowed_paths)

        def check_verifier_output(self, stdout: str) -> str | None:
            missing = [t for t in expected_targets if t not in stdout]
            return f"missing expected targets: {missing}" if missing else None

    vacuous_rcpt = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.REJECTED_VACUOUS,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=True,
        stdout_override=failing_stdout,
    )
    res_vacuous_with_gate = validate_score(
        _make_score_payload(binding, attempt, vacuous_rcpt),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=vacuous_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
        gate=_ExpectedTargetsGate(),
        verifier_stdout=failing_stdout,
    )
    assert res_vacuous_with_gate.valid is False
    assert res_vacuous_with_gate.positive_eligible is False
    assert res_vacuous_with_gate.invalid_group is True
    assert res_vacuous_with_gate.classification is ScoreClassification.INVALID
    assert any("cannot distinguish" in r for r in res_vacuous_with_gate.reasons)

    # Relabeled genuine FAIL with the exact same failing stdout + expected_targets gate
    # is also rejected fail-closed as invalid_group=True.
    fail_with_stdout = _sign_receipt(
        binding,
        attempt,
        verdict=Verdict.FAIL,
        metric_value=None,
        evidence_level=EvidenceLevel.UNTESTED,
        security_acceptance=True,
        stdout_override=failing_stdout,
    )
    relabeled_with_stdout = fail_with_stdout.model_copy(
        update={"verdict": Verdict.REJECTED_VACUOUS}
    )
    relabeled_with_stdout = relabeled_with_stdout.model_copy(
        update={"receipt_id": compute_receipt_id(relabeled_with_stdout)}
    )
    res_relabeled_with_gate = validate_score(
        _make_score_payload(binding, attempt, relabeled_with_stdout),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=relabeled_with_stdout,
        expected_patch_bytes=patch.encode("utf-8"),
        gate=_ExpectedTargetsGate(),
        verifier_stdout=failing_stdout,
    )
    assert res_relabeled_with_gate.valid is False
    assert res_relabeled_with_gate.positive_eligible is False
    assert res_relabeled_with_gate.invalid_group is True
    assert res_relabeled_with_gate.classification is ScoreClassification.INVALID
    assert any("cannot distinguish" in r for r in res_relabeled_with_gate.reasons)


# ---------------------------------------------------------------------------
# R1 cross-family review regression tests (P1-1 through P2/P3)
# ---------------------------------------------------------------------------


def test_validate_score_requires_both_ledger_attempt_and_patch_bytes_and_attempt_id_binding() -> (
    None
):
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    receipt = _sign_receipt(binding, attempt)
    score = _make_score_payload(binding, attempt, receipt)

    # 1. Omitting ledger_attempt -> invalid_group=True.
    res_no_attempt = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=None,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_no_attempt.valid is False
    assert res_no_attempt.positive_eligible is False
    assert res_no_attempt.invalid_group is True
    assert any("ledger_attempt" in r for r in res_no_attempt.reasons)

    # 2. Omitting expected_patch_bytes -> invalid_group=True.
    res_no_bytes = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=None,
    )
    assert res_no_bytes.valid is False
    assert res_no_bytes.positive_eligible is False
    assert res_no_bytes.invalid_group is True
    assert any("expected_patch_bytes" in r for r in res_no_bytes.reasons)

    # 3. Omitting both -> invalid_group=True.
    res_no_both = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=None,
        signed_receipt=receipt,
        expected_patch_bytes=None,
    )
    assert res_no_both.valid is False
    assert res_no_both.positive_eligible is False
    assert res_no_both.invalid_group is True

    # 4. Relabeled attempt_id on signed_receipt (signature still valid since attempt_id is
    # outside the Witness signing payload, and receipt_id is recomputed to match content).
    other_attempt_id = "9" * 64
    relabeled_rcpt = receipt.model_copy(update={"attempt_id": other_attempt_id})
    relabeled_rcpt = relabeled_rcpt.model_copy(
        update={"receipt_id": compute_receipt_id(relabeled_rcpt)}
    )
    # 4a. score_payload still carries original attempt_id -> mismatch caught.
    score_orig = dict(score, receipt_id=relabeled_rcpt.receipt_id)
    res_relabel_a = validate_score(
        score_orig,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=relabeled_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_relabel_a.valid is False
    assert res_relabel_a.positive_eligible is False
    assert res_relabel_a.invalid_group is True
    assert any("attempt_id" in r for r in res_relabel_a.reasons)

    # 4b. score_payload ALSO relabeled to other_attempt_id -> ledger_attempt catches it!
    score_relabeled = dict(score, receipt_id=relabeled_rcpt.receipt_id, attempt_id=other_attempt_id)
    res_relabel_b = validate_score(
        score_relabeled,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=relabeled_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_relabel_b.valid is False
    assert res_relabel_b.positive_eligible is False
    assert res_relabel_b.invalid_group is True
    assert any("attempt_id" in r for r in res_relabel_b.reasons)

    # 4c. Forged ledger_attempt with relabeled attempt_id -> content digest catches it!
    forged_attempt = attempt.model_copy(update={"attempt_id": other_attempt_id})
    res_relabel_c = validate_score(
        score_relabeled,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=forged_attempt,
        signed_receipt=relabeled_rcpt,
        expected_patch_bytes=patch.encode("utf-8"),
    )
    assert res_relabel_c.valid is False
    assert res_relabel_c.invalid_group is True
    assert any("content digest" in r for r in res_relabel_c.reasons)


def test_run_episode_and_validate_score_classify_gate_infra_error_as_infra_error() -> None:
    binding = _make_binding()
    env_id = "7" * 32
    gate_infra_payload: dict[str, object] = {
        "env_id": env_id,
        "status": "scored",
        "verdict": "error",
        "reward": None,
        "learning_reward": None,
        "trainable": False,
        "failure_reason": "gate infra error: mirror unreadable",
        "anti_vacuity": {
            "checked": False,
            "state": "not_run",
            "ok": None,
            "gate_ok": False,
            "gate_verdict": "error",
            "patch_guard_rejected": False,
        },
    }
    client = _FakeEnvClient(
        env_id=env_id,
        step_responses=[
            {
                "observation": "finished",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            }
        ],
        score_responses=[gate_infra_payload],
    )
    ep = run_episode(
        client,
        binding,
        lambda _m: '{"tool": "finish", "args": {"summary": "done"}}',
        retry_backoff_s=0.0,
    )
    assert ep.outcome is EpisodeOutcome.INFRA_ERROR
    assert ep.policy_failure_kind is None
    assert ep.error == "gate infra error: mirror unreadable"

    val = validate_score(
        gate_infra_payload,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
    )
    assert val.valid is False
    assert val.invalid_group is True
    assert val.classification is ScoreClassification.INVALID
    assert val.policy_failure_kind is None


def test_validate_score_requires_learning_reward_on_witness_scored_payloads() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)

    for verdict, metric, ev in (
        (Verdict.PASS, 1.5, EvidenceLevel.LIMITED),
        (Verdict.FAIL, None, EvidenceLevel.UNTESTED),
    ):
        rcpt = _sign_receipt(
            binding, attempt, verdict=verdict, metric_value=metric, evidence_level=ev
        )
        score = _make_score_payload(binding, attempt, rcpt)
        score.pop("learning_reward")
        res = validate_score(
            score,
            binding=binding,
            trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
            ledger_attempt=attempt,
            signed_receipt=rcpt,
            expected_patch_bytes=patch.encode("utf-8"),
        )
        assert res.valid is False
        assert res.positive_eligible is False
        assert res.invalid_group is True
        assert any("learning_reward" in r for r in res.reasons)


@pytest.mark.parametrize(
    ("session_node", "witness_node", "session_host"),
    [
        ("1", "::1", None),
        ("fd00-1", "fd00::1", None),
        ("worker-a", "worker a", None),
        ("1", "localhost", "::1"),
        ("1", "127.0.0.1", "::1"),
    ],
)
def test_validate_score_rejects_host_separation_slug_and_raw_host_aliases(
    session_node: str,
    witness_node: str,
    session_host: str | None,
) -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch, session_node=session_node)
    receipt = _sign_receipt(binding, attempt)
    score = _make_score_payload(
        binding,
        attempt,
        receipt,
        session_node=session_node,
        witness_node=witness_node,
    )
    res = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        session_host=session_host,
        require_distinct_hosts=True,
    )
    assert res.valid is False
    assert res.positive_eligible is False
    assert res.invalid_group is True
    assert res.distinct_hosts_verified is False


def test_validate_score_accepts_distinct_raw_session_host_and_witness() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch, session_node="fd00-1")
    receipt = _sign_receipt(binding, attempt)
    score = _make_score_payload(
        binding,
        attempt,
        receipt,
        session_node="fd00-1",
        witness_node="fd00::2",
    )
    res = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        session_host="fd00::1",
        require_distinct_hosts=True,
    )
    assert res.valid is True
    assert res.positive_eligible is True
    assert res.distinct_hosts_verified is True

    # Without raw session_host, slug-only comparison still runs fail-closed for collisions,
    # but distinct_hosts_verified MUST remain False (never overstated from a lossy slug).
    res_slug_only = validate_score(
        score,
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=attempt,
        signed_receipt=receipt,
        expected_patch_bytes=patch.encode("utf-8"),
        session_host=None,
        require_distinct_hosts=True,
    )
    assert res_slug_only.valid is True
    assert res_slug_only.positive_eligible is True
    assert res_slug_only.distinct_hosts_verified is False


def test_validate_score_tightens_static_rejection_and_no_patch() -> None:
    binding = _make_binding()
    hostile_patch = _sample_patch("test_public.py")
    hostile_attempt = _make_attempt(binding, hostile_patch)
    clean_patch = _sample_patch(binding.filename)
    clean_attempt = _make_attempt(binding, clean_patch)

    def _static_payload(attempt_id: str, receipt_id: str = "a" * 64) -> dict[str, object]:
        return {
            "env_id": "f" * 32,
            "status": "scored",
            "verdict": "rejected_hostile",
            "reward": -1.0,
            "learning_reward": -1.0,
            "trainable": True,
            "attempt_id": attempt_id,
            "receipt_id": receipt_id,
            "anti_vacuity": {
                "checked": True,
                "state": "rejected_static",
                "ok": False,
                "gate_ok": False,
                "patch_guard_rejected": True,
            },
        }

    # 1. Missing ledger_attempt on static rejection -> invalid_group=True.
    res_no_att = validate_score(
        _static_payload(hostile_attempt.attempt_id),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=None,
        expected_patch_bytes=hostile_patch.encode("utf-8"),
    )
    assert res_no_att.valid is False
    assert res_no_att.invalid_group is True

    # 2. Missing expected_patch_bytes on static rejection -> invalid_group=True.
    res_no_patch = validate_score(
        _static_payload(hostile_attempt.attempt_id),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=hostile_attempt,
        expected_patch_bytes=None,
    )
    assert res_no_patch.valid is False
    assert res_no_patch.invalid_group is True

    # 3. Placeholder non-hex receipt_id ("r" * 64) -> invalid_group=True.
    res_placeholder = validate_score(
        _static_payload(hostile_attempt.attempt_id, receipt_id="r" * 64),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=hostile_attempt,
        expected_patch_bytes=hostile_patch.encode("utf-8"),
    )
    assert res_placeholder.valid is False
    assert res_placeholder.invalid_group is True

    # 4. Clean patch falsely claimed as rejected_static -> static gate accepts -> invalid_group=True.
    res_clean = validate_score(
        _static_payload(clean_attempt.attempt_id),
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=clean_attempt,
        expected_patch_bytes=clean_patch.encode("utf-8"),
    )
    assert res_clean.valid is False
    assert res_clean.invalid_group is True
    assert any("accepted" in r for r in res_clean.reasons)

    # 5. no_patch with non-empty ledger_attempt -> invalid_group=True.
    res_nopatch_with_att = validate_score(
        {
            "env_id": "f" * 32,
            "status": "no_patch",
            "verdict": None,
            "reward": 0.0,
            "learning_reward": 0.0,
            "trainable": True,
            "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
        },
        binding=binding,
        trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
        ledger_attempt=clean_attempt,
        expected_patch_bytes=b"",
    )
    assert res_nopatch_with_att.valid is False
    assert res_nopatch_with_att.invalid_group is True
    assert any("ledger_attempt" in r for r in res_nopatch_with_att.reasons)

    # 6. Contradictory no_patch / sensitive_patch payloads fail closed as invalid_group=True.
    for unverified_status, penalty in (("no_patch", 0.0), ("sensitive_patch", -1.0)):
        base_payload: dict[str, object] = {
            "env_id": "f" * 32,
            "status": unverified_status,
            "verdict": None,
            "reward": penalty,
            "learning_reward": penalty,
            "metric_value": None,
            "evidence_level": None,
            "trainable": True,
            "anti_vacuity": {"checked": False, "state": "not_run", "ok": None},
        }
        contradictory_variants: list[dict[str, object]] = [
            {**base_payload, "receipt_id": "a" * 64},
            {**base_payload, "attempt_id": "b" * 64},
            {**base_payload, "metric_value": 1.25},
            {**base_payload, "evidence_level": 1},
            {**base_payload, "evidence_level": False},
            {**base_payload, "anti_vacuity": {"checked": True, "state": "not_run"}},
            {**base_payload, "anti_vacuity": {"checked": False, "state": "ok"}},
            {**base_payload, "anti_vacuity": None},
            {k: v for k, v in base_payload.items() if k != "learning_reward"},
            {**base_payload, "learning_reward": penalty + 0.5},
            {**base_payload, "trainable": False},
        ]
        for bad_payload in contradictory_variants:
            res_bad_unverified = validate_score(
                bad_payload,
                binding=binding,
                trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
            )
            assert res_bad_unverified.valid is False, bad_payload
            assert res_bad_unverified.invalid_group is True, bad_payload
            assert res_bad_unverified.classification is ScoreClassification.INVALID, bad_payload


def test_run_episode_model_output_bounds_return_malformed_action_without_stepping() -> None:
    binding = _make_binding()

    # 1. Too many tool calls (> MAX_ACTIONS_PER_TURN) -> MALFORMED_ACTION, zero steps, env closed.
    too_many_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "target.py"}'},
        }
        for i in range(MAX_ACTIONS_PER_TURN + 1)
    ]
    client_calls = _FakeEnvClient(env_id="1" * 32)
    res_calls = run_episode(
        client_calls,
        binding,
        lambda _m: PolicyTurn(
            message={"role": "assistant", "content": None, "tool_calls": too_many_calls}
        ),
        retry_backoff_s=0.0,
    )
    assert res_calls.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_calls.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_calls.malformed_action_count == 1
    assert res_calls.closed is True
    assert res_calls.score_payload is None
    assert client_calls.step_calls == []
    assert client_calls.score_calls == []
    assert client_calls.close_calls == ["1" * 32]

    # 2. Deeply nested JSON arguments (> MAX_ACTION_NESTING_DEPTH) -> MALFORMED_ACTION, zero steps.
    nested: dict[str, object] = {"leaf": 1}
    for _ in range(MAX_ACTION_NESTING_DEPTH + 5):
        nested = {"a": nested}
    deep_json_action = json.dumps({"tool": "read_file", "args": nested})
    client_deep_json = _FakeEnvClient(env_id="2" * 32)
    res_deep_json = run_episode(
        client_deep_json,
        binding,
        lambda _m: deep_json_action,
        retry_backoff_s=0.0,
    )
    assert res_deep_json.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_deep_json.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_deep_json.malformed_action_count == 1
    assert res_deep_json.closed is True
    assert client_deep_json.step_calls == []
    assert client_deep_json.close_calls == ["2" * 32]

    # 3. Deeply nested raw dict returned directly by policy -> MALFORMED_ACTION, zero steps.
    client_deep_dict = _FakeEnvClient(env_id="3" * 32)
    res_deep_dict = run_episode(
        client_deep_dict,
        binding,
        lambda _m: {"role": "assistant", "content": "x", "extra": nested},
        retry_backoff_s=0.0,
    )
    assert res_deep_dict.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_deep_dict.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_deep_dict.closed is True
    assert client_deep_dict.step_calls == []
    assert client_deep_dict.close_calls == ["3" * 32]

    # 4. Over-nested PolicyTurn.action (> MAX_ACTION_NESTING_DEPTH) -> MALFORMED_ACTION,
    # zero steps, env closed (must not abort episode with ValueError).
    deep_40: dict[str, object] = {"leaf": 1}
    for _ in range(40):
        deep_40 = {"nested": deep_40}
    client_deep_turn_action = _FakeEnvClient(env_id="4" * 32)
    res_deep_turn_action = run_episode(
        client_deep_turn_action,
        binding,
        lambda _m: PolicyTurn(
            message={"content": "x"},
            action={"tool": "read_file", "args": deep_40},
        ),
        retry_backoff_s=0.0,
    )
    assert res_deep_turn_action.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_deep_turn_action.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_deep_turn_action.malformed_action_count == 1
    assert res_deep_turn_action.score_payload is None
    assert res_deep_turn_action.closed is True
    assert res_deep_turn_action.tool_calls == ()
    assert client_deep_turn_action.step_calls == []
    assert client_deep_turn_action.score_calls == []
    assert client_deep_turn_action.close_calls == ["4" * 32]

    # 5. Over-nested PolicyTurn.message.tool_calls (> MAX_ACTION_NESTING_DEPTH) ->
    # MALFORMED_ACTION, zero steps, env closed.
    client_deep_turn_msg = _FakeEnvClient(env_id="a" * 32)
    res_deep_turn_msg = run_episode(
        client_deep_turn_msg,
        binding,
        lambda _m: PolicyTurn(
            message={
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": deep_40}},
                ]
            }
        ),
        retry_backoff_s=0.0,
    )
    assert res_deep_turn_msg.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_deep_turn_msg.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_deep_turn_msg.malformed_action_count == 1
    assert res_deep_turn_msg.score_payload is None
    assert res_deep_turn_msg.closed is True
    assert res_deep_turn_msg.tool_calls == ()
    assert client_deep_turn_msg.step_calls == []
    assert client_deep_turn_msg.score_calls == []
    assert client_deep_turn_msg.close_calls == ["a" * 32]

    # 6. Unrelated ValueError raised inside policy MUST NOT be swallowed (still closes env).
    client_policy_bug = _FakeEnvClient(env_id="b" * 32)

    def buggy_policy(_messages: Sequence[Mapping[str, object]]) -> PolicyTurn:
        raise ValueError("unrelated policy bug")

    with pytest.raises(ValueError, match="unrelated policy bug"):
        run_episode(client_policy_bug, binding, buggy_policy, retry_backoff_s=0.0)
    assert client_policy_bug.step_calls == []
    assert client_policy_bug.close_calls == ["b" * 32]

    # 7. Explicit PolicyTurn.action MUST NOT bypass MAX_ACTIONS_PER_TURN on message.tool_calls.
    client_explicit_action_bypass = _FakeEnvClient(env_id="c" * 32)
    res_explicit_bypass = run_episode(
        client_explicit_action_bypass,
        binding,
        lambda _m: PolicyTurn(
            message={"role": "assistant", "content": None, "tool_calls": too_many_calls},
            action={"tool": "finish", "args": {"summary": "bypass"}},
        ),
        retry_backoff_s=0.0,
    )
    assert res_explicit_bypass.outcome is EpisodeOutcome.POLICY_FAILURE
    assert res_explicit_bypass.policy_failure_kind is PolicyFailureKind.MALFORMED_ACTION
    assert res_explicit_bypass.malformed_action_count == 1
    assert res_explicit_bypass.score_payload is None
    assert res_explicit_bypass.closed is True
    assert res_explicit_bypass.tool_calls == ()
    assert client_explicit_action_bypass.step_calls == []
    assert client_explicit_action_bypass.score_calls == []
    assert client_explicit_action_bypass.close_calls == ["c" * 32]


def test_validate_score_non_finite_receipt_metric_returns_invalid_group_not_exception() -> None:
    binding = _make_binding()
    patch = _sample_patch(binding.filename)
    attempt = _make_attempt(binding, patch)
    base_rcpt = _sign_receipt(binding, attempt, verdict=Verdict.PASS, metric_value=1.5)
    base_score = _make_score_payload(binding, attempt, base_rcpt)

    for bad_rcpt in (
        base_rcpt.model_copy(update={"metric_value": float("nan")}),
        base_rcpt.model_copy(update={"metric_value": float("inf")}),
        base_rcpt.model_copy(update={"metrics": {binding.metric_key: float("inf")}}),
    ):
        res = validate_score(
            base_score,
            binding=binding,
            trusted_witness_pubkeys=(WITNESS_KEY.public_key_hex,),
            ledger_attempt=attempt,
            signed_receipt=bad_rcpt,
            expected_patch_bytes=patch.encode("utf-8"),
        )
        assert res.valid is False
        assert res.positive_eligible is False
        assert res.invalid_group is True
        assert res.classification is ScoreClassification.INVALID
        assert any("finite" in r for r in res.reasons)


def test_run_episode_passes_json_serializable_messages_to_policy_and_freezes_result() -> None:
    binding = _make_binding()
    env_id = "6" * 32
    serialized_snapshots: list[str] = []

    client = _FakeEnvClient(
        env_id=env_id,
        step_responses=[
            {
                "observation": "file content",
                "reward": 0.0,
                "done": False,
                "info": {"tool": "read_file", "ok": True},
            },
            {
                "observation": "done",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "finish", "ok": True, "finished": True},
            },
        ],
        score_responses=[
            {
                "env_id": env_id,
                "status": "no_patch",
                "verdict": None,
                "reward": 0.0,
                "learning_reward": 0.0,
            }
        ],
    )

    def json_policy(messages: Sequence[Mapping[str, object]]) -> PolicyTurn:
        # Must be plain JSON-serializable dict/list (not MappingProxyType).
        dumped = json.dumps(list(messages))
        serialized_snapshots.append(dumped)
        # Mutating the passed copy must NOT leak into EpisodeResult or future turns.
        cast(dict[str, object], messages[0])["content"] = "MUTATED_BY_POLICY"
        if len(serialized_snapshots) == 1:
            return PolicyTurn(
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "target.py"}'},
                        }
                    ],
                }
            )
        return PolicyTurn(
            message={"role": "assistant", "content": "done"},
            action={"tool": "finish", "args": {"summary": "done"}},
        )

    res = run_episode(client, binding, json_policy, retry_backoff_s=0.0)
    assert len(serialized_snapshots) == 2
    # Second turn still saw the unmutated original system prompt.
    turn1_msgs = json.loads(serialized_snapshots[1])
    assert turn1_msgs[0]["content"] == "FROZEN SYSTEM PROMPT"
    # EpisodeResult keeps frozen immutable MappingProxyType copies.
    assert res.prompt_messages[0]["content"] == "FROZEN SYSTEM PROMPT"
    with pytest.raises(TypeError):
        cast(dict[str, object], res.prompt_messages[0])["content"] = "mutated"
    with pytest.raises(TypeError):
        cast(dict[str, object], res.messages[0])["content"] = "mutated"


def test_run_episode_propagates_server_info_truncated_on_multicall_turn() -> None:
    binding = _make_binding()
    env_id = "5" * 32
    client = _FakeEnvClient(
        env_id=env_id,
        max_turns=2,
        step_responses=[
            {
                "observation": "obs1",
                "reward": 0.0,
                "done": False,
                "info": {"tool": "read_file", "ok": True, "turn": 1},
            },
            {
                "observation": "obs2",
                "reward": 0.0,
                "done": True,
                "info": {"tool": "write_file", "ok": True, "turn": 2, "truncated": True},
            },
        ],
        score_responses=[
            {
                "env_id": env_id,
                "status": "no_patch",
                "verdict": None,
                "reward": 0.0,
                "learning_reward": 0.0,
            }
        ],
    )

    def multi_call_policy(_messages: Sequence[Mapping[str, object]]) -> PolicyTurn:
        return PolicyTurn(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "target.py"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "target.py", "content": "x = 1"}',
                        },
                    },
                ],
            }
        )

    res = run_episode(client, binding, multi_call_policy, max_turns=8, retry_backoff_s=0.0)
    # Only 1 policy turn ran (< effective_turns=2), yet server truncated on the 2nd tool call!
    assert len(res.turns) == 1
    assert len(res.tool_calls) == 2
    assert res.finished_by_tool is False
    assert res.truncated is True

    # Invalid retry_backoff_s bounds still rejected.
    with pytest.raises(ValueError, match="retry_backoff_s"):
        run_episode(client, binding, lambda _m: "", retry_backoff_s=-0.1)
    with pytest.raises(ValueError, match="retry_backoff_s"):
        run_episode(client, binding, lambda _m: "", retry_backoff_s=MAX_RETRY_BACKOFF_S + 1.0)
