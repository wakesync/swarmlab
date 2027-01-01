"""Offline-testable Gym rollout driver and fail-closed Witness score validator.

Provides two decoupled building blocks for V1-E-06 env_server rollouts:

- :func:`run_episode` executes a bounded multi-turn rollout against an
  ``RLVREnvClient``-compatible client using an injected :class:`RolloutPolicy`.
  It preserves the frozen reset prompt verbatim, retries transient ``503``
  score publication failures on the same ``env_id`` without regenerating policy
  turns, separates deterministic policy failures from Witness outcomes, and
  always closes the allocated environment in a ``finally`` block without
  masking primary errors.
- :func:`validate_score` fail-closed joins the server score payload, ledger
  attempt, expected patch bytes, signed Witness receipt (with canonical embedded
  ``hostile_attestations``), and :class:`GymTaskBinding`. It independently
  verifies RFC 8032 Ed25519 signatures via Layer-0 contract helpers, enforces
  strict positive-grade / Arm-D acceptance criteria, checks top-level
  ``reward`` against ``learning_reward`` (ignoring ``info.frontier_reward`` and
  promotion bookkeeping), preserves conclusive ``FAIL`` / ``TIMEOUT`` verdicts
  as valid negative grades without applying the ``PASS`` evidence floor, marks
  Witness-stage ``REJECTED_VACUOUS`` fail-closed as ``invalid_group=True``, and
  marks infrastructure errors or broken proofs ``invalid_group=True``.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import shlex
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol, cast

from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.common.bounded_io import is_finite_number, is_strict_int, require_int
from swarmlab.contracts.hashing import CanonicalizationError, sha256_text
from swarmlab.contracts.ledger import attempt_id_matches_content, receipt_id_matches_content
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    hostile_set_digest,
    pubkey_is_trusted,
    verify_receipt_signature,
)
from swarmlab.harness.host_identity import is_same_host
from swarmlab.harness.live_agent import (
    TOOL_NAMES,
    GateDecision,
    SubmissionGate,
    is_eligible_receipt,
    learning_reward,
)
from swarmlab.harness.trajectories import compute_reward_scalar
from swarmlab.rlvr.env_server import RLVREnvError, parse_env_action
from swarmlab.rlvr.gym_fleet import GymTaskBinding

__all__ = [
    "DEFAULT_MAX_PUBLISH_RETRIES",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_RETRY_BACKOFF_S",
    "MAX_ACTIONS_PER_TURN",
    "MAX_ACTION_NESTING_DEPTH",
    "MAX_ALLOWED_PUBLISH_RETRIES",
    "MAX_ALLOWED_TURNS",
    "MAX_PATCH_BYTES",
    "MAX_RETRY_BACKOFF_S",
    "MAX_TOKENS_PER_TURN",
    "EnvClientProtocol",
    "EpisodeOutcome",
    "EpisodeResult",
    "PolicyFailureKind",
    "PolicyTurn",
    "RolloutPolicy",
    "ScoreClassification",
    "ScoreValidationResult",
    "ToolCallRecord",
    "run_episode",
    "validate_score",
]

DEFAULT_MAX_TURNS = 8
MAX_ALLOWED_TURNS = 64
DEFAULT_MAX_PUBLISH_RETRIES = 3
MAX_ALLOWED_PUBLISH_RETRIES = 16
DEFAULT_RETRY_BACKOFF_S = 0.25
MAX_RETRY_BACKOFF_S = 30.0
MAX_ACTIONS_PER_TURN = 16
MAX_ACTION_NESTING_DEPTH = 32
MAX_TOKENS_PER_TURN = 65_536
MAX_PATCH_BYTES = 8 << 20  # 8 MiB
_NODE_ID_RE = re.compile(r"[^a-z0-9._-]+")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REWARD_ABS_TOL = 1e-9
_METRIC_ABS_TOL = 1e-12
_LOGPROB_EPS = 1e-8
_NO_PATCH_PENALTY = 0.0
_SENSITIVE_PATCH_PENALTY = -1.0
_STATIC_REJECT_PENALTY = compute_reward_scalar(Verdict.REJECTED_HOSTILE)
_CONCLUSIVE_NEGATIVE_VERDICTS = frozenset((Verdict.FAIL, Verdict.TIMEOUT))
_WITNESS_SCORED_VERDICTS = frozenset(
    (Verdict.PASS, Verdict.FAIL, Verdict.TIMEOUT, Verdict.REJECTED_VACUOUS)
)


def _node_slug(text: str) -> str:
    """Match ``swarmlab.cluster.fleet_runner._node_slug`` exactly."""
    slug = _NODE_ID_RE.sub("-", text.lower()).strip("-.") or "node"
    if not slug[0].isalnum():
        slug = "n" + slug
    return slug[:64]


@dataclass(frozen=True)
class _GymExactFileGate(PatchGuardGate):
    """Static patch guard matching ``swarmlab.rlvr.gym_fleet._ExactFileGate``."""

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        decision = super().inspect(problem, patch_diff)
        if decision.ok and (
            decision.touched_paths != problem.allowed_paths
            or re.search(
                r"(?m)^--- /dev/null$|^--- a/[^\n]+\n\+\+\+ /dev/null$|^(?:deleted|new) file mode ",
                patch_diff,
            )
        ):
            return GateDecision(
                ok=False,
                verdict=Verdict.REJECTED_HOSTILE,
                reason="expected edit to existing Gym file",
                touched_paths=decision.touched_paths,
            )
        return decision


class EpisodeOutcome(StrEnum):
    """High-level separation of Witness verification, policy failure, and infra failure."""

    WITNESS_VERIFIED = "witness_verified"
    POLICY_FAILURE = "policy_failure"
    INFRA_ERROR = "infra_error"


class PolicyFailureKind(StrEnum):
    """Deterministic policy failures distinct from Witness verification outcomes."""

    MALFORMED_ACTION = "malformed_action"
    NO_PATCH = "no_patch"
    SENSITIVE_PATCH = "sensitive_patch"
    STATIC_PATCH_GUARD = "static_patch_guard"


class ScoreClassification(StrEnum):
    """Fail-closed classification returned by :func:`validate_score`."""

    VERIFIED_PASS = "verified_pass"
    VERIFIED_NEGATIVE = "verified_negative"
    POLICY_FAILURE = "policy_failure"
    INVALID = "invalid"


class EnvClientProtocol(Protocol):
    """Structural interface satisfied by :class:`~swarmlab.rlvr.env_server.RLVREnvClient`."""

    def reset(self, task_id: str) -> Mapping[str, object]: ...

    def step(self, env_id: str, action: object) -> Mapping[str, object]: ...

    def score(self, env_id: str) -> Mapping[str, object]: ...

    def close(self, env_id: str) -> Mapping[str, object]: ...


class _PayloadNestingError(ValueError):
    """Internal error raised when a policy payload exceeds MAX_ACTION_NESTING_DEPTH."""


def _exceeds_nesting_depth(value: object, max_depth: int = MAX_ACTION_NESTING_DEPTH) -> bool:
    """Iteratively check whether container nesting exceeds ``max_depth``."""
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            return True
        if isinstance(current, Mapping):
            mapping = cast(Mapping[object, object], current)
            for item in mapping.values():
                stack.append((item, depth + 1))
        elif isinstance(current, list | tuple):
            seq = cast(Sequence[object], current)
            for item in seq:
                stack.append((item, depth + 1))
    return False


def _freeze_value(value: object, *, depth: int = 0) -> object:
    if depth > MAX_ACTION_NESTING_DEPTH:
        raise _PayloadNestingError("nested payload exceeds recursion bound")
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        frozen: dict[str, object] = {}
        for key, item in mapping.items():
            if not isinstance(key, str):
                raise ValueError("mapping keys must be strings")
            frozen[key] = _freeze_value(item, depth=depth + 1)
        return MappingProxyType(frozen)
    if isinstance(value, list):
        items = cast(list[object], value)
        return tuple(_freeze_value(item, depth=depth + 1) for item in items)
    if isinstance(value, tuple):
        items_t = cast(tuple[object, ...], value)
        return tuple(_freeze_value(item, depth=depth + 1) for item in items_t)
    return value


def _freeze_mapping(mapping: Mapping[str, object]) -> Mapping[str, object]:
    return cast(Mapping[str, object], _freeze_value(mapping))


def _check_token_ids(tokens: object, name: str) -> tuple[int, ...]:
    if not isinstance(tokens, tuple):
        raise ValueError(f"{name} must be a tuple of non-negative ints")
    items = cast(tuple[object, ...], tokens)
    if len(items) > MAX_TOKENS_PER_TURN:
        raise ValueError(f"{name} exceeds MAX_TOKENS_PER_TURN ({MAX_TOKENS_PER_TURN})")
    checked: list[int] = []
    for tok in items:
        if not is_strict_int(tok) or tok < 0:
            raise ValueError(f"{name} entries must be non-negative ints")
        checked.append(tok)
    return tuple(checked)


def _check_logprobs(logprobs: object, token_count: int) -> tuple[float, ...]:
    if not isinstance(logprobs, tuple):
        raise ValueError("completion_logprobs must be a tuple of finite floats")
    items = cast(tuple[object, ...], logprobs)
    if len(items) > MAX_TOKENS_PER_TURN:
        raise ValueError(f"completion_logprobs exceeds MAX_TOKENS_PER_TURN ({MAX_TOKENS_PER_TURN})")
    if items and len(items) != token_count:
        raise ValueError("completion_logprobs length must match action_token_ids length")
    checked: list[float] = []
    for lp in items:
        if not is_finite_number(lp):
            raise ValueError("completion_logprobs entries must be finite numbers")
        fval = float(lp)
        if fval > _LOGPROB_EPS:
            raise ValueError("completion_logprobs entries must be <= 0")
        checked.append(fval)
    return tuple(checked)


@dataclass(frozen=True, slots=True)
class PolicyTurn:
    """One immutable policy turn capturing assistant message, tokens, and logprobs."""

    message: Mapping[str, object]
    action: object = None
    prompt_token_ids: tuple[int, ...] = ()
    action_token_ids: tuple[int, ...] = ()
    completion_logprobs: tuple[float, ...] = ()
    finish_reason: str | None = None

    def __post_init__(self) -> None:
        raw_msg = cast(object, self.message)
        if not isinstance(raw_msg, Mapping):
            raise ValueError("PolicyTurn.message must be a mapping")
        msg_dict = dict(cast(Mapping[str, object], raw_msg))
        role = msg_dict.get("role", "assistant")
        if role != "assistant":
            raise ValueError(f"PolicyTurn.message role must be 'assistant', got {role!r}")
        msg_dict["role"] = "assistant"
        object.__setattr__(self, "message", _freeze_mapping(msg_dict))
        if self.action is not None:
            object.__setattr__(self, "action", _freeze_value(self.action))
        prompt_ids = _check_token_ids(self.prompt_token_ids, "prompt_token_ids")
        action_ids = _check_token_ids(self.action_token_ids, "action_token_ids")
        logprobs = _check_logprobs(self.completion_logprobs, len(action_ids))
        object.__setattr__(self, "prompt_token_ids", prompt_ids)
        object.__setattr__(self, "action_token_ids", action_ids)
        object.__setattr__(self, "completion_logprobs", logprobs)
        raw_finish = cast(object, self.finish_reason)
        if raw_finish is not None and not isinstance(raw_finish, str):
            raise ValueError("finish_reason must be str or None")


class RolloutPolicy(Protocol):
    """Provider-agnostic policy callable invoked with the conversation message history."""

    def __call__(
        self, messages: Sequence[Mapping[str, object]], /
    ) -> PolicyTurn | Mapping[str, object] | str: ...


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """Immutable record of a single ``client.step`` call executed during an episode."""

    turn: int
    call_index: int
    tool_call_id: str | None
    tool_name: str | None
    args: Mapping[str, object]
    raw_action: object
    observation: str
    ok: bool
    done: bool
    invalid_action: bool
    exit_code: int | None
    info: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """Immutable summary of a completed multi-turn Gym episode."""

    qualified_id: str
    problem_id: str
    env_id: str | None
    prompt_messages: tuple[Mapping[str, object], ...]
    messages: tuple[Mapping[str, object], ...]
    turns: tuple[PolicyTurn, ...]
    tool_calls: tuple[ToolCallRecord, ...]
    score_payload: Mapping[str, object] | None
    outcome: EpisodeOutcome
    policy_failure_kind: PolicyFailureKind | None
    malformed_action_count: int
    publish_attempts: int
    finished_by_tool: bool
    truncated: bool
    closed: bool
    close_error: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ScoreValidationResult:
    """Fail-closed validation outcome from :func:`validate_score`."""

    valid: bool
    positive_eligible: bool
    invalid_group: bool
    classification: ScoreClassification
    policy_failure_kind: PolicyFailureKind | None
    verdict: Verdict | None
    reward: float | None
    expected_reward: float | None
    metric_value: float | None
    evidence_level: EvidenceLevel | None
    security_acceptance: bool | None
    signature_verified: bool
    hostile_verified: bool
    distinct_hosts_verified: bool
    patch_sha256: str | None
    receipt_id: str | None
    attempt_id: str | None
    reasons: tuple[str, ...] = ()


def _validate_binding_paths(binding: GymTaskBinding) -> None:
    if not binding.qualified_id or not binding.qualified_id.strip():
        raise ValueError("binding.qualified_id must be non-empty")
    if not binding.problem_id or not binding.problem_id.strip():
        raise ValueError("binding.problem_id must be non-empty")
    filename = binding.filename
    if (
        not filename
        or filename in (".", "..")
        or filename.startswith("/")
        or "\\" in filename
        or "\x00" in filename
        or ".." in filename.split("/")
    ):
        raise ValueError(f"unsafe binding filename: {filename!r}")
    mirror_str = str(binding.mirror)
    if "\x00" in mirror_str or ".." in binding.mirror.parts:
        raise ValueError(f"unsafe binding mirror path: {mirror_str!r}")


def _normalize_policy_reply(reply: object) -> PolicyTurn:
    if isinstance(reply, PolicyTurn):
        return reply
    if isinstance(reply, Mapping):
        return PolicyTurn(message=cast(Mapping[str, object], reply))
    if isinstance(reply, str):
        return PolicyTurn(message={"role": "assistant", "content": reply})
    raise TypeError(f"policy must return PolicyTurn, Mapping, or str, got {type(reply).__name__}")


def _tool_call_id(call: object) -> str | None:
    if not isinstance(call, Mapping):
        return None
    call_id = cast(Mapping[str, object], call).get("id")
    return call_id if isinstance(call_id, str) else None


def _extract_turn_actions(
    turn: PolicyTurn,
) -> tuple[list[tuple[str | None, object]], str | None]:
    raw_calls = turn.message.get("tool_calls")
    calls: list[object] = []
    if isinstance(raw_calls, Sequence) and not isinstance(raw_calls, str | bytes):
        calls = list(cast(Sequence[object], raw_calls))
        if len(calls) > MAX_ACTIONS_PER_TURN:
            return [], (
                f"policy emitted {len(calls)} tool calls, exceeding "
                f"MAX_ACTIONS_PER_TURN ({MAX_ACTIONS_PER_TURN})"
            )
    if turn.action is not None:
        return [(None, turn.action)], None
    if calls:
        return [(_tool_call_id(call), call) for call in calls], None
    return [(None, turn.message.get("content") or "")], None


def _unfreeze_value(value: object, *, depth: int = 0) -> object:
    if depth > MAX_ACTION_NESTING_DEPTH:
        raise _PayloadNestingError("action nesting exceeds recursion bound")
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, object], value)
        return {k: _unfreeze_value(v, depth=depth + 1) for k, v in mapping.items()}
    if isinstance(value, tuple):
        items = cast(tuple[object, ...], value)
        return [_unfreeze_value(item, depth=depth + 1) for item in items]
    if isinstance(value, list):
        items_l = cast(list[object], value)
        return [_unfreeze_value(item, depth=depth + 1) for item in items_l]
    return value


def _prepare_step_action(
    raw_action: object,
) -> tuple[object, str | None, dict[str, object], bool, str | None]:
    """Normalize valid actions into ``{"tool": name, "args": args}``; enforce nesting bounds."""
    if _exceeds_nesting_depth(raw_action, MAX_ACTION_NESTING_DEPTH):
        return (
            None,
            None,
            {},
            True,
            f"action nesting exceeds maximum depth ({MAX_ACTION_NESTING_DEPTH})",
        )
    unfrozen = _unfreeze_value(raw_action)
    try:
        parsed = parse_env_action(unfrozen)
    except RecursionError:
        return (
            None,
            None,
            {},
            True,
            f"action argument nesting exceeds maximum depth ({MAX_ACTION_NESTING_DEPTH})",
        )
    if parsed is None:
        return unfrozen, None, {}, True, None
    name, args = parsed
    args_dict = dict(args)
    if _exceeds_nesting_depth(args_dict, MAX_ACTION_NESTING_DEPTH):
        return (
            None,
            name,
            {},
            True,
            f"action argument nesting exceeds maximum depth ({MAX_ACTION_NESTING_DEPTH})",
        )
    if name not in TOOL_NAMES or "__invalid_json__" in args_dict:
        return unfrozen, name, args_dict, True, None
    step_action: dict[str, object] = {"tool": name, "args": args_dict}
    if _exceeds_nesting_depth(step_action, MAX_ACTION_NESTING_DEPTH):
        return (
            None,
            name,
            {},
            True,
            f"action argument nesting exceeds maximum depth ({MAX_ACTION_NESTING_DEPTH})",
        )
    return step_action, name, args_dict, False, None


def _classify_episode_score(
    score_payload: Mapping[str, object],
    *,
    tool_calls: Sequence[ToolCallRecord],
    malformed_action_count: int,
) -> tuple[EpisodeOutcome, PolicyFailureKind | None]:
    status = score_payload.get("status")
    verdict_raw = score_payload.get("verdict")
    reward = score_payload.get("reward")
    anti_vacuity = score_payload.get("anti_vacuity")
    av_map: Mapping[str, object] = (
        cast(Mapping[str, object], anti_vacuity) if isinstance(anti_vacuity, Mapping) else {}
    )

    if status == "no_patch":
        if malformed_action_count > 0 and (
            not tool_calls or all(tc.invalid_action for tc in tool_calls)
        ):
            return EpisodeOutcome.POLICY_FAILURE, PolicyFailureKind.MALFORMED_ACTION
        return EpisodeOutcome.POLICY_FAILURE, PolicyFailureKind.NO_PATCH

    if status == "sensitive_patch":
        return EpisodeOutcome.POLICY_FAILURE, PolicyFailureKind.SENSITIVE_PATCH

    if status == "scored":
        if verdict_raw == Verdict.ERROR.value:
            return EpisodeOutcome.INFRA_ERROR, None
        is_static_rejection = (
            verdict_raw == Verdict.REJECTED_HOSTILE.value
            or av_map.get("state") == "rejected_static"
            or av_map.get("patch_guard_rejected") is True
        )
        if is_static_rejection:
            return EpisodeOutcome.POLICY_FAILURE, PolicyFailureKind.STATIC_PATCH_GUARD
        if (
            isinstance(verdict_raw, str)
            and verdict_raw in {v.value for v in _WITNESS_SCORED_VERDICTS}
            and reward is not None
            and is_finite_number(reward)
        ):
            return EpisodeOutcome.WITNESS_VERIFIED, None

    return EpisodeOutcome.INFRA_ERROR, None


def run_episode(
    client: EnvClientProtocol,
    binding: GymTaskBinding,
    policy: RolloutPolicy,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_publish_retries: int = DEFAULT_MAX_PUBLISH_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> EpisodeResult:
    """Run one bounded multi-turn Gym episode through reset -> step* -> score -> close.

    - Preserves the frozen ``system_prompt`` and initial ``observation`` returned by
      ``client.reset(binding.qualified_id)`` verbatim without injecting extra prompts.
    - Retries transient ``503`` responses from ``client.score(env_id)`` up to
      ``max_publish_retries`` times on the exact same ``env_id`` without re-invoking
      ``policy`` or resetting the environment.
    - Always calls ``client.close(env_id)`` in a ``finally`` block. If a primary error
      is propagating, any close failure is suppressed so the primary error is preserved.
    """
    _validate_binding_paths(binding)
    turn_limit = require_int(max_turns, name="max_turns", low=1, high=MAX_ALLOWED_TURNS)
    publish_retries = require_int(
        max_publish_retries,
        name="max_publish_retries",
        low=0,
        high=MAX_ALLOWED_PUBLISH_RETRIES,
    )
    if not is_finite_number(retry_backoff_s) or not (
        0.0 <= float(retry_backoff_s) <= MAX_RETRY_BACKOFF_S
    ):
        raise ValueError(
            f"retry_backoff_s must be finite in [0.0, {MAX_RETRY_BACKOFF_S}], got {retry_backoff_s!r}"
        )
    backoff = float(retry_backoff_s)

    env_id: str | None = None
    closed = False
    close_error: str | None = None

    prompt_messages: tuple[Mapping[str, object], ...] = ()
    messages: list[Mapping[str, object]] = []
    turns: list[PolicyTurn] = []
    tool_calls: list[ToolCallRecord] = []
    malformed_action_count = 0
    finished_by_tool = False
    truncated = False
    publish_attempts = 0
    score_payload: Mapping[str, object] | None = None
    malformed_bound_error: str | None = None

    try:
        raw_reset = cast(object, client.reset(binding.qualified_id))
        if not isinstance(raw_reset, Mapping):
            raise ValueError("env reset returned a non-mapping payload")
        reset_payload = cast(Mapping[str, object], raw_reset)
        raw_env_id = reset_payload.get("env_id")
        if not isinstance(raw_env_id, str) or not raw_env_id.strip():
            raise ValueError("env reset missing non-empty env_id")
        env_id = raw_env_id

        returned_pid = reset_payload.get("problem_id")
        if returned_pid is not None and returned_pid != binding.problem_id:
            raise ValueError(
                f"env reset problem_id {returned_pid!r} does not match binding {binding.problem_id!r}"
            )

        system_prompt = reset_payload.get("system_prompt")
        observation = reset_payload.get("observation")
        if not isinstance(system_prompt, str) or not isinstance(observation, str):
            raise ValueError("env reset must provide string system_prompt and observation")

        prompt_messages = (
            _freeze_mapping({"role": "system", "content": system_prompt}),
            _freeze_mapping({"role": "user", "content": observation}),
        )
        messages = list(prompt_messages)

        server_max_turns = reset_payload.get("max_turns")
        effective_turns = turn_limit
        if is_strict_int(server_max_turns) and server_max_turns > 0:
            effective_turns = min(turn_limit, server_max_turns)

        done = False
        for turn_idx in range(effective_turns):
            policy_messages: list[dict[str, object]] = [
                cast(dict[str, object], _unfreeze_value(msg)) for msg in messages
            ]
            try:
                reply = policy(policy_messages)
            except _PayloadNestingError as exc:
                malformed_action_count += 1
                malformed_bound_error = str(exc)
                break
            if isinstance(reply, PolicyTurn):
                raw_turn_calls = reply.message.get("tool_calls")
                if isinstance(raw_turn_calls, Sequence) and not isinstance(
                    raw_turn_calls, str | bytes
                ):
                    turn_calls = cast(Sequence[object], raw_turn_calls)
                    if len(turn_calls) > MAX_ACTIONS_PER_TURN:
                        malformed_action_count += 1
                        malformed_bound_error = (
                            f"policy emitted {len(turn_calls)} tool calls, exceeding "
                            f"MAX_ACTIONS_PER_TURN ({MAX_ACTIONS_PER_TURN})"
                        )
                        break
            elif isinstance(reply, Mapping):
                if _exceeds_nesting_depth(reply, MAX_ACTION_NESTING_DEPTH):
                    malformed_action_count += 1
                    malformed_bound_error = (
                        f"policy reply nesting exceeds maximum depth ({MAX_ACTION_NESTING_DEPTH})"
                    )
                    break
                raw_reply_calls = reply.get("tool_calls")
                if isinstance(raw_reply_calls, Sequence) and not isinstance(
                    raw_reply_calls, str | bytes
                ):
                    reply_calls = cast(Sequence[object], raw_reply_calls)
                    if len(reply_calls) > MAX_ACTIONS_PER_TURN:
                        malformed_action_count += 1
                        malformed_bound_error = (
                            f"policy emitted {len(reply_calls)} tool calls, exceeding "
                            f"MAX_ACTIONS_PER_TURN ({MAX_ACTIONS_PER_TURN})"
                        )
                        break
            turn = _normalize_policy_reply(reply)
            turns.append(turn)
            messages.append(turn.message)

            actions, extract_error = _extract_turn_actions(turn)
            if extract_error is not None:
                malformed_action_count += 1
                malformed_bound_error = extract_error
                break

            prepared_actions: list[
                tuple[str | None, object, str | None, dict[str, object], bool]
            ] = []
            for call_id, raw_action in actions:
                step_action, tool_name, parsed_args, local_invalid, bound_err = (
                    _prepare_step_action(raw_action)
                )
                if bound_err is not None:
                    malformed_action_count += 1
                    malformed_bound_error = bound_err
                    break
                prepared_actions.append(
                    (call_id, step_action, tool_name, parsed_args, local_invalid)
                )
            if malformed_bound_error is not None:
                break

            plain_observations: list[str] = []
            for call_idx, (
                call_id,
                step_action,
                tool_name,
                parsed_args,
                local_invalid,
            ) in enumerate(prepared_actions):
                raw_step = cast(object, client.step(env_id, step_action))
                if not isinstance(raw_step, Mapping):
                    raise ValueError("env step returned a non-mapping payload")
                step_result = cast(Mapping[str, object], raw_step)
                obs_raw = step_result.get("observation", "")
                step_obs = obs_raw if isinstance(obs_raw, str) else str(obs_raw)
                raw_info = step_result.get("info")
                step_info: Mapping[str, object] = (
                    _freeze_mapping(cast(Mapping[str, object], raw_info))
                    if isinstance(raw_info, Mapping)
                    else MappingProxyType({})
                )
                step_done = bool(step_result.get("done"))
                server_invalid = step_info.get("error") == "invalid_action"
                invalid_action = local_invalid or server_invalid
                if invalid_action:
                    malformed_action_count += 1

                raw_exit = step_info.get("exit_code")
                exit_code = raw_exit if is_strict_int(raw_exit) else None
                step_ok = bool(step_info.get("ok", not invalid_action))

                tool_calls.append(
                    ToolCallRecord(
                        turn=turn_idx,
                        call_index=call_idx,
                        tool_call_id=call_id,
                        tool_name=tool_name,
                        args=_freeze_mapping(parsed_args),
                        raw_action=_freeze_value(step_action),
                        observation=step_obs,
                        ok=step_ok,
                        done=step_done,
                        invalid_action=invalid_action,
                        exit_code=exit_code,
                        info=step_info,
                    )
                )

                if call_id is not None:
                    messages.append(
                        _freeze_mapping(
                            {"role": "tool", "tool_call_id": call_id, "content": step_obs}
                        )
                    )
                else:
                    plain_observations.append(step_obs)

                if step_info.get("truncated") is True:
                    truncated = True
                if step_info.get("finished") is True or (tool_name == "finish" and step_ok):
                    finished_by_tool = True
                if step_done:
                    done = True
                    break

            if plain_observations:
                messages.append(
                    _freeze_mapping({"role": "user", "content": "\n\n".join(plain_observations)})
                )
            if done:
                break

        if malformed_bound_error is None:
            if not finished_by_tool and len(turns) >= effective_turns:
                truncated = True

            # Retry transient 503 publication errors on the SAME env_id without calling policy again.
            raw_score: Mapping[str, object] | None = None
            for attempt in range(1, publish_retries + 2):
                publish_attempts = attempt
                try:
                    raw_score = client.score(env_id)
                    break
                except RLVREnvError as exc:
                    if exc.status == 503 and attempt <= publish_retries:
                        if backoff > 0.0:
                            delay = min(backoff * (2 ** (attempt - 1)), MAX_RETRY_BACKOFF_S)
                            sleep_fn(delay)
                        continue
                    raise

            if not isinstance(raw_score, Mapping):
                raise ValueError("env score returned a non-mapping payload")
            score_payload = _freeze_mapping(raw_score)
    finally:
        if env_id is not None:
            try:
                client.close(env_id)
                closed = True
            except Exception as close_exc:
                # Preserve any propagating primary exception, or surface close_error on EpisodeResult.
                closed = False
                close_error = f"{type(close_exc).__name__}: {close_exc}"

    if malformed_bound_error is not None:
        return EpisodeResult(
            qualified_id=binding.qualified_id,
            problem_id=binding.problem_id,
            env_id=env_id,
            prompt_messages=prompt_messages,
            messages=tuple(messages),
            turns=tuple(turns),
            tool_calls=tuple(tool_calls),
            score_payload=None,
            outcome=EpisodeOutcome.POLICY_FAILURE,
            policy_failure_kind=PolicyFailureKind.MALFORMED_ACTION,
            malformed_action_count=malformed_action_count,
            publish_attempts=publish_attempts,
            finished_by_tool=finished_by_tool,
            truncated=truncated,
            closed=closed,
            close_error=close_error,
            error=malformed_bound_error,
        )

    assert score_payload is not None
    outcome, failure_kind = _classify_episode_score(
        score_payload,
        tool_calls=tool_calls,
        malformed_action_count=malformed_action_count,
    )
    failure_reason = score_payload.get("failure_reason")
    error_text = (
        failure_reason
        if outcome is EpisodeOutcome.INFRA_ERROR and isinstance(failure_reason, str)
        else None
    )
    return EpisodeResult(
        qualified_id=binding.qualified_id,
        problem_id=binding.problem_id,
        env_id=env_id,
        prompt_messages=prompt_messages,
        messages=tuple(messages),
        turns=tuple(turns),
        tool_calls=tuple(tool_calls),
        score_payload=score_payload,
        outcome=outcome,
        policy_failure_kind=failure_kind,
        malformed_action_count=malformed_action_count,
        publish_attempts=publish_attempts,
        finished_by_tool=finished_by_tool,
        truncated=truncated,
        closed=closed,
        close_error=close_error,
        error=error_text,
    )


def _problem_from_binding(binding: GymTaskBinding) -> ProblemSpec:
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


def _parse_optional_reward(value: object, name: str, reasons: list[str]) -> float | None:
    if value is None:
        return None
    if not is_finite_number(value):
        reasons.append(f"{name} must be None or a finite number")
        return None
    return float(value)


def _parse_verdict(raw: object) -> Verdict | None:
    if not isinstance(raw, str):
        return None
    try:
        return Verdict(raw)
    except ValueError:
        return None


def _non_empty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _invalid_result(
    reasons: Sequence[str],
    *,
    verdict: Verdict | None = None,
    reward: float | None = None,
    expected_reward: float | None = None,
    metric_value: float | None = None,
    evidence_level: EvidenceLevel | None = None,
    security_acceptance: bool | None = None,
    signature_verified: bool = False,
    hostile_verified: bool = False,
    distinct_hosts_verified: bool = False,
    patch_sha256: str | None = None,
    receipt_id: str | None = None,
    attempt_id: str | None = None,
) -> ScoreValidationResult:
    return ScoreValidationResult(
        valid=False,
        positive_eligible=False,
        invalid_group=True,
        classification=ScoreClassification.INVALID,
        policy_failure_kind=None,
        verdict=verdict,
        reward=reward,
        expected_reward=expected_reward,
        metric_value=metric_value,
        evidence_level=evidence_level,
        security_acceptance=security_acceptance,
        signature_verified=signature_verified,
        hostile_verified=hostile_verified,
        distinct_hosts_verified=distinct_hosts_verified,
        patch_sha256=patch_sha256,
        receipt_id=receipt_id,
        attempt_id=attempt_id,
        reasons=tuple(reasons) or ("validation failed",),
    )


def _resolve_static_gate(
    binding: GymTaskBinding,
    gate: SubmissionGate | None,
) -> SubmissionGate:
    if gate is not None:
        return gate
    return _GymExactFileGate(mirror=binding.mirror)


def _check_receipt_numeric_finiteness(
    receipt: VerificationReceipt,
    reasons: list[str],
) -> bool:
    """Validate receipt floats are finite BEFORE calling canonical JSON / receipt_id hashing."""
    finite = True
    if receipt.metric_value is not None and not is_finite_number(receipt.metric_value):
        reasons.append("signed_receipt metric_value must be finite")
        finite = False
    for metric_name, metric_val in receipt.metrics.items():
        if not is_finite_number(metric_val):
            reasons.append(f"signed_receipt metrics[{metric_name!r}] must be finite")
            finite = False
    if not is_finite_number(receipt.duration_seconds):
        reasons.append("signed_receipt duration_seconds must be finite")
        finite = False
    if receipt.timing_samples_s is not None and any(
        not is_finite_number(sample) for sample in receipt.timing_samples_s
    ):
        reasons.append("signed_receipt timing_samples_s must be finite")
        finite = False
    if receipt.warmup_samples_s is not None and any(
        not is_finite_number(sample) for sample in receipt.warmup_samples_s
    ):
        reasons.append("signed_receipt warmup_samples_s must be finite")
        finite = False
    return finite


def _safe_receipt_id_matches_content(
    receipt: VerificationReceipt,
    reasons: list[str],
    *,
    label: str = "signed_receipt",
) -> None:
    try:
        matched = receipt_id_matches_content(receipt)
    except CanonicalizationError as exc:
        reasons.append(f"{label} failed canonicalization: {exc}")
        return
    if not matched:
        reasons.append(f"{label} receipt_id does not match content digest")


def _safe_attempt_id_matches_content(
    attempt: Attempt,
    reasons: list[str],
) -> None:
    try:
        matched = attempt_id_matches_content(attempt)
    except CanonicalizationError as exc:
        reasons.append(f"ledger_attempt failed canonicalization: {exc}")
        return
    if not matched:
        reasons.append("ledger_attempt attempt_id does not match content digest")


def validate_score(
    score_payload: Mapping[str, object],
    *,
    binding: GymTaskBinding,
    trusted_witness_pubkeys: Collection[str] | Mapping[str, str],
    ledger_attempt: Attempt | None = None,
    signed_receipt: VerificationReceipt | None = None,
    expected_patch_bytes: bytes | None = None,
    expected_env_id: str | None = None,
    expected_environment_digest: str | None = None,
    expected_hostile_commands: Sequence[str] | None = None,
    session_host: str | None = None,
    gate: SubmissionGate | None = None,
    verifier_stdout: str | None = None,
    seen_nonces: set[str] | None = None,
    require_distinct_hosts: bool = True,
    require_distinct_daemons: bool = True,
    min_evidence_level: EvidenceLevel = EvidenceLevel.LIMITED,
) -> ScoreValidationResult:
    """Fail-closed validator joining env_server score, ledger attempt, patch bytes, and Witness proof.

    Enforces:
    - Top-level ``reward`` cross-checked against required ``learning_reward`` and recomputed
      ``swarmlab.harness.live_agent.learning_reward`` (never ``info.frontier_reward``,
      ``promoted``, filenames, or a second grader).
    - Deterministic policy failures (``no_patch``, ``sensitive_patch``, static patch-guard
      rejection) separated cleanly from Witness verification outcomes, with independent
      static-gate corroboration on ``rejected_static``.
    - Independent RFC 8032 Ed25519 signature verification against ``trusted_witness_pubkeys``
      using ``verify_receipt_signature`` and ``pubkey_is_trusted``, relying exclusively on
      canonical embedded ``hostile_attestations``.
    - Strict positive-grade / Arm-D gate: ``status == "scored"``, ``Verdict.PASS``,
      ``SandboxKind.OPENSWARM_FIRECRACKER``, ``security_acceptance is True``,
      ``evidence_level >= min_evidence_level``, finite eligible metric, anti-vacuity success,
      valid embedded hostile proofs, and distinct session vs Witness hosts and daemons.
    - Conclusive negative Witness verdicts (``FAIL``, ``TIMEOUT``) preserved as valid
      negative grades without applying the ``PASS`` evidence floor; Witness-stage
      ``REJECTED_VACUOUS`` is always marked ``invalid_group=True`` because signed
      outcome ``"fail"`` cannot distinguish ``REJECTED_VACUOUS`` from ``FAIL``.
    - ``ERROR``, null reward, or missing/invalid cryptographic proof marked
      ``invalid_group=True`` so callers never silently drop or mis-score broken runs.
    """
    _validate_binding_paths(binding)
    if not isinstance(cast(object, min_evidence_level), EvidenceLevel):
        raise ValueError("min_evidence_level must be an EvidenceLevel")
    if min_evidence_level < EvidenceLevel.LIMITED:
        raise ValueError("min_evidence_level must be at least EvidenceLevel.LIMITED")
    if expected_patch_bytes is not None:
        if not isinstance(cast(object, expected_patch_bytes), bytes):
            raise TypeError("expected_patch_bytes must be bytes or None")
        if len(expected_patch_bytes) > MAX_PATCH_BYTES:
            raise ValueError(f"expected_patch_bytes exceeds MAX_PATCH_BYTES ({MAX_PATCH_BYTES})")
    if session_host is not None and not isinstance(cast(object, session_host), str):
        raise TypeError("session_host must be str or None")
    if verifier_stdout is not None and not isinstance(cast(object, verifier_stdout), str):
        raise TypeError("verifier_stdout must be str or None")

    if not isinstance(cast(object, score_payload), Mapping):
        return _invalid_result(("score_payload must be a mapping",))

    reasons: list[str] = []
    if not trusted_witness_pubkeys:
        reasons.append("trusted_witness_pubkeys must be non-empty")

    trusted_session_host: str | None = None
    if session_host is not None:
        trusted_session_host = _non_empty_str(session_host)
        if trusted_session_host is None:
            reasons.append("session_host must be non-empty when provided")

    problem = _problem_from_binding(binding)
    expected_command_sha = sha256_text(shlex.join(binding.command))

    raw_env_id = score_payload.get("env_id")
    if expected_env_id is not None and raw_env_id != expected_env_id:
        reasons.append("score_payload env_id does not match expected_env_id")

    if "reward" not in score_payload:
        reasons.append("score_payload missing top-level reward")
        reward = None
    else:
        reward = _parse_optional_reward(score_payload.get("reward"), "reward", reasons)

    has_learning_reward = "learning_reward" in score_payload
    if has_learning_reward:
        lr = _parse_optional_reward(
            score_payload.get("learning_reward"), "learning_reward", reasons
        )
        if (reward is None) != (lr is None) or (
            reward is not None
            and lr is not None
            and not math.isclose(reward, lr, rel_tol=0.0, abs_tol=_REWARD_ABS_TOL)
        ):
            reasons.append("top-level reward disagrees with learning_reward")

    status = score_payload.get("status")
    if not isinstance(status, str) or not status:
        reasons.append("score_payload missing non-empty status")
        return _invalid_result(reasons, reward=reward)

    anti_vacuity_raw = score_payload.get("anti_vacuity")
    av_map: Mapping[str, object] | None = (
        cast(Mapping[str, object], anti_vacuity_raw)
        if isinstance(anti_vacuity_raw, Mapping)
        else None
    )

    # Deterministic policy failures without Witness execution: no_patch / sensitive_patch.
    if status in ("no_patch", "sensitive_patch"):
        expected_penalty = _NO_PATCH_PENALTY if status == "no_patch" else _SENSITIVE_PATCH_PENALTY
        failure_kind = (
            PolicyFailureKind.NO_PATCH
            if status == "no_patch"
            else PolicyFailureKind.SENSITIVE_PATCH
        )
        if score_payload.get("verdict") is not None:
            reasons.append(f"{status} must have verdict=None")
        if score_payload.get("receipt_id") is not None:
            reasons.append(f"{status} must have receipt_id=None")
        if score_payload.get("attempt_id") is not None:
            reasons.append(f"{status} must have attempt_id=None")
        if score_payload.get("metric_value") is not None:
            reasons.append(f"{status} must have metric_value=None")
        raw_unverified_ev = score_payload.get("evidence_level")
        if raw_unverified_ev is not None and not (
            is_strict_int(raw_unverified_ev) and raw_unverified_ev == 0
        ):
            reasons.append(f"{status} must have evidence_level in (None, 0)")
        if av_map is None or av_map.get("checked") is not False or av_map.get("state") != "not_run":
            reasons.append(f"{status} requires anti_vacuity with checked=False and state='not_run'")
        if not has_learning_reward:
            reasons.append(f"{status} score_payload missing top-level learning_reward")
        if "trainable" in score_payload and score_payload.get("trainable") is not True:
            reasons.append(f"{status} trainable must not be False")
        if signed_receipt is not None:
            reasons.append(f"{status} must not carry a Witness signed_receipt")
        if status == "no_patch" and ledger_attempt is not None:
            reasons.append("no_patch must not carry a ledger_attempt")
        if (
            status == "no_patch"
            and expected_patch_bytes is not None
            and expected_patch_bytes.strip()
        ):
            reasons.append("no_patch conflicts with non-empty expected_patch_bytes")
        if reward is None or not math.isclose(
            reward, expected_penalty, rel_tol=0.0, abs_tol=_REWARD_ABS_TOL
        ):
            reasons.append(f"{status} reward must equal frozen server penalty {expected_penalty}")
        if reasons:
            return _invalid_result(
                reasons,
                reward=reward,
                expected_reward=expected_penalty,
            )
        return ScoreValidationResult(
            valid=True,
            positive_eligible=False,
            invalid_group=False,
            classification=ScoreClassification.POLICY_FAILURE,
            policy_failure_kind=failure_kind,
            verdict=None,
            reward=reward,
            expected_reward=expected_penalty,
            metric_value=None,
            evidence_level=None,
            security_acceptance=None,
            signature_verified=False,
            hostile_verified=False,
            distinct_hosts_verified=False,
            patch_sha256=(
                hashlib.sha256(expected_patch_bytes).hexdigest()
                if expected_patch_bytes is not None
                else None
            ),
            receipt_id=None,
            attempt_id=None,
            reasons=(),
        )

    if status != "scored":
        reasons.append(f"unscored status: {status!r}")
        return _invalid_result(reasons, reward=reward)

    verdict = _parse_verdict(score_payload.get("verdict"))
    if verdict is None:
        reasons.append(f"missing or unknown verdict: {score_payload.get('verdict')!r}")
        return _invalid_result(reasons, reward=reward)

    if verdict is Verdict.ERROR:
        reasons.append("witness verdict is error")
        return _invalid_result(
            reasons,
            verdict=verdict,
            reward=reward,
            receipt_id=_non_empty_str(score_payload.get("receipt_id")),
            attempt_id=_non_empty_str(score_payload.get("attempt_id")),
        )

    # Static patch-guard rejection: deterministic policy failure, never a Witness replay.
    is_static_rejection = (
        verdict is Verdict.REJECTED_HOSTILE
        or (av_map is not None and av_map.get("state") == "rejected_static")
        or (av_map is not None and av_map.get("patch_guard_rejected") is True)
    )
    if is_static_rejection:
        return _validate_static_policy_rejection(
            score_payload=score_payload,
            av_map=av_map,
            verdict=verdict,
            reward=reward,
            has_learning_reward=has_learning_reward,
            binding=binding,
            problem=problem,
            gate=gate,
            ledger_attempt=ledger_attempt,
            signed_receipt=signed_receipt,
            expected_patch_bytes=expected_patch_bytes,
            expected_env_id=expected_env_id,
            reasons=reasons,
        )

    if not has_learning_reward:
        reasons.append("score_payload missing top-level learning_reward")

    if reward is None:
        reasons.append("scored witness episode has null reward")
        return _invalid_result(
            reasons,
            verdict=verdict,
            reward=None,
            receipt_id=_non_empty_str(score_payload.get("receipt_id")),
            attempt_id=_non_empty_str(score_payload.get("attempt_id")),
        )

    if signed_receipt is None:
        reasons.append("missing signed_receipt for Witness-scored episode")
        return _invalid_result(
            reasons,
            verdict=verdict,
            reward=reward,
            receipt_id=_non_empty_str(score_payload.get("receipt_id")),
            attempt_id=_non_empty_str(score_payload.get("attempt_id")),
        )

    # Validate receipt numeric finiteness BEFORE calling canonical JSON / receipt_id_matches_content.
    receipt_numbers_finite = _check_receipt_numeric_finiteness(signed_receipt, reasons)
    if receipt_numbers_finite:
        _safe_receipt_id_matches_content(signed_receipt, reasons)

    if score_payload.get("receipt_id") != signed_receipt.receipt_id:
        reasons.append("score_payload receipt_id does not match signed_receipt")
    if score_payload.get("attempt_id") != signed_receipt.attempt_id:
        reasons.append("score_payload attempt_id does not match signed_receipt")
    if signed_receipt.verdict is not verdict:
        reasons.append("score_payload verdict does not match signed_receipt")

    raw_ev = score_payload.get("evidence_level")
    if not is_strict_int(raw_ev) or raw_ev != int(signed_receipt.evidence_level):
        reasons.append("score_payload evidence_level does not match signed_receipt")
    if score_payload.get("security_acceptance") is not signed_receipt.security_acceptance:
        reasons.append("score_payload security_acceptance does not match signed_receipt")
    if "trainable" in score_payload and score_payload.get("trainable") is not True:
        reasons.append("score_payload trainable must be True for a valid scored episode")

    payload_witness_daemon = _non_empty_str(score_payload.get("witness_daemon_id"))
    if payload_witness_daemon is not None and payload_witness_daemon != signed_receipt.daemon_id:
        reasons.append("score_payload witness_daemon_id does not match signed_receipt")

    payload_env_digest = _non_empty_str(score_payload.get("witness_environment_digest"))
    if payload_env_digest is not None and payload_env_digest != signed_receipt.environment_digest:
        reasons.append("score_payload witness_environment_digest does not match signed_receipt")
    if (
        expected_environment_digest is not None
        and signed_receipt.environment_digest != expected_environment_digest
    ):
        reasons.append(
            "signed_receipt environment_digest does not match expected_environment_digest"
        )

    # Bind receipt to task / base / verifier command.
    if signed_receipt.problem_id != binding.problem_id:
        reasons.append("signed_receipt problem_id does not match binding")
    if signed_receipt.replayed_from_base_sha != binding.base_sha:
        reasons.append("signed_receipt replayed_from_base_sha does not match binding base_sha")
    if signed_receipt.command_sha256 is None or not hmac.compare_digest(
        signed_receipt.command_sha256, expected_command_sha
    ):
        reasons.append("signed_receipt command_sha256 does not match binding command")

    # Bind patch bytes and ledger_attempt (BOTH required for every Witness-scored result).
    expected_patch_sha = _join_attempt_and_patch(
        score_payload=score_payload,
        binding=binding,
        ledger_attempt=ledger_attempt,
        signed_receipt=signed_receipt,
        expected_patch_bytes=expected_patch_bytes,
        expected_env_id=expected_env_id,
        reasons=reasons,
    )

    # Sandbox & security acceptance checks.
    if signed_receipt.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER:
        reasons.append(
            f"sandbox_kind must be openswarm_firecracker, got {signed_receipt.sandbox_kind.value}"
        )
    if signed_receipt.security_acceptance is not True:
        reasons.append("security_acceptance must be True")

    # Host and daemon separation.
    session_node = _non_empty_str(score_payload.get("session_node")) or (
        _non_empty_str(ledger_attempt.metadata.get("session_node"))
        if ledger_attempt is not None
        else None
    )
    witness_node = _non_empty_str(score_payload.get("witness_node"))
    session_daemon = _non_empty_str(score_payload.get("session_daemon_id")) or (
        _non_empty_str(ledger_attempt.metadata.get("session_daemon_id"))
        if ledger_attempt is not None
        else None
    )
    witness_daemon = _non_empty_str(signed_receipt.daemon_id)

    distinct_hosts_verified = _check_host_and_daemon_separation(
        session_host=trusted_session_host,
        session_node=session_node,
        witness_node=witness_node,
        session_daemon=session_daemon,
        witness_daemon=witness_daemon,
        require_distinct_hosts=require_distinct_hosts,
        require_distinct_daemons=require_distinct_daemons,
        reasons=reasons,
    )

    # Independent Ed25519 signature & signer pin verification (canonical Layer-0 helpers).
    signature_verified = False
    if (
        receipt_numbers_finite
        and trusted_witness_pubkeys
        and signed_receipt.signer_pubkey_hex is not None
    ):
        key_trusted = pubkey_is_trusted(
            signed_receipt.signer_pubkey_hex,
            trusted_witness_pubkeys,
            daemon_id=signed_receipt.daemon_id,
            node=witness_node,
        )
        sig_ok = verify_receipt_signature(
            signed_receipt,
            trusted_pubkeys=trusted_witness_pubkeys,
            expected_patch_sha256=expected_patch_sha,
            expected_command_sha256=expected_command_sha,
            require_signed=True,
        )
        signature_verified = key_trusted and sig_ok
        if not key_trusted:
            reasons.append("signed_receipt signer_pubkey_hex is not in trusted_witness_pubkeys")
        if not sig_ok:
            reasons.append("signed_receipt Ed25519 signature or binding verification failed")
    elif receipt_numbers_finite:
        reasons.append("signed_receipt missing signer_pubkey_hex or trusted_witness_pubkeys")

    # Anti-vacuity & canonical embedded hostile mutant proof checks.
    hostile_reasons: list[str] = []
    anti_vacuity_ok = _check_anti_vacuity_payload(av_map, verdict, hostile_reasons)

    new_nonces: set[str] = set()
    if signed_receipt.request_nonce is not None:
        if seen_nonces is not None and signed_receipt.request_nonce in seen_nonces:
            reasons.append("signed_receipt request_nonce was already seen (replay)")
        new_nonces.add(signed_receipt.request_nonce)
    if signed_receipt.hostile_attestations is not None:
        for att in signed_receipt.hostile_attestations:
            if (seen_nonces is not None and att.request_nonce in seen_nonces) or (
                att.request_nonce in new_nonces
            ):
                hostile_reasons.append("embedded hostile attestation nonce was already seen")
            new_nonces.add(att.request_nonce)

    if expected_hostile_commands is not None and verdict is Verdict.PASS:
        if expected_hostile_commands:
            expected_set = hostile_set_digest(
                [sha256_text(cmd) for cmd in expected_hostile_commands]
            )
            if signed_receipt.hostile_set_sha256 is None or not hmac.compare_digest(
                signed_receipt.hostile_set_sha256, expected_set
            ):
                hostile_reasons.append(
                    "signed_receipt hostile_set_sha256 does not match expected_hostile_commands"
                )
            if not signed_receipt.hostile_attestations:
                hostile_reasons.append("expected embedded hostile_attestations missing for PASS")
        elif signed_receipt.hostile_set_sha256 is not None or signed_receipt.hostile_attestations:
            hostile_reasons.append(
                "unexpected hostile proofs present for empty expected_hostile_commands"
            )

    reasons.extend(hostile_reasons)
    hostile_verified = (
        bool(signed_receipt.hostile_attestations)
        and signature_verified
        and not hostile_reasons
        and anti_vacuity_ok
        and verdict is Verdict.PASS
    )

    # Metric consistency check.
    payload_metric = score_payload.get("metric_value")
    safe_metric_value = (
        signed_receipt.metric_value
        if (signed_receipt.metric_value is None or is_finite_number(signed_receipt.metric_value))
        else None
    )
    if signed_receipt.metric_value is None:
        if payload_metric is not None:
            reasons.append("score_payload metric_value disagrees with signed_receipt (None)")
    elif is_finite_number(signed_receipt.metric_value) and (
        not is_finite_number(payload_metric)
        or not math.isclose(
            float(payload_metric),
            float(signed_receipt.metric_value),
            rel_tol=1e-9,
            abs_tol=_METRIC_ABS_TOL,
        )
    ):
        reasons.append("score_payload metric_value disagrees with signed_receipt")

    # Canonical reward cross-check via learning_reward (never frontier_reward or second grader).
    expected_reward = (
        learning_reward(problem, signed_receipt, min_evidence_level)
        if receipt_numbers_finite
        else None
    )

    if verdict is Verdict.PASS:
        if signed_receipt.evidence_level < min_evidence_level:
            reasons.append(
                f"PASS evidence_level {int(signed_receipt.evidence_level)} is below "
                f"min_evidence_level {int(min_evidence_level)}"
            )
        if signed_receipt.metric_value is None or not is_finite_number(signed_receipt.metric_value):
            reasons.append("PASS requires a finite metric_value")
        elif binding.metric_key in signed_receipt.metrics:
            keyed_metric = signed_receipt.metrics[binding.metric_key]
            if not is_finite_number(keyed_metric) or not math.isclose(
                float(keyed_metric),
                float(signed_receipt.metric_value),
                rel_tol=1e-9,
                abs_tol=_METRIC_ABS_TOL,
            ):
                reasons.append(
                    f"signed_receipt metrics[{binding.metric_key!r}] disagrees with metric_value"
                )
        if receipt_numbers_finite and not is_eligible_receipt(
            signed_receipt,
            min_evidence_level,
            trusted_witness_pubkeys=trusted_witness_pubkeys,
            require_signed=True,
        ):
            reasons.append("signed_receipt failed is_eligible_receipt positive gate")
        if expected_reward is None or not is_finite_number(expected_reward):
            reasons.append("learning_reward returned None for PASS receipt")
        elif not math.isclose(reward, expected_reward, rel_tol=0.0, abs_tol=_REWARD_ABS_TOL):
            reasons.append(
                f"top-level reward {reward!r} does not match learning_reward {expected_reward!r}"
            )

        if reasons:
            return _invalid_result(
                reasons,
                verdict=verdict,
                reward=reward,
                expected_reward=expected_reward,
                metric_value=safe_metric_value,
                evidence_level=signed_receipt.evidence_level,
                security_acceptance=signed_receipt.security_acceptance,
                signature_verified=signature_verified,
                hostile_verified=hostile_verified,
                distinct_hosts_verified=distinct_hosts_verified,
                patch_sha256=signed_receipt.patch_sha256,
                receipt_id=signed_receipt.receipt_id,
                attempt_id=signed_receipt.attempt_id,
            )

        if seen_nonces is not None:
            seen_nonces.update(new_nonces)
        return ScoreValidationResult(
            valid=True,
            positive_eligible=True,
            invalid_group=False,
            classification=ScoreClassification.VERIFIED_PASS,
            policy_failure_kind=None,
            verdict=verdict,
            reward=reward,
            expected_reward=expected_reward,
            metric_value=safe_metric_value,
            evidence_level=signed_receipt.evidence_level,
            security_acceptance=signed_receipt.security_acceptance,
            signature_verified=signature_verified,
            hostile_verified=hostile_verified,
            distinct_hosts_verified=distinct_hosts_verified,
            patch_sha256=signed_receipt.patch_sha256,
            receipt_id=signed_receipt.receipt_id,
            attempt_id=signed_receipt.attempt_id,
            reasons=(),
        )

    # Conclusive negative verdicts (FAIL, TIMEOUT):
    # PASS evidence floor MUST NOT filter out genuine failures.
    # Witness-stage REJECTED_VACUOUS is always fail-closed (invalid_group=True) because
    # FAIL and REJECTED_VACUOUS both sign as "fail" in the current Witness contract and
    # cannot be distinguished without a distinct signed outcome or exit code.
    if verdict is Verdict.REJECTED_VACUOUS:
        reasons.append(
            "witness-stage rejected_vacuous is fail-closed: signed outcome 'fail' cannot "
            "distinguish rejected_vacuous from fail without a distinct signed outcome or exit code"
        )
    elif verdict not in _CONCLUSIVE_NEGATIVE_VERDICTS:
        reasons.append(f"unexpected verdict: {verdict.value}")
    if expected_reward is None or not is_finite_number(expected_reward):
        reasons.append(f"learning_reward returned None for {verdict.value}")
    elif not math.isclose(reward, expected_reward, rel_tol=0.0, abs_tol=_REWARD_ABS_TOL):
        reasons.append(
            f"top-level reward {reward!r} does not match learning_reward {expected_reward!r}"
        )

    if reasons:
        return _invalid_result(
            reasons,
            verdict=verdict,
            reward=reward,
            expected_reward=expected_reward,
            metric_value=safe_metric_value,
            evidence_level=signed_receipt.evidence_level,
            security_acceptance=signed_receipt.security_acceptance,
            signature_verified=signature_verified,
            hostile_verified=hostile_verified,
            distinct_hosts_verified=distinct_hosts_verified,
            patch_sha256=signed_receipt.patch_sha256,
            receipt_id=signed_receipt.receipt_id,
            attempt_id=signed_receipt.attempt_id,
        )

    if seen_nonces is not None:
        seen_nonces.update(new_nonces)
    return ScoreValidationResult(
        valid=True,
        positive_eligible=False,
        invalid_group=False,
        classification=ScoreClassification.VERIFIED_NEGATIVE,
        policy_failure_kind=None,
        verdict=verdict,
        reward=reward,
        expected_reward=expected_reward,
        metric_value=safe_metric_value,
        evidence_level=signed_receipt.evidence_level,
        security_acceptance=signed_receipt.security_acceptance,
        signature_verified=signature_verified,
        hostile_verified=hostile_verified,
        distinct_hosts_verified=distinct_hosts_verified,
        patch_sha256=signed_receipt.patch_sha256,
        receipt_id=signed_receipt.receipt_id,
        attempt_id=signed_receipt.attempt_id,
        reasons=(),
    )


def _validate_static_policy_rejection(
    *,
    score_payload: Mapping[str, object],
    av_map: Mapping[str, object] | None,
    verdict: Verdict,
    reward: float | None,
    has_learning_reward: bool,
    binding: GymTaskBinding,
    problem: ProblemSpec,
    gate: SubmissionGate | None,
    ledger_attempt: Attempt | None,
    signed_receipt: VerificationReceipt | None,
    expected_patch_bytes: bytes | None,
    expected_env_id: str | None,
    reasons: list[str],
) -> ScoreValidationResult:
    if not has_learning_reward:
        reasons.append("score_payload missing top-level learning_reward")
    if verdict not in (Verdict.REJECTED_HOSTILE, Verdict.REJECTED_VACUOUS):
        reasons.append(
            f"static patch-guard rejection must carry verdict=rejected_hostile or "
            f"rejected_vacuous, got {verdict.value}"
        )
    if (
        av_map is None
        or av_map.get("state") != "rejected_static"
        or av_map.get("gate_ok") is not False
    ):
        reasons.append(
            "static patch-guard rejection missing anti_vacuity state=rejected_static and gate_ok=False"
        )
    elif verdict is Verdict.REJECTED_HOSTILE and av_map.get("patch_guard_rejected") is not True:
        reasons.append("static hostile rejection requires anti_vacuity.patch_guard_rejected=True")
    elif verdict is Verdict.REJECTED_VACUOUS and av_map.get("vacuous") is not True:
        reasons.append("static vacuous rejection requires anti_vacuity.vacuous=True")
    if reward is None or not math.isclose(
        reward, _STATIC_REJECT_PENALTY, rel_tol=0.0, abs_tol=_REWARD_ABS_TOL
    ):
        reasons.append(f"static patch-guard rejection reward must equal {_STATIC_REJECT_PENALTY}")

    payload_receipt_id = _non_empty_str(score_payload.get("receipt_id"))
    if payload_receipt_id is None or not _HEX64_RE.fullmatch(payload_receipt_id):
        reasons.append("static rejection requires a valid 64-hex receipt_id")

    payload_attempt_id = _non_empty_str(score_payload.get("attempt_id"))
    if payload_attempt_id is None or not _HEX64_RE.fullmatch(payload_attempt_id):
        reasons.append("static rejection requires a valid 64-hex attempt_id")

    if ledger_attempt is None:
        reasons.append("static rejection requires ledger_attempt")
    if expected_patch_bytes is None:
        reasons.append("static rejection requires expected_patch_bytes")
    elif not expected_patch_bytes.strip():
        reasons.append("static rejection requires non-empty expected_patch_bytes")

    patch_sha: str | None = (
        hashlib.sha256(expected_patch_bytes).hexdigest()
        if expected_patch_bytes is not None
        else None
    )
    if ledger_attempt is not None:
        _safe_attempt_id_matches_content(ledger_attempt, reasons)
        if ledger_attempt.attempt_id != payload_attempt_id:
            reasons.append("ledger_attempt attempt_id disagrees with score_payload")
        if ledger_attempt.problem_id != binding.problem_id:
            reasons.append("ledger_attempt problem_id disagrees with binding")
        if ledger_attempt.base_sha != binding.base_sha:
            reasons.append("ledger_attempt base_sha disagrees with binding")
        payload_env_id = _non_empty_str(score_payload.get("env_id"))
        attempt_env_id = _non_empty_str(ledger_attempt.metadata.get("env_id"))
        if attempt_env_id is not None:
            if expected_env_id is not None and attempt_env_id != expected_env_id:
                reasons.append("ledger_attempt metadata env_id does not match expected_env_id")
            if payload_env_id is not None and attempt_env_id != payload_env_id:
                reasons.append("ledger_attempt metadata env_id does not match score_payload")
        attempt_sha = hashlib.sha256(ledger_attempt.patch_diff.encode("utf-8")).hexdigest()
        if patch_sha is not None and not hmac.compare_digest(attempt_sha, patch_sha):
            reasons.append("ledger_attempt patch bytes do not match expected_patch_bytes")
        patch_sha = attempt_sha

        # Independently corroborate static rejection using the task/Gym static gate.
        active_gate = _resolve_static_gate(binding, gate)
        decision = active_gate.inspect(problem, ledger_attempt.patch_diff)
        if decision.ok:
            reasons.append(
                "static patch gate accepted ledger_attempt patch; static rejection not corroborated"
            )
        elif decision.verdict is not verdict:
            reasons.append(
                f"static patch gate verdict {decision.verdict!r} disagrees with "
                f"score_payload verdict {verdict.value!r}"
            )

    if signed_receipt is not None:
        if _check_receipt_numeric_finiteness(signed_receipt, reasons):
            _safe_receipt_id_matches_content(
                signed_receipt, reasons, label="static rejection receipt"
            )
        if signed_receipt.verdict is not verdict:
            reasons.append(
                f"static rejection receipt verdict {signed_receipt.verdict.value!r} "
                f"disagrees with score_payload verdict {verdict.value!r}"
            )
        if signed_receipt.problem_id != binding.problem_id:
            reasons.append("static rejection receipt problem_id disagrees with binding")
        if signed_receipt.replayed_from_base_sha != binding.base_sha:
            reasons.append("static rejection receipt base_sha disagrees with binding")
        if signed_receipt.receipt_id != payload_receipt_id:
            reasons.append("static rejection receipt_id disagrees with score_payload")
        if signed_receipt.attempt_id != payload_attempt_id:
            reasons.append("static rejection receipt attempt_id disagrees with score_payload")
        if ledger_attempt is not None and signed_receipt.attempt_id != ledger_attempt.attempt_id:
            reasons.append("static rejection receipt attempt_id disagrees with ledger_attempt")

    if reasons:
        return _invalid_result(
            reasons,
            verdict=verdict,
            reward=reward,
            expected_reward=_STATIC_REJECT_PENALTY,
            patch_sha256=patch_sha,
            receipt_id=payload_receipt_id,
            attempt_id=payload_attempt_id,
        )
    return ScoreValidationResult(
        valid=True,
        positive_eligible=False,
        invalid_group=False,
        classification=ScoreClassification.POLICY_FAILURE,
        policy_failure_kind=PolicyFailureKind.STATIC_PATCH_GUARD,
        verdict=verdict,
        reward=reward,
        expected_reward=_STATIC_REJECT_PENALTY,
        metric_value=None,
        evidence_level=signed_receipt.evidence_level
        if signed_receipt is not None
        else EvidenceLevel.UNTESTED,
        security_acceptance=False,
        signature_verified=False,
        hostile_verified=False,
        distinct_hosts_verified=False,
        patch_sha256=patch_sha,
        receipt_id=payload_receipt_id,
        attempt_id=payload_attempt_id,
        reasons=(),
    )


def _join_attempt_and_patch(
    *,
    score_payload: Mapping[str, object],
    binding: GymTaskBinding,
    ledger_attempt: Attempt | None,
    signed_receipt: VerificationReceipt,
    expected_patch_bytes: bytes | None,
    expected_env_id: str | None,
    reasons: list[str],
) -> str | None:
    if ledger_attempt is None:
        reasons.append("missing ledger_attempt for Witness-scored episode")
    if expected_patch_bytes is None:
        reasons.append("missing expected_patch_bytes for Witness-scored episode")

    bytes_sha = (
        hashlib.sha256(expected_patch_bytes).hexdigest()
        if expected_patch_bytes is not None
        else None
    )
    expected_patch_sha: str | None = bytes_sha

    if ledger_attempt is not None:
        _safe_attempt_id_matches_content(ledger_attempt, reasons)
        if ledger_attempt.attempt_id != signed_receipt.attempt_id:
            reasons.append("ledger_attempt attempt_id does not match signed_receipt")
        if ledger_attempt.attempt_id != score_payload.get("attempt_id"):
            reasons.append("ledger_attempt attempt_id does not match score_payload")
        if ledger_attempt.problem_id != binding.problem_id:
            reasons.append("ledger_attempt problem_id does not match binding")
        if ledger_attempt.base_sha != binding.base_sha:
            reasons.append("ledger_attempt base_sha does not match binding")
        payload_env_id = _non_empty_str(score_payload.get("env_id"))
        attempt_env_id = _non_empty_str(ledger_attempt.metadata.get("env_id"))
        if attempt_env_id is not None:
            if expected_env_id is not None and attempt_env_id != expected_env_id:
                reasons.append("ledger_attempt metadata env_id does not match expected_env_id")
            if payload_env_id is not None and attempt_env_id != payload_env_id:
                reasons.append("ledger_attempt metadata env_id does not match score_payload")
        attempt_session_daemon = _non_empty_str(ledger_attempt.metadata.get("session_daemon_id"))
        payload_session_daemon = _non_empty_str(score_payload.get("session_daemon_id"))
        if (
            attempt_session_daemon is not None
            and payload_session_daemon is not None
            and attempt_session_daemon != payload_session_daemon
        ):
            reasons.append("ledger_attempt session_daemon_id does not match score_payload")
        attempt_session_node = _non_empty_str(ledger_attempt.metadata.get("session_node"))
        payload_session_node = _non_empty_str(score_payload.get("session_node"))
        if (
            attempt_session_node is not None
            and payload_session_node is not None
            and attempt_session_node != payload_session_node
        ):
            reasons.append("ledger_attempt session_node does not match score_payload")

        attempt_sha = hashlib.sha256(ledger_attempt.patch_diff.encode("utf-8")).hexdigest()
        if bytes_sha is not None and not hmac.compare_digest(attempt_sha, bytes_sha):
            reasons.append("ledger_attempt patch bytes do not match expected_patch_bytes")
        expected_patch_sha = attempt_sha

    if expected_patch_sha is not None and (
        signed_receipt.patch_sha256 is None
        or not hmac.compare_digest(signed_receipt.patch_sha256, expected_patch_sha)
    ):
        reasons.append("signed_receipt patch_sha256 does not match expected patch bytes")

    return expected_patch_sha


def _check_host_and_daemon_separation(
    *,
    session_host: str | None,
    session_node: str | None,
    witness_node: str | None,
    session_daemon: str | None,
    witness_daemon: str | None,
    require_distinct_hosts: bool,
    require_distinct_daemons: bool,
    reasons: list[str],
) -> bool:
    daemons_checked_and_ok = False
    if require_distinct_daemons:
        if session_daemon is None or witness_daemon is None:
            reasons.append("missing session_daemon_id or witness_daemon_id for separation check")
        elif session_daemon.lower() == witness_daemon.lower():
            reasons.append("witness_daemon_id must differ from session_daemon_id")
        else:
            daemons_checked_and_ok = True

    hosts_checked_and_ok = False
    if require_distinct_hosts:
        if witness_node is None or (session_host is None and session_node is None):
            reasons.append("missing session_node or witness_node for host separation check")
        else:
            witness_slug = _node_slug(witness_node)
            host_ok = True
            if session_host is not None and (
                is_same_host(session_host, witness_node) or witness_slug == _node_slug(session_host)
            ):
                reasons.append("witness_node must be on a distinct host from session_host")
                host_ok = False
            if session_node is not None and (
                is_same_host(session_node, witness_node)
                or witness_slug == session_node
                or witness_slug == _node_slug(session_node)
            ):
                reasons.append("witness_node must be on a distinct host from session_node")
                host_ok = False
            # Only claim distinct_hosts_verified when raw session_host was supplied;
            # slug-only session_node comparison still enforces fail-closed rejection above
            # without overstating verification from a lossy slug.
            hosts_checked_and_ok = host_ok and session_host is not None

    return hosts_checked_and_ok and daemons_checked_and_ok


def _check_anti_vacuity_payload(
    av_map: Mapping[str, object] | None,
    verdict: Verdict,
    reasons: list[str],
) -> bool:
    if av_map is None:
        reasons.append("score_payload missing anti_vacuity audit object")
        return False
    if av_map.get("checked") is not True:
        reasons.append("anti_vacuity.checked must be True")
        return False
    if verdict is Verdict.REJECTED_VACUOUS:
        if av_map.get("state") != "rejected_vacuous" or av_map.get("vacuous") is not True:
            reasons.append(
                "rejected_vacuous requires anti_vacuity state=rejected_vacuous and vacuous=True"
            )
            return False
        return True
    if (
        av_map.get("state") != "ok"
        or av_map.get("ok") is not True
        or av_map.get("gate_ok") is not True
        or av_map.get("vacuous") is True
        or av_map.get("patch_guard_rejected") is True
    ):
        reasons.append("anti_vacuity audit did not succeed")
        return False
    return True
