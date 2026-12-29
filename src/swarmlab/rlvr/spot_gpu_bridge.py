"""Online GRPO sampling without retokenizing model output or importing a trainer."""

import json
import math
import statistics
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from http.client import HTTPException
from typing import IO, Any, cast

from swarmlab.contracts import Verdict
from swarmlab.rlvr.env_server import RLVREnvClient, RLVREnvError, verifiers_rollout_adapter

type Messages = Sequence[Mapping[str, object]]
type IDs = tuple[int, ...]
type TokenPolicyFn = Callable[[Messages], TokenizedTurn]


class TokenAlignmentError(ValueError):
    """The sampled sequence cannot be reconstructed exactly."""


class _ObservationEncodingError(Exception):
    """The observation callback raised before returning token IDs."""


def _ids(values: IDs) -> None:
    if type(values) is not tuple or any(type(i) is not int or i < 0 for i in values):
        raise TokenAlignmentError("invalid token IDs")


def _number(value: object) -> float:
    if type(value) in (int, float):
        try:
            result = float(cast(float, value))
            if math.isfinite(result):
                return result
        except OverflowError:
            pass
    raise TokenAlignmentError("expected finite number")


@dataclass(frozen=True)
class SamplingParams:
    """vLLM sets logprobs_mode at server startup (--logprobs-mode processed_logprobs).

    The request field is advisory. Stock servers do not echo the mode, so non-default
    sampling requires a server or shim that reports the actual launch setting in a
    top-level logprobs_mode field. Missing or wrong confirmation fails closed as policy_error.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    processed_logprobs: bool = False

    def __post_init__(self) -> None:
        if not (
            _number(self.temperature) >= 0
            and 0 < _number(self.top_p) <= 1
            and type(self.top_k) is int
            and (self.top_k == -1 or self.top_k > 0)
            and 0 <= _number(self.min_p) <= 1
            and _number(self.repetition_penalty) > 0
            and type(self.processed_logprobs) is bool
        ):
            raise ValueError("invalid sampling parameters")
        settings = (self.temperature, self.top_p, self.top_k, self.min_p, self.repetition_penalty)
        if settings != (1, 1, -1, 0, 1) and not self.processed_logprobs:
            raise ValueError("non-neutral sampling requires processed_logprobs")

    def payload(self) -> dict[str, object]:
        fields = asdict(self)
        if fields.pop("processed_logprobs"):
            fields["logprobs_mode"] = "processed_logprobs"
        return fields


def _logprob(value: object) -> float:
    result = _number(value)
    if result > 1e-8:
        raise TokenAlignmentError("positive logprob")
    return result


@dataclass(frozen=True)
class TokenizedTurn:
    message: Mapping[str, object]
    completion_token_ids: IDs
    completion_logprobs: tuple[float, ...]
    prompt_token_ids: IDs | None = None
    finish_reason: str | None = None
    sampling_params: SamplingParams | None = None

    def __post_init__(self) -> None:
        params = cast(object, self.sampling_params)
        if params is not None and not isinstance(params, SamplingParams):
            raise TypeError("sampling_params must be SamplingParams or None")
        if self.finish_reason is not None and type(self.finish_reason) is not str:
            raise TokenAlignmentError("invalid finish reason")
        _ids(self.completion_token_ids)
        if self.prompt_token_ids is not None:
            _ids(self.prompt_token_ids)
        if self.message.get("role", "assistant") != "assistant" or not self.completion_token_ids:
            raise TokenAlignmentError("expected sampled assistant turn")
        if len(self.completion_token_ids) != len(self.completion_logprobs):
            raise TokenAlignmentError("completion length mismatch")
        object.__setattr__(
            self, "completion_logprobs", tuple(map(_logprob, self.completion_logprobs))
        )


@dataclass(frozen=True)
class TokenizedTrajectory:
    """Aligned tokens with a uniform-only sampling_params summary.

    Empty or heterogeneous turns yield None. See turn_sampling_params for each turn.
    """

    task_id: str
    prompt_token_ids: IDs
    token_ids: IDs
    sampling_logprobs: tuple[float, ...]
    loss_mask: IDs
    reward: float | None = None
    trainable: bool = False
    prompt: Messages = ()
    completion: Messages = ()
    stop_reason: str = "unknown"
    sampling_params: SamplingParams | None = None
    finish_reasons: tuple[str | None, ...] = ()
    turn_sampling_params: tuple[SamplingParams | None, ...] = ()

    def __post_init__(self) -> None:
        _ids(self.token_ids)
        _ids(self.prompt_token_ids)
        _ids(self.loss_mask)
        n = len(self.prompt_token_ids)
        if self.token_ids[:n] != self.prompt_token_ids or any(self.loss_mask[:n]):
            raise TokenAlignmentError("invalid prompt prefix")
        probs = tuple(map(_logprob, self.sampling_logprobs))
        if not len(self.token_ids) == len(probs) == len(self.loss_mask):
            raise TokenAlignmentError("trajectory length mismatch")
        for mask, prob in zip(self.loss_mask, probs, strict=True):
            if mask not in (0, 1) or (not mask and prob != 0):
                raise TokenAlignmentError("invalid mask or observation logprob")
        object.__setattr__(self, "sampling_logprobs", probs)
        if self.trainable is not (self.reward is not None):
            raise TokenAlignmentError("inconsistent reward")
        if self.trainable:
            _number(self.reward)
            if not n or not any(self.loss_mask):
                raise TokenAlignmentError("missing prompt or sampled tokens")


def _delta(prefix: IDs, turn: TokenizedTurn) -> IDs:
    prompt = turn.prompt_token_ids
    if not prompt or prompt[: len(prefix)] != prefix:
        raise TokenAlignmentError("missing or drifting prompt prefix")
    return prompt[len(prefix) :]


def align_multiturn_tokens(
    turns: Sequence[TokenizedTurn], *, task_id: str = ""
) -> TokenizedTrajectory:
    """Align full prompts and sampled suffixes. No terminal observation was sampled against."""
    ids: IDs = ()
    probs: list[float] = []
    mask: list[int] = []
    for turn in turns:
        delta = _delta(ids, turn)
        size = len(delta)
        ids += delta + turn.completion_token_ids
        probs.extend([0.0] * size)
        probs.extend(turn.completion_logprobs)
        mask.extend([0] * size + [1] * len(turn.completion_token_ids))
    initial = turns[0].prompt_token_ids if turns else ()
    params = tuple(turn.sampling_params for turn in turns)
    return TokenizedTrajectory(
        task_id,
        initial or (),
        ids,
        tuple(probs),
        tuple(mask),
        sampling_params=params[0] if params and all(p == params[0] for p in params) else None,
        turn_sampling_params=params,
        finish_reasons=tuple(turn.finish_reason for turn in turns),
    )


class _PolicyResponseError(TokenAlignmentError):
    """Malformed wire response, as distinct from a drifting prompt."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _array(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise TokenAlignmentError("expected response array")
    return cast(list[Any], value)


def _parse(raw: bytes, params: SamplingParams) -> TokenizedTurn:
    try:
        data = json.loads(raw)
        json.dumps(data, allow_nan=False)
        if params.processed_logprobs and data.get("logprobs_mode") != "processed_logprobs":
            raise TokenAlignmentError("unconfirmed processed logprobs")
        (choice,) = _array(data["choices"])
        message = choice["message"]
        content = message.get("content")
        calls = message.get("tool_calls")
        if content is not None and not isinstance(content, str):
            raise TokenAlignmentError("invalid content")
        if calls is not None:
            for call in _array(calls):
                if not isinstance(call, dict):
                    raise TokenAlignmentError("invalid tool call")
        if content is None and not calls:
            raise TokenAlignmentError("missing assistant action")
        prompt = data.get("prompt_token_ids", choice.get("prompt_token_ids"))
        return TokenizedTurn(
            message,
            tuple(_array(choice.get("token_ids", choice.get("completion_token_ids")))),
            tuple(item["logprob"] for item in _array(choice["logprobs"]["content"])),
            None if prompt is None else tuple(_array(prompt)),
            choice.get("finish_reason"),
            sampling_params=params,
        )
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        raise _PolicyResponseError("invalid policy response or token alignment") from None


class VLLMPolicyClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        token: str | None = None,
        timeout_s: float = 120,
        max_response_bytes: int = 8 << 20,
        tools: Messages = (),
        sampling_params: SamplingParams = SamplingParams(),
    ) -> None:
        url = base_url.rstrip("/").removesuffix("/v1")
        if not url.startswith(("http://", "https://")) or _number(timeout_s) <= 0:
            raise ValueError("invalid URL or timeout")
        if type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise ValueError("invalid response limit")
        self.url = url + "/v1/chat/completions"
        self.model = model
        self.tools = tools
        self.sampling_params = sampling_params
        self._token = token
        self._timeout = timeout_s
        self._limit = max_response_bytes
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def __call__(self, messages: Messages) -> TokenizedTurn:
        params = self.sampling_params
        payload: dict[str, object] = {
            **params.payload(),
            "model": self.model,
            "messages": messages,
            "logprobs": True,
            "return_token_ids": True,
        }
        if self.tools:
            payload["tools"] = self.tools
        request = urllib.request.Request(self.url, json.dumps(payload, allow_nan=False).encode())
        request.add_header("Content-Type", "application/json")
        if self._token:
            request.add_header("Authorization", f"Bearer {self._token}")
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                raw = cast(IO[bytes], response).read(self._limit + 1)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RLVREnvError("policy HTTP failure", 503) from None
        except (OSError, HTTPException):
            raise RLVREnvError("policy unavailable", 503) from None
        if len(raw) > self._limit:
            raise _PolicyResponseError("oversized policy response")
        return _parse(raw, params)


def trusted_reward(score: Mapping[str, object], env_id: object) -> float | None:
    """The learning reward of this environment's own valid score, else None. Never raises.

    A null verdict stays valid: an empty diff and a refused patch have fixed rewards.
    A known env_id must be present and match. If the caller has no env_id (None),
    only an absent or null score env_id is compatible.
    """
    if (
        score.get("trainable") is not True
        or score.get("reward") is None
        or score.get("verdict") == Verdict.ERROR.value
        or score.get("env_id") != env_id
    ):
        return None
    try:
        return _number(score.get("learning_reward"))
    except TokenAlignmentError:
        return None


@dataclass
class SpotGPUGRPOBridge:
    """Templates must preserve reasoning history or supply only new observation encodings."""

    client: RLVREnvClient
    policy: TokenPolicyFn
    encode_observation: Callable[[Messages], IDs] | None = None
    train_on_truncated: bool = False

    def rollout(self, task_id: str, *, max_turns: int | None = None) -> TokenizedTrajectory:
        turns: list[TokenizedTurn] = []
        prefix: IDs = ()
        cursor = 0
        prompt_size = 0

        failure: str | None = None

        def sample(messages: Messages) -> Mapping[str, object]:
            nonlocal failure
            try:
                turn = cast(object, self.policy(messages))
            except Exception:
                # Only isolate backend failures here, never environment calls.
                failure = "policy_error"
                raise RLVREnvError(failure, 503) from None
            if not isinstance(turn, TokenizedTurn):
                failure = "policy_error"
                raise RLVREnvError(failure, 503)
            try:
                return aligned_sample(messages, turn)
            except _ObservationEncodingError:
                failure = "observation_encoding_error"
            except TokenAlignmentError:
                failure = "token_alignment_error"
            except (RLVREnvError, OSError, HTTPException, ValueError, OverflowError):
                failure = "policy_error"
            # Let the adapter preserve the aligned message history and close the env.
            raise RLVREnvError(failure, 503) from None

        def aligned_sample(messages: Messages, turn: TokenizedTurn) -> Mapping[str, object]:
            nonlocal prefix, cursor, prompt_size
            if not cursor:
                prompt_size = len(messages)
            if turn.prompt_token_ids is None and self.encode_observation is not None:
                try:
                    delta = self.encode_observation(messages[cursor:])
                except Exception:
                    raise _ObservationEncodingError from None
                # Exceptions from encode_observation become observation_encoding_error;
                # malformed IDs rejected by _ids remain token_alignment_error.
                _ids(delta)
                turn = replace(turn, prompt_token_ids=prefix + delta)
            observation = _delta(prefix, turn)
            if not observation and messages[cursor:]:
                raise TokenAlignmentError("missing observation tokens")
            prefix += observation + turn.completion_token_ids
            turns.append(turn)
            cursor = len(messages) + 1
            return dict(turn.message)

        try:
            record = verifiers_rollout_adapter(self.client, task_id, sample, max_turns=max_turns)
        except (OSError, HTTPException):
            record = {}
        score = cast(dict[str, object], record.get("info", {}))
        reward = trusted_reward(score, record.get("env_id"))
        reason = "scored" if reward is not None else "env_untrainable"
        # A score has a status name. Only a failed environment call leaves an HTTP code.
        if not record or isinstance(score.get("status"), int):
            reason = "infrastructure_error"
        if not self.train_on_truncated and any(t.finish_reason == "length" for t in turns):
            reason = "truncated"
        if any(t.finish_reason == "abort" for t in turns):
            reason = "aborted"  # Incomplete whatever the length policy says.
        reason = failure or reason
        trainable = reason == "scored"
        completion = cast(Messages, record.get("completion", ()))
        return replace(
            align_multiturn_tokens(turns, task_id=task_id),
            prompt=cast(Messages, record.get("prompt", ())),
            completion=completion[: max(0, cursor - prompt_size)] if turns else (),
            trainable=trainable,
            reward=reward if trainable else None,
            stop_reason=reason,
        )


def _info(traj: TokenizedTrajectory) -> dict[str, object]:
    info: dict[str, object] = {
        "sampling_params": traj.sampling_params.payload() if traj.sampling_params else None,
        "turn_sampling_params": [p.payload() if p else None for p in traj.turn_sampling_params],
        "finish_reasons": list(traj.finish_reasons),
        "stop_reason": traj.stop_reason,
    }
    if not traj.trainable:
        info["error"] = "untrainable rollout"
    return info


def to_verifiers_record(traj: TokenizedTrajectory) -> dict[str, object]:
    n = len(traj.prompt_token_ids)
    return {
        "task_id": traj.task_id,
        "prompt": list(traj.prompt),
        "completion": list(traj.completion),
        "prompt_ids": list(traj.prompt_token_ids),
        "completion_ids": list(traj.token_ids[n:]),
        "completion_logprobs": list(traj.sampling_logprobs[n:]),
        "completion_mask": list(traj.loss_mask[n:]),
        "reward": traj.reward,
        "trainable": traj.trainable,
        "info": _info(traj),
    }


def to_skyrl_trajectory(traj: TokenizedTrajectory) -> dict[str, object]:
    return {
        "task_id": traj.task_id,
        "token_ids": list(traj.token_ids),
        "sampling_logprobs": list(traj.sampling_logprobs),
        "loss_mask": list(traj.loss_mask),
        "reward": traj.reward,
        "trainable": traj.trainable,
        "stop_reason": traj.stop_reason,
        "metadata": _info(traj),
    }


@dataclass(frozen=True)
class GRPOGroupBatch:
    trajectories: tuple[TokenizedTrajectory, ...]
    advantages: tuple[float | None, ...]


def build_grpo_group(trajectories: Sequence[TokenizedTrajectory]) -> GRPOGroupBatch:
    rows = tuple(trajectories)
    prompts = {t.prompt_token_ids for t in rows if t.prompt_token_ids}
    if len({t.task_id for t in rows}) > 1 or len(prompts) > 1:
        raise TokenAlignmentError("group mixes prompts or tasks")
    rewards = [_number(t.reward) for t in rows if t.trainable]
    scale = max(map(abs, rewards), default=0.0) or 1.0
    scaled = [r / scale for r in rewards]
    mean = statistics.mean(scaled) if scaled else 0.0
    std = statistics.pstdev(scaled) if scaled else 0.0
    values = iter((r - mean) / std if std else 0.0 for r in scaled)
    return GRPOGroupBatch(rows, tuple(next(values) if t.trainable else None for t in rows))
