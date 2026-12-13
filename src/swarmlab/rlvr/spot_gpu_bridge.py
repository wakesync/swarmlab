"""Online GRPO sampling without retokenizing model output or importing a trainer."""

import json
import math
import statistics
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from http.client import HTTPException
from typing import IO, Any, cast

from swarmlab.rlvr.env_server import RLVREnvClient, RLVREnvError, verifiers_rollout_adapter

type Messages = Sequence[Mapping[str, object]]
type IDs = tuple[int, ...]
type TokenPolicyFn = Callable[[Messages], TokenizedTurn]


class TokenAlignmentError(ValueError):
    """The sampled sequence cannot be reconstructed exactly."""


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
class TokenizedTurn:
    message: Mapping[str, object]
    completion_token_ids: IDs
    completion_logprobs: tuple[float, ...]
    prompt_token_ids: IDs | None = None

    def __post_init__(self) -> None:
        _ids(self.completion_token_ids)
        if self.prompt_token_ids is not None:
            _ids(self.prompt_token_ids)
        if self.message.get("role", "assistant") != "assistant" or not self.completion_token_ids:
            raise TokenAlignmentError("expected sampled assistant turn")
        if len(self.completion_token_ids) != len(self.completion_logprobs):
            raise TokenAlignmentError("completion length mismatch")
        object.__setattr__(
            self, "completion_logprobs", tuple(map(_number, self.completion_logprobs))
        )


@dataclass(frozen=True)
class TokenizedTrajectory:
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

    def __post_init__(self) -> None:
        _ids(self.token_ids)
        _ids(self.prompt_token_ids)
        _ids(self.loss_mask)
        n = len(self.prompt_token_ids)
        if self.token_ids[:n] != self.prompt_token_ids or any(self.loss_mask[:n]):
            raise TokenAlignmentError("invalid prompt prefix")
        probs = tuple(map(_number, self.sampling_logprobs))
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
    return TokenizedTrajectory(task_id, initial or (), ids, tuple(probs), tuple(mask))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _array(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise TokenAlignmentError("expected response array")
    return cast(list[Any], value)


def _parse(raw: bytes) -> TokenizedTurn:
    try:
        data = json.loads(raw)
        json.dumps(data, allow_nan=False)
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
        )
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        raise TokenAlignmentError("invalid policy response or token alignment") from None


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
    ) -> None:
        url = base_url.rstrip("/").removesuffix("/v1")
        if not url.startswith(("http://", "https://")) or _number(timeout_s) <= 0:
            raise ValueError("invalid URL or timeout")
        if type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise ValueError("invalid response limit")
        self.url = url + "/v1/chat/completions"
        self.model = model
        self.tools = tools
        self._token = token
        self._timeout = timeout_s
        self._limit = max_response_bytes
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def __call__(self, messages: Messages) -> TokenizedTurn:
        payload: dict[str, object] = {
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
            raise RLVREnvError("policy HTTP failure", exc.code) from None
        except (OSError, HTTPException):
            raise RLVREnvError("policy unavailable", 503) from None
        if len(raw) > self._limit:
            raise TokenAlignmentError("oversized policy response")
        return _parse(raw)


@dataclass
class SpotGPUGRPOBridge:
    """Encode only new observation messages (including template boundaries) for local policies."""

    client: RLVREnvClient
    policy: TokenPolicyFn
    encode_observation: Callable[[Messages], IDs] | None = None

    def rollout(self, task_id: str, *, max_turns: int | None = None) -> TokenizedTrajectory:
        turns: list[TokenizedTurn] = []
        prefix: IDs = ()
        cursor = 0
        prompt_size = 0

        def sample(messages: Messages) -> Mapping[str, object]:
            nonlocal prefix, cursor, prompt_size
            if not cursor:
                prompt_size = len(messages)
            turn = self.policy(messages)
            if turn.prompt_token_ids is None and self.encode_observation is not None:
                delta = self.encode_observation(messages[cursor:])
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
        reward = score.get("learning_reward")
        valid = score.get("trainable") is True and score.get("reward") is not None
        trainable = valid and reward is not None
        return replace(
            align_multiturn_tokens(turns, task_id=task_id),
            prompt=cast(Messages, record.get("prompt", ())),
            completion=cast(Messages, record.get("completion", ()))[: cursor - prompt_size],
            trainable=trainable,
            reward=_number(reward) if trainable else None,
            stop_reason="scored" if trainable else "infrastructure_error",
        )


def _info(traj: TokenizedTrajectory) -> dict[str, object]:
    return {} if traj.trainable else {"error": "untrainable rollout"}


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
    if len({(t.task_id, t.prompt_token_ids) for t in rows if t.trainable}) > 1:
        raise TokenAlignmentError("group mixes prompts or tasks")
    rewards = [_number(t.reward) for t in rows if t.trainable]
    scale = max(map(abs, rewards), default=0.0) or 1.0
    scaled = [r / scale for r in rewards]
    mean = statistics.mean(scaled) if scaled else 0.0
    std = statistics.pstdev(scaled) if scaled else 0.0
    values = iter((r - mean) / std if std else 0.0 for r in scaled)
    return GRPOGroupBatch(rows, tuple(next(values) if t.trainable else None for t in rows))
