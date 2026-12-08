"""Provider-agnostic model adapter protocol and built-in implementations.

Supports:
- Any OpenAI-compatible HTTP endpoint (local vLLM/SGLang or hosted APIs) via stdlib urllib.
- External BYO-subscription CLI agents via stdin/stdout JSON subprocess protocol.
- Deterministic scripted proposals for CI and unit testing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

from swarmlab.contracts import BoardTask, ModelInfo, ProblemSpec, ToolStep

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous research engineer participating in a verified benchmark. "
    "Respond ONLY with a JSON object containing two keys: "
    '"hypothesis" (concise non-empty explanation of the change) and '
    '"patch_diff" (unified git diff applying cleanly to base_sha).'
)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)


class ModelAdapterError(RuntimeError):
    """Raised when a model adapter fails to produce a valid proposal."""


@dataclass(frozen=True)
class ModelProposal:
    """Immutable candidate proposal returned by any ModelAdapter."""

    hypothesis: str
    patch_diff: str
    steps: tuple[ToolStep, ...]
    prompt_text: str
    model: ModelInfo


@runtime_checkable
class ModelAdapter(Protocol):
    """Provider-agnostic interface for generating candidate research attempts."""

    @property
    def model_info(self) -> ModelInfo: ...

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: BoardTask | None = None,
    ) -> ModelProposal: ...


def build_research_prompt(
    problem: ProblemSpec,
    frontier_context: str,
    task: BoardTask | None = None,
) -> str:
    """Build a deterministic research prompt from problem spec, frontier, and optional task."""
    lines: list[str] = [
        f"Problem: {problem.problem_id} ({problem.title})",
        f"Description: {problem.description}",
        f"Base SHA: {problem.base_sha}",
        f"Metric: {problem.verifier.metric_key} ({problem.verifier.direction.value})",
    ]
    if problem.baseline_metric is not None:
        lines.append(f"Baseline Metric: {problem.baseline_metric}")
    if problem.allowed_paths:
        lines.append(f"Allowed Paths: {', '.join(problem.allowed_paths)}")
    if problem.frozen_paths:
        lines.append(f"Frozen Paths (DO NOT MODIFY): {', '.join(problem.frozen_paths)}")
    if task is not None:
        lines.append(f"Task: {task.task_id} ({task.title})")
        lines.append(f"Task Description: {task.description}")
    lines.append("Frontier Context:")
    lines.append(frontier_context.strip() or "(none)")
    lines.append('Return strict JSON: {"hypothesis": "...", "patch_diff": "..."}')
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> dict[str, object]:
    stripped = raw_text.strip()
    if not stripped:
        raise ModelAdapterError("Model returned an empty response")

    candidate = stripped
    fence_match = _FENCED_JSON_RE.search(stripped)
    if fence_match is not None:
        candidate = fence_match.group(1)

    try:
        parsed: object = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ModelAdapterError(f"Model response is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ModelAdapterError("Model response JSON must be an object")
    return cast(dict[str, object], parsed)


def parse_proposal_json(raw_text: str) -> tuple[str, str]:
    """Parse ``{hypothesis, patch_diff}`` from raw JSON or fenced JSON output."""
    payload = _extract_json_object(raw_text)
    hypothesis = payload.get("hypothesis")
    patch_diff = payload.get("patch_diff")

    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ModelAdapterError('Model response JSON must contain non-empty string "hypothesis"')
    if not isinstance(patch_diff, str):
        raise ModelAdapterError('Model response JSON must contain string "patch_diff"')

    return hypothesis.strip(), patch_diff


def _resolve_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must be non-empty")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


class OpenAICompatibleAdapter:
    """Stdlib urllib client for any OpenAI-compatible /v1/chat/completions endpoint.

    Works identically with local vLLM/SGLang inference nodes and hosted APIs.
    Reads optional API credentials strictly from an environment variable name.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        *,
        family: str = "openai-compatible",
        inference_mode: Literal["api", "local_gpu", "external_cli", "human", "unknown"] = "api",
        api_key_env: str | None = None,
        timeout_seconds: float = 120.0,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._endpoint_url = _resolve_completions_url(base_url)
        self._model_info = ModelInfo(
            family=family,
            model_name=model_name,
            inference_mode=inference_mode,
        )
        self._api_key_env = api_key_env
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt
        self._extra_headers = dict(extra_headers) if extra_headers is not None else {}

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    @property
    def endpoint_url(self) -> str:
        return self._endpoint_url

    def build_request_payload(self, prompt_text: str) -> dict[str, object]:
        """Build the OpenAI-compatible chat completions request body."""
        payload: dict[str, object] = {
            "model": self._model_info.model_name,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": prompt_text},
            ],
            "response_format": {"type": "json_object"},
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        return payload

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._extra_headers)
        if self._api_key_env:
            token = os.environ.get(self._api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: BoardTask | None = None,
    ) -> ModelProposal:
        prompt_text = build_research_prompt(problem, frontier_context, task)
        body = json.dumps(self.build_request_payload(prompt_text)).encode("utf-8")
        request = urllib.request.Request(
            self._endpoint_url,
            data=body,
            headers=self._build_headers(),
            method="POST",
        )

        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                raw_bytes: bytes = response.read()
        except urllib.error.HTTPError as exc:
            raise ModelAdapterError(
                f"Chat completions endpoint returned HTTP {exc.code}: {exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ModelAdapterError(
                f"Failed to reach chat completions endpoint: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise ModelAdapterError(
                f"Chat completions request timed out after {self._timeout_seconds}s"
            ) from exc
        duration_ms = max(0, int((time.monotonic() - started) * 1000))

        try:
            response_json: object = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelAdapterError(f"Endpoint returned invalid JSON response: {exc}") from exc

        content = _extract_chat_content(response_json)
        hypothesis, patch_diff = parse_proposal_json(content)

        step = ToolStep(
            step_index=0,
            tool_name="openai_chat_completions",
            input_summary=f"model={self._model_info.model_name}",
            output_summary=f"hypothesis_chars={len(hypothesis)}, patch_chars={len(patch_diff)}",
            exit_code=0,
            duration_ms=duration_ms,
        )
        return ModelProposal(
            hypothesis=hypothesis,
            patch_diff=patch_diff,
            steps=(step,),
            prompt_text=prompt_text,
            model=self._model_info,
        )


def _extract_chat_content(response_json: object) -> str:
    if not isinstance(response_json, dict):
        raise ModelAdapterError("Chat completions response must be a JSON object")
    response_map = cast(dict[str, object], response_json)
    choices = response_map.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelAdapterError('Chat completions response missing non-empty "choices" list')
    choices_list = cast(list[object], choices)
    first_choice = choices_list[0]
    if not isinstance(first_choice, dict):
        raise ModelAdapterError("Chat completions first choice must be a JSON object")
    first_choice_map = cast(dict[str, object], first_choice)
    message = first_choice_map.get("message")
    if not isinstance(message, dict):
        raise ModelAdapterError('Chat completions choice missing "message" object')
    message_map = cast(dict[str, object], message)
    content = message_map.get("content")
    if not isinstance(content, str):
        raise ModelAdapterError('Chat completions message missing string "content"')
    return content


class ExternalCommandAdapter:
    """Adapter for BYO-subscription CLI agents communicating over stdin/stdout JSON."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        model_info: ModelInfo | None = None,
        model_name: str | None = None,
        family: str = "external-cli",
        timeout_seconds: float = 300.0,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        cmd_tuple = tuple(command)
        if not cmd_tuple:
            raise ValueError("command must contain at least one executable argument")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._command = cmd_tuple
        self._timeout_seconds = timeout_seconds
        self._cwd = cwd
        self._env = dict(env) if env is not None else None
        if model_info is not None:
            self._model_info = model_info
        else:
            inferred_name = model_name or Path(cmd_tuple[0]).name
            self._model_info = ModelInfo(
                family=family,
                model_name=inferred_name,
                inference_mode="external_cli",
            )

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: BoardTask | None = None,
    ) -> ModelProposal:
        prompt_text = build_research_prompt(problem, frontier_context, task)
        stdin_payload = {
            "problem": problem.model_dump(mode="json"),
            "frontier_context": frontier_context,
            "task": task.model_dump(mode="json") if task is not None else None,
            "prompt_text": prompt_text,
        }
        stdin_text = json.dumps(stdin_payload)

        started = time.monotonic()
        try:
            proc = subprocess.run(
                list(self._command),
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                cwd=self._cwd,
                env=self._env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ModelAdapterError(
                f"External command timed out after {self._timeout_seconds}s"
            ) from exc
        except OSError as exc:
            raise ModelAdapterError(f"Failed to execute external command: {exc}") from exc
        duration_ms = max(0, int((time.monotonic() - started) * 1000))

        if proc.returncode != 0:
            stderr_preview = proc.stderr.strip()[:400]
            raise ModelAdapterError(
                f"External command exited with code {proc.returncode}: {stderr_preview}"
            )

        payload = _extract_json_object(proc.stdout)
        hypothesis, patch_diff = parse_proposal_json(proc.stdout)
        steps = _parse_optional_steps(payload, self._command[0], proc.returncode, duration_ms)

        return ModelProposal(
            hypothesis=hypothesis,
            patch_diff=patch_diff,
            steps=steps,
            prompt_text=prompt_text,
            model=self._model_info,
        )


def _parse_optional_steps(
    payload: dict[str, object],
    executable: str,
    returncode: int,
    duration_ms: int,
) -> tuple[ToolStep, ...]:
    raw_steps = payload.get("steps")
    if raw_steps is not None:
        if not isinstance(raw_steps, list):
            raise ModelAdapterError('Optional "steps" field must be a list')
        parsed_steps: list[ToolStep] = []
        for item in cast(list[object], raw_steps):
            try:
                parsed_steps.append(ToolStep.model_validate(item))
            except Exception as exc:
                raise ModelAdapterError(f"Invalid step in external command output: {exc}") from exc
        return tuple(parsed_steps)

    return (
        ToolStep(
            step_index=0,
            tool_name="external_cli",
            input_summary=f"command={Path(executable).name}",
            output_summary="proposal_generated",
            exit_code=returncode,
            duration_ms=duration_ms,
        ),
    )


class ScriptedAdapter:
    """Deterministic FIFO queue of ModelProposal objects for repeatable tests."""

    def __init__(
        self,
        proposals: Sequence[ModelProposal],
        *,
        model_info: ModelInfo | None = None,
    ) -> None:
        self._queue: deque[ModelProposal] = deque(proposals)
        if model_info is not None:
            self._model_info = model_info
        elif proposals:
            self._model_info = proposals[0].model
        else:
            self._model_info = ModelInfo(
                family="scripted",
                model_name="scripted-mock",
                inference_mode="unknown",
            )
        self._calls: list[tuple[str, str, str | None]] = []

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    @property
    def remaining(self) -> int:
        return len(self._queue)

    @property
    def calls(self) -> tuple[tuple[str, str, str | None], ...]:
        """Recorded ``(problem_id, frontier_context, task_id)`` tuples for inspection."""
        return tuple(self._calls)

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: BoardTask | None = None,
    ) -> ModelProposal:
        self._calls.append((problem.problem_id, frontier_context, task.task_id if task else None))
        if not self._queue:
            raise ModelAdapterError("ScriptedAdapter proposal queue is exhausted")
        return self._queue.popleft()
