"""Provider-agnostic model adapter protocol and built-in implementations.

Supports:
- Any OpenAI-compatible HTTP endpoint (local vLLM/SGLang or hosted APIs) via stdlib urllib.
- External BYO-subscription CLI agents via stdin/stdout JSON subprocess protocol.
- Deterministic scripted proposals for CI and unit testing.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import selectors
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast, runtime_checkable

from pydantic import ValidationError

from swarmlab.contracts import BoardTask, ModelInfo, ProblemSpec, ToolStep
from swarmlab.core.adapter_subreaper import resolve_supervisor_status
from swarmlab.harness.scrub import scrub_text

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous research engineer participating in a verified benchmark. "
    "Respond ONLY with a JSON object containing two keys: "
    '"hypothesis" (concise non-empty explanation of the change) and '
    '"patch_diff" (unified git diff applying cleanly to base_sha).'
)

# The whole response must be exactly one fenced JSON block (no surrounding prose).
_FENCED_JSON_RE = re.compile(r"```(?:json)?[ \t]*\n?(\{[\s\S]*\})\s*```", re.IGNORECASE)

# Credential-bearing headers may only be set from the api_key_env contract.
_RESERVED_AUTH_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "cookie",
    }
)

_MAX_DIAGNOSTIC_CHARS = 300


def _safe_diagnostic(text: str, limit: int = _MAX_DIAGNOSTIC_CHARS) -> str:
    """Scrub secrets from untrusted diagnostic text and bound its length."""
    scrubbed, _ = scrub_text(text)
    collapsed = " ".join(scrubbed.split())
    if len(collapsed) > limit:
        return collapsed[:limit] + "...[truncated]"
    return collapsed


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
    if stripped.startswith("```"):
        fence_match = _FENCED_JSON_RE.fullmatch(stripped)
        if fence_match is None:
            raise ModelAdapterError("Model response must be a single fenced JSON object")
        candidate = fence_match.group(1)

    try:
        parsed: object = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ModelAdapterError(
            f"Model response is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from None

    if not isinstance(parsed, dict):
        raise ModelAdapterError("Model response JSON must be an object")
    return cast(dict[str, object], parsed)


def parse_proposal_json(raw_text: str) -> tuple[str, str]:
    """Parse ``{hypothesis, patch_diff}`` from raw JSON or fenced JSON output."""
    return _proposal_fields(_extract_json_object(raw_text))


def _proposal_fields(payload: dict[str, object]) -> tuple[str, str]:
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
        headers_in = dict(extra_headers) if extra_headers is not None else {}
        for header_name in headers_in:
            if header_name.strip().lower() in _RESERVED_AUTH_HEADERS:
                raise ValueError(
                    f"extra_headers may not set reserved credential header {header_name!r}; "
                    "supply credentials via api_key_env"
                )
        self._extra_headers = headers_in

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
            raw_bytes = _open_url(request, self._timeout_seconds)
        except urllib.error.HTTPError as exc:
            raise ModelAdapterError(
                f"Chat completions endpoint returned HTTP {exc.code}: "
                f"{_safe_diagnostic(str(exc.reason))}"
            ) from None
        except urllib.error.URLError as exc:
            raise ModelAdapterError(
                f"Failed to reach chat completions endpoint: {_safe_diagnostic(str(exc.reason))}"
            ) from None
        except TimeoutError as exc:
            raise ModelAdapterError(
                f"Chat completions request timed out after {self._timeout_seconds}s"
            ) from exc
        duration_ms = max(0, int((time.monotonic() - started) * 1000))

        try:
            response_json: object = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ModelAdapterError("Endpoint returned invalid JSON response") from None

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


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is None:
        port = {"http": 80, "https": 443}.get(scheme)
    return scheme, (parts.hostname or "").lower(), port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse cross-origin redirects so credentials never leave the configured origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        if _origin(newurl) != _origin(req.full_url):
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                "Refusing cross-origin redirect",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(request: urllib.request.Request, timeout: float) -> bytes:
    """POST via an opener that refuses cross-origin redirects."""
    opener = urllib.request.build_opener(_SameOriginRedirectHandler())
    with opener.open(request, timeout=timeout) as response:
        body: bytes = response.read()
    return body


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
        returncode, stdout_text, stderr_text = _run_in_process_group(
            self._command,
            stdin_text,
            timeout_seconds=self._timeout_seconds,
            cwd=self._cwd,
            env=self._env,
        )
        duration_ms = max(0, int((time.monotonic() - started) * 1000))

        if returncode != 0:
            raise ModelAdapterError(
                f"External command exited with code {returncode}: {_safe_diagnostic(stderr_text)}"
            )

        payload = _extract_json_object(stdout_text)
        hypothesis, patch_diff = _proposal_fields(payload)
        steps = _parse_optional_steps(payload, self._command[0], returncode, duration_ms)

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
        for index, item in enumerate(cast(list[object], raw_steps)):
            try:
                parsed_steps.append(ToolStep.model_validate(item))
            except ValidationError as exc:
                # Report only field locations and error types, never input values.
                problems = "; ".join(
                    f"{'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['type']}"
                    for err in exc.errors(include_input=False, include_url=False)
                )
                raise ModelAdapterError(
                    f"Invalid step {index} in external command output: {_safe_diagnostic(problems)}"
                ) from None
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


_SUBREAPER_SCRIPT = Path(__file__).with_name("_subreaper.py")
# The supervisor needs at most ~2s of TERM grace plus its bounded reap loop.
_SUPERVISOR_STOP_SECONDS = 15.0


def _close_proc_pipes(proc: subprocess.Popen[str]) -> None:
    """Close any still-open subprocess stdio pipes without raising."""
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None and not stream.closed:
            with contextlib.suppress(OSError):
                stream.close()


def _stop_supervisor(proc: subprocess.Popen[str]) -> None:
    """The cancel writer is already closed, even if SIGTERM was inherited ignored.

    Don't send SIGTERM during interpreter bootstrap: its default disposition
    could kill the supervisor before it can report the pre-launch stop. Drain
    raw bytes so handler writes and interpreter flushes retain the child status.
    """
    deadline = time.monotonic() + _SUPERVISOR_STOP_SECONDS
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        with selectors.PollSelector() as outputs:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    outputs.register(stream, selectors.EVENT_READ)
            while proc.returncode is None:
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if not outputs.get_map():
                        proc.wait(timeout=remaining)
                        break
                    for key, _ in outputs.select(min(0.05, remaining)):
                        if not os.read(key.fd, 65536):
                            outputs.unregister(key.fd)
                    proc.poll()
                except KeyboardInterrupt:
                    continue
                except subprocess.TimeoutExpired:
                    break
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)
    finally:
        _close_proc_pipes(proc)


def _read_spawn_status(fd: int) -> str:
    """Drain buffered status bytes without blocking on inherited writer fds.

    A read error is not EOF: never accept a partial status record.
    """
    chunks: list[bytes] = []
    try:
        while chunk := os.read(fd, 256):
            chunks.append(chunk)
    except BlockingIOError:
        pass
    except OSError:
        return ""
    return b"".join(chunks).decode("ascii", "replace")


def _command_returncode(spawn_status: str, supervisor_returncode: int) -> int:
    """Use explicit child evidence even when SIGCHLD auto-reaped the supervisor."""
    try:
        return resolve_supervisor_status(spawn_status, supervisor_returncode)
    except ValueError as exc:
        raise ModelAdapterError(str(exc)) from None


@contextlib.contextmanager
def _supervisor(
    command: Sequence[str],
    *,
    status_write: int,
    cwd: Path | None,
    env: Mapping[str, str] | None,
) -> Generator[subprocess.Popen[str]]:
    """Keep only the cancellation writer open while communicating."""
    cancel_read, cancel_write = os.pipe()
    try:
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(_SUBREAPER_SCRIPT),
                    "--cancel-fd",
                    str(cancel_read),
                    str(status_write),
                    *command,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                env=dict(env) if env is not None else None,
                start_new_session=True,
                pass_fds=(status_write, cancel_read),
            )
        except OSError as exc:
            raise ModelAdapterError(
                f"Failed to execute external command: {type(exc).__name__} (errno {exc.errno})"
            ) from None
        except ValueError:
            # For example an embedded NUL byte in an argument or environment entry.
            raise ModelAdapterError(
                "Failed to execute external command: ValueError (invalid argument)"
            ) from None
        finally:
            os.close(cancel_read)

        try:
            yield proc
        finally:
            # A fork without exec can keep another writer open and prevent EOF.
            if proc.returncode is None:
                with contextlib.suppress(OSError):
                    os.write(cancel_write, b"x")
    finally:
        os.close(cancel_write)


def _run_in_process_group(
    command: Sequence[str],
    stdin_text: str,
    *,
    timeout_seconds: float,
    cwd: Path | None,
    env: Mapping[str, str] | None,
) -> tuple[int, str, str]:
    """Run ``command`` under a subreaper supervisor in its own session.

    On timeout, and also on normal exit, the supervisor kills any processes still
    running under the command and reaps them before it exits (normal-exit cleanup
    of leftover background children is intentional). The strength of that guarantee
    depends on the platform, matching ``_subreaper.py``:

    * Linux: the supervisor is a child subreaper, so orphaned descendants are
      reparented to it. When this returns, no process started under ``command`` is
      left running or as a zombie, including descendants that left the command's
      process group (for example with ``setsid``). If subreaping cannot be enabled
      the command is never spawned, and if cleanup times out this raises
      ``ModelAdapterError`` instead of returning a status.
    * Other POSIX systems (weaker contract): there is no portable subreaper, so only
      the command's own process group is signalled and reaped. A descendant that
      leaves that group is reparented to init and is neither killed nor reaped.

    The returned exit status comes from the supervisor's explicit status-pipe
    record, never from the supervisor's own wait status alone, so a caller that
    ignores ``SIGCHLD`` cannot turn a failure into ``0``.
    """
    if os.name != "posix":
        return _run_direct(command, stdin_text, timeout_seconds=timeout_seconds, cwd=cwd, env=env)

    proc: subprocess.Popen[str] | None = None
    with contextlib.ExitStack() as supervisor:
        status_read, status_write = os.pipe()
        try:
            try:
                os.set_blocking(status_read, False)
                proc = supervisor.enter_context(
                    _supervisor(command, status_write=status_write, cwd=cwd, env=env)
                )
            finally:
                # No concurrent fork during communicate should inherit the status writer.
                os.close(status_write)
            stdout_text, stderr_text = proc.communicate(input=stdin_text, timeout=timeout_seconds)
            spawn_status = _read_spawn_status(status_read)
        except BaseException as exc:
            supervisor.close()
            if proc is not None:
                _stop_supervisor(proc)
                if proc.returncode is None:
                    detail = "supervisor did not exit after SIGKILL"
                else:
                    try:
                        child = resolve_supervisor_status(
                            _read_spawn_status(status_read), proc.returncode
                        )
                        detail = f"child returncode {child}"
                    except ValueError as failure:
                        detail = str(failure)
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise ModelAdapterError(
                        f"External command timed out after {timeout_seconds}s: {detail}"
                    ) from None
                exc.add_note(detail)
            raise
        finally:
            os.close(status_read)

    returncode = _command_returncode(spawn_status, proc.returncode)
    return returncode, stdout_text, stderr_text


def _run_direct(
    command: Sequence[str],
    stdin_text: str,
    *,
    timeout_seconds: float,
    cwd: Path | None,
    env: Mapping[str, str] | None,
) -> tuple[int, str, str]:
    """Non-POSIX fallback: run ``command`` directly and kill it on timeout."""
    try:
        proc = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=dict(env) if env is not None else None,
        )
    except OSError as exc:
        raise ModelAdapterError(
            f"Failed to execute external command: {type(exc).__name__} (errno {exc.errno})"
        ) from None
    try:
        stdout_text, stderr_text = proc.communicate(input=stdin_text, timeout=timeout_seconds)
    except BaseException as exc:
        try:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.communicate(timeout=5.0)
        finally:
            _close_proc_pipes(proc)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ModelAdapterError(
                f"External command timed out after {timeout_seconds}s"
            ) from None
        raise
    return proc.returncode, stdout_text, stderr_text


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
