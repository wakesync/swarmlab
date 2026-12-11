"""Live multi-turn agent operating inside a remote Firecracker microVM session.

This module drives real interactive rollouts against the cluster worker daemon
HTTP/JSON contract (``/v1/health``, ``/v1/sessions``, ``/v1/sessions/{id}/exec``,
``/v1/sessions/{id}/diff``, ``/v1/verify``) using only the standard library:

- :class:`RemoteWorkerClient` speaks the worker daemon contract with bounded
  reads, timeouts, refused redirects, ignored environment proxies, and an
  optional ``X-Swarmlab-Worker-Token`` header.
- :class:`OpenAICompatibleLLMClient` speaks ``/v1/chat/completions`` to any
  OpenAI-compatible endpoint (OpenRouter, OpenAI, a pooled proxy, or the local
  inference gateway), records exact ``usage`` tokens and cost, and enforces a
  hard USD budget through :class:`BudgetMeter` reservations.
- :class:`MicroVMToolbox` executes ``bash``, ``read_file``, ``write_file``,
  ``search``, and ``finish`` tool calls inside the session's ``/work/repo``.
- :class:`LiveMicroVMAgent` runs the bounded multi-turn loop, submits the
  session ``git diff``, runs the injected :class:`SubmissionGate` (patch guard
  plus anti-vacuity static checks), replays the patch on an independent fresh
  microVM through ``POST /v1/verify`` (the Witness), and records the
  :class:`~swarmlab.contracts.Attempt`, :class:`~swarmlab.contracts.VerificationReceipt`,
  :class:`~swarmlab.contracts.TrajectoryRecord`, and the full scrubbed transcript
  into a SwarmLab ledger directory.

Layering: ``swarmlab.harness`` may not import ``swarmlab.sandbox``, so the patch
guard is injected through the :class:`SubmissionGate` protocol. The concrete
gate lives in :mod:`swarmlab.cluster.live_gate`. The gate is a required
constructor argument: there is no code path that skips it.

Trust model: ``security_acceptance=True`` is stamped only when the Witness run
came from the worker ``/v1/verify`` endpoint and its attestation fields report
``network_mode == "none"``, ``rootfs_read_only`` and ``guest_uid == 1000``.
Any mismatch fails closed as ``Verdict.ERROR``. ``VERIFIED_ORACLE`` additionally
requires at least one Surface C hostile command, matching the local Witness.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import shlex
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any, Literal, Protocol, cast

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    RecordNotFoundError,
    SandboxKind,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    canonical_json,
    compute_attempt_id,
    compute_frontier,
    compute_marginal_delta,
    compute_receipt_id,
    sha256_text,
)
from swarmlab.contracts.invariants import max_evidence_level
from swarmlab.harness.scrub import scrub_text
from swarmlab.harness.trajectories import build_trajectory

__all__ = [
    "DEFAULT_LOCAL_GATEWAY_URL",
    "DEFAULT_OPENROUTER_URL",
    "TOOL_NAMES",
    "AgentLimits",
    "BudgetExceededError",
    "BudgetMeter",
    "ChatClient",
    "ChatCompletion",
    "ChatToolCall",
    "DiffResult",
    "ExecResult",
    "FrontierHint",
    "GateDecision",
    "LLMClientError",
    "LLMUsage",
    "LiveMicroVMAgent",
    "LiveRunOutcome",
    "MicroVMToolbox",
    "ModelPricing",
    "OpenAICompatibleLLMClient",
    "RecordedAttempt",
    "RemoteVerifyResult",
    "RemoteWorkerClient",
    "RepoSource",
    "SessionInfo",
    "SubmissionGate",
    "ToolResult",
    "VMShape",
    "WitnessTrace",
    "WorkerError",
    "WorkerHealth",
    "build_live_attempt",
    "build_live_system_prompt",
    "build_live_task_prompt",
    "openai_tool_schemas",
    "parse_json_action",
    "record_live_attempt",
    "verify_with_remote_witness",
]

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_LOCAL_GATEWAY_URL = "http://127.0.0.1:18900/v1/chat/completions"
WORKER_TOKEN_HEADER = "X-Swarmlab-Worker-Token"
GUEST_REPO_DIR = "/work/repo"
TOOL_NAMES: tuple[str, ...] = ("bash", "read_file", "write_file", "search", "finish")

_MAX_WORKER_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_LLM_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_ERROR_BODY_BYTES = 4096
_MAX_DIAGNOSTIC_CHARS = 300
_TRUNCATION_MARKER = "\n...[truncated {n} chars]...\n"
_SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9_+./@-]+$")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_NOT_EXECUTED_DIGEST = sha256_text("swarmlab:remote-witness:not-executed:v1")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _bounded(text: str, limit: int) -> str:
    """Keep the head and tail of ``text`` within ``limit`` characters."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = _TRUNCATION_MARKER.format(n=len(text) - limit)
    room = max(0, limit - len(marker))
    head = room * 2 // 3
    tail = room - head
    return text[:head] + marker + (text[len(text) - tail :] if tail else "")


def _scrubbed(text: str, limit: int) -> str:
    cleaned, _ = scrub_text(text)
    return _bounded(cleaned, limit)


def _diagnostic(text: str, secrets: Sequence[str] = ()) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    cleaned, _ = scrub_text(text)
    cleaned = " ".join(cleaned.split())
    return cleaned[:_MAX_DIAGNOSTIC_CHARS]


def _as_dict(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a JSON object")
    return cast(dict[str, object], value)


def _get_str(obj: Mapping[str, object], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str):
        raise ValueError(f"field {key!r} must be a string")
    return value


def _get_opt_str(obj: Mapping[str, object], key: str) -> str | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"field {key!r} must be a string or null")
    return value


def _get_int(obj: Mapping[str, object], key: str) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"field {key!r} must be an integer")
    return value


def _get_float(obj: Mapping[str, object], key: str) -> float:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"field {key!r} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"field {key!r} must be finite")
    return result


def _get_bool(obj: Mapping[str, object], key: str) -> bool:
    value = obj.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"field {key!r} must be a boolean")
    return value


def _get_str_list(obj: Mapping[str, object], key: str) -> tuple[str, ...]:
    value = obj.get(key)
    if not isinstance(value, list):
        raise ValueError(f"field {key!r} must be a list")
    items = cast(list[object], value)
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"field {key!r} must contain strings")
    return tuple(cast(list[str], items))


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


def _validate_http_url(url: str, what: str) -> str:
    cleaned = url.strip()
    parts = urllib.parse.urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{what} must be an absolute http:// or https:// URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{what} must not embed credentials")
    if parts.query or parts.fragment:
        raise ValueError(f"{what} must not include a query string or fragment")
    return cleaned.rstrip("/")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect so tokens never follow a 3xx to another origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow only same-origin redirects so credentials stay on the configured origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if _origin(newurl) != _origin(req.full_url):
            raise urllib.error.HTTPError(
                req.full_url, code, "cross-origin redirect refused", headers, fp
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_bounded(response: IO[bytes], limit: int) -> bytes:
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("response exceeds size limit")
    return data


def _error_body_message(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(_MAX_ERROR_BODY_BYTES)
    except OSError:
        return ""
    finally:
        exc.close()
    try:
        parsed: object = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return raw.decode("utf-8", errors="replace")
    if isinstance(parsed, dict):
        parsed_map = cast(dict[str, object], parsed)
        error = parsed_map.get("error")
        if isinstance(error, str):
            return error
        if isinstance(error, dict):
            message = cast(dict[str, object], error).get("message")
            if isinstance(message, str):
                return message
    return ""


# ---------------------------------------------------------------------------
# Worker daemon client
# ---------------------------------------------------------------------------


class WorkerError(RuntimeError):
    """Raised when the worker daemon is unreachable or rejects a request."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class WorkerHealth:
    ok: bool
    node: str
    vcpus: int
    ram_free_mib: int
    ramdisk_free_mib: int
    active_sessions: int
    max_sessions: int
    snapshots_cached: tuple[str, ...]

    @property
    def free_slots(self) -> int:
        return max(0, self.max_sessions - self.active_sessions)


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    node: str
    guest_cid: int
    boot_ms: float
    restored_from_snapshot: bool


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float


@dataclass(frozen=True)
class DiffResult:
    diff: str
    changed_files: tuple[str, ...]
    base_sha: str | None


@dataclass(frozen=True)
class RemoteVerifyResult:
    run_id: str
    node: str
    exit_code: int
    stdout: str
    stderr: str
    vm_wall_ms: float
    total_ms: float
    timed_out: bool
    network_mode: str
    rootfs_read_only: bool
    guest_uid: int

    @property
    def isolation_attested(self) -> bool:
        return self.network_mode == "none" and self.rootfs_read_only and self.guest_uid == 1000


@dataclass(frozen=True)
class RepoSource:
    """Where a worker daemon fetches the pinned checkout from (exactly one source)."""

    repo_path: str | None = None
    repo_url: str | None = None

    def __post_init__(self) -> None:
        if (self.repo_path is None) == (self.repo_url is None):
            raise ValueError("RepoSource needs exactly one of repo_path or repo_url")

    @classmethod
    def from_problem(cls, problem: ProblemSpec) -> RepoSource:
        """``https://`` and ``http://`` repo URLs are remotes, anything else is a mirror path."""
        if problem.repo_url.startswith(("https://", "http://")):
            return cls(repo_url=problem.repo_url)
        return cls(repo_path=problem.repo_url)

    def payload(self) -> dict[str, object]:
        return {"repo_path": self.repo_path, "repo_url": self.repo_url}


@dataclass(frozen=True)
class VMShape:
    vcpus: int = 2
    mem_mib: int = 2048
    work_mib: int = 1024
    use_snapshot: bool = True
    bridge_gateway: bool = False
    vsock_port: int = 18900


class RemoteWorkerClient:
    """Stdlib client for one cluster worker daemon (``http://10.77.0.X:18910``)."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout_s: float = 30.0,
        max_response_bytes: int = _MAX_WORKER_RESPONSE_BYTES,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")
        self._base_url = _validate_http_url(base_url, "worker URL")
        self._token = token if token else None
        self._timeout_s = timeout_s
        self._max_response_bytes = max_response_bytes
        # Workers live on a private mesh: never route through environment proxies.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirectHandler()
        )

    def __repr__(self) -> str:
        return f"RemoteWorkerClient({self._base_url!r}, token={'set' if self._token else 'unset'})"

    @property
    def base_url(self) -> str:
        return self._base_url

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif method in ("POST", "DELETE"):
            data = b""
        if self._token:
            headers[WORKER_TOKEN_HEADER] = self._token
        request = urllib.request.Request(
            self._base_url + path, data=data, headers=headers, method=method
        )
        secrets = (self._token,) if self._token else ()
        try:
            with self._opener.open(request, timeout=timeout_s or self._timeout_s) as response:
                raw = _read_bounded(cast(IO[bytes], response), self._max_response_bytes)
        except urllib.error.HTTPError as exc:
            detail = _diagnostic(_error_body_message(exc), secrets)
            raise WorkerError(
                f"worker {method} {path.split('?', 1)[0]} returned HTTP {exc.code}"
                + (f": {detail}" if detail else ""),
                status=exc.code,
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise WorkerError(f"worker unreachable: {type(exc).__name__}") from None
        except ValueError as exc:
            raise WorkerError(f"worker response rejected: {_diagnostic(str(exc))}") from None
        try:
            return _as_dict(json.loads(raw.decode("utf-8")), "worker response")
        except (UnicodeDecodeError, ValueError):
            raise WorkerError("worker returned invalid JSON") from None

    @staticmethod
    def _parse[T](build: Callable[[], T]) -> T:
        try:
            return build()
        except ValueError as exc:
            raise WorkerError(f"worker response violates contract: {exc}") from None

    def health(self) -> WorkerHealth:
        obj = self._request("GET", "/v1/health")
        return self._parse(
            lambda: WorkerHealth(
                ok=_get_bool(obj, "ok"),
                node=_get_str(obj, "node"),
                vcpus=_get_int(obj, "vcpus"),
                ram_free_mib=_get_int(obj, "ram_free_mib"),
                ramdisk_free_mib=_get_int(obj, "ramdisk_free_mib"),
                active_sessions=_get_int(obj, "active_sessions"),
                max_sessions=_get_int(obj, "max_sessions"),
                snapshots_cached=_get_str_list(obj, "snapshots_cached"),
            )
        )

    def create_session(
        self,
        source: RepoSource | None,
        base_sha: str | None,
        shape: VMShape | None = None,
    ) -> SessionInfo:
        shape = shape or VMShape()
        payload: dict[str, object] = {
            "repo_path": source.repo_path if source else None,
            "repo_url": source.repo_url if source else None,
            "base_sha": base_sha,
            "vcpus": shape.vcpus,
            "mem_mib": shape.mem_mib,
            "work_mib": shape.work_mib,
            "use_snapshot": shape.use_snapshot,
            "bridge_gateway": shape.bridge_gateway,
            "vsock_port": shape.vsock_port,
        }
        obj = self._request("POST", "/v1/sessions", payload, timeout_s=self._timeout_s + 180)
        return self._parse(
            lambda: SessionInfo(
                session_id=_get_str(obj, "session_id"),
                node=_get_str(obj, "node"),
                guest_cid=_get_int(obj, "guest_cid"),
                boot_ms=_get_float(obj, "boot_ms"),
                restored_from_snapshot=_get_bool(obj, "restored_from_snapshot"),
            )
        )

    @staticmethod
    def _session_path(session_id: str, suffix: str = "") -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
            raise WorkerError("invalid session id")
        return f"/v1/sessions/{session_id}{suffix}"

    def exec(
        self, session_id: str, cmd: str, *, cwd: str = GUEST_REPO_DIR, timeout_s: int = 120
    ) -> ExecResult:
        obj = self._request(
            "POST",
            self._session_path(session_id, "/exec"),
            {"cmd": cmd, "cwd": cwd, "timeout_s": timeout_s},
            timeout_s=timeout_s + 15,
        )
        return self._parse(
            lambda: ExecResult(
                exit_code=_get_int(obj, "exit_code"),
                stdout=_get_str(obj, "stdout"),
                stderr=_get_str(obj, "stderr"),
                elapsed_ms=_get_float(obj, "elapsed_ms"),
            )
        )

    def diff(self, session_id: str) -> DiffResult:
        obj = self._request(
            "POST", self._session_path(session_id, "/diff"), {}, timeout_s=self._timeout_s + 60
        )
        return self._parse(
            lambda: DiffResult(
                diff=_get_str(obj, "diff"),
                changed_files=_get_str_list(obj, "changed_files"),
                base_sha=_get_opt_str(obj, "base_sha"),
            )
        )

    def delete_session(self, session_id: str) -> bool:
        obj = self._request("DELETE", self._session_path(session_id))
        return obj.get("ok") is True

    def verify(
        self,
        source: RepoSource | None,
        base_sha: str | None,
        patch: str,
        verify_cmd: str,
        *,
        timeout_s: int,
        vcpus: int = 2,
        mem_mib: int = 2048,
    ) -> RemoteVerifyResult:
        payload: dict[str, object] = {
            "repo_path": source.repo_path if source else None,
            "repo_url": source.repo_url if source else None,
            "base_sha": base_sha,
            "patch": patch,
            "verify_cmd": verify_cmd,
            "timeout_s": timeout_s,
            "vcpus": vcpus,
            "mem_mib": mem_mib,
        }
        obj = self._request("POST", "/v1/verify", payload, timeout_s=timeout_s + 240)
        return self._parse(
            lambda: RemoteVerifyResult(
                run_id=_get_str(obj, "run_id"),
                node=_get_str(obj, "node"),
                exit_code=_get_int(obj, "exit_code"),
                stdout=_get_str(obj, "stdout"),
                stderr=_get_str(obj, "stderr"),
                vm_wall_ms=_get_float(obj, "vm_wall_ms"),
                total_ms=_get_float(obj, "total_ms"),
                timed_out=_get_bool(obj, "timed_out"),
                network_mode=_get_str(obj, "network_mode"),
                rootfs_read_only=_get_bool(obj, "rootfs_read_only"),
                guest_uid=_get_int(obj, "guest_uid"),
            )
        )


# ---------------------------------------------------------------------------
# Budget accounting
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Raised when a call cannot be reserved within the remaining USD budget."""


class BudgetMeter:
    """Thread-safe hard USD cap with reservations and an optional parent meter.

    :meth:`reserve` admits a call only if its worst-case cost fits under this
    meter and every ancestor. :meth:`settle` replaces the reservation with the
    actual cost. ``spent`` never exceeds the cap by more than the gap between
    one call's reservation and its provider-reported cost.
    """

    def __init__(self, cap_usd: float, *, parent: BudgetMeter | None = None) -> None:
        if not math.isfinite(cap_usd) or cap_usd < 0:
            raise ValueError("cap_usd must be a finite non-negative number")
        self._cap = float(cap_usd)
        self._parent = parent
        self._spent = 0.0
        self._reserved = 0.0
        self._lock = threading.Lock()

    @property
    def cap_usd(self) -> float:
        return self._cap

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(0.0, self._cap - self._spent - self._reserved)

    @property
    def exhausted(self) -> bool:
        with self._lock:
            own = self._spent >= self._cap
        return own or (self._parent is not None and self._parent.exhausted)

    def reserve(self, amount_usd: float) -> bool:
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("reservation must be finite and non-negative")
        with self._lock:
            if self._spent + self._reserved + amount_usd > self._cap:
                return False
            self._reserved += amount_usd
        if self._parent is not None and not self._parent.reserve(amount_usd):
            with self._lock:
                self._reserved -= amount_usd
            return False
        return True

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        if not math.isfinite(actual_usd) or actual_usd < 0:
            actual_usd = reserved_usd
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved_usd)
            self._spent += actual_usd
        if self._parent is not None:
            self._parent.settle(reserved_usd, actual_usd)


# ---------------------------------------------------------------------------
# OpenAI-compatible chat client
# ---------------------------------------------------------------------------


class LLMClientError(RuntimeError):
    """Raised on inference transport or protocol failures (never contains secrets)."""


@dataclass(frozen=True)
class ModelPricing:
    """Deterministic fallback price per one million tokens, in USD."""

    prompt_usd_per_mtok: float = 3.0
    completion_usd_per_mtok: float = 15.0

    def __post_init__(self) -> None:
        for value in (self.prompt_usd_per_mtok, self.completion_usd_per_mtok):
            if not math.isfinite(value) or value < 0:
                raise ValueError("pricing must be finite and non-negative")

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.prompt_usd_per_mtok
            + completion_tokens * self.completion_usd_per_mtok
        ) / 1_000_000


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cost_source: Literal["provider", "pricing"]


@dataclass(frozen=True)
class ChatToolCall:
    call_id: str
    name: str
    arguments: dict[str, object]
    raw_arguments: str


@dataclass(frozen=True)
class ChatCompletion:
    content: str | None
    tool_calls: tuple[ChatToolCall, ...]
    usage: LLMUsage
    finish_reason: str | None
    latency_ms: int
    model: str


class ChatClient(Protocol):
    """Anything that can produce one chat completion under a budget."""

    @property
    def model_info(self) -> ModelInfo: ...

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion: ...


def _resolve_completions_url(base_url: str) -> str:
    cleaned = _validate_http_url(base_url, "LLM base URL")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return cleaned + "/chat/completions"
    return cleaned + "/v1/chat/completions"


def _parse_tool_arguments(raw: object) -> tuple[dict[str, object], str]:
    if isinstance(raw, dict):
        args = cast(dict[str, object], raw)
        return args, json.dumps(args, sort_keys=True)
    if not isinstance(raw, str):
        return {}, ""
    text = raw.strip() or "{}"
    try:
        parsed: object = json.loads(text)
    except ValueError:
        return {"__invalid_json__": text[:2000]}, raw
    if not isinstance(parsed, dict):
        return {"__invalid_json__": text[:2000]}, raw
    return cast(dict[str, object], parsed), raw


class OpenAICompatibleLLMClient:
    """Stdlib ``/v1/chat/completions`` client with exact usage and hard budget caps.

    The API key is read from ``api_key`` or the environment variable named by
    ``api_key_env``. It is sent only as a ``Bearer`` header, never logged, and
    redacted from every error message. OpenRouter endpoints are asked to
    include ``usage.cost`` in responses; other endpoints fall back to
    :class:`ModelPricing`.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        api_key_env: str | None = None,
        pricing: ModelPricing | None = None,
        family: str = "openai-compatible",
        inference_mode: Literal["api", "local_gpu", "external_cli", "human", "unknown"] = "api",
        timeout_s: float = 180.0,
        max_tokens: int = 4096,
        temperature: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        max_response_bytes: int = _MAX_LLM_RESPONSE_BYTES,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be non-empty")
        if timeout_s <= 0 or max_tokens <= 0 or max_response_bytes <= 0:
            raise ValueError("timeout_s, max_tokens and max_response_bytes must be positive")
        self._url = _resolve_completions_url(base_url)
        self._model = model
        key = api_key if api_key else (os.environ.get(api_key_env, "") if api_key_env else "")
        self._api_key = key.strip() or None
        self._pricing = pricing or ModelPricing()
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._max_response_bytes = max_response_bytes
        headers = dict(extra_headers or {})
        for name in headers:
            if name.strip().lower() in {"authorization", "proxy-authorization", "x-api-key"}:
                raise ValueError("credential headers must be supplied via api_key/api_key_env")
        self._extra_headers = headers
        self._is_openrouter = urllib.parse.urlsplit(self._url).hostname in {
            "openrouter.ai",
            "www.openrouter.ai",
        }
        self._model_info = ModelInfo(family=family, model_name=model, inference_mode=inference_mode)
        self._opener = urllib.request.build_opener(_SameOriginRedirectHandler())

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleLLMClient({self._url!r}, model={self._model!r}, "
            f"api_key={'set' if self._api_key else 'unset'})"
        )

    @classmethod
    def openrouter(
        cls, model: str, *, api_key_env: str = "OPENROUTER_API_KEY", **kwargs: Any
    ) -> OpenAICompatibleLLMClient:
        return cls(DEFAULT_OPENROUTER_URL, model, api_key_env=api_key_env, **kwargs)

    @classmethod
    def local_gateway(
        cls, model: str, *, base_url: str = DEFAULT_LOCAL_GATEWAY_URL, **kwargs: Any
    ) -> OpenAICompatibleLLMClient:
        kwargs.setdefault("inference_mode", "local_gpu")
        return cls(base_url, model, **kwargs)

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    @property
    def endpoint_url(self) -> str:
        return self._url

    @property
    def pricing(self) -> ModelPricing:
        return self._pricing

    def estimate_max_cost(self, messages: Sequence[Mapping[str, object]]) -> float:
        """Conservative worst-case cost: ~3 chars per prompt token plus full ``max_tokens``."""
        chars = len(json.dumps(list(messages), default=str))
        return self._pricing.cost(chars // 3 + 64, self._max_tokens)

    def build_payload(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [dict(m) for m in messages],
            "max_tokens": self._max_tokens,
        }
        if tools:
            payload["tools"] = [dict(t) for t in tools]
            payload["tool_choice"] = "auto"
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._is_openrouter:
            payload["usage"] = {"include": True}
        return payload

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        reserved = self.estimate_max_cost(messages)
        if budget is not None and not budget.reserve(reserved):
            raise BudgetExceededError(
                f"budget exhausted: next call may cost up to ${reserved:.6f}, "
                f"remaining ${budget.remaining_usd:.6f}"
            )
        try:
            completion = self._call(messages, tools)
        except LLMClientError as exc:
            if budget is not None:
                # A timeout may still be billed upstream: charge the reservation.
                budget.settle(reserved, reserved if "timed out" in str(exc) else 0.0)
            raise
        if budget is not None:
            budget.settle(reserved, completion.usage.cost_usd)
        return completion

    def _call(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
    ) -> ChatCompletion:
        body = json.dumps(self.build_payload(messages, tools), allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        secrets = (self._api_key,) if self._api_key else ()
        started = time.monotonic()
        try:
            with self._opener.open(request, timeout=self._timeout_s) as response:
                raw = _read_bounded(cast(IO[bytes], response), self._max_response_bytes)
        except urllib.error.HTTPError as exc:
            detail = _diagnostic(_error_body_message(exc), secrets)
            raise LLMClientError(
                f"chat completions returned HTTP {exc.code}" + (f": {detail}" if detail else "")
            ) from None
        except TimeoutError:
            raise LLMClientError(f"chat completions timed out after {self._timeout_s}s") from None
        except (urllib.error.URLError, OSError) as exc:
            raise LLMClientError(f"chat completions unreachable: {type(exc).__name__}") from None
        except ValueError:
            raise LLMClientError("chat completions response exceeds size limit") from None
        latency_ms = max(0, int((time.monotonic() - started) * 1000))
        try:
            obj = _as_dict(json.loads(raw.decode("utf-8")), "chat completion")
        except (UnicodeDecodeError, ValueError):
            raise LLMClientError("chat completions returned invalid JSON") from None
        return self._parse_completion(obj, latency_ms)

    def _parse_completion(self, obj: dict[str, object], latency_ms: int) -> ChatCompletion:
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError("chat completion missing choices")
        first = cast(list[object], choices)[0]
        if not isinstance(first, dict):
            raise LLMClientError("chat completion choice must be an object")
        choice = cast(dict[str, object], first)
        message_raw = choice.get("message")
        if not isinstance(message_raw, dict):
            raise LLMClientError("chat completion choice missing message")
        message = cast(dict[str, object], message_raw)
        content = message.get("content")
        calls: list[ChatToolCall] = []
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            for index, item in enumerate(cast(list[object], raw_calls)):
                if not isinstance(item, dict):
                    continue
                call = cast(dict[str, object], item)
                function = call.get("function")
                if not isinstance(function, dict):
                    continue
                fn = cast(dict[str, object], function)
                name = fn.get("name")
                if not isinstance(name, str):
                    continue
                args, raw_args = _parse_tool_arguments(fn.get("arguments"))
                call_id = call.get("id")
                calls.append(
                    ChatToolCall(
                        call_id=call_id
                        if isinstance(call_id, str) and call_id
                        else f"call_{index}",
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                    )
                )
        usage = self._parse_usage(obj.get("usage"))
        finish_reason = choice.get("finish_reason")
        model = obj.get("model")
        return ChatCompletion(
            content=content if isinstance(content, str) else None,
            tool_calls=tuple(calls),
            usage=usage,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            latency_ms=latency_ms,
            model=model if isinstance(model, str) else self._model,
        )

    def _parse_usage(self, raw: object) -> LLMUsage:
        usage = cast(dict[str, object], raw) if isinstance(raw, dict) else {}

        def count(key: str) -> int:
            value = usage.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return 0
            return value

        prompt = count("prompt_tokens")
        completion = count("completion_tokens")
        total = count("total_tokens") or prompt + completion
        provider_cost = usage.get("cost")
        if (
            not isinstance(provider_cost, bool)
            and isinstance(provider_cost, (int, float))
            and math.isfinite(provider_cost)
            and provider_cost >= 0
        ):
            return LLMUsage(prompt, completion, total, float(provider_cost), "provider")
        return LLMUsage(
            prompt, completion, total, self._pricing.cost(prompt, completion), "pricing"
        )


# ---------------------------------------------------------------------------
# Tool protocol
# ---------------------------------------------------------------------------


def openai_tool_schemas() -> list[dict[str, object]]:
    """OpenAI ``tools`` definitions for the five microVM tools."""

    def tool(
        name: str, description: str, props: dict[str, object], required: list[str]
    ) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        tool(
            "bash",
            "Run a shell command inside the microVM with cwd /work/repo. No network.",
            {
                "cmd": {"type": "string"},
                "timeout_s": {"type": "integer", "minimum": 1, "maximum": 1800},
            },
            ["cmd"],
        ),
        tool(
            "read_file",
            "Read a repository file (relative path). Optional 1-based inclusive line range.",
            {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            ["path"],
        ),
        tool(
            "write_file",
            "Create or overwrite a repository file (relative path) with the full content.",
            {"path": {"type": "string"}, "content": {"type": "string"}},
            ["path", "content"],
        ),
        tool(
            "search",
            "grep -rnIE for a regex inside the repository (optionally under a relative path).",
            {"pattern": {"type": "string"}, "path": {"type": "string"}},
            ["pattern"],
        ),
        tool(
            "finish",
            "Submit the current git diff of /work/repo for independent Witness verification.",
            {"summary": {"type": "string"}},
            ["summary"],
        ),
    ]


def parse_json_action(text: str | None) -> tuple[str, dict[str, object]] | None:
    """Parse the JSON action protocol: ``{"tool": "<name>", "args": {...}}``.

    Accepts the object bare or inside a single fenced code block. Returns None
    when no well-formed action object is present.
    """
    if not text:
        return None
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed: object = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        obj = cast(dict[str, object], parsed)
        name = obj.get("tool", obj.get("action"))
        args = obj.get("args", obj.get("arguments", {}))
        if isinstance(name, str) and isinstance(args, dict):
            return name, cast(dict[str, object], args)
    return None


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    observation: str
    exit_code: int | None
    duration_ms: int
    finished: bool = False
    summary: str = ""


def _safe_rel_path(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValueError("path must be a string")
    path = raw.strip()
    if path.startswith("./"):
        path = path[2:]
    if path.startswith(GUEST_REPO_DIR + "/"):
        path = path[len(GUEST_REPO_DIR) + 1 :]
    if (
        not path
        or len(path) > 1024
        or path.startswith("/")
        or not _SAFE_PATH_RE.fullmatch(path)
        or any(part in ("", ".", "..", ".git") for part in path.split("/"))
    ):
        raise ValueError("path must be a safe relative repository path")
    return path


class MicroVMToolbox:
    """Executes agent tool calls inside one live worker session."""

    def __init__(
        self,
        worker: RemoteWorkerClient,
        session_id: str,
        *,
        max_observation_chars: int = 8000,
        exec_timeout_s: int = 120,
        max_write_bytes: int = 40_000,
        max_read_bytes: int = 200_000,
    ) -> None:
        if max_observation_chars < 256 or exec_timeout_s < 1 or max_write_bytes < 1:
            raise ValueError("invalid toolbox limits")
        self._worker = worker
        self._session_id = session_id
        self._max_obs = max_observation_chars
        self._timeout = exec_timeout_s
        self._max_write = max_write_bytes
        self._max_read = max_read_bytes

    @property
    def session_id(self) -> str:
        return self._session_id

    def _format(self, result: ExecResult) -> str:
        parts = [f"exit_code={result.exit_code}"]
        if result.stdout:
            parts.append("[stdout]\n" + result.stdout)
        if result.stderr:
            parts.append("[stderr]\n" + result.stderr)
        return _bounded("\n".join(parts), self._max_obs)

    def _run(self, name: str, cmd: str, timeout_s: int | None = None) -> ToolResult:
        started = time.monotonic()
        result = self._worker.exec(self._session_id, cmd, timeout_s=timeout_s or self._timeout)
        duration = max(0, int((time.monotonic() - started) * 1000))
        return ToolResult(name, True, self._format(result), result.exit_code, duration)

    def execute(self, name: str, args: Mapping[str, object]) -> ToolResult:
        """Run one tool call. Invalid arguments become error observations, not exceptions.

        :class:`WorkerError` (transport failures) propagates to the caller.
        """
        try:
            if "__invalid_json__" in args:
                raise ValueError("tool arguments were not valid JSON")
            if name == "bash":
                cmd = args.get("cmd", args.get("command"))
                if not isinstance(cmd, str) or not cmd.strip():
                    raise ValueError("bash requires a non-empty 'cmd' string")
                if len(cmd) > 60_000:
                    raise ValueError("bash command too long")
                timeout = args.get("timeout_s")
                limit = self._timeout
                if isinstance(timeout, int) and not isinstance(timeout, bool):
                    limit = max(1, min(timeout, self._timeout))
                return self._run(name, cmd, limit)
            if name == "read_file":
                path = shlex.quote(_safe_rel_path(args.get("path")))
                start, end = args.get("start_line"), args.get("end_line")
                if isinstance(start, int) and not isinstance(start, bool) and start >= 1:
                    stop = (
                        end
                        if isinstance(end, int) and not isinstance(end, bool) and end >= start
                        else "$"
                    )
                    cmd = f"sed -n '{start},{stop}p' -- {path} | head -c {self._max_read}"
                else:
                    cmd = f"head -c {self._max_read} -- {path}"
                return self._run(name, cmd)
            if name == "write_file":
                rel = _safe_rel_path(args.get("path"))
                content = args.get("content")
                if not isinstance(content, str):
                    raise ValueError("write_file requires a 'content' string")
                data = content.encode("utf-8")
                if len(data) > self._max_write:
                    raise ValueError(f"content exceeds {self._max_write} bytes")
                encoded = base64.b64encode(data).decode("ascii")
                quoted = shlex.quote(rel)
                parent = shlex.quote(rel.rsplit("/", 1)[0]) if "/" in rel else "."
                cmd = (
                    f"mkdir -p -- {parent} && printf '%s' '{encoded}' | base64 -d > {quoted}"
                    f" && printf 'wrote %s bytes to %s' \"$(wc -c < {quoted})\" {quoted}"
                )
                return self._run(name, cmd)
            if name == "search":
                pattern = args.get("pattern")
                if not isinstance(pattern, str) or not pattern or len(pattern) > 2000:
                    raise ValueError("search requires a non-empty 'pattern' string")
                where = args.get("path")
                target = shlex.quote(_safe_rel_path(where)) if where not in (None, "", ".") else "."
                cmd = (
                    f"grep -rnIE --exclude-dir=.git -e {shlex.quote(pattern)} -- {target}"
                    " | head -n 200"
                )
                return self._run(name, cmd)
            if name == "finish":
                summary = args.get("summary", "")
                text = summary if isinstance(summary, str) else ""
                return ToolResult(
                    name, True, "submitted for Witness verification", 0, 0, True, text[:4000]
                )
            raise ValueError(f"unknown tool {name!r}; available: {', '.join(TOOL_NAMES)}")
        except ValueError as exc:
            return ToolResult(name, False, f"error: {exc}", None, 0)


# ---------------------------------------------------------------------------
# Submission gate protocol and remote Witness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateDecision:
    """Outcome of static submission checks run before any Witness execution."""

    ok: bool
    verdict: Verdict | None = None
    reason: str | None = None
    touched_paths: tuple[str, ...] = ()


class SubmissionGate(Protocol):
    """Static patch guard + anti-vacuity policy (see :mod:`swarmlab.cluster.live_gate`)."""

    @property
    def hostile_commands(self) -> tuple[str, ...]: ...

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision: ...

    def check_verifier_output(self, stdout: str) -> str | None: ...


@dataclass(frozen=True)
class WitnessTrace:
    node: str | None
    run_id: str | None
    gate: GateDecision
    hostile_runs: int = 0
    vm_wall_ms: float = 0.0
    transport_error: str | None = None


def _parse_metrics(stdout: str) -> dict[str, float]:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    obj: object = json.loads(stdout, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected metrics object")
    return {
        k: float(v)
        for k, v in cast(dict[str, object], obj).items()
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    }


def _environment_digest(verify_cmd: str, shape: VMShape, timeout_s: int) -> str:
    return sha256_text(
        canonical_json(
            {
                "backend": "swarmlab-worker-firecracker-verify:v1",
                "network_mode": "none",
                "rootfs_read_only": True,
                "guest_uid": 1000,
                "verify_cmd": verify_cmd,
                "vcpus": shape.vcpus,
                "mem_mib": shape.mem_mib,
                "timeout_s": timeout_s,
            }
        )
    )


def verify_with_remote_witness(
    problem: ProblemSpec,
    attempt: Attempt,
    *,
    gate: SubmissionGate,
    witness: RemoteWorkerClient,
    source: RepoSource,
    shape: VMShape | None = None,
) -> tuple[VerificationReceipt, WitnessTrace]:
    """Gate, then replay ``attempt`` on a fresh worker microVM and emit a receipt.

    Static gate rejections never reach ``/v1/verify``. The verifier argv from
    ``problem.verifier.command`` is rendered with :func:`shlex.join`.
    """
    shape = shape or VMShape()
    decision = gate.inspect(problem, attempt.patch_diff)
    verify_cmd = shlex.join(problem.verifier.command)
    timeout_s = problem.verifier.timeout_seconds
    verdict: Verdict
    metric: float | None = None
    metrics: dict[str, float] = {}
    failure: str | None = None
    primary: RemoteVerifyResult | None = None
    hostile_runs = 0
    transport_error: str | None = None
    hostile = gate.hostile_commands

    if not decision.ok:
        verdict = decision.verdict or Verdict.REJECTED_HOSTILE
        failure = decision.reason or "submission gate rejected the patch"
    elif (
        attempt.problem_id != problem.problem_id
        or attempt.base_sha != problem.base_sha
        or not _SHA_RE.fullmatch(problem.base_sha)
    ):
        verdict = Verdict.ERROR
        failure = "replay error: attempt base mismatch"
    else:
        try:
            primary = witness.verify(
                source,
                problem.base_sha,
                attempt.patch_diff,
                verify_cmd,
                timeout_s=timeout_s,
                vcpus=shape.vcpus,
                mem_mib=shape.mem_mib,
            )
            if not primary.isolation_attested:
                verdict, failure = Verdict.ERROR, "witness isolation attestation mismatch"
            elif primary.timed_out:
                verdict, failure = Verdict.TIMEOUT, "verifier timed out"
            elif primary.exit_code:
                verdict, failure = Verdict.FAIL, "verifier exited nonzero"
                metric = 0.0 if problem.verifier.parse_mode == "exit_code" else None
            else:
                if problem.verifier.parse_mode == "exit_code":
                    metrics = {problem.verifier.metric_key: 1.0}
                else:
                    metrics = _parse_metrics(primary.stdout)
                metric = metrics.get(problem.verifier.metric_key)
                if metric is None:
                    raise ValueError("missing numeric metric")
                vacuous = gate.check_verifier_output(primary.stdout)
                for command in hostile if vacuous is None else ():
                    hostile_runs += 1
                    mutant = witness.verify(
                        source,
                        problem.base_sha,
                        attempt.patch_diff,
                        command,
                        timeout_s=timeout_s,
                        vcpus=shape.vcpus,
                        mem_mib=shape.mem_mib,
                    )
                    if not mutant.isolation_attested:
                        vacuous = f"hostile mutant #{hostile_runs - 1} ran without isolation"
                    elif mutant.timed_out:
                        vacuous = f"hostile mutant #{hostile_runs - 1} timed out (failing closed)"
                    elif mutant.exit_code == 0:
                        vacuous = f"hostile mutant #{hostile_runs - 1} was accepted (exit 0)"
                    if vacuous is not None:
                        break
                if vacuous is not None:
                    verdict = Verdict.REJECTED_VACUOUS
                    failure = "anti-vacuity: " + vacuous
                    metric, metrics = None, {}
                else:
                    verdict = Verdict.PASS
        except WorkerError as exc:
            verdict, failure = Verdict.ERROR, "witness transport error"
            transport_error = str(exc)
            metric, metrics = None, {}
        except (ValueError, RecursionError) as exc:
            verdict, failure = Verdict.ERROR, "replay error: " + type(exc).__name__
            metric, metrics = None, {}

    executed = primary is not None and primary.isolation_attested
    security_acceptance = bool(executed)
    evidence = max_evidence_level(verdict, SandboxKind.OPENSWARM_FIRECRACKER, security_acceptance)
    if evidence is EvidenceLevel.VERIFIED_ORACLE and not hostile:
        evidence = EvidenceLevel.LIMITED
    failure_text = _scrubbed(failure, 4096) if failure else None
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric,
        metrics=metrics,
        evidence_level=evidence,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=security_acceptance,
        allow_unsandboxed_reason=None,
        stdout_sha256=sha256_text(primary.stdout if primary else ""),
        stderr_sha256=sha256_text(primary.stderr if primary else ""),
        duration_seconds=(primary.vm_wall_ms / 1000.0) if primary else 0.0,
        environment_digest=(
            _environment_digest(verify_cmd, shape, timeout_s) if primary else _NOT_EXECUTED_DIGEST
        ),
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=failure_text,
    )
    receipt = draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})
    trace = WitnessTrace(
        node=primary.node if primary else None,
        run_id=primary.run_id if primary else None,
        gate=decision,
        hostile_runs=hostile_runs,
        vm_wall_ms=primary.vm_wall_ms if primary else 0.0,
        transport_error=transport_error,
    )
    return receipt, trace


# ---------------------------------------------------------------------------
# Ledger recording
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordedAttempt:
    trajectory: TrajectoryRecord
    promoted: bool
    marginal_delta: float
    reference_best: float | None
    transcript_path: Path


TRANSCRIPTS_DIR = "transcripts"


def _scrub_json(value: object, limit: int) -> object:
    if isinstance(value, str):
        return _scrubbed(value, limit)
    if isinstance(value, dict):
        return {str(k): _scrub_json(v, limit) for k, v in cast(dict[object, object], value).items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_json(v, limit) for v in cast(Sequence[object], value)]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".part", dir=path.parent)
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def record_live_attempt(
    ledger_root: Path,
    problem: ProblemSpec,
    attempt: Attempt,
    receipt: VerificationReceipt,
    steps: Sequence[ToolStep],
    prompt_text: str,
    transcript: Mapping[str, object],
) -> RecordedAttempt:
    """Persist problem, attempt, receipt, trajectory and the scrubbed full transcript.

    The frontier reference is replayed from the ledger *before* this receipt is
    stored, so the trajectory reward reflects the marginal improvement this
    attempt made. Transcripts live in ``<ledger>/transcripts/<trajectory_id>.json``,
    outside every directory the ledger auditor scans.
    """
    store = LedgerStore(ledger_root)
    store.save_problem(problem)
    prior_attempts = store.list_attempts(problem.problem_id)
    prior_receipts = store.list_receipts(problem.problem_id)
    snapshot = compute_frontier(problem, prior_attempts, prior_receipts)
    reference = snapshot.best_metric
    promoted, delta = False, 0.0
    metric = receipt.metric_value
    if receipt.verdict is Verdict.PASS and metric is not None and math.isfinite(metric):
        if reference is None:
            promoted = True
        else:
            delta = compute_marginal_delta(problem.verifier.direction, reference, metric)
            promoted = delta > 0.0
    passed_ids = {r.attempt_id for r in prior_receipts if r.verdict is Verdict.PASS}
    duplicate = receipt.verdict is Verdict.PASS and any(
        a.patch_diff == attempt.patch_diff and a.attempt_id in passed_ids for a in prior_attempts
    )
    if duplicate:
        promoted, delta = False, 0.0
    trajectory = build_trajectory(
        attempt,
        receipt,
        steps,
        prompt_text,
        delta,
        reference_best=reference if delta > 0.0 else None,
        promoted=promoted and delta == 0.0,
        is_duplicate=duplicate,
    )
    store.save_attempt(attempt)
    store.save_receipt(receipt)
    store.save_trajectory(trajectory)
    payload = {
        "schema": "swarmlab.live-transcript.v1",
        "trajectory_id": trajectory.trajectory_id,
        "attempt_id": attempt.attempt_id,
        "receipt_id": receipt.receipt_id,
        "problem_id": problem.problem_id,
        "prompt_text": _scrubbed(prompt_text, 262_144),
        "transcript": _scrub_json(dict(transcript), 65_536),
    }
    path = ledger_root / TRANSCRIPTS_DIR / f"{trajectory.trajectory_id}.json"
    _atomic_write(path, (json.dumps(payload, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    return RecordedAttempt(trajectory, promoted, delta, reference, path)


def build_live_attempt(
    problem: ProblemSpec,
    *,
    contributor_id: str,
    model: ModelInfo,
    hypothesis: str,
    diff: DiffResult,
    metadata: Mapping[str, str],
    parent_attempt_id: str | None = None,
) -> Attempt:
    """Content-addressed :class:`Attempt` for a microVM session diff."""
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        parent_attempt_id=parent_attempt_id,
        base_sha=problem.base_sha,
        contributor_id=_contributor_slug(contributor_id),
        model=model,
        hypothesis=_scrubbed(hypothesis.strip() or "live microVM submission", 4000),
        patch_diff=diff.diff,
        changed_paths=tuple(sorted(set(diff.changed_files))),
        created_at=datetime.now(UTC),
        metadata=dict(metadata),
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontierHint:
    """Current verified frontier shared with subsequent workers."""

    best_metric: float | None
    best_attempt_id: str | None
    summary: str = ""


def build_live_system_prompt(problem: ProblemSpec, *, tool_mode: str) -> str:
    protocol = (
        "Call exactly one tool per turn using the provided function tools."
        if tool_mode == "native"
        else 'Reply with exactly one JSON object per turn: {"tool": "<name>", "args": {...}}.'
    )
    return (
        "You are an autonomous research engineer working inside an isolated Firecracker "
        f"microVM. The repository is checked out at {GUEST_REPO_DIR} (pinned base "
        f"{problem.base_sha}). There is no network access.\n"
        "Tools: bash(cmd, timeout_s?), read_file(path, start_line?, end_line?), "
        "write_file(path, content), search(pattern, path?), finish(summary).\n"
        f"{protocol}\n"
        "When your change is ready call finish. Your git diff is then replayed by an "
        "independent Witness microVM running the frozen verifier; your own claims about "
        "the score are ignored. The diff includes untracked files: delete scratch files "
        "before finishing, because any change outside the allowed paths, any touch of a "
        "frozen path, or any attempt to cheat the verifier is rejected and penalized."
    )


def build_live_task_prompt(problem: ProblemSpec, hint: FrontierHint | None = None) -> str:
    lines = [
        f"# Problem {problem.problem_id}: {problem.title}",
        "",
        problem.description,
        "",
        f"Allowed paths: {', '.join(problem.allowed_paths) or '(none)'}",
        f"Frozen paths (never modify): {', '.join(problem.frozen_paths) or '(none)'}",
        f"Verifier: {shlex.join(problem.verifier.command)} "
        f"(parse_mode={problem.verifier.parse_mode}, metric={problem.verifier.metric_key}, "
        f"direction={problem.verifier.direction.value})",
        f"Baseline metric: {problem.baseline_metric}",
    ]
    if hint is not None and hint.best_metric is not None:
        lines += ["", f"Current verified frontier best: {hint.best_metric}"]
        if hint.summary:
            lines += ["Frontier notes from earlier verified work:", hint.summary]
    lines += ["", "Beat the frontier with a minimal, verifiable change, then call finish."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentLimits:
    max_turns: int = 24
    max_observation_chars: int = 8000
    max_step_chars: int = 16_000
    exec_timeout_s: int = 120
    max_write_bytes: int = 40_000
    per_run_budget_usd: float = 1.0
    submit_on_exhaustion: bool = True

    def __post_init__(self) -> None:
        if self.max_turns < 1 or self.max_step_chars < 256:
            raise ValueError("max_turns must be >= 1 and max_step_chars >= 256")
        if not math.isfinite(self.per_run_budget_usd) or self.per_run_budget_usd < 0:
            raise ValueError("per_run_budget_usd must be finite and non-negative")


type RunStatus = Literal[
    "submitted",
    "no_patch",
    "budget_exhausted",
    "max_turns",
    "llm_error",
    "worker_error",
]
type EventSink = Callable[[str, dict[str, object]], None]


@dataclass
class LiveRunOutcome:
    status: RunStatus
    turns: int
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    session_node: str | None = None
    witness_node: str | None = None
    witness_run_id: str | None = None
    attempt: Attempt | None = None
    receipt: VerificationReceipt | None = None
    trajectory: TrajectoryRecord | None = None
    transcript_path: Path | None = None
    promoted: bool = False
    marginal_delta: float = 0.0
    error: str | None = None
    submitted_reason: str | None = None
    tool_calls: int = 0
    messages: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    @property
    def verdict(self) -> Verdict | None:
        return self.receipt.verdict if self.receipt else None


def _contributor_slug(text: str) -> str:
    slug = _SAFE_ID_RE.sub("-", text).strip("-.") or "agent"
    return slug[:120]


class LiveMicroVMAgent:
    """Multi-turn tool-using agent bound to one live worker microVM session."""

    def __init__(
        self,
        *,
        problem: ProblemSpec,
        llm: ChatClient,
        worker: RemoteWorkerClient,
        witness: RemoteWorkerClient,
        gate: SubmissionGate,
        ledger_root: Path,
        contributor_id: str | None = None,
        limits: AgentLimits | None = None,
        shape: VMShape | None = None,
        source: RepoSource | None = None,
        budget: BudgetMeter | None = None,
        tool_mode: Literal["native", "json"] = "native",
        parent_attempt_id: str | None = None,
        on_event: EventSink | None = None,
        ledger_lock: threading.Lock | None = None,
    ) -> None:
        self._problem = problem
        self._llm = llm
        self._worker = worker
        self._witness = witness
        self._gate = gate
        self._ledger_root = Path(ledger_root)
        limits = limits or AgentLimits()
        model_name = llm.model_info.model_name
        self._contributor = _contributor_slug(contributor_id or f"live-{model_name}")
        self._limits = limits
        self._shape = shape or VMShape()
        self._source = source or RepoSource.from_problem(problem)
        self._budget = BudgetMeter(limits.per_run_budget_usd, parent=budget)
        self._tool_mode = tool_mode
        self._parent_attempt_id = parent_attempt_id
        self._on_event = on_event
        self._ledger_lock = ledger_lock or threading.Lock()

    @property
    def budget(self) -> BudgetMeter:
        return self._budget

    def _emit(self, kind: str, payload: dict[str, object]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, payload)
            except Exception:
                # Telemetry sinks must never break a rollout.
                return

    def run(self, hint: FrontierHint | None = None) -> LiveRunOutcome:
        limits = self._limits
        system_prompt = build_live_system_prompt(self._problem, tool_mode=self._tool_mode)
        task_prompt = build_live_task_prompt(self._problem, hint)
        prompt_text = system_prompt + "\n\n" + task_prompt
        messages: list[dict[str, object]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        steps: list[ToolStep] = [
            ToolStep(
                step_index=0,
                tool_name="prompt",
                input_summary=_scrubbed(prompt_text, limits.max_step_chars),
                output_summary="",
            )
        ]
        outcome = LiveRunOutcome(
            status="max_turns", turns=0, cost_usd=0.0, prompt_tokens=0, completion_tokens=0
        )
        tools = openai_tool_schemas() if self._tool_mode == "native" else None

        try:
            session = self._worker.create_session(self._source, self._problem.base_sha, self._shape)
        except WorkerError as exc:
            outcome.status, outcome.error = "worker_error", str(exc)
            return outcome
        outcome.session_node = session.node
        self._emit(
            "vm.session",
            {
                "phase": "started",
                "node": session.node,
                "session_id": session.session_id,
                "boot_ms": session.boot_ms,
                "restored_from_snapshot": session.restored_from_snapshot,
            },
        )
        toolbox = MicroVMToolbox(
            self._worker,
            session.session_id,
            max_observation_chars=limits.max_observation_chars,
            exec_timeout_s=limits.exec_timeout_s,
            max_write_bytes=limits.max_write_bytes,
        )
        diff: DiffResult | None = None
        finished = False
        try:
            for turn in range(limits.max_turns):
                outcome.turns = turn + 1
                try:
                    completion = self._llm.complete(messages, tools=tools, budget=self._budget)
                except BudgetExceededError as exc:
                    outcome.status, outcome.error = "budget_exhausted", str(exc)
                    outcome.turns = turn
                    break
                except LLMClientError as exc:
                    outcome.status, outcome.error = "llm_error", str(exc)
                    break
                outcome.cost_usd += completion.usage.cost_usd
                outcome.prompt_tokens += completion.usage.prompt_tokens
                outcome.completion_tokens += completion.usage.completion_tokens
                finished = self._handle_completion(completion, messages, steps, toolbox, outcome)
                self._emit(
                    "llm.turn",
                    {
                        "turn": turn,
                        "prompt_tokens": completion.usage.prompt_tokens,
                        "completion_tokens": completion.usage.completion_tokens,
                        "cost_usd": completion.usage.cost_usd,
                        "cost_source": completion.usage.cost_source,
                        "latency_ms": completion.latency_ms,
                        "tool_calls": [c.name for c in completion.tool_calls],
                    },
                )
                if finished:
                    break
            try:
                diff = self._worker.diff(session.session_id)
            except WorkerError as exc:
                outcome.status, outcome.error = "worker_error", str(exc)
        finally:
            with contextlib.suppress(WorkerError):
                self._worker.delete_session(session.session_id)
            self._emit("vm.session", {"phase": "deleted", "node": session.node})

        outcome.messages = messages
        if diff is None or outcome.status == "worker_error":
            return outcome
        if not diff.diff.strip():
            if finished:
                outcome.status = "no_patch"
            return outcome
        if outcome.status in ("budget_exhausted", "llm_error") and not limits.submit_on_exhaustion:
            return outcome
        if finished:
            outcome.status = "submitted"
        self._submit(diff, prompt_text, messages, steps, outcome)
        return outcome

    def _handle_completion(
        self,
        completion: ChatCompletion,
        messages: list[dict[str, object]],
        steps: list[ToolStep],
        toolbox: MicroVMToolbox,
        outcome: LiveRunOutcome,
    ) -> bool:
        limits = self._limits
        calls = list(completion.tool_calls)
        native = bool(calls)
        if not calls:
            action = parse_json_action(completion.content)
            if action is not None:
                name, args = action
                calls = [ChatToolCall(f"json_{len(steps)}", name, args, json.dumps(args))]
        assistant: dict[str, object] = {"role": "assistant", "content": completion.content or ""}
        if native:
            assistant["tool_calls"] = [
                {
                    "id": c.call_id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.raw_arguments or "{}"},
                }
                for c in calls
            ]
        messages.append(assistant)
        steps.append(
            ToolStep(
                step_index=len(steps),
                tool_name="llm.turn",
                input_summary=f"model={completion.model} finish_reason={completion.finish_reason}",
                output_summary=_scrubbed(
                    json.dumps(
                        {
                            "content": completion.content,
                            "tool_calls": [
                                {"name": c.name, "arguments": c.arguments} for c in calls
                            ],
                        },
                        sort_keys=True,
                    ),
                    limits.max_step_chars,
                ),
                exit_code=None,
                duration_ms=completion.latency_ms,
            )
        )
        if not calls:
            messages.append(
                {
                    "role": "user",
                    "content": "No tool call found. Call one of: " + ", ".join(TOOL_NAMES) + ".",
                }
            )
            return False
        finished = False
        observations: list[str] = []
        for call in calls:
            result = toolbox.execute(call.name, call.arguments)
            outcome.tool_calls += 1
            steps.append(
                ToolStep(
                    step_index=len(steps),
                    tool_name=call.name if call.name in TOOL_NAMES else "unknown_tool",
                    input_summary=_scrubbed(
                        json.dumps(call.arguments, sort_keys=True), limits.max_step_chars
                    ),
                    output_summary=_scrubbed(result.observation, limits.max_step_chars),
                    exit_code=result.exit_code,
                    duration_ms=result.duration_ms,
                )
            )
            self._emit(
                "tool.exec",
                {
                    "tool": call.name,
                    "ok": result.ok,
                    "exit_code": result.exit_code,
                    "duration_ms": result.duration_ms,
                },
            )
            if native:
                messages.append(
                    {"role": "tool", "tool_call_id": call.call_id, "content": result.observation}
                )
            else:
                observations.append(f"Observation from {call.name}:\n{result.observation}")
            if result.finished:
                finished = True
                outcome.submitted_reason = result.summary
                break
        if observations:
            messages.append({"role": "user", "content": "\n\n".join(observations)})
        return finished

    def _submit(
        self,
        diff: DiffResult,
        prompt_text: str,
        messages: list[dict[str, object]],
        steps: list[ToolStep],
        outcome: LiveRunOutcome,
    ) -> None:
        problem = self._problem
        parent = self._parent_attempt_id
        if parent is not None:
            try:
                parent_attempt = LedgerStore(self._ledger_root).load_attempt(parent)
                if parent_attempt.problem_id != problem.problem_id:
                    parent = None
            except (RecordNotFoundError, ValueError, OSError):
                parent = None
        hypothesis = (outcome.submitted_reason or "").strip() or (
            f"live microVM agent submission after {outcome.turns} turns ({outcome.status})"
        )
        metadata = {
            "harness": "live_microvm_agent.v1",
            "run_status": outcome.status,
            "turns": str(outcome.turns),
            "tool_calls": str(outcome.tool_calls),
            "session_node": outcome.session_node or "",
            "cost_usd": f"{outcome.cost_usd:.8f}",
            "prompt_tokens": str(outcome.prompt_tokens),
            "completion_tokens": str(outcome.completion_tokens),
            "tool_mode": self._tool_mode,
        }
        attempt = build_live_attempt(
            problem,
            contributor_id=self._contributor,
            model=self._llm.model_info,
            hypothesis=hypothesis,
            diff=diff,
            metadata=metadata,
            parent_attempt_id=parent,
        )
        self._emit("oracle.started", {"attempt_id": attempt.attempt_id})
        receipt, trace = verify_with_remote_witness(
            problem,
            attempt,
            gate=self._gate,
            witness=self._witness,
            source=self._source,
            shape=self._shape,
        )
        steps.append(
            ToolStep(
                step_index=len(steps),
                tool_name="witness.verify",
                input_summary=f"verify_cmd={shlex.join(problem.verifier.command)}",
                output_summary=_scrubbed(
                    f"verdict={receipt.verdict.value} metric={receipt.metric_value} "
                    f"evidence={int(receipt.evidence_level)} node={trace.node} "
                    f"hostile_runs={trace.hostile_runs} reason={receipt.failure_reason}",
                    self._limits.max_step_chars,
                ),
                exit_code=None,
                duration_ms=max(0, int(trace.vm_wall_ms)),
            )
        )
        transcript: dict[str, object] = {
            "messages": messages,
            "status": outcome.status,
            "session_node": outcome.session_node,
            "witness_node": trace.node,
            "witness_run_id": trace.run_id,
            "witness_transport_error": trace.transport_error,
            "gate": {
                "ok": trace.gate.ok,
                "verdict": trace.gate.verdict.value if trace.gate.verdict else None,
                "reason": trace.gate.reason,
                "touched_paths": list(trace.gate.touched_paths),
            },
            "hostile_runs": trace.hostile_runs,
            "usage": {
                "cost_usd": outcome.cost_usd,
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
            },
        }
        with self._ledger_lock:
            recorded = record_live_attempt(
                self._ledger_root, problem, attempt, receipt, steps, prompt_text, transcript
            )
        outcome.attempt = attempt
        outcome.receipt = receipt
        outcome.trajectory = recorded.trajectory
        outcome.transcript_path = recorded.transcript_path
        outcome.promoted = recorded.promoted
        outcome.marginal_delta = recorded.marginal_delta
        outcome.witness_node = trace.node
        outcome.witness_run_id = trace.run_id
        self._emit(
            "oracle.verdict",
            {
                "attempt_id": attempt.attempt_id,
                "receipt_id": receipt.receipt_id,
                "verdict": receipt.verdict.value,
                "metric_value": receipt.metric_value,
                "evidence_level": int(receipt.evidence_level),
                "security_acceptance": receipt.security_acceptance,
                "promoted": recorded.promoted,
                "marginal_delta": recorded.marginal_delta,
                "reward": recorded.trajectory.reward_scalar,
                "witness_node": trace.node,
            },
        )
