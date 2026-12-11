"""RLVR environment server bridging the Firecracker + Witness cluster into RL trainers.

``RLVREnvServer`` exposes a small HTTP/JSON environment API that any multi-turn
RL loop (``verl`` agent loops, ``prime-rl`` / ``verifiers`` environments, or a
custom GRPO driver) can call without importing SwarmLab:

- ``POST /env/reset`` ``{"task_id": str}``: allocates a live microVM session on
  the least-loaded healthy worker and returns ``env_id``, the system prompt,
  the initial observation (task prompt), the tool schemas, and ``max_turns``.
- ``POST /env/step`` ``{"env_id": str, "action": ...}``: executes one tool call
  inside the microVM and returns ``observation``, ``reward`` (always ``0.0``
  until scoring), ``done``, and ``info``. ``action`` may be
  ``{"tool": name, "args": {...}}``, an OpenAI ``tool_call`` object, or raw
  assistant text containing the JSON action protocol.
- ``POST /env/score`` ``{"env_id": str}``: snapshots the session ``git diff``,
  runs the patch guard and anti-vacuity gate, replays the patch on an
  independent fresh Witness microVM (``POST /v1/verify`` on another node),
  records attempt, receipt, trajectory, and transcript into the ledger, and
  returns the scalar verified reward plus the anti-vacuity audit.
- ``DELETE /env/{env_id}``: releases the microVM session.
- ``GET /env/health``: liveness plus pool health.

Rewards come exclusively from Witness receipts through
:func:`swarmlab.harness.trajectories.compute_reward_scalar` (bounded
``[-1.0, 2.0]``), never from the policy's own claims.

:class:`RLVREnvClient` is the stdlib Python client, and
:func:`verifiers_rollout_adapter` is the drop-in rollout hook (see its
docstring for the exact ``verl`` / ``prime-rl`` integration).
"""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Literal, cast

from swarmlab.cluster.fleet_runner import FleetTask, NodePool, NodeState
from swarmlab.contracts import ModelInfo, ToolStep, Verdict
from swarmlab.harness.live_agent import (
    TOOL_NAMES,
    AgentLimits,
    DiffResult,
    MicroVMToolbox,
    VMShape,
    WorkerError,
    build_live_attempt,
    build_live_system_prompt,
    build_live_task_prompt,
    openai_tool_schemas,
    parse_json_action,
    record_live_attempt,
    verify_with_remote_witness,
)
from swarmlab.harness.scrub import scrub_text

__all__ = [
    "EnvSession",
    "RLVREnvClient",
    "RLVREnvError",
    "RLVREnvServer",
    "parse_env_action",
    "verifiers_rollout_adapter",
]

_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_ENV_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_STEP_CHARS = 16_000


class RLVREnvError(RuntimeError):
    """Raised by the client (and internally by the server) on environment API failures."""

    def __init__(self, message: str, status: int = 500) -> None:
        super().__init__(message)
        self.status = status


def _scrub(text: str, limit: int = _STEP_CHARS) -> str:
    cleaned, _ = scrub_text(text)
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "...[truncated]"


def parse_env_action(action: object) -> tuple[str, dict[str, object]] | None:
    """Normalize a step action into ``(tool_name, args)``.

    Accepts ``{"tool", "args"}``, OpenAI ``{"function": {"name", "arguments"}}``
    tool calls, ``{"name", "arguments"}``, or a string with the JSON action protocol.
    """
    if isinstance(action, str):
        return parse_json_action(action)
    if not isinstance(action, dict):
        return None
    obj = cast(dict[str, object], action)
    function = obj.get("function")
    if isinstance(function, dict):
        obj = cast(dict[str, object], function)
    name = obj.get("tool", obj.get("name"))
    raw_args = obj.get("args", obj.get("arguments", {}))
    if isinstance(raw_args, str):
        try:
            parsed: object = json.loads(raw_args or "{}")
        except ValueError:
            return (name, {"__invalid_json__": raw_args[:2000]}) if isinstance(name, str) else None
        raw_args = parsed
    if not isinstance(name, str) or not isinstance(raw_args, dict):
        return None
    return name, cast(dict[str, object], raw_args)


@dataclass
class EnvSession:
    env_id: str
    task: FleetTask
    node: NodeState
    session_id: str
    toolbox: MicroVMToolbox
    system_prompt: str
    task_prompt: str
    model: ModelInfo
    max_turns: int
    created: float = field(default_factory=time.monotonic)
    touched: float = field(default_factory=time.monotonic)
    turns: int = 0
    done: bool = False
    finish_summary: str = ""
    steps: list[ToolStep] = field(default_factory=list[ToolStep])
    transcript: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    scored: dict[str, object] | None = None
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class RLVREnvServer:
    """Thread-safe HTTP environment server over a pool of Firecracker worker daemons."""

    def __init__(
        self,
        tasks: Mapping[str, FleetTask],
        pool: NodePool,
        ledger_root: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 18940,
        limits: AgentLimits | None = None,
        shape: VMShape | None = None,
        auth_token: str | None = None,
        max_envs: int = 64,
        idle_ttl_s: float = 900.0,
        tool_mode: Literal["native", "json"] = "native",
        policy_model: ModelInfo | None = None,
    ) -> None:
        if not tasks:
            raise ValueError("at least one task is required")
        self._tasks = dict(tasks)
        self._pool = pool
        self._ledger_root = Path(ledger_root)
        self._limits = limits or AgentLimits()
        self._shape = shape or VMShape()
        self._token = auth_token.encode("utf-8") if auth_token else None
        self._max_envs = max_envs
        self._ttl = idle_ttl_s
        self._tool_mode: Literal["native", "json"] = tool_mode
        self._model = policy_model or ModelInfo(
            family="rlvr-policy", model_name="policy", inference_mode="local_gpu"
        )
        self._envs: dict[str, EnvSession] = {}
        self._lock = threading.Lock()
        self._ledger_lock = threading.Lock()
        self._stop = threading.Event()
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._reaper = threading.Thread(target=self._reap, daemon=True)

    # -- lifecycle --------------------------------------------------------

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        host = str(self._httpd.server_address[0])
        return f"http://{host}:{self.port}"

    def start(self) -> None:
        self._pool.refresh(force=True)
        self._thread.start()
        self._reaper.start()

    def stop(self) -> None:
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
        if self._reaper.is_alive():
            self._reaper.join(timeout=5)
        with self._lock:
            env_ids = list(self._envs)
        for env_id in env_ids:
            try:
                self.close(env_id)
            except RLVREnvError:
                continue

    def __enter__(self) -> RLVREnvServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _reap(self) -> None:
        while not self._stop.wait(min(30.0, max(0.5, self._ttl / 4))):
            now = time.monotonic()
            with self._lock:
                stale = [e for e, s in self._envs.items() if now - s.touched > self._ttl]
            for env_id in stale:
                try:
                    self.close(env_id)
                except RLVREnvError:
                    continue

    # -- environment API --------------------------------------------------

    def _get(self, env_id: object) -> EnvSession:
        if not isinstance(env_id, str) or not _ENV_ID_RE.fullmatch(env_id):
            raise RLVREnvError("invalid env_id", 400)
        with self._lock:
            env = self._envs.get(env_id)
        if env is None:
            raise RLVREnvError("unknown env_id", 404)
        return env

    def reset(self, task_id: str) -> dict[str, object]:
        task = self._tasks.get(task_id)
        if task is None:
            raise RLVREnvError("unknown task_id", 404)
        with self._lock:
            if len(self._envs) >= self._max_envs:
                raise RLVREnvError("environment capacity exhausted", 429)
        node = self._pool.acquire(timeout_s=30.0)
        if node is None:
            raise RLVREnvError("no healthy worker capacity", 503)
        try:
            session = node.client.create_session(task.source, task.problem.base_sha, self._shape)
        except WorkerError as exc:
            self._pool.release(node, failed=True)
            raise RLVREnvError(f"session allocation failed: {exc}", 502) from None
        env_id = uuid.uuid4().hex
        system_prompt = build_live_system_prompt(task.problem, tool_mode=self._tool_mode)
        task_prompt = build_live_task_prompt(task.problem)
        env = EnvSession(
            env_id=env_id,
            task=task,
            node=node,
            session_id=session.session_id,
            toolbox=MicroVMToolbox(
                node.client,
                session.session_id,
                max_observation_chars=self._limits.max_observation_chars,
                exec_timeout_s=self._limits.exec_timeout_s,
                max_write_bytes=self._limits.max_write_bytes,
            ),
            system_prompt=system_prompt,
            task_prompt=task_prompt,
            model=self._model,
            max_turns=self._limits.max_turns,
        )
        env.steps.append(
            ToolStep(
                step_index=0,
                tool_name="prompt",
                input_summary=_scrub(system_prompt + "\n\n" + task_prompt),
                output_summary="",
            )
        )
        with self._lock:
            self._envs[env_id] = env
        return {
            "env_id": env_id,
            "task_id": task_id,
            "problem_id": task.problem.problem_id,
            "node": session.node,
            "boot_ms": session.boot_ms,
            "restored_from_snapshot": session.restored_from_snapshot,
            "system_prompt": system_prompt,
            "observation": task_prompt,
            "tools": openai_tool_schemas(),
            "tool_names": list(TOOL_NAMES),
            "max_turns": env.max_turns,
        }

    def step(self, env_id: str, action: object) -> dict[str, object]:
        env = self._get(env_id)
        if not env.lock.acquire(timeout=1.0):
            raise RLVREnvError("environment busy", 409)
        try:
            if env.closed:
                raise RLVREnvError("environment closed", 410)
            env.touched = time.monotonic()
            if env.done:
                return {
                    "observation": "episode is done; call /env/score",
                    "reward": 0.0,
                    "done": True,
                    "info": {"turn": env.turns, "error": "episode_done"},
                }
            env.turns += 1
            parsed = parse_env_action(action)
            if parsed is None:
                observation = "error: no valid tool call; use one of " + ", ".join(TOOL_NAMES)
                info: dict[str, object] = {"turn": env.turns, "error": "invalid_action"}
                ok, exit_code, duration = False, None, 0
                name, args = "invalid_action", {}
            else:
                name, args = parsed
                try:
                    result = env.toolbox.execute(name, args)
                except WorkerError as exc:
                    raise RLVREnvError(f"worker error: {exc}", 502) from None
                observation, ok = result.observation, result.ok
                exit_code, duration = result.exit_code, result.duration_ms
                info = {"turn": env.turns, "tool": name, "ok": ok, "exit_code": exit_code}
                if result.finished:
                    env.done = True
                    env.finish_summary = result.summary
                    info["finished"] = True
            env.steps.append(
                ToolStep(
                    step_index=len(env.steps),
                    tool_name=name if name in TOOL_NAMES else "unknown_tool",
                    input_summary=_scrub(json.dumps(args, sort_keys=True, default=str)),
                    output_summary=_scrub(observation),
                    exit_code=exit_code,
                    duration_ms=duration,
                )
            )
            env.transcript.append(
                {"turn": env.turns, "action": action, "observation": _scrub(observation)}
            )
            if env.turns >= env.max_turns and not env.done:
                env.done = True
                info["truncated"] = True
            return {"observation": observation, "reward": 0.0, "done": env.done, "info": info}
        finally:
            env.lock.release()

    def score(self, env_id: str) -> dict[str, object]:
        env = self._get(env_id)
        if not env.lock.acquire(timeout=5.0):
            raise RLVREnvError("environment busy", 409)
        try:
            if env.scored is not None:
                return env.scored
            if env.closed:
                raise RLVREnvError("environment closed", 410)
            env.touched = time.monotonic()
            try:
                diff = env.node.client.diff(env.session_id)
            except WorkerError as exc:
                raise RLVREnvError(f"worker error: {exc}", 502) from None
            env.done = True
            env.scored = self._score_diff(env, diff)
            return env.scored
        finally:
            env.lock.release()

    def _score_diff(self, env: EnvSession, diff: DiffResult) -> dict[str, object]:
        problem = env.task.problem
        if not diff.diff.strip():
            return {
                "env_id": env.env_id,
                "reward": 0.0,
                "verdict": None,
                "status": "no_patch",
                "metric_value": None,
                "anti_vacuity": {"checked": False, "ok": None, "reason": "empty diff"},
            }
        attempt = build_live_attempt(
            problem,
            contributor_id=f"rlvr-{env.model.model_name}",
            model=env.model,
            hypothesis=env.finish_summary or f"rlvr episode after {env.turns} turns",
            diff=diff,
            metadata={
                "harness": "rlvr_env_server.v1",
                "env_id": env.env_id,
                "turns": str(env.turns),
                "session_node": env.node.node_id,
            },
        )
        witness = self._pool.pick_witness(env.node.url) or env.node
        receipt, trace = verify_with_remote_witness(
            problem,
            attempt,
            gate=env.task.gate,
            witness=witness.client,
            source=env.task.source,
            shape=self._shape,
        )
        steps = [
            *env.steps,
            ToolStep(
                step_index=len(env.steps),
                tool_name="witness.verify",
                input_summary="independent witness replay",
                output_summary=_scrub(
                    f"verdict={receipt.verdict.value} metric={receipt.metric_value} "
                    f"node={trace.node} reason={receipt.failure_reason}"
                ),
                duration_ms=max(0, int(trace.vm_wall_ms)),
            ),
        ]
        with self._ledger_lock:
            recorded = record_live_attempt(
                self._ledger_root,
                problem,
                attempt,
                receipt,
                steps,
                env.system_prompt + "\n\n" + env.task_prompt,
                {"env_id": env.env_id, "turns": env.transcript, "witness_node": trace.node},
            )
        reward = recorded.trajectory.reward_scalar
        gate_rejected = not trace.gate.ok
        vacuous = receipt.verdict is Verdict.REJECTED_VACUOUS
        return {
            "env_id": env.env_id,
            "reward": reward if math.isfinite(reward) else 0.0,
            "verdict": receipt.verdict.value,
            "status": "scored",
            "metric_value": receipt.metric_value,
            "metrics": dict(receipt.metrics),
            "evidence_level": int(receipt.evidence_level),
            "security_acceptance": receipt.security_acceptance,
            "promoted": recorded.promoted,
            "marginal_delta": recorded.marginal_delta,
            "attempt_id": attempt.attempt_id,
            "receipt_id": receipt.receipt_id,
            "trajectory_id": recorded.trajectory.trajectory_id,
            "witness_node": trace.node,
            "session_node": env.node.node_id,
            "failure_reason": receipt.failure_reason,
            "anti_vacuity": {
                "checked": True,
                "ok": not vacuous and receipt.verdict is not Verdict.REJECTED_HOSTILE,
                "gate_ok": trace.gate.ok,
                "gate_verdict": trace.gate.verdict.value if trace.gate.verdict else None,
                "patch_guard_rejected": gate_rejected
                and trace.gate.verdict is Verdict.REJECTED_HOSTILE,
                "vacuous": vacuous,
                "hostile_runs": trace.hostile_runs,
                "touched_paths": list(trace.gate.touched_paths),
                "reason": receipt.failure_reason if (gate_rejected or vacuous) else None,
            },
        }

    def close(self, env_id: str) -> dict[str, object]:
        with self._lock:
            env = self._envs.pop(env_id, None)
        if env is None:
            raise RLVREnvError("unknown env_id", 404)
        with env.lock:
            env.closed = True
            ok = True
            try:
                env.node.client.delete_session(env.session_id)
            except WorkerError:
                ok = False
            finally:
                self._pool.release(env.node, failed=not ok)
        return {"ok": True, "env_id": env_id, "session_released": ok}

    def health(self) -> dict[str, object]:
        with self._lock:
            active = len(self._envs)
        return {
            "ok": True,
            "active_envs": active,
            "max_envs": self._max_envs,
            "tasks": sorted(self._tasks),
            "nodes": [
                {"url": n.url, "healthy": n.healthy, "inflight": n.inflight}
                for n in self._pool.nodes
            ],
        }

    # -- HTTP -------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 60

            def log_message(self, format: str, *args: object) -> None:
                return

            def _reply(self, code: int, payload: Mapping[str, object]) -> None:
                data = json.dumps(payload, allow_nan=False, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> dict[str, object]:
                if self.headers.get("Transfer-Encoding"):
                    raise RLVREnvError("chunked bodies are not supported", 400)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    raise RLVREnvError("invalid Content-Length", 400) from None
                if not 0 <= size <= _MAX_REQUEST_BYTES:
                    raise RLVREnvError("request too large", 413)
                raw = self.rfile.read(size) if size else b"{}"
                try:
                    obj: object = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, ValueError):
                    raise RLVREnvError("invalid JSON body", 400) from None
                if not isinstance(obj, dict):
                    raise RLVREnvError("body must be a JSON object", 400)
                return cast(dict[str, object], obj)

            def _authorized(self) -> bool:
                if owner._token is None:
                    return True
                header = self.headers.get("Authorization", "")
                supplied = header[7:] if header.startswith("Bearer ") else ""
                return hmac.compare_digest(supplied.encode("utf-8"), owner._token)

            def _dispatch(self, method: str) -> None:
                path = self.path.split("?", 1)[0]
                try:
                    if not self._authorized():
                        raise RLVREnvError("unauthorized", 401)
                    if method == "GET" and path == "/env/health":
                        self._reply(200, owner.health())
                        return
                    if method == "POST" and path == "/env/reset":
                        task_id = self._body().get("task_id")
                        if not isinstance(task_id, str):
                            raise RLVREnvError("task_id must be a string", 400)
                        self._reply(200, owner.reset(task_id))
                        return
                    if method == "POST" and path == "/env/step":
                        body = self._body()
                        env_id = body.get("env_id")
                        self._reply(200, owner.step(cast(str, env_id), body.get("action")))
                        return
                    if method == "POST" and path == "/env/score":
                        env_id = self._body().get("env_id")
                        self._reply(200, owner.score(cast(str, env_id)))
                        return
                    match = re.fullmatch(r"/env/([0-9a-f]{32})", path)
                    if method == "DELETE" and match:
                        self._reply(200, owner.close(match.group(1)))
                        return
                    raise RLVREnvError("not found", 404)
                except RLVREnvError as exc:
                    self._reply(exc.status, {"error": str(exc)})
                except Exception as exc:
                    self._reply(500, {"error": f"internal error: {type(exc).__name__}"})

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        return Handler


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class RLVREnvClient:
    """Stdlib client for :class:`RLVREnvServer` (usable from any trainer process)."""

    def __init__(self, base_url: str, *, token: str | None = None, timeout_s: float = 900.0):
        url = base_url.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http:// or https:// URL")
        self._url = url
        self._token = token
        self._timeout = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def __repr__(self) -> str:
        return f"RLVREnvClient({self._url!r}, token={'set' if self._token else 'unset'})"

    def _call(
        self, method: str, path: str, payload: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        headers = {"Accept": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(
            self._url + path, data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                raw = cast(IO[bytes], response).read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(4096).decode("utf-8", errors="replace")
            finally:
                exc.close()
            message = body
            with contextlib.suppress(ValueError):
                parsed: object = json.loads(body)
                if isinstance(parsed, dict):
                    error = cast(dict[str, object], parsed).get("error")
                    message = error if isinstance(error, str) else body
            raise RLVREnvError(_scrub(message, 300), exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RLVREnvError(f"env server unreachable: {type(exc).__name__}", 503) from None
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise RLVREnvError("env server response too large", 502)
        try:
            obj: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise RLVREnvError("env server returned invalid JSON", 502) from None
        if not isinstance(obj, dict):
            raise RLVREnvError("env server returned a non-object", 502)
        return cast(dict[str, object], obj)

    def health(self) -> dict[str, object]:
        return self._call("GET", "/env/health")

    def reset(self, task_id: str) -> dict[str, object]:
        return self._call("POST", "/env/reset", {"task_id": task_id})

    def step(self, env_id: str, action: object) -> dict[str, object]:
        return self._call("POST", "/env/step", {"env_id": env_id, "action": action})

    def score(self, env_id: str) -> dict[str, object]:
        return self._call("POST", "/env/score", {"env_id": env_id})

    def close(self, env_id: str) -> dict[str, object]:
        return self._call("DELETE", f"/env/{env_id}")


def _tool_call_id(call: object) -> str | None:
    if not isinstance(call, dict):
        return None
    call_id = cast(dict[str, object], call).get("id")
    return call_id if isinstance(call_id, str) else None


type PolicyFn = Callable[[Sequence[Mapping[str, object]]], object]


def verifiers_rollout_adapter(
    client: RLVREnvClient,
    task_id: str,
    policy: PolicyFn,
    *,
    max_turns: int | None = None,
) -> dict[str, object]:
    """Run one full verified multi-turn rollout and return a trainer-ready record.

    ``policy(messages)`` returns either assistant text (JSON action protocol)
    or an assistant message dict (``{"role": "assistant", "content": ...,
    "tool_calls": [...]}``). The return value has ``prompt``, ``completion``
    (OpenAI chat messages), ``reward`` (Witness-verified scalar), and ``info``
    (the full ``/env/score`` payload including the anti-vacuity audit).

    Exact integration hook (no ML dependency inside SwarmLab)::

        from swarmlab.rlvr import RLVREnvClient, verifiers_rollout_adapter
        env = RLVREnvClient("http://coordinator:18940")

        # prime-rl / verifiers: MultiTurnEnv.rollout override
        async def rollout(self, client, model, prompt, answer, task, info, **kw):
            def policy(msgs):
                r = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS)
                return r.choices[0].message.model_dump()
            out = await asyncio.to_thread(verifiers_rollout_adapter, env, task, policy)
            return out["completion"], {"reward": out["reward"], **out["info"]}

        # verl: AgentLoopBase.run -> same call, write out["reward"] into reward_tensor
    """
    reset = client.reset(task_id)
    env_id = cast(str, reset["env_id"])
    limit = max_turns or cast(int, reset.get("max_turns", 24))
    prompt: list[dict[str, object]] = [
        {"role": "system", "content": cast(str, reset["system_prompt"])},
        {"role": "user", "content": cast(str, reset["observation"])},
    ]
    completion: list[dict[str, object]] = []
    try:
        for _ in range(limit):
            reply = policy([*prompt, *completion])
            message: dict[str, object]
            if isinstance(reply, dict):
                message = dict(cast(dict[str, object], reply))
                message.setdefault("role", "assistant")
            else:
                message = {"role": "assistant", "content": str(reply)}
            completion.append(message)
            raw_calls = message.get("tool_calls")
            calls: list[object] = (
                list(cast(list[object], raw_calls)) if isinstance(raw_calls, list) else []
            )
            actions: list[tuple[str | None, object]] = []
            for call in calls:
                actions.append((_tool_call_id(call), call))
            if not actions:
                actions = [(None, message.get("content") or "")]
            done = False
            observations: list[str] = []
            for call_id, action in actions:
                result = client.step(env_id, action)
                observation = cast(str, result.get("observation", ""))
                if call_id is not None:
                    completion.append(
                        {"role": "tool", "tool_call_id": call_id, "content": observation}
                    )
                else:
                    observations.append(observation)
                done = bool(result.get("done"))
                if done:
                    break
            if observations:
                completion.append({"role": "user", "content": "\n\n".join(observations)})
            if done:
                break
        scored = client.score(env_id)
    finally:
        with contextlib.suppress(RLVREnvError):
            client.close(env_id)
    reward = scored.get("reward", 0.0)
    return {
        "task_id": task_id,
        "prompt": prompt,
        "completion": completion,
        "reward": float(reward) if isinstance(reward, (int, float)) else 0.0,
        "info": scored,
    }
