#!/usr/bin/env python3
"""Outer harness RSI loop: propose, evaluate, gate and promote ``HarnessPolicy`` changes.

Each generation asks a proposer tier for candidates, measures them interleaved with
the incumbent on the same train tasks and gates the paired deltas.
Only the best passing candidate reaches the sealed held-out evaluator. See
docs/HARNESS_RSI.md.

Live runs execute model-written code through the pack verifiers, which are not a
sandbox. Run inside a disposable guest, or state the reason with
``--allow-unsandboxed-reason``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import fcntl
import json
import math
import os
import queue
import random
import re
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any, Literal, Protocol, cast
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.adapters import cpu_perf_regression as cpu_pack
from swarmlab.adapters import oss_ticket_pack as ticket_pack
from swarmlab.adapters.cpu_perf_regression import list_tasks as list_cpu_tasks
from swarmlab.contracts import DEFAULT_HARNESS_POLICY, HarnessPolicy
from swarmlab.contracts.harness_policy import (
    harness_policy_guidance,
    loads_strict_json,
    read_regular_file,
    refuse_symlinks,
    write_file_atomic,
)
from swarmlab.rlvr.distill import DataRightsLane, classify_data_rights
from swarmlab.rsi.harness_rsi import (
    CPU_PACK,
    TICKET_PACK,
    HoldoutGateResult,
    RightsClass,
    RSIArchive,
    RSIGateConfig,
    RSIGenerationRecord,
    TaskObservation,
    append_line,
    build_proposer_messages,
    evaluate_holdout_gate,
    evaluate_train_gate,
    merge_rights,
    parse_candidate_proposals,
    score_observation,
)

type Message = dict[str, Any]
type Split = Literal["train", "held_out"]

DEFAULT_ROUTER_URL = "http://127.0.0.1:18960/v1/chat/completions"
TOKEN_ENV = "SWARMLAB_ROUTER_TOKEN"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_TEMPERATURE = 1.2
CPU_REPS = 9
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


class RouterError(RuntimeError):
    """The router call failed. The episode is unmeasured, not wrong."""


class VerifierError(RuntimeError):
    """The verifier itself failed. The episode is unmeasured, not wrong."""


class BudgetExhausted(RuntimeError):
    """The next call could exceed the USD cap."""


class Stopping(RuntimeError):
    """The loop is shutting down."""


# ---------------------------------------------------------------------------
# Model access
# ---------------------------------------------------------------------------


@dataclass
class Budget:
    """Hard USD cap over upper-bound reservations. Ambiguous calls stay charged."""

    cap_usd: float
    spent_usd: float = 0.0
    _reserved: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def reserve(self, amount: float) -> None:
        with self._lock:
            if self.spent_usd + self._reserved + amount > self.cap_usd:
                raise BudgetExhausted("budget exhausted")
            self._reserved += amount

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved)
            self.spent_usd += actual


@dataclass(frozen=True)
class Reply:
    content: str
    reasoning: str | None
    cost_usd: float
    meta: dict[str, Any] | None
    request_id: str


class Chat(Protocol):
    def __call__(
        self,
        tier: str,
        messages: Sequence[Message],
        *,
        affinity: str,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str,
        seed: int,
    ) -> Reply: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class RouterChat:
    """Bounded client for ``swarm_router_v2.py``. Never puts the token in an error."""

    def __init__(
        self,
        url: str,
        token: str,
        budget: Budget,
        price_per_mtok: tuple[float, float],
        *,
        timeout_s: float = 300.0,
        attempts: int = 6,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        parts = urlsplit(url)
        loopback = parts.hostname in ("127.0.0.1", "localhost", "::1")
        if parts.scheme != "https" and not (parts.scheme == "http" and loopback):
            raise ValueError("--router-url must be https, or http on loopback")
        if parts.username or parts.password:
            raise ValueError("--router-url must not contain credentials")
        self._url, self._token, self._budget = url, token, budget
        self._price, self._timeout_s = price_per_mtok, timeout_s
        self._attempts, self._sleep = attempts, sleep
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self._price[0] + completion_tokens * self._price[1]) / 1e6

    def __call__(
        self,
        tier: str,
        messages: Sequence[Message],
        *,
        affinity: str,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str,
        seed: int,
    ) -> Reply:
        payload: dict[str, Any] = {
            "model": tier,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        if reasoning_effort != "none":
            payload["reasoning_effort"] = reasoning_effort
        body = json.dumps(payload, allow_nan=False).encode()
        # A byte-level tokenizer emits at most one token per byte.
        ceiling = self._cost(len(body) + 1024, max_tokens)
        failure = "no attempt"
        charged = 0.0
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(min(20.0, 1.5**attempt + random.uniform(0.2, 1.0)))
            self._budget.reserve(ceiling)
            actual = ceiling
            try:
                raw = self._post(body, affinity)
                reply, actual = self._parse(raw, ceiling)
                return Reply(
                    reply.content, reply.reasoning, charged + actual, reply.meta, reply.request_id
                )
            except urllib.error.HTTPError as exc:
                exc.close()
                failure = f"HTTP {exc.code}"
                if exc.code in (429, 503) or (400 <= exc.code < 500 and exc.code != 408):
                    actual = 0.0
                if exc.code < 500 and exc.code not in (408, 429):
                    raise RouterError(failure) from None
            except (OSError, HTTPException, ValueError) as exc:
                failure = type(exc).__name__
            finally:
                self._budget.settle(ceiling, actual)
            charged += actual
        raise RouterError(f"router failed after {self._attempts} attempts: {failure}")

    def _post(self, body: bytes, affinity: str) -> bytes:
        request = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._token}",
                "X-Session-Affinity": affinity,
            },
        )
        with self._opener.open(request, timeout=self._timeout_s) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("response too large")
        return raw

    def _parse(self, raw: bytes, ceiling: float) -> tuple[Reply, float]:
        data: Any = json.loads(raw)
        try:
            message = data["choices"][0]["message"]
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content")
            raw_usage: Any = data.get("usage") or {}
            meta = data.get("swarmlab_meta")
            request_id = str(data.get("id") or "")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ValueError("malformed completion") from None
        if not isinstance(content, str) or not isinstance(raw_usage, dict):
            raise ValueError("malformed completion")
        usage = cast(dict[str, Any], raw_usage)
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        # Pool routes report a token cost near zero, so price the tokens as well.
        cost = ceiling
        if (
            isinstance(prompt, int)
            and isinstance(completion, int)
            and prompt > 0
            and completion >= 0
        ):
            cost = self._cost(prompt, completion)
            reported = usage.get("cost")
            if isinstance(reported, (int, float)) and math.isfinite(reported):
                cost = max(cost, float(reported))
        return (
            Reply(
                content,
                reasoning if isinstance(reasoning, str) and reasoning else None,
                cost,
                cast(dict[str, Any], meta) if isinstance(meta, dict) else None,
                request_id,
            ),
            cost,
        )


# ---------------------------------------------------------------------------
# Tasks and grading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Grade:
    """One verifier result. ``value`` orders verified candidates within a task."""

    passed: bool
    summary: str
    speedup: float | None = None
    counterexamples: tuple[dict[str, object], ...] = ()

    @property
    def value(self) -> float:
        return self.speedup or 0.0


@dataclass(frozen=True)
class Task:
    pack: str
    task_id: str
    filename: str
    base: str
    prompt: str
    facts: str
    grade: Callable[[str], Grade]

    @property
    def continuous(self) -> bool:
        return self.pack == CPU_PACK


class Tasks(Protocol):
    def keys(self, split: Split) -> list[tuple[str, str]]: ...

    def open(
        self, pack: str, task_id: str, root: Path, *, allow_held_out: bool = False
    ) -> Task: ...


class VerifyLanes:
    """Give each verification its own CPU.

    bench.py pins itself to the lowest CPU it may use, so concurrent runs would
    otherwise time each other. A child inherits the affinity of the calling thread.
    """

    def __init__(self, lanes: int) -> None:
        self._cpus: queue.Queue[int] = queue.Queue()
        for cpu in sorted(os.sched_getaffinity(0), reverse=True)[: max(1, lanes)]:
            self._cpus.put(cpu)

    @contextlib.contextmanager
    def lane(self) -> Generator[None]:
        cpu = self._cpus.get()
        before = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, {cpu})
            yield
        finally:
            os.sched_setaffinity(0, before)
            self._cpus.put(cpu)


class PackTasks:
    """The two fast packs. Held-out tasks open only with ``allow_held_out=True``."""

    def __init__(self, lanes: VerifyLanes) -> None:
        self._lanes = lanes

    def keys(self, split: Split) -> list[tuple[str, str]]:
        tickets = ticket_pack.TRAIN if split == "train" else ticket_pack.HELD_OUT
        return [(CPU_PACK, t.task_id) for t in list_cpu_tasks(split)] + [
            (TICKET_PACK, t) for t in tickets
        ]

    def open(self, pack: str, task_id: str, root: Path, *, allow_held_out: bool = False) -> Task:
        if pack == CPU_PACK:
            return self._open_cpu(task_id, root / "task", allow_held_out)
        if pack == TICKET_PACK:
            return self._open_ticket(task_id, root / "repo", allow_held_out)
        raise ValueError("unknown pack")

    def _open_cpu(self, task_id: str, root: Path, allow_held_out: bool) -> Task:
        cpu_pack.materialize_task(task_id, root, allow_held_out=allow_held_out)
        base = (root / "target.py").read_text(encoding="utf-8")
        tests = (root / "test_public.py").read_text(encoding="utf-8")

        def grade(source: str) -> Grade:
            with self._lanes.lane():
                result = cpu_pack.verify_candidate(
                    root, source, reps=CPU_REPS, paired=True, expected_task_id=task_id
                )
            if result.infra_error is not None:
                raise VerifierError(f"verifier failed: {result.infra_error}")
            if result.verdict == "pass" and result.speedup is not None:
                if result.improved:
                    return Grade(True, f"accepted, speedup {result.speedup:.3f}x", result.speedup)
                return Grade(
                    False,
                    f"correct, but the speedup of {result.speedup:.3f}x is not a reliable "
                    "improvement (need a median of 1.15x and a lower quartile above 1.05x)",
                    result.speedup,
                )
            stage = "hidden checks" if result.public_passed else "public tests"
            detail = f" ({result.error})" if result.error else ""
            return Grade(False, f"{stage} failed{detail}")

        return Task(
            CPU_PACK,
            task_id,
            "target.py",
            base,
            "Make `solve` in `target.py` as fast as possible. Keep its signature, exact ordered "
            "output and immutable inputs. Allowed imports: collections, bisect, heapq, itertools, "
            "math, statistics, array, functools. No I/O, private names or attribute assignment.\n\n"
            f"=== target.py ===\n```python\n{base}```\n\n"
            f"=== test_public.py ===\n```python\n{tests}```",
            "Score rises with the logarithm of the measured speedup.",
            grade,
        )

    def _open_ticket(self, task_id: str, root: Path, allow_held_out: bool) -> Task:
        ticket_pack.materialize_ticket(task_id, root, allow_held_out=allow_held_out)
        filename = f"{task_id}.py"
        files = {
            name: (root / name).read_text(encoding="utf-8")
            for name in ("ticket.json", filename, "public.py", "regression.py")
        }
        base = files[filename]

        def grade(source: str) -> Grade:
            with self._lanes.lane():
                result = ticket_pack.verify_visible_cases(
                    task_id, source, allow_held_out=allow_held_out
                )
                if result.passed:
                    result = ticket_pack.verify_ticket_patch(
                        task_id, unified(filename, base, source), allow_held_out=allow_held_out
                    )
            if result.infra_error is not None:
                raise VerifierError(f"verifier failed: {result.infra_error}")
            if result.failures:
                suites = ", ".join(sorted({str(f["suite"]) for f in result.failures}))
                return Grade(False, f"visible {suites} cases failed", None, result.failures)
            if result.passed:
                return Grade(True, "accepted")
            return Grade(False, "visible cases passed, but hidden edge cases failed")

        ticket = json.loads(files["ticket.json"])
        sections = "\n\n".join(f"=== {name} ===\n```\n{text}```" for name, text in files.items())
        return Task(
            TICKET_PACK,
            task_id,
            filename,
            base,
            f"Fix the root cause of this ticket. Change only `{filename}`. The result is checked "
            f"on hidden edge cases. No I/O or private names.\n\n{sections}",
            f"Ticket: {ticket['title']}. {ticket['description']}",
            grade,
        )


def unified(filename: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            f"a/{filename}",
            f"b/{filename}",
        )
    )


def hotspots(source: str) -> str:
    """Static loop-nesting summary, deepest first."""
    try:
        tree = ast.parse(source)
        found: list[tuple[int, int, str]] = []
        stack: list[tuple[ast.AST, int]] = [(tree, 0)]
        while stack:
            node, depth = stack.pop()
            if isinstance(node, (ast.For, ast.While, ast.comprehension)):
                depth += 1
                line = node.target.lineno if isinstance(node, ast.comprehension) else node.lineno
                kind = "comprehension" if isinstance(node, ast.comprehension) else "loop"
                found.append((depth, line, kind))
            stack.extend((child, depth) for child in ast.iter_child_nodes(node))
    except (SyntaxError, ValueError, RecursionError):
        return "The file does not parse."
    rows = [f"line {n}: {kind}, nesting depth {d}" for d, n, kind in sorted(found, reverse=True)]
    return "\n".join(rows[:8]) or "No explicit loops. Look at the cost of the calls."


def clip(text: str, limit: int) -> str:
    """Keep the head and tail of ``text`` within ``limit`` UTF-8 bytes."""
    data = text.encode("utf-8", "replace")
    if len(data) <= limit:
        return text
    marker = b"\n[truncated]\n"
    room = limit - len(marker)
    head, tail = data[: room - room // 2], data[len(data) - room // 2 :]
    return (head + marker + tail).decode("utf-8", "ignore")


def extract_code(text: str) -> str | None:
    """Last non-empty Python block, or None."""
    for block in reversed(cast(list[str], CODE_BLOCK.findall(text))):
        if block.strip():
            code = block.rstrip() + "\n"
            try:
                code.encode("utf-8")
            except UnicodeEncodeError:
                return None
            return code
    return None


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeResult:
    observation: TaskObservation
    row: dict[str, Any]


def opening_messages(task: Task, policy: HarnessPolicy) -> list[Message]:
    system = (
        "You are a senior Python engineer. Reply with one complete ```python code block that "
        f"holds the full new content of `{task.filename}`. Each reply is verified independently."
    )
    guidance = harness_policy_guidance(policy)
    user = task.prompt
    if policy.turn0_brief_enabled:
        brief = f"{task.facts}\nLoop structure:\n{hotspots(task.base)}"
        user = f"Brief:\n{brief[: policy.turn0_max_chars]}\n\n{user}"
    return [
        {"role": "system", "content": f"{system}\n{guidance}" if guidance else system},
        {"role": "user", "content": user},
    ]


def feedback(task: Task, policy: HarnessPolicy, turn: int, code: str | None, grade: Grade) -> str:
    parts = [f"Turn {turn}: {grade.summary}."]
    if code is not None:
        if policy.feedback_style == "diagnostic_diff":
            parts.append(
                "Your change against the original:\n" + unified(task.filename, task.base, code)
            )
        elif policy.feedback_style == "bottleneck_guided":
            parts.append("Loop structure of your version:\n" + hotspots(code))
        elif policy.feedback_style == "counterexample_focused":
            if grade.counterexamples:
                cases = "\n".join(json.dumps(c, sort_keys=True) for c in grade.counterexamples[:5])
                parts.append("Failing visible cases:\n" + cases)
            elif not grade.passed:
                parts.append("Construct the smallest input that breaks your version, then fix it.")
    parts.append("Improve it further." if grade.passed else "Correct it.")
    # The instruction must survive truncation, so it is added after clipping.
    tail = f"\nReturn the complete `{task.filename}` in one ```python block."
    return clip("\n".join(parts), policy.tool_output_bytes - len(tail.encode())) + tail


def merge_provenance(metas: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    """One attribution for the episode. Any missing or mixed turn removes verification."""
    known = [m for m in metas if m is not None]
    rights = {str(m.get("rights_class")) for m in known}
    models = {(m.get("served_model"), m.get("provider_model")) for m in known}
    verified = (
        bool(known)
        and len(known) == len(metas)
        and len(models) == 1
        and all(m.get("provider_model_verified") is True for m in known)
    )
    merged: RightsClass
    if "closed_frontier_quarantined" in rights:
        merged = "closed_frontier_quarantined"
    elif verified and rights == {"open_weight_oss"}:
        merged = "open_weight_oss"
    else:
        merged = "unverified_quarantined"
    served, provider = next(iter(models)) if len(models) == 1 else ("unknown", "unknown")
    return {
        "served_model": str(served or "unknown"),
        "provider_model": str(provider or "unknown"),
        "provider_model_verified": verified,
        "rights_class": merged,
    }


def proposer_provenance(meta: dict[str, Any] | None) -> tuple[str, RightsClass]:
    """Model name and rights of one proposer reply. Model names count as evidence too."""
    provenance = merge_provenance([meta])
    lane = classify_data_rights(provenance)
    rights: RightsClass = "unverified_quarantined"
    if lane == DataRightsLane.RED:
        rights = "closed_frontier_quarantined"
    elif lane == DataRightsLane.GREEN:
        rights = "open_weight_oss"
    return str(provenance["provider_model"])[:200], rights


def run_episode(
    task: Task,
    policy: HarnessPolicy,
    seed: int,
    split: Split,
    chat: Chat,
    *,
    eval_tier: str,
    escalate_tier: str,
    config: RSIGateConfig,
    policy_rights: RightsClass = "unverified_quarantined",
    stopping: Callable[[], bool] = lambda: False,
) -> EpisodeResult:
    """Run one multi-turn episode with every policy lever applied.

    The policy text is part of the exported prompt, so ``policy_rights`` limits the
    rights of the row.
    """
    started = time.monotonic()
    episode_id = f"hrsi-{uuid.uuid4().hex}"
    messages = opening_messages(task, policy)
    trace: list[Message] = [dict(m) for m in messages]
    metas: list[dict[str, Any] | None] = []
    request_ids: list[str] = []
    best: tuple[str, Grade] | None = None
    progress = 0.0
    turns = accepted = failures = stall = refinements = 0
    cost = 0.0
    escalated = False
    error = ""

    for turn in range(1, policy.max_turns + 1):
        if stopping():
            raise Stopping
        if policy.escalate_model_on_stall and not escalated:
            late = best is None and turn >= policy.escalation_turn
            if late or stall >= policy.stall_patience:
                escalated, stall = True, 0
        if stall >= policy.stall_patience:
            break
        try:
            reply = chat(
                escalate_tier if escalated else eval_tier,
                messages,
                affinity=episode_id,
                temperature=min(
                    MAX_TEMPERATURE, policy.temperature + policy.retry_temperature_bump * failures
                ),
                max_tokens=policy.max_tokens,
                reasoning_effort=policy.reasoning_effort,
                seed=seed,
            )
        except RouterError as exc:
            # A verified candidate stays valid when a later refinement call fails.
            error = "" if best else str(exc)
            break
        turns = turn
        cost += reply.cost_usd
        metas.append(reply.meta)
        if reply.request_id:
            request_ids.append(reply.request_id)
        messages.append({"role": "assistant", "content": reply.content or "(empty reply)"})
        traced: Message = {"role": "assistant", "content": reply.content}
        if reply.reasoning:
            traced["reasoning_content"] = reply.reasoning
        if reply.meta and reply.meta.get("served_model"):
            traced["model"] = reply.meta["served_model"]
        trace.append(traced)

        code = extract_code(reply.content)
        try:
            grade = task.grade(code) if code else Grade(False, "no ```python block found")
        except VerifierError as exc:
            best, error = None, str(exc)
            break
        if grade.passed and code:
            accepted += 1
            if best is None or grade.value > best[1].value:
                best = (code, grade)
                stall = 0
            else:
                stall += 1
        else:
            failures += 1
            # A correct but slow version is progress on a continuous task.
            stall = 0 if best is None and grade.value > progress else stall + 1
            progress = max(progress, grade.value)
        if best is not None:
            if (
                not task.continuous
                or not policy.continue_after_pass
                or refinements >= policy.refinement_turns
            ):
                break
            refinements += 1
        if turn == policy.max_turns:
            break
        note: Message = {"role": "user", "content": feedback(task, policy, turn, code, grade)}
        messages.append(note)
        trace.append(dict(note))

    if best is not None and accepted > 1:
        # The best of several noisy timings is biased upward. Measure the winner again.
        try:
            best = (best[0], task.grade(best[0]))
        except VerifierError as exc:
            best, error = None, str(exc)
    passed = best is not None and best[1].passed
    speedup = best[1].speedup if best else None
    observation = TaskObservation(
        pack=task.pack,
        task_id=task.task_id,
        seed=seed,
        split=split,
        policy_id=policy.policy_id,
        passed=passed,
        speedup=speedup,
        turns=turns,
        cost_usd=cost,
        latency_s=time.monotonic() - started,
        error=error,
        score=score_observation(
            task.pack, passed=passed, speedup=speedup, turns=turns, cost_usd=cost, config=config
        ),
    )
    provenance = merge_provenance(metas)
    solver_rights: RightsClass = provenance["rights_class"]
    row: dict[str, Any] = {
        "episode_id": episode_id,
        "attempt_id": episode_id,
        "request_id": request_ids[-1] if request_ids else episode_id,
        "request_ids": request_ids,
        "pack": task.pack,
        "task_id": task.task_id,
        "split": split,
        "seed": seed,
        "harness_policy_id": policy.policy_id,
        "verdict": "pass" if passed else "fail",
        "verified": passed,
        "improved": passed,
        "speedup": speedup,
        "score": observation.score,
        "turns": turns,
        "cost_usd": cost,
        "latency_s": round(observation.latency_s, 3),
        "diff": unified(task.filename, task.base, best[0]) if best else "",
        "messages": trace,
        "swarmlab_meta": metas,
        **provenance,
        "solver_rights_class": solver_rights,
        "harness_policy_rights_class": policy_rights,
        # Corpus tools classify a row by this field again, so it must cover the policy text.
        "rights_class": merge_rights([solver_rights, policy_rights]),
    }
    row["data_rights_lane"] = classify_data_rights(row).value
    return EpisodeResult(observation, row)


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopSettings:
    eval_tier: str
    escalate_tier: str
    proposer_tiers: tuple[str, ...]
    seeds: int
    candidates: int
    concurrency: int
    mode: Literal["live", "smoke"]
    unsandboxed_reason: str = ""


@dataclass(frozen=True)
class Proposer:
    tier: str
    model: str
    rights: RightsClass


class HarnessRSILoop:
    def __init__(
        self,
        archive: RSIArchive,
        tasks: Tasks,
        chat: Chat,
        budget: Budget,
        settings: LoopSettings,
        *,
        secret: str = "",
    ) -> None:
        self.archive, self.tasks, self.chat = archive, tasks, chat
        self.budget, self.settings = budget, settings
        self.stopping = False
        self._secret = secret
        self._lock = threading.Lock()
        self._rights: dict[str, RightsClass] = {}
        self._evidence: list[TaskObservation] = []
        self._episodes_path = archive.state_dir / "episodes.jsonl"
        self._status_path = archive.state_dir / "status.json"
        self._status: dict[str, Any] = {
            "schema": "swarmlab.harness-rsi-status.v1",
            "mode": settings.mode,
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(),
            "security_acceptance": False,
            "allow_unsandboxed_reason": settings.unsandboxed_reason,
            "train_episodes": 0,
            "train_passed": 0,
            "train_errors": 0,
            "promotions": 0,
        }
        incumbent = archive.initialize_incumbent(DEFAULT_HARNESS_POLICY)
        self.update_status(phase="starting", incumbent_policy_id=incumbent.policy_id)

    def update_status(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)
            self._write_status()

    def _write_status(self) -> None:
        self._status["updated_at"] = datetime.now(UTC).isoformat()
        self._status["budget"] = {
            "cap_usd": self.budget.cap_usd,
            "spent_usd": round(self.budget.spent_usd, 6),
        }
        data = json.dumps(self._status, indent=1, sort_keys=True, allow_nan=False) + "\n"
        write_file_atomic(self._status_path, data.encode())

    def _episode(
        self, policy: HarnessPolicy, pack: str, task_id: str, seed: int, split: Split
    ) -> EpisodeResult:
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="harness-rsi-") as tmp:
                task = self.tasks.open(pack, task_id, Path(tmp), allow_held_out=split == "held_out")
                return run_episode(
                    task,
                    policy,
                    seed,
                    split,
                    self.chat,
                    eval_tier=self.settings.eval_tier,
                    escalate_tier=self.settings.escalate_tier,
                    config=self.archive.config,
                    policy_rights=self._rights.get(policy.policy_id, "unverified_quarantined"),
                    stopping=lambda: self.stopping,
                )
        except (BudgetExhausted, Stopping):
            raise
        except Exception as exc:
            return EpisodeResult(
                TaskObservation(
                    pack=pack,
                    task_id=task_id,
                    seed=seed,
                    split=split,
                    policy_id=policy.policy_id,
                    passed=False,
                    turns=0,
                    cost_usd=0.0,
                    latency_s=time.monotonic() - started,
                    error=f"episode failed: {type(exc).__name__}",
                    score=0.0,
                ),
                {},
            )

    def _train_episode(
        self, policy: HarnessPolicy, pack: str, task_id: str, seed: int
    ) -> TaskObservation:
        result = self._episode(policy, pack, task_id, seed, "train")
        obs = result.observation
        with self._lock:
            if obs.passed:
                self._export(result.row)
            self._status["train_episodes"] += 1
            self._status["train_passed"] += obs.passed
            self._status["train_errors"] += bool(obs.error)
            self._write_status()
        return obs

    def _export(self, row: dict[str, Any]) -> None:
        if row.get("split") != "train" or row.get("verified") is not True:
            raise ValueError("only verified train episodes may be exported")
        line = json.dumps(row, ensure_ascii=True, allow_nan=False, sort_keys=True)
        if self._secret and self._secret in line:
            raise ValueError("episode contains the router token")
        append_line(self._episodes_path, line)

    def _map(
        self,
        policies: Sequence[HarnessPolicy],
        split: Split,
        run: Callable[[HarnessPolicy, str, str, int], TaskObservation],
    ) -> list[list[TaskObservation]]:
        """Run every policy on the same (task, seed) grid, interleaved across policies."""
        grid = [
            (pack, task_id, seed)
            for seed in range(self.settings.seeds)
            for pack, task_id in self.tasks.keys(split)
        ]
        with ThreadPoolExecutor(self.settings.concurrency) as pool:
            futures: list[list[Future[TaskObservation]]] = [[] for _ in policies]
            try:
                for pack, task_id, seed in grid:
                    for index, policy in enumerate(policies):
                        futures[index].append(pool.submit(run, policy, pack, task_id, seed))
                return [[f.result() for f in arm] for arm in futures]
            except BaseException:
                self.stopping = True
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def evaluate_train(self, policies: Sequence[HarnessPolicy]) -> list[list[TaskObservation]]:
        return self._map(policies, "train", self._train_episode)

    def sealed_holdout(
        self, incumbent: HarnessPolicy, candidate: HarnessPolicy
    ) -> HoldoutGateResult:
        """The only path that opens held-out tasks. Transcripts are dropped here."""

        def run(policy: HarnessPolicy, pack: str, task_id: str, seed: int) -> TaskObservation:
            return self._episode(policy, pack, task_id, seed, "held_out").observation

        try:
            left, right = self._map([incumbent, candidate], "held_out", run)
            return evaluate_holdout_gate(left, right, self.archive.config)
        except (BudgetExhausted, Stopping):
            raise
        except Exception as exc:
            raise RuntimeError(f"sealed holdout failed: {type(exc).__name__}") from None

    def propose(
        self, generation: int, incumbent: HarnessPolicy, observations: Sequence[TaskObservation]
    ) -> tuple[Proposer, list[tuple[str, HarnessPolicy]]]:
        """Ask the tiers in rotation until one returns a usable new candidate."""
        messages = build_proposer_messages(
            incumbent, self.archive.records(), observations, self.settings.candidates
        )
        seen = self.archive.seen_policy_ids()
        tiers = self.settings.proposer_tiers
        for offset in range(len(tiers)):
            tier = tiers[(generation + offset) % len(tiers)]
            try:
                reply = self.chat(
                    tier,
                    messages,
                    affinity=f"hrsi-proposer-{uuid.uuid4().hex}",
                    temperature=0.8,
                    max_tokens=8192,
                    reasoning_effort="medium",
                    seed=generation,
                )
            except RouterError:
                continue
            found = parse_candidate_proposals(
                reply.content, incumbent, seen, max_candidates=self.settings.candidates
            )
            if found:
                return Proposer(tier, *proposer_provenance(reply.meta)), found
        return Proposer("", "unknown", "unverified_quarantined"), []

    def _proposer_evidence(self, incumbent: HarnessPolicy) -> list[TaskObservation]:
        """Train results of the incumbent for the proposer. They never reach a gate."""
        known = self._evidence
        if (
            not known
            or known[0].policy_id != incumbent.policy_id
            or any(obs.error for obs in known)
        ):
            (self._evidence,) = self.evaluate_train([incumbent])
        return self._evidence

    def run_generation(self, generation: int) -> bool:
        """Run one generation. Returns False when it produced no candidate to test."""
        incumbent = self.archive.load_incumbent()
        self.update_status(
            phase="incumbent", generation=generation, incumbent_policy_id=incumbent.policy_id
        )
        self._rights = {incumbent.policy_id: self.archive.policy_rights(incumbent)}
        evidence = self._proposer_evidence(incumbent)
        self.update_status(phase="proposing")
        proposer, candidates = self.propose(generation, incumbent, evidence)
        if not candidates:
            self.update_status(phase="no_candidates")
            return False
        self.update_status(phase="candidates", candidates=[p.policy_id for _, p in candidates])
        rights = self.archive.proposal_rights(incumbent, proposer.rights)
        self._rights |= {policy.policy_id: rights for _, policy in candidates}
        # Measure the incumbent again, interleaved with the candidates: an outage then hits
        # every arm, and no gate reads scores that were seen or selected before.
        baseline, *arms = self.evaluate_train([incumbent, *(policy for _, policy in candidates)])
        self._evidence = baseline
        # Bonferroni: several candidates share one incumbent sample.
        config = self.archive.config.model_copy(
            update={"alpha": self.archive.config.alpha / len(candidates)}
        )
        gates = [evaluate_train_gate(baseline, arm, config) for arm in arms]
        winners = [i for i, gate in enumerate(gates) if gate.verdict == "PROMOTE"]
        chosen = max(winners, key=lambda i: gates[i].mean_delta, default=None)
        for index, ((name, policy), gate) in enumerate(zip(candidates, gates, strict=True)):
            holdout: HoldoutGateResult | None = None
            if index == chosen:
                self.update_status(phase="holdout")
                holdout = self.sealed_holdout(incumbent, policy)
            record = RSIGenerationRecord(
                generation=generation,
                name=name,
                proposer=proposer.tier,
                proposer_model=proposer.model,
                proposer_rights_class=proposer.rights,
                policy_rights_class=self._rights[policy.policy_id],
                incumbent_policy_id=incumbent.policy_id,
                candidate_policy_id=policy.policy_id,
                candidate_policy=policy,
                train_gate=gate,
                holdout_gate=holdout,
                created_at=datetime.now(UTC).isoformat(),
            )
            if index != chosen or record.holdout_verdict == "FAIL":
                self.archive.append(record)
                continue
            # Writes the archive record itself, before it changes any policy.
            self.archive.promote_incumbent(record)
            with self._lock:
                self._status["promotions"] += 1
        self.update_status(
            phase="idle",
            candidates=[],
            incumbent_policy_id=self.archive.load_incumbent().policy_id,
            last_generation={
                "generation": generation,
                "proposer": proposer.tier,
                "train_verdicts": {
                    policy.policy_id: gate.verdict
                    for (_, policy), gate in zip(candidates, gates, strict=True)
                },
                "holdout_policy_id": None if chosen is None else candidates[chosen][1].policy_id,
            },
        )
        return True

    def run(self, generations: int | None, *, idle_s: float = 60.0) -> str:
        """Run ``generations`` (None: until stopped) and return the stop reason."""
        records = self.archive.records()
        generation = records[-1].generation + 1 if records else 0
        done = 0
        reason = "generations complete"
        try:
            while generations is None or done < generations:
                productive = self.run_generation(generation)
                generation, done = generation + 1, done + 1
                if generations is None and not productive:
                    time.sleep(idle_s)
        except BudgetExhausted:
            reason = "budget exhausted"
        except (KeyboardInterrupt, Stopping):
            reason = "interrupted"
        except Exception:
            self.update_status(phase="stopped", stop_reason="failed")
            raise
        self.update_status(phase="stopped", stop_reason=reason)
        return reason


# ---------------------------------------------------------------------------
# Offline smoke
# ---------------------------------------------------------------------------

_SMOKE_STRATEGY = "Replace nested scans with an index."


class SmokeTasks:
    """Synthetic tasks in the shape of both packs. Nothing is executed."""

    def keys(self, split: Split) -> list[tuple[str, str]]:
        count = 8 if split == "train" else 4
        return [
            (pack, f"smoke-{split}-{i}") for pack in (CPU_PACK, TICKET_PACK) for i in range(count)
        ]

    def open(self, pack: str, task_id: str, root: Path, *, allow_held_out: bool = False) -> Task:
        if "held_out" in task_id and not allow_held_out:
            raise ValueError("held out")

        def grade(source: str) -> Grade:
            match = re.search(r"LEVEL = (\d+)", source)
            level = int(match[1]) if match else 0
            if pack == TICKET_PACK:
                return Grade(level > 0, "accepted" if level else "failed")
            return Grade(level > 1, f"speedup {level}x", float(level) if level else None)

        return Task(pack, task_id, "target.py", "LEVEL = 0\n", f"Task {task_id}", "Smoke.", grade)


def smoke_chat(
    tier: str,
    messages: Sequence[Message],
    *,
    affinity: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    seed: int,
) -> Reply:
    """Deterministic model: the scripted strategy makes the solver faster."""
    if affinity.startswith("hrsi-proposer-"):
        content = json.dumps(
            {
                "candidates": [
                    {"name": "indexed", "patch": {"system_strategy": _SMOKE_STRATEGY}},
                    {"name": "warmer", "patch": {"temperature": 0.3 + seed % 80 / 100}},
                ]
            }
        )
    else:
        level = 8 if _SMOKE_STRATEGY in messages[0]["content"] else 2
        content = f"```python\nLEVEL = {level}\n```"
    return Reply(content, None, 0.0, None, "")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _usd(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return value


def _price(text: str) -> tuple[float, float]:
    parts = text.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected IN,OUT")
    price = (_usd(parts[0]), _usd(parts[1]))
    if min(price) <= 0:
        raise argparse.ArgumentTypeError("prices must be positive")
    return price


def _tiers(text: str) -> tuple[str, ...]:
    tiers = tuple(part.strip() for part in text.split(",") if part.strip())
    if not tiers:
        raise argparse.ArgumentTypeError("expected at least one tier")
    return tiers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--live-policy-out", type=Path, help="Written only on promotion.")
    parser.add_argument("--router-url", default=DEFAULT_ROUTER_URL)
    parser.add_argument("--token-file", type=Path, help=f"Defaults to ${TOKEN_ENV}.")
    parser.add_argument("--eval-tier", default="tier:frontier-anth")
    parser.add_argument("--escalate-tier", default="tier:frontier-oai")
    parser.add_argument(
        "--proposer-tiers", type=_tiers, default=("tier:frontier-anth", "tier:frontier-oai")
    )
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--generations", type=_positive_int, default=1)
    length.add_argument("--daemon", action="store_true", help="Run until stopped or out of budget.")
    parser.add_argument("--max-budget-usd", type=_usd, default=25.0, help="Cap per invocation.")
    parser.add_argument(
        "--price-ceiling",
        type=_price,
        default=(8.0, 40.0),
        metavar="IN,OUT",
        help="USD per 1M prompt,completion tokens, applied to every call (default: 8,40).",
    )
    parser.add_argument("--concurrency", type=_positive_int, default=8)
    parser.add_argument("--verify-lanes", type=_positive_int, default=4)
    parser.add_argument(
        "--seeds", type=_positive_int, default=1, help="Paired repeats of every task."
    )
    parser.add_argument("--candidates-per-gen", type=_positive_int, default=2)
    parser.add_argument(
        "--allow-unsandboxed-reason",
        default="",
        help="Required for live runs: why model-written code may run on this host.",
    )
    parser.add_argument(
        "--dry-run-smoke", action="store_true", help="Offline run with a scripted model and tasks."
    )
    return parser


def _load_token(path: Path | None) -> str:
    raw = (
        os.environ.get(TOKEN_ENV, "")
        if path is None
        else read_regular_file(path.absolute(), max_bytes=4096).decode("ascii")
    )
    token = raw.strip()
    if not re.fullmatch(r"[!-~]{8,}", token):
        raise ValueError(f"a router token is required (--token-file or ${TOKEN_ENV})")
    return token


@contextlib.contextmanager
def _exclusive(state_dir: Path) -> Generator[None]:
    path = state_dir / "lock"
    refuse_symlinks(path)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another loop is using this state directory") from None
        yield
    finally:
        os.close(fd)


def _check_mode(state_dir: Path, mode: str) -> None:
    """Scripted smoke results must never mix with live evidence."""
    try:
        raw = read_regular_file(state_dir / "status.json", max_bytes=1 << 20)
    except FileNotFoundError:
        return
    status = loads_strict_json(raw.decode("utf-8"))
    if not isinstance(status, dict) or cast(dict[str, object], status).get("mode") != mode:
        raise ValueError(f"state directory was not created by a {mode} run")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    smoke = bool(args.dry_run_smoke)
    mode: Literal["live", "smoke"] = "smoke" if smoke else "live"
    state_dir = cast(Path, args.state_dir).absolute()
    live_out = cast(Path | None, args.live_policy_out)
    live_out = live_out.absolute() if live_out is not None else None
    reason = str(args.allow_unsandboxed_reason).strip()
    try:
        if smoke and live_out and not live_out.resolve().is_relative_to(state_dir.resolve()):
            raise ValueError("a smoke run may write --live-policy-out only inside --state-dir")
        if not smoke and not reason:
            raise ValueError(
                "live runs execute model-written code: pass --allow-unsandboxed-reason"
            )
        budget = Budget(args.max_budget_usd)
        token = "" if smoke else _load_token(args.token_file)
        chat: Chat = (
            smoke_chat if smoke else RouterChat(args.router_url, token, budget, args.price_ceiling)
        )
        tasks: Tasks = SmokeTasks() if smoke else PackTasks(VerifyLanes(args.verify_lanes))
        archive = RSIArchive(state_dir, live_policy_out=live_out)
        with _exclusive(state_dir):
            _check_mode(state_dir, mode)
            loop = HarnessRSILoop(
                archive,
                tasks,
                chat,
                budget,
                LoopSettings(
                    eval_tier=args.eval_tier,
                    escalate_tier=args.escalate_tier,
                    proposer_tiers=args.proposer_tiers,
                    seeds=args.seeds,
                    candidates=args.candidates_per_gen,
                    concurrency=args.concurrency,
                    mode=mode,
                    unsandboxed_reason=reason,
                ),
                secret=token,
            )
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, signal.default_int_handler)
            stop_reason = loop.run(None if args.daemon else args.generations)
            records = archive.records()
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "stop_reason": stop_reason,
                        "incumbent_policy_id": archive.load_incumbent().policy_id,
                        "records": len(records),
                        "promoted": sum(r.promoted for r in records),
                        "spent_usd": round(budget.spent_usd, 6),
                    },
                    sort_keys=True,
                )
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
