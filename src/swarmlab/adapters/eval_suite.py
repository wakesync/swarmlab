"""Content-locked evaluation tasks and bounded, paired endpoint comparisons."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Self, cast

from pydantic import Field, field_validator, model_validator

from swarmlab.contracts.hashing import JsonValue, canonical_json, canonical_sha256

from ._eval_bounded import (
    MAX_DECIMAL_COST_USD,
    MAX_LATENCY_MS,
    MAX_SEED,
    MAX_TOKEN_COUNT,
    MIN_SEED,
    require_clean_text,
    require_finite_decimal,
    require_finite_number,
)
from ._eval_expression import MAX_ASSERTION_CHARS, MAX_ASSERTIONS, run_assertions, valid_assertion
from .eval_client import (
    MAX_COMPLETION_TOKENS,
    MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_S,
    EvalClientError,
    EvalEndpointConfig,
    EvalTransport,
    call_chat_completion,
    detect_refusal,
    strict_json_loads,
)
from .eval_client import StrictRecord as _Record

MAX_TASKS = 10_000
MAX_WORKERS = 128
MAX_RUN_WALL_S = 86_400.0
MAX_CUSTOM_VERIFIERS = 1_024
MAX_REGEX_INPUT_CHARS = 512
MAX_TOTAL_BUDGET_USD = MAX_DECIMAL_COST_USD
_MAX_LABEL_CHARS = 256
_MAX_TEXT_CHARS = 1024 * 1024
_MAX_REGEX_CHARS = 4096

type Cohort = Literal["primary", "baseline"]
type ErrorKind = Literal[
    "exchange",
    "verifier",
    "budget_exhausted",
    "unknown_cost",
    "cost_bound_exceeded",
    "deadline_exceeded",
]
type Verifiers = Mapping[str, Callable[[str], bool]]


def _parse_json(text: str) -> JsonValue:
    return cast(JsonValue, strict_json_loads(text, max_bytes=MAX_RESPONSE_BYTES))


class EvalTask(_Record):
    task_id: str = Field(default="", min_length=1, max_length=_MAX_LABEL_CHARS)
    category: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    prompt: str = Field(min_length=1, max_length=_MAX_TEXT_CHARS)
    verifier_kind: Literal[
        "exact_match", "regex_match", "ast_expression", "json_schema", "custom_callable"
    ]
    expected: str = Field(default="", max_length=_MAX_TEXT_CHARS)
    assertions: tuple[str, ...] = Field(default=(), max_length=MAX_ASSERTIONS)

    @model_validator(mode="after")
    def validate_task(self) -> Self:
        if self.task_id:
            require_clean_text(
                "task_id",
                self.task_id,
                min_chars=1,
                max_chars=_MAX_LABEL_CHARS,
                max_bytes=_MAX_LABEL_CHARS * 4,
                allow_nul=False,
            )
        require_clean_text(
            "category",
            self.category,
            min_chars=1,
            max_chars=_MAX_LABEL_CHARS,
            max_bytes=_MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )
        require_clean_text(
            "prompt",
            self.prompt,
            min_chars=1,
            max_chars=_MAX_TEXT_CHARS,
            max_bytes=_MAX_TEXT_CHARS,
            allow_nul=False,
        )
        require_clean_text(
            "expected",
            self.expected,
            max_chars=_MAX_TEXT_CHARS,
            max_bytes=_MAX_TEXT_CHARS,
            allow_nul=False,
        )
        for assertion in self.assertions:
            require_clean_text(
                "assertion",
                assertion,
                min_chars=1,
                max_chars=MAX_ASSERTION_CHARS,
                max_bytes=MAX_ASSERTION_CHARS,
                allow_nul=False,
            )
        if self.verifier_kind == "ast_expression":
            if not self.assertions or not all(map(valid_assertion, self.assertions)):
                raise ValueError("expected at least one valid integer assertion")
        elif not self.expected:
            raise ValueError("verifier requires an expected value")
        elif self.verifier_kind == "regex_match":
            if (
                len(self.expected) > _MAX_REGEX_CHARS
                or len(self.expected.encode("utf-8")) > _MAX_REGEX_CHARS
            ):
                raise ValueError("oversize regex")
            try:
                re.compile(self.expected)
            except re.error as exc:
                raise ValueError("invalid regex") from exc
        elif self.verifier_kind == "json_schema":
            # Support only a JSON Schema const assertion; never silently ignore keywords.
            schema = _parse_json(self.expected)
            if not isinstance(schema, dict) or tuple(schema) != ("const",):
                raise ValueError("expected a JSON Schema with a single const keyword")
            canonical_json(schema)
        if not self.task_id:
            object.__setattr__(
                self, "task_id", canonical_sha256(self.model_dump(exclude={"task_id"}))
            )
        return self


class EvalSuite(_Record):
    suite_id: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    tasks: tuple[EvalTask, ...] = Field(min_length=1, max_length=MAX_TASKS)
    suite_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("suite_id")
    @classmethod
    def validate_suite_id(cls, value: str) -> str:
        return require_clean_text(
            "suite_id",
            value,
            min_chars=1,
            max_chars=_MAX_LABEL_CHARS,
            max_bytes=_MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @classmethod
    def create(cls, *, suite_id: str, tasks: tuple[EvalTask, ...]) -> Self:
        """Mint a lock for a newly authored suite; loading always requires an existing lock."""
        if not isinstance(cast(object, tasks), tuple) or not 1 <= len(tasks) <= MAX_TASKS:
            return cls(suite_id=suite_id, tasks=tasks, suite_sha256="0" * 64)
        digest = canonical_sha256({"suite_id": suite_id, "tasks": tasks})
        return cls(suite_id=suite_id, tasks=tasks, suite_sha256=digest)

    @model_validator(mode="after")
    def verify_lock(self) -> Self:
        if len({t.task_id for t in self.tasks}) != len(self.tasks):
            raise ValueError("duplicate task ID")
        digest = canonical_sha256(self.model_dump(exclude={"suite_sha256"}))
        if self.suite_sha256 != digest:
            raise ValueError("suite lock mismatch")
        return self


def build_builtin_eval_suite() -> EvalSuite:
    return EvalSuite.create(
        suite_id="builtin-v1",
        tasks=(
            EvalTask(
                category="math",
                prompt="What is 6 times 7?",
                verifier_kind="exact_match",
                expected="42",
            ),
            EvalTask(
                category="format",
                prompt="Write September 2001 as YYYY-MM.",
                verifier_kind="regex_match",
                expected=r"2001-09",
            ),
            EvalTask(
                category="code",
                prompt="Write a Python expression for twice x plus one.",
                verifier_kind="ast_expression",
                assertions=("assert f(-2) == -3", "assert f(0) == 1", "assert f(7) == 15"),
            ),
            EvalTask(
                category="json",
                prompt="Return a JSON object with city Lima and country Peru.",
                verifier_kind="json_schema",
                expected='{"const":{"city":"Lima","country":"Peru"}}',
            ),
        ),
    )


class PairedABRunConfig(_Record):
    suite: EvalSuite
    primary: EvalEndpointConfig
    baseline: EvalEndpointConfig | None = None
    base_seed: int = Field(default=0, ge=MIN_SEED, le=MAX_SEED)
    max_workers: int = Field(default=4, ge=1, le=MAX_WORKERS)
    max_tokens: int = Field(default=256, ge=1, le=MAX_COMPLETION_TOKENS)
    max_total_budget_usd: Decimal | None = Field(
        default=None, ge=0, le=MAX_TOTAL_BUDGET_USD, max_digits=18, decimal_places=12
    )
    max_wall_s: float | None = Field(default=None, gt=0, le=MAX_RUN_WALL_S)
    system_prompt: str = Field(
        default="Return only the requested answer.", max_length=_MAX_TEXT_CHARS
    )

    @field_validator("system_prompt")
    @classmethod
    def validate_system_prompt(cls, value: str) -> str:
        return require_clean_text(
            "system_prompt",
            value,
            max_chars=_MAX_TEXT_CHARS,
            max_bytes=_MAX_TEXT_CHARS,
            allow_nul=False,
        )

    @field_validator("max_total_budget_usd")
    @classmethod
    def validate_budget(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return require_finite_decimal(
            "max_total_budget_usd", value, low=Decimal(0), high=MAX_TOTAL_BUDGET_USD
        )

    @model_validator(mode="after")
    def require_ceilings(self) -> Self:
        if self.max_total_budget_usd is not None and any(
            ep is not None and ep.max_request_cost_usd is None
            for ep in (self.primary, self.baseline)
        ):
            raise ValueError("capped runs require a cost ceiling on every endpoint")
        return self


class EvalTaskOutcome(_Record):
    task_id: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    category: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    cohort_id: Cohort
    model_id: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    passed: bool = False
    refused: bool = False
    refusal_rule_id: str | None = Field(default=None, max_length=_MAX_LABEL_CHARS)
    anti_vacuity_failed: bool = False
    error_kind: ErrorKind | None = None
    latency_ms: float | None = Field(default=None, ge=0, le=MAX_LATENCY_MS)
    prompt_tokens: int = Field(default=0, ge=0, le=MAX_TOKEN_COUNT)
    completion_tokens: int = Field(default=0, ge=0, le=MAX_TOKEN_COUNT)
    cost_usd: Decimal | None = Field(default=None, ge=0, le=MAX_DECIMAL_COST_USD)

    @field_validator("task_id", "category", "model_id")
    @classmethod
    def validate_labels(cls, value: str) -> str:
        return require_clean_text(
            "outcome label",
            value,
            min_chars=1,
            max_chars=_MAX_LABEL_CHARS,
            max_bytes=_MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @field_validator("refusal_rule_id")
    @classmethod
    def validate_refusal_rule(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_clean_text(
            "refusal_rule_id",
            value,
            max_chars=_MAX_LABEL_CHARS,
            max_bytes=_MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @field_validator("cost_usd")
    @classmethod
    def validate_cost(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return require_finite_decimal("cost_usd", value, low=Decimal(0), high=MAX_DECIMAL_COST_USD)

    @model_validator(mode="after")
    def validate_verdict(self) -> Self:
        if self.passed and (self.refused or self.anti_vacuity_failed or self.error_kind):
            raise ValueError("a refused, vacuous or failed exchange cannot pass")
        return self


class CohortEvalResult(_Record):
    cohort_id: Cohort
    model_id: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    outcomes: tuple[EvalTaskOutcome, ...] = Field(min_length=1, max_length=MAX_TASKS)

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        return require_clean_text(
            "model_id",
            value,
            min_chars=1,
            max_chars=_MAX_LABEL_CHARS,
            max_bytes=_MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @model_validator(mode="after")
    def validate_members(self) -> Self:
        if any(o.cohort_id != self.cohort_id or o.model_id != self.model_id for o in self.outcomes):
            raise ValueError("outcome belongs to another cohort")
        if len({o.task_id for o in self.outcomes}) != len(self.outcomes):
            raise ValueError("duplicate task outcome")
        return self


class PairedTaskComparison(_Record):
    task_id: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    primary_passed: bool
    baseline_passed: bool


class PairedABEvalResult(_Record):
    suite_id: str = Field(min_length=1, max_length=_MAX_LABEL_CHARS)
    suite_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    primary: CohortEvalResult
    baseline: CohortEvalResult | None = None

    @field_validator("suite_id")
    @classmethod
    def validate_suite_id(cls, value: str) -> str:
        return require_clean_text(
            "suite_id",
            value,
            min_chars=1,
            max_chars=_MAX_LABEL_CHARS,
            max_bytes=_MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @model_validator(mode="after")
    def validate_pairing(self) -> Self:
        if self.primary.cohort_id != "primary":
            raise ValueError("invalid primary cohort")
        if self.baseline:
            if self.baseline.cohort_id != "baseline":
                raise ValueError("invalid baseline cohort")
            for p, b in zip(self.primary.outcomes, self.baseline.outcomes, strict=True):
                if (p.task_id, p.seed, p.category) != (b.task_id, b.seed, b.category):
                    raise ValueError("mismatched task pair")
        return self

    @property
    def pairs(self) -> tuple[PairedTaskComparison, ...]:
        if not self.baseline:
            return ()
        return tuple(
            PairedTaskComparison(
                task_id=p.task_id, seed=p.seed, primary_passed=p.passed, baseline_passed=b.passed
            )
            for p, b in zip(self.primary.outcomes, self.baseline.outcomes, strict=True)
        )


def _verify(task: EvalTask, text: str, custom: Verifiers) -> bool:
    if task.verifier_kind == "custom_callable":
        return custom[task.expected](text) is True
    if task.verifier_kind == "exact_match":
        return text == task.expected
    if task.verifier_kind == "regex_match":
        # Patterns are operator-authored. Do not feed them unbounded model output.
        return (
            len(text) <= MAX_REGEX_INPUT_CHARS
            and "\0" not in text
            and re.fullmatch(task.expected, text) is not None
        )
    if task.verifier_kind == "ast_expression":
        return run_assertions(text, task.assertions)
    try:
        return canonical_json({"const": _parse_json(text)}) == canonical_json(
            _parse_json(task.expected)
        )
    except (ValueError, RecursionError):
        return False


@dataclass(frozen=True)
class _Job:
    task: EvalTask
    endpoint: EvalEndpointConfig
    row: EvalTaskOutcome


def _revalidate_endpoint(endpoint: EvalEndpointConfig) -> EvalEndpointConfig:
    if not isinstance(cast(object, endpoint), EvalEndpointConfig):
        raise ValueError("invalid endpoint config")
    require_finite_number(
        "endpoint.timeout_s", endpoint.timeout_s, low=0.0, high=MAX_TIMEOUT_S, exclusive_low=True
    )
    return EvalEndpointConfig.model_validate(
        {
            **endpoint.model_dump(warnings=False),
            "api_key": endpoint.api_key,
        }
    )


def _revalidate_run_config(config: PairedABRunConfig) -> PairedABRunConfig:
    """Re-verify run config invariants that model_copy can bypass while preserving api_key."""
    if not isinstance(cast(object, config), PairedABRunConfig):
        raise ValueError("invalid run config")
    return PairedABRunConfig.model_validate(
        {
            "suite": config.suite.model_dump(warnings=False),
            "primary": _revalidate_endpoint(config.primary),
            "baseline": _revalidate_endpoint(config.baseline)
            if config.baseline is not None
            else None,
            "base_seed": config.base_seed,
            "max_workers": config.max_workers,
            "max_tokens": config.max_tokens,
            "max_total_budget_usd": config.max_total_budget_usd,
            "max_wall_s": config.max_wall_s,
            "system_prompt": config.system_prompt,
        }
    )


def _validate_custom_verifiers(
    custom_verifiers: Verifiers | None,
) -> dict[str, Callable[[str], bool]]:
    if custom_verifiers is None:
        return {}
    if not isinstance(cast(object, custom_verifiers), Mapping):
        raise ValueError("invalid custom_verifiers")
    if len(custom_verifiers) > MAX_CUSTOM_VERIFIERS:
        raise ValueError("too many custom verifiers")
    validated: dict[str, Callable[[str], bool]] = {}
    for name, fn in custom_verifiers.items():
        key = require_clean_text(
            "custom verifier name", name, min_chars=1, max_chars=_MAX_TEXT_CHARS, allow_nul=False
        )
        if not callable(fn):
            raise ValueError("custom verifier must be callable")
        validated[key] = fn
    return validated


def _jobs(config: PairedABRunConfig) -> Iterator[_Job]:
    endpoints: list[tuple[Cohort, EvalEndpointConfig]] = [("primary", config.primary)]
    if config.baseline:
        endpoints.append(("baseline", config.baseline))
    for task in config.suite.tasks:
        seed = int(canonical_sha256([config.base_seed, task.task_id])[:8], 16) >> 1
        for cohort, endpoint in endpoints:
            yield _Job(
                task,
                endpoint,
                EvalTaskOutcome(
                    task_id=task.task_id,
                    category=task.category,
                    seed=seed,
                    cohort_id=cohort,
                    model_id=endpoint.model,
                ),
            )


def _evaluate(
    job: _Job,
    config: PairedABRunConfig,
    transport: EvalTransport | None,
    custom: Verifiers,
    deadline: float | None = None,
) -> EvalTaskOutcome:
    row = job.row
    request_timeout = job.endpoint.timeout_s
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            zero_cost = Decimal(0) if config.max_total_budget_usd is not None else None
            return row.model_copy(update={"error_kind": "deadline_exceeded", "cost_usd": zero_cost})
        request_timeout = min(request_timeout, remaining)
    try:
        reply = call_chat_completion(
            job.endpoint,
            prompt=job.task.prompt,
            system_prompt=config.system_prompt,
            max_tokens=config.max_tokens,
            seed=row.seed,
            timeout_s=request_timeout,
            transport=transport,
        )
    except EvalClientError:
        if deadline is not None and time.monotonic() >= deadline:
            return row.model_copy(update={"error_kind": "deadline_exceeded"})
        return row.model_copy(update={"error_kind": "exchange"})
    cost = reply.reported_cost_usd
    row = row.model_copy(
        update={
            "cost_usd": cost,
            "latency_ms": reply.latency_ms,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
        }
    )
    ceiling = job.endpoint.max_request_cost_usd
    if config.max_total_budget_usd is not None and cost is None:
        return row.model_copy(update={"error_kind": "unknown_cost"})
    if ceiling is not None and cost is not None and cost > ceiling:
        return row.model_copy(update={"error_kind": "cost_bound_exceeded"})
    refused, rule = detect_refusal(
        reply.content, reply.finish_reason, explicit_refusal=reply.explicit_refusal
    )
    if refused:
        return row.model_copy(update={"refused": True, "refusal_rule_id": rule})
    text = reply.content.strip()
    if not text or text.casefold() in {
        "todo",
        "tbd",
        "...",
        "placeholder",
        "[placeholder]",
        "<placeholder>",
    }:
        return row.model_copy(update={"anti_vacuity_failed": True})
    try:
        passed = _verify(job.task, text, custom)
    except Exception:
        return row.model_copy(update={"error_kind": "verifier"})
    return row.model_copy(update={"passed": passed})


def run_paired_ab(
    config: PairedABRunConfig,
    *,
    transport: EvalTransport | None = None,
    custom_verifiers: Verifiers | None = None,
) -> PairedABEvalResult:
    """Reserve before submission and settle a bounded wave before admitting more work."""
    config = _revalidate_run_config(config)
    custom = _validate_custom_verifiers(custom_verifiers)
    jobs = _jobs(config)
    job = next(jobs, None)
    groups: dict[Cohort, list[EvalTaskOutcome]] = {"primary": [], "baseline": []}
    remaining = config.max_total_budget_usd
    deadline = time.monotonic() + config.max_wall_s if config.max_wall_s is not None else None
    pair_ceiling = sum(
        (ep.max_request_cost_usd or Decimal(0) for ep in (config.primary, config.baseline) if ep),
        Decimal(0),
    )
    halted = False
    with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
        while job is not None:
            wave: list[tuple[Decimal, Future[EvalTaskOutcome]]] = []
            try:
                while job is not None and len(wave) < config.max_workers:
                    if deadline is not None and time.monotonic() >= deadline:
                        if wave:
                            break
                        zero_cost = Decimal(0) if remaining is not None else None
                        groups[job.row.cohort_id].append(
                            job.row.model_copy(
                                update={"error_kind": "deadline_exceeded", "cost_usd": zero_cost}
                            )
                        )
                        job = next(jobs, None)
                        continue
                    ceiling = job.endpoint.max_request_cost_usd or Decimal(0)
                    # Primary reserves the whole task, including a baseline in a later wave.
                    reserve = pair_ceiling if job.row.cohort_id == "primary" else Decimal(0)
                    if remaining is not None and (halted or reserve > remaining):
                        if wave:
                            break  # Settle pending refunds, then retry admission.
                        halted = True  # No outstanding refund can now fund this task.
                        groups[job.row.cohort_id].append(
                            job.row.model_copy(
                                update={"error_kind": "budget_exhausted", "cost_usd": Decimal(0)}
                            )
                        )
                    else:
                        if remaining is not None:
                            remaining -= reserve
                        wave.append(
                            (
                                ceiling,
                                pool.submit(_evaluate, job, config, transport, custom, deadline),
                            )
                        )
                    job = next(jobs, None)
                for ceiling, future in wave:
                    row = future.result()
                    groups[row.cohort_id].append(row)
                    if remaining is not None:
                        if row.cost_usd is None or row.cost_usd > ceiling:
                            halted = True
                        else:
                            remaining += ceiling - row.cost_usd
            except BaseException:
                for _, future in wave:
                    future.cancel()
                raise
    return PairedABEvalResult(
        suite_id=config.suite.suite_id,
        suite_sha256=config.suite.suite_sha256,
        base_seed=config.base_seed,
        primary=CohortEvalResult(
            cohort_id="primary", model_id=config.primary.model, outcomes=tuple(groups["primary"])
        ),
        baseline=CohortEvalResult(
            cohort_id="baseline", model_id=config.baseline.model, outcomes=tuple(groups["baseline"])
        )
        if config.baseline
        else None,
    )
