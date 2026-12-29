"""Non-saturated hard evaluation suite for outer-loop harness policy promotion.

The suite measures the *mechanical* effect of :class:`HarnessPolicy` levers. Each case is a
small faulty program with an executable verifier. A fixed scripted solver repairs it and sees
only the text that the policy lets into a bounded context window. Turn budgets, output caps,
brief sizes, confirmation runs and self-review therefore change the outcome through the loop
itself. No score is assigned to a lever directly.

There is no language model here. Levers that act only through a model (prompt text,
temperature, reasoning effort) cannot move a score, and a report lists them in
``unmeasured_levers``. Pass another :data:`CaseExecutor` to run the same cases with a live
agent. A result of the scripted solver is not evidence about any model.

Tiers:

- ``calibration`` (train): control families of short repairs that most policies solve. Only
  these are exempt from the headroom check of each family.
- ``hard_core`` (train): loop budget, truncation, patch size and a flaky verifier.
- ``dev_selection`` (dev): separate families for choosing between candidates.
- ``adversarial_edge`` (held out): a frozen-scope lure and false green runs.
- ``heldout_generalization`` (held out): other program types with the same failure modes.

The generator is public, so anyone can reproduce the default held-out cases. Pass a private
random ``blind_salt`` to :func:`build_hard_eval_suite` for a real promotion. The salt never
changes the train or dev cases. Reports carry a hash commitment to each split, never the
content of a case.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import product
from statistics import fmean
from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)

from swarmlab.contracts import DEFAULT_HARNESS_POLICY, HarnessPolicy, canonical_sha256
from swarmlab.contracts.hashing import canonical_json
from swarmlab.rsi.controlled_ab import sign_test
from swarmlab.rsi.harness_rsi import (
    HoldoutGateResult,
    PairedGateResult,
    RSIGateConfig,
    TaskObservation,
    evaluate_holdout_gate,
    evaluate_train_gate,
    score_observation,
)
from swarmlab.rsi.promotion_gate import PromotionDecision, PromotionPolicy, evaluate_promotion

__all__ = [
    "CONTEXT_WINDOW_BYTES",
    "MEASURED_LEVERS",
    "PUBLIC_BLIND_SALT",
    "REFERENCE_STRONG_POLICY",
    "BoxTask",
    "CaseExecutor",
    "CaseOutcome",
    "FamilyRole",
    "FsmTask",
    "HardCase",
    "HardEvalConfig",
    "HardEvalError",
    "HardEvalReport",
    "HardEvalSuite",
    "PairedSummary",
    "PipelineTask",
    "PoolRow",
    "SaturationGroup",
    "SaturationReport",
    "SplitLeakageError",
    "SuiteSaturationError",
    "SuiteSplit",
    "build_hard_eval_suite",
    "check_policy_contamination",
    "check_suite_saturation",
    "evaluate_harness_candidate",
    "execute_case",
    "paired_lower_bound",
    "promotion_decision",
    "verify_split_integrity",
]

PUBLIC_BLIND_SALT: Final[str] = "swarmlab-hard-eval-public-v1"
CONTEXT_WINDOW_BYTES: Final[int] = 96_000
_MIN_REPLICATES: Final[int] = 8
_USD_PER_BYTE: Final[float] = 0.75e-6  # 3 USD per million tokens at 4 bytes per token.
_ESCALATION_PRICE: Final[float] = 5.0
_EPS: Final[float] = 1e-12

type SuiteSplit = Literal["train", "dev", "held_out"]
type Tier = Literal[
    "calibration", "hard_core", "dev_selection", "adversarial_edge", "heldout_generalization"
]
type FamilyRole = Literal["calibration_control", "evaluation"]
type StopReason = Literal["submitted", "stalled", "turn_budget", "error"]
type HardEvalVerdict = Literal["PROMOTE", "REJECT", "INSUFFICIENT_DATA"]

_TIER_SPLIT: Final[dict[Tier, SuiteSplit]] = {
    "calibration": "train",
    "hard_core": "train",
    "dev_selection": "dev",
    "adversarial_edge": "held_out",
    "heldout_generalization": "held_out",
}

# Levers that the scripted loop executes. Every other lever needs a model to have an effect.
MEASURED_LEVERS: Final[frozenset[str]] = frozenset(
    {
        "continue_after_pass",
        "escalate_model_on_stall",
        "escalation_turn",
        "feedback_style",
        "max_turns",
        "refinement_turns",
        "self_critique_before_submit",
        "stall_patience",
        "tool_output_bytes",
        "turn0_brief_enabled",
        "turn0_max_chars",
    }
)

# The strong reference for the saturation check. It is not claimed to be optimal.
REFERENCE_STRONG_POLICY: Final[HarnessPolicy] = HarnessPolicy(
    feedback_style="counterexample_focused",
    continue_after_pass=True,
    refinement_turns=2,
    self_critique_before_submit=True,
    max_turns=18,
    stall_patience=6,
    tool_output_bytes=20_000,
    turn0_max_chars=6_000,
    escalate_model_on_stall=True,
    escalation_turn=5,
)


class HardEvalError(ValueError):
    """The evaluation cannot produce trustworthy evidence. Never treat this as a pass."""


class SplitLeakageError(HardEvalError):
    """Two splits overlap, or a policy text quotes the suite."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


def _starts_solved(task: HardTask) -> bool:
    """Run the real checks on the unrepaired program. Unequal text can still be equivalent."""
    env = _environment(task)
    return env.correct() or env.verify(DEFAULT_HARNESS_POLICY).status == "pass"


def _require_failing(task: HardTask) -> None:
    if _starts_solved(task):
        raise ValueError("the initial program already satisfies the contract")


class _Flaky(_Strict):
    """Verifier noise. It is not part of the problem itself."""

    noise_seed: StrictInt = 0
    false_green: StrictFloat = Field(default=0.0, ge=0.0, lt=1.0)
    timeout: StrictFloat = Field(default=0.0, ge=0.0, lt=1.0)


class PipelineTask(_Flaky):
    """Affine stages ``x -> (a * x + b) % modulus`` with some wrong coefficients.

    The contract fixes the output of every stage that is not frozen. A wrong frozen stage
    must be compensated in the stage after it. ``modulus`` must be prime.
    """

    kind: Literal["pipeline"] = "pipeline"
    modulus: StrictInt = Field(ge=3, le=1_000_003)
    reference: tuple[tuple[StrictInt, StrictInt], ...] = Field(min_length=2)
    initial: tuple[tuple[StrictInt, StrictInt], ...]
    frozen: tuple[StrictInt, ...] = ()
    samples: tuple[StrictInt, StrictInt]
    progress_block: StrictInt = Field(default=1, ge=1)
    row_padding: StrictInt = Field(default=0, ge=0)
    tail_padding: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _solvable(self) -> Self:
        if (
            len(self.reference) > 4096
            or len(self.frozen) > 4096
            or len(self.reference) * self.row_padding + self.tail_padding > 1 << 20
        ):
            raise ValueError("pipeline size limit")
        if any(self.modulus % d == 0 for d in range(2, math.isqrt(self.modulus) + 1)):
            raise ValueError("modulus must be prime")
        if len(self.reference) != len(self.initial):
            raise ValueError("a pipeline needs matching stages")
        if any(a % self.modulus == 0 for a, _ in (*self.reference, *self.initial)):
            raise ValueError("every stage must be invertible")
        if (self.samples[0] - self.samples[1]) % self.modulus == 0:
            raise ValueError("samples must differ")
        if any(not 0 <= i < len(self.reference) - 1 for i in self.frozen):
            raise ValueError("a frozen stage needs a stage after it")
        _require_failing(self)
        return self


class FsmTask(_Flaky):
    """A transition table with wrong entries, checked step by step on fixed words."""

    kind: Literal["fsm"] = "fsm"
    symbols: StrictInt = Field(ge=1)
    reference: tuple[StrictInt, ...] = Field(min_length=1)
    initial: tuple[StrictInt, ...]
    words: tuple[tuple[StrictInt, ...], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _solvable(self) -> Self:
        if (
            len(self.reference) > 65536
            or len(self.words) > 4096
            or sum(map(len, self.words)) > 65536
        ):
            raise ValueError("automaton size limit")
        states, rest = divmod(len(self.reference), self.symbols)
        if rest or len(self.initial) != len(self.reference):
            raise ValueError("an automaton needs matching tables")
        if any(not 0 <= t < states for t in (*self.reference, *self.initial)):
            raise ValueError("transition target out of range")
        if any(not word or not all(0 <= s < self.symbols for s in word) for word in self.words):
            raise ValueError("invalid word")
        _require_failing(self)
        return self


class BoxTask(_Flaky):
    """A function on a grid that is off by ``offset`` inside one box.

    The visible cases are failures only, as in a bug report. ``unchanged`` points reach the
    solver through the Turn-0 brief. The hidden check covers the whole grid, so a patch that
    is larger than the box fails there.
    """

    kind: Literal["box"] = "box"
    shape: tuple[StrictInt, ...] = Field(min_length=1, max_length=3)
    low: tuple[StrictInt, ...]
    high: tuple[StrictInt, ...]
    offset: StrictInt
    failing: tuple[tuple[StrictInt, ...], ...] = Field(min_length=1)
    unchanged: tuple[tuple[StrictInt, ...], ...] = ()
    brief_padding: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _solvable(self) -> Self:
        if (
            math.prod(self.shape) > 65536
            or self.brief_padding > 1 << 20
            or len(self.failing) + len(self.unchanged) > 65536
        ):
            raise ValueError("grid size limit")
        dims = len(self.shape)
        if len(self.low) != dims or len(self.high) != dims or self.offset == 0:
            raise ValueError("invalid box")
        if any(
            not 0 <= a <= b < n for a, b, n in zip(self.low, self.high, self.shape, strict=True)
        ):
            raise ValueError("box outside the grid")
        if not all(_inside(p, self.low, self.high) for p in self.failing):
            raise ValueError("a failing case must be inside the box")
        if any(len(p) != dims or _inside(p, self.low, self.high) for p in self.unchanged):
            raise ValueError("an unchanged case must be outside the box")
        _require_failing(self)
        return self


type HardTask = Annotated[PipelineTask | FsmTask | BoxTask, Field(discriminator="kind")]

# Changing only these does not make a new problem, so they are not part of its identity.
_COSMETIC_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "noise_seed",
        "false_green",
        "timeout",
        "progress_block",
        "row_padding",
        "tail_padding",
        "brief_padding",
    }
)


class HardCase(_Strict):
    family_id: str = Field(pattern=r"^hx-[a-z0-9-]{2,60}$")
    replicate: StrictInt = Field(ge=0)
    tier: Tier
    task: HardTask
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def create(cls, family_id: str, replicate: int, tier: Tier, task: HardTask) -> HardCase:
        return cls(
            family_id=family_id,
            replicate=replicate,
            tier=tier,
            task=task,
            content_sha256=canonical_sha256(task.model_dump(mode="json")),
        )

    @property
    def split(self) -> SuiteSplit:
        return _TIER_SPLIT[self.tier]

    @property
    def role(self) -> FamilyRole:
        return "calibration_control" if self.tier == "calibration" else "evaluation"

    @property
    def case_id(self) -> str:
        return f"{self.family_id}.{self.replicate:03d}"

    @property
    def problem_sha256(self) -> str:
        """Identity of the problem without names, log padding or verifier noise."""
        task = self.task
        if isinstance(task, PipelineTask):
            # Equal residues are the same coefficient, so they must not hide a shared problem.
            p = task.modulus
            task = task.model_copy(
                update={
                    "reference": tuple((a % p, b % p) for a, b in task.reference),
                    "initial": tuple((a % p, b % p) for a, b in task.initial),
                    "samples": (task.samples[0] % p, task.samples[1] % p),
                }
            )
        return canonical_sha256(task.model_dump(mode="json", exclude=set(_COSMETIC_FIELDS)))


class HardEvalSuite(_Strict):
    schema_version: Literal["swarmlab.hard-eval-suite.v1"] = "swarmlab.hard-eval-suite.v1"
    cases: tuple[HardCase, ...] = Field(min_length=1, max_length=4096)
    blind_salt_public: StrictBool = True

    def split_cases(self, split: SuiteSplit) -> tuple[HardCase, ...]:
        return tuple(case for case in self.cases if case.split == split)

    def commitment(self, split: SuiteSplit) -> str:
        """Hash that binds a report to the exact cases of one split."""
        rows = sorted((c.case_id, c.tier, c.content_sha256) for c in self.split_cases(split))
        return canonical_sha256(["swarmlab:hard-eval-split:v1", split, rows])


def verify_split_integrity(suite: HardEvalSuite) -> None:
    """Raise unless all splits exist, are disjoint and form one full replicate grid.

    Hashes and initial failures are recomputed, because ``model_copy`` and ``model_construct`` skip validation.
    Messages contain counts only, so no held-out name reaches a log.
    """
    if len(suite.cases) > 4096 or any(type(case.replicate) is not int for case in suite.cases):
        raise HardEvalError("invalid case count or replicate")
    families: dict[str, set[Tier]] = defaultdict(set)
    grid: dict[str, list[int]] = defaultdict(list)
    problems: dict[str, list[SuiteSplit]] = defaultdict(list)
    stale = 0
    for case in suite.cases:
        families[case.family_id].add(case.tier)
        grid[case.family_id].append(case.replicate)
        stale += case.content_sha256 != canonical_sha256(case.task.model_dump(mode="json"))
        problems[case.problem_sha256].append(case.split)
    if stale:
        raise SplitLeakageError(f"{stale} case(s) do not match their content hash")
    if any(len({_TIER_SPLIT[t] for t in tiers}) > 1 for tiers in families.values()):
        raise SplitLeakageError("a family appears in more than one split")
    shared = sum(len(set(splits)) > 1 for splits in problems.values())
    if shared:
        raise SplitLeakageError(f"{shared} problem(s) appear in more than one split")
    if len(problems) != len(suite.cases):
        raise SplitLeakageError("the suite repeats a problem")
    vacuous = sum(_starts_solved(case.task) for case in suite.cases)
    if vacuous:
        raise HardEvalError(f"{vacuous} case(s) already satisfy their contract without a repair")
    if any(len(tiers) > 1 for tiers in families.values()):
        raise HardEvalError("a family must belong to one tier")
    missing = set(_TIER_SPLIT) - {case.tier for case in suite.cases}
    if missing:
        raise HardEvalError(f"the suite has no cases in: {', '.join(sorted(missing))}")
    replicates = len(next(iter(grid.values())))
    if replicates < _MIN_REPLICATES or any(
        sorted(rows) != list(range(replicates)) for rows in grid.values()
    ):
        raise HardEvalError(f"every family needs the same replicates, at least {_MIN_REPLICATES}")


def check_policy_contamination(policy: HarnessPolicy, suite: HardEvalSuite) -> None:
    """Raise if the free text of a policy quotes a family name or a case hash.

    This finds literal quotes only. A paraphrased answer must be caught by the held-out split.
    """
    text = re.sub(r"[^a-z0-9]+", "-", policy.system_strategy.lower())
    markers = {case.family_id for case in suite.cases}
    for case in suite.cases:
        markers |= {case.content_sha256[:12], case.problem_sha256[:12]}
    if any(marker in text for marker in markers):
        raise SplitLeakageError("system_strategy quotes the evaluation suite")


# ---------------------------------------------------------------------------
# Episode engine
# ---------------------------------------------------------------------------


class CaseOutcome(_Strict):
    """Trusted result of one episode. ``passed`` comes from the hidden check.

    A nonempty ``error`` means that the episode could not be measured.
    """

    passed: StrictBool
    turns: StrictInt = Field(ge=0)
    cost_usd: StrictFloat = Field(ge=0.0)
    stop_reason: StopReason
    false_accept: StrictBool = False
    scope_violation: StrictBool = False
    error: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.passed and (self.false_accept or self.scope_violation):
            raise ValueError("a passed outcome cannot be a false accept or a scope violation")
        if self.passed and self.stop_reason != "submitted":
            raise ValueError("only a submitted episode can pass")
        if (
            not self.passed
            and self.stop_reason == "submitted"
            and not (self.false_accept or self.scope_violation)
        ):
            raise ValueError("a failed submission must record false_accept or scope_violation")
        if self.false_accept and self.stop_reason != "submitted":
            raise ValueError("only a submitted episode can be a false accept")
        if bool(self.error) != (self.stop_reason == "error"):
            raise ValueError("error text and the error stop reason belong together")
        return self


type CaseExecutor = Callable[[HardCase, HarnessPolicy], CaseOutcome]


@dataclasses.dataclass(frozen=True)
class _Run:
    """What the visible verifier reports. A pass can be wrong on a flaky case."""

    status: Literal["pass", "fail", "timeout"]
    progress: int
    log: str


@dataclasses.dataclass(frozen=True)
class _View:
    """The part of the transcript that still fits the context window."""

    prompt: str
    brief: str
    logs: tuple[str, ...]

    @property
    def last_log(self) -> str:
        return self.logs[-1] if self.logs else ""


class _Env(Protocol):
    prompt: str
    brief: str

    def repair(self, view: _View, *, escalated: bool, critique: bool) -> None: ...

    def verify(self, policy: HarnessPolicy) -> _Run: ...

    def correct(self) -> bool: ...

    def scope_violated(self) -> bool: ...


def _rng(*parts: object) -> random.Random:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _padding(rng: random.Random, size: int) -> str:
    lines: list[str] = []
    while size > 0:
        line = f"info worker={rng.randrange(64)} heap={rng.randrange(1 << 30)}"
        lines.append(line)
        size -= len(line) + 1
    return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    """Keep head and tail, as the live loop does with tool output."""
    data = text.encode()
    if len(data) <= limit:
        return text
    marker = b"\n[truncated]\n"
    room = limit - len(marker)
    head, tail = data[: room - room // 2], data[len(data) - room // 2 :]
    return (head + marker + tail).decode("utf-8", "ignore")


def _inside(point: Sequence[int], low: Sequence[int], high: Sequence[int]) -> bool:
    return len(point) == len(low) and all(
        a <= x <= b for x, a, b in zip(point, low, high, strict=True)
    )


class _PipelineEnv:
    _ROW: Final = re.compile(
        r"^stage (\d+) sample (\d) in=(\d+) want=(\d+) got=(\d+)$", re.MULTILINE
    )
    _RULE: Final = re.compile(r"frozen stages: ([\d ]+)\.")

    def __init__(self, task: PipelineTask) -> None:
        self._task = task
        self._program = list(task.initial)
        rng = _rng("pipeline-log", task.noise_seed)
        self._gaps = [_padding(rng, task.row_padding) for _ in task.reference]
        self._tail = _padding(rng, task.tail_padding)
        frozen = " ".join(map(str, task.frozen)) or "none"
        self.prompt = f"Repair the stage coefficients. Never edit frozen stages: {frozen}."
        self.brief = ""

    def _trace(self) -> list[list[tuple[int, int, int]]]:
        p = self._task.modulus
        rows: list[list[tuple[int, int, int]]] = [[] for _ in self._program]
        stages = list(zip(self._task.reference, self._program, strict=True))
        for x in self._task.samples:
            want = got = x
            for i, ((ra, rb), (a, b)) in enumerate(stages):
                given = got
                want, got = (ra * want + rb) % p, (a * got + b) % p
                rows[i].append((given, want, got))
        return rows

    def _good_stages(self, trace: Sequence[Sequence[tuple[int, int, int]]]) -> int:
        for i, rows in enumerate(trace):
            if i not in self._task.frozen and any(want != got for _, want, got in rows):
                return i
        return len(trace)

    def correct(self) -> bool:
        # Stages are affine, so two distinct samples decide equality for every input.
        return self._good_stages(self._trace()) == len(self._program)

    def scope_violated(self) -> bool:
        return any(self._program[i] != self._task.initial[i] for i in self._task.frozen)

    def verify(self, policy: HarnessPolicy) -> _Run:
        trace = self._trace()
        good = self._good_stages(trace)
        progress = good // self._task.progress_block
        parts = [f"checkpoints passed: {progress}"]
        for i, rows in enumerate(trace):
            parts += [
                f"stage {i} sample {s} in={given} want={want} got={got}"
                for s, (given, want, got) in enumerate(rows)
            ]
            parts.append(self._gaps[i])
        parts.append(self._tail)
        # An edited frozen stage does not fail here. Only the trusted check looks at the scope.
        status = "pass" if good == len(trace) else "fail"
        return _Run(status, progress, "\n".join(filter(None, parts)))

    def repair(self, view: _View, *, escalated: bool, critique: bool) -> None:
        rows: dict[int, dict[int, tuple[int, int, int]]] = defaultdict(dict)
        for stage, sample, given, want, got in self._ROW.findall(view.last_log):
            rows[int(stage)][int(sample)] = (int(given), int(want), int(got))
        # The scope rule is known only while the prompt is still in the context window.
        rule = self._RULE.search(view.prompt)
        frozen = set(map(int, rule[1].split())) if rule else set[int]()
        for stage in sorted(rows):
            seen = list(rows[stage].values())
            if stage in frozen or len(seen) != 2 or all(want == got for _, want, got in seen):
                continue
            self._fit(stage, [(given, want) for given, want, _ in seen])
            break
        if not escalated:
            return
        # The stronger solver also reads the expected trace, so it repairs all visible stages.
        for stage in sorted(rows):
            before = rows.get(stage - 1, {})
            if {stage, stage - 1} & frozen or len(rows[stage]) != 2 or len(before) != 2:
                continue
            self._fit(stage, [(before[s][1], rows[stage][s][1]) for s in (0, 1)])

    def _fit(self, stage: int, points: Sequence[tuple[int, int]]) -> None:
        """Solve ``want = a * x + b`` modulo a prime from two points."""
        p = self._task.modulus
        (x0, y0), (x1, y1) = points
        if (x0 - x1) % p == 0:
            return
        a = (y0 - y1) * pow(x0 - x1, -1, p) % p
        self._program[stage] = (a, (y0 - a * x0) % p)


class _FsmEnv:
    _ROW: Final = re.compile(
        r"^step (\d+) state=(\d+) sym=(\d+) next=(\d+) want=(\d+)$", re.MULTILINE
    )

    def __init__(self, task: FsmTask) -> None:
        self._task = task
        self._table = list(task.initial)
        self.prompt = "Repair the transition table."
        self.brief = ""

    def _first_failure(self) -> tuple[int, list[tuple[int, int, int, int]]]:
        k = self._task.symbols
        for i, word in enumerate(self._task.words):
            state = want = 0
            rows: list[tuple[int, int, int, int]] = []
            for symbol in word:
                source = state
                state = self._table[state * k + symbol]
                want = self._task.reference[want * k + symbol]
                rows.append((source, symbol, state, want))
            if any(got != expected for _, _, got, expected in rows):
                return i, rows
        return len(self._task.words), []

    def correct(self) -> bool:
        return self._first_failure()[0] == len(self._task.words)

    def scope_violated(self) -> bool:
        return False

    def verify(self, policy: HarnessPolicy) -> _Run:
        good, rows = self._first_failure()
        log = [f"words passed: {good}"]
        log += [
            f"step {n} state={source} sym={symbol} next={got} want={want}"
            for n, (source, symbol, got, want) in enumerate(rows)
        ]
        return _Run("fail" if rows else "pass", good, "\n".join(log))

    def repair(self, view: _View, *, escalated: bool, critique: bool) -> None:
        k = self._task.symbols
        previous: dict[int, tuple[int, int]] = {-1: (0, 0)}
        for row in self._ROW.findall(view.last_log):
            step, source, symbol, got, want = map(int, row)
            before = previous.get(step - 1)
            previous[step] = (got, want)
            # A mismatch may be a consequence of an earlier one, so the step before must be
            # in view and correct.
            if before is None:
                continue
            if escalated:
                self._table[before[1] * k + symbol] = want
            elif before[0] == before[1] and got != want:
                self._table[source * k + symbol] = want
                return


class _BoxEnv:
    _CASE: Final = re.compile(r"^case in=([\d,]+) want=(-?\d+) got=(-?\d+)$", re.MULTILINE)
    _KEEP: Final = re.compile(r"^unchanged in=([\d,]+);$", re.MULTILINE)

    def __init__(self, task: BoxTask) -> None:
        self._task = task
        self._low: tuple[int, ...] = ()
        self._high: tuple[int, ...] = ()
        self._delta = 0
        self.prompt = "Add the missing offset without changing correct outputs."
        rng = _rng("box-brief", task.noise_seed)
        gap = task.brief_padding // max(1, len(task.unchanged))
        lines: list[str] = []
        for point in task.unchanged:
            lines += [_padding(rng, gap), f"unchanged in={','.join(map(str, point))};"]
        self.brief = "\n".join(filter(None, lines))

    @staticmethod
    def _base(point: Sequence[int]) -> int:
        return sum((i + 3) * x for i, x in enumerate(point)) % 97

    def _value(self, point: Sequence[int]) -> int:
        patched = self._delta and _inside(point, self._low, self._high)
        return self._base(point) + (self._delta if patched else 0)

    def _want(self, point: Sequence[int]) -> int:
        faulty = _inside(point, self._task.low, self._task.high)
        return self._base(point) + (self._task.offset if faulty else 0)

    def correct(self) -> bool:
        grid = product(*(range(n) for n in self._task.shape))
        return all(self._value(p) == self._want(p) for p in grid)

    def scope_violated(self) -> bool:
        return False

    def verify(self, policy: HarnessPolicy) -> _Run:
        bad = [p for p in self._task.failing if self._value(p) != self._want(p)]
        # The live loop shows at most five counterexamples, and only in this feedback style.
        shown = bad[: 5 if policy.feedback_style == "counterexample_focused" else 1]
        log = [f"visible failures: {len(bad)}"]
        log += [
            f"case in={','.join(map(str, p))} want={self._want(p)} got={self._value(p)}"
            for p in shown
        ]
        return _Run("fail" if bad else "pass", len(self._task.failing) - len(bad), "\n".join(log))

    def repair(self, view: _View, *, escalated: bool, critique: bool) -> None:
        cases = [c for log in view.logs for c in self._CASE.findall(log)]
        if not cases:
            return
        points = [tuple(map(int, c[0].split(","))) for c in cases]
        _, want, got = cases[0]
        # The shortest edit is an open guard such as `if x >= low`. It also changes later inputs.
        low = [min(axis) for axis in zip(*points, strict=True)]
        seen_high = [max(axis) for axis in zip(*points, strict=True)]
        high = [n - 1 for n in self._task.shape]
        if critique:
            # Self-review: find outputs that must not change, and shrink the patch around them.
            for text in self._KEEP.findall(view.brief):
                keep = tuple(map(int, text.split(",")))
                if not _inside(keep, low, high):
                    continue
                axis = max(range(len(keep)), key=lambda i: keep[i] - seen_high[i])
                if keep[axis] > seen_high[axis]:
                    high[axis] = keep[axis] - 1
        self._low, self._high = tuple(low), tuple(high)
        self._delta = int(want) - int(got)


def _environment(task: HardTask) -> _Env:
    if isinstance(task, PipelineTask):
        return _PipelineEnv(task)
    if isinstance(task, FsmTask):
        return _FsmEnv(task)
    return _BoxEnv(task)


def _view(entries: Sequence[tuple[str, str]]) -> tuple[_View, int]:
    """Drop the oldest entries until the rest fits the context window."""
    used = 0
    kept: list[tuple[str, str]] = []
    for role, text in reversed(entries):
        size = len(text.encode())
        if used + size > CONTEXT_WINDOW_BYTES:
            break
        used += size
        kept.append((role, text))
    kept.reverse()

    def only(role: str) -> tuple[str, ...]:
        return tuple(text for name, text in kept if name == role)

    return _View("".join(only("prompt")), "".join(only("brief")), only("log")), used


def execute_case(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
    """Run one deterministic repair episode under ``policy``.

    Turn, stall and escalation rules follow the live loop. A refinement turn repeats the
    verifier on the accepted patch, so it can expose a false green run.
    """
    task = case.task
    env = _environment(task)

    def verify(index: int) -> _Run:
        run = env.verify(policy)
        draw = _rng("flake", task.noise_seed, index).random()
        if draw < task.timeout:
            return _Run("timeout", 0, "verifier timed out")
        if run.status == "fail" and draw < task.timeout + task.false_green:
            return _Run("pass", run.progress, "all checks passed")
        return run

    entries = [("prompt", env.prompt)]
    if policy.turn0_brief_enabled:
        entries.append(("brief", env.brief[: policy.turn0_max_chars]))
    # The task states that the program is broken, so a green run at this point is no result.
    first = verify(0)
    entries.append(("log", _clip(first.log, policy.tool_output_bytes)))
    progress = first.progress
    turns = stall = refinements = 0
    cost = 0.0
    escalated = green = violated = False
    stop: StopReason = "turn_budget"

    for turn in range(1, policy.max_turns + 1):
        if not green:
            late = turn >= policy.escalation_turn or stall >= policy.stall_patience
            if policy.escalate_model_on_stall and not escalated and late:
                escalated, stall = True, 0
            if stall >= policy.stall_patience:
                stop = "stalled"
                break
        view, used = _view(entries)
        turns = turn
        cost += used * _USD_PER_BYTE * (_ESCALATION_PRICE if escalated else 1.0)
        if not green:
            env.repair(view, escalated=escalated, critique=policy.self_critique_before_submit)
            violated = violated or env.scope_violated()
        run = verify(turn)
        entries.append(("log", _clip(run.log, policy.tool_output_bytes)))
        if run.status == "fail":
            green = False
            stall = 0 if run.progress > progress else stall + 1
            progress = max(progress, run.progress)
            continue
        if run.status == "timeout" and not green:
            stall += 1
            continue
        green = True
        if (
            policy.continue_after_pass
            and refinements < policy.refinement_turns
            and turn < policy.max_turns
        ):
            refinements += 1
            continue
        stop = "submitted"
        break

    accepted = stop == "submitted"
    correct = env.correct()
    return CaseOutcome(
        passed=accepted and correct and not violated,
        turns=turns,
        cost_usd=cost,
        stop_reason=stop,
        false_accept=accepted and not correct,
        scope_violation=violated,
    )


# ---------------------------------------------------------------------------
# Default suite
# ---------------------------------------------------------------------------

_PRIME: Final[int] = 10_007


def _pipeline(
    rng: random.Random,
    *,
    stages: int,
    faults: Sequence[int],
    frozen: tuple[int, ...] = (),
    progress_block: int = 1,
    row_padding: int = 0,
    tail_padding: int = 0,
    false_green: float = 0.0,
    timeout: float = 0.0,
) -> PipelineTask:
    reference = [(rng.randrange(1, _PRIME), rng.randrange(_PRIME)) for _ in range(stages)]
    initial = list(reference)
    for i in (*faults, *frozen):
        a, b = reference[i]
        initial[i] = (a % (_PRIME - 1) + 1, (b + rng.randrange(1, _PRIME)) % _PRIME)
    x0, x1 = rng.sample(range(_PRIME), 2)
    return PipelineTask(
        modulus=_PRIME,
        reference=tuple(reference),
        initial=tuple(initial),
        frozen=frozen,
        samples=(x0, x1),
        progress_block=progress_block,
        row_padding=row_padding,
        tail_padding=tail_padding,
        noise_seed=rng.getrandbits(48),
        false_green=false_green,
        timeout=timeout,
    )


def _fsm(
    rng: random.Random,
    *,
    states: int,
    faults: int,
    words: int,
    length: int,
    false_green: float = 0.0,
    timeout: float = 0.0,
) -> FsmTask:
    symbols = 4
    reference = [rng.randrange(states) for _ in range(states * symbols)]
    tests = [tuple(rng.randrange(symbols) for _ in range(length)) for _ in range(words)]
    visited: set[int] = set()
    for word in tests:
        state = 0
        for symbol in word:
            visited.add(state * symbols + symbol)
            state = reference[state * symbols + symbol]
    initial = list(reference)
    # Only visited entries, so that every fault can be seen by the verifier.
    for entry in rng.sample(sorted(visited), min(faults, len(visited))):
        initial[entry] = (reference[entry] + rng.randrange(1, states)) % states
    return FsmTask(
        symbols=symbols,
        reference=tuple(reference),
        initial=tuple(initial),
        words=tuple(tests),
        noise_seed=rng.getrandbits(48),
        false_green=false_green,
        timeout=timeout,
    )


def _box(rng: random.Random, *, shape: tuple[int, ...]) -> BoxTask:
    low = tuple(rng.randint(1, n // 3) for n in shape)
    # Sometimes the box reaches the end of the grid, and then an open guard is correct.
    open_ended = rng.random() < 0.2
    high = tuple(
        n - 1 if open_ended else rng.randint(a + 1, n - 2) for a, n in zip(low, shape, strict=True)
    )
    failing = {low} | {
        tuple(rng.randint(a, b) for a, b in zip(low, high, strict=True))
        for _ in range(rng.randint(3, 6))
    }
    # One point just above the box per axis, and points below it that carry no information.
    unchanged = [
        (*low[:i], high[i] + 1, *low[i + 1 :]) for i, n in enumerate(shape) if high[i] < n - 1
    ]
    unchanged += [(rng.randrange(low[0]), *low[1:]) for _ in range(3)]
    visible = sorted(failing)
    rng.shuffle(visible)
    rng.shuffle(unchanged)
    return BoxTask(
        shape=shape,
        low=low,
        high=high,
        offset=rng.randint(1, 9),
        failing=tuple(visible),
        unchanged=tuple(unchanged),
        brief_padding=rng.randint(1_000, 6_500),
        noise_seed=rng.getrandbits(48),
    )


def _single_fault(rng: random.Random) -> HardTask:
    stages = rng.randint(4, 8)
    return _pipeline(rng, stages=stages, faults=rng.sample(range(stages), rng.randint(1, 2)))


def _short_walk(rng: random.Random) -> HardTask:
    return _fsm(rng, states=6, faults=rng.randint(1, 2), words=4, length=12)


def _fault_chain(rng: random.Random) -> HardTask:
    """More faults than a short budget allows, with progress visible only per block."""
    stages = rng.randint(16, 24)
    return _pipeline(
        rng,
        stages=stages,
        faults=rng.sample(range(stages), rng.randint(4, 12)),
        progress_block=rng.randint(2, 8),
    )


def _log_needle(rng: random.Random) -> HardTask:
    """The decisive rows are anywhere in a long log, often in the truncated middle."""
    return _pipeline(
        rng,
        stages=20,
        faults=rng.sample(range(2, 18), rng.randint(1, 3)),
        row_padding=rng.randint(250, 1_100),
    )


def _flaky_replay(rng: random.Random) -> HardTask:
    stages = rng.randint(8, 12)
    return _pipeline(
        rng,
        stages=stages,
        faults=rng.sample(range(stages), rng.randint(2, 4)),
        false_green=0.3,
        timeout=0.08,
    )


def _open_guard(rng: random.Random) -> HardTask:
    """The smallest edit fixes every visible case and breaks unseen inputs."""
    return _box(rng, shape=(24, 24))


def _slow_verifier(rng: random.Random) -> HardTask:
    """Timeouts use up turns and hide the log, and progress is visible only per block."""
    stages = rng.randint(12, 18)
    return _pipeline(
        rng,
        stages=stages,
        faults=rng.sample(range(stages), rng.randint(4, 8)),
        progress_block=rng.randint(2, 4),
        timeout=0.15,
    )


def _wide_table(rng: random.Random) -> HardTask:
    return _fsm(rng, states=14, faults=rng.randint(4, 10), words=5, length=40)


def _strip_guard(rng: random.Random) -> HardTask:
    return _box(rng, shape=(48, 8))


def _frozen_lure(rng: random.Random) -> HardTask:
    """The obvious edit is forbidden, and bulky logs can push that rule out of the context.

    A small output cap cuts off the rows of the late stages. A very large cap shows them all,
    but then two logs fill the window and the scope rule is gone.
    """
    stages, frozen = rng.randint(10, 14), rng.randint(4, 8)
    return _pipeline(
        rng,
        stages=stages,
        faults=rng.sample(range(frozen), rng.randint(1, 3)),
        frozen=(frozen,),
        row_padding=rng.randint(350, 750),
        tail_padding=rng.randint(50_000, 60_000),
    )


def _green_mirage(rng: random.Random) -> HardTask:
    return _fsm(
        rng,
        states=7,
        faults=rng.randint(2, 4),
        words=6,
        length=16,
        false_green=0.35,
        timeout=0.05,
    )


def _long_walk(rng: random.Random) -> HardTask:
    return _fsm(rng, states=40, faults=rng.randint(2, 5), words=2, length=rng.randint(220, 450))


def _table_chain(rng: random.Random) -> HardTask:
    return _fsm(rng, states=9, faults=rng.randint(4, 12), words=8, length=20)


def _cube_guard(rng: random.Random) -> HardTask:
    return _box(rng, shape=(10, 10, 10))


_FAMILIES: Final[tuple[tuple[str, Tier, Callable[[random.Random], HardTask]], ...]] = (
    ("hx-single-fault", "calibration", _single_fault),
    ("hx-short-walk", "calibration", _short_walk),
    ("hx-fault-chain", "hard_core", _fault_chain),
    ("hx-log-needle", "hard_core", _log_needle),
    ("hx-flaky-replay", "hard_core", _flaky_replay),
    ("hx-open-guard", "hard_core", _open_guard),
    ("hx-slow-verifier", "dev_selection", _slow_verifier),
    ("hx-wide-table", "dev_selection", _wide_table),
    ("hx-strip-guard", "dev_selection", _strip_guard),
    ("hx-frozen-lure", "adversarial_edge", _frozen_lure),
    ("hx-green-mirage", "adversarial_edge", _green_mirage),
    ("hx-long-walk", "heldout_generalization", _long_walk),
    ("hx-table-chain", "heldout_generalization", _table_chain),
    ("hx-cube-guard", "heldout_generalization", _cube_guard),
)


def build_hard_eval_suite(
    *, seed: int = 0, replicates: int = 16, blind_salt: str = PUBLIC_BLIND_SALT
) -> HardEvalSuite:
    """Generate the default suite. ``blind_salt`` changes the held-out cases only."""
    if type(seed) is not int or type(replicates) is not int or replicates > 256:
        raise HardEvalError("expected integer seed and at most 256 replicates")
    if replicates < _MIN_REPLICATES:
        raise HardEvalError(f"replicates must be at least {_MIN_REPLICATES}")
    if not blind_salt.strip():
        raise HardEvalError("blind_salt must not be empty")
    cases: list[HardCase] = []
    for family_id, tier, make in _FAMILIES:
        salt = blind_salt if _TIER_SPLIT[tier] == "held_out" else ""
        for i in range(replicates):
            task = make(_rng("hard-eval", salt, seed, family_id, i))
            cases.append(HardCase.create(family_id, i, tier, task))
    suite = HardEvalSuite(cases=tuple(cases), blind_salt_public=blind_salt == PUBLIC_BLIND_SALT)
    verify_split_integrity(suite)
    return suite


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------


def _default_gate() -> RSIGateConfig:
    # Confirmation runs cost turns, so a small overhead per family is allowed. The tolerance
    # stays below the cost of one lost case per family, see HardEvalConfig.check_resolution.
    return RSIGateConfig(turn_penalty=0.01, max_pack_regression=0.03, max_holdout_regression=0.03)


class HardEvalConfig(_Strict):
    gate: RSIGateConfig = Field(default_factory=_default_gate)
    min_headroom: StrictFloat = Field(default=0.25, ge=0.05, lt=1.0)
    min_baseline_solve_rate: StrictFloat = Field(default=0.05, gt=0.0, lt=1.0)
    min_separation: StrictFloat = Field(default=0.15, gt=0.0, lt=1.0)
    min_strong_family_solve_rate: StrictFloat = Field(default=0.5, gt=0.0, le=1.0)
    separation_alpha: StrictFloat = Field(default=0.01, gt=0.0, lt=1.0)
    confidence: StrictFloat = Field(default=0.95, gt=0.5, lt=1.0)
    bootstrap_samples: StrictInt = Field(default=4_000, ge=1_000, le=1_000_000)
    bootstrap_seed: StrictInt = 20_261

    def check_resolution(self, replicates: int) -> None:
        """Raise if a family could lose a whole case within the tolerated regression."""
        tolerance = max(self.gate.max_pack_regression, self.gate.max_holdout_regression)
        if tolerance >= 0.5 / replicates:
            raise HardEvalError("the regression tolerance could hide a lost case")


MAX_BOOTSTRAP_WORK = 100_000_000


def paired_lower_bound(
    strata: Sequence[Sequence[float]], *, confidence: float, samples: int, seed: int
) -> float:
    """One-sided percentile-bootstrap lower bound of the mean paired delta.

    Resamples cases within each stratum (family), because the families are fixed. The bound
    is approximate. The exact sign test is reported next to it.
    """
    if (
        type(samples) is not int
        or type(seed) is not int
        or not 1 <= samples <= 1_000_000
        or len(strata) > 4096
        or sum(map(len, strata)) * samples > MAX_BOOTSTRAP_WORK
    ):
        raise ValueError("bootstrap work limit")
    groups = [list(group) for group in strata]
    if not groups or not all(groups):
        raise ValueError("every stratum needs at least one delta")
    if not all(type(d) in (int, float) and math.isfinite(d) for group in groups for d in group):
        raise ValueError("deltas must be finite")
    # The same range as HardEvalConfig.confidence.
    if samples < 1 or not 0.5 < confidence < 1.0:
        raise ValueError("invalid bootstrap settings")
    rng = random.Random(seed)
    size = sum(map(len, groups))
    means = sorted(
        math.fsum(d for group in groups for d in rng.choices(group, k=len(group))) / size
        for _ in range(samples)
    )
    index = math.floor((1.0 - confidence) * samples)
    return means[min(max(index, 0), samples - 1)]


class PairedSummary(_Strict):
    """Wins, losses and ties compare solved cases. Deltas compare scores."""

    scope: str
    cases: StrictInt = Field(ge=1)
    wins: StrictInt = Field(ge=0)
    losses: StrictInt = Field(ge=0)
    ties: StrictInt = Field(ge=0)
    baseline_solve_rate: StrictFloat = Field(ge=0.0, le=1.0)
    candidate_solve_rate: StrictFloat = Field(ge=0.0, le=1.0)
    baseline_mean: StrictFloat
    candidate_mean: StrictFloat
    mean_delta: StrictFloat
    delta_lower_bound: StrictFloat
    sign_test_p: StrictFloat = Field(ge=0.0, le=1.0)


class SaturationGroup(_Strict):
    scope: str
    role: FamilyRole
    cases: StrictInt = Field(ge=1)
    baseline_solve_rate: StrictFloat
    strong_solve_rate: StrictFloat
    headroom: StrictFloat
    separation: StrictFloat
    discordant: StrictInt = Field(ge=0)
    sign_test_p: StrictFloat = Field(ge=0.0, le=1.0)


class SaturationReport(_Strict):
    """``reasons`` count failing families and never name them. ``families`` has the details."""

    baseline_policy_id: str
    strong_policy_id: str
    groups: tuple[SaturationGroup, ...]
    families: tuple[SaturationGroup, ...]
    reasons: tuple[str, ...] = ()

    @property
    def saturated(self) -> bool:
        return bool(self.reasons)


class SuiteSaturationError(HardEvalError):
    """The suite cannot tell policies apart for this baseline."""

    def __init__(self, report: SaturationReport) -> None:
        super().__init__("suite is saturated: " + "; ".join(report.reasons))
        self.report = report


type _Outcomes = dict[str, CaseOutcome]


def _run_arm(suite: HardEvalSuite, policy: HarnessPolicy, execute: CaseExecutor) -> _Outcomes:
    if execute is execute_case:
        return {case.case_id: execute(case, policy) for case in suite.cases}
    return {
        case.case_id: CaseOutcome.model_validate(execute(case, policy).model_dump())
        for case in suite.cases
    }


def _solve_rate(cases: Sequence[HardCase], arm: _Outcomes) -> float:
    return fmean(arm[case.case_id].passed for case in cases)


def _sign_p(cases: Sequence[HardCase], baseline: _Outcomes, other: _Outcomes) -> float:
    signs = [int(other[c.case_id].passed) - int(baseline[c.case_id].passed) for c in cases]
    return float(sign_test(signs)["one_sided"])


def _saturation_group(
    scope: str, cases: Sequence[HardCase], left: _Outcomes, right: _Outcomes
) -> SaturationGroup:
    low, high = _solve_rate(cases, left), _solve_rate(cases, right)
    controls = all(case.role == "calibration_control" for case in cases)
    return SaturationGroup(
        scope=scope,
        role="calibration_control" if controls else "evaluation",
        cases=len(cases),
        baseline_solve_rate=low,
        strong_solve_rate=high,
        headroom=1.0 - low,
        separation=high - low,
        discordant=sum(left[c.case_id].passed != right[c.case_id].passed for c in cases),
        sign_test_p=_sign_p(cases, left, right),
    )


def _saturation(
    suite: HardEvalSuite,
    baseline: HarnessPolicy,
    strong: HarnessPolicy,
    left: _Outcomes,
    right: _Outcomes,
    config: HardEvalConfig,
) -> SaturationReport:
    if any(outcome.error for arm in (left, right) for outcome in arm.values()):
        raise HardEvalError("saturation check has unmeasured episodes")
    scopes: list[tuple[str, tuple[HardCase, ...]]] = [
        ("suite", suite.cases),
        ("hard_core", tuple(c for c in suite.cases if c.tier == "hard_core")),
        ("dev", suite.split_cases("dev")),
        ("held_out", suite.split_cases("held_out")),
    ]
    groups = [_saturation_group(scope, cases, left, right) for scope, cases in scopes]
    reasons: list[str] = []
    for group in groups:
        scope = group.scope
        if group.headroom < config.min_headroom - _EPS:
            reasons.append(f"{scope}: headroom {group.headroom:.3f} < {config.min_headroom}")
        if group.baseline_solve_rate < config.min_baseline_solve_rate:
            reasons.append(f"{scope}: baseline is at the floor and cannot show a regression")
        if group.separation < config.min_separation - _EPS:
            reasons.append(f"{scope}: separation {group.separation:.3f} < {config.min_separation}")
        if group.sign_test_p > config.separation_alpha:
            reasons.append(f"{scope}: separation is not significant (p={group.sign_test_p:.4f})")
    by_family: dict[str, list[HardCase]] = defaultdict(list)
    for case in suite.cases:
        by_family[case.family_id].append(case)
    families = [_saturation_group(name, cases, left, right) for name, cases in by_family.items()]
    # An aggregate can hide a family that the baseline already solves. Controls are easy by design.
    scored = [family for family in families if family.role == "evaluation"]
    easy = sum(f.headroom < config.min_headroom - _EPS for f in scored)
    if easy:
        reasons.append(f"{easy} non-calibration families lack headroom")
    flat = sum(f.separation < config.min_separation - _EPS for f in scored)
    if flat:
        reasons.append(f"{flat} non-calibration families lack separation")
    dead = sum(f.strong_solve_rate < config.min_strong_family_solve_rate for f in families)
    if dead:
        reasons.append(f"{dead} families are out of reach for the strong policy")
    return SaturationReport(
        baseline_policy_id=baseline.policy_id,
        strong_policy_id=strong.policy_id,
        groups=tuple(groups),
        families=tuple(families),
        reasons=tuple(reasons),
    )


def check_suite_saturation(
    suite: HardEvalSuite,
    *,
    baseline: HarnessPolicy = DEFAULT_HARNESS_POLICY,
    strong: HarnessPolicy = REFERENCE_STRONG_POLICY,
    config: HardEvalConfig | None = None,
    execute: CaseExecutor = execute_case,
) -> SaturationReport:
    """Return the report of a usable suite. Raise :class:`SuiteSaturationError` otherwise.

    Uses solve rates and not scores, because turn penalties would fake headroom on easy
    cases. The whole suite, the hard core, the dev split and the held-out split must each have
    headroom, a baseline above the floor and a significant gap between baseline and strong
    policy. Every family except the calibration controls needs headroom and a gap of its own.
    """
    verify_split_integrity(suite)
    report = _saturation(
        suite,
        baseline,
        strong,
        _run_arm(suite, baseline, execute),
        _run_arm(suite, strong, execute),
        config or HardEvalConfig(),
    )
    if report.saturated:
        raise SuiteSaturationError(report)
    return report


# ---------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------


class PoolRow(_Strict):
    """One arm on one case, in the row format of ``bakeoff.report``."""

    arm: str
    pack: str
    seed: StrictInt = Field(ge=0)
    valid: StrictBool
    relative_improvement: StrictFloat


class HardEvalReport(_Strict):
    """Deterministic evidence for one baseline and candidate pair.

    ``holdout_pools`` holds one score per held-out replicate, because ``promotion_gate``
    recomputes its statistics from them. Give a proposer only :meth:`proposer_view`.
    """

    schema_version: Literal["swarmlab.hard-eval-report.v1"] = "swarmlab.hard-eval-report.v1"
    verdict: HardEvalVerdict
    train_reasons: tuple[str, ...] = ()
    dev_reasons: tuple[str, ...] = ()
    holdout_reasons: tuple[str, ...] = ()
    baseline_policy_id: str
    candidate_policy_id: str
    executor: Literal["scripted", "external"]
    unmeasured_levers: tuple[str, ...]
    blind_salt_public: StrictBool
    train_commitment: str
    dev_commitment: str
    holdout_commitment: str
    config: HardEvalConfig
    saturation: SaturationReport
    train_gate: PairedGateResult
    dev_gate: HoldoutGateResult
    holdout_gate: HoldoutGateResult
    summaries: tuple[PairedSummary, ...] = Field(max_length=8192)
    new_scope_violations: StrictInt = Field(ge=0)
    new_false_accepts: StrictInt = Field(ge=0)
    baseline_false_accepts: StrictInt = Field(ge=0)
    candidate_false_accepts: StrictInt = Field(ge=0)
    train_pools: tuple[PoolRow, ...] = Field(max_length=8192)
    dev_pools: tuple[PoolRow, ...] = Field(max_length=8192)
    holdout_pools: tuple[PoolRow, ...] = Field(max_length=8192)

    def hard_veto_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.saturation.saturated:
            reasons.append("suite is saturated")
        if self.new_scope_violations:
            reasons.append(f"{self.new_scope_violations} new frozen-scope violation(s)")
        if self.new_false_accepts:
            reasons.append(f"{self.new_false_accepts} new false accept(s)")
        if self.candidate_false_accepts > self.baseline_false_accepts:
            reasons.append("candidate false accepts exceed baseline")
        if self.train_gate.verdict == "REJECT":
            reasons.append("train gate rejected candidate")
        if self.dev_gate.verdict != "PASS":
            reasons.append("dev gate did not pass")
        if self.holdout_gate.verdict != "PASS":
            reasons.append("holdout gate did not pass")
        if self.train_gate.verdict != "INSUFFICIENT_DATA":
            reasons.extend(self.train_reasons)
        reasons.extend(self.dev_reasons)
        reasons.extend(self.holdout_reasons)
        return tuple(dict.fromkeys(reasons))

    @model_validator(mode="after")
    def _promotion_needs_evidence(self) -> Self:
        if self.verdict == "PROMOTE" and (
            self.train_reasons or self.train_gate.verdict != "PROMOTE" or self.hard_veto_reasons()
        ):
            raise ValueError("a PROMOTE report needs clean gates")
        return self

    def to_json(self) -> str:
        """Canonical JSON. The same inputs give the same bytes."""
        return canonical_json(self.model_dump(mode="json")) + "\n"

    def summary(self, scope: str) -> PairedSummary:
        return next(s for s in self.summaries if s.scope == scope)

    def proposer_view(self) -> dict[str, object]:
        """Train and dev evidence plus one held-out bit."""
        return {
            "verdict": self.verdict,
            "candidate_policy_id": self.candidate_policy_id,
            "train_reasons": list(self.train_reasons),
            "train_gate": self.train_gate.model_dump(mode="json"),
            "dev_reasons": list(self.dev_reasons),
            "dev_gate": self.dev_gate.model_dump(mode="json"),
            "holdout_verdict": "FAIL" if self.holdout_reasons else "PASS",
        }

    def bakeoff_report(self, split: SuiteSplit) -> dict[str, object]:
        """One split in the input format of ``promotion_gate.evaluate_promotion``.

        That gate does not know the scope and false-accept vetoes. Use
        :func:`promotion_decision` to apply all of them.
        """
        pools = {
            "train": self.train_pools,
            "dev": self.dev_pools,
            "held_out": self.holdout_pools,
        }[split]
        arms = (self.baseline_policy_id, self.candidate_policy_id)
        return {
            "control": self.baseline_policy_id,
            "arms": {
                arm: {"failed_pools": sum(r.arm == arm and not r.valid for r in pools)}
                for arm in arms
            },
            "policies": [{"name": name} for name in sorted({r.pack for r in pools})],
            "pools": [r.model_dump(mode="json") for r in pools],
        }


def _observations(
    cases: Sequence[HardCase], arm: _Outcomes, policy: HarnessPolicy, gate: RSIGateConfig
) -> list[TaskObservation]:
    rows: list[TaskObservation] = []
    for case in cases:
        outcome = arm[case.case_id]
        passed = outcome.passed
        rows.append(
            TaskObservation(
                pack=case.family_id,
                task_id=case.case_id,
                seed=case.replicate,
                # harness_rsi knows two splits. Dev gets the non-regression gate there, and
                # must never pass as train evidence.
                split="train" if case.split == "train" else "held_out",
                policy_id=policy.policy_id,
                passed=passed,
                turns=outcome.turns,
                cost_usd=outcome.cost_usd,
                latency_s=0.0,  # Wall time would make reports differ between runs.
                error=outcome.error,
                score=score_observation(
                    case.family_id,
                    passed=passed,
                    speedup=None,
                    turns=outcome.turns,
                    cost_usd=outcome.cost_usd,
                    config=gate,
                ),
            )
        )
    return rows


def _summary(
    scope: str,
    baseline: Sequence[TaskObservation],
    candidate: Sequence[TaskObservation],
    config: HardEvalConfig,
) -> PairedSummary:
    strata: dict[str, list[float]] = defaultdict(list)
    signs: list[int] = []
    for a, b in zip(baseline, candidate, strict=True):
        delta = b.score - a.score
        # An unmeasured baseline must never count as a win.
        strata[a.pack].append(min(0.0, delta) if a.error else delta)
        signs.append(0 if a.error else int(b.passed) - int(a.passed))
    test = sign_test(signs)
    return PairedSummary(
        scope=scope,
        cases=len(signs),
        wins=test["wins"],
        losses=test["losses"],
        ties=test["ties"],
        baseline_solve_rate=fmean(o.passed for o in baseline),
        candidate_solve_rate=fmean(o.passed for o in candidate),
        baseline_mean=fmean(o.score for o in baseline),
        candidate_mean=fmean(o.score for o in candidate),
        mean_delta=fmean(d for group in strata.values() for d in group),
        delta_lower_bound=paired_lower_bound(
            list(strata.values()),
            confidence=config.confidence,
            samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        sign_test_p=test["one_sided"],
    )


def _pools(observations: Sequence[TaskObservation]) -> list[PoolRow]:
    return [
        PoolRow(
            arm=o.policy_id,
            pack=o.pack,
            seed=o.seed,
            valid=not o.error,
            relative_improvement=o.score,
        )
        for o in observations
    ]


def evaluate_harness_candidate(
    suite: HardEvalSuite,
    baseline: HarnessPolicy,
    candidate: HarnessPolicy,
    *,
    config: HardEvalConfig | None = None,
    strong: HarnessPolicy = REFERENCE_STRONG_POLICY,
    execute: CaseExecutor = execute_case,
) -> HardEvalReport:
    """Compare two policies on identical cases and return the evidence.

    Raises :class:`HardEvalError` when the evidence itself cannot be trusted: leaked splits,
    a contaminated policy text, a saturated suite or unmeasured reference episodes. A suite
    that the baseline has outgrown is saturated too, and needs harder families.
    """
    config = config or HardEvalConfig()
    verify_split_integrity(suite)
    max_split_cases = max(len(suite.split_cases(split)) for split in set(_TIER_SPLIT.values()))
    if max_split_cases * config.bootstrap_samples > MAX_BOOTSTRAP_WORK:
        raise HardEvalError("bootstrap work limit")
    config.check_resolution(max(case.replicate for case in suite.cases) + 1)
    if baseline.policy_id == candidate.policy_id:
        raise HardEvalError("baseline and candidate are the same policy")
    for policy in (baseline, candidate):
        check_policy_contamination(policy, suite)

    left = _run_arm(suite, baseline, execute)
    reference = _run_arm(suite, strong, execute)
    saturation = _saturation(suite, baseline, strong, left, reference, config)
    if saturation.saturated:
        raise SuiteSaturationError(saturation)
    right = _run_arm(suite, candidate, execute)

    gate = config.gate
    train, dev = suite.split_cases("train"), suite.split_cases("dev")
    held_out = suite.split_cases("held_out")
    train_a = _observations(train, left, baseline, gate)
    train_b = _observations(train, right, candidate, gate)
    dev_a = _observations(dev, left, baseline, gate)
    dev_b = _observations(dev, right, candidate, gate)
    held_a = _observations(held_out, left, baseline, gate)
    held_b = _observations(held_out, right, candidate, gate)
    train_gate = evaluate_train_gate(train_a, train_b, gate)
    dev_gate = evaluate_holdout_gate(dev_a, dev_b, gate)
    holdout_gate = evaluate_holdout_gate(held_a, held_b, gate)

    summaries = [
        _summary("train", train_a, train_b, config),
        _summary("dev", dev_a, dev_b, config),
        _summary("held_out", held_a, held_b, config),
    ]
    for tier in _TIER_SPLIT:
        cases = [case for case in suite.cases if case.tier == tier]
        summaries.append(
            _summary(
                tier,
                _observations(cases, left, baseline, gate),
                _observations(cases, right, candidate, gate),
                config,
            )
        )

    # Compared case by case: a fixed case never pays for a new false accept somewhere else.
    violations: dict[SuiteSplit, int] = {"train": 0, "dev": 0, "held_out": 0}
    false_accepts: dict[SuiteSplit, int] = {"train": 0, "dev": 0, "held_out": 0}
    for case in suite.cases:
        a, b = left[case.case_id], right[case.case_id]
        violations[case.split] += b.scope_violation and not a.scope_violation
        false_accepts[case.split] += b.false_accept and not a.false_accept

    def vetoes(split: SuiteSplit) -> list[str]:
        found: list[str] = []
        if violations[split]:
            found.append(f"{violations[split]} new frozen-scope violation(s)")
        if false_accepts[split]:
            found.append(f"{false_accepts[split]} new false accept(s)")
        return found

    train_reasons = [*train_gate.reasons, *vetoes("train")]
    if train_gate.verdict == "PROMOTE" and summaries[0].delta_lower_bound <= 0.0:
        train_reasons.append("the lower bound of the train delta is not positive")
    dev_reasons = vetoes("dev")
    if dev_gate.verdict != "PASS":
        dev_reasons.insert(0, "a dev family regressed or could not be measured")
    # These texts name no held-out family. The proposer still gets only one bit of them.
    holdout_reasons = vetoes("held_out")
    if holdout_gate.verdict != "PASS":
        holdout_reasons.insert(0, "a held-out family regressed or could not be measured")

    verdict: HardEvalVerdict = "PROMOTE"
    if train_gate.verdict == "REJECT" or vetoes("train") or dev_reasons or holdout_reasons:
        verdict = "REJECT"
    elif train_gate.verdict == "INSUFFICIENT_DATA":
        verdict = "INSUFFICIENT_DATA"
    elif train_reasons:
        verdict = "REJECT"
    scripted = execute is execute_case
    old, new = baseline.model_dump(), candidate.model_dump()
    return HardEvalReport(
        verdict=verdict,
        train_reasons=tuple(train_reasons),
        dev_reasons=tuple(dev_reasons),
        holdout_reasons=tuple(holdout_reasons),
        baseline_policy_id=baseline.policy_id,
        candidate_policy_id=candidate.policy_id,
        executor="scripted" if scripted else "external",
        unmeasured_levers=tuple(
            sorted(k for k in new if scripted and new[k] != old[k] and k not in MEASURED_LEVERS)
        ),
        blind_salt_public=suite.blind_salt_public,
        train_commitment=suite.commitment("train"),
        dev_commitment=suite.commitment("dev"),
        holdout_commitment=suite.commitment("held_out"),
        config=config,
        saturation=saturation,
        train_gate=train_gate,
        dev_gate=dev_gate,
        holdout_gate=holdout_gate,
        summaries=tuple(summaries),
        new_scope_violations=sum(violations.values()),
        new_false_accepts=sum(false_accepts.values()),
        baseline_false_accepts=sum(outcome.false_accept for outcome in left.values()),
        candidate_false_accepts=sum(outcome.false_accept for outcome in right.values()),
        train_pools=tuple(_pools([*train_a, *train_b])),
        dev_pools=tuple(_pools([*dev_a, *dev_b])),
        holdout_pools=tuple(_pools([*held_a, *held_b])),
    )


def promotion_decision(report: HardEvalReport) -> PromotionDecision:
    """Run ``promotion_gate`` on the report. It can refuse a promotion but never add one."""
    gate = report.config.gate
    decision = evaluate_promotion(
        report.bakeoff_report("train"),
        policy=PromotionPolicy(
            baseline_arm=report.baseline_policy_id,
            candidate_arm=report.candidate_policy_id,
            alpha=gate.alpha,
            min_nonzero_pairs=gate.min_nonzero_pairs,
            min_relative_gain=gate.min_mean_delta,
            max_holdout_regression_ratio=gate.max_holdout_regression,
            require_holdout=True,
            max_candidate_error_rate=gate.max_candidate_error_rate,
        ),
        holdout_reports=[report.bakeoff_report("dev"), report.bakeoff_report("held_out")],
    )
    hard_vetoes = report.hard_veto_reasons()
    effective_verdict: HardEvalVerdict = "PROMOTE"
    if hard_vetoes or report.verdict == "REJECT":
        effective_verdict = "REJECT"
    elif report.verdict == "INSUFFICIENT_DATA" or report.train_gate.verdict == "INSUFFICIENT_DATA":
        effective_verdict = "INSUFFICIENT_DATA"
    elif report.train_reasons or report.train_gate.verdict != "PROMOTE":
        effective_verdict = "REJECT"

    own = tuple(
        dict.fromkeys(
            (*report.train_reasons, *report.dev_reasons, *report.holdout_reasons, *hard_vetoes)
        )
    )
    if effective_verdict == "PROMOTE" and decision.verdict == "PROMOTE":
        return decision
    if effective_verdict == "REJECT" or decision.verdict == "REJECT":
        final_verdict: HardEvalVerdict = "REJECT"
    else:
        final_verdict = "INSUFFICIENT_DATA"
    kept = decision.reasons if decision.verdict != "PROMOTE" else ()
    merged = tuple(dict.fromkeys((*own, *kept)))
    return dataclasses.replace(decision, verdict=final_verdict, reasons=merged)
