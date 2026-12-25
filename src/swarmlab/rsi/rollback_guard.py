"""Read-only post-promotion sentinel. No writer produces this envelope today.

Before monitoring, a trusted adapter must:
1. Call lane 16 (PR #253) verify_ledger with a separately stored LedgerHead.
   Require report.head == trusted_head: a later suffix is not anchored.
2. Project every entry in sequence into Entry, adding quarantine state and
   independently accepted reference panels. A rollback retires all artifacts
   after returns_to except the restored digest, including skipped artifacts.
3. Fix the thresholds, look budget and task-level design effect, then store
   Plan.head() separately. A raw ledger digest cannot authenticate the projection.
4. Verify Witness outcomes before each look. Retain the scheduled look and
   successful result's windows_sha256 independently for the next invocation.
   Never derive the prior pin from the new input. This stateless reader cannot
   authenticate receipts or prevent resets. Any look can be rerun with a
   different newest window. The caller must atomically store the first result
   for each look and refuse a second one. Allow space for the entire prefix:
   10,000 attempts per window maximum, 8 MiB total CLI input including references.

Each scheduled look tests its new window against the same preselected reference
(the latest eligible entry's accepted window, not selected for a high score).
Match by task and replicate, remove infra pairs, and collapse repeats to one vote
per task. Exact one-sided paired sign tests (McNemar for single binary pairs)
condition on non-ties. Under the null each task's two panels must be exchangeable,
independent across tasks, with noninformative missingness. Cost votes compare task
medians, not means. D >= 1 is a task-level variance inflation factor after
collapsing repeats. Cap votes at floor(usable tasks / D), taking tasks in
fixed digest order before seeing differences. D cannot repair cross-task dependence;
leave it unknown in that case. A provider update affecting all tasks can
look like a regression; D cannot correct such shifts. Bonferroni alpha/(3 * max_looks) controls family
error even with baseline reuse and dependent looks. No optional extra looks.

Only confirmed statistical and practical regressions carry forward; possible
concealment by infrastructure errors warns at that look only. In synthetic null
campaigns (four looks, alpha .05, D=1, one attempt per task, 65% pass, 10%
timeout, no infra, pass/timeout thresholds 10/5 percentage points, lognormal
costs with median 1000 microUSD and log SD .8, thresholds 1.5x and 10 microUSD),
about 87% at 20 tasks and 46% at 100 tasks saw at least one WARN. Log routine
practical_not_significant changes separately from higher-priority causes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from swarmlab.contracts.hashing import canonical_json, canonical_sha256, sha256_text

type Loop = Literal["loop1_policy", "loop2_checkpoint"]
_PLACEHOLDERS = frozenset(("0" * 64, sha256_text("")))


def _digest(value: str) -> str:
    if value in _PLACEHOLDERS:
        raise ValueError("placeholder digest")
    return value


Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$"), AfterValidator(_digest)]
type Verdict = Literal["HOLD", "WARN", "ROLLBACK", "REFUSED"]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False, revalidate_instances="always"
    )


class Attempt(Record):
    attempt_id: Digest
    task_sha256: Digest
    replicate: int = Field(ge=0, lt=10000)
    outcome: Literal["pass", "fail", "timeout", "infra"]
    cost_microusd: int = Field(ge=0, le=10**15)

    @property
    def key(self) -> tuple[str, int]:
        return self.task_sha256, self.replicate


class Window(Record):
    """Half-open interval. Counts derive from disjoint verified outcomes.

    task_set_sha256 is canonical_sha256(sorted(a.key for a in attempts)).
    The pack and lock hashes must cover the complete evaluation suite.
    """

    loop: Loop
    artifact_sha256: Digest
    pack_sha256: Digest
    lock_sha256: Digest
    task_set_sha256: Digest
    number: int = Field(ge=1, le=100)
    start_ns: int = Field(ge=0, lt=2**63)
    end_ns: int = Field(gt=0, lt=2**63)
    verified: bool
    attempts: tuple[Attempt, ...] = Field(min_length=1, max_length=10000)

    @field_validator("attempts")
    @classmethod
    def _ordered(cls, rows: tuple[Attempt, ...]) -> tuple[Attempt, ...]:
        return tuple(sorted(rows, key=lambda a: a.key))


class Entry(Record):
    """Projection of one verified ledger entry, plus adapter annotations.

    accepted is a dedicated number-one reference panel or null, never a
    current monitoring window. Quarantine applies to the entire digest.
    """

    loop: Loop
    sequence: int = Field(ge=1)
    entry_digest: Digest
    parent_digest: Digest
    artifact_sha256: Digest
    previous_artifact_sha256: Digest | None
    kind: Literal["promotion", "rollback"]
    returns_to: Digest | None
    quarantined: bool
    accepted: Window | None


class Plan(Record):
    lineage: tuple[Entry, ...] = Field(max_length=1000)
    max_looks: int = Field(ge=1, le=100)
    alpha: float = Field(ge=1e-12, lt=1)
    design_effect: float | None = Field(ge=1, le=10000)
    pass_drop: float = Field(gt=0, le=1)
    timeout_increase: float = Field(gt=0, le=1)
    cost_ratio: float = Field(gt=1, le=1e15)
    # At one missing attempt in five, even the marginal pass rate has a
    # 20-point identification interval. Do not permit a more permissive policy.
    infra_rate: float = Field(gt=0, le=0.2)
    # Policy, not a statistical bound: suppress tiny changes (especially
    # 0 to 1 microUSD). Tune the 10 microUSD default to deployment prices.
    min_cost_increase_microusd: int = Field(default=10, ge=2, le=10**15)

    def head(self) -> str:
        return canonical_sha256({"rollback_plan_v1": Plan.model_validate(self)})


class Evidence(Record):
    plan: Plan
    windows: tuple[Window, ...] = Field(max_length=100)


class Counts(Record):
    attempts: int
    passes: int
    timeouts: int
    infrastructure_errors: int

    @classmethod
    def of(cls, window: Window) -> Counts:
        outcomes = [a.outcome for a in window.attempts]
        return cls(
            attempts=len(outcomes),
            passes=outcomes.count("pass"),
            timeouts=outcomes.count("timeout"),
            infrastructure_errors=outcomes.count("infra"),
        )


class Signal(Record):
    name: Literal["pass_drop", "timeout_increase", "median_cost_ratio"]
    change: float | Literal["unbounded"]
    threshold: float
    p_value: float
    significant: bool
    practical: bool
    median_increase_microusd: float | None = None
    minimum_increase_microusd: int | None = None


type WarningCode = Literal[
    "earlier_regression",
    "regression_unconfirmed",
    "infra_high",
    "infra_could_conceal",
    "sample_too_small",
    "dependence_unknown",
    "significant_not_practical",
    "practical_not_significant",
]

_WARNING_TEXT: dict[WarningCode, str] = {
    "earlier_regression": "Earlier regression detected. Review prior looks.",
    "regression_unconfirmed": "Significant and practical regression detected, but evidence quality blocks rollback. Review the remaining causes.",
    "infra_high": "High infrastructure error rate. Investigate before acting.",
    "infra_could_conceal": "Infrastructure errors could conceal a pass drop or timeout increase.",
    "sample_too_small": "Sample insufficient for significance even with unanimous votes.",
    "dependence_unknown": "Dependence unknown. Supply a justified task design effect.",
    "significant_not_practical": "Significant change below the practical threshold.",
    "practical_not_significant": "Practical threshold met without statistical significance.",
}


class Result(Record):
    """code is the primary WARN cause; causes lists all applicable warning codes.

    On ROLLBACK, code remains null even when causes records an earlier
    regression or possible concealment of a different signal.
    """

    verdict: Verdict
    reason: str
    anchored: bool
    code: WarningCode | None = None
    causes: tuple[WarningCode, ...] = ()
    advice: str = (
        "Advice only. No policy, checkpoint or ledger was changed. "
        "A provider update affecting all tasks can look like a regression; "
        "the design effect cannot correct for it."
    )
    loop: Loop | None = None
    current_sha256: str | None = None
    last_good_sha256: str | None = None
    look: int | None = None
    max_looks: int | None = None
    alpha_per_test: float | None = None
    design_effect: float | None = None
    baseline: Counts | None = None
    current: Counts | None = None
    matched_pairs: int = 0
    voting_tasks: int = 0
    signals: tuple[Signal, ...] = ()
    windows_sha256: str | None = None
    earlier_regressions: tuple[int, ...] = ()
    worst_case_pass_alarm: bool = False
    worst_case_timeout_alarm: bool = False

    def render(self, markdown: bool = False) -> str:
        if not markdown:
            return canonical_json(self) + "\n"
        fields = self.model_dump(exclude={"verdict", "reason", "advice"})
        lines = [f"# {self.verdict}", self.reason, self.advice]
        lines.extend(f"- {key}: `{canonical_json(value)}`" for key, value in fields.items())
        return "\n".join(lines) + "\n"


class _Refusal(Exception):
    pass


def _reference(plan: Plan) -> Window:
    seen: dict[str, str] = {}
    excluded: set[str] = set()
    artifacts: set[str] = set()
    prior: Entry | None = None
    for number, e in enumerate(plan.lineage, 1):
        if e.sequence != number or e.entry_digest in seen or e.entry_digest == e.parent_digest:
            raise _Refusal("Invalid lineage order or repeated entry.")
        if prior and (
            e.parent_digest != prior.entry_digest
            or e.previous_artifact_sha256 != prior.artifact_sha256
            or e.loop != prior.loop
        ):
            raise _Refusal("Broken lineage link or loop mismatch.")
        if not prior and e.previous_artifact_sha256:
            artifacts.add(e.previous_artifact_sha256)
        if e.kind == "rollback":
            if (
                not prior
                or seen.get(e.returns_to or "") != e.artifact_sha256
                or prior.artifact_sha256 == e.artifact_sha256
            ):
                raise _Refusal("Invalid rollback target.")
            target = next(
                i for i, item in enumerate(plan.lineage) if item.entry_digest == e.returns_to
            )
            excluded.update(
                item.artifact_sha256
                for item in plan.lineage[target + 1 : number - 1]
                if item.artifact_sha256 != e.artifact_sha256
            )
        elif e.returns_to is not None or e.artifact_sha256 in artifacts:
            raise _Refusal("Invalid promotion or artifact reuse.")
        if e.quarantined:
            excluded.add(e.artifact_sha256)
        artifacts.add(e.artifact_sha256)
        seen[e.entry_digest] = e.artifact_sha256
        prior = e
    if not prior or prior.accepted is not None or prior.artifact_sha256 in excluded:
        raise _Refusal("Missing or ineligible active artifact. Request manual review.")
    excluded.add(prior.artifact_sha256)
    for e in reversed(plan.lineage[:-1]):
        if e.accepted and e.artifact_sha256 not in excluded:
            return e.accepted
    raise _Refusal(
        "No eligible known-good artifact. Freeze promotion and collect a verified baseline for manual review."
    )


def _validate_windows(data: Evidence, baseline: Window) -> None:
    active = data.plan.lineage[-1]
    seen: set[str] = set()
    end = 0
    panels = [(e.accepted, e.artifact_sha256, 1) for e in data.plan.lineage if e.accepted]
    historical = len(panels)
    panels.extend((w, active.artifact_sha256, i) for i, w in enumerate(data.windows, 1))
    for index, (w, artifact, number) in enumerate(panels):
        if (
            not w.verified
            or w.loop != active.loop
            or w.artifact_sha256 != artifact
            or w.number != number
        ):
            raise _Refusal("Unverified, missing, reordered or misattributed window.")
        if w.start_ns < end or w.end_ns <= w.start_ns:
            raise _Refusal("Invalid or overlapping windows.")
        end = w.end_ns
        keys = [a.key for a in w.attempts]
        if len(set(keys)) != len(keys) or canonical_sha256(keys) != w.task_set_sha256:
            raise _Refusal("Invalid task/replicate panel.")
        for a in w.attempts:
            if a.attempt_id in seen:
                raise _Refusal("Repeated attempt ID.")
            seen.add(a.attempt_id)
        if index >= historical and (
            w.pack_sha256,
            w.lock_sha256,
            w.task_set_sha256,
        ) != (baseline.pack_sha256, baseline.lock_sha256, baseline.task_set_sha256):
            raise _Refusal("Pack, lock or task mix changed.")
        if all(a.outcome == "infra" for a in w.attempts):
            raise _Refusal(
                "No usable attempts. Repair infrastructure and repeat monitoring under a new plan."
            )


def _tail(worse: int, better: int) -> float:
    """P[Binomial(worse+better, 1/2) >= worse], integer recurrence."""
    n = worse + better
    total = term = 1
    for k in range(better):
        term = term * (n - k) // (k + 1)
        total += term
    return total / (1 << n)


def _signals(
    groups: dict[str, list[tuple[Attempt, Attempt]]], plan: Plan, alpha: float, votes: int
) -> tuple[Signal, ...]:
    def signal(
        name: Literal["pass_drop", "timeout_increase", "median_cost_ratio"],
        change: float | Literal["unbounded"],
        threshold: float,
        deltas: list[float],
        absolute: float | None = None,
    ) -> Signal:
        deltas = deltas[:votes]
        p = _tail(sum(x > 0 for x in deltas), sum(x < 0 for x in deltas))
        return Signal(
            name=name,
            change=change,
            threshold=threshold,
            p_value=p,
            significant=p <= alpha,
            practical=(change == "unbounded" or change >= threshold)
            and (absolute is None or absolute >= plan.min_cost_increase_microusd),
            median_increase_microusd=absolute,
            minimum_increase_microusd=plan.min_cost_increase_microusd
            if absolute is not None
            else None,
        )

    passes: list[float] = []
    timeouts: list[float] = []
    costs: list[float] = []
    ratios: list[float] = []
    total_pairs = 0
    for pairs in groups.values():
        passes.append(sum((a.outcome == "pass") - (b.outcome == "pass") for a, b in pairs))
        timeouts.append(sum((b.outcome == "timeout") - (a.outcome == "timeout") for a, b in pairs))
        left = [a.cost_microusd for a, _ in pairs]
        right = [b.cost_microusd for _, b in pairs]
        total_pairs += len(left)
        base, new = median(left), median(right)
        costs.append(new - base)
        ratios.append(new / base if base else (math.inf if new else 1.0))
    ratio = median(ratios)
    return (
        signal("pass_drop", sum(passes) / total_pairs, plan.pass_drop, passes),
        signal("timeout_increase", sum(timeouts) / total_pairs, plan.timeout_increase, timeouts),
        signal(
            "median_cost_ratio",
            "unbounded" if math.isinf(ratio) else ratio,
            plan.cost_ratio,
            costs,
            median(costs),
        ),
    )


def _worst_case(baseline: Window, current: Window, plan: Plan, alpha: float) -> tuple[bool, bool]:
    """Sensitivity only: impute baseline infra as passes, current infra as timeouts."""
    drops: dict[str, int] = defaultdict(int)
    spikes: dict[str, int] = defaultdict(int)
    for a, b in zip(baseline.attempts, current.attempts, strict=True):
        drops[a.task_sha256] += (a.outcome in ("pass", "infra")) - (b.outcome == "pass")
        spikes[a.task_sha256] += (b.outcome in ("timeout", "infra")) - (a.outcome == "timeout")

    def alarm(changes: dict[str, int], threshold: float) -> bool:
        if sum(changes.values()) / len(current.attempts) < threshold:
            return False
        votes = list(changes.values())[: math.floor(len(changes) / (plan.design_effect or 1))]
        return _tail(sum(x > 0 for x in votes), sum(x < 0 for x in votes)) <= alpha

    return alarm(drops, plan.pass_drop), alarm(spikes, plan.timeout_increase)


def evaluate(
    data: Evidence, *, trusted_head: str | None, look: int, previous_windows: str | None = None
) -> Result:
    """Check a complete prefix. The caller supplies its scheduled look separately."""
    if not trusted_head:
        return Result(
            verdict="REFUSED",
            anchored=False,
            reason="No trusted head. Obtain an independent plan pin.",
        )
    try:
        data = Evidence.model_validate(data)
    except ValueError:
        return Result(verdict="REFUSED", anchored=False, reason="Invalid evidence.")
    plan = data.plan
    if trusted_head != plan.head():
        return Result(verdict="REFUSED", anchored=False, reason="Trusted head mismatch.")
    if type(look) is not int or not 1 <= look <= plan.max_looks or len(data.windows) != look:
        return Result(
            verdict="REFUSED", anchored=True, reason="Missing window or outside planned looks."
        )
    expected = canonical_sha256(data.windows[:-1]) if look > 1 else None
    if previous_windows != expected:
        return Result(
            verdict="REFUSED", anchored=True, reason="Missing or mismatched previous window digest."
        )
    try:
        baseline = _reference(plan)
        _validate_windows(data, baseline)
        results = [_assess(plan, baseline, w) for w in data.windows]
    except _Refusal as exc:
        return Result(verdict="REFUSED", anchored=True, reason=str(exc))
    latest = results[-1]
    earlier = tuple(
        r.look
        for r in results[:-1]
        if r.look is not None and any(s.significant and s.practical for s in r.signals)
    )
    if earlier:
        latest = latest.model_copy(update={"causes": ("earlier_regression", *latest.causes)})
        if latest.verdict != "ROLLBACK":
            latest = latest.model_copy(
                update={
                    "verdict": "WARN",
                    "code": "earlier_regression",
                    "reason": _WARNING_TEXT["earlier_regression"],
                }
            )
        else:
            latest = latest.model_copy(
                update={"reason": latest.reason + " " + _WARNING_TEXT["earlier_regression"]}
            )
    return latest.model_copy(
        update={"windows_sha256": canonical_sha256(data.windows), "earlier_regressions": earlier}
    )


def _assess(plan: Plan, baseline: Window, current: Window) -> Result:
    groups: dict[str, list[tuple[Attempt, Attempt]]] = defaultdict(list)
    for a, b in zip(baseline.attempts, current.attempts, strict=True):
        if "infra" not in (a.outcome, b.outcome):
            groups[a.task_sha256].append((a, b))
    pairs = sum(map(len, groups.values()))
    if not pairs:
        raise _Refusal("No usable matched attempts. Repair infrastructure.")
    counts = (Counts.of(baseline), Counts.of(current))
    voting = math.floor(len(groups) / (plan.design_effect or 1))
    alpha = plan.alpha / (3 * plan.max_looks)
    signals = _signals(groups, plan, alpha, voting)
    worst_pass = worst_timeout = False
    if any(c.infrastructure_errors for c in counts):
        worst_pass, worst_timeout = _worst_case(baseline, current, plan, alpha)
    causes: list[WarningCode] = []
    if any(c.infrastructure_errors / c.attempts >= plan.infra_rate for c in counts):
        causes.append("infra_high")
    if plan.design_effect is None:
        causes.append("dependence_unknown")
    if 0.5**voting > alpha:
        causes.append("sample_too_small")
    confirmed = [s.significant and s.practical for s in signals]
    rollback = not causes and any(confirmed)
    if causes and any(confirmed):
        causes.insert(0, "regression_unconfirmed")
    if (worst_pass and not confirmed[0]) or (worst_timeout and not confirmed[1]):
        causes.append("infra_could_conceal")
    if any(s.significant and not s.practical for s in signals):
        causes.append("significant_not_practical")
    if any(s.practical and not s.significant for s in signals):
        causes.append("practical_not_significant")
    verdict: Verdict
    if rollback:
        verdict, reason = (
            "ROLLBACK",
            "Significant and practically important regression. Review restoration of last good artifact.",
        )
    elif causes:
        verdict, reason = "WARN", _WARNING_TEXT[causes[0]]
    else:
        verdict, reason = "HOLD", "No regression criterion met at this look."
    return Result(
        verdict=verdict,
        reason=reason,
        anchored=True,
        loop=current.loop,
        current_sha256=current.artifact_sha256,
        last_good_sha256=baseline.artifact_sha256,
        look=current.number,
        code=causes[0] if verdict == "WARN" else None,
        causes=tuple(causes),
        worst_case_pass_alarm=worst_pass,
        worst_case_timeout_alarm=worst_timeout,
        max_looks=plan.max_looks,
        alpha_per_test=alpha,
        design_effect=plan.design_effect,
        baseline=counts[0],
        current=counts[1],
        matched_pairs=pairs,
        voting_tasks=voting,
        signals=signals,
    )
