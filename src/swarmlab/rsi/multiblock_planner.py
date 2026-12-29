"""Offline multi-block A/B planner: block count, router spend and Witness time.

Input (multiblock-pilot/v1, NO WRITER EXISTS on main, assemble it yourself):
schema, arms, comparisons [{control, treatment}], hills, and optionally alpha
(default and maximum 0.05), sides (two_sided by default, or one_sided in favour
of treatment), target_power (default 0.8), spend_basis, witness_workers and
budget_cap_usd for all hills together. A hill is one candidate problem pack:
problem_pack (controlled_ab.Pack), pilot, optional planned_blocks and optional
effects [{control, treatment, win_probability, tie_probability}]. A pilot block
is {block, runs}, with one run per arm: {arm, complete, spend_usd, wall_seconds,
witness_job_seconds}. The last is a list in submission order, one entry per
Witness execution, replicates included (verify_wall_ms / 1000 of a
witness.admission event). wall_seconds is the arm without its Witness time.

Optional means that the file parses, not that the plan can be READY. READY needs
spend_basis router_total_shared_by_tokens or router_total_shared_by_episode, and
witness_workers. A missing basis, not_recorded or router_total_pending gives
INCOMPLETE, and such costs are neither projected nor held against the cap. Any
other basis is refused. Probabilities have at most six decimals and are shares
of ALL blocks: win_probability is not conditional on the block not being a tie.
At most 128 blocks per hill are searched or accepted.

Test: exact sign flip of the summed paired deltas, ties dropped, Holm over the
comparisons of ONE hill. With n nonzero blocks the smallest p is sides / 2^n.
Nothing is rejected unless the smallest p reaches alpha / m, so the floor is the
smallest n with sides / 2^n <= alpha / m. A floor is not power.

Power, only for declared effects: blocks are independent, treatment wins, ties
or loses with the declared probabilities and all nonzero deltas have the same
magnitude, so the test is a sign test. Exact sum over all outcomes, rejection in
favour of treatment only, at alpha / m. Holm can only add to that. Each comparison
is judged on its own: nothing checks whether the declared effects fit together.

Queue: arms and hills run one after another. When an arm run ends, all its jobs
enter one first-in first-out queue served by witness_workers identical workers.
The next run starts when the queue is empty: no overlap, no transfer time, no
retries. Each pilot run is scheduled this way, then mean and maximum per arm are
multiplied by the block count.

Relation to the other tests in the repo: see NOTES.
"""

import errno
import heapq
import os
import re
import secrets
import stat
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache
from json import loads
from math import comb
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import Field, PlainValidator

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.secret_guard import detect_in_object
from swarmlab.rsi import _bounded
from swarmlab.rsi.controlled_ab import Frozen, Pack, canonical, digest

type Row = dict[str, Any]
type Pair = tuple[str, str]
LIMIT = 1024 * 1024
MAX_BLOCKS = 128
VERIFIER_BLOCKS = 24  # the most that ab_report_verifier.audit accepts
MAX_ALPHA = Fraction(1, 20)
UNUSABLE_USD = Fraction(1, 10**7)
PROBABILITY_UNIT = 10**6
ROUTER_BASES = ("router_total_shared_by_tokens", "router_total_shared_by_episode")
PENDING_BASES = ("not_recorded", "router_total_pending")
LABEL = r"^[a-zA-Z0-9][a-zA-Z0-9_.:/+-]*$"
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
REACHABLE = "SIGNIFICANCE_REACHABLE_ONLY"
POWERED = "MARGINAL_POWER_FOR_DECLARED_EFFECT"
INPUT = (
    "Input: multiblock-pilot/v1, described in the module docstring. READY needs witness_workers "
    f"and spend_basis {' or '.join(ROUTER_BASES)}. A missing basis, {' or '.join(PENDING_BASES)} "
    "gives INCOMPLETE; any other basis is refused. win_probability and tie_probability have at "
    "most six decimals and are shares of all blocks, so wins are not conditional on no tie. "
    f"At most {MAX_BLOCKS} blocks per hill are searched or accepted."
)
NOTES = (
    "Offline planning only, never triggers spend. The pilot file is unsigned and no code on main writes it. False or copied measurements cannot be detected.",
    "SIGNIFICANCE_REACHABLE_ONLY is not power. It means that a significant result is possible. At the floor every block must be nonzero and point the same way. A tied block does not count.",
    "MARGINAL_POWER_FOR_DECLARED_EFFECT means that each comparison alone reaches the target at alpha / m if the declared win and tie probabilities are true, blocks are independent and nonzero deltas are equally large. It is no evidence that the effect exists. Unequal magnitudes can raise or lower power; power_any_magnitudes counts only unanimous outcomes and holds for all magnitudes.",
    "Each comparison is judged on its own. Nobody checks whether the declared effects fit together, and no power for all comparisons together is given.",
    "The verdict and promise of a hill cover that hill only. Another hill or the shared budget cap can still stop the plan. Only the plan verdict allows a start.",
    "Two-sided is the default. One-sided tests treatment better than control and must be chosen before any data. Sign flips assume that paired deltas are symmetric about zero under the null.",
    "Holm covers the comparisons of one hill, not several hills. floor_blocks_all_hills_one_family shows the floor if a claim covers all of them.",
    "Exact power can fall when a block is added. A larger count is checked itself, never assumed sufficient.",
    "Plan for fresh blocks: pilot blocks do not count. Seeds, arm order, matched arm budgets and held-out status are not planned or checked here.",
    "Costs are exact fractions of the written decimals, in router list-price equivalent USD, not cash. The budget check uses the largest pilot value per arm. That is not an upper bound, and neither is the mean. With one pilot block both are the same number.",
    "A spend of 0, free or at most 1e-7 USD is not a usable cost and gives INCOMPLETE. Without a confirmed router basis no cost is usable: none is projected or held against the cap. With one, the known costs alone can prove that the cap is exceeded.",
    "The warning more_blocks_than_ab_report_verifier_accepts means that a hill needs more than 24 blocks. That verifier cannot check such a study. The verdict does not change.",
    "Queue model: arms and hills one after another; at the end of an arm run all its Witness jobs enter one first-in first-out queue with witness_workers identical workers; the next run starts when it is empty. No overlap, transfer time or retries. Time is a projection from the pilot, not a promise. If wall_seconds already includes Witness time, it is counted twice.",
    "Analysis elsewhere differs. coord_diagnostics: two-sided, Holm over three comparisons, exact up to 16 nonzero pairs and sampled above. ab_report_verifier: one-sided, Bonferroni 1/40, at most 24 blocks, lowers ties to the end of their interval, and quarantines runs with 1000 ms of queue time. bakeoff: one-sided, at least 8 pairs including ties and by default 5 nonzero.",
    "ab_power_audit counts rejections in both directions, takes a mean effect with a variance bound, and fixes the number of ties. Here only rejections in favour of treatment count, and ties are random. The two can therefore ask for different sizes.",
    "A digest shows that content is unchanged, not when it was written. Show the time of preregistration by other means, for example a dated public commit. input_sha256 covers the sorted input in this plan, not the bytes of the pilot file.",
)


class _Refusal(ValueError):
    """Only fixed diagnostic codes, never input values."""


def _number(value: object) -> Fraction:
    if type(value) not in (int, Decimal):
        raise ValueError("number required")
    result = Fraction(cast(int | Decimal, value))
    if not 0 <= result <= 10**12:
        raise ValueError("number out of range")
    return result


def _probability(value: object) -> Fraction:
    result = _number(value)
    if result > 1 or PROBABILITY_UNIT % result.denominator:
        raise ValueError("probability needs at most six decimals")
    return result


def _spend(value: object) -> Fraction | Literal["free"]:
    return "free" if value == "free" else _number(value)


Number = Annotated[Fraction, PlainValidator(_number)]
Probability = Annotated[Fraction, PlainValidator(_probability)]
Spend = Annotated[Fraction | Literal["free"], PlainValidator(_spend)]
Label = Annotated[str, Field(min_length=1, max_length=160, pattern=LABEL)]
Blocks = Annotated[int, Field(ge=1, le=MAX_BLOCKS)]


class Comparison(Frozen):
    control: Label
    treatment: Label

    @property
    def pair(self) -> Pair:
        return self.control, self.treatment


class Effect(Comparison):
    win_probability: Probability
    tie_probability: Probability


class Run(Frozen):
    """Missing measurements stay None. They are never read as zero."""

    arm: Label
    complete: bool | None = None
    spend_usd: Spend | None = None
    wall_seconds: Number | None = None
    witness_job_seconds: list[Number] | None = Field(default=None, max_length=4096)


class PilotBlock(Frozen):
    block: int = Field(ge=0, lt=2**53)
    runs: list[Run] = Field(max_length=6)


class Hill(Frozen):
    problem_pack: Pack
    planned_blocks: Blocks | None = None
    effects: list[Effect] = Field(default=[], max_length=15)
    pilot: list[PilotBlock] = Field(default=[], max_length=MAX_BLOCKS)


class Pilot(Frozen):
    schema_: Literal["multiblock-pilot/v1"] = Field(alias="schema")
    arms: list[Label] = Field(min_length=2, max_length=6)
    comparisons: list[Comparison] = Field(min_length=1, max_length=15)
    hills: list[Hill] = Field(min_length=1, max_length=64)
    alpha: Number = MAX_ALPHA
    sides: Literal["two_sided", "one_sided"] = "two_sided"
    target_power: Number = Fraction(4, 5)
    spend_basis: str | None = None
    witness_workers: int | None = Field(default=None, ge=1, le=1024)
    budget_cap_usd: Number | None = None


# Exact statistics


def nonzero_blocks_needed(level: Fraction, sides: int) -> int:
    """Smallest n whose most extreme outcome, p = sides / 2^n, reaches the level."""
    if level <= 0:
        raise ValueError("level must be positive")
    n = 0
    while Fraction(sides, 1 << n) > level:
        n += 1
    return n


def holm_steps(alpha: Fraction, comparisons: int, sides: int) -> list[Row]:
    levels = [alpha / (comparisons - i) for i in range(comparisons)]
    return [
        dict(step=i + 1, level=level, nonzero_blocks=nonzero_blocks_needed(level, sides))
        for i, level in enumerate(levels)
    ]


@lru_cache(maxsize=1024)
def power_curve(
    win: Fraction, tie: Fraction, level: Fraction, sides: int, limit: int = MAX_BLOCKS
) -> tuple[Fraction, ...]:
    """Exact power for 0..limit blocks, rejecting in favour of treatment only.

    First, for each count n of nonzero blocks, sum the weights of all rejected
    outcomes: at most x losses, where sides * P(Bin(n, 1/2) <= x) <= level. Then
    average over the binomial count of ties. Integers over one denominator.
    """
    loss = 1 - win - tie
    unit = PROBABILITY_UNIT
    w, t, x = (int(p * unit) for p in (win, tie, loss))
    if min(w, t, x) < 0 or Fraction(w, unit) != win or Fraction(t, unit) != tie:
        raise ValueError("invalid probabilities")
    rejected: list[int] = []
    for n in range(limit + 1):
        tail = total = 0
        for losses in range((n + 1) // 2):
            tail += comb(n, losses)
            if sides * tail * level.denominator > level.numerator << n:
                break
            total += comb(n, losses) * w ** (n - losses) * x**losses
        rejected.append(total)
    return tuple(
        Fraction(sum(comb(b, n) * rejected[n] * t ** (b - n) for n in range(b + 1)), unit**b)
        for b in range(limit + 1)
    )


def unanimous_power(win: Fraction, tie: Fraction, needed: int, blocks: int) -> Fraction:
    """Probability of no loss and enough wins: significant for all magnitudes."""
    terms = (comb(blocks, n) * win**n * tie ** (blocks - n) for n in range(needed, blocks + 1))
    return sum(terms, Fraction())


def drain_seconds(jobs: Iterable[Fraction], workers: int) -> Fraction:
    """Time until a first-in first-out queue, full at time 0, is empty."""
    free = [Fraction()] * workers
    end = Fraction()
    for job in jobs:
        done = heapq.heappop(free) + job
        heapq.heappush(free, done)
        end = max(end, done)
    return end


# Planning


def _repeats(values: list[Any]) -> bool:
    return len(set(values)) != len(values)


def _check(doc: Pilot) -> None:
    """Refuse contradictions. Collect all codes, so that input order cannot matter."""
    arms = {*doc.arms}
    packs = [hill.problem_pack for hill in doc.hills]
    planned = {c.pair for c in doc.comparisons}
    effects = [e for hill in doc.hills for e in hill.effects]
    pilot = [block for hill in doc.hills for block in hill.pilot]
    checks = dict(
        duplicate_arm=_repeats(doc.arms),
        alpha_out_of_range=not 0 < doc.alpha <= MAX_ALPHA,
        target_power_out_of_range=not doc.alpha < doc.target_power < 1,
        arm_compared_with_itself=any(c.control == c.treatment for c in doc.comparisons),
        unknown_arm=any(not {*pair} <= arms for pair in planned)
        or any(run.arm not in arms for block in pilot for run in block.runs),
        duplicate_comparison=_repeats([frozenset(c.pair) for c in doc.comparisons]),
        duplicate_hill=_repeats([p.problem for p in packs])
        or _repeats([p.content_sha256 for p in packs]),
        invalid_problem_pack=any(
            not re.fullmatch(LABEL, p.problem)
            or len(p.problem) > 160
            or len(p.witness) > 256
            or not p.witness.isprintable()
            or not p.witness.strip()
            for p in packs
        ),
        not_router_spend=doc.spend_basis not in (None, *ROUTER_BASES, *PENDING_BASES),
        duplicate_effect=any(_repeats([e.pair for e in hill.effects]) for hill in doc.hills),
        effect_without_comparison=any(e.pair not in planned for e in effects),
        effect_does_not_favour_treatment=any(
            not 0 <= 1 - e.win_probability - e.tie_probability < e.win_probability for e in effects
        ),
        duplicate_pilot_block=any(_repeats([b.block for b in hill.pilot]) for hill in doc.hills),
        duplicate_arm_run=any(_repeats([r.arm for r in block.runs]) for block in pilot),
    )
    if any(checks.values()):
        raise _Refusal(*sorted(code for code, bad in checks.items() if bad))


def _sorted(doc: Pilot) -> Pilot:
    """One order for equal inputs. Only the order of Witness jobs has a meaning."""

    def hill(item: Hill) -> Hill:
        pilot = [
            b.model_copy(update=dict(runs=sorted(b.runs, key=lambda r: r.arm)))
            for b in sorted(item.pilot, key=lambda b: b.block)
        ]
        effects = sorted(item.effects, key=lambda e: e.pair)
        return item.model_copy(update=dict(pilot=pilot, effects=effects))

    return doc.model_copy(
        update=dict(
            arms=sorted(doc.arms),
            comparisons=sorted(doc.comparisons, key=lambda c: c.pair),
            hills=[hill(h) for h in sorted(doc.hills, key=lambda h: h.problem_pack.problem)],
        )
    )


def _plain(value: object) -> Any:
    """JSON shapes, with every fraction written exactly as a string."""
    if isinstance(value, Frozen):
        return {
            (field.alias or name): _plain(getattr(value, name))
            for name, field in type(value).model_fields.items()
        }
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in cast(Row, value).items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in cast(list[object], value)]
    return value


def _project(values: dict[str, list[Fraction]], pilots: int, blocks: int | None) -> Row | None:
    """None unless every arm has a usable value from every pilot block."""
    if not pilots or blocks is None or any(len(xs) != pilots for xs in values.values()):
        return None
    arms = {arm: dict(mean=sum(xs, Fraction()) / pilots, max=max(xs)) for arm, xs in values.items()}
    mean, top = (sum((a[key] for a in arms.values()), Fraction()) for key in ("mean", "max"))
    return dict(
        pilot_per_run=arms,
        per_block=dict(mean=mean, max=top),
        projected=dict(mean=blocks * mean, max=blocks * top),
    )


def _missing_shared(doc: Pilot) -> set[str]:
    missing: set[str] = set()
    if doc.witness_workers is None:
        missing.add("missing_witness_workers")
    if doc.spend_basis not in ROUTER_BASES:
        missing.add("missing_router_total")
    return missing


def _measure(doc: Pilot, hill: Hill) -> tuple[dict[str, dict[str, list[Fraction]]], set[str]]:
    """Usable pilot values per kind and arm, and what is missing.

    Includes the inputs that all hills share, because no hill is ready without them.
    """
    kinds = ("spend_usd", "arm_seconds", "witness_seconds")
    values: dict[str, dict[str, list[Fraction]]] = {k: {a: [] for a in doc.arms} for k in kinds}
    missing = _missing_shared(doc)
    verified: set[str] = set()
    if not hill.pilot:
        missing.add("no_pilot_blocks")
    for block in hill.pilot:
        if len(block.runs) != len(doc.arms):
            missing.add("missing_arm_run")
        for run in block.runs:
            if run.complete is not True:
                missing.add("unfinished_run")
            if run.spend_usd is None:
                missing.add("missing_spend")
            elif run.spend_usd == "free" or run.spend_usd <= UNUSABLE_USD:
                missing.add("unusable_spend")
            elif doc.spend_basis in ROUTER_BASES:
                values["spend_usd"][run.arm].append(run.spend_usd)
            if not run.wall_seconds:
                missing.add("missing_arm_time")
            else:
                values["arm_seconds"][run.arm].append(run.wall_seconds)
            jobs = run.witness_job_seconds
            if jobs is None or not all(jobs):
                missing.add("missing_witness_time")
            elif doc.witness_workers is not None:
                values["witness_seconds"][run.arm].append(drain_seconds(jobs, doc.witness_workers))
            if jobs:
                verified.add(run.arm)
    # An arm that never reached the Witness has no measured time, not a time of 0.
    if hill.pilot and verified != {*doc.arms}:
        missing.add("arm_without_witness_jobs")
        values["witness_seconds"] = {arm: [] for arm in doc.arms}
    return values, missing


def _verdict(refused: bool, missing: bool) -> str:
    return "REFUSED" if refused else "INCOMPLETE" if missing else "READY"


def _plan_hill(doc: Pilot, hill: Hill) -> tuple[Row, Fraction]:
    """One hill on its own, plus a floor for its budget figure from the usable costs.

    With effects for some comparisons only, the declared ones already need
    ``smallest`` blocks, so missing data cannot hide a budget that is too small.
    """
    sides = 2 if doc.sides == "two_sided" else 1
    level = doc.alpha / len(doc.comparisons)
    floor = nonzero_blocks_needed(level, sides)
    refused: set[str] = set()
    values, missing = _measure(doc, hill)
    curves = {
        e.pair: power_curve(e.win_probability, e.tie_probability, level, sides)
        for e in hill.effects
    }

    def enough(blocks: int) -> bool:
        return all(curve[blocks] >= doc.target_power for curve in curves.values())

    partial = 0 < len(curves) < len(doc.comparisons)
    if partial:
        missing.add("effect_missing_for_comparison")
    smallest = next((b for b in range(floor, MAX_BLOCKS + 1) if enough(b)), None)
    if smallest is None:
        refused.add("target_power_out_of_reach")
    blocks = hill.planned_blocks
    if blocks is None:
        blocks = None if partial else smallest
    elif blocks < floor:
        refused.add("below_significance_floor")
    elif not enough(blocks):
        refused.add("underpowered_for_declared_effect")
    power: list[Row] = [
        dict(
            control=e.control,
            treatment=e.treatment,
            power=curves[e.pair][blocks],
            power_any_magnitudes=unanimous_power(
                e.win_probability, e.tie_probability, floor, blocks
            ),
        )
        for e in hill.effects
        if blocks is not None
    ]
    known = sum((max(xs) for xs in values["spend_usd"].values() if xs), Fraction())
    pilots = len(hill.pilot)
    verdict = _verdict(bool(refused), bool(missing))
    # The spend of an unfinished run is a lower bound, never a projection.
    if "unfinished_run" in missing:
        pilots = 0
    return dict(
        problem=hill.problem_pack.problem,
        verdict=verdict,
        verdict_scope="this_hill_only",
        promise=None if verdict != "READY" else POWERED if curves else REACHABLE,
        findings=sorted(refused | missing),
        warnings=["more_blocks_than_ab_report_verifier_accepts"]
        if (blocks or 0) > VERIFIER_BLOCKS
        else [],
        floor_blocks=floor,
        smallest_sufficient_blocks=None if partial else smallest,
        planned_blocks=hill.planned_blocks,
        blocks=blocks,
        smallest_possible_p=None
        if blocks is None
        else min(Fraction(1), Fraction(sides, 1 << blocks)),
        ties_allowed_if_unanimous=None if blocks is None or blocks < floor else blocks - floor,
        power=power,
        pilot_blocks=len(hill.pilot),
        **{kind: _project(xs, pilots, blocks) for kind, xs in values.items()},
    ), (blocks or smallest or 0) * known


def plan(doc: Pilot) -> Row:
    """Plan every hill separately. The worst finding of any hill decides."""
    _check(doc)
    doc = _sorted(doc)
    sides = 2 if doc.sides == "two_sided" else 1
    m = len(doc.comparisons)
    planned = [_plan_hill(doc, hill) for hill in doc.hills]
    hills = [row for row, _ in planned]
    refused: set[str] = set()
    missing = _missing_shared(doc)
    if doc.budget_cap_usd is not None and sum(s for _, s in planned) > doc.budget_cap_usd:
        refused.add("over_budget_cap")
    total: Row = {}
    for kind in ("spend_usd", "arm_seconds", "witness_seconds"):
        parts = [row[kind]["projected"] for row in hills if row[kind] is not None]
        total[kind] = (
            {key: sum((p[key] for p in parts), Fraction()) for key in ("mean", "max")}
            if len(parts) == len(hills)
            else None
        )
    source = _plain(doc)
    return dict(
        verdict=_verdict(
            bool(refused) or any(h["verdict"] == "REFUSED" for h in hills),
            bool(missing) or any(h["verdict"] == "INCOMPLETE" for h in hills),
        ),
        findings=sorted(refused | missing),
        input=source,
        input_sha256=digest(source),
        design=dict(
            test="exact sign flip of summed paired deltas, ties dropped, Holm per hill",
            sides=doc.sides,
            alpha=doc.alpha,
            comparisons_per_hill=m,
            holm_steps=holm_steps(doc.alpha, m, sides),
            floor_blocks=nonzero_blocks_needed(doc.alpha / m, sides),
            floor_blocks_all_hills_one_family=nonzero_blocks_needed(
                doc.alpha / (m * len(hills)), sides
            ),
            target_power=doc.target_power,
            budget_basis="largest confirmed router cost per arm",
            budget_cap_usd=doc.budget_cap_usd,
        ),
        hills=hills,
        total=total,
    )


# Files


def _decimal(text: str) -> Decimal:
    value = Decimal(text)
    exponent = value.as_tuple().exponent
    if len(text) > 40 or not isinstance(exponent, int) or not -24 <= exponent <= 12:
        raise ValueError("unsupported decimal")
    return value


def _integer(text: str) -> int:
    if len(text) > 17:
        raise ValueError("unsupported integer")
    return int(text)


def decode(raw: bytes) -> Pilot:
    """Strict JSON, then the same text again with exact decimals."""
    text = raw.decode("utf-8")
    loads_strict_json(text)
    value: object = loads(text, parse_float=_decimal, parse_int=_integer)
    doc = Pilot.model_validate(value)
    if detect_in_object(value):
        raise _Refusal("credential_detected")
    return doc


@contextmanager
def _parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise ValueError("unsafe path")
    fd = os.open(path.anchor or ".", DIR)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path) -> bytes:
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY
    with (
        _parent(path) as parent,
        _bounded.regular(os.open(path.name, flags, dir_fd=parent), "rb") as src,
    ):
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
            raise ValueError("unsafe input")
        raw = src.read(LIMIT + 1)
        if len(raw) != info.st_size or os.fstat(src.fileno()).st_ctime_ns != info.st_ctime_ns:
            raise ValueError("unstable input")
        return raw


def compile_plan(pilot: Path) -> Row:
    """An absent file is INCOMPLETE. An unsafe or invalid one is REFUSED."""
    codes = ["invalid_pilot"]
    verdict = "REFUSED"
    body: Row | None = None
    try:
        body = plan(decode(_read(pilot)))
    except FileNotFoundError:
        codes, verdict = ["missing_pilot"], "INCOMPLETE"
    except OSError as exc:
        if exc.errno not in (errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.EISDIR):
            raise
        codes = ["unsafe_pilot"]
    except _Refusal as exc:
        codes = [str(code) for code in exc.args]
    except (ValueError, RecursionError, OverflowError, InvalidOperation):
        pass
    if body is None:
        body = dict(
            verdict=verdict,
            findings=codes,
            input=None,
            input_sha256=None,
            design=None,
            hills=[],
            total=None,
        )
    result = _plain(dict(schema="multiblock-plan/v1", notes=NOTES, **body))
    return dict(result, plan_sha256=digest(result))


def _decimals(text: str, *, up: bool) -> str:
    """Six decimals. Costs and times round up, power rounds down."""
    scaled = Fraction(text) * 10**6
    units = -(-scaled.numerator // scaled.denominator) if up else int(scaled)
    return f"{units // 10**6}.{units % 10**6:06d}"


def _amounts(label: str, projected: Row | None) -> str:
    if projected is None:
        return f"- {label}: not available"
    mean, top = projected["mean"], projected["max"]
    return (
        f"- {label}: {_decimals(top, up=True)} from the largest pilot values (exact {top}); "
        f"{_decimals(mean, up=True)} from the pilot mean (exact {mean})"
    )


LABELS = (
    ("spend_usd", "Router spend, USD"),
    ("arm_seconds", "Arm time, seconds"),
    ("witness_seconds", "Witness queue time, seconds"),
)


def render(result: Row) -> str:
    lines = [f"# Multi-block A/B plan: {result['verdict']}", ""]
    if result["verdict"] != "READY":
        lines += ["Not a usable plan. Figures below are diagnostics only.", ""]
    lines += [f"- Finding: `{code}`" for code in result["findings"]]
    if result["hills"]:
        lines.append(
            "- Verdicts of hills are local. Only the plan verdict in the title allows a start."
        )
    design: Row = result["design"] or {}
    if design:
        lines += [
            f"- Test: {design['test']}; {design['sides']}, alpha {design['alpha']}, {design['comparisons_per_hill']} comparisons per hill",
            f"- Floor: {design['floor_blocks']} nonzero blocks per hill, {design['floor_blocks_all_hills_one_family']} if all hills are one family. A floor is not power.",
            f"- Budget cap for all hills, USD: {design['budget_cap_usd'] or 'none declared'}, checked against the {design['budget_basis']}",
            *(
                f"- Holm step {s['step']}: p <= {s['level']} needs {s['nonzero_blocks']} nonzero blocks"
                for s in design["holm_steps"]
            ),
        ]
    for hill in result["hills"]:
        lines += [
            "",
            f"## `{hill['problem']}`: {hill['verdict']} (this hill only)",
            "",
            *(f"- Finding: `{code}`" for code in hill["findings"]),
            *(f"- Warning: `{code}`" for code in hill["warnings"]),
            f"- Promise: {hill['promise'] or 'none'}",
            f"- Blocks: {hill['blocks'] or 'not available'} (smallest sufficient: {hill['smallest_sufficient_blocks'] or 'not available'}; floor: {hill['floor_blocks']})",
            f"- Smallest possible p: {hill['smallest_possible_p'] or 'not available'}",
        ]
        if hill["ties_allowed_if_unanimous"] is not None:
            lines.append(
                f"- Tied blocks allowed if all others agree: {hill['ties_allowed_if_unanimous']}"
            )
        lines += [
            f"- Power, `{p['treatment']}` over `{p['control']}`: {_decimals(p['power'], up=False)} (target {design['target_power']}); for all magnitudes at least {_decimals(p['power_any_magnitudes'], up=False)}"
            for p in hill["power"]
        ]
        if len(hill["power"]) > 1:
            lines.append(
                "- Each comparison is judged on its own. Whether the declared effects fit together is not checked."
            )
        lines.append(f"- Pilot blocks: {hill['pilot_blocks']}")
        lines += [_amounts(name, hill[key] and hill[key]["projected"]) for key, name in LABELS]
    if result["total"] is not None:
        lines += ["", "## All hills, one after another", ""]
        lines += [_amounts(name, result["total"][key]) for key, name in LABELS]
    lines += [
        "",
        "Costs and times are rounded up, power is rounded down. The JSON file has the exact fractions.",
        "",
        "## Limits",
        "",
        *(f"- {note}" for note in result["notes"]),
        "",
        f"Input SHA-256 (sorted input): `{result['input_sha256'] or 'not available'}`",
        "",
        f"Plan SHA-256: `{result['plan_sha256']}`",
    ]
    return "\n".join(lines)


def publish(output: Path, result: Row) -> None:
    """Place both reports at once. Leave private staging on failure, never unlink by name."""
    reports = (("PLAN.md", render(result)), ("multiblock_plan.json", canonical(result)))
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError
        stage = ".multiblock-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, DIR, dir_fd=parent)
        try:
            for name, body in reports:
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with _bounded.regular(os.open(name, flags, 0o600, dir_fd=folder), "wb") as dest:
                    dest.write((body + "\n").encode())
                    dest.flush()
                    os.fsync(dest.fileno())
            os.fsync(folder)
            root = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(root / stage, root / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
