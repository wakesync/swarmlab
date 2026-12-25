"""Offline fixed-horizon design audit, not a test of superiority.

New input (no writer): ab-power/v1 with design paired or independent, planned
comparisons (AB, AC, BC), positive target_mde in raw metric units, pilot_span
(bound on possible scores), pilot_span_basis (predeclared_range required;
observed_range is insufficient), stopping (fixed,
unadjusted or adjusted), blocks, optional alpha, target_power and spend_tolerance
(defaults .05, .80 and .02). Each block has a unique integer seed and arms:
project Phase 1 summary.arms to complete, episodes, best_metric, spend_usd,
spend_basis and add a globally unique run_id from telemetry. Use router totals.
Deltas are derived, never supplied. The plan, independence, IDs, comparable
metrics, range, stopping disclosure and measurements are trusted assertions,
not authenticated. Each block is one run per arm, never one pair per episode.

Paired effects and variances describe nonzero deltas only, the population the
sign flip uses. Thus target_mde is the mean delta given a nonzero delta; the
all-block mean is that effect times the nonzero share. Independent effects are
differences in arm means over all blocks, including equal scores.

At effect d and planning variance V of a difference, use equal-magnitude
paired deltas +/-a, or independent binary scores 0,a with success probabilities
q and 1-q. Set a=d/(2q-1). Thus V=(a^2-d^2)/c with c=1 or 2. Round q down
on a 1/10000 grid (inflate variance); q=1/2 is the no-signal limit. These are
prospective sensitivity models, not fits to the shape or support of pilot data.
Paired power is for the two-sided sign flip of summed deltas (here a sign
test); independent power for label permutation of the difference in means
(here Fisher tails). Mann-Whitney shares the p floor, not the power claim.
Under the null require independent fair signs conditional on magnitudes or
exchangeable pooled labels, respectively. Only the declared design decides.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
from collections.abc import Generator
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache
from math import comb, isqrt
from pathlib import Path
from statistics import mean, variance
from typing import Any, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json

MAX_N = 128
MAX_BYTES = 512 * 1024
GRID = 10000
ARMS = dict(
    zip(
        "ABC",
        ("arm_a_solo", "arm_b_uncoordinated_parallel", "arm_c_coordinated_swarm"),
        strict=True,
    )
)
EXIT = {"POWERED": 0, "UNDERPOWERED": 1, "REFUSED": 2, "INCOMPLETE": 3}
type Row = dict[str, Any]
TESTS = {
    "paired": "Two-sided sign flip of summed deltas",
    "independent": "Two-sided label permutation of the difference in means",
}
ESTIMANDS = {
    "paired": "Mean delta among nonzero pairs (ties excluded)",
    "independent": "Difference in arm means over all blocks",
}
NOTES = (
    "A rank test such as Mann-Whitney can have far less power at the same mean effect. Only its minimum p is reported.",
    "The span decides the verdict. Fix it before the pilot from all scores that can occur, not the observed range. A false declaration cannot be detected.",
    "UNDERPOWERED means not shown to be sufficient. A loose span can make required sizes very large.",
    "Skewed mean-zero deltas can inflate sign-flip false positives: with +1 at 80% and -4 otherwise, all 10 signs are positive over 10% of the time and reject at alpha 0.05.",
    "Copied blocks with new seeds and run IDs cannot be detected. Even valid sequential designs are unsupported, not necessarily wrong.",
    "One independent block per seed. Inputs and fixed horizon are declarations; hidden looks cannot be detected. Only use pilot-based sizing on fresh data.",
    "Only the declared design decides. Holm first step alpha/m allows shared arms; separate marginal alternatives, not joint power or evidence of a win.",
    "Null: conditionally fair independent signs (paired), exchangeable labels (independent).",
    "Paired target_mde, variance, q and detectable effect all describe nonzero pairs. The all-block mean effect is the nonzero share times the conditional effect, so convert an all-block target before declaring it.",
    "IID pilot within declared span; marginal >=95% upper variance bound per contrast, conditional on the nonzero count if paired. Future variance transfer is assumed.",
    "Target: paired +/-a with P(+)=q or independent 0,a with probabilities q and 1-q. a=effect/(2q-1); q rounded down to 0.0001 (0.5 means no signal).",
    "Observed-effect plug-in is descriptive only. Minimum detectable effect squared uses the first passing q on this grid at current usable n.",
    "Sizes are first passing totals through 128, searching above current n for insufficient designs. Discrete power can fall at larger n. Null means unavailable. Rows on incomplete or refused designs are diagnostics only.",
    "Paired planning assumes floor(total blocks times pilot nonzero share) usable pairs. Power is conditional on this count, not averaged over a random tie rate.",
    "Independent sizes assume the pilot tie pattern. Round down both tails outside the central tie, keeping the remainder tied. Nonzero and tie shares are pilot estimates; plan spare blocks and recheck the exact size.",
    "Router list-price equivalent USD, not cash. Max/min - 1 per block (zero only matches zero). Estimates scale mean and observed range, not authorization.",
)


def paired_floor(nonzero: int) -> Fraction:
    return min(Fraction(1), Fraction(2, 1 << nonzero))


def _central_tie(pool: list[Fraction]) -> tuple[int, int]:
    """Counts strictly below and above the tie at the balanced split."""
    pivot = sorted(pool)[len(pool) // 2]
    return sum(x < pivot for x in pool), sum(x > pivot for x in pool)


def _projected_floor(n: int, tails: tuple[int, int], k: int) -> Fraction:
    """Stretch the sorted pool from 2n to 2k, rounding toward more ties.

    Sampling left endpoints would round one tail up, so reversing score
    direction could change the plan. Instead floor both strict tails. This
    reproduces exact multiples, and an untied cut stays untied (one tail
    already has n scores). Only the straddling tie multiplies extremes.
    """
    below, above = (count * k // n for count in tails)
    ways = comb(2 * k - below - above, k - below)
    return min(Fraction(1), Fraction(2 * ways, comb(2 * k, k)))


def rank_floor(pool: list[Fraction]) -> Fraction:
    """Exact balanced two-sided minimum p for mean and rank permutations."""
    n = len(pool) // 2
    return _projected_floor(n, _central_tie(pool), n)


@lru_cache(maxsize=2 * MAX_N)
def _rejections(n: int, level: Fraction, paired: bool) -> tuple[int, ...]:
    """Coefficients of q^i (1-q)^(trials-i) for all rejecting outcomes.

    Condition independent arms on total successes t. Extreme allocations have
    weights C(n,x) C(n,t-x); mirror the tail, then complement both arms for
    t>n. No permutations materialized. O(n^2) work, O(n) storage per size.
    """
    choose = [comb(n, i) for i in range(n + 1)]
    trials = n if paired else 2 * n
    counts = [0] * (trials + 1)
    for t in [n] if paired else range(n + 1):
        total = 1 << n if paired else comb(2 * n, t)
        tail = 0
        for x in range((t + 1) // 2):
            weight = choose[x] if paired else choose[x] * choose[t - x]
            tail += weight
            if 2 * tail * level.denominator > total * level.numerator:
                break
            i = x if paired else n - t + 2 * x
            copies = 1 if t == n else 2
            counts[i] += copies * weight
            counts[trials - i] += copies * weight
    return tuple(counts)


def power(n: int, level: Fraction, paired: bool, q: int) -> Fraction:
    coefficients = _rejections(n, level, paired)
    trials = len(coefficients) - 1
    hits = sum(w * q**i * (GRID - q) ** (trials - i) for i, w in enumerate(coefficients) if w)
    return Fraction(hits, GRID**trials)


def _probability(effect: Fraction, v: Fraction, paired: bool) -> int:
    if not effect:
        return GRID // 2
    squared = effect**2
    return GRID // 2 + isqrt((GRID // 2) ** 2 * squared // (squared + (1 if paired else 2) * v))


def _mde_squared(
    n: int, v: Fraction, level: Fraction, target: Fraction, paired: bool
) -> Fraction | None:
    # At fixed n, rejection increases with |excess wins|; conditional on that
    # count, labels are uniform. Scan grid by bisection of the power curve.
    lo, hi = GRID // 2, GRID
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power(n, level, paired, mid) >= target:
            hi = mid
        else:
            lo = mid
    if hi == GRID:
        return None
    r = Fraction(2 * hi - GRID, GRID)
    return (1 if paired else 2) * v * r * r / (1 - r * r)


def _variance_bound(n: int, span: Fraction, sample: Fraction, paired: bool) -> Fraction:
    """Hoeffding on the order-two U statistic for variance.

    Kernel = half the squared difference of two deltas, or sum of the
    two arm kernels. Range R = 2 span^2 or span^2. Average over random
    disjoint pairings (Jensen); k=floor(n/2) independent terms. Tail <=
    exp(-2 k eps^2/R^2) <= exp(-3). Also cap by Popoviciu, including n<2.
    Paired n counts nonzero deltas, which are IID given that count.
    """
    width = (2 if paired else 1) * span**2
    k = n // 2
    if not k:
        return width / 2
    margin = Fraction(1 + isqrt(3 * GRID**2 // (2 * k)), GRID)
    return min(width / 2, sample + width * margin)


def _projection(costs: dict[str, list[Fraction]], n: int | None, episodes: int) -> Row | None:
    if n is None:
        return None
    return {
        arm: dict(
            episodes=n * episodes, usd=n * mean(xs), low_usd=n * min(xs), high_usd=n * max(xs)
        )
        for arm, xs in costs.items()
    }


def _curve(q: int, level: Fraction, target: Fraction, paired: bool) -> set[int]:
    return {n for n in range(1, MAX_N + 1) if power(n, level, paired, q) >= target}


def _comparison(
    pair: str,
    scores: dict[str, list[Fraction]],
    costs: dict[str, list[Fraction]],
    episodes: int,
    span: Fraction,
    mde: Fraction,
    level: Fraction,
    target: Fraction,
    paired: bool,
) -> tuple[Row, set[int]]:
    a, b = (scores[key] for key in pair)
    deltas = [y - x for x, y in zip(a, b, strict=True)]
    n = len(deltas)
    changed = [x for x in deltas if x]
    nonzero = len(changed)
    # Sign flips ignore ties. Effect, variance and its bound must describe the
    # same nonzero pairs as the power calculation, or ties dilute the variance.
    population = changed if paired else deltas
    usable = len(population)
    effect = mean(population) if population else None
    sample = None
    if usable > 1:
        sample = variance(changed) if paired else variance(a) + variance(b)
    upper = _variance_bound(usable, span, sample or Fraction(0), paired)
    p_floor = paired_floor(nonzero)
    tails = _central_tie(a + b)
    u_floor = _projected_floor(n, tails, n)
    resolution = (p_floor if paired else u_floor) <= level
    q = _probability(mde, upper, paired)

    def total_sizes(probability: int) -> set[int]:
        curve = _curve(probability, level, target, paired)
        return {
            k
            for k in range(1, MAX_N + 1)
            if k * usable // n in curve and (paired or _projected_floor(n, tails, k) <= level)
        }

    passing = total_sizes(q)
    sufficient = n in passing and resolution
    # Discrete power can dip below target after an earlier passing size.
    # Never suggest shrinking an insufficient study to exploit such a dip.
    if not sufficient:
        passing = {k for k in passing if k > n}
    required = min(passing, default=None)
    pair_costs = {key: costs[key] for key in pair}
    observed = None
    if effect is not None and sample is not None:
        plugin = _probability(abs(effect), sample, paired)
        size = min(total_sizes(plugin), default=None)
        observed = dict(
            q=Fraction(plugin, GRID),
            power=power(usable, level, paired, plugin),
            required_blocks=size,
            projection=_projection(pair_costs, size, episodes),
        )
    return dict(
        pair=pair,
        blocks=n,
        nonzero=nonzero,
        paired_min_p=p_floor,
        independent_min_p=u_floor,
        mann_whitney_min_p=u_floor,
        paired_resolution=p_floor <= level,
        independent_resolution=u_floor <= level,
        mean_second_minus_first=mean(deltas),
        estimand_mean=effect,
        sample_variance=sample,
        variance_upper=upper,
        observed_plugin=observed,
        q=Fraction(q, GRID),
        target_effect_power=power(usable, level, paired, q),
        minimum_detectable_effect_squared=_mde_squared(usable, upper, level, target, paired)
        if resolution
        else None,
        usable_at_required=required * usable // n if required else None,
        power_at_required=power(required * usable // n, level, paired, q) if required else None,
        required_blocks=required,
        projection=_projection(pair_costs, required, episodes),
        sufficient=sufficient,
    ), passing


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("invalid audit input")


def _object(item: object, allowed: set[str]) -> Row:
    if not isinstance(item, dict):
        raise ValueError("expected object")
    row = cast(Row, item)
    _require(row.keys() <= allowed)
    return row


def _list(item: object, limit: int) -> list[Any]:
    if not isinstance(item, list):
        raise ValueError("expected array")
    items = cast(list[Any], item)
    _require(len(items) <= limit)
    return items


def _number(value: object) -> Fraction:
    if type(value) not in (int, Decimal):
        raise ValueError("expected number")
    result = Fraction(cast(int | Decimal, value))
    _require(abs(result) <= 10**12)
    return result


def _decimal(text: str) -> Decimal:
    _require(len(text) <= 40)
    value = Decimal(text)
    exponent = value.as_tuple().exponent
    _require(isinstance(exponent, int) and -24 <= exponent <= 12)
    return value


def _integer(text: str) -> int:
    _require(len(text) <= 17 and abs(int(text)) < 2**53)
    return int(text)


def audit(raw: bytes) -> Row:
    """Decode an untrusted pilot. Return exact fractions (serialized as strings)."""
    _require(len(raw) <= MAX_BYTES)
    text = raw.decode("utf-8")
    loads_strict_json(text)  # duplicate keys and nonstandard constants
    # Reparse numeric tokens exactly, never round-trip through binary floats.
    try:
        value: object = json.loads(text, parse_float=_decimal, parse_int=_integer)
    except (InvalidOperation, RecursionError):
        raise ValueError("invalid number or depth") from None
    doc = _object(
        value,
        {
            "schema",
            "design",
            "comparisons",
            "blocks",
            "stopping",
            "pilot_span",
            "pilot_span_basis",
            "target_mde",
            "alpha",
            "target_power",
            "spend_tolerance",
        },
    )
    _require(doc.get("schema") == "ab-power/v1")
    design = doc.get("design")
    _require(design in ("paired", "independent"))
    pairs = _list(doc.get("comparisons"), 3)
    _require(
        bool(pairs)
        and all(p in ("AB", "AC", "BC") for p in pairs)
        and len(set(pairs)) == len(pairs)
    )
    planned = sorted(set("".join(pairs)))
    span = _number(doc.get("pilot_span"))
    mde = _number(doc.get("target_mde"))
    alpha = _number(doc.get("alpha", Decimal(".05")))
    target = _number(doc.get("target_power", Decimal(".8")))
    tolerance = _number(doc.get("spend_tolerance", Decimal(".02")))
    _require(span > 0 and mde > 0 and 0 < alpha < target < 1 and 0 <= tolerance < 1)
    level = alpha / len(pairs)
    missing: set[str] = set()
    refused: set[str] = set()
    basis = doc.get("pilot_span_basis")
    _require(basis in (None, "observed_range", "predeclared_range"))
    if basis != "predeclared_range":
        missing.add("span_not_predeclared")
    if mde > span:
        refused.add("target_exceeds_span")
    stopping = doc.get("stopping")
    if stopping is None:
        missing.add("missing_stopping_declaration")
    elif stopping in ("unadjusted", "adjusted", "sequential", "peek"):
        refused.add("not_fixed_horizon")
    else:
        _require(stopping == "fixed")
    blocks = _list(doc.get("blocks", []), MAX_N)
    if not blocks:
        missing.add("no_blocks")
    scores: dict[str, list[Fraction]] = {key: [] for key in planned}
    costs: dict[str, list[Fraction]] = {key: [] for key in planned}
    seeds: set[int] = set()
    runs: set[str] = set()
    episodes = 0
    for item in blocks:
        block = _object(item, {"seed", "arms"})
        seed = block.get("seed")
        if seed is None:
            missing.add("missing_seed")
        else:
            _require(type(seed) is int and seed >= 0)
            if seed in seeds:
                refused.add("duplicate_seed")
            seeds.add(seed)
        arms = _object(block.get("arms", {}), {ARMS[key] for key in planned})
        spend: list[Fraction] = []
        for key in planned:
            arm = _object(
                arms.get(ARMS[key], {}),
                {"complete", "episodes", "best_metric", "spend_usd", "spend_basis", "run_id"},
            )
            if len(arm) != 6 or None in arm.values():
                missing.add("missing_arm_data")
            _require(arm.get("complete") is None or type(arm["complete"]) is bool)
            if arm.get("complete") is not True:
                missing.add("unfinished_run")
            run = arm.get("run_id")
            if run is not None:
                _require(
                    isinstance(run, str)
                    and 1 <= len(run) <= 128
                    and run.isascii()
                    and run.isprintable()
                    and run.strip() == run
                )
                if run in runs:
                    refused.add("duplicate_run")
                runs.add(run)
            count = arm.get("episodes")
            if count is not None:
                _require(type(count) is int and 0 <= count <= 2000)
                if not count:
                    missing.add("no_episodes")
                episodes = episodes or count
                if count and episodes != count:
                    refused.add("unmatched_episodes")
            _require(arm.get("spend_basis") is None or isinstance(arm["spend_basis"], str))
            if arm.get("spend_basis") in ("not_recorded", "router_total_pending"):
                missing.add("missing_router_total")
            elif arm.get("spend_basis") not in (
                None,
                "router_total_shared_by_tokens",
                "router_total_shared_by_episode",
            ):
                refused.add("not_router_equivalent")
            if arm.get("spend_usd") is not None:
                usd = _number(arm["spend_usd"])
                _require(usd >= 0)
                spend.append(usd)
                costs[key].append(usd)
            if arm.get("best_metric") is not None:
                scores[key].append(_number(arm["best_metric"]))
        if spend and max(spend) > min(spend) * (1 + tolerance):
            refused.add("unmatched_block_spend")
    metrics = [x for xs in scores.values() for x in xs]
    if metrics and max(metrics) - min(metrics) > span:
        refused.add("outside_pilot_span")
    rows: list[Row] = []
    common = set(range(1, MAX_N + 1))
    for pair in sorted(pairs):
        if not blocks or any(
            len(scores[k]) != len(blocks) or len(costs[k]) != len(blocks) for k in pair
        ):
            missing.add("missing_comparison")
            common.clear()
            continue
        row, passing = _comparison(
            pair, scores, costs, episodes, span, mde, level, target, design == "paired"
        )
        rows.append(row)
        common &= passing
    verdict = "POWERED" if all(row["sufficient"] for row in rows) else "UNDERPOWERED"
    if refused or missing:
        verdict = "REFUSED" if refused else "INCOMPLETE"
    size = min(common, default=None) if not refused and not missing else None
    return dict(
        schema="ab-power-report/v1",
        verdict=verdict,
        reasons=sorted(refused | missing),
        design=design,
        powered_test=TESTS[cast(str, design)],
        estimand=ESTIMANDS[cast(str, design)],
        pilot_span_basis=basis,
        planned=sorted(pairs),
        alpha=alpha,
        holm_first=level,
        target_power=target,
        target_mde=mde,
        pilot_span=span,
        spend_tolerance=tolerance,
        comparisons=rows,
        required_common_blocks=size,
        projection=_projection(costs, size, episodes),
        notes=NOTES,
    )


def render(report: Row) -> dict[str, bytes]:
    data = json.dumps(report, sort_keys=True, indent=2, default=str, allow_nan=False) + "\n"
    lines = [
        "# Matched-run power audit",
        "",
        f"**{report['verdict']}** ({report['design']})",
        "",
        f"Power model: {report['powered_test']}.",
        f"Estimand for target, variance and power: {report['estimand']}.",
        f"Pilot span: {report['pilot_span']} (basis: {report['pilot_span_basis'] or 'missing'}).",
        f"Target effect {report['target_mde']}, power {report['target_power']}, Holm first step {report['holm_first']}.",
        f"Required common blocks: {report['required_common_blocks'] or 'not available'}.",
        "",
    ]
    lines.extend(f"- {reason}" for reason in report["reasons"])
    for row in report["comparisons"]:
        observed = row["observed_plugin"]
        mde = row["minimum_detectable_effect_squared"]
        lines.extend(
            [
                "",
                f"## {row['pair']}",
                "",
                f"{row['blocks']} blocks, {row['nonzero']} nonzero. Minimum p: paired {row['paired_min_p']}, mean permutation {row['independent_min_p']}, Mann-Whitney {row['mann_whitney_min_p']}.",
                f"Variance upper bound {row['variance_upper']}; q={row['q']}. Detectable effect squared: {mde if mde is not None else 'not available'}.",
                f"Power at target: {float(row['target_effect_power']):.6g}; required blocks: {row['required_blocks'] or 'not available'}.",
            ]
        )
        if observed:
            lines.append(
                f"Descriptive only: observed effect on the estimand {row['estimand_mean']}, all-block mean {row['mean_second_minus_first']}, plug-in power {float(observed['power']):.6g}, hypothetical blocks (not a recommendation) {observed['required_blocks'] or 'not available'}."
            )
    lines.extend(["", "## Common design estimate", ""])
    for key, cost in cast(Row, report["projection"] or {}).items():
        lines.append(
            f"- Arm {key}: {cost['episodes']} episodes, USD {float(cost['usd']):.4g} ({float(cost['low_usd']):.4g} to {float(cost['high_usd']):.4g})."
        )
    lines.extend(["", "## Assumptions and limits", "", *(f"- {note}" for note in NOTES), ""])
    return {"POWER.md": "\n".join(lines).encode(), "power.json": data.encode()}


@contextmanager
def _parent(path: Path) -> Generator[int]:
    _require(bool(path.name) and ".." not in path.parts)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def run(source: Path, output: Path) -> str:
    """Publish a new directory atomically on Linux. Never unlink on failure."""
    with _parent(source) as parent:
        fd = os.open(source.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(fd)
            _require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES)
            raw = handle.read(MAX_BYTES + 1)
            _require(len(raw) == info.st_size and os.fstat(fd).st_mtime_ns == info.st_mtime_ns)
    report = audit(raw)
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("existing output")
        stage = ".power-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
        try:
            for name, data in render(report).items():
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(name, flags, 0o644, dir_fd=folder), "wb") as dest:
                    dest.write(data)
                    dest.flush()
                    os.fsync(dest.fileno())
            os.fsync(folder)
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
    return report["verdict"]
