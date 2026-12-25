"""Synthetic pilots only: no code on main writes multiblock-pilot/v1."""

import json
import math
import os
import random
import stat
import subprocess
import sys
from collections import deque
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from swarmlab.rsi import ab_report_verifier
from swarmlab.rsi import multiblock_planner as planner
from swarmlab.rsi.bakeoff import paired_test
from swarmlab.rsi.controlled_ab import digest
from swarmlab.telemetry.ab_power_audit import power as audit_power

type Row = dict[str, Any]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plan_multiblock_ab.py"
TABLE = {1: (5, 6), 2: (6, 7), 3: (6, 7), 6: (7, 8)}
KINDS = ("spend_usd", "arm_seconds", "witness_seconds")


def _run(arm: str, spend: object = 0.5, wall: object = 100, jobs: object = (10, 20, 30)) -> Row:
    return dict(
        arm=arm, complete=True, spend_usd=spend, wall_seconds=wall, witness_job_seconds=jobs
    )


def _hill(name: str = "hill", arms: str = "ABC", **extra: object) -> Row:
    pack = dict(problem=name, witness="v1", content_sha256=digest(name))
    pilot = [dict(block=i, runs=[_run(a) for a in arms]) for i in range(2)]
    return dict(problem_pack=pack, pilot=pilot, **extra)


def _doc(*hills: Row, pairs: tuple[str, ...] = ("AB", "AC", "BC"), **extra: object) -> Row:
    return dict(
        dict(
            schema="multiblock-pilot/v1",
            arms=sorted(set("".join(pairs))),
            comparisons=[dict(control=a, treatment=b) for a, b in pairs],
            hills=list(hills) or [_hill()],
            spend_basis="router_total_shared_by_tokens",
            witness_workers=2,
        ),
        **extra,
    )


def _effect(pair: str, win: float, tie: float = 0) -> Row:
    return dict(control=pair[0], treatment=pair[1], win_probability=win, tie_probability=tie)


def _plan(root: Path, doc: object) -> Row:
    path = root / "pilot.json"
    path.write_bytes(doc if isinstance(doc, bytes) else json.dumps(doc).encode())
    return planner.compile_plan(path)


def _codes(result: Row) -> set[str]:
    return {*result["findings"], *(c for h in result["hills"] for c in h["findings"])}


def _flip_p(deltas: tuple[int, ...], sides: int) -> F:
    """Independent oracle: enumerate every sign flip of the sum."""
    observed = sum(deltas)
    sums = [
        sum(s * d for s, d in zip(signs, deltas, strict=True))
        for signs in product((1, -1), repeat=len(deltas))
    ]
    if sides == 1:
        return F(sum(x >= observed for x in sums), len(sums))
    return F(sum(abs(x) >= abs(observed) for x in sums), len(sums))


@pytest.mark.parametrize("m", TABLE)
@pytest.mark.parametrize("sides", [1, 2])
def test_floor_matches_brute_force_and_brief(m: int, sides: int) -> None:
    alpha = F(1, 20)
    best = {n: min(_flip_p(d, sides) for d in product((-1, 1), repeat=n)) for n in range(1, 9)}
    steps = planner.holm_steps(alpha, m, sides)
    assert [s["level"] for s in steps] == [alpha / (m - i) for i in range(m)]
    for step in steps:
        assert step["nonzero_blocks"] == min(n for n, p in best.items() if p <= step["level"])
    assert steps[0]["nonzero_blocks"] == TABLE[m][sides - 1]


def test_floor_exact_limit() -> None:
    assert planner.nonzero_blocks_needed(F(1, 32), 1) == 5
    assert planner.nonzero_blocks_needed(F(1, 32) - F(1, 10**12), 1) == 6
    assert planner.nonzero_blocks_needed(F(1, 32), 2) == 6
    with pytest.raises(ValueError):
        planner.nonzero_blocks_needed(F(0), 2)


def test_two_sided_agrees_with_repo_test() -> None:
    # Same doubling as coord_diagnostics, built from the real one-sided test.
    for n in (5, 6, 7):
        assert F(2 * paired_test([1.0] * n)["p_value"]) == F(2, 2**n) == _flip_p((1,) * n, 2)


@pytest.mark.parametrize("sides", [1, 2])
@pytest.mark.parametrize(("win", "tie"), [(F(9, 10), F(0)), (F(7, 10), F(1, 5)), (F(1), F(0))])
def test_power_matches_enumeration(sides: int, win: F, tie: F) -> None:
    level = F(1, 20)
    chance = {1: win, 0: tie, -1: 1 - win - tie}
    curve = planner.power_curve(win, tie, level, sides)
    for blocks in range(9):
        expected = F(0)
        for signs in product(chance, repeat=blocks):
            nonzero = tuple(s for s in signs if s)
            if sum(signs) > 0 and _flip_p(nonzero, sides) <= level:
                expected += math.prod((chance[s] for s in signs), start=F(1))
        assert curve[blocks] == expected


def test_power_at_exact_level() -> None:
    # p of six equal signs is exactly 1/32 two-sided, so equality must reject.
    for level, expected in ((F(1, 32), F(9, 10) ** 6), (F(1, 33), F(0))):
        assert planner.power_curve(F(9, 10), F(0), level, 2)[6] == expected


def test_power_agrees_with_power_audit() -> None:
    # The audit counts both directions. Ours counts treatment wins only.
    for blocks in (6, 7, 12, 20):
        for q in (6000, 9000):
            win = F(q, 10000)
            ours, wrong = (planner.power_curve(p, F(0), F(1, 60), 2) for p in (win, 1 - win))
            assert audit_power(blocks, F(1, 60), True, q) == ours[blocks] + wrong[blocks]


def test_unanimous_power_holds_for_unequal_magnitudes() -> None:
    win, tie, needed = F(7, 10), F(1, 5), 6
    sizes = (1, 2, 4, 8, 16, 32, 64)
    expected = F(0)
    for signs in product((1, 0, -1), repeat=7):
        deltas = tuple(s * d for s, d in zip(signs, sizes, strict=True) if s)
        if signs.count(-1) == 0 and _flip_p(deltas, 2) <= F(1, 20):
            expected += win ** signs.count(1) * tie ** signs.count(0)
    assert planner.unanimous_power(win, tie, needed, 7) == expected


def test_floor_plan_promises_only_reachability(tmp_path: Path) -> None:
    result = _plan(tmp_path, _doc())
    hill = result["hills"][0]
    assert result["verdict"] == "READY" and hill["blocks"] == 7
    assert hill["promise"] == planner.REACHABLE and hill["power"] == []
    assert hill["smallest_possible_p"] == "1/64" and hill["ties_allowed_if_unanimous"] == 0
    assert result["design"]["sides"] == "two_sided"
    text = planner.render(result)
    assert planner.REACHABLE in text and "A floor is not power" in text


@pytest.mark.parametrize("m", TABLE)
@pytest.mark.parametrize("sides", ["one_sided", "two_sided"])
def test_planned_blocks_at_and_below_floor(tmp_path: Path, m: int, sides: str) -> None:
    pairs = ("AB", "AC", "BC", "AD", "BD", "CD")[:m]
    floor = TABLE[m][sides == "two_sided"]
    arms = "".join(sorted(set("".join(pairs))))
    for blocks, verdict in ((floor, "READY"), (floor - 1, "REFUSED")):
        doc = _doc(_hill(arms=arms, planned_blocks=blocks), pairs=pairs, sides=sides)
        result = _plan(tmp_path, doc)
        assert result["verdict"] == verdict
        assert ("below_significance_floor" in _codes(result)) == (verdict == "REFUSED")


def test_declared_effect_sets_blocks(tmp_path: Path) -> None:
    pairs = ("AB",)
    curve = planner.power_curve(F(91, 100), F(0), F(1, 20), 2)
    smallest = next(b for b, p in enumerate(curve) if p >= F(4, 5))
    # Discrete power really does fall after a passing size.
    dip = next(b for b in range(smallest, 40) if curve[b] < F(4, 5))
    effects = [_effect("AB", 0.91)]
    hill = _plan(tmp_path, _doc(_hill(arms="AB", effects=effects), pairs=pairs))["hills"][0]
    assert hill["blocks"] == smallest and hill["promise"] == planner.POWERED
    assert F(hill["power"][0]["power"]) == curve[smallest]
    for blocks in (smallest - 1, dip):
        doc = _doc(_hill(arms="AB", effects=effects, planned_blocks=blocks), pairs=pairs)
        result = _plan(tmp_path, doc)
        assert result["verdict"] == "REFUSED"
        assert _codes(result) == {"underpowered_for_declared_effect"}


def test_target_power_exact_limit(tmp_path: Path) -> None:
    # All wins needed at six blocks: power is exactly 0.9^6.
    hill = _hill(arms="AB", effects=[_effect("AB", 0.9)], planned_blocks=6)
    for target, verdict in ((0.531441, "READY"), (0.531442, "REFUSED")):
        assert _plan(tmp_path, _doc(hill, pairs=("AB",), target_power=target))["verdict"] == verdict


def test_effect_rules(tmp_path: Path) -> None:
    weak = _plan(tmp_path, _doc(_hill(arms="AB", effects=[_effect("AB", 0.51, 0)]), pairs=("AB",)))
    assert weak["verdict"] == "REFUSED" and _codes(weak) == {"target_power_out_of_reach"}
    partial = _plan(tmp_path, _doc(_hill(effects=[_effect("AB", 0.95)])))
    assert partial["verdict"] == "INCOMPLETE"
    assert _codes(partial) == {"effect_missing_for_comparison"}
    assert partial["hills"][0]["blocks"] is None
    # The declared effect alone already needs more than this budget.
    least = partial["hills"][0]["floor_blocks"] * F(3, 2)
    broke = _plan(tmp_path, _doc(_hill(effects=[_effect("AB", 0.95)]), budget_cap_usd=float(least)))
    assert broke["verdict"] == "REFUSED" and "over_budget_cap" in _codes(broke)
    full = _plan(tmp_path, _doc(_hill(effects=[_effect(p, 0.95) for p in ("AB", "AC", "BC")])))
    assert full["verdict"] == "READY" and len(full["hills"][0]["power"]) == 3


def test_no_joint_power_claim(tmp_path: Path) -> None:
    # Each arm cannot beat the next in a circle in 95% of blocks.
    pairs = ("AB", "BC", "CA")
    result = _plan(tmp_path, _doc(_hill(effects=[_effect(p, 0.95) for p in pairs]), pairs=pairs))
    text = planner.render(result)
    assert "all_comparisons_power_at_least" not in result["hills"][0]
    assert "comparisons together: at least" not in text
    assert "Whether the declared effects fit together is not checked" in text
    assert any("Each comparison is judged on its own" in note for note in result["notes"])
    # Each one alone is still planned and reported.
    curve = planner.power_curve(F(95, 100), F(0), F(1, 60), 2)
    assert result["verdict"] == "READY" and result["hills"][0]["promise"] == planner.POWERED
    assert [F(p["power"]) for p in result["hills"][0]["power"]] == [
        curve[result["hills"][0]["blocks"]]
    ] * 3


@pytest.mark.parametrize("weak", ["AB", "AC", "BC"])
def test_every_comparison_needs_power(tmp_path: Path, weak: str) -> None:
    pairs = ("AB", "AC", "BC")
    target, level = F(4, 5), F(1, 60)
    strong, low = (planner.power_curve(w, F(0), level, 2) for w in (F(99, 100), F(85, 100)))
    alone = next(b for b, p in enumerate(strong) if p >= target)
    common = next(b for b in range(129) if min(strong[b], low[b]) >= target)
    assert low[alone] < target and alone < common

    def run(win: float, planned: int | None = None) -> Row:
        effects = [_effect(p, win if p == weak else 0.99) for p in pairs]
        return _plan(tmp_path, _doc(_hill(effects=effects, planned_blocks=planned)))

    # Computed: the weakest comparison sets the count, and none can be out of reach.
    computed = run(0.85)
    assert computed["verdict"] == "READY" and computed["hills"][0]["blocks"] == common
    assert run(0.99)["hills"][0]["blocks"] == alone
    assert _codes(run(0.51)) == {"target_power_out_of_reach"}
    # Requested: enough for the strong ones is not enough.
    short = run(0.85, planned=alone)
    assert short["verdict"] == "REFUSED"
    assert _codes(short) == {"underpowered_for_declared_effect"}
    assert run(0.85, planned=common)["verdict"] == "READY"
    assert run(0.99, planned=alone)["verdict"] == "READY"


@pytest.mark.parametrize("basis", [None, "not_recorded", "router_total_pending"])
def test_unconfirmed_costs_prove_nothing(tmp_path: Path, basis: str | None) -> None:
    result = _plan(tmp_path, _doc(spend_basis=basis, budget_cap_usd=10))
    hill = result["hills"][0]
    assert result["verdict"] == hill["verdict"] == "INCOMPLETE" and hill["promise"] is None
    assert result["findings"] == hill["findings"] == ["missing_router_total"]
    assert hill["spend_usd"] is None and result["total"]["spend_usd"] is None
    assert "- Router spend, USD: not available" in planner.render(result)
    # Other proof still refuses.
    thin = _doc(_hill(planned_blocks=6), spend_basis=basis)
    assert _plan(tmp_path, thin)["verdict"] == "REFUSED"


@pytest.mark.parametrize("basis", planner.ROUTER_BASES)
def test_confirmed_costs_decide(tmp_path: Path, basis: str) -> None:
    # Seven blocks at 1.5 USD.
    for cap, verdict in ((10.5, "READY"), (10, "REFUSED")):
        result = _plan(tmp_path, _doc(spend_basis=basis, budget_cap_usd=cap))
        assert result["verdict"] == verdict and result["total"]["spend_usd"]["max"] == "21/2"
    # Two known arms cost 7 USD, which already breaks a cap of 6.
    partial = _hill()
    for block in partial["pilot"]:
        block["runs"][2]["spend_usd"] = None
    for cap, verdict in ((7, "INCOMPLETE"), (6, "REFUSED")):
        result = _plan(tmp_path, _doc(partial, spend_basis=basis, budget_cap_usd=cap))
        assert result["verdict"] == verdict and "missing_spend" in _codes(result)


def test_hill_verdict_is_local(tmp_path: Path) -> None:
    good = _hill("cheap")
    blocked = _plan(tmp_path, _doc(good, budget_cap_usd=1))
    other = _plan(tmp_path, _doc(good, _hill("thin", planned_blocks=6)))
    for result in (blocked, other):
        hill = result["hills"][0]
        assert result["verdict"] == "REFUSED" and hill["verdict"] == "READY"
        assert hill["verdict_scope"] == "this_hill_only"
        text = planner.render(result)
        assert "## `cheap`: READY (this hill only)" in text
        assert "Only the plan verdict in the title allows a start" in text
    idle = _plan(tmp_path, _doc(good, _hill("other"), witness_workers=None))
    assert idle["verdict"] == "INCOMPLETE"
    for hill in idle["hills"]:
        assert hill["verdict"] == "INCOMPLETE" and hill["promise"] is None
        assert hill["findings"] == ["missing_witness_workers"]


def test_warns_above_verifier_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[int] = []

    def block(root: Path, number: int, *_: object) -> list[Row]:
        opened.append(number)
        raise ValueError("stop")

    # The real verifier starts reading at 24 blocks and refuses 25 unread.
    monkeypatch.setattr(ab_report_verifier, "_block", block)
    for count, started in ((planner.VERIFIER_BLOCKS, [1]), (planner.VERIFIER_BLOCKS + 1, [])):
        opened.clear()
        ab_report_verifier.audit([tmp_path] * count, direction="minimize")
        assert opened == started
        result = _plan(tmp_path, _doc(_hill(planned_blocks=count)))
        warnings = [] if started else ["more_blocks_than_ab_report_verifier_accepts"]
        assert result["verdict"] == "READY" and result["hills"][0]["warnings"] == warnings
        assert ("- Warning: `more_blocks" in planner.render(result)) == bool(warnings)


def test_effect_limits_match_the_description(tmp_path: Path) -> None:
    for blocks, verdict in ((planner.MAX_BLOCKS, "READY"), (planner.MAX_BLOCKS + 1, "REFUSED")):
        assert _plan(tmp_path, _doc(_hill(planned_blocks=blocks)))["verdict"] == verdict
    # Wins are a share of all blocks: 0.6 wins and 0.4 ties leave no losses.
    result = _plan(
        tmp_path, _doc(_hill(arms="AB", effects=[_effect("AB", 0.6, 0.4)]), pairs=("AB",))
    )
    row = result["hills"][0]
    chance = sum(
        math.comb(row["blocks"], n) * F(3, 5) ** n * F(2, 5) ** (row["blocks"] - n)
        for n in range(6, row["blocks"] + 1)
    )
    assert F(row["power"][0]["power"]) == chance


def test_hand_calculated_spend_and_time(tmp_path: Path) -> None:
    hill = _hill(arms="AB")
    hill["pilot"] = [
        dict(block=0, runs=[_run("A", 0.1, 100, [10, 20, 30]), _run("B", 0.2, 50, [5])]),
        dict(block=1, runs=[_run("A", 0.2, 110, [10]), _run("B", 0.7, 60, [5, 5])]),
    ]
    row = _plan(tmp_path, _doc(hill, pairs=("AB",)))["hills"][0]
    assert row["blocks"] == 6
    # Spend: means 0.15 + 0.45, largest 0.2 + 0.7, six blocks.
    assert row["spend_usd"]["projected"] == dict(mean="18/5", max="27/5")
    # Arms: means 105 + 55, largest 110 + 60.
    assert row["arm_seconds"]["projected"] == dict(mean="960", max="1020")
    # Two workers: A drains in 40 (10 then 30 beside 20) and 10, B in 5 and 5.
    assert row["witness_seconds"]["pilot_per_run"]["A"] == dict(mean="25", max="40")
    assert row["witness_seconds"]["projected"] == dict(mean="180", max="270")


def _simulate(jobs: list[int], workers: int) -> int:
    """Second-by-second queue, written without reference to the planner."""
    waiting, busy, clock = deque(jobs), [0] * workers, 0
    while waiting or any(busy):
        for i, left in enumerate(busy):
            if not left and waiting:
                busy[i] = waiting.popleft()
        busy = [max(0, left - 1) for left in busy]
        clock += 1
    return clock


def test_queue_matches_simulation() -> None:
    rng = random.Random(50)
    for _ in range(300):
        jobs = [rng.randint(1, 12) for _ in range(rng.randint(0, 12))]
        workers = rng.randint(1, 5)
        assert planner.drain_seconds(map(F, jobs), workers) == _simulate(jobs, workers)


def test_budget_uses_largest_pilot_value(tmp_path: Path) -> None:
    hill = _hill(arms="AB")
    hill["pilot"][1]["runs"][0]["spend_usd"] = 0.7
    # Largest: 6 * (0.7 + 0.5) = 7.2. Mean: 6 * 1.1 = 6.6.
    for cap, verdict in ((7.2, "READY"), (7.199999, "REFUSED"), (6.6, "REFUSED")):
        result = _plan(tmp_path, _doc(hill, pairs=("AB",), budget_cap_usd=cap))
        assert result["verdict"] == verdict
        assert ("over_budget_cap" in _codes(result)) == (verdict == "REFUSED")
    # The cap covers all hills together.
    two = _doc(_hill("x", "AB"), _hill("y", "AB"), pairs=("AB",))
    assert _plan(tmp_path, dict(two, budget_cap_usd=12))["verdict"] == "READY"
    assert _plan(tmp_path, dict(two, budget_cap_usd=11.99))["verdict"] == "REFUSED"


def test_each_hill_stands_alone(tmp_path: Path) -> None:
    good, bad = _hill("cheap"), _hill("thin", planned_blocks=6)
    result = _plan(tmp_path, _doc(good, bad))
    assert result["verdict"] == "REFUSED"
    assert [(h["problem"], h["verdict"]) for h in result["hills"]] == [
        ("cheap", "READY"),
        ("thin", "REFUSED"),
    ]
    empty = dict(_hill("empty"), pilot=[])
    assert _plan(tmp_path, _doc(good, empty))["verdict"] == "INCOMPLETE"
    assert _plan(tmp_path, _doc(empty, bad))["verdict"] == "REFUSED"
    both = _plan(tmp_path, _doc(good, _hill("other")))
    assert both["verdict"] == "READY" and both["design"]["floor_blocks_all_hills_one_family"] == 8
    for kind in KINDS:
        parts = [F(h[kind]["projected"]["max"]) for h in both["hills"]]
        assert F(both["total"][kind]["max"]) == sum(parts)


@pytest.mark.parametrize(
    ("key", "value", "code", "kind"),
    [
        ("spend_usd", None, "missing_spend", "spend_usd"),
        ("spend_usd", 0, "unusable_spend", "spend_usd"),
        ("spend_usd", "free", "unusable_spend", "spend_usd"),
        ("spend_usd", 1e-7, "unusable_spend", "spend_usd"),
        ("wall_seconds", None, "missing_arm_time", "arm_seconds"),
        ("wall_seconds", 0, "missing_arm_time", "arm_seconds"),
        ("witness_job_seconds", None, "missing_witness_time", "witness_seconds"),
        ("witness_job_seconds", [5, 0], "missing_witness_time", "witness_seconds"),
        ("complete", False, "unfinished_run", "spend_usd"),
        ("complete", None, "unfinished_run", "arm_seconds"),
    ],
)
def test_unusable_measurements(
    tmp_path: Path, key: str, value: object, code: str, kind: str
) -> None:
    hill = _hill()
    hill["pilot"][1]["runs"][2][key] = value
    result = _plan(tmp_path, _doc(hill))
    assert result["verdict"] == "INCOMPLETE" and _codes(result) == {code}
    # Never projected from the runs that happen to be left.
    assert result["hills"][0][kind] is None and result["total"][kind] is None
    # A proven refusal still wins.
    assert _plan(tmp_path, _doc(dict(hill, planned_blocks=6)))["verdict"] == "REFUSED"
    assert _plan(tmp_path, _doc(hill, budget_cap_usd=1))["verdict"] == "REFUSED"


def test_other_missing_inputs(tmp_path: Path) -> None:
    hill = _hill()
    hill["pilot"][0]["runs"][0]["spend_usd"] = 1.1e-7
    assert _plan(tmp_path, _doc(hill))["verdict"] == "READY"
    del hill["pilot"][0]["runs"][0]
    assert _codes(_plan(tmp_path, _doc(hill))) == {"missing_arm_run"}
    silent = _hill()
    for block in silent["pilot"]:
        block["runs"][1]["witness_job_seconds"] = []
    result = _plan(tmp_path, _doc(silent))
    assert result["verdict"] == "INCOMPLETE" and _codes(result) == {"arm_without_witness_jobs"}
    assert result["total"]["witness_seconds"] is None
    # One run without submissions is a real observation of zero queue time.
    quiet = _hill()
    quiet["pilot"][0]["runs"][1]["witness_job_seconds"] = []
    assert _plan(tmp_path, _doc(quiet))["verdict"] == "READY"
    cases: list[tuple[Row, str]] = [
        (dict(witness_workers=None), "missing_witness_workers"),
        (dict(spend_basis=None), "missing_router_total"),
        (dict(spend_basis="router_total_pending"), "missing_router_total"),
    ]
    for extra, code in cases:
        result = _plan(tmp_path, _doc(**extra))
        assert result["verdict"] == "INCOMPLETE" and _codes(result) == {code}


@pytest.mark.parametrize(
    ("extra", "code"),
    [
        (dict(alpha=0.050001), "alpha_out_of_range"),
        (dict(alpha=0), "alpha_out_of_range"),
        (dict(target_power=1), "target_power_out_of_range"),
        (dict(target_power=0.05), "target_power_out_of_range"),
        (dict(arms=["A", "B", "C", "A"]), "duplicate_arm"),
        (dict(arms=["A", "B"]), "unknown_arm"),
        (dict(comparisons=[dict(control="A", treatment="A")]), "arm_compared_with_itself"),
        (
            dict(comparisons=[dict(control=a, treatment=b) for a, b in ("AB", "BA")]),
            "duplicate_comparison",
        ),
        (dict(spend_basis="provider_invoice"), "not_router_spend"),
        (dict(hills=[_hill(), _hill()]), "duplicate_hill"),
        (dict(hills=[_hill(effects=[_effect("BA", 0.9)])]), "effect_without_comparison"),
        (dict(hills=[_hill(effects=[_effect("AB", 0.9)] * 2)]), "duplicate_effect"),
        (dict(hills=[_hill(effects=[_effect("AB", 0.5)])]), "effect_does_not_favour_treatment"),
        (
            dict(hills=[_hill(effects=[_effect("AB", 0.9, 0.2)])]),
            "effect_does_not_favour_treatment",
        ),
        (dict(hills=[dict(_hill(), pilot=_hill()["pilot"] * 2)]), "duplicate_pilot_block"),
        (dict(hills=[_hill(arms="AABC")]), "duplicate_arm_run"),
        (dict(hills=[_hill(arms="ABCD")]), "unknown_arm"),
        (dict(hills=[_hill("bad`name")]), "invalid_problem_pack"),
        (dict(surprise=1), "invalid_pilot"),
        (dict(sides="both"), "invalid_pilot"),
        (dict(witness_workers=0), "invalid_pilot"),
        (dict(witness_workers=True), "invalid_pilot"),
        (dict(hills=[_hill(planned_blocks=planner.MAX_BLOCKS + 1)]), "invalid_pilot"),
        (dict(hills=[_hill(effects=[_effect("AB", 0.9000001)])]), "invalid_pilot"),
    ],
)
def test_refusals(tmp_path: Path, extra: Row, code: str) -> None:
    result = _plan(tmp_path, _doc(**extra))
    assert result["verdict"] == "REFUSED" and code in result["findings"]
    assert result["hills"] == [] and result["input"] is None


def test_same_content_under_another_name(tmp_path: Path) -> None:
    twin = _hill("twin")
    twin["problem_pack"]["content_sha256"] = _hill()["problem_pack"]["content_sha256"]
    assert _codes(_plan(tmp_path, _doc(_hill(), twin))) == {"duplicate_hill"}


def test_strict_json(tmp_path: Path) -> None:
    raw = json.dumps(_doc(budget_cap_usd=1234)).encode()
    for bad in (
        b"NaN",
        b"Infinity",
        b"1e999",
        b"-1",
        b"true",
        b'"9"',
        b"1" * 5000,
        b'9,"budget_cap_usd":9',
    ):
        assert _plan(tmp_path, raw.replace(b"1234", bad))["findings"] == ["invalid_pilot"]
    for bad in (b"\xff", b"null", b"[" * 100_000, b"[" * 900 + b"]" * 900):
        assert _plan(tmp_path, bad)["findings"] == ["invalid_pilot"]
    assert _plan(tmp_path, raw.ljust(planner.LIMIT))["verdict"] == "READY"
    assert _plan(tmp_path, raw.ljust(planner.LIMIT + 1))["verdict"] == "REFUSED"
    # A decimal that a float would change stays exact.
    exact = _plan(tmp_path, raw.replace(b"1234", b"1234.500000000000000001"))
    assert F(exact["design"]["budget_cap_usd"]) == F("1234.500000000000000001")


def test_credential_is_not_echoed(tmp_path: Path) -> None:
    secret = "sk" + "-" + "x" * 25
    hill = _hill()
    hill["problem_pack"]["witness"] = secret
    result = _plan(tmp_path, _doc(hill))
    assert result["findings"] == ["credential_detected"] and secret not in json.dumps(result)


def test_order_does_not_change_bytes(tmp_path: Path) -> None:
    effects = [_effect("AB", 0.95), _effect("AC", 0.9, 0.05), _effect("BC", 0.97)]
    doc = _doc(_hill("x", effects=effects), _hill("y"), _hill("z", planned_blocks=9))
    doc["hills"][0]["pilot"][0]["runs"][1]["spend_usd"] = 0.9
    first = _plan(tmp_path, doc)
    assert first["verdict"] == "READY"
    rng = random.Random(1)
    for _ in range(10):
        for rows in (doc["arms"], doc["comparisons"], doc["hills"]):
            rng.shuffle(rows)
        for hill in doc["hills"]:
            rng.shuffle(hill["pilot"])
            rng.shuffle(hill.get("effects", []))
            for block in hill["pilot"]:
                rng.shuffle(block["runs"])
        again = _plan(tmp_path, doc)
        assert planner.canonical(again) == planner.canonical(first)
        assert planner.render(again) == planner.render(first)
    changed = _plan(tmp_path, dict(doc, witness_workers=3))
    assert changed["input_sha256"] != first["input_sha256"]


def test_refusal_order_does_not_matter(tmp_path: Path) -> None:
    doc = _doc(_hill("x", "AABC"), dict(_hill("y"), pilot=_hill()["pilot"] * 2))
    first = _plan(tmp_path, doc)
    assert first["findings"] == ["duplicate_arm_run", "duplicate_pilot_block"]
    assert _plan(tmp_path, dict(doc, hills=doc["hills"][::-1])) == first


def test_digests(tmp_path: Path) -> None:
    result = _plan(tmp_path, _doc())
    assert result["input_sha256"] == digest(result["input"])
    assert result.pop("plan_sha256") == digest(result)


def test_rounded_text_never_flatters(tmp_path: Path) -> None:
    hill = _hill(arms="AB", effects=[_effect("AB", 0.999999)], planned_blocks=6)
    hill["pilot"][0]["runs"][0]["spend_usd"] = 0.50000001
    result = _plan(tmp_path, _doc(hill, pairs=("AB",), target_power=0.9999939))
    text = planner.render(result)
    assert result["verdict"] == "READY" and "0.999994 (target" in text
    assert "6.000001 from the largest" in text
    refused = _plan(tmp_path, _doc(hill, pairs=("AB",), target_power=0.9999945))
    assert refused["verdict"] == "REFUSED" and "Not a usable plan" in planner.render(refused)


def test_unsafe_paths(tmp_path: Path) -> None:
    result = _plan(tmp_path, _doc())
    link, alias, pipe = tmp_path / "link", tmp_path / "alias", tmp_path / "fifo"
    link.symlink_to(tmp_path / "pilot.json")
    alias.symlink_to(tmp_path)
    os.mkfifo(pipe)
    for path in (link, alias / "pilot.json", tmp_path / ".." / "pilot.json", tmp_path, pipe):
        assert planner.compile_plan(path)["verdict"] == "REFUSED"
    absent = planner.compile_plan(tmp_path / "absent")
    assert absent["verdict"] == "INCOMPLETE" and absent["findings"] == ["missing_pilot"]
    for path in (link, alias / "out", tmp_path / ".." / "out", tmp_path, pipe):
        with pytest.raises((OSError, ValueError)):
            planner.publish(path, result)


def test_atomic_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    place = planner.atomic_place_new

    def race(stage: Path, target: Path) -> None:
        assert not out.exists() and stat.S_IMODE(stage.stat().st_mode) == 0o700
        assert sorted(p.name for p in stage.iterdir()) == ["PLAN.md", "multiblock_plan.json"]
        out.mkdir()
        place(stage, target)

    monkeypatch.setattr(planner, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        planner.publish(out, _plan(tmp_path, _doc()))
    assert not list(out.iterdir())


def _cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PYTHONPATH": ""},
    )


def test_cli(tmp_path: Path) -> None:
    help_text = _cli("--help")
    words = " ".join(help_text.stdout.split())
    assert help_text.returncode == 0 and "is not power" in words
    for fact in (
        *planner.ROUTER_BASES,
        *planner.PENDING_BASES,
        "READY needs witness_workers",
        "at most six decimals",
        "not conditional on no tie",
        "128 blocks per hill",
    ):
        assert fact in words and fact in " ".join(planner.INPUT.split())
    bad = _cli("--bad\x1b[2J")
    assert bad.returncode == 4 and "bad" not in bad.stderr and "\x1b" not in bad.stderr
    pilot = tmp_path / "pilot.json"
    cases = (
        (_doc(), "READY", 0),
        (_doc(_hill(planned_blocks=6)), "REFUSED", 1),
        (_doc(witness_workers=None), "INCOMPLETE", 2),
    )
    for doc, verdict, code in cases:
        pilot.write_text(json.dumps(doc))
        out = tmp_path / verdict
        result = _cli("--pilot", pilot, "--out-dir", out)
        assert (result.returncode, result.stdout, result.stderr) == (code, verdict + "\n", "")
        assert stat.S_IMODE(out.stat().st_mode) == 0o700
        written = json.loads((out / "multiblock_plan.json").read_bytes())
        assert written["verdict"] == verdict and written.pop("plan_sha256") == digest(written)
        assert (out / "PLAN.md").read_text().startswith(f"# Multi-block A/B plan: {verdict}\n")
    out = tmp_path / "READY"
    before = (out / "PLAN.md").read_bytes()
    again = _cli("--pilot", pilot, "--out-dir", out)
    assert again.returncode == 4 and str(tmp_path) not in again.stderr
    assert (out / "PLAN.md").read_bytes() == before
