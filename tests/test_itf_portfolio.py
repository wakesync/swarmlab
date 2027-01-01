"""Compare the bounded allocator model with allocate_portfolio, both ways."""

import json
import os
import random
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from swarmlab.core.portfolio import (
    AllocationPlan,
    HibernationCapacity,
    HillSpec,
    PoolHeadroom,
    WorkerCapability,
    allocate_portfolio,
)

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/portfolio_allocation.qnt"
# Rows per product of the spec. mix and tier share 162 inputs.
ROWS = {"mix": 7776, "tier": 4374, "loaded": 5184, "gated": 3072}
DISTINCT = 20244
CONTROLS = {
    "overbook": "inv_worker_room",
    "overfill": "inv_hill_max",
    "crossTier": "inv_inference",
    "wakePaused": "inv_eligible",
    "useDrained": "inv_eligible",
    "miscount": "inv_totals",
    "lowFirst": "inv_minimums",
    "oneRound": "inv_exhausted",
    "strict": "inv_proportional",
    "firstFit": "inv_placement",
    "flagFull": "inv_capped_flag",
}
WITNESSES = (
    "reassigned",
    "minimumsCutByCompute",
    "minimumsCutByInference",
    "oneTierFull",
    "anyUsesBothTiers",
    "laterRound",
    "split",
    "packed",
    "saturatedUsed",
    "pausedSkipped",
    "workerSkipped",
    "allServed",
)
# Every cause behind a model state. A state without an entry fails the test.
HILL_STATES: dict[str, tuple[dict[str, Any], ...]] = {
    "run": ({}, {"consecutive_infra_errors": 9, "infra_error_pause_threshold": 0}),
    "manual": ({"paused": True},),
    "stalled": ({"stall_pause_threshold": 1},),
    "circuit": ({"consecutive_infra_errors": 5}, {"consecutive_infra_errors": 6}),
}
WORKER_STATES: dict[str, dict[str, Any]] = {
    "ok": {},
    "drain": {"draining": True},
    "sick": {"healthy": False},
    "witness": {"witness_only": True},
}


@dataclass(frozen=True)
class Case:
    hills: tuple[HillSpec, ...]
    workers: tuple[WorkerCapability, ...]
    headroom: PoolHeadroom
    strategy: Literal["spread", "pack"]

    def plan(self) -> AllocationPlan:
        return allocate_portfolio(
            self.hills, self.workers, self.headroom, placement_strategy=self.strategy
        )


@dataclass(frozen=True)
class Result:
    """A plan from either side, reduced to plain values."""

    cells: dict[tuple[str, str], int]
    slots: dict[str, int]
    total: int
    paused: tuple[str, ...]
    compute: dict[str, int]
    capped: bool


def result(case: Case) -> Result:
    plan = case.plan()
    # Every hill has a row, also an empty one. Flattening would hide a lost row.
    hills = {h.hill_id for h in case.hills}
    assert plan.assignments.keys() == plan.slots_by_hill.keys() == hills, case
    return Result(
        {(h, w): n for h, row in plan.assignments.items() for w, n in row.items()},
        dict(plan.slots_by_hill),
        plan.total_allocated,
        plan.paused_hills,
        dict(plan.available_compute_by_hardware),
        plan.capped_by_inference,
    )


def untag(value: dict[str, Any]) -> Any:
    if "#bigint" in value:
        return int(value["#bigint"])
    if "#tup" in value:
        return tuple(value["#tup"])
    if "#map" in value:
        entries = dict(value["#map"])
        assert len(entries) == len(value["#map"])
        return entries
    if "#set" in value:
        return value["#set"]
    return value


def states(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(), object_hook=untag)["states"]


type Key = tuple[object, ...]
HILL = ("min", "max", "active", "num", "den", "tier", "state")
WORKER = ("hw", "tags", "max", "active", "bps", "sat", "state")


def key(x: dict[str, Any]) -> Key:
    """One hashable value per model input. Unknown fields fail."""
    assert x.keys() == {"hills", "workers", "f", "o", "pack"}
    assert x["hills"].keys() == {"a", "b"} and x["workers"].keys() == {"u", "v"}
    for record, names in ((x["hills"], HILL), (x["workers"], WORKER)):
        assert all(r.keys() == set(names) for r in record.values())
    return (
        *(tuple(x["hills"][h][f] for f in HILL) for h in "ab"),
        *(
            tuple(tuple(sorted(row[f])) if f == "tags" else row[f] for f in WORKER)
            for row in (x["workers"][w] for w in "uv")
        ),
        *(x["f"], x["o"], x["pack"]),
    )


def expected_domain() -> dict[str, list[Key]]:
    """The inputs the header of the spec claims, written down a second time."""
    needs = ((0, 2, 0), (2, 3, 1), (2, 2, 0))
    scores = (((2, 2), (1, 1)), ((1, 1), (2, 1)), ((4, 1), (1, 1)))

    def up(tags: str, most: int, active: int = 0, bps: int = 0, sat: bool = False) -> Key:
        return ("x", tuple(tags), most, active, bps, sat, "ok")

    mix: list[Key] = [
        ((*na, *sa, "any", "run"), (*nb, *sb, "any", "run"), up(tu, ru), up(tv, rv), 1, o, pack)
        for na, nb, (sa, sb), tu, tv, (ru, rv), o, pack in product(
            needs,
            needs,
            scores,
            ("a", "b", "ab"),
            ("a", "b", "ab"),
            ((1, 1), (2, 1), (1, 2), (2, 2)),
            range(4),
            (False, True),
        )
    ]
    kinds = ("frontier", "oss", "any")
    tier: list[Key] = [
        ((*na, *sa, ta, "run"), (*nb, *sb, tb, "run"), up("ab", 2), up(tv, 1), f, o, False)
        for na, nb, (sa, sb), ta, tb, f, o, tv in product(
            needs, needs, scores, kinds, kinds, range(3), range(3), ("a", "ab")
        )
    ]
    rooms = ((0, 0), (1, 0), (2, 0), (2, 2), (4, 2), (3, 1))
    loaded: list[Key] = [
        (
            (0, 2, 0, 2, 2, "any", "run"),
            (0, 1, 0, 1, 1, "any", "run"),
            up(tu, *ru, bu, su),
            up("ab", *rv, bv, sv),
            *(f, 0, False),
        )
        for ru, rv, bu, bv, su, sv, f, tu in product(
            rooms,
            rooms,
            (0, 5000),
            (0, 5000, 10000),
            (False, True),
            (False, True),
            (1, 2, 3),
            ("a", "ab"),
        )
    ]
    gated: list[Key] = [
        (
            (*na, 2, 2, "any", a),
            (2, 2, 0, 3, 3, "oss", b),
            (hw, ("a", "b"), 2, 0, 0, False, u),
            ("x", tuple(tv), 2, 0, 0, False, v),
            *(1, o, False),
        )
        for a, b, u, v, hw, na, tv, o in product(
            HILL_STATES,
            HILL_STATES,
            WORKER_STATES,
            ("ok", "drain"),
            "xy",
            ((0, 2, 0), (2, 2, 0), (1, 1, 2)),
            ("", "ab"),
            (1, 3),
        )
    ]
    return {"mix": mix, "tier": tier, "loaded": loaded, "gated": gated}


ARMS = expected_domain()
DOMAIN = frozenset(k for rows in ARMS.values() for k in rows)
# The state before the first step is no input of the domain.
START_HILL = (1, 1, 2, 2, 2, "any", "manual")
START_WORKER = ("x", (), 0, 0, 0, False, "drain")
START: Key = (START_HILL, START_HILL, START_WORKER, START_WORKER, 0, 0, False)


def model_case(x: dict[str, Any], variant: int = 0) -> Case:
    """Build the real input. Nothing in the record may stay unread."""
    hills: list[HillSpec] = []
    for name, raw in x["hills"].items():
        h = dict(raw)
        num, den = h.pop("num"), h.pop("den")
        causes = HILL_STATES[h.pop("state")]
        hills.append(
            HillSpec(
                name,
                "p",
                "x",
                frozenset({name}),
                min_slots=h.pop("min"),
                max_slots=h.pop("max"),
                active_slots=h.pop("active"),
                inference_tier=h.pop("tier"),
                priority=num // 2 if num % 2 == 0 else num,
                recent_improvements=int(num % 2 == 0),
                consecutive_stalls=den - 1,
                **causes[variant % len(causes)],
            )
        )
        assert (hills[-1].score_numerator, hills[-1].score_denominator, h) == (num, den, {})
    workers: list[WorkerCapability] = []
    for name, raw in x["workers"].items():
        w = dict(raw)
        workers.append(
            WorkerCapability(
                name,
                w.pop("hw"),
                frozenset(w.pop("tags")),
                w.pop("max"),
                w.pop("active"),
                pressure_bps=w.pop("bps"),
                pressure_saturated=w.pop("sat"),
                **WORKER_STATES[w.pop("state")],
            )
        )
        assert not w
    assert x.keys() == {"hills", "workers", "f", "o", "pack"}
    assert [h.hill_id for h in hills] == ["a", "b"] and [w.worker_id for w in workers] == ["u", "v"]
    return Case(
        tuple(hills),
        tuple(workers),
        PoolHeadroom(x["f"], x["o"]),
        "pack" if x["pack"] else "spread",
    )


def model_result(p: dict[str, Any]) -> Result:
    assert p.keys() == {"n", "slots", "total", "paused", "compute", "capped"}
    assert p["n"].keys() == {(h, w) for h in "ab" for w in "uv"}
    # The real plan leaves out empty cells.
    return Result(
        {cell: n for cell, n in p["n"].items() if n},
        p["slots"],
        p["total"],
        tuple(sorted(p["paused"])),
        p["compute"],
        p["capped"],
    )


def broken(case: Case, r: Result) -> set[str]:
    """The properties of the spec, for any number of hills and workers.

    Counts and Hall bounds only: no search, no rounds, no allocator helper."""
    hills = {h.hill_id: h for h in case.hills}
    workers = {w.worker_id: w for w in case.workers}
    running = [
        h
        for h in case.hills
        if not h.paused
        and h.consecutive_stalls < h.stall_pause_threshold
        and not 0 < h.infra_error_pause_threshold <= h.consecutive_infra_errors
    ]
    up = [w for w in case.workers if w.healthy and not w.draining and not w.witness_only]

    def room(w: WorkerCapability) -> int:
        open_slots = w.max_slots - w.active_slots
        k = w.hibernation
        if k is None:
            return open_slots
        if k.pressure_mode == "hard_freeze":
            return 0
        held = max(k.wake_queue_depth, k.hibernated_session_slots > 0 < k.max_active_exec_slots - 1)
        return max(
            0,
            min(
                open_slots,
                k.admissible_new,
                k.max_active_exec_slots - k.active_exec_slots - held,
                k.max_logical_sessions - k.logical_sessions,
            ),
        )

    free = {w.worker_id: room(w) for w in up}
    fits = {
        h.hill_id: {
            w.worker_id
            for w in up
            if w.hardware == h.required_hardware and h.required_tags <= w.tags
        }
        for h in case.hills
    }
    groups = [
        ({h.hill_id for h in group}, set[str]().union(*(fits[h.hill_id] for h in group)))
        for size in range(1, len(hills) + 1)
        for group in combinations(case.hills, size)
    ]
    limits = {"frontier": case.headroom.frontier_slots, "oss": case.headroom.oss_slots}

    def inference(c: Counter[str]) -> bool:
        return c.total() <= sum(limits.values()) and all(
            sum(n for h, n in c.items() if hills[h].inference_tier == tier) <= cap
            for tier, cap in limits.items()
        )

    def compute(c: Counter[str]) -> bool:
        return all(sum(c[h] for h in g) <= sum(free[w] for w in near) for g, near in groups)

    got, load = Counter[str](), Counter[str]()
    for (h, w), n in r.cells.items():
        got[h] += n
        load[w] += n
    left = {h.hill_id: max(0, h.max_slots - h.active_slots) for h in case.hills}
    bad: set[str] = set()
    if any(n > workers[w].max_slots - workers[w].active_slots for w, n in load.items()) or any(
        load[w] > n for w, n in free.items()
    ):
        bad.add("inv_worker_room")
    if any(got[h] > n for h, n in left.items()):
        bad.add("inv_hill_max")
    if not inference(got):
        bad.add("inv_inference")
    runs = {h.hill_id for h in running}
    if any(h not in runs or w not in fits[h] for h, w in r.cells):
        bad.add("inv_eligible")
    if (
        r.slots != {h: got[h] for h in hills}
        or r.total != sum(r.slots.values())
        or any(n <= 0 for n in r.cells.values())
    ):
        bad.add("inv_totals")

    def score(h: HillSpec) -> Fraction:
        return Fraction(h.priority * (1 + h.recent_improvements), 1 + h.consecutive_stalls)

    due = Counter[str]()
    for h in sorted(running, key=lambda h: (-score(h), h.hill_id)):
        for _ in range(h.min_slots - h.active_slots):
            more = due + Counter([h.hill_id])
            if not inference(more) or not compute(more):
                break
            due = more
    if any(got[h] < n for h, n in due.items()):
        bad.add("inv_minimums")
    capped = False
    for h in running:
        if got[h.hill_id] < left[h.hill_id]:
            more = got + Counter([h.hill_id])
            if compute(more) and inference(more):
                bad.add("inv_exhausted")
            capped |= compute(more) and not inference(more)
    if r.capped != capped:
        bad.add("inv_capped_flag")
    # An exchange of a discretionary grant between interchangeable hills
    # cannot lower the score-normalized midpoint of that grant.
    if len(running) == len(hills) == 2:
        a, b = running
        if a.inference_tier == b.inference_tier and fits[a.hill_id] == fits[b.hill_id]:
            for h, g in ((a, b), (b, a)):
                if got[h.hill_id] >= left[h.hill_id] or got[g.hill_id] <= max(
                    0, g.min_slots - g.active_slots
                ):
                    continue
                next_cost = (2 * (h.active_slots + got[h.hill_id]) + 1) / score(h)
                last_cost = (2 * (g.active_slots + got[g.hill_id]) - 1) / score(g)
                if next_cost < last_cost:
                    bad.add("inv_proportional")

    # Like the allocator, count slots that hibernation holds back as used.
    def pressed(w: WorkerCapability, used: int) -> Fraction:
        return max(Fraction(used, w.max_slots), Fraction(w.pressure_bps, 10000))

    for (h, w), n in r.cells.items():
        for z in fits[h] - {w} if w in fits[h] else ():
            if load[z] >= free[z]:
                continue
            kw, kz = workers[w], workers[z]
            if case.strategy == "pack":
                fine = (len(kw.tags), w) < (len(kz.tags), z)
            elif kw.pressure_saturated != kz.pressure_saturated:
                fine = kz.pressure_saturated
            else:
                fine = pressed(kw, kw.max_slots - free[w] + n - 1) <= pressed(
                    kz, kz.max_slots - free[z] + load[z]
                )
            if not fine:
                bad.add("inv_placement")
    return bad


def quint(path: Path, *args: str, spec: Path = SPEC) -> tuple[int, str]:
    env = dict(os.environ, NO_COLOR="1")
    env.pop("FORCE_COLOR", None)
    proc = subprocess.run(
        [
            "quint",
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            f"--out-itf={path}",
            *args,
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        check=False,
    )
    return proc.returncode, proc.stdout


def check_model_state(x: dict[str, Any], p: dict[str, Any]) -> None:
    expected = model_result(p)
    case = model_case(x)
    assert result(case) == expected, x
    other = model_case(x, 1)
    assert other == case or result(other) == expected, x
    turned = Case(case.hills[::-1], case.workers[::-1], case.headroom, case.strategy)
    assert result(turned) == expected, x
    assert broken(case, expected) == set(), x


def export(tmp_path: Path, rows: str, text: str = "") -> list[dict[str, Any]]:
    """Evaluate one Quint set over the domain of the spec or of a changed copy."""
    oracle, path = tmp_path / SPEC.name, tmp_path / "rows.json"
    oracle.write_text(
        (text or SPEC.read_text()).rsplit("}", 1)[0]
        + f"""
  type Row = {{x: Input, same: bool, p: Plan, bad: Set[str]}}
  pure def row(i: Input): Row = {{
    val r = call(i, "")
    {{x: i, same: r.x == i, p: r.p, bad: broken(i, r.p)}}
  }}
  var rows: Set[{"Row" if "(row)" in rows else "Input"}]
  action exportRows = all {{init, rows'={rows}}}
  action clear = all {{x'=x, p'=p, rows'=Set()}}
}}
"""
    )
    code, out = quint(
        path, "--init=exportRows", "--step=clear", "--max-samples=1", "--max-steps=1", spec=oracle
    )
    assert code == 0, out
    return states(path)[0]["rows"]


def inputs_of(products: str) -> str:
    """Quint: the union of the chosen products of the domain."""
    return f"domain.indices(){products}.map(k => domain[k]).flatten()"


def test_rows_and_distinct_inputs() -> None:
    assert {name: len(rows) for name, rows in ARMS.items()} == ROWS
    assert all(len(set(rows)) == len(rows) for rows in ARMS.values())
    assert sum(ROWS.values()) == 20406 and len(DOMAIN) == DISTINCT


def test_tag_sets_keep_their_own_key() -> None:
    def start(tags: list[str]) -> dict[str, Any]:
        worker = dict(zip(WORKER, START_WORKER, strict=True))
        return {
            "hills": {h: dict(zip(HILL, START_HILL, strict=True)) for h in "ab"},
            "workers": {"u": worker, "v": {**worker, "tags": tags}},
            **{"f": 0, "o": 0, "pack": False},
        }

    none, blank, joined, both, turned = (
        key(start(tags)) for tags in ([], [""], ["ab"], ["a", "b"], ["b", "a"])
    )
    assert none == START and both == turned
    assert len({none, blank, joined, both}) == 4


@pytest.mark.parametrize("name", ROWS)
def test_every_input_of_the_domain_gives_the_model_plan(tmp_path: Path, name: str) -> None:
    # A product beyond the fourth would land in one of these tests and fail it.
    part = f".filter(k => k % {len(ARMS)} == {list(ARMS).index(name)})"
    rows = export(tmp_path, inputs_of(part) + ".map(row)")
    keys = [key(row["x"]) for row in rows]
    assert len(keys) == ROWS[name] and set(keys) == set(ARMS[name])
    for row in rows:
        # x is the input before the call, and the call has to keep it.
        assert row["same"] is True and row["bad"] == [], row
        check_model_state(row["x"], row["p"])


def sampled(tmp_path: Path, text: str = "") -> list[dict[str, Any]]:
    """The states of 100 traces. The first state of each has to be the start."""
    spec = tmp_path / SPEC.name
    spec.write_text(text or SPEC.read_text())
    code, out = quint(
        tmp_path / "trace_{seq}.json",
        *("--max-samples=100", "--n-traces=100", "--max-steps=40"),
        spec=spec,
    )
    assert code == 0, out
    traces = [states(path) for path in tmp_path.glob("trace_*.json")]
    assert len(traces) == 100 and {len(t) for t in traces} == {41}
    assert {key(t[0]["x"]) for t in traces} == {START}
    return [s for t in traces for s in t]


def unreached(keys: set[Key]) -> set[tuple[object, ...]]:
    """Pairs of field values that a product of the domain has and keys do not."""

    def columns(rows: Iterable[Key]) -> list[tuple[object, ...]]:
        flat = [(*(v for part in cast(tuple[Key, ...], k[:4]) for v in part), *k[4:]) for k in rows]
        return list(zip(*flat, strict=True))

    missing: set[tuple[object, ...]] = set()
    for name, rows in ARMS.items():
        want, got = columns(rows), columns(keys.intersection(rows))
        if not got:
            missing.add((name,))
            continue
        fields = [i for i, values in enumerate(want) if len(set(values)) > 1]
        for i, j in combinations(fields, 2):
            lost = set(zip(want[i], want[j], strict=True)) - set(zip(got[i], got[j], strict=True))
            missing.update((name, i, j, *values) for values in lost)
    return missing


def steps_fit(keys: set[Key]) -> bool:
    """Only inputs of the domain, and at least 100 that only one product has.

    Each product has to show all its pairs of field values, so that a step which
    swaps some inputs for others of the domain is noticed."""
    alone = {
        name: set(rows).difference(*(other for n, other in ARMS.items() if n != name))
        for name, rows in ARMS.items()
    }
    return (
        keys <= DOMAIN
        and all(len(keys & rows) >= 100 for rows in alone.values())
        and not unreached(keys)
    )


def test_replay(tmp_path: Path) -> None:
    seen = sampled(tmp_path)
    for s in seen:
        check_model_state(s["x"], s["p"])
    assert steps_fit({key(s["x"]) for s in seen} - {START})
    # The only choices in the model, so a step can reach all that was exported.
    assert SPEC.read_text().count("oneOf(") == STEP.count("oneOf(") == 2
    assert SPEC.read_text().count(STEP) == 1


STEP = """
  action step = {
    nondet k = domain.indices().oneOf()
    nondet i = domain[k].oneOf()
    val r = call(i, "")
    all {x'=r.x, p'=r.p}
  }
"""
PACKED = "tiers.map(t => {...tier(t), pack: true})"


def step_over(domain: str) -> str:
    return f"\n  pure val changed = {domain}" + STEP.replace("domain", "changed")


@pytest.mark.parametrize(
    ("old", "new", "lost", "extra"),
    [
        (" tiers.map(tier),", "", 1458, 0),
        (" tiers.map(tier),", f" tiers.map(tier), {PACKED},", 0, 1458),
        ("Set(0, 5000, 10000)", "Set(0, 5000, 9000)", 576, 576),
    ],
    ids=["arm removed", "arm added", "element replaced"],
)
def test_changed_domain_is_noticed(
    tmp_path: Path, old: str, new: str, lost: int, extra: int
) -> None:
    """The comparison of the test above, on the 3186 inputs with f = 2 to save time."""
    text = SPEC.read_text()
    assert text.count(old) == 1
    some = inputs_of("") + ".filter(i => i.f == 2)"
    keys = {key(x) for x in export(tmp_path, some, text.replace(old, new))}
    want = {k for k in DOMAIN if k[4] == 2}
    assert len(want) == 3186
    assert (len(want - keys), len(keys - want)) == (lost, extra)


@pytest.mark.parametrize(
    "changed",
    [
        step_over("[domain[0], domain[2], domain[3]]"),
        step_over(f"domain.append({PACKED})"),
        # 972 inputs are never used, and each step still has a right plan.
        STEP.replace("call(i,", "call(if (i.pack and i.o==3) {...i, pack: false} else i,"),
    ],
    ids=["arm removed", "arm added", "packed inputs swapped"],
)
def test_changed_step_is_noticed(tmp_path: Path, changed: str) -> None:
    text = SPEC.read_text()
    assert text.count(STEP) == 1 and changed != STEP
    seen = sampled(tmp_path, text.replace(STEP, changed))
    assert not steps_fit({key(s["x"]) for s in seen} - {START})


@pytest.mark.parametrize("step", ["step", *CONTROLS])
def test_invariants(tmp_path: Path, step: str) -> None:
    declared = re.findall(r"\bval (inv_\w+)\s*=", SPEC.read_text())
    assert set(declared) == set(CONTROLS.values())
    path = tmp_path / "last.json"
    code, out = quint(
        path,
        "--max-samples=2000",
        "--max-steps=40",
        "--verbosity=1",
        f"--step={step}",
        "--invariants",
        *declared,
        *(("--witnesses", *WITNESSES) if step == "step" else ()),
    )
    if step == "step":
        assert code == 0 and "[ok] No violation found" in out, out
        reached = re.findall(
            r"^(\w+) was witnessed in [1-9]\d* trace\(s\) out of 2000 explored", out, re.MULTILINE
        )
        assert set(reached) == set(WITNESSES), out
        return
    assert code == 1 and "[violation]" in out, out
    named = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", out, re.MULTILINE)
    assert named == [CONTROLS[step]], out
    first, last = states(path)
    assert key(first["x"]) == START and key(last["x"]) in DOMAIN
    case, wrong = model_case(last["x"]), model_result(last["p"])
    # The Python properties name the same fault, and the real plan is free of it.
    assert broken(case, wrong) == {CONTROLS[step]}
    real = result(case)
    assert real != wrong and broken(case, real) == set()
    assert [name for name, test in FINAL.items() if test(case, wrong, real)] == [step]


def grew(r: Result, real: Result) -> bool:
    return r.total == real.total + 1


def uses_drained(case: Case, r: Result) -> bool:
    off = {w.worker_id for w in case.workers if not w.is_rollout_eligible}
    return any(w in off for _, w in r.cells)


def tier_over(case: Case, r: Result) -> bool:
    return any(
        sum(r.slots[h.hill_id] for h in case.hills if h.inference_tier == tier) == room + 1
        for tier, room in (
            ("frontier", case.headroom.frontier_slots),
            ("oss", case.headroom.oss_slots),
        )
    )


# What only this fault leaves behind, seen against the real plan.
FINAL: dict[str, Callable[[Case, Result, Result], bool]] = {
    "overbook": lambda c, r, real: (
        grew(r, real)
        and any(
            sum(n for (_, k), n in r.cells.items() if k == w.worker_id) == w.free_slots + 1
            for w in c.workers
        )
    ),
    "overfill": lambda c, r, real: (
        grew(r, real) and any(r.slots[h.hill_id] == h.remaining_max_slots + 1 for h in c.hills)
    ),
    "crossTier": lambda c, r, real: grew(r, real) and tier_over(c, r),
    "wakePaused": lambda _, r, real: grew(r, real) and any(r.slots[h] for h in r.paused),
    "useDrained": lambda c, r, real: r.slots == real.slots and uses_drained(c, r),
    "miscount": lambda _, r, real: r.cells == real.cells and r.slots != real.slots,
    "lowFirst": lambda _, r, real: (
        r.slots != real.slots and sorted(r.slots.values()) == sorted(real.slots.values())
    ),
    "oneRound": lambda _, r, real: r.total < real.total,
    "strict": lambda _, r, real: (
        r.total == real.total == sum(r.slots.values())
        and max(r.slots.values()) > max(real.slots.values())
    ),
    "firstFit": lambda c, r, real: (
        r.slots == real.slots and r.cells != real.cells and not uses_drained(c, r)
    ),
    "flagFull": lambda _, r, real: replace(r, capped=real.capped) == real,
}


def wide_case(rng: random.Random) -> Case:
    """What the model leaves out: more hills and workers, hibernation, free tags."""
    letters = "klm"

    def tags(odds: float) -> frozenset[str]:
        return frozenset(t for t in letters if rng.random() < odds)

    def hibernation() -> HibernationCapacity | None:
        if rng.random() < 0.7:
            return None
        live, asleep = rng.randint(1, 5), rng.randint(0, 3)
        sleeping = rng.randint(0, asleep)
        most = rng.randint(1, live + asleep)
        return HibernationCapacity(
            1,
            live,
            rng.randint(0, live),
            asleep,
            sleeping,
            most,
            rng.randint(0, most),
            rng.randint(0, sleeping),
            rng.randint(0, 5),
            rng.choice(("normal", "normal", "mem_pressure", "hard_freeze")),
        )

    def worker(i: int) -> WorkerCapability:
        room = rng.randint(0, 5)
        return WorkerCapability(
            f"w{i}",
            rng.choice("xxxy"),
            tags(0.7),
            room,
            rng.randint(0, room) if rng.random() < 0.5 else 0,
            draining=rng.random() < 0.05,
            healthy=rng.random() > 0.05,
            witness_only=rng.random() < 0.05,
            pressure_bps=rng.choice((0, 0, 2500, 9000)),
            pressure_saturated=rng.random() < 0.2,
            hibernation=hibernation(),
        )

    def hill(i: int) -> HillSpec:
        low = rng.randint(0, 3)
        return HillSpec(
            f"h{i}",
            "p",
            rng.choice("xxxy"),
            tags(0.3),
            low,
            low + rng.randint(0, 5),
            rng.randint(1, 5),
            rng.random() < 0.05,
            rng.randint(0, 3),
            rng.randint(0, 2),
            rng.choice((3, 12)),
            rng.randint(0, 2),
            rng.choice(("any", "oss", "frontier")),
            rng.choice((0, 2)),
            rng.choice((0, 0, 0, 2)),
        )

    hills = [hill(i) for i in range(rng.randint(1, 4))]
    workers = [worker(i) for i in range(rng.randint(1, 4))]
    rng.shuffle(hills)
    rng.shuffle(workers)
    return Case(
        tuple(hills),
        tuple(workers),
        PoolHeadroom(rng.randint(0, 8), rng.randint(0, 8)),
        rng.choice(("spread", "spread", "pack")),
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_wider_inputs_keep_the_properties(seed: int) -> None:
    rng = random.Random(seed)
    seen = Counter[str]()
    for _ in range(3000):
        case = wide_case(rng)
        r = result(case)
        assert broken(case, r) == set(), case
        hills, workers = list(case.hills), list(case.workers)
        rng.shuffle(hills)
        rng.shuffle(workers)
        again = Case(tuple(hills), tuple(workers), case.headroom, case.strategy)
        assert result(again) == r, case
        seen.update(kinds(case, r))
    assert seen.keys() == KINDS and min(seen.values()) >= 20, seen


KINDS = {"capped", "uncapped", "paused", "empty", "hibernating", "three hills", "three workers"}


def kinds(case: Case, r: Result) -> Iterable[str]:
    yield "capped" if r.capped else "uncapped"
    if r.paused:
        yield "paused"
    if not r.total:
        yield "empty"
    sleepy = {w.worker_id for w in case.workers if w.hibernation is not None}
    if any(w in sleepy for _, w in r.cells):
        yield "hibernating"
    if len({h for h, _ in r.cells}) >= 3:
        yield "three hills"
    if len({w for _, w in r.cells}) >= 3:
        yield "three workers"


@pytest.mark.parametrize("length", [3, 4, 5])
def test_reassignment_chain_over_several_hills(length: int) -> None:
    """Hill i fits workers i and i + 1, the last hill only worker 0.

    Every earlier hill has to move by one worker for the last one to get a slot."""
    n = length
    workers = tuple(
        WorkerCapability(f"w{i}", "x", frozenset({f"t{i}", f"t{i - 1}"}), 1, 0) for i in range(n)
    )
    hills = tuple(
        HillSpec(
            f"h{i}",
            "p",
            "x",
            frozenset({f"t{i}"} if i < n - 1 else {"t-1"}),
            1,
            1,
            priority=100 - i,
        )
        for i in range(n)
    )
    head = PoolHeadroom(n, 0)
    before = allocate_portfolio(hills[:-1], workers, head, placement_strategy="pack")
    assert before.assignments == {f"h{i}": {f"w{i}": 1} for i in range(n - 1)}
    for strategy in ("spread", "pack"):
        case = Case(hills, workers, head, strategy)
        r = result(case)
        assert r.cells == {(f"h{i}", f"w{(i + 1) % n}"): 1 for i in range(n)}
        assert broken(case, r) == set()


@pytest.mark.parametrize("sizes", [(5, 3), (3, 5), (6, 7, 4), (9, 5, 7, 6)])
def test_spread_compares_free_workers_behind_all_hills_of_one_depth(sizes: tuple[int, ...]) -> None:
    """Hill i fits the hub and its own leaf, the last hill only the hub.

    The leaves are busier than the hub, so the hub fills first. The last hill then
    needs one shift, and it has to end on the least used leaf, not on the first."""
    n = len(sizes)
    own = [frozenset({f"t{i}"}) for i in range(n)]
    hub = WorkerCapability("hub", "x", frozenset({"hub"}).union(*own), n, 0)
    leaves = [WorkerCapability(f"w{i}", "x", own[i], m, m - 1) for i, m in enumerate(sizes)]
    hills = [HillSpec(f"h{i}", "p", "x", own[i], 1, 1, 100 - i) for i in range(n)]
    last = HillSpec("last", "p", "x", frozenset({"hub"}), 1, 1)
    case = Case((*hills, last), (hub, *leaves), PoolHeadroom(n + 1, 0), "spread")
    best = min(range(n), key=lambda i: sizes[i])
    r = result(case)
    assert r.cells == {
        **{(f"h{i}", f"w{i}" if i == best else "hub"): 1 for i in range(n)},
        ("last", "hub"): 1,
    }
    assert broken(case, r) == set()
