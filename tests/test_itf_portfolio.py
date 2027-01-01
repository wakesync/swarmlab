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
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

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
SPACE = {"mix": 7776, "tier": 4374, "loaded": 5184, "gated": 3072}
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


def result(plan: AllocationPlan) -> Result:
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
        for h in running
    }
    groups = [
        ({h.hill_id for h in group}, set[str]().union(*(fits[h.hill_id] for h in group)))
        for size in range(1, len(running) + 1)
        for group in combinations(running, size)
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
    if any(h not in fits or w not in fits[h] for h, w in r.cells):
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
    # Two hills only. A third hill on other workers or another tier enlarges the
    # shared budget, and the allocator then no longer keeps this share.
    if len(running) == len(hills) == 2:
        a, b = running
        extra = {h.hill_id: got[h.hill_id] - max(0, h.min_slots - h.active_slots) for h in running}
        if (
            a.inference_tier == b.inference_tier
            and fits[a.hill_id] == fits[b.hill_id]
            and min(extra.values()) >= 0
            and any(
                got[h.hill_id] < left[h.hill_id]
                and extra[h.hill_id] + 1
                <= sum(extra.values()) * score(h) / sum(score(g) for g in running)
                for h in running
            )
        ):
            bad.add("inv_proportional")

    # Like the allocator, count slots that hibernation holds back as used.
    def pressed(w: WorkerCapability, used: int) -> Fraction:
        return max(Fraction(used, w.max_slots), Fraction(w.pressure_bps, 10000))

    for (h, w), n in r.cells.items():
        for z in fits.get(h, set()) - {w} if w in fits.get(h, set()) else ():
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


def check_model_state(x: dict[str, Any], p: dict[str, Any]) -> tuple[Case, Result]:
    expected = model_result(p)
    for variant in (0, 1):
        case = model_case(x, variant)
        assert result(case.plan()) == expected, x
    case = model_case(x)
    turned = Case(case.hills[::-1], case.workers[::-1], case.headroom, case.strategy)
    assert turned.plan() == case.plan(), x
    assert broken(case, expected) == set(), x
    return case, expected


@pytest.mark.parametrize(
    ("name", "product"),
    [("mix", "mixes"), ("tier", "tiers"), ("loaded", "loads"), ("gated", "gates")],
)
def test_every_input_of_the_space_gives_the_model_plan(
    tmp_path: Path, name: str, product: str
) -> None:
    oracle, path = tmp_path / SPEC.name, tmp_path / "rows.json"
    oracle.write_text(
        SPEC.read_text().rsplit("}", 1)[0]
        + f"""
  var rows: Set[{{x: Input, p: Plan, bad: Set[str]}}]
  action exportRows = all {{init, rows' = {product}.map(t => {{
    val i = {name}(t)
    val q = allocate(i, "")
    {{x: i, p: q, bad: broken(i, q)}}
  }})}}
  action hold = all {{x'=x, p'=p, rows'=rows}}
}}
"""
    )
    code, out = quint(
        path, "--init=exportRows", "--step=hold", "--max-samples=1", "--max-steps=1", spec=oracle
    )
    assert code == 0, out
    rows = states(path)[0]["rows"]
    # The map from the product is injective, so no input was lost or repeated.
    assert len(rows) == SPACE[name]
    assert len({json.dumps(r["x"], sort_keys=True) for r in rows}) == SPACE[name]
    for row in rows:
        assert row["bad"] == [], row
        check_model_state(row["x"], row["p"])


def test_replay(tmp_path: Path) -> None:
    code, out = quint(
        tmp_path / "trace_{seq}.json", "--max-samples=100", "--n-traces=100", "--max-steps=40"
    )
    assert code == 0, out
    paths = list(tmp_path.glob("trace_*.json"))
    assert len(paths) == 100
    steps = [s for path in paths for s in states(path)]
    assert len(steps) == 4100
    for s in steps:
        check_model_state(s["x"], s["p"])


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
    last = states(path)[-1]
    case, wrong = model_case(last["x"]), model_result(last["p"])
    # The Python properties name the same fault, and the real plan is free of it.
    assert broken(case, wrong) == {CONTROLS[step]}
    real = result(case.plan())
    assert real != wrong and broken(case, real) == set()
    assert FINAL[step](case, wrong, real), (wrong, real)


def grew(r: Result, real: Result) -> bool:
    return r.total == real.total + 1


def drained(case: Case) -> set[str]:
    return {w.worker_id for w in case.workers if not w.is_rollout_eligible}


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
    "crossTier": lambda c, r, real: grew(r, real) and r.total <= c.headroom.total_slots,
    "wakePaused": lambda _, r, real: grew(r, real) and any(r.slots[h] for h in r.paused),
    "useDrained": lambda c, r, real: (
        r.slots == real.slots and any(w in drained(c) for _, w in r.cells)
    ),
    "miscount": lambda _, r, real: r.cells == real.cells and r.slots != real.slots,
    "lowFirst": lambda _, r, real: r.total == real.total and r.slots != real.slots,
    "oneRound": lambda _, r, real: r.total < real.total,
    "strict": lambda _, r, real: (
        r.total == real.total and max(r.slots.values()) > max(real.slots.values())
    ),
    "firstFit": lambda _, r, real: r.slots == real.slots and r.cells != real.cells,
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
        plan = case.plan()
        r = result(plan)
        assert broken(case, r) == set(), case
        hills, workers = list(case.hills), list(case.workers)
        rng.shuffle(hills)
        rng.shuffle(workers)
        again = Case(tuple(hills), tuple(workers), case.headroom, case.strategy)
        assert again.plan() == plan, case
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
        r = result(case.plan())
        assert r.cells == {(f"h{i}", f"w{(i + 1) % n}"): 1 for i in range(n)}
        assert broken(case, r) == set()
