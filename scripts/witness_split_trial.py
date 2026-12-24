"""Offline K=1 trial schedule and analysis. Input is trusted controller output, NOT guest receipts.

Run rows serially, one full attempt per row, using the same pristine guest image and pin.
Return the schedule CSV unchanged with appended columns host,pin,attempt,teardown,verdict,
primary,circuit,rss_kib,pin_s,wall_s. Metrics are medians of three five-rep replay
medians. Leave circuit empty for fast and all metric columns through rss empty on reject.
Never retry, drop or replace observations. This script cannot certify guest isolation.
"""

import argparse
import csv
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROFILES = {"proved-fast": (360, 230), "verifier-indexer": (2079, 1440)}
PATCHES = ("base", "frontier", "slow")
FIELDS = ["pair", "profile", "patch", "control", "arm", "lock", "k", "warmup", "reps", "replays"]
EXTRA = [
    "host",
    "pin",
    "attempt",
    "teardown",
    "verdict",
    "primary",
    "circuit",
    "rss_kib",
    "pin_s",
    "wall_s",
]
MARGIN = math.log1p(0.005)


def schedule(seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    blocks: list[tuple[str, str, str, list[str]]] = []
    for profile in PROFILES:
        for patch in (*PATCHES, "known-reject"):
            for control, n in [("AB", 10), ("AA", 10)]:
                if patch == "known-reject":
                    if control == "AA":
                        continue
                    n = 4
                for i in range(n):
                    arms = ["A", control[1]]
                    if i % 2:
                        arms.reverse()
                    blocks.append((profile, patch, control, arms))
    rng.shuffle(blocks)
    return [
        [str(i), profile, patch, control, arm, "v2" if arm == "A" else "v3", "1", "1", "5", "3"]
        for i, (profile, patch, control, arms) in enumerate(blocks)
        for arm in arms
    ]


def positive(text: str) -> float:
    x = float(text)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("invalid measurement")
    return x


def analyze(plan: list[list[str]], path: Path) -> bool:
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows.pop(0) != FIELDS + EXTRA or [r[: len(FIELDS)] for r in rows] != plan:
        raise ValueError("schedule mismatch")
    locations: set[tuple[str, str]] = set()
    attempts: set[str] = set()
    ratios: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    levels: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    costs: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    first: dict[str, float] = {}
    for i, row in enumerate(rows):
        _, profile, patch, control, arm = row[:5]
        host, pin, attempt, teardown, verdict, primary, circuit, rss, occupied, wall = row[
            len(FIELDS) :
        ]
        locations.add((host, pin))
        if (
            not all(x.strip() for x in (host, pin, attempt))
            or len(locations) != 1
            or attempt in attempts
            or teardown != "ok"
        ):
            raise ValueError("location, attempt or teardown mismatch")
        attempts.add(attempt)
        for name, value in [("pin", occupied), ("wall", wall)]:
            costs[profile, arm, name].append(positive(value))
        if patch == "known-reject":
            if verdict != "reject" or primary or circuit or rss:
                raise ValueError("expected rejection")
            continue
        if verdict != "accept" or (profile == "proved-fast" and circuit):
            raise ValueError("unexpected verdict or metric")
        costs[profile, arm, "rss"].append(positive(rss))
        metrics = {"primary": positive(primary)}
        if profile == "verifier-indexer":
            metrics["circuit"] = positive(circuit)
        if i % 2 == 0:
            first = metrics
        for metric, x in metrics.items():
            if control == "AB":
                levels[profile, metric, arm, patch].append(x)
            if i % 2:
                sign = -1 if control == "AB" and arm == "A" else 1
                ratios[profile, metric, patch, control].append(
                    sign * (math.log(x) - math.log(first[metric]))
                )
    passed = True
    # Two-sided 95% Student intervals (9 df), independent unit = attempt pair.
    # Every stratum and its noise control must fit; no pooled cancellation.
    for key, xs in sorted(ratios.items()):
        center = statistics.mean(xs)
        radius = 2.263 * statistics.stdev(xs) / math.sqrt(len(xs))
        print(key, "log CI", center - radius, center + radius)
        passed &= abs(center) + radius < MARGIN
    for profile, metric in sorted({(p, m) for p, m, _, _ in levels}):
        ranks: list[list[str]] = []
        for arm in "AB":
            medians = {
                patch: statistics.median(levels[profile, metric, arm, patch]) for patch in PATCHES
            }
            ranks.append(sorted(PATCHES, key=medians.__getitem__))
            passed &= len(set(medians.values())) == len(PATCHES)
        passed &= ranks[0] == ranks[1]
    for cost, values in sorted(costs.items()):
        print(cost, "median/max/sum", statistics.median(values), max(values), sum(values))
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1224)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--analyze", type=Path)
    args = parser.parse_args()
    plan = schedule(args.seed)
    if args.analyze is not None:
        ok = analyze(plan, args.analyze)
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    seconds = sum(PROFILES[r[1]][int(r[4] == "B")] for r in plan)
    print(
        f"{len(plan)} serial attempts; {seconds / 3600:.1f} host hours assuming full-cost rejects, excluding boot/transport/settle",
        file=sys.stderr,
    )
    csv.writer(sys.stdout).writerows([FIELDS, *plan])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
