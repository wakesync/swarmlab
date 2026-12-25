"""Offline split smoke test, NOT equivalence or authority to promote.

Stage 1: rejects and fast. Stage 2: append index only after CONTINUE.
Controller must freeze patches, seed, locks and location before collecting data.
Supply independent trusted SHA256 of each complete CSV (including header); stage
2 also requires the original stage 1 file and digest. Never retry or edit rows.
See scripts/witness_split_trial.md for worker contract and limitations.
"""

import argparse
import csv
import hashlib
import io
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev

FAST, INDEX = "proved-fast", "verifier-indexer"
PATCHES = ("frontier", "base", "slow")
REJECTS = ("reject-static", "reject-build", "reject-runtime")
FIELDS = ["stage", "cluster", "profile", "patch", "arm", "replay", "lock", "k", "warmup", "reps"]
EXTRA = [
    "host",
    "pin",
    "attempt",
    "qual_id",
    "binary_sha256",
    "teardown",
    "verdict",
    "reject_class",
    "primary",
    "circuit",
    "rss_kib",
    "pin_s",
    "wall_s",
    "qual_wall_s",
]
# Seconds, including estimated 4.3s admission per VM. Reject budget per AB pair.
QUAL = {FAST: 81, INDEX: 388}
TIMING = {FAST: 55, INDEX: 356}
REJECT_PAIR = {FAST: (0, 40, 180), INDEX: (0, 80, 760)}
PIN_LIMIT = {FAST: 0.70, INDEX: 0.75}
CLEAR = 1.02
GROSS = 1.05
PROMOTION = 1.01
# Single independent B vs B one-sided 5% false gain under Gaussian log noise.
SD_LIMIT = math.log(PROMOTION) / (math.sqrt(2) * 1.644853627)
# Lower 5% chi-square quantiles, rounded down (df = repeats - patches).
CHI = {2: 0.10258658, 3: 0.35184631}
PASS, FAIL, CONTINUE = 0, 1, 2
Row = dict[str, str]


def schedule(seed: int, stage: int) -> list[list[str]]:
    rows: list[list[str]] = []
    for look, profile in enumerate((FAST, INDEX)[:stage], 1):
        rng = random.Random(seed + look)
        blocks = [(profile, p) for p in PATCHES]
        rng.shuffle(blocks)
        if look == 1:
            blocks = [(p, r) for p in (FAST, INDEX) for r in REJECTS] + blocks
        for i, (p, patch) in enumerate(blocks):
            reject = patch in REJECTS
            count = 1 if reject else 2 if p == FAST else 3 if patch == "frontier" else 1
            arms = "A" + "B" * count
            if i % 2:
                arms = arms[::-1]
            for j, arm in enumerate(arms):
                replay = arms[:j].count(arm) + 1
                key = [str(look), f"{look}.{i}", p, patch, arm, str(replay)]
                lock = "v2" if arm == "A" else "v3"
                rows.append([*key, lock, "1", "0" if reject else "1", "1" if reject else "5"])
    return rows


def estimate(plan: list[list[str]]) -> tuple[float, int]:
    seconds = 0.0
    vms = 0
    for _, _, p, patch, arm, replay, *_ in plan:
        if patch in REJECTS:
            if arm == "A":
                seconds += REJECT_PAIR[p][REJECTS.index(patch)]
                vms += 0 if patch == "reject-static" else 2
            continue
        vms += 1
        if arm == "A":
            seconds += 124.7 if p == FAST else 697.1 if patch == "frontier" else 726.4
        else:
            seconds += TIMING[p]
            if replay == "1":
                seconds += QUAL[p]
                vms += 1
    return seconds / 3600, vms


def load(path: Path, digest: str, plan: list[list[str]]) -> list[Row]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("missing or mismatched controller digest")
    rows = list(csv.reader(io.StringIO(data.decode(), newline=""), strict=True))
    names = FIELDS + EXTRA
    if not rows or rows.pop(0) != names or [r[: len(FIELDS)] for r in rows] != plan:
        raise ValueError("schedule mismatch")
    return [dict(zip(names, row, strict=True)) for row in rows]


def number(text: str, zero: bool = False) -> float:
    x = float(text)
    if not math.isfinite(x) or x < 0 or (not x and not zero):
        raise ValueError("invalid measurement")
    return x


def analyze(rows: list[Row], stage: int) -> int:
    attempts: set[str] = set()
    quals: dict[str, tuple[str, str]] = {}
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    total = rejected = 0.0
    for r in rows:
        p, patch, arm = r["profile"], r["patch"], r["arm"]
        reject = patch in REJECTS
        if (
            r["host"] != "robot-swarm-6"
            or not re.fullmatch(r"[0-9]+", r["pin"])
            or r["pin"] != rows[0]["pin"]
            or r["teardown"] != "ok"
            or not re.fullmatch(r"[A-Za-z0-9_.:-]+", r["attempt"])
            or r["attempt"] in attempts
        ):
            raise ValueError("location, attempt or teardown mismatch")
        attempts.add(r["attempt"])
        pin = number(r["pin_s"], reject)
        wall = number(r["wall_s"], patch == "reject-static")
        if wall < pin:
            raise ValueError("pin exceeds wall")
        total += wall
        q, binary = r["qual_id"], r["binary_sha256"]
        if reject:
            metrics = ("primary", "circuit", "rss_kib", "qual_wall_s")
            if (
                r["verdict"] != "reject"
                or r["reject_class"] != patch
                or q
                or binary
                or any(r[k] for k in metrics)
                or ((patch == "reject-static" or arm == "B") and pin)
            ):
                raise ValueError("reject mismatch")
            rejected += wall
            continue
        if (
            r["verdict"] != "accept"
            or r["reject_class"]
            or not re.fullmatch("[0-9a-f]{64}", binary)
        ):
            raise ValueError("expected accepted binary")
        if arm == "B":
            identity = (r["cluster"], binary)
            if (
                not re.fullmatch(r"[A-Za-z0-9_.:-]+", q)
                or quals.setdefault(q, identity) != identity
            ):
                raise ValueError("invalid qualification")
            if r["replay"] == "1":
                total += number(r["qual_wall_s"])
            elif q != groups[p, patch, arm][0]["qual_id"] or r["qual_wall_s"]:
                raise ValueError("changed qualification or duplicate cost")
        elif q or r["qual_wall_s"]:
            raise ValueError("unexpected qualification")
        number(r["primary"])
        number(r["rss_kib"])
        if p == INDEX:
            number(r["circuit"])
        elif r["circuit"]:
            raise ValueError("unexpected circuit")
        groups[p, patch, arm].append(r)
    print("total/reject wall seconds", total, rejected)
    for p in (FAST, INDEX)[:stage]:
        levels: dict[str, list[float]] = {"A": [], "B": []}
        for patch in PATCHES:
            a = groups[p, patch, "A"][0]
            b = groups[p, patch, "B"]
            for arm in "AB":
                levels[arm].append(median(float(r["primary"]) for r in groups[p, patch, arm]))
            for metric in ["primary", "circuit"] if p == INDEX else ["primary"]:
                vals = [float(r[metric]) for r in b]
                ratio = median(vals) / float(a[metric])
                print(p, patch, metric, "B/A", ratio, "B spread", max(vals) / min(vals))
                if not 1 / GROSS < ratio < GROSS or max(vals) / min(vals) >= PROMOTION:
                    raise ValueError("gross discrepancy or noisy repeats")
            old = float(a["pin_s"])
            new = sum(float(r["pin_s"]) / len(b) for r in b)
            print(p, patch, "saved pin seconds per replay", old - new)
            if new > PIN_LIMIT[p] * old:
                raise ValueError("insufficient pin savings")
            rss = float(a["rss_kib"])
            if max(float(r["rss_kib"]) for r in b) > max(1.10 * rss, rss + 16384):
                raise ValueError("RSS inflation")
        for frontier, base, slow in levels.values():
            if not frontier * CLEAR <= base <= slow / CLEAR:
                raise ValueError("primary ordering unclear or reversed")
        # Equal-SD model for fast pairs; index frontier only. Never pool builds.
        ss = 0.0
        df = 0
        for patch in PATCHES:
            logs = [math.log(float(r["primary"])) for r in groups[p, patch, "B"]]
            if len(logs) > 1:
                df += len(logs) - 1
                ss += (len(logs) - 1) * stdev(logs) ** 2
        upper = math.sqrt(ss / CHI[df])
        print(p, "conditional log SD estimate/95% upper/limit", math.sqrt(ss / df), upper, SD_LIMIT)
        if upper > SD_LIMIT:
            raise ValueError("insufficient conditional noise evidence")
    return PASS if stage == 2 else CONTINUE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1224)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sha256", default="")
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--prior-sha256", default="")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--analyze", type=Path)
    args = parser.parse_args()
    first = schedule(args.seed, 1)
    full = schedule(args.seed, 2)
    plan = first if args.stage == 1 else full
    if args.dry_run:
        for name, part in [("stage 1", first), ("maximum", full)]:
            hours, vms = estimate(part)
            print(
                f"{name}: estimated {hours:.3f} host hours, {vms} VMs before extra settle/transfer",
                file=sys.stderr,
            )
        csv.writer(sys.stdout).writerows([FIELDS, *plan])
        return PASS
    try:
        rows = load(args.analyze, args.sha256, plan)
        if args.stage == 2:
            if not args.prior:
                raise ValueError("stage 1 required")
            prior = load(args.prior, args.prior_sha256, first)
            if prior != rows[: len(first)] or analyze(prior, 1) != CONTINUE:
                raise ValueError("stage 1 mismatch")
        result = analyze(rows, args.stage)
    except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
        print(exc, file=sys.stderr)
        print("FAIL")
        return FAIL
    print("PASS" if result == PASS else "CONTINUE")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
