"""Replay recorded Witness history under the old and new stopping rules. Read-only.

    uv run python -B scripts/replay_witness_rules.py RUN_DIR... --allowance 0.005

Each RUN_DIR holds `ledger/ledger.sqlite3` and `telemetry.sqlite`. The old rule is a
zero-margin screen, then one verify, then the rest of the quorum if that verify wins.
Rows that ran under an earlier, looser rule are cut to it first, so its savings are
not counted. Policy and baseline come from the stored niche archive.
History is replayed as it happened: once a rule loses a promotion, later rows are only
indicative, because the frontier would have moved differently.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.fleet_runner import niche_reference
from swarmlab.contracts import EvidenceLevel
from swarmlab.core import relay
from swarmlab.core.map_elites import NicheArchive, NicheEntry, describe_unified_diff

Json = dict[str, Any]


@dataclass
class Batch:
    """One published quorum, with the state it was judged against."""

    attempt_id: str
    values: list[float]
    seconds: list[float]
    promoted: bool
    niche_insert: bool
    old_stop: int
    stop_after: int
    screen: float | None = None
    screen_reference: float | None = None
    niche: tuple[float | None, bool] | None = None


@dataclass
class Hill:
    name: str
    policy: relay.Policy
    minimize: bool
    batches: list[Batch] = field(default_factory=list[Batch])
    mismatches: int = 0
    attempts: int = 0
    exact_repeats: int = 0
    normalized_repeats: int = 0


def normalized(patch: str) -> str:
    """Drop index lines, hunk positions, context and whitespace."""
    out: list[str] = []
    for line in patch.splitlines():
        if line.startswith(("diff ", "+++", "---")):
            out.append(line)
        elif line[:1] in ("+", "-") and line[1:].strip():
            out.append(line[0] + re.sub(r"\s+", " ", line[1:]).strip())
    return "\n".join(out)


def _open(path: Path) -> closing[sqlite3.Connection]:
    return closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True))


def _screens(path: Path) -> dict[str, Json]:
    found: dict[str, Json] = {}
    with _open(path) as db:
        for (raw,) in db.execute("SELECT event_json FROM events WHERE kind='metric.sample'"):
            payload: Json = json.loads(raw)["payload"]
            if payload.get("event") == "witness.screen" and payload.get("metric") is not None:
                found[payload["attempt_id"]] = payload
    return found


def _stops(
    candidate: relay.SeedCandidate,
    values: list[float],
    bars: list[tuple[float | None, bool]],
    policy: relay.Policy,
    minimize: bool,
) -> tuple[int, int]:
    """Replicates run under the old rule, then with the futility stop."""

    def reachable(k: int, rule: relay.Policy) -> bool:
        return any(
            relay.quorum_reachable(
                candidate, values[:k], bar, rule, minimize=minimize, allow_equal=allow_equal
            )
            for bar, allow_equal in bars
        )

    if not reachable(1, relay.Policy(policy.min_delta, policy.noise_floor_ratio)):
        return 1, 1
    full = len(values)
    return full, next((k for k in range(2, full) if not reachable(k, policy)), full)


def load(run: Path) -> Hill:
    screens = _screens(run / "telemetry.sqlite")
    with _open(run / "ledger" / "ledger.sqlite3") as db:
        stored = db.execute("SELECT body FROM niches").fetchall()
        if len(stored) != 1:
            raise ValueError(f"{run}: expected one stored niche archive for policy and baseline")
        envelope: Json = json.loads(stored[0][0])
        records: dict[str, dict[str, Json]] = {"attempts": {}, "receipts": {}}
        for kind, key, body in db.execute(
            "SELECT kind, id, body FROM records WHERE kind IN ('attempts', 'receipts')"
        ):
            records[kind][key] = json.loads(body)
        rows = db.execute("SELECT attempt_id, receipt_ids, decision FROM batches ORDER BY seq")
        batches: list[tuple[str, list[str], Json]] = [
            (aid, json.loads(ids), json.loads(decision)) for aid, ids, decision in rows
        ]
    final = NicheArchive.from_dict(envelope["archive"])
    archive = NicheArchive(final.direction, final.baseline_metric, final.config)
    floor = int(EvidenceLevel[str(envelope["evidence_floor"]).upper()])
    policy = relay.Policy(
        final.config.min_delta, final.config.noise_floor_ratio, envelope["min_replicates"]
    )
    minimize = final.direction == "minimize"
    hill = Hill(run.name, policy, minimize, attempts=len(records["attempts"]))
    patches = [a["patch_diff"] for a in records["attempts"].values()]
    hill.exact_repeats = len(patches) - len(set(patches))
    hill.normalized_repeats = len(patches) - len({normalized(p) for p in patches})
    best = final.baseline_metric
    seen: set[str] = set()
    for aid, ids, decision in batches:
        samples = [records["receipts"][rid] for rid in ids]
        patch: str = records["attempts"][aid]["patch_diff"]
        if not all(
            r["verdict"] == "pass"
            and r["security_acceptance"]
            and int(r["evidence_level"]) >= floor
            and r["metric_value"] is not None
            and r["environment_digest"] == samples[0]["environment_digest"]
            for r in samples
        ):
            continue
        values = [float(r["metric_value"]) for r in samples]
        candidate = relay.SeedCandidate(
            aid,
            envelope["problem_id"],
            envelope["base_sha"],
            patch,
            relay.witnessed_median(values, minimize=minimize),
            True,
            True,
            min(int(r["evidence_level"]) for r in samples),
            len(values),
        )
        target = niche_reference(archive, patch)
        bars: list[tuple[float | None, bool]] = [] if patch in seen else [(best, False)]
        if target is not None:
            bars.append((target.reference, target.allow_equal))
        old_stop, stop = _stops(candidate, values, bars, policy, minimize)
        promoted = patch not in seen and policy.accepts(candidate, best, minimize)
        if "promoted" in decision and decision["promoted"] != promoted:
            hill.mismatches += 1
        inserted = False
        if len(values) >= policy.quorum:
            seen.add(patch)
            descriptor = describe_unified_diff(patch, axis=final.config.axis)
            if target is not None:
                archive, result = archive.insert(
                    NicheEntry(
                        attempt_id=aid,
                        niche_key=descriptor.niche_key,
                        metric=candidate.metric,
                        parent_attempt_id=None,
                        descriptor=descriptor,
                        step_added=len(archive.seen_attempt_ids) + 1,
                    )
                )
                inserted = result.accepted
        seconds = [float(r["duration_seconds"]) for r in samples]
        batch = Batch(aid, values, seconds, promoted, inserted, old_stop, stop)
        screen = screens.get(aid)
        if screen is not None:
            batch.screen = float(screen["metric"])
            batch.screen_reference = screen["reference"]
            batch.niche = (target.reference, target.allow_equal) if target is not None else None
        hill.batches.append(batch)
        if promoted:
            best = candidate.metric
    return hill


def escalates(hill: Hill, batch: Batch, allowance: float | None) -> bool:
    """Whether the screen earns a full verify, on the frontier or in its niche."""
    if batch.screen is None:
        return True
    targets = [(batch.screen_reference, False), *([batch.niche] if batch.niche else [])]
    for reference, allow_equal in targets:
        if reference is None:
            return True
        threshold = relay.screen_threshold(
            reference,
            hill.policy,
            minimize=hill.minimize,
            noise_allowance_ratio=None if allow_equal else allowance,
        )
        if batch.screen <= threshold if hill.minimize else batch.screen >= threshold:
            return True
    return False


def report(hill: Hill, allowances: Sequence[float]) -> Json:
    def ids(rows: Sequence[Batch], won: Callable[[Batch], bool]) -> list[str]:
        # A win the old rule would itself have cut short is not lost by the new one.
        return [b.attempt_id for b in rows if won(b) and b.old_stop == len(b.values)]

    screened = [b for b in hill.batches if b.screen is not None]
    noise = [math.log(b.values[0] / b.screen) for b in screened if b.screen]
    # Rows an earlier, looser margin let through are already saved today.
    current = [b for b in hill.batches if escalates(hill, b, None)]
    stopped = [b for b in current if b.stop_after < b.old_stop]
    out: Json = {
        "hill": hill.name,
        "batches": len(hill.batches),
        "full_quorums": sum(len(b.values) >= hill.policy.quorum for b in hill.batches),
        "promotions": sum(b.promoted for b in hill.batches),
        "niche_inserts": sum(b.niche_insert for b in hill.batches),
        "replay_mismatches": hill.mismatches,
        "attempts": hill.attempts,
        "exact_repeats": hill.exact_repeats,
        "normalized_repeats": hill.normalized_repeats,
        "screened_and_verified": len(screened),
        "screen_vs_first_verify_sd": statistics.stdev(noise) if len(noise) > 1 else None,
        "old_rule_verify_pin_s": round(sum(sum(b.seconds[: b.old_stop]) for b in current)),
        "futility": {
            "replicates_saved": sum(b.old_stop - b.stop_after for b in stopped),
            "pin_s_saved": round(sum(sum(b.seconds[b.stop_after : b.old_stop]) for b in stopped)),
            "lost_promotions": ids(stopped, lambda b: b.promoted),
            "lost_niche_inserts": ids(stopped, lambda b: b.niche_insert),
        },
        "screen": [],
    }
    for allowance in allowances:
        cut = [b for b in current if not escalates(hill, b, allowance)]
        out["screen"].append(
            {
                "allowance": allowance,
                "verifies_avoided": len(cut),
                # Counted after the futility stop, so the two savings add up.
                "pin_s_saved": round(sum(sum(b.seconds[: b.stop_after]) for b in cut)),
                "screened_promotions": sum(b.promoted for b in screened),
                "lost_promotions": ids(cut, lambda b: b.promoted),
                "lost_niche_inserts": ids(cut, lambda b: b.niche_insert),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--allowance", action="append", type=float, default=[])
    args = parser.parse_args()
    reports = [report(load(run), args.allowance) for run in args.runs]
    print(json.dumps(reports, indent=1))
    totals: Counter[str] = Counter()
    for item in reports:
        for key in ("batches", "full_quorums", "promotions", "screened_and_verified"):
            totals[key] += item[key]
    print("sample: " + ", ".join(f"{n} {key}" for key, n in totals.items()))


if __name__ == "__main__":
    main()
