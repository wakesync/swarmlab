"""Replay recorded Witness history under the stopping rules. Read-only.

    uv run python -B scripts/replay_witness_rules.py RUN_DIR... --allowance 0.005

Each RUN_DIR holds `ledger/ledger.sqlite3` and `telemetry.sqlite`. Costs are the recorded
primary VM seconds. Hostile replays are not in them, so receipts that imply one are counted
as `unmeasured_hostile_receipts` and the true pin time is higher.

A rule is judged against the references of its own stage: the screen event for a screen and
the receipt time for a replicate. A commit is only known to lie between its last receipt and
the next verdict event. Where that leaves more than one possible reference, every one is
tried and the result is a `[low, high]` range. A win counts as lost if any of them loses it.

The baseline is a zero-margin screen, then a quorum only if the first replicate wins. Work
that looser rules let through is reported under `baseline_exclusions`, with its wins, and
is not a saving.
A malformed receipt ends its quorum like a failed replicate. Its time and cost cannot be read, so
it is only counted, under `malformed_receipts`.
The niche archive is rebuilt from the inserts it recorded, and is assumed to be on for
every row. History is replayed as it happened: once a rule loses a promotion, later rows are only
indicative, because the frontier would have moved differently.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.fleet_runner import niche_reference
from swarmlab.contracts import Attempt, EvidenceLevel, ProblemSpec, Verdict, VerificationReceipt
from swarmlab.contracts.invariants import TrustedPubkeys, receipt_binding_matches
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.contracts.telemetry_stream import UNTRACKED, StreamCheck
from swarmlab.core import relay
from swarmlab.core.map_elites import NicheArchive, NicheEntry, describe_unified_diff
from swarmlab.harness.live_agent import (
    _checked_stops,  # pyright: ignore[reportPrivateUsage]
    _stop_judges,  # pyright: ignore[reportPrivateUsage]
    normalized_patch,
    settles_niche,
)

Json = dict[str, Any]
Bar = tuple[float | None, bool]
Span = tuple[float, float]
UNKNOWN: Span = (-math.inf, math.inf)


@dataclass(frozen=True)
class State:
    """The ledger after one commit, which happened somewhere in ``when``."""

    when: Span
    score: float | None
    archive: NicheArchive
    seen: frozenset[str]
    # Patches in ``seen`` that also had their one try at a niche.
    niche_seen: frozenset[str]

    def niche(self, patch: str) -> list[Bar]:
        target = niche_reference(self.archive, patch)
        return [] if target is None else [(target.reference, target.allow_equal)]

    def bars(self, patch: str) -> list[Bar]:
        return [*([] if patch in self.seen else [(self.score, False)]), *self.niche(patch)]


@dataclass
class Batch:
    """One recorded verification, with every state it may have been judged against."""

    attempt_id: str
    seconds: list[float]
    values: list[float]
    promoted: bool = False
    niche_insert: bool = False
    # Replicates the plain rules would have run. Looser rules may have recorded more.
    base: int = 0
    # Replicates run if the quorum stop had been on, fewest and most.
    stop: tuple[int, int] = (0, 0)
    screen: float | None = None
    screen_bars: list[list[Bar]] = field(default_factory=list[list[Bar]])

    @property
    def won(self) -> bool:
        return self.promoted or self.niche_insert

    def cost(self, replicates: int) -> float:
        return sum(self.seconds[:replicates])


@dataclass
class Hill:
    name: str
    policy: relay.Policy
    minimize: bool
    batches: list[Batch] = field(default_factory=list[Batch])
    counts: Counter[str] = field(default_factory=Counter[str])
    noise: list[float] = field(default_factory=list[float])


def _open(path: Path) -> closing[sqlite3.Connection]:
    return closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True))


def _events(path: Path) -> tuple[dict[str, tuple[Span, Json]], dict[str, float]]:
    """Measured screens and verdict times by attempt."""
    screens: dict[str, tuple[Span, Json]] = {}
    verdicts: dict[str, float] = {}
    checks: defaultdict[str, StreamCheck] = defaultdict(StreamCheck)
    with _open(path) as db:
        # One query, so that the check sees the same snapshot as the replay.
        for run_id, seq, kind, raw in db.execute(
            "SELECT run_id, seq, kind, event_json FROM events ORDER BY run_id, seq"
        ):
            event: Json = json.loads(raw)
            payload: Json = event["payload"]
            checks[run_id].add(seq, kind, payload)
            if kind not in ("metric.sample", "oracle.verdict"):
                continue
            seconds = event["ts_ms"] / 1000 if "ts_ms" in event else None
            if payload.get("event") == "witness.screen" and payload.get("metric") is not None:
                when = UNKNOWN if seconds is None else (seconds, seconds)
                screens[payload["attempt_id"]] = (when, payload)
            elif payload.get("event") == "oracle.verdict" and seconds is not None:
                verdicts[payload["attempt_id"]] = seconds
    for check in checks.values() or [StreamCheck()]:
        if fault := check.fault():
            raise ValueError(f"{path}: {fault}")
    if not all(check.tracked for check in checks.values()):
        print(f"warning: {path}: {UNTRACKED}", file=sys.stderr)
    return screens, verdicts


def _parse_receipt(raw: Json | str | bytes) -> VerificationReceipt | None:
    """The receipt, or None if malformed. Pydantic's ``ValidationError`` is a ``ValueError``.

    The model defaults a missing evidence level, but a recorded receipt always states one.
    """
    try:
        parsed = VerificationReceipt.model_validate_json(
            json.dumps(raw) if isinstance(raw, dict) else raw
        )
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if "evidence_level" in parsed.model_fields_set else None


def _meets(
    receipt: Json | VerificationReceipt,
    floor: EvidenceLevel,
    trusted_pubkeys: TrustedPubkeys | None = None,
) -> bool:
    """Whether a receipt reaches ``floor`` and its evidence is supported, whatever the floor.

    A malformed receipt does not.
    """
    parsed = receipt if isinstance(receipt, VerificationReceipt) else _parse_receipt(receipt)
    return (
        parsed is not None
        and parsed.evidence_level >= floor
        and receipt_evidence_supported(parsed, trusted_pubkeys=trusted_pubkeys)
    )


def _possible(states: Sequence[State], when: Span) -> Sequence[State]:
    """States that may have been current at some time in ``when``."""
    first = max(i for i, s in enumerate(states) if i == 0 or s.when[1] <= when[0])
    last = max(i for i, s in enumerate(states) if i == 0 or s.when[0] <= when[1])
    return states[first : max(first, last) + 1]


def _quorum_starts(
    candidate: relay.SeedCandidate,
    first: float,
    states: Sequence[State],
    policy: relay.Policy,
    minimize: bool,
) -> list[bool]:
    """Whether the first replicate earns the rest of the quorum, per possible state."""
    single = relay.Policy(policy.min_delta, policy.noise_floor_ratio)
    return [
        candidate.patch_diff not in state.niche_seen
        and any(
            relay.quorum_reachable(
                candidate, [first], reference, single, minimize=minimize, allow_equal=allow_equal
            )
            for reference, allow_equal in state.bars(candidate.patch_diff)
        )
        for state in states
    ]


def _stop_range(
    candidate: relay.SeedCandidate,
    batch: Batch,
    times: Sequence[Span],
    states: Sequence[State],
    policy: relay.Policy,
    minimize: bool,
) -> tuple[int, int]:
    total = len(batch.seconds)
    fewest = total
    for k in range(2, min(len(batch.values) + 1, total, policy.quorum)):
        lost = [
            relay.quorum_lost(
                candidate,
                batch.values[:k],
                state.bars(candidate.patch_diff),
                policy,
                minimize=minimize,
            )
            for state in _possible(states, times[k - 1])
        ]
        if any(lost):
            fewest = min(fewest, k)
        if all(lost):
            return fewest, k
    return fewest, total


def load(run: Path, trusted_pubkeys: TrustedPubkeys | None = None) -> Hill:
    screens, verdicts = _events(run / "telemetry.sqlite")
    with _open(run / "ledger" / "ledger.sqlite3") as db:
        # One snapshot for every query, so a batch published meanwhile is either fully
        # visible or not at all. Closing the connection ends the transaction.
        db.execute("BEGIN")
        stored = db.execute("SELECT body FROM niches").fetchall()
        if len(stored) != 1:
            raise ValueError(f"{run}: expected one stored niche archive for policy and baseline")
        envelope: Json = json.loads(stored[0][0])
        attempts: dict[str, Attempt] = {}
        receipts: dict[str, VerificationReceipt | None] = {}
        for kind, key, body in db.execute(
            "SELECT kind, id, body FROM records WHERE kind IN ('attempts', 'receipts')"
        ):
            if kind == "attempts":
                attempts[key] = Attempt.model_validate_json(body)
            else:
                receipts[key] = _parse_receipt(body)
        ((raw_problem,),) = db.execute(
            "SELECT body FROM records WHERE kind='problems' AND id=?", (envelope["problem_id"],)
        ).fetchall()
        problem = ProblemSpec.model_validate_json(raw_problem)
        # Raises on a damaged or misplaced record, as the live reader does.
        stops = _checked_stops(db, problem)
        rows = db.execute("SELECT seq, attempt_id, receipt_ids, decision FROM batches ORDER BY seq")
        published: list[tuple[int, str, list[str], Json]] = [
            (seq, aid, json.loads(ids), json.loads(decision)) for seq, aid, ids, decision in rows
        ]
    final = NicheArchive.from_dict(envelope["archive"])
    archive = NicheArchive(final.direction, final.baseline_metric, final.config)
    floor = EvidenceLevel[str(envelope["evidence_floor"]).upper()]
    policy = relay.Policy(
        final.config.min_delta, final.config.noise_floor_ratio, envelope["min_replicates"]
    )
    minimize = final.direction == "minimize"
    hill = Hill(run.name, policy, minimize)
    patches = [a.patch_diff for a in attempts.values()]
    hill.counts.update(
        attempts=len(patches),
        exact_repeats=len(patches) - len(set(patches)),
        normalized_repeats=len(patches) - len({normalized_patch(p) for p in patches}),
        # An escalated screen without a batch was cancelled or failed. Its cost is unknown.
        escalated_without_batch=len(
            {aid for aid, (_, p) in screens.items() if p.get("escalated")}
            - {aid for _, aid, _, _ in published}
        ),
    )
    latest = [math.inf] * (len(published) + 1)
    for i in range(len(published) - 1, -1, -1):
        latest[i] = min(latest[i + 1], verdicts.get(published[i][1], math.inf))
    states = [
        State((-math.inf, -math.inf), final.baseline_metric, archive, frozenset(), frozenset())
    ]
    clock = -math.inf
    for i, (seq, aid, ids, decision) in enumerate(published):
        if not ids:
            hill.counts["empty_batches"] += 1
            continue
        rows_read = [(rid, receipts[rid]) for rid in ids]
        readable = [(rid, r) for rid, r in rows_read if r is not None]
        hill.counts["malformed_receipts"] += len(ids) - len(readable)
        if not readable:
            continue
        samples = [r for _, r in readable]
        ends = [r.verified_at.timestamp() for r in samples]
        clock = max(clock, *ends)
        committed = (clock, max(clock, latest[i]))
        # A repeated receipt keeps the time of its first observation.
        times = [
            (end, committed[1] if ids.count(rid) > 1 else end)
            for (rid, _), end in zip(readable, ends, strict=True)
        ]
        hill.counts["unmeasured_hostile_receipts"] += sum(
            r.evidence_level >= EvidenceLevel.VERIFIED_ORACLE for r in samples
        )
        attempt = attempts[aid]
        patch = attempt.patch_diff
        values: list[float] = []
        # Every row, so that a malformed one ends the quorum instead of shrinking it.
        for _, r in rows_read:
            if not (
                r is not None
                and r.verdict is Verdict.PASS
                and r.security_acceptance
                and r.attempt_id == attempt.attempt_id == aid
                and r.problem_id
                == attempt.problem_id
                == problem.problem_id
                == envelope["problem_id"]
                and problem.base_sha == envelope["base_sha"]
                and receipt_binding_matches(r, problem, attempt)
                and _meets(r, floor, trusted_pubkeys)
                and r.metric_value is not None
                and r.environment_digest == samples[0].environment_digest
            ):
                break
            values.append(r.metric_value)
        batch = Batch(aid, [r.duration_seconds for r in samples], values)
        batch.base = len(samples)
        batch.stop = (len(samples), len(samples))
        hill.batches.append(batch)
        if aid in screens:
            when, payload = screens[aid]
            batch.screen = float(payload["metric"])
            reference: float | None = payload["reference"]
            for state in _possible(states, when):
                niche = state.niche(patch)
                if niche and payload.get("niche_reference") is not None:
                    allow_equal = payload.get("niche_allow_equal", niche[0][1])
                    niche = [(payload["niche_reference"], allow_equal)]
                batch.screen_bars.append([(reference, False), *niche])
            if values and reference:
                hill.noise.append((values[0] - batch.screen) / abs(reference))
            elif values:
                hill.counts["noise_pairs_without_reference"] += 1
        if not values:
            continue
        # A failed replicate ends the quorum, but the ones before it could still stop it.
        candidate = relay.SeedCandidate(
            aid,
            envelope["problem_id"],
            envelope["base_sha"],
            patch,
            relay.witnessed_median(values, minimize=minimize),
            True,
            True,
            min(int(r.evidence_level) for r in samples),
            len(values),
        )
        now = states[-1]
        measured = len(values) == len(ids)
        starts = _quorum_starts(candidate, values[0], _possible(states, times[0]), policy, minimize)
        fewest, most = _stop_range(candidate, batch, times, states, policy, minimize)
        if not any(starts):
            batch.base = fewest = most = 1
        elif not all(starts):
            # In some orders there was no quorum to stop, so nothing is certainly saved.
            hill.counts["ambiguous_quorum_starts"] += len(samples) > 1
            most = len(samples)
        batch.stop = (fewest, most)
        batch.promoted = (
            measured and patch not in now.seen and policy.accepts(candidate, now.score, minimize)
        )
        if "promoted" in decision and decision["promoted"] != batch.promoted:
            hill.counts["replay_mismatches"] += 1
        if not measured:
            continue
        stopped = len(values) < policy.quorum
        if stopped:
            # Like the live reader, only judge by a stop while the patch has a try left.
            if seq not in stops or patch in now.niche_seen:
                continue
            if not _stop_judges(
                stops[seq],
                candidate,
                values,
                policy,
                floor,
                baseline=final.baseline_metric,
                score=now.score,
                frontier_judged=patch in now.seen,
                minimize=minimize,
            ):
                hill.counts["stops_under_other_rules"] += 1
                continue
            hill.counts["recorded_stops"] += 1
            hill.counts["recorded_replicates_saved"] += policy.quorum - len(values)
        # The archive names every attempt it ever accepted. Some runs had it turned off, so
        # inserting everything that qualifies would invent niches that never existed.
        if len(values) >= policy.quorum and aid in final.seen_attempt_ids:
            descriptor = describe_unified_diff(patch, axis=final.config.axis)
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
            batch.niche_insert = result.accepted
        score = candidate.metric if batch.promoted else now.score
        niche_seen = now.niche_seen
        if stopped or settles_niche(attempt.metadata):
            niche_seen |= {patch}
        states.append(State(committed, score, archive, now.seen | {patch}, niche_seen))
    if {e.attempt_id for e in archive.entries.values()} != {
        e.attempt_id for e in final.entries.values()
    }:
        hill.counts["niche_archive_mismatch"] += 1
    return hill


def _escalates(hill: Hill, batch: Batch, bars: Sequence[Bar], allowance: float | None) -> bool:
    assert batch.screen is not None
    for reference, allow_equal in bars:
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
    def wins(rows: Sequence[Batch]) -> Json:
        return {
            "promotions": [b.attempt_id for b in rows if b.promoted],
            "niche_inserts": [b.attempt_id for b in rows if b.niche_insert],
        }

    screened = [b for b in hill.batches if b.screen is not None]
    # Whether the plain screen lets each row through, per possible niche state.
    plain = {
        id(b): [_escalates(hill, b, bars, None) for bars in b.screen_bars] or [True]
        for b in hill.batches
    }
    excluded = [b for b in hill.batches if not any(plain[id(b)])]
    kept = [b for b in hill.batches if any(plain[id(b)])]
    total = sum(sum(b.seconds) for b in hill.batches)
    unearned = [b for b in kept if b.base < len(b.seconds)]
    out: Json = {
        "hill": hill.name,
        "batches": len(hill.batches),
        "measured": sum(bool(b.values) for b in hill.batches),
        "full_quorums": sum(len(b.values) >= hill.policy.quorum for b in hill.batches),
        "promotions": sum(b.promoted for b in hill.batches),
        "niche_inserts": sum(b.niche_insert for b in hill.batches),
        "screened_and_verified": len(screened),
        "screened_promotions": sum(b.promoted for b in screened),
        **{
            key: hill.counts[key]
            for key in (
                "attempts",
                "exact_repeats",
                "normalized_repeats",
                "replay_mismatches",
                "niche_archive_mismatch",
                "empty_batches",
                "malformed_receipts",
                "escalated_without_batch",
                "ambiguous_quorum_starts",
                "unmeasured_hostile_receipts",
                "noise_pairs_without_reference",
                "recorded_stops",
                "recorded_replicates_saved",
                "stops_under_other_rules",
            )
        },
        "screen_to_verify_sd_over_reference": (
            statistics.stdev(hill.noise) if len(hill.noise) > 1 else None
        ),
        "verify_vm_s": round(total),
        "baseline_exclusions": {
            "batches": len(excluded),
            "vm_s": round(sum(sum(b.seconds) for b in excluded)),
            **wins(excluded),
            # Quorums whose first replicate does not earn the rest under this policy.
            "unearned_replicates": sum(len(b.seconds) - b.base for b in unearned),
            "unearned_vm_s": round(sum(sum(b.seconds) - b.cost(b.base) for b in unearned)),
            "unearned_wins": wins(unearned),
        },
        "baseline_vm_s": round(sum(b.cost(b.base) for b in kept)),
        "futility": {
            "replicates_saved": [
                sum(b.base - b.stop[1] for b in kept),
                sum(b.base - b.stop[0] for b in kept),
            ],
            "vm_s_saved": [
                round(sum(b.cost(b.base) - b.cost(b.stop[1]) for b in kept)),
                round(sum(b.cost(b.base) - b.cost(b.stop[0]) for b in kept)),
            ],
            "lost": wins([b for b in kept if b.stop[0] < b.base]),
        },
        "screen": [],
    }
    for allowance in allowances:
        cut: list[tuple[Batch, bool]] = []
        for b in screened:
            missed = [
                passes and not _escalates(hill, b, bars, allowance)
                for passes, bars in zip(plain[id(b)], b.screen_bars, strict=True)
            ]
            if any(missed):
                cut.append((b, all(missed)))
        out["screen"].append(
            {
                "allowance": allowance,
                "verifies_avoided": [sum(certain for _, certain in cut), len(cut)],
                # Counted after the futility stop, so the two savings add up.
                "vm_s_saved": [
                    round(sum(b.cost(b.stop[0]) for b, certain in cut if certain)),
                    round(sum(b.cost(b.stop[1]) for b, _ in cut)),
                ],
                "lost": wins([b for b, _ in cut]),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--allowance", action="append", type=float, default=[])
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        metavar="HEX",
        help="trusted Witness key, repeatable; without one, any valid signature counts",
    )
    args = parser.parse_args()
    reports = [report(load(run, args.witness_pubkey), args.allowance) for run in args.runs]
    print(json.dumps(reports, indent=1))
    totals: Counter[str] = Counter()
    for item in reports:
        for key in (
            "batches",
            "full_quorums",
            "promotions",
            "screened_and_verified",
            "screened_promotions",
            "verify_vm_s",
            "baseline_vm_s",
        ):
            totals[key] += item[key]
    print("sample: " + ", ".join(f"{n} {key}" for key, n in totals.items()))


if __name__ == "__main__":
    main()
