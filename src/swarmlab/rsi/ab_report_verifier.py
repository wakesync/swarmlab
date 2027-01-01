"""Audit closed Phase 1 directories. By default scores are unverified telemetry.

With independent baseline and receipt pins and Witness keys, also validate each arm's private
receipts.jsonl before upgrading a telemetry outcome. This does not authenticate
experimental provenance. Without pins, if records agree and the tests below pass, telemetry_outcome says
UNVERIFIED_WIN or UNVERIFIED_TIE. In this text a win or TIE means only that outcome.
Receipt mode fails closed unless promotions follow leg completion order with
strict improvement over the running incumbent (min_delta=0).
A leg without a recorded evidence level or acceptance has no score.

The external runner and write_report are not in this repository. The compact
schema uses stop_reason=verified; FleetRunner instead joins submitted legs to
oracle.verdict by attempt_id and scores the verified candidate median. An
optional ledger.jsonl contains exported event envelopes or just timestamped
leg events (kind defaults to leg.completed). If both exist their legs must agree.
Only an explicit witness_policy (identifier or object), base_sha, baseline_metric,
per_run_budget_usd and max_turns in status, meta or event payloads can fill gaps
in ordinary fleet artifacts. problem_digest and evidence_floor are cross-checks,
not substitutes. Unrecorded required conditions preclude inference.

Evidence contract for a win:
* Completion order, costs, stop reasons, metrics and promotions must agree
  with summary.legs or a complete report curve. Submitted Fleet attempts also
  need preceding oracle verdicts (attempt, median, promotion and replicate
  count). IDs bind run/status/events and attempts/legs when available. The
  leg count must agree with episodes_finished and the configured target,
  except for exhausted runs. Compare lifecycle summaries, budget, frontiers,
  board activity, router deltas, report claims and duplicate exports where
  present. Only promoted scores move the incumbent or hit the target.
  Summary best, promoted count and total cost must agree. Rates, failure
  counts, areas and tests are computed, not read. A verified run without a
  promotion retains the baseline only in telemetry mode. Early budget stops need the finished count,
  leg spend and budget spend at cap. Caps, totals and cumulative report costs
  allow 1e-7 USD float error; curve costs may round to four decimals (0.00005)
  only with independent exact per-leg spend in status. Area ends at the cap.
  Model turn costs may not exceed booked leg spend, in total or per leg when
  rollout IDs or declared serial order attribute them.
  FleetRunner books each leg as its completed model turns plus referee spend.
  A win or TIE therefore needs recorded turn costs and referee charges to
  explain every leg within 1e-7 USD. Every referee event must state how many
  judge calls it made and what they cost. Its rollout_id is its leg_id, and its
  turn N follows llm.turn N-1 of that leg, before the leg completes.
  judge_calls is the integer 0 or 1. One call has a positive cost_usd with
  cost_source provider or pricing, or a zero cost with free or not_billed. No
  call has a zero cost with no_call. gate2_stop and gate2_continue need one call,
  gate1_stop none; gate2_fallback and referee.error allow either. Other gates
  emit no event. Any other event withholds both verdicts and explains no spend,
  even if the leg balances. cost_source unknown always withholds both verdicts:
  one call without a cost_usd, or neither judge_calls nor cost_usd when a custom
  hook cannot state one call count. A judge call that succeeds after an
  unresolved timed-out attempt is one call of unknown cost.
  Compatibility: a referee event without cost_source has an unknown cost,
  whatever its gate, judge_calls or cost_usd, even if the leg balances and the
  referee looks free. Older recordings with referee events therefore keep their
  descriptive statistics but cannot certify. Recordings without referee events
  are unaffected by this rule. A pricing cost is derived from tokens and is not a
  confirmed invoice. Raw and metric.sample copies of one event, keyed by run,
  rollout and turn, are each validated and count once. Copies that differ are
  refused. judge_calls and turn must be JSON integers in both telemetry.sqlite
  and ledger.jsonl: a decimal such as 1.0 in either file withholds both verdicts
  as if both files held it. A metric.sample whose name starts with
  referee_verdict, or is referee_error, is a referee event even if its
  payload.event is missing or unrelated. If the event label or metric name is
  missing or they disagree, or the name disagrees with the action, the event
  withholds both verdicts and explains no spend. Every leg needs metered spend, except
  trailing no_patch legs that made no call while rollout IDs attribute turns
  to all earlier legs. These cannot shift a promotion.
* A win or TIE needs both served_model and provider_model from the sanitized
  completion on every llm.turn, including escalation. Both must exactly name
  the same model across the study, without alias or suffix normalization.
  A routing alias such as tier:x or openai:tier:x names no model, even if both
  fields match.
  Attribute by rollout_id to leg_id, or by event order for
  explicitly serial compact streams without rollout IDs. Require coverage of
  every paid leg. Turn numbers, if present, start at 0 for each leg.
  A turn or referee payload naming a run_id other than its enclosing run is refused.
  So is a payload.event that contradicts a counted event kind. A leg_id on a turn or
  referee event must name the leg that order or rollout_id assigns it to.
  Failed verification or conflicting provenance in any event, status,
  summary or meta withholds either verdict. The rights label
  closed_frontier_quarantined alone neither proves nor
  contradicts identity. This rights label stays unchanged; checking identity
  gives no permission for training, export or reuse.
  Every llm.turn needs cost_source provider or pricing. When billing is
  ambiguous, for example after a timeout, BudgetMeter books the whole
  reservation as spent. That amount balances the leg but is not a known cost.
  A turn labelled held, or any charge with an absent or unknown source, withholds
  both verdicts.
  Writer trust limit: a writer that derives a cost from BudgetMeter.spent_usd
  and labels a held reservation provider or pricing cannot be detected here,
  because the leg books the same amount. Writers must take the cost and source
  from the completion usage, or write unknown without a cost.
  Trust completeness: calls that were neither emitted nor booked on a leg
  cannot be checked, nor can the model behind a referee charge that names none.
  Writer: FleetRunner writes both names on llm.turn only if the reply names one
  identical model without doubt. They stay absent if a name is missing, a
  placeholder or a tier, if the names differ, or if the reply is disputed. A
  failed model check is written as provider_model_verified false. Its referee
  events always carry cost_source. If that is unknown, cost_usd is absent, and
  judge_calls too if the calls cannot be counted. Such recordings, and older
  ones without these fields, cannot support a win or TIE.
  Requested names and run or leg declarations never supply turn evidence.
* Trusted, not authenticated: arm assignment, block independence, completeness,
  clock, IDs and accurate recording of event order; caller direction and
  single-source matching declarations
  (problem, base, baseline, budgets, turns, episode target, Witness policy,
  problem digest, served model set, evidence floor, required replicates,
  same-node and futility settings, Witness concurrency). Compare recorded
  copies. Trust compact verification labels, oracle verdicts, security and
  evidence levels, infrastructure/error/timeout and Witness queue signals,
  stop reasons, board counters, concurrency and held charges when not mirrored.
  Absolute event duplicates are refused; identical relative leg histories
  across all arms quarantine possible copies if any arm has multiple legs.
  Shifted copies of one-leg blocks are not detected.
  Router counters and lifecycle times are descriptive, not the cost axis, but
  missing or frozen router spend precludes a win.
  No consistency check proves authorship or detects all coordinated rewrites.

One independent block per directory, 1..24 blocks. Sign flips assume paired
differences symmetric about zero under the null. With skewed differences a
win does not establish a better population mean. Primary endpoint: exact
normalized area under the incumbent vs cumulative leg dollars, starting at the
baseline and holding to max_budget_usd. Scores, inclusive target and declared
caps are exact input decimals; cost reconciliation slack is not score slack.
Moving a cumulative promotion cost by at most COST_EPS moves normalized area
by at most COST_EPS times the absolute incumbent jump divided by cap. Jumps
are monotone, so their magnitudes telescope to abs(best - baseline). Add the
two radii for a comparison. Overlapping closed intervals tie, including in U.
Ties contribute zero to the win and loss counts. Sign flips use the lower
endpoint of every difference, even a tie: replacing a small loss with zero
could reduce p. A flip of a subset reaches the observed sum iff that subset sums
to <= 0, so lowering differences conservatively includes borderline subsets.
One-sided paired sign flips on the sum,
Bonferroni 1/40 each against A and B. Require better mean final scores
too. Exact tied-rank Mann-Whitney tails are descriptive only (ignore pairing).
At least six blocks even for TIE (overlapping areas and equal final scores
in every block with comparable model evidence). A TIE does not show that the
arms are equivalent.
Other clean results are inconclusive. Target defaults to baseline, inclusive.
"""

import hashlib
import itertools
import json
import math
import os
import re
import secrets
import sqlite3
import stat
from bisect import bisect_left
from collections import Counter
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Never, cast

from swarmlab.contracts import (
    EvidenceLevel,
    Verdict,
    VerificationReceipt,
    receipt_id_matches_content,
)
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.invariants import TrustedPubkeys
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.contracts.open_weight import is_closed_model
from swarmlab.contracts.telemetry_stream import UNTRACKED, StreamCheck
from swarmlab.rsi import _bounded
from swarmlab.rsi.controlled_ab import MAX_BYTES, Row, canonical, sign_test

ARMS = ("arm_a_strong_solo", "arm_b_uncoordinated_parallel", "arm_c_coordinated_swarm")
REQUIRED = (
    "problem_id",
    "base_sha",
    "baseline_metric",
    "episodes_target",
    "per_run_budget_usd",
    "max_budget_usd",
    "max_turns",
    "witness_policy",
)
EXTRA = (
    "problem_digest",
    "evidence_floor",
    "min_witness_replicates",
    "allow_same_node_witness",
    "witness_futility_stop",
    "witness_concurrency",
    "direction",
    "served_model",
)
MODEL_CROSS_CHECKS = (
    "provider_model",
    "provider_model_verified",
    "rights_class",
    "served_models",
    "provider_models",
)
REFEREE = ("referee.verdict", "referee.error")
# Judge calls that each emitted gate allows. Other gates emit no event.
GATE_CALLS = {
    "gate1_stop": (0,),
    "gate2_stop": (1,),
    "gate2_continue": (1,),
    "gate2_fallback": (0, 1),
}
# Kinds this audit counts. The event store keeps each of these names, except
# referee events, which it writes as metric.sample with the name in payload.event.
COUNTED_KINDS = (
    "leg.completed",
    "llm.turn",
    "oracle.verdict",
    "frontier.update",
    "run.lifecycle",
    "board.post",
    "board.read",
    *REFEREE,
)
SCORE_EVIDENCE = "unverified_telemetry"
# Output names. Internally, and in a supplied report.json, the old names remain.
PUBLIC_NAMES = {
    "verified": "unverified_passes",
    "verified_pass_rate": "unverified_pass_rate",
    "best_verified_s": "best_unverified_s",
}
TELEMETRY_NOTE = (
    "All scores are unverified telemetry, whatever evidence level they state. This audit reads no receipts, so its verdict is never a verified win or tie. "
    "telemetry_outcome UNVERIFIED_WIN means unsigned records agree and both paired tests passed. A win or TIE below means only that outcome. "
    "No Witness signatures checked. Router deltas include other traffic; cost uses leg spend. "
)
COMMON_NOTE = (
    "Each delta is positive for improvement. C vs control divides the gain by C router dollars. "
    "Model identifiers are SHA-256 fingerprints, not names. Free-text verdict_detail is unchecked. "
    "A win or TIE requires both served_model and provider_model to name one identical model on every llm.turn (including escalation) and turns for every paid leg. "
    "Failed verification or conflicting provenance can withhold either verdict. "
    "The closed_frontier_quarantined rights label remains unchanged; identity checks give no permission for training, export or reuse. "
    "Recorded turn costs and priced referee events must explain each leg's booked spend within 1e-7 USD; unexplained_spend_usd reports the rest and withholds either verdict. "
    "A referee event without cost_source, as in older recordings, has an unknown cost and withholds either verdict even if totals balance; descriptive statistics remain. "
    "Each referee event must record judge_calls, cost_usd and cost_source consistent with its gate, before its leg completed; otherwise it withholds either verdict. Matching copies count once and differing copies are refused. A pricing cost is derived from tokens, not a confirmed invoice. "
    "Every llm.turn needs cost_source provider or pricing; held, unknown or absent sources withhold either verdict. Writer trust limit: a held timeout reservation mislabelled provider or pricing cannot be detected, because the leg books the same amount. "
    "Calls neither emitted nor booked on a leg are not checked. "
    "Writer: FleetRunner writes both model names on llm.turn only if the reply names one identical model without doubt, and judge_calls, cost_usd and cost_source on referee events as far as they are known; an unknown cost has cost_source unknown and no cost_usd. Recordings where these fields are absent or unknown, including older ones, cannot support a win or TIE. "
    "UNVERIFIED_TIE describes the observed scores and cost areas only; it does not show that the arms are equivalent. "
    "Fleet totals allow 1e-7 USD rounding error."
)
NOTE = TELEMETRY_NOTE + COMMON_NOTE
RULE = (
    "UNVERIFIED_WIN and UNVERIFIED_TIE both require clear, identical model evidence as described in scope. "
    "C needs a better mean best score and one-sided sign-flip p <= 1/40 on direction-adjusted cost AUPC against each control (Bonferroni 5%). "
    "Block independence is assumed, not verified. Paired differences must be symmetric about zero under the null. "
    "A win does not establish a better population mean under skew. "
    "Shifted copies of one-leg blocks are not detected. AUPC radius is 1e-7 USD times absolute improvement divided by cap. "
    "Overlapping areas tie. A tie counts as zero wins and zero losses, but the sign-flip test uses the lower endpoint of every difference, including ties. "
    "U tails ignore pairing and are descriptive. TIE requires identical best and overlapping areas in every block. Six blocks minimum. Missing conditions, Witness contention (including at least 1000 ms total queue time per run) or asymmetric errors quarantine comparisons."
)
MAX_ROWS = 50000
COST_EPS = Fraction(1, 10**7)


def _require(ok: object) -> None:
    if not ok:
        raise ValueError("invalid artifact")


def _row(value: Any) -> Row:
    _require(type(value) is dict)
    return value


def _list(value: Any) -> list[Row]:
    _require(type(value) is list and len(value) <= MAX_ROWS)
    return [_row(item) for item in value]


def _text(value: Any) -> str:
    _require(type(value) is str and len(value) <= 512 and value.strip())
    return value


def _count(value: Any) -> int:
    _require(type(value) is int and 0 <= value < 2**63)
    return value


def _number(value: Any) -> Fraction:
    _require(type(value) in (int, Fraction))
    return Fraction(value)


def _decimal(token: str) -> Fraction:
    _require(len(token) <= 64 and math.isfinite(float(token)))
    value = Decimal(token)
    _require(abs(int(value.as_tuple().exponent)) <= 100)
    return Fraction(value)


def _integer(token: str) -> int:
    _require(len(token) <= 20 and -(2**63) <= int(token) < 2**63)
    return int(token)


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    _require(len(dict(pairs)) == len(pairs))
    return dict(pairs)


def _reject(token: str) -> Never:
    raise ValueError("invalid constant")


def _parse(raw: bytes | str) -> Row:
    obj = _row(
        json.loads(
            raw.decode("utf8") if isinstance(raw, bytes) else raw,
            parse_int=_integer,
            parse_float=_decimal,
            parse_constant=_reject,
            object_pairs_hook=_unique,
        )
    )

    def bounded(node: Any, depth: int) -> None:
        _require(depth <= 64)
        if type(node) is list:
            for child in cast(list[Any], node):
                bounded(child, depth + 1)
        elif type(node) is dict:
            for child in _row(node).values():
                bounded(child, depth + 1)

    bounded(obj, 0)
    if "event_sha256" in obj:
        # Canonical event hashes use the writer's binary64 serialization.
        original: Row = json.loads(raw)
        _require(original.pop("event_sha256") == canonical_sha256(original))
    return obj


@contextmanager
def _directory(path: Path, *, create: bool = False) -> Generator[int]:
    _require(".." not in path.parts)
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[bool(path.anchor) :]:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(fd: int, name: str, limit: int = MAX_BYTES) -> bytes | None:
    _require(type(limit) is int and 0 <= limit <= MAX_BYTES * 4)
    try:
        leaf = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except FileNotFoundError:
        return None
    with _bounded.regular(leaf, "rb") as stream:
        info = os.fstat(leaf)
        _require(stat.S_ISREG(info.st_mode) and info.st_size <= limit)
        data = stream.read(limit + 1)
        _require(len(data) == info.st_size)
        return data


def _sqlite(raw: bytes, run: str) -> Iterator[Row]:
    # Never let SQLite reopen an input pathname. Use a private bounded snapshot
    # (including checkpointed WAL-mode headers), no sidecars, no views.
    _require(raw.startswith(b"SQLite format 3\0"))
    with NamedTemporaryFile(dir="/tmp") as snapshot:
        snapshot.write(raw)
        snapshot.flush()
        uri = Path(snapshot.name).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1024 * 1024)
            db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
            ticks = iter(range(5000))
            db.set_progress_handler(lambda: int(next(ticks, None) is None), 1000)
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=MEMORY")
            _require(
                db.execute(
                    "SELECT type FROM pragma_table_list WHERE name='events' AND schema='main'"
                ).fetchone()
                == ("table",)
            )
            columns = {r[1] for r in db.execute("PRAGMA table_xinfo(events)") if r[6] == 0}
            _require({"run_id", "seq", "event_json", "kind"} <= columns)
            full = "event_sha256" in columns
            extra = ",event_sha256,tick" if full else ""
            query = (
                "SELECT run_id,seq,kind,event_json" + extra + " FROM events ORDER BY seq LIMIT ?"
            )
            i = total = 0
            for i, (rid, seq, kind, line, *rest) in enumerate(
                db.execute(query, (MAX_ROWS + 1,)), 1
            ):
                _require(i <= MAX_ROWS and rid == run and _count(seq) == i and type(line) is str)
                total += len(line)
                _require(total <= MAX_BYTES * 4)
                event = _parse(line)
                if full:
                    _require(
                        event["event_sha256"] == rest[0]
                        and _count(event["tick"]) == rest[1]
                        and event["schema_version"] == 1
                    )
                for key, value in (("run_id", rid), ("seq", seq), ("kind", _text(kind))):
                    if not full:
                        event.setdefault(key, value)
                    _require(event[key] == value)
                yield event
            if full:
                _require(
                    db.execute("SELECT run_id,next_seq FROM runs LIMIT 2").fetchall()
                    == [(run, i + 1 if total else 1)]
                )


def _jsonl(raw: bytes) -> Iterator[Row]:
    _require(not raw or raw.endswith(b"\n"))
    _require(raw.count(b"\n") <= MAX_ROWS)
    for i, line in enumerate(raw.split(b"\n"), 1):
        if not line and i == raw.count(b"\n") + 1:
            break
        _require(i <= MAX_ROWS and len(line) <= 1024 * 1024)
        event = _parse(line)
        if "payload" not in event:
            event = dict(
                ts_ms=event.pop("ts_ms"),
                payload=event,
                **{k: event.pop(k) for k in ("kind", "seq", "run_id") if k in event},
            )
        event.setdefault("kind", "leg.completed")
        yield event


def _events(fd: int, run: str, context: Row, flags: set[str], untracked: set[str]) -> list[Row]:
    context["file"] = "telemetry.sqlite"
    for suffix in ("-wal", "-shm", "-journal"):
        _require(_read(fd, "telemetry.sqlite" + suffix, 0) is None)
    db = _read(fd, "telemetry.sqlite", MAX_BYTES * 4)
    context["file"] = "ledger.jsonl"
    ledger = _read(fd, "ledger.jsonl")
    streams: list[list[Row]] = []
    copies: dict[tuple[str, int], Row] = {}
    for kind_name, source in (
        ("telemetry.sqlite", _sqlite(db, run) if db is not None else None),
        ("ledger.jsonl", _jsonl(ledger) if ledger is not None else None),
    ):
        if source is None:
            continue
        context["file"] = kind_name
        rows: list[Row] = []
        check = StreamCheck()
        last = 0
        for i, e in enumerate(source, 1):
            _require(e.get("run_id", run) == run and _count(e.get("seq", i)) == i)
            kind = _text(e["kind"])
            ts = _count(e["ts_ms"])
            if ts < last:
                flags.add("clock_step_back")
            last = ts
            p = _row(e["payload"])
            check.add(e.get("seq"), kind, p)  # Every raw row, before any of them is left out.
            if not _consistent_label(kind, p):
                context["reason"] = "conflicting_event_kind"
                raise ValueError("payload names another event kind")
            if kind == "leg.completed":
                if "metric" not in p:
                    context["field"] = "metric"
                    raise ValueError("missing leg metric")
                _require(p.get("run_id", run) == run)
            referee = _referee_kind(kind, p)
            if (kind == "llm.turn" or referee is not None) and p.get("run_id", run) != run:
                context["reason"] = "conflicting_turn_run_id"
                raise ValueError("turn from another run")
            if referee is not None:
                # Raw and stored copies share one shape. Keep every copy for validation.
                event = _referee_event(referee, p)
                key = (p.get("rollout_id"), p.get("turn"))
                if (
                    type(key[0]) is str
                    and type(key[1]) is int
                    and not _same(copies.setdefault(cast(tuple[str, int], key), event), event)
                ):
                    context["reason"] = "conflicting_referee_copies"
                    raise ValueError("referee copies differ")
                bad_label = _mislabelled(kind, referee, p)
                rows.append(dict(event, ts_ms=ts, identity_only=True, bad_label=bad_label))
                continue
            if kind in (
                "leg.completed",
                "frontier.update",
                "oracle.verdict",
                "run.lifecycle",
                "board.post",
                "board.read",
                "metric.sample",
                "witness.admission",
                "llm.turn",
            ) or set(p).intersection(REQUIRED + EXTRA):
                rows.append(dict(kind=kind, ts_ms=ts, payload=p))
            elif set(p).intersection(MODEL_CROSS_CHECKS):
                identity = {k: p[k] for k in MODEL_CROSS_CHECKS if k in p}
                # Compare provenance across exports without introducing new
                # error or queue signals, or distinguishing otherwise copied runs.
                rows.append(dict(kind=kind, ts_ms=ts, payload=identity, identity_only=True))
        if not streams:  # The database decides if there is one.
            # A compact report has no start or finish and does not claim to be a whole recording.
            if check.lifecycle and check.fault():
                flags.add("incomplete_telemetry")
            if not check.tracked:
                untracked.add(run)
        streams.append(rows)
    if len(streams) == 2:
        expected = (
            streams[0]
            if any(e["kind"] != "leg.completed" for e in streams[1])
            else [e for e in streams[0] if e["kind"] == "leg.completed"]
        )
        if not _same(expected, streams[1]):
            context["reason"] = "conflicting_event_copies"
            raise ValueError("conflicting exports")
        _keep_invalid_integers(expected, streams[1])
    return streams[0] if streams else []


def _keep_invalid_integers(kept: list[Row], dropped: list[Row]) -> None:
    """Carry non-integer referee counts from an equal export into the one that is kept.

    _same compares numbers by value, so 1 and 1.0 match. Later checks then see the
    invalid type whichever file held it, and still count the event once.
    """
    for event, copy in zip(kept, dropped, strict=True):
        if _is_referee(event["kind"], event["payload"]):
            for field in ("judge_calls", "turn"):
                if field in copy["payload"] and type(copy["payload"][field]) is not int:
                    event["payload"][field] = copy["payload"][field]


def _same(a: Any, b: Any) -> bool:
    if type(b) in (int, Fraction):
        return type(a) in (int, Fraction) and a == b
    if type(a) is not type(b):
        return False
    if type(b) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in _row(b))
    if type(b) is list:
        return len(a) == len(cast(list[Any], b)) and all(
            _same(x, y) for x, y in zip(cast(list[Any], a), cast(list[Any], b), strict=True)
        )
    return a == b


def _ambiguous_model(p: Row, models: set[str]) -> bool:
    """Mirror the router's bounded identifiers and quarantine, never resolve aliases."""
    served = p.get("served_model")
    provider = p.get("provider_model")
    if served is not None and (
        not re.fullmatch(r"[A-Za-z0-9_./:@+-]{1,256}", served)
        or served.lower() in ("unknown", "null", "none", "n/a")
        or served.lower().startswith("sk-")
        # A routing alias, with or without provider prefixes, can serve any model.
        or re.search(r"(?:^|[:/@+])tier:", served.lower())
    ):
        return True
    if "provider_model" in p and (
        not isinstance(provider, str)
        or provider not in models
        or (served is not None and provider != served)
    ):
        return True
    if (
        "rights_class" in p
        and p["rights_class"] != "closed_frontier_quarantined"
        and (
            p["rights_class"] != "open_weight_oss"
            or not served
            or provider != served
            or is_closed_model(served)
        )
    ):
        return True
    # Fleet leg aggregates can list several models even when only the last
    # identity was copied into the singular fields.
    return (
        p.get("provider_model_verified", True) is not True
        or p.get("served_models", served) != served
        or p.get("provider_models", provider) != provider
    )


def _referee_kind(kind: str, p: Row) -> str | None:
    """Name the referee event in a raw record or in the metric sample stored for it.

    Like the trace harvester, accept the metric name when payload.event is missing
    or names something else.
    """
    if kind != "metric.sample":
        return kind if kind in REFEREE else None
    if p.get("event") in REFEREE:
        return _text(p["event"])
    name = p.get("name")
    if type(name) is not str:
        return None
    if name.startswith("referee_verdict"):
        return "referee.verdict"
    return "referee.error" if name == "referee_error" else None


def _is_referee(kind: str, p: Row) -> bool:
    return _referee_kind(kind, p) is not None


def _mislabelled(kind: str, referee: str, p: Row) -> bool:
    """Report a referee record whose event or metric name is not what the store writes."""
    if p.get("event", kind) != referee:
        return True
    if kind != "metric.sample" and "name" not in p:
        return False
    names = ("referee_error",)
    if referee == "referee.verdict":
        names = ("referee_verdict", f"referee_verdict:{p.get('action')}")
    return p.get("name") not in names


def _consistent_label(kind: str, p: Row) -> bool:
    """Refuse a counted event whose kind and payload.event name different things."""
    label = p.get("event", kind)
    return (
        label == kind
        or (kind == "metric.sample" and label in REFEREE)
        or (kind not in COUNTED_KINDS and label not in COUNTED_KINDS)
    )


def _referee_event(referee: str, p: Row) -> Row:
    """Undo the fields that the event store adds, so that copies can be compared."""
    added = {"event", "run_id", "value"}
    if _same(p.get("step"), p.get("turn")):
        added.add("step")
    if str(p.get("name")).startswith("referee_"):
        added.add("name")
    return dict(
        kind=referee,
        payload={k: v for k, v in p.items() if k not in added},
    )


def _referee_charge(kind: str, p: Row) -> tuple[Fraction, str | None]:
    """Return what a referee event booked and why it cannot support a verdict, if so."""
    invalid = Fraction(), "invalid_referee_evidence"
    cost, calls = p.get("cost_usd"), p.get("judge_calls")
    if cost is not None:
        _require(_number(cost) >= 0)
    source = p.get("cost_source")
    if "cost_source" not in p:
        # Recordings made before this field cannot show that a referee was free.
        return Fraction(), "unpriced_referee_spend"
    if source == "unknown" and cost is None and calls is None:
        # A custom hook may use its own gate and make several calls, or not know how many.
        return Fraction(), "unpriced_referee_spend"
    if kind == "referee.error":
        allowed = (0, 1) if "gate" not in p else ()
    else:
        gate, action, stop = p.get("gate"), p.get("action"), p.get("stop")
        allowed = GATE_CALLS.get(gate, ()) if type(gate) is str else ()
        stops = gate in ("gate1_stop", "gate2_stop")
        actions = ("stop_plateau", "stop_regressed") if stops else ("continue",)
        if stop is not stops or action not in actions:
            return invalid
    if not allowed or "step" in p:
        return invalid
    if type(calls) is not int or calls not in allowed:
        return invalid
    if cost is None:
        # For example an HTTP error, a success after a timed-out attempt, or a
        # positive cost reported on a free route.
        return (Fraction(), "unpriced_referee_spend") if calls and source == "unknown" else invalid
    if not calls:
        sources = ("no_call",) if not cost else ()
    else:
        sources = ("provider", "pricing") if cost else ("free", "not_billed")
    return (_number(cost), None) if source in sources else invalid


def _serial_turns(events: list[Row], status: Row) -> bool:
    """Only a declared serial stream without rollout IDs can attribute turns by order."""
    return _same(status.get("concurrency"), 1) and all(
        "rollout_id" not in e["payload"]
        for e in events
        if e["kind"] == "llm.turn" or _is_referee(e["kind"], e["payload"])
    )


def _leg_keys(events: list[Row], serial: bool) -> Iterator[tuple[Row, Any]]:
    """Pair each turn, referee event and completed leg with a key shared within a leg.

    Serial calls belong to the next completion, so the key is that leg's position.
    """
    position = 0
    for event in events:
        if event["kind"] == "llm.turn" or _is_referee(event["kind"], event["payload"]):
            yield event, position if serial else event["payload"].get("rollout_id")
        elif event["kind"] == "leg.completed":
            yield event, position if serial else event["payload"].get("leg_id")
            position += 1


def _model_issues(
    events: list[Row], serial: bool, sources: list[Row], models: set[str]
) -> list[str]:
    """Cross-check declarations, but count only actual turn payloads as evidence."""
    issues: set[str] = set()
    if any(_ambiguous_model(p, models) for p in sources):
        issues.add("ambiguous_model_provenance")
    if len(models) > 1:
        issues.add("mixed_served_models")

    turns = [e["payload"] for e in events if e["kind"] == "llm.turn"]
    recorded = sum(p.get("served_model") is not None for p in turns)
    if not recorded:
        issues.add("missing_served_model")
    elif recorded < len(turns):
        issues.add("partial_served_model")
    # A provider declaration elsewhere cannot complete a one-sided turn.
    if any(p.get("served_model") is not None and p.get("provider_model") is None for p in turns):
        issues.add("missing_provider_model")
    pending: Counter[Any] = Counter()
    for event, key in _leg_keys(events, serial):
        p = event["payload"]
        if event["kind"] == "llm.turn":
            if key is None:
                issues.add("ambiguous_turn_assignment")
            if any(k in p and not _same(p[k], pending[key]) for k in ("turn", "turn_index")):
                issues.add("incomplete_turn_sequence")
            pending[key] += 1
        elif event["kind"] == "leg.completed" and not pending.pop(key, 0) and p["spent_usd"] > 0:
            issues.add("missing_leg_turns")
    if pending:
        issues.add("ambiguous_turn_assignment")
    return sorted(issues)


def _conditions(status: Row, meta: Row, events: list[Row], context: Row | None = None) -> Row:
    fields: Row = {}
    # FleetRunner omits the default floor on direct runs without a board.
    if "problem_digest" in status and "evidence_floor" not in status:
        status = dict(status, evidence_floor="limited")
    models: set[str] = set()
    budget = _row(status.get("budget", {}))
    sources = [status, meta, _row(status["summary"]), *(_row(e["payload"]) for e in events)]
    if "cap_usd" in budget:
        sources.append(dict(max_budget_usd=budget["cap_usd"]))
    if "board" in status:
        sources.append(_row(status["board"]))
    best = _row(status["summary"].get("best", {}))
    if best:
        _require(len(best) == 1)
        sources.append(dict(problem_id=next(iter(best))))
    for source in sources:
        if "problems" in source:
            _require("problem_id" not in source or source["problems"] == [source["problem_id"]])
            _require(type(source["problems"]) is list and len(source["problems"]) == 1)
            source = dict(source, problem_id=source["problems"][0])
        for k in REQUIRED + EXTRA:
            v = source.get(k)
            if v is None:
                continue
            if k == "served_model":
                try:
                    models.add(_text(v))
                except ValueError:
                    if context is not None:
                        context["reason"] = "invalid_served_model"
                    raise
                continue
            if k in (
                "episodes_target",
                "max_turns",
                "min_witness_replicates",
                "witness_concurrency",
            ):
                _require(_count(v) > 0)
            elif k in ("per_run_budget_usd", "max_budget_usd"):
                _require(_number(v) > 0)
            elif k == "baseline_metric":
                _number(v)
            elif k in ("allow_same_node_witness", "witness_futility_stop"):
                _require(type(v) is bool)
            elif k == "witness_policy" and type(v) is dict:
                _require(bool(_row(v)))
            else:
                _text(v)
            if k == "base_sha":
                _require(re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", _text(v)))
            if k == "problem_digest":
                _require(re.fullmatch("[a-f0-9]{64}", _text(v)))
            _require(_same(fields.setdefault(k, v), v))
    serial = fields["serial_turns"] = _serial_turns(events, status)
    fields["model_issues"] = _model_issues(events, serial, sources, models)
    if models:
        fields["served_model"] = sorted(hashlib.sha256(m.encode()).hexdigest() for m in models)
    return fields


def _signals(row: Row, flags: set[str]) -> None:
    if (
        any(
            row.get(k)
            for k in (
                "witness_contention",
                "witness_admission_timeouts",
                "witness_429_retries",
                "retries_429",
                "orphan_waits",
                "discarded_primary_runs",
                "pending_verifies",
                "waiting_producers",
                "missing_witness_hosts",
                "same_host_witness_fallback",
            )
        )
        or row.get("name") in ("witness_admission_timeout", "witness_contention")
        or row.get("outcome") in ("timeout", "error")
        or _number(row.get("queue_wait_ms", 0)) >= 1000
    ):
        flags.add("witness_contention")
    if row.get("infra_error") or row.get("scan_timeouts") or row.get("infrastructure_error"):
        flags.add("infrastructure")
    if "witness_admission" in row:
        admission = _row(row["witness_admission"])
        if admission.get("timeouts"):
            flags.add("witness_contention")
        _signals(admission, flags)


def _score(leg: Row, oracle: Row | None, flags: set[str]) -> tuple[str, Fraction | None]:
    reason = _text(leg["stop_reason"])
    metric = leg["metric"]
    promoted = leg["promoted"]
    _require(type(promoted) is bool and leg.get("improved", promoted) is promoted)
    if metric is not None:
        _number(metric)
    if oracle is not None:
        verdict = _text(oracle["verdict"])
        _require(oracle["promoted"] is promoted and _same(metric, oracle["median"]))
        _require(_count(leg["replicates"]) == _count(oracle["replicates"]))
        if verdict == "pass":
            _require(oracle["replicates"] > 0)
            if oracle["replicates"] == 1 and metric is not None:
                _require(_same(metric, oracle["metric_value"]))
        _require(
            _same(
                leg["leg_best"],
                metric
                if metric is not None
                else oracle["metric_value"]
                if verdict == "pass"
                else None,
            )
        )
        if verdict == "pass" and metric is not None:
            if oracle["security_acceptance"] is True and _count(oracle["evidence_level"]) == 4:
                return verdict, _number(metric)
            flags.add("insufficient_oracle_evidence")
        else:
            _require(not promoted and metric is None)
        return verdict, None
    if leg.get("attempt_id") is not None or reason == "submitted":
        flags.add("missing_oracle")
    elif reason == "verified":
        _require(leg.get("verified", True) is True)
        if (
            leg.get("security_acceptance") is not True
            or "evidence_level" not in leg
            or _count(leg["evidence_level"]) != 4
        ):
            flags.add("insufficient_oracle_evidence")
            return reason, None
        _require(_same(leg.get("leg_best", metric), metric))
        return reason, _number(metric)
    else:
        _require(not promoted)
    return reason, None


def _reconcile_turns(
    events: list[Row], legs: list[Row], serial: bool, flags: set[str], issues: set[str]
) -> tuple[int, Fraction]:
    """Check recorded charges against booked legs.

    Return the number of trailing zero-call legs and the spend no charge explains.
    """
    costs: dict[Any, Fraction] = {}
    referees: dict[Any, Fraction] = {}
    booked: dict[Any, Fraction] = {}
    last_turn: dict[Any, Any] = {}
    counted: set[tuple[Any, int]] = set()
    refereed: set[Any] = set()
    hints: list[tuple[Any, Any]] = []
    leg_ids: dict[Any, Any] = {}
    for event, key in _leg_keys(events, serial):
        p = event["payload"]
        if not serial and key is not None:
            _text(key)
        if event["kind"] == "leg.completed":
            booked[key] = _number(p["spent_usd"])
            leg_ids[key] = p.get("leg_id")
            continue
        if "leg_id" in p:
            hints.append((key, p["leg_id"]))
        if event["kind"] == "llm.turn":
            last_turn[key] = p.get("turn")
            if p.get("cost_source") not in ("provider", "pricing"):
                # A held cost is the reservation ceiling, not what the call cost.
                issues.add("unsettled_turn_cost")
            # Unpriced turns are already flagged as unmetered.
            costs[key] = costs.get(key, Fraction()) + _number(p.get("cost_usd") or 0)
            continue
        # Every copy is validated. Equal copies then count once.
        refereed.add(key)
        charge, issue = _referee_charge(event["kind"], p)
        if event["bad_label"]:
            charge, issue = Fraction(), "invalid_referee_evidence"
        if issue is not None:
            issues.add(issue)
        turn = p.get("turn")
        if (
            "rollout_id" not in p
            or key in booked
            or type(turn) is not int
            or not _same(last_turn.get(key), turn - 1)
        ):
            # Order alone cannot place a referee call, and a completed leg cannot pay for one.
            issues.add("ambiguous_referee_assignment")
        elif issue is None and (key, turn) not in counted:
            counted.add((key, turn))
            referees[key] = referees.get(key, Fraction()) + charge
    if not refereed <= booked.keys():
        issues.add("ambiguous_referee_assignment")
    if any(key not in leg_ids or not _same(hint, leg_ids[key]) for key, hint in hints):
        issues.add("conflicting_leg_id")
    total = sum((_number(leg["spent_usd"]) for leg in legs), Fraction())
    charged = {
        key: costs.get(key, Fraction()) + referees.get(key, Fraction())
        for key in costs.keys() | referees.keys()
    }
    over = sum(charged.values(), Fraction()) > total + COST_EPS
    if None in booked:
        # Without every leg ID, only the total can be checked.
        booked = {}
        gaps = {None: total - sum(charged.values(), Fraction())}
    else:
        over |= any(
            cost > booked.get(key, Fraction()) + COST_EPS
            for key, cost in charged.items()
            if key is not None
        )
        gaps = {key: cost - charged.get(key, Fraction()) for key, cost in booked.items()}
    if over:
        flags.add("turn_spend_mismatch")
    gaps = {key: gap for key, gap in gaps.items() if gap > COST_EPS}
    unexplained = sum(gaps.values(), Fraction())
    if gaps:
        issues.add("unexplained_leg_spend")
    # Absent turns prove nothing unless every recorded turn names a known leg.
    # Serial order shows where a turn went, not that a leg without one made no call.
    if serial or not costs or not costs.keys() <= booked.keys():
        return 0, unexplained
    tail = 0
    for leg in reversed(legs):
        if (
            leg["stop_reason"] != "no_patch"
            or leg["spent_usd"] != 0
            or leg["leg_id"] in costs
            or any(leg.get(k) is not None for k in ("attempt_id", "leg_best", "metric"))
        ):
            break
        tail += 1
    if not all(leg["leg_id"] in costs for leg in legs[: len(legs) - tail]):
        tail = 0
    return tail, unexplained


def _compute(
    events: list[Row],
    config: Row,
    up: bool,
    target: Fraction | None,
    start: Fraction,
    flags: set[str],
    seen: set[str],
    signed: dict[str, Fraction] | None = None,
) -> tuple[Row, Row]:
    legs = [e for e in events if e["kind"] == "leg.completed"]
    oracles: dict[str, Row] = {}
    frontiers: list[Row] = []
    completed: set[str] = set()
    wait = Fraction()
    for event in events:
        p = _row(event["payload"])
        wait_ms = _number(p.get("queue_wait_ms", 0))
        _require(wait_ms >= 0)
        wait += wait_ms
        if wait >= 1000:
            flags.add("witness_contention")
        _signals(p, flags)
        if event["kind"] == "llm.turn":
            turn_cost = p.get("cost_usd")
            if turn_cost is None:
                flags.add("unmetered_spend")
            else:
                turn_usd = _number(turn_cost)
                _require(turn_usd >= 0)
                if turn_usd <= COST_EPS:
                    flags.add("unmetered_spend")
        if event["kind"] == "oracle.verdict":
            aid = _text(p["attempt_id"])
            _require(aid not in oracles and aid not in completed)
            oracles[aid] = p
        if event["kind"] == "leg.completed" and p.get("attempt_id") is not None:
            completed.add(_text(p["attempt_id"]))
        if event["kind"] == "frontier.update":
            frontiers.append(p)
            if "best_attempt_id" in p and p["best_attempt_id"] is None and "best_metric" in p:
                _require(
                    config.setdefault("baseline_metric", p["best_metric"])
                    == _number(p["best_metric"])
                )
    issues = set(config["model_issues"])
    tail, unexplained = _reconcile_turns(
        events, [e["payload"] for e in legs], config["serial_turns"], flags, issues
    )
    called = len(legs) - tail
    baseline = config.get("baseline_metric")
    cap = config.get("max_budget_usd")
    if target is None:
        target = baseline
    choose = max if up else min
    incumbent = frontier = baseline
    best = hit = None
    spend = area = Fraction()
    counts: Counter[str] = Counter()
    stops: Counter[str] = Counter()
    niches: set[str] = set()
    promotions: dict[str, Fraction] = {}
    curve: list[Row] = []
    scores: list[Fraction | None] = []
    ids: set[str] = set()
    passes = infra = timeouts = 0
    for index, event in enumerate(legs, 1):
        leg = _row(event["payload"])
        if "leg_id" in leg:
            lid = _text(leg["leg_id"])
            _require(lid not in ids)
            ids.add(lid)
        aid = leg.get("attempt_id")
        if aid is not None:
            _require(_text(aid) not in seen)
            seen.add(aid)
        verdict, score = _score(leg, oracles.pop(aid, None) if aid is not None else None, flags)
        reason = leg["stop_reason"]
        counts[verdict] += 1
        stops[reason] += 1
        infra += int(
            any(
                v in ("worker_error", "llm_error", "infra_error", "error")
                for v in (reason, verdict)
            )
        )
        timeouts += int(any("timeout" in v for v in (reason, verdict)))
        if "witness" in reason and any(
            token in reason for token in ("timeout", "contention", "unavailable", "error", "busy")
        ):
            flags.add("witness_contention")
        cost = _number(leg["spent_usd"])
        _require(0 <= cost <= config.get("per_run_budget_usd", cost) + COST_EPS)
        # A leg that made calls shifts later promotions; unmetered spend invalidates AUPC.
        if cost <= COST_EPS and index <= called:
            flags.add("unmetered_spend")
        if incumbent is not None:
            width = cost if cap is None else min(cost, max(Fraction(), cap - spend))
            area += width * incumbent
        spend += cost
        niche = leg.get("result_niche_key")
        if niche is not None:
            niches.add(_text(niche))
        if score is not None:
            passes += 1
            promote = leg["promoted"]
            if signed is not None:
                score = signed[_text(aid)]
                promote = incumbent is None or (score > incumbent if up else score < incumbent)
                _require(leg["promoted"] is promote)
            if promote:
                best = score if best is None else choose(best, score)
                incumbent = score if incumbent is None else choose(incumbent, score)
                if hit is None and target is not None and choose(score, target) == score:
                    hit = index
                _require(baseline is None or (score > baseline if up else score < baseline))
                promotions[aid or str(index)] = score
                frontier = score if frontier is None else choose(frontier, score)
        scores.append(score)
        curve.append(
            dict(
                episode=index,
                elapsed_min=(Fraction(event["ts_ms"], 1000) - start) / 60,
                cum_list_usd=spend,
                metric=leg["metric"],
                promoted=leg["promoted"],
                best_so_far=incumbent,
                stop_reason=reason,
                result_niche_key=niche,
            )
        )
    if oracles or not legs:
        flags.add("incomplete_telemetry")
    if best is None and passes:
        _require(signed is None)
        best = baseline
    if best is None:
        flags.add("no_score")
    if cap is not None:
        _require(spend <= cap + COST_EPS)
    aupc = (
        None
        if baseline is None or cap is None or incumbent is None
        else (area + max(Fraction(), cap - spend) * incumbent) / cap
    )
    if not flags.intersection(
        {"missing_oracle", "insufficient_oracle_evidence", "incomplete_telemetry"}
    ):
        supported = {baseline, *promotions.values()}
        for f in frontiers:
            value = f.get("best_metric")
            if value is None:
                continue
            _require(_number(value) in supported)
            if f.get("best_attempt_id") is not None:
                _require(promotions.get(f["best_attempt_id"]) == value)
            _require(_same(f.get("value", value), value) and _same(f.get("metric", value), value))
    kinds = Counter(e["kind"] for e in events)
    result = dict(
        episodes_completed=len(legs),
        verified=passes,
        verified_pass_rate=Fraction(passes, len(legs)) if legs else None,
        best_verified_s=best,
        episodes_to_target=hit,
        target=target,
        niche_count=len(niches),
        spend_usd=spend,
        unexplained_spend_usd=unexplained,
        model_issues=sorted(issues),
        aupc=aupc,
        aupc_radius=None
        if best is None or baseline is None or cap is None
        else COST_EPS * abs(best - baseline) / cap,
        infra_errors=infra,
        timeouts=timeouts,
        promotions=sum(e["payload"]["promoted"] for e in legs),
        board_reads=kinds["board.read"],
        board_posts=kinds["board.post"],
        curve=curve,
    )
    raw = dict(
        legs=[e["payload"] for e in legs],
        scores=scores,
        frontier=frontier,
        verdicts=dict(counts),
        verdict_counts=dict(stops),
        submitted=kinds["oracle.verdict"],
        passed=counts["pass"] + counts["verified"],
        rejected=counts["rejected_hostile"] + counts["rejected_vacuous"] + counts["rejected"],
    )
    return result, raw


def _check(
    actual: Row,
    expected: Row,
    prefix: str,
    errors: set[str],
    *,
    rounded: tuple[str, ...] = (),
    tolerance: Fraction = Fraction(1, 20000),
) -> None:
    for k, v in expected.items():
        if k not in actual or _same(actual[k], v):
            continue
        if (
            k in rounded
            and v is not None
            and type(actual[k]) in (int, Fraction)
            and abs(actual[k] - v) <= tolerance
        ):
            continue
        errors.add(prefix + "." + k)


def _lifecycle(meta: Row, events: list[Row], flags: set[str]) -> Row:
    start, end = (_number(meta[k + "_epoch_s"]) for k in ("started", "finished"))
    _require(0 <= start <= end and abs(_number(meta["wall_s"]) - (end - start)) <= Fraction(1, 100))
    for k, t in (("started_utc", start), ("finished_utc", end)):
        if k in meta:
            dt = datetime.fromisoformat(meta[k])
            _require(dt.tzinfo is not None and abs(dt.timestamp() - t) < 1)
    _require(all(start * 1000 - 1 <= e["ts_ms"] <= end * 1000 + 1 for e in events))
    _require(meta["status"] == "done" and _count(meta["returncode"]) == 0)
    data: Row = dict(wall_min=(end - start) / 60, returncode=0)
    if "router_after" in meta or "router_before" in meta:
        before, after = _row(meta["router_before"]), _row(meta["router_after"])
        for k in ("requests", "equiv_cost_usd", "prompt_tokens", "completion_tokens"):
            if k not in before and k not in after and k.endswith("_tokens"):
                continue
            parse = _number if k == "equiv_cost_usd" else _count
            _require(0 <= parse(before[k]) <= parse(after[k]))
        data.update(
            router_equiv_usd=after["equiv_cost_usd"] - before["equiv_cost_usd"],
            router_requests=after["requests"] - before["requests"],
        )
    for e in events:
        if e["kind"] == "run.lifecycle" and e["payload"].get("phase") == "warning":
            flags.add("lifecycle_warning")
    return data


def _summary(
    status: Row,
    meta: Row,
    events: list[Row],
    config: Row,
    result: Row,
    raw: Row,
    prefix: str,
    errors: set[str],
    flags: set[str],
) -> None:
    summary = _row(status["summary"])
    _count(summary["episodes_finished"])
    for stamp in ("started_at", "updated_at"):
        if stamp in status:
            instant = datetime.fromisoformat(status[stamp])
            _require(
                instant.tzinfo is not None
                and meta["started_epoch_s"] - 1
                <= instant.timestamp()
                <= meta["finished_epoch_s"] + 1
            )
    if "summary" in meta:
        _require(_same(meta["summary"], summary))
    if summary.get("stop_reason") not in (None, "episodes complete", "cluster budget exhausted"):
        flags.add("nonstandard_stop")
    board = _row(status.get("board", {}))
    if all(k in board for k in ("findings", "failures", "milestones")):
        _require(
            sum(_count(board[k]) for k in ("findings", "failures", "milestones"))
            == result["board_posts"]
        )
    if "reads" in board and _count(board["reads"]) < result["board_reads"]:
        flags.add("incomplete_board_telemetry")
    n = result["episodes_completed"]
    cost = result["spend_usd"]
    expected: Row = dict(
        episodes_finished=n,
        episodes_started=n,
        episodes_completed=n,
        promoted=result["promotions"],
        cost_usd=cost,
        **{k: raw[k] for k in ("submitted", "passed", "rejected", "verdicts")},
    )
    if "problem_id" in config:
        expected["best"] = {config["problem_id"]: raw["frontier"]}
    if not {"best", "cost_usd", "promoted"} <= summary.keys():
        flags.add("unreconciled_summary")
    for src in (summary, status, meta):
        _signals(src, flags)
        _check(
            src,
            {
                **expected,
                **{
                    k: result[k]
                    for k in (
                        "best_verified_s",
                        "promotions",
                        "niche_count",
                        "verified_pass_rate",
                        "spend_usd",
                        "board_posts",
                        "board_reads",
                    )
                },
                "verdict_counts": raw["verdict_counts"],
            },
            prefix,
            errors,
            rounded=("cost_usd", "spend_usd"),
            tolerance=COST_EPS,
        )
    if (
        "errors" in summary
        and _count(summary["errors"]) != result["infra_errors"] + result["timeouts"]
    ):
        if summary.get("scan_timeouts"):
            flags.add("scan_timeouts")
        else:
            errors.add(prefix + ".errors")
    budget = _row(status.get("budget", {}))
    spent = _number(budget["spent_usd"]) if "spent_usd" in budget else cost
    if spent > cost + COST_EPS:
        flags.add("unattributed_spend")
    elif spent < cost - COST_EPS or spent < 0:
        errors.add(prefix + ".budget.spent_usd")
    if "max_budget_usd" in config and "remaining_usd" in budget:
        left = max(Fraction(), config["max_budget_usd"] - spent)
        if abs(_number(budget["remaining_usd"]) - left) > COST_EPS:
            errors.add(prefix + ".budget.remaining_usd")
    for e in events:
        p = e["payload"]
        if (
            e["kind"] == "run.lifecycle"
            and p.get("phase") == "finished"
            and not _same(summary, p["summary"])
        ):
            errors.add(prefix + ".lifecycle.summary")
        if e["kind"] == "run.lifecycle" and p.get("phase") == "started":
            _check(
                status,
                {"concurrency": p.get("concurrency", status.get("concurrency"))},
                prefix,
                errors,
            )
    for entry in _list(status.get("cluster_state", {}).get("frontier", [])):
        _require(
            entry["problem_id"] == config["problem_id"]
            and _same(entry["best_metric"], raw["frontier"])
        )
    if "legs" in summary:
        reported = _list(summary["legs"])
        legs = _list(raw["legs"])
        _require(len(reported) == len(legs))
        if all("leg_id" in leg for leg in legs) and all("leg_id" in leg for leg in reported):
            if [leg["leg_id"] for leg in legs] != [leg["leg_id"] for leg in reported]:
                if status.get("concurrency") == 1:
                    errors.add(prefix + ".legs.order")
                else:
                    flags.add("unreconciled_leg_order")
            legs.sort(key=lambda x: x["leg_id"])
            reported.sort(key=lambda x: x["leg_id"])
        for i, (claim, leg) in enumerate(zip(reported, legs, strict=True)):
            # Compact exports can omit the duplicate FleetRunner spellings.
            values = {"leg_best": leg["metric"], "improved": leg["promoted"], **leg}
            if any(k not in values or not _same(v, values[k]) for k, v in claim.items()) or (
                leg["promoted"]
                and "leg_best" in claim
                and not _same(claim["leg_best"], leg["metric"])
            ):
                errors.add(f"{prefix}.legs.{i}")


def _report_arm(
    claim: Row, expected: Row, prefix: str, errors: set[str], *, exact_costs: bool
) -> None:
    curve = _list(expected["curve"])
    if "curve" in claim:
        supplied = _list(claim["curve"])
        if len(supplied) != len(curve):
            errors.add(prefix + ".curve.length")
        for i, (actual, point) in enumerate(zip(supplied, curve, strict=False)):
            fields = point.copy()
            cumulative = fields.pop("cum_list_usd")
            _check(
                actual,
                dict(cum_list_usd=cumulative),
                f"{prefix}.curve.{i}",
                errors,
                rounded=("cum_list_usd",),
                tolerance=Fraction(1, 20000) if exact_costs else COST_EPS,
            )
            _check(
                actual,
                fields,
                f"{prefix}.curve.{i}",
                errors,
                rounded=("elapsed_min",),
            )
            if set(actual) != set(point):
                errors.add(f"{prefix}.curve.{i}.fields")
    _check(
        claim,
        {k: v for k, v in expected.items() if k != "curve"},
        prefix,
        errors,
        rounded=(
            "speedup_x",
            "improvement_s",
            "delta_s_per_equiv_usd",
            "wall_min",
            "router_equiv_usd",
        ),
    )
    if (
        set(claim) - expected.keys() - {"arm", "label"}
        or not {"best_verified_s", "episodes_completed"} <= claim.keys()
    ):
        errors.add(prefix + ".fields")


def _differences(reference: Any, score: Any, usd: Any, up: bool) -> Row:
    reasons: dict[str, str] = {}
    delta = None
    if score is None or reference is None:
        reasons["delta_s"] = "missing score or reference"
    else:
        delta = score - reference if up else reference - score

    def ratio(name: str, a: Any, b: Any) -> Fraction | None:
        if a is None or b is None:
            reasons[name] = "missing numerator or denominator"
        elif not b:
            reasons[name] = "zero denominator"
        elif name == "speedup_x" and (a < 0 or b < 0):
            reasons[name] = "negative score or reference"
        else:
            return Fraction(a, b)
        return None

    speed = ratio("speedup_x", score, reference) if up else ratio("speedup_x", reference, score)
    return dict(
        delta_s=delta,
        speedup_x=speed,
        delta_s_per_equiv_usd=ratio("delta_s_per_equiv_usd", delta, usd),
        unavailable=reasons,
    )


type ReceiptPins = Mapping[tuple[int, str, str, str], str]


def _verify_scores(
    data: bytes,
    run: str,
    events: list[Row],
    config: Row,
    block: int,
    arm: str,
    pins: ReceiptPins,
    keys: TrustedPubkeys,
    bindings: Row,
    seen: set[str],
) -> dict[str, Fraction]:
    """Require one independently pinned primary per submitted Fleet attempt.

    The Witness signs a replay, not the coordinator's attempt ID or arm assignment.
    A pin from outside the export binds those fields. Never certify a multi-replay
    median from just the primary, or an anonymous compact score.
    """
    _require(b"\r" not in data and (not data or data.endswith(b"\n")))
    _require(data.count(b"\n") <= MAX_ROWS)
    scores: dict[str, Fraction] = {}
    receipts: dict[str, VerificationReceipt] = {}
    for line in data.split(b"\n")[:-1]:
        _require(len(line) <= 1024 * 1024)
        wire = _parse(line)
        receipt = VerificationReceipt.model_validate_json(line, strict=True)
        aid = receipt.attempt_id
        _require(aid not in receipts and receipt.receipt_id == pins[block, arm, run, aid])
        _require(receipt_id_matches_content(receipt))
        _require(
            receipt.problem_id == config["problem_id"]
            and receipt.replayed_from_base_sha == config["base_sha"]
        )
        if receipt.verdict is Verdict.PASS:
            _require(
                receipt.security_acceptance
                and receipt.evidence_level is EvidenceLevel.VERIFIED_ORACLE
            )
            _require(_number(wire["metric_value"]) == Fraction(str(receipt.metric_value)))
        _require(receipt_evidence_supported(receipt, trusted_pubkeys=keys, require_signed=True))
        for field in ("command_sha256", "environment_digest", "hostile_set_sha256"):
            if field == "hostile_set_sha256" and receipt.verdict is not Verdict.PASS:
                continue
            digest = getattr(receipt, field)
            _require(digest and bindings.setdefault(field, digest) == digest)
        token = "signature:" + _text(receipt.signature_hex)
        _require(token not in seen)
        seen.add(token)
        receipts[aid] = receipt
    oracles = {
        e["payload"]["attempt_id"]: e["payload"] for e in events if e["kind"] == "oracle.verdict"
    }
    for event in events:
        if event["kind"] != "leg.completed":
            continue
        leg = event["payload"]
        if leg.get("attempt_id") is None:
            _require(leg["stop_reason"] not in ("verified", "submitted") and not leg["promoted"])
            continue
        aid = leg["attempt_id"]
        oracle = oracles[aid]
        receipt = receipts.pop(aid)
        verdict = receipt.verdict.value
        _require(oracle["receipt_id"] == receipt.receipt_id and oracle["verdict"] == verdict)
        _require(leg["stop_reason"] == "submitted" and oracle.get("run_id", run) == run)
        _require(leg.get("receipt_id", receipt.receipt_id) == receipt.receipt_id)
        _require(leg.get("verdict", verdict) == verdict)
        for row in (oracle, leg):
            _require(
                row.get("security_acceptance", receipt.security_acceptance)
                is receipt.security_acceptance
            )
            _require(
                _count(row.get("evidence_level", receipt.evidence_level.value))
                == receipt.evidence_level.value
            )
        if receipt.verdict is not Verdict.PASS:
            _require(not leg["promoted"] and leg["metric"] is None and not leg.get("verified"))
            continue
        metric = Fraction(str(receipt.metric_value))
        _require(oracle["replicates"] == 1 and config.get("min_witness_replicates", 1) == 1)
        _require(_number(oracle["metric_value"]) == metric == _number(leg["metric"]))
        _require(leg.get("verified", True) is True)
        scores[aid] = metric
    _require(not receipts)
    return scores


def _block(
    root: Path,
    index: int,
    up: bool,
    target: Fraction | None,
    seen: set[str],
    configs: list[Row],
    errors: set[str],
    flags: set[str],
    context: Row,
    disagreements: set[str],
    untracked: set[str],
    signatures: set[str],
    bindings: Row,
    receipt_pins: ReceiptPins | None,
    trusted_pubkeys: TrustedPubkeys | None,
) -> list[Row]:
    block: list[Row] = []
    context.update(block=index, arm=None, file="report.json")
    incomplete = False
    relative = hashlib.sha256()
    with _directory(root) as fd:
        data = _read(fd, "report.json")
    report = _parse(data) if data is not None else None
    claims: dict[str, Row] = {}
    if report is not None:
        rows = _list(report["arms"])
        claims = {r["arm"]: r for r in rows}
        _require(len(rows) == 3 and set(claims) == set(ARMS))
        _require(
            not set(report)
            - {"arms", "verdict", "verdict_detail", "generated_utc", "problem_id", "baseline_s"}
        )
    for name in ARMS:
        prefix = f"{index}.{name}"
        local: set[str] = set()
        context.update(arm=name, file="meta.json")
        with _directory(root / name) as fd:
            meta = _parse(_read(fd, "meta.json") or b"")
            context["file"] = "status.json"
            status = _parse(_read(fd, "status.json") or b"")
            run = _text(meta["run_id"])
            _require(meta["arm"] == name and status["run_id"] == run and run not in seen)
            _require(
                status["schema"] == "swarmlab.fleet-status.v1"
                and status.get("mode", "episodes") == "episodes"
            )
            seen.add(run)
            events = _events(fd, run, context, local, untracked)
            event_file = context["file"]
            context["file"] = "receipts.jsonl"
            receipts = _read(fd, "receipts.jsonl") if receipt_pins is not None else None
            context["file"] = event_file
        # Detect time-shifted copies of a whole block. Do not reject a single
        # repeated result, which can be common for short deterministic runs.
        relative.update(name.encode())
        first = None
        for event in events:
            if event["kind"] == "leg.completed":
                if first is None:
                    first = event["ts_ms"]
                p = event["payload"]
                values = [
                    p.get(k)
                    for k in ("spent_usd", "metric", "promoted", "stop_reason", "attempt_id")
                ]
                relative.update(json.dumps([event["ts_ms"] - first, *values], default=str).encode())
        if events:
            digest = hashlib.sha256()
            for event in events:
                if "identity_only" not in event:
                    digest.update(json.dumps(event, sort_keys=True, default=str).encode())
            fingerprint = "rows:" + digest.hexdigest()
            _require(fingerprint not in seen)
            seen.add(fingerprint)
        context["file"] = "conditions"
        config = _conditions(status, meta, events, context)
        signed = None
        if receipt_pins is not None and trusted_pubkeys is not None:
            context["file"] = "receipts.jsonl"
            if receipts is None:
                raise ValueError
            signed = _verify_scores(
                receipts,
                run,
                events,
                config,
                index,
                name,
                receipt_pins,
                trusted_pubkeys,
                bindings,
                signatures,
            )
        configs.append(config)
        _require(
            config.get("direction", "maximize" if up else "minimize")
            == ("maximize" if up else "minimize")
        )
        context["file"] = "meta.json"
        aux = _lifecycle(meta, events, local)
        context["file"] = event_file
        result, raw = _compute(
            events, config, up, target, meta["started_epoch_s"], local, seen, signed
        )
        context["file"] = "status.json"
        summary = _row(status["summary"])
        n = result["episodes_completed"]
        target_n = config.get("episodes_target")
        finished = _count(summary["episodes_finished"])
        exhausted = (
            summary.get("stop_reason") == "cluster budget exhausted"
            and n == finished
            and n <= config.get("episodes_target", n)
            and "max_budget_usd" in config
            and "spent_usd" in status.get("budget", {})
            and min(result["spend_usd"], _number(status["budget"]["spent_usd"]))
            >= config["max_budget_usd"] - COST_EPS
        )
        if n != target_n and not exhausted:
            local.add("incomplete_telemetry")
        partial = (
            not n
            or (n < finished and finished == target_n)
            or bool(local & {"missing_oracle", "insufficient_oracle_evidence"})
        )
        incomplete |= partial
        if not partial:
            _summary(status, meta, events, config, result, raw, prefix, errors, local)
        mirror = _list(summary.get("legs", []))
        exact_costs = not partial and len(mirror) == n and all("spent_usd" in leg for leg in mirror)
        if "curve" not in claims.get(name, {}) and (
            not exact_costs
            or not all(
                "stop_reason" in leg
                and ("metric" in leg or "leg_best" in leg)
                and ("promoted" in leg or "improved" in leg)
                for leg in mirror
            )
        ):
            local.add("unreconciled_legs")
        baseline = config.get("baseline_metric")
        best = result["best_verified_s"]
        usd = aux.get("router_equiv_usd")
        # Require moving router spend counters; allow shared traffic up to the arm's own spend.
        if usd is None or usd <= COST_EPS:
            local.add("missing_router_spend")
        elif usd > max(2 * result["spend_usd"], COST_EPS):
            local.add("router_spend_mismatch")
        desc = _differences(baseline, best, usd, up)
        if report is not None:
            context["file"] = "report.json"
            differences: set[str] = set()
            if "problem_id" in config:
                _check(report, dict(problem_id=config["problem_id"]), prefix, differences)
            if baseline is not None:
                _check(report, dict(baseline_s=baseline), prefix, differences)
            else:
                # A report-only baseline can check arithmetic, never matching.
                baseline = _number(report["baseline_s"]) if "baseline_s" in report else None
            expected = _differences(baseline, best, usd, up)
            expected.pop("unavailable")
            expected.update(
                baseline_s=baseline,
                improvement_s=expected["delta_s"],
                verdict_counts=raw["verdict_counts"],
            )
            _report_arm(
                claims[name],
                {**result, **aux, **expected},
                prefix + ".report",
                differences,
                exact_costs=exact_costs,
            )
            disagreements.update(differences)
            if not partial:
                errors.update(differences)
        if signed is not None:
            # Redact only after the report comparison, which needs recorded metrics.
            for point, signed_score in zip(result["curve"], raw["scores"], strict=True):
                point["metric"] = signed_score
        result.update(
            arm=name,
            served_model_sha256=config.get("served_model"),
            block=index,
            router_equiv_usd=usd,
            flags=sorted(local),
            **desc,
        )
        block.append(result)
        flags.update(local)
    token = "relative:" + relative.hexdigest()
    if token in seen and any(arm["episodes_completed"] > 1 for arm in block):
        flags.add("possible_copied_block")
    seen.add(token)
    c = block[2]
    c["against"] = {
        arm["arm"]: _differences(
            arm["best_verified_s"], c["best_verified_s"], c["router_equiv_usd"], up
        )
        for arm in block[:2]
    }
    for key in ("infra_errors", "timeouts"):
        if len({r[key] for r in block}) != 1:
            flag = "unequal_" + key
            flags.add(flag)
            for arm in block:
                arm["flags"] = sorted({*arm["flags"], flag})
    if (
        report is not None
        and "verdict" in report
        and all(r["best_verified_s"] is not None for r in block)
    ):
        a, b, c = (r["best_verified_s"] for r in block)
        wins = c > max(a, b) if up else c < min(a, b)
        if (
            report["verdict"]
            not in ("SWARM_WINS", "TIE", "INCONCLUSIVE", "SOLO_WINS", "PARALLEL_WINS")
            or (report["verdict"] == "SWARM_WINS" and not wins)
            or (report["verdict"] == "SOLO_WINS" and not (a > max(b, c) if up else a < min(b, c)))
            or (
                report["verdict"] == "PARALLEL_WINS"
                and not (b > max(a, c) if up else b < min(a, c))
            )
            or (report["verdict"] == "TIE" and not a == b == c)
        ):
            disagreements.add(f"{index}.report.verdict")
            if not incomplete:
                errors.add(f"{index}.report.verdict")
    return block


def _flips(values: list[Fraction]) -> Fraction:
    # Meet in the middle: at most two tables of 4096 exact sums.
    def sums(xs: list[Fraction]) -> list[Fraction]:
        result = [Fraction()]
        for x in xs:
            result = [v + s * x for v in result for s in (-1, 1)]
        return result

    half = len(values) // 2
    left = sums(values[:half])
    right = sorted(sums(values[half:]))
    observed = sum(values, Fraction())
    return Fraction(
        sum(len(right) - bisect_left(right, observed - v) for v in left), 1 << len(values)
    )


def _ranks(x: list[Fraction], y: list[Fraction], radii: list[Fraction] | None = None) -> Row:
    # Interval overlap is not transitive. Score each pooled item against every
    # other one directly (2 for a win, 1 for a tie), not by chaining ties.
    # The within-group contribution is constant for any label permutation.
    n = len(x)
    pooled = list(zip(x + y, radii if radii is not None else [Fraction()] * (2 * n), strict=True))
    ranks = [
        1 + sum(1 + int(a - b > ra + rb) - int(b - a > ra + rb) for b, rb in pooled)
        for a, ra in pooled
    ]
    dp: list[Counter[int]] = [Counter() for _ in range(n + 1)]
    dp[0][0] = 1
    for rank in ranks:
        for j in range(n, 0, -1):
            dp[j].update({s + rank: m for s, m in dp[j - 1].items()})
    observed = sum(ranks[:n])
    u = Fraction(observed - n * (n + 1), 2)
    return dict(
        u=u,
        dominance=u / (n * n),
        mann_whitney_p=Fraction(
            sum(m for s, m in dp[n].items() if s >= observed), math.comb(2 * n, n)
        ),
    )


def _compare(blocks: list[list[Row]], control: int, up: bool) -> Row:
    direction = 1 if up else -1
    x, y = ([direction * b[i]["aupc"] for b in blocks] for i in (2, control))
    rx, ry = ([b[i]["aupc_radius"] for b in blocks] for i in (2, control))
    pairs = [(a - b, ra + rb) for a, b, ra, rb in zip(x, y, rx, ry, strict=True)]
    signs = sign_test([int(d > radius) - int(d < -radius) for d, radius in pairs])
    gain = (
        direction
        * sum((b[2]["best_verified_s"] - b[control]["best_verified_s"] for b in blocks), Fraction())
        / len(blocks)
    )
    # Raising even a tied loss to zero can make the upper tail too small.
    p = _flips([d - radius for d, radius in pairs])
    return dict(
        **_ranks(x, y, rx + ry),
        sign_flip_p=p,
        mean_best_gain=gain,
        sign_p=Fraction(signs["one_sided"]),
        **{k: signs[k] for k in ("wins", "losses", "ties")},
        significant=p <= Fraction(1, 40) and gain > 0,
    )


def _public(result: Row) -> Row:
    # Never expose raw reasons, niche identifiers, paths, models or exception text.
    for block in result["blocks"]:
        for arm in block:
            for name, public in (
                PUBLIC_NAMES.items() if result["score_evidence"] != "verified_receipts" else ()
            ):
                arm[public] = arm.pop(name)
            for point in arm["curve"]:
                del point["stop_reason"], point["result_niche_key"]
    return json.loads(json.dumps(result, default=str))


def audit(
    roots: Sequence[Path],
    *,
    direction: str,
    target: str | None = None,
    allow_unmatched: bool = False,
    receipt_pins: ReceiptPins | None = None,
    trusted_pubkeys: TrustedPubkeys | None = None,
    expected_baseline_metric: str | float | None = None,
) -> Row:
    """Supply an independent expected_baseline_metric, trusted Witness keys and
    (one-based root index, arm, fleet run, attempt) to
    receipt ID pins for verified verdicts. Never derive pins from the audit input.
    Each arm needs receipts.jsonl with one VerificationReceipt per submitted leg.
    Signed failures are unscored. Unsigned coordinator verdicts cannot certify
    a submission. An empty file is valid for an arm without submissions.
    """
    label: Row = dict(score_evidence=SCORE_EVIDENCE, telemetry_outcome=None)
    result: Row = dict(verdict="REFUSED", **label, scope=NOTE, rule=RULE, blocks=[])
    context: Row = dict(file="arguments")
    disagreements: set[str] = set()
    try:
        _require(1 <= len(roots) <= 24 and direction in ("minimize", "maximize"))
        _require((receipt_pins is None) == (trusted_pubkeys is None))
        _require(not isinstance(trusted_pubkeys, str))
        _require((receipt_pins is None) == (expected_baseline_metric is None))
        baseline_pin: Fraction | None = None
        if receipt_pins is not None:
            context = dict(file="receipt_pins")
            _require(isinstance(receipt_pins, Mapping))  # pyright: ignore[reportUnnecessaryIsInstance]
            _require(
                all(
                    type(k) is tuple
                    and len(k) == 4
                    and type(k[0]) is int
                    and 1 <= k[0] <= len(roots)
                    and k[1] in ARMS
                    for k in receipt_pins
                )
            )
            context = dict(file="expected_baseline_metric")
            _require(type(expected_baseline_metric) in (str, int, float))
            baseline_pin = _decimal(str(expected_baseline_metric))
            context = dict(file="arguments")
        up = direction == "maximize"
        score = _decimal(target) if target is not None else None
        configs: list[Row] = []
        seen: set[str] = set()
        errors: set[str] = set()
        flags: set[str] = set()
        untracked: set[str] = set()
        blocks: list[list[Row]] = []
        episodes = 0
        signatures: set[str] = set()
        bindings: Row = {}
        for i, root in enumerate(roots, 1):
            block = _block(
                root,
                i,
                up,
                score,
                seen,
                configs,
                errors,
                flags,
                context,
                disagreements,
                untracked,
                signatures,
                bindings,
                receipt_pins,
                trusted_pubkeys,
            )
            episodes += sum(arm["episodes_completed"] for arm in block)
            _require(episodes <= MAX_ROWS)
            blocks.append(block)
        if receipt_pins is not None:
            context = dict(file="expected_baseline_metric")
            _require(all(c.get("baseline_metric") == baseline_pin for c in configs))
        matching: dict[str, str] = {}
        for k in REQUIRED + EXTRA:
            values = [c[k] for c in configs if k in c]
            if any(not _same(v, values[0]) for v in values):
                matching[k] = "mismatch"
            elif len(values) < len(configs):
                matching[k] = "not recorded"
                if k in REQUIRED or values:
                    flags.add("missing_conditions")
            else:
                matching[k] = "matched"
        arms = [arm for block in blocks for arm in block]
        if matching["served_model"] == "mismatch":
            for arm in arms:
                if arm["served_model_sha256"]:
                    arm["model_issues"].append("served_model_mismatch")
        if "mismatch" in matching.values():
            flags.add("COMPARISON_UNMATCHED")
            if not allow_unmatched:
                errors.add("unmatched_conditions")
        result.update(
            blocks=blocks,
            direction=direction,
            conditions=matching,
            notes=[f"{len(untracked)} of {len(arms)} arms: {UNTRACKED}"] if untracked else [],
            report_disagreements=sorted(disagreements),
            errors=sorted(errors),
            flags=sorted(flags),
        )
        if not errors:
            result["verdict"] = "INCONCLUSIVE"
            if not flags:
                tests = {ARMS[i]: _compare(blocks, i, up) for i in (0, 1)}
                result["comparisons"] = tests
                if len(blocks) >= 6 and not any(arm["model_issues"] for arm in arms):
                    if all(t["significant"] for t in tests.values()):
                        result["telemetry_outcome"] = "UNVERIFIED_WIN"
                    elif all(
                        a["best_verified_s"] == b["best_verified_s"]
                        and abs(a["aupc"] - b["aupc"]) <= a["aupc_radius"] + b["aupc_radius"]
                        for block in blocks
                        for a, b in itertools.combinations(block, 2)
                    ):
                        result["telemetry_outcome"] = "UNVERIFIED_TIE"
        if receipt_pins is not None:
            context = dict(file="receipt_pins")
            _require(len(receipt_pins) == len(signatures))
        if receipt_pins is not None and not errors:
            if not signatures:
                result["score_evidence"] = "no_receipts_checked"
                result["scope"] = "No signed Witness receipts checked. " + COMMON_NOTE
                return _public(result)
            result["score_evidence"] = "verified_receipts"
            result["scope"] = (
                "Signed Witness scores pinned by one-based block index, arm, run and attempt. Caller-pinned baseline. Strict improvements recomputed in leg completion order (min_delta=0). Costs, model identity "
                "and experimental conditions remain telemetry. Router deltas include other traffic. "
                + COMMON_NOTE.replace("UNVERIFIED_", "VERIFIED_")
            )
            result["rule"] = RULE.replace("UNVERIFIED_", "VERIFIED_")
            if result["telemetry_outcome"]:
                result["verdict"] = {
                    "UNVERIFIED_WIN": "VERIFIED_WIN",
                    "UNVERIFIED_TIE": "VERIFIED_TIE",
                }[result["telemetry_outcome"]]
                result["telemetry_outcome"] = None
        return _public(result)
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
        RecursionError,
        OSError,
        sqlite3.Error,
    ):
        return dict(
            verdict="REFUSED",
            **label,
            scope=NOTE,
            rule=RULE,
            errors=["invalid_artifact_or_argument"],
            location=context,
            report_disagreements=sorted(disagreements),
        )


def emit(out: Path, result: Row) -> None:
    """Publish both formats without replacing any existing file."""
    text = canonical(result)
    evidence = (
        "verified receipts"
        if result["score_evidence"] == "verified_receipts"
        else "no receipts checked"
        if result["score_evidence"] == "no_receipts_checked"
        else "unverified telemetry"
    )
    lines: list[str] = []
    for name in ARMS[:2]:
        t = result.get("comparisons", {}).get(name)
        if t is None:
            lines.append(
                f"- C vs {name}: paired inference unavailable. See block differences and flags."
            )
        else:
            lines.append(
                f"- C vs {name} ({evidence}): {t['wins']} wins, {t['losses']} losses, {t['ties']} ties, sign-flip p={t['sign_flip_p']}, mean best gain {t['mean_best_gain']}."
            )
    markdown = (
        "# Phase 1 audit: "
        + result["verdict"]
        + (
            "\n\n**Scores are unverified telemetry, not Witness evidence.** Telemetry outcome: "
            if result["score_evidence"] not in ("verified_receipts", "no_receipts_checked")
            else "\n\n**Scores backed by signed Witness receipts.** Outcome: "
            if result["score_evidence"] == "verified_receipts"
            else "\n\n**No signed Witness receipts checked.** Outcome: "
        )
        + (
            (result["telemetry_outcome"] or "none")
            if result["score_evidence"] == SCORE_EVIDENCE
            else result["verdict"]
        )
        + ".\n\n"
        + result["scope"]
        + "\n\n"
        + result["rule"]
        + "\n\n"
        + "\n".join(lines)
        + "\n\n```json\n"
        + json.dumps(result, sort_keys=True, indent=2)
        + "\n```"
    )
    with _directory(out, create=True) as fd:
        published: list[str] = []
        try:
            for name, body in [("audit.json", text), ("audit.md", markdown)]:
                temp = ".audit-" + secrets.token_hex(16)
                leaf = os.open(
                    temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
                )
                try:
                    with _bounded.regular(leaf, "w", encoding="utf8") as stream:
                        stream.write(body + "\n")
                        stream.flush()
                        os.fsync(leaf)
                    os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                    published.append(name)
                finally:
                    os.unlink(temp, dir_fd=fd)
            os.fsync(fd)
        except BaseException:
            for name in published:
                os.unlink(name, dir_fd=fd)
            os.fsync(fd)
            raise
