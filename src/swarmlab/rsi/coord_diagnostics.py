"""Read-only three-arm comparison of finished fleet runs (``solo-vs-swarm-*``).

Nothing at ``0801e14`` writes a ``solo-vs-swarm-*`` directory or a file called
``fleet_runner.log``. The operator picks every path, so the directory names below are
assumptions. The contents are not: each reader follows the code that writes the records.

==========================================  ==========================================
``ledger/ledger.sqlite3``                   ``contracts/ledger_db.py``, ``ledger.py``
``telemetry.sqlite``                        ``telemetry/store.py`` via ``fleet_runner``
``status.json``, ``status.json.runs/``      ``FleetRunner.write_status``
``fleet_runner.log``                        captured output; last stdout line of ``main``
``journals/<rollout_id>.jsonl``             ``harness/live_agent.py`` ``ExecJournal``
==========================================  ==========================================

The first three names and ``journals`` match ``rsi/bakeoff.py`` ``plan``.

One observation is one whole fleet run. Runs are paired by block: the three arms launched
together, on the same problem spec, budget cap and evidence floor. Episodes inside a run
share a frontier and a board, so they are never treated as independent samples.

A metric whose inputs are missing is ``None`` with a reason, never zero.

A run pairs only if its records establish its identity, one process, completion, problem spec,
budget cap, evidence floor, exact submissions and clock. Its baseline has to equal the other run's,
or be unrecorded in both. Otherwise it is only described.

Facts recorded more than once are compared as listed here. "Final summaries" are those in
telemetry, the log, status.json and its process snapshot. "Excluded" means described but never
paired. "Refused" means that the ledger is not used, so the run has no score and no pair. A
status.json whose run id, counts, cost, stop reason or legs differ from the other final summaries
is set aside as stale. That leaves the evidence floor unknown, so the run is not paired either. An
absent optional record is not a conflict.

Telemetry events are checked against their digests, and ledger records against their schema and,
except for the problem spec, their content id. JSON that repeats a key is refused, because readers
may disagree about which value counts. Of status files and summaries only the fields used
here are type-checked. A field that is not used cannot change a pairing, a metric or a winner, so
it is not compared.

+----------------------------------+------------------------------+--------------------------------+
| Recorded more than once          | Where                        | Compared, and what a conflict  |
|                                  |                              | does                           |
+==================================+==============================+================================+
| Run, process and episode ids     | leg ids, telemetry events,   | Yes: excluded                  |
|                                  | status, snapshot, journal    |                                |
|                                  | names in the form of a leg   |                                |
|                                  | id                           |                                |
+----------------------------------+------------------------------+--------------------------------+
| Problem id                       | ledger, every event that     | Yes: excluded. Within the      |
|                                  | names one, final summaries,  | ledger: refused                |
|                                  | older snapshot               |                                |
+----------------------------------+------------------------------+--------------------------------+
| Episode to attempt, stop reason, | summary legs, older snapshot | Yes: excluded. Any other       |
| seed                             | legs, ``leg.completed``,     | attempt id in an event only    |
|                                  | events that name an episode  | has to exist in the ledger     |
|                                  | and its attempt, ledger      |                                |
|                                  | parents                      |                                |
+----------------------------------+------------------------------+--------------------------------+
| Receipt id, verdict, metric,     | ``oracle.verdict``, ledger   | Yes: excluded. A field that    |
| median, evidence level,          | batch                        | the event lacks is skipped     |
| security, replicates, promotion  |                              |                                |
+----------------------------------+------------------------------+--------------------------------+
| Verdict counts of submitted      | final summaries, ledger      | Yes: excluded                  |
| patches                          | batches                      |                                |
+----------------------------------+------------------------------+--------------------------------+
| Episode, submission and error    | final summaries              | Yes: excluded. ``errors`` and  |
| counts, total cost, stop reason  |                              | ``scan_timeouts`` count as one |
|                                  |                              | sum                            |
+----------------------------------+------------------------------+--------------------------------+
| Mode, target, start, concurrency | status, snapshot             | Yes: excluded                  |
+----------------------------------+------------------------------+--------------------------------+
| Evidence floor                   | status, its board section,   | Yes: excluded, or unpaired if  |
|                                  | snapshot                     | only the board section of      |
|                                  |                              | status.json differs            |
+----------------------------------+------------------------------+--------------------------------+
| Budget cap                       | status, snapshot, telemetry  | Yes: excluded                  |
|                                  | start                        |                                |
+----------------------------------+------------------------------+--------------------------------+
| Score to beat                    | each ledger decision, the    | Yes: ledger refused            |
|                                  | spec's baseline and the      |                                |
|                                  | promotions before it         |                                |
+----------------------------------+------------------------------+--------------------------------+
| Clock                            | receipts, status, telemetry  | See the next table             |
|                                  | start and finish             |                                |
+----------------------------------+------------------------------+--------------------------------+
| Best score                       | ledger, final summaries      | Yes: metric withheld           |
+----------------------------------+------------------------------+--------------------------------+
| Witness wait totals              | final summaries,             | Yes: metric withheld. Events   |
|                                  | ``witness.admission``        | can be dropped, so they may    |
|                                  |                              | fall short of the totals       |
+----------------------------------+------------------------------+--------------------------------+
| Spend, in total and per episode  | summary total, budget meter, | Yes: dollar metrics withheld.  |
|                                  | model turns, legs,           | Per episode only if every      |
|                                  | ``leg.completed``            | model turn names its episode   |
+----------------------------------+------------------------------+--------------------------------+
| Screened patches                 | ``witness.screen``, legs,    | Yes: duplicate rate withheld   |
|                                  | ledger digests               |                                |
+----------------------------------+------------------------------+--------------------------------+
| Counters ``passed``,             | final summaries              | No: not used. The ledger gives |
| ``rejected``, ``promoted``,      |                              | verdicts and promotions        |
| ``deferred`` and all other       |                              |                                |
| summary fields                   |                              |                                |
+----------------------------------+------------------------------+--------------------------------+
| Leg scores, ``improved``, tier,  | legs, ``leg.completed``      | No: not used. Scores are the   |
| handoff, niche keys              |                              | ledger's                       |
+----------------------------------+------------------------------+--------------------------------+
| All other event values, such as  | telemetry                    | No: not used, apart from the   |
| those of ``frontier.update``,    |                              | ids above                      |
| ``niche.*``, ``marginal_delta``  |                              |                                |
| and display copies               |                              |                                |
+----------------------------------+------------------------------+--------------------------------+
| Tick, kind, node, VM, agent,     | telemetry tables and events  | No: not used. Events must be   |
| cohort, model, run provenance,   |                              | numbered 1, 2, 3 and so on,    |
| next sequence number             |                              | without a gap or a repeat      |
+----------------------------------+------------------------------+--------------------------------+
| Partial totals                   | snapshot older than status   | No: type-checked, then not     |
|                                  |                              | used, because they are not     |
|                                  |                              | final                          |
+----------------------------------+------------------------------+--------------------------------+
| ``problem_digest``, the hash of  | status, snapshot, spec in    | Yes: excluded. Older runs lack |
| the problem spec                 | the ledger                   | it, which is no conflict       |
+----------------------------------+------------------------------+--------------------------------+
| All other status fields          | status, snapshot             | No: not used                   |
+----------------------------------+------------------------------+--------------------------------+
| ``delta``, ``duplicate``;        | ledger                       | No: not used. Paths come from  |
| author, model, metadata and      |                              | the patch itself               |
| ``changed_paths`` of attempts;   |                              |                                |
| durations, output digests and    |                              |                                |
| extra metrics of receipts;       |                              |                                |
| stops, niches                    |                              |                                |
+----------------------------------+------------------------------+--------------------------------+
| Transcripts, trajectories, board | other files                  | No: never opened               |
+----------------------------------+------------------------------+--------------------------------+
| Journal contents                 | journals                     | No: counted for information,   |
|                                  |                              | no metric uses them            |
+----------------------------------+------------------------------+--------------------------------+

Times and orders are listed on their own, because one file can move them without touching any
amount or id. Differences up to 1 s are tolerated unless the table says otherwise.

+----------------------------------+------------------------------+--------------------------------+
| Time or order that feeds a       | Checked against              | If it does not fit             |
| metric                           |                              |                                |
+==================================+==============================+================================+
| Run start, status.json           | Confirmed by the same time   | Not confirmed: times withheld. |
|                                  | in the snapshot, or by a     | Otherwise excluded             |
|                                  | telemetry start within 1 s.  |                                |
|                                  | The telemetry start,         |                                |
|                                  | attempts and receipts may    |                                |
|                                  | not be earlier               |                                |
+----------------------------------+------------------------------+--------------------------------+
| Run end, status.json             | Confirmed by the same time   | Not confirmed: times withheld. |
|                                  | in the snapshot, or by a     | Otherwise excluded             |
|                                  | telemetry finish within 1 s. |                                |
|                                  | The run start, attempts and  |                                |
|                                  | receipts may not be later    |                                |
+----------------------------------+------------------------------+--------------------------------+
| Telemetry start and finish,      | Status clock. The finish may | Over 33 s from the status      |
| which are delivery times         | land on either side of the   | clock: times withheld. Start   |
|                                  | final status. Attempts and   | before status start, or late   |
|                                  | receipts may not be later    | evidence: excluded             |
|                                  | than the finish              |                                |
+----------------------------------+------------------------------+--------------------------------+
| Delivery times of ``llm.turn``,  | Telemetry start and finish,  | Excluded                       |
| ``witness.screen`` and           | not the status clock. Other  |                                |
| ``oracle.verdict``               | events are not bounded       |                                |
+----------------------------------+------------------------------+--------------------------------+
| Receipt time, ``verified_at``. A | Not before its attempt was   | Before its attempt: times      |
| promotion is dated by the last   | created or the status start. | withheld. Otherwise excluded   |
| check in its batch               | Not after its verdict event, |                                |
|                                  | the status end or the        |                                |
|                                  | telemetry finish             |                                |
+----------------------------------+------------------------------+--------------------------------+
| Order of the checks in a batch,  | times of its distinct        | Times withheld                 |
| one after another                | receipts, without tolerance  |                                |
+----------------------------------+------------------------------+--------------------------------+
| Attempt creation time            | The attempt id covers it.    | Wrong id: ledger refused.      |
|                                  | Not before the last receipt  | Before its seed: times         |
|                                  | of its seed. Not outside the | withheld. Outside the run:     |
|                                  | run, as for receipts         | excluded                       |
+----------------------------------+------------------------------+--------------------------------+
| Verdict event time. Used only    | Not before its receipts. Not | Before its receipts: excluded. |
| when the last check repeats an   | after the creation of an     | Otherwise: time withheld       |
| earlier receipt, which hides its | attempt seeded by it. No     |                                |
| time                             | sign of late delivery: a     |                                |
|                                  | stamp that goes back, a      |                                |
|                                  | finish after the status end, |                                |
|                                  | or evidence before the       |                                |
|                                  | telemetry start              |                                |
+----------------------------------+------------------------------+--------------------------------+
| Event order within an episode    | Session start, model turns   | Spend curve withheld           |
|                                  | by number, session end,      |                                |
|                                  | numbered port turns, then    |                                |
|                                  | ``oracle.started`` and       |                                |
|                                  | ``witness.screen``, verdict, |                                |
|                                  | completion. Only events that |                                |
|                                  | are present and name their   |                                |
|                                  | episode. Port turns continue |                                |
|                                  | the numbering, up to the     |                                |
|                                  | leg's stale_port_attempted.  |                                |
|                                  | The first may skip one for   |                                |
|                                  | a failed model call. A lost  |                                |
|                                  | turn with no cost can thus   |                                |
|                                  | go unnoticed. A failed port  |                                |
|                                  | call can leave room for a    |                                |
|                                  | session turn moved past      |                                |
|                                  | session end.                 |                                |
+----------------------------------+------------------------------+--------------------------------+
| Event order across episodes      | The first recorded model     | Spend curve withheld           |
|                                  | turn of a seeded episode     |                                |
|                                  | follows the verdict on its   |                                |
|                                  | seed, when both are present. |                                |
|                                  | For a positive leg count of  |                                |
|                                  | stale_rebase_merged or       |                                |
|                                  | stale_port_succeeded, check  |                                |
|                                  | the first of oracle start,   |                                |
|                                  | screen or completion.        |                                |
|                                  | No turn of that episode is   |                                |
|                                  | compared with any seed's     |                                |
|                                  | verdict, even if the merge   |                                |
|                                  | went unused. Session start   |                                |
|                                  | is not compared.             |                                |
+----------------------------------+------------------------------+--------------------------------+
| Ledger publication order         | Each decision's score to     | Ledger refused                 |
|                                  | beat. Swapping batches that  |                                |
|                                  | promoted nothing is not      |                                |
|                                  | noticed, and changes no      |                                |
|                                  | metric                       |                                |
+----------------------------------+------------------------------+--------------------------------+

Trusted, because no second record exists: a receipt time between the creation of its attempt, or
the check before it, and its verdict event, or the end of the run if that event was dropped; the
delivery time of a verdict when a late queue left none of the signs above; how the events of
unrelated episodes interleave, since episodes may run in parallel; and how an episode's spend
divides over its model turns. The receipt time is the field ``verified_at``. No signature covers
it, and the receipt id leaves it out, so a change inside that window is not detected.

These checks catch damage and mixed-up files. They cannot detect a change to a value listed as
trusted, or a forgery that changes every record consistently: ids are content hashes, not
signatures.
"""

from __future__ import annotations

import errno
import json
import math
import os
import random
import re
import sqlite3
import stat
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from itertools import accumulate, combinations, combinations_with_replacement
from pathlib import Path
from statistics import fmean
from typing import Final, Literal, cast

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerError,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    attempt_id_matches_content,
    canonical_sha256,
    receipt_id_matches_content,
    sha256_text,
)
from swarmlab.contracts._telemetry_text import TelemetryScrubError, scrub_telemetry_text
from swarmlab.contracts.invariants import TrustedPubkeys, receipt_binding_matches
from swarmlab.contracts.ledger_db import DB_NAME, SCHEMA_VERSION, STOP_SCHEMA_VERSION
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.contracts.telemetry_stream import UNTRACKED, StreamCheck
from swarmlab.core.map_elites import describe_unified_diff
from swarmlab.core.relay import witnessed_median
from swarmlab.rsi import _bounded
from swarmlab.rsi.bakeoff import paired_test
from swarmlab.rsi.promotion_gate import MIN_PAIRED_OBSERVATIONS

__all__ = [
    "METRICS",
    "AnalysisInputError",
    "Comparison",
    "Episodes",
    "Method",
    "Metric",
    "Report",
    "RunInput",
    "RunReport",
    "analyze",
    "discover_runs",
    "render_json",
    "render_markdown",
]

SCHEMA: Final = "swarmlab.coord-diagnostics.v1"
ALPHA: Final = 0.05
# ``paired_test`` in rsi/bakeoff.py enumerates every sign flip up to this many nonzero pairs,
# then samples. It does not export these numbers, so a test holds them to its behaviour.
SIGN_FLIP_EXACT_MAX: Final = 16
SIGN_FLIP_DRAWS: Final = 20_000
# Ten pairs already have 92,378 distinct resamples.
BOOTSTRAP_EXACT_MAX: Final = 10
BOOTSTRAP_DRAWS: Final = 2000
SEED: Final = 0

MAX_DB_BYTES: Final = 256 * 1024 * 1024
MAX_FIELD_BYTES: Final = 16 * 1024 * 1024
MAX_ROWS: Final = 500_000
MAX_SQL_TICKS: Final = 1_000_000  # Progress callbacks, one per 1000 SQLite steps.
MAX_STATUS_BYTES: Final = 16 * 1024 * 1024
MAX_LOG_BYTES: Final = 16 * 1024 * 1024
MAX_JOURNAL_BYTES: Final = 64 * 1024 * 1024
MAX_ENTRIES: Final = 4096
MAX_TEXT: Final = 160

LEDGER_PATHS: Final = (f"ledger/{DB_NAME}", DB_NAME)
TELEMETRY_PATHS: Final = ("telemetry.sqlite", "telemetry.sqlite3", "telemetry.db")
STATUS_PATHS: Final = ("status.json",)
SNAPSHOT_PATHS: Final = ("status.json.runs",)
LOG_PATHS: Final = ("fleet_runner.log",)
JOURNAL_PATHS: Final = ("journals", "journal")
_ARTIFACTS: Final = (*LEDGER_PATHS, *TELEMETRY_PATHS, *STATUS_PATHS, *LOG_PATHS, *JOURNAL_PATHS)

# Same verdicts as cluster/fleet_board.py FAILURE_VERDICTS, which rsi may not import.
_DEAD_END_VERDICTS: Final = frozenset(
    {Verdict.FAIL, Verdict.REJECTED_HOSTILE, Verdict.REJECTED_VACUOUS}
)
_COMPLETE: Final = "episodes complete"
_NORMAL_STOPS: Final = frozenset({_COMPLETE, "cluster budget exhausted"})
# The runner also says this when the budget left over is too small for another call.
_NO_CALL_FITS: Final = "budget exhausted before first call"
# Outcome keys in ``FleetSummary.verdicts``: episodes the runner always counts as errors, and
# patches that were judged.
_BROKEN: Final = ("worker_error", "llm_error", "error", "timeout")
_JUDGED: Final = ("pass", "fail", "rejected_hostile", "rejected_vacuous")
# ``rollout_id`` in cluster/fleet_runner.py: run id, random id of the process, episode number.
_LEG_ID: Final = re.compile(r"(.+)-([0-9a-f]{8})-[0-9]{6,}")
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_FLOORS: Final = {
    "limited": EvidenceLevel.LIMITED,
    "replicated": EvidenceLevel.REPLICATED,
    "verified_oracle": EvidenceLevel.VERIFIED_ORACLE,
}
# Both sides are rounded to eight decimals before they are stored.
_USD_TOLERANCE: Final = 1e-6
_CLOCK_SLACK_S: Final = 1.0
# Telemetry stamps an event when its writer thread takes it from the queue, never earlier than it
# happened. After its final status the runner waits up to 2 s for a lock and 30 s for that thread.
# A wider gap between the two clocks, at either end, leaves the length of the run in doubt.
_CLOCK_GAP_S: Final = 32.0
# Order in which one episode emits its events, by event name and phase.
_STEPS: Final[dict[tuple[str, str | None], int]] = {
    ("vm.session", "started"): 0,
    ("llm.turn", None): 1,
    ("vm.session", "deleted"): 2,
    ("oracle.started", None): 3,
    ("witness.screen", None): 3,
    ("oracle.verdict", None): 4,
    ("leg.completed", None): 5,
}
# How an episode can end after a patch was screened but not submitted.
_SCREENED_STOPS: Final = {False: ("screen_rejected", "worker_error"), True: ("worker_error",)}

type Record = dict[str, object]
type Better = Literal["problem", "higher", "lower"]
type Conclusion = Literal[
    "insufficient_pairs", "withheld", "no_significant_difference", "difference_detected"
]


@dataclass(frozen=True)
class MetricSpec:
    title: str
    better: Better
    definition: str
    settings: str = ""


PRIMARY: Final = "best_score"
TIME: Final = "time_to_frontier_s"
METRICS: Final[dict[str, MetricSpec]] = {
    PRIMARY: MetricSpec(
        "Best verified score",
        "problem",
        "Last promoted Witness score, or the baseline when nothing was promoted.",
    ),
    TIME: MetricSpec(
        "Time to frontier (s)",
        "lower",
        "Wall-clock seconds from the start of the runner to the check that completed the first "
        "promoted score at or beyond the target. "
        "A run that never got there is censored at its own length. Arms are compared only by which "
        "was sooner; an order that censoring hides counts as a tie.",
        "--concurrency, --board-scope, --handoff",
    ),
    "score_at_matched_spend": MetricSpec(
        "Score at matched spend",
        "problem",
        "Best verified score by the time the run had spent what the cheapest comparable arm in its "
        "block spent in total.",
    ),
    "score_per_dollar": MetricSpec(
        "Improvement per USD", "higher", "Improvement over the baseline divided by total USD."
    ),
    "duplicate_patch_rate": MetricSpec(
        "Duplicate-patch rate",
        "lower",
        "Proposals whose patch is byte-identical to an earlier one in the same run, over all "
        "proposals that the Witness screened or judged.",
        "--board-scope, --handoff, --niche-archive",
    ),
    "dead_end_repeat_rate": MetricSpec(
        "Dead-end repeat rate",
        "lower",
        "Attempts that repeat an earlier failure in the same run (same verdict, files and reason "
        "with numbers and hashes masked), over all finished episodes. Screen rejections have no "
        "receipt and are not counted.",
        "--board-scope, --handoff",
    ),
    "witness_wait_fraction": MetricSpec(
        "Witness wait fraction",
        "lower",
        "Admission queue time over queue time plus verification time.",
        "--witness-host, --witness-concurrency, --witness-admission-limit",
    ),
}

NOTES: Final = (
    "Directory names are assumed: no code at 0801e14 creates a solo-vs-swarm run.",
    "Promotion policy (noise floor, minimum delta, quorum) is not reliably recorded in run "
    "artifacts, so a difference between arms cannot be detected here.",
    "Block labels are the operator's statement that the runs were launched as a matched set. "
    "Problem, baseline, budget cap and evidence floor are checked. Models, random seeds, "
    "concurrency and other settings are not.",
    "Blocks that use different problem specs are not pooled. Analyze each problem on its own.",
    "A run that submitted nothing has no problem spec in its ledger, so it cannot be paired. Newer "
    "runs record problem_digest in status.json, which can contradict a spec but not replace one.",
    "Only arms that can be paired within a block set its matched spend and, unless a fixed target "
    "was given, its frontier target.",
    "The runner can drop a telemetry event before storing it. With gap tracking that leaves a gap "
    "in the sequence numbers as soon as another event is stored, and the run is excluded. Without "
    "it a loss leaves no gap, so such a run carries a warning. There, a lost promotion removes the "
    "spend curve, and its time if its last check repeats an earlier receipt. A lost paid model "
    "turn removes the dollar metrics, and the lost screen of a patch that was never submitted the "
    "duplicate rate. If every event that names such a patch was lost and its episode ended in a "
    "worker error, the patch is left out of the rate and nothing shows it. No metric needs a lost "
    "verdict that promoted nothing. None of these excludes the run. A missing start or finish "
    "does.",
    "A promotion is dated by the receipt of its last check. Older runs store equal receipts once, "
    "with the time of the first. If the last check repeats one, only the delivery time of the "
    "telemetry event shows when it finished, and a queue delay that left no other trace can make "
    "that time late.",
    "A receipt time (verified_at) is trusted when it lies between the creation of its attempt, or "
    "the check before it, and its verdict event, or the end of the run if that event was lost. No "
    "signature covers it and the receipt id leaves it out, so a change inside that window is not "
    "detected. How unrelated episodes interleave, and how an episode's spend divides over its "
    "model turns, is trusted as telemetry recorded it.",
    "The records are cross-checked, not authenticated. A forgery that changes all of them "
    "consistently is not detected.",
    "Broken episodes ended in an error or timeout. A run where only some broke still pairs: "
    "compare the counts beside each comparison before trusting it.",
    f"Sign-flip p-values are exact up to {SIGN_FLIP_EXACT_MAX} nonzero pairs and bootstrap "
    f"intervals up to {BOOTSTRAP_EXACT_MAX} pairs. Larger samples are simulated with a fixed seed "
    "and labelled so. Exact means every resample is counted, not that a 95% interval covers the "
    "true mean 95% of the time with few pairs.",
    "p-values are two-sided sign-flip tests, Holm-adjusted over the three arm comparisons of one "
    "metric. They are not adjusted across metrics: only the best verified score can name a "
    "winner, the rest are exploratory.",
)


class AnalysisInputError(ValueError):
    """The request itself is unusable. The message never quotes file contents."""


class _Unavailable(ValueError):
    """One artifact cannot be used. The message is fixed text, safe to report."""


_READ_ERRORS = (
    OSError,
    sqlite3.Error,
    ValueError,
    KeyError,
    LedgerError,
    RecursionError,
    OverflowError,
)


@dataclass(frozen=True)
class RunInput:
    block: str
    arm: str
    path: Path


@dataclass(frozen=True)
class Metric:
    value: float | None
    reason: str | None = None
    detail: dict[str, float] = field(default_factory=dict[str, float])


@dataclass(frozen=True)
class CurvePoint:
    spent_usd: float
    best_score: float


@dataclass(frozen=True)
class RunReport:
    block: str
    arm: str
    usable: bool
    exclusions: tuple[str, ...]
    warnings: tuple[str, ...]
    run_id: str | None
    problem_id: str | None
    problem_sha256: str | None
    stop_reason: str | None
    concurrency: int | None
    episodes_finished: int | None
    episodes_broken: int | None
    attempts_submitted: int | None
    elapsed_s: float | None
    budget_cap_usd: float | None
    recorded_spend_usd: float | None
    cost_basis: str | None
    baseline_score: float | None
    promotions: int | None
    frontier: Literal["reached", "censored", "unavailable"]
    frontier_target: float | None
    censored_at_s: float | None
    metrics: dict[str, Metric]
    score_vs_budget: tuple[CurvePoint, ...]
    score_vs_budget_reason: str | None
    exec_journal: dict[str, int] | None


@dataclass(frozen=True)
class Unpaired:
    block: str
    reason: str


@dataclass(frozen=True)
class Method:
    """How a statistic was computed. ``draws`` and ``seed`` are set only when simulated."""

    kind: Literal["exact", "simulated"]
    pairs: int
    draws: int | None = None
    seed: int | None = None


@dataclass(frozen=True)
class Episodes:
    """Broken and total episode counts over some runs of one arm."""

    broken: int
    total: int


@dataclass(frozen=True)
class Comparison:
    metric: str
    first: str
    second: str
    exploratory: bool
    pairs: int
    first_better: int
    second_better: int
    ties: int
    first_episodes: Episodes
    second_episodes: Episodes
    mean_advantage: float | None
    bootstrap_ci95: tuple[float, float] | None
    bootstrap_method: Method | None
    p_value: float | None
    p_method: Method | None
    p_holm: float | None
    conclusion: Conclusion
    explanation: str
    winner: str | None
    unpaired: tuple[Unpaired, ...]


@dataclass(frozen=True)
class ArmSummary:
    arm: str
    runs: int
    usable_runs: int
    runs_without_submission: int
    # Over all runs. Each comparison has the counts for the runs it paired.
    episodes: Episodes
    frontier_reached: int
    frontier_censored: int
    means: dict[str, Metric]


@dataclass(frozen=True)
class Report:
    schema: str
    direction: str | None
    target: float | None
    target_rule: str
    pairing_unit: str
    min_pairs: int
    alpha: float
    arms: tuple[ArmSummary, ...]
    winner: str | None
    notices: tuple[str, ...]
    comparisons: tuple[Comparison, ...]
    runs: tuple[RunReport, ...]
    warnings: tuple[str, ...]
    notes: tuple[str, ...] = NOTES


# ---------------------------------------------------------------------------
# Untrusted text
# ---------------------------------------------------------------------------


def _clean(text: str) -> str:
    """One printable line without credentials, home paths or private addresses."""
    if len(text) > MAX_TEXT * 64:
        return "[text too long]"  # Cutting first could leave half a secret unrecognized.
    folded = unicodedata.normalize("NFKC", text)
    # Drop invisible characters first, so they cannot split a secret past the scrubber.
    visible = "".join(c if c.isprintable() else " " if c.isspace() else "" for c in folded)
    try:
        scrubbed = scrub_telemetry_text(" ".join(visible.split()))[0]
    except TelemetryScrubError:
        return "[REDACTED]"
    return scrubbed if len(scrubbed) <= MAX_TEXT else scrubbed[: MAX_TEXT - 3] + "..."


def _md(text: str) -> str:
    """Escape cleaned text: no markup, HTML, table breaks, mentions or automatic links."""
    escaped = re.sub(r"([\\`*_\[\]|~])", r"\\\1", text.replace("&", "&amp;"))
    for raw, entity in (("<", "&lt;"), (">", "&gt;"), ("@", "&#64;"), ("://", ":&#47;&#47;")):
        escaped = escaped.replace(raw, entity)
    return re.sub(r"(?i)(www)\.", r"\1&#46;", escaped)


# ---------------------------------------------------------------------------
# Bounded, read-only input
# ---------------------------------------------------------------------------


_DIR_FLAGS: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _mode(name: str, parent: int | None) -> int:
    return os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode


def _open_at(name: str, flags: int, parent: int | None) -> int:
    """Open one path component without following a symlink."""
    try:
        return os.open(name, flags, dir_fd=parent)
    except OSError as exc:
        # Linux reports a symlink as ENOTDIR when O_DIRECTORY is set. This only picks the message.
        if exc.errno in (errno.ELOOP, errno.ENOTDIR) and stat.S_ISLNK(_mode(name, parent)):
            raise _Unavailable("path contains a symlink") from None
        raise


@contextmanager
def _open_dir(path: Path | str, parent: int | None = None) -> Generator[int]:
    """Hold a directory open, reached one component at a time, below ``parent`` if given.

    Reads go through the descriptor, so swapping a directory for a symlink cannot redirect them.
    """
    path = Path(path) if parent is not None else Path(path).absolute()
    fd = _open_at(path.anchor or ".", _DIR_FLAGS, parent)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = _open_at(part, _DIR_FLAGS, fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _open_file(name: str, parent: int) -> int:
    """Open a regular file. A FIFO neither blocks nor passes."""
    fd = _open_at(name, _FILE_FLAGS, parent)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _Unavailable("not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _present(name: str, parent: int) -> bool:
    """Whether anything is there, including what cannot be used, such as a symlink."""
    path = Path(name)
    try:
        with _open_dir(path.parent, parent) as directory:
            _mode(path.name, directory)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, _Unavailable):
        return True
    return True


def _find(run: int, names: Sequence[str], label: str) -> str:
    found = [name for name in names if _present(name, run)]
    if not found:
        raise _Unavailable(f"no {label} found")
    if len(found) > 1:
        raise _Unavailable(f"more than one {label} found")
    return found[0]


def _reject_constant(_: str) -> object:
    raise ValueError("non-finite number")


def _record(value: object) -> Record:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return cast(Record, value)


def _unique(pairs: list[tuple[str, object]]) -> Record:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("repeated key")
    return out


def _parse(raw: str | bytes) -> object:
    """Strict JSON: UTF-8, finite numbers and no repeated keys."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return json.loads(
        text,
        parse_float=_bounded.finite,
        parse_constant=_reject_constant,
        object_pairs_hook=_unique,
    )


def _loads(raw: str | bytes) -> Record:
    return _record(_parse(raw))


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < 2**53 else None


def _amount(value: object) -> float | None:
    number = _number(value)
    return number if number is not None and number >= 0 else None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _need[T](value: T | None) -> T:
    if value is None:
        raise ValueError("missing or invalid field")
    return value


def _tail(name: str, parent: int, limit: int) -> tuple[bytes, bool]:
    """Last ``limit`` bytes from the first complete line, and whether anything was cut."""
    with _bounded.regular(_open_file(name, parent), "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        cut = size > limit
        if cut:
            stream.seek(size - limit)
        data = stream.read(limit)
    return (data.partition(b"\n")[2] if cut else data), cut


def _database_image(run: int, name: str) -> bytearray:
    """Contents of a quiescent database file."""
    path = Path(name)
    with _open_dir(path.parent, run) as parent:

        def refuse_sidecars() -> None:
            sidecars = (f"{path.name}{suffix}" for suffix in ("-wal", "-shm", "-journal"))
            if any(_present(sidecar, parent) for sidecar in sidecars):
                raise _Unavailable("database is still open or was not closed cleanly")

        refuse_sidecars()
        with _bounded.regular(_open_file(path.name, parent), "rb") as stream:
            before = os.fstat(stream.fileno())
            if before.st_size > MAX_DB_BYTES:
                raise _Unavailable("database is over the size limit")
            if not before.st_size:
                raise _Unavailable("database is empty")
            image = bytearray(stream.read(before.st_size + 1))
            after = os.fstat(stream.fileno())
        refuse_sidecars()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or (
        len(image) != before.st_size
    ):
        raise _Unavailable("database changed while it was being read")
    return image


@contextmanager
def _database(run: int, name: str, tables: Sequence[str]) -> Generator[sqlite3.Connection]:
    """Open an in-memory copy of a quiescent database, so that no file is created or changed.

    SQLite can only open a path, which it would resolve again, so it is given the bytes read
    through the pinned directory. A copy has no WAL, so a database with sidecars is refused.
    """
    image = _database_image(run, name)
    # The telemetry store uses WAL, which SQLite cannot open in memory. These two header bytes
    # only name the journal mode. Without a WAL file the main file is complete.
    if image.startswith(b"SQLite format 3\0") and image.startswith(b"\2\2", 18):
        image[18:20] = b"\1\1"
    with closing(sqlite3.connect(":memory:")) as db:
        # SQLite can be built without it, and then the method does not exist.
        deserialize = getattr(db, "deserialize", None)
        if not callable(deserialize):
            raise _Unavailable("sqlite3 build lacks deserialize support")
        deserialize(image)
        del image
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_FIELD_BYTES)
        ticks = iter(range(MAX_SQL_TICKS))
        db.set_progress_handler(lambda: int(next(ticks, None) is None), 1000)
        listed = db.execute(
            "SELECT name FROM pragma_table_list WHERE schema='main' AND type='table'"
        )
        real = {str(row[0]) for row in listed}
        if not real.issuperset(tables):
            raise _Unavailable("database does not have the expected tables")
        yield db


def _limited(rows: Iterable[tuple[object, ...]]) -> Generator[tuple[object, ...]]:
    # A partial read would give wrong totals, so an oversized table is refused, not cut.
    for index, row in enumerate(rows):
        if index >= MAX_ROWS:
            raise _Unavailable("database is over the row limit")
        yield row


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Promotion:
    attempt_id: str
    score: float
    verified_at: float
    # Whether the last check has a receipt of its own. Equal receipts share one record, which keeps
    # the time of the first. Receipts that name their Witness run are never equal.
    exact_time: bool


@dataclass(frozen=True)
class _Publication:
    verdict: str
    # What oracle.verdict says about this batch when its evidence floor is known.
    event: Record
    last_receipt: float


@dataclass
class _Ledger:
    problem: ProblemSpec | None = None
    baseline: float | None = None
    promotions: list[_Promotion] = field(default_factory=list[_Promotion])
    patches: dict[str, str] = field(default_factory=dict[str, str])
    parents: dict[str, str | None] = field(default_factory=dict[str, str | None])
    dead_ends: list[str] = field(default_factory=list[str])
    # Creation times of attempts, which their ids cover, and times of receipts.
    created: dict[str, float] = field(default_factory=dict[str, float])
    receipt_times: list[float] = field(default_factory=list[float])
    time_error: str | None = None
    publications: list[tuple[str, _Publication]] = field(
        default_factory=list[tuple[str, _Publication]]
    )
    # Scored receipts above LIMITED whose signing key nobody vouched for.
    unpinned: set[str] = field(default_factory=set[str])


def _candidate(
    problem: ProblemSpec,
    attempt: Attempt,
    samples: Sequence[VerificationReceipt],
    floor: EvidenceLevel,
    trusted_pubkeys: TrustedPubkeys | None = None,
) -> float | None:
    """Median score of a batch whose records all meet the evidence floor.

    Whatever the floor, a receipt above ``LIMITED`` needs a valid Witness signature and hostile
    proof, and a receipt with any signature or hostile field must verify in full. Unsigned
    ``LIMITED`` receipts count, unless ``trusted_pubkeys`` is given: then one of those keys must
    have signed each receipt. The base, patch and verifier command must match the submission.
    Nonces are not checked, so a score from here is not fully attested.
    """
    values: list[float] = []
    for r in samples:
        if (
            r.verdict is not Verdict.PASS
            or r.attempt_id != attempt.attempt_id
            or r.problem_id != problem.problem_id
            or attempt.problem_id != problem.problem_id
            or r.metric_value is None
            or not math.isfinite(r.metric_value)
            or not r.security_acceptance
            or r.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER
            or r.evidence_level < floor
            or r.environment_digest != samples[0].environment_digest
            or not receipt_binding_matches(r, problem, attempt)
            or not receipt_evidence_supported(r, trusted_pubkeys=trusted_pubkeys)
        ):
            return None
        values.append(r.metric_value)
    minimize = problem.verifier.direction is MetricDirection.MINIMIZE
    return witnessed_median(values, minimize=minimize) if values else None


_VOLATILE = re.compile(r"0x[0-9a-f]+|\b[0-9a-f]{12,}\b|\d+(?:\.\d+)?")


def _dead_end(receipt: VerificationReceipt, paths: Sequence[str], patch_sha256: str) -> str:
    reason = " ".join((receipt.failure_reason or "").lower().split())
    # Without a reason only the same patch is known to be the same failure.
    cause = _VOLATILE.sub("#", reason) if reason else f"patch {patch_sha256}"
    return canonical_sha256([receipt.verdict.value, sorted(set(paths)), cause])


def _read_ledger(
    run: int, floor: EvidenceLevel, trusted_pubkeys: TrustedPubkeys | None = None
) -> _Ledger:
    out = _Ledger()
    paths: dict[str, tuple[str, ...]] = {}
    attempts: dict[str, Attempt] = {}
    receipts: dict[str, VerificationReceipt] = {}
    used: set[str] = set()
    bases: set[tuple[str, str]] = set()
    source = _find(run, LEDGER_PATHS, "ledger database")
    with _database(run, source, ("meta", "records", "batches")) as db:
        version = db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
        if version is None or version[0] not in (SCHEMA_VERSION, STOP_SCHEMA_VERSION):
            raise _Unavailable("unsupported ledger schema")
        for kind, key, body in _limited(
            db.execute("SELECT kind, id, body FROM records ORDER BY kind, id")
        ):
            if not isinstance(key, str) or not isinstance(body, bytes):
                raise _Unavailable("invalid ledger record")
            name = Path(f"{kind}/{key}.json")
            if kind == "problems":
                if out.problem is not None:
                    raise _Unavailable("run covers more than one problem")
                out.problem = LedgerStore.decode(name, body, ProblemSpec)
                matches = out.problem.problem_id == key
            elif kind == "attempts":
                attempt = LedgerStore.decode(name, body, Attempt)
                matches = attempt.attempt_id == key and attempt_id_matches_content(attempt)
                bases.add((attempt.problem_id, attempt.base_sha))
                attempts[key] = attempt
                out.patches[key] = sha256_text(attempt.patch_diff)
                out.parents[key] = attempt.parent_attempt_id
                out.created[key] = attempt.created_at.timestamp()
                paths[key] = describe_unified_diff(attempt.patch_diff).touched_paths
            elif kind == "receipts":
                receipt = LedgerStore.decode(name, body, VerificationReceipt)
                matches = receipt.receipt_id == key and receipt_id_matches_content(receipt)
                receipts[key] = receipt
            else:
                matches = False
            if not matches:
                raise _Unavailable("ledger record does not match its identifier")
        rows = list(
            _limited(
                db.execute(
                    "SELECT problem_id, attempt_id, receipt_ids, decision FROM batches ORDER BY seq"
                )
            )
        )
    problem = out.problem
    if problem is None:
        if rows or out.patches or receipts:
            raise _Unavailable("ledger evidence has no problem record")
        return out
    if bases - {(problem.problem_id, problem.base_sha)}:
        raise _Unavailable("ledger attempts belong to another problem or base commit")
    out.receipt_times = [r.verified_at.timestamp() for r in receipts.values()]
    out.baseline = best = problem.baseline_metric
    sign = 1 if problem.verifier.direction is MetricDirection.MAXIMIZE else -1
    for index, (problem_id, attempt_id, raw_ids, raw_decision) in enumerate(rows):
        ids = _parse(str(raw_ids))
        if (
            not isinstance(attempt_id, str)
            or attempt_id not in out.patches
            or problem_id != problem.problem_id
            or not isinstance(ids, list)
            or not ids
        ):
            raise _Unavailable("invalid ledger publication")
        samples = [r for i in cast(list[object], ids) if (r := receipts.get(str(i))) is not None]
        if len(samples) != len(cast(list[object], ids)) or any(
            (r.attempt_id, r.problem_id) != (attempt_id, problem_id) for r in samples
        ):
            raise _Unavailable("ledger publication does not match its receipts")
        used.update(r.receipt_id for r in samples)
        # The receipt that record_live_attempt in harness/live_agent.py reports.
        score = _candidate(problem, attempts[attempt_id], samples, floor, trusted_pubkeys)
        if score is not None and trusted_pubkeys is None:
            out.unpinned.update(
                r.receipt_id for r in samples if r.evidence_level > EvidenceLevel.LIMITED
            )
        judged = next(
            (r for r in samples if r.verdict is not Verdict.PASS),
            next((r for r in samples if score is not None and r.metric_value == score), samples[0]),
        )
        if judged.verdict in _DEAD_END_VERDICTS:
            out.dead_ends.append(_dead_end(judged, paths[attempt_id], out.patches[attempt_id]))
        decision = _loads(str(raw_decision))
        if type(decision.get("promoted")) is not bool:
            raise _Unavailable("ledger publication has no recorded promotion decision")
        # The runner makes the checks of a batch one after another and records them in that order.
        checked = [r.verified_at.timestamp() for r in {r.receipt_id: r for r in samples}.values()]
        if checked != sorted(checked):
            out.time_error = "the checks of a patch are dated out of order"
        last_receipt = max(checked)
        reference = decision["reference"]
        reference = None if reference is None else _need(_number(reference))
        if index == 0 and best is None:
            # The runner's fallback baseline is not stored elsewhere.
            out.baseline = best = reference
        elif reference != best:
            raise _Unavailable("ledger decisions disagree about the score to beat")
        event: Record = {
            "promoted": decision["promoted"],
            "verdict": judged.verdict.value,
            "replicates": len(samples),
            "median": score,
            "receipt_id": judged.receipt_id,
            "metric_value": judged.metric_value,
            "evidence_level": int(judged.evidence_level),
            "security_acceptance": judged.security_acceptance,
        }
        out.publications.append(
            (attempt_id, _Publication(judged.verdict.value, event, last_receipt))
        )
        if not decision["promoted"]:
            continue
        # The decision applied the run's own policy. Check it still stands on the evidence.
        if score is None or (best is not None and sign * score <= sign * best):
            raise _Unavailable("recorded promotion is not supported by its receipts")
        best = score
        out.promotions.append(
            _Promotion(
                attempt_id,
                score,
                last_receipt,
                samples[-1] not in samples[:-1],
            )
        )
    if {attempt_id for attempt_id, _ in out.publications} != out.patches.keys():
        raise _Unavailable("ledger attempts were never published")
    if used != receipts.keys():
        raise _Unavailable("ledger holds receipts that no publication uses")
    finished = {attempt_id: item.last_receipt for attempt_id, item in out.publications}
    if out.time_error:
        return out
    if any(
        r.verified_at.timestamp() < out.created[r.attempt_id] - _CLOCK_SLACK_S
        for r in receipts.values()
    ):
        out.time_error = "a receipt is dated before its attempt was created"
    elif any(
        parent in finished and out.created[key] < finished[parent] - _CLOCK_SLACK_S
        for key, parent in out.parents.items()
    ):
        out.time_error = "an attempt is dated before the evidence for its seed"
    return out


# ---------------------------------------------------------------------------
# Telemetry, status, log and journals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Leg:
    """Identity of one finished episode."""

    leg_id: str
    attempt: str | None
    stop: str
    seed: str | None
    # Compared in _settle_cost, because a wrong amount is no doubt about identity.
    spent: float = field(compare=False)


@dataclass(frozen=True)
class _Summary:
    """The type-checked part of ``FleetSummary.to_dict`` that this module uses."""

    started: int
    finished: int
    submitted: int
    cost: float
    stop: str
    # Episodes that ended in an error or timeout, as the runner counted them.
    broken: int
    legs: tuple[_Leg, ...]
    infra: bool
    verdicts: dict[str, int]
    best: dict[str, float | None]
    # Witness queue time, verification time and number of calls.
    wait: tuple[float, float, int] | None

    @property
    def outcome(self) -> tuple[object, ...]:
        return (
            *(self.started, self.finished, self.submitted, self.cost, self.stop, self.legs),
            *(self.broken, self.infra),
        )

    @property
    def published(self) -> dict[str, int]:
        """Verdicts of submitted patches, without episodes that never reached a verdict."""
        return {v.value: n for v in Verdict if (n := self.verdicts.get(v.value))}

    @property
    def attempts(self) -> set[str]:
        return {leg.attempt for leg in self.legs if leg.attempt is not None}

    @property
    def episodes(self) -> set[str]:
        return {leg.leg_id for leg in self.legs}

    @property
    def processes(self) -> set[tuple[str, str]]:
        """Run id and random process id of every episode. One process writes exactly one."""
        found = [_LEG_ID.fullmatch(leg) for leg in self.episodes]
        return {(match[1], match[2]) if match else ("", "") for match in found}

    @property
    def unusable(self) -> bool:
        """Every episode broke. An errored episode can still have submitted a judged patch."""
        judged = any(self.verdicts.get(key) for key in _JUDGED)
        return self.infra or (self.broken >= self.finished > 0 and not judged)

    @property
    def consistent(self) -> bool:
        """The runner books each finished episode once in every one of these counts."""
        # An episode that submitted nothing is booked under its own stop reason.
        silent = Counter(leg.stop for leg in self.legs if leg.attempt is None)
        return (
            len(self.episodes) == len(self.legs) == self.finished
            and silent + Counter(self.published) == +Counter(self.verdicts)
            and sum(self.verdicts.values()) == self.finished >= self.broken
            and self.broken >= sum(self.verdicts.get(key, 0) for key in _BROKEN)
            and sum(self.published.values()) == self.submitted == len(self.attempts)
        )


def _id(raw: Record, key: str) -> str | None:
    """An optional identifier. Absent and null are the same, anything else must be text."""
    value = raw.get(key)
    return None if value is None else _need(_text(value))


def _parse_leg(value: object) -> _Leg:
    raw = _record(value)
    seed = _id(raw, "seed_attempt_id")
    if _id(raw, "parent_attempt_id") != seed:  # LegRecord requires them to be equal.
        raise ValueError("inconsistent lineage")
    return _Leg(
        leg_id=_need(_id(raw, "leg_id")),
        attempt=_id(raw, "attempt_id"),
        stop=_need(_text(raw.get("stop_reason"))),
        seed=seed,
        spent=_need(_amount(raw.get("spent_usd"))),
    )


def _parse_summary(value: object) -> _Summary:
    raw = _record(value)
    stop, legs = raw.get("stop_reason"), raw.get("legs")
    if not isinstance(stop, str) or not isinstance(legs, list):
        raise ValueError("missing or invalid field")
    wait = None
    if "witness_admission" in raw:
        timing = _record(raw["witness_admission"])
        wait = (
            _need(_amount(timing.get("queue_wait_ms"))),
            _need(_amount(timing.get("verify_wall_ms"))),
            _need(_count(timing.get("runs"))),
        )
    return _Summary(
        started=_need(_count(raw.get("episodes_started"))),
        finished=_need(_count(raw.get("episodes_finished"))),
        submitted=_need(_count(raw.get("submitted"))),
        cost=_need(_amount(raw.get("cost_usd"))),
        stop=stop,
        # The runner counts source check timeouts apart from its other errors.
        broken=_need(_count(raw.get("errors"))) + _need(_count(raw.get("scan_timeouts"))),
        legs=tuple(_parse_leg(leg) for leg in cast(list[object], legs)),
        infra=raw.get("infra_error") is True,
        verdicts={k: _need(_count(v)) for k, v in _record(raw.get("verdicts")).items()},
        best={
            k: None if v is None else _need(_number(v)) for k, v in _record(raw.get("best")).items()
        },
        wait=wait,
    )


@dataclass(frozen=True)
class _Status:
    run_id: str
    summary: _Summary
    floor: str | None
    cap: float
    spent: float
    started: float
    updated: float
    mode: str | None
    target: int | None
    target_error: str | None
    concurrency: int | None
    # Hash of the problem spec. Runs from before the runner recorded it have none.
    problem_digest: str | None

    @property
    def fixed(self) -> tuple[object, ...]:
        """What one process writes the same way into every status it saves."""
        return (
            *(self.run_id, self.started, self.mode, self.target, self.target_error),
            *(self.cap, self.floor, self.concurrency),
        )


def _episode_target(raw: Record) -> tuple[int | None, str | None]:
    """The target, and why it cannot be trusted. Only a daemon run has none."""
    mode, value = raw.get("mode"), raw.get("episodes_target")
    if mode == "daemon":
        return None, None if value is None else "status.json gives a daemon run an episode target"
    if mode != "episodes":
        return None, "status.json does not name a known run mode"
    target = _count(value)
    return target, None if target else "episode target is missing or invalid"


def _read_snapshots(run: int) -> tuple[list[str], _Status | None]:
    """Ids of the processes that kept their own copy of status.json, and the copy if only one."""
    with _open_dir(_find(run, SNAPSHOT_PATHS, "process snapshots"), run) as root:
        names, links = _entries(root)
        if links:
            raise _Unavailable("directory contains symlinks")
        only = _read_status(names[0], root) if len(names) == 1 else None
    return [name.removesuffix(".json") for name in names], only


def _read_status(name: str, parent: int) -> _Status:
    data, cut = _tail(name, parent, MAX_STATUS_BYTES)
    if cut:
        raise _Unavailable("status file is over the size limit")
    raw = _loads(data)
    if raw.get("schema") != "swarmlab.fleet-status.v1":
        raise _Unavailable("unsupported status schema")
    # The runner leaves the floor out only for its default, and never when a board is used.
    floor = raw.get("evidence_floor", None if "board" in raw else "limited")
    if "board" in raw and _record(raw["board"]).get("evidence_floor", floor) != floor:
        raise _Unavailable("two different evidence floors")
    digest = _id(raw, "problem_digest")
    if digest is not None and not _SHA256.fullmatch(digest):
        raise _Unavailable("problem_digest is not a SHA-256 digest")
    budget = _record(raw.get("budget"))
    target, target_error = _episode_target(raw)
    return _Status(
        run_id=_need(_text(raw.get("run_id"))),
        summary=_parse_summary(raw.get("summary")),
        floor=floor if isinstance(floor, str) and floor in _FLOORS else None,
        cap=_need(_amount(budget.get("cap_usd"))),
        spent=_need(_amount(budget.get("spent_usd"))),
        started=_need(_iso(raw.get("started_at"))),
        updated=_need(_iso(raw.get("updated_at"))),
        mode=_text(raw.get("mode")),
        target=target,
        target_error=target_error,
        concurrency=_count(raw.get("concurrency")),
        problem_digest=digest,
    )


@dataclass(frozen=True)
class _VerdictEvent:
    seq: int
    when: float
    data: Record


@dataclass(frozen=True)
class _Screen:
    episode: str | None
    patch: str
    escalated: bool


@dataclass
class _Telemetry:
    run_id: str
    started: list[float] = field(default_factory=list[float])
    # Times of model turns, screens and verdicts.
    active: list[float] = field(default_factory=list[float])
    ends_with_finish: bool = False
    check: StreamCheck = field(default_factory=StreamCheck)
    # Identifiers named by any event: problems, episodes, the attempt of an episode, attempts
    # named without an episode, and completed legs.
    problems: set[str] = field(default_factory=set[str])
    episodes: set[str] = field(default_factory=set[str])
    submitted: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    attempts: set[str] = field(default_factory=set[str])
    legs: list[_Leg] = field(default_factory=list[_Leg])
    cap: float | None = None
    finished: list[tuple[float, _Summary]] = field(default_factory=list[tuple[float, _Summary]])
    # USD per episode, and None for a turn that names no episode.
    episode_spend: defaultdict[str | None, float] = field(
        default_factory=lambda: defaultdict[str | None, float](float)
    )
    # Queue and verification time of each Witness call.
    waits: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])
    # Whether a stamp is earlier than the one before it, and whether an episode's events are out
    # of order. One thread stamps and stores every event.
    backwards: bool = False
    disorder: bool = False
    progress: dict[str, tuple[int, int]] = field(default_factory=dict[str, tuple[int, int]])
    late_turns: Counter[str] = field(default_factory=Counter[str])
    first_check: dict[str, int] = field(default_factory=dict[str, int])
    seed_deadline: dict[str, int] = field(default_factory=dict[str, int])
    # Cumulative USD after each model turn, by event order.
    spend: list[tuple[int, float]] = field(default_factory=list[tuple[int, float]])
    sources: Counter[str] = field(default_factory=Counter[str])
    verdicts: dict[str, _VerdictEvent] = field(default_factory=dict[str, _VerdictEvent])
    screens: list[_Screen] = field(default_factory=list[_Screen])


def _collect_ids(out: _Telemetry, data: Record) -> None:
    """Note every problem, episode and attempt that one event names."""
    if (problem := _id(data, "problem_id")) is not None:
        out.problems.add(problem)
    episode, attempt = _id(data, "rollout_id"), _id(data, "attempt_id")
    if data.get("event") == "leg.completed":
        leg = _parse_leg(data)
        out.legs.append(leg)
        episode, attempt = leg.leg_id, leg.attempt
    if episode is not None:
        out.episodes.add(episode)
    if attempt is not None:
        if episode is None:
            out.attempts.add(attempt)
        else:
            out.submitted.add((episode, attempt))
    for key in ("best_attempt_id", "seed_attempt_id", "parent_attempt_id", "replaced_attempt_id"):
        if (named := _id(data, key)) is not None:
            out.attempts.add(named)


def _note_order(out: _Telemetry, seq: int, data: Record) -> None:
    """Hold each episode to the order in which it emits its events. Missing ones are no conflict."""
    name = data.get("event")
    phase = _text(data.get("phase")) if name == "vm.session" else None
    step = _STEPS.get((name, phase)) if isinstance(name, str) else None
    episode = _id(data, "leg_id" if name == "leg.completed" else "rollout_id")
    if step is None or episode is None:
        return
    previous, last = out.progress.get(episode, (step, -1))
    turn = -1
    if name == "llm.turn":
        out.seed_deadline.setdefault(episode, seq)
        number = _count(data.get("turn"))
        turn = last if number is None else number
        if previous == _STEPS["vm.session", "deleted"]:
            # A port is a separate conversation after deletion. Its allowance
            # is only known once this episode's completion arrives.
            # A failed final model call advances the loop counter without a turn event.
            limit = last + (2 if not out.late_turns[episode] else 1)
            out.disorder |= last < 0 or number is None or not last < number <= limit
            out.late_turns[episode] += 1
            step = previous
    elif name == "vm.session" and phase == "deleted":
        turn = last
    elif name in ("oracle.started", "witness.screen"):
        out.first_check.setdefault(episode, seq)
    elif name == "leg.completed":
        attempts = _count(data.get("stale_port_attempted"))
        ports = _count(data.get("stale_port_succeeded"))
        merges = _count(data.get("stale_rebase_merged"))
        if attempts is not None and ports is not None and merges is not None and ports <= attempts:
            out.disorder |= out.late_turns.pop(episode, 0) > attempts
            if merges or ports:
                # The final seed may have been chosen after the session.
                out.seed_deadline[episode] = out.first_check.get(episode, seq)
    out.disorder |= (step, turn) < (previous, last)
    out.progress[episode] = step, turn


def _read_telemetry(run: int) -> _Telemetry:
    source = _find(run, TELEMETRY_PATHS, "telemetry database")
    with _database(run, source, ("runs", "events")) as db:
        runs = db.execute(
            "SELECT run_id FROM runs UNION SELECT run_id FROM events LIMIT 2"
        ).fetchall()
        if len(runs) != 1:
            raise _Unavailable(
                "several run ids, so more than one process used this directory"
                if runs
                else "no run recorded"
            )
        out = _Telemetry(str(runs[0][0]))
        (total,) = db.execute("SELECT COUNT(*) FROM events").fetchone()
        spent = latest = 0.0
        expected = 0
        rows = db.execute("SELECT seq, event_json, event_sha256 FROM events ORDER BY seq")
        for expected, (seq, body, digest) in enumerate(_limited(rows), 1):
            # Counting is not enough: 1, 1, 3 has as many events as its last number.
            if type(seq) is not int or seq != expected:
                raise _Unavailable("telemetry has missing events")
            event = _loads(str(body))
            stored = event.pop("event_sha256", None)
            if stored != digest or canonical_sha256(event) != digest:
                raise _Unavailable("telemetry event does not match its digest")
            when = _amount(event.get("ts_ms"))
            if when is None or (event.get("run_id"), event.get("seq")) != (out.run_id, seq):
                raise _Unavailable("invalid telemetry event")
            when /= 1000
            data = _record(event.get("payload"))
            name = data.get("event")
            _collect_ids(out, data)
            _note_order(out, seq, data)
            out.check.add(seq, name, data)  # By name, as everywhere here: kind is not used.
            out.backwards |= when < latest - _CLOCK_SLACK_S
            latest = max(latest, when)
            if name == "run.lifecycle" and data.get("phase") == "started":
                out.started.append(when)
                out.cap = _need(_amount(data.get("max_budget_usd")))
                problems = data.get("problems", [])
                if not isinstance(problems, list):
                    raise _Unavailable("invalid telemetry event")
                out.problems |= {_need(_text(v)) for v in cast(list[object], problems)}
            elif name == "run.lifecycle" and data.get("phase") == "finished":
                out.finished.append((when, _parse_summary(data.get("summary"))))
                out.ends_with_finish = seq == total
            elif name == "llm.turn":
                cost = _amount(data.get("cost_usd"))
                out.sources[
                    (_text(data.get("cost_source")) or "missing") if cost is not None else "missing"
                ] += 1
                spent += cost or 0.0
                out.episode_spend[_id(data, "rollout_id")] += cost or 0.0
                out.spend.append((seq, spent))
                out.active.append(when)
            elif name == "witness.admission":
                queued, verified = (data.get(k) for k in ("queue_wait_ms", "verify_wall_ms"))
                out.waits.append((_need(_amount(queued)), _need(_amount(verified))))
            elif name in ("oracle.verdict", "witness.screen"):
                attempt = _text(data.get("attempt_id"))
                if attempt is None:
                    raise _Unavailable("invalid telemetry event")
                out.active.append(when)
                if name == "oracle.verdict":
                    if attempt in out.verdicts or type(data.get("promoted")) is not bool:
                        raise _Unavailable("invalid telemetry event")
                    _need(_text(data.get("verdict")))
                    out.verdicts[attempt] = _VerdictEvent(seq, when, data)
                else:
                    patch = _need(_text(data.get("patch_sha256")))
                    out.screens.append(
                        _Screen(_id(data, "rollout_id"), patch, data.get("escalated") is True)
                    )
        if not total or total != expected:
            raise _Unavailable("telemetry has missing events")
    out.disorder |= bool(out.late_turns)  # No valid completion to account for them.
    return out


def _read_log(run: int, warnings: list[str]) -> list[_Summary | None]:
    """Final summaries printed by ``fleet_runner.main``, with None for an invalid one."""
    data, cut = _tail(_find(run, LOG_PATHS, "fleet_runner.log"), run, MAX_LOG_BYTES)
    if cut:
        warnings.append("fleet_runner.log is over the size limit; only its end was read.")
    summaries: list[_Summary | None] = []
    damaged = 0
    for line in data.splitlines():
        if not line.startswith(b"{"):
            continue
        try:
            value = _loads(line)
        except (ValueError, RecursionError):
            damaged += 1
            continue
        # A start refused by a busy ledger prints an empty summary and is retried.
        idle = value.get("infra_error") is True and value.get("episodes_started") == 0
        if "stop_reason" not in value or "episodes_finished" not in value or idle:
            continue
        try:
            summaries.append(_parse_summary(value))
        except (ValueError, KeyError):
            summaries.append(None)
    if damaged:
        warnings.append(f"fleet_runner.log: skipped {damaged} damaged JSON lines.")
    if None in summaries:
        warnings.append("fleet_runner.log: skipped a final summary with invalid fields.")
    if not summaries:
        warnings.append("fleet_runner.log holds no final summary.")
    return summaries


def _read_journals(run: int, warnings: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {"files": 0}
    counts |= dict.fromkeys(("exec_started", "exec_completed", "exec_unknown"), 0)
    left = MAX_JOURNAL_BYTES
    with _open_dir(_find(run, JOURNAL_PATHS, "journal directory"), run) as root:
        names, skipped = _entries(root)
        for name in names:
            if not name.endswith(".jsonl"):
                continue
            data, cut = _tail(name, root, left)
            if cut:
                raise _Unavailable("execution journals are over the size limit")
            left -= len(data)
            counts["files"] += 1
            for line in data.splitlines():
                try:
                    kind = _loads(line).get("event")
                except (ValueError, RecursionError):
                    skipped += 1
                    continue
                if kind in ("exec_started", "exec_completed", "exec_unknown"):
                    counts[str(kind)] += 1
    if skipped:
        if sum(counts.values()) == counts["files"]:
            raise _Unavailable("no readable events")
        warnings.append(
            f"Execution journal counts are partial: skipped {skipped} damaged lines or symlinks."
        )
    return counts


def _journal_episodes(run: int) -> set[str]:
    """Episode ids in the journal names. The runner names each file after its episode."""
    with _open_dir(_find(run, JOURNAL_PATHS, "journal directory"), run) as root:
        names, _ = _entries(root)
    stems = {name.removesuffix(".jsonl") for name in names}
    return {stem for stem in stems if _LEG_ID.fullmatch(stem)}


def _entries(directory: int) -> tuple[list[str], int]:
    """Sorted visible names without symlinks, and how many symlinks were ignored."""
    found: list[str] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if len(found) >= MAX_ENTRIES:
                raise _Unavailable("directory has too many entries")
            found.append(entry.name)
    found.sort()
    links = {name for name in found if stat.S_ISLNK(_mode(name, directory))}
    return [n for n in found if n not in links and not n.startswith(".")], len(links)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


@dataclass
class _Run:
    source: RunInput
    exclusions: list[str] = field(default_factory=list[str])
    warnings: list[str] = field(default_factory=list[str])
    missing: dict[str, str] = field(default_factory=dict[str, str])
    ledger: _Ledger | None = None
    telemetry: _Telemetry | None = None
    # Whether there is a telemetry file at all, readable or not.
    has_telemetry: bool = False
    # Final summaries that describe this run, most trusted first.
    sources: list[_Summary] = field(default_factory=list[_Summary])
    status: _Status | None = None
    problem: ProblemSpec | None = None
    baseline: float | None = None
    best: Metric = Metric(None, "not computed")
    # Process ids with their own status file, and that status when there is only one.
    snapshots: list[str] = field(default_factory=list[str])
    snapshot: _Status | None = None
    cap: float | None = None
    start: float | None = None
    end: float | None = None
    # Why there is no usable clock, and whether telemetry was seen to be delivered late.
    clock_reason: str = "run start or end time is not recorded"
    late_events: bool = False
    cost: Metric = Metric(None, "not computed")
    basis: str | None = None
    curve: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])
    curve_reason: str | None = None
    journal: dict[str, int] | None = None
    # Episodes named by journal files.
    journal_episodes: set[str] = field(default_factory=set[str])

    @property
    def sign(self) -> int:
        problem = self.problem
        return 1 if problem and problem.verifier.direction is MetricDirection.MAXIMIZE else -1

    @property
    def elapsed(self) -> float | None:
        return None if self.start is None or self.end is None else self.end - self.start

    @property
    def digest(self) -> str | None:
        return canonical_sha256(self.problem) if self.problem else None

    @property
    def summary(self) -> _Summary | None:
        return self.sources[0] if self.sources else None

    @property
    def broken(self) -> int:
        return self.summary.broken if self.summary else 0

    @property
    def problem_id(self) -> str | None:
        """Also known without a submission, but then nothing binds it to a spec."""
        if self.problem:
            return self.problem.problem_id
        best = list(self.summary.best) if self.summary else []
        return best[0] if len(best) == 1 else None

    @property
    def floor(self) -> str | None:
        return self.status.floor if self.status else None

    def conflict(self, name: str, label: str) -> str | None:
        """Reason to drop a metric whose input differs between telemetry, log and status."""
        values = [getattr(source, name) for source in self.sources]
        if all(value == values[0] for value in values):
            return None
        return f"telemetry, log and status disagree about {label}"

    def why(self, source: str) -> str:
        return f"{source}: {self.missing.get(source, 'not available')}"


def _attempt_read[T](run: _Run, source: str, read: Callable[[], T]) -> T | None:
    """Turn every failure into fixed text, so file contents never reach the report."""
    try:
        return read()
    except _READ_ERRORS as exc:
        run.missing[source] = str(exc) if isinstance(exc, _Unavailable) else "unreadable or invalid"
        return None


def _iso(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
        return moment.astimezone(UTC).timestamp() if moment.tzinfo else None
    except (ValueError, OverflowError):
        return None


def _load_run(source: RunInput, trusted_pubkeys: TrustedPubkeys | None = None) -> _Run:
    run = _Run(source)
    with ExitStack() as stack:
        # Every file of the run is read below this one descriptor.
        root = _attempt_read(run, "run", lambda: stack.enter_context(_open_dir(source.path)))
        if root is None:
            run.exclusions.append("run directory is missing, unreadable or behind a symlink")
            run.best = run.cost = Metric(None, "run directory not available")
        else:
            _read_run(run, root, trusted_pubkeys)
    return run


def _read_run(run: _Run, root: int, trusted_pubkeys: TrustedPubkeys | None) -> None:
    status = _attempt_read(
        run, "status", lambda: _read_status(_find(root, STATUS_PATHS, "status.json"), root)
    )
    log = _attempt_read(run, "log", lambda: _read_log(root, run.warnings))
    run.has_telemetry = any(_present(name, root) for name in TELEMETRY_PATHS)
    run.telemetry = telemetry = _attempt_read(run, "telemetry", lambda: _read_telemetry(root))
    if any(_present(name, root) for name in JOURNAL_PATHS):
        run.journal = _attempt_read(run, "journals", lambda: _read_journals(root, run.warnings))
        episodes = _attempt_read(run, "journals", lambda: _journal_episodes(root))
        run.journal_episodes = episodes or set()
    if any(_present(name, root) for name in SNAPSHOT_PATHS):
        found = _attempt_read(run, "snapshots", lambda: _read_snapshots(root))
        run.snapshots, run.snapshot = found or ([], None)
    _settle_outcome(run, status, log or [])
    _settle_process(run, len(log or []))
    # An unknown floor blocks pairing. The lowest one the runner accepts is used to describe.
    floor = _FLOORS[run.floor or "limited"]
    run.ledger = ledger = _attempt_read(
        run, "ledger", lambda: _read_ledger(root, floor, trusted_pubkeys)
    )
    for name in ("status", "snapshots", "log", "telemetry", "ledger", "journals"):
        if name in run.missing:
            run.warnings.append(run.why(name))
    if run.status and run.floor is None:
        run.warnings.append("status.json does not name a known evidence floor.")

    if ledger is not None:
        run.problem, run.baseline = ledger.problem, ledger.baseline
        _check_ledger(run, ledger)
        if run.summary and run.problem is None and run.problem_id is not None:
            # With no promotion, the runner's best score is its effective baseline.
            run.baseline = run.summary.best[run.problem_id]
            run.warnings.append("Nothing was submitted, so the ledger holds no problem spec.")
    named = {name for source in run.sources for name in source.best}
    named |= telemetry.problems if telemetry else set()
    named |= run.snapshot.summary.best.keys() if run.snapshot else set()
    named |= {run.problem.problem_id} if run.problem else set()
    if run.sources and (len(named) != 1 or any(not source.best for source in run.sources)):
        run.exclusions.append("records do not all name the same single problem")
    _settle_clock(run)
    _settle_cost(run)
    _settle_score(run)


def _check_ledger(run: _Run, ledger: _Ledger) -> None:
    """Exclude a run whose ledger and other records tell different stories."""
    published = dict(ledger.publications)
    recorded = {s.problem_digest for s in (run.status, run.snapshot) if s and s.problem_digest}
    if run.digest and recorded - {run.digest}:
        run.exclusions.append("problem_digest in status does not match the problem in the ledger")
    if run.summary and (published.keys(), len(ledger.publications)) != (
        run.summary.attempts,
        run.summary.submitted,
    ):
        run.exclusions.append("ledger does not hold exactly the attempts this run submitted")
    verdicts = Counter(publication.verdict for _, publication in ledger.publications)
    if any(source.published != verdicts for source in run.sources):
        run.exclusions.append("ledger receipts and final summary disagree about the verdicts")
    telemetry = run.telemetry
    # One attempt per episode and one episode per attempt, whichever record says so.
    submitted = {(leg.leg_id, leg.attempt) for s in run.sources for leg in s.legs if leg.attempt}
    named = {leg.seed for s in run.sources for leg in s.legs if leg.seed}
    if telemetry:
        submitted |= telemetry.submitted
        named |= telemetry.attempts
    if (
        len({episode for episode, _ in submitted}) != len(submitted)
        or len({attempt for _, attempt in submitted}) != len(submitted)
        or named - published.keys()
        or any(
            leg.attempt in ledger.parents and ledger.parents[leg.attempt] != leg.seed
            for source in run.sources
            for leg in source.legs
            if leg.attempt
        )
        or (telemetry and run.summary and set(telemetry.legs) - set(run.summary.legs))
    ):
        run.exclusions.append("records disagree about which episode submitted which attempt")
    # Telemetry may lack a verdict, but one that is there has to be the ledger's.
    for attempt_id, event in telemetry.verdicts.items() if telemetry else ():
        known = published.get(attempt_id)
        # The choice of receipt and the median depend on the floor. Without one no run pairs.
        fields = None if run.floor else ("promoted", "verdict", "replicates")
        if (
            known is None
            or any(
                key in event.data and event.data[key] != value
                for key, value in known.event.items()
                if fields is None or key in fields
            )
            or event.when < known.last_receipt - _CLOCK_SLACK_S
        ):
            run.exclusions.append("telemetry and ledger describe different attempts")
            break


def _settle_outcome(run: _Run, status: _Status | None, printed: list[_Summary | None]) -> None:
    """Collect the final summaries, and exclude runs that did not finish normally."""
    telemetry = run.telemetry
    if telemetry and telemetry.finished:
        run.sources.append(telemetry.finished[-1][1])
    run.sources += [summary for summary in printed[-1:] if summary]
    if not run.sources and telemetry is None and status and status.summary.stop:
        run.sources.append(status.summary)
    final = run.summary
    if final is None:
        run.exclusions.append("no final summary: the run is unfinished or crashed")
        return
    if any(source.outcome != final.outcome for source in run.sources):
        run.exclusions.append("log and telemetry disagree about the outcome")
    if status is not None:
        names = {run_id for run_id, _ in final.processes} or {status.run_id}
        if telemetry is not None:
            names.add(telemetry.run_id)
        if names == {status.run_id} and status.summary.outcome == final.outcome:
            run.status, run.cap = status, status.cap
            run.sources.append(status.summary)
        else:
            run.missing["status"] = "not the final snapshot of this run"
    if telemetry and telemetry.cap is not None:
        if run.cap not in (None, telemetry.cap):
            run.exclusions.append("status and telemetry disagree about the budget cap")
        run.cap = telemetry.cap

    if not final.consistent:
        run.exclusions.append("final summary does not account for every episode and submission")
    if final.started != final.finished:
        run.exclusions.append("some episodes started but never finished")
    if final.finished == 0:
        run.exclusions.append("no episode finished")
    if final.stop not in _NORMAL_STOPS and not (final.stop == _NO_CALL_FITS and final.cost > 0):
        run.exclusions.append("run stopped before its episode target or budget")
    if run.status:
        target = run.status.target
        if run.status.target_error:
            run.exclusions.append(run.status.target_error)
        elif (final.stop == _COMPLETE and target != final.finished) or (
            target is not None and final.finished > target
        ):
            run.exclusions.append("finished episodes do not match the episode target")
    if final.unusable:
        run.exclusions.append("errors or timeouts left the run without usable evidence")
    elif run.broken:
        run.warnings.append(f"{run.broken} of {final.finished} episodes broke (error or timeout).")


def _settle_process(run: _Run, printed: int) -> None:
    """Exclude a run unless its records show that exactly one process wrote them."""
    telemetry, snapshots = run.telemetry, run.snapshots
    processes = run.summary.processes if run.summary else set[tuple[str, str]]()
    started, finished = (len(telemetry.started), len(telemetry.finished)) if telemetry else (1, 1)
    if max(printed, started, finished, len(processes), len(snapshots)) > 1:
        run.exclusions.append("run was restarted, so its totals and clock cover several processes")
    # A file that is present but unreadable may hide a restart. Only an absent one is neutral.
    if "telemetry" in run.missing and run.has_telemetry:
        run.exclusions.append(f"telemetry is present but unusable: {run.missing['telemetry']}")
    if "snapshots" in run.missing:
        run.exclusions.append(f"process snapshots are unusable: {run.missing['snapshots']}")
    elif telemetry is None and not snapshots:
        run.exclusions.append("no telemetry or process snapshot shows that only one process ran")
    if telemetry and not (started and finished and telemetry.ends_with_finish):
        run.exclusions.append("telemetry does not run from one start to one finish")
    if telemetry and not telemetry.check.tracked:
        run.warnings.append(f"telemetry: {UNTRACKED}")
    status, own = run.status, run.snapshot
    if status and own:
        # The runner saves its own copy first, so one that is not older is final too.
        final = own.updated >= status.updated
        digests = {own.problem_digest, status.problem_digest} - {None}
        if (
            own.fixed != status.fixed
            or len(digests) > 1
            or set(own.summary.legs) - set(status.summary.legs)
            or (
                final and (own.summary.outcome, own.spent) != (status.summary.outcome, status.spent)
            )
        ):
            run.exclusions.append("process snapshot and status.json contradict each other")
        elif final:
            run.sources.append(own.summary)
    seen = run.journal_episodes | (telemetry.episodes if telemetry else set[str]())
    if processes and (
        (telemetry and telemetry.run_id not in {run_id for run_id, _ in processes})
        or (snapshots and not {process for _, process in processes} <= set(snapshots))
        or (run.summary and seen - run.summary.episodes)
    ):
        run.exclusions.append("episodes do not belong to the run that the other records describe")


def _settle_clock(run: _Run) -> None:
    """Set the run clock and hold the evidence to it.

    Status times are stamped where they happen, but the start before telemetry exists. Telemetry
    times are delivery times. The runner queues the telemetry finish before it stamps the final
    status, so either can come first. A status time counts only if a second record confirms it.
    """
    telemetry, status, own = run.telemetry, run.status, run.snapshot
    delivered = (
        (telemetry.started[0], telemetry.finished[-1][0])
        if telemetry and telemetry.started and telemetry.finished
        else None
    )
    starts, ends = [delivered[0]] if delivered else [], [delivered[1]] if delivered else []
    if status:
        starts.append(status.started)
        ends.append(status.updated)
        gaps = [abs(times[0] - times[-1]) for times in (starts, ends)]
        confirmed = [
            bool(own and mine == theirs) or bool(delivered and gap <= _CLOCK_SLACK_S)
            for gap, mine, theirs in (
                (gaps[0], status.started, own.started if own else None),
                (gaps[1], status.updated, own.updated if own else None),
            )
        ]
        if status.started > status.updated or starts[0] < status.started - _CLOCK_SLACK_S:
            run.clock_reason = "recorded start and end times contradict each other"
            run.exclusions.append(run.clock_reason)
        elif max(gaps) > _CLOCK_GAP_S + _CLOCK_SLACK_S:
            run.clock_reason = "status and telemetry clocks are too far apart to time the run"
            run.warnings.append(run.clock_reason + ".")
        elif not all(confirmed):
            run.clock_reason = "no second record confirms when the run started and ended"
            run.warnings.append(run.clock_reason + ".")
        else:
            run.start, run.end = status.started, status.updated
    elif delivered:
        run.clock_reason = "only delivery times of telemetry are recorded for the run"
    else:
        run.exclusions.append(run.clock_reason)
        return
    evidence = [*run.ledger.receipt_times, *run.ledger.created.values()] if run.ledger else []
    active = telemetry.active if telemetry and delivered else []
    if delivered and telemetry:
        run.late_events = (
            telemetry.backwards
            or delivered[1] > ends[-1] + _CLOCK_SLACK_S
            or any(t < delivered[0] - _CLOCK_SLACK_S for t in evidence)
        )
    # A late telemetry start says nothing about evidence, but it precedes every other event.
    if (status and any(t < status.started - _CLOCK_SLACK_S for t in evidence)) or (
        delivered and any(t < delivered[0] - _CLOCK_SLACK_S for t in active)
    ):
        run.exclusions.append("evidence is dated before the run started")
    if any(t > end + _CLOCK_SLACK_S for t in evidence for end in ends) or (
        delivered and any(t > delivered[1] + _CLOCK_SLACK_S for t in active)
    ):
        run.exclusions.append("evidence is dated after the run ended")


def _settle_cost(run: _Run) -> None:
    """Total USD, only when every dollar has a recorded source."""
    telemetry = run.telemetry
    recorded = run.summary.cost if run.summary else None
    if recorded is None:
        run.cost = Metric(None, "no final cost was recorded")
    elif reason := run.conflict("cost", "the total cost"):
        run.cost = Metric(None, reason)
    elif telemetry is None:
        run.cost = Metric(None, f"cost source unknown ({run.why('telemetry')})")
    elif unknown := sum(
        n for s, n in telemetry.sources.items() if s not in ("provider", "pricing", "free")
    ):
        run.cost = Metric(
            None,
            "some model turns were booked at a reserved ceiling or without a cost source",
            {"turns_with_unknown_cost": unknown},
        )
    elif abs((telemetry.spend[-1][1] if telemetry.spend else 0.0) - recorded) > _USD_TOLERANCE:
        run.cost = Metric(None, "recorded total includes spend that no model turn accounts for")
    elif None not in telemetry.episode_spend and any(
        abs(telemetry.episode_spend.get(leg.leg_id, 0.0) - leg.spent) > _USD_TOLERANCE
        for legs in (telemetry.legs, *(source.legs for source in run.sources))
        for leg in legs
    ):
        run.cost = Metric(None, "records disagree about what an episode spent")
    elif run.status is None:
        run.cost = Metric(None, f"unexplained spend cannot be ruled out ({run.why('status')})")
    else:
        spent = run.status.spent
        if abs(spent - recorded) > _USD_TOLERANCE:
            run.cost = Metric(
                None, "budget meter and final summary disagree, so some spend is unexplained"
            )
        else:
            run.cost = Metric(recorded)
            run.basis = "+".join(sorted(telemetry.sources)) or "none"


def _turns_before_seed(telemetry: _Telemetry, summary: _Summary) -> bool:
    """Whether a seed verdict arrived after the episode needed that seed."""
    return any(
        leg.seed in telemetry.verdicts
        and telemetry.seed_deadline.get(leg.leg_id, math.inf) < telemetry.verdicts[leg.seed].seq
        for leg in summary.legs
        if leg.seed
    )


def _settle_score(run: _Run) -> None:
    """Best score and spend curve."""
    ledger = run.ledger
    run.curve_reason = run.cost.reason
    if ledger is None:
        run.best = Metric(None, run.why("ledger"))
        run.curve_reason = run.best.reason
        return
    best = ledger.promotions[-1].score if ledger.promotions else run.baseline
    summary, reason = run.summary, run.conflict("best", "the best score")
    if best is None:
        reason = "nothing was promoted and no baseline is recorded"
    elif summary and run.problem and summary.best.get(run.problem.problem_id) != best:
        reason = reason or "ledger and final summary disagree about the best score"
    if best is None or reason:
        run.best = Metric(None, reason)
        run.curve_reason = reason
        return
    run.best = Metric(best)
    if run.cost.value is None or run.telemetry is None:
        return
    if run.telemetry.disorder or (summary and _turns_before_seed(run.telemetry, summary)):
        run.curve_reason = "telemetry events are out of order, so spend at a verdict is unknown"
        return
    points = [(0.0, run.baseline)] if run.baseline is not None else []
    spent = 0.0
    turns = [seq for seq, _ in run.telemetry.spend]
    for promotion in ledger.promotions:
        verdict = run.telemetry.verdicts.get(promotion.attempt_id)
        if verdict is None:
            run.curve_reason = "a promotion is missing from telemetry"
            return
        # Events of concurrent episodes can arrive slightly out of publication order.
        before = bisect_right(turns, verdict.seq)
        spent = max(spent, run.telemetry.spend[before - 1][1] if before else 0.0)
        points.append((spent, promotion.score))
    run.curve = [*points, (run.cost.value, best)]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Reach:
    state: Literal["reached", "censored", "unavailable"]
    target: float | None
    seconds: float | None = None
    censored_at: float | None = None
    reason: str | None = None


def _reach(run: _Run, target: float | None, fixed: bool, block_sign: int | None) -> _Reach:
    """``block_sign`` gives the score direction for a run that has no problem record."""
    sign = run.sign if run.problem else block_sign

    def unavailable(reason: str) -> _Reach:
        return _Reach("unavailable", target, reason=reason)

    if run.ledger is None or run.best.value is None:
        return unavailable(run.best.reason or "score is not available")
    if sign is None:
        return unavailable("score direction is not recorded by any arm in the block")
    if target is None:
        return unavailable(
            "no two arms of this block can be compared, so there is no shared target"
        )
    if fixed and run.baseline is not None and sign * run.baseline >= sign * target:
        return unavailable("target is no better than the baseline")
    if run.start is None or run.elapsed is None:
        return unavailable(run.clock_reason)
    if run.ledger.time_error:
        return unavailable(run.ledger.time_error)
    # If no arm improved on the baseline there is no promotion to find, and all are censored.
    hit = next((p for p in run.ledger.promotions if sign * p.score >= sign * target), None)
    if hit is None:
        return _Reach("censored", target, censored_at=run.elapsed)
    verdict = run.telemetry.verdicts.get(hit.attempt_id) if run.telemetry else None
    if hit.exact_time:
        when = hit.verified_at
    elif verdict is None:
        return unavailable("the last check repeats an earlier receipt, which hides its time")
    elif run.late_events or any(
        parent == hit.attempt_id and run.ledger.created[key] < verdict.when - _CLOCK_SLACK_S
        for key, parent in run.ledger.parents.items()
    ):
        return unavailable("telemetry was delivered late, so the last check has no known time")
    else:
        when = verdict.when
    seconds = when - run.start
    if not -_CLOCK_SLACK_S <= seconds <= run.elapsed + _CLOCK_SLACK_S:
        return unavailable("promotion time falls outside the run")
    return _Reach("reached", target, seconds=max(0.0, seconds))


def _ratio(top: float, bottom: float, empty: str, **detail: float) -> Metric:
    if bottom <= 0:
        return Metric(None, empty, detail)
    value = top / bottom
    return Metric(value, detail=detail) if math.isfinite(value) else Metric(None, "out of range")


def _repeats(keys: Sequence[str]) -> int:
    return len(keys) - len(set(keys))


def _proposals(ledger: _Ledger, summary: _Summary, telemetry: _Telemetry | None) -> list[str] | str:
    """Digest of every patch the Witness screened or judged, or why they cannot be counted."""
    patches = list(ledger.patches.values())
    legs = {leg.leg_id: leg for leg in summary.legs}
    if telemetry is None:
        if any(leg.attempt is None and leg.stop in _SCREENED_STOPS[False] for leg in legs.values()):
            return "patches that were screened but not submitted need telemetry to be counted"
        return patches
    seen: set[str] = set()
    for screen in telemetry.screens:
        leg = legs.get(screen.episode or "")
        if leg is None or leg.leg_id in seen:
            return "a screened patch does not belong to exactly one episode"
        seen.add(leg.leg_id)
        if leg.attempt is not None:
            if not screen.escalated or ledger.patches.get(leg.attempt) != screen.patch:
                return "a screened patch differs from the one its episode submitted"
        elif leg.stop not in _SCREENED_STOPS[screen.escalated]:
            return "a screened patch does not fit how its episode ended"
        else:
            patches.append(screen.patch)
    # Whether a run screens is not recorded, so a patch that was announced but neither screened
    # nor submitted leaves the count in doubt.
    announced = {episode for episode, _ in telemetry.submitted}
    owed = {
        leg.leg_id
        for leg in legs.values()
        if leg.attempt is None and (leg.stop == "screen_rejected" or leg.leg_id in announced)
    }
    if owed - seen:
        return "telemetry is missing screened patches"
    return patches


def _waits_agree(
    total: tuple[float, float, int] | None, events: Sequence[tuple[float, float]]
) -> bool:
    """Events can be dropped, so they may fall short of the totals but never exceed them."""
    if total is None:
        return not events
    *amounts, calls = total
    slack = 0.001 * (len(events) + 1)  # Every amount is rounded to three decimals.
    gaps = [amounts[k] - math.fsum(event[k] for event in events) for k in (0, 1)]
    if len(events) == calls:
        return all(abs(gap) <= slack for gap in gaps)
    return len(events) < calls and all(gap >= -slack for gap in gaps)


def _coordination(run: _Run) -> dict[str, Metric]:
    summary, telemetry = run.summary, run.telemetry
    if summary is None:
        gap = Metric(None, "no final summary")
        return dict.fromkeys(
            ("duplicate_patch_rate", "dead_end_repeat_rate", "witness_wait_fraction"), gap
        )
    out: dict[str, Metric] = {}
    if run.ledger is None:
        out["duplicate_patch_rate"] = Metric(None, run.why("ledger"))
    elif reason := run.conflict("verdicts", "the episode verdicts"):
        out["duplicate_patch_rate"] = Metric(None, reason)
    elif isinstance(patches := _proposals(run.ledger, summary, telemetry), str):
        out["duplicate_patch_rate"] = Metric(None, patches)
    else:
        repeats = _repeats(patches)
        out["duplicate_patch_rate"] = _ratio(
            repeats, len(patches), "no patch was proposed", repeats=repeats, proposals=len(patches)
        )
    if run.ledger is None:
        out["dead_end_repeat_rate"] = Metric(None, run.why("ledger"))
    elif reason := run.conflict("finished", "the episode count"):
        out["dead_end_repeat_rate"] = Metric(None, reason)
    else:
        repeats = _repeats(run.ledger.dead_ends)
        out["dead_end_repeat_rate"] = _ratio(
            repeats,
            summary.finished,
            "no episode finished",
            repeats=repeats,
            dead_ends=len(run.ledger.dead_ends),
            episodes=summary.finished,
        )
    if reason := run.conflict("wait", "the Witness timings"):
        out["witness_wait_fraction"] = Metric(None, reason)
    elif telemetry and not _waits_agree(summary.wait, telemetry.waits):
        out["witness_wait_fraction"] = Metric(
            None, "Witness timings in telemetry contradict the final summary"
        )
    elif summary.wait is None:
        out["witness_wait_fraction"] = Metric(
            None, "run has no Witness admission timings (--witness-admission-dir)"
        )
    else:
        wait, verify, _ = summary.wait
        out["witness_wait_fraction"] = _ratio(
            wait, wait + verify, "no Witness call was made", wait_ms=wait, verify_ms=verify
        )
    return out


def _run_metrics(run: _Run, reach: _Reach, matched: float | None) -> dict[str, Metric]:
    best, cost = run.best, run.cost
    if best.value is None or cost.value is None:
        per_dollar = Metric(None, best.reason or cost.reason)
    elif run.baseline is None:
        per_dollar = Metric(None, "no baseline is recorded")
    else:
        gain = run.sign * (best.value - run.baseline) + 0.0  # Never -0.0.
        per_dollar = _ratio(gain, cost.value, "recorded spend is zero", improvement=gain)
    if not run.curve or matched is None:
        at_spend = Metric(
            None, run.curve_reason or "no two arms of this block have comparable spend"
        )
    else:
        reached = [score for usd, score in run.curve if usd <= matched + _USD_TOLERANCE]
        at_spend = (
            Metric(reached[-1], detail={"spend_usd": matched})
            if reached
            else Metric(None, "no score yet at the matched spend")
        )
    late = "never reached the target; censored" if reach.state == "censored" else reach.reason
    return {
        PRIMARY: best,
        TIME: Metric(reach.seconds, late),
        "score_at_matched_spend": at_spend,
        "score_per_dollar": per_dollar,
        **_coordination(run),
    }


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------


def _sign_flip(deltas: Sequence[float]) -> tuple[float, Method]:
    """Two-sided p-value from the one-sided ``paired_test``, which adds one when it samples."""
    upper = paired_test(deltas)["p_value"]
    lower = paired_test([-d for d in deltas])["p_value"]
    exact = sum(d != 0 for d in deltas) <= SIGN_FLIP_EXACT_MAX
    return min(1.0, 2.0 * min(upper, lower)), _method(exact, len(deltas), SIGN_FLIP_DRAWS)


def _method(exact: bool, pairs: int, draws: int) -> Method:
    return Method("exact", pairs) if exact else Method("simulated", pairs, draws, SEED)


def _holm(values: Sequence[float | None]) -> list[float | None]:
    """Adjust over the whole planned family. A missing test still counts, as p = 1."""
    filled = [1.0 if value is None else value for value in values]
    out: list[float | None] = [None] * len(values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=filled.__getitem__)):
        running = max(running, min(1.0, (len(values) - rank) * filled[index]))
        out[index] = None if values[index] is None else running
    return out


def _bootstrap(deltas: Sequence[float]) -> tuple[tuple[float, float], Method]:
    """95% percentile interval for the mean, resampling whole blocks with replacement.

    Each end is the smallest mean whose cumulative share reaches 2.5% or 97.5%.
    """
    n = len(deltas)
    exact = n <= BOOTSTRAP_EXACT_MAX
    means: Counter[float] = Counter()
    if exact:
        # Order does not change a mean, so count each multiset by its number of orderings.
        for picks in combinations_with_replacement(range(n), n):
            orderings = math.factorial(n)
            for repeat in Counter(picks).values():
                orderings //= math.factorial(repeat)
            means[fmean(deltas[i] for i in picks)] += orderings
    else:
        rng = random.Random(SEED)
        means.update(fmean(rng.choices(deltas, k=n)) for _ in range(BOOTSTRAP_DRAWS))
    ordered = sorted(means)
    shares = list(accumulate(means[mean] for mean in ordered))
    # Integer ceilings of 1/40 and 39/40 of all resamples.
    low, high = (-(-shares[-1] * part // 40) for part in (1, 39))
    interval = ordered[bisect_left(shares, low)], ordered[bisect_left(shares, high)]
    return interval, _method(exact, n, BOOTSTRAP_DRAWS)


def _sooner(a: _Reach, b: _Reach) -> int:
    """1 when ``a`` is known to be sooner, -1 when ``b`` is, 0 for a tie or an unknown order.

    Swapping the arms swaps the sign, which is all the sign-flip test needs. A censored run
    counts as later only if it was watched at least as long as the other run took.
    """
    if a.seconds is not None and b.seconds is not None:
        return (a.seconds < b.seconds) - (a.seconds > b.seconds)
    if a.seconds is not None:
        return int(b.censored_at is not None and b.censored_at >= a.seconds)
    return -_sooner(b, a) if b.seconds is not None else 0


@dataclass(frozen=True)
class _Scored:
    run: _Run
    reach: _Reach
    metrics: dict[str, Metric]


def _mismatch(a: _Run | None, b: _Run | None) -> str | None:
    """Why two runs of a block are not a pair, for any metric."""
    if a is None or b is None:
        return "block has no run for one of the arms"
    if a.exclusions or b.exclusions:
        return "a run in this block was excluded"
    for run in (a, b):
        if run.summary and not run.summary.submitted:
            return (
                f"{_clean(run.source.arm)} submitted nothing, so its ledger holds no problem spec"
            )
    if a.digest is None or b.digest is None:
        return "problem spec is not known for both arms"
    if a.digest != b.digest:
        return "problem spec differs between the arms"
    if a.cap is None or a.cap != b.cap:
        return "budget cap is not recorded or differs between the arms"
    if a.floor is None or a.floor != b.floor:
        return "evidence floor is not known (no matching status.json) or differs between the arms"
    if a.baseline != b.baseline:
        return "baseline score differs between the arms"
    return None


def _delta(name: str, a: _Scored, b: _Scored) -> float | str:
    """Advantage of ``a`` over ``b``, or the reason there is none."""
    if name == TIME:
        for side in (a, b):
            if side.reach.state == "unavailable":
                return side.reach.reason or "not available"
        return float(_sooner(a.reach, b.reach))
    left, right = a.metrics[name], b.metrics[name]
    if left.value is None or right.value is None:
        return left.reason or right.reason or "not available"
    better = METRICS[name].better
    sign = a.run.sign if better == "problem" else 1 if better == "higher" else -1
    delta = sign * (left.value - right.value) + 0.0
    # Far enough below the float limit that sums over all blocks stay finite.
    return delta if abs(delta) < 1e300 else "difference is out of range"


def _episodes(runs: Sequence[_Run]) -> Episodes:
    return Episodes(sum(r.broken for r in runs), sum(r.summary.finished for r in runs if r.summary))


def _compare(
    name: str, arms: Sequence[str], blocks: Mapping[str, Mapping[str, _Scored]]
) -> list[Comparison]:
    drafts: list[tuple[str, str, list[float], list[Unpaired], tuple[float, Method] | None]] = []
    episodes: list[tuple[Episodes, Episodes]] = []
    for first, second in combinations(arms, 2):
        deltas: list[float] = []
        unpaired: list[Unpaired] = []
        matched: list[tuple[str, _Scored, _Scored]] = []
        for block, runs in blocks.items():
            a, b = runs.get(first), runs.get(second)
            reason = _mismatch(a.run if a else None, b.run if b else None)
            if reason is None and a is not None and b is not None:
                matched.append((block, a, b))
            else:
                unpaired.append(Unpaired(_clean(block), reason or "not available"))
        used: list[tuple[_Run, _Run]] = []
        mixed = len({a.run.digest for _, a, _ in matched}) > 1
        for block, a, b in matched:
            value = "blocks use different problem specs" if mixed else _delta(name, a, b)
            if isinstance(value, str):
                unpaired.append(Unpaired(_clean(block), value))
            else:
                deltas.append(value)
                used.append((a.run, b.run))
        episodes.append((_episodes([a for a, _ in used]), _episodes([b for _, b in used])))
        test = _sign_flip(deltas) if len(deltas) >= MIN_PAIRED_OBSERVATIONS else None
        drafts.append((first, second, deltas, unpaired, test))
    adjusted = _holm([test[0] if test else None for *_, test in drafts])
    out: list[Comparison] = []
    for (first, second, deltas, unpaired, test), holm, (first_episodes, second_episodes) in zip(
        drafts, adjusted, episodes, strict=True
    ):
        winner: str | None = None
        ahead, behind = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
        # Time deltas are only an order (censored runs have no time), so they have no mean.
        mean = fmean(deltas) if deltas and name != TIME else None
        interval = _bootstrap(deltas) if test and name != TIME else None
        conclusion: Conclusion
        if holm is None:
            conclusion = "insufficient_pairs"
            explanation = (
                f"No conclusion possible: {len(deltas)} usable pairs, "
                f"{MIN_PAIRED_OBSERVATIONS} needed."
            )
        elif unpaired:
            conclusion = "withheld"
            explanation = (
                f"No conclusion: {len(unpaired)} blocks have no usable pair, and leaving them "
                "out could favour one arm."
            )
        elif holm > ALPHA:
            conclusion = "no_significant_difference"
            explanation = "No difference detected. This does not show that the arms are equal."
        else:
            conclusion = "difference_detected"
            leader = first if math.fsum(deltas) > 0 else second
            explanation = f"{_clean(leader)} is ahead after correction for three comparisons."
            winner = _clean(leader) if name == PRIMARY else None
        out.append(
            Comparison(
                metric=name,
                first=_clean(first),
                second=_clean(second),
                exploratory=name != PRIMARY,
                pairs=len(deltas),
                first_better=ahead,
                second_better=behind,
                ties=len(deltas) - ahead - behind,
                first_episodes=first_episodes,
                second_episodes=second_episodes,
                mean_advantage=mean,
                bootstrap_ci95=interval[0] if interval else None,
                bootstrap_method=interval[1] if interval else None,
                p_value=test[0] if test else None,
                p_method=test[1] if test else None,
                p_holm=holm,
                conclusion=conclusion,
                explanation=explanation,
                winner=winner,
                unpaired=tuple(unpaired),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def _has_artifacts(directory: int) -> bool:
    return any(_present(name, directory) for name in _ARTIFACTS)


def _replicates(directory: int) -> tuple[list[str], int]:
    """Replicate names below an arm, if any holds artifacts, and the number of symlinks ignored."""
    names, links = _entries(directory)
    nested = [name for name in names if stat.S_ISDIR(_mode(name, directory))]
    for name in nested:
        with _open_dir(name, directory) as replicate:
            if _has_artifacts(replicate):
                # A replicate without artifacts still counts: it is a run that left nothing.
                return nested, links
    return [], 0


def discover_runs(
    roots: Sequence[Path], arms: Iterable[str] = ()
) -> tuple[list[RunInput], list[str]]:
    """Find runs under ``ROOT/ARM`` or ``ROOT/ARM/REPLICATE``.

    A root is one block, or one block per replicate name. Replicates pair by name, so
    ``solo/r1`` only ever pairs with ``swarm/r1`` from the same root.

    A root without any artifacts is still a block that was meant to be compared. It gets one run
    for each arm found in the other roots or named in ``arms``. Those runs cannot be used, so the
    block stays unpaired and no winner is named.
    """
    found: list[RunInput] = []
    warnings: list[str] = []
    empty: list[tuple[str, Path]] = []
    labels = Counter(root.absolute().name for root in roots)
    if any(count > 1 for count in labels.values()):
        raise AnalysisInputError("two run directories have the same name; block labels must differ")
    for root in roots:
        label = root.absolute().name
        before = len(found)
        ignored: list[str] = []
        try:
            with _open_dir(root) as top:
                names, links = _entries(top)
                for arm in names:
                    if not stat.S_ISDIR(_mode(arm, top)):
                        continue
                    path = root / arm
                    with _open_dir(arm, top) as directory:
                        if _has_artifacts(directory):
                            found.append(RunInput(label, arm, path))
                            continue
                        nested, more = _replicates(directory)
                    found.extend(RunInput(f"{label}/{name}", arm, path / name) for name in nested)
                    links += more
                    if not nested:
                        ignored.append(arm)
        except _READ_ERRORS as exc:
            detail = str(exc) if isinstance(exc, _Unavailable) else "missing or unreadable"
            raise AnalysisInputError(
                f"cannot use run directory {_clean(label)}: {detail}"
            ) from None
        if len(found) == before:
            empty.append((label, root))
            warnings.append(f"{_clean(label)}: no run artifacts, so this block cannot be paired.")
        else:
            warnings += [
                f"{_clean(label)}: ignored {_clean(arm)}, no run artifacts." for arm in ignored
            ]
        if links:
            warnings.append(f"{_clean(label)}: ignored {links} symlinks.")
    known = sorted({*arms, *(run.arm for run in found)})
    found.extend(RunInput(label, arm, root / arm) for label, root in empty for arm in known)
    return found, warnings


def _exclude_copies(runs: Sequence[_Run]) -> None:
    """A copied directory is not a second observation. Any shared leg or attempt marks a copy.

    A run without leg ids is already excluded, because its episodes are unaccounted for.
    """
    owners: dict[str, set[int]] = defaultdict(set)
    for index, run in enumerate(runs):
        keys = {leg for source in run.sources for leg in source.episodes}
        for key in keys | (run.ledger.patches.keys() if run.ledger else set[str]()):
            owners[key].add(index)
    shared = {index for group in owners.values() if len(group) > 1 for index in group}
    for index in sorted(shared):
        runs[index].exclusions.append("another run holds the same evidence, so neither counts")


def analyze(
    inputs: Sequence[RunInput],
    *,
    arms: Sequence[str] | None = None,
    target: float | None = None,
    warnings: Sequence[str] = (),
    trusted_pubkeys: TrustedPubkeys | None = None,
) -> Report:
    """Compare exactly three arms. ``arms`` fixes their order and the expected set.

    With ``trusted_pubkeys`` only receipts signed by one of those Witness keys give a score.
    Without it any valid signature counts, and the report warns about evidence above ``LIMITED``.
    """
    names = list(arms) if arms is not None else sorted({item.arm for item in inputs})
    if len(names) != 3 or len(set(names)) != 3:
        raise AnalysisInputError(f"expected three distinct arms, found {len(set(names))}")
    if len({_clean(name) for name in names}) != 3:
        raise AnalysisInputError("arm names are not distinct once cleaned for the report")
    if target is not None and not math.isfinite(target):
        raise AnalysisInputError("target must be finite")
    if any(item.arm not in names for item in inputs):
        raise AnalysisInputError("a run belongs to an arm that is not being compared")
    if len({(item.block, item.arm) for item in inputs}) != len(inputs):
        raise AnalysisInputError("a block has two runs for the same arm")
    ordered = sorted(inputs, key=lambda item: (item.block, names.index(item.arm)))
    runs = [_load_run(item, trusted_pubkeys) for item in ordered]
    _exclude_copies(runs)
    blocks: dict[str, dict[str, _Run]] = defaultdict(dict)
    for run in runs:
        blocks[run.source.block][run.source.arm] = run

    scored: dict[str, dict[str, _Scored]] = {}
    for label, block in blocks.items():
        # Only arms that can be paired may set what the others are held to.
        pool = [
            run
            for run in block.values()
            if any(_mismatch(run, other) is None for other in block.values() if other is not run)
        ]
        signs = {run.sign for run in pool or block.values() if run.problem}
        sign = signs.pop() if len(signs) == 1 else None
        scores = [run.best.value for run in pool if run.best.value is not None]
        spends = [run.cost.value for run in pool if run.curve and run.cost.value is not None]
        goal = target
        if goal is None and sign is not None and len(scores) > 1:
            goal = sign * max(sign * score for score in scores)
        matched = min(spends) if len(spends) > 1 else None
        scored[label] = {}
        for arm, run in block.items():
            reach = _reach(run, goal, target is not None, sign)
            scored[label][arm] = _Scored(run, reach, _run_metrics(run, reach, matched))

    comparisons = [c for m in METRICS for c in _compare(m, names, scored)]
    wins = Counter(c.winner for c in comparisons if c.winner)
    flat = [scored[item.block][item.arm] for item in ordered]
    directions = {run.problem.verifier.direction.value for run in runs if run.problem}
    bases = {run.basis for run in runs if run.basis}
    extra = list(warnings)
    if len(bases) > 1:
        extra.append("Arms use different cost sources (provider bills against price estimates).")
    if unpinned := sum(len(run.ledger.unpinned) for run in runs if run.ledger):
        extra.append(
            f"Witness keys are not pinned: {unpinned} scored receipts above E2 LIMITED are signed, "
            "but not checked against a trusted key."
        )
    summaries = tuple(
        _summarize(name, [s for s in flat if s.run.source.arm == name]) for name in names
    )
    return Report(
        schema=SCHEMA,
        direction=directions.pop() if len(directions) == 1 else None,
        target=target,
        target_rule=(
            "fixed target for every block"
            if target is not None
            else "best score any comparable arm reached in the block, chosen after the fact"
        ),
        pairing_unit="one fleet run per arm in the same block",
        min_pairs=MIN_PAIRED_OBSERVATIONS,
        alpha=ALPHA,
        arms=summaries,
        winner=next((name for name, count in wins.items() if count == 2), None),
        notices=tuple(
            f"{arm.arm} submitted nothing in {arm.runs_without_submission} of {arm.runs} runs. "
            "Those runs cannot be paired, but producing nothing may be a real failure of this arm. "
            "Pairing needs the problem spec, which this version takes only from submissions. Newer "
            "runs record problem_digest in status.json, which can contradict a spec but not "
            "replace one."
            for arm in summaries
            if arm.runs_without_submission
        ),
        comparisons=tuple(comparisons),
        runs=tuple(_publish(item) for item in flat),
        warnings=tuple(extra),
    )


def _summarize(arm: str, runs: Sequence[_Scored]) -> ArmSummary:
    usable = [item for item in runs if not item.run.exclusions]
    # Raw scores only average within one problem.
    comparable = (
        len({item.run.problem_id for item in usable}) <= 1
        and len({item.run.digest for item in usable if item.run.digest}) <= 1
    )
    means: dict[str, Metric] = {}
    for name in METRICS:
        values = [v for item in usable if (v := item.metrics[name].value) is not None]
        detail = {"runs": float(len(values)), "missing": float(len(runs) - len(values))}
        if name == TIME:
            means[name] = Metric(None, "not averaged: censored runs have no time", detail)
        elif not values or not comparable:
            reason = "no usable run has a value" if not values else "runs use different problems"
            means[name] = Metric(None, reason, detail)
        else:
            try:
                means[name] = Metric(fmean(values), detail=detail)
            except OverflowError:
                means[name] = Metric(None, "out of range", detail)
    states = Counter(item.reach.state for item in usable)
    silent = sum(bool(s := item.run.summary) and not s.submitted for item in runs)
    return ArmSummary(
        arm=_clean(arm),
        runs=len(runs),
        usable_runs=len(usable),
        runs_without_submission=silent,
        episodes=_episodes([item.run for item in runs]),
        frontier_reached=states["reached"],
        frontier_censored=states["censored"],
        means=means,
    )


def _publish(item: _Scored) -> RunReport:
    run, reach = item.run, item.reach
    summary = run.summary
    source = run.telemetry or run.status
    return RunReport(
        block=_clean(run.source.block),
        arm=_clean(run.source.arm),
        usable=not run.exclusions,
        exclusions=tuple(run.exclusions),
        warnings=tuple(run.warnings),
        run_id=_clean(source.run_id) if source else None,
        problem_id=_clean(run.problem_id) if run.problem_id else None,
        problem_sha256=run.digest,
        stop_reason=_clean(summary.stop) if summary else None,
        concurrency=run.status.concurrency if run.status else None,
        episodes_finished=summary.finished if summary else None,
        episodes_broken=run.broken if summary else None,
        attempts_submitted=summary.submitted if summary else None,
        elapsed_s=run.elapsed,
        budget_cap_usd=run.cap,
        recorded_spend_usd=summary.cost if summary else None,
        cost_basis=run.basis,
        baseline_score=run.baseline,
        promotions=len(run.ledger.promotions) if run.ledger else None,
        frontier=reach.state,
        frontier_target=reach.target,
        censored_at_s=reach.censored_at,
        metrics=item.metrics,
        score_vs_budget=tuple(CurvePoint(usd, score) for usd, score in run.curve),
        score_vs_budget_reason=None if run.curve else run.curve_reason,
        exec_journal=run.journal,
    )


def render_json(report: Report) -> str:
    return json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _cell(metric: Metric) -> str:
    return "n/a" if metric.value is None else f"{metric.value:.6g}"


def _methods(c: Comparison) -> str:
    parts: list[str] = []
    for label, method in (("p", c.p_method), ("interval", c.bootstrap_method)):
        if method is not None:
            how = method.kind
            if method.draws is not None:
                how += f" ({method.draws} draws, seed {method.seed})"
            parts.append(f"{label} {how}")
    return "; ".join(parts) or "n/a"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def render_markdown(report: Report) -> str:
    """Short report. Every string that came from a run is escaped."""
    primary = [c for c in report.comparisons if c.metric == PRIMARY]
    lines = ["# Three-arm coordination report", ""]
    if report.winner:
        lines.append(f"**Result:** {_md(report.winner)} beat both other arms on verified score.")
    else:
        lines.append("**Result:** no overall winner.")
    lines.append("")
    for notice in report.notices:
        lines += [f"**No submissions:** {_md(notice)}", ""]
    lines += [f"- Arms {_md(c.first)} vs {_md(c.second)}: {_md(c.explanation)}" for c in primary]
    lines += [
        "",
        f"Score direction: {report.direction or 'unknown'}. Pairing unit: {report.pairing_unit}. "
        f"Frontier target: {report.target_rule}"
        + (f" ({report.target:.6g})." if report.target is not None else "."),
        "",
        "## Arms",
        "",
        "Means over usable runs, with the number of runs behind each value.",
        "",
    ]
    rows: list[list[str]] = []
    for name, spec in METRICS.items():
        row = [spec.title]
        for arm in report.arms:
            if name == TIME:
                row.append(f"{arm.frontier_reached} reached, {arm.frontier_censored} censored")
            else:
                mean = arm.means[name]
                row.append(f"{_cell(mean)} (n={int(mean.detail['runs'])})")
        rows.append([*row, f"`{spec.settings}`" if spec.settings else ""])
    totals = [f"{a.episodes.broken} / {a.episodes.total}" for a in report.arms]
    rows.append(["Broken / total episodes, all runs", *totals, ""])
    lines += _table(["Metric", *(_md(a.arm) for a in report.arms), "Related settings"], rows)
    lines += [
        "## Paired comparisons",
        "",
        "Advantage is positive when the first arm did better. Only the first metric can name a "
        "winner. The others are exploratory. Broken episodes, first arm against second, cover the "
        "paired runs only.",
        "",
    ]
    lines += _table(
        [
            "Metric",
            "Arms",
            "Pairs",
            "Better / worse / tied",
            "Broken / total episodes",
            "Mean advantage",
            "95% interval",
            "p (Holm)",
            "Method",
            "Read",
        ],
        (
            [
                METRICS[c.metric].title,
                f"{_md(c.first)} vs {_md(c.second)}",
                f"{c.pairs} ({len(c.unpaired)} unpaired)",
                f"{c.first_better} / {c.second_better} / {c.ties}",
                f"{c.first_episodes.broken} / {c.first_episodes.total} vs "
                f"{c.second_episodes.broken} / {c.second_episodes.total}",
                "n/a" if c.mean_advantage is None else f"{c.mean_advantage:.6g}",
                "n/a"
                if c.bootstrap_ci95 is None
                else f"{c.bootstrap_ci95[0]:.6g} to {c.bootstrap_ci95[1]:.6g}",
                "n/a" if c.p_holm is None else f"{c.p_holm:.4g}",
                _methods(c),
                c.conclusion.replace("_", " "),
            ]
            for c in report.comparisons
        ),
    )
    lines += ["## Runs", ""]
    lines += _table(
        [
            "Block",
            "Arm",
            "Usable",
            "Submitted",
            "Broken / total episodes",
            *(METRICS[m].title for m in METRICS),
        ],
        (
            [
                _md(r.block),
                _md(r.arm),
                "yes" if r.usable else "no",
                "n/a" if r.attempts_submitted is None else str(r.attempts_submitted),
                "n/a"
                if r.episodes_broken is None
                else f"{r.episodes_broken} / {r.episodes_finished}",
                *(
                    f">{r.censored_at_s:.6g} (censored)"
                    if m == TIME and r.censored_at_s is not None
                    else _cell(r.metrics[m])
                    for m in METRICS
                ),
            ]
            for r in report.runs
        ),
    )
    gaps: list[str] = []
    for r in report.runs:
        where = f"Run {_md(r.block)}, {_md(r.arm)}"
        gaps += [f"- {where}: excluded, {_md(text)}" for text in r.exclusions]
        gaps += [f"- {where}: {_md(text)}" for text in r.warnings]
        gaps += [
            f"- {where}: {METRICS[m].title} n/a, {_md(value.reason or 'unknown')}"
            for m, value in r.metrics.items()
            if value.value is None and not (m == TIME and r.frontier == "censored")
        ]
    pairs = {(u.block, c.first, c.second, u.reason) for c in primary for u in c.unpaired}
    gaps += [
        f"- Block {_md(block)}: {_md(a)} vs {_md(b)} not paired, {_md(reason)}"
        for block, a, b, reason in sorted(pairs)
    ]
    gaps += [f"- Note: {_md(text)}" for text in report.warnings]
    lines += ["## Missing or limited data", "", *(gaps or ["None."]), "", "## Definitions", ""]
    lines += [f"- **{spec.title}:** {spec.definition}" for spec in METRICS.values()]
    lines += ["", "## Limits", "", *(f"- {note}" for note in report.notes)]
    return "\n".join(lines) + "\n"
