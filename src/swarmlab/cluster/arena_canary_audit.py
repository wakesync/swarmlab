"""Offline check whether Witness hosts still run an unpatched benchmark at their pinned speed.

A canary is one benchmark run of the pinned base without a patch. Nothing in this repo writes
canaries yet. ``worker_daemon`` accepts an empty patch and signs the digest of empty input. The
patch guard of the agent and of ``sandbox.witness`` refuses an empty patch, so a writer would have
to call the worker directly. The worker signs timing samples only for the FP2 packs, so a canary of
another problem is never timed. It takes them from stdout with ``fp2_extract_timing_samples``. A
receipt holds only the digest of stdout, so the signed samples are used here. The agent does not
copy telemetry into its receipts, so signed receipts have none today.

Timing samples are an optional output of the FP2 benchmark, whose script is not in this repo. The
recorded outputs in ``tests/fixtures`` have none. Without them a canary is ``INCOMPLETE`` at best.

Inputs:

- Registry, the trust root: a JSON object that maps each ``daemon_id`` to ``pubkey_hex``,
  ``host_id``, ``rootfs_sha256``, ``expected_base_sha`` and ``baseline_median_s``. Optional:
  ``active`` (default true) and ``environment_digest``. A daemon takes a new ``daemon_id`` at
  every start, so one host can have several entries. Its active entries must state the same facts.
- Bundle: a directory of ``*.json`` receipts, as ``LedgerStore.save_receipt`` writes them, or a
  JSONL file with one receipt per line. It must hold only canaries of one benchmark. The caller
  names that benchmark, because the registry does not say what the baseline measured.

Rules for one host. The first that applies gives the verdict, and all findings are reported:

1. ``REFUSED``: a receipt is not signed by the pinned key of an active entry, was altered, repeats
   a run, lacks ``security_acceptance``, or differs from the pinned problem, command, base, patch
   or environment. Outcomes such as ``error`` are never signed, so they refuse too.
2. ``DEGRADED``: a signed canary failed or timed out, the environment digest changed, the timing
   drifted, or the telemetry shows pressure or an out-of-memory event.
3. ``INCOMPLETE``: fewer than ``MIN_RUNS`` timed runs, a passing run with fewer than
   ``MIN_SAMPLES`` signed samples, no receipts, an unclear order, or a receipt anywhere in the
   bundle that cannot be authenticated, because it could be an altered receipt of this host.
4. ``HEALTHY``: otherwise.

The overall verdict is the worst one.

The rules for ``DEGRADED`` are in ``DRIFT_RULES``, which both reports repeat. They use exact
fractions. The speed of a run is the median of its signed samples divided by the baseline. Samples
of one run are not independent, so only runs are counted.

Every rule that uses a median or a share is applied twice: to all runs, and to the latest
``MIN_RUNS`` runs, so that a long good history cannot hide a recent change. Runs without warmup
samples or telemetry are skipped by the rules that need them, and the latest runs are then the
latest ones that have them. Every limit is relative to the median or the baseline and never to the
spread, so a series without any spread needs no special case.

The Markdown and the JSON are published together as one new directory, in a single rename that never
replaces anything. ``markdown_sha256`` in the JSON is the digest of the Markdown. Publication needs
Linux with procfs and a file system that supports ``renameat2`` with ``RENAME_NOREPLACE``.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import stat
import sys
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from itertools import islice, pairwise
from pathlib import Path
from statistics import median
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from swarmlab.adapters.eval_client import unique_json_object
from swarmlab.cluster.replay_drift_audit import MAX_BATCH_BYTES, MAX_BYTES, MAX_RECEIPTS
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.hashing import canonical_sha256, sha256_text
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.contracts.models import (
    HostTelemetry,
    Verdict,
    VerificationReceipt,
    normalize_host_name,
    signed_outcome_for,
    verify_receipt_signature,
)
from swarmlab.telemetry.limits import bounded, directory_fd

REPORT_SCHEMA = "swarmlab.arena-canary-audit/v1"
REPORT_JSON = "arena-canary-audit.json"
REPORT_MARKDOWN = "arena-canary-audit.md"

MAX_REGISTRY_BYTES = 1 << 20
MAX_WITNESSES = 1024
# Each check takes milliseconds in pure Python, and one receipt can hold hundreds of mutants.
MAX_SIGNATURES = 8192

EMPTY_PATCH_SHA256 = hashlib.sha256(b"").hexdigest()
MIN_RUNS = 8
MIN_SAMPLES = 3
DEFAULT_TOLERANCE = Fraction(1, 10)
DEFAULT_SPREAD_LIMIT = Fraction(3, 20)
# The share of the run time that sandbox.host_telemetry already calls high CPU pressure.
PRESSURE_SHARE = Fraction(1, 5)
MIN_PRESSED = 2

type CanaryVerdict = Literal["HEALTHY", "INCOMPLETE", "DEGRADED", "REFUSED"]
_WORST_FIRST: tuple[CanaryVerdict, ...] = ("REFUSED", "DEGRADED", "INCOMPLETE", "HEALTHY")


@dataclass(frozen=True)
class DriftRule:
    """One reason for ``DEGRADED``. ``windows`` are judged separately, and one is enough."""

    code: str
    value: str
    windows: str
    minimum: str
    limit: str


_TIMED = f"all timed runs; latest {MIN_RUNS} timed runs"
_ANY = "all signed receipts"
DRIFT_RULES = (
    DriftRule(
        "SLOWER_THAN_BASELINE",
        "median over runs of run median / baseline",
        _TIMED,
        f"{MIN_RUNS} runs",
        "> 1 + tolerance",
    ),
    DriftRule(
        "FASTER_THAN_BASELINE",
        "median over runs of run median / baseline",
        _TIMED,
        f"{MIN_RUNS} runs",
        "< 1 / (1 + tolerance)",
    ),
    DriftRule(
        "NOISY_BETWEEN_RUNS",
        "interquartile range / median of the run medians",
        _TIMED,
        f"{MIN_RUNS} runs",
        "> spread limit",
    ),
    DriftRule(
        "NOISY_WITHIN_RUNS",
        "median over runs of interquartile range / median of the samples of a run",
        _TIMED,
        f"{MIN_RUNS} runs",
        "> spread limit",
    ),
    DriftRule(
        "SLOWER_THAN_WARMUP",
        "median over runs of measured median / warmup median",
        f"all timed runs with warmup samples; latest {MIN_RUNS} of them",
        f"{MIN_RUNS} runs with warmup samples",
        "> 1 + tolerance",
    ),
    DriftRule(
        "HOST_PRESSURE",
        "share of receipts under pressure",
        f"all signed receipts with telemetry; latest {MIN_RUNS} of them",
        f"{MIN_PRESSED} receipts under pressure",
        "> 1/4",
    ),
    DriftRule("OUT_OF_MEMORY", "receipts with an out-of-memory event", _ANY, "none", "> 0"),
    DriftRule("CANARY_FAILED", "receipts with the outcome fail or timeout", _ANY, "none", "> 0"),
    DriftRule("ENVIRONMENT_CHANGED", "distinct environment digests", _ANY, "none", "> 1"),
)


# Shown next to every HEALTHY.
HEALTHY_CAVEATS = (
    "This covers only the receipts supplied. A slow or failed run that was left out cannot be "
    "detected.",
    "The host, rootfs digest and baseline come only from the registry. No receipt proves them.",
    "Receipt times are not signed, and they decide which runs are the latest. Changed or equal "
    "times can hide a recent drift. The audit does not compare them with today's date.",
    f"Drift is judged over all runs and over the latest {MIN_RUNS}. A change in only a few runs, or "
    "an earlier one that has ended, can pass.",
    "Telemetry and duration_seconds are not signed and can be missing. An edit of them can hide "
    "host pressure or an out-of-memory event. Temperature and load average are never recorded.",
    "A signature shows which key signed a timing, not that the clock of that host was right.",
)

SIGNED_FIELDS_USED = (
    "command_sha256",
    "daemon_id",
    "environment_digest",
    "hostile_attestations",
    "hostile_set_sha256",
    "patch_sha256",
    "problem_id",
    "replayed_from_base_sha",
    "request_nonce",
    "run_id",
    "security_acceptance",
    "timing_samples_s",
    "warmup_samples_s",
)
SIGNED_IN_PART = {
    "verdict": "Only the outcome pass, fail or timeout is signed. fail and rejected_vacuous have the "
    "same signature, so the exact verdict is only reported.",
}
UNSIGNED_FIELDS_USED = (
    "duration_seconds",
    "evidence_level",
    "host_telemetry",
    "receipt_id",
    "verified_at",
)
REGISTRY_ONLY_FACTS = ("active", "baseline_median_s", "host_id", "rootfs_sha256")
REGISTRY_PINS = ("environment_digest", "expected_base_sha", "pubkey_hex")
CALLER_PINS = ("problem_id", "command_sha256", "identity patch digests", "limits")

NOTES = (
    "Nothing in the SwarmLab repo writes canary receipts yet. This audit does not show where the "
    "supplied receipts come from.",
    "rootfs_sha256 is repeated from the registry and checked against nothing. The signed "
    "environment_digest hashes the rootfs together with other inputs, so it can show a change but "
    "not a rootfs digest.",
    "Telemetry and duration_seconds are not signed. An edit of them can add or remove HOST_PRESSURE "
    "and OUT_OF_MEMORY. Without telemetry neither is ever found.",
    "evidence_level matters only for the signature check, which wants signed hostile proofs above "
    "LIMITED.",
    "A failed canary can also be the fault of the benchmark. Compare the hosts.",
    "Temperature: not available. Load average: not available.",
)

EXPLANATIONS = {
    # Refusals
    "UNSIGNED": "A receipt has no signature.",
    "UNSIGNED_OUTCOME": "A run ended in an outcome that a Witness never signs, such as error. "
    "Nobody can check who reported it.",
    "DAEMON_NOT_LISTED": "The daemon is not in the registry. A daemon_id changes at every "
    "restart, so the registry may need a new entry.",
    "WITNESS_INACTIVE": "The registry marks this daemon as inactive, so its key is not trusted.",
    "KEY_MISMATCH": "A receipt names a listed daemon but is signed with another key.",
    "SIGNATURE_INVALID": "A signature or signed hostile proof does not match the receipt.",
    "RECEIPT_ID_MISMATCH": "A receipt_id does not match the receipt content.",
    "RUN_REUSED": "Two different receipts share a run ID or a request nonce.",
    "NOT_SECURITY_ACCEPTED": "A receipt does not have security_acceptance.",
    "PROBLEM_MISMATCH": "A receipt is for another problem than the caller named.",
    "COMMAND_MISMATCH": "A receipt is for another command than the caller named.",
    "BASE_MISMATCH": "A receipt is for another base commit than the registry lists.",
    "PATCH_NOT_IDENTITY": "The patch is not empty and its digest was not pinned by the caller.",
    "ENVIRONMENT_MISMATCH": "The environment digest is not the one in the registry.",
    # Degradation
    "CANARY_FAILED": "A signed run of the unpatched benchmark failed or timed out.",
    "ENVIRONMENT_CHANGED": "The environment digest changed between runs, so one baseline cannot "
    "hold for all of them. Each environment is judged alone.",
    "SLOWER_THAN_BASELINE": "The median run is slower than the baseline by more than the tolerance.",
    "FASTER_THAN_BASELINE": "The median run is faster than the baseline by more than the "
    "tolerance, so the baseline no longer describes this host.",
    "NOISY_BETWEEN_RUNS": "The spread between runs is above the limit.",
    "NOISY_WITHIN_RUNS": "The usual spread between the samples of one run is above the limit.",
    "SLOWER_THAN_WARMUP": "Runs get slower after their warmup by more than the tolerance.",
    "HOST_PRESSURE": "Unsigned telemetry shows pressure in too many receipts. A receipt counts if "
    "CPU throttling or CPU, memory or I/O pressure lasted for more than 20% of the unsigned "
    "duration_seconds, or if it only has the label high_host_cpu_psi.",
    "OUT_OF_MEMORY": "Unsigned telemetry shows an out-of-memory event or kill, or has the label "
    "cgroup_oom_kill.",
    # Missing evidence
    "NO_ACTIVE_HOST": "The registry has no active entry.",
    "NO_RECEIPTS": "There is no usable receipt for this active host.",
    "TOO_FEW_RUNS": "There are too few timed runs in one environment for a timing verdict.",
    "TOO_FEW_SAMPLES": "A passing run has too few signed timing samples, or none. It is not timed.",
    "ORDER_CONFLICT": "The order of the lines in the bundle contradicts the receipt times, so the "
    "latest runs are not known.",
    "UNAUTHENTICATED_RECEIPT_IN_BUNDLE": "The bundle has a receipt that cannot be authenticated. "
    "It could be an altered receipt of this host.",
    # Remarks, which never change the verdict
    "EQUAL_TIMES": "Some receipts have the same time. If one of them counts as latest, all do, "
    "which can hide a recent drift.",
    "RUNS_OUTSIDE_LIMITS": "Some single runs are outside a limit.",
    "WARMUP_MISSING": "Some or all timed runs have no warmup samples.",
    "TELEMETRY_MISSING": "Some or all receipts have no host telemetry.",
    "ENVIRONMENT_NOT_PINNED": "The registry has no environment digest for this host. A change is "
    "seen only if it happened between the supplied runs.",
}


@dataclass(frozen=True)
class SimulatedRate:
    """Percent of 2,000 simulated hosts. ``speed`` is the true run time / baseline."""

    speed: float
    noise: float
    spikes: bool
    runs: int
    any_finding: float
    slower_than_baseline: float


SIMULATION_ASSUMPTIONS = (
    "Made-up noise, not measured on any Witness host. Every run and every sample has its own "
    "lognormal factor, with the listed noise as log standard deviation between runs and half of it "
    "within a run. Each run has 5 samples and 1 warmup sample of the same speed. With slow runs, 1 "
    "run in 20 is 30% slower. Default limits, no telemetry findings, 2,000 simulated hosts per row. "
    "At a true slowdown equal to the tolerance, SLOWER_THAN_BASELINE is found in about half of the "
    "cases with 8 runs, and more often with more runs because two windows are judged. A steady but "
    "noisy host can be DEGRADED for its spread, as intended."
)
SIMULATED_RATES = (
    SimulatedRate(1.0, 0.03, False, 8, 0.0, 0.0),
    SimulatedRate(1.0, 0.03, False, 40, 0.0, 0.0),
    SimulatedRate(1.0, 0.03, True, 8, 0.5, 0.05),
    SimulatedRate(1.0, 0.03, True, 40, 0.55, 0.05),
    SimulatedRate(1.0, 0.05, False, 8, 0.1, 0.0),
    SimulatedRate(1.0, 0.05, False, 40, 0.05, 0.0),
    SimulatedRate(1.0, 0.05, True, 8, 2.0, 0.1),
    SimulatedRate(1.0, 0.05, True, 40, 2.15, 0.0),
    SimulatedRate(1.0, 0.08, False, 8, 8.95, 0.3),
    SimulatedRate(1.0, 0.08, False, 40, 11.05, 0.35),
    SimulatedRate(1.0, 0.08, True, 8, 14.6, 0.75),
    SimulatedRate(1.0, 0.08, True, 40, 17.65, 0.95),
    SimulatedRate(1.05, 0.03, False, 8, 0.0, 0.0),
    SimulatedRate(1.05, 0.03, False, 40, 0.0, 0.0),
    SimulatedRate(1.05, 0.05, False, 8, 1.7, 1.65),
    SimulatedRate(1.05, 0.05, False, 40, 1.9, 1.75),
    SimulatedRate(1.1, 0.03, False, 8, 49.4, 49.4),
    SimulatedRate(1.1, 0.03, False, 40, 68.2, 68.2),
    SimulatedRate(1.1, 0.05, False, 8, 50.4, 50.2),
    SimulatedRate(1.1, 0.05, False, 40, 68.2, 68.1),
    SimulatedRate(1.1, 0.08, False, 8, 55.35, 50.7),
    SimulatedRate(1.1, 0.08, False, 40, 71.2, 67.5),
    SimulatedRate(1.15, 0.03, False, 8, 100.0, 100.0),
    SimulatedRate(1.15, 0.03, False, 40, 100.0, 100.0),
    SimulatedRate(1.15, 0.05, False, 8, 98.3, 98.3),
    SimulatedRate(1.15, 0.05, False, 40, 100.0, 100.0),
)


def simulated_rates_table() -> list[str]:
    return [
        "| True time / baseline | Noise | Slow runs | Runs | Any finding | SLOWER_THAN_BASELINE |",
        "| ---: | ---: | --- | ---: | ---: | ---: |",
        *(
            f"| {rate.speed:.2f} | {rate.noise:.0%} | {'1 in 20' if rate.spikes else 'none'} | "
            f"{rate.runs} | {rate.any_finding:.2f}% | {rate.slower_than_baseline:.2f}% |"
            for rate in SIMULATED_RATES
        ),
    ]


class AuditInputError(ValueError):
    """An input was refused. The message is fixed text and never repeats the input."""


class Witness(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    pubkey_hex: str = Field(pattern=r"^[0-9a-f]{64}$")
    host_id: str = Field(pattern=r"^[a-z0-9:][a-z0-9:._-]{0,127}$")
    rootfs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_base_sha: str = Field(pattern=r"^([0-9a-f]{40}|[0-9a-f]{64})$")
    baseline_median_s: float = Field(ge=1e-6, le=86400)
    active: bool = True
    environment_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @property
    def host_facts(self) -> tuple[object, ...]:
        return (
            self.rootfs_sha256,
            self.expected_base_sha,
            self.baseline_median_s,
            self.environment_digest,
        )


_REGISTRY = TypeAdapter(
    dict[Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")], Witness]
)


@dataclass(frozen=True)
class Registry:
    witnesses: Mapping[str, Witness]
    sha256: str


@dataclass(frozen=True)
class Bundle:
    receipts: Sequence[VerificationReceipt]
    ordered: bool  # True for JSONL. The names in a directory carry no order.


@dataclass(frozen=True)
class Rules:
    """What the caller states: the benchmark behind the baselines, and the limits."""

    problem_id: str
    command_sha256: str
    identity_patches: frozenset[str] = frozenset()
    tolerance: Fraction = DEFAULT_TOLERANCE
    spread_limit: Fraction = DEFAULT_SPREAD_LIMIT

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", self.problem_id):
            raise AuditInputError("problem ID refused")
        if not all(
            re.fullmatch(r"[0-9a-f]{64}", digest)
            for digest in (self.command_sha256, *self.identity_patches)
        ):
            raise AuditInputError("a pinned digest is not a lowercase SHA-256")
        if not all(0 < limit <= 1 for limit in (self.tolerance, self.spread_limit)):
            raise AuditInputError("a limit must be above 0 and at most 1")


@dataclass(frozen=True)
class ReceiptEntry:
    """One receipt. ``receipt_sha256`` covers every field in canonical form."""

    receipt_sha256: str
    role: Literal["timed", "not_timed", "failed", "refused"]
    reasons: list[str]


# A float, or decimal text for a value that a float cannot hold.
type Figure = float | str


@dataclass(frozen=True)
class Window:
    """Rounded for output. The rules use the exact values."""

    runs: int
    median_vs_baseline: Figure
    relative_iqr: Figure
    relative_mad: Figure
    relative_iqr_within_runs: Figure


@dataclass(frozen=True)
class WarmupWindow:
    runs: int
    measured_vs_warmup: Figure | None


@dataclass(frozen=True)
class SingleRuns:
    """Timed runs that are outside a limit on their own."""

    slower_than_baseline: int
    faster_than_baseline: int
    noisy: int
    slower_than_warmup: int


@dataclass(frozen=True)
class Series:
    """The timed runs of one host in one environment."""

    environment_digest_sha256: str
    first_time_unsigned: str
    last_time_unsigned: str
    all_runs: Window
    latest_runs: Window
    all_warmups: WarmupWindow
    latest_warmups: WarmupWindow
    single_runs_outside_limits: SingleRuns
    degraded: list[str]
    missing: list[str]
    remarks: list[str]


@dataclass(frozen=True)
class Telemetry:
    """Not signed. Free text from the receipts is only counted."""

    receipts_with_telemetry: int
    under_pressure: int
    latest_receipts_with_telemetry: int
    latest_under_pressure: int
    cpu_throttled: int
    cpu_pressure: int
    memory_pressure: int
    io_pressure: int
    out_of_memory: int
    known_labels: dict[str, int]
    other_labels: int
    temperature: str = "not available"
    load_average: str = "not available"


@dataclass(frozen=True)
class Host:
    host_id: str
    verdict: CanaryVerdict
    caveats: list[str]
    refusals: list[str]
    degraded: list[str]
    missing: list[str]
    remarks: list[str]
    registry_baseline_median_s: list[float]
    registry_rootfs_sha256: list[str]
    active_daemons: int
    signed_outcomes: dict[str, int]
    reported_verdicts_unsigned: dict[str, int]
    series: list[Series]
    telemetry: Telemetry
    receipts: list[ReceiptEntry]


@dataclass(frozen=True)
class Report:
    verdict: CanaryVerdict
    caveats: list[str]
    missing: list[str]
    problem_id: str
    command_sha256: str
    identity_patch_sha256: list[str]
    tolerance: float
    spread_limit: float
    min_runs: int
    min_samples_per_run: int
    registry_sha256: str
    receipts_read: int
    exact_copies_ignored: int
    receipt_set_sha256: str
    hosts: list[Host]
    receipts_without_host: list[ReceiptEntry]


# Input ------------------------------------------------------------------------------------


@contextmanager
def _open(path: Path) -> Generator[int]:
    """Open a file or directory without following a symlink in any component."""
    if ".." in path.parts:
        raise ValueError("parent traversal")
    absolute = path.absolute()
    root = Path(absolute.anchor)
    with directory_fd(root, absolute.relative_to(root).parent) as parent:
        fd = _open_at(parent, absolute.name)
    try:
        yield fd
    finally:
        os.close(fd)


def _open_at(parent: int, name: str) -> int:
    return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)


def _read(fd: int, limit: int) -> bytes:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise ValueError("not a regular file")
    with os.fdopen(fd, "rb", closefd=False) as handle:
        return bounded(handle, limit)


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value) or Decimal(token) != Decimal(repr(value)):
        raise ValueError("number is not finite or not exact")
    return value


def _loads(raw: bytes) -> object:
    """Strict JSON. Raises only ``ValueError``."""
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=_number,
            parse_float=_number,
            object_pairs_hook=unique_json_object,
        )
    except (RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid JSON") from exc


def _check_integers(written: object, validated: object) -> None:
    """Refuse an integer that a model field turned into a float with another decimal value.

    The Witness signs the float. Fields that stay integers keep every digit and are not limited.
    """
    if type(written) is int:
        if isinstance(validated, float) and Decimal(written) != Decimal(repr(validated)):
            raise ValueError("integer is not exact as a float")
    elif isinstance(written, dict):
        for name, value in cast(dict[str, object], written).items():
            inner = (
                cast(Mapping[str, object], validated)[name]
                if isinstance(validated, Mapping)
                else getattr(validated, name)
            )
            _check_integers(value, inner)
    elif isinstance(written, list):
        pairs = zip(cast(list[object], written), cast(Sequence[object], validated), strict=True)
        for value, inner in pairs:
            _check_integers(value, inner)


def load_registry(path: Path) -> Registry:
    """Load the trust root. The file must not be writable by group or others."""
    try:
        with _open(path) as fd:
            info = os.fstat(fd)
            if info.st_uid not in {0, os.geteuid()} or info.st_mode & 0o022:
                raise AuditInputError("registry refused: other users could change the file")
            raw = _read(fd, MAX_REGISTRY_BYTES)
        data = _loads(raw)
        witnesses = _REGISTRY.validate_python(data)
        _check_integers(data, witnesses)
    except AuditInputError:
        raise
    except (OSError, ValueError):
        raise AuditInputError("registry refused: missing, unsafe or invalid file") from None
    if len(witnesses) > MAX_WITNESSES:
        raise AuditInputError("registry refused: too many entries")
    if any(normalize_host_name(name) != name for name in witnesses):
        raise AuditInputError("registry refused: a daemon_id is not in canonical form")
    _check_hosts({witness.host_id for witness in witnesses.values()})
    host_of_key: dict[str, str] = {}
    facts_of_host: dict[str, tuple[object, ...]] = {}
    for witness in witnesses.values():
        if host_of_key.setdefault(witness.pubkey_hex, witness.host_id) != witness.host_id:
            raise AuditInputError("registry refused: one key is listed for two hosts")
        if (
            witness.active
            and facts_of_host.setdefault(witness.host_id, witness.host_facts) != witness.host_facts
        ):
            raise AuditInputError("registry refused: active entries of one host disagree")
    return Registry(witnesses, hashlib.sha256(raw).hexdigest())


def _check_hosts(hosts: set[str]) -> None:
    """Refuse names that could make one machine look like two."""
    for host in hosts:
        if normalize_host_name(host) != host:
            raise AuditInputError("registry refused: a host_id is not in canonical form")
        if _is_loopback(host):
            raise AuditInputError("registry refused: a host_id is a loopback name")
        short, dot, _ = host.partition(".")
        if dot and short in hosts:
            raise AuditInputError("registry refused: a short and a full host_id may be one host")


def _is_loopback(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return (
            re.fullmatch(r"(.*\.)?localhost[46]?(\.localdomain)?|ip6-localhost", host) is not None
        )
    return address.is_loopback or address.is_unspecified


def load_bundle(path: Path) -> Bundle:
    """Load every receipt, or fail. A receipt that cannot be read might be a slow run."""
    try:
        with _open(path) as fd:
            ordered = not stat.S_ISDIR(os.fstat(fd).st_mode)
            if ordered:
                # One split more than allowed, so that a file of newlines stays cheap.
                records = _read(fd, MAX_BATCH_BYTES).split(b"\n", MAX_RECEIPTS + 1)
                if not records[-1]:
                    records.pop()
            else:
                records = _read_directory(fd)
    except AuditInputError:
        raise
    except (OSError, ValueError):
        raise AuditInputError("bundle refused: missing, unsafe or oversized input") from None
    if len(records) > MAX_RECEIPTS:
        raise AuditInputError("bundle refused: too many receipts")
    receipts = [_parse_receipt(index, raw) for index, raw in enumerate(records, start=1)]
    if sum(1 + len(r.hostile_attestations or ()) for r in receipts) > MAX_SIGNATURES:
        raise AuditInputError("bundle refused: too many signatures")
    return Bundle(receipts, ordered)


def _read_directory(directory: int) -> list[bytes]:
    with os.scandir(directory) as entries:
        names = sorted(entry.name for entry in islice(entries, MAX_RECEIPTS + 1))
    if len(names) > MAX_RECEIPTS:
        raise AuditInputError("bundle refused: too many receipts")
    if not all(name.endswith(".json") for name in names):
        raise AuditInputError("bundle refused: the directory has an entry that is not *.json")
    records: list[bytes] = []
    remaining = MAX_BATCH_BYTES
    for name in names:
        fd = _open_at(directory, name)
        try:
            records.append(_read(fd, min(MAX_BYTES, remaining)))
        finally:
            os.close(fd)
        remaining -= len(records[-1])
    return records


# Pydantic also reads "1767225600" as a time and cuts digits after the microseconds.
_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?(Z|[+-]\d\d:\d\d)", re.ASCII)


def _parse_receipt(index: int, raw: bytes) -> VerificationReceipt:
    try:
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized receipt")
        data = _loads(raw)
        if not isinstance(data, dict):
            raise ValueError("not an object")
        fields = cast(dict[str, object], data)
        written = fields.get("verified_at")
        if not isinstance(written, str) or not _TIME.fullmatch(written):
            raise ValueError("unsupported time")
        # Strict JSON mode accepts wire datetimes and enum values, but no numeric strings.
        receipt = VerificationReceipt.model_validate_json(
            json.dumps(fields, allow_nan=False), strict=True
        )
        _check_integers(fields, receipt)
        canonical_sha256(receipt)  # Refuses a time outside the UTC range.
    except (ValueError, OverflowError, RecursionError):
        raise AuditInputError(f"bundle refused: receipt {index} is not valid") from None
    return receipt


# Receipts ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    position: int
    digest: str
    receipt: VerificationReceipt
    witness: Witness | None
    authentic: bool
    refusals: list[str]

    @property
    def time(self) -> datetime:
        return self.receipt.verified_at

    @cached_property
    def median_s(self) -> Fraction:
        return median(_samples(self.receipt.timing_samples_s))

    @cached_property
    def spread(self) -> Fraction:
        return _relative_iqr(_samples(self.receipt.timing_samples_s))

    @cached_property
    def vs_warmup(self) -> Fraction | None:
        warmup = _samples(self.receipt.warmup_samples_s)
        return self.median_s / median(warmup) if warmup else None

    @cached_property
    def pressure(self) -> set[str]:
        telemetry = self.receipt.host_telemetry
        return _pressure(telemetry, self.receipt.duration_seconds) if telemetry else set()

    @property
    def role(self) -> Literal["timed", "not_timed", "failed", "refused"]:
        if self.refusals:
            return "refused"
        if self.receipt.verdict is not Verdict.PASS:
            return "failed"
        return "timed" if len(self.receipt.timing_samples_s or ()) >= MIN_SAMPLES else "not_timed"


def _exact(value: float) -> Fraction:
    """The decimal value as written, which is also the text that the Witness signed."""
    return Fraction(repr(value))


def _samples(values: Sequence[float] | None) -> list[Fraction]:
    return [_exact(value) for value in values or ()]


def _latest(rows: Sequence[_Row]) -> list[_Row]:
    """The latest ``MIN_RUNS`` rows, and every other row with the time of the earliest of them."""
    times = sorted(row.time for row in rows)[-MIN_RUNS:]
    return [row for row in rows if row.time >= times[0]]


def _judge(
    position: int,
    digest: str,
    r: VerificationReceipt,
    registry: Registry,
    rules: Rules,
    reused: bool,
) -> _Row:
    witness = registry.witnesses.get(r.daemon_id or "")
    refusals: set[str] = set()
    if signed_outcome_for(r.verdict) is None:
        refusals.add("UNSIGNED_OUTCOME")
    elif r.signature_hex is None:
        refusals.add("UNSIGNED")
    elif witness is None:
        refusals.add("DAEMON_NOT_LISTED")
    elif r.signer_pubkey_hex != witness.pubkey_hex:
        refusals.add("KEY_MISMATCH")
    elif not verify_receipt_signature(
        r, trusted_pubkeys={r.daemon_id or "": witness.pubkey_hex}, require_signed=True
    ):
        refusals.add("SIGNATURE_INVALID")
    elif not witness.active:
        refusals.add("WITNESS_INACTIVE")
    authentic = not refusals
    if not receipt_id_matches_content(r):
        refusals.add("RECEIPT_ID_MISMATCH")
    if reused:
        refusals.add("RUN_REUSED")
    if r.security_acceptance is not True:
        refusals.add("NOT_SECURITY_ACCEPTED")
    if r.problem_id != rules.problem_id:
        refusals.add("PROBLEM_MISMATCH")
    if r.patch_sha256 not in {EMPTY_PATCH_SHA256, *rules.identity_patches}:
        refusals.add("PATCH_NOT_IDENTITY")
    if r.command_sha256 != rules.command_sha256:
        refusals.add("COMMAND_MISMATCH")
    if witness is not None:
        if r.replayed_from_base_sha != witness.expected_base_sha:
            refusals.add("BASE_MISMATCH")
        if witness.environment_digest not in (None, r.environment_digest):
            refusals.add("ENVIRONMENT_MISMATCH")
    return _Row(position, digest, r, witness, authentic, sorted(refusals))


def _reused(receipts: Mapping[str, VerificationReceipt]) -> set[str]:
    """Digests of receipts that share a run ID or nonce with another receipt."""
    users: dict[tuple[str, str], set[str]] = defaultdict(set)
    for digest, r in receipts.items():
        for run in (r, *(r.hostile_attestations or ())):
            for kind, value in (("run", run.run_id), ("nonce", run.request_nonce)):
                if value is not None:
                    users[kind, value].add(digest)
    return {digest for digests in users.values() if len(digests) > 1 for digest in digests}


# Timing -----------------------------------------------------------------------------------


def _relative_iqr(values: Sequence[Fraction]) -> Fraction:
    """Interquartile range / median, with linear interpolation. Values are positive."""
    ordered = sorted(values)

    def quartile(number: int) -> Fraction:
        index, rest = divmod((len(ordered) - 1) * number, 4)
        upper = ordered[min(index + 1, len(ordered) - 1)]
        return ordered[index] + (upper - ordered[index]) * Fraction(rest, 4)

    return (quartile(3) - quartile(1)) / median(ordered)


def _window(rows: Sequence[_Row], baseline: Fraction, rules: Rules) -> tuple[Window, set[str]]:
    speeds = [row.median_s / baseline for row in rows]
    middle = median(speeds)
    between = _relative_iqr(speeds)
    within = median([row.spread for row in rows])
    limit = 1 + rules.tolerance
    found: set[str] = set()
    if len(rows) >= MIN_RUNS:
        if middle > limit:
            found.add("SLOWER_THAN_BASELINE")
        if middle * limit < 1:
            found.add("FASTER_THAN_BASELINE")
        if between > rules.spread_limit:
            found.add("NOISY_BETWEEN_RUNS")
        if within > rules.spread_limit:
            found.add("NOISY_WITHIN_RUNS")
    mad = median([abs(speed - middle) for speed in speeds]) / middle
    figures = [_shown(value) for value in (middle, between, mad, within)]
    return Window(len(rows), *figures), found


def _warmup_window(rows: Sequence[_Row], rules: Rules) -> tuple[WarmupWindow, set[str]]:
    ratios = [row.vs_warmup for row in rows if row.vs_warmup is not None]
    if not ratios:
        return WarmupWindow(0, None), set()
    middle = median(ratios)
    slower = len(ratios) >= MIN_RUNS and middle > 1 + rules.tolerance
    return WarmupWindow(len(ratios), _shown(middle)), {"SLOWER_THAN_WARMUP"} if slower else set()


def _shown(value: Fraction) -> Figure:
    if value == 0 or sys.float_info.min <= value <= sys.float_info.max:
        return float(value)
    return f"{Decimal(value.numerator) / Decimal(value.denominator):.6E}"


def _series(rows: Sequence[_Row], baseline: Fraction, rules: Rules) -> Series:
    """Judge the timed runs of one host in one environment."""
    warm = [row for row in rows if row.vs_warmup is not None]
    all_runs, found_all = _window(rows, baseline, rules)
    latest_runs, found_latest = _window(_latest(rows), baseline, rules)
    all_warmups, warmup_all = _warmup_window(warm, rules)
    latest_warmups, warmup_latest = _warmup_window(_latest(warm), rules)
    limit = 1 + rules.tolerance
    single = SingleRuns(
        slower_than_baseline=sum(row.median_s > baseline * limit for row in rows),
        faster_than_baseline=sum(row.median_s * limit < baseline for row in rows),
        noisy=sum(row.spread > rules.spread_limit for row in rows),
        slower_than_warmup=sum((row.vs_warmup or 0) > limit for row in warm),
    )
    remarks: set[str] = set()
    if single != SingleRuns(0, 0, 0, 0):
        remarks.add("RUNS_OUTSIDE_LIMITS")
    if len(warm) < len(rows):
        remarks.add("WARMUP_MISSING")
    times = [row.time for row in rows]
    return Series(
        environment_digest_sha256=sha256_text(rows[0].receipt.environment_digest),
        first_time_unsigned=min(times).astimezone(UTC).isoformat(),
        last_time_unsigned=max(times).astimezone(UTC).isoformat(),
        all_runs=all_runs,
        latest_runs=latest_runs,
        all_warmups=all_warmups,
        latest_warmups=latest_warmups,
        single_runs_outside_limits=single,
        degraded=sorted(found_all | found_latest | warmup_all | warmup_latest),
        missing=["TOO_FEW_RUNS"] if len(rows) < MIN_RUNS else [],
        remarks=sorted(remarks),
    )


# Telemetry --------------------------------------------------------------------------------

# The labels of sandbox.host_telemetry.detect_telemetry_anomalies.
KNOWN_LABELS = (
    "cgroup_oom_kill",
    "high_host_cpu_psi",
    "pmu_low_coverage",
    "zero_guest_instructions",
)


def _telemetry(rows: Sequence[_Row]) -> tuple[Telemetry, set[str]]:
    counts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    seen = [row for row in rows if row.receipt.host_telemetry is not None]
    for row in seen:
        t = row.receipt.host_telemetry
        assert t is not None
        counts.update(row.pressure)
        if t.memory_oom_events or t.memory_oom_kill_events or "cgroup_oom_kill" in t.anomalies:
            counts["out_of_memory"] += 1
        labels.update(label if label in KNOWN_LABELS else "" for label in t.anomalies)
    latest = _latest(seen)
    pressed, latest_pressed = (sum(bool(row.pressure) for row in part) for part in (seen, latest))
    degraded: set[str] = set()
    for hits, part in ((pressed, seen), (latest_pressed, latest)):
        if hits >= MIN_PRESSED and hits * 4 > len(part):
            degraded.add("HOST_PRESSURE")
    if counts["out_of_memory"]:
        degraded.add("OUT_OF_MEMORY")
    return (
        Telemetry(
            receipts_with_telemetry=len(seen),
            under_pressure=pressed,
            latest_receipts_with_telemetry=len(latest),
            latest_under_pressure=latest_pressed,
            cpu_throttled=counts["cpu_throttled"],
            cpu_pressure=counts["cpu_pressure"],
            memory_pressure=counts["memory_pressure"],
            io_pressure=counts["io_pressure"],
            out_of_memory=counts["out_of_memory"],
            known_labels={label: labels[label] for label in KNOWN_LABELS if labels[label]},
            other_labels=labels[""],
        ),
        degraded,
    )


def _pressure(t: HostTelemetry, duration_seconds: float) -> set[str]:
    limit_usec = _exact(duration_seconds) * 1_000_000 * PRESSURE_SHARE
    measured = {
        "cpu_throttled": t.cpu_throttled_usec,
        "cpu_pressure": t.psi_cpu_some_usec,
        "memory_pressure": t.psi_mem_some_usec,
        "io_pressure": t.psi_io_some_usec,
    }
    found = {name for name, usec in measured.items() if (usec or 0) > limit_usec}
    if "high_host_cpu_psi" in t.anomalies:
        found.add("cpu_pressure")
    return found


# Verdict ----------------------------------------------------------------------------------


def _host(
    host_id: str,
    entries: Sequence[Witness],
    rows: Sequence[_Row],
    rules: Rules,
    *,
    ordered: bool,
    all_authentic: bool,
) -> Host:
    active = [entry for entry in entries if entry.active]
    signed = [row for row in rows if row.authentic]
    usable = [row for row in rows if not row.refusals]
    environments: dict[str, list[_Row]] = defaultdict(list)
    for row in usable:
        if row.role == "timed":
            environments[row.receipt.environment_digest].append(row)
    series = [
        # Usable rows come from active entries, which agree on the baseline.
        _series(runs, _exact(active[0].baseline_median_s), rules)
        for _, runs in sorted(environments.items())
    ]
    telemetry, degraded = _telemetry(signed)
    refusals = {code for row in rows for code in row.refusals}
    missing = {code for part in series for code in part.missing}
    remarks = {code for part in series for code in part.remarks}
    degraded |= {code for part in series for code in part.degraded}
    if any(row.receipt.verdict is not Verdict.PASS for row in signed):
        degraded.add("CANARY_FAILED")
    if len({row.receipt.environment_digest for row in signed}) > 1:
        degraded.add("ENVIRONMENT_CHANGED")
    if not usable:
        missing.add("NO_RECEIPTS")
    elif not series:
        missing.add("TOO_FEW_RUNS")
    if any(row.role == "not_timed" for row in usable):
        missing.add("TOO_FEW_SAMPLES")
    if not all_authentic:
        missing.add("UNAUTHENTICATED_RECEIPT_IN_BUNDLE")
    times = [row.time for row in sorted(signed, key=lambda row: row.position)]
    if ordered and any(later < earlier for earlier, later in pairwise(times)):
        missing.add("ORDER_CONFLICT")
    if len(set(times)) < len(times):
        remarks.add("EQUAL_TIMES")
    if telemetry.receipts_with_telemetry < len(signed):
        remarks.add("TELEMETRY_MISSING")
    if any(entry.environment_digest is None for entry in active):
        remarks.add("ENVIRONMENT_NOT_PINNED")
    verdict: CanaryVerdict = (
        "REFUSED"
        if refusals
        else "DEGRADED"
        if degraded
        else "INCOMPLETE"
        if missing
        else "HEALTHY"
    )
    return Host(
        host_id=host_id,
        verdict=verdict,
        caveats=_caveats(verdict),
        refusals=sorted(refusals),
        degraded=sorted(degraded),
        missing=sorted(missing),
        remarks=sorted(remarks),
        registry_baseline_median_s=sorted({entry.baseline_median_s for entry in active}),
        registry_rootfs_sha256=sorted({entry.rootfs_sha256 for entry in active}),
        active_daemons=len(active),
        signed_outcomes=dict(Counter(str(signed_outcome_for(r.receipt.verdict)) for r in signed)),
        reported_verdicts_unsigned=dict(Counter(row.receipt.verdict.value for row in signed)),
        series=series,
        telemetry=telemetry,
        receipts=_entries(rows),
    )


def _entries(rows: Iterable[_Row]) -> list[ReceiptEntry]:
    return [
        ReceiptEntry(row.digest, row.role, row.refusals)
        for row in sorted(rows, key=lambda row: row.digest)
    ]


def _caveats(verdict: CanaryVerdict) -> list[str]:
    return list(HEALTHY_CAVEATS) if verdict == "HEALTHY" else []


def audit(bundle: Bundle, registry: Registry, rules: Rules) -> Report:
    """Audit a loaded bundle. The order of the receipts matters only for JSONL."""
    unique: dict[str, VerificationReceipt] = {}
    for r in bundle.receipts:
        unique.setdefault(canonical_sha256(r), r)
    reused = _reused(unique)
    rows = [
        _judge(position, digest, r, registry, rules, digest in reused)
        for position, (digest, r) in enumerate(unique.items())
    ]
    all_authentic = all(row.authentic for row in rows)
    entries: dict[str, list[Witness]] = defaultdict(list)
    for witness in registry.witnesses.values():
        entries[witness.host_id].append(witness)
    by_host: dict[str, list[_Row]] = defaultdict(list)
    for row in rows:
        if row.witness is not None:
            by_host[row.witness.host_id].append(row)
    hosts = [
        _host(
            host_id,
            entries[host_id],
            by_host[host_id],
            rules,
            ordered=bundle.ordered,
            all_authentic=all_authentic,
        )
        for host_id in sorted(entries)
        if by_host[host_id] or any(entry.active for entry in entries[host_id])
    ]
    nobody = (
        [] if any(entry.active for entry in registry.witnesses.values()) else ["NO_ACTIVE_HOST"]
    )
    unassigned = _entries(row for row in rows if row.witness is None)
    found = {host.verdict for host in hosts}
    if nobody:
        found.add("INCOMPLETE")
    if unassigned:
        found.add("REFUSED")
    verdict: CanaryVerdict = next(level for level in _WORST_FIRST if level in found)
    return Report(
        verdict=verdict,
        caveats=_caveats(verdict),
        missing=nobody,
        problem_id=rules.problem_id,
        command_sha256=rules.command_sha256,
        identity_patch_sha256=sorted({EMPTY_PATCH_SHA256, *rules.identity_patches}),
        tolerance=float(rules.tolerance),
        spread_limit=float(rules.spread_limit),
        min_runs=MIN_RUNS,
        min_samples_per_run=MIN_SAMPLES,
        registry_sha256=registry.sha256,
        receipts_read=len(bundle.receipts),
        exact_copies_ignored=len(bundle.receipts) - len(unique),
        receipt_set_sha256=canonical_sha256(sorted(unique)),
        hosts=hosts,
        receipts_without_host=unassigned,
    )


# Output -----------------------------------------------------------------------------------


def _codes(report: Report) -> list[str]:
    found = set(report.missing)
    for host in report.hosts:
        found.update(host.refusals + host.degraded + host.missing + host.remarks)
    found.update(code for entry in report.receipts_without_host for code in entry.reasons)
    return sorted(found)


def render_json(report: Report) -> str:
    payload = asdict(report) | {
        "schema": REPORT_SCHEMA,
        "markdown_sha256": sha256_text(render_markdown(report)),
        "explanations": {code: EXPLANATIONS[code] for code in _codes(report)},
        "basis": {
            "signed": SIGNED_FIELDS_USED,
            "signed_in_part": SIGNED_IN_PART,
            "unsigned": UNSIGNED_FIELDS_USED,
            "registry_only": REGISTRY_ONLY_FACTS,
            "registry_pins_compared_with_signed_fields": REGISTRY_PINS,
            "stated_by_caller": CALLER_PINS,
        },
        "notes": NOTES,
        "drift_rules": [asdict(rule) for rule in DRIFT_RULES],
        "simulated_error_rates": {
            "assumptions": SIMULATION_ASSUMPTIONS,
            "unit": "any_finding and slower_than_baseline are percentages of simulated hosts, "
            "from 0 to 100",
            "rates": [asdict(rate) for rate in SIMULATED_RATES],
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(report: Report) -> str:
    """Only fixed text, codes, numbers, digests and IDs of a checked form."""
    lines = [
        "# Arena canary audit",
        "",
        f"This page counts only together with `{REPORT_JSON}`, and only if `markdown_sha256` in "
        "that file is the SHA-256 of this one.",
        "",
        f"Verdict: **{report.verdict}**",
        *(f"- {caveat}" for caveat in report.caveats),
        "",
        f"- Problem: `{report.problem_id}`, command SHA-256: `{report.command_sha256}`",
        f"- Accepted patch SHA-256: {_quoted(report.identity_patch_sha256)}",
        f"- Tolerance: {report.tolerance}, spread limit: {report.spread_limit}",
        f"- Needed per environment: {report.min_runs} runs with {report.min_samples_per_run} "
        "signed samples each",
        f"- Receipts read: {report.receipts_read}, exact copies ignored: "
        f"{report.exact_copies_ignored}",
        f"- Receipt set SHA-256: `{report.receipt_set_sha256}`",
        f"- Registry SHA-256: `{report.registry_sha256}`",
        f"- Missing: {_listed(report.missing)}",
        "",
        "Basis of the verdict:",
        "",
        f"- Signed by the Witness: {', '.join(SIGNED_FIELDS_USED)}",
        *(f"- Signed in part: {name}. {text}" for name, text in SIGNED_IN_PART.items()),
        f"- Not signed: {', '.join(UNSIGNED_FIELDS_USED)}",
        f"- From the registry only: {', '.join(REGISTRY_ONLY_FACTS)}",
        f"- Registry pins compared with signed fields: {', '.join(REGISTRY_PINS)}",
        f"- Stated by the caller: {', '.join(CALLER_PINS)}",
        *(f"- {note}" for note in NOTES),
        "",
        "| Host | Verdict | Refusals | Degraded | Missing |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| `{host.host_id}` | {host.verdict} | {_listed(host.refusals)} | "
            f"{_listed(host.degraded)} | {_listed(host.missing)} |"
            for host in report.hosts
        ),
    ]
    for host in report.hosts:
        lines += _host_lines(host)
    if report.receipts_without_host:
        lines += ["", "## Receipts without a listed host", ""]
        lines += _receipt_lines(report.receipts_without_host)
    lines += [
        "",
        "## Rules for DEGRADED",
        "",
        "Each window is judged alone, and one is enough.",
        "",
        "| Finding | Value | Windows | Minimum | Limit |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| `{rule.code}` | {rule.value} | {rule.windows} | {rule.minimum} | {rule.limit} |"
            for rule in DRIFT_RULES
        ),
        "",
        "## Simulated error rates",
        "",
        SIMULATION_ASSUMPTIONS,
        "",
        *simulated_rates_table(),
    ]
    codes = _codes(report)
    if codes:
        lines += ["", "## Codes", "", *(f"- `{code}`: {EXPLANATIONS[code]}" for code in codes)]
    return "\n".join(lines) + "\n"


def _host_lines(host: Host) -> list[str]:
    t = host.telemetry
    baselines = ", ".join(map(str, host.registry_baseline_median_s))
    lines = [
        "",
        f"## Host `{host.host_id}`",
        "",
        f"Verdict: **{host.verdict}**",
        *(f"- {caveat}" for caveat in host.caveats),
        "",
        f"- Remarks: {_listed(host.remarks)}",
        f"- Active daemons in the registry: {host.active_daemons}",
        f"- Baseline (registry only): {f'{baselines} s' if baselines else 'none'}",
        f"- Rootfs SHA-256 (registry only): {_quoted(host.registry_rootfs_sha256)}",
        f"- Signed outcomes: {_counted(host.signed_outcomes)}",
        f"- Reported verdicts (not signed): {_counted(host.reported_verdicts_unsigned)}",
        f"- Telemetry (not signed): {t.receipts_with_telemetry} receipts, "
        f"{t.under_pressure} under pressure. Latest: {t.latest_receipts_with_telemetry} receipts, "
        f"{t.latest_under_pressure} under pressure. CPU throttled "
        f"{t.cpu_throttled}, CPU pressure {t.cpu_pressure}, memory pressure {t.memory_pressure}, "
        f"I/O pressure {t.io_pressure}, out of memory {t.out_of_memory}. Known labels: "
        f"{_counted(t.known_labels)}. Other labels: {t.other_labels}. Temperature: {t.temperature}. Load "
        f"average: {t.load_average}.",
    ]
    for part in host.series:
        lines += [
            "",
            f"Environment digest SHA-256 `{part.environment_digest_sha256}`:",
            "",
            f"- Times (not signed): {part.first_time_unsigned} to {part.last_time_unsigned}",
            *(
                f"- {name}: {window.runs}, median / baseline {_figure(window.median_vs_baseline)}, "
                f"IQR / median {_figure(window.relative_iqr)}, MAD / median "
                f"{_figure(window.relative_mad)}, usual IQR / median within a run "
                f"{_figure(window.relative_iqr_within_runs)}"
                for name, window in (
                    ("All timed runs", part.all_runs),
                    ("Latest timed runs", part.latest_runs),
                )
            ),
            *(
                f"- {name}: {window.runs}, measured / warmup {_figure(window.measured_vs_warmup)}"
                for name, window in (
                    ("All runs with warmup", part.all_warmups),
                    ("Latest runs with warmup", part.latest_warmups),
                )
            ),
            "- Single runs outside a limit: "
            + ", ".join(
                f"{name.replace('_', ' ')} {n}"
                for name, n in asdict(part.single_runs_outside_limits).items()
            ),
        ]
    return [*lines, "", *_receipt_lines(host.receipts)] if host.receipts else lines


def _receipt_lines(entries: Sequence[ReceiptEntry]) -> list[str]:
    return [
        "| Receipt SHA-256 | Role | Reasons |",
        "| --- | --- | --- |",
        *(f"| `{e.receipt_sha256}` | {e.role} | {_listed(e.reasons)} |" for e in entries),
    ]


def _counted(values: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {n}" for name, n in sorted(values.items())) or "none"


def _figure(value: Figure | None) -> str:
    return "none" if value is None else value if isinstance(value, str) else f"{value:.6g}"


def _listed(values: Sequence[str]) -> str:
    return ", ".join(values) or "none"


def _quoted(values: Sequence[str]) -> str:
    return _listed([f"`{value}`" for value in values])


_FOLDER_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _stage(parent: int, staging: str, documents: Mapping[str, bytes]) -> None:
    """Write every document to a new private directory and flush it to disk."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    os.mkdir(staging, 0o700, dir_fd=parent)
    folder = os.open(staging, _FOLDER_FLAGS, dir_fd=parent)
    try:
        for name, data in documents.items():
            with os.fdopen(os.open(name, flags, 0o644, dir_fd=folder), "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        os.fsync(folder)
    finally:
        os.close(folder)


def _discard(parent: int, staging: str, names: Iterable[str]) -> None:
    """Remove a staging directory. Does nothing once it has been renamed to the output."""
    with suppress(OSError):
        folder = os.open(staging, _FOLDER_FLAGS, dir_fd=parent)
        try:
            for name in names:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=folder)
        finally:
            os.close(folder)
        os.rmdir(staging, dir_fd=parent)


class ReportExistsError(FileExistsError):
    """The output path was already taken, and nothing was published."""


class ReportNotDurableError(OSError):
    """The complete report was published, but a system crash could still lose it."""


def publish(report: Report, out_dir: Path) -> None:
    """Publish both files as the new directory ``out_dir``, in one exclusive rename.

    The parent of ``out_dir`` must exist. ``out_dir`` never exists with only one file in it. A
    failure before the rename leaves no ``out_dir``. A killed process can leave only a hidden
    private staging directory next to it, which does not block a retry. The new directory has
    mode 0700.
    """
    documents = {
        REPORT_MARKDOWN: render_markdown(report).encode("utf-8"),
        REPORT_JSON: render_json(report).encode("utf-8"),
    }
    absolute = out_dir.absolute()
    # The rename takes a C string, which a NUL would cut short.
    if absolute.name in ("", "..") or "\0" in absolute.name:
        raise ValueError("the output directory has no usable name")
    root = Path(absolute.anchor)
    staging = f".arena-canary-audit.{secrets.token_hex(16)}"
    with directory_fd(root, absolute.parent.relative_to(root)) as parent:
        # Naming the parent by its open handle keeps a swapped path out of the rename.
        base = Path(f"/proc/self/fd/{parent}")
        try:
            _stage(parent, staging, documents)
            try:
                atomic_place_new(base / staging, base / absolute.name)
            except FileExistsError:
                raise ReportExistsError("the output directory already exists") from None
        except BaseException:
            _discard(parent, staging, documents)
            raise
        try:
            os.fsync(parent)
        except OSError as exc:
            raise ReportNotDurableError("the report may not survive a system crash") from exc
