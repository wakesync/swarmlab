"""Held-out-safe evaluation card for one Gym student.

Reads the output of ``distill.build_ablation``, the grade rows given to
``scripts/eval_gym_student.py`` and the ``report.json`` it wrote. ``gym_eval`` checks
the ablation and recomputes the report. A report that differs in any field, or that is
marked synthetic, is refused. This module adds no statistics of its own.

``preflight`` does not compare the training arms with each other or check the seed, so
this module also checks overlap between arms, the count of convergent answers and the
seeded row order by the builder's rules. All of it runs on private temporary copies, so
the bytes that were bounded are the bytes that are checked.

A grade's ``receipt_id`` must be 64 lowercase hex digits, the form of a real Witness
receipt ID. The evaluator accepts any value there, so this is stricter.

Two optional JSON inputs are PROVISIONAL, because no program in the repository writes
them. Both name the manifest and the report's grades digest::

    {"format": "swarmlab-gym-checkpoints-provisional", "version": 1,
     "manifest_sha256": "<digest>", "grades_sha256": "<digest>",
     "checkpoints": [{"arm": "B", "seed": 1, "sha256": "<digest>"}, ...]}

    {"format": "swarmlab-gym-measurements-provisional", "version": 1,
     "manifest_sha256": "<digest>", "grades_sha256": "<digest>",
     "runs": [{"arm": "A", "seed": 0, "samples": 256, "hardware": "<name>",
               "concurrency": 8, "prompt_tokens": 1, "completion_tokens": 1,
               "latency_ms": 1.0, "actual_usd": 1.0, "list_usd": 1.0}, ...]}

Checkpoints cover arms B, C and D at every seed. Runs cover those and arm A at seed 0.
No convention exists for hashing a checkpoint directory, and this format does not record
how a digest was made. Measurements are totals over all of a run's samples. Each one may
be left out, and so may hardware or concurrency, which withholds only the latency ratio.
``actual_usd`` is real spend and ``list_usd`` is a list-price equivalent. Unknown fields
are refused. Errors name the input and a fixed reason, never its content or path.
"""

import contextlib
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.harness._secret_guard import detect_credential
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr._bounded import (
    fsync_dir_nofollow,
    is_finite_number,
    loads_strict_json,
    read_bounded_bytes,
    write_new_file_nofollow,
)
from swarmlab.rlvr.distill import canonical_problem_id

SCHEMA = "swarmlab-gym-eval-card/v1"
SEAL_SCHEME = "swarmlab-gym-eval-card-seal/v1"
CHECKPOINT_FORMAT = "swarmlab-gym-checkpoints-provisional"
MEASUREMENT_FORMAT = "swarmlab-gym-measurements-provisional"
ARM_NAMES = {
    "A": "base",
    "B": "openfrontier",
    "C": "unverified_matched",
    "D": "swarmlab_verified",
}
ROLES = {"C": "verification comparison", "A": "lift gate", "B": "reported, not a gate"}
HELD_OUT = {"repo": "held_out_repo", "harness": "held_out_harness"}
MEASURES = ("prompt_tokens", "completion_tokens", "latency_ms", "actual_usd", "list_usd")
NOT_BOUND = "checkpoint not bound"
NOT_MEASURED = "not measured"
MAX_JSON_BYTES = 1024 * 1024
MAX_GRADE_BYTES = 8 * 1024 * 1024
# The same limit as sft_export, the other reader of these files.
MAX_SPLIT_BYTES = 64 * 1024 * 1024
MAX_HELD_OUT_ROWS = 10000
# preflight has the same limit for each trained arm and requires an empty base.
MAX_ROWS = {"A": 0, **dict.fromkeys("BCD", g.MAX_ARM_ROWS)}
MAX_MEASURE = 10**12

# The builder compares arms in this order, which decides the convergence count.
BUILDER_ORDER = "BDC"

_LINEAGE = ("root_attempt_id", "attempt_id", "parent_attempt_id", "episode_id")
_MANIFEST_FIELDS = {
    "randomization",
    "student",
    "training_budget",
    "convergent_answer_rows",
    "splits",
    "sha256",
}
_GRADE_FIELDS = {"manifest_sha256", "arm", "seed", "task_id", "sample", "passed"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
# Everything gym_eval can raise on malformed input. Its messages may quote content.
_REJECTED = (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError)

METHOD = (
    "All statistics come from swarmlab.rlvr.gym_eval, which was rerun on the grades. Every field of the supplied report matched.",
    "Each task gives one difference, summed over its samples and training seeds. The sign-flip test is exact over the 8 task differences.",
    "p-values are one-sided: they ask only whether D passed more often. A value near 1 can mean that D passed less often. With 8 tasks the smallest possible p-value is 1/256, and each tied task doubles it.",
    "PASS depends on D versus A alone: a lift of at least 20 points, p at or below 0.05, a gain at every training seed and no loss in either pack. The verification claim needs PASS and also a D versus C lift of at least 10 points with p at or below 0.05. D versus B decides nothing. p-values are not corrected for multiple comparisons.",
    "The test pools both held-out sets. Counts by set and by pack are descriptive.",
    "The untrained student (arm A) has one run, which the evaluator reuses for each training seed.",
)
LIMITS = (
    "Witness receipt signatures were not checked, here or by the evaluator. Receipt IDs are references only.",
    "Grades have no field for timeouts or infrastructure errors, so any that were recorded as not passed count as model failures.",
    "The report says it is not synthetic. Nothing else in the inputs confirms that.",
    "Contamination of the student by held-out tasks was not checked.",
    "Results hold for these 8 tasks and 3 training seeds. No power calculation was made, and 8 tasks can miss real effects.",
    "A FAIL verdict or a large p-value is not evidence that two arms perform the same.",
)
CHECKED = (
    "The manifest matches its own sha256, and all six split files match its row counts and digests.",
    "Every training row and every held-out row was classified GREEN by classify_data_rights.",
    "Arms B, C and D have matched problem families, row counts and reported token totals. Every arm C row has witness_verified false and every arm D row has it true.",
    "Arms B, C and D share no attempt, episode or router request. Rows in different arms with the same answer each name their own requests and have different reasoning.",
    "The count of repeated answers and the training row order match the manifest's count and seed.",
    "No problem, repository, harness, attempt, request or message content that validate_splits compares is shared between training and held-out rows.",
    "Every grade names this manifest, and the report matches the grades.",
)
NOT_CHECKED = (
    "Router events are not in the ablation directory. GREEN rests on each row's own provider_model_verified field.",
    "build_ablation was not rerun, and these of its row rules were not checked: a request ID for each assistant turn, a named attempt or episode, an answer or tool call on every assistant turn, an assistant turn in each held-out row, a problem ID on training rows, reasoning in arm D, the token_count_method, and no credentials in the text.",
    "Requests and reasoning were compared across arms only. A request ID reused within one arm or one held-out set was not looked for.",
    "Token budgets compare the token_count values reported in the rows. Nothing was tokenized again.",
    "Witness receipts were not read. The Witness lanes rest on each row's own witness_verified field.",
    "Checkpoint files were not read, and no convention exists for hashing a checkpoint directory. That a checkpoint was trained on its arm's data, or produced these grades, is the caller's claim.",
    "The seal is an unsigned digest. Anyone holding the inputs can recompute it, and it does not show who made them or that they are true.",
)

type Object = dict[str, object]
type Run = tuple[str, int]


class EvalCardError(ValueError):
    """A refusal that holds only an input role and a fixed reason."""

    def __init__(self, role: str, reason: str) -> None:
        self.role = role
        self.reason = reason
        super().__init__(f"{role}: {reason}")


# Strict readers. Every ValueError below is replaced by a fixed reason at the caller.


def _unique(items: list[tuple[str, object]]) -> Object:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _decode(data: bytes) -> object:
    try:
        return loads_strict_json(
            data.decode("utf-8"),
            object_pairs_hook=_unique,
        )
    except RecursionError:
        raise ValueError("nested too deeply") from None


def _fields(value: object, required: set[str], optional: Iterable[str] = ()) -> Object:
    if not isinstance(value, dict):
        raise ValueError("expected object")
    found = cast(Object, value)
    if required - found.keys() or found.keys() - required - set(optional):
        raise ValueError("wrong fields")
    return found


def _match(pattern: re.Pattern[str], value: object) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError("invalid text")
    return value


def _public(value: object) -> str:
    """Accept a bounded name that may be printed."""
    name = _match(_NAME, value)
    if detect_credential(name):
        raise ValueError("credential in name")
    return name


def _integer(value: object, low: int = 0, high: int = MAX_MEASURE) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("invalid integer")
    return value


def _measure(name: str, value: object) -> float:
    if name.endswith("_tokens"):
        return _integer(value)
    if not is_finite_number(value) or not 0 <= float(value) <= MAX_MEASURE:
        raise ValueError("invalid measurement")
    return float(value)


def _refuse_symlinks(role: str, path: Path) -> None:
    full = path.absolute()
    if any(p.is_symlink() for p in (full, *full.parents)):
        raise EvalCardError(role, "symlink refused")


def _load(role: str, path: Path, limit: int) -> bytes:
    """Return the bytes of a bounded regular file."""
    _refuse_symlinks(role, path)
    try:
        return read_bounded_bytes(path, max_bytes=limit, refuse_ancestor_symlinks=False)
    except ValueError as exc:
        msg = str(exc)
        if "symlink" in msg:
            raise EvalCardError(role, "symlink refused") from None
        if "exceeds maximum" in msg:
            raise EvalCardError(role, "size limit exceeded") from None
        raise EvalCardError(role, "not a regular file") from None
    except OSError:
        raise EvalCardError(role, "missing or unreadable") from None


@dataclass(frozen=True)
class TrainingArm:
    name: str
    rows: int
    token_count: int
    source_models: dict[str, int]


@dataclass(frozen=True)
class Ablation:
    gym: g.Gym
    student: str
    seed: int
    convergent_answer_rows: int
    split_sha256: dict[str, str]
    training: dict[str, TrainingArm]


def _stage(path: Path, stage: Path) -> bytes:
    """Copy a bounded ablation into ``stage`` without decoding it. Return the manifest."""
    raw = _load("ablation manifest", path, MAX_JSON_BYTES)
    (stage / "manifest.json").write_bytes(raw)
    for key, file in g.FILES.items():
        role = f"ablation file {file}"
        data = _load(role, path.parent / file, MAX_SPLIT_BYTES)
        # The JSONL reader also ends a line at a bare carriage return.
        rows = data.count(b"\n") + data.count(b"\r") + (not data.endswith(b"\n") and data != b"")
        if rows > MAX_ROWS.get(key, MAX_HELD_OUT_ROWS):
            raise EvalCardError(role, "too many rows")
        (stage / file).write_bytes(data)
    return raw


def _named(value: object) -> bool:
    if not isinstance(value, str):
        return False
    name = value.strip().lower()
    return name not in ("", "unknown", "null", "none", "n/a") and not name.startswith("tier:")


def _fold(text: object) -> str:
    return " ".join(text.casefold().split()) if isinstance(text, str) else ""


def _answers(turns: list[g.Row]) -> set[str]:
    """Return every folded answer text, or the tool calls when no turn has text."""
    texts: set[str] = set()
    calls: list[g.Row] = []
    for turn in turns:
        content = turn.get("content")
        if isinstance(content, list):
            parts = [cast(g.Row, p) for p in cast(list[object], content) if isinstance(p, dict)]
            content = " ".join(p["text"] for p in parts if isinstance(p.get("text"), str))
        texts.add(_fold(content))
        found = turn.get("tool_calls")
        for item in cast(list[object], found) if isinstance(found, list) else []:
            if isinstance(item, dict):
                call = cast(g.Row, item)
                function = call.get("function", call)
                if isinstance(function, dict) and _named(cast(g.Row, function).get("name")):
                    calls.append({k: v for k, v in call.items() if k != "id"})
    texts.discard("")
    if not texts and not calls:
        raise ValueError("empty assistant turn")
    # As in the builder, a text answer can match these calls when it spells out this JSON.
    return texts or {g.canonical(["tool_calls", calls])}


def convergent_rows(arms: dict[str, list[g.Row]]) -> int:
    """Count rows that repeat an earlier arm's answer, or raise if two arms overlap.

    This follows the overlap rule of ``build_ablation``, whose helper is private. A test
    compares the two. Rows must be flattened and have passed ``preflight``.
    """
    owners: dict[tuple[str, str], str] = {}
    traces: list[tuple[str, bool, int, set[str]]] = []
    seen: dict[str, list[int]] = {}
    convergent = 0
    for arm, rows in arms.items():
        for row in rows:
            single = row.get("request_id")
            requests: list[str] = row.get("request_ids") or (
                [str(single)] if _named(single) else []
            )
            claims = [("request", request) for request in requests]
            claims += [
                ("attempt", str(row[key]).strip().casefold())
                for key in _LINEAGE
                if row.get(key) is not None
            ]
            if any(owners.setdefault(claim, arm) != arm for claim in claims):
                raise ValueError("shared attempt or request")
            turns: list[g.Row] = [
                turn
                for key in ("messages", "prompt", "chosen", "rejected")
                if isinstance(row.get(key), list)
                for turn in row[key]
                if turn.get("role") == "assistant"
            ]
            thoughts = [_fold(turn.get("reasoning_content")) for turn in turns]
            trace = arm, bool(requests) and all(thoughts), len(thoughts), set(thoughts)
            answers = _answers(turns)
            peers = {i for a in answers for i in seen.get(a, []) if traces[i][0] != arm}
            for _, separable, length, reasoning in (traces[i] for i in peers):
                if not (trace[1] and separable and trace[2] == length) or trace[3] & reasoning:
                    raise ValueError("copied answer")
            convergent += bool(peers)
            for answer in answers:
                seen.setdefault(answer, []).append(len(traces))
            traces.append(trace)
    return convergent


def _seed_ordered(data: bytes, seed: int) -> bool:
    """Check the builder's row order. ``preflight`` has shown each line is canonical JSON."""
    lines = data.removesuffix(b"\n").split(b"\n")
    keys = [hashlib.sha256(b"[%d,%b]" % (seed, line)).digest() for line in lines]
    return keys == sorted(keys)


def read_ablation(path: Path) -> Ablation:
    """Check a ``build_ablation`` directory with ``preflight`` and the checks it leaves out."""
    try:
        with TemporaryDirectory() as tmp:
            return _read_staged(path, Path(tmp).resolve())
    except OSError:
        raise EvalCardError("ablation manifest", "cannot make temporary copies") from None


def _read_staged(path: Path, stage: Path) -> Ablation:
    role = "ablation manifest"
    raw = _stage(path, stage)
    try:
        gym = g.preflight(stage / "manifest.json")
    except _REJECTED:
        raise EvalCardError(role, "rejected by gym_eval.preflight") from None
    try:
        manifest = _fields(_decode(raw), _MANIFEST_FIELDS)
        student = _public(manifest["student"])
        seed = _integer(manifest["randomization"], -(2**63), 2**63)
        convergent = _integer(manifest["convergent_answer_rows"])
        _integer(manifest["training_budget"], 1)
        splits = cast(dict[str, Object], manifest["splits"])
        for split in splits.values():
            _integer(split["rows"])
        training: dict[str, TrainingArm] = {}
        for arm in "BCD":
            rows = gym.arms[arm]
            models = Counter(_public(str(r["served_model"]).strip()) for r in rows)
            tokens = sum(r["token_count"] for r in rows)
            training[arm] = TrainingArm(
                ARM_NAMES[arm], len(rows), tokens, dict(sorted(models.items()))
            )
    except ValueError:
        raise EvalCardError(role, "invalid or missing field") from None
    try:
        counted = convergent_rows({arm: gym.arms[arm] for arm in BUILDER_ORDER})
    except _REJECTED:
        raise EvalCardError(role, "training arms overlap") from None
    if counted != convergent:
        raise EvalCardError(role, "convergent_answer_rows differs from the training rows")
    if not all(_seed_ordered((stage / g.FILES[arm]).read_bytes(), seed) for arm in "BCD"):
        raise EvalCardError(role, "training rows are not in the order of the stated seed")
    digests = {file: _match(_DIGEST, splits[file]["sha256"]) for file in g.FILES.values()}
    return Ablation(gym, student, seed, convergent, digests, training)


def _read_report(data: bytes) -> str:
    """Return canonical report JSON without the ``synthetic`` flag, which must be false."""
    role = "evaluation report"
    try:
        decoded = _decode(data)
    except ValueError:
        raise EvalCardError(role, "invalid JSON") from None
    if not isinstance(decoded, dict):
        raise EvalCardError(role, "invalid JSON")
    report = cast(g.Row, decoded)
    synthetic = report.pop("synthetic", None)
    if synthetic is True:
        raise EvalCardError(role, "synthetic dry-run reports never get a card")
    if synthetic is not False:
        raise EvalCardError(role, "synthetic flag missing or invalid")
    try:
        # This also refuses a number such as 1e999, which decodes to infinity.
        return g.canonical(report)
    except _REJECTED:
        raise EvalCardError(role, "invalid JSON") from None


def _read_grades(data: bytes) -> list[g.Row]:
    """Check fields only. ``gym_eval.evaluate`` checks values, binding and completeness."""
    rows: list[g.Row] = []
    try:
        for line in data.removesuffix(b"\n").split(b"\n"):
            row = _fields(_decode(line), _GRADE_FIELDS, ("receipt_id",))
            if row.get("receipt_id") is not None:
                _match(_DIGEST, row["receipt_id"])
            rows.append(row)
    except ValueError:
        raise EvalCardError("grades", "invalid row") from None
    return rows


def _trained_runs() -> set[Run]:
    return {(arm, seed) for arm in "BCD" for seed in g.SEEDS}


def _bound_list(
    role: str, data: bytes, kind: str, key: str, report: g.Row, runs: set[Run], fields: set[str]
) -> dict[Run, Object]:
    """Read an optional input that names this evaluation and lists each run once."""
    try:
        top = _fields(_decode(data), {"format", "version", "manifest_sha256", "grades_sha256", key})
        _integer(top["version"], 1, 1)
        if top["format"] != kind or not isinstance(top[key], list):
            raise ValueError("unknown format")
        found: dict[Run, Object] = {}
        items = cast(list[object], top[key])
        for item in items:
            optional = () if key == "checkpoints" else ("hardware", "concurrency", *MEASURES)
            entry = _fields(item, {"arm", "seed", *fields}, optional)
            arm = entry["arm"]
            if not isinstance(arm, str):
                raise ValueError("invalid arm")
            found[arm, _integer(entry["seed"])] = entry
        if found.keys() != runs or len(items) != len(runs):
            raise ValueError("wrong runs")
    except ValueError:
        raise EvalCardError(role, "invalid or missing field, arm or seed") from None
    if any(top[name] != report[name] for name in ("manifest_sha256", "grades_sha256")):
        raise EvalCardError(role, "names a different manifest or grades")
    return found


@dataclass(frozen=True)
class Checkpoint:
    arm: str
    seed: int
    sha256: str


def _read_checkpoints(data: bytes, report: g.Row) -> tuple[Checkpoint, ...]:
    role = "checkpoints"
    found = _bound_list(
        role, data, CHECKPOINT_FORMAT, "checkpoints", report, _trained_runs(), {"sha256"}
    )
    try:
        digests = {run: _match(_DIGEST, entry["sha256"]) for run, entry in found.items()}
    except ValueError:
        raise EvalCardError(role, "invalid digest") from None
    if len(set(digests.values())) != len(digests):
        raise EvalCardError(role, "two runs share a digest")
    return tuple(Checkpoint(arm, seed, digests[arm, seed]) for arm, seed in sorted(digests))


@dataclass(frozen=True)
class Ratio:
    ratio: float | None
    withheld: str | None


@dataclass(frozen=True)
class Measurement:
    per_sample: dict[str, float | None]
    d_ratio_to: dict[str, Ratio]


def _read_measurements(data: bytes, report: g.Row, samples: int) -> dict[str, Measurement]:
    role = "measurements"
    runs = _trained_runs() | {("A", 0)}
    found = _bound_list(role, data, MEASUREMENT_FORMAT, "runs", report, runs, {"samples"})
    values: dict[str, dict[str, list[float | None]]] = {
        m: {a: [] for a in "ABCD"} for m in MEASURES
    }
    conditions: dict[str, set[tuple[str | None, int | None] | None]] = {a: set() for a in "ABCD"}
    try:
        for (arm, _), entry in sorted(found.items()):
            _integer(entry["samples"], samples, samples)
            hardware = _public(entry["hardware"]) if "hardware" in entry else None
            concurrency = _integer(entry["concurrency"], 1) if "concurrency" in entry else None
            stated = hardware is not None and concurrency is not None
            conditions[arm].add((hardware, concurrency) if stated else None)
            for name in MEASURES:
                values[name][arm].append(_measure(name, entry[name]) if name in entry else None)
    except ValueError:
        raise EvalCardError(role, "invalid value") from None

    def ratio(name: str, means: dict[str, float | None], arm: str) -> Ratio:
        left, right = means[arm], means["D"]
        if left is None or right is None:
            return Ratio(None, NOT_MEASURED)
        if name == "latency_ms":
            both = conditions[arm] | conditions["D"]
            if None in both:
                return Ratio(None, "hardware or concurrency not stated")
            if len(both) != 1:
                return Ratio(None, "hardware or concurrency differs")
        if left == 0:
            return Ratio(None, "zero denominator")
        value = right / left
        return Ratio(value, None) if math.isfinite(value) else Ratio(None, "denominator too small")

    result: dict[str, Measurement] = {}
    for name in MEASURES:
        means: dict[str, float | None] = {}
        for arm, totals in values[name].items():
            known = [v for v in totals if v is not None]
            complete = len(known) == len(totals)
            means[arm] = math.fsum(known) / (len(known) * samples) if complete else None
        result[name] = Measurement(means, {arm: ratio(name, means, arm) for arm in ROLES})
    return result


@dataclass(frozen=True)
class Score:
    passed: int
    runs: int
    rate: float


@dataclass(frozen=True)
class Group:
    tasks: int
    arms: dict[str, Score]


@dataclass(frozen=True)
class Comparison:
    role: str
    lift: float
    p_value_one_sided: float
    smallest_possible_p: float
    tasks_better: int
    tasks_tied: int
    tasks_worse: int


@dataclass(frozen=True)
class Seal:
    sha256: str
    sealed: Object
    checked: tuple[str, ...]
    not_checked: tuple[str, ...]


@dataclass(frozen=True)
class Card:
    schema: str
    date: str
    student: str
    manifest_sha256: str
    grades_sha256: str
    verdict: str
    claim: str
    d_versus: dict[str, Comparison]
    d_minus_a_by_seed: dict[str, int]
    d_minus_a_by_pack: dict[str, int]
    pooled: Group
    held_out_sets: dict[str, Group]
    packs: dict[str, Group]
    grades: int
    grades_with_receipt_id: int
    checkpoint_status: str
    checkpoints: tuple[Checkpoint, ...]
    measurement_status: str
    measurements: dict[str, Measurement]
    ablation_seed: int
    convergent_answer_rows: int
    training: dict[str, TrainingArm]
    data_rights_seal: Seal
    method: tuple[str, ...]
    limits: tuple[str, ...]


def _group(report: g.Row, tasks: set[str], samples: int) -> Group:
    """Count passes for some tasks. The report counts arm A once per training seed."""
    arms: dict[str, Score] = {}
    for arm in "ABCD":
        counts = zip(report["tasks"], report["pass_counts_96"][arm], strict=True)
        passed = sum(n for task, n in counts if task in tasks)
        runs = len(tasks) * samples * len(g.SEEDS)
        if arm == "A":
            passed, runs = passed // len(g.SEEDS), runs // len(g.SEEDS)
        arms[arm] = Score(passed, runs, passed / runs)
    return Group(len(tasks), arms)


def _comparison(arm: str, result: g.Row) -> Comparison:
    delta: list[int] = result["task_delta_96"]
    return Comparison(
        ROLES[arm],
        result["lift"],
        result["p"],
        float(g.sign_flip([abs(x) for x in delta])),
        sum(x > 0 for x in delta),
        sum(x == 0 for x in delta),
        sum(x < 0 for x in delta),
    )


def build_card(
    manifest: Path,
    grades: Path,
    report: Path,
    day: str,
    checkpoints: Path | None = None,
    measurements: Path | None = None,
) -> Card:
    """Check every input and assemble the card, or raise ``EvalCardError``."""
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
            raise ValueError("invalid date")
        date.fromisoformat(day)
    except ValueError:
        raise EvalCardError("date", "expected YYYY-MM-DD") from None
    report_data = _load("evaluation report", report, MAX_JSON_BYTES)
    supplied = _read_report(report_data)
    grade_data = _load("grades", grades, MAX_GRADE_BYTES)
    rows = _read_grades(grade_data)
    source = read_ablation(manifest)
    gym = source.gym
    try:
        result = g.evaluate(gym, rows)
    except _REJECTED:
        raise EvalCardError("grades", "rejected by gym_eval.evaluate") from None
    if supplied != g.canonical(result):
        raise EvalCardError("evaluation report", "differs from the recomputed report")
    run_samples = len(rows) // (1 + len(_trained_runs()))
    samples = run_samples // len(gym.tasks)

    inputs: dict[str, str | None] = {f"ablation/{k}": v for k, v in source.split_sha256.items()}
    inputs["ablation/manifest.json#sha256"] = gym.sha
    inputs["evaluation/report.json#grades_sha256"] = result["grades_sha256"]
    inputs["evaluation/report.json"] = hashlib.sha256(report_data).hexdigest()
    inputs["evaluation/grades"] = hashlib.sha256(grade_data).hexdigest()
    extra: dict[str, bytes | None] = {}
    for role, path in (("checkpoints", checkpoints), ("measurements", measurements)):
        data = None if path is None else _load(role, path, MAX_JSON_BYTES)
        extra[role] = data
        inputs[role] = None if data is None else hashlib.sha256(data).hexdigest()
    bound, measured = extra["checkpoints"], extra["measurements"]
    sealed: Object = {
        "scheme": SEAL_SCHEME,
        "inputs": inputs,
        "green_training_rows": {arm: item.rows for arm, item in source.training.items()},
    }
    packs: dict[str, set[str]] = {}
    for task in gym.tasks:
        packs.setdefault(task.split(":")[0], set()).add(task)
    try:
        for pack in packs:
            _public(pack)
    except ValueError:
        raise EvalCardError("ablation manifest", "a held-out pack name cannot be printed") from None
    sets = {
        name: {canonical_problem_id(row) or "" for row in gym.arms[key]}
        for key, name in HELD_OUT.items()
    }
    return Card(
        schema=SCHEMA,
        date=day,
        student=source.student,
        manifest_sha256=gym.sha,
        grades_sha256=result["grades_sha256"],
        verdict=result["verdict"],
        claim=result["claim"],
        d_versus={arm: _comparison(arm, result["D_vs"][arm]) for arm in ROLES},
        d_minus_a_by_seed={
            str(seed): n for seed, n in zip(g.SEEDS, result["seed_delta_counts"], strict=True)
        },
        d_minus_a_by_pack=dict(sorted(result["pack_delta_counts"].items())),
        pooled=_group(result, set(gym.tasks), samples),
        held_out_sets={name: _group(result, tasks, samples) for name, tasks in sets.items()},
        packs={pack: _group(result, tasks, samples) for pack, tasks in sorted(packs.items())},
        grades=len(rows),
        grades_with_receipt_id=sum(row.get("receipt_id") is not None for row in rows),
        checkpoint_status=NOT_BOUND if bound is None else "digests supplied by the caller",
        checkpoints=() if bound is None else _read_checkpoints(bound, result),
        measurement_status=NOT_MEASURED if measured is None else "totals supplied by the caller",
        measurements={} if measured is None else _read_measurements(measured, result, run_samples),
        ablation_seed=source.seed,
        convergent_answer_rows=source.convergent_answer_rows,
        training=source.training,
        data_rights_seal=Seal(g.digest(g.canonical(sealed)), sealed, CHECKED, NOT_CHECKED),
        method=METHOD,
        limits=LIMITS,
    )


# Rendering. Input text reaches Markdown only through _code.


def _code(value: str) -> str:
    """Return a literal code span. ``_NAME`` has no backtick, pipe, space or bracket."""
    return f"`{_match(_NAME, value)}`"


def _table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(map(str, line)) + " |" for line in lines] + [""]


def _bullets(items: Iterable[str]) -> list[str]:
    return [*(f"- {item}" for item in items), ""]


def _rate(score: Score) -> str:
    return f"{score.rate:.2%} ({score.passed}/{score.runs})"


def _measurement_lines(card: Card) -> list[str]:
    if not card.measurements:
        return [f"**{NOT_MEASURED}**: no token, latency or cost input was supplied.", ""]

    def mean(value: float | None) -> str:
        return NOT_MEASURED if value is None else f"{value:.4g}"

    def ratio(value: Ratio) -> str:
        return f"withheld: {value.withheld}" if value.ratio is None else f"{value.ratio:.4g}"

    return [
        "Supplied by the caller and not checked. Means are per sample. Each ratio is D's mean divided by the other arm's, so longer samples weigh more. `actual_usd` is real spend, `list_usd` is a list-price equivalent, and the two are never combined.",
        "",
        *_table(
            ("Measure", "A", "B", "C", "D", "D / C", "D / A", "D / B"),
            (
                (_code(name), *map(mean, m.per_sample.values()), *map(ratio, m.d_ratio_to.values()))
                for name, m in card.measurements.items()
            ),
        ),
    ]


def markdown(card: Card) -> str:
    seal = card.data_rights_seal
    bound = (
        f"Checkpoints: {card.checkpoint_status}, one for each of {len(card.checkpoints)} adapters. The files were not read."
        if card.checkpoints
        else f"**{NOT_BOUND}**: nothing here shows which model files produced these grades."
    )
    groups = [("Both sets pooled", card.pooled)]
    groups += [(f"Set {_code(name)}", group) for name, group in card.held_out_sets.items()]
    groups += [(f"Pack {_code(name)}", group) for name, group in card.packs.items()]
    lines = [
        "# Gym student evaluation card",
        "",
        *_bullets(
            [
                f"Evaluator verdict: {_code(card.verdict)}. Evaluator claim: {_code(card.claim)}. Both are copied unchanged.",
                bound,
                f"**Witness signatures not checked.** {card.grades_with_receipt_id} of {card.grades} grades name a receipt.",
                f"Student: {_code(card.student)}",
                f"Date given by the caller: {card.date}",
                f"Ablation manifest: {_code(card.manifest_sha256)}",
                f"Grades: {_code(card.grades_sha256)}",
            ]
        ),
        "## Comparisons",
        "",
        "Lift is D's pass rate minus the other arm's, in percentage points. p-values are one-sided, and with 8 tasks none can be below 1/256 (0.00390625). D versus A alone decides PASS. The verification claim also needs D versus C.",
        "",
        *_table(
            (
                "Comparison",
                "Role",
                "Lift",
                "p (one-sided)",
                "Smallest possible p",
                "Tasks better / tied / worse",
            ),
            (
                (
                    f"D versus {arm}",
                    c.role,
                    f"{100 * c.lift:+.2f}",
                    c.p_value_one_sided,
                    c.smallest_possible_p,
                    f"{c.tasks_better} / {c.tasks_tied} / {c.tasks_worse}",
                )
                for arm, c in card.d_versus.items()
            ),
        ),
        "D minus A, in passed samples:",
        "",
        *_bullets(
            [
                *(f"Training seed {seed}: {n:+d}" for seed, n in card.d_minus_a_by_seed.items()),
                *(f"Pack {_code(p)}, all seeds: {n:+d}" for p, n in card.d_minus_a_by_pack.items()),
            ]
        ),
        "## Pass rates",
        "",
        "Passed and total samples. Rows for a set or pack are descriptive and were not tested separately.",
        "",
        *_table(
            ("Scope", "Tasks", *(f"{arm} {_code(name)}" for arm, name in ARM_NAMES.items())),
            ((label, x.tasks, *map(_rate, x.arms.values())) for label, x in groups),
        ),
        "## Tokens, latency and cost",
        "",
        *_measurement_lines(card),
        "## Training data",
        "",
        f"Every row is GREEN. Taking the arms in the order B, D, C, {card.convergent_answer_rows} rows repeat an answer from an earlier arm. They share no request or reasoning with the rows they match. Arm A is the untrained student.",
        "",
        *_table(
            ("Arm", "Rows", "Tokens", "Source models (rows)"),
            (
                (
                    f"{arm} {_code(item.name)}",
                    item.rows,
                    item.token_count,
                    ", ".join(f"{_code(m)} ({n})" for m, n in item.source_models.items()),
                )
                for arm, item in card.training.items()
            ),
        ),
    ]
    if card.checkpoints:
        lines += _table(
            ("Arm", "Training seed", "Checkpoint sha256"),
            ((c.arm, c.seed, _code(c.sha256)) for c in card.checkpoints),
        )
    lines += [
        "## Data-rights seal",
        "",
        _code(seal.sha256),
        "",
        "This is the SHA-256 of the `sealed` object in `card.json`, written as JSON with sorted keys and no spaces. That object lists the digest of every input, with null for an optional input that was not supplied.",
        "",
        "Checked:",
        "",
        *_bullets(seal.checked),
        "Not checked:",
        "",
        *_bullets(seal.not_checked),
        "## Method",
        "",
        *_bullets(card.method),
        "## What this card does not show",
        "",
        *_bullets(card.limits),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def publish(card: Card, output: Path) -> None:
    """Place ``card.json`` and ``card.md`` together in a new directory."""
    try:
        _refuse_symlinks("output", output)
        parent = output.absolute().parent
        with TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "card"
            stage.mkdir()
            text = json.dumps(asdict(card), sort_keys=True, indent=2, allow_nan=False) + "\n"
            write_new_file_nofollow(stage, "card.json", text.encode("utf-8"), mode=0o644)
            write_new_file_nofollow(stage, "card.md", markdown(card).encode("utf-8"), mode=0o644)
            fsync_dir_nofollow(stage)
            atomic_place_new(stage, output)
            with contextlib.suppress(OSError):
                fsync_dir_nofollow(parent)
    except FileExistsError:
        raise EvalCardError("output", "already exists") from None
    except OSError:
        raise EvalCardError("output", "cannot be written") from None
