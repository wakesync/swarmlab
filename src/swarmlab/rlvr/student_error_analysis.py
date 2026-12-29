"""Offline paired diagnostics over the predictions file scored by ``gym_eval``.

Input is the manifest and the JSONL given to ``scripts/eval_gym_student.py``:
{"manifest_sha256":"<hex>","arm":"D","seed":1,"task_id":"pack:task","sample":0,
 "passed":false,"receipt_id":"optional"}  (on one line).
A (base) has seed 0 and is reused at every B/C/D seed for the same task and sample.
The manifest's hashed held-out files decide which split owns each task.

A failed row may also carry ``failure_mode``, which ``gym_eval`` ignores and no
current writer emits. ``infra_error`` and ``timeout`` are left out of the primary
result. Reports only ever name modes in ``FAILURE_MODE_VOCABULARY``. Any other label
of 1-64 ASCII letters, digits, dots, underscores or hyphens, alphanumeric first, is
counted as ``other``; anything else is refused. ``unlabelled`` is reserved for missing
modes. All other fields are refused, so task and answer bodies cannot reach a report.
"""

import contextlib
import json
import re
import stat
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr._bounded import (
    fsync_dir_nofollow,
    loads_strict_json,
    open_bounded_regular_stream,
    write_new_file_nofollow,
)

MAX_LINE = 2048
MAX_PREDICTIONS_BYTES = 32 << 20
SAMPLES = 32
ARMS = "ABCD"
EXCLUDED = ("infra_error", "timeout")
UNLABELLED = "unlabelled"
OTHER = "other"
# The only failure modes a report can contain. Supplied text is never exported.
FAILURE_MODE_VOCABULARY = frozenset(
    {
        *EXCLUDED,
        UNLABELLED,
        OTHER,
        "wrong_answer",
        "compile_error",
        "syntax_error",
        "runtime_error",
        "verifier_error",
        "format_error",
        "patch_apply_error",
        "security_rejected",
        "empty_output",
    }
)
REQUIRED = {"manifest_sha256", "arm", "seed", "task_id", "sample", "passed"}
OPTIONAL = {"receipt_id", "failure_mode"}
NOTES = (
    "Splits come from the hashed manifest. Rows name an arm and seed, not an adapter checkpoint. Receipt signatures are not checked. Failure modes are self-reported; labels outside the fixed vocabulary are counted as other.",
    "A base is reused across seeds for the same task and sample; B open-frontier, C unverified matched, D SwarmLab-verified.",
    "D minus C: mean paired pass difference across samples, then seeds, then tasks with usable pairs at every seed. Primary excludes either-side infra errors and timeouts; exclusions may bias lift. Sensitivity counts both as failures. Without failure modes the two are identical.",
    "Direction is the sign of the exact fraction, never of a rounded value. It is descriptive: a split has too few tasks for a useful interval. Use the evaluator verdict and p-values for claims.",
    "Matrices read left to right. Fail-pass is a gain; pass-fail a regression. Mode rates use all primary pairs as denominator; deltas are right minus left. Null means undefined.",
)

type Cell = tuple[str, int, str, int]


class Refusal(ValueError):
    """Safe operator diagnostic containing only fixed text and row numbers."""


@dataclass(frozen=True)
class Row:
    manifest_sha256: str
    cell: Cell
    passed: bool
    mode: str | None

    @property
    def usable(self) -> bool:
        return self.mode not in EXCLUDED


type Cells = dict[Cell, Row]


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected string")
    return value


def _index(value: object) -> int:
    if type(value) is not int:
        raise ValueError("expected integer")
    return value


def _token(value: object) -> str:
    text = _text(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", text):
        raise ValueError("invalid identifier")
    return text


def _parse(line: bytes) -> tuple[Row, g.Row]:
    """Single wire boundary. Never include rejected data in diagnostics."""
    try:
        if len(line) > MAX_LINE:
            raise ValueError
        raw: object = loads_strict_json(line.decode("utf-8"), object_pairs_hook=_unique)
        if not isinstance(raw, dict):
            raise ValueError
        row = cast(g.Row, raw)
        if not REQUIRED <= row.keys() <= REQUIRED | OPTIONAL:
            raise ValueError
        cell = _text(row["arm"]), _index(row["seed"]), _text(row["task_id"]), _index(row["sample"])
        passed: object = row["passed"]
        if type(passed) is not bool:
            raise ValueError
        receipt: object = row.get("receipt_id")
        if receipt is not None and not re.fullmatch(r"[!-~]{0,256}", _text(receipt)):
            raise ValueError
        mode = None
        if "failure_mode" in row:
            mode = _token(row["failure_mode"])
            if passed or mode == UNLABELLED:
                raise ValueError
            if mode not in FAILURE_MODE_VOCABULARY:
                mode = OTHER
        return Row(_text(row["manifest_sha256"]), cell, passed, mode), row
    except (ValueError, RecursionError):
        raise ValueError("invalid student evaluation row") from None


def _safe(path: Path) -> Path:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise Refusal("symlink refused")
    return path


def _read(path: Path, gym: g.Gym) -> tuple[Cells, list[g.Row]]:
    """Read exactly one row per cell of the evaluator's grid, bound to its manifest."""
    expected: set[Cell] = {
        (arm, seed, task, sample)
        for arm in ARMS
        for seed in ((0,) if arm == "A" else g.SEEDS)
        for task in gym.tasks
        for sample in range(SAMPLES)
    }
    cells: Cells = {}
    raws: list[g.Row] = []
    checked = _safe(path)
    try:
        stream = open_bounded_regular_stream(
            checked,
            max_bytes=MAX_PREDICTIONS_BYTES,
            refuse_ancestor_symlinks=False,
        )
    except ValueError as exc:
        msg = str(exc)
        if "exceeds maximum" in msg:
            raise Refusal("input file too large") from None
        raise Refusal("expected regular file") from None
    with stream:
        while line := stream.readline(MAX_LINE + 1):
            number = len(cells) + 1
            try:
                row, raw = _parse(line)
            except ValueError:
                raise Refusal(f"line {number}: invalid student evaluation row") from None
            if row.manifest_sha256 != gym.sha:
                raise Refusal(f"line {number}: row bound to another manifest")
            if row.cell in cells:
                raise Refusal(f"line {number}: duplicate cell")
            if row.cell not in expected:
                raise Refusal(f"line {number}: cell outside evaluation grid")
            cells[row.cell] = row
            raws.append(raw)
    if len(cells) != len(expected):
        raise Refusal("incomplete evaluation grid")
    return cells, raws


@dataclass(frozen=True)
class Pair:
    seed: int
    task: str
    left: Row
    right: Row

    @property
    def usable(self) -> bool:
        return self.left.usable and self.right.usable

    @property
    def delta(self) -> int:
        return int(self.right.passed) - int(self.left.passed)


@dataclass(frozen=True)
class Lift:
    tasks: int
    total_tasks: int
    dropped_tasks: int
    estimate: float | None
    exact: str | None
    direction: str


def _mean(values: list[Fraction]) -> Fraction:
    return sum(values, Fraction()) / len(values)


def _lift(pairs: list[Pair], total: int) -> Lift:
    groups: dict[str, dict[int, list[Fraction]]] = defaultdict(lambda: defaultdict(list))
    for p in pairs:
        groups[p.task][p.seed].append(Fraction(p.delta))
    means = [
        _mean([_mean(samples) for samples in group.values()])
        for group in groups.values()
        if len(group) == len(g.SEEDS)
    ]
    n = len(means)
    if not means:
        return Lift(0, total, total, None, None, "undefined")
    exact = _mean(means)
    direction = "positive" if exact > 0 else "negative" if exact < 0 else "tie"
    return Lift(n, total, total - n, float(exact), str(exact), direction)


@dataclass(frozen=True)
class Matrix:
    pass_pass: int
    pass_fail: int
    fail_pass: int
    fail_fail: int


def _matrix(pairs: list[Pair]) -> Matrix:
    counts = Counter((p.left.passed, p.right.passed) for p in pairs)
    return Matrix(
        counts[True, True], counts[True, False], counts[False, True], counts[False, False]
    )


@dataclass(frozen=True)
class Summary:
    pairs: int
    excluded: int
    primary: Matrix
    as_failures: Matrix
    left_infra_error: int
    left_timeout: int
    right_infra_error: int
    right_timeout: int


def _summary(pairs: list[Pair]) -> Summary:
    valid = [p for p in pairs if p.usable]
    left = Counter(p.left.mode for p in pairs)
    right = Counter(p.right.mode for p in pairs)
    return Summary(
        len(pairs),
        len(pairs) - len(valid),
        _matrix(valid),
        _matrix(pairs),
        left["infra_error"],
        left["timeout"],
        right["infra_error"],
        right["timeout"],
    )


@dataclass(frozen=True)
class ModeDelta:
    denominator: int
    left: int
    right: int
    change: int
    left_rate: float
    right_rate: float
    rate_change: float


def _modes(valid: list[Pair]) -> dict[str, ModeDelta]:
    left = Counter(p.left.mode or UNLABELLED for p in valid if not p.left.passed)
    right = Counter(p.right.mode or UNLABELLED for p in valid if not p.right.passed)
    n = len(valid)
    return {
        k: ModeDelta(
            n,
            left[k],
            right[k],
            right[k] - left[k],
            left[k] / n,
            right[k] / n,
            (right[k] - left[k]) / n,
        )
        for k in sorted(left.keys() | right.keys())
    }


@dataclass(frozen=True)
class Comparison:
    total: Summary
    by_pack: dict[str, Summary]
    by_seed: dict[int, Summary]
    by_task: dict[str, Summary]
    modes: dict[str, ModeDelta]


@dataclass(frozen=True)
class Transfer:
    rows: int
    base_rows: int
    primary: Lift
    as_failures: Lift
    sensitivity_warning: str | None
    comparisons: dict[str, Comparison]


def _transfer(cells: Cells, tasks: list[str]) -> Transfer:
    comparisons: dict[str, Comparison] = {}
    verification: list[Pair] = []
    for a, b in combinations(ARMS, 2):
        pairs = [
            Pair(
                seed,
                task,
                cells[a, 0 if a == "A" else seed, task, sample],
                cells[b, seed, task, sample],
            )
            for seed in g.SEEDS
            for task in tasks
            for sample in range(SAMPLES)
        ]
        comparisons[a + b] = _compare(pairs)
        if (a, b) == ("C", "D"):
            verification = pairs
    primary = _lift([p for p in verification if p.usable], len(tasks))
    sensitivity = _lift(verification, len(tasks))
    warning = (
        f"Primary ({primary.direction}) and as-failures ({sensitivity.direction}) "
        "directions disagree."
        if primary.direction != sensitivity.direction
        else None
    )
    base = len(tasks) * SAMPLES
    return Transfer(base * (1 + 3 * len(g.SEEDS)), base, primary, sensitivity, warning, comparisons)


def _compare(pairs: list[Pair]) -> Comparison:
    packs: dict[str, list[Pair]] = defaultdict(list)
    runs: dict[int, list[Pair]] = defaultdict(list)
    tasks: dict[str, list[Pair]] = defaultdict(list)
    for p in pairs:
        packs[p.task.partition(":")[0]].append(p)
        runs[p.seed].append(p)
        tasks[p.task].append(p)
    valid = [p for p in pairs if p.usable]
    return Comparison(
        _summary(pairs),
        {k: _summary(v) for k, v in packs.items()},
        {k: _summary(v) for k, v in runs.items()},
        {k: _summary(v) for k, v in tasks.items()},
        _modes(valid),
    )


@dataclass(frozen=True)
class Report:
    student: str
    manifest_sha256: str
    grades_sha256: str
    verdict: str
    claim: str
    notes: tuple[str, ...]
    transfers: dict[str, Transfer]


def analyze(manifest: Path, predictions: Path) -> Report:
    try:
        if not _safe(manifest).is_file():
            raise Refusal("expected regular file")
        # preflight opens these with a blocking open, so a FIFO would hang it.
        for name in g.FILES.values():
            if not stat.S_ISREG(_safe(manifest.parent / name).lstat().st_mode):
                raise Refusal("expected regular file")
        gym = g.preflight(manifest)
        splits = {
            f"held_out_{role}": sorted({d.canonical_problem_id(r) or "" for r in gym.arms[role]})
            for role in ("repo", "harness")
        }
        for task in gym.tasks:
            for part in task.split(":", 1):
                _token(part)
    except Refusal as exc:
        raise Refusal(f"manifest: {exc}") from None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError):
        raise Refusal("manifest: preflight failed") from None
    try:
        cells, rows = _read(predictions, gym)
    except Refusal as exc:
        raise Refusal(f"predictions: {exc}") from None
    except OSError:
        raise Refusal("predictions: cannot read input file") from None
    try:
        result = g.evaluate(gym, rows)
    except ValueError:
        # The grid and binding are already proven, so only the headroom stop is left.
        raise Refusal("predictions: evaluator refused base headroom") from None
    return Report(
        g.STUDENT,
        gym.sha,
        result["grades_sha256"],
        result["verdict"],
        result["claim"],
        NOTES,
        {split: _transfer(cells, tasks) for split, tasks in splits.items()},
    )


def markdown(report: Report) -> str:
    lines = [
        "# Held-out verification lift",
        "",
        f"- Student: `{report.student}`",
        f"- Manifest: `{report.manifest_sha256}`",
        f"- Grades: `{report.grades_sha256}`",
        f"- Evaluator verdict over both splits: **{report.verdict}**, claim `{report.claim}`",
        *(f"- {note}" for note in report.notes),
        "",
    ]
    for split, t in report.transfers.items():
        lines.extend([f"## `{split}` ({t.rows} rows, {t.base_rows} base)", ""])
        for label, lift in [("D minus C", t.primary), ("As failures", t.as_failures)]:
            lines.append(
                f"- {label}: {json.dumps(lift.estimate)} (exact {lift.exact or 'null'}), "
                f"**{lift.direction}** ({lift.tasks} of {lift.total_tasks} tasks; "
                f"{lift.dropped_tasks} dropped for a seed with no usable pair)"
            )
        if t.sensitivity_warning:
            lines.append(f"- **{t.sensitivity_warning}**")
        for arms, c in t.comparisons.items():
            lines.extend(["", f"### {arms} (descriptive)", ""])
            if arms.startswith("A"):
                lines.extend(["Counts are pairs; each base row repeats once per seed.", ""])
            lines.extend(
                [
                    "Matrices: pass-pass / pass-fail / fail-pass / fail-fail. Infra and timeout counts are left / right.",
                    "",
                    "| Scope | Pairs | Excluded | Primary | As failures | Infra | Timeout |",
                    "|---|---:|---:|---|---|---|---|",
                ]
            )

            # All untrusted labels are token-validated (no backticks, pipes or HTML)
            # and escaped as literal Markdown code spans.
            def add(label: str, s: Summary) -> None:
                def fmt(m: Matrix) -> str:
                    return f"{m.pass_pass}/{m.pass_fail}/{m.fail_pass}/{m.fail_fail}"

                lines.append(
                    f"| `{label}` | {s.pairs} | {s.excluded} | {fmt(s.primary)} | {fmt(s.as_failures)} | {s.left_infra_error}/{s.right_infra_error} | {s.left_timeout}/{s.right_timeout} |"
                )

            add("total", c.total)
            for pack, s in c.by_pack.items():
                add(f"pack {pack}", s)
            for seed, s in c.by_seed.items():
                add(f"seed {seed}", s)
            for task, s in c.by_task.items():
                add(f"task {task}", s)
            lines.append("")
            for mode, delta in c.modes.items():
                lines.append(
                    f"- `{mode}` (n={delta.denominator}): {delta.left} to {delta.right} ({delta.change:+d}); rate {delta.left_rate:.6g} to {delta.right_rate:.6g} ({delta.rate_change:+.6g})"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def publish(report: Report, output: Path) -> None:
    """Publish both reports together under a new name in an existing directory."""
    _safe(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        write_new_file_nofollow(
            stage,
            "report.json",
            (json.dumps(asdict(report), sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
            mode=0o644,
        )
        write_new_file_nofollow(stage, "report.md", markdown(report).encode("utf-8"), mode=0o644)
        fsync_dir_nofollow(stage)
        atomic_place_new(stage, output)
        with contextlib.suppress(OSError):
            fsync_dir_nofollow(output.parent)
