import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.rlvr import distill as d
from swarmlab.rlvr import eval_card as e
from swarmlab.rlvr import gym_eval as g

type Row = dict[str, Any]
type Edit = Callable[[Row], object]

ROOT = Path(__file__).resolve().parents[1]
MARKER = "zqmarker9137"
BODY = "heldoutbody5521"
DAY = "2026-12-24"
FILES = ("openfrontier", "unverified", "sft_train", "held_out_repo", "held_out_harness")
RUNS = [("A", 0), *((arm, seed) for arm in "BCD" for seed in g.SEEDS)]


def export(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(g.canonical(row) + "\n" for row in rows))


def corpus_row(file: str, i: int) -> Row:
    held = file.startswith("held")
    key = f"{file}-{i}"
    model = "deepseek-r1" if file == "openfrontier" else "qwen3-32b"
    # The cpu pack has all four repo tasks and one harness task.
    pack = "cpu-v1" if file == "held_out_repo" or i == 0 else "net-v1"
    return {
        "served_model": model,
        "provider_model": model,
        "rights_class": "open_weight_oss",
        "provider_model_verified": True,
        "attempt_id": key,
        "episode_id": key,
        "request_id": f"swr-{key}",
        "problem_id": f"{pack}:heldtask-{key}" if held else f"train:family-{i // 20}",
        "problem_family": key if held else f"family-{i // 20}",
        "repo_id": key,
        "harness_id": key,
        "root_attempt_id": key,
        "token_count": 32,
        "witness_verified": file != "unverified",
        "messages": [
            {"role": "user", "content": f"{BODY} prompt {key}"},
            {"role": "assistant", "content": f"{BODY} {key}", "reasoning_content": "plan"},
        ],
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real 16 x 20 build_ablation output."""
    root = tmp_path_factory.mktemp("corpus")
    corpus = {f: [corpus_row(f, i) for i in range(4 if "held" in f else 320)] for f in FILES}
    for file, rows in corpus.items():
        export(root / f"{file}.jsonl", rows)
    events = [{"http": 200, **row} for rows in corpus.values() for row in rows]
    export(root / "events", events)
    d.build_ablation(root, root / "events", root / "built", g.STUDENT, 7)
    return root / "built"


def passes(arm: str, seed: int, task: str) -> int:
    """Passed samples of 32. D ties C on one task, loses one and wins six."""
    if arm != "D":
        return {"A": 8, "B": 12, "C": 16}[arm]
    if task.endswith("repo-0"):
        return 16
    if task.endswith("harness-1"):
        return 12
    return 25 if task.endswith("harness-3") and seed == 1 else 24


@cache
def built_gym(built: Path) -> g.Gym:
    return g.preflight(built / "manifest.json")


class Inputs:
    """Valid inputs that a test can damage before building the card."""

    def __init__(self, root: Path, built: Path) -> None:
        self.root = root
        shutil.copytree(built, root / "ablation")
        self.manifest = root / "ablation/manifest.json"
        self.grades = root / "grades.jsonl"
        self.report = root / "report/report.json"
        self.gym = built_gym(built)
        self.rows: list[Row] = [
            {
                "manifest_sha256": self.gym.sha,
                "arm": arm,
                "seed": seed,
                "task_id": task,
                "sample": i,
                "passed": i < passes(arm, seed, task),
            }
            for arm, seed in RUNS
            for task in self.gym.tasks
            for i in range(32)
        ]
        self.rows[0]["receipt_id"] = "ab" * 32
        export(self.grades, self.rows)

    def evaluate(self, *source: str) -> None:
        """Run the real evaluator script."""
        script = str(ROOT / "scripts/eval_gym_student.py")
        out = ["--manifest", str(self.manifest), "--out", str(self.report.parent)]
        source = source or ("--predictions", str(self.grades))
        done = subprocess.run(
            [sys.executable, "-B", script, *out, *source], capture_output=True, check=False
        )
        assert done.returncode in (0, 1) and self.report.is_file()

    def rebind(self) -> None:
        """Make the grades and a fresh real report name the current manifest."""
        self.gym = g.preflight(self.manifest)
        for row in self.rows:
            row["manifest_sha256"] = self.gym.sha
        export(self.grades, self.rows)
        shutil.rmtree(self.report.parent, ignore_errors=True)
        self.evaluate()

    def edit_report(self, edit: Edit) -> None:
        report = json.loads(self.report.read_text())
        edit(report)
        self.report.write_text(json.dumps(report))

    def edit_split(self, file: str, edit: Edit) -> None:
        """Change one row and rebind the manifest to the changed file."""
        path = self.manifest.parent / file
        rows = d.read_rows(path)
        edit(rows[0])
        export(path, rows)
        self.edit_manifest(lambda m: m["splits"][file].update(sha256=g.digest(path.read_text())))

    def edit_manifest(self, edit: Edit, rehash: bool = True) -> None:
        manifest = json.loads(self.manifest.read_text())
        edit(manifest)
        if rehash:
            manifest.pop("sha256", None)
            manifest["sha256"] = g.digest(g.canonical(manifest))
        self.manifest.write_text(g.canonical(manifest) + "\n")

    def optional(self, kind: str, key: str, items: list[Row], **changes: object) -> Path:
        report = json.loads(self.report.read_text())
        bound = {name: report[name] for name in ("manifest_sha256", "grades_sha256")}
        path = self.root / f"{key}.json"
        path.write_text(json.dumps({"format": kind, "version": 1, **bound, key: items, **changes}))
        return path

    def checkpoints(self, items: list[Row] | None = None, **changes: object) -> Path:
        default = [{"arm": a, "seed": s, "sha256": digest(a, s)} for a, s in RUNS[1:]]
        return self.optional(
            e.CHECKPOINT_FORMAT, "checkpoints", default if items is None else items, **changes
        )

    def measurements(self, items: list[Row] | None = None, **changes: object) -> Path:
        return self.optional(
            e.MEASUREMENT_FORMAT, "runs", measured() if items is None else items, **changes
        )

    def card(
        self, day: str = DAY, checkpoints: Path | None = None, measurements: Path | None = None
    ) -> e.Card:
        return e.build_card(self.manifest, self.grades, self.report, day, checkpoints, measurements)

    def refuse(self, role: str, reason: str, **optional: Path) -> None:
        with pytest.raises(e.EvalCardError) as caught:
            self.card(**cast(Row, optional))
        assert (caught.value.role, caught.value.reason) == (role, reason)
        assert MARKER not in str(caught.value) and str(self.root) not in str(caught.value)
        assert caught.value.__suppress_context__ or caught.value.__context__ is None

    def run(self, *extra: str, out: str = "out") -> subprocess.CompletedProcess[str]:
        args = ["--manifest", str(self.manifest), "--predictions", str(self.grades)]
        args += ["--report", str(self.report), "--out", str(self.root / out), "--date", DAY]
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/render_gym_eval_card.py"), *args, *extra],
            capture_output=True,
            text=True,
            check=False,
        )


def digest(arm: str, seed: int) -> str:
    return hashlib.sha256(f"{arm}{seed}".encode()).hexdigest()


def measured() -> list[Row]:
    """Totals per run of 256 samples. D is shorter and slower than C, which cost nothing."""
    return [
        {
            "arm": arm,
            "seed": seed,
            "samples": 256,
            "hardware": "gpu-small" if arm == "A" else "gpu-large",
            "concurrency": 8,
            "prompt_tokens": 2560,
            "completion_tokens": 256 * (50 + seed if arm == "D" else 104),
            "latency_ms": 768.0 if arm == "D" else 512.0,
            "actual_usd": 0 if arm == "C" else 0.5,
            **({} if (arm, seed) == ("B", 2) else {"list_usd": 3 if arm == "D" else 2}),
        }
        for arm, seed in RUNS
    ]


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory, built: Path) -> Path:
    root = tmp_path_factory.mktemp("evaluated")
    Inputs(root, built).evaluate()
    return root / "report"


@pytest.fixture
def inputs(tmp_path: Path, built: Path, evaluated: Path) -> Inputs:
    value = Inputs(tmp_path, built)
    shutil.copytree(evaluated, tmp_path / "report")
    return value


def test_card_matches_the_real_evaluator(inputs: Inputs) -> None:
    report = json.loads(inputs.report.read_text())
    card = inputs.card()
    assert (card.verdict, card.claim) == ("PASS", "verification")
    assert (card.verdict, card.claim) == (report["verdict"], report["claim"])
    assert list(card.d_versus) == ["C", "A", "B"]
    main = card.d_versus["C"]
    # Six wins (24, one 25), a tie and a loss of 12. Two of 128 sign patterns reach the sum.
    assert (main.lift, main.p_value_one_sided) == (133 / 768, 2 / 128)
    assert main.smallest_possible_p == 2 / 256
    assert (main.tasks_better, main.tasks_tied, main.tasks_worse) == (6, 1, 1)
    assert card.d_versus["A"].p_value_one_sided == 1 / 256
    assert card.pooled.arms["A"] == e.Score(64, 256, 0.25)
    assert card.pooled.arms["D"].passed == 517
    # Sets and packs split the same tasks differently.
    assert [x.tasks for x in card.held_out_sets.values()] == [4, 4]
    assert [x.arms["D"].passed for x in card.held_out_sets.values()] == [264, 253]
    assert {k: x.tasks for k, x in card.packs.items()} == {"cpu-v1": 5, "net-v1": 3}
    assert (card.grades, card.grades_with_receipt_id) == (2560, 1)
    assert card.training["B"] == e.TrainingArm("openfrontier", 320, 10240, {"deepseek-r1": 320})


def test_nine_rows_per_family(inputs: Inputs, built: Path) -> None:
    def edit(file: str, rows: list[Row]) -> None:
        if not file.startswith("held"):
            rows[:] = [row for i, row in enumerate(rows) if i % 20 < 9]

    inputs.manifest = copy_sources(built, inputs.root, edit)
    inputs.rebind()
    card = inputs.card()
    assert card.claim == "verification"
    assert card.training["D"] == e.TrainingArm("swarmlab_verified", 144, 4608, {"qwen3-32b": 144})
    assert "| 144 | 4608 |" in e.markdown(card)


def test_failed_verdict_is_copied(inputs: Inputs) -> None:
    for row in inputs.rows:
        if row["arm"] == "D":
            row["passed"] = row["sample"] < 9
    export(inputs.grades, inputs.rows)
    shutil.rmtree(inputs.report.parent)
    inputs.evaluate()
    card = inputs.card()
    assert (card.verdict, card.claim) == ("FAIL", "none")
    assert card.d_versus["C"].p_value_one_sided == 1.0
    assert "Evaluator verdict: `FAIL`. Evaluator claim: `none`." in e.markdown(card)
    done = inputs.run()
    assert (done.returncode, done.stderr) == (0, "")


def test_pass_without_the_verification_claim(inputs: Inputs) -> None:
    for row in inputs.rows:
        if row["arm"] == "C":
            row["passed"] = row["sample"] < 27
    inputs.rebind()
    card = inputs.card()
    assert (card.verdict, card.claim) == ("PASS", "distillation-lift-only")
    assert card.d_versus["C"].lift < 0 < card.d_versus["A"].lift
    text = e.markdown(card)
    assert "Evaluator claim: `distillation-lift-only`." in text
    assert "D versus A alone decides PASS. The verification claim also needs D versus C." in text


def test_real_dry_run_is_refused(inputs: Inputs) -> None:
    shutil.rmtree(inputs.report.parent)
    inputs.evaluate("--dry-run")
    assert json.loads(inputs.report.read_text())["synthetic"] is True
    inputs.refuse("evaluation report", "synthetic dry-run reports never get a card")


LITERAL = """\
# Gym student evaluation card

- Evaluator verdict: `PASS`. Evaluator claim: `verification`. Both are copied unchanged.
- **checkpoint not bound**: nothing here shows which model files produced these grades.
- **Witness signatures not checked.** 1 of 2560 grades name a receipt.
- Student: `Qwen/Qwen3.5-4B`
- Date given by the caller: 2026-12-24
- Ablation manifest: `MANIFEST`
- Grades: `GRADES`

## Comparisons

Lift is D's pass rate minus the other arm's, in percentage points. p-values are one-sided, and with 8 tasks none can be below 1/256 (0.00390625). D versus A alone decides PASS. The verification claim also needs D versus C.

| Comparison | Role | Lift | p (one-sided) | Smallest possible p | Tasks better / tied / worse |
| --- | --- | --- | --- | --- | --- |
| D versus C | verification comparison | +17.32 | 0.015625 | 0.0078125 | 6 / 1 / 1 |
| D versus A | lift gate | +42.32 | 0.00390625 | 0.00390625 | 8 / 0 / 0 |
| D versus B | reported, not a gate | +29.82 | 0.0078125 | 0.0078125 | 7 / 1 / 0 |

D minus A, in passed samples:

- Training seed 1: +109
- Training seed 2: +108
- Training seed 3: +108
- Pack `cpu-v1`, all seeds: +216
- Pack `net-v1`, all seeds: +109

## Pass rates

Passed and total samples. Rows for a set or pack are descriptive and were not tested separately.

| Scope | Tasks | A `base` | B `openfrontier` | C `unverified_matched` | D `swarmlab_verified` |
| --- | --- | --- | --- | --- | --- |
| Both sets pooled | 8 | 25.00% (64/256) | 37.50% (288/768) | 50.00% (384/768) | 67.32% (517/768) |
| Set `held_out_repo` | 4 | 25.00% (32/128) | 37.50% (144/384) | 50.00% (192/384) | 68.75% (264/384) |
| Set `held_out_harness` | 4 | 25.00% (32/128) | 37.50% (144/384) | 50.00% (192/384) | 65.89% (253/384) |
| Pack `cpu-v1` | 5 | 25.00% (40/160) | 37.50% (180/480) | 50.00% (240/480) | 70.00% (336/480) |
| Pack `net-v1` | 3 | 25.00% (24/96) | 37.50% (108/288) | 50.00% (144/288) | 62.85% (181/288) |

## Tokens, latency and cost

**not measured**: no token, latency or cost input was supplied.

"""


def test_literal_markdown(inputs: Inputs) -> None:
    text = e.markdown(inputs.card())
    assert text[: text.index("## Training data")] == LITERAL.replace(
        "MANIFEST", inputs.gym.sha
    ).replace("GRADES", json.loads(inputs.report.read_text())["grades_sha256"])


def test_checkpoints(inputs: Inputs) -> None:
    card = inputs.card()
    assert (card.checkpoint_status, card.checkpoints) == ("checkpoint not bound", ())
    assert (card.measurement_status, card.measurements) == ("not measured", {})
    assert "**checkpoint not bound**" in e.markdown(card)
    card = inputs.card(checkpoints=inputs.checkpoints())
    assert card.checkpoints[0] == e.Checkpoint("B", 1, digest("B", 1))
    assert len(card.checkpoints) == 9
    text = e.markdown(card)
    assert "checkpoint not bound" not in text and digest("D", 3) in text


def test_measurements(inputs: Inputs) -> None:
    card = inputs.card(measurements=inputs.measurements())
    tokens = card.measurements["completion_tokens"]
    assert tokens.per_sample == {"A": 104, "B": 104, "C": 104, "D": 52}
    assert tokens.d_ratio_to["C"] == e.Ratio(0.5, None)
    latency = card.measurements["latency_ms"].d_ratio_to
    assert latency == {
        "C": e.Ratio(1.5, None),
        "A": e.Ratio(None, "hardware or concurrency differs"),
        "B": e.Ratio(1.5, None),
    }
    assert card.measurements["actual_usd"].d_ratio_to["C"] == e.Ratio(None, "zero denominator")
    listed = card.measurements["list_usd"]
    assert listed.per_sample["B"] is None
    assert listed.d_ratio_to["B"] == e.Ratio(None, "not measured")
    assert "| `list_usd` | 0.007812 | not measured |" in e.markdown(card)
    unstated = e.Ratio(None, "hardware or concurrency not stated")
    for missing in (["hardware"], ["concurrency"], ["hardware", "concurrency"]):
        runs = measured()
        for key in missing:
            del runs[-1][key]
        card = inputs.card(measurements=inputs.measurements(runs))
        assert card.measurements["latency_ms"].d_ratio_to["C"] == unstated
        assert card.measurements["completion_tokens"] == tokens


def test_output_has_no_held_out_content(inputs: Inputs) -> None:
    e.publish(inputs.card(), inputs.root / "out")
    text = "".join(p.read_text() for p in (inputs.root / "out").iterdir())
    for hidden in (BODY, "heldtask", "ab" * 32, str(inputs.root)):
        assert hidden not in text


def test_publish_is_deterministic_and_never_overwrites(inputs: Inputs) -> None:
    for out in ("one", "two"):
        e.publish(inputs.card(), inputs.root / out)
    one, two = (
        {p.name: p.read_bytes() for p in (inputs.root / out).iterdir()} for out in ("one", "two")
    )
    assert one == two and sorted(one) == ["card.json", "card.md"]
    with pytest.raises(e.EvalCardError, match="output: already exists"):
        e.publish(inputs.card("2026-12-25"), inputs.root / "one")
    assert (inputs.root / "one/card.json").read_bytes() == one["card.json"]
    with pytest.raises(e.EvalCardError, match="output: cannot be written"):
        e.publish(inputs.card(), inputs.root / "missing" / "out")
    (inputs.root / "link").symlink_to(inputs.root)
    with pytest.raises(e.EvalCardError, match="output: symlink refused"):
        e.publish(inputs.card(), inputs.root / "link" / "out")


def test_seal(inputs: Inputs) -> None:
    seal = inputs.card().data_rights_seal
    text = json.dumps(seal.sealed, sort_keys=True, separators=(",", ":"))
    assert seal.sha256 == hashlib.sha256(text.encode()).hexdigest()
    names = cast(Row, seal.sealed["inputs"])
    assert len(names) == 12 and names["checkpoints"] is None and names["measurements"] is None
    assert names["evaluation/grades"] == hashlib.sha256(inputs.grades.read_bytes()).hexdigest()
    assert seal.sealed["green_training_rows"] == {"B": 320, "C": 320, "D": 320}
    # The date is not an input. An optional file is.
    assert inputs.card("2026-01-01").data_rights_seal == seal
    bound = inputs.card(checkpoints=inputs.checkpoints()).data_rights_seal
    assert bound.sha256 != seal.sha256


DIFFERS = "differs from the recomputed report"
REPORT_EDITS: list[tuple[Edit, str]] = [
    (lambda r: r.update(manifest_sha256="0" * 64), DIFFERS),
    (lambda r: r.update(grades_sha256="0" * 64), DIFFERS),
    (lambda r: r.update(claim=MARKER), DIFFERS),
    (lambda r: r.update(verdict="FAIL"), DIFFERS),
    (lambda r: r["tasks"].reverse(), DIFFERS),
    (lambda r: r["receipt_ids"].clear(), DIFFERS),
    (lambda r: r["pass_counts_96"]["C"].append(1), DIFFERS),
    (lambda r: r["D_vs"]["C"].update(p=0.001), DIFFERS),
    (lambda r: r["D_vs"]["A"].update(lift=0.9), DIFFERS),
    (lambda r: r["seed_delta_counts"].reverse(), DIFFERS),
    (lambda r: r["pack_delta_counts"].popitem(), DIFFERS),
    (lambda r: r.pop("claim"), DIFFERS),
    (lambda r: r.update(prompt=MARKER), DIFFERS),
    (lambda r: r.update(synthetic=True), "synthetic dry-run reports never get a card"),
    (lambda r: r.update(synthetic=0), "synthetic flag missing or invalid"),
    (lambda r: r.pop("synthetic"), "synthetic flag missing or invalid"),
]


@pytest.mark.parametrize(("edit", "reason"), REPORT_EDITS)
def test_report_refusals(inputs: Inputs, edit: Edit, reason: str) -> None:
    inputs.edit_report(edit)
    inputs.refuse("evaluation report", reason)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        *[
            ({key: MARKER}, "invalid row")
            for key in ("prompt", "answer", "patch", "messages", "diff", "receipt_id")
        ],
        *[
            ({key: MARKER}, "rejected by gym_eval.evaluate")
            for key in ("manifest_sha256", "arm", "seed", "task_id", "sample", "passed")
        ],
        ({"task_id": [MARKER]}, "rejected by gym_eval.evaluate"),
        ({"seed": 1}, "rejected by gym_eval.evaluate"),
        ({"sample": 32}, "rejected by gym_eval.evaluate"),
        ({"passed": 1}, "rejected by gym_eval.evaluate"),
    ],
)
def test_grade_refusals(inputs: Inputs, change: Row, reason: str) -> None:
    inputs.rows[0].update(change)
    export(inputs.grades, inputs.rows)
    inputs.refuse("grades", reason)


def test_grade_counts(inputs: Inputs) -> None:
    for rows in (inputs.rows[:-1], [*inputs.rows, inputs.rows[0]]):
        export(inputs.grades, rows)
        inputs.refuse("grades", "rejected by gym_eval.evaluate")
    inputs.rows[-1]["passed"] = not inputs.rows[-1]["passed"]
    export(inputs.grades, inputs.rows)
    inputs.refuse("evaluation report", DIFFERS)
    inputs.grades.write_text("")
    inputs.refuse("grades", "invalid row")


PREFLIGHT = "rejected by gym_eval.preflight"
FIELD = "invalid or missing field"
MANIFEST_EDITS: list[tuple[Edit, bool, str]] = [
    (lambda m: m.update(randomization=8), False, PREFLIGHT),
    (lambda m: m.update(sha256="0" * 64), False, PREFLIGHT),
    (lambda m: m.pop("sha256"), False, PREFLIGHT),
    (lambda m: m.pop("splits"), True, PREFLIGHT),
    (lambda m: m.update(student=MARKER), True, PREFLIGHT),
    (lambda m: m.update(training_budget=1), True, PREFLIGHT),
    (lambda m: m["splits"].pop("arm_base.jsonl"), True, PREFLIGHT),
    (lambda m: m["splits"]["held_out_repo.jsonl"].update(rows=5), True, PREFLIGHT),
    (lambda m: m["splits"]["held_out_repo.jsonl"].update(sha256=MARKER), True, PREFLIGHT),
    (lambda m: m.update(note=MARKER), True, FIELD),
    (lambda m: m.update(convergent_answer_rows=MARKER), True, FIELD),
    (lambda m: m.pop("randomization"), True, FIELD),
]


@pytest.mark.parametrize(("edit", "rehash", "reason"), MANIFEST_EDITS)
def test_manifest_refusals(inputs: Inputs, edit: Edit, rehash: bool, reason: str) -> None:
    inputs.edit_manifest(edit, rehash)
    inputs.refuse("ablation manifest", reason)


@pytest.mark.parametrize(
    ("file", "change"),
    [
        ("B", {"served_model": "claude"}),
        ("C", {"provider_model_verified": False}),
        ("D", {"rights_class": MARKER}),
        ("repo", {"provider_model_verified": False}),
        ("D", {"witness_verified": False}),
        ("C", {"witness_verified": True}),
        ("B", {"token_count": 33}),
        ("D", {"repo_id": "held_out_repo-0"}),
    ],
)
def test_training_data_refusals(inputs: Inputs, file: str, change: Row) -> None:
    inputs.edit_split(g.FILES[file], lambda row: row.update(change))
    inputs.refuse("ablation manifest", PREFLIGHT)


def rebuild(built: Path, out: Path, seed: int = 7) -> Path:
    d.build_ablation(built.parent, built.parent / "events", out, g.STUDENT, seed)
    return out / "manifest.json"


def test_a_valid_but_different_ablation_is_refused(inputs: Inputs, built: Path) -> None:
    inputs.manifest = rebuild(built, inputs.root / "other", 8)
    inputs.refuse("grades", "rejected by gym_eval.evaluate")
    inputs.rebind()
    assert inputs.card().ablation_seed == 8


OVERLAP = "training arms overlap"
COUNT = "convergent_answer_rows differs from the training rows"
ORDER = "training rows are not in the order of the stated seed"
REBOUND_EDITS: list[tuple[Edit, str]] = [
    (lambda m: m.update(randomization=123), ORDER),
    (lambda m: m.update(convergent_answer_rows=1), COUNT),
    (lambda m: m.update(convergent_answer_rows=999999), COUNT),
    (lambda m: m.update(convergent_answer_rows=False), FIELD),
    (lambda m: m.update(randomization=7.0), FIELD),
    (lambda m: m.update(training_budget=10240.0), FIELD),
    (lambda m: m["splits"]["arm_base.jsonl"].update(rows=False), FIELD),
    (lambda m: m["splits"]["held_out_repo.jsonl"].update(rows=4.0), FIELD),
]


@pytest.mark.parametrize(("edit", "reason"), REBOUND_EDITS)
def test_fully_rebound_manifest_edits(inputs: Inputs, edit: Edit, reason: str) -> None:
    """The real evaluator accepts each of these, so only the card can object."""
    inputs.edit_manifest(edit)
    inputs.rebind()
    inputs.refuse("ablation manifest", reason)


@pytest.mark.parametrize("key", ["attempt_id", "episode_id", "request_id", "messages"])
def test_fully_rebound_arm_overlap(inputs: Inputs, key: str) -> None:
    taken = inputs.gym.arms["D"][0][key]
    inputs.edit_split(g.FILES["C"], lambda row: row.update({key: taken}))
    inputs.rebind()
    inputs.refuse("ablation manifest", OVERLAP)


def copy_sources(built: Path, root: Path, edit: Callable[[str, list[Row]], object]) -> Path:
    """Edit the builder's inputs, then build them for real. Events name only the attempt."""
    source = root / "sources"
    source.mkdir()
    events: list[Row] = []
    for file in FILES:
        rows = d.read_rows(built.parent / f"{file}.jsonl")
        edit(file, rows)
        export(source / f"{file}.jsonl", rows)
        for row in rows:
            for request in row.get("request_ids", [row["request_id"]]):
                event = {k: v for k, v in row.items() if k != "episode_id"}
                events.append({**event, "http": 200, "request_id": request})
    export(source / "events", events)
    return rebuild(source / "built", root / "edited")


def test_episode_shared_within_one_arm_is_accepted(inputs: Inputs, built: Path) -> None:
    def edit(file: str, rows: list[Row]) -> None:
        if file == "openfrontier":
            rows[1]["episode_id"] = rows[0]["episode_id"]

    inputs.manifest = copy_sources(built, inputs.root, edit)
    inputs.rebind()
    assert inputs.card().claim == "verification"


def test_convergent_answers_are_counted_in_builder_order(inputs: Inputs, built: Path) -> None:
    # Only the order B, D, C counts four rows here. Every other order counts fewer.
    shared = {"openfrontier": ["x"], "sft_train": ["x", "x", "y"], "unverified": ["y", "y"]}

    def edit(file: str, rows: list[Row]) -> None:
        for i, answer in enumerate(shared.get(file, [])):
            rows[i]["messages"][1].update(content=answer, reasoning_content=f"own {file} {i}")

    inputs.manifest = copy_sources(built, inputs.root, edit)
    inputs.rebind()
    card = inputs.card()
    assert card.convergent_answer_rows == 4
    text = "in the order B, D, C, 4 rows repeat an answer from an earlier arm."
    assert text in e.markdown(card)


CALL = {"name": "read", "arguments": "x"}
CALL_TEXT = g.canonical(["tool_calls", [CALL]])


def test_tool_call_matches_the_same_answer_as_text(inputs: Inputs, built: Path) -> None:
    answers: Row = {
        "openfrontier": {"content": "", "tool_calls": [{"id": "1", **CALL}]},
        "sft_train": {"content": CALL_TEXT},
    }

    def edit(file: str, rows: list[Row]) -> None:
        if file in answers:
            rows[0]["messages"][1].update(answers[file], reasoning_content=f"own {file}")

    original = inputs.manifest
    inputs.manifest = copy_sources(built, inputs.root, edit)
    inputs.rebind()
    card = inputs.card()
    assert (card.convergent_answer_rows, card.claim) == (1, "verification")
    inputs.edit_manifest(lambda m: m.update(convergent_answer_rows=0))
    inputs.rebind()
    inputs.refuse("ablation manifest", COUNT)
    # The original rows all have the same reasoning, so the same pair is a copy.
    inputs.manifest = original
    for arm, file in (("B", "openfrontier"), ("D", "sft_train")):
        inputs.edit_split(
            g.FILES[arm], lambda row, file=file: row["messages"][1].update(answers[file])
        )
    inputs.rebind()
    inputs.refuse("ablation manifest", OVERLAP)


ODD_TURNS: list[list[Row]] = [
    [],
    [{}],
    [{"content": None}],
    [{"content": 3, "tool_calls": {"name": "read"}}],
    [{"content": " \t"}, {"content": "Straße\u00a0 OK"}],
    [{"content": [{"text": "A"}, "b", {"text": 3}, {"type": "image"}, {"text": " c "}]}],
    [{"content": "text wins", "tool_calls": [CALL]}],
    [{"content": "", "tool_calls": [CALL]}, {"content": "later text"}],
    [{"content": CALL_TEXT}],
    [{"content": CALL_TEXT.upper()}],
    [{"tool_calls": [CALL]}, {"tool_calls": [{"id": "2", "function": {"name": "Größe"}}]}],
    [{"tool_calls": [{"id": "1", "name": "READ", "arguments": {"b": 1.0, "a": [None, True]}}]}],
    [{"tool_calls": [{"name": "read", "function": None}]}],
    [{"tool_calls": [{"name": "read", "function": {"name": "tier: x"}}]}],
    [{"tool_calls": ["read", None, {"name": " N/A "}, {"name": "unknown"}, {"name": 1}]}],
]


@pytest.mark.parametrize("turns", ODD_TURNS)
def test_answers_agree_with_the_builder_helper(turns: list[Row]) -> None:
    assert g.canonical(turns).encode() == d._json(turns).encode()
    try:
        expected = d._answers(turns)
    except ValueError:
        with pytest.raises(ValueError, match="empty assistant turn"):
            e._answers(turns)
    else:
        assert {g.digest(answer) for answer in e._answers(turns)} == expected


class Arms:
    """Small random arms that are valid for build_ablation except for overlap."""

    ORDER = ("openfrontier", "sft_train", "unverified")

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        # Events name one owner, so the other may be shared without upsetting attestation.
        self.owner, self.free = self.rng.sample(["attempt_id", "episode_id"], 2)
        self.rows = {file: [self.row(file, i) for i in range(3)] for file in self.ORDER}
        # Set when one arm has a tool call and another spells out the same call as text.
        self.mixed: str | None = None
        change = self.rng.choice(["none", "none", "lineage", "lineage", "request", "mixed"])
        (left, i), (right, j) = self.rng.sample([(f, i) for f in self.ORDER for i in range(3)], 2)
        target, other = self.rows[left][i], self.rows[right][j]
        if change == "lineage":
            key = self.rng.choice(["root_attempt_id", "parent_attempt_id", self.free])
            source = self.rng.choice(["root_attempt_id", "attempt_id", "episode_id"])
            target[key] = f" {other[source].upper()} "
        if change == "request" and left != right:
            target["request_ids"] = [*target["request_ids"], other["request_ids"][0]]
        if change == "mixed" and left != right:
            self.mixed = self.rng.choice(["same reasoning", "different reasoning"])
            text = self.rng.choice([CALL_TEXT, CALL_TEXT.upper()])
            answers: list[Row] = [{"tool_calls": [{"id": "1", **CALL}]}, {"content": text}]
            for n, (row, answer) in enumerate(zip((target, other), answers, strict=True)):
                thought = "plan" if self.mixed == "same reasoning" else f"plan {n}"
                turn = {"role": "assistant", "reasoning_content": thought, **answer}
                row["messages"] = [row["messages"][0], turn]

    def turn(self, name: str) -> Row:
        pick = self.rng.random
        reasoning = (
            f"own {name}" if pick() < 0.9 else self.rng.choice(["Same  plan", "same plan", ""])
        )
        turn: Row = {"role": "assistant", "reasoning_content": reasoning}
        text = f"own {name}" if pick() < 0.6 else self.rng.choice(["Fix it", " fix\nIT ", "other"])
        kind = self.rng.choice(["text", "text", "parts", "call", "function", "json"])
        call = {"name": self.rng.choice(["read", "Read"]), "arguments": "x"}
        if kind == "json":
            turn["content"] = g.canonical(["tool_calls", [call]])
        elif kind == "text":
            turn["content"] = text
        elif kind == "parts":
            turn["content"] = [{"type": "text", "text": part} for part in text.split(" ")]
        elif kind == "call":
            turn["tool_calls"] = [{"id": name, **call}]
        else:
            turn["tool_calls"] = [{"id": name, "type": "function", "function": call}]
        return turn

    def row(self, file: str, i: int) -> Row:
        name = f"{file}-{i}"
        turns = [self.turn(f"{name}-{n}") for n in range(self.rng.choice([1, 1, 1, 2]))]
        if file == "sft_train" and not any(t["reasoning_content"] for t in turns):
            turns[0]["reasoning_content"] = f"own {name}"
        # One model everywhere, so a shared request differs only in its owner.
        row = {**corpus_row(file, i), "served_model": "qwen", "provider_model": "qwen"}
        del row["request_id"]
        row["request_ids"] = [f"swr-{name}-{n}" for n in range(len(turns))]
        row["messages"] = [{"role": "user", "content": name}, *turns]
        return row

    def build(self, root: Path) -> int | None:
        """Return the real builder's count, or None if it refuses the overlap."""
        root.mkdir()
        held = {file: [corpus_row(file, 0)] for file in FILES if file.startswith("held")}
        events: list[Row] = []
        for file, rows in {**self.rows, **held}.items():
            export(root / f"{file}.jsonl", rows)
            for row in rows:
                event = {k: v for k, v in row.items() if k not in (self.free, "request_ids")}
                requests = row.get("request_ids", [row.get("request_id")])
                events += [{**event, "http": 200, "request_id": x} for x in requests]
        export(root / "events", events)
        try:
            built = d.build_ablation(root, root / "events", root / "built", g.STUDENT)
        except d.AblationInputError as exc:
            # The builder finds a shared request while it checks events. Any other
            # problem means that this generator made an invalid row.
            allowed = {"request_id reused by another row", "contradictory attempt_id"}
            allowed |= {"contradictory episode_id"}
            reasons = {p["reason"] for p in exc.problems}
            assert "request_id reused by another row" in reasons and reasons <= allowed
            return None
        except ValueError as exc:
            assert str(exc).startswith("overlapping arm")
            return None
        return built["convergent_answer_rows"]

    def count(self, rule: Callable[[dict[str, list[Row]]], int] | None = None) -> int | None:
        try:
            return (rule or e.convergent_rows)(self.rows)
        except ValueError:
            return None


def test_overlap_rule_agrees_with_the_real_builder(tmp_path: Path) -> None:
    results: Counter[int | None] = Counter()
    mixed: Counter[tuple[str | None, bool]] = Counter()
    for seed in range(400):
        arms = Arms(seed)
        expected = arms.build(tmp_path / str(seed))
        assert arms.count() == expected, seed
        assert arms.count(d._check_arm_overlap) == expected or expected is None, seed
        results[expected] += 1
        mixed[arms.mixed, expected is None] += 1
    # The cases must reach refusals and several different counts.
    assert results[None] >= 50 and all(results[n] >= 10 for n in (0, 1, 2)), results
    assert mixed["different reasoning", False] >= 5 and mixed["same reasoning", True] >= 5, mixed
    assert mixed["same reasoning", False] == 0


def test_same_answer_without_requests_is_an_overlap() -> None:
    rows = [corpus_row(file, 0) for file in ("openfrontier", "sft_train")]
    for i, row in enumerate(rows):
        row["messages"][1].update(content="same", reasoning_content=f"own {i}")
    arms = {"B": rows[:1], "D": rows[1:]}
    assert e.convergent_rows(arms) == 1
    del rows[1]["request_id"]
    with pytest.raises(ValueError, match="copied answer"):
        e.convergent_rows(arms)


def test_rows_with_metadata_and_several_requests(inputs: Inputs, built: Path) -> None:
    def edit(file: str, rows: list[Row]) -> None:
        for row in rows:
            row["metadata"] = {key: row.pop(key) for key in ("repo_id", "attempt_id")}
        rows[0]["request_ids"] = [rows[0]["request_id"], f"swr-second-{file}"]

    inputs.manifest = copy_sources(built, inputs.root, edit)
    inputs.rebind()
    assert inputs.card().claim == "verification"
    inputs.edit_manifest(lambda m: m.update(randomization=123))
    inputs.rebind()
    inputs.refuse("ablation manifest", ORDER)


def test_row_and_byte_limits_apply_before_preflight(
    inputs: Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(path: Path) -> g.Gym:
        raise AssertionError("preflight was called")

    monkeypatch.setattr(g, "preflight", never)
    limits = {"A": 0, "B": 2816, "C": 2816, "D": 2816, "repo": 10000, "harness": 10000}
    for key, limit in limits.items():
        path = inputs.manifest.parent / g.FILES[key]
        original = path.read_bytes()
        for end in (b"\n", b"\r"):
            path.write_bytes((b"{}" + end) * (limit + 1))
            inputs.refuse(f"ablation file {path.name}", "too many rows")
        path.write_bytes(b"{}\n" * limit + b"{}")
        inputs.refuse(f"ablation file {path.name}", "too many rows")
        path.write_bytes(original)
    monkeypatch.setattr(e, "MAX_SPLIT_BYTES", 1000)
    inputs.refuse("ablation file arm_openfrontier.jsonl", "size limit exceeded")


def test_files_changed_after_the_limits_are_not_read(
    inputs: Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected, real = inputs.card(), g.preflight

    def swap_first(path: Path) -> g.Gym:
        for file in ("manifest.json", *g.FILES.values()):
            (inputs.manifest.parent / file).write_text(MARKER)
        return real(path)

    monkeypatch.setattr(g, "preflight", swap_first)
    assert inputs.card() == expected


def test_temporary_copies_are_removed(inputs: Inputs, monkeypatch: pytest.MonkeyPatch) -> None:
    scratch = inputs.root / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    inputs.card()
    inputs.edit_manifest(lambda m: m.update(randomization=123))
    inputs.refuse("ablation manifest", ORDER)
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity"])
def test_report_numbers_must_be_finite(inputs: Inputs, number: str) -> None:
    inputs.report.write_text(f'{{"synthetic":false,"p":{number}}}')
    done = inputs.run()
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr == "Card refused: evaluation report: invalid JSON.\n"
    assert not (inputs.root / "out").exists()


def test_receipt_ids_are_stricter_than_the_evaluator(inputs: Inputs) -> None:
    inputs.rows[0]["receipt_id"] = f"receipt-ref-{MARKER}"
    inputs.rebind()
    inputs.refuse("grades", "invalid row")


@pytest.mark.parametrize("name", ["manifest_sha256", "grades_sha256"])
def test_optional_inputs_must_name_this_evaluation(inputs: Inputs, name: str) -> None:
    other: Row = {name: "0" * 64}
    reason = "names a different manifest or grades"
    inputs.refuse("checkpoints", reason, checkpoints=inputs.checkpoints(**other))
    inputs.refuse("measurements", reason, measurements=inputs.measurements(**other))


CHECKPOINT_EDITS: list[tuple[Callable[[list[Row]], object], str]] = [
    (lambda c: c.pop(), "invalid or missing field, arm or seed"),
    (lambda c: c.append(c[0]), "invalid or missing field, arm or seed"),
    (lambda c: c[0].update(arm="A"), "invalid or missing field, arm or seed"),
    (lambda c: c[0].update(arm=[MARKER]), "invalid or missing field, arm or seed"),
    (lambda c: c[0].update(seed=4), "invalid or missing field, arm or seed"),
    (lambda c: c[0].update(seed=True), "invalid or missing field, arm or seed"),
    (lambda c: c[0].update(note=MARKER), "invalid or missing field, arm or seed"),
    (lambda c: c[0].update(sha256=MARKER), "invalid digest"),
    (lambda c: c[0].update(sha256=digest("D", 3)), "two runs share a digest"),
]


@pytest.mark.parametrize(("edit", "reason"), CHECKPOINT_EDITS)
def test_checkpoint_refusals(
    inputs: Inputs, edit: Callable[[list[Row]], object], reason: str
) -> None:
    items: list[Row] = [{"arm": a, "seed": s, "sha256": digest(a, s)} for a, s in RUNS[1:]]
    edit(items)
    inputs.refuse("checkpoints", reason, checkpoints=inputs.checkpoints(items))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"prompt": MARKER}, "invalid or missing field, arm or seed"),
        ({"seed": 1}, "invalid or missing field, arm or seed"),
        ({"samples": 255}, "invalid value"),
        ({"hardware": f"{MARKER} |"}, "invalid value"),
        ({"hardware": "sk" + "-" + MARKER * 3}, "invalid value"),
        ({"concurrency": 0}, "invalid value"),
        ({"prompt_tokens": 1.5}, "invalid value"),
        ({"latency_ms": MARKER}, "invalid value"),
        ({"actual_usd": -1}, "invalid value"),
        ({"list_usd": True}, "invalid value"),
        ({"list_usd": float("inf")}, "invalid or missing field, arm or seed"),
    ],
)
def test_measurement_refusals(inputs: Inputs, change: Row, reason: str) -> None:
    runs = measured()
    runs[0].update(change)
    inputs.refuse("measurements", reason, measurements=inputs.measurements(runs))


def test_optional_header_refusals(inputs: Inputs) -> None:
    reason = "invalid or missing field, arm or seed"
    changes: list[Row] = [{"version": 2}, {"version": True}, {"format": MARKER}, {"x": MARKER}]
    for change in changes:
        inputs.refuse("checkpoints", reason, checkpoints=inputs.checkpoints(**change))
        inputs.refuse("measurements", reason, measurements=inputs.measurements(**change))


def test_unsafe_files(inputs: Inputs) -> None:
    held = inputs.manifest.parent / "held_out_repo.jsonl"
    role = "ablation file held_out_repo.jsonl"
    data = held.read_bytes()
    held.write_bytes(data.replace(BODY.encode(), MARKER.encode(), 1))
    inputs.refuse("ablation manifest", PREFLIGHT)
    held.unlink()
    inputs.refuse(role, "missing or unreadable")
    (inputs.root / "copy").write_bytes(data)
    held.symlink_to(inputs.root / "copy")
    inputs.refuse(role, "symlink refused")
    held.unlink()
    os.mkfifo(held)
    inputs.refuse(role, "not a regular file")
    inputs.report.write_text("[" * 100000)
    inputs.refuse("evaluation report", "invalid JSON")
    inputs.report.write_text('{"synthetic": true, "synthetic": false}')
    inputs.refuse("evaluation report", "invalid JSON")
    inputs.report.write_text(" " * (e.MAX_JSON_BYTES + 1))
    inputs.refuse("evaluation report", "size limit exceeded")


@pytest.mark.parametrize("day", ["", "2026-02-30", "20261224", MARKER])
def test_date(inputs: Inputs, day: str) -> None:
    with pytest.raises(e.EvalCardError, match="date: expected YYYY-MM-DD"):
        inputs.card(day)


def test_cli_exit_codes(inputs: Inputs) -> None:
    optional = ("--checkpoints", str(inputs.checkpoints()))
    done = inputs.run(*optional, "--measurements", str(inputs.measurements()))
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    card = json.loads((inputs.root / "out/card.json").read_text())
    assert card["schema"] == e.SCHEMA and len(card["checkpoints"]) == 9
    done = inputs.run()
    assert (done.returncode, done.stderr) == (3, "Card not written: output: already exists.\n")
    done = inputs.run(f"--{MARKER}", out="bad")
    assert (done.returncode, done.stderr) == (2, "Invalid arguments. Run with --help for usage.\n")
    inputs.rows[0]["patch"] = MARKER
    export(inputs.grades, inputs.rows)
    done = inputs.run(out="bad")
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr == "Card refused: grades: invalid row.\n"
    assert not (inputs.root / "bad").exists()
