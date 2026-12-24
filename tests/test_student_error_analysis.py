"""Synthetic grades in the real gym_eval format, not evaluator measurements."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean

import pytest

from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import student_error_analysis as sea
from test_gym_eval import _build_custom_manifest, export, predictions

MARKER = "REJECTEDBODY43921"
REPO = [f"held_out_repo:held_out_repo-{i}" for i in range(4)]


@pytest.fixture(scope="module")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_custom_manifest(tmp_path_factory.mktemp("gym") / "source", {})


@pytest.fixture(scope="module")
def gym(manifest: Path) -> g.Gym:
    return g.preflight(manifest)


@pytest.fixture
def rows(gym: g.Gym) -> list[g.Row]:
    """Passes per 32 samples: 11 for A, B and C, 22 for D."""
    return predictions(gym)


@pytest.fixture
def analyze(manifest: Path, tmp_path: Path) -> Callable[[list[g.Row]], sea.Report]:
    def run(rows: list[g.Row]) -> sea.Report:
        export(tmp_path / "predictions", rows)
        return sea.analyze(manifest, tmp_path / "predictions")

    return run


type Analyze = Callable[[list[g.Row]], sea.Report]


def script(name: str, manifest: Path, tmp: Path, out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-B",
            f"scripts/{name}.py",
            "--manifest",
            str(manifest),
            "--predictions",
            str(tmp / "predictions"),
            "--out",
            str(out),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )


def cli(manifest: Path, tmp: Path) -> subprocess.CompletedProcess[str]:
    return script("analyze_gym_student_errors", manifest, tmp, tmp / "out")


def test_end_to_end_matches_real_evaluator(
    manifest: Path, rows: list[g.Row], tmp_path: Path
) -> None:
    """Both commands read the same file, and every count agrees."""
    for i, r in enumerate(rows):
        r["receipt_id"] = f"receipt-{i}"
        if r["arm"] == "C" and r["task_id"] == REPO[0]:
            r["passed"] = r["sample"] < 25
    export(tmp_path / "predictions", rows)
    evaluated = script("eval_gym_student", manifest, tmp_path, tmp_path / "eval")
    assert evaluated.returncode == 0, evaluated.stderr
    analyzed = cli(manifest, tmp_path)
    assert analyzed.returncode == 0, analyzed.stderr
    expected = json.loads((tmp_path / "eval/report.json").read_text())
    text = (tmp_path / "out/report.json").read_text()
    actual = json.loads(text)
    for key in ("manifest_sha256", "grades_sha256", "verdict", "claim"):
        assert actual[key] == expected[key]
    assert actual["student"] == g.STUDENT
    assert "receipt-" not in text + (tmp_path / "out/report.md").read_text()

    splits = actual["transfers"]
    assert set(splits) == {"held_out_repo", "held_out_harness"}
    assert sum(t["rows"] for t in splits.values()) == len(rows) == 2560
    for arm in "ABC":
        found: dict[str, int] = {}
        for split, t in splits.items():
            for task, summary in t["comparisons"][arm + "D"]["by_task"].items():
                assert task.startswith(split + ":")
                m = summary["as_failures"]
                found[task] = m["fail_pass"] - m["pass_fail"]
                column = expected["pass_counts_96"]
                i = expected["tasks"].index(task)
                assert m["pass_pass"] + m["pass_fail"] == column[arm][i]
                assert m["pass_pass"] + m["fail_pass"] == column["D"][i]
        assert [found[t] for t in expected["tasks"]] == expected["D_vs"][arm]["task_delta_96"]
    lifts = [Fraction(t["as_failures"]["exact"]) for t in splits.values()]
    assert float(sum(lifts) / 2) == expected["D_vs"]["C"]["lift"]
    # Repo and harness results stay separate.
    assert dict(zip(splits, lifts, strict=True)) == {
        "held_out_repo": Fraction(15, 64),
        "held_out_harness": Fraction(11, 32),
    }
    assert all(t["primary"] == t["as_failures"] for t in splits.values())


def test_matrices_reconcile(rows: list[g.Row], analyze: Analyze) -> None:
    for r in rows:
        if r["arm"] == "C" and r["seed"] == 2:
            r["passed"] = r["sample"] >= 16
    t = analyze(rows).transfers["held_out_repo"]
    assert (t.rows, t.base_rows) == (1280, 128)
    assert set(t.comparisons) == {"AB", "AC", "AD", "BC", "BD", "CD"}
    for c in t.comparisons.values():
        assert c.total.pairs == 384
        for groups in (c.by_pack, c.by_seed, c.by_task):
            for field, count in asdict(c.total.primary).items():
                assert sum(asdict(s.primary)[field] for s in groups.values()) == count
            assert sum(s.pairs for s in groups.values()) == c.total.pairs
    cd = t.comparisons["CD"]
    assert cd.by_seed[1].primary == sea.Matrix(44, 0, 44, 40)
    assert cd.by_seed[2].primary == sea.Matrix(24, 40, 64, 0)
    assert list(cd.by_pack) == ["held_out_repo"] and list(cd.by_task) == REPO


def test_errors_and_modes(rows: list[g.Row], analyze: Analyze) -> None:
    def at(arm: str, sample: int) -> g.Row:
        key = (arm, 1, REPO[0], sample)
        return next(r for r in rows if (r["arm"], r["seed"], r["task_id"], r["sample"]) == key)

    at("C", 20).update(failure_mode="timeout")
    at("C", 21).update(failure_mode="compile_error")
    at("D", 30).update(failure_mode="infra_error")
    at("D", 31).update(failure_mode="syntax_error")
    report = analyze(rows)
    c = report.transfers["held_out_repo"].comparisons["CD"]
    assert c.by_task[REPO[0]] == sea.Summary(
        96, 2, sea.Matrix(33, 0, 32, 29), sea.Matrix(33, 0, 33, 30), 0, 1, 1, 0
    )
    n = 382
    assert c.modes == {
        "compile_error": sea.ModeDelta(n, 1, 0, -1, 1 / n, 0, -1 / n),
        "syntax_error": sea.ModeDelta(n, 0, 1, 1, 0, 1 / n, 1 / n),
        "unlabelled": sea.ModeDelta(n, 249, 118, -131, 249 / n, 118 / n, -131 / n),
    }
    text = sea.markdown(report)
    assert "- `compile_error` (n=382): 1 to 0 (-1); rate 0.0026178 to 0 (-0.0026178)" in text
    assert f"| `task {REPO[0]}` | 96 | 2 | 33/0/32/29 | 33/0/33/30 | 0/1 | 1/0 |" in text


def test_unknown_failure_mode_is_never_exported(
    manifest: Path, rows: list[g.Row], tmp_path: Path
) -> None:
    failed = [r for r in rows if r["arm"] == "D" and r["task_id"] == REPO[0] and not r["passed"]]
    labels = ["PrivateAnswer42", "Timeout", "other", *sorted(sea.FAILURE_MODE_VOCABULARY)]
    labels.remove("unlabelled")  # Reserved, so a supplied one is refused.
    for row, label in zip(failed, labels, strict=False):
        row["failure_mode"] = label
    assert len(failed) >= len(labels)
    export(tmp_path / "predictions", rows)
    result = cli(manifest, tmp_path)
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "out/report.json").read_text()
    markdown = (tmp_path / "out/report.md").read_text()
    for output in (text, markdown, result.stdout, result.stderr):
        assert "PrivateAnswer42" not in output and "`Timeout`" not in output
    modes = json.loads(text)["transfers"]["held_out_repo"]["comparisons"]["CD"]["modes"]
    # Excluded modes have their own columns; every other known mode is kept.
    assert set(modes) == sea.FAILURE_MODE_VOCABULARY - set(sea.EXCLUDED)
    assert modes["other"]["right"] == 4 and modes["wrong_answer"]["right"] == 1
    assert "- `other` (n=382): 0 to 4 (+4)" in markdown


# (D minus C passes, usable samples) for each repo task and seed. The mean is exactly
# zero, but nested float means of the same values give about -3.5e-18.
TIE = [
    [(0, 6), (0, 2), (0, 5)],
    [(0, 5), (-2, 2), (2, 3)],
    [(0, 3), (0, 3), (-1, 6)],
    [(0, 5), (0, 5), (1, 2)],
]


@pytest.mark.parametrize("censored", [0, 1, -1])
def test_exact_tie_ignores_float_rounding(
    rows: list[g.Row], analyze: Analyze, censored: int
) -> None:
    rounded = fmean(
        fmean(fmean([(a > 0) - (a < 0)] * abs(a) + [0] * (n - abs(a))) for a, n in task)
        for task in TIE
    )
    assert rounded < 0 and sum(Fraction(a, n) for task in TIE for a, n in task) == 0
    for r in rows:
        if r["arm"] not in ("C", "D") or r["task_id"] not in REPO:
            continue
        net, usable = TIE[REPO.index(str(r["task_id"]))][int(r["seed"]) - 1]
        winner = "D" if net > 0 else "C"
        r["passed"] = r["arm"] == winner and r["sample"] < abs(net)
        if r["sample"] >= usable:
            r["failure_mode"] = "timeout"
    # One pass opposite a timeout: only the as-failures result can see it.
    for r in rows:
        if (
            censored
            and (r["seed"], r["task_id"], r["sample"]) == (1, REPO[0], 31)
            and r["arm"] == ("D" if censored > 0 else "C")
        ):
            r["passed"] = True
            del r["failure_mode"]
    report = analyze(rows)
    t = report.transfers["held_out_repo"]
    assert t.primary == sea.Lift(4, 4, 0, 0.0, "0", "tie")
    assert t.as_failures.exact == str(Fraction(censored, 384))
    if censored:
        # The rounded primary was negative, which hid the warning when censored is -1.
        side = "positive" if censored > 0 else "negative"
        assert t.sensitivity_warning == (
            f"Primary (tie) and as-failures ({side}) directions disagree."
        )
        assert f"- **{t.sensitivity_warning}**" in sea.markdown(report)
    else:
        # The rounded primary raised a false warning here.
        assert t.as_failures.direction == "tie" and t.sensitivity_warning is None


def test_dropped_and_undefined_tasks(rows: list[g.Row], analyze: Analyze) -> None:
    for r in rows:
        if r["arm"] == "D" and r["seed"] == 3 and r["task_id"] == REPO[0]:
            r.update(passed=False, failure_mode="infra_error")
    report = analyze(rows)
    t = report.transfers["held_out_repo"]
    assert t.primary == sea.Lift(3, 4, 1, 11 / 32, "11/32", "positive")
    assert t.as_failures.tasks == 4 and t.sensitivity_warning is None
    assert "(3 of 4 tasks; 1 dropped for a seed with no usable pair)" in sea.markdown(report)
    for r in rows:
        if r["arm"] == "D":
            r.update(passed=False, failure_mode="timeout")
    report = analyze(rows)
    t = report.transfers["held_out_repo"]
    assert t.primary == sea.Lift(0, 4, 4, None, None, "undefined")
    assert t.as_failures.direction == "negative" and not t.comparisons["CD"].modes
    assert t.sensitivity_warning == (
        "Primary (undefined) and as-failures (negative) directions disagree."
    )
    assert "- D minus C: null (exact null), **undefined**" in sea.markdown(report)


@pytest.mark.parametrize(
    "field",
    [
        "prompt",
        "messages",
        "outcome",
        MARKER,
        "manifest_sha256",
        "arm",
        "seed",
        "task_id",
        "sample",
        "passed",
        "receipt_id",
        "failure_mode",
    ],
)
def test_no_echo(field: str, rows: list[g.Row], analyze: Analyze) -> None:
    rows[0][field] = MARKER + " <bad>|`\n"
    if field == "failure_mode":
        rows[0]["passed"] = False
    with pytest.raises(sea.Refusal, match=r"^predictions: line 1: ") as exc:
        analyze(rows)
    assert MARKER not in str(exc.value) and exc.value.__suppress_context__


@pytest.mark.parametrize(
    "change",
    [
        {"arm": "E"},
        {"arm": ["A"]},
        {"seed": None},
        {"seed": False},
        {"seed": 1},
        {"sample": 32},
        {"sample": -1},
        {"sample": 0.0},
        {"passed": 1},
        {"passed": "true"},
        {"task_id": "held_out_repo-0"},
        {"manifest_sha256": "0" * 64},
        {"receipt_id": 7},
        {"passed": True, "failure_mode": "compile"},
        {"passed": False, "failure_mode": "unlabelled"},
        {"passed": False, "failure_mode": None},
        {"passed": False, "failure_mode": "a" * 65},
    ],
)
def test_strict_row(change: g.Row, rows: list[g.Row], analyze: Analyze) -> None:
    rows[0].update(change)
    with pytest.raises(sea.Refusal, match="line 1: "):
        analyze(rows)


def test_grid_and_input_refusals(
    manifest: Path, rows: list[g.Row], analyze: Analyze, tmp_path: Path
) -> None:
    for bad in ([], rows[:-1], rows[1:], [r for r in rows if r["task_id"] != REPO[0]]):
        with pytest.raises(sea.Refusal, match="incomplete evaluation grid"):
            analyze(bad)
    with pytest.raises(sea.Refusal, match="line 2561: duplicate cell"):
        analyze([*rows, rows[0]])
    for r in rows:
        if r["arm"] == "A":
            r["passed"] = False
    with pytest.raises(sea.Refusal, match="headroom"):
        analyze(rows)
    path = tmp_path / "predictions"
    duplicate = b'{"arm":"B",' + json.dumps(rows[0]).encode()[1:]
    for line in (duplicate, b"\xff", b"[" * 1500, b" " * 2049, b"null", b"\n"):
        path.write_bytes(line)
        with pytest.raises(sea.Refusal, match="line 1: invalid student evaluation row"):
            sea.analyze(manifest, path)
    link = tmp_path / "link"
    link.symlink_to(manifest)
    for pair in ((link, path), (manifest, link)):
        with pytest.raises(sea.Refusal, match="symlink refused"):
            sea.analyze(*pair)


def test_manifest_refusals(manifest: Path, tmp_path: Path) -> None:
    def refused(content: str) -> None:
        (tmp_path / "manifest.json").write_text(content)
        with pytest.raises(sea.Refusal) as exc:
            sea.analyze(tmp_path / "manifest.json", tmp_path / "predictions")
        assert str(exc.value) == "manifest: preflight failed"

    changed = json.loads(manifest.read_text())
    changed["student"] = MARKER
    for content in ("", "[]", "{}", MARKER, g.canonical(changed), manifest.read_text()):
        refused(content)
    # A split file edited after the manifest was sealed cannot relabel a task.
    for name in g.FILES.values():
        (tmp_path / name).write_bytes((manifest.parent / name).read_bytes())
    repo = tmp_path / g.FILES["repo"]
    repo.write_text(repo.read_text().replace("held_out_repo-0", MARKER))
    refused(manifest.read_text())


@pytest.mark.parametrize("name", g.FILES.values())
def test_unsafe_split_file_is_refused(name: str, manifest: Path, tmp_path: Path) -> None:
    """A FIFO must fail closed; the CLI timeout catches a blocking open."""
    for source in (manifest, *(manifest.parent / n for n in g.FILES.values())):
        (tmp_path / source.name).write_bytes(source.read_bytes())
    split = tmp_path / name
    split.unlink()
    os.mkfifo(split)
    result = cli(tmp_path / manifest.name, tmp_path)
    assert result.returncode == 1 and not (tmp_path / "out").exists()
    assert result.stderr == "Student analysis refused: manifest: expected regular file.\n"
    split.unlink()
    split.symlink_to(manifest.parent / name)
    with pytest.raises(sea.Refusal, match=r"^manifest: symlink refused$"):
        sea.analyze(tmp_path / manifest.name, tmp_path / "predictions")


def test_unsafe_task_name_is_refused(
    gym: g.Gym, manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hostile = g.Gym(gym.sha, gym.arms, [*gym.tasks[:-1], f"pack:{MARKER} <b>|"], gym.budget)

    def preflight(_: Path) -> g.Gym:
        return hostile

    monkeypatch.setattr(g, "preflight", preflight)
    with pytest.raises(sea.Refusal) as exc:
        sea.analyze(manifest, tmp_path / "predictions")
    assert str(exc.value) == "manifest: preflight failed"


def test_cli_atomic_deterministic_and_redacted(
    manifest: Path, rows: list[g.Row], analyze: Analyze, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    path = tmp_path / "predictions"
    prefix = "Student analysis refused: "
    assert cli(manifest, tmp_path).stderr == prefix + "predictions: cannot read input file.\n"
    os.mkfifo(path)
    assert cli(manifest, tmp_path).stderr == prefix + "predictions: expected regular file.\n"
    path.unlink()
    export(path, [rows[0] | {"messages": [MARKER]}, *rows[1:]])
    result = cli(manifest, tmp_path)
    assert result.returncode == 1 and not out.exists() and not result.stdout
    assert result.stderr == prefix + "predictions: line 1: invalid student evaluation row.\n"

    report = analyze(rows)
    export(path, rows[::-1])
    assert cli(manifest, tmp_path).returncode == 0
    assert (out / "report.md").read_text() == sea.markdown(report)
    assert (out / "report.json").read_text() == json.dumps(asdict(report), sort_keys=True) + "\n"
    result = cli(manifest, tmp_path)
    assert result.returncode == 1 and result.stderr == prefix + "output already exists.\n"
    assert set(tmp_path.iterdir()) == {out, path}
    link = tmp_path / "link"
    link.symlink_to(out)
    with pytest.raises(sea.Refusal):
        sea.publish(report, link / "nested")
    assert not (out / "nested").exists()


def test_markdown_layout(gym: g.Gym, rows: list[g.Row], analyze: Analyze) -> None:
    report = analyze(rows)
    text = sea.markdown(report)
    assert text.startswith(
        f"# Held-out verification lift\n\n- Student: `{g.STUDENT}`\n- Manifest: `{gym.sha}`\n"
        f"- Grades: `{report.grades_sha256}`\n"
        "- Evaluator verdict over both splits: **PASS**, claim `verification`\n"
    )
    for split in ("held_out_repo", "held_out_harness"):
        assert (
            f"""
## `{split}` (1280 rows, 128 base)

- D minus C: 0.34375 (exact 11/32), **positive** (4 of 4 tasks; 0 dropped for a seed with no usable pair)
- As failures: 0.34375 (exact 11/32), **positive** (4 of 4 tasks; 0 dropped for a seed with no usable pair)

### AB (descriptive)

Counts are pairs; each base row repeats once per seed.
"""
            in text
        )
    assert (
        """
### CD (descriptive)

Matrices: pass-pass / pass-fail / fail-pass / fail-fail. Infra and timeout counts are left / right.

| Scope | Pairs | Excluded | Primary | As failures | Infra | Timeout |
|---|---:|---:|---|---|---|---|
| `total` | 384 | 0 | 132/0/132/120 | 132/0/132/120 | 0/0 | 0/0 |
"""
        in text
    )
