import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import heldout_eval_packs as h

ROOT = Path(__file__).resolve().parents[1]
ALGO, CPU, OSS = "algo-opt-pack-v1", "cpu-perf-regression-v1", "oss-ticket-pack-v1"
MARKER = "UNTRUSTED\x1b[31mTEXT"


def export(path: Path, rows: list[g.Row]) -> None:
    path.write_text("".join(g.canonical(r) + "\n" for r in rows))


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    events: list[g.Row] = []
    for name in ("openfrontier", "unverified", "sft_train", "held_out_repo", "held_out_harness"):
        held = name.startswith("held")
        rows: list[g.Row] = []
        for i in range(4 if held else 320):
            key = f"{name}-{i}"
            family = key if held else f"train-{i // 20}"
            model = "deepseek-r1" if name == "openfrontier" else "qwen"
            common = dict(
                served_model=model,
                provider_model=model,
                rights_class="open_weight_oss",
                provider_model_verified=True,
                attempt_id=key,
                episode_id=key,
                request_id="swr-" + key,
            )
            events.append(dict(http=200, **common))
            rows.append(
                dict(
                    **common,
                    problem_id=f"{name}:{family}",
                    problem_family=family,
                    repo_id=key,
                    harness_id=key,
                    root_attempt_id=key,
                    token_count=32,
                    witness_verified=name != "unverified",
                    messages=[
                        dict(role="user", content=family),
                        dict(role="assistant", content=key, reasoning_content="plan"),
                    ],
                )
            )
        export(tmp_path / f"{name}.jsonl", rows)
    source = tmp_path / "events"
    export(source, events)
    out = tmp_path / "built"
    d.build_ablation(tmp_path, source, out, g.STUDENT)
    return out / "manifest.json"


@pytest.mark.parametrize("rate", [0.04, 0.61])
def test_stop(rate: float) -> None:
    with pytest.raises(ValueError, match="headroom"):
        g.headroom(rate)
    for accepted in (0.05, 0.35, 0.60):
        g.headroom(accepted)


def test_math() -> None:
    assert g.sign_flip([1] * 8) == Fraction(1, 256)
    assert g.sign_flip([1] * 7 + [-1]) == Fraction(9, 256)
    assert g.sign_flip([2, -1, 0]) == Fraction(1, 2)
    assert g.sign_flip([0] * 8) == 1


@pytest.mark.parametrize("fault", ["manifest", "file", "rights", "leak"])
def test_preflight(manifest: Path, fault: str) -> None:
    m = json.loads(manifest.read_text())
    file = manifest.parent / g.FILES["D"]
    rows = d.read_rows(file)
    if fault == "manifest":
        m["randomization"] = 99
    else:
        rows[0].update(
            {
                "rights": {"provider_model": "claude"},
                "leak": {"repo_id": "held_out_repo-0"},
                "file": {"extra": 1},
            }[fault]
        )
        export(file, rows)
        if fault != "file":
            m["splits"][file.name]["sha256"] = g.digest(file.read_text())
            del m["sha256"]
            m["sha256"] = g.digest(g.canonical(m))
    manifest.write_text(g.canonical(m))
    with pytest.raises(ValueError, match=r"hash|GREEN|leakage"):
        g.preflight(manifest)


def predictions(gym: g.Gym) -> list[g.Row]:
    return [
        dict(
            arm=a,
            seed=s,
            task_id=t,
            sample=i,
            passed=i < (22 if a == "D" else 11),
            manifest_sha256=gym.sha,
        )
        for a in "ABCD"
        for s in ((0,) if a == "A" else g.SEEDS)
        for t in gym.tasks
        for i in range(32)
    ]


def test_verdict() -> None:
    gym = g.Gym("hash", {}, ["p:one"] + [f"q:{i}" for i in range(7)], 0)
    rows = predictions(gym)
    report = g.evaluate(gym, rows)
    assert report["claim"] == "verification"
    assert report == g.evaluate(gym, rows[::-1])
    for r in rows:
        if r["arm"] == "C":
            r["passed"] = r["sample"] < 21
    assert g.evaluate(gym, rows)["claim"] == "distillation-lift-only"
    for fault in ("seed", "pack"):
        changed = predictions(gym)
        for r in changed:
            if r["arm"] == "D" and (r["seed"] == 1 if fault == "seed" else r["task_id"] == "p:one"):
                r["passed"] = r["sample"] < 10
        result = g.evaluate(gym, changed)
        assert result["D_vs"]["A"]["p"] <= 0.05 and result["D_vs"]["A"]["lift"] >= 0.2
        assert result["verdict"] == "FAIL"
    for invalid in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError):
            g.evaluate(gym, invalid)


def test_commands(manifest: Path, tmp_path: Path) -> None:
    gym = g.preflight(manifest)
    base = tmp_path / "base"
    export(base, [r for r in predictions(gym) if r["arm"] == "A"])
    cmd = [
        sys.executable,
        "scripts/train_gym_lora.py",
        "--manifest",
        str(manifest),
        "--dry-run-plan",
        "--base-predictions",
        str(base),
        "--usd-per-hour",
        "2",
        "--max-budget-usd",
        "25",
        "--max-steps",
        "8640",
    ]
    plan = json.loads(subprocess.check_output(cmd))
    assert len(plan["runs"]) == 9 and all(r["tokens"] == 30720 for r in plan["runs"])
    assert subprocess.run([*cmd[:-1], "8639"], check=False).returncode == 2
    out = tmp_path / "reports"
    subprocess.check_call(
        [
            sys.executable,
            "scripts/eval_gym_student.py",
            "--manifest",
            str(manifest),
            "--dry-run",
            "--out",
            str(out),
        ]
    )
    assert "SYNTHETIC PASS" in (out / "report.md").read_text()


def _build_custom_manifest(
    root: Path,
    models: dict[str, str],
    family_fn: dict[str, Callable[[int], str]] | None = None,
    per_family: int = 20,
    families: int = 16,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    events: list[g.Row] = []
    for name in ("openfrontier", "unverified", "sft_train", "held_out_repo", "held_out_harness"):
        held = name.startswith("held")
        rows: list[g.Row] = []
        for i in range(4 if held else families * per_family):
            key = f"{name}-{i}"
            if held:
                family = key
            elif family_fn and name in family_fn:
                family = family_fn[name](i)
            else:
                family = f"train-{i // per_family}"
            model = models.get(name, "deepseek-r1" if name == "openfrontier" else "qwen")
            common = dict(
                served_model=model,
                provider_model=model,
                rights_class="open_weight_oss",
                provider_model_verified=True,
                attempt_id=key,
                episode_id=key,
                request_id="swr-" + key,
            )
            events.append(dict(http=200, **common))
            rows.append(
                dict(
                    **common,
                    problem_id=f"{name}:{family}",
                    problem_family=family,
                    repo_id=key,
                    harness_id=key,
                    root_attempt_id=key,
                    token_count=32,
                    witness_verified=name != "unverified",
                    messages=[
                        dict(role="user", content=family),
                        dict(role="assistant", content=key, reasoning_content="plan"),
                    ],
                )
            )
        export(root / f"{name}.jsonl", rows)
    source = root / "events"
    export(source, events)
    out = root / "built"
    d.build_ablation(root, source, out, g.STUDENT)
    return out / "manifest.json"


def test_teacher_tags_and_family_casefold(tmp_path: Path) -> None:
    same_ckpt = _build_custom_manifest(
        tmp_path / "same_ckpt",
        {
            "openfrontier": "vllm/Qwen/Qwen3-32B:fp8",
            "unverified": "Qwen/Qwen3-32B",
            "sft_train": "Qwen/Qwen3-32B",
        },
    )
    with pytest.raises(ValueError, match="distinct B teacher"):
        g.preflight(same_ckpt)

    def _upper_first(i: int) -> str:
        return f"TRAIN-{i // 20}" if i < 20 else f"train-{i // 20}"

    tagged_cd = _build_custom_manifest(
        tmp_path / "tagged_cd",
        {
            "openfrontier": "deepseek-r1",
            "unverified": "vllm/Qwen/Qwen3-32B:fp8",
            "sft_train": "together/Qwen/Qwen3-32B",
        },
        family_fn={"unverified": _upper_first},
    )
    assert g.preflight(tagged_cd).budget == 320 * 32


MODELS = {"openfrontier": "deepseek-r1", "unverified": "qwen", "sft_train": "qwen"}


type Arms = dict[str, list[g.Row]]
type Edit = Callable[[g.Row, Arms], object]


def _edited(manifest: Path, edit: Edit) -> Path:
    """Change training rows or manifest fields and bind them again."""
    m = json.loads(manifest.read_text())
    del m["sha256"]
    arms = {a: d.read_rows(manifest.parent / g.FILES[a]) for a in "BCD"}
    edit(m, arms)
    for a, rows in arms.items():
        path = manifest.parent / g.FILES[a]
        export(path, rows)
        m["splits"][path.name] = dict(rows=len(rows), sha256=g.digest(path.read_text()))
    m["sha256"] = g.digest(g.canonical(m))
    manifest.write_text(g.canonical(m))
    return manifest


def _dry_plan(manifest: Path, tmp_path: Path, steps: int) -> subprocess.CompletedProcess[str]:
    base = tmp_path / "base"
    export(base, [r for r in predictions(g.preflight(manifest)) if r["arm"] == "A"])
    return subprocess.run(
        [
            *(sys.executable, "-B", str(ROOT / "scripts/train_gym_lora.py"), "--dry-run-plan"),
            *("--manifest", str(manifest), "--base-predictions", str(base)),
            *("--max-steps", str(steps), "--max-budget-usd", "25", "--usd-per-hour", "2"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(("families", "per_family"), [(16, 9), (44, 9), (16, 1)])
def test_steps_follow_the_manifest(tmp_path: Path, families: int, per_family: int) -> None:
    rows = families * per_family
    manifest = _build_custom_manifest(
        tmp_path / "built", MODELS, per_family=per_family, families=families
    )
    total = 9 * 3 * rows
    done = _dry_plan(manifest, tmp_path, total)
    assert done.returncode == 0, done.stderr
    runs = json.loads(done.stdout)["runs"]
    assert [(r["arm"], r["seed"]) for r in runs] == [(a, s) for a in "BCD" for s in g.SEEDS]
    assert {(r["steps"], r["tokens"]) for r in runs} == {(3 * rows, 3 * 32 * rows)}
    short = _dry_plan(manifest, tmp_path, total - 1)
    assert short.returncode == 2 and "max-steps below full protocol" in short.stderr


def test_plan_of_the_first_dataset_is_unchanged(manifest: Path, tmp_path: Path) -> None:
    """The 16 x 20 plan, byte for byte as the trainer printed it when 320 was fixed."""
    done = _dry_plan(manifest, tmp_path, 8640)
    plan = json.loads(done.stdout)
    assert done.stdout == g.canonical(plan) + "\n"
    assert plan.pop("manifest_sha256") == g.preflight(manifest).sha
    assert plan.pop("base_sha256") == g.digest(g.canonical(d.read_rows(tmp_path / "base")))
    lora = dict(lora_alpha=32, lora_dropout=0.0, r=16, task_type="CAUSAL_LM")
    assert plan == dict(
        batch_size=1,
        dtype="bfloat16",
        epochs=3,
        lora=dict(lora, target_modules=["q_proj", "v_proj"]),
        lr=0.0002,
        max_budget_usd=25.0,
        max_seconds=45000,
        optimizer="AdamW",
        runs=[dict(arm=a, seed=s, steps=960, tokens=30720) for a in "BCD" for s in (1, 2, 3)],
        student="Qwen/Qwen3.5-4B",
        usd_per_hour=2.0,
    )


def _set(arm: str, **fields: object) -> Edit:
    return lambda _m, arms: arms[arm][0].update(fields)


def _drop_family(names: str) -> Edit:
    def edit(_m: g.Row, arms: Arms) -> None:
        for a in names:
            arms[a] = [r for r in arms[a] if r["problem_family"] != "train-3"]

    return edit


def _move_one_row(_m: g.Row, arms: Arms) -> None:
    """Every arm keeps the same families and counts, but the families are unequal."""
    for rows in arms.values():
        next(r for r in rows if r["problem_family"] == "train-1")["problem_family"] = "train-0"


def _rename_families(_m: g.Row, arms: Arms) -> None:
    for row in arms["D"]:
        row["problem_family"] += "-other"


MISMATCHES: list[tuple[Edit, str]] = [
    (lambda _m, arms: arms["B"].pop(), "rows per family"),
    (_drop_family("C"), "rows per family"),
    (_move_one_row, "rows per family"),
    (_rename_families, "rows per family"),
    (_drop_family("BCD"), "at least 16"),
    (_set("C", token_count=33), "token budget"),
    (_set("C", token_count=31), "token budget"),
    (_set("D", witness_verified=False), "Witness lane"),
    (_set("C", witness_verified=True), "Witness lane"),
    (_set("C", served_model="deepseek-r1", provider_model="deepseek-r1"), "teacher"),
    (_set("C", rights_class="unknown"), "GREEN"),
    (_set("B", never_train=True), "never_train"),
]


@pytest.mark.parametrize(("edit", "reason"), MISMATCHES)
def test_nine_rows_per_family_must_still_match(tmp_path: Path, edit: Edit, reason: str) -> None:
    manifest = _build_custom_manifest(tmp_path / "built", MODELS, per_family=9)
    assert len(g.preflight(manifest).arms["B"]) == 144
    with pytest.raises(ValueError, match=reason):
        g.preflight(_edited(manifest, edit))


def test_row_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _build_custom_manifest(tmp_path / "built", MODELS, per_family=2)
    monkeypatch.setattr(g, "MAX_ARM_ROWS", 32)
    g.preflight(manifest)
    monkeypatch.setattr(g, "MAX_ARM_ROWS", 31)
    with pytest.raises(ValueError, match="more than 31 rows"):
        g.preflight(manifest)


def _tolerance(value: object) -> Edit:
    return lambda m, _arms: m.update(token_tolerance=value)


def test_only_the_manifest_can_allow_a_token_tolerance(tmp_path: Path) -> None:
    """144 rows of 32 tokens are 4608, so 1 % allows a gap of 46 tokens."""
    manifest = _build_custom_manifest(tmp_path / "built", MODELS, per_family=9)
    _edited(manifest, _set("C", token_count=1))
    with pytest.raises(ValueError, match="token budget"):
        g.preflight(manifest)
    _edited(manifest, _tolerance(0.01))
    done = _dry_plan(manifest, tmp_path, 9 * 432)
    assert {r["arm"]: r["tokens"] for r in json.loads(done.stdout)["runs"]} == {
        "B": 3 * 4608,
        "C": 3 * 4577,
        "D": 3 * 4608,
    }

    def gap(tokens: int) -> Edit:
        def edit(_m: g.Row, arms: Arms) -> None:
            arms["C"][0]["token_count"], arms["C"][1]["token_count"] = 1, 63 - tokens

        return edit

    g.preflight(_edited(manifest, gap(46)))
    with pytest.raises(ValueError, match="token budget"):
        g.preflight(_edited(manifest, gap(47)))
    for bad in (-0.01, 0.0200001, 0.021, 1, 10**400, True, "0.01", None):
        with pytest.raises(ValueError, match="invalid token tolerance"):
            g.preflight(_edited(manifest, _tolerance(bad)))
    # JSON cannot carry these through the manifest hash, so ask the rule itself.
    _edited(manifest, gap(46))
    arms = g.preflight(_edited(manifest, _tolerance(0.01))).arms
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="invalid token tolerance"):
            g._check_tokens(arms, dict(training_budget=4608, token_tolerance=bad))


@pytest.mark.parametrize(("gap", "accepted"), [(0, True), (92, True), (93, False)])
def test_the_largest_tolerance_is_two_percent(tmp_path: Path, gap: int, accepted: bool) -> None:
    """The float 0.02 is a little above 1/50. Two percent of 4600 tokens is exactly 92."""

    def edit(m: g.Row, arms: Arms) -> None:
        m.update(token_tolerance=0.02, training_budget=4600)
        for rows in arms.values():
            rows[0]["token_count"] = 24
        for row in arms["C"][1:5]:
            row["token_count"] -= gap // 4
        arms["C"][5]["token_count"] -= gap % 4

    manifest = _edited(_build_custom_manifest(tmp_path / "built", MODELS, per_family=9), edit)
    if accepted:
        assert g.preflight(manifest).budget == 4600
    else:
        with pytest.raises(ValueError, match="invalid token budget"):
            g.preflight(manifest)


# The 24-task, three-pack held-out bundle. Model answers and grades are synthetic.

type Splits = dict[str, list[g.Row]]


def _write_bundle(root: Path, files: dict[str, bytes]) -> Path:
    root.mkdir()
    root.chmod(0o755)
    for name, data in files.items():
        (root / name).write_bytes(data)
        (root / name).chmod(0o644)
    return root


def _bundle_rows() -> Splits:
    files = h.render_bundle(h.load_gym_tasks())
    return {
        split: [json.loads(line) for line in files[name].splitlines()]
        for split, name in h.SPLIT_FILES.items()
    }


def _bundle_ablation(root: Path, held: Splits, turns: Splits | None = None) -> Path:
    """Answer every held-out row and run the real ablation builder.

    ``turns`` replaces the answer to the first row of a split.
    """
    source = root / "source"
    source.mkdir(parents=True)
    events: list[g.Row] = []

    def answered(key: str, model: str, prompt: list[g.Row], fields: g.Row) -> g.Row:
        common = dict(
            served_model=model,
            provider_model=model,
            rights_class="open_weight_oss",
            provider_model_verified=True,
            attempt_id=key,
            episode_id=key,
            request_id="swr-" + key,
        )
        events.append(dict(http=200, **common))
        answer = dict(role="assistant", content=key, reasoning_content="plan")
        return {**fields, **common, "root_attempt_id": key, "messages": [*prompt, answer]}

    for name in ("openfrontier", "unverified", "sft_train"):
        arm: list[g.Row] = []
        for i in range(320):
            family = f"train-{i // 20}"
            fields: g.Row = dict(
                problem_id=f"{CPU}:{family}",
                problem_family=family,
                repo_id="train",
                harness_id="train",
                token_count=32,
                witness_verified=name != "unverified",
            )
            model = "deepseek-r1" if name == "openfrontier" else "qwen"
            arm.append(answered(f"{name}-{i}", model, [dict(role="user", content=family)], fields))
        export(source / f"{name}.jsonl", arm)
    for split, rows in held.items():
        done = [
            answered(f"{split}-{i}", "qwen", h.evaluation_messages(row), row)
            for i, row in enumerate(rows)
        ]
        if turns and split in turns:
            # The builder requires one router request for each assistant turn.
            first = done[0]
            event = next(e for e in events if e["request_id"] == first["request_id"])
            replies = sum(turn["role"] == "assistant" for turn in turns[split])
            extra = [f"{first['request_id']}-turn-{n}" for n in range(1, replies)]
            events += [{**event, "request_id": request} for request in extra]
            first["request_ids"] = [first["request_id"], *extra]
            first["messages"][2:] = turns[split]
        export(source / h.SPLIT_FILES[split], done)
    export(root / "events", events)
    d.build_ablation(source, root / "events", root / "built", g.STUDENT)
    for path in (root / "built").iterdir():
        path.chmod(0o644)
    return root / "built" / "manifest.json"


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A 24-task ablation manifest and the bundle it answers."""
    root = tmp_path_factory.mktemp("full")
    bundle = _write_bundle(root / "bundle", h.render_bundle(h.load_gym_tasks()))
    return _bundle_ablation(root / "ablation", _bundle_rows()), bundle


@pytest.fixture(scope="module")
def full_gym(full: tuple[Path, Path]) -> g.Gym:
    return g.preflight(*full)


def _cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/eval_gym_student.py"), *map(str, args)],
        cwd="/",
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )


def test_bundle_splits_are_scored_separately(full_gym: g.Gym) -> None:
    gym = full_gym
    assert gym.splits is not None and set(gym.splits) == {h.REPO, h.HARNESS}
    assert f"{OSS}:ledger" in gym.tasks and f"{CPU}:ledger" not in gym.tasks
    rows = predictions(gym)
    report = g.evaluate_splits(gym, rows)
    assert report == g.evaluate_splits(gym, rows[::-1])
    assert set(report) == {
        "manifest_sha256",
        "heldout_manifest_sha256",
        "grades_sha256",
        "receipt_ids",
        "splits",
    }
    for split, result in report["splits"].items():
        tasks = gym.splits[split]
        assert result["tasks"] == tasks and len(tasks) == 12
        packs = [t.partition(":")[0] for t in tasks]
        assert [packs.count(p) for p in (ALGO, CPU, OSS)] == [8, 2, 2]
        # 22 of 32 passes against 11, over 12 tasks and 3 seeds.
        assert result["D_vs"]["A"] == dict(lift=11 / 32, p=1 / 4096, task_delta_96=[33] * 12)
        assert result["pack_delta_counts"] == {ALGO: 264, CPU: 66, OSS: 66}
        assert result["seed_delta_counts"] == [132] * 3
        assert (result["verdict"], result["claim"]) == ("PASS", "verification")
    with pytest.raises(ValueError, match="never pooled"):
        g.evaluate(gym, rows)
    with pytest.raises(ValueError, match="bound to a held-out bundle"):
        g.evaluate_splits(replace(gym, splits=None), rows)


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
def test_algo_regression_fails_only_its_own_split(full_gym: g.Gym, split: str) -> None:
    assert full_gym.splits is not None
    rows = predictions(full_gym)
    before = g.evaluate_splits(full_gym, rows)["splits"]
    algo = {t for t in full_gym.splits[split] if t.startswith(ALGO + ":")}
    for r in rows:
        if r["arm"] == "D" and r["task_id"] in algo:
            r["passed"] = r["sample"] < 10
    after = g.evaluate_splits(full_gym, rows)["splits"]
    (other,) = {h.REPO, h.HARNESS} - {split}
    assert after[other] == before[other]
    assert after[split]["verdict"] == "FAIL"
    assert after[split]["pack_delta_counts"] == {ALGO: -24, CPU: 66, OSS: 66}


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
def test_headroom_is_checked_for_each_split(full_gym: g.Gym, split: str) -> None:
    """The pooled base rate stays inside the limits, so only a split check can object."""
    assert full_gym.splits is not None
    rows = predictions(full_gym)
    for r in rows:
        if r["arm"] == "A" and r["task_id"] in full_gym.splits[split]:
            r["passed"] = False
    with pytest.raises(ValueError, match=f"{split} base headroom stop"):
        g.evaluate_splits(full_gym, rows)


@pytest.mark.parametrize(
    "task",
    ["ledger", f"{CPU}:ledger", f"{ALGO}:inversion_rank", f"{OSS}:query", f"{ALGO}:{MARKER}"],
)
def test_grade_outside_the_held_out_tasks_is_refused(full_gym: g.Gym, task: str) -> None:
    rows = predictions(full_gym)
    extra = {**rows[0], "task_id": task}
    for changed in ([*rows, extra], [extra, *rows[1:]]):
        with pytest.raises(ValueError, match="invalid, duplicate or unbound grade"):
            g.evaluate_splits(full_gym, changed)


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
def test_missing_or_duplicate_grade_is_refused(full_gym: g.Gym, split: str) -> None:
    assert full_gym.splits is not None
    rows = predictions(full_gym)
    tasks = full_gym.splits[split]
    first = next(r for r in rows if r["task_id"] == tasks[0])
    with pytest.raises(ValueError, match="duplicate"):
        g.evaluate_splits(full_gym, [*rows, first])
    for rest in (
        [r for r in rows if r is not first],
        [r for r in rows if r["task_id"] != tasks[0]],
        [r for r in rows if r["task_id"] not in tasks],
    ):
        with pytest.raises(ValueError, match="incomplete grades"):
            g.evaluate_splits(full_gym, rest)
    with pytest.raises(ValueError, match="unbound"):
        g.evaluate_splits(full_gym, [{**rows[0], "manifest_sha256": "other"}, *rows[1:]])


@pytest.mark.parametrize("fault", ["split", "manifest", "missing", "symlink", "absent"])
def test_unverified_bundle_is_refused(full: tuple[Path, Path], tmp_path: Path, fault: str) -> None:
    manifest, bundle = full
    files = {p.name: p.read_bytes() for p in bundle.iterdir()}
    if fault == "split":
        files[h.HARNESS_FILE] = files[h.HARNESS_FILE].replace(b"solve", b"s0lve", 1)
    elif fault == "manifest":
        files[h.MANIFEST] = files[h.MANIFEST].replace(b'"overlap":0', b'"overlap":1')
    elif fault == "missing":
        del files[h.REPO_FILE]
    copy = _write_bundle(tmp_path / "copy", files)
    if fault == "symlink":
        (tmp_path / "link").symlink_to(copy)
        copy = tmp_path / "link"
    elif fault == "absent":
        copy = tmp_path / "absent"
    verdict = "INCOMPLETE" if fault in ("missing", "absent") else "REFUSED"
    with pytest.raises(ValueError, match=f"held-out bundle {verdict}"):
        g.preflight(manifest, copy)


def _train_row(split: str) -> g.Row:
    (task,) = [t for t in h.load_gym_tasks() if t.problem_id == f"{CPU}:ledger"]
    return h.render_row(replace(task, held_out=True), split)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("train", "train or unknown Gym task"),
        ("unknown", "train or unknown Gym task"),
        ("bare", "without a pack"),
        ("missing", "tasks differ"),
        ("duplicate", "tasks differ"),
        ("swapped", "tasks differ"),
        ("edited", "row differs"),
        ("contract", "row differs"),
    ],
)
def test_ablation_must_answer_the_bundle(
    full: tuple[Path, Path], tmp_path: Path, fault: str, reason: str
) -> None:
    held = _bundle_rows()
    repo, harness = held[h.REPO], held[h.HARNESS]
    if fault == "train":
        repo.append(_train_row(h.REPO))
    elif fault == "unknown":
        repo[0].update(problem_id=f"{ALGO}:nonexistent", task_id="nonexistent")
    elif fault == "bare":
        repo[0]["problem_id"] = repo[0]["task_id"]
        del repo[0]["pack_id"]
    elif fault == "missing":
        harness.pop()
    elif fault == "duplicate":
        repo.append(repo[0])
    elif fault == "swapped":
        # Whole splits trade places, so the set of 24 tasks is unchanged.
        held = {h.REPO: harness, h.HARNESS: repo}
    elif fault == "edited":
        repo[0]["prompt"] += "\nHint."
    else:
        harness[0]["expected_verifier_contract"]["accept"] = "True"
    manifest = _bundle_ablation(tmp_path / "changed", held)
    with pytest.raises(ValueError, match=reason):
        g.preflight(manifest, full[1])


def test_messages_must_start_with_the_bundle_prompt(
    full: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unedited row fields cannot hide that the student saw another prompt."""
    with monkeypatch.context() as patch:
        original = h.evaluation_messages

        def hinted(row: g.Row) -> list[g.Row]:
            system, user = original(row)
            return [system, {**user, "content": user["content"] + "\nHint."}]

        patch.setattr(h, "evaluation_messages", hinted)
        manifest = _bundle_ablation(tmp_path / "hinted", _bundle_rows())
    with pytest.raises(ValueError, match="row differs"):
        g.preflight(manifest, full[1])


REPLY: g.Row = dict(role="assistant", content="patch", reasoning_content="plan")
HINT: g.Row = dict(role="user", content="Hint.")
TOOL: g.Row = dict(role="tool", content="output", tool_call_id="c1")
CALL: g.Row = dict(name="bash", arguments="{}")
CALLS: list[g.Row] = [dict(id="c1", type="function", function=CALL)]


@pytest.mark.parametrize(
    "turns",
    [
        pytest.param([HINT, REPLY], id="user-before-reply"),
        pytest.param([REPLY, HINT], id="user-after-reply"),
        pytest.param([REPLY, REPLY], id="second-reply"),
        pytest.param([TOOL, REPLY], id="tool-before-reply"),
        pytest.param([{**REPLY, "tool_calls": CALLS}, TOOL, REPLY], id="tool-loop"),
        pytest.param([{**REPLY, "tool_calls": CALLS}], id="tool-calls"),
        pytest.param([{**REPLY, "content": "", "tool_calls": CALLS}], id="only-tool-calls"),
        pytest.param([{**REPLY, "tool_calls": CALLS[:0]}], id="empty-tool-calls"),
        pytest.param([{**REPLY, "function_call": CALL}], id="function-call"),
        pytest.param([{**REPLY, "tools": CALLS}], id="tools"),
        pytest.param([{**REPLY, "content": [dict(type="text", text="patch")]}], id="parts"),
        pytest.param([{**REPLY, "reasoning_content": CALLS}], id="reasoning-not-text"),
    ],
)
def test_single_shot_row_holds_one_plain_reply(
    full: tuple[Path, Path], tmp_path: Path, turns: list[g.Row]
) -> None:
    manifest = _bundle_ablation(tmp_path / "changed", _bundle_rows(), {h.HARNESS: turns})
    with pytest.raises(ValueError, match=f"{h.HARNESS}: expected one assistant reply"):
        g.preflight(manifest, full[1])


def test_repo_row_may_hold_a_multi_turn_tool_session(
    full: tuple[Path, Path], tmp_path: Path
) -> None:
    turns = [{**REPLY, "tool_calls": CALLS}, TOOL, HINT, {**REPLY, "content": "finished"}]
    manifest = _bundle_ablation(tmp_path / "session", _bundle_rows(), {h.REPO: turns})
    gym = g.preflight(manifest, full[1])
    assert gym.arms["repo"][0]["messages"][2:] == turns
    assert gym.splits is not None and len(gym.splits[h.REPO]) == 12


def test_each_held_out_set_needs_its_own_mode(full: tuple[Path, Path], manifest: Path) -> None:
    """Callers that pool eight tasks, such as the eval card, never see the 24-task set."""
    with pytest.raises(ValueError, match="expected eight"):
        g.preflight(full[0])
    with pytest.raises(ValueError, match="tasks differ"):
        g.preflight(manifest, full[1])
    legacy = g.preflight(manifest)
    assert (len(legacy.tasks), legacy.splits, legacy.heldout_sha) == (8, None, None)
    assert set(g.evaluate(legacy, predictions(legacy))) == {
        "manifest_sha256",
        "grades_sha256",
        "receipt_ids",
        "tasks",
        "pass_counts_96",
        "D_vs",
        "seed_delta_counts",
        "pack_delta_counts",
        "verdict",
        "claim",
    }


def test_eight_task_set_also_refuses_a_train_task(tmp_path: Path) -> None:
    held = {
        split: [row for row in rows if row["pack_id"] != ALGO]
        for split, rows in _bundle_rows().items()
    }
    gym = g.preflight(_bundle_ablation(tmp_path / "valid", held))
    assert g.evaluate(gym, predictions(gym))["D_vs"]["A"]["p"] == 1 / 256
    index = next(i for i, row in enumerate(held[h.REPO]) if row["pack_id"] == CPU)
    held[h.REPO][index] = _train_row(h.REPO)
    with pytest.raises(ValueError, match="train or unknown Gym task"):
        g.preflight(_bundle_ablation(tmp_path / "train", held))


def test_cli_scores_a_bundle_from_root(
    full: tuple[Path, Path], full_gym: g.Gym, tmp_path: Path
) -> None:
    manifest, bundle = full
    common = ("--manifest", manifest, "--heldout-bundle", bundle)
    rows = predictions(full_gym)
    graded = tmp_path / "graded"
    export(graded, rows)
    out = tmp_path / "out"
    done = _cli(*common, "--predictions", graded, "--out", out)
    assert (done.returncode, done.stderr) == (0, "")
    report = json.loads((out / "report.json").read_text())
    assert report == json.loads(done.stdout)
    assert report == {**g.evaluate_splits(full_gym, rows), "synthetic": False}
    text = (out / "report.md").read_text()
    assert all(f"## {split}: PASS: verification" in text for split in (h.REPO, h.HARNESS))
    again = _cli(*common, "--predictions", graded, "--out", out)
    assert (again.returncode, again.stderr) == (2, "Error: output already exists.\n")

    assert full_gym.splits is not None
    for r in rows:
        if r["arm"] == "D" and r["task_id"] in full_gym.splits[h.HARNESS]:
            r["passed"] = r["sample"] < 11
    export(graded, rows)
    mixed = _cli(*common, "--predictions", graded, "--out", tmp_path / "mixed")
    assert mixed.returncode == 1
    verdicts = {k: v["verdict"] for k, v in json.loads(mixed.stdout)["splits"].items()}
    assert verdicts == {h.REPO: "PASS", h.HARNESS: "FAIL"}

    export(graded, rows[1:])
    short = _cli(*common, "--predictions", graded, "--out", tmp_path / "short")
    assert (short.returncode, short.stderr) == (2, "Error: incomplete grades.\n")
    assert not (tmp_path / "short").exists()
    dry = _cli(*common, "--dry-run", "--out", tmp_path / "dry")
    assert dry.returncode == 0 and json.loads(dry.stdout)["synthetic"] is True
    assert "SYNTHETIC" in (tmp_path / "dry" / "report.md").read_text()


def test_cli_help_and_sanitized_errors(manifest: Path, tmp_path: Path) -> None:
    shown = _cli("--help")
    assert shown.returncode == 0 and "--heldout-bundle" in shown.stdout
    bad = tmp_path / "bad"
    out = ("--out", tmp_path / "out")
    source = ("--manifest", manifest)
    missing = tmp_path / MARKER
    cases: list[tuple[object, ...]] = [
        (MARKER,),
        (*source, *out, "--dry-run", MARKER),
        ("--manifest", missing, *out, "--dry-run"),
        (*source, *out, "--dry-run", "--heldout-bundle", missing),
        (*source, *out, "--predictions", missing),
        (*source, *out, "--predictions", bad),
    ]
    for content in (MARKER, g.canonical({MARKER: 1}), g.canonical([MARKER])):
        bad.write_text(content)
        for args in cases:
            result = _cli(*args)
            assert result.returncode == 2 and result.stderr
            output = result.stdout + result.stderr
            assert "UNTRUSTED" not in output and "\x1b" not in output
            assert "Traceback" not in output and str(tmp_path) not in output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "fields",
    [
        dict(eval_only=None),
        dict(split=" HELD_OUT "),
        dict(metadata=dict(eval_only=0)),
        dict(metadata=dict(split="Held_Out")),
    ],
)
def test_training_markers(manifest: Path, fields: g.Row) -> None:
    with pytest.raises(ValueError, match="training arm"):
        g.preflight(_edited(manifest, _set("C", **fields)))


def test_rust_task_membership() -> None:
    from swarmlab.adapters import rust_perf_pack as rust

    pack = "rust-perf-pack-v1:"
    g._refuse_train_tasks(
        [pack + t.task_id for t in rust.list_tasks("held_out", allow_held_out=True)]
    )
    for key in (rust.list_tasks()[0].task_id, "unknown"):
        with pytest.raises(ValueError, match="train or unknown"):
            g._refuse_train_tasks([pack + key])


def test_rust_manifest_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = "rust-perf-pack-v1"
    (tmp_path / pack).mkdir()
    (tmp_path / pack / "manifest.json").write_text(
        json.dumps(dict(tasks=[dict(task_id="invented", split="held_out", never_train=True)]))
    )
    monkeypatch.setattr(h, "PROBLEMS", tmp_path)
    with pytest.raises(ValueError, match="manifest drift"):
        g._refuse_train_tasks([pack + ":invented"])
