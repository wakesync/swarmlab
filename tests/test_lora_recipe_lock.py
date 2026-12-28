"""Tests for the Loop 2 LoRA experiment lock.

Every ablation and export here is written by the real ``build_ablation`` and
``export_gym_sft``, and the registry by the real sweep planner, over the real pack tasks.
Answers, router events and receipts are synthetic: nothing here is a training result.
"""

import hashlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts.hashing import compute_receipt_id, sha256_text
from swarmlab.contracts.models import VerificationReceipt
from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import lora_recipe_lock as lrl
from swarmlab.rlvr.sft_export import export_gym_sft

ROOT = Path(__file__).resolve().parents[1]
Row = dict[str, Any]
Edit = Callable[[Row], object]
B, C, D = (g.FILES[a] for a in "BCD")
SEALED = "sealed-canary"


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"lrl_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    path, bytecode = sys.path[:], sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:], sys.dont_write_bytecode = path, bytecode
    return module


cli = _script("check_lora_recipe")
sweep = _script("run_loop2_gym_sweep")
trainer = cli.train_gym_lora


def dump(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(g.canonical(r) + "\n" for r in rows))


def _receipt(row: Row) -> Row:
    raw: Row = dict(
        receipt_id="0" * 64,
        attempt_id=row["attempt_id"],
        problem_id=row["problem_id"],
        patch_sha256=sha256_text(row["diff"]),
        verdict="pass",
        metric_value=1,
        sandbox_kind="openswarm_firecracker",
        security_acceptance=True,
        stdout_sha256="0" * 64,
        stderr_sha256="0" * 64,
        duration_seconds=1,
        environment_digest="1" * 64,
        replayed_from_base_sha="2" * 40,
        verified_at="2026-01-01T00:00:00Z",
    )
    raw["receipt_id"] = compute_receipt_id(VerificationReceipt.model_validate(raw))
    return raw


def _rows(name: str, tasks: list[Any], samples: int, model: str) -> list[Row]:
    rows: list[Row] = []
    for task in tasks:
        for i in range(samples):
            key = f"{name}-{task.task_id}-{i}-episode"
            diff = f"--- a/{task.filename}\n+++ b/{task.filename}\n@@ -1 +1 @@\n-a\n+{key}\n"
            final = dict(
                role="assistant",
                content=f"```diff\n{diff}```",
                reasoning_content=f"plan {key}",
            )
            rows.append(
                dict(
                    served_model=model,
                    provider_model=model,
                    rights_class="open_weight_oss",
                    provider_model_verified=True,
                    request_id="swr-" + key,
                    pack_id=task.pack,
                    problem_id=task.problem_id,
                    problem_family=task.problem_id,
                    repo_id=task.problem_id,
                    harness_id=sweep._harness_id(task),
                    root_attempt_id="l2-" + key,
                    attempt_id=key,
                    episode_id=key,
                    split=task.split,
                    never_train=task.split != "train",
                    witness_verified=False,
                    token_count=32,
                    diff=diff,
                    messages=[dict(role="user", content=task.prompt), final],
                )
            )
    return rows


def recipe_for(gym: g.Gym) -> Row:
    """What an operator would write to match the trainer."""
    base: Row = dict(base_model=g.STUDENT, base_model_sha256="a" * 64)
    trained: Row = dict(
        **base,
        lora=dict(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
        optimizer="AdamW",
        lr=2e-4,
        scheduler="constant",
        epochs=3,
        batch_size=1,
        dtype="bfloat16",
        seeds=[1, 2, 3],
        run_step_count=len(gym.arms["B"]) * 3,
        run_token_count=gym.budget * 3,
    )
    names = ("B_openfrontier", "C_unverified_matched", "D_swarmlab_verified")
    return dict(
        kind="swarmlab.loop2_lora_recipe.v1",
        trainer_sha256=sha256_text((ROOT / "scripts/train_gym_lora.py").read_text()),
        gym_chat_sha256=sha256_text((ROOT / "src/swarmlab/rlvr/gym_chat.py").read_text()),
        arms=dict(A_base=base, **{n: json.loads(json.dumps(trained)) for n in names}),
    )


def build(root: Path, samples: int, train_packs: tuple[str, ...] = sweep.DEFAULT_PACKS) -> Path:
    """Write every input of the lock, with ``samples`` rows per family in each arm."""
    packs = sweep.DEFAULT_PACKS
    train = sweep.load_tasks(train_packs)
    held = sweep.load_tasks(packs, "held_out", allow_held_out=True)
    corpus = {
        "openfrontier": _rows("open", train, samples, "deepseek-r1"),
        "unverified": _rows("unverified", train, samples, "qwen"),
        "sft_train": _rows("verified", train, samples, "qwen"),
        "held_out_repo": _rows("repo", [t for t in held if t.pack == packs[0]], 1, "qwen"),
        "held_out_harness": _rows("harness", [t for t in held if t.pack != packs[0]], 1, "qwen"),
    }
    raw = root / "raw"
    raw.mkdir()
    keys = ("served_model", "provider_model", "rights_class", "provider_model_verified")
    ids = ("request_id", "attempt_id", "episode_id")
    events: list[Row] = []
    for name, rows in corpus.items():
        dump(raw / f"{name}.jsonl", rows)
        events += [dict(http=200, **{k: r[k] for k in (*keys, *ids)}) for r in rows]
    dump(root / "events.jsonl", events)
    dump(root / "receipts.jsonl", [_receipt(r) for r in corpus["sft_train"]])
    d.build_ablation(
        raw,
        root / "events.jsonl",
        root / "ablation",
        g.STUDENT,
        receipts=root / "receipts.jsonl",
    )
    export_gym_sft(root / "ablation", root / "export", g.SEEDS)
    plan = subprocess.run(
        [
            *(sys.executable, "-B", "scripts/run_loop2_gym_sweep.py", "--dry-run-plan"),
            *("--teacher", "deepseek-v4.1-flash", "--out-dir", str(root / "sweep")),
            *("--include-held-out", "--held-out-out-dir", str(root / "sweep-held")),
            *("--max-budget-usd", "1", "--max-episodes", "1"),
            *(arg for pack in sweep.PACKS for arg in ("--pack", pack)),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    (root / "registry.json").write_text(plan.stdout)
    gym = g.preflight(root / "ablation/manifest.json")
    (root / "recipe.json").write_text(json.dumps(recipe_for(gym)))
    return root


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build(tmp_path_factory.mktemp("built"), 20)


@pytest.fixture
def case(built: Path, tmp_path: Path) -> Path:
    for name in ("ablation", "export"):
        shutil.copytree(built / name, tmp_path / name)
    for name in ("registry.json", "recipe.json"):
        shutil.copy(built / name, tmp_path / name)
    return tmp_path


def args(case: Path, out: str = "lock.json") -> list[str]:
    return [
        *("--recipe", str(case / "recipe.json"), "--ablation-dir", str(case / "ablation")),
        *("--export-dir", str(case / "export"), "--out", str(case / out)),
        *("--held-out-registry", str(case / "registry.json")),
    ]


def audit(case: Path, lock: Row) -> None:
    """Recompute every lock field from the supplied files, or require null where it is unknown."""

    def sha(name: str) -> str:
        return hashlib.sha256((case / name).read_bytes()).hexdigest()

    def rows(name: str) -> list[Row]:
        return [json.loads(line) for line in (case / name).read_bytes().splitlines()]

    recipe, registry, manifest = (
        json.loads((case / name).read_text())
        for name in ("recipe.json", "registry.json", "ablation/manifest.json")
    )
    packs = sorted((t.model_dump() for t in cli.pack_tasks()), key=lambda t: t["problem_id"])
    held = sum(t["never_train"] for t in packs)
    models = {arm["base_model_sha256"] for arm in recipe["arms"].values()}
    ids: list[Any] = []
    for row in rows(f"ablation/{D}"):
        meta: Any = row.get("metadata")
        merged: Row = {**(meta if isinstance(meta, dict) else {}), **row}
        ids.append(merged.get("witness_receipt_id"))
    complete = all(isinstance(i, str) and re.fullmatch("[0-9a-f]{64}", i) for i in ids)
    expected: Row = dict(
        kind="swarmlab.loop2_lora_lock.v1",
        verdict="NO_GO" if lock["findings"] else "READY_FOR_GPU_GO",
        spending_authorized=False,
        notes=list(lrl.NOTES),
        recipe_sha256=sha("recipe.json"),
        registry=dict(
            sha256=sha("registry.json"),
            tasks=len(registry["tasks"]),
            pack_tasks_sha256=g.digest(g.canonical(packs)),
            pack_train_tasks=len(packs) - held,
            pack_held_out_tasks=held,
        ),
        trainer_sha256=sha256_text((ROOT / "scripts/train_gym_lora.py").read_text()),
        gym_chat_sha256=sha256_text((ROOT / "src/swarmlab/rlvr/gym_chat.py").read_text()),
        base_model_sha256=models.pop() if len(models) == 1 else None,
        ablation_manifest_file_sha256=sha("ablation/manifest.json"),
        export_manifest_file_sha256=sha("export/export_manifest.json"),
        arms={
            name: dict(
                source=g.FILES[a],
                source_sha256=sha(f"ablation/{g.FILES[a]}"),
                rows=len(rows(f"ablation/{g.FILES[a]}")),
                trained=a != "A",
            )
            for name, a in lrl.ARMS.items()
        },
        witness_receipts_sha256=g.digest(g.canonical(sorted(ids))) if complete else None,
    )
    # Whether the trainer and the exporter accept the ablation, asked of them directly.
    try:
        plan = trainer.plan(g.preflight(case / "ablation/manifest.json"), 10**9)
        assert plan["manifest_sha256"] == manifest["sha256"]
    except (ValueError, KeyError, TypeError, AttributeError):
        plan = None
    expected.update(
        training_plan=json.loads(json.dumps(plan)),
        required_max_steps=plan and 9 * 3 * len(rows(f"ablation/{D}")),
        ablation_manifest_sha256=plan and manifest["sha256"],
    )
    mode = json.loads((case / "export/export_manifest.json").read_text()).get("reasoning_mode")
    try:
        new = case / "unpublished"
        report = export_gym_sft(case / "ablation", new, g.SEEDS, mode, dry_run=True)["shards"]
    except (ValueError, KeyError, TypeError, AttributeError):
        report = None
    shards: dict[str, Row] = {
        f"{Path(g.FILES[a]).stem}.seed-{seed}.jsonl": dict(arm=name, seed=seed, source=g.FILES[a])
        for name, a in lrl.ARMS.items()
        if a != "A"
        for seed in g.SEEDS
    }
    expected["shards"] = shards
    for name, shard in shards.items():
        digest = sha(f"export/{name}")
        shard.update(
            sha256=digest,
            rows=len(rows(f"export/{name}")),
            matches_source=None if report is None else report[name]["sha256"] == digest,
        )
    actual = dict(lock)
    assert actual.pop("sha256") == g.digest(g.canonical(actual))
    for finding in actual.pop("findings").values():
        assert len(finding["first_examples"]) == min(finding["min_count"], 20)
    assert actual == expected


def codes(case: Path) -> set[str]:
    """Run the CLI, expect NO_GO, audit the written lock and return its finding codes."""
    assert cli.main(args(case)) == 1
    text = (case / "lock.json").read_text()
    lock = json.loads(text)
    assert lock["verdict"] == "NO_GO" and SEALED not in text
    audit(case, lock)
    return set(lock["findings"])


def resign(case: Path) -> None:
    """Make the ablation manifest consistent with edited split files."""
    path = case / "ablation/manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["sha256"]
    for name, spec in manifest["splits"].items():
        text = (case / "ablation" / name).read_text()
        spec.update(rows=text.count("\n"), sha256=sha256_text(text))
    manifest["sha256"] = g.digest(g.canonical(manifest))
    path.write_text(g.canonical(manifest) + "\n")


def edit_row(case: Path, name: str, edit: Edit, *, export: bool = False) -> None:
    rows = d.read_rows(case / "ablation" / name)
    edit(rows[0])
    dump(case / "ablation" / name, rows)
    resign(case)
    if export:
        shutil.rmtree(case / "export")
        export_gym_sft(case / "ablation", case / "export", g.SEEDS)


def edit_json(path: Path, edit: Edit) -> None:
    value = json.loads(path.read_text())
    edit(value)
    path.write_text(json.dumps(value))


# --- Clean lock ---


def test_clean_lock(case: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = {p: p.read_bytes() for p in case.rglob("*") if p.is_file()}
    assert cli.main(args(case)) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "READY_FOR_GPU_GO"
    text = (case / "lock.json").read_text()
    lock = json.loads(text)
    audit(case, lock)
    digest = lock.pop("sha256")
    assert digest == g.digest(g.canonical(lock))
    assert lock["findings"] == {} and lock["spending_authorized"] is False
    assert "No verdict authorizes spending" in lock["notes"][0]
    assert len(lock["shards"]) == 9 and lock["required_max_steps"] == 9 * 960
    for name, shard in lock["shards"].items():
        assert shard["sha256"] == sha256_text((case / "export" / name).read_text())
        assert lock["arms"][shard["arm"]]["source"] == shard["source"]
    assert [a["trained"] for a in lock["arms"].values()] == [False, True, True, True]
    assert lock["arms"]["A_base"]["rows"] == 0
    registry = lock["registry"]
    assert registry["sha256"] == sha256_text((case / "registry.json").read_text())
    assert [registry[k] for k in ("tasks", "pack_train_tasks", "pack_held_out_tasks")] == [
        80,
        44,
        36,
    ]
    assert lock["base_model_sha256"] == "a" * 64
    receipts = sorted(r["witness_receipt_id"] for r in d.read_rows(case / "ablation" / D))
    assert lock["witness_receipts_sha256"] == g.digest(g.canonical(receipts))
    assert str(case) not in text and "Optimize" not in text and "Fix this ticket" not in text
    # Same inputs, same bytes, and no input was changed or left behind.
    assert cli.main(args(case, "again.json")) == 0
    assert (case / "again.json").read_text() == text
    after = {p: p.read_bytes() for p in case.rglob("*") if p.is_file()}
    assert {p for p in after if p not in before} == {case / "lock.json", case / "again.json"}
    assert all(after[p] == data for p, data in before.items())


def test_nine_rows_per_family(tmp_path: Path) -> None:
    case = build(tmp_path, 9)
    assert cli.main(args(case)) == 0
    lock = json.loads((case / "lock.json").read_text())
    audit(case, lock)
    assert lock["arms"]["D_swarmlab_verified"]["rows"] == 144
    assert {run["steps"] for run in lock["training_plan"]["runs"]} == {432}
    assert lock["required_max_steps"] == 9 * 432
    # A recipe for the first dataset does not fit this one.
    stale = json.loads((case / "recipe.json").read_text())
    for name in ("B_openfrontier", "C_unverified_matched", "D_swarmlab_verified"):
        stale["arms"][name]["run_step_count"] = 960
    (case / "recipe.json").write_text(json.dumps(stale))
    (case / "lock.json").unlink()
    assert codes(case) == {"TRAINER_MISMATCH"}


PYTHON_PACKS = (*sweep.DEFAULT_PACKS, "algo-opt-pack-v1")


@pytest.mark.parametrize(("packs", "families"), [(PYTHON_PACKS, 32), (tuple(sweep.PACKS), 44)])
def test_more_families(tmp_path: Path, packs: tuple[str, ...], families: int) -> None:
    """The registry always names all four packs."""
    case = build(tmp_path, 2, packs)
    assert cli.main(args(case)) == 0
    lock = json.loads((case / "lock.json").read_text())
    audit(case, lock)
    assert lock["registry"]["pack_train_tasks"] == 44
    assert lock["arms"]["D_swarmlab_verified"]["rows"] == 2 * families
    assert lock["required_max_steps"] == 9 * 3 * 2 * families


@pytest.mark.parametrize("pack", ["algo-opt-pack-v1", "rust-perf-pack-v1"])
def test_held_out_task_of_a_new_pack_never_trains(case: Path, pack: str) -> None:
    task = sweep.load_tasks([pack], "held_out", allow_held_out=True)[0]
    edit_row(case, B, lambda r: r.update(pack_id=pack, problem_id=task.problem_id))
    assert "CONTAMINATION_DETECTED" in codes(case)


def test_registry_must_name_every_pack(case: Path) -> None:
    def edit(raw: Row) -> None:
        raw["tasks"] = [t for t in raw["tasks"] if not t["problem_id"].startswith("rust-")]

    edit_json(case / "registry.json", edit)
    assert codes(case) == {"REGISTRY_MISMATCH"}


def test_field_mode_export(case: Path) -> None:
    shutil.rmtree(case / "export")
    export_gym_sft(case / "ablation", case / "export", g.SEEDS, "field")
    assert cli.main(args(case)) == 0


def test_plan_is_what_the_trainer_prints(case: Path) -> None:
    """The lock must hold the same plan as a real --dry-run-plan of the trainer."""
    gym = g.preflight(case / "ablation/manifest.json")
    base = [
        dict(manifest_sha256=gym.sha, arm="A", seed=0, task_id=t, sample=i, passed=i < 11)
        for t in gym.tasks
        for i in range(32)
    ]
    dump(case / "base.jsonl", base)
    printed = subprocess.run(
        [
            *(sys.executable, "-B", "scripts/train_gym_lora.py", "--dry-run-plan"),
            *("--manifest", str(case / "ablation/manifest.json")),
            *("--base-predictions", str(case / "base.jsonl"), "--max-steps", "8640"),
            *("--max-budget-usd", "25", "--usd-per-hour", "2"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(printed.stdout)
    assert cli.main(args(case)) == 0
    lock = json.loads((case / "lock.json").read_text())
    assert lock["training_plan"].items() <= plan.items()
    assert lock["ablation_manifest_sha256"] == plan["manifest_sha256"]


def test_trainer_really_uses_the_planned_recipe() -> None:
    """The plan prints literals for these. Check them against the training loop itself."""
    source = inspect.getsource(trainer.train)
    assert "scheduler" not in source.lower() and lrl.TRAINER_SCHEDULER == "constant"
    assert "torch.optim.AdamW(" in source and "lr=LR)" in source
    assert "LoraConfig(**LORA)" in source and "dtype=torch.bfloat16" in source
    assert "input_ids=torch.tensor([ids]" in source and "range(EPOCHS)" in source


# --- Recipe ---

ASYMMETRIC: list[tuple[str, object]] = [
    ("base_model", "Qwen/Qwen3-8B"),
    ("base_model_sha256", "b" * 64),
    ("optimizer", "SGD"),
    ("lr", 1e-4),
    ("scheduler", "cosine"),
    ("epochs", 4),
    ("batch_size", 2),
    ("dtype", "float32"),
    ("seeds", [1, 2, 4]),
    ("seeds", [1, 2]),
    ("run_step_count", 961),
    ("run_token_count", 1),
]


@pytest.mark.parametrize("arm", ["B_openfrontier", "C_unverified_matched", "D_swarmlab_verified"])
@pytest.mark.parametrize(("key", "value"), ASYMMETRIC)
def test_one_arm_differs(built: Path, arm: str, key: str, value: object) -> None:
    raw = json.loads((built / "recipe.json").read_text())
    raw["arms"][arm][key] = value
    found = lrl.Findings()
    lrl.check_parity(lrl.Recipe.model_validate(raw), found)
    details = found.report()["ARM_MISMATCH"]["first_examples"]
    assert details and all(text.endswith(f"differ in {key}") for text in details)


@pytest.mark.parametrize(
    ("key", "value"),
    [("r", 8), ("lora_alpha", 16), ("lora_dropout", 0.1), ("target_modules", ["q_proj"])],
)
def test_lora_mismatch(case: Path, key: str, value: object) -> None:
    def edit(raw: Row) -> None:
        raw["arms"]["D_swarmlab_verified"]["lora"][key] = value

    edit_json(case / "recipe.json", edit)
    assert codes(case) == {"ARM_MISMATCH", "TRAINER_MISMATCH"}


@pytest.mark.parametrize(
    ("key", "value"), [pair for pair in ASYMMETRIC if pair[0] != "base_model_sha256"]
)
def test_matched_arms_still_need_the_trainer_values(case: Path, key: str, value: object) -> None:
    def edit(raw: Row) -> None:
        for arm in raw["arms"].values():
            if key in arm:
                arm[key] = value

    edit_json(case / "recipe.json", edit)
    assert codes(case) == {"TRAINER_MISMATCH"}


def test_base_arm_and_trainer_digest(case: Path) -> None:
    edit_json(
        case / "recipe.json", lambda r: r["arms"]["A_base"].update(base_model_sha256="c" * 64)
    )
    assert codes(case) == {"ARM_MISMATCH"}
    assert json.loads((case / "lock.json").read_text())["base_model_sha256"] is None
    edit_json(case / "recipe.json", lambda r: r.update(trainer_sha256="d" * 64))
    (case / "lock.json").unlink()
    assert codes(case) == {"ARM_MISMATCH", "TRAINER_MISMATCH"}


BAD_RECIPES: list[Edit] = [
    lambda r: r["arms"].pop("D_swarmlab_verified"),
    lambda r: r["arms"].update(E_extra={}),
    lambda r: r["arms"]["B_openfrontier"].update({SEALED: 1}),
    lambda r: r["arms"]["B_openfrontier"].pop("lr"),
    lambda r: r["arms"]["B_openfrontier"].update(epochs=True),
    lambda r: r["arms"]["B_openfrontier"].update(epochs="3"),
    lambda r: r["arms"]["B_openfrontier"].update(seeds=[]),
    lambda r: r["arms"]["B_openfrontier"].update(optimizer="AdamW\n\x1b[31m" + SEALED),
    lambda r: r["arms"]["A_base"].update(lr=1),
    lambda r: r.update(kind=SEALED),
]


@pytest.mark.parametrize("edit", BAD_RECIPES)
def test_bad_recipe(case: Path, edit: Edit, capsys: pytest.CaptureFixture[str]) -> None:
    edit_json(case / "recipe.json", edit)
    assert cli.main(args(case)) == 2
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: recipe: invalid") and SEALED not in err and "\x1b" not in err
    assert not (case / "lock.json").exists()


# --- Contamination ---


def held_out_task() -> Any:
    return sweep.load_tasks(tuple(sweep.PACKS), "held_out", allow_held_out=True)[0]


@pytest.mark.parametrize("name", [B, C, D])
@pytest.mark.parametrize("role", ["system", "user"])
def test_held_out_prompt_with_a_train_id(case: Path, name: str, role: str) -> None:
    """The trainer and exporter accept this row, because only its prompt text is held out."""

    def edit(row: Row) -> None:
        texts = dict(system="Be brief.", user="Fix it.")
        texts[role] = held_out_task().prompt
        row["messages"][:1] = [dict(role=r, content=t) for r, t in texts.items()]

    edit_row(case, name, edit, export=True)
    assert codes(case) == {"CONTAMINATION_DETECTED"}
    lock = json.loads((case / "lock.json").read_text())
    # Once in the source rows and once in each of the three shards.
    assert lock["findings"]["CONTAMINATION_DETECTED"]["min_count"] == 4


def test_prompt_of_a_held_out_row_that_the_registry_does_not_list(case: Path) -> None:
    """A held-out row may word its prompt differently from the registry."""

    def edit(row: Row) -> None:
        row["messages"][0]["content"] = "Fix the ledger ticket, reworded."

    edit_row(case, g.FILES["repo"], edit)
    edit_row(case, B, edit, export=True)
    assert codes(case) == {"CONTAMINATION_DETECTED"}


def test_held_out_prompt_in_text_parts_of_a_second_turn(case: Path) -> None:
    """The trainer refuses this layout too, but the prompt must still be named."""

    def edit(row: Row) -> None:
        text = held_out_task().prompt
        parts = [dict(type="text", text=text[:9]), dict(type="text", text=text[9:])]
        row["messages"].insert(1, dict(role="user", content=parts))

    edit_row(case, D, edit, export=True)
    assert codes(case) == {"CONTAMINATION_DETECTED", "ABLATION_REFUSED"}


@pytest.mark.parametrize("mode", ["think_tags", "field"])
@pytest.mark.parametrize(
    ("name", "field"),
    [
        (B, "content"),
        (C, "content"),
        (B, "reasoning_content"),
        (C, "reasoning_content"),
        (D, "reasoning_content"),
    ],
)
def test_held_out_prompt_in_the_completion(case: Path, name: str, field: str, mode: str) -> None:
    """The student learns the completion. In think_tags mode a shard joins both fields."""
    edit_row(case, name, lambda r: r["messages"][-1].update({field: held_out_task().prompt}))
    shutil.rmtree(case / "export")
    export_gym_sft(case / "ablation", case / "export", g.SEEDS, mode)
    assert codes(case) == {"CONTAMINATION_DETECTED"}
    lock = json.loads((case / "lock.json").read_text())
    # Once in the source rows and once in each of the three shards.
    assert lock["findings"]["CONTAMINATION_DETECTED"]["min_count"] == 4


@pytest.mark.parametrize("name", [B, C])
@pytest.mark.parametrize("field", ["content", "reasoning_content"])
def test_held_out_prompt_in_text_parts_of_the_completion(case: Path, name: str, field: str) -> None:
    text = held_out_task().prompt
    parts = [dict(type="text", text=text[:9]), dict(type="text", text=text[9:])]
    edit_row(case, name, lambda r: r["messages"][-1].update({field: parts}), export=True)
    # The trainer refuses text parts, but the prompt must still be named.
    assert codes(case) == {"CONTAMINATION_DETECTED", "ABLATION_REFUSED"}
    lock = json.loads((case / "lock.json").read_text())
    assert lock["findings"]["CONTAMINATION_DETECTED"]["min_count"] == 4


@pytest.mark.parametrize(
    "change",
    [
        dict(never_train=True),
        dict(never_train=1),
        dict(split="held_out"),
        dict(metadata=dict(eval_only=True)),
    ],
)
def test_held_out_markers(case: Path, change: Row) -> None:
    edit_row(case, D, lambda r: r.update(change))
    assert codes(case) == {"CONTAMINATION_DETECTED", "ABLATION_REFUSED"}


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_held_out_task_id(case: Path, version: str) -> None:
    """The pack version is ignored, as in validate_splits."""
    task = held_out_task()
    pack = task.pack.removesuffix("v1") + version

    def edit(row: Row) -> None:
        row.update(pack_id=pack, problem_id=f"{pack}:{task.task_id}")

    edit_row(case, C, edit)
    assert "CONTAMINATION_DETECTED" in codes(case)


def test_shard_contamination_without_source_contamination(case: Path) -> None:
    path = next((case / "export").glob("arm_openfrontier*"))
    rows = d.read_rows(path)
    rows[0]["messages"][0]["content"] = held_out_task().prompt
    dump(path, rows)
    assert codes(case) == {"CONTAMINATION_DETECTED", "SHARD_MISMATCH"}


@pytest.mark.parametrize("arm", ["openfrontier", "unverified_matched"])
@pytest.mark.parametrize("field", ["content", "reasoning_content"])
@pytest.mark.parametrize("in_parts", [False, True])
def test_shard_completion_contamination_without_source_contamination(
    case: Path, arm: str, field: str, in_parts: bool
) -> None:
    path = case / "export" / f"arm_{arm}.seed-1.jsonl"
    rows = d.read_rows(path)
    text = held_out_task().prompt
    parts = [dict(type="text", text=text[:9]), dict(type="text", text=text[9:])]
    rows[0]["messages"][-1][field] = parts if in_parts else text
    dump(path, rows)
    assert codes(case) == {"CONTAMINATION_DETECTED", "SHARD_MISMATCH"}
    lock = json.loads((case / "lock.json").read_text())
    assert lock["findings"]["CONTAMINATION_DETECTED"]["first_examples"] == [
        f"{path.name}:1: held-out prompt"
    ]


def drop(split: str) -> Edit:
    return lambda r: r.update(tasks=[t for t in r["tasks"] if t["split"] != split])


def test_registry_with_wrong_prompt_digests(case: Path) -> None:
    def edit(raw: Row) -> None:
        for task in raw["tasks"]:
            task["prompt_sha256"] = "0" * 64

    edit_json(case / "registry.json", edit)
    assert codes(case) == {"REGISTRY_MISMATCH"}
    lock = json.loads((case / "lock.json").read_text())
    assert lock["findings"]["REGISTRY_MISMATCH"]["first_examples"] == [
        "80 supplied entries do not match a pack task",
        "80 pack tasks have no matching entry",
    ]
    # The real prompt is still found, although neither the registry nor a held-out row has it.
    task = held_out_task()
    edit_row(case, g.FILES["repo"], lambda r: r["messages"][0].update(content="reworded"))
    edit_row(case, B, lambda r: r["messages"][0].update(content=task.prompt), export=True)
    (case / "lock.json").unlink()
    assert codes(case) == {"REGISTRY_MISMATCH", "CONTAMINATION_DETECTED"}


@pytest.mark.parametrize("key", ["prompt_sha256", "split"])
def test_registry_with_one_wrong_entry(case: Path, key: str) -> None:
    def edit(raw: Row) -> None:
        raw["tasks"][0].update(
            dict(prompt_sha256="1" * 64)
            if key == "prompt_sha256"
            else dict(split="held_out", never_train=True)
        )

    edit_json(case / "registry.json", edit)
    assert codes(case) == {"REGISTRY_MISMATCH"}


def test_pack_tasks_come_from_the_sweep_loaders() -> None:
    packs = tuple(sweep.PACKS)
    train = sweep.load_tasks(packs)
    held = sweep.load_tasks(packs, "held_out", allow_held_out=True)
    found = {(t.problem_id, t.split, t.never_train, t.prompt_sha256) for t in cli.pack_tasks()}
    assert found == {
        (t.problem_id, t.split, t.split == "held_out", sha256_text(t.prompt)) for t in train + held
    }
    assert len(found) == 80


def test_unverifiable_packs(
    case: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError(SEALED)

    monkeypatch.setattr(cli.sweep, "load_tasks", fail)
    assert cli.main(args(case)) == 2
    assert capsys.readouterr().err == "REFUSED: task packs could not be verified\n"


def fullwidth(text: str) -> str:
    return "".join(chr(ord(c) + 0xFEE0) if c.isalpha() else c for c in text)


ALIASES: list[Callable[[Any], str]] = [
    lambda t: "turn-endpoint-v1:suffix_match",
    lambda t: f"{t.pack}:{fullwidth(t.task_id)}",
    lambda t: f"{t.pack}:{t.task_id.upper()}",
    lambda t: f" {t.pack}:{t.task_id}",
    lambda t: f"{t.pack.removesuffix('v1')}v2:{t.task_id}",
    lambda t: t.task_id,
]


@pytest.mark.parametrize("alias", ALIASES)
def test_registry_refuses_other_packs_and_spellings(
    case: Path, alias: Callable[[Any], str], capsys: pytest.CaptureFixture[str]
) -> None:
    problem = alias(held_out_task())
    entry = dict(problem_id=problem, split="train", never_train=False, prompt_sha256="0" * 64)
    edit_json(case / "registry.json", lambda r: r["tasks"].append(entry))
    assert cli.main(args(case)) == 2
    assert capsys.readouterr().err.startswith("REFUSED: held-out registry: ")


def test_unsupported_pack_row(case: Path) -> None:
    pack = "turn-endpoint-v1"
    change = dict(pack_id=pack, problem_id=f"{pack}:suffix_match")
    edit_row(case, B, lambda r: r.update(change), export=True)
    assert codes(case) == {"UNREGISTERED_TASK"}


def test_unknown_held_out_row(case: Path) -> None:
    """Both ``gym_eval.preflight`` and the recipe lock refuse unknown tasks in known packs."""
    problem = f"{held_out_task().pack}:unknown"
    edit_row(case, g.FILES["repo"], lambda r: r.update(problem_id=problem))
    assert codes(case) == {"ABLATION_REFUSED", "UNREGISTERED_TASK"}


# Each builds the ID fields of a training row from a real held-out task.
HELD_OUT_IDS: list[Callable[[Any], Row]] = [
    lambda t: dict(problem_id=t.task_id),
    lambda t: dict(task_id=t.task_id),
    lambda t: dict(problem_id=t.task_id.upper()),
    lambda t: dict(problem_id=f" {t.task_id} "),
    lambda t: dict(problem_id=fullwidth(t.task_id)),
    lambda t: dict(metadata=dict(problem_id=t.task_id)),
    lambda t: dict(pack=t.pack, task_id=t.task_id),
    lambda t: dict(pack_id=t.pack, problem_id=t.task_id),
    lambda t: dict(pack_id=t.pack.upper(), problem_id=t.task_id),
    lambda t: dict(problem_id=f"{t.pack} : {t.task_id}"),
    lambda t: dict(problem_id=f"{t.pack}:{fullwidth(t.task_id)}"),
    lambda t: dict(problem_id=f"{t.pack.removesuffix('v1')}v9:{t.task_id}"),
    # Conflicting fields: any one that names a held-out task counts.
    lambda t: dict(problem_id="cpu-perf-regression-v1:postings", task_id=t.task_id),
    lambda t: dict(problem_id=t.task_id, task_id="cpu-perf-regression-v1:postings"),
]


@pytest.mark.parametrize("ids", HELD_OUT_IDS)
def test_every_spelling_of_a_held_out_id(case: Path, ids: Callable[[Any], Row]) -> None:
    def edit(row: Row) -> None:
        for key in ("pack_id", "problem_id"):
            del row[key]
        row.update(ids(held_out_task()))

    edit_row(case, B, edit)
    assert "CONTAMINATION_DETECTED" in codes(case)


def test_bare_name_shared_by_both_splits(case: Path) -> None:
    """A bare name matches the held-out task even if a train task has the same name."""
    held = {
        t.task_id for t in sweep.load_tasks(tuple(sweep.PACKS), "held_out", allow_held_out=True)
    }
    shared = [t.task_id for t in sweep.load_tasks(tuple(sweep.PACKS)) if t.task_id in held]
    assert shared

    def edit(row: Row) -> None:
        del row["pack_id"]
        row["problem_id"] = shared[0]

    edit_row(case, B, edit)
    assert codes(case) == {"CONTAMINATION_DETECTED", "UNREGISTERED_TASK", "ABLATION_REFUSED"}
    lock = json.loads((case / "lock.json").read_text())
    assert lock["findings"]["CONTAMINATION_DETECTED"]["first_examples"] == [
        f"{B}:1: bare ID matches a held-out task, so it must name the pack"
    ]


@pytest.mark.parametrize("spelling", ["bare", "upper", "space"])
def test_train_ids_must_be_qualified_and_canonical(case: Path, spelling: str) -> None:
    """The trainer accepts all of these."""

    def edit(row: Row) -> None:
        name = "oss-ticket-pack-v1:query"
        row["pack_id"] = "oss-ticket-pack-v1"
        if spelling == "bare":
            del row["pack_id"]
            name = name.partition(":")[2]
        row["problem_id"] = dict(bare=name, upper=name.upper(), space=f" {name}")[spelling]

    edit_row(case, B, edit)
    assert codes(case) == {"UNREGISTERED_TASK"}


def test_registry_must_cover_every_task(case: Path) -> None:
    edit_json(case / "registry.json", drop("train"))
    assert codes(case) == {"REGISTRY_MISMATCH"}
    lock = json.loads((case / "lock.json").read_text())
    registry = lock["registry"]
    assert lock["findings"]["REGISTRY_MISMATCH"] == dict(
        min_count=1, first_examples=["44 pack tasks have no matching entry"]
    )
    assert registry["sha256"] == sha256_text((case / "registry.json").read_text())
    assert (registry["tasks"], registry["pack_train_tasks"]) == (36, 44)


def test_registry_must_cover_the_held_out_files(case: Path) -> None:
    task = held_out_task().problem_id

    def edit(raw: Row) -> None:
        raw["tasks"] = [t for t in raw["tasks"] if t["problem_id"] != task]

    edit_json(case / "registry.json", edit)
    assert codes(case) == {"REGISTRY_MISMATCH"}


def test_missing_registry(case: Path, capsys: pytest.CaptureFixture[str]) -> None:
    registry = case / "registry.json"
    assert cli.main(args(case)[:-2]) == 3
    edit_json(registry, drop("held_out"))
    assert cli.main(args(case)) == 3
    for text in ('{"tasks": []}', "", "\n"):
        registry.write_text(text)
        assert cli.main(args(case)) == 3
    registry.unlink()
    assert cli.main(args(case)) == 3
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 6 and all(x.startswith("MISSING_EVIDENCE: held-out reg") for x in lines)
    assert not (case / "lock.json").exists()


BAD_REGISTRIES: list[Edit] = [
    lambda r: r.pop("tasks"),
    lambda r: r["tasks"][0].update(never_train=True),
    lambda r: r["tasks"][-1].update(never_train=False),
    lambda r: r["tasks"][0].update(problem_id="bare"),
    lambda r: r["tasks"][0].update(problem_id=":" + SEALED),
    lambda r: r["tasks"][0].update(prompt_sha256=SEALED),
    lambda r: r["tasks"].append(r["tasks"][0]),
]


@pytest.mark.parametrize("edit", BAD_REGISTRIES)
def test_bad_registry(case: Path, edit: Edit, capsys: pytest.CaptureFixture[str]) -> None:
    edit_json(case / "registry.json", edit)
    assert cli.main(args(case)) == 2
    assert SEALED not in capsys.readouterr().err


# --- Rights and provenance ---


@pytest.mark.parametrize("name", [B, C, D])
@pytest.mark.parametrize(
    "change",
    [
        dict(served_model="claude-opus", provider_model="claude-opus"),
        dict(provider_model_verified=False),
        dict(rights_class="closed_frontier_quarantined"),
        dict(rights_class=None),
    ],
)
def test_rights(case: Path, name: str, change: Row) -> None:
    edit_row(case, name, lambda r: r.update(change))
    assert codes(case) == {"RIGHTS_VIOLATION", "ABLATION_REFUSED"}


@pytest.mark.parametrize("marker", sorted(lrl.QUARANTINE))
@pytest.mark.parametrize("nested", [False, True])
def test_quarantine_marker_in_any_field(case: Path, marker: str, nested: bool) -> None:
    """classify_data_rights calls these rows GREEN, so the trainer would accept them."""
    note: object = [dict(lane=f" {marker.upper()} ")] if nested else marker

    def edit(row: Row) -> None:
        row["note"] = note
        assert d.classify_data_rights(row) == "green"

    edit_row(case, B, edit)
    assert codes(case) == {"RIGHTS_VIOLATION"}


BAD_RECEIPTS: list[tuple[str, Edit]] = [
    (D, lambda r: r.pop("witness_receipt_id")),
    (D, lambda r: r.update(witness_receipt_id="")),
    (D, lambda r: r.update(witness_receipt_id="A" * 64)),
    (D, lambda r: r.update(witness_patch_sha256="0" * 64)),
    (D, lambda r: r.pop("diff")),
]


@pytest.mark.parametrize(("name", "edit"), BAD_RECEIPTS)
def test_receipt_digest(case: Path, name: str, edit: Edit) -> None:
    """The trainer and exporter accept these rows: neither reads the receipt fields."""
    edit_row(case, name, edit)
    assert codes(case) == {"PROVENANCE_VIOLATION"}


def test_answer_that_is_not_the_patch(case: Path) -> None:
    """The export is fresh and the trainer accepts the row: neither compares answer and diff."""
    edit_row(case, D, lambda r: r["messages"][-1].update(content="unrelated answer"), export=True)
    assert codes(case) == {"PROVENANCE_VIOLATION"}
    lock = json.loads((case / "lock.json").read_text())
    assert lock["findings"]["PROVENANCE_VIOLATION"]["first_examples"] == [
        f"{D}:1: final answer is not the Witness patch"
    ]


@pytest.mark.parametrize("form", ["{0}", "```\n{0}```", "```patch\n{0}```\n"])
def test_other_accepted_answer_forms(case: Path, form: str) -> None:
    edit_row(
        case, D, lambda r: r["messages"][-1].update(content=form.format(r["diff"])), export=True
    )
    assert cli.main(args(case)) == 0


PATCH = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
ANSWERS = (
    PATCH,
    PATCH + "\n",
    PATCH.rstrip("\n"),
    f"```diff\n{PATCH}```",
    f"```\n{PATCH}```\n\n",
    f"```python\n{PATCH}```",
    f"Done:\n```diff\n{PATCH}```",
    f"```diff\n{PATCH}```\nDone",
    f"```diff\n{PATCH}",
    f"```diff\r\n{PATCH}```",
    "",
)


@pytest.mark.parametrize("answer", ANSWERS)
def test_answer_rule_equals_distill(answer: str) -> None:
    messages = [dict(role="user", content="q"), dict(role="assistant", content=answer)]
    row: Row = dict(
        problem_id="oss-ticket-pack-v1:query",
        attempt_id="episode-0123456789abcdef",
        diff=PATCH,
        messages=messages,
    )
    attested = d.attest_witness_receipts([row], [_receipt(row)])[0]["witness_verified"]
    assert lrl._answer_is_patch(messages, sha256_text(PATCH)) is attested


@pytest.mark.parametrize(
    ("position", "extra"),
    [
        (1, dict(role="assistant", content="an earlier answer")),
        (2, dict(role="assistant", content="a later answer")),
        (2, dict(role="user", content="late")),
    ],
)
def test_answer_must_be_the_only_final_turn(case: Path, position: int, extra: Row) -> None:
    edit_row(case, D, lambda r: r["messages"].insert(position, extra))
    assert codes(case) == {"PROVENANCE_VIOLATION", "ABLATION_REFUSED"}


@pytest.mark.parametrize(("name", "flag"), [(C, True), (C, None), (D, False), (D, 1)])
def test_witness_flag(case: Path, name: str, flag: object) -> None:
    edit_row(case, name, lambda r: r.update(witness_verified=flag))
    assert codes(case) == {"PROVENANCE_VIOLATION", "ABLATION_REFUSED"}


def test_reused_receipt(case: Path) -> None:
    rows = d.read_rows(case / "ablation" / D)
    rows[1]["witness_receipt_id"] = rows[0]["witness_receipt_id"]
    dump(case / "ablation" / D, rows)
    resign(case)
    assert codes(case) == {"PROVENANCE_VIOLATION"}


@pytest.mark.parametrize("change", [dict(messages=None), dict(messages=[1]), dict(metadata=1)])
def test_malformed_row(case: Path, change: Row) -> None:
    edit_row(case, D, lambda r: r.update(change))
    assert "PROVENANCE_VIOLATION" in codes(case)


def receipts_digest(case: Path) -> str | None:
    return json.loads((case / "lock.json").read_text())["witness_receipts_sha256"]


@pytest.mark.parametrize("nested", [False, True])
def test_receipt_digest_does_not_depend_on_other_fields(case: Path, nested: bool) -> None:
    def nest(row: Row) -> None:
        if nested:
            row["metadata"] = dict(witness_receipt_id=row.pop("witness_receipt_id"))

    edit_row(case, D, nest)
    assert cli.main(args(case)) == 0
    before = receipts_digest(case)
    (case / "lock.json").unlink()
    edit_row(case, D, lambda r: r.pop("messages"))
    assert codes(case) == {"PROVENANCE_VIOLATION", "ABLATION_REFUSED"}
    assert receipts_digest(case) == before is not None


def test_receipt_digest_is_null_if_a_row_has_none(case: Path) -> None:
    edit_row(case, D, lambda r: r.pop("witness_receipt_id"))
    assert codes(case) == {"PROVENANCE_VIOLATION"}
    assert receipts_digest(case) is None


# --- Binding shards to rows ---


def test_shard_of_other_rows(case: Path) -> None:
    """Rights come from the source rows, so a shard with other text must be refused."""
    edit_row(case, D, lambda r: r["messages"][-1].update(reasoning_content="changed later"))
    assert codes(case) == {"SHARD_MISMATCH"}


def test_swapped_and_malformed_shards(case: Path) -> None:
    one, two = (case / "export" / f"arm_swarmlab_verified.seed-{s}.jsonl" for s in (1, 2))
    data = one.read_bytes()
    one.write_bytes(two.read_bytes())
    two.write_bytes(data)
    assert codes(case) == {"SHARD_MISMATCH"}
    (case / "lock.json").unlink()
    one.write_text('{"messages":[{"role":"user"}]}\n')
    assert codes(case) == {"SHARD_MISMATCH"}


def test_lock_describes_the_supplied_shard(case: Path) -> None:
    name = "arm_swarmlab_verified.seed-1.jsonl"
    (case / "export" / name).write_bytes(b"")
    assert codes(case) == {"SHARD_MISMATCH"}
    shards = json.loads((case / "lock.json").read_text())["shards"]
    shard = shards.pop(name)
    assert (shard["sha256"], shard["rows"]) == (sha256_text(""), 0)
    assert shard["matches_source"] is False
    assert all(other["matches_source"] and other["rows"] == 320 for other in shards.values())


def test_unsigned_ablation_edit(case: Path) -> None:
    path = case / "ablation" / B
    path.write_text(path.read_text().replace("plan open", "plan 0pen", 1))
    assert codes(case) == {"ABLATION_REFUSED"}
    lock = json.loads((case / "lock.json").read_text())
    # The supplied shards are still described, but nothing is said about their source.
    assert lock["training_plan"] is None and len(lock["shards"]) == 9
    assert {shard["matches_source"] for shard in lock["shards"].values()} == {None}


@pytest.mark.parametrize("mode", [None, "other", ["field"]])
def test_invalid_reasoning_mode(case: Path, mode: object) -> None:
    edit_json(case / "export/export_manifest.json", lambda r: r.update(reasoning_mode=mode))
    assert codes(case) == {"SHARD_MISMATCH"}


def test_export_manifest_and_files(case: Path, capsys: pytest.CaptureFixture[str]) -> None:
    edit_json(case / "export/export_manifest.json", lambda r: r.update(base="edited"))
    assert codes(case) == {"SHARD_MISMATCH"}
    (case / "lock.json").unlink()
    capsys.readouterr()
    (case / "export/extra.jsonl").touch()
    assert cli.main(args(case)) == 2
    assert "unexpected files" in capsys.readouterr().err
    (case / "export/arm_openfrontier.seed-1.jsonl").unlink()
    assert cli.main(args(case)) == 3
    assert "missing" in capsys.readouterr().err


# --- Files ---

INPUTS = (
    "recipe.json",
    "registry.json",
    "ablation/manifest.json",
    f"ablation/{D}",
    "export/export_manifest.json",
    "export/arm_swarmlab_verified.seed-1.jsonl",
)
HOSTILE = {
    "duplicate": '{"a":1,"a":1}',
    "nan": '{"a":NaN}',
    "infinity": '{"a":-Infinity}',
    "float overflow": '{"a":1e999}',
    "huge int": '{"a":' + "9" * 5000 + "}",
    "long int": '{"a":1234567890123456789}',
    "nesting": '{"a":' + "[" * 100_000 + "]" * 100_000 + "}",
    "surrogate": '{"a":"\\ud800"}',
    "array": "[]",
    "truncated": '{"a":',
}


@pytest.mark.parametrize("name", INPUTS)
def test_hostile_json(case: Path, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    for text in HOSTILE.values():
        (case / name).write_text(text)
        assert cli.main(args(case)) == 2
    (case / name).write_bytes(b'{"a":"\xff"}')
    assert cli.main(args(case)) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == len(HOSTILE) + 1
    assert all(x.startswith("REFUSED: ") and str(case) not in x for x in lines)


@pytest.mark.parametrize("name", INPUTS)
def test_special_files(case: Path, name: str) -> None:
    path = case / name
    target = path.rename(case / "moved")
    path.symlink_to(target)
    assert cli.main(args(case)) == 2
    path.unlink()
    os.mkfifo(path)
    assert cli.main(args(case)) == 2
    path.unlink()
    path.mkdir()
    assert cli.main(args(case)) == 2


@pytest.mark.parametrize("name", ["ablation", "export"])
def test_linked_directories(case: Path, name: str) -> None:
    target = (case / name).rename(case / "moved")
    (case / name).symlink_to(target)
    assert cli.main(args(case)) == 2


def test_linked_parent(case: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    alias = tmp_path_factory.mktemp("alias") / "link"
    alias.symlink_to(case)
    assert cli.main(args(alias)) == 2


OPTIONS = ("--recipe", "--ablation-dir", "--export-dir", "--held-out-registry", "--out")


@pytest.mark.parametrize("option", OPTIONS)
def test_parent_traversal(case: Path, option: str, capsys: pytest.CaptureFixture[str]) -> None:
    """``link/../name`` names a file beside the target of the link, not beside the link."""
    (case / "other/child").mkdir(parents=True)
    (case / "link").symlink_to(case / "other/child")
    command = args(case)
    i = command.index(option) + 1
    command[i] = str(case / "link/.." / Path(command[i]).name)
    before = set(case.rglob("*"))
    assert cli.main(command) == 2
    assert capsys.readouterr().err.endswith(": parent traversal\n")
    assert set(case.rglob("*")) == before


def test_relative_paths(case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(case)
    assert cli.main(args(Path("."))) == 0 and (case / "lock.json").is_file()


def test_row_limit_counts_an_unterminated_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrl, "MAX_ROWS", 1)
    for one in (b"{}", b"{}\n"):
        assert lrl._parse_rows(one, "x") == [{}]
    for two in (b"{}\n{}", b"{}\n{}\n"):
        with pytest.raises(lrl.Refused, match="too many rows"):
            lrl._parse_rows(two, "x")


@pytest.mark.parametrize("extra", [["--extra"], ["stray"], []])
def test_bad_arguments(case: Path, extra: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    canary = f"\x1b[31m**{SEALED}**"
    for command in ([*args(case), *extra, canary], [canary]):
        with pytest.raises(SystemExit) as stop:
            cli.main(command)
        assert stop.value.code == 2
        assert capsys.readouterr().err == "REFUSED: invalid arguments, see --help\n"
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("usage: check_lora_recipe.py ")


def test_export_manifest_has_the_document_limit(
    case: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = case / "export/export_manifest.json"
    path.write_bytes(path.read_bytes() + b" " * lrl.MAX_DOC_BYTES)
    assert cli.main(args(case)) == 2
    assert "export_manifest.json: file too large" in capsys.readouterr().err


def test_limits(case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(lrl, "MAX_ROWS", 10)
        assert cli.main(args(case)) == 2
    with monkeypatch.context() as patch:
        patch.setattr(lrl, "MAX_JSONL_BYTES", 1000)
        assert cli.main(args(case)) == 2
    monkeypatch.setattr(lrl, "MAX_DOC_BYTES", 100)
    assert cli.main(args(case)) == 2


def test_never_overwrites(case: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    out = case / "lock.json"
    out.write_text("keep")
    assert cli.main(args(case)) == 2 and out.read_text() == "keep"
    out.unlink()
    outside = tmp_path_factory.mktemp("outside") / "target"
    out.symlink_to(outside)
    assert cli.main(args(case)) == 2 and out.is_symlink() and not outside.exists()
    assert cli.main(args(case, "missing/lock.json")) == 2
    assert not list(case.glob(".*.tmp"))


def test_failed_write_leaves_nothing(case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = set(case.iterdir())

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(SEALED)

    monkeypatch.setattr(os, "link", fail)
    assert cli.main(args(case)) == 2
    assert set(case.iterdir()) == before


@pytest.mark.parametrize("step", ["token_hex", "open", "fdopen", "fsync", "link", "unlink"])
def test_failed_write_leaks_no_descriptor(
    tmp_path: Path, step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner: Any = lrl.secrets if step == "token_hex" else os
    real = getattr(owner, step)

    def fail(*args: Any, **kwargs: Any) -> Any:
        if step == "open" and not str(args[0]).endswith(".tmp"):
            return real(*args, **kwargs)
        raise OSError(SEALED)

    before = os.listdir("/proc/self/fd")
    with monkeypatch.context() as patch:
        patch.setattr(owner, step, fail)
        with pytest.raises((lrl.Refused, lrl.PublishUncertain, OSError)):
            lrl.write_lock(tmp_path / "lock.json", dict(kind="test"))
    assert len(os.listdir("/proc/self/fd")) == len(before)
    # Only a failed unlink publishes, and only it leaves the temporary file.
    left = sorted(p.suffix for p in tmp_path.iterdir())
    assert left == ([".json", ".tmp"] if step == "unlink" else [])


def test_temporary_name_clash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def name(_: int) -> str:
        return "taken"

    monkeypatch.setattr(lrl.secrets, "token_hex", name)
    (tmp_path / ".taken.tmp").write_text("keep")
    with pytest.raises(lrl.Refused, match="could not be written"):
        lrl.write_lock(tmp_path / "lock.json", dict(kind="test"))
    assert [p.read_text() for p in tmp_path.iterdir()] == ["keep"]


@pytest.mark.parametrize("step", ["unlink", "fsync", "close"])
def test_failure_after_publishing(
    case: Path, step: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fail the first ``step`` that runs once the lock is in place."""
    real = getattr(os, step)

    def fail(target: Any, **kwargs: Any) -> None:
        published = (case / "lock.json").exists()
        if step == "close" or not published:
            real(target, **kwargs)
        if published:
            raise FileExistsError(SEALED)  # Must not be reported as an existing output.

    with monkeypatch.context() as patch:
        patch.setattr(os, step, fail)
        assert cli.main(args(case)) == 4
    assert capsys.readouterr().err == "UNCERTAIN: lock written, but not confirmed durable\n"
    assert json.loads((case / "lock.json").read_text())["verdict"] == "READY_FOR_GPU_GO"


def test_real_command(case: Path) -> None:
    command = [sys.executable, "-B", "scripts/check_lora_recipe.py"]

    def run(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*command, *extra], cwd=ROOT, capture_output=True, text=True)

    ready = run(*args(case))
    assert ready.returncode == 0 and json.loads(ready.stdout)["verdict"] == "READY_FOR_GPU_GO"
    assert run(*args(case)).returncode == 2
    assert run(*args(case)[:-2]).returncode == 3
    assert run().returncode == 2
    edit_row(case, D, lambda r: r.update(never_train=True))
    assert run(*args(case, "other.json")).returncode == 1


def test_gym_chat_digest(case: Path) -> None:
    edit_json(case / "recipe.json", lambda r: r.update(gym_chat_sha256="e" * 64))
    assert codes(case) == {"TRAINER_MISMATCH"}


def test_missing_gym_chat(case: Path, capsys: pytest.CaptureFixture[str]) -> None:
    edit_json(case / "recipe.json", lambda r: r.pop("gym_chat_sha256"))
    assert cli.main(args(case)) == 2
    assert "gym_chat_sha256" in capsys.readouterr().err
    assert not (case / "lock.json").exists()


def test_digest_of_imported_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.rlvr import gym_chat

    source = tmp_path / "different.py"
    source.write_text("# different checkout\n")
    monkeypatch.setattr(gym_chat, "__file__", str(source))
    assert cli.trainer().gym_chat_sha256 == sha256_text(source.read_text())
