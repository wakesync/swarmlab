import json
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import pytest

from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_eval as g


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
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    events: list[g.Row] = []
    for name in ("openfrontier", "unverified", "sft_train", "held_out_repo", "held_out_harness"):
        held = name.startswith("held")
        rows: list[g.Row] = []
        for i in range(4 if held else 320):
            key = f"{name}-{i}"
            if held:
                family = key
            elif family_fn and name in family_fn:
                family = family_fn[name](i)
            else:
                family = f"train-{i // 20}"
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
