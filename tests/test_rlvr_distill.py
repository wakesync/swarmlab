import json
import subprocess
import sys
from pathlib import Path

import pytest

from swarmlab.rlvr import distill as d


def example(name: str) -> d.Row:
    tool_calls: list[dict[str, object]] = [{"name": "read"}]
    messages: list[dict[str, object]] = [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "answer",
            "tool_calls": tool_calls,
        }
    ]
    return {
        "rights_class": "open_weight_oss",
        "served_model": "qwen",
        "provider_model": "qwen",
        "provider_model_verified": True,
        "repo_id": name,
        "harness_id": name,
        "root_attempt_id": name,
        "problem_family": name,
        "problem_id": name,
        "witness_verified": name != "unverified",
        "witness_passed": name != "unverified",
        "token_count": 32,
        "messages": messages,
    }


def test_rights() -> None:
    row = example("train")
    assert d.classify_data_rights(row) == "green"
    assert (
        d.classify_data_rights(
            dict(row, served_model="gpt-oss-120b", provider_model="openai/gpt-oss-120b")
        )
        == "green"
    )
    assert d.classify_data_rights(dict(row, provider_model="claude-sonnet")) == "red"
    assert d.classify_data_rights(dict(row, metadata={"model_id": "gpt-4o"})) == "red"
    assert d.classify_data_rights(dict(row, provider_model="unknown")) == "amber"
    assert d.classify_data_rights(dict(row, provider_model_verified=False)) == "amber"
    for key in ("served_model", "provider_model", "provider_model_verified", "rights_class"):
        incomplete = row.copy()
        del incomplete[key]
        assert d.classify_data_rights(incomplete) == "amber"


@pytest.mark.parametrize("key", ["repo_id", "harness_id", "root_attempt_id", "problem_family"])
def test_leakage(key: str) -> None:
    train, repo, harness = map(example, ["train", "repo", "harness"])
    d.validate_splits([train], [repo], [harness])
    target = harness if key == "harness_id" else repo
    target[key] = " TRAIN "
    with pytest.raises(ValueError, match=f"{key} leakage"):
        d.validate_splits([train], [repo], [harness])
    del target[key]
    with pytest.raises(ValueError, match=f"missing {key}"):
        d.validate_splits([train], [repo], [harness])


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    source = tmp_path / "input"
    source.mkdir()
    for name in ("sft_train", "unverified", "openfrontier", "held_out_repo", "held_out_harness"):
        (source / f"{name}.jsonl").write_text(json.dumps(example(name)) + "\n")
    return source


def test_manifest(corpus: Path, tmp_path: Path) -> None:
    first = d.build_ablation(corpus, tmp_path / "a", "qwen", 7)
    assert first == d.build_ablation(corpus, tmp_path / "b", "qwen", 7)
    assert first["training_budget"] == 32
    assert {p.stem: len(d.read_rows(p)) for p in (tmp_path / "a").glob("arm_*.jsonl")} == dict(
        arm_base=0, arm_openfrontier=1, arm_swarmlab_verified=1, arm_unverified_matched=1
    )
    path = corpus / "unverified.jsonl"
    path.write_text(json.dumps(dict(example("unverified"), token_count=33)))
    with pytest.raises(ValueError, match="unmatched"):
        d.build_ablation(corpus, tmp_path / "bad", "qwen")


def test_secret_guard(corpus: Path, tmp_path: Path) -> None:
    row = example("sft_train")
    row["messages"][0]["content"] = "sk" + "-" + "x" * 32
    (corpus / "sft_train.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="secret"):
        d.build_ablation(corpus, tmp_path / "blocked", "qwen")
    assert not (tmp_path / "blocked").exists()


def test_features() -> None:
    row = example("train")
    row.update(diff="--- a/file\n+++ b/file\n-old\n+new", local_screen_passed=False)
    assert d.triage_example(row) == dict(
        label=1,
        features=dict(
            diff_lines=2,
            files_touched=1,
            has_reasoning=True,
            reasoning_chars=4,
            tool_calls=1,
            local_screen_passed=False,
            problem_id="train",
            turns=1,
        ),
    )


def test_sampling() -> None:
    selected = [d.should_audit_discard(str(i), 0.25, 7) for i in range(10000)]
    assert selected == [d.should_audit_discard(str(i), 0.25, 7) for i in range(10000)]
    assert 2300 < sum(selected) < 2700
    rows: list[d.Row] = [dict(candidate_id=str(i), discarded=True) for i in range(10000)]
    for row, audit in zip(rows, selected, strict=True):
        if audit:
            row.update(witness_passed=True, pin_seconds=2)
    report = d.evaluate_triage(rows, 0.25, 7, total_positives=10000)
    assert report["fnr_method"] == "ht"
    assert report["fnr"] == 4 * sum(selected) / 10000
    assert report["pin_seconds_saved"] == 6 * sum(selected)
    assert d.evaluate_triage(rows, 0.25, 7)["fnr"] == 1


@pytest.mark.parametrize(
    ("command", "filename", "key", "expected"),
    [
        ("audit-corpus", "audit.json", "assistant_turns", 5),
        ("build-ablation", "manifest.json", "training_budget", 32),
        ("build-triage-dataset", "triage.json", "positives", 4),
    ],
)
def test_cli(
    corpus: Path, tmp_path: Path, command: str, filename: str, key: str, expected: int
) -> None:
    out = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "scripts/run_distill_ablation.py"
    args = [sys.executable, "-B", str(script), command, str(corpus), "--out", str(out)]
    if command == "build-ablation":
        args.extend(["--student", "qwen"])
    report = json.loads(subprocess.check_output(args, text=True))
    assert report == json.loads((out / filename).read_text())
    assert report[key] == expected
