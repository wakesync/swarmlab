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
            "content": name,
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
        "problem_family": "matched"
        if name in ("sft_train", "openfrontier", "unverified")
        else name,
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


@pytest.mark.parametrize(
    "model",
    [
        "gpt6",
        "gpt3.5-turbo",
        "chatgpt",
        "o6",
        "neon",
        "agy/neon",
        "davinci-002",
        "mistral-large-latest",
        "command-r-plus",
        "amazon.nova-pro",
        "claude-3",
        "qwen-claude",
        "qwen-max",
        "qwen3-max",
        "qwen-turbo",
        "qwen3.6-plus",
        "qwen3.7-max",
        "deepseek-pro-closed",
        "google/gemini-pro",
        "openai/gpt-6",
    ],
)
def test_closed(model: str, tmp_path: Path) -> None:
    assert (
        d.classify_data_rights(dict(example("x"), served_model=model, provider_model=model))
        == "red"
    )
    with pytest.raises(ValueError, match="student"):
        d.build_ablation(tmp_path, tmp_path, model)


@pytest.mark.parametrize(
    "model", ["gpt-oss-120b", "openai/gpt-oss-120b", "qwen3.6", "deepseek-r1", "llama-4-maverick"]
)
def test_open(model: str) -> None:
    assert (
        d.classify_data_rights(dict(example("x"), served_model=model, provider_model=model))
        == "green"
    )


def test_provenance() -> None:
    row = example("x")
    for key in (
        "provenance",
        "provider",
        "teacher_model",
        "teacher",
        "model",
        "source_model",
        "base_model",
        "model_id",
    ):
        assert d.classify_data_rights({**row, key: "neon"}) == "red"
        assert d.classify_data_rights(dict(row, metadata={key: "claude"})) == "red"
    assert (
        d.classify_data_rights(dict(row, served_model="qwen4", provider_model="llama-4")) == "amber"
    )
    assert (
        d.classify_data_rights(dict(row, served_model="other", provider_model="other")) == "amber"
    )
    assert (
        d.classify_data_rights(
            dict(row, served_model="vllm/Qwen4@abc", provider_model="local/qwen4:tag")
        )
        == "green"
    )


def test_bridge(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    events = tmp_path / "events.jsonl"
    rows: list[d.Row] = []
    for i, model in enumerate(("qwen4", "qwen4", "claude")):
        meta = dict(
            attempt_id=str(i),
            model_id=model,
            served_model=model,
            provider_model=model,
            rights_class="open_weight_oss",
        )
        rows.append(dict(messages=example(str(i))["messages"], metadata=meta))
    (source / "sft_train.jsonl").write_text("\n".join(map(json.dumps, rows)))
    events.write_text("\n".join(json.dumps(r["metadata"]) for r in rows[::2]))

    def run(command: str, src: Path, out: str, *args: str) -> d.Row:
        script = Path(__file__).resolve().parents[1] / "scripts/run_distill_ablation.py"
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(script),
                    command,
                    str(src),
                    "--out",
                    str(tmp_path / out),
                    *args,
                ],
                text=True,
            )
        )

    assert run("audit-corpus", source, "before")["counts"] == dict(amber=2, green=0, red=1)
    run("enrich-provenance", source, "enriched", "--events", str(events))
    assert run("audit-corpus", tmp_path / "enriched", "after")["counts"] == dict(
        amber=1, green=1, red=1
    )
    for key in ("attempt_id", "served_model", "provider_model", "rights_class"):
        event = {**rows[0]["metadata"], key: "other"}
        assert (
            d.classify_data_rights(d.enrich_provenance_from_router_events(rows, [event])[0])
            == "amber"
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("repo_id", "Org/Repo.git"),
        ("repo_id", "https://github.com/ORG/repo.git/"),
        ("parent_attempt_id", "attempt"),
        ("split_key", "split"),
        ("attempt_id", "attempt"),
        ("record_id", "record"),
        ("problem_id", "train"),
        ("messages", example("train")["messages"]),
    ],
)
def test_split_ids(key: str, value: object) -> None:
    train = dict(
        example("train"),
        repo_id="org/repo",
        attempt_id="attempt",
        record_id="record",
        split_key="split",
    )
    repo = {**example("repo"), key: value}
    with pytest.raises(ValueError, match="leakage"):
        d.validate_splits([train], [repo], [])


def test_fnr() -> None:
    kept: d.Row = dict(candidate_id="kept", discarded=False, witness_passed=True)

    def discard(selected: bool) -> d.Row:
        cid = next(
            str(i) for i in range(100) if d.should_audit_discard(str(i), 0.25, 7) == selected
        )
        return dict(candidate_id=cid, discarded=True)

    report = d.evaluate_triage([kept, discard(False)], 0.25, 7, total_positives=1)
    assert all(report[k] is None for k in ("fnr", "ht_fnr", "ratio_fnr"))
    audited = dict(discard(True), witness_passed=True, pin_seconds=1)
    for n in (-1, True, 1):
        with pytest.raises(ValueError, match="total_positives"):
            d.evaluate_triage([kept, audited], 0.25, 7, total_positives=n)
    assert d.evaluate_triage([audited], 0.25, 7, total_positives=1)["fnr"] == 4


def test_patches() -> None:
    row = example("x")
    for key in ("patch_diff", "diff"):
        for extra in ({key: "+line"}, {"metadata": {key: "+line"}}):
            assert d.triage_example({**row, **extra})["features"]["diff_lines"] == 1
        with pytest.raises(ValueError):
            d.triage_example({**row, key: 42})
    for meta in (None, ["bad"]):
        with pytest.raises(ValueError):
            d.classify_data_rights(dict(row, metadata=meta))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("messages", example("openfrontier")["messages"]),
        ("problem_family", "other"),
        ("token_count", True),
        ("token_count", 0),
    ],
)
def test_invalid_arm(corpus: Path, tmp_path: Path, key: str, value: object) -> None:
    (corpus / "sft_train.jsonl").write_text(json.dumps({**example("sft_train"), key: value}))
    with pytest.raises(ValueError):
        d.build_ablation(corpus, tmp_path / "out", "qwen")


@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen3-32B",
        "meta-llama/Llama-4-Maverick",
        "deepseek-ai/DeepSeek-R1",
        "google/gemma-3-27b",
    ],
)
def test_org(model: str) -> None:
    assert (
        d.classify_data_rights(
            dict(example("x"), served_model=model, provider_model=model.split("/")[1])
        )
        == "green"
    )


@pytest.mark.parametrize(
    "model", ["qwen3-unknown", "qwen3.7", "mistral-7b-mystery", "deepseek-r1-custom"]
)
def test_unknown_checkpoint(model: str, tmp_path: Path) -> None:
    assert (
        d.classify_data_rights(dict(example("x"), served_model=model, provider_model=model))
        == "amber"
    )
    with pytest.raises(ValueError, match="student"):
        d.build_ablation(tmp_path, tmp_path, model)


def test_message_model() -> None:
    row = example("x")
    row["messages"][0]["model"] = "claude"
    assert d.classify_data_rights(row) == "red"


@pytest.mark.parametrize(
    "repo",
    [
        "git@github.com:o/r.git",
        "ssh://git@github.com/o/r.git",
        "http://www.github.com/o/r",
        "https://github.com/o/r.git",
        "github.com/o/r",
    ],
)
def test_repo_alias(repo: str) -> None:
    with pytest.raises(ValueError, match="repo_id leakage"):
        d.validate_splits(
            [example("o/r")], [dict(example("repo"), repo_id=repo)], [example("harness")]
        )


@pytest.mark.parametrize(
    ("left", "right"),
    [("openfrontier", "sft_train"), ("openfrontier", "unverified"), ("sft_train", "unverified")],
)
def test_arm_overlap(corpus: Path, tmp_path: Path, left: str, right: str) -> None:
    row = dict(example(right), messages=example(left)["messages"])
    (corpus / f"{right}.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="overlapping arm content"):
        d.build_ablation(corpus, tmp_path / "out", "qwen")
