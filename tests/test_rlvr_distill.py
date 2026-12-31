import json
import subprocess
import sys
from pathlib import Path

import pytest

from swarmlab.contracts.hashing import compute_receipt_id, sha256_text
from swarmlab.contracts.models import Attempt, EvidenceLevel, ProblemSpec, VerificationReceipt
from swarmlab.contracts.open_weight import open_identity
from swarmlab.harness import live_agent
from swarmlab.rlvr import distill as d
from witness_signing import REJECT_CMD, seal, sign_receipt


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        *(
            (name, True)
            for name in (
                "Qwen/Qwen3-235B-A22B-Instruct-2507",
                "Qwen/Qwen2.5-7B-Instruct",
                "qwen/qwen3-coder:free",
                "qwen/qwen4-35b:Q4_K_M",
                "deepseek/deepseek-chat-v3.1",
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
                "deepseek/deepseek-v4.1-flash",
                "zai-org/GLM-5.3-FP8",
                "THUDM/glm-4-9b-chat",
                "z-ai/glm-5",
                "openai/gpt-oss-120b",
                "meta-llama/Llama-3.3-70B-Instruct",
                "moonshotai/Kimi-K2-Instruct",
            )
        ),
        *(
            (name, False)
            for name in (
                "claude-qwen3",
                "opus-5",
                "sonnet-5",
                "haiku-5",
                "fable-5",
                "gpt-4o",
                "gpt-5",
                "gpt-6-llama",
                "o1",
                "o3-mini",
                "o4",
                "gemini-4",
                "grok-4",
                "openai/gpt-6-qwen",
                "openai/gpt-6-astra-qwen",
                "mystery-custom-model",
                "evil/qwen3-235b",
                "vendor/model:free",
                "oss/model",
                "qwen/llama-4",
                "qwen3:claude",
                "qwen3-mystery:free",
                "glm-5:unknown",
                "",
                " ",
                " qwen3",
                "qwen3\n",
                "qwen3\x00",
                "qwen\t3",
            )
        ),
    ],
)
def test_live_and_distill_open_checkpoint_parity(model: str, expected: bool) -> None:
    for other in (model, "llama-3"):
        turn = dict(rights_class="open_weight_oss", served_model=model, provider_model=other)
        row = dict(turn, provider_model_verified=True)
        green = d.classify_data_rights(row) == d.DataRightsLane.GREEN
        assert live_agent._is_verified_open_turn(turn) == green == (expected and other == model)


@pytest.mark.parametrize(
    "model", ["google/gemma-3-27b-it", "qwen/qwen3-max", "mistral-large", "agy/neon", "gpt6"]
)
def test_router_fields_shared_policy(model: str) -> None:
    turn = dict(rights_class="open_weight_oss", served_model=model, provider_model=model)
    fields = live_agent._router_fields(turn, [], [])
    if model == "google/gemma-3-27b-it":
        assert fields == turn
        assert live_agent._is_verified_open_turn(fields)
    else:
        assert fields["rights_class"] == "closed_frontier_quarantined"


@pytest.mark.parametrize(
    "model",
    [
        "together/zai-org/glm-5:unknown",
        "fireworks/qwen/qwen3:custom-unverified",
        "together/qwen3-235b:mystery",
    ],
)
def test_cloud_rejects_opaque_tags(model: str) -> None:
    assert open_identity(model) is None


@pytest.mark.parametrize(
    ("served", "provider"),
    [
        ("ollama/qwen3:8b", "ollama/qwen3:235b"),
        ("ollama/llama-3.3:70b", "ollama/llama-3.3:8b"),
        ("local/qwen3:8b", "local/qwen3:235b"),
        ("local/qwen3:custom-finetune", "qwen/qwen3"),
    ],
)
def test_local_checkpoint_mismatch(served: str, provider: str) -> None:
    assert open_identity(served) != open_identity(provider)
    turn = dict(rights_class="open_weight_oss", served_model=served, provider_model=provider)
    assert not live_agent._is_verified_open_turn(turn)
    assert (
        d.classify_data_rights(dict(turn, provider_model_verified=True)) != d.DataRightsLane.GREEN
    )


def test_live_and_distill_ignore_only_routing_and_quantization_labels() -> None:
    turn = dict(
        rights_class="open_weight_oss",
        served_model="glm-5.3",
        provider_model="zai-org/GLM-5.3-FP8:free",
    )
    assert live_agent._is_verified_open_turn(turn)
    assert (
        d.classify_data_rights(dict(turn, provider_model_verified=True)) == d.DataRightsLane.GREEN
    )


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
        "attempt_id": name,
        "episode_id": name,
        "request_id": f"swr-{name}",
        "witness_verified": name != "unverified",
        "witness_passed": name != "unverified",
        "token_count": 32,
        "messages": messages,
    }


def router_event(row: d.Row, request: str, **extra: object) -> d.Row:
    keys = ("served_model", "provider_model", "rights_class", "attempt_id", "episode_id")
    return {
        "http": 200,
        "request_id": request,
        "provider_model_verified": True,
        **{k: row[k] for k in keys},
        **extra,
    }


def write_events(path: Path, rows: list[d.Row]) -> Path:
    path.write_text("\n".join(json.dumps(router_event(r, r["request_id"])) for r in rows))
    return path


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
    names = ("sft_train", "unverified", "openfrontier", "held_out_repo", "held_out_harness")
    for name in names:
        (source / f"{name}.jsonl").write_text(json.dumps(example(name)) + "\n")
    write_events(tmp_path / "events.jsonl", [example(name) for name in names])
    return source


def test_manifest(corpus: Path, tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    first = d.build_ablation(corpus, events, tmp_path / "a", "qwen", 7)
    assert first == d.build_ablation(corpus, events, tmp_path / "b", "qwen", 7)
    assert first["training_budget"] == 32
    assert {p.stem: len(d.read_rows(p)) for p in (tmp_path / "a").glob("arm_*.jsonl")} == dict(
        arm_base=0, arm_openfrontier=1, arm_swarmlab_verified=1, arm_unverified_matched=1
    )
    path = corpus / "unverified.jsonl"
    path.write_text(json.dumps(dict(example("unverified"), token_count=33)))
    with pytest.raises(ValueError, match="unmatched"):
        d.build_ablation(corpus, events, tmp_path / "bad", "qwen")


def test_secret_guard(corpus: Path, tmp_path: Path) -> None:
    row = example("sft_train")
    row["messages"][0]["content"] = "sk" + "-" + "x" * 32
    (corpus / "sft_train.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="secret"):
        d.build_ablation(corpus, tmp_path / "events.jsonl", tmp_path / "blocked", "qwen")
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
        args.extend(["--student", "qwen", "--events", str(tmp_path / "events.jsonl")])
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
        d.build_ablation(tmp_path, tmp_path, tmp_path, model)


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
        == "amber"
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
            http=200,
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
        d.build_ablation(corpus, tmp_path / "events.jsonl", tmp_path / "out", "qwen")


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
        d.build_ablation(tmp_path, tmp_path, tmp_path, model)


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
        d.build_ablation(corpus, tmp_path / "events.jsonl", tmp_path / "out", "qwen")


CPU_LEDGER = "cpu-perf-regression-v1:ledger"
TICKET_LEDGER = "oss-ticket-pack-v1:ledger"


def pack_row(name: str, problem: str, **extra: object) -> d.Row:
    """One sweep-shaped row: pack-prefixed IDs and no attestation yet."""
    pack, _, task = problem.partition(":")
    row = example(name)
    del row["provider_model_verified"]
    row.update(
        pack_id=pack,
        task_id=task,
        problem_id=problem,
        problem_family=problem,
        repo_id=problem,
        attempt_id=name,
        episode_id=name,
        request_id=f"swr-{name}",
        request_ids=[f"swr-{name}"],
    )
    row["messages"][0]["reasoning_content"] = f"reasoning of {name}"
    return {**row, **extra}


def pack_corpus() -> dict[str, d.Row]:
    return {
        "sft_train": pack_row("sft_train", CPU_LEDGER, harness_id="sweep"),
        "openfrontier": pack_row("openfrontier", CPU_LEDGER, harness_id="sweep"),
        "unverified": pack_row("unverified", CPU_LEDGER, harness_id="sweep"),
        "held_out_repo": pack_row("held_out_repo", TICKET_LEDGER),
        "held_out_harness": pack_row("held_out_harness", "oss-ticket-pack-v1:window"),
    }


@pytest.mark.parametrize("arm", ["sft_train", "openfrontier", "unverified"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("field", "value"), [("never_train", True), ("eval_only", 0), ("split", " Held_OUT ")]
)
def test_held_out_row_never_enters_a_training_arm(
    tmp_path: Path, arm: str, nested: bool, field: str, value: object
) -> None:
    rows = pack_corpus()
    mark = {field: value}
    rows[arm].update(dict(metadata=mark) if nested else mark)
    events = write_events(tmp_path / "events", list(rows.values()))
    source = write_corpus(tmp_path / "in", attested(rows))
    with pytest.raises(d.AblationInputError) as error:
        d.build_ablation(source, events, tmp_path / "out", "qwen")
    assert [(p["file"], p["field"]) for p in error.value.problems] == [(f"{arm}.jsonl", field)]
    assert not (tmp_path / "out").exists()


def write_corpus(path: Path, rows: dict[str, d.Row]) -> Path:
    path.mkdir()
    for name, row in rows.items():
        (path / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    return path


def attested(rows: dict[str, d.Row]) -> dict[str, d.Row]:
    events = [router_event(r, r["request_id"]) for r in rows.values()]
    enriched = d.enrich_provenance_from_router_events([*rows.values()], events)
    return dict(zip(rows, enriched, strict=True))


def build(path: Path, rows: dict[str, d.Row]) -> d.Row:
    """Build from ``rows`` against the events of the unmodified pack corpus."""
    path.mkdir(exist_ok=True)
    events = write_events(path / "events.jsonl", [*pack_corpus().values()])
    return d.build_ablation(write_corpus(path / "in", rows), events, path / "out", "qwen")


def refused(path: Path, rows: dict[str, d.Row]) -> set[tuple[str, str, str]]:
    with pytest.raises(d.AblationInputError) as error:
        build(path, rows)
    assert not (path / "out").exists()
    return {
        (p["file"].removesuffix(".jsonl"), p["field"], p["reason"]) for p in error.value.problems
    }


def test_router_events_to_ablation(tmp_path: Path) -> None:
    rows = pack_corpus()
    source = write_corpus(tmp_path / "raw", rows)
    events = write_events(tmp_path / "events.jsonl", [*rows.values()])
    with pytest.raises(d.AblationInputError) as error:
        d.build_ablation(source, events, tmp_path / "early", "qwen")
    assert {(p["file"], p["field"]) for p in error.value.problems} == {
        (f"{name}.jsonl", "provider_model_verified") for name in rows
    }
    report = d.enrich_corpus(source, events, tmp_path / "enriched")
    assert (report["attested"], report["unattested"], report["attestation_gaps"]) == (5, 0, {})
    audit = d.filter_distillation_corpus(tmp_path / "enriched", tmp_path / "audited")
    assert audit["counts"] == dict(green=5, amber=0, red=0)
    manifest = d.build_ablation(tmp_path / "audited", events, tmp_path / "built", "qwen")
    assert manifest["training_budget"] == 32
    trained = d.read_rows(tmp_path / "built/arm_swarmlab_verified.jsonl")
    held_out = d.read_rows(tmp_path / "built/held_out_repo.jsonl")
    assert [r["problem_id"] for r in trained + held_out] == [CPU_LEDGER, TICKET_LEDGER]


@pytest.mark.parametrize("value", [None, False, "true", 1])
def test_witness_attestation_is_strict(tmp_path: Path, value: object) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/run_distill_ablation.py"
    rows = attested(pack_corpus())
    rows["sft_train"]["witness_verified"] = value
    del rows["sft_train"]["harness_id"]
    source = write_corpus(tmp_path / "in", rows)
    out = tmp_path / "out"
    events = write_events(tmp_path / "events.jsonl", [*pack_corpus().values()])
    args = [sys.executable, "-B", str(script), "build-ablation", str(source)]
    args += ["--events", str(events)]
    run = subprocess.run(
        [*args, "--student", "qwen", "--out", str(out)], capture_output=True, text=True
    )
    assert run.returncode == 2 and not out.exists()
    problems = json.loads(run.stderr)["problems"]
    assert [(p["file"], p["row"], p["field"]) for p in problems] == [
        ("sft_train.jsonl", 1, "harness_id"),
        ("sft_train.jsonl", 1, "witness_verified"),
    ]


@pytest.mark.parametrize(
    ("event", "gap"),
    [
        (dict(http=502), "no router event"),
        (dict(http=None), "router event without HTTP status"),
        (dict(http="200"), "router event without HTTP status"),
        (dict(http=True), "router event without HTTP status"),
        (dict(attempt_id=None, episode_id=None), "router event without attempt_id or episode_id"),
        (dict(request_id="swr-other", attempt_id="z", episode_id="z"), "no router event"),
        (dict(request_id="swr-other"), "request without router event"),
        (dict(attempt_id="other"), "contradictory attempt_id"),
        (dict(provider_model_verified=False), "router could not verify provider_model"),
        (dict(served_model="qwen4"), "mismatched served_model"),
        (dict(served_model="claude"), "closed frontier event"),
    ],
)
def test_attestation_gaps(tmp_path: Path, event: d.Row, gap: str) -> None:
    row = pack_row("x", CPU_LEDGER)
    source = write_corpus(tmp_path / "raw", {"x": row})
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps({**router_event(row, "swr-x"), **event}))
    report = d.enrich_corpus(source, events, tmp_path / "out")
    assert report["attested"] == 0 and gap in report["attestation_gaps"]
    enriched = d.read_rows(tmp_path / "out/x.jsonl")[0]
    assert d.classify_data_rights(enriched) != "green"


def test_every_turn_needs_an_event() -> None:
    row = pack_row("x", CPU_LEDGER, request_id="r2", request_ids=["r1", "r2"])
    row["messages"] = row["messages"] * 2
    events = [router_event(row, r) for r in ("r1", "r2")]

    def lane(candidate: d.Row, trusted: list[d.Row]) -> str:
        return d.classify_data_rights(
            d.enrich_provenance_from_router_events([candidate], trusted)[0]
        )

    # A reply lost to a client timeout leaves an extra event for the same attempt.
    assert lane(row, [*events, router_event(row, "lost")]) == "green"
    assert lane(row, [*events, router_event(row, "lost", served_model="claude")]) == "amber"
    assert lane(row, events[:1]) == "amber"
    assert lane(dict(row, request_ids=["r2"]), events) == "amber"
    malformed: list[object] = [[], ["r1", "r1"], ["r1"], "r2", [None, "r2"]]
    for bad in malformed:
        assert lane(dict(row, request_ids=bad), events) == "amber"


@pytest.mark.parametrize(
    ("train", "held_out", "leaks"),
    [
        (CPU_LEDGER, TICKET_LEDGER, False),
        (CPU_LEDGER, " CPU-perf-regression-v1:Ledger ", True),
        (CPU_LEDGER, "cpu-perf-regression-v2:ledger", True),
        (CPU_LEDGER, "ledger", True),
        ("ledger", TICKET_LEDGER, True),
        (CPU_LEDGER, "cpu-perf-regression-v1:rolling", False),
    ],
)
def test_pack_scoped_leakage(train: str, held_out: str, leaks: bool) -> None:
    left = dict(example("train"), problem_id=train)
    right = dict(example("repo"), problem_id=held_out)
    for a, b in ((left, right), (right, left)):
        if leaks:
            with pytest.raises(ValueError, match="problem_id leakage"):
                d.validate_splits([a], [b], [])
        else:
            d.validate_splits([a], [b], [])


@pytest.mark.parametrize(
    "key", ["problem_family", "repo_id", "root_attempt_id", "episode_id", "request_ids"]
)
def test_pack_prefix_does_not_hide_other_leaks(key: str) -> None:
    train, held_out = pack_row("a", CPU_LEDGER), pack_row("b", TICKET_LEDGER)
    d.validate_splits([train], [held_out], [])
    held_out.update({"request_id": None, key: train[key]})
    with pytest.raises(ValueError, match="leakage"):
        d.validate_splits([train], [held_out], [])


def test_canonical_problem_id() -> None:
    assert d.canonical_problem_id(dict(pack="P-v1", task_id="Ledger")) == "p-v1:ledger"
    assert d.canonical_problem_id(dict(problem_id="p:x", task_id="x")) == "p:x"
    assert d.canonical_problem_id(dict(task_id="ledger")) == "ledger"
    assert d.canonical_problem_id({}) is None
    bad: list[d.Row] = [
        dict(pack_id="p", problem_id="q:x"),
        dict(pack_id="p", pack="q", task_id="x"),
        dict(pack_id="p", problem_id="p:x", task_id="y"),
        dict(problem_id="other:x", task_id="ledger"),
        dict(problem_id="ledger", task_id="other:x"),
        dict(problem_id="p:x", task_id="q:x"),
        dict(problem_id="x", task_id="ledger"),
        dict(problem_id="p:"),
        dict(problem_id=":x"),
        dict(problem_id=3),
    ]
    for row in bad:
        with pytest.raises(ValueError):
            d.canonical_problem_id(row)


def build_convergent(path: Path, extra: d.Row) -> d.Row:
    """Build with one answer in two arms, applying ``extra`` to the verified row."""
    rows = attested(pack_corpus())
    messages = [{**rows["openfrontier"]["messages"][0], "reasoning_content": "another way"}]
    rows["sft_train"].update({"messages": messages, **extra})
    return build(path, rows)


def test_convergent_answers(tmp_path: Path) -> None:
    # Same answer, separately generated: kept and counted.
    assert build_convergent(tmp_path / "ok", {})["convergent_answer_rows"] == 1
    # The same reasoning after whitespace and case folding is a copy.
    copied = pack_row("openfrontier", CPU_LEDGER)["messages"]
    copied[0]["reasoning_content"] = "  Reasoning  of\nOPENFRONTIER "
    with pytest.raises(ValueError, match="overlapping arm content"):
        build_convergent(tmp_path / "copied", dict(messages=copied))
    # Without router request IDs nothing shows the two were separate generations.
    with pytest.raises(d.AblationInputError, match="request_ids: missing"):
        build_convergent(tmp_path / "anonymous", dict(request_id=None, request_ids=None))


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        (dict(root_attempt_id="openfrontier"), "overlapping arm lineage: root_attempt_id"),
        (dict(parent_attempt_id="openfrontier"), "overlapping arm lineage: parent_attempt_id"),
        (dict(episode_id="openfrontier"), "contradictory episode_id"),
        (
            dict(request_id="swr-openfrontier", request_ids=["swr-openfrontier"]),
            "request_id reused by another row",
        ),
    ],
)
def test_arm_lineage_overlap(tmp_path: Path, extra: d.Row, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        build_convergent(tmp_path / "x", extra)


def test_stripped_reasoning_is_a_copy(tmp_path: Path) -> None:
    rows = attested(pack_corpus())
    message = rows["sft_train"]["messages"][0]
    rows["unverified"]["messages"] = [
        {k: v for k, v in message.items() if k != "reasoning_content"}
    ]
    with pytest.raises(ValueError, match="overlapping arm content"):
        build(tmp_path, rows)


def test_teacher_token_counts_are_refused(tmp_path: Path) -> None:
    rows = attested(pack_corpus())
    rows["unverified"]["token_count_method"] = "teacher_usage"
    with pytest.raises(d.AblationInputError, match="token_count_method"):
        build(tmp_path, rows)


def test_build_does_not_trust_the_verified_flag(tmp_path: Path) -> None:
    build(tmp_path / "ok", attested(pack_corpus()))
    for name in pack_corpus():
        rows = attested(pack_corpus())
        rows[name].update(request_id="absent", request_ids=["absent"])
        assert rows[name]["provider_model_verified"] is True
        assert refused(tmp_path / name, rows) == {
            (name, "router_events", "request without router event")
        }
    rows = attested(pack_corpus())
    for row in rows.values():
        row.update(served_model="qwen4", provider_model="qwen4")
    assert ("held_out_repo", "router_events", "mismatched served_model") in refused(
        tmp_path / "model", rows
    )


@pytest.mark.parametrize(
    "stripped", [("attempt_id",), ("episode_id",), ("attempt_id", "episode_id")]
)
def test_stripped_lineage_cannot_hide_swapped_requests(
    tmp_path: Path, stripped: tuple[str, ...]
) -> None:
    events = [router_event(r, r["request_id"]) for r in pack_corpus().values()]
    rows = attested(pack_corpus())
    left, right = rows["sft_train"], rows["unverified"]
    for key in ("request_id", "request_ids"):
        left[key], right[key] = right[key], left[key]
    for row in (left, right):
        for key in stripped:
            del row[key]
    enriched = d.enrich_provenance_from_router_events([*rows.values()], events)
    assert [r["provider_model_verified"] for r in enriched] == [False, True, False, True, True]
    found = refused(tmp_path / "x", rows)
    for name in ("sft_train", "unverified"):
        for key in stripped:
            assert (name, "router_events", f"missing {key} recorded by router") in found


def test_requests_belong_to_one_row(tmp_path: Path) -> None:
    row = pack_row("x", CPU_LEDGER)
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(router_event(row, "swr-x")))
    # Same attempt and events, so only the reuse itself is wrong. It spans two files.
    source = write_corpus(tmp_path / "raw", {"a": row, "b": dict(row, root_attempt_id="other")})
    report = d.enrich_corpus(source, events, tmp_path / "out")
    assert (report["attested"], report["attestation_gaps"]) == (
        0,
        {"request_id reused by another row": 2},
    )


def test_prompt_edits_do_not_hide_a_copy(tmp_path: Path) -> None:
    original = pack_corpus()["openfrontier"]["messages"][0]
    user: d.Row = dict(role="user", content="extra")
    turn: d.Row = dict(role="assistant", content="extra", reasoning_content="extra")
    parts = [dict(type="text", text=original["content"])]
    copies: list[list[d.Row]] = [
        [user, original],
        [dict(role="system", content="extra"), user, original, user],
        [user, {**original, "content": f" {original['content'].upper()}\n"}],
        [user, {**original, "content": parts}],
    ]
    for i, messages in enumerate(copies):
        with pytest.raises(ValueError, match="overlapping arm content"):
            build_convergent(tmp_path / str(i), dict(messages=messages))
    # A separate generation is still kept when its prompt differs.
    other = [user, {**original, "reasoning_content": "another way"}]
    assert build_convergent(tmp_path / "ok", dict(messages=other))["convergent_answer_rows"] == 1
    # Extra assistant turns do not hide a copy either.
    for i, messages in enumerate(([turn, original], [original, turn])):
        extra = dict(messages=messages, request_ids=["swr-sft_train", "swr-second"])
        rows = attested(pack_corpus())
        rows["sft_train"].update(extra)
        path = tmp_path / f"turn{i}"
        path.mkdir()
        trusted = [router_event(r, r["request_id"]) for r in rows.values()]
        trusted.append(router_event(rows["sft_train"], "swr-second"))
        events = path / "events.jsonl"
        events.write_text("\n".join(map(json.dumps, trusted)))
        with pytest.raises(ValueError, match="overlapping arm content"):
            d.build_ablation(write_corpus(path / "in", rows), events, path / "out", "qwen")


def test_tool_only_copies_are_refused(tmp_path: Path) -> None:
    def call(name: str, number: str) -> list[d.Row]:
        calls = [dict(id=number, function=dict(name=name))]
        return [dict(role="assistant", content=None, reasoning_content="go", tool_calls=calls)]

    rows = attested(pack_corpus())
    rows["openfrontier"]["messages"] = call("read", "1")
    rows["sft_train"]["messages"] = call("write", "1")
    assert build(tmp_path / "ok", rows)["convergent_answer_rows"] == 0
    rows["sft_train"]["messages"] = call("read", "2")
    with pytest.raises(ValueError, match="overlapping arm content"):
        build(tmp_path / "copy", rows)


def test_conflicting_problem_ids_cannot_hide_a_held_out_task(tmp_path: Path) -> None:
    train = dict(example("train"), problem_id="other:x", task_id="ledger")
    held_out = dict(example("repo"), problem_id="ledger")
    with pytest.raises(ValueError, match="conflicting problem_id and task_id"):
        d.validate_splits([train], [held_out], [])
    rows = attested(pack_corpus())
    for key in ("pack_id", "task_id"):
        del rows["held_out_repo"][key]
    del rows["sft_train"]["pack_id"]
    rows["held_out_repo"]["problem_id"] = "ledger"
    rows["sft_train"].update(problem_id="other:x", task_id="ledger")
    assert refused(tmp_path / "x", rows) == {
        ("sft_train", "problem_id", "conflicting problem_id and task_id")
    }


def test_missing_http_status_is_not_success(tmp_path: Path) -> None:
    raw = pack_corpus()
    trusted = [router_event(r, r["request_id"]) for r in raw.values()]
    del trusted[0]["http"]
    enriched = d.enrich_provenance_from_router_events([*raw.values()], trusted)
    assert [r["provider_model_verified"] for r in enriched] == [False, True, True, True, True]
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(map(json.dumps, trusted)))
    source = write_corpus(tmp_path / "in", attested(raw))
    with pytest.raises(d.AblationInputError, match="router event without HTTP status"):
        d.build_ablation(source, events, tmp_path / "out", "qwen")


@pytest.mark.parametrize(
    "messages", [None, [], "text", ["text"], [{"role": "user", "content": "x"}]]
)
def test_bad_messages_do_not_hide_other_gaps(tmp_path: Path, messages: object) -> None:
    rows = attested(pack_corpus())
    row = rows["sft_train"]
    row.update(messages=messages, witness_verified=None, provider_model_verified=False)
    row.update(request_id="absent", request_ids=["absent"], token_count=0)
    del row["harness_id"]
    found = {(field, reason) for _, field, reason in refused(tmp_path / "x", rows)}
    assert {field for field, _ in found} == {
        "messages",
        "harness_id",
        "provider_model_verified",
        "reasoning_content",
        "router_events",
        "token_count",
        "witness_verified",
    }
    assert ("router_events", "request without router event") in found


EMPTY_TURNS: list[d.Row] = [
    dict(role="assistant", content="   ", reasoning_content="r"),
    dict(role="assistant", content="", reasoning_content="r"),
    dict(role="assistant", content=None, reasoning_content="r"),
    dict(role="assistant", content="", reasoning_content="r", tool_calls=[]),
    dict(role="assistant", content="", reasoning_content="r", tool_calls=[{"id": "only"}]),
    dict(
        role="assistant",
        content=None,
        reasoning_content="r",
        tool_calls=[{"function": dict[str, object]()}],
    ),
    dict(
        role="assistant",
        content=None,
        reasoning_content="r",
        tool_calls=[{"type": "function", "function": None}],
    ),
    dict(role="assistant", content=None, reasoning_content="r", tool_calls=[{"name": "   "}]),
    dict(
        role="assistant",
        content=None,
        reasoning_content="r",
        tool_calls=[{"type": "function", "function": {"name": "   "}}],
    ),
]


@pytest.mark.parametrize("turn", EMPTY_TURNS)
def test_empty_assistant_turns_are_refused(tmp_path: Path, turn: d.Row) -> None:
    for arm in ("openfrontier", "sft_train"):
        rows = attested(pack_corpus())
        rows[arm]["messages"] = [dict(turn)]
        assert refused(tmp_path / arm, rows) == {(arm, "messages", "empty assistant turn")}
    rows2 = attested(pack_corpus())
    rows2["sft_train"]["messages"] = [
        dict(role="assistant", content="ok", reasoning_content="r"),
        dict(turn),
    ]
    assert ("sft_train", "messages", "empty assistant turn") in refused(tmp_path / "multi", rows2)


ATTEMPT = "sweep-episode-0123456789"
PATCH = """--- a/query.py
+++ b/query.py
@@ -4,2 +4,2 @@
 def group(raw):
-    return parse_qs(raw)
+    return parse_qs(raw, keep_blank_values=True)
"""


def witness(**changes: object) -> d.Row:
    raw: d.Row = dict(
        receipt_id="0" * 64,
        attempt_id=ATTEMPT,
        problem_id="oss-ticket-pack-v1:query",
        patch_sha256=sha256_text(PATCH),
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
    raw.update(changes)
    raw["receipt_id"] = compute_receipt_id(VerificationReceipt.model_validate(raw))
    return raw


def test_receipt_binding(tmp_path: Path) -> None:
    row: d.Row = dict(
        pack="oss-ticket-pack-v1",
        task_id="query",
        episode_id=ATTEMPT,
        diff=PATCH,
        witness_verified=False,
    )
    receipt = witness()
    folder = tmp_path / "receipts"
    folder.mkdir()
    (folder / "r.json").write_text(json.dumps(receipt, indent=2))
    result = d.attest_witness_receipts([row], tmp_path)[0]
    assert result["witness_verified"] and result["witness_receipt_id"] == receipt["receipt_id"]
    assert result["witness_patch_sha256"] == sha256_text(PATCH) and not row["witness_verified"]
    for bad in (
        witness(verdict="fail"),
        witness(problem_id="query"),
        witness(attempt_id="x" * 20),
        witness(patch_sha256=None),
        witness(patch_sha256="0" * 64),
        witness(security_acceptance=False),
        witness(
            sandbox_kind="local_process", security_acceptance=False, allow_unsandboxed_reason="dev"
        ),
    ):
        rejected = d.attest_witness_receipts([result], [bad])[0]
        assert not rejected["witness_verified"] and "witness_receipt_id" not in rejected
    for edit in (
        dict(diff=""),
        dict(diff="different", patch_sha256=sha256_text(PATCH)),
        dict(attempt_id="other"),
        dict(patch_sha256="0" * 64),
    ):
        assert not d.attest_witness_receipts([{**result, **edit}], [receipt])[0]["witness_verified"]
    for malformed in ({}, dict(receipt, receipt_id="0" * 64), dict(receipt, patch_sha256="0" * 64)):
        with pytest.raises(ValueError):
            d.attest_witness_receipts([row], [receipt, malformed])


@pytest.mark.parametrize(
    "level", [EvidenceLevel.LIMITED, EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE]
)
def test_receipt_claim_needs_its_proof(level: EvidenceLevel) -> None:
    problem = ProblemSpec.model_validate(
        dict(
            problem_id="query",
            title="p",
            description="d",
            repo_url="test",
            base_sha="2" * 40,
            verifier=dict(direction="maximize", command=["check"], metric_key="x"),
        )
    ).model_copy(update={"problem_id": "oss-ticket-pack-v1:query"})  # Only receipts allow a colon.
    attempt = Attempt.model_validate(
        dict(
            attempt_id=ATTEMPT,
            problem_id=problem.problem_id,
            base_sha=problem.base_sha,
            contributor_id="test",
            model=dict(family="test", model_name="m"),
            hypothesis="h",
            patch_diff=PATCH,
            created_at="2026-01-01T00:00:00Z",
        )
    )
    row: d.Row = dict(problem_id=problem.problem_id, attempt_id=ATTEMPT, diff=PATCH)
    draft = VerificationReceipt.model_validate(witness(evidence_level=level))
    good = sign_receipt(draft, problem, attempt, hostile=(REJECT_CMD,))
    limited = sign_receipt(
        draft.model_copy(update={"evidence_level": EvidenceLevel.LIMITED}),
        problem,
        attempt,
        hostile=(),
    )

    def verified(receipt: VerificationReceipt) -> bool:
        return d.attest_witness_receipts([row], [receipt.model_dump(mode="json")])[0][
            "witness_verified"
        ]

    assert verified(good) and verified(limited)
    # Unsigned receipts stay as good as the store the operator trusts, up to LIMITED.
    assert verified(draft) is (level is EvidenceLevel.LIMITED)
    assert not verified(sign_receipt(draft, problem, attempt, hostile=(REJECT_CMD,), legacy=True))
    assert not verified(seal(good.model_copy(update={"signature_hex": "1" * 128})))
    if level is not EvidenceLevel.LIMITED:
        assert not verified(seal(limited.model_copy(update={"evidence_level": level})))
    # A row that names its base takes no proof from another one.
    for base, found in ((problem.base_sha, True), ("f" * 40, False)):
        for place in ({"base_sha": base}, {"metadata": {"base_sha": base}}):
            (result,) = d.attest_witness_receipts([{**row, **place}], [good])
            assert result["witness_verified"] is found
    # A blank base is no base, even if both sides agree on it.
    blank = sign_receipt(
        draft.model_copy(update={"replayed_from_base_sha": " " * 7}),
        problem,
        attempt,
        hostile=(REJECT_CMD,),
    )
    assert not verified(blank)
    for base in (" " * 7, ""):
        (result,) = d.attest_witness_receipts([{**row, "base_sha": base}], [good, blank])
        assert not result["witness_verified"]


@pytest.mark.parametrize(
    "other", ["fail", "timeout", "error", "rejected_hostile", "rejected_vacuous"]
)
def test_receipt_conflict_and_answer(other: str) -> None:
    row: d.Row = dict(
        problem_id="oss-ticket-pack-v1:query",
        attempt_id=ATTEMPT,
        diff=PATCH,
        messages=[dict(role="assistant", content=PATCH)],
    )
    records = [witness(), witness(verdict=other)]
    for order in (records, records[::-1]):
        result = d.attest_witness_receipts([row], order)[0]
        assert not result["witness_verified"]
        assert "conflicting" in result["witness_rejection_reason"]
    edited = dict(row, messages=[dict(role="assistant", content="UNRELATED TAMPERED ANSWER")])
    assert not d.attest_witness_receipts([edited], [witness()])[0]["witness_verified"]
    for key in ("messages_sha256", "trajectory_sha256"):
        bound = witness(metadata={key: d.witness_messages_sha256(row)})
        mismatched = witness(metadata={key: d.witness_messages_sha256(edited)})
        assert not d.attest_witness_receipts([edited], [mismatched])[0]["witness_verified"]
        assert d.attest_witness_receipts([row], [bound])[0]["witness_verified"]
        assert not d.attest_witness_receipts([edited], [bound])[0]["witness_verified"]
        wrong = witness(metadata={key: "0" * 64})
        assert not d.attest_witness_receipts([row], [wrong, witness()])[0]["witness_verified"]


def test_witness_cli(tmp_path: Path) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    rows = pack_corpus()
    for name in ("sft_train", "unverified", "openfrontier"):
        rows[name] = pack_row(name, "oss-ticket-pack-v1:query", harness_id="sweep")
    rows["sft_train"].update(
        attempt_id=ATTEMPT, episode_id=ATTEMPT, diff=PATCH, witness_verified=False
    )
    rows["sft_train"]["messages"][0]["content"] = PATCH
    events = write_events(tmp_path / "events", list(rows.values()))
    source = write_corpus(tmp_path / "in", attested(rows))
    emit = [
        sys.executable,
        "scripts/witness_verify_pack.py",
        str(source / "sft_train.jsonl"),
        "--out",
    ]
    dev = tmp_path / "dev"
    subprocess.run([*emit, dev, "--allow-local-dev-sandbox-reason", "trusted fixture"], check=True)
    assert d.read_rows(dev)[0]["verdict"] == "pass"
    assert d.read_rows(dev)[0]["metadata"]["messages_sha256"] == d.witness_messages_sha256(
        rows["sft_train"]
    )
    assert not d.attest_witness_receipts([rows["sft_train"]], dev)[0]["witness_verified"]

    class Worker(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert json.loads(self.rfile.read(int(self.headers["Content-Length"]))) == dict(
                problem_id="oss-ticket-pack-v1:query", attempt_id=ATTEMPT, diff=PATCH
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(witness()).encode())

    receipts = tmp_path / "trusted"
    with HTTPServer(("127.0.0.1", 0), Worker) as server:
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        subprocess.run(
            [*emit, receipts, "--worker-url", f"http://127.0.0.1:{server.server_port}"], check=True
        )
        thread.join(5)
    cli = [sys.executable, "scripts/run_distill_ablation.py"]
    checked = tmp_path / "checked"
    subprocess.run(
        [*cli, "attest-witness", source, "--receipts", receipts, "--out", checked], check=True
    )
    subprocess.run(
        [
            *cli,
            "build-ablation",
            checked,
            "--events",
            events,
            "--student",
            "qwen",
            "--receipts",
            receipts,
            "--out",
            tmp_path / "built",
        ],
        check=True,
    )
    assert d.read_rows(checked / "sft_train.jsonl")[0]["witness_verified"]
    forged = tmp_path / "forged"
    forged.write_text(json.dumps(witness(attempt_id="x" * 20)))
    for bad in (dev, forged):
        with pytest.raises(d.AblationInputError, match="witness_verified"):
            d.build_ablation(checked, events, tmp_path / "blocked", "qwen", receipts=bad)

    forged.write_text(json.dumps(dict(witness(), receipt_id="1" * 64)))
    with pytest.raises(d.AblationInputError, match="invalid Witness receipts"):
        d.build_ablation(checked, events, tmp_path / "blocked", "qwen", receipts=forged)
    events.write_text("")
    with pytest.raises(d.AblationInputError, match="router_events"):
        d.build_ablation(checked, events, tmp_path / "blocked", "qwen", receipts=receipts)


def test_ticket_guest_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    from unittest.mock import patch

    local = runpy.run_path("scripts/witness_verify_pack.py")["local"]
    monkeypatch.setitem(local.__globals__, "ROOT", tmp_path)
    adapters = tmp_path / "src/swarmlab/adapters"
    adapters.mkdir(parents=True)
    base = tmp_path / "problems/oss-ticket-pack-v1"
    base.mkdir(parents=True)
    (base / "lock.json").write_text("{}")
    (adapters / "oss_ticket_pack.py").write_text("pack")
    child = adapters / "_ticket_child.py"
    child.write_text("first")
    with patch("subprocess.run") as run:
        run.return_value.stdout = "true\n"
        run.return_value.stderr = ""
        first = local("oss-ticket-pack-v1:query", ATTEMPT, PATCH, None)
        cmd = run.call_args.args[0]
        for module in ("oss_ticket_pack.py", "_ticket_child.py"):
            i = cmd.index(str(adapters / module))
            assert cmd[i - 1 : i + 2] == [
                "--ro-bind",
                str(adapters / module),
                f"/app/src/swarmlab/adapters/{module}",
            ]
        child.write_text("second")
        second = local("oss-ticket-pack-v1:query", ATTEMPT, PATCH, None)
        assert first.environment_digest != second.environment_digest


@pytest.mark.parametrize(
    ("verdict", "improved", "expected"),
    [("pass", False, False), ("pass", True, True), ("fail", True, False)],
)
def test_cpu_guest(tmp_path: Path, verdict: str, improved: bool, expected: bool) -> None:
    import runpy

    guest = runpy.run_path("scripts/witness_verify_pack.py")["_GUEST"]
    (tmp_path / "cpu_perf_regression.py").write_text(
        "from types import SimpleNamespace\ndef materialize_task(*args): return None\ndef verify_candidate(*args, **kwargs):\n"
        + f"    return SimpleNamespace(verdict={verdict!r}, improved={improved!r})\n"
    )
    result = subprocess.run(
        [sys.executable, "-IBS", "-c", guest, str(tmp_path), "cpu"],
        input=json.dumps(["task", PATCH]),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) is expected


@pytest.mark.parametrize("pack", ["cpu", "oss"])
def test_guest_infra_error_emits_no_verdict(tmp_path: Path, pack: str) -> None:
    import runpy

    guest = runpy.run_path("scripts/witness_verify_pack.py")["_GUEST"]
    stub = (
        "from types import SimpleNamespace\n"
        "def materialize_task(*args): return None\n"
        "def verify(*args, **kwargs):\n"
        "    return SimpleNamespace(verdict='pass', improved=True, infra_error='verifier broke')\n"
        "verify_candidate = verify_ticket_patch = verify\n"
    )
    for module in ("cpu_perf_regression", "oss_ticket_pack"):
        (tmp_path / f"{module}.py").write_text(stub)
    result = subprocess.run(
        [sys.executable, "-IBS", "-c", guest, str(tmp_path), pack],
        input=json.dumps(["task", PATCH]),
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0 and result.stdout == ""
    assert "verifier broke" in result.stderr
