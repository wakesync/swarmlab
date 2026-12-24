import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from swarmlab.rlvr import sft_export as sft
from swarmlab.rlvr.distill import Row, build_ablation, read_rows

B = "arm_openfrontier.jsonl"
C = "arm_unverified_matched.jsonl"
D = "arm_swarmlab_verified.jsonl"
HELD = "held_out_repo.jsonl"


def dump(rows: list[Row]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    events: list[Row] = []
    for name in ("openfrontier", "unverified", "sft_train", "held_out_repo", "held_out_harness"):
        rows: list[Row] = []
        held = name.startswith("held_out")
        for i in range(4):
            identity = f"{name}-{i}"
            text = ("sealed-text-" if held else "answer-") + identity
            prompt = ("sealed-prompt-" if held else "question-") + identity
            if held:
                identity = "sealed-id-" + identity
            provenance: Row = dict(
                rights_class="open_weight_oss",
                served_model="qwen",
                provider_model="qwen",
                provider_model_verified=True,
                attempt_id=identity,
                request_id="req-" + identity,
            )
            events.append(dict(http=200, **provenance))
            meta: Row = dict(
                **provenance,
                root_attempt_id=identity,
                repo_id=identity,
                harness_id=identity,
                problem_family=identity if held else "common",
                problem_id="pack:" + identity,
                token_count=11 + i,
                witness_verified=name == "sft_train",
            )
            final: Row = dict(role="assistant", content=text, model="qwen")
            if name == "sft_train" or i:
                final["reasoning_content"] = " reason " + text + " "
            if held:
                final["tool_calls"] = [{"name": "read"}]  # Held-out turns need not be SFT-ready.
            parts = [dict(type="text", text="λ "), dict(type="text", text=prompt)]
            rows.append(dict(metadata=meta, messages=[dict(role="user", content=parts), final]))
        (raw / f"{name}.jsonl").write_text(dump(rows))
    event_file = tmp_path / "events.jsonl"
    event_file.write_text(dump(events))
    result = tmp_path / "built"
    build_ablation(raw, event_file, result, "qwen", seed=7)
    return result


def resign(source: Path, name: str, *, count: int | None = None) -> None:
    path = source / "manifest.json"
    manifest: Row = json.loads(path.read_bytes())
    del manifest["sha256"]
    data = (source / name).read_bytes()
    manifest["splits"][name] = dict(
        rows=data.count(b"\n") if count is None else count, sha256=hashlib.sha256(data).hexdigest()
    )
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    manifest["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    path.write_text(json.dumps(manifest))


def replace(source: Path, name: str, rows: list[Row]) -> None:
    (source / name).write_text(dump(rows))
    resign(source, name)


def snapshot(path: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in path.iterdir()}


def cli(source: Path, out: Path, hash_seed: int, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/export_gym_sft.py",
            "--ablation-dir",
            str(source),
            "--out-dir",
            str(out),
            "--seeds",
            "1,2,3",
            *extra,
        ],
        env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize("mode", ["think_tags", "field"])
def test_real_ablation(source: Path, tmp_path: Path, mode: str) -> None:
    out = tmp_path / "export"
    report = sft.export_gym_sft(source, out, [1, 2, 4], mode)
    files = snapshot(out)
    assert b"sealed-" not in b"".join(files.values())
    written: Row = json.loads(files.pop("export_manifest.json"))
    assert written == report
    digest = written.pop("sha256")
    canonical = json.dumps(written, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert digest == hashlib.sha256(canonical.encode()).hexdigest()
    assert "no shard" in report["base"]
    assert set(files) == set(report["shards"]) and len(files) == 9
    totals: Counter[str] = Counter()
    for name in (B, C, D):
        rows = read_rows(source / name)
        by_answer = {r["messages"][-1]["content"]: r for r in rows}
        arm = report["arms"][name]
        assert arm["without_reasoning"] == int(name != D)
        orders: set[tuple[str, ...]] = set()
        for seed in (1, 2, 4):
            filename = f"{Path(name).stem}.seed-{seed}.jsonl"
            stats = report["shards"][filename]
            assert stats["sha256"] == hashlib.sha256(files[filename]).hexdigest()
            answers: list[str] = []
            chars = tokens = 0
            for row in read_rows(out / filename):
                assert set(row) == {"messages"}
                user, assistant = row["messages"]
                answer = assistant["content"].split("\n")[-1]
                answers.append(answer)
                original = by_answer[answer]
                tokens += original["metadata"]["token_count"]
                assert user == dict(
                    role="user", content="λ " + original["messages"][0]["content"][1]["text"]
                )
                thought = original["messages"][-1].get("reasoning_content")
                expected: Row = dict(role="assistant", content=answer)
                if thought and mode == "field":
                    expected["reasoning_content"] = thought
                elif thought:
                    expected["content"] = f"<think>\n{thought}\n</think>\n\n{answer}"
                assert assistant == expected
                chars += (
                    len(user["content"])
                    + len(assistant["content"])
                    + len(assistant.get("reasoning_content", ""))
                )
            assert sorted(answers) == sorted(by_answer)
            orders.add(tuple(answers))
            counts = dict(rows=len(answers), chars=chars, input_token_count=tokens)
            totals.update(counts)
            for key, value in counts.items():
                assert stats[key] == arm[key] == value
        assert len(orders) == 3
    assert report["totals"] == dict(totals)


def test_repeat_and_dry_run(source: Path, tmp_path: Path) -> None:
    before = set(tmp_path.iterdir())
    dry = cli(source, tmp_path / "unused", 1, "--dry-run")
    assert dry.returncode == 0 and "sealed-" not in dry.stdout + dry.stderr
    assert set(tmp_path.iterdir()) == before
    outputs: list[dict[str, bytes]] = []
    for i, seed in enumerate((8, 8, 91)):
        out = tmp_path / str(i)
        result = cli(source, out, seed)
        assert result.returncode == 0 and result.stdout == dry.stdout
        outputs.append(snapshot(out))
    replace(source, D, read_rows(source / D)[::-1])
    sft.export_gym_sft(source, tmp_path / "another", [3, 2, 1])
    assert outputs[0] == outputs[1] == outputs[2] == snapshot(tmp_path / "another")


@pytest.mark.parametrize(
    ("name", "change", "rule"),
    [
        ("held_out_harness.jsonl", {"problem_id": "pack:sft_train-0"}, "leakage"),
        (HELD, {"problem_id": "pack:unverified-0"}, "leakage"),
        (HELD, {"provider_model_verified": False}, "not GREEN"),
        (B, {"rights_class": "closed_frontier_quarantined"}, "not GREEN"),
        (B, {"provider_model_verified": False}, "not GREEN"),
        (C, {"witness_verified": 0}, "invalid witness_verified"),
        (D, {"witness_verified": 1}, "invalid witness_verified"),
        (D, {"witness_verified": None}, "invalid witness_verified"),
        (D, {"token_count": True}, "invalid token_count"),
        (B, {"problem_id": None}, "missing problem_id"),
        (C, {"token_count": 99}, "unmatched training budgets"),
        (HELD, {"problem_id": "pack:openfrontier-0"}, "leakage"),
    ],
)
def test_identity(source: Path, tmp_path: Path, name: str, change: Row, rule: str) -> None:
    rows = read_rows(source / name)
    rows[0]["metadata"].update(change)
    replace(source, name, rows)
    with pytest.raises(ValueError, match=rule) as error:
        sft.export_gym_sft(source, tmp_path / "out", [1])
    assert "sealed-" not in str(error.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"tool_calls": [{"name": "read"}]}, "tool use"),
        ({"tool_calls": []}, "tool use"),
        ({"tool_calls": None}, "tool use"),
        ({"function_call": {"name": "read"}}, "tool use"),
        ({"content": "</THINK>"}, "reserved control"),
        ({"content": '<tool_call>\n{"name":"read"}\n</tool_call>'}, "reserved control"),
        ({"content": "<TOOL_RESPONSE>result</TOOL_RESPONSE>"}, "reserved control"),
        ({"content": " \n"}, "empty answer"),
        ({"content": [dict(type="image", text="bad")]}, "expected text parts"),
        ({"reasoning_content": None}, "missing reasoning_content"),
        ({"reasoning_content": "  "}, "missing reasoning_content"),
        ({"reasoning_content": "</think>"}, "reserved control"),
        ({"content": "<think>"}, "reserved control"),
        ({"content": "<|im_end|>"}, "reserved control"),
        ({"content": "sk" + "-" + "x" * 30}, "secret in output"),
    ],
)
def test_bad_assistant(source: Path, tmp_path: Path, change: Row, rule: str) -> None:
    rows = read_rows(source / D)
    rows[1]["messages"][-1].update(change)
    replace(source, D, rows)
    with pytest.raises(ValueError, match=f"{D}:2: {rule}"):
        sft.export_gym_sft(source, tmp_path / "out", [1])


def test_all_turn_errors(source: Path, tmp_path: Path) -> None:
    rows = read_rows(source / B)
    rows[0]["messages"].insert(0, dict(role="assistant", content="extra"))
    rows[1]["messages"].append(dict(role="user", content="late"))
    rows[2]["messages"].insert(0, dict(role="tool", content="hidden"))
    rows[3]["messages"][0]["content"] = [dict(type="text", text=t) for t in ("<|im_", "start|>")]
    replace(source, B, rows)
    with pytest.raises(ValueError) as error:
        sft.export_gym_sft(source, tmp_path / "out", [1])
    for i, rule in enumerate(
        ("expected one final", "expected one final", "tool use", "reserved control"), 1
    ):
        assert f"{B}:{i}: {rule}" in str(error.value)
    assert "extra" not in str(error.value)


@pytest.mark.parametrize(
    ("mutation", "rule"),
    [
        ("duplicate", "duplicate JSON key"),
        ("hash", "SHA-256 mismatch"),
        ("count", "invalid row count"),
        ("manifest", "manifest SHA-256"),
        ("nan", "invalid JSON"),
        ("overflow", "invalid JSON"),
        ("missing", "missing or unexpected"),
        ("extra", "missing or unexpected"),
        ("symlink", "symlink refused"),
    ],
)
def test_bad_files(source: Path, tmp_path: Path, mutation: str, rule: str) -> None:
    path = source / HELD
    if mutation in ("duplicate", "nan", "overflow"):
        value = {"duplicate": '{"a":0,"a":1}', "nan": "NaN", "overflow": "1e500"}[mutation]
        path.write_text(path.read_text().replace("{", '{"sealed-id-":' + value + ",", 1))
        resign(source, HELD)
    elif mutation == "hash":
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "count":
        resign(source, HELD, count=5)
    elif mutation == "manifest":
        manifest = source / "manifest.json"
        manifest.write_text(manifest.read_text().replace("qwen", "sealed-id-"))
    elif mutation == "missing":
        path.unlink()
    elif mutation == "extra":
        (source / "sealed-id-.jsonl").touch()
    else:
        target = path.rename(tmp_path / "sealed-id-")
        path.symlink_to(target)
    before = set(tmp_path.iterdir())
    result = cli(source, tmp_path / "out", 1, "--dry-run")
    assert result.returncode == 2 and rule in result.stderr
    assert "sealed-" not in result.stdout + result.stderr
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("seeds", [[], [0, 0], [-1], [True]])
def test_seeds(source: Path, tmp_path: Path, seeds: list[int]) -> None:
    with pytest.raises(ValueError, match="seeds"):
        sft.export_gym_sft(source, tmp_path / "out", seeds)


def test_paths_and_limits(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    out = tmp_path / "out"
    linked = tmp_path / "linked"
    linked.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        sft.export_gym_sft(linked, out, [0])
    for path, rule in (
        (alias / "out", "symlink"),
        (tmp_path, "existing parent"),
        (source / "out", "inside ablation"),
    ):
        with pytest.raises(ValueError, match=rule):
            sft.export_gym_sft(source, path, [0])
    monkeypatch.setattr(sft, "_MAX_ROWS", 2)
    with pytest.raises(ValueError, match="row count"):
        sft.export_gym_sft(source, out, [0])
    monkeypatch.setattr(sft, "_MAX_BYTES", 10)
    with pytest.raises(ValueError, match="bounded regular"):
        sft.export_gym_sft(source, out, [0])


def test_publish_failure(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = set(tmp_path.iterdir())

    def fail(staging: Path, destination: Path) -> None:
        assert (staging / "export_manifest.json").is_file() and not destination.exists()
        raise OSError("publish failed")

    monkeypatch.setattr(sft, "atomic_place_new", fail)
    with pytest.raises(OSError, match="publish failed"):
        sft.export_gym_sft(source, tmp_path / "out", [1])
    assert set(tmp_path.iterdir()) == before


def test_flat_metadata_and_answer_parts(source: Path, tmp_path: Path) -> None:
    rows = read_rows(source / D)
    row = rows[0]
    row.update(row.pop("metadata"))
    row["messages"][-1]["content"] = [dict(type="text", text=t) for t in (" one", "two ")]
    replace(source, D, rows)
    out = tmp_path / "out"
    sft.export_gym_sft(source, out, [0], "field")
    shard = read_rows(out / "arm_swarmlab_verified.seed-0.jsonl")
    assert " onetwo " in [r["messages"][-1]["content"] for r in shard]


def test_nonempty_base(source: Path, tmp_path: Path) -> None:
    replace(source, "arm_base.jsonl", read_rows(source / B))
    with pytest.raises(ValueError, match=r"arm_base\.jsonl: invalid row count"):
        sft.export_gym_sft(source, tmp_path / "out", [0])


def test_dry_run_never_stages(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(**kwargs: object) -> None:
        pytest.fail("attempted staging during validation")

    monkeypatch.setattr(sft, "TemporaryDirectory", refuse)
    sft.export_gym_sft(source, tmp_path / "out", [0], dry_run=True)


@pytest.mark.parametrize("key", ["reasoning", "reasoning_details", "thinking"])
def test_other_reasoning_fields(source: Path, tmp_path: Path, key: str) -> None:
    rows = read_rows(source / B)
    final = rows[0]["messages"][-1]
    final[key] = final.pop("reasoning_content", "plan")
    replace(source, B, rows)
    with pytest.raises(ValueError, match="unsupported reasoning field"):
        sft.export_gym_sft(source, tmp_path / "out", [1])


def test_pipe_operators_and_newlines(source: Path, tmp_path: Path) -> None:
    rows = read_rows(source / D)
    rows[0]["messages"][-1].update(content="xs <| f |> g", reasoning_content="trail\n\n")
    replace(source, D, rows)
    out = tmp_path / "out"
    sft.export_gym_sft(source, out, [1])
    shard = read_rows(out / "arm_swarmlab_verified.seed-1.jsonl")
    assert "<think>\ntrail\n\n\n</think>\n\nxs <| f |> g" in [
        r["messages"][-1]["content"] for r in shard
    ]


def test_seed_independent_of_batch(source: Path, tmp_path: Path) -> None:
    # Seeds 1 and 3 happen to permute four rows identically.
    single, batch = tmp_path / "single", tmp_path / "batch"
    sft.export_gym_sft(source, single, [3])
    sft.export_gym_sft(source, batch, [1, 2, 3])
    for path in single.glob("*.jsonl"):
        assert path.read_bytes() == (batch / path.name).read_bytes()


def test_bounded_errors(source: Path, tmp_path: Path) -> None:
    row = read_rows(source / D)[0]
    row["messages"][-1]["content"] = ""
    replace(source, D, [row] * 23)
    with pytest.raises(ValueError) as error:
        sft.export_gym_sft(source, tmp_path / "out", [1])
    assert str(error.value).count("empty answer") == 20
    assert str(error.value).endswith("and 3 more")
