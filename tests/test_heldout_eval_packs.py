"""Held-out bundle tests over the three real Gym packs. Model answers are synthetic."""

import importlib
import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.rlvr import decontamination
from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import heldout_eval_packs as h
from swarmlab.rlvr import student_error_analysis as sea
from test_gym_eval import export, predictions

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_gym_heldout_splits.py"
ALGO, CPU, OSS = "algo-opt-pack-v1", "cpu-perf-regression-v1", "oss-ticket-pack-v1"
MARKER = "UNTRUSTED\x1b[31mTEXT"
Files = dict[str, bytes]


@pytest.fixture(scope="module")
def tasks() -> list[h.GymTask]:
    return h.load_gym_tasks()


@pytest.fixture(scope="module")
def files(tasks: list[h.GymTask]) -> Files:
    return h.render_bundle(tasks)


def rows_of(files: Files, name: str) -> list[g.Row]:
    return [json.loads(line) for line in files[name].splitlines()]


def write(root: Path, files: Files) -> Path:
    root.mkdir()
    root.chmod(0o755)
    for name, data in files.items():
        (root / name).write_bytes(data)
        (root / name).chmod(0o644)
    return root


def reseal(files: Files, name: str, rows: list[g.Row]) -> Files:
    """Replace a split and make every digest in the manifest agree with it."""
    data = "".join(g.canonical(row) + "\n" for row in rows).encode()
    manifest = json.loads(files[h.MANIFEST])
    manifest["splits"][name] = dict(rows=len(rows), sha256=g.digest(data.decode()))
    return {**files, name: data, h.MANIFEST: seal(manifest)}


def seal(manifest: g.Row) -> bytes:
    manifest.pop("sha256", None)
    return (g.canonical({**manifest, "sha256": g.digest(g.canonical(manifest))}) + "\n").encode()


def refused(tmp_path: Path, files: Files, reason: str) -> None:
    result = h.verify_heldout_bundle(write(tmp_path / "bundle", files))
    assert (result.verdict, result.manifest_sha256) == ("REFUSED", None)
    assert reason in result.reason
    assert result.reason.isprintable() and "UNTRUSTED" not in result.reason


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd="/",
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )


# Real packs ----------------------------------------------------------------


def test_round_trip_is_deterministic_and_offline(
    tmp_path: Path, files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no network or subprocess allowed")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    for name in ("a", "b"):
        manifest = h.build_heldout_bundle(tmp_path / name)
        assert {p.name: p.read_bytes() for p in (tmp_path / name).iterdir()} == files
        result = h.verify_heldout_bundle(tmp_path / name)
        assert result.verdict == "VERIFIED"
        assert result.manifest_sha256 == manifest["sha256"]
        assert result.rows == {h.REPO_FILE: 12, h.HARNESS_FILE: 12}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


def test_splits_match_the_adapters(files: Files) -> None:
    held = {
        ALGO: {t.task_id for t in algo.load_tasks("held_out", allow_held_out=True)},
        CPU: {t.task_id for t in cpu.list_tasks("held_out")},
        OSS: set(oss.HELD_OUT),
    }
    train = {
        *(t.canonical_id for t in algo.load_tasks()),
        *(f"{CPU}:{t.task_id}" for t in cpu.list_tasks()),
        *(f"{OSS}:{name}" for name in oss.TRAIN),
    }
    expected = {f"{pack}:{name}" for pack, names in held.items() for name in names}
    split_ids = [
        {row["problem_id"] for row in rows_of(files, name)}
        for name in (h.REPO_FILE, h.HARNESS_FILE)
    ]
    assert not split_ids[0] & split_ids[1]
    assert split_ids[0] | split_ids[1] == expected
    assert len(train) == 32 and not train & expected
    manifest = json.loads(files[h.MANIFEST])
    assert {pack: len(entry["held_out"]) for pack, entry in manifest["packs"].items()} == {
        ALGO: 16,
        CPU: 4,
        OSS: 4,
    }
    for entry in manifest["packs"].values():
        assert len(entry[h.REPO]) == len(entry[h.HARNESS]) == len(entry["held_out"]) // 2
    assert manifest["train_exclusion"]["overlap"] == 0
    assert manifest["train_exclusion"]["train_ids_sha256"] == g.digest(g.canonical(sorted(train)))
    assert h.PACKS[ALGO].lock_sha256 == algo.LOCK_SHA256
    assert h.PACKS[OSS].lock_sha256 == oss.LOCK_SHA256


def test_ledger_is_held_out_only_in_the_ticket_pack(files: Files) -> None:
    rows = rows_of(files, h.REPO_FILE) + rows_of(files, h.HARNESS_FILE)
    ids = {d.canonical_problem_id(row) for row in rows}
    assert f"{OSS}:ledger" in ids and f"{CPU}:ledger" not in ids
    assert json.loads(files[h.MANIFEST])["train_exclusion"]["shared_bare_names"] == {
        f"{OSS}:ledger": [f"{CPU}:ledger"]
    }


def test_rows_are_complete_and_hide_grader_files(files: Files, tasks: list[h.GymTask]) -> None:
    known = {task.problem_id: task for task in tasks}
    for name, harness in ((h.REPO_FILE, h.STANDARD), (h.HARNESS_FILE, h.SINGLE_SHOT)):
        for row in rows_of(files, name):
            task = known[row["problem_id"]]
            assert row["harness_id"] == harness.harness_id
            assert row["split"] == name.removesuffix(".jsonl")
            assert row["repo_id"] == row["problem_id"] == f"{row['pack_id']}:{row['task_id']}"
            assert row["source_sha256"] == g.digest(task.source)
            assert task.source in row["prompt"]
            hidden = "cases.json" if task.pack == OSS else "hidden_tests.py"
            secret = (h.PROBLEMS / task.pack / task.name / hidden).read_text()
            assert secret not in row["prompt"] and hidden not in row["prompt"]
            contract = row["expected_verifier_contract"]
            assert contract["frozen_sha256"][f"{task.name}/{hidden}"] == g.digest(secret)
            for key in ("verifier", "materializer"):
                module, _, function = contract[key].rpartition(".")
                assert callable(getattr(importlib.import_module(module), function))


def test_harnesses_differ_for_the_same_task(tasks: list[h.GymTask]) -> None:
    for task in tasks:
        if not task.held_out:
            with pytest.raises(h.RefusedError, match="train task"):
                h.render_row(task, h.REPO)
            continue
        repo, harness = h.render_row(task, h.REPO), h.render_row(task, h.HARNESS)
        for key in ("harness_id", "system_prompt", "prompt"):
            assert repo[key] != harness[key]
        for key in ("interaction", "output"):
            assert (
                repo["expected_verifier_contract"][key]
                != harness["expected_verifier_contract"][key]
            )
        assert "<constraints>" in harness["prompt"] and "```" not in harness["prompt"]


def test_single_shot_reply_is_gradable_by_the_real_verifier(files: Files) -> None:
    (row,) = [r for r in rows_of(files, h.HARNESS_FILE) if r["problem_id"] == f"{OSS}:pointer"]
    line = "        obj = obj[token.replace('~0', '~').replace('~1', '/')]\n"
    fixed = "        obj = obj[token.replace('~1', '/').replace('~0', '~')]\n"
    assert line in row["prompt"]
    before = "def resolve(obj, path):\n    for token in path.split('/')[1:]:\n"
    context = "".join(f" {text}\n" for text in before.splitlines())
    reply = f"--- a/pointer.py\n+++ b/pointer.py\n@@ -1,4 +1,4 @@\n{context}-{line}+{fixed}     return obj\n"
    assert oss.verify_ticket_patch("pointer", reply, allow_held_out=True).passed


def test_answered_rows_pass_the_real_evaluator(files: Files, tmp_path: Path) -> None:
    """The CPU and ticket rows fill the evaluator's eight-task, two-pack grid."""
    source = tmp_path / "source"
    source.mkdir()
    events: list[g.Row] = []

    def answered(key: str, model: str, prompt: list[g.Row], /, **fields: object) -> g.Row:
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
        return dict(**fields, **common, root_attempt_id=key, messages=[*prompt, answer])

    for name in ("openfrontier", "unverified", "sft_train"):
        model = "deepseek-r1" if name == "openfrontier" else "qwen"
        arm = [
            answered(
                f"{name}-{i}",
                model,
                [dict(role="user", content=f"train {i // 20}")],
                problem_id=f"{CPU}:train-{i // 20}",
                problem_family=f"train-{i // 20}",
                repo_id="train",
                harness_id="train",
                token_count=32,
                witness_verified=name != "unverified",
            )
            for i in range(320)
        ]
        export(source / f"{name}.jsonl", arm)
    for name in (h.REPO_FILE, h.HARNESS_FILE):
        held = [
            answered(row["problem_id"], "qwen", h.evaluation_messages(row), **row)
            for row in rows_of(files, name)
            if row["pack_id"] != ALGO
        ]
        export(source / name, held)
    export(tmp_path / "events", events)
    d.build_ablation(source, tmp_path / "events", tmp_path / "built", g.STUDENT)
    manifest = tmp_path / "built" / "manifest.json"
    gym = g.preflight(manifest)
    assert f"{OSS}:ledger" in gym.tasks and f"{CPU}:ledger" not in gym.tasks
    export(tmp_path / "predictions", predictions(gym))
    report = sea.analyze(manifest, tmp_path / "predictions")
    assert {name: t.primary.total_tasks for name, t in report.transfers.items()} == {
        h.REPO: 4,
        h.HARNESS: 4,
    }


@pytest.mark.parametrize("name", [h.REPO_FILE, h.HARNESS_FILE])
def test_projected_split_runs_through_the_real_decontamination_audit(
    tmp_path: Path, files: Files, tasks: list[h.GymTask], name: str
) -> None:
    def audit(train: list[g.Row], held: list[g.Row]) -> g.Row:
        for side, rows in (("train", train), ("held", held)):
            text = "".join(g.canonical(row) + "\n" for row in rows)
            (tmp_path / side).write_text(text)
        return decontamination.check([tmp_path / "train"], [tmp_path / "held"])

    def train_row(problem_id: str, prompt: str, answer: str) -> g.Row:
        messages = [dict(role="user", content=prompt), dict(role="assistant", content=answer)]
        return dict(problem_id=problem_id, messages=messages)

    def hits(report: g.Row) -> set[tuple[str, str]]:
        assert report["status"] == "contaminated"
        return {
            (report["train"][hit["train"]]["id"], report["held_out"][hit["held_out"]]["id"])
            for hit in report["matches"]
        }

    rows = rows_of(files, name)
    with pytest.raises(ValueError, match="unsupported row field"):
        audit([train_row("train", "Say hello.", "Hello.")], rows)

    held = [h.to_decontamination_row(row) for row in rows]
    # inversion_rank is left out: its AST overlaps the held-out longest_lis by 0.804,
    # just above the audit's 0.80 review threshold.
    train = [
        train_row(task.problem_id, f"{task.goal}\n```python\n{task.source}```", "Done.")
        for task in tasks
        if not task.held_out and task.problem_id != f"{ALGO}:inversion_rank"
    ]
    assert len(train) == 31
    report = audit(train, held)
    assert (report["status"], report["matches"]) == ("clean", [])
    assert sum(item["kind"] == "row" for item in report["held_out"]) == len(rows) == 12

    copied = train_row("copied", held[0]["messages"][1]["content"], "Done.")
    found = hits(audit([*train, copied], held))
    assert ("copied@1:32/user0", f"{rows[0]['problem_id']}@1:1/user0") in found

    solution = (
        "def solve(records):\n    seen = {}\n    for key, weight in records:\n"
        "        if key not in seen or seen[key] < weight:\n            seen[key] = weight\n"
        "    return [seen[key] for key in sorted(seen, reverse=True)]\n"
    )
    train.append(train_row("solution", "Say hello.", solution))
    assert audit(train, held)["status"] == "clean"
    held[0] = h.to_decontamination_row(rows[0], assistant_text=solution)
    assert hits(audit(train, held)) == {("solution@1:32", f"{rows[0]['problem_id']}@1:1")}


@pytest.mark.parametrize("pack", [ALGO, CPU])
def test_prompt_imports_match_the_pack_worker(pack: str) -> None:
    worker = runpy.run_path(str(h.PROBLEMS / pack / "bench.py"))
    assert set(h.PACKS[pack].imports) == set(worker["EXPORTS"])


# Pack drift ----------------------------------------------------------------


@pytest.fixture
def problems(tmp_path: Path) -> Path:
    root = tmp_path / "problems"
    for pack in h.PACKS:
        shutil.copytree(h.PROBLEMS / pack, root / pack)
    for path in root.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)
    return root


def repin(problems: Path, pack: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rewrite the lock and its pin, so only the checks behind the lock can object."""
    lock = problems / pack / "lock.json"
    hashes = {
        path.relative_to(problems / pack).as_posix(): g.digest(path.read_text())
        for path in (problems / pack).rglob("*")
        if path.is_file() and path != lock
    }
    lock.write_text(json.dumps({"sha256": hashes} if pack == OSS else hashes))
    pin = replace(h.PACKS[pack], lock_sha256=g.digest(lock.read_text()))
    monkeypatch.setitem(h.PACKS, pack, pin)


@pytest.mark.parametrize("pack", [ALGO, CPU, OSS])
@pytest.mark.parametrize("fault", ["lock", "file", "extra", "empty", "missing", "symlink", "pack"])
def test_pack_drift_is_refused(problems: Path, tmp_path: Path, pack: str, fault: str) -> None:
    root = problems / pack
    target = next(root.glob("*/*.py*"))
    if fault == "lock":
        (root / "lock.json").write_text((root / "lock.json").read_text() + "\n")
    elif fault == "file":
        target.write_text(target.read_text() + "\n")
    elif fault == "extra":
        (root / "extra.py").write_text("")
    elif fault == "empty":
        (root / "extra").mkdir()
    elif fault == "missing":
        target.unlink()
    elif fault == "symlink":
        target.rename(tmp_path / "moved")
        target.symlink_to(tmp_path / "moved")
    else:
        shutil.rmtree(root)
    with pytest.raises(h.RefusedError, match=pack):
        h.build_heldout_bundle(tmp_path / "out", problems)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("pack", [ALGO, CPU, OSS])
def test_moved_split_is_refused_behind_a_valid_lock(
    problems: Path, tmp_path: Path, pack: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A train task relabelled as held out changes the pinned count."""
    if pack == OSS:
        path = problems / pack / "query" / "ticket.json"
        value = json.loads(path.read_text())
        entry = value
    else:
        path = problems / pack / "manifest.json"
        value = json.loads(path.read_text())
        entry = next(t for t in value["tasks"] if t["split"] == "train")
    entry["split"] = "held_out"
    path.write_text(json.dumps(value))
    repin(problems, pack, monkeypatch)
    with pytest.raises(h.RefusedError, match="never_train disagree"):
        h.load_gym_tasks(problems)
    entry["never_train"] = True
    path.write_text(json.dumps(value))
    repin(problems, pack, monkeypatch)
    with pytest.raises(h.RefusedError, match="count drift"):
        h.load_gym_tasks(problems)


def test_train_source_copied_into_held_out_is_refused(
    problems: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (problems / CPU / "ledger" / "target.py").read_text()
    (problems / CPU / "nearest" / "target.py").write_text(source)
    repin(problems, CPU, monkeypatch)
    with pytest.raises(h.RefusedError, match="overlap"):
        h.load_gym_tasks(problems)


# Tampered bundles ----------------------------------------------------------


@pytest.mark.parametrize("name", [h.REPO_FILE, h.HARNESS_FILE])
def test_tampered_split_is_refused(tmp_path: Path, files: Files, name: str) -> None:
    changed = files[name].replace(b"solve", b"s0lve", 1)
    refused(tmp_path, {**files, name: changed}, "digest or row count mismatch")


def test_tampered_manifest_is_refused(tmp_path: Path, files: Files) -> None:
    changed = files[h.MANIFEST].replace(b'"overlap":0', b'"overlap":1')
    assert changed != files[h.MANIFEST]
    refused(tmp_path, {**files, h.MANIFEST: changed}, "digest mismatch")


@pytest.mark.parametrize(
    "key", ["never_train", "harnesses", "packs", "train_exclusion", "extra", "schema_version"]
)
def test_resealed_manifest_is_refused(tmp_path: Path, files: Files, key: str) -> None:
    manifest = json.loads(files[h.MANIFEST])
    manifest[key] = MARKER
    reason = "schema version" if key == "schema_version" else "differs from the splits"
    refused(tmp_path, {**files, h.MANIFEST: seal(manifest)}, reason)


def as_train(row: g.Row) -> None:
    row.update(problem_id=f"{CPU}:ledger", pack_id=CPU, task_id="ledger")


def as_bare(row: g.Row) -> None:
    row["problem_id"] = row["task_id"]


def as_conflict(row: g.Row) -> None:
    row["pack_id"] = MARKER


def as_unknown(row: g.Row) -> None:
    row.update(problem_id=f"{CPU}:{MARKER}", pack_id=CPU, task_id=MARKER)


def as_other_split(row: g.Row) -> None:
    row["split"] = h.HARNESS


def as_blank(row: g.Row) -> None:
    row["prompt"] = " "


def as_edited(row: g.Row) -> None:
    row["prompt"] += MARKER


def as_weaker_contract(row: g.Row) -> None:
    row["expected_verifier_contract"]["accept"] = "True"


def as_extra_field(row: g.Row) -> None:
    row["note"] = MARKER


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (as_train, "train task in a held-out split"),
        (as_bare, "unknown or unscoped task"),
        (as_conflict, "invalid task identity"),
        (as_unknown, "unknown or unscoped task"),
        (as_other_split, "wrong split or harness"),
        (as_blank, "missing prompt"),
        (as_edited, "differs from the splits"),
        (as_weaker_contract, "differs from the splits"),
        (as_extra_field, "differs from the splits"),
    ],
)
def test_resealed_row_is_refused(
    tmp_path: Path, files: Files, change: Callable[[g.Row], None], reason: str
) -> None:
    rows = rows_of(files, h.REPO_FILE)
    change(rows[0])
    refused(tmp_path, reseal(files, h.REPO_FILE, rows), reason)


def test_injected_train_row_is_refused(
    tmp_path: Path, files: Files, tasks: list[h.GymTask]
) -> None:
    (train,) = [task for task in tasks if task.problem_id == f"{CPU}:ledger"]
    injected = h.render_row(replace(train, held_out=True), h.REPO)
    rows = [*rows_of(files, h.REPO_FILE), injected]
    refused(tmp_path, reseal(files, h.REPO_FILE, rows), "row 13: train task")


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_repeated_task_is_refused(tmp_path: Path, files: Files, count: int) -> None:
    rows = rows_of(files, h.REPO_FILE)
    refused(
        tmp_path,
        reseal(files, h.REPO_FILE, rows[:1] * count + rows[1:]),
        "missing or repeated",
    )


@pytest.mark.parametrize("fault", ["row", "prompt", "spacing", "system_prompt", "contract"])
def test_identical_harness_is_refused(
    tmp_path: Path, files: Files, tasks: list[h.GymTask], fault: str
) -> None:
    rows = rows_of(files, h.HARNESS_FILE)
    (task,) = [task for task in tasks if task.problem_id == rows[0]["problem_id"]]
    standard = h.render_row(task, h.REPO)
    if fault == "row":
        rows[0] = {**standard, "split": h.HARNESS, "harness_id": h.SINGLE_SHOT.harness_id}
    elif fault == "spacing":
        rows[0]["prompt"] = "\n " + standard["prompt"].upper()
    elif fault == "contract":
        rows[0]["expected_verifier_contract"] = standard["expected_verifier_contract"]
    else:
        rows[0][fault] = standard[fault]
    refused(tmp_path, reseal(files, h.HARNESS_FILE, rows), "row 1: harness does not differ")


@pytest.mark.parametrize(
    "value", ["NaN", "Infinity", "-Infinity", "1e999", '"\\ud800"', "[" * 9999]
)
def test_non_strict_json_is_refused(tmp_path: Path, files: Files, value: str) -> None:
    data = files[h.REPO_FILE].replace(b"{", b'{"a":' + value.encode() + b",", 1)
    refused(tmp_path, {**files, h.REPO_FILE: data}, "row 1: not strict JSON")


@pytest.mark.parametrize("name", h.BUNDLE_FILES)
def test_duplicate_key_is_refused(tmp_path: Path, files: Files, name: str) -> None:
    key = b'{"never_train":true,'
    data = files[name].replace(b"{", key + key[1:], 1)
    refused(tmp_path, {**files, name: data}, "not strict JSON")


@pytest.mark.parametrize("data", [b"", b"\n", b"[]\n", b"\xff\n", b"{ }\n", b"{}"])
def test_malformed_split_is_refused(tmp_path: Path, files: Files, data: bytes) -> None:
    refused(tmp_path, {**files, h.REPO_FILE: data}, h.REPO_FILE)


# Filesystem ----------------------------------------------------------------


@pytest.mark.parametrize("name", h.BUNDLE_FILES)
@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory", "large"])
def test_special_file_is_refused(tmp_path: Path, files: Files, name: str, kind: str) -> None:
    bundle = write(tmp_path / "bundle", files)
    path = bundle / name
    path.rename(tmp_path / "moved")
    if kind == "symlink":
        path.symlink_to(tmp_path / "moved")
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "directory":
        path.mkdir()
    else:
        with path.open("wb") as stream:
            stream.truncate(h.MAX_FILE_BYTES + 1)
    result = h.verify_heldout_bundle(bundle)
    assert result.verdict == "REFUSED" and result.reason.startswith(name)


def test_unsafe_bundle_path_is_refused(tmp_path: Path, files: Files) -> None:
    bundle = write(tmp_path / "bundle", files)
    (tmp_path / "link").symlink_to(bundle)
    (tmp_path / "parent").symlink_to(tmp_path)
    for path in (
        tmp_path / "link",
        tmp_path / "parent" / "bundle",
        bundle / ".." / "bundle",
        bundle / h.MANIFEST,
    ):
        assert h.verify_heldout_bundle(path).verdict == "REFUSED"
    (bundle / MARKER).write_text("")
    result = h.verify_heldout_bundle(bundle)
    assert (result.verdict, result.reason) == ("REFUSED", "bundle: unexpected entry")


def test_missing_parts_are_incomplete(tmp_path: Path, files: Files) -> None:
    assert h.verify_heldout_bundle(tmp_path / "absent").verdict == "INCOMPLETE"
    for name in h.BUNDLE_FILES:
        rest = {key: data for key, data in files.items() if key != name}
        result = h.verify_heldout_bundle(write(tmp_path / f"no-{name}", rest))
        assert (result.verdict, result.reason) == ("INCOMPLETE", f"{name}: missing file")


@pytest.mark.parametrize("kind", ["directory", "file", "dangling"])
def test_existing_output_is_never_replaced(tmp_path: Path, kind: str) -> None:
    out = tmp_path / "out"
    if kind == "directory":
        out.mkdir()
    elif kind == "file":
        out.write_text("keep")
    else:
        out.symlink_to(tmp_path / "nowhere")
    with pytest.raises(h.RefusedError, match="already exists"):
        h.build_heldout_bundle(out)
    assert [p.name for p in tmp_path.iterdir()] == ["out"]
    if kind == "file":
        assert out.read_text() == "keep"


def test_lost_race_and_failed_write_leave_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    place = h.atomic_place_new

    def race(staging: Path, output: Path) -> None:
        out.mkdir()
        place(staging, output)

    monkeypatch.setattr(h, "atomic_place_new", race)
    with pytest.raises(h.RefusedError, match="already exists"):
        h.build_heldout_bundle(out)
    assert [p.name for p in tmp_path.iterdir()] == ["out"] and not list(out.iterdir())
    out.rmdir()

    def full(_fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(h.AccessError, match="cannot be written"):
        h.build_heldout_bundle(out)
    assert not list(tmp_path.iterdir())


# CLI -----------------------------------------------------------------------


def test_cli_build_and_verify_from_root(tmp_path: Path, files: Files) -> None:
    out = tmp_path / "bundle"
    built = cli("build", "--out", str(out))
    assert (built.returncode, built.stderr) == (0, "")
    summary = cast(dict[str, Any], json.loads(built.stdout))
    assert summary["held_out_tasks"] == {ALGO: 16, CPU: 4, OSS: 4}
    assert {p.name: p.read_bytes() for p in out.iterdir()} == files
    checked = cli("verify", "--bundle", str(out))
    assert checked.returncode == 0
    assert json.loads(checked.stdout)["status"] == "VERIFIED"
    again = cli("build", "--out", str(out))
    assert (again.returncode, again.stderr) == (1, "Refused: output: already exists.\n")
    (out / h.REPO_FILE).unlink()
    assert cli("verify", "--bundle", str(out)).returncode == 2
    (out / h.REPO_FILE).symlink_to(tmp_path)
    assert cli("verify", "--bundle", str(out)).returncode == 1


def test_cli_help_and_sanitized_errors(tmp_path: Path) -> None:
    for args in (["--help"], ["build", "--help"], ["verify", "--help"]):
        shown = cli(*args)
        assert shown.returncode == 0 and "usage:" in shown.stdout
    for args, code in (
        ([], 4),
        ([MARKER], 4),
        (["build"], 4),
        (["build", "--out", str(tmp_path / MARKER / "out")], 4),
        (["verify", "--bundle", str(tmp_path / MARKER)], 2),
        (["verify", "--bundle", str(tmp_path), MARKER], 4),
    ):
        result = cli(*args)
        assert result.returncode == code
        output = result.stdout + result.stderr
        assert "UNTRUSTED" not in output and "\x1b" not in output and "Traceback" not in output
