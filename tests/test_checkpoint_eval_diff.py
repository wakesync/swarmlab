"""Synthetic outcomes on the real 24-task Gym ablation and split evaluator."""

import difflib
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from swarmlab.contracts.ed25519 import Ed25519KeyPair, keypair_from_seed
from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.rlvr import checkpoint_eval_diff as diff
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import heldout_eval_packs as h
from test_gym_eval import _bundle_ablation, _bundle_rows, _write_bundle, predictions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diff_checkpoint_evals.py"
SEED = 2**53 + 1
SIGNER = keypair_from_seed(b"\x01" * 32)
OTHER = keypair_from_seed(b"\x02" * 32)
check = partial(diff.compare, trusted_eval_keys=[SIGNER.public_key_hex])


def write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    path.chmod(0o644)
    return path


def dump(path: Path, obj: object) -> Path:
    return write(path, g.canonical(obj).encode())


def signed(path: Path, obj: g.Row, key: Ed25519KeyPair = SIGNER) -> Path:
    return dump(path, {**obj, "signature_hex": key.sign(diff.signing_bytes(obj)).hex()})


def unsigned(path: Path, source: Path) -> Path:
    obj = json.loads(source.read_text())
    del obj["signature_hex"]
    return dump(path, obj)


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("gym")
    files = h.render_bundle(h.load_gym_tasks())
    bundle = _write_bundle(root / "packs", files)
    ablation = _bundle_ablation(root / "ablation", _bundle_rows())
    gym = g.preflight(ablation, bundle)
    rows = predictions(gym)
    report = g.evaluate_splits(gym, rows)
    assert gym.splits and all(s["D_vs"]["A"]["p"] == 1 / 4096 for s in report["splits"].values())
    for arm, seed in [("A", 0), ("D", 2)]:
        grades = [row for row in rows if row["arm"] == arm and row["seed"] == seed]
        signed(
            root / arm,
            dict(
                format="checkpoint-eval/v1",
                student=g.STUDENT,
                checkpoint_sha256=g.digest(arm),
                synthetic=False,
                eval_seed=SEED,
                heldout_manifest_sha256=report["heldout_manifest_sha256"],
                grades=grades,
                single_shot_replies={
                    t: [dict(role="assistant", content="an answer") for _ in range(g.SAMPLES)]
                    for t in gym.splits[h.HARNESS]
                },
            ),
        )
    return root / "A", root / "D", bundle / h.MANIFEST


type Pair = tuple[Path, Path, Path]


def test_real_grades(pair: Pair, tmp_path: Path) -> None:
    a, b, m = pair
    report = check(a, b, manifest=m)
    assert report["verdict"] == "PROMOTE_CHECKPOINT", report
    assert report["eval_seed"] == SEED
    assert report["overall_descriptive"]["gain"] == 264
    assert "p" not in report["overall_descriptive"]
    for split in h.SPLIT_FILES:
        s = report["splits"][split]
        assert (s["p"], s["minimum_p"]) == ("1/4096", "1/4096")
        assert (s["base_pass"], s["candidate_pass"]) == (132, 264)
        assert (s["gain"], s["regression"], s["both_pass"], s["both_fail"]) == (132, 0, 132, 120)
    for name in ["one", "two"]:
        diff.publish(report, tmp_path / name)
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o700
        for f in ["diff.json", "diff.md"]:
            text = (tmp_path / name / f).read_text()
            assert "unsigned" in text and "GPU spend or live rollout" in text
            assert text == (tmp_path / "one" / f).read_text()


def changed(pair: Pair, path: Path, split: str, deltas: list[int]) -> Path:
    _, b, m = pair
    ids = sorted(t for pack in json.loads(m.read_text())["packs"].values() for t in pack[split])
    impact = dict(zip(ids, deltas + [0] * (12 - len(deltas)), strict=True))
    obj = json.loads(b.read_text())
    for row in obj["grades"]:
        if row["task_id"] in impact:
            row["passed"] = row["sample"] < 11 + impact[row["task_id"]]
    obj["grades"].reverse()
    return signed(path, obj)


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
@pytest.mark.parametrize(
    ("delta", "p", "verdict"),
    [
        ([], "1", "HOLD"),
        ([-1] * 12, "1", "HOLD"),
        ([20] * 4, "1/16", "HOLD"),
        ([1] * 5, "1/32", "PROMOTE_CHECKPOINT"),
    ],
)
def test_split_alone(
    pair: Pair, tmp_path: Path, split: str, delta: list[int], p: str, verdict: str
) -> None:
    path = changed(pair, tmp_path / "candidate", split, delta)
    r = check(pair[0], path, min_net_gain=0, max_split_regressions=12)
    assert r["verdict"] == verdict
    assert r["splits"][split]["p"] == p
    assert r["splits"][split]["tasks_tied"] == 12 - len(delta)
    assert r["overall_descriptive"]["net_gain"] > 0


def test_smallest_default_and_policy(pair: Pair, tmp_path: Path) -> None:
    a, _, m = pair
    repo = changed(pair, tmp_path / "repo", h.REPO, [1] * 5)
    candidate = changed((a, repo, m), tmp_path / "both", h.HARNESS, [1] * 5)
    assert check(a, candidate)["verdict"] == "PROMOTE_CHECKPOINT"
    assert check(a, candidate, min_net_gain=5)["verdict"] == "PROMOTE_CHECKPOINT"
    assert check(a, candidate, min_net_gain=6)["verdict"] == "HOLD"


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
def test_split_policy(pair: Pair, tmp_path: Path, split: str) -> None:
    a = pair[0]
    # Five +2 tasks and one -1: only the all-positive and -1 assignments qualify.
    candidate = changed(pair, tmp_path / "loss", split, [2] * 5 + [-1])
    r = check(a, candidate)
    assert r["verdict"] == "PROMOTE_CHECKPOINT"
    assert r["min_net_gain"] == 0 and r["max_split_regressions"] is None
    assert (
        r["policy"]
        == "Per split: base pass rate 5% to 60% inclusive; p <= 1/20; minimum net gain in passed samples: 0; losing-task limit: off."
    )
    assert r["policy"] in diff.markdown(r) and "tasks_worse: 1" in diff.markdown(r)
    result = r["splits"][split]
    assert result["p"] == "1/32" and result["tasks_worse"] == 1
    assert (result["gain"], result["regression"], result["net_gain"]) == (10, 1, 9)
    assert check(a, candidate, min_net_gain=9)["verdict"] == "PROMOTE_CHECKPOINT"
    strict = check(a, candidate, min_net_gain=10)
    assert strict["verdict"] == "HOLD" and strict["findings"] == [
        f"{split}: below minimum net gain"
    ]
    capped = check(a, candidate, max_split_regressions=0)
    assert capped["verdict"] == "HOLD" and capped["findings"] == [
        f"{split}: too many regressing tasks"
    ]
    assert "losing-task limit: 0." in diff.markdown(capped)
    assert check(a, candidate, max_split_regressions=1)["verdict"] == "PROMOTE_CHECKPOINT"
    candidate = changed(pair, tmp_path / "loss2", split, [2] * 6 + [-1, -1])
    assert check(a, candidate, max_split_regressions=1)["verdict"] == "HOLD"
    assert check(a, candidate, max_split_regressions=2)["verdict"] == "PROMOTE_CHECKPOINT"
    loss = check(a, changed(pair, tmp_path / "negative", split, [-1]))
    assert loss["verdict"] == "HOLD" and f"{split}: below minimum net gain" in loss["findings"]


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
@pytest.mark.parametrize(("passes", "ok"), [(19, False), (20, True), (230, True), (231, False)])
def test_headroom(pair: Pair, tmp_path: Path, split: str, passes: int, ok: bool) -> None:
    a, b, _ = pair
    obj = json.loads(a.read_text())
    tasks = sorted(
        {
            r["task_id"]
            for r in obj["grades"]
            if (r["task_id"] in obj["single_shot_replies"]) == (split == h.HARNESS)
        }
    )
    for row in obj["grades"]:
        if row["task_id"] in tasks:
            row["passed"] = row["sample"] * len(tasks) + tasks.index(row["task_id"]) < passes
    report = check(signed(tmp_path / "base", obj), b)
    assert report["splits"][split]["base_pass"] == passes
    assert report["verdict"] == ("PROMOTE_CHECKPOINT" if ok else "HOLD")
    assert report["findings"] == ([] if ok else [f"{split}: base headroom outside 5% to 60%"])


def test_pointer_and_blank(pair: Pair, tmp_path: Path) -> None:
    a, b, _ = pair
    obj = json.loads(b.read_text())
    task = h.OSS + ":pointer"
    src = next(t.source for t in h.load_gym_tasks() if t.problem_id == task)
    answer = """def resolve(obj, path):
    for token in path.split('/')[1:]:
        token = token.replace('~1', '/').replace('~0', '~')
        obj = obj[token]
    return obj
"""
    patch = "".join(
        difflib.unified_diff(
            src.splitlines(True), answer.splitlines(True), "a/pointer.py", "b/pointer.py"
        )
    )
    replies = obj["single_shot_replies"][task]
    replies[0].update(content=patch, reasoning_content="Each token: decode ~1 first, then ~0.")
    obj["grades"].reverse()
    candidate = signed(tmp_path / "candidate", obj)
    report = check(a, candidate)
    assert report["verdict"] == "PROMOTE_CHECKPOINT"
    assert "token.replace" not in diff.markdown(report) + g.canonical(report)
    replies[22]["content"] = ""
    assert check(a, signed(candidate, obj))["verdict"] == "PROMOTE_CHECKPOINT"
    replies[21]["content"] = ""
    assert check(a, signed(candidate, obj))["verdict"] == "REFUSED"


@pytest.mark.parametrize("field", ["content", "reasoning_content"])
@pytest.mark.parametrize("index", [0, 31])
def test_reply_credential(pair: Pair, tmp_path: Path, field: str, index: int) -> None:
    a, b, _ = pair
    obj = json.loads(b.read_text())
    replies = next(iter(obj["single_shot_replies"].values()))
    replies[index][field] = "Authorization: Bearer " + "X" * 40
    report = check(a, signed(tmp_path / "candidate", obj))
    assert report["verdict"] == "REFUSED" and report["findings"] == ["candidate: credential"]


@pytest.mark.parametrize("split", [h.REPO, h.HARNESS])
def test_cap_counts_tasks(pair: Pair, tmp_path: Path, split: str) -> None:
    candidate = changed(pair, tmp_path / "candidate", split, [5] * 6 + [-3])
    report = check(pair[0], candidate, max_split_regressions=1, min_net_gain=2)
    result = report["splits"][split]
    assert (result["regression"], result["tasks_worse"]) == (3, 1)
    assert report["verdict"] == "PROMOTE_CHECKPOINT"
    assert "minimum net gain in passed samples: 2;" in report["policy"]
    text = diff.markdown(report)
    assert report["policy"] in text
    task = next(name for name, delta in result["task_deltas"].items() if delta == -3)
    section = text.split(f"## {split}\n")[1].split("## ")[0]
    assert f"Largest single-task loss: 3 of 32 samples on `{task}`" in section
    assert text.count("Largest single-task loss:") == 2
    assert text.count("Largest single-task loss: none") == 1


def test_receipts(pair: Pair, tmp_path: Path) -> None:
    a, b, _ = pair
    obj = json.loads(b.read_text())
    for row in obj["grades"]:
        row["receipt_id"] = g.digest("shared")
    r = check(a, signed(tmp_path / "candidate", obj))
    assert r["distinct_receipt_ids"] == 1 and r["missing_receipt_ids"] == 768
    assert "1 distinct, 768 missing" in diff.markdown(r)


def test_equal_totals_different_samples(pair: Pair, tmp_path: Path) -> None:
    a, b, _ = pair
    obj = json.loads(b.read_text())
    for row in obj["grades"]:
        row["passed"] = row["sample"] >= 21
    r = check(a, signed(tmp_path / "swap", obj))
    assert r["verdict"] == "HOLD"
    s = r["splits"][h.REPO]
    assert s["p"] == s["minimum_p"] == "1"
    assert s["tasks_tied"] == 12 and s["gain"] == s["regression"] == 132
    assert s["both_fail"] == 120 and s["both_pass"] == 0


@pytest.mark.parametrize(
    ("minimum", "maximum"), [(-1, 0), (385, 0), (True, 0), (0, -1), (0, 13), (0, False)]
)
def test_policy_range(pair: Pair, minimum: int, maximum: int) -> None:
    with pytest.raises(ValueError):
        diff.compare(*pair[:2], min_net_gain=minimum, max_split_regressions=maximum)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "duplicate",
        "unknown task",
        "mixed run",
        "seed zero",
        "seed four",
        "other student",
        "later manifest",
        "wrong arm",
        "sample",
        "boolean",
        "timeout",
        "absent outcome",
        "mixed manifest",
        "ablation",
        "identity",
        "seed",
        "closed",
        "synthetic",
        "no pin",
        "drift",
        "extra field",
        "tool",
        "two turns",
        "missing reply",
        "wrong role",
        "empty",
        "credential",
        "wrong split",
    ],
)
def test_refusals(pair: Pair, tmp_path: Path, fault: str) -> None:
    a, b, m = pair
    obj = json.loads(b.read_text())
    rows: list[g.Row] = obj["grades"]
    row = rows[0]
    replies: dict[str, list[g.Row]] = obj["single_shot_replies"]
    key = next(iter(replies))
    turn = replies[key][0]
    match fault:
        case "missing":
            rows.pop()
        case "extra":
            rows.append(row)
        case "duplicate":
            rows[1] = row
        case "unknown task":
            row["task_id"] = "other:task"
        case "seed zero" | "seed four":
            for grade in rows:
                grade["seed"] = 0 if fault == "seed zero" else 4
        case "other student":
            obj["student"] = "Qwen/Qwen3-8B"
        case "later manifest":
            rows[-1]["manifest_sha256"] = g.digest("other")
        case "mixed run":
            row["seed"] = 1
        case "wrong arm":
            row["arm"] = "A"
        case "sample":
            row["sample"] = False
        case "boolean":
            row["passed"] = 1
        case "timeout":
            row["error"] = "timeout"
        case "absent outcome":
            del row["passed"]
        case "mixed manifest":
            row["manifest_sha256"] = g.digest("other")
        case "ablation":
            for item in rows:
                item["manifest_sha256"] = g.digest("other")
        case "identity":
            obj["checkpoint_sha256"] = g.digest("A")
        case "seed":
            obj["eval_seed"] = SEED - 1
        case "closed":
            obj["student"] = "claude"
        case "synthetic":
            obj["synthetic"] = True
        case "no pin":
            del obj["heldout_manifest_sha256"]
        case "drift":
            obj["heldout_manifest_sha256"] = g.digest("bad")
        case "extra field":
            obj["metadata"] = {"model": "claude"}
        case "tool":
            turn["tool_calls"] = []
        case "two turns":
            replies[key].append(turn)
        case "missing reply":
            replies[key].pop()
        case "wrong role":
            turn["role"] = "tool"
        case "empty":
            turn["content"] = "  "
        case "credential":
            turn["reasoning_content"] = "Authorization: Bearer " + "X" * 40
        case "wrong split":
            repo_task = next(t["task_id"] for t in rows if t["task_id"] not in replies)
            replies[repo_task] = replies.pop(key)
        case _:
            raise AssertionError
    # A valid signature never excuses an integrity fault, and neither does a missing pin.
    bad = signed(tmp_path / "bad", obj)
    for result in (check(a, bad, manifest=m), diff.compare(a, bad, manifest=m)):
        assert result["verdict"] == "REFUSED" and "splits" not in result
        assert diff.BAD_SIGNATURE not in g.canonical(result)
        assert "XXXXX" not in g.canonical(result)


def test_unverified_provenance_is_held(pair: Pair, tmp_path: Path) -> None:
    a, b, m = pair
    bare = unsigned(tmp_path / "a", a), unsigned(tmp_path / "b", b)
    # Signatures that nobody pinned a key for are no better than none.
    for base, candidate in (bare, (a, b)):
        report = diff.compare(base, candidate, manifest=m)
        assert report["verdict"] == "HOLD"
        assert report["findings"] == ["unverified_eval_provenance"]
        assert report["eval_provenance"] == dict(verified=False, trusted_eval_keys=[], signed_by={})
        assert all(s["p"] == "1/4096" for s in report["splits"].values())
        for text in (g.canonical(report), diff.markdown(report)):
            assert "unverified_eval_provenance" in text
            assert "PROMOTE_CHECKPOINT requires" in text and "--trusted-eval-key" in text
        assert "NOT verified" in diff.markdown(report)
    held = diff.compare(*bare, min_net_gain=133)
    assert held["verdict"] == "HOLD" and len(held["findings"]) == 3


def test_pinned_signers(pair: Pair, tmp_path: Path) -> None:
    a, b, _ = pair
    other = signed(tmp_path / "other", json.loads(b.read_text()), OTHER)
    keys = [OTHER.public_key_hex.upper(), SIGNER.public_key_hex, SIGNER.public_key_hex]
    report = diff.compare(a, other, trusted_eval_keys=keys)
    assert report["verdict"] == "PROMOTE_CHECKPOINT"
    assert report["eval_provenance"] == dict(
        verified=True,
        trusted_eval_keys=sorted([SIGNER.public_key_hex, OTHER.public_key_hex]),
        signed_by=dict(base=SIGNER.public_key_hex, candidate=OTHER.public_key_hex),
    )
    assert "provenance: verified." in diff.markdown(report)


@pytest.mark.parametrize("role", ["base", "candidate"])
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "null",
        "uppercase",
        "short",
        "forged",
        "wrong key",
        "no domain",
        "grade",
        "checkpoint",
        "seed",
        "ablation",
        "pin",
        "reply",
    ],
)
def test_bad_signature(pair: Pair, tmp_path: Path, role: str, fault: str) -> None:
    paths = dict(base=pair[0], candidate=pair[1])
    obj = json.loads(paths[role].read_text())
    signature: str = obj["signature_hex"]

    def flip(text: str) -> str:
        return ("0" if text[0] != "0" else "1") + text[1:]

    match fault:
        case "missing":
            del obj["signature_hex"]
        case "null":
            obj["signature_hex"] = None
        case "uppercase":
            assert signature.upper() != signature
            obj["signature_hex"] = signature.upper()
        case "short":
            obj["signature_hex"] = signature[:-2]
        case "forged":
            obj["signature_hex"] = flip(signature)
        case "wrong key":
            obj["signature_hex"] = OTHER.sign(diff.signing_bytes(obj)).hex()
        case "no domain":
            del obj["signature_hex"]
            obj["signature_hex"] = SIGNER.sign(canonical_json_bytes(obj)).hex()
        case "grade":
            obj["grades"][0]["passed"] = not obj["grades"][0]["passed"]
        case "checkpoint":
            obj["checkpoint_sha256"] = flip(obj["checkpoint_sha256"])
        case "seed":
            obj["eval_seed"] += 1
        case "ablation":
            obj["grades"][0]["manifest_sha256"] = flip(obj["grades"][0]["manifest_sha256"])
        case "pin":
            obj["heldout_manifest_sha256"] = flip(obj["heldout_manifest_sha256"])
        case "reply":
            next(iter(obj["single_shot_replies"].values()))[0]["content"] += "x"
        case _:
            raise AssertionError
    paths[role] = dump(tmp_path / "bad", obj)
    report = check(paths["base"], paths["candidate"])
    assert report["verdict"] == "REFUSED" and "splits" not in report
    assert report["findings"] == [f"{role}: unsigned_or_forged_eval_signature"]
    assert report["eval_provenance"]["verified"] is False
    # A missing counterpart must not soften the refusal.
    paths["candidate" if role == "base" else "base"] = tmp_path / "absent"
    assert check(paths["base"], paths["candidate"])["verdict"] == "REFUSED"


def test_malformed_trusted_keys(pair: Pair) -> None:
    key = SIGNER.public_key_hex
    for keys in (key, [], [key[:-1]], [key + "\n"], ["g" * 64], [key, ""]):
        with pytest.raises(ValueError, match=r"^invalid trusted evaluation keys$"):
            diff.compare(*pair[:2], trusted_eval_keys=keys)


def test_cli_trusted_keys(pair: Pair, tmp_path: Path) -> None:
    a, b, _ = pair
    key = SIGNER.public_key_hex
    args = ["--base-eval", a, "--candidate-eval", b, "--out-dir"]
    held = cli(*args, tmp_path / "held")
    assert (held.returncode, held.stdout) == (2, "HOLD\n")
    assert "unverified_eval_provenance" in (tmp_path / "held/diff.md").read_text()
    other = ["--trusted-eval-key", OTHER.public_key_hex]
    wrong = cli(*args, tmp_path / "wrong", *other)
    assert (wrong.returncode, wrong.stdout) == (1, "REFUSED\n")
    both = cli(*args, tmp_path / "both", *other, "--trusted-eval-key", key.upper())
    assert (both.returncode, both.stdout) == (0, "PROMOTE_CHECKPOINT\n")
    for bad in ("PRIVATE", "", key + "0", "-PRIVATE"):
        result = cli(*args, tmp_path / "bad", "--trusted-eval-key", key, "--trusted-eval-key", bad)
        assert result.returncode == 4 and result.stdout == ""
        for leak in ("PRIVATE", key, str(tmp_path), str(a), "Traceback"):
            assert leak not in result.stderr
        assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("fault", ["lock", "split", "contract"])
def test_resealed_manifest(pair: Pair, tmp_path: Path, fault: str) -> None:
    a, b, m = pair
    obj = json.loads(m.read_text())
    pack = next(iter(obj["packs"].values()))
    if fault == "lock":
        del pack["lock_sha256"]
    elif fault == "split":
        pack[h.REPO], pack[h.HARNESS] = pack[h.HARNESS], pack[h.REPO]
    else:
        obj["harnesses"][h.HARNESS]["interaction"] = "multi_turn_tools"
    del obj["sha256"]
    obj["sha256"] = g.digest(g.canonical(obj))
    assert diff.compare(a, b, manifest=dump(tmp_path / "bad", obj))["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "token",
    [
        b"NaN",
        b"Infinity",
        b"-Infinity",
        b"1e999",
        b"2.000000000000000001",
        b'2,"seed":2',
        b"[" * 2000 + b"]" * 2000,
    ],
)
def test_strict_and_precedence(pair: Pair, tmp_path: Path, token: bytes) -> None:
    _, b, _ = pair
    bad = write(tmp_path / "bad", b.read_bytes().replace(b'"seed":2', b'"seed":' + token, 1))
    assert diff.compare(tmp_path / "missing", bad)["verdict"] == "REFUSED"


def test_duplicate_fields_in_base_and_optional_manifest(pair: Pair, tmp_path: Path) -> None:
    a, b, m = pair
    for source, field in ((a, b'"synthetic":false'), (m, b'"never_train":true')):
        raw = source.read_bytes()
        assert field in raw
        duplicate = write(tmp_path / "duplicate", raw.replace(field, field + b"," + field, 1))
        result = diff.compare(
            duplicate if source == a else a, b, manifest=duplicate if source == m else m
        )
        assert result["verdict"] == "REFUSED"


def test_missing_manifest_does_not_mask_seed_mismatch(pair: Pair, tmp_path: Path) -> None:
    a, b, _ = pair
    missing = tmp_path / "absent"
    assert diff.compare(a, b, manifest=missing)["verdict"] == "INCOMPLETE"
    obj = json.loads(b.read_text())
    obj["eval_seed"] = 42
    assert diff.compare(a, dump(tmp_path / "bad", obj), manifest=missing)["verdict"] == "REFUSED"


def test_paths(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    huge = write(tmp_path / "big", b" " * (diff.MAX_BYTES + 1))
    for path in [fifo, link, link / "foo", tmp_path, tmp_path / ".." / "foo", huge]:
        assert diff.compare(path, missing)["verdict"] == "REFUSED"
    for path in [link, link / "output", tmp_path / ".." / "foo", fifo]:
        with pytest.raises((OSError, ValueError)):
            diff.publish(diff.compare(missing, missing), path)
    assert not (tmp_path / "output").exists()


def test_failure_before_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "output"
    report = diff.compare(tmp_path / "a", tmp_path / "b")

    def fail(stage: Path, dest: Path) -> None:
        assert stage.parent == dest.parent and stage.parent.parent == Path("/proc/self/fd")
        assert stage.parent.samefile(tmp_path) and stage.name.startswith(".")
        assert stage.stat().st_mode & 0o777 == 0o700
        assert json.loads((stage / "diff.json").read_bytes()) == report
        assert (stage / "diff.md").read_text() == diff.markdown(report)
        assert not target.exists()
        raise OSError("injected failure")

    monkeypatch.setattr(diff, "atomic_place_new", fail)
    with pytest.raises(OSError, match="injected failure"):
        diff.publish(report, target)
    assert not target.exists()
    assert not any(not item.name.startswith(".") for item in tmp_path.iterdir())


def test_atomic_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "output"
    original = diff.atomic_place_new

    def race(stage: Path, dest: Path) -> None:
        assert stage.stat().st_mode & 0o777 == 0o700
        target.mkdir()
        original(stage, dest)

    monkeypatch.setattr(diff, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        diff.publish(diff.compare(tmp_path / "a", tmp_path / "b"), target)
    assert not list(target.iterdir())


def cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *map(str, args)],
        cwd="/",
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_shared_parent(tmp_path: Path) -> None:
    tmp_path.chmod(0o775)
    a, b = tmp_path / "missing1", tmp_path / "missing2"
    with pytest.raises(diff.UnsafeParent):
        diff.publish(diff.compare(a, b), tmp_path / "out")
    result = cli("--base-eval", a, "--candidate-eval", b, "--out-dir", tmp_path / "out")
    assert result.returncode == 4 and "Unsafe output parent" in result.stderr


def test_cli_promotion_contract(tmp_path: Path) -> None:
    prose, example = cli("--help").stdout.split(
        "Python example (pass the command and its arguments without --out-dir):\n"
    )
    contract = " ".join(prose.split())
    for rule in (
        "Automation: promote only if this script exits 0 and its entire stdout is "
        "PROMOTE_CHECKPOINT with at most one final newline. Otherwise do not promote.",
        "Capture stdout directly and keep stderr separate.",
        "Check the script's own exit status, never the pipeline's.",
        "Use a fresh --out-dir each time. diff.json is for audit only, never a fallback.",
        "A reused folder can contain an old promoting report even after a failed run.",
        "--help and -h exit 0 without comparing checkpoints.",
        "A pipeline like | tee without pipefail can hide the script's failure.",
        "Using local or export with command substitution can mask the exit status.",
        "The example exits 0 only for promotion.",
    ):
        assert rule in contract

    producer = """import sys
from pathlib import Path
_, text, status, flag, folder = sys.argv
out = Path(folder)
assert flag == "--out-dir" and not out.exists()
out.mkdir()
print("noise:", out, file=sys.stderr)
sys.stdout.buffer.write(text.encode())
sys.exit(int(status))
"""
    good = "PROMOTE_CHECKPOINT"
    for text, status, promote in (
        (good, 0, True),
        (good + "\n", 0, True),
        (good + "\n\n", 0, False),
        (good + "\r\n", 0, False),
        (good + " ", 0, False),
        (good + "\nHOLD\n", 0, False),
        ("HOLD\n", 0, False),
        ("", 0, False),
        (good + "\n", 1, False),
    ):
        result = subprocess.run(
            [sys.executable, "-c", example, sys.executable, "-c", producer, text, str(status)],
            env={**os.environ, "TMPDIR": str(tmp_path)},
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert result.stdout == (b"promote\n" if promote else b"do not promote\n")
        assert result.returncode == (0 if promote else 1)
        noise, audit = result.stderr.decode().splitlines()
        folder = Path(noise.removeprefix("noise: "))
        assert folder.is_relative_to(tmp_path) and folder.is_dir()
        assert audit == f"Audit folder, if written: {folder}"


def test_cli(pair: Pair, tmp_path: Path) -> None:
    help_text = cli("--help")
    assert help_text.returncode == 0 and "unsigned" in help_text.stdout
    assert "p <= 1/20" in help_text.stdout and "5% to 60%" in help_text.stdout
    marker = "PRIVATE\x1b[31m"
    invalid = cli("--" + marker)
    assert invalid.returncode == 4 and "PRIVATE" not in invalid.stderr
    a, b, m = pair
    out = tmp_path / "report"
    pin = ["--trusted-eval-key", SIGNER.public_key_hex]
    args = ["--base-eval", a, "--candidate-eval", b, "--manifest", m, *pin, "--out-dir", out]
    ok = cli(*args)
    assert ok.returncode == 0 and ok.stdout == "PROMOTE_CHECKPOINT\n"
    original = (out / "diff.json").read_bytes()
    assert json.loads(original) == check(a, b, manifest=m)
    original_md = (out / "diff.md").read_bytes()
    assert cli(*args).returncode == 4 and (out / "diff.json").read_bytes() == original
    assert (out / "diff.md").read_bytes() == original_md
    assert cli(*args[:-1], tmp_path / "absent" / "new").returncode == 4
    assert not (tmp_path / "absent").exists()
    assert cli(*args[:-1], tmp_path / "hold", "--min-net-gain", "133").returncode == 2
    assert cli(*args[:-1], tmp_path / "policy", "--min-net-gain", "-1").returncode == 4
    bad = tmp_path / marker
    for fault, rc in [("missing", 2), ("bad", 1)]:
        if fault == "bad":
            dump(bad, {"error": marker})
        result = cli(*args[:3], bad, *args[4:-1], tmp_path / fault)
        assert result.returncode == rc and "PRIVATE" not in result.stdout + result.stderr
        for name in ["diff.json", "diff.md"]:
            assert "PRIVATE" not in (tmp_path / fault / name).read_text()
