"""Tests for scripts/metal_receipt.py (P2-CI-01)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "metal_receipt.py"
GATE_SCRIPT_PATH = ROOT / "scripts" / "gate.py"


def _load_module(name: str, path: Path) -> Any:
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = prev


mr = _load_module("metal_receipt_under_test", SCRIPT_PATH)
gate = _load_module("gate_alignment_ref", GATE_SCRIPT_PATH)

HEAD_SHA = "a" * 40
BASE_SHA = "b" * 40
OTHER_SHA = "c" * 40
STARTED = "2026-12-29T10:00:00+00:00"
FINISHED = "2026-12-29T10:05:30+00:00"


def _sample_stages(*, fail_stage: str | None = None) -> dict[str, dict[str, object]]:
    stages: dict[str, dict[str, object]] = {
        "static": {
            "exit_code": 0,
            "duration_s": 12.5,
            "digest": mr.digest_stage_output("static ok"),
        },
        "itf": {
            "exit_code": 0,
            "duration_s": 24.0,
            "digest": mr.digest_stage_output("itf ok"),
        },
        "pytest": {
            "exit_code": 0,
            "duration_s": 180.25,
            "digest": mr.digest_stage_output("pytest ok"),
        },
    }
    if fail_stage is not None:
        stages[fail_stage]["exit_code"] = 1
    return stages


def _make_receipt(
    *,
    head_sha: str = HEAD_SHA,
    base_sha: str = BASE_SHA,
    tree_dirty: bool = False,
    mode: str = "full",
    host: str = "metal-runner-01",
    started_at: str = STARTED,
    finished_at: str = FINISHED,
    duration_s: float = 216.75,
    shards: int = 14,
    stages: Mapping[str, Mapping[str, object]] | None = None,
) -> Any:
    return mr.build_receipt(
        head_sha=head_sha,
        base_sha=base_sha,
        tree_dirty=tree_dirty,
        mode=mode,
        host=host,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration_s,
        shards=shards,
        stages=_sample_stages() if stages is None else stages,
    )


def _run_cli(*args: str, env: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.stdout.strip(), f"expected JSON stdout, stderr={proc.stderr!r}"
    return proc.returncode, cast(dict[str, Any], json.loads(proc.stdout))


# ---------------------------------------------------------------------------
# Receipt schema, canonical digest, atomic writer, and strict verifier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["fast", "full", "seq"])
def test_receipt_write_and_verify_roundtrip_all_modes(tmp_path: Path, mode: str) -> None:
    receipt = _make_receipt(mode=mode)
    assert receipt.schema_version == "swarmlab-metal-receipt/v1"
    assert receipt.verdict == "PASSED"
    assert receipt.failed_stages == ()
    assert len(receipt.receipt_digest) == 64

    path = tmp_path / "nested" / "receipt.json"
    mr.write_receipt_atomic(path, receipt)
    assert path.is_file()
    # Atomic write must not leave stray temp files behind.
    assert [p.name for p in path.parent.iterdir()] == ["receipt.json"]

    verified = mr.verify_receipt_file(
        path,
        expected_sha=HEAD_SHA,
        require_mode=mode,
        require_stages=["static", "itf", "pytest"],
    )
    assert verified == receipt


def test_atomic_write_calls_fsync_and_replaces_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    path = tmp_path / "receipt.json"
    first = _make_receipt(mode="fast", shards=4)
    second = _make_receipt(mode="full", shards=14)

    mr.write_receipt_atomic(path, first)
    mr.write_receipt_atomic(path, second)

    # At least 2 fsyncs per write: temp file + parent directory.
    assert len(fsync_calls) >= 4
    verified = mr.verify_receipt_file(path, expected_sha=HEAD_SHA, require_mode="full")
    assert verified.shards == 14
    assert [p.name for p in tmp_path.iterdir()] == ["receipt.json"]


def test_cli_write_and_verify_end_to_end(tmp_path: Path) -> None:
    out_path = tmp_path / "metal.json"
    stages_path = tmp_path / "stages.json"
    stages_path.write_text(json.dumps(_sample_stages()), encoding="utf-8")

    code, write_out = _run_cli(
        "write",
        "--output",
        str(out_path),
        "--head-sha",
        HEAD_SHA,
        "--base-sha",
        BASE_SHA,
        "--mode",
        "full",
        "--shards",
        "14",
        "--stages-file",
        str(stages_path),
        "--host",
        "bare-metal-01",
        "--started-at",
        STARTED,
        "--finished-at",
        FINISHED,
        "--duration-s",
        "216.75",
    )
    assert code == 0
    assert write_out["ok"] is True
    assert write_out["verdict"] == "PASSED"

    v_code, v_out = _run_cli(
        "verify",
        "--receipt",
        str(out_path),
        "--expected-sha",
        HEAD_SHA,
        "--require-mode",
        "full",
        "--require-stages",
        "static,itf,pytest",
    )
    assert v_code == 0
    assert v_out["ok"] is True
    assert v_out["status"] == "verified"
    assert v_out["receipt_digest"] == write_out["receipt_digest"]


@pytest.mark.parametrize(
    ("field", "mutated"),
    [
        ("head_sha", OTHER_SHA),
        ("base_sha", OTHER_SHA),
        ("mode", "fast"),
        ("host", "tampered-host"),
        ("started_at", "2026-12-29T10:00:01+00:00"),
        ("finished_at", "2026-12-29T10:05:31+00:00"),
        ("duration_s", 217.0),
        ("shards", 8),
        ("receipt_digest", "0" * 64),
    ],
)
def test_verify_rejects_tampered_field_or_digest(
    tmp_path: Path, field: str, mutated: object
) -> None:
    receipt = _make_receipt()
    data = receipt.to_dict()
    data[field] = mutated
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    code, out = _run_cli("verify", "--receipt", str(path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "digest_mismatch"


def test_verify_rejects_tampered_stage_digest(tmp_path: Path) -> None:
    receipt = _make_receipt()
    data = receipt.to_dict()
    stages = cast(dict[str, dict[str, object]], data["stages"])
    stages["pytest"]["digest"] = "f" * 64
    path = tmp_path / "tampered_stage.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(mr.MetalReceiptError) as exc:
        mr.verify_receipt_file(path, expected_sha=HEAD_SHA)
    assert exc.value.reason == "digest_mismatch"


def test_verify_rejects_wrong_expected_sha_and_invalid_sha(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    mr.write_receipt_atomic(path, _make_receipt())

    code, out = _run_cli("verify", "--receipt", str(path), "--expected-sha", OTHER_SHA)
    assert code == 1
    assert out["reason"] == "head_sha_mismatch"

    for bad_sha in ("deadbeef", "A" * 40, "z" * 40, ""):
        b_code, b_out = _run_cli("verify", "--receipt", str(path), "--expected-sha", bad_sha)
        assert b_code == 1
        assert b_out["ok"] is False


def test_verify_rejects_dirty_tree_passed_and_failed(tmp_path: Path) -> None:
    # 1. Validly sealed FAILED receipt with tree_dirty=True must fail verification.
    dirty_receipt = _make_receipt(tree_dirty=True)
    assert dirty_receipt.verdict == "FAILED"
    dirty_path = tmp_path / "dirty.json"
    mr.write_receipt_atomic(dirty_path, dirty_receipt)
    # Structural parser accepts valid FAILED receipt, verifier fails closed.
    assert mr.parse_and_validate_receipt(dirty_path.read_bytes()).tree_dirty is True
    code, out = _run_cli("verify", "--receipt", str(dirty_path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["reason"] == "dirty_tree"

    # 2. Forged tree_dirty=True + verdict=PASSED with recomputed digest must fail closed.
    forged = dirty_receipt.to_dict()
    forged["verdict"] = "PASSED"
    body = {k: v for k, v in forged.items() if k != "receipt_digest"}
    forged["receipt_digest"] = mr.compute_receipt_digest(body)
    forged_path = tmp_path / "forged_dirty.json"
    forged_path.write_text(json.dumps(forged), encoding="utf-8")
    f_code, f_out = _run_cli("verify", "--receipt", str(forged_path), "--expected-sha", HEAD_SHA)
    assert f_code == 1
    assert f_out["reason"] == "inconsistent_verdict"


def test_verify_rejects_failed_stage_and_missing_required_stages_and_wrong_mode(
    tmp_path: Path,
) -> None:
    failed = _make_receipt(stages=_sample_stages(fail_stage="pytest"))
    assert failed.verdict == "FAILED"
    assert failed.failed_stages == ("pytest",)
    failed_path = tmp_path / "failed.json"
    mr.write_receipt_atomic(failed_path, failed)

    code, out = _run_cli("verify", "--receipt", str(failed_path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["reason"] == "verdict_failed"

    ok_path = tmp_path / "ok.json"
    mr.write_receipt_atomic(ok_path, _make_receipt(mode="fast"))

    m_code, m_out = _run_cli(
        "verify",
        "--receipt",
        str(ok_path),
        "--expected-sha",
        HEAD_SHA,
        "--require-mode",
        "full",
    )
    assert m_code == 1
    assert m_out["reason"] == "mode_mismatch"

    s_code, s_out = _run_cli(
        "verify",
        "--receipt",
        str(ok_path),
        "--expected-sha",
        HEAD_SHA,
        "--require-stages",
        "static,itf,pytest,quint",
    )
    assert s_code == 1
    assert s_out["reason"] == "missing_required_stages"


def test_verify_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    valid_json = json.dumps(_make_receipt().to_dict())
    dup_top = valid_json[:-1] + ', "verdict": "PASSED"}'
    path = tmp_path / "dup.json"
    path.write_text(dup_top, encoding="utf-8")

    code, out = _run_cli("verify", "--receipt", str(path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["reason"] == "duplicate_json_key"

    # Duplicate key inside nested stage object also rejected.
    dup_nested = valid_json.replace('"exit_code": 0', '"exit_code": 1, "exit_code": 0', 1)
    nested_path = tmp_path / "dup_nested.json"
    nested_path.write_text(dup_nested, encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc:
        mr.verify_receipt_file(nested_path, expected_sha=HEAD_SHA)
    assert exc.value.reason == "duplicate_json_key"

    # Excessive nesting depth rejected fail-closed.
    deep_path = tmp_path / "deep.json"
    deep_path.write_text("[" * 25 + "1" + "]" * 25, encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc_depth:
        mr.verify_receipt_file(deep_path, expected_sha=HEAD_SHA)
    assert exc_depth.value.reason == "json_depth_exceeded"


def test_cli_write_inline_stages_and_dirty_tree_forces_failed(tmp_path: Path) -> None:
    out_path = tmp_path / "dirty_cli.json"
    code, write_out = _run_cli(
        "write",
        "--output",
        str(out_path),
        "--head-sha",
        HEAD_SHA,
        "--base-sha",
        BASE_SHA,
        "--mode",
        "seq",
        "--shards",
        "1",
        "--stages-json",
        json.dumps(_sample_stages()),
        "--tree-dirty",
    )
    assert code == 0
    assert write_out["verdict"] == "FAILED"

    v_code, v_out = _run_cli("verify", "--receipt", str(out_path), "--expected-sha", HEAD_SHA)
    assert v_code == 1
    assert v_out["reason"] == "dirty_tree"


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_verify_rejects_nan_and_infinity(tmp_path: Path, bad_token: str) -> None:
    raw = json.dumps(_make_receipt().to_dict()).replace("216.75", bad_token, 1)
    path = tmp_path / "nan.json"
    path.write_text(raw, encoding="utf-8")

    code, out = _run_cli("verify", "--receipt", str(path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["reason"] == "non_finite_number"


def test_verify_rejects_bool_coercion_and_float_for_int(tmp_path: Path) -> None:
    base = _make_receipt().to_dict()
    cases: list[tuple[str, dict[str, object], str]] = []

    c1 = dict(base)
    c1["shards"] = True
    cases.append(("shards_bool", c1, "invalid_int"))

    c2 = dict(base)
    c2["shards"] = 4.0
    cases.append(("shards_float", c2, "invalid_int"))

    c3 = dict(base)
    c3["duration_s"] = True
    cases.append(("duration_bool", c3, "invalid_number"))

    c4 = dict(base)
    c4["tree_dirty"] = 0
    cases.append(("dirty_int", c4, "invalid_bool"))

    c5 = json.loads(json.dumps(base))
    c5["stages"]["pytest"]["exit_code"] = False
    cases.append(("stage_exit_bool", c5, "invalid_int"))

    c6 = json.loads(json.dumps(base))
    c6["stages"]["pytest"]["duration_s"] = True
    cases.append(("stage_dur_bool", c6, "invalid_number"))

    for name, payload, expected_reason in cases:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(mr.MetalReceiptError) as exc:
            mr.verify_receipt_file(p, expected_sha=HEAD_SHA)
        assert exc.value.reason == expected_reason, name


def test_verify_rejects_unknown_extra_fields_and_missing_fields(tmp_path: Path) -> None:
    base = _make_receipt().to_dict()

    extra_top = dict(base)
    extra_top["extra_note"] = "sneaky"
    p_top = tmp_path / "extra_top.json"
    p_top.write_text(json.dumps(extra_top), encoding="utf-8")
    code, out = _run_cli("verify", "--receipt", str(p_top), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["reason"] == "unknown_fields"

    extra_stage = json.loads(json.dumps(base))
    extra_stage["stages"]["static"]["extra"] = 1
    p_stage = tmp_path / "extra_stage.json"
    p_stage.write_text(json.dumps(extra_stage), encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc:
        mr.verify_receipt_file(p_stage, expected_sha=HEAD_SHA)
    assert exc.value.reason == "unknown_fields"

    missing_top = dict(base)
    del missing_top["host"]
    p_miss = tmp_path / "missing.json"
    p_miss.write_text(json.dumps(missing_top), encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc2:
        mr.verify_receipt_file(p_miss, expected_sha=HEAD_SHA)
    assert exc2.value.reason == "missing_fields"


def test_receipt_enforces_tigerstyle_bounds_timestamps_control_chars_and_symlinks(
    tmp_path: Path,
) -> None:
    # Shard bounds: 1 <= shards <= 64
    for bad_shards in (0, -1, 65, True):
        with pytest.raises(mr.MetalReceiptError):
            _make_receipt(shards=cast(int, bad_shards))

    # Stage count bounds: 1 <= len(stages) <= 128
    with pytest.raises(mr.MetalReceiptError) as exc_empty:
        _make_receipt(stages={})
    assert exc_empty.value.reason == "out_of_bounds"

    too_many = {
        f"stage-{i}": {"exit_code": 0, "duration_s": 0.1, "digest": "a" * 64}
        for i in range(mr.MAX_STAGES + 1)
    }
    with pytest.raises(mr.MetalReceiptError) as exc_many:
        _make_receipt(stages=too_many)
    assert exc_many.value.reason == "out_of_bounds"

    # Naive timestamp and reversed timestamps rejected
    with pytest.raises(mr.MetalReceiptError) as exc_naive:
        _make_receipt(started_at="2026-12-29T10:00:00")
    assert exc_naive.value.reason == "naive_timestamp"

    with pytest.raises(mr.MetalReceiptError) as exc_order:
        _make_receipt(
            started_at="2026-12-29T10:05:30+00:00",
            finished_at="2026-12-29T10:00:00+00:00",
        )
    assert exc_order.value.reason == "invalid_timestamp_order"

    # Non-UTC offset and Z suffix accepted
    offset_receipt = _make_receipt(
        started_at="2026-12-29T05:00:00-05:00",
        finished_at="2026-12-29T10:01:00Z",
    )
    assert offset_receipt.verdict == "PASSED"

    # Control characters rejected
    with pytest.raises(mr.MetalReceiptError) as exc_ctrl:
        _make_receipt(host="runner\x07bad")
    assert exc_ctrl.value.reason == "control_character"

    # Duration bounds rejected
    with pytest.raises(mr.MetalReceiptError):
        _make_receipt(duration_s=-0.1)
    with pytest.raises(mr.MetalReceiptError):
        _make_receipt(duration_s=mr.MAX_DURATION_S + 1.0)
    with pytest.raises(mr.MetalReceiptError):
        _make_receipt(duration_s=float("nan"))

    # Oversized receipt rejected
    huge = tmp_path / "huge.json"
    huge.write_bytes(b"{" + b" " * (mr.MAX_RECEIPT_BYTES + 10) + b"}")
    with pytest.raises(mr.MetalReceiptError) as exc_big:
        mr.verify_receipt_file(huge, expected_sha=HEAD_SHA)
    assert exc_big.value.reason == "file_too_large"

    # Symlink receipt rejected for both verify and write
    real_file = tmp_path / "real.json"
    mr.write_receipt_atomic(real_file, _make_receipt())
    sym = tmp_path / "link.json"
    sym.symlink_to(real_file)
    with pytest.raises(mr.MetalReceiptError) as exc_sym:
        mr.verify_receipt_file(sym, expected_sha=HEAD_SHA)
    assert exc_sym.value.reason == "symlink_rejected"
    with pytest.raises(mr.MetalReceiptError) as exc_sym_w:
        mr.write_receipt_atomic(sym, _make_receipt())
    assert exc_sym_w.value.reason == "symlink_rejected"


# ---------------------------------------------------------------------------
# Deterministic greedy LPT shard planner
# ---------------------------------------------------------------------------


def test_plan_shards_greedy_lpt_and_lexicographic_tie_break() -> None:
    files = [
        "tests/test_d.py",
        "tests/test_b.py",
        "tests/test_a.py",
        "tests/test_c.py",
        "tests/test_e.py",
    ]
    durations = {
        "tests/test_a.py": 10.0,
        "tests/test_b.py": 10.0,
        "tests/test_c.py": 6.0,
        "tests/test_d.py": 5.0,
        "tests/test_e.py": 4.0,
    }
    plan = mr.plan_shards(files, shards=2, durations=durations)
    # LPT order: test_a (10) -> shard 1, test_b (10) -> shard 2,
    # test_c (6) -> shard 1 (16), test_d (5) -> shard 2 (15), test_e (4) -> shard 2 (19).
    assert plan.shards[0].files == ("tests/test_a.py", "tests/test_c.py")
    assert math.isclose(plan.shards[0].estimated_duration_s, 16.0)
    assert plan.shards[1].files == ("tests/test_b.py", "tests/test_d.py", "tests/test_e.py")
    assert math.isclose(plan.shards[1].estimated_duration_s, 19.0)

    # Input permutation produces exact same plan and digest.
    plan_rev = mr.plan_shards(list(reversed(files)), shards=2, durations=durations)
    assert plan_rev == plan


@pytest.mark.parametrize("n_shards", [1, 2, 4, 7, 14, 64])
def test_plan_shards_zero_dropped_zero_duplicated_and_matches_gate_discovery(
    n_shards: int,
) -> None:
    plan = mr.plan_shards_for_dir(ROOT / "tests", shards=n_shards)
    expected = gate._discover_test_files()
    flattened = [f for shard in plan.shards for f in shard.files]
    assert len(plan.shards) == n_shards
    assert len(flattened) == len(expected)
    assert sorted(flattened) == expected
    # Each shard's internal file list is sorted.
    assert all(list(shard.files) == sorted(shard.files) for shard in plan.shards)


def test_plan_shards_reproducible_across_pythonhashseed(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    durations: dict[str, float] = {}
    for idx in range(25):
        name = f"test_mod_{idx:02d}.py"
        (tests_dir / name).write_text("def test_ok(): pass\n", encoding="utf-8")
        # Deliberate ties across durations to exercise tie-breaking.
        durations[f"tests/{name}"] = float((idx % 5) * 4 + 1)

    dur_file = tmp_path / "durations.json"
    dur_file.write_text(json.dumps(durations), encoding="utf-8")

    outputs: list[str] = []
    for seed in ("0", "1", "42", "1337", "999999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPT_PATH),
                "plan-shards",
                "--tests-dir",
                str(tests_dir),
                "--shards",
                "4",
                "--durations",
                str(dur_file),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        outputs.append(proc.stdout)

    assert len(set(outputs)) == 1


def test_plan_shards_bounds_and_hostile_durations_rejected(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_one.py").write_text("", encoding="utf-8")
    (tests_dir / "helper.py").write_text("", encoding="utf-8")

    for bad_shards in ("0", "-2", "65"):
        code, out = _run_cli("plan-shards", "--tests-dir", str(tests_dir), "--shards", bad_shards)
        assert code == 1
        assert out["reason"] == "out_of_bounds"

    # Relative key lookup (without tests/ prefix) works cleanly.
    rel_dur = tmp_path / "rel_dur.json"
    rel_dur.write_text(json.dumps({"test_one.py": 9.5}), encoding="utf-8")
    plan = mr.plan_shards_for_dir(tests_dir, shards=1, durations_path=rel_dur)
    assert math.isclose(plan.total_estimated_s, 9.5)

    # Hostile durations: bool, NaN, negative, duplicate keys all fail closed.
    for name, raw_text in (
        ("bool", '{"tests/test_one.py": true}'),
        ("nan", '{"tests/test_one.py": NaN}'),
        ("neg", '{"tests/test_one.py": -1.0}'),
        ("dup", '{"tests/test_one.py": 1.0, "tests/test_one.py": 2.0}'),
    ):
        bad_file = tmp_path / f"bad_{name}.json"
        bad_file.write_text(raw_text, encoding="utf-8")
        with pytest.raises(mr.MetalReceiptError):
            mr.plan_shards_for_dir(tests_dir, shards=1, durations_path=bad_file)

    # Symlinked test file inside tests_dir rejected fail-closed.
    outside = tmp_path / "outside.py"
    outside.write_text("", encoding="utf-8")
    (tests_dir / "test_sym.py").symlink_to(outside)
    with pytest.raises(mr.ShardPlanError) as exc_sym:
        mr.plan_shards_for_dir(tests_dir, shards=1)
    assert exc_sym.value.reason == "symlink_rejected"


# ---------------------------------------------------------------------------
# Pure read-only git merge-tree conflict pre-flight checker
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "tester")
    _git(repo, "config", "user.email", "tester@example.com")
    (repo / "shared.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (repo / "alpha.py").write_text("alpha = 1\n", encoding="utf-8")
    (repo / "beta.py").write_text("beta = 1\n", encoding="utf-8")
    (repo / "remove_me.py").write_text("keep = True\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo


def _snapshot_repo_state(repo: Path) -> tuple[str, str, list[str], dict[str, bytes]]:
    head = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain")
    objects = sorted(
        p.relative_to(repo / ".git" / "objects").as_posix()
        for p in (repo / ".git" / "objects").rglob("*")
        if p.is_file()
    )
    worktree = {
        p.relative_to(repo).as_posix(): p.read_bytes()
        for p in sorted(repo.rglob("*"))
        if p.is_file() and ".git" not in p.parts
    }
    return head, status, objects, worktree


def test_check_merge_train_clean_batch_and_strict_read_only(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)

    _git(repo, "checkout", "-b", "pr-alpha", "main")
    (repo / "alpha.py").write_text("alpha = 2\n", encoding="utf-8")
    _git(repo, "commit", "-am", "update alpha")

    _git(repo, "checkout", "-b", "pr-beta", "main")
    (repo / "beta.py").write_text("beta = 2\n", encoding="utf-8")
    _git(repo, "commit", "-am", "update beta")

    _git(repo, "checkout", "main")
    # Dirty the working tree + add untracked file to prove zero mutation.
    (repo / "shared.py").write_text("dirty uncommitted edit\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("do not touch\n", encoding="utf-8")
    before = _snapshot_repo_state(repo)

    code, out = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "pr-alpha,pr-beta",
    )
    after = _snapshot_repo_state(repo)

    assert code == 0
    assert out["all_clean"] is True
    assert out["clean_batch"] == ["pr-alpha", "pr-beta"]
    assert out["serial_staging"] == []
    assert out["colliding_files"] == []
    assert out["pairwise_conflicts"] == []
    assert len(out["final_tree_oid"]) == 40
    # Strict read-only invariant: HEAD, status, working files, and .git/objects unchanged.
    assert after == before


def test_check_merge_train_detects_colliding_files_and_serial_staging(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)

    _git(repo, "checkout", "-b", "pr-1", "main")
    (repo / "shared.py").write_text("line1-from-pr1\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "pr1 edits shared")

    _git(repo, "checkout", "-b", "pr-2", "main")
    (repo / "shared.py").write_text("line1-from-pr2\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "pr2 edits shared")

    _git(repo, "checkout", "-b", "pr-3", "main")
    (repo / "beta.py").write_text("beta = 99\n", encoding="utf-8")
    _git(repo, "commit", "-am", "pr3 edits beta")

    _git(repo, "checkout", "main")
    before = _snapshot_repo_state(repo)

    code, out = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "pr-1,pr-2,pr-3",
    )
    after = _snapshot_repo_state(repo)

    assert code == 1
    assert out["all_clean"] is False
    assert out["clean_batch"] == ["pr-1", "pr-3"]
    assert out["serial_staging"] == ["pr-2"]
    assert out["colliding_files"] == ["shared.py"]
    assert len(out["train_conflicts"]) == 1
    assert out["train_conflicts"][0]["branch"] == "pr-2"
    assert out["train_conflicts"][0]["conflicting_files"] == ["shared.py"]
    assert len(out["pairwise_conflicts"]) == 1
    assert out["pairwise_conflicts"][0]["branch_a"] == "pr-1"
    assert out["pairwise_conflicts"][0]["branch_b"] == "pr-2"
    assert out["pairwise_conflicts"][0]["conflicting_files"] == ["shared.py"]
    assert after == before


def test_check_merge_train_detects_base_and_modify_delete_conflicts(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)

    # Branch off older main before main moves forward.
    _git(repo, "checkout", "-b", "pr-stale", "main")
    (repo / "shared.py").write_text("stale-edit\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "stale edit")

    _git(repo, "checkout", "main")
    (repo / "shared.py").write_text("main-edit\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "main advances")

    # Modify vs delete conflict between two fresh branches.
    _git(repo, "checkout", "-b", "pr-mod", "main")
    (repo / "remove_me.py").write_text("keep = False\n", encoding="utf-8")
    _git(repo, "commit", "-am", "modify remove_me")

    _git(repo, "checkout", "-b", "pr-del", "main")
    _git(repo, "rm", "remove_me.py")
    _git(repo, "commit", "-m", "delete remove_me")

    _git(repo, "checkout", "main")
    report = mr.check_merge_train(
        base_ref="main",
        branches=["pr-stale", "pr-mod", "pr-del"],
        repo_dir=repo,
    )
    assert report.all_clean is False
    assert report.clean_batch == ("pr-mod",)
    assert report.serial_staging == ("pr-stale", "pr-del")
    assert report.colliding_files == ("remove_me.py", "shared.py")


def test_check_merge_train_rejects_bad_inputs_and_bounds(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)

    # Unknown branch ref
    code, out = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "nonexistent-branch",
    )
    assert code == 1
    assert out["reason"] == "unknown_ref"

    # Duplicate branch
    with pytest.raises(mr.MergeTrainError) as exc_dup:
        mr.check_merge_train(base_ref="main", branches=["main", "main"], repo_dir=repo)
    assert exc_dup.value.reason == "duplicate_branch"

    # Ref starting with '-' rejected (no flag injection)
    with pytest.raises(mr.MergeTrainError) as exc_dash:
        mr.check_merge_train(base_ref="--all", branches=["main"], repo_dir=repo)
    assert exc_dash.value.reason == "invalid_ref"

    # Branch count bound > 32 rejected
    too_many = [f"b{i}" for i in range(mr.MAX_MERGE_BRANCHES + 1)]
    with pytest.raises(mr.MergeTrainError) as exc_many:
        mr.check_merge_train(base_ref="main", branches=too_many, repo_dir=repo)
    assert exc_many.value.reason == "out_of_bounds"

    # Timeout bounds rejected
    for bad_timeout in (0.0, -5.0, float("nan"), mr.MAX_GIT_TIMEOUT_S + 1.0):
        with pytest.raises(mr.MetalReceiptError):
            mr.check_merge_train(
                base_ref="main",
                branches=["main"],
                repo_dir=repo,
                timeout_s=bad_timeout,
            )


def test_check_merge_train_works_on_linked_git_worktree(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)
    _git(repo, "checkout", "-b", "wt-a", "main")
    (repo / "alpha.py").write_text("alpha = 10\n", encoding="utf-8")
    _git(repo, "commit", "-am", "wt-a")

    _git(repo, "checkout", "-b", "wt-b", "main")
    (repo / "beta.py").write_text("beta = 20\n", encoding="utf-8")
    _git(repo, "commit", "-am", "wt-b")

    _git(repo, "checkout", "main")
    wt_dir = tmp_path / "linked-wt"
    _git(repo, "worktree", "add", "--detach", str(wt_dir), "main")
    before = _snapshot_repo_state(repo)

    report = mr.check_merge_train(
        base_ref="main",
        branches=["wt-a", "wt-b"],
        repo_dir=wt_dir,
    )
    after = _snapshot_repo_state(repo)
    assert report.all_clean is True
    assert report.clean_batch == ("wt-a", "wt-b")
    assert after == before
