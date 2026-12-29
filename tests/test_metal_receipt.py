"""Tests for scripts/metal_receipt.py (P2-CI-01)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import stat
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
DEFAULT_DURATION_S = 330.0


def _sample_stages(
    *, fail_stage: str | None = None, include_test: bool = True
) -> dict[str, dict[str, object]]:
    stages: dict[str, dict[str, object]] = {
        "lint": {
            "exit_code": 0,
            "duration_s": 8.5,
            "digest": mr.digest_stage_output("lint ok"),
        },
        "types": {
            "exit_code": 0,
            "duration_s": 14.0,
            "digest": mr.digest_stage_output("types ok"),
        },
        "quint": {
            "exit_code": 0,
            "duration_s": 24.0,
            "digest": mr.digest_stage_output("quint ok"),
        },
        "arch": {
            "exit_code": 0,
            "duration_s": 3.5,
            "digest": mr.digest_stage_output("arch ok"),
        },
        "docs": {
            "exit_code": 0,
            "duration_s": 2.0,
            "digest": mr.digest_stage_output("docs ok"),
        },
        "locks": {
            "exit_code": 0,
            "duration_s": 1.5,
            "digest": mr.digest_stage_output("locks ok"),
        },
    }
    if include_test:
        stages["test"] = {
            "exit_code": 0,
            "duration_s": 180.25,
            "digest": mr.digest_stage_output("test ok"),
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
    duration_s: float = DEFAULT_DURATION_S,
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
        stages=_sample_stages(include_test=(mode != "fast")) if stages is None else stages,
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
        require_stages=list(mr.REQUIRED_STAGES_BY_MODE[mode]),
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
        str(DEFAULT_DURATION_S),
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
        ",".join(mr.SWARMLAB_GATE_STAGES),
    )
    assert v_code == 0
    assert v_out["ok"] is True
    assert v_out["status"] == "verified"
    assert v_out["receipt_digest"] == write_out["receipt_digest"]
    assert v_out["required_stages"] == sorted(mr.SWARMLAB_GATE_STAGES)


@pytest.mark.parametrize(
    ("field", "mutated"),
    [
        ("head_sha", OTHER_SHA),
        ("base_sha", OTHER_SHA),
        ("mode", "fast"),
        ("host", "tampered-host"),
        ("started_at", "2026-12-29T10:00:01+00:00"),
        ("finished_at", "2026-12-29T10:05:31+00:00"),
        ("duration_s", 330.25),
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
    stages["test"]["digest"] = "f" * 64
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
    failed = _make_receipt(stages=_sample_stages(fail_stage="test"))
    assert failed.verdict == "FAILED"
    assert failed.failed_stages == ("test",)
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
        "hygiene,test",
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
    raw = json.dumps(_make_receipt().to_dict()).replace("330.0", bad_token, 1)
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
    c5["stages"]["test"]["exit_code"] = False
    cases.append(("stage_exit_bool", c5, "invalid_int"))

    c6 = json.loads(json.dumps(base))
    c6["stages"]["test"]["duration_s"] = True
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
    extra_stage["stages"]["lint"]["extra"] = 1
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

    # Non-UTC offset and Z suffix accepted (span = 60s, matching duration_s=60.0)
    offset_receipt = _make_receipt(
        started_at="2026-12-29T05:00:00-05:00",
        finished_at="2026-12-29T10:01:00Z",
        duration_s=60.0,
        stages={
            name: {
                "exit_code": 0,
                "duration_s": 10.0,
                "digest": mr.digest_stage_output(f"{name} ok"),
            }
            for name in mr.SWARMLAB_GATE_STAGES
        },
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


def _snapshot_worktree_state(wt_dir: Path) -> tuple[str, str, dict[str, bytes]]:
    head = _git(wt_dir, "rev-parse", "HEAD")
    status = _git(wt_dir, "status", "--porcelain")
    files = {
        p.relative_to(wt_dir).as_posix(): p.read_bytes()
        for p in sorted(wt_dir.rglob("*"))
        if p.is_file() and p.name != ".git"
    }
    return head, status, files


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
    # Dirty the linked worktree as well to prove zero mutation on linked checkout.
    (wt_dir / "shared.py").write_text("wt uncommitted edit\n", encoding="utf-8")
    (wt_dir / "wt_untracked.txt").write_text("keep untouched\n", encoding="utf-8")

    before_main = _snapshot_repo_state(repo)
    before_wt = _snapshot_worktree_state(wt_dir)

    report = mr.check_merge_train(
        base_ref="main",
        branches=["wt-a", "wt-b"],
        repo_dir=wt_dir,
    )
    after_main = _snapshot_repo_state(repo)
    after_wt = _snapshot_worktree_state(wt_dir)
    assert report.all_clean is True
    assert report.clean_batch == ("wt-a", "wt-b")
    assert after_main == before_main
    assert after_wt == before_wt


# ---------------------------------------------------------------------------
# Round 1 hardening regression tests (P1 + P2 + P3)
# ---------------------------------------------------------------------------


def test_required_stages_by_mode_aligned_with_gate_and_enforced_by_default(
    tmp_path: Path,
) -> None:
    # Stage tables must stay aligned with scripts/gate.py.
    gate_keys = set(gate._gate_commands().keys())
    assert set(mr.SWARMLAB_GATE_STAGES) == gate_keys
    assert set(mr.SWARMLAB_STATIC_STAGES) == gate_keys - {"test"}
    assert mr.REQUIRED_STAGES_BY_MODE["full"] == mr.SWARMLAB_GATE_STAGES
    assert mr.REQUIRED_STAGES_BY_MODE["seq"] == mr.SWARMLAB_GATE_STAGES
    assert mr.REQUIRED_STAGES_BY_MODE["fast"] == mr.SWARMLAB_STATIC_STAGES

    # mode="full" containing only "lint" MUST be rejected by default without --require-stages.
    lint_only = {
        "lint": {
            "exit_code": 0,
            "duration_s": 5.0,
            "digest": mr.digest_stage_output("lint ok"),
        }
    }
    incomplete_full = _make_receipt(
        mode="full",
        duration_s=10.0,
        started_at="2026-12-29T10:00:00+00:00",
        finished_at="2026-12-29T10:00:10+00:00",
        stages=lint_only,
    )
    full_path = tmp_path / "incomplete_full.json"
    mr.write_receipt_atomic(full_path, incomplete_full)
    code, out = _run_cli("verify", "--receipt", str(full_path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["reason"] == "missing_required_stages"

    # Passing --require-stages lint CANNOT weaken mode="full" defaults.
    code_w, out_w = _run_cli(
        "verify",
        "--receipt",
        str(full_path),
        "--expected-sha",
        HEAD_SHA,
        "--require-stages",
        "lint",
    )
    assert code_w == 1
    assert out_w["reason"] == "missing_required_stages"

    # mode="seq" missing "test" is rejected by default.
    incomplete_seq = _make_receipt(mode="seq", stages=_sample_stages(include_test=False))
    seq_path = tmp_path / "incomplete_seq.json"
    mr.write_receipt_atomic(seq_path, incomplete_seq)
    with pytest.raises(mr.MetalReceiptError) as exc_seq:
        mr.verify_receipt_file(seq_path, expected_sha=HEAD_SHA)
    assert exc_seq.value.reason == "missing_required_stages"

    # mode="fast" containing only "lint" is rejected by default, while all static stages pass.
    incomplete_fast = _make_receipt(
        mode="fast",
        duration_s=10.0,
        started_at="2026-12-29T10:00:00+00:00",
        finished_at="2026-12-29T10:00:10+00:00",
        stages=lint_only,
    )
    fast_bad_path = tmp_path / "incomplete_fast.json"
    mr.write_receipt_atomic(fast_bad_path, incomplete_fast)
    with pytest.raises(mr.MetalReceiptError) as exc_fast:
        mr.verify_receipt_file(fast_bad_path, expected_sha=HEAD_SHA)
    assert exc_fast.value.reason == "missing_required_stages"

    complete_fast = _make_receipt(mode="fast", stages=_sample_stages(include_test=False))
    fast_ok_path = tmp_path / "complete_fast.json"
    mr.write_receipt_atomic(fast_ok_path, complete_fast)
    assert mr.verify_receipt_file(fast_ok_path, expected_sha=HEAD_SHA).mode == "fast"


def test_duration_cross_checks_and_parallel_stages_sum_gt_wall(tmp_path: Path) -> None:
    # Parallel stages summing > wall time are allowed when each individual stage <= wall + tol.
    parallel_stages = {
        name: {
            "exit_code": 0,
            "duration_s": 55.0,
            "digest": mr.digest_stage_output(f"{name} ok"),
        }
        for name in mr.SWARMLAB_GATE_STAGES
    }
    # 7 stages * 55s = 385s sum, but wall span is 60s and each stage is 55s <= 65s.
    ok_parallel = _make_receipt(
        started_at="2026-12-29T10:00:00+00:00",
        finished_at="2026-12-29T10:01:00+00:00",
        duration_s=60.0,
        stages=parallel_stages,
    )
    p_ok = tmp_path / "parallel.json"
    mr.write_receipt_atomic(p_ok, ok_parallel)
    assert mr.verify_receipt_file(p_ok, expected_sha=HEAD_SHA).verdict == "PASSED"

    # duration_s diverging from (finished_at - started_at) > tolerance fails in build & parse.
    with pytest.raises(mr.MetalReceiptError) as exc_span:
        _make_receipt(
            started_at="2026-12-29T10:00:00+00:00",
            finished_at="2026-12-29T10:01:00+00:00",
            duration_s=60.0 + mr.DURATION_SPAN_TOLERANCE_S + 1.0,
            stages=parallel_stages,
        )
    assert exc_span.value.reason == "duration_span_mismatch"

    # Even with recomputed digest, parser rejects duration_span_mismatch.
    forged_span = ok_parallel.to_dict()
    forged_span["duration_s"] = 10.0
    forged_span["receipt_digest"] = mr.compute_receipt_digest(
        {k: v for k, v in forged_span.items() if k != "receipt_digest"}
    )
    p_span = tmp_path / "forged_span.json"
    p_span.write_text(json.dumps(forged_span), encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc_parse_span:
        mr.verify_receipt_file(p_span, expected_sha=HEAD_SHA)
    assert exc_parse_span.value.reason == "duration_span_mismatch"

    # Single stage duration > max(duration_s, span_s) + tolerance fails in build & parse.
    bad_stage = json.loads(json.dumps(parallel_stages))
    bad_stage["test"]["duration_s"] = 60.0 + mr.DURATION_SPAN_TOLERANCE_S + 1.0
    with pytest.raises(mr.MetalReceiptError) as exc_stage:
        _make_receipt(
            started_at="2026-12-29T10:00:00+00:00",
            finished_at="2026-12-29T10:01:00+00:00",
            duration_s=60.0,
            stages=bad_stage,
        )
    assert exc_stage.value.reason == "stage_duration_exceeds_wall"

    forged_stage = ok_parallel.to_dict()
    cast(dict[str, dict[str, object]], forged_stage["stages"])["test"]["duration_s"] = 999.0
    forged_stage["receipt_digest"] = mr.compute_receipt_digest(
        {k: v for k, v in forged_stage.items() if k != "receipt_digest"}
    )
    p_stage = tmp_path / "forged_stage_dur.json"
    p_stage.write_text(json.dumps(forged_stage), encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc_parse_stage:
        mr.verify_receipt_file(p_stage, expected_sha=HEAD_SHA)
    assert exc_parse_stage.value.reason == "stage_duration_exceeds_wall"


def test_failed_stages_mismatch_duplicates_and_unjustified_failed_verdict(tmp_path: Path) -> None:
    def _seal(data: dict[str, object]) -> Path:
        body = {k: v for k, v in data.items() if k != "receipt_digest"}
        data["receipt_digest"] = mr.compute_receipt_digest(body)
        path = tmp_path / f"case_{len(list(tmp_path.iterdir()))}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    # 1. failed_stages missing a failing stage.
    failed = _make_receipt(stages=_sample_stages(fail_stage="test")).to_dict()
    missing_failed = dict(failed)
    missing_failed["failed_stages"] = []
    with pytest.raises(mr.MetalReceiptError) as exc1:
        mr.parse_and_validate_receipt(_seal(missing_failed).read_bytes())
    assert exc1.value.reason == "inconsistent_failed_stages"

    # 2. failed_stages listing a passing stage.
    extra_failed = dict(failed)
    extra_failed["failed_stages"] = ["lint", "test"]
    with pytest.raises(mr.MetalReceiptError) as exc2:
        mr.parse_and_validate_receipt(_seal(extra_failed).read_bytes())
    assert exc2.value.reason == "inconsistent_failed_stages"

    # 3. Duplicate entries in failed_stages.
    dup_failed = dict(failed)
    dup_failed["failed_stages"] = ["test", "test"]
    with pytest.raises(mr.MetalReceiptError) as exc3:
        mr.parse_and_validate_receipt(_seal(dup_failed).read_bytes())
    assert exc3.value.reason == "inconsistent_failed_stages"

    # 4. Unsorted failed_stages.
    both_stages = _sample_stages(fail_stage="test")
    both_stages["lint"]["exit_code"] = 1
    both = _make_receipt(stages=both_stages).to_dict()
    unsorted_failed = dict(both)
    unsorted_failed["failed_stages"] = ["test", "lint"]
    with pytest.raises(mr.MetalReceiptError) as exc4:
        mr.parse_and_validate_receipt(_seal(unsorted_failed).read_bytes())
    assert exc4.value.reason == "inconsistent_failed_stages"

    # 5. verdict="FAILED" with no failed stage and tree_dirty=False rejected.
    passed = _make_receipt().to_dict()
    unjustified_failed = dict(passed)
    unjustified_failed["verdict"] = "FAILED"
    with pytest.raises(mr.MetalReceiptError) as exc5:
        mr.parse_and_validate_receipt(_seal(unjustified_failed).read_bytes())
    assert exc5.value.reason == "inconsistent_verdict"


def test_digest_domain_separation_and_integrity_disclaimer() -> None:
    payload = {"a": 1, "b": "x"}
    d1 = mr.canonical_domain_sha256("domain-alpha/v1", payload)
    d2 = mr.canonical_domain_sha256("domain-beta/v1", payload)
    assert d1 != d2

    receipt = _make_receipt()
    raw_sha = hashlib.sha256(mr.canonical_json_bytes(receipt.body_dict())).hexdigest()
    assert receipt.receipt_digest != raw_sha
    assert receipt.receipt_digest == mr.canonical_domain_sha256(
        mr.RECEIPT_DIGEST_DOMAIN, receipt.body_dict()
    )

    # Length-prefixed stdout/stderr framing prevents boundary ambiguity.
    assert mr.digest_stage_output("ab", "c") != mr.digest_stage_output("a", "bc")

    # Module docstring and CLI help must clearly state unkeyed integrity digest semantics.
    assert "unkeyed" in (mr.__doc__ or "").lower()
    help_text = mr.build_parser().format_help().lower()
    assert "unkeyed" in help_text
    assert "not a cryptographic signature" in help_text


def test_parent_symlink_rejected_for_verify_write_and_plan_shards(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)

    real_receipt = real_dir / "receipt.json"
    mr.write_receipt_atomic(real_receipt, _make_receipt())

    with pytest.raises(mr.MetalReceiptError) as exc_v:
        mr.verify_receipt_file(sym_parent / "receipt.json", expected_sha=HEAD_SHA)
    assert exc_v.value.reason == "symlink_rejected"

    with pytest.raises(mr.MetalReceiptError) as exc_w:
        mr.write_receipt_atomic(sym_parent / "new_receipt.json", _make_receipt())
    assert exc_w.value.reason == "symlink_rejected"

    (real_dir / "test_sample.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    with pytest.raises(mr.MetalReceiptError) as exc_p:
        mr.plan_shards_for_dir(sym_parent, shards=1)
    assert exc_p.value.reason == "symlink_rejected"


@pytest.mark.parametrize("fail_point", ["write", "fsync", "replace"])
def test_atomic_write_cleans_up_temp_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_point: str
) -> None:
    target = tmp_path / "receipt.json"
    data = b'{"ok":true}\n'

    if fail_point == "write":
        real_fdopen = os.fdopen

        class _FailingHandle:
            def __init__(self, wrapped: Any) -> None:
                self._wrapped = wrapped

            def __enter__(self) -> _FailingHandle:
                self._wrapped.__enter__()
                return self

            def __exit__(self, *args: object) -> None:
                self._wrapped.__exit__(*args)

            def write(self, _buf: bytes) -> int:
                raise OSError(28, "No space left on device")

            def flush(self) -> None:
                self._wrapped.flush()

            def fileno(self) -> int:
                return int(self._wrapped.fileno())

        def failing_fdopen(fd: int, mode: str = "r") -> _FailingHandle:
            return _FailingHandle(real_fdopen(fd, mode))

        monkeypatch.setattr(os, "fdopen", failing_fdopen)
    elif fail_point == "fsync":

        def failing_fsync(_fd: int) -> None:
            raise OSError(5, "I/O error")

        monkeypatch.setattr(os, "fsync", failing_fsync)
    elif fail_point == "replace":

        def failing_replace(_src: object, _dst: object) -> None:
            raise OSError(13, "Permission denied")

        monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(mr.MetalReceiptError) as exc:
        mr.write_file_atomic(target, data)
    assert exc.value.reason == "io_error"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("digits", [400, 5000])
def test_oversized_json_integers_rejected_as_structured_json(tmp_path: Path, digits: int) -> None:
    huge_int = "9" * digits

    # 1. Receipt JSON with 400-digit / 5000-digit duration_s via CLI -> exit 1 JSON, no traceback.
    raw_receipt = json.dumps(_make_receipt().to_dict()).replace("330.0", huge_int, 1)
    r_path = tmp_path / f"huge_{digits}.json"
    r_path.write_text(raw_receipt, encoding="utf-8")
    code, out = _run_cli("verify", "--receipt", str(r_path), "--expected-sha", HEAD_SHA)
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "number_out_of_range"

    # 2. Durations JSON with 400-digit / 5000-digit int via plan-shards CLI.
    tests_dir = tmp_path / f"tests_{digits}"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text("", encoding="utf-8")
    d_path = tmp_path / f"dur_{digits}.json"
    d_path.write_text(f'{{"tests_{digits}/test_a.py": {huge_int}}}', encoding="utf-8")
    p_code, p_out = _run_cli(
        "plan-shards", "--tests-dir", str(tests_dir), "--shards", "1", "--durations", str(d_path)
    )
    assert p_code == 1
    assert p_out["ok"] is False
    assert p_out["reason"] == "number_out_of_range"

    # 3. Direct Python API calls with 10**digits must not raise raw OverflowError/ValueError.
    with pytest.raises(mr.MetalReceiptError) as exc_f:
        mr._require_finite_nonneg_float(10**digits, "duration_s")
    assert exc_f.value.reason == "out_of_bounds"
    with pytest.raises(mr.MetalReceiptError) as exc_i:
        mr._require_strict_int(10**digits, "shards", min_val=1, max_val=64)
    assert exc_i.value.reason == "out_of_bounds"


def test_os_errors_return_structured_json_rejections(tmp_path: Path) -> None:
    stages_json = json.dumps(_sample_stages())

    # 1. Overlong filename (>255 bytes on Linux) on both verify and write.
    overlong = tmp_path / ("x" * 300 + ".json")
    v_code, v_out = _run_cli("verify", "--receipt", str(overlong), "--expected-sha", HEAD_SHA)
    assert v_code == 1
    assert v_out["reason"] == "io_error"

    w_code, w_out = _run_cli(
        "write",
        "--output",
        str(overlong),
        "--head-sha",
        HEAD_SHA,
        "--base-sha",
        BASE_SHA,
        "--mode",
        "full",
        "--shards",
        "14",
        "--stages-json",
        stages_json,
    )
    assert w_code == 1
    assert w_out["reason"] == "io_error"

    # 2. File used as parent directory.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    f_code, f_out = _run_cli(
        "write",
        "--output",
        str(blocker / "receipt.json"),
        "--head-sha",
        HEAD_SHA,
        "--base-sha",
        BASE_SHA,
        "--mode",
        "full",
        "--shards",
        "14",
        "--stages-json",
        stages_json,
    )
    assert f_code == 1
    assert f_out["reason"] == "io_error"

    # 3. Unwritable output directory (skip only if running as root).
    if os.geteuid() != 0:
        ro_dir = tmp_path / "readonly_dir"
        ro_dir.mkdir()
        ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            ro_code, ro_out = _run_cli(
                "write",
                "--output",
                str(ro_dir / "receipt.json"),
                "--head-sha",
                HEAD_SHA,
                "--base-sha",
                BASE_SHA,
                "--mode",
                "full",
                "--shards",
                "14",
                "--stages-json",
                stages_json,
            )
            assert ro_code == 1
            assert ro_out["reason"] == "io_error"
        finally:
            ro_dir.chmod(0o755)


def test_plan_shards_unreadable_subdir_non_empty_shards_discovery_and_unknown_keys(
    tmp_path: Path,
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text("", encoding="utf-8")
    # Subdir named ".build" must NOT be silently skipped (matches gate.py rglob).
    hidden_sub = tests_dir / ".build"
    hidden_sub.mkdir()
    (hidden_sub / "test_in_build.py").write_text("", encoding="utf-8")

    # Reject shards > len(files) so no empty shard can be emitted.
    code_many, out_many = _run_cli("plan-shards", "--tests-dir", str(tests_dir), "--shards", "3")
    assert code_many == 1
    assert out_many["reason"] == "too_many_shards"

    # Discovery includes .build/test_in_build.py and reports unknown_duration_keys.
    dur_file = tmp_path / "durs.json"
    dur_file.write_text(
        json.dumps(
            {
                "tests/test_a.py": 5.0,
                "tests/test_stale_removed.py": 99.0,
            }
        ),
        encoding="utf-8",
    )
    plan = mr.plan_shards_for_dir(tests_dir, shards=2, durations_path=dur_file)
    discovered = sorted(f for s in plan.shards for f in s.files)
    assert discovered == ["tests/.build/test_in_build.py", "tests/test_a.py"]
    assert plan.unknown_duration_keys == ("tests/test_stale_removed.py",)
    assert plan.to_dict()["unknown_duration_keys"] == ["tests/test_stale_removed.py"]

    # Unreadable (chmod 000) subdirectory must fail closed instead of dropping tests.
    if os.geteuid() != 0:
        locked = tests_dir / "locked_sub"
        locked.mkdir()
        (locked / "test_hidden.py").write_text("", encoding="utf-8")
        locked.chmod(0o000)
        try:
            u_code, u_out = _run_cli("plan-shards", "--tests-dir", str(tests_dir), "--shards", "1")
            assert u_code == 1
            assert u_out["reason"] == "unreadable_tests_dir"
        finally:
            locked.chmod(0o755)


def test_check_merge_train_isolates_object_dir_before_resolving_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_sample_repo(tmp_path)
    _git(repo, "checkout", "-b", "br-a", "main")
    (repo / "alpha.py").write_text("alpha = 7\n", encoding="utf-8")
    _git(repo, "commit", "-am", "br-a")
    _git(repo, "checkout", "main")

    calls: list[tuple[list[str], dict[str, str]]] = []
    real_run_git = mr._run_git

    def spy_run_git(
        args: Any,
        *,
        repo_dir: Path,
        env: Mapping[str, str],
        timeout_s: float,
        extra_git_args: Any = (),
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append((list(args), dict(env)))
        return real_run_git(
            args,
            repo_dir=repo_dir,
            env=env,
            timeout_s=timeout_s,
            extra_git_args=extra_git_args,
        )

    monkeypatch.setattr(mr, "_run_git", spy_run_git)
    report = mr.check_merge_train(base_ref="main", branches=["br-a"], repo_dir=repo)
    assert report.all_clean is True

    # Every commit/tree rev-parse call must ALREADY have isolated GIT_OBJECT_DIRECTORY
    # and disabled lazy-fetch / global+system git config.
    verify_calls = [(a, e) for a, e in calls if a[:2] == ["rev-parse", "--verify"]]
    assert len(verify_calls) >= 3
    real_objects = str((repo / ".git" / "objects").resolve())
    for _args, env in verify_calls:
        assert "GIT_OBJECT_DIRECTORY" in env
        assert env["GIT_OBJECT_DIRECTORY"] != real_objects
        assert real_objects in env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES", "")
        assert env.get("GIT_NO_LAZY_FETCH") == "1"
        assert env.get("GIT_CONFIG_NOSYSTEM") == "1"
        assert env.get("GIT_CONFIG_GLOBAL") == os.devnull


def test_check_merge_train_neutralizes_custom_merge_drivers(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)
    marker = tmp_path / "driver_pwned_marker"

    _git(repo, "config", "merge.evil.name", "evil custom merge driver")
    _git(repo, "config", "merge.evil.driver", f"touch {marker}")
    _git(repo, "config", "merge.eq=drv.driver", f"touch {marker}")
    _git(repo, "config", "merge.default", "evil")
    (repo / ".gitattributes").write_text("shared.py merge=evil\n", encoding="utf-8")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-m", "add gitattributes with custom merge driver")

    _git(repo, "checkout", "-b", "drv-1", "main")
    (repo / "shared.py").write_text("drv1\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "drv1")

    _git(repo, "checkout", "-b", "drv-2", "main")
    (repo / "shared.py").write_text("drv2\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "drv2")

    _git(repo, "checkout", "main")

    # Tracked .gitattributes + repo merge.*.driver + merge.default=evil are neutralized.
    report = mr.check_merge_train(base_ref="main", branches=["drv-1", "drv-2"], repo_dir=repo)
    assert not marker.exists(), "custom merge driver must NEVER execute"
    assert report.all_clean is False
    assert report.serial_staging == ("drv-2",)
    assert "shared.py" in report.colliding_files

    # .git/info/attributes setting a merge driver fails closed before merge-tree runs.
    (repo / ".git" / "info" / "attributes").write_text("shared.py merge=evil\n", encoding="utf-8")
    with pytest.raises(mr.MergeTrainError) as exc_info:
        mr.check_merge_train(base_ref="main", branches=["drv-1", "drv-2"], repo_dir=repo)
    assert exc_info.value.reason == "unsafe_git_attributes"
    assert not marker.exists(), "custom merge driver must NEVER execute"


def test_check_merge_train_rejects_info_attributes_merge_union(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)
    (repo / "notes.txt").write_text("header\nshared-line\nfooter\n", encoding="utf-8")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-m", "add notes.txt")

    _git(repo, "checkout", "-b", "txt-a", "main")
    (repo / "notes.txt").write_text("header\nfrom-a\nfooter\n", encoding="utf-8")
    _git(repo, "commit", "-am", "txt-a")

    _git(repo, "checkout", "-b", "txt-b", "main")
    (repo / "notes.txt").write_text("header\nfrom-b\nfooter\n", encoding="utf-8")
    _git(repo, "commit", "-am", "txt-b")
    _git(repo, "checkout", "main")

    info_attrs = repo / ".git" / "info" / "attributes"

    # Built-in merge=union in .git/info/attributes would silently mask the conflict;
    # check-merge-train must fail closed instead of reporting all_clean: true.
    info_attrs.write_text("*.txt merge=union\n", encoding="utf-8")
    code, out = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "txt-a,txt-b",
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "unsafe_git_attributes"

    # Also reject merge, -merge, !merge, quoted patterns, and attribute macros.
    for rule in (
        "*.txt merge\n",
        "*.txt -merge\n",
        "*.txt !merge\n",
        '"my notes.txt" text merge=union\n',
        "[attr]myunion merge=union\n",
        "[attr]merge -text\n",
    ):
        info_attrs.write_text(rule, encoding="utf-8")
        with pytest.raises(mr.MergeTrainError) as exc_rule:
            mr.check_merge_train(base_ref="main", branches=["txt-a", "txt-b"], repo_dir=repo)
        assert exc_rule.value.reason == "unsafe_git_attributes", f"rule not rejected: {rule!r}"

    # Symlinked .git/info/attributes must fail closed.
    target = tmp_path / "external_attrs"
    target.write_text("*.txt text\n", encoding="utf-8")
    info_attrs.unlink()
    info_attrs.symlink_to(target)
    with pytest.raises(mr.MergeTrainError) as exc_sym:
        mr.check_merge_train(base_ref="main", branches=["txt-a", "txt-b"], repo_dir=repo)
    assert exc_sym.value.reason == "symlink_rejected"
    info_attrs.unlink()

    # Comments and harmless non-merge attributes are allowed and real conflicts
    # are still detected.
    info_attrs.write_text("# *.txt merge=union\n*.txt text eol=lf\n", encoding="utf-8")
    report = mr.check_merge_train(base_ref="main", branches=["txt-a", "txt-b"], repo_dir=repo)
    assert report.all_clean is False
    assert report.serial_staging == ("txt-b",)
    assert "notes.txt" in report.colliding_files


def test_check_merge_train_rejects_info_attributes_whitespace_and_quote_bypasses(
    tmp_path: Path,
) -> None:
    repo = _init_sample_repo(tmp_path)
    (repo / "notes.txt").write_text("header\nshared-line\nfooter\n", encoding="utf-8")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-m", "add notes.txt")

    _git(repo, "checkout", "-b", "txt-a", "main")
    (repo / "notes.txt").write_text("header\nfrom-a\nfooter\n", encoding="utf-8")
    _git(repo, "commit", "-am", "txt-a")

    _git(repo, "checkout", "-b", "txt-b", "main")
    (repo / "notes.txt").write_text("header\nfrom-b\nfooter\n", encoding="utf-8")
    _git(repo, "commit", "-am", "txt-b")
    _git(repo, "checkout", "main")

    info_attrs = repo / ".git" / "info" / "attributes"

    bypass_payloads: list[tuple[str, bytes]] = [
        ("inline_cr", b"*.txt\rmerge=union\n"),
        ("attr_then_cr", b"*.txt text\rmerge=union\n"),
        ("form_feed", b"*.txt foo=bar\x0c merge=union\n"),
        ("vertical_tab", b"*.txt foo=bar\x0b merge=union\n"),
        ("nel_u0085", "*.txt foo=bar\u0085 merge=union\n".encode()),
        ("line_sep_u2028", "*.txt foo=bar\u2028 merge=union\n".encode()),
        ("invalid_c_quote_middle", b'"\\q* merge=union foo=x"\n'),
        ("invalid_c_quote_end", b'"\\q* foo=x merge=union"\n'),
        ("adjacent_quoted_merge", b'"*.txt"merge=union\n'),
        ("adjacent_octal_quoted_merge", b'"\\052.txt"merge=union\n'),
        ("custom_macro_without_merge", b"[attr]custom text\n"),
        ("nul_byte", b"*.txt\x00text\n"),
        ("invalid_utf8", b"\xff*.txt text\n"),
    ]
    for label, payload in bypass_payloads:
        info_attrs.write_bytes(payload)
        with pytest.raises(mr.MergeTrainError) as exc_info:
            mr.check_merge_train(base_ref="main", branches=["txt-a", "txt-b"], repo_dir=repo)
        assert exc_info.value.reason == "unsafe_git_attributes", f"bypass not rejected: {label}"

    # Harmless CRLF lines (including leading UTF-8 BOM and comments) remain accepted.
    for harmless in (
        b"*.txt text\r\n",
        b"\xef\xbb\xbf# *.txt merge=union\r\n*.txt text\r\n",
    ):
        info_attrs.write_bytes(harmless)
        report = mr.check_merge_train(base_ref="main", branches=["txt-a", "txt-b"], repo_dir=repo)
        assert report.all_clean is False
        assert "notes.txt" in report.colliding_files


def test_check_merge_train_allows_symlinked_repo_but_rejects_symlinked_info_attributes(
    tmp_path: Path,
) -> None:
    repo = _init_sample_repo(tmp_path)
    _git(repo, "checkout", "-b", "br-clean", "main")
    (repo / "extra.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "extra.py")
    _git(repo, "commit", "-m", "add extra.py")
    _git(repo, "checkout", "main")

    repo_link = tmp_path / "repo-symlink"
    repo_link.symlink_to(repo)
    info_dir = repo / ".git" / "info"
    info_attrs = info_dir / "attributes"
    if info_attrs.exists():
        info_attrs.unlink()

    # 1. Symlinked --repo succeeds when info/attributes is absent.
    code_absent, out_absent = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo_link),
        "--base",
        "main",
        "--branches",
        "br-clean",
    )
    assert code_absent == 0, out_absent
    assert out_absent["all_clean"] is True
    assert out_absent["clean_batch"] == ["br-clean"]

    # 2. Symlinked --repo succeeds when info/attributes is present and harmless.
    info_attrs.write_bytes(b"*.txt text\r\n")
    code_harmless, out_harmless = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo_link),
        "--base",
        "main",
        "--branches",
        "br-clean",
    )
    assert code_harmless == 0, out_harmless
    assert out_harmless["all_clean"] is True
    assert out_harmless["clean_batch"] == ["br-clean"]

    # 3. Symlinked info/attributes inside the repo is still refused fail-closed.
    external_attrs = tmp_path / "external_attrs"
    external_attrs.write_text("*.txt text\n", encoding="utf-8")
    info_attrs.unlink()
    info_attrs.symlink_to(external_attrs)
    code_sym_file, out_sym_file = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo_link),
        "--base",
        "main",
        "--branches",
        "br-clean",
    )
    assert code_sym_file == 1
    assert out_sym_file["ok"] is False
    assert out_sym_file["reason"] == "symlink_rejected"
    info_attrs.unlink()

    # 4. Symlinked .git/info directory itself is also refused fail-closed.
    external_info_dir = tmp_path / "external_info"
    external_info_dir.mkdir()
    (external_info_dir / "attributes").write_text("*.txt text\n", encoding="utf-8")
    backup_info_dir = tmp_path / "orig_info"
    info_dir.rename(backup_info_dir)
    info_dir.symlink_to(external_info_dir)
    try:
        code_sym_dir, out_sym_dir = _run_cli(
            "check-merge-train",
            "--repo",
            str(repo_link),
            "--base",
            "main",
            "--branches",
            "br-clean",
        )
        assert code_sym_dir == 1
        assert out_sym_dir["ok"] is False
        assert out_sym_dir["reason"] == "symlink_rejected"
    finally:
        info_dir.unlink()
        backup_info_dir.rename(info_dir)


def test_write_extreme_timestamps_return_structured_out_of_bounds(tmp_path: Path) -> None:
    stages_json = json.dumps(_sample_stages())
    cases: list[list[str]] = [
        # Upper-bound overflow with explicit duration.
        ["--started-at", "9999-12-31T23:59:59Z", "--duration-s", "10"],
        # Upper-bound overflow on no-duration branch (started_dt + max_stage_dur).
        ["--started-at", "9999-12-31T23:59:59Z"],
        # Lower-bound overflow with explicit duration.
        ["--finished-at", "0001-01-01T00:00:00Z", "--duration-s", "10"],
        # Lower-bound overflow on no-duration branch (finished_dt - max_stage_dur).
        ["--finished-at", "0001-01-01T00:00:00Z"],
        # Extreme timezone offset overflowing UTC representation at upper and lower bounds.
        ["--started-at", "9999-12-31T23:59:59-02:00", "--duration-s", "1"],
        ["--finished-at", "0001-01-01T00:00:00+02:00", "--duration-s", "1"],
    ]
    for idx, extra_args in enumerate(cases):
        out_path = tmp_path / f"receipt_{idx}.json"
        code, payload = _run_cli(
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
            "--stages-json",
            stages_json,
            *extra_args,
        )
        assert code == 1, f"case {extra_args} expected exit 1, got {code}: {payload}"
        assert payload["ok"] is False
        assert payload["status"] == "rejected"
        assert payload["reason"] == "out_of_bounds"
        assert not out_path.exists()


def test_verify_help_documents_fast_mode_omits_test() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), "verify", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    help_text = proc.stdout
    assert "fast" in help_text
    assert "test" in help_text
    assert "--require-mode full" in help_text


def test_check_merge_train_rejects_colon_in_repo_path(tmp_path: Path) -> None:
    colon_parent = tmp_path / "dir:with:colon"
    colon_parent.mkdir()
    repo = _init_sample_repo(colon_parent)

    code, out = _run_cli(
        "check-merge-train",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "main",
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "invalid_repo_path"


def test_check_merge_train_stacked_branches_all_clean_semantics(tmp_path: Path) -> None:
    repo = _init_sample_repo(tmp_path)

    _git(repo, "checkout", "-b", "pr-a", "main")
    (repo / "shared.py").write_text("from-a\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "pr-a")

    _git(repo, "checkout", "-b", "pr-b", "main")
    (repo / "shared.py").write_text("from-b\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "pr-b")

    # Stacked resolution branch pr-c merges pr-a and pr-b and resolves shared.py cleanly.
    _git(repo, "checkout", "-b", "pr-c", "pr-b")
    merge_proc = subprocess.run(
        ["git", "merge", "--no-commit", "pr-a"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert merge_proc.returncode == 1  # expected conflict before resolution
    (repo / "shared.py").write_text("resolved-a-and-b\nline2\nline3\n", encoding="utf-8")
    _git(repo, "add", "shared.py")
    _git(repo, "commit", "-m", "pr-c resolves pr-a + pr-b")

    _git(repo, "checkout", "main")
    # In order [pr-b, pr-c, pr-a], the ordered merge train succeeds completely cleanly,
    # even though (pr-b, pr-a) has a pairwise conflict in isolation.
    report = mr.check_merge_train(
        base_ref="main",
        branches=["pr-b", "pr-c", "pr-a"],
        repo_dir=repo,
    )
    assert report.all_clean is True
    assert report.clean_batch == ("pr-b", "pr-c", "pr-a")
    assert report.serial_staging == ()
    assert report.train_conflicts == ()
    assert report.colliding_files == ()
    assert len(report.pairwise_conflicts) == 1
    assert report.pairwise_conflicts[0].branch_a == "pr-b"
    assert report.pairwise_conflicts[0].branch_b == "pr-a"
    assert report.pairwise_conflicts[0].conflicting_files == ("shared.py",)


def test_check_merge_train_merge_tree_error_exit_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct merge-tree error exit code and empty stdout handling.
    for rc in (2, 128):
        with pytest.raises(mr.MergeTrainError) as exc_rc:
            mr._parse_merge_tree_output(rc, b"", b"fatal: bad object")
        assert exc_rc.value.reason == "git_merge_tree_error"

    with pytest.raises(mr.MergeTrainError) as exc_empty:
        mr._parse_merge_tree_output(0, b"", b"")
    assert exc_empty.value.reason == "git_merge_tree_error"

    # 2. Subprocess timeout converted to structured MergeTrainError("git_timeout", ...).
    repo = _init_sample_repo(tmp_path)

    def fake_timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd=["git", "rev-parse"], timeout=1.0)

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    with pytest.raises(mr.MergeTrainError) as exc_to:
        mr.check_merge_train(base_ref="main", branches=["main"], repo_dir=repo, timeout_s=1.0)
    assert exc_to.value.reason == "git_timeout"
