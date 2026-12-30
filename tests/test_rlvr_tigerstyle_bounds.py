"""TigerStyle bounds, FD safety, strict JSON/numeric parsing, and atomic publish tests for RLVR."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import sqlite3
import stat
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.rlvr import (
    _bounded,
    arm_matcher,
    checkpoint_eval_diff,
    corpus_bridge,
    decontamination,
    distill,
    eval_card,
    gym_chat,
    gym_eval,
    heldout_eval_packs,
    lora_recipe_lock,
    sft_export,
    student_error_analysis,
    trace_harvester,
)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


# ---------------------------------------------------------------------------
# 1. Bounded regular-file reads, FD leak prevention, symlink & FIFO refusal
# ---------------------------------------------------------------------------


def test_bounded_read_zero_fd_leaks_on_directory_fifo_symlink_and_oversize(
    tmp_path: Path,
) -> None:
    subdir = tmp_path / "a_dir"
    subdir.mkdir()

    fifo = tmp_path / "a_fifo"
    os.mkfifo(fifo)

    target = tmp_path / "real.json"
    target.write_text('{"ok": 1}\n', encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(target)

    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "does_not_exist.json")

    big = tmp_path / "big.json"
    big.write_bytes(b"x" * 2048)

    before = _open_fd_count()

    with pytest.raises(ValueError, match="not a regular file"):
        _bounded.read_bounded_bytes(subdir, max_bytes=1024)

    with pytest.raises(ValueError, match="not a regular file"):
        _bounded.read_bounded_bytes(fifo, max_bytes=1024)

    with pytest.raises(ValueError, match="symlink"):
        _bounded.read_bounded_bytes(link, max_bytes=1024)

    with pytest.raises(ValueError, match="symlink"):
        _bounded.read_bounded_bytes(dangling, max_bytes=1024)

    with pytest.raises(ValueError, match="exceeds maximum size"):
        _bounded.read_bounded_bytes(big, max_bytes=1024)

    assert _open_fd_count() == before


def test_module_readers_refuse_directory_and_fifo_without_fd_leaks(tmp_path: Path) -> None:
    subdir = tmp_path / "dir_as_file"
    subdir.mkdir()
    fifo = tmp_path / "fifo_as_file"
    os.mkfifo(fifo)

    before = _open_fd_count()

    # eval_card._load
    with pytest.raises(eval_card.EvalCardError, match="not a regular file"):
        eval_card._load("test", subdir, 1024)
    with pytest.raises(eval_card.EvalCardError, match="not a regular file"):
        eval_card._load("test", fifo, 1024)

    # decontamination._read
    with pytest.raises(ValueError, match="unsupported file"):
        decontamination._read(subdir, decontamination._Budget())
    with pytest.raises(ValueError, match="unsupported file"):
        decontamination._read(fifo, decontamination._Budget())

    # arm_matcher._read
    with pytest.raises(ValueError, match="not a regular file"):
        arm_matcher._read(subdir, "arm", 10)
    with pytest.raises(ValueError, match="not a regular file"):
        arm_matcher._read(fifo, "arm", 10)

    # sft_export._read
    with pytest.raises(ValueError, match="not a bounded regular file"):
        sft_export._read(subdir)
    with pytest.raises(ValueError, match="not a bounded regular file"):
        sft_export._read(fifo)

    # distill.read_rows
    with pytest.raises(ValueError, match="not a regular file"):
        distill.read_rows(subdir)
    with pytest.raises(ValueError, match="not a regular file"):
        distill.read_rows(fifo)

    # student_error_analysis._read
    dummy_gym = gym_eval.Gym(sha="a" * 64, arms={}, tasks=["pack:t1"], budget=10)
    with pytest.raises(student_error_analysis.Refusal, match="expected regular file"):
        student_error_analysis._read(subdir, dummy_gym)
    with pytest.raises(student_error_analysis.Refusal, match="expected regular file"):
        student_error_analysis._read(fifo, dummy_gym)

    # trace_harvester._read_text_nofollow
    with pytest.raises(ValueError, match="not a regular file"):
        trace_harvester._read_text_nofollow(subdir)
    with pytest.raises(ValueError, match="not a regular file"):
        trace_harvester._read_text_nofollow(fifo)

    # heldout_eval_packs._read (pre-fdopen fstat size check)
    oversize = tmp_path / "huge.json"
    oversize.write_bytes(b"a" * 16)
    dir_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with pytest.raises(heldout_eval_packs.RefusedError, match="symlink or special file"):
            heldout_eval_packs._read(dir_fd, "dir_as_file", "bundle")
        with pytest.raises(heldout_eval_packs.RefusedError, match="symlink or special file"):
            heldout_eval_packs._read(dir_fd, "fifo_as_file", "bundle")
        # lora_recipe_lock._read_at
        with pytest.raises(lora_recipe_lock.Refused, match="file too large"):
            lora_recipe_lock._read_at(dir_fd, "huge.json", 8, "recipe")
        with pytest.raises(lora_recipe_lock.Refused, match="not a regular file"):
            lora_recipe_lock._read_at(dir_fd, "dir_as_file", 1024, "recipe")
    finally:
        os.close(dir_fd)

    assert _open_fd_count() == before


def test_symlinked_parent_allowed_when_leaf_is_regular_but_leaf_and_dangling_rejected(
    tmp_path: Path,
) -> None:
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    tok_dir = real_parent / "tokenizer"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (tok_dir / "chat_templates").mkdir()
    (tok_dir / "chat_templates" / "default.jinja").write_text("{{ messages }}", encoding="utf-8")

    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)

    # Reading through symlinked parent works cleanly when ancestor symlinks are permitted.
    via_parent = sym_parent / "tokenizer" / "tokenizer.json"
    assert _bounded.read_bounded_bytes(via_parent, max_bytes=1024, refuse_ancestor_symlinks=False)

    # gym_chat.tokenizer_digest works inside a symlinked parent dir (e.g. /tmp fixture aliases).
    d1 = gym_chat.tokenizer_digest(tok_dir)
    d2 = gym_chat.tokenizer_digest(sym_parent / "tokenizer")
    assert d1 == d2

    # Leaf symlink inside tokenizer dir is refused.
    (tok_dir / "evil.json").symlink_to(tok_dir / "tokenizer.json")
    with pytest.raises(ValueError, match="symlink"):
        gym_chat.tokenizer_digest(tok_dir)
    (tok_dir / "evil.json").unlink()

    # Symlinked chat_templates subdir is refused.
    alt_templates = tmp_path / "alt_templates"
    alt_templates.mkdir()
    (tok_dir / "additional_chat_templates").symlink_to(alt_templates)
    with pytest.raises(ValueError, match="symlink"):
        gym_chat.tokenizer_digest(tok_dir)
    (tok_dir / "additional_chat_templates").unlink()

    # Dangling ancestor symlink fails closed.
    dangling_parent = tmp_path / "dangling_parent"
    dangling_parent.symlink_to(tmp_path / "missing_dir")
    with pytest.raises(OSError):
        _bounded.read_bounded_bytes(
            dangling_parent / "file.json", max_bytes=1024, refuse_ancestor_symlinks=False
        )


def test_gym_chat_tokenizer_digest_rejects_fifo_and_entry_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    os.mkfifo(tok_dir / "pipe.json")
    with pytest.raises(ValueError, match="not a regular file"):
        gym_chat.tokenizer_digest(tok_dir)
    (tok_dir / "pipe.json").unlink()

    monkeypatch.setattr(gym_chat, "MAX_TOKENIZER_FILES", 2)
    for idx in range(3):
        (tok_dir / f"f{idx}.txt").write_text("ok", encoding="utf-8")
    with pytest.raises(ValueError, match="maximum entry limit"):
        gym_chat.tokenizer_digest(tok_dir)


# ---------------------------------------------------------------------------
# 2. Streamed os.scandir() entry caps
# ---------------------------------------------------------------------------


def test_scandir_bounded_caps_even_with_non_matching_flood(tmp_path: Path) -> None:
    for idx in range(6):
        (tmp_path / f"noise_{idx}.tmp").write_text("x", encoding="utf-8")
    (tmp_path / "target.jsonl").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="maximum entry limit"):
        _bounded.scandir_bounded_paths(tmp_path, max_entries=5, suffix=".jsonl")

    dir_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with pytest.raises(ValueError, match="maximum entry limit"):
            _bounded.scandir_bounded_names(dir_fd, max_entries=5)
        names = _bounded.scandir_bounded_names(dir_fd, max_entries=10)
        assert "target.jsonl" in names
    finally:
        os.close(dir_fd)


def test_distill_and_harvester_and_heldout_scandir_entry_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "corpus"
    src.mkdir()
    for idx in range(4):
        (src / f"part_{idx}.jsonl").write_text('{"a": 1}\n', encoding="utf-8")

    monkeypatch.setattr(distill, "MAX_DIR_ENTRIES", 2)
    with pytest.raises(ValueError, match="maximum entry limit"):
        distill.filter_distillation_corpus(src, tmp_path / "out")

    run_dir = tmp_path / "run"
    problems_dir = run_dir / "ledger" / "problems"
    problems_dir.mkdir(parents=True)
    for idx in range(4):
        (problems_dir / f"p{idx}.json").write_text(
            json.dumps({"problem_id": f"p{idx}"}), encoding="utf-8"
        )
    monkeypatch.setattr(trace_harvester, "MAX_DIR_ENTRIES", 2)
    with pytest.raises(ValueError, match="maximum entry limit"):
        trace_harvester.harvest_run(run_dir)

    monkeypatch.setattr(heldout_eval_packs, "MAX_ENTRIES", 2)
    dir_fd = os.open(src, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with pytest.raises(heldout_eval_packs.RefusedError, match="too many entries"):
            heldout_eval_packs._names(dir_fd, "bundle")
    finally:
        os.close(dir_fd)


# ---------------------------------------------------------------------------
# 3. Strict JSON / JSONL parsing (NaN, Infinity, 1e999, duplicate keys, sci)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        '{"x": -1e999}',
        '{"a": 1, "a": 2}',
        '{"truncated": 1',
    ],
)
def test_strict_json_rejects_nonfinite_overflow_duplicates_and_truncation(
    tmp_path: Path, payload: str
) -> None:
    with pytest.raises(ValueError):
        _bounded.loads_strict_json(payload)

    with pytest.raises(ValueError):
        eval_card._decode(payload.encode("utf-8"))

    with pytest.raises(ValueError):
        corpus_bridge._loads_strict_json(payload)

    with pytest.raises(ValueError):
        decontamination._json(payload)

    with pytest.raises(heldout_eval_packs.RefusedError):
        heldout_eval_packs._strict_object(payload.encode("utf-8"), "test")

    jsonl_path = tmp_path / "bad.jsonl"
    jsonl_path.write_text(payload + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        distill.read_rows(jsonl_path)


def test_strict_json_preserves_valid_scientific_notation(tmp_path: Path) -> None:
    payload = '{"lr": 1e-5, "tokens": 2.5e3, "gain": 1.25E+4, "neg": -3.5e-2}'
    parsed = cast(dict[str, Any], _bounded.loads_strict_json(payload))
    assert math.isclose(parsed["lr"], 1e-5, rel_tol=1e-12)
    assert math.isclose(parsed["tokens"], 2500.0, rel_tol=1e-12)
    assert math.isclose(parsed["gain"], 12500.0, rel_tol=1e-12)
    assert math.isclose(parsed["neg"], -0.035, rel_tol=1e-12)

    jsonl_path = tmp_path / "sci.jsonl"
    jsonl_path.write_text(payload + "\n", encoding="utf-8")
    rows = distill.read_rows(jsonl_path)
    assert len(rows) == 1
    assert math.isclose(rows[0]["lr"], 1e-5, rel_tol=1e-12)

    bridge_parsed = cast(dict[str, Any], corpus_bridge._loads_strict_json(payload))
    assert math.isclose(bridge_parsed["lr"], 1e-5, rel_tol=1e-12)


def test_checkpoint_eval_diff_refuses_overflow_float_json(tmp_path: Path) -> None:
    base_file = tmp_path / "base.json"
    cand_file = tmp_path / "cand.json"
    base_file.write_text('{"format": "checkpoint-eval/v1", "val": 1e999}', encoding="utf-8")
    cand_file.write_text('{"format": "checkpoint-eval/v1", "val": 1e-5}', encoding="utf-8")
    report = checkpoint_eval_diff.compare(base_file, cand_file)
    assert report["verdict"] == "REFUSED"
    assert any("base: invalid evidence" in finding for finding in report["findings"])


def test_distill_read_rows_enforces_line_bytes_and_row_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n', encoding="utf-8")

    monkeypatch.setattr(distill, "MAX_ROWS", 2)
    with pytest.raises(ValueError, match="exceeds 2 rows"):
        distill.read_rows(path)

    monkeypatch.setattr(distill, "MAX_ROWS", 100)
    monkeypatch.setattr(distill, "MAX_LINE_BYTES", 5)
    with pytest.raises(ValueError, match="exceeds 5 bytes"):
        distill.read_rows(path)


def test_corpus_bridge_enforces_input_file_and_record_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"x": 1}\n{"x": 2}\n{"x": 3}\n', encoding="utf-8")

    monkeypatch.setattr(corpus_bridge, "MAX_INPUT_FILES", 1)
    with pytest.raises(ValueError, match="too many input JSONL files"):
        corpus_bridge.build_corpus([inp, inp], tmp_path / "out1")

    monkeypatch.setattr(corpus_bridge, "MAX_INPUT_FILES", 10)
    monkeypatch.setattr(corpus_bridge, "MAX_TOTAL_RECORDS", 2)
    with pytest.raises(ValueError, match="maximum record limit"):
        corpus_bridge.build_corpus([inp], tmp_path / "out2")


def test_corpus_bridge_strict_rejects_overflow_float_line(tmp_path: Path) -> None:
    inp = tmp_path / "overflow.jsonl"
    inp.write_text('{"record_id": "r1", "metric": 1e999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON float rejected"):
        corpus_bridge.build_corpus(
            [inp],
            tmp_path / "out",
            corpus_bridge.BridgeConfig(strict=True),
        )


# ---------------------------------------------------------------------------
# 4. Atomic artifact publication (0o644, O_NOFOLLOW, fsync, temp cleanup)
# ---------------------------------------------------------------------------


def test_write_file_atomic_enforces_0644_and_preserves_committed_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "artifact.json"
    old_umask = os.umask(0o077)
    try:
        digest = _bounded.write_file_atomic(target, b'{"v": 1}\n', exact_mode=True)
    finally:
        os.umask(old_umask)

    assert digest == hashlib.sha256(b'{"v": 1}\n').hexdigest()
    assert target.read_bytes() == b'{"v": 1}\n'
    assert stat.S_IMODE(target.stat().st_mode) == 0o644

    # Simulate os.replace failure: previously committed target MUST stay intact, temp MUST be removed.
    def _boom(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EIO, "simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        _bounded.write_file_atomic(target, b'{"v": 2}\n')

    assert target.read_bytes() == b'{"v": 1}\n'
    assert list(tmp_path.iterdir()) == [target]


def test_trace_harvester_and_corpus_bridge_atomic_writes_respect_umask(tmp_path: Path) -> None:
    p1 = tmp_path / "harvest.jsonl"
    p2 = tmp_path / "corpus.jsonl"
    old_umask = os.umask(0o077)
    try:
        trace_harvester._atomic_write_text(p1, '{"ok": true}\n')
        corpus_bridge._atomic_write_bytes(p2, b'{"ok": true}\n')
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(p1.stat().st_mode) == 0o600
    assert stat.S_IMODE(p2.stat().st_mode) == 0o600
    corpus_bridge._atomic_write_bytes(p2, b"new")
    assert stat.S_IMODE(p2.stat().st_mode) == 0o600


def test_distill_publish_is_atomic_and_cleans_up_on_place_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "published"
    ok_row: dict[str, Any] = {"problem_id": "p:1", "text": "hello"}

    def _fail_place(staging: Path, output_dir: Path) -> None:
        raise OSError(errno.EIO, "simulated placement failure")

    monkeypatch.setattr(distill, "atomic_place_new", _fail_place)
    with pytest.raises(OSError, match="simulated placement failure"):
        distill._publish(out, {"split.jsonl": [ok_row]}, {"note": "test"}, "report.json")
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []

    monkeypatch.undo()
    report = distill._publish(out, {"split.jsonl": [ok_row]}, {"note": "test"}, "report.json")
    assert (out / "split.jsonl").is_file()
    assert (out / "report.json").is_file()
    assert stat.S_IMODE((out / "split.jsonl").stat().st_mode) == 0o644
    assert stat.S_IMODE((out / "report.json").stat().st_mode) == 0o644
    assert "sha256" in report


# ---------------------------------------------------------------------------
# 5. SQLite bounds and sidecar safety in trace_harvester
# ---------------------------------------------------------------------------


def _make_telemetry_db(db_path: Path, *, num_runs: int = 1, num_events: int = 1) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        for r in range(num_runs):
            con.execute("INSERT INTO runs (run_id) VALUES (?)", (f"run-{r}",))
        for seq in range(1, num_events + 1):
            event_obj = {
                "run_id": "run-0",
                "seq": seq,
                "kind": "witness.screen",
                "payload": {
                    "event": "witness.screen",
                    "passed": True,
                    "escalated": False,
                    "metric": 1.5e-3,
                    "reference": 2.0e-3,
                    "attempt_id": f"att-{seq}",
                },
            }
            con.execute(
                "INSERT INTO events (run_id, seq, kind, event_json) VALUES (?, ?, ?, ?)",
                ("run-0", seq, "witness.screen", json.dumps(event_obj)),
            )
        con.commit()
    finally:
        con.close()


def test_trace_harvester_sqlite_bounds_fifo_sidecar_and_row_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FIFO at telemetry.sqlite is refused without hanging.
    fifo_run = tmp_path / "run_fifo"
    fifo_run.mkdir()
    os.mkfifo(fifo_run / "telemetry.sqlite")
    with pytest.raises(ValueError, match="not a regular file"):
        trace_harvester._load_telemetry(fifo_run, trace_harvester._MutableCounters())

    # FIFO sidecar is refused.
    sidecar_run = tmp_path / "run_sidecar"
    sidecar_run.mkdir()
    _make_telemetry_db(sidecar_run / "telemetry.sqlite")
    os.mkfifo(sidecar_run / "telemetry.sqlite-wal")
    with pytest.raises(ValueError, match="sidecar is not a regular file"):
        trace_harvester._load_telemetry(sidecar_run, trace_harvester._MutableCounters())

    # Oversize DB check.
    big_run = tmp_path / "run_big"
    big_run.mkdir()
    _make_telemetry_db(big_run / "telemetry.sqlite")
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_DB_BYTES", 16)
    with pytest.raises(ValueError, match="exceeds maximum size"):
        trace_harvester._load_telemetry(big_run, trace_harvester._MutableCounters())
    monkeypatch.undo()

    # Row cap on runs table.
    many_runs = tmp_path / "run_many_runs"
    many_runs.mkdir()
    _make_telemetry_db(many_runs / "telemetry.sqlite", num_runs=5, num_events=1)
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_RUNS", 3)
    with pytest.raises(ValueError, match="runs table exceeds maximum limit"):
        trace_harvester._load_telemetry(many_runs, trace_harvester._MutableCounters())
    monkeypatch.undo()

    # Row cap on events table.
    many_events = tmp_path / "run_many_events"
    many_events.mkdir()
    _make_telemetry_db(many_events / "telemetry.sqlite", num_runs=1, num_events=5)
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_EVENTS", 3)
    with pytest.raises(ValueError, match="events table exceeds maximum limit"):
        trace_harvester._load_telemetry(many_events, trace_harvester._MutableCounters())
    monkeypatch.undo()

    # Positive case: realistic valid SQLite with scientific notation float loads cleanly.
    valid_run = tmp_path / "run_valid"
    valid_run.mkdir()
    _make_telemetry_db(valid_run / "telemetry.sqlite", num_runs=1, num_events=2)
    index = trace_harvester._load_telemetry(valid_run, trace_harvester._MutableCounters())
    assert index.run_id == "run-0"
    assert "att-1" in index.screen_by_attempt

    # MAX_RUN_DIRS bound on harvest_runs.
    monkeypatch.setattr(trace_harvester, "MAX_RUN_DIRS", 1)
    with pytest.raises(ValueError, match="too many run directories"):
        trace_harvester.harvest_runs([valid_run, valid_run])


def test_trace_harvester_sqlite_rejects_nan_and_overflow_in_event_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_bad_json"
    run_dir.mkdir()
    db_path = run_dir / "telemetry.sqlite"
    con = sqlite3.connect(db_path)
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        con.execute("INSERT INTO runs (run_id) VALUES ('run-0')")
        con.execute(
            "INSERT INTO events (run_id, seq, kind, event_json) VALUES (?, ?, ?, ?)",
            ("run-0", 1, "witness.screen", '{"metric": 1e999}'),
        )
        con.commit()
    finally:
        con.close()

    with pytest.raises(ValueError, match="unreadable telemetry event"):
        trace_harvester._load_telemetry(run_dir, trace_harvester._MutableCounters())


# ---------------------------------------------------------------------------
# 6. Strict numeric validation (bool-as-int, non-finite floats, explicit caps)
# ---------------------------------------------------------------------------


def test_strict_numeric_validation_rejects_bool_nonfinite_and_oversize_bounds() -> None:
    # _bounded numeric helpers
    assert _bounded.require_int(5, low=0, high=10) == 5
    with pytest.raises(ValueError):
        _bounded.require_int(True, low=0, high=10)
    with pytest.raises(ValueError):
        _bounded.require_finite_float(True, low=0.0, high=1.0)
    with pytest.raises(ValueError):
        _bounded.require_finite_float(math.nan, low=0.0, high=1.0)
    with pytest.raises(ValueError):
        _bounded.require_finite_float(math.inf, low=0.0, high=1.0)
    assert not _bounded.is_finite_number(10**400)
    assert not trace_harvester._is_finite_float(10**400)

    # gym_eval numeric bounds
    assert gym_eval.sign_flip([2, 1, 3]) == Fraction(1, 8)
    with pytest.raises(ValueError, match="at most"):
        gym_eval.sign_flip([1] * (gym_eval.MAX_SIGN_FLIP_TASKS + 1))
    with pytest.raises(ValueError, match="integers"):
        gym_eval.sign_flip(cast(list[int], [True, 1]))

    gym_eval.headroom(0.25)
    for bad_rate in (True, False, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="headroom"):
            gym_eval.headroom(cast(float, bad_rate))

    # gym_eval._check_tokens refuses training_budget=True even when totals=[1, 1, 1]
    one_row_arms = {a: [{"token_count": 1}] for a in "BCD"}
    with pytest.raises(ValueError, match="invalid token budget"):
        gym_eval._check_tokens(one_row_arms, {"training_budget": True})
    assert gym_eval._check_tokens(one_row_arms, {"training_budget": 1}) == 1

    # distill numeric bounds
    assert isinstance(distill.should_audit_discard("cand-1", 0.5, 42), bool)
    for bad_args in (
        ("cand-1", True, 0),
        ("cand-1", math.nan, 0),
        ("cand-1", math.inf, 0),
        ("cand-1", 0.5, True),
    ):
        with pytest.raises(ValueError, match="invalid sampling inputs"):
            distill.should_audit_discard(
                bad_args[0], cast(float, bad_args[1]), cast(int, bad_args[2])
            )

    with pytest.raises(ValueError, match="positive audit rate"):
        distill.evaluate_triage([], cast(float, True), 0)
    with pytest.raises(ValueError, match="positive audit rate"):
        distill.evaluate_triage([], 0.5, cast(int, True))
    with pytest.raises(ValueError, match="invalid cost"):
        distill.evaluate_triage(
            [
                {
                    "candidate_id": "c1",
                    "discarded": True,
                    "witness_passed": False,
                    "pin_seconds": True,
                }
            ],
            1.0,
            0,
        )
    # Positive case for evaluate_triage
    triage_res = distill.evaluate_triage(
        [
            {
                "candidate_id": "c1",
                "discarded": True,
                "witness_passed": False,
                "pin_seconds": 12.5,
            }
        ],
        1.0,
        0,
    )
    assert triage_res["audits"] == 1
    assert triage_res["pin_seconds_saved"] == 0.0

    # arm_matcher numeric bounds
    empty_arms: dict[str, list[dict[str, Any]]] = {
        "openfrontier": [],
        "unverified_matched": [],
        "swarmlab_verified": [],
    }
    with pytest.raises(ValueError, match="tolerance"):
        arm_matcher.match_arms(empty_arms, [], [], [], tolerance=cast(Fraction, False))
    with pytest.raises(ValueError, match="rows_per_family"):
        arm_matcher.match_arms(empty_arms, [], [], [], rows_per_family=cast(int, True))
    with pytest.raises(ValueError, match="max_steps"):
        arm_matcher.match_arms(empty_arms, [], [], [], max_steps=cast(int, True))
    with pytest.raises(ValueError, match="max_steps"):
        arm_matcher.match_arms(empty_arms, [], [], [], max_steps=1_000_001)

    # decontamination.matches numeric bounds
    item = decontamination.fingerprint("id:1", ["def solve(x):\n    return x + 1\n"], source=True)
    assert list(decontamination.matches([item], [item], 0.8))
    for bad_thresh in (True, False, math.nan, math.inf, -0.1):
        with pytest.raises(ValueError, match="invalid threshold"):
            list(decontamination.matches([item], [item], cast(float, bad_thresh)))

    # BridgeConfig and HarvestConfig upper bounds + bool rejection
    with pytest.raises(ValueError, match="min_replicates"):
        corpus_bridge.BridgeConfig(min_replicates=corpus_bridge.MAX_CONFIG_REPLICATES + 1)
    with pytest.raises(ValueError, match="max_file_bytes"):
        corpus_bridge.BridgeConfig(max_file_bytes=corpus_bridge.MAX_CONFIG_FILE_BYTES + 1)
    with pytest.raises(ValueError, match="max_pairs_per_problem"):
        corpus_bridge.BridgeConfig(
            max_pairs_per_problem=corpus_bridge.MAX_CONFIG_PAIRS_PER_PROBLEM + 1
        )
    with pytest.raises(ValueError, match="max_patch_bytes"):
        trace_harvester.HarvestConfig(max_patch_bytes=trace_harvester.MAX_CONFIG_PATCH_BYTES + 1)
    with pytest.raises(ValueError, match="max_trace_events"):
        trace_harvester.HarvestConfig(max_trace_events=trace_harvester.MAX_CONFIG_TRACE_EVENTS + 1)
    with pytest.raises(ValueError, match="max_trace_field_chars"):
        trace_harvester.HarvestConfig(
            max_trace_field_chars=trace_harvester.MAX_CONFIG_TRACE_FIELD_CHARS + 1
        )
    # Valid configs succeed
    assert corpus_bridge.BridgeConfig().val_ratio == corpus_bridge.DEFAULT_VAL_RATIO
    assert trace_harvester.HarvestConfig().min_replicates == trace_harvester.DEFAULT_MIN_REPLICATES


def test_distill_build_ablation_rejects_bool_seed_and_fifo_split(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    src = tmp_path / "src"
    src.mkdir()

    with pytest.raises(ValueError, match="seed must be an integer"):
        distill.build_ablation(
            src, events, tmp_path / "out", "Qwen/Qwen3.5-4B", seed=cast(int, True)
        )

    os.mkfifo(src / "openfrontier.jsonl")
    with pytest.raises(ValueError, match="expected regular file"):
        distill.build_ablation(src, events, tmp_path / "out", "Qwen/Qwen3.5-4B", seed=0)


# ---------------------------------------------------------------------------
# 7. Round 1 regression tests (streaming JSONL, distill budgets, HF symlinks,
#    SQLite combined size / real tables / event budget, post-commit dir fsync)
# ---------------------------------------------------------------------------


def test_streamed_jsonl_rejects_oversized_whitespace_and_blank_line_flood(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _bounded.iter_bounded_jsonl_lines: normal blank lines accepted; oversized whitespace and
    # blank-line floods fail closed before skipping.
    ok_file = tmp_path / "ok.jsonl"
    ok_file.write_bytes(b'{"a": 1}\n\n   \n{"a": 2}\n')
    lines = list(
        _bounded.iter_bounded_jsonl_lines(
            ok_file, max_file_bytes=1024, max_line_bytes=32, max_lines=10
        )
    )
    assert len(lines) == 4
    assert lines[0] == (1, b'{"a": 1}')
    assert lines[3] == (4, b'{"a": 2}')

    ws_file = tmp_path / "ws_oversized.jsonl"
    ws_file.write_bytes(b" " * 40 + b'\n{"a": 1}\n')
    with pytest.raises(ValueError, match="line exceeds maximum byte limit"):
        list(
            _bounded.iter_bounded_jsonl_lines(
                ws_file, max_file_bytes=1024, max_line_bytes=16, max_lines=10
            )
        )

    blank_flood = tmp_path / "blank_flood.jsonl"
    blank_flood.write_bytes(b"\n\n\n\n")
    with pytest.raises(ValueError, match="exceeds maximum line limit"):
        list(
            _bounded.iter_bounded_jsonl_lines(
                blank_flood, max_file_bytes=1024, max_line_bytes=16, max_lines=3
            )
        )

    # trace_harvester: trajectories, journals, and record index all enforce physical line limits
    # before skipping whitespace-only lines.
    monkeypatch.setattr(trace_harvester, "MAX_JSONL_LINE_BYTES", 32)
    monkeypatch.setattr(trace_harvester, "MAX_JSONL_LINES", 3)

    traj_run = tmp_path / "traj_run"
    traj_dir = traj_run / "ledger" / "trajectories"
    traj_dir.mkdir(parents=True)
    (traj_dir / "t.jsonl").write_bytes(b" " * 40 + b"\n")
    with pytest.raises(ValueError, match="line exceeds maximum byte limit"):
        trace_harvester._load_trajectory_steps(
            traj_run / "ledger", trace_harvester._MutableCounters()
        )
    (traj_dir / "t.jsonl").write_bytes(b"\n\n\n\n")
    with pytest.raises(ValueError, match="exceeds maximum line limit"):
        trace_harvester._load_trajectory_steps(
            traj_run / "ledger", trace_harvester._MutableCounters()
        )

    j_run = tmp_path / "journal_run"
    j_dir = j_run / "journals"
    j_dir.mkdir(parents=True)
    (j_dir / "j.jsonl").write_bytes(b"\t" * 40 + b"\n")
    with pytest.raises(ValueError, match="line exceeds maximum byte limit"):
        trace_harvester._load_journals(j_run, trace_harvester._MutableCounters())
    (j_dir / "j.jsonl").write_bytes(b"\n\n\n\n")
    with pytest.raises(ValueError, match="exceeds maximum line limit"):
        trace_harvester._load_journals(j_run, trace_harvester._MutableCounters())

    idx_ws = tmp_path / "idx_ws.jsonl"
    idx_ws.write_bytes(b" " * 40 + b"\n")
    with pytest.raises(ValueError, match="line exceeds maximum byte limit"):
        trace_harvester._load_record_index_file(idx_ws, require_valid_jsonl=False)
    idx_blank = tmp_path / "idx_blank.jsonl"
    idx_blank.write_bytes(b"\n\n\n\n")
    with pytest.raises(ValueError, match="exceeds maximum line limit"):
        trace_harvester._load_record_index_file(idx_blank, require_valid_jsonl=False)
    monkeypatch.undo()

    # corpus_bridge: oversized whitespace-only line rejected even in non-strict mode, and blank-line
    # flood rejected before skipping.
    bridge_ws = tmp_path / "bridge_ws.jsonl"
    bridge_ws.write_bytes(b" " * 200 + b"\n")
    with pytest.raises(ValueError, match="max_line_bytes"):
        corpus_bridge.build_corpus(
            [bridge_ws],
            tmp_path / "bridge_out_ws",
            corpus_bridge.BridgeConfig(max_line_bytes=128, strict=False),
        )

    bridge_blanks = tmp_path / "bridge_blanks.jsonl"
    bridge_blanks.write_bytes(b"\n\n\n\n")
    monkeypatch.setattr(corpus_bridge, "MAX_TOTAL_RECORDS", 3)
    with pytest.raises(ValueError, match="maximum record limit"):
        corpus_bridge.build_corpus([bridge_blanks], tmp_path / "bridge_out_blanks")


def test_distill_router_log_limits_aligned_with_arm_matcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert distill.MAX_EVENT_FILE_BYTES == arm_matcher.MAX_FILE_BYTES == (1 << 30)
    assert distill.MAX_EVENT_ROWS == arm_matcher.MAX_EVENTS == 1_000_000
    assert distill.MAX_FILE_BYTES == distill.MAX_CORPUS_FILE_BYTES == (64 << 20)
    assert distill.MAX_ROWS == distill.MAX_CORPUS_TOTAL_ROWS == 500_000

    # Both arm_matcher and distill accept a router event log exceeding corpus split limits.
    events_path = tmp_path / "events.jsonl"
    event_rows = [
        {
            "request_id": f"req-{idx}",
            "attempt_id": f"att-{idx}",
            "http": 200,
            "backend": "local-vllm",
            "provider": "local",
            "served_model": "Qwen/Qwen3.5-4B",
            "provider_model": "Qwen/Qwen3.5-4B",
            "rights_class": "open_weight_distillable",
            "provider_model_verified": True,
        }
        for idx in range(5)
    ]
    events_path.write_text(
        "".join(json.dumps(r) + "\n" for r in event_rows),
        encoding="utf-8",
    )

    arm_loaded = arm_matcher._read(events_path, "router events", arm_matcher.MAX_EVENTS)
    distill_loaded = distill.read_rows(
        events_path,
        max_bytes=distill.MAX_EVENT_FILE_BYTES,
        max_rows=distill.MAX_EVENT_ROWS,
    )
    assert arm_loaded == distill_loaded

    # Tighten corpus split limits below the router log size/rows while keeping event limits intact:
    # default read_rows keeps tighter corpus bounds while enrich_corpus accepts the router log.
    src_dir = tmp_path / "corpus_src"
    src_dir.mkdir()
    (src_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "attempt_id": "att-0",
                "request_ids": ["req-0"],
                "served_model": "Qwen/Qwen3.5-4B",
                "provider_model": "Qwen/Qwen3.5-4B",
                "rights_class": "open_weight_distillable",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(distill, "MAX_FILE_BYTES", 512)
    monkeypatch.setattr(distill, "MAX_ROWS", 2)
    monkeypatch.setattr(distill, "MAX_CORPUS_FILE_BYTES", 512)
    monkeypatch.setattr(distill, "MAX_CORPUS_TOTAL_BYTES", 512)
    monkeypatch.setattr(distill, "MAX_CORPUS_TOTAL_ROWS", 2)
    assert events_path.stat().st_size > distill.MAX_FILE_BYTES
    with pytest.raises(ValueError, match="exceeds maximum size"):
        distill.read_rows(events_path)
    report = distill.enrich_corpus(src_dir, events_path, tmp_path / "enriched_out")
    assert report["attested"] == 1


def test_distill_multi_file_aggregate_byte_and_row_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "multi_src"
    src.mkdir()
    row_text = json.dumps(
        {
            "problem_family": "fam-a",
            "served_model": "Qwen/Qwen3.5-4B",
            "provider_model": "Qwen/Qwen3.5-4B",
            "provider_model_verified": True,
            "witness_passed": True,
            "problem_id": "pack:t1",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
        }
    )
    for idx in range(3):
        (src / f"part_{idx}.jsonl").write_text(row_text + "\n", encoding="utf-8")

    # Individual files fit under MAX_CORPUS_FILE_BYTES, but combined bytes exceed aggregate cap.
    single_size = (src / "part_0.jsonl").stat().st_size
    monkeypatch.setattr(distill, "MAX_CORPUS_FILE_BYTES", single_size * 2)
    monkeypatch.setattr(distill, "MAX_CORPUS_TOTAL_BYTES", single_size * 2)
    monkeypatch.setattr(distill, "MAX_CORPUS_TOTAL_ROWS", 100)

    with pytest.raises(ValueError, match="aggregate input exceeds maximum byte budget"):
        distill.filter_distillation_corpus(src, tmp_path / "out_bytes_filter")

    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="aggregate input exceeds maximum byte budget"):
        distill.enrich_corpus(src, events, tmp_path / "out_bytes_enrich")

    with pytest.raises(ValueError, match="aggregate input exceeds maximum byte budget"):
        distill.build_triage_dataset(src, tmp_path / "out_bytes_triage")

    receipts = tmp_path / "receipts.jsonl"
    receipts.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="aggregate input exceeds maximum byte budget"):
        distill.attest_corpus_witness(src, receipts, tmp_path / "out_bytes_attest")

    # Combined rows exceed aggregate row cap even when combined bytes fit.
    monkeypatch.setattr(distill, "MAX_CORPUS_TOTAL_BYTES", single_size * 10)
    monkeypatch.setattr(distill, "MAX_CORPUS_TOTAL_ROWS", 2)

    with pytest.raises(ValueError, match="aggregate input exceeds maximum row budget"):
        distill.filter_distillation_corpus(src, tmp_path / "out_rows_filter")

    with pytest.raises(ValueError, match="aggregate input exceeds maximum row budget"):
        distill.enrich_corpus(src, events, tmp_path / "out_rows_enrich")


def test_gym_chat_tokenizer_digest_hf_cache_symlinks_accepted_and_escapes_rejected(
    tmp_path: Path,
) -> None:
    # Build standard HF cache layout: <repo_cache>/blobs/<sha> + <repo_cache>/snapshots/<rev>/...
    repo_cache = tmp_path / "models--Qwen--Qwen3.5-4B"
    blobs = repo_cache / "blobs"
    blobs.mkdir(parents=True)
    snap = repo_cache / "snapshots" / "0123456789abcdef"
    (snap / "chat_templates").mkdir(parents=True)

    tok_bytes = b'{"version": "1.0", "model": {"type": "BPE"}}'
    cfg_bytes = b'{"tokenizer_class": "Qwen2Tokenizer"}'
    tpl_bytes = b"{{ messages }}"

    blob_tok = blobs / hashlib.sha256(tok_bytes).hexdigest()
    blob_cfg = blobs / hashlib.sha256(cfg_bytes).hexdigest()
    blob_tpl = blobs / hashlib.sha256(tpl_bytes).hexdigest()
    blob_tok.write_bytes(tok_bytes)
    blob_cfg.write_bytes(cfg_bytes)
    blob_tpl.write_bytes(tpl_bytes)

    (snap / "tokenizer.json").symlink_to(f"../../blobs/{blob_tok.name}")
    (snap / "tokenizer_config.json").symlink_to(f"../../blobs/{blob_cfg.name}")
    (snap / "chat_templates" / "default.jinja").symlink_to(f"../../../blobs/{blob_tpl.name}")

    # Materialized regular-file copy must produce the exact same digest.
    plain = tmp_path / "plain_tokenizer"
    (plain / "chat_templates").mkdir(parents=True)
    (plain / "tokenizer.json").write_bytes(tok_bytes)
    (plain / "tokenizer_config.json").write_bytes(cfg_bytes)
    (plain / "chat_templates" / "default.jinja").write_bytes(tpl_bytes)

    assert gym_chat.tokenizer_digest(snap) == gym_chat.tokenizer_digest(plain)

    # Escaping symlink outside HF cache root must be rejected.
    outside = tmp_path / "outside.json"
    outside.write_text('{"secret": true}', encoding="utf-8")
    escape_link = snap / "escape.json"
    escape_link.symlink_to("../../../outside.json")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    escape_link.unlink()

    # Sibling symlink inside snapshots/<rev> (not pointing into blobs/) must be rejected.
    sibling_link = snap / "alias.json"
    sibling_link.symlink_to("tokenizer.json")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    sibling_link.unlink()

    # Dangling symlink into blobs/ must be rejected.
    dangling_link = snap / "dangling.json"
    dangling_link.symlink_to("../../blobs/does_not_exist")
    with pytest.raises(ValueError, match="symlink is invalid"):
        gym_chat.tokenizer_digest(snap)
    dangling_link.unlink()

    # FIFO inside blobs/ referenced via HF symlink must be rejected.
    blob_fifo = blobs / "fifo_blob"
    os.mkfifo(blob_fifo)
    fifo_link = snap / "pipe.json"
    fifo_link.symlink_to("../../blobs/fifo_blob")
    with pytest.raises(ValueError, match="not a regular file"):
        gym_chat.tokenizer_digest(snap)
    fifo_link.unlink()
    blob_fifo.unlink()


def test_trace_harvester_sqlite_combined_sidecar_size_views_event_budget_and_nesting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Small DB + large WAL exceeding combined MAX_SQLITE_DB_BYTES -> rejected.
    wal_run = tmp_path / "run_big_wal"
    wal_run.mkdir()
    wal_db = wal_run / "telemetry.sqlite"
    _make_telemetry_db(wal_db, num_runs=1, num_events=1)
    db_size = wal_db.stat().st_size
    (wal_run / "telemetry.sqlite-wal").write_bytes(b"\x00" * (db_size + 512))
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_DB_BYTES", db_size + 256)
    with pytest.raises(ValueError, match="exceed maximum size"):
        trace_harvester._load_telemetry(wal_run, trace_harvester._MutableCounters())
    monkeypatch.undo()

    # Small DB + large -journal exceeding combined MAX_SQLITE_DB_BYTES -> rejected.
    jrn_run = tmp_path / "run_big_journal"
    jrn_run.mkdir()
    jrn_db = jrn_run / "telemetry.sqlite"
    _make_telemetry_db(jrn_db, num_runs=1, num_events=1)
    (jrn_run / "telemetry.sqlite-journal").write_bytes(b"\x00" * (db_size + 512))
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_DB_BYTES", db_size + 256)
    with pytest.raises(ValueError, match="exceed maximum size"):
        trace_harvester._load_telemetry(jrn_run, trace_harvester._MutableCounters())
    monkeypatch.undo()

    # Malicious VIEW masquerading as events table (case-insensitive check) -> rejected.
    view_events_run = tmp_path / "run_view_events"
    view_events_run.mkdir()
    con = sqlite3.connect(view_events_run / "telemetry.sqlite")
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute(
            "CREATE VIEW Events AS SELECT 'run-0' AS run_id, 1 AS seq, 'witness.screen' AS kind, '{}' AS event_json"
        )
        con.commit()
    finally:
        con.close()
    with pytest.raises(ValueError, match="must be a regular table"):
        trace_harvester._load_telemetry(view_events_run, trace_harvester._MutableCounters())

    # Malicious VIEW masquerading as runs table -> rejected.
    view_runs_run = tmp_path / "run_view_runs"
    view_runs_run.mkdir()
    con = sqlite3.connect(view_runs_run / "telemetry.sqlite")
    try:
        con.execute("CREATE VIEW runs AS SELECT 'run-0' AS run_id")
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        con.commit()
    finally:
        con.close()
    with pytest.raises(ValueError, match="must be a regular table"):
        trace_harvester._load_telemetry(view_runs_run, trace_harvester._MutableCounters())

    # Aggregate event_json byte budget enforced while iterating rows.
    budget_run = tmp_path / "run_event_budget"
    budget_run.mkdir()
    _make_telemetry_db(budget_run / "telemetry.sqlite", num_runs=1, num_events=4)
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_EVENT_BYTES", 200)
    with pytest.raises(ValueError, match="exceed maximum byte budget"):
        trace_harvester._load_telemetry(budget_run, trace_harvester._MutableCounters())
    monkeypatch.undo()

    # Deeply nested transcript JSON raises JSONNestingError rather than silent invalid_transcript.
    ledger_dir = tmp_path / "ledger"
    transcripts_dir = ledger_dir / "transcripts"
    transcripts_dir.mkdir(parents=True)
    tid = "a" * 64
    (transcripts_dir / f"{tid}.json").write_text("[" * 10_000 + "]" * 10_000, encoding="utf-8")
    with pytest.raises(_bounded.JSONNestingError, match="nesting depth"):
        trace_harvester._verify_transcript(
            ledger_dir,
            {"trajectory_id": tid, "attempt_id": "att-1", "problem_id": "p1"},
            [{"tool": "prompt", "input_summary": "p"}],
            trace_harvester._MutableCounters(),
        )


def test_write_file_atomic_and_publish_succeed_when_post_commit_dir_fsync_raises_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fsync = os.fsync
    dir_fsync_calls = 0

    def _fail_dir_fsync(fd: int) -> None:
        nonlocal dir_fsync_calls
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            dir_fsync_calls += 1
            raise OSError(errno.EINVAL, "directory fsync unsupported")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
    target = tmp_path / "committed.json"
    payload = b'{"committed": true}\n'
    digest = _bounded.write_file_atomic(target, payload)
    assert dir_fsync_calls == 1
    assert digest == hashlib.sha256(payload).hexdigest()
    assert target.read_bytes() == payload
    monkeypatch.undo()

    # Also verify distill._publish treats post-commit parent-dir fsync as best-effort while
    # keeping pre-commit staging-dir fsync strict.
    real_fsync_dir = distill.fsync_dir_nofollow
    out_dir = tmp_path / "published_dir"
    parent_fsync_attempts = 0

    def _fail_parent_dir_fsync(directory: Path) -> None:
        nonlocal parent_fsync_attempts
        if directory == out_dir.parent:
            parent_fsync_attempts += 1
            raise OSError(errno.EIO, "post-commit parent dir fsync failed")
        real_fsync_dir(directory)

    monkeypatch.setattr(distill, "fsync_dir_nofollow", _fail_parent_dir_fsync)
    report = distill._publish(out_dir, {"split.jsonl": [{"ok": 1}]}, {"note": "r1"}, "report.json")
    assert parent_fsync_attempts == 1
    assert (out_dir / "split.jsonl").is_file()
    assert (out_dir / "report.json").is_file()
    assert "sha256" in report


# ---------------------------------------------------------------------------
# 8. Round 2 regression tests (strict HF symlink resolution, SQLite generated
#    columns / SQLITE_LIMIT_LENGTH / runs byte budgets, post-commit dir fsync)
# ---------------------------------------------------------------------------


def test_gym_chat_rejects_intermediate_hop_dangling_traversal_and_chained_symlinks(
    tmp_path: Path,
) -> None:
    repo_cache = tmp_path / "models--Qwen--Qwen3.5-4B"
    blobs = repo_cache / "blobs"
    blobs.mkdir(parents=True)
    snap = repo_cache / "snapshots" / "0123456789abcdef"
    (snap / "chat_templates").mkdir(parents=True)
    (snap / "additional_chat_templates").mkdir(parents=True)

    benign_bytes = b'{"version": "1.0", "benign": true}'
    sha = hashlib.sha256(benign_bytes).hexdigest()
    (blobs / sha).write_bytes(benign_bytes)

    # Valid additional_chat_templates 1-level relative blob symlink succeeds.
    tpl_bytes = b"{{ messages }}"
    tpl_sha = hashlib.sha256(tpl_bytes).hexdigest()
    (blobs / tpl_sha).write_bytes(tpl_bytes)
    (snap / "additional_chat_templates" / "extra.jinja").symlink_to(f"../../../blobs/{tpl_sha}")
    assert len(gym_chat.tokenizer_digest(snap)) == 64

    # 1. Intermediate directory symlink pin bypass (Opus P1):
    #    hop -> <outside>/x/y/z, tokenizer.json -> hop/../../../blobs/<sha>
    #    Lexical normpath resolves to <repo_cache>/blobs/<sha>, while the kernel opens
    #    <outside>/blobs/<sha>. Must fail closed.
    outside = tmp_path / "outside_root"
    (outside / "x" / "y" / "z").mkdir(parents=True)
    (outside / "blobs").mkdir(parents=True)
    (outside / "blobs" / sha).write_bytes(b'{"version": "1.0", "evil": true}')
    hop_link = snap / "hop"
    hop_link.symlink_to(outside / "x" / "y" / "z")
    tok_link = snap / "tokenizer.json"
    tok_link.symlink_to(f"hop/../../../blobs/{sha}")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    tok_link.unlink()
    hop_link.unlink()

    # 2. Nonexistent intermediate directory + .. dangling symlink (Astra P2):
    #    tokenizer.json -> missing/../../../blobs/<sha>
    tok_link.symlink_to(f"missing/../../../blobs/{sha}")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    tok_link.unlink()

    # 3a. Chained symlink inside snapshot dir: tokenizer.json -> link2 -> ../../blobs/<sha>
    link2 = snap / "link2"
    link2.symlink_to(f"../../blobs/{sha}")
    tok_link.symlink_to("link2")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    tok_link.unlink()
    link2.unlink()

    # 3b. Chained symlink inside blobs dir: tokenizer.json -> ../../blobs/blob_link -> blobs/<sha>
    blob_link = blobs / "blob_link"
    blob_link.symlink_to(blobs / sha)
    tok_link.symlink_to("../../blobs/blob_link")
    with pytest.raises(ValueError, match="must not chain to symlink"):
        gym_chat.tokenizer_digest(snap)
    tok_link.unlink()
    blob_link.unlink()

    # 4. Wrong relative depth from snapshot root or template subdir must be rejected.
    tok_link.symlink_to(f"../../../blobs/{sha}")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    tok_link.unlink()

    bad_sub = snap / "chat_templates" / "bad.jinja"
    bad_sub.symlink_to(f"../../blobs/{tpl_sha}")
    with pytest.raises(ValueError, match="escapes HF cache blobs"):
        gym_chat.tokenizer_digest(snap)
    bad_sub.unlink()

    # 5. Symlinked snapshots parent directory must disqualify HF blob symlink allowance.
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "blobs").mkdir(parents=True)
    (fake_repo / "blobs" / sha).write_bytes(benign_bytes)
    real_snaps = tmp_path / "real_snaps"
    (real_snaps / "rev1").mkdir(parents=True)
    (fake_repo / "snapshots").symlink_to(real_snaps)
    (real_snaps / "rev1" / "tokenizer.json").symlink_to(f"../../blobs/{sha}")
    with pytest.raises(ValueError, match="must not be a symlink"):
        gym_chat.tokenizer_digest(fake_repo / "snapshots" / "rev1")


def test_trace_harvester_sqlite_rejects_generated_columns_and_bounds_runs_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Tiny SQLite DB with VIRTUAL generated column in events (would allocate 100 MiB if evaluated).
    gen_events_virtual = tmp_path / "run_gen_events_virtual"
    gen_events_virtual.mkdir()
    con = sqlite3.connect(gen_events_virtual / "telemetry.sqlite")
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute(
            "CREATE TABLE events ("
            "run_id TEXT, seq INTEGER, kind TEXT, "
            "event_json TEXT GENERATED ALWAYS AS (replace(hex(zeroblob(50000000)), '0', 'a')) VIRTUAL"
            ")"
        )
        con.execute("INSERT INTO runs (run_id) VALUES ('run-0')")
        con.execute("INSERT INTO events (run_id, seq, kind) VALUES ('run-0', 1, 'witness.screen')")
        con.commit()
    finally:
        con.close()
    assert (gen_events_virtual / "telemetry.sqlite").stat().st_size < 65_536
    with pytest.raises(ValueError, match="must not define generated columns"):
        trace_harvester._load_telemetry(gen_events_virtual, trace_harvester._MutableCounters())

    # 2. Tiny SQLite DB with STORED generated column in events.
    gen_events_stored = tmp_path / "run_gen_events_stored"
    gen_events_stored.mkdir()
    con = sqlite3.connect(gen_events_stored / "telemetry.sqlite")
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute(
            "CREATE TABLE events ("
            "run_id TEXT, seq INTEGER, kind TEXT, raw_body TEXT, "
            "event_json TEXT GENERATED ALWAYS AS (raw_body) STORED"
            ")"
        )
        con.execute("INSERT INTO runs (run_id) VALUES ('run-0')")
        con.execute(
            "INSERT INTO events (run_id, seq, kind, raw_body) VALUES ('run-0', 1, 'witness.screen', '{}')"
        )
        con.commit()
    finally:
        con.close()
    with pytest.raises(ValueError, match="must not define generated columns"):
        trace_harvester._load_telemetry(gen_events_stored, trace_harvester._MutableCounters())

    # 3. Tiny SQLite DB with VIRTUAL generated column in runs (would allocate 100 MiB if evaluated).
    gen_runs_virtual = tmp_path / "run_gen_runs_virtual"
    gen_runs_virtual.mkdir()
    con = sqlite3.connect(gen_runs_virtual / "telemetry.sqlite")
    try:
        con.execute(
            "CREATE TABLE runs ("
            "id INTEGER, "
            "run_id TEXT GENERATED ALWAYS AS (replace(hex(zeroblob(50000000)), '0', 'a')) VIRTUAL"
            ")"
        )
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        con.execute("INSERT INTO runs (id) VALUES (1)")
        con.commit()
    finally:
        con.close()
    assert (gen_runs_virtual / "telemetry.sqlite").stat().st_size < 65_536
    with pytest.raises(ValueError, match="must not define generated columns"):
        trace_harvester._load_telemetry(gen_runs_virtual, trace_harvester._MutableCounters())

    # 4. Tiny SQLite DB with STORED generated column in runs.
    gen_runs_stored = tmp_path / "run_gen_runs_stored"
    gen_runs_stored.mkdir()
    con = sqlite3.connect(gen_runs_stored / "telemetry.sqlite")
    try:
        con.execute(
            "CREATE TABLE runs (raw_id TEXT, run_id TEXT GENERATED ALWAYS AS (raw_id) STORED)"
        )
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        con.execute("INSERT INTO runs (raw_id) VALUES ('run-0')")
        con.commit()
    finally:
        con.close()
    with pytest.raises(ValueError, match="must not define generated columns"):
        trace_harvester._load_telemetry(gen_runs_stored, trace_harvester._MutableCounters())

    # 5. SQLITE_LIMIT_LENGTH is configured tightly on readonly connection.
    normal_run = tmp_path / "run_normal_limit"
    normal_run.mkdir()
    _make_telemetry_db(normal_run / "telemetry.sqlite", num_runs=1, num_events=1)
    ro_con = trace_harvester._open_sqlite_readonly(normal_run / "telemetry.sqlite")
    try:
        assert ro_con.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) <= trace_harvester.MAX_JSONL_LINE_BYTES
    finally:
        ro_con.close()

    # 6. Streamed runs per-field and aggregate byte budgets fail closed.
    big_field_run = tmp_path / "run_big_run_id"
    big_field_run.mkdir()
    con = sqlite3.connect(big_field_run / "telemetry.sqlite")
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        con.execute("INSERT INTO runs (run_id) VALUES (?)", ("r" * 128,))
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_RUN_FIELD_BYTES", 64)
    with pytest.raises(ValueError, match="telemetry run_id exceeds maximum byte limit"):
        trace_harvester._load_telemetry(big_field_run, trace_harvester._MutableCounters())
    monkeypatch.undo()

    agg_runs_run = tmp_path / "run_agg_runs_bytes"
    agg_runs_run.mkdir()
    con = sqlite3.connect(agg_runs_run / "telemetry.sqlite")
    try:
        con.execute("CREATE TABLE runs (run_id TEXT)")
        con.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)")
        for idx in range(6):
            con.execute("INSERT INTO runs (run_id) VALUES (?)", (f"run-{idx}-" + "x" * 24,))
        con.commit()
    finally:
        con.close()
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_RUN_FIELD_BYTES", 64)
    monkeypatch.setattr(trace_harvester, "MAX_SQLITE_RUNS_BYTES", 100)
    with pytest.raises(ValueError, match="telemetry runs exceed maximum byte budget"):
        trace_harvester._load_telemetry(agg_runs_run, trace_harvester._MutableCounters())
    monkeypatch.undo()


def test_atomic_trusts_only_temp_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(alias))
    _bounded.write_file_atomic(alias / "data", b"new")
    assert (tmp_path / "data").read_bytes() == b"new"
    with pytest.raises(ValueError, match="symlink"):
        _bounded.write_file_atomic(alias / "alias" / "data", b"bad")


def test_missing_temp_and_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "missing"
    monkeypatch.setenv("TMPDIR", str(root))
    _bounded.write_file_atomic(root / "data", b"ok")
    assert (root / "data").read_bytes() == b"ok"
    with pytest.raises(OSError, match="traversal"):
        _bounded.write_file_atomic(root / ".." / "data", b"bad")
