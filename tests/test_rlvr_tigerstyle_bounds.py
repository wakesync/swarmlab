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
        digest = _bounded.write_file_atomic(target, b'{"v": 1}\n')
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


def test_trace_harvester_and_corpus_bridge_atomic_writes_use_0644(tmp_path: Path) -> None:
    p1 = tmp_path / "harvest.jsonl"
    p2 = tmp_path / "corpus.jsonl"
    old_umask = os.umask(0o077)
    try:
        trace_harvester._atomic_write_text(p1, '{"ok": true}\n')
        corpus_bridge._atomic_write_bytes(p2, b'{"ok": true}\n')
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(p1.stat().st_mode) == 0o644
    assert stat.S_IMODE(p2.stat().st_mode) == 0o644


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
