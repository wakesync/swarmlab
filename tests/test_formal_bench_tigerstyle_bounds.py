"""TigerStyle explicit bounds and fail-closed regressions for formal benchmark adapters."""

from __future__ import annotations

import contextlib
import json
import math
import os
import selectors
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast, overload

import pytest
from pydantic import ValidationError

from swarmlab.adapters import dafny_bench as dafny
from swarmlab.adapters import flashprove as fp
from swarmlab.adapters import flashprove2 as fp2_adapter
from swarmlab.adapters import flashprove_mirror as mirror
from swarmlab.adapters import lean4_bench as lean4
from swarmlab.contracts.fp2 import FP2_FAST
from swarmlab.contracts.models import MetricDirection, VerifierSpec

ROOT = Path(__file__).resolve().parents[1]
FLASHPROVE_FIXTURE = ROOT / "tests" / "fixtures" / "flashprove_results_sample.yaml"
FLASHPROVE_LOCK = ROOT / "problems" / "flashprove" / "lock.json"
BASE_SHA = "3439e4851b7c89273548dbf6ff5118487808f41d"

_MIRROR_METRICS: dict[str, int | float] = {
    "verify_wall_s": 2.1,
    "verify_wall_min_s": 2.0,
    "verify_wall_max_s": 3.0,
    "verify_cpu_s": 2.0,
    "build_wall_s": 5.0,
    "stored_proofs_verified": 4,
    "differential_identical": 9,
    "altered_rejected": 10,
    "bench_reps": 5,
    "pinned": 1,
    "heldout_used": 0,
    "heldout_pool_size": 0,
}


def _make_fake_git(tmp_path: Path, body: str) -> Path:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "git"
    script.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    script.chmod(0o700)
    return bin_dir


def _assert_pid_terminated(pid: int, *, wait_seconds: float = 1.5) -> None:
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    pytest.fail(f"grandchild pid {pid} survived process-group timeout cleanup")


def _write_pipe_stream(payload: bytes) -> tuple[int, threading.Thread]:
    read_fd, write_fd = os.pipe()

    def _writer() -> None:
        try:
            with os.fdopen(write_fd, "wb") as handle:
                handle.write(payload)
        except BrokenPipeError:
            pass

    thread = threading.Thread(target=_writer, daemon=True)
    thread.start()
    return read_fd, thread


def _write_fifo_stream(fifo_path: Path, payload: bytes) -> threading.Thread:
    def _writer() -> None:
        try:
            with fifo_path.open("wb") as handle:
                handle.write(payload)
        except BrokenPipeError:
            pass

    thread = threading.Thread(target=_writer, daemon=True)
    thread.start()
    return thread


class _HugeLazySeq(Sequence[str]):
    """Lazy Sequence reporting huge length; any indexing fails the test."""

    def __init__(self, length: int = 10**9) -> None:
        self._length = length

    def __len__(self) -> int:
        return self._length

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[str]: ...

    def __getitem__(self, index: int | slice) -> str | Sequence[str]:
        raise AssertionError(f"must reject before iterating huge sequence (index={index!r})")


class _LyingLenSeq(Sequence[str]):
    """Sequence whose __len__ lies (returns 1) while __iter__ yields unbounded items."""

    def __init__(self, item: str = "tok") -> None:
        self._item = item
        self.yielded = 0

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[str]:
        while True:
            self.yielded += 1
            yield self._item

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[str]: ...

    def __getitem__(self, index: int | slice) -> str | Sequence[str]:
        if isinstance(index, slice):
            return (self._item,)
        return self._item


class _HugeLazyList(list[str]):
    """List subclass reporting huge length; iteration fails the test."""

    def __len__(self) -> int:
        return 10**9

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("must reject huge list before iterating")


# ---------------------------------------------------------------------------
# 1. flashprove.py
# ---------------------------------------------------------------------------


def test_flashprove_import_through_symlinked_checkout(tmp_path: Path) -> None:
    symlink_checkout = tmp_path / "symlink_checkout"
    symlink_checkout.symlink_to(ROOT)
    env = {
        **os.environ,
        "PYTHONPATH": str(symlink_checkout / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import swarmlab.adapters.flashprove as fp; print(len(fp.DEFAULT_VERIFIER_COMMAND))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert int(proc.stdout.strip()) == len(fp.DEFAULT_VERIFIER_COMMAND)


@pytest.mark.parametrize("kind", ["leaf_symlink", "dir_symlink", "fifo", "traversal", "nul"])
def test_flashprove_internal_read_rejects_special_files_and_escapes(
    tmp_path: Path, kind: str
) -> None:
    real_gate = tmp_path / "gate.py"
    real_gate.write_text("print('ok')\n", encoding="utf-8")

    if kind == "leaf_symlink":
        target = tmp_path / "link.py"
        target.symlink_to(real_gate)
    elif kind == "dir_symlink":
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        (real_dir / "gate.py").write_text("print('ok')\n", encoding="utf-8")
        sym_dir = tmp_path / "sym_dir"
        sym_dir.symlink_to(real_dir)
        target = sym_dir / "gate.py"
    elif kind == "fifo":
        target = tmp_path / "fifo.py"
        os.mkfifo(target)
    elif kind == "traversal":
        sub = tmp_path / "sub"
        sub.mkdir()
        target = sub / ".." / "gate.py"
    else:
        target = tmp_path / "nul.py"
        target.write_bytes(b"print('ok')\x00\n")

    with pytest.raises(fp.FlashProveAdapterError):
        fp._read_utf8_bounded(target, fp.MAX_GATE_BYTES, "stdout gate", root=tmp_path)


def test_flashprove_operator_paths_and_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_text = FLASHPROVE_FIXTURE.read_text(encoding="utf-8")
    real_yaml = tmp_path / "real.yaml"
    real_yaml.write_text(yaml_text, encoding="utf-8")
    problem = fp.build_flashprove_cpu_verifier_problem(BASE_SHA)
    lock_text = fp.render_problem_lock(problem)
    real_lock = tmp_path / "real.lock.json"
    real_lock.write_text(lock_text, encoding="utf-8")

    # Relative ../ path
    sub = tmp_path / "sub"
    sub.mkdir()
    assert fp.parse_flashprove_results_yaml(sub / ".." / "real.yaml").schema_version == 1
    assert fp.verify_problem_lock(problem, sub / ".." / "real.lock.json").problem_id == (
        problem.problem_id
    )
    monkeypatch.chdir(sub)
    assert fp.verify_problem_lock(problem, Path("../real.lock.json")).problem_id == (
        problem.problem_id
    )
    monkeypatch.undo()

    # Symlinked parent directory and leaf symlink
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / "r.yaml").write_text(yaml_text, encoding="utf-8")
    (real_dir / "l.json").write_text(lock_text, encoding="utf-8")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    assert fp.parse_flashprove_results_yaml(sym_dir / "r.yaml").schema_version == 1
    assert fp.verify_problem_lock(problem, sym_dir / "l.json").problem_id == problem.problem_id

    leaf_link = tmp_path / "leaf.lock.json"
    leaf_link.symlink_to(real_lock)
    assert fp.verify_problem_lock(problem, leaf_link).problem_id == problem.problem_id

    # /dev/fd pipe stream (valid and oversized)
    read_fd, writer = _write_pipe_stream(lock_text.encode("utf-8"))
    try:
        assert fp.verify_problem_lock(problem, Path(f"/dev/fd/{read_fd}")).problem_id == (
            problem.problem_id
        )
    finally:
        os.close(read_fd)
        writer.join(timeout=2.0)

    big_fd, big_writer = _write_pipe_stream(b" " * (fp.MAX_LOCK_BYTES + 128))
    try:
        with pytest.raises(fp.FlashProveAdapterError, match="too large"):
            fp.verify_problem_lock(problem, Path(f"/dev/fd/{big_fd}"))
    finally:
        os.close(big_fd)
        big_writer.join(timeout=2.0)

    # Named FIFO stream
    fifo = tmp_path / "lock.fifo"
    os.mkfifo(fifo)
    fifo_writer = _write_fifo_stream(fifo, lock_text.encode("utf-8"))
    try:
        assert fp.verify_problem_lock(problem, fifo).problem_id == problem.problem_id
    finally:
        fifo_writer.join(timeout=2.0)

    # Directory and NUL-byte payloads remain refused
    with pytest.raises(fp.FlashProveAdapterError):
        fp.verify_problem_lock(problem, real_dir)
    nul_lock = tmp_path / "nul.json"
    nul_lock.write_bytes(lock_text.encode("utf-8") + b"\x00")
    with pytest.raises(fp.FlashProveAdapterError, match="NUL"):
        fp.verify_problem_lock(problem, nul_lock)
    nul_yaml = tmp_path / "nul.yaml"
    nul_yaml.write_bytes(b"schema_version: 1\x00\n")
    with pytest.raises(fp.FlashProveAdapterError, match="NUL"):
        fp.parse_flashprove_results_yaml(nul_yaml)


def test_flashprove_yaml_line_event_key_and_float_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    text = FLASHPROVE_FIXTURE.read_text(encoding="utf-8")
    assert fp.parse_flashprove_results_yaml(text).schema_version == 1

    with pytest.raises(fp.FlashProveAdapterError, match="NUL"):
        fp.parse_flashprove_results_yaml(text + "\x00")

    monkeypatch.setattr(fp, "MAX_YAML_LINES", 5)
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.parse_flashprove_results_yaml(text)
    monkeypatch.undo()

    monkeypatch.setattr(fp, "MAX_YAML_EVENTS", 10)
    with pytest.raises(fp.FlashProveAdapterError, match="event count"):
        fp.parse_flashprove_results_yaml(text)
    monkeypatch.undo()

    monkeypatch.setattr(fp, "MAX_YAML_KEYS", 1)
    with pytest.raises(fp.FlashProveAdapterError, match="keys"):
        fp.parse_flashprove_results_yaml(text)
    monkeypatch.undo()

    for bad_float in (".nan", ".inf", "-.inf"):
        doc = text.replace("value: 1.572", f"value: {bad_float}", 1)
        with pytest.raises(fp.FlashProveAdapterError, match="non-finite"):
            fp.parse_flashprove_results_yaml(doc)


def test_flashprove_lock_json_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    problem = fp.build_flashprove_cpu_verifier_problem(BASE_SHA)
    valid_lock = tmp_path / "valid.lock.json"
    valid_lock.write_text(fp.render_problem_lock(problem), encoding="utf-8")
    assert fp.verify_problem_lock(problem, valid_lock).problem_id == problem.problem_id

    for payload in (
        '{"kind": NaN}',
        '{"kind": Infinity}',
        '{"kind": -Infinity}',
        '{"kind": 1e999}',
        "[" * (fp.MAX_JSON_DEPTH + 1) + "]" * (fp.MAX_JSON_DEPTH + 1),
    ):
        bad = tmp_path / "bad.lock.json"
        bad.write_text(payload, encoding="utf-8")
        with pytest.raises(fp.FlashProveAdapterError):
            fp.verify_problem_lock(problem, bad)

    monkeypatch.setattr(fp, "MAX_LOCK_LINES", 2)
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.verify_problem_lock(problem, valid_lock)
    monkeypatch.undo()

    monkeypatch.setattr(fp, "MAX_JSON_KEYS", 2)
    with pytest.raises(fp.FlashProveAdapterError):
        fp.verify_problem_lock(problem, valid_lock)


def test_flashprove_numeric_and_command_bounds() -> None:
    for bad_timeout in (0, -1, True, fp.MAX_TIMEOUT_SECONDS + 1):
        with pytest.raises(fp.FlashProveAdapterError):
            fp.build_flashprove_cpu_verifier_problem(BASE_SHA, timeout_seconds=bad_timeout)

    for bad_baseline in (
        0.0,
        -0.5,
        float("nan"),
        float("inf"),
        fp.MAX_BASELINE_METRIC + 1.0,
        10**400,
        cast(Any, True),
    ):
        with pytest.raises(fp.FlashProveAdapterError):
            fp.build_flashprove_cpu_verifier_problem(BASE_SHA, baseline_metric=bad_baseline)

    for bad_url in ("", "   ", "https://example.com\nfoo", "https://example.com\x00", "a" * 3000):
        with pytest.raises(fp.FlashProveAdapterError):
            fp.build_flashprove_cpu_verifier_problem(BASE_SHA, repo_url=bad_url)

    # Valid 62-token child command round-trips cleanly when already gated.
    child_62 = tuple(f"arg{i}" for i in range(62))
    gated = fp.build_flashprove_cpu_verifier_problem(BASE_SHA, verifier_command=child_62)
    roundtripped = fp.build_flashprove_cpu_verifier_problem(
        BASE_SHA, verifier_command=gated.verifier.command
    )
    assert roundtripped.verifier.command == gated.verifier.command
    assert len(roundtripped.verifier.command) == len(fp._GATE_COMMAND) + 62

    # Gate prefix with zero child tokens or >64 child tokens is rejected.
    with pytest.raises(fp.FlashProveAdapterError):
        fp.build_flashprove_cpu_verifier_problem(BASE_SHA, verifier_command=fp._GATE_COMMAND)
    too_many_args = tuple(f"arg{i}" for i in range(fp.MAX_VERIFIER_COMMAND_ARGS + 1))
    with pytest.raises(fp.FlashProveAdapterError):
        fp.build_flashprove_cpu_verifier_problem(BASE_SHA, verifier_command=too_many_args)
    with pytest.raises(fp.FlashProveAdapterError):
        fp.build_flashprove_cpu_verifier_problem(
            BASE_SHA, verifier_command=(*fp._GATE_COMMAND, *too_many_args)
        )
    with pytest.raises(fp.FlashProveAdapterError):
        fp.build_flashprove_cpu_verifier_problem(
            BASE_SHA, verifier_command=cast(Any, _HugeLazyList())
        )

    with pytest.raises(fp.FlashProveAdapterError):
        fp.build_flashprove_cpu_verifier_problem(BASE_SHA, verifier_command=("python3", "bad\x00"))

    with pytest.raises(fp.FlashProveAdapterError):
        fp.build_flashprove_cpu_verifier_problem(
            BASE_SHA, verifier_command=("python3", "x" * (fp.MAX_VERIFIER_ARG_CHARS + 1))
        )

    parsed = fp.parse_flashprove_results_yaml(FLASHPROVE_FIXTURE)
    for bad_id in ("", "   ", "x\x00y", "a" * 300, cast(Any, 123)):
        with pytest.raises(fp.FlashProveAdapterError):
            fp.extract_cpu_verifier_baseline(parsed, result_id=bad_id)
        with pytest.raises(fp.FlashProveAdapterError):
            fp.extract_cpu_verifier_baseline(parsed, metric_name=bad_id)

    with pytest.raises(ValidationError):
        fp.FlashProveMetric(
            name="m",
            stat="median",
            value=1.0,
            unit="s",
            n=fp.MAX_METRIC_N + 1,
            spread=None,
            hardware="cpu",
            date="2026-11-03",
            commit=BASE_SHA,
            source="file.json",
        )


# ---------------------------------------------------------------------------
# 2. flashprove2.py
# ---------------------------------------------------------------------------


def test_flashprove2_pack_and_builder_bounds() -> None:
    with pytest.raises(TypeError):
        cast(Any, fp2_adapter.FP2_PACKS)["injected"] = fp2_adapter.FP2_PACKS[FP2_FAST]

    valid_verifier = fp2_adapter.FP2_PACKS[FP2_FAST].verifier

    with pytest.raises(ValueError, match="mirror_profile"):
        fp2_adapter.Pack(
            mirror_profile="unknown-profile",
            hardware="cpu_firecracker",
            allowed=("proved/fast/simd.rs",),
            frozen=("scripts/**",),
            verifier=valid_verifier,
            reference="ref",
        )

    for bad_paths in ((), ("../escape.rs",), ("/abs.rs",), ("a\\b.rs",), ("a\x00b",)):
        with pytest.raises(ValueError, match="allowed"):
            fp2_adapter.Pack(
                mirror_profile="fp2-cpu-mirror",
                hardware="cpu_firecracker",
                allowed=bad_paths,
                frozen=("scripts/**",),
                verifier=valid_verifier,
                reference="ref",
            )

    with pytest.raises(ValueError, match="CLAIMED_ONLY"):
        fp2_adapter.Pack(
            mirror_profile="fp2-cpu-mirror",
            hardware="cpu_firecracker",
            allowed=("proved/fast/simd.rs",),
            frozen=("scripts/**",),
            verifier=valid_verifier,
            reference="ref",
            evidence=fp.ImportedEvidence.MEASURED_REPLAY,
        )

    too_many_cmd = tuple(f"a{i}" for i in range(fp2_adapter.MAX_FP2_CMD_ARGS + 1))
    oversized_verifier = VerifierSpec(
        command=too_many_cmd,
        timeout_seconds=60,
        metric_key="m",
        direction=MetricDirection.MINIMIZE,
        parse_mode="json_stdout",
    )
    with pytest.raises(ValueError, match="command"):
        fp2_adapter.Pack(
            mirror_profile="fp2-cpu-mirror",
            hardware="cpu_firecracker",
            allowed=("proved/fast/simd.rs",),
            frozen=("scripts/**",),
            verifier=oversized_verifier,
            reference="ref",
        )

    for bad_pid in ("", "unknown-pack", "a" * 200, cast(Any, 123)):
        with pytest.raises(ValueError, match="problem_id"):
            fp2_adapter.build_fp2_problem(bad_pid)

    for bad_sha in ("", "abc1234", "A" * 40, "g" * 40, "a" * 41, cast(Any, 123)):
        with pytest.raises(ValueError, match="base_sha"):
            fp2_adapter.build_fp2_problem(FP2_FAST, base_sha=bad_sha)

    valid_problem = fp2_adapter.build_fp2_problem(FP2_FAST)
    with pytest.raises(ValueError, match="unreviewed"):
        fp2_adapter.fp2_lock(cast(Any, {"not": "a problem"}))
    with pytest.raises(ValueError, match="unreviewed"):
        fp2_adapter.fp2_lock(valid_problem.model_copy(update={"problem_id": "other-pack"}))
    with pytest.raises(ValueError, match="unreviewed"):
        fp2_adapter.fp2_lock(valid_problem.model_copy(update={"tags": ()}))


# ---------------------------------------------------------------------------
# 3. flashprove_mirror.py
# ---------------------------------------------------------------------------


def test_flashprove_mirror_normalize_metrics_bounds() -> None:
    valid_stdout = (json.dumps(_MIRROR_METRICS) + "\n").encode("utf-8")
    normalized = mirror.normalize_metrics(valid_stdout, {"ops": 5, "instructions": 100})
    assert math.isclose(float(normalized["verify_wall_s"]), 2.1, rel_tol=0.0, abs_tol=1e-12)
    assert normalized["proxy_ops"] == 5
    assert normalized["proxy_instructions"] == 100

    for bad_stdout in (
        cast(Any, valid_stdout.decode("utf-8")),
        cast(Any, bytearray(valid_stdout)),
        b" " * (mirror.MAX_MIRROR_STDOUT_BYTES + 1),
        (b"[" * (mirror.MAX_MIRROR_JSON_DEPTH + 1)) + (b"]" * (mirror.MAX_MIRROR_JSON_DEPTH + 1)),
    ):
        with pytest.raises(mirror.FlashProveMirrorError):
            mirror.normalize_metrics(bad_stdout, {})

    extreme_wall = {
        **_MIRROR_METRICS,
        "verify_wall_s": mirror.MAX_VERIFY_WALL_SECONDS + 1.0,
        "verify_wall_max_s": mirror.MAX_VERIFY_WALL_SECONDS + 2.0,
    }
    with pytest.raises(mirror.FlashProveMirrorError, match="verify_wall_s"):
        mirror.normalize_metrics((json.dumps(extreme_wall) + "\n").encode("utf-8"), {})

    huge_int_wall = {
        **_MIRROR_METRICS,
        "verify_wall_s": 10**400,
        "verify_wall_max_s": 10**400,
    }
    with pytest.raises(mirror.FlashProveMirrorError):
        mirror.normalize_metrics((json.dumps(huge_int_wall) + "\n").encode("utf-8"), {})

    for bad_counters in (
        cast(Any, [("ops", 1)]),
        {"ops": 1, "instructions": 2, "extra": 3},
        cast(Any, {1: 2}),
        {"ops": mirror.MAX_PROXY_COUNTER_VALUE + 1},
        {"ops": True},
        {"ops": -1},
    ):
        with pytest.raises(mirror.FlashProveMirrorError):
            mirror.normalize_metrics(valid_stdout, bad_counters)


# ---------------------------------------------------------------------------
# 4. lean4_bench.py
# ---------------------------------------------------------------------------


def test_lean4_operator_paths_streams_and_repo_internal_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_text = lean4.render_lean4_pack_lock()
    expected = lean4.build_lean4_pack_lock()
    real_lock = tmp_path / "lock.json"
    real_lock.write_text(lock_text, encoding="utf-8")

    # Relative ../ lock path
    sub = tmp_path / "sub"
    sub.mkdir()
    assert lean4.load_lean4_pack_lock(sub / ".." / "lock.json") == expected
    monkeypatch.chdir(sub)
    assert lean4.load_lean4_pack_lock(Path("../lock.json")) == expected
    monkeypatch.undo()

    # Symlinked parent directory and leaf symlink
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / "lock.json").write_text(lock_text, encoding="utf-8")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    assert lean4.load_lean4_pack_lock(sym_dir / "lock.json") == expected
    leaf_link = tmp_path / "link.json"
    leaf_link.symlink_to(real_lock)
    assert lean4.load_lean4_pack_lock(leaf_link) == expected

    # /dev/fd pipe stream (valid and oversized) and named FIFO
    read_fd, writer = _write_pipe_stream(lock_text.encode("utf-8"))
    try:
        assert lean4.load_lean4_pack_lock(Path(f"/dev/fd/{read_fd}")) == expected
    finally:
        os.close(read_fd)
        writer.join(timeout=2.0)

    big_fd, big_writer = _write_pipe_stream(b" " * (lean4.MAX_LOCK_BYTES + 128))
    try:
        with pytest.raises(lean4.Lean4BenchError, match="oversized"):
            lean4.load_lean4_pack_lock(Path(f"/dev/fd/{big_fd}"))
    finally:
        os.close(big_fd)
        big_writer.join(timeout=2.0)

    fifo = tmp_path / "lock.fifo"
    os.mkfifo(fifo)
    fifo_writer = _write_fifo_stream(fifo, lock_text.encode("utf-8"))
    try:
        assert lean4.load_lean4_pack_lock(fifo) == expected
    finally:
        fifo_writer.join(timeout=2.0)

    # Directory and NUL-byte payload remain refused
    with pytest.raises(lean4.Lean4BenchError):
        lean4.load_lean4_pack_lock(real_dir)
    nul_lock = tmp_path / "nul.json"
    nul_lock.write_bytes(lock_text.encode("utf-8") + b"\x00")
    with pytest.raises(lean4.Lean4BenchError, match="NUL"):
        lean4.load_lean4_pack_lock(nul_lock)

    # Operator CLI `lock --out` with ../ and symlinked parent dir
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(out_dir)
    assert lean4.main(["lock", "--out", str(sub / ".." / "out_dir" / "rel.lock.json")]) == 0
    assert lean4.load_lean4_pack_lock(out_dir / "rel.lock.json") == expected
    assert lean4.main(["lock", "--out", str(sym_out / "sym.lock.json")]) == 0
    assert lean4.load_lean4_pack_lock(out_dir / "sym.lock.json") == expected

    # Operator `--repo-root` allows ../ and symlinked parent dir, while refusing leaf symlink root
    # and repo-internal symlinks/FIFOs.
    task = lean4.list_lean4_proof_tasks()[0]
    repo_container = tmp_path / "repos"
    repo_container.mkdir()
    repo, _ = lean4.materialize_lean4_task_repo(task, repo_container / "valid_repo")
    (repo / task.file_path).write_text(task.reference_solution, encoding="utf-8")
    sym_parent = tmp_path / "sym_repos"
    sym_parent.symlink_to(repo_container)
    sym_repo = tmp_path / "sym_repo"
    sym_repo.symlink_to(repo)
    assert lean4._candidate(sub / ".." / "repos" / "valid_repo", task) == task.reference_solution
    assert lean4._candidate(sym_parent / "valid_repo", task) == task.reference_solution
    with pytest.raises(OSError):
        lean4._candidate(sym_repo, task)
    assert lean4.verify_lean4_submission(task, sym_repo)["verdict"] == "fail"
    fake_lean = tmp_path / "fake_lean.sh"
    fake_lean.write_text(
        f'#!/bin/sh\nprintf "\'%s\' does not depend on any axioms\\n" "{task.theorem_name}"\n',
        encoding="utf-8",
    )
    fake_lean.chmod(0o700)
    assert (
        lean4.main(
            [
                "verify",
                "--task",
                task.task_id,
                "--repo-root",
                str(sub / ".." / "repos" / "valid_repo"),
                "--lean-cmd",
                str(fake_lean),
            ]
        )
        == 0
    )
    assert (
        lean4.main(
            [
                "verify",
                "--task",
                task.task_id,
                "--repo-root",
                str(sym_parent / "valid_repo"),
                "--lean-cmd",
                str(fake_lean),
            ]
        )
        == 0
    )

    secret = tmp_path / "outside.lean"
    secret.write_text(task.reference_solution, encoding="utf-8")

    # Repo-internal leaf symlink refused
    leaf_repo, _ = lean4.materialize_lean4_task_repo(task, tmp_path / "leaf_sym_repo")
    target_file = leaf_repo / task.file_path
    target_file.unlink()
    target_file.symlink_to(secret)
    with pytest.raises(OSError):
        lean4._candidate(leaf_repo, task)
    assert lean4.verify_lean4_submission(task, leaf_repo)["verdict"] == "fail"

    # Repo-internal directory symlink refused
    dir_repo, _ = lean4.materialize_lean4_task_repo(task, tmp_path / "dir_sym_repo")
    ext_lean_dir = tmp_path / "ext_lean"
    ext_lean_dir.mkdir()
    (ext_lean_dir / Path(task.file_path).name).write_text(task.reference_solution, encoding="utf-8")
    for item in (dir_repo / "Lean4Bench").iterdir():
        item.unlink()
    (dir_repo / "Lean4Bench").rmdir()
    (dir_repo / "Lean4Bench").symlink_to(ext_lean_dir)
    with pytest.raises(OSError):
        lean4._candidate(dir_repo, task)
    assert lean4.verify_lean4_submission(task, dir_repo)["verdict"] == "fail"

    # Repo-internal FIFO refused
    fifo_repo, _ = lean4.materialize_lean4_task_repo(task, tmp_path / "fifo_repo")
    fifo_target = fifo_repo / task.file_path
    fifo_target.unlink()
    os.mkfifo(fifo_target)
    with pytest.raises(lean4.Lean4BenchError, match="regular"):
        lean4._candidate(fifo_repo, task)
    assert lean4.verify_lean4_submission(task, fifo_repo)["verdict"] == "fail"


def test_lean4_lock_json_and_source_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    valid_path = tmp_path / "valid.lock.json"
    valid_path.write_text(lean4.render_lean4_pack_lock(), encoding="utf-8")
    loaded = lean4.load_lean4_pack_lock(valid_path)
    lean4.verify_lean4_pack_lock(loaded)

    for payload in (
        '{"pack_id": "x", "pack_id": "y"}',
        '{"pack_id": NaN}',
        '{"pack_id": Infinity}',
        '{"pack_id": 1e999}',
        "[" * (lean4.MAX_JSON_DEPTH + 1) + "]" * (lean4.MAX_JSON_DEPTH + 1),
        json.dumps({**loaded.model_dump(), "task_count": True}),
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(payload, encoding="utf-8")
        with pytest.raises(lean4.Lean4BenchError):
            lean4.load_lean4_pack_lock(bad)

    monkeypatch.setattr(lean4, "MAX_LOCK_LINES", 2)
    with pytest.raises(lean4.Lean4BenchError, match="line count"):
        lean4.load_lean4_pack_lock(valid_path)
    monkeypatch.undo()

    monkeypatch.setattr(lean4, "MAX_JSON_KEYS", 2)
    with pytest.raises(lean4.Lean4BenchError):
        lean4.load_lean4_pack_lock(valid_path)
    monkeypatch.undo()

    task = lean4.list_lean4_proof_tasks()[0]
    deep_comment = "/- " * (lean4.MAX_COMMENT_DEPTH + 2) + "-/ " * (lean4.MAX_COMMENT_DEPTH + 2)
    assert lean4.inspect_lean4_source(deep_comment + task.reference_solution, task) == (
        "comment_depth_exceeded",
    )
    many_lines = task.reference_solution + ("\n" * (lean4.MAX_SOURCE_LINES + 5))
    assert lean4.inspect_lean4_source(many_lines, task) == ("invalid source size or content",)
    with pytest.raises(lean4.Lean4BenchError, match="bounds"):
        lean4.render_lean4_unified_diff(task, many_lines)


def test_lean4_command_timeout_and_write_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = lean4.list_lean4_proof_tasks()[0]
    repo, _ = lean4.materialize_lean4_task_repo(task, tmp_path / "repo")
    assert stat.S_IMODE((repo / task.file_path).stat().st_mode) == 0o600
    assert stat.S_IMODE((repo / "lakefile.toml").stat().st_mode) == 0o600

    # Round-tripping Lean's own default verifier command (~14-16 KiB -c script) succeeds.
    default_spec = lean4.build_lean4_problem_spec(task)
    assert len(default_spec.verifier.command[-1]) > 4_096
    roundtripped = lean4.build_lean4_problem_spec(
        task, verifier_command=default_spec.verifier.command
    )
    assert roundtripped.verifier.command == default_spec.verifier.command

    for bad_cmd in (
        cast(Any, "lean"),
        (),
        ("",),
        ("lean", "a\x00b"),
        ("lean", "x" * (lean4.MAX_CMD_ARG_CHARS + 1)),
        tuple(f"a{i}" for i in range(lean4.MAX_CMD_ARGS + 1)),
    ):
        with pytest.raises(lean4.Lean4BenchError):
            lean4.verify_lean4_submission(task, repo, lean_cmd=bad_cmd)
        with pytest.raises(lean4.Lean4BenchError):
            lean4.build_lean4_problem_spec(task, verifier_command=bad_cmd)
        with pytest.raises(lean4.Lean4BenchError):
            lean4.build_lean4_problem_spec(task, lean_cmd=bad_cmd)

    for bad_timeout in (
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        lean4.MAX_TIMEOUT_SECONDS + 1.0,
        10**400,
        cast(Any, True),
    ):
        with pytest.raises(lean4.Lean4BenchError):
            lean4.verify_lean4_submission(task, repo, timeout_seconds=bad_timeout)
        with pytest.raises(lean4.Lean4BenchError):
            lean4._run(("true",), repo, bad_timeout)

    assert (
        lean4.main(
            ["verify", "--task", task.task_id, "--repo-root", str(repo), "--timeout", "100000"]
        )
        == 2
    )
    assert (
        lean4.main(["verify", "--task", task.task_id, "--repo-root", str(repo), "--timeout", "0"])
        == 2
    )

    # Atomic write preserves 0o600 mode and cleans up temp files on failure.
    out_file = tmp_path / "out.json"
    lean4._write(out_file, "{}\n")
    assert stat.S_IMODE(out_file.stat().st_mode) == 0o600

    fail_dir = tmp_path / "fail_write"
    fail_dir.mkdir()

    def _boom(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("injected replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="injected replace failure"):
        lean4._write(fail_dir / "target.json", "{}\n")
    assert list(fail_dir.iterdir()) == []


def test_lean4_materialize_symlink_escape_and_git_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = lean4.list_lean4_proof_tasks()[0]
    victim = tmp_path / "victim"
    victim.mkdir()
    escape = tmp_path / "escape"
    escape.symlink_to(victim)

    with pytest.raises(lean4.Lean4BenchError):
        lean4.materialize_lean4_task_repo(task, escape)
    with pytest.raises(lean4.Lean4BenchError):
        lean4.materialize_lean4_task_repo(task, escape / "nested" / "repo")
    assert list(victim.iterdir()) == []

    # Bounded git timeout and output cap with verified grandchild process-group cleanup.
    for bad_git_timeout in (0.0, -1.0, float("nan"), float("inf"), 10**400, cast(Any, True)):
        with pytest.raises(lean4.Lean4BenchError, match="timeout"):
            lean4._run_git(tmp_path, ("status",), timeout_seconds=bad_git_timeout)

    pid_file = tmp_path / "lean4_grandchild.pid"
    slow_bin = _make_fake_git(
        tmp_path / "slow",
        f'sleep 30 </dev/null >/dev/null 2>&1 &\nprintf "%s\\n" "$!" > "{pid_file}.tmp"\nmv "{pid_file}.tmp" "{pid_file}"\nwait',
    )
    monkeypatch.setenv("PATH", f"{slow_bin}:{os.defpath}")
    monkeypatch.setattr(lean4, "MAX_GIT_TIMEOUT_SECONDS", 1.0)
    with pytest.raises(lean4.Lean4BenchError, match="timeout"):
        lean4._run_git(tmp_path, ("status",), timeout_seconds=0.35)
    assert pid_file.exists(), "grandchild sleep process did not start before timeout"
    _assert_pid_terminated(int(pid_file.read_text(encoding="utf-8").strip()))
    monkeypatch.undo()

    # Simultaneous 200 KiB stdout + 200 KiB stderr drains cleanly without pipe deadlock.
    dual_bin = _make_fake_git(
        tmp_path / "dual_lean4",
        (
            "dd if=/dev/zero bs=1024 count=100 2>/dev/null | tr '\\0' 'a'\n"
            "dd if=/dev/zero bs=1024 count=200 2>/dev/null | tr '\\0' 'e' >&2\n"
            "dd if=/dev/zero bs=1024 count=100 2>/dev/null | tr '\\0' 'a'"
        ),
    )
    monkeypatch.setenv("PATH", f"{dual_bin}:{os.defpath}")
    drained = lean4._run_git(tmp_path, ("status",), timeout_seconds=5.0)
    assert len(drained) == 200 * 1024
    assert drained == "a" * (200 * 1024)
    monkeypatch.undo()

    noisy_bin = _make_fake_git(tmp_path / "noisy", "yes x")
    monkeypatch.setenv("PATH", f"{noisy_bin}:{os.defpath}")
    monkeypatch.setattr(lean4, "MAX_GIT_OUTPUT_BYTES", 256)
    with pytest.raises(lean4.Lean4BenchError, match="output limit"):
        lean4._run_git(tmp_path, ("status",), timeout_seconds=2.0)


# ---------------------------------------------------------------------------
# 5. dafny_bench.py
# ---------------------------------------------------------------------------


def test_dafny_operator_paths_and_streams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = dafny.build_dafny_pack_lock()
    lock_text = dafny.render_dafny_pack_lock(expected)
    real_lock = tmp_path / "lock.json"
    real_lock.write_text(lock_text, encoding="utf-8")

    # Relative ../ lock path
    sub = tmp_path / "sub"
    sub.mkdir()
    assert dafny.load_dafny_pack_lock(sub / ".." / "lock.json") == expected
    monkeypatch.chdir(sub)
    assert dafny.load_dafny_pack_lock(Path("../lock.json")) == expected
    monkeypatch.undo()

    # Symlinked parent directory and leaf symlink
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / "lock.json").write_text(lock_text, encoding="utf-8")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    assert dafny.load_dafny_pack_lock(sym_dir / "lock.json") == expected
    leaf_link = tmp_path / "link.json"
    leaf_link.symlink_to(real_lock)
    assert dafny.load_dafny_pack_lock(leaf_link) == expected

    # /dev/fd pipe stream (valid and oversized) and named FIFO
    read_fd, writer = _write_pipe_stream(lock_text.encode("utf-8"))
    try:
        assert dafny.load_dafny_pack_lock(Path(f"/dev/fd/{read_fd}")) == expected
    finally:
        os.close(read_fd)
        writer.join(timeout=2.0)

    big_fd, big_writer = _write_pipe_stream(b" " * (dafny.MAX_DAFNY_LOCK_BYTES + 128))
    try:
        with pytest.raises(dafny.DafnyBenchError, match="exceeds"):
            dafny.load_dafny_pack_lock(Path(f"/dev/fd/{big_fd}"))
    finally:
        os.close(big_fd)
        big_writer.join(timeout=2.0)

    fifo = tmp_path / "lock.fifo"
    os.mkfifo(fifo)
    fifo_writer = _write_fifo_stream(fifo, lock_text.encode("utf-8"))
    try:
        assert dafny.load_dafny_pack_lock(fifo) == expected
    finally:
        fifo_writer.join(timeout=2.0)

    # Directory and NUL-byte payload remain refused
    with pytest.raises(dafny.DafnyBenchError):
        dafny.load_dafny_pack_lock(real_dir)
    nul_lock = tmp_path / "nul.json"
    nul_lock.write_bytes(lock_text.encode("utf-8") + b"\x00")
    with pytest.raises(dafny.DafnyBenchError, match="NUL"):
        dafny.load_dafny_pack_lock(nul_lock)


def test_dafny_lock_json_and_spec_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = dafny.build_dafny_pack_lock()
    valid_path = tmp_path / "lock.json"
    valid_path.write_text(dafny.render_dafny_pack_lock(lock), encoding="utf-8")
    assert dafny.load_dafny_pack_lock(valid_path) == lock

    for payload in (
        '{"pack_id": NaN}',
        '{"pack_id": Infinity}',
        '{"pack_id": -Infinity}',
        '{"pack_id": 1e999}',
        "[" * (dafny.MAX_DAFNY_JSON_DEPTH + 1) + "]" * (dafny.MAX_DAFNY_JSON_DEPTH + 1),
        json.dumps({**lock.model_dump(mode="json"), "task_count": True}),
        json.dumps({**lock.model_dump(mode="json"), "train_count": 1}),
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(payload, encoding="utf-8")
        with pytest.raises(dafny.DafnyBenchError):
            dafny.load_dafny_pack_lock(bad)

    monkeypatch.setattr(dafny, "MAX_DAFNY_LOCK_LINES", 2)
    with pytest.raises(dafny.DafnyBenchError, match="lines"):
        dafny.load_dafny_pack_lock(valid_path)
    monkeypatch.undo()

    monkeypatch.setattr(dafny, "MAX_DAFNY_JSON_KEYS", 2)
    with pytest.raises(dafny.DafnyBenchError, match="key limit"):
        dafny.load_dafny_pack_lock(valid_path)
    monkeypatch.undo()

    task = dafny.list_dafny_repair_tasks()[0]
    for bad_timeout in (0, -1, True, dafny.MAX_DAFNY_TIMEOUT_SECONDS + 1):
        with pytest.raises(dafny.DafnyBenchError, match="timeout_seconds"):
            dafny.build_dafny_problem_spec(task, timeout_seconds=bad_timeout)

    for bad_cmd in (
        cast(Any, "dafny"),
        (),
        ("",),
        ("dafny", "bad\x00"),
        tuple(f"a{i}" for i in range(dafny.MAX_DAFNY_CMD_ARGS + 1)),
    ):
        with pytest.raises(dafny.DafnyBenchError, match="verifier_command"):
            dafny.build_dafny_problem_spec(task, verifier_command=bad_cmd)

    with pytest.raises(dafny.DafnyBenchError, match="parse_mode"):
        dafny.build_dafny_problem_spec(task, parse_mode=cast(Any, "raw"))

    with pytest.raises(dafny.DafnyBenchError, match="base_sha"):
        dafny.build_dafny_problem_spec(task, base_sha="short")

    for bad_diag in (0, -1, True, dafny.MAX_DAFNY_DIAGNOSTIC_BYTES + 1):
        with pytest.raises(dafny.DafnyBenchError, match="max_diagnostic_bytes"):
            dafny.build_dafny_anti_vacuity_config(task, max_diagnostic_bytes=bad_diag)

    with pytest.raises(dafny.DafnyBenchError, match="expected_target"):
        dafny.build_dafny_anti_vacuity_config(task, expected_targets=("../escape.dfy",))

    with pytest.raises(dafny.DafnyBenchError):
        dafny.render_dafny_unified_diff(task, "method Foo()\x00 {}\n")
    with pytest.raises(dafny.DafnyBenchError):
        dafny.render_dafny_unified_diff(task, "\n" * (dafny.MAX_DAFNY_SOURCE_LINES + 5))


def test_dafny_materialize_symlink_atomic_and_git_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = dafny.list_dafny_repair_tasks()[0]
    victim = tmp_path / "victim"
    victim.mkdir()
    escape = tmp_path / "escape"
    escape.symlink_to(victim)

    with pytest.raises(dafny.DafnyBenchError):
        dafny.materialize_dafny_task_repo(task, escape)
    with pytest.raises(dafny.DafnyBenchError):
        dafny.materialize_dafny_task_repo(task, escape / "nested" / "repo")
    assert list(victim.iterdir()) == []

    repo, head_sha = dafny.materialize_dafny_task_repo(task, tmp_path / "clean_repo")
    assert len(head_sha) in (40, 64)
    assert stat.S_IMODE((repo / task.file_path).stat().st_mode) == 0o600
    assert stat.S_IMODE((repo / dafny.DAFNY_PROJECT_FILE).stat().st_mode) == 0o600

    # Atomic write cleans up temp files when os.replace fails.
    fail_dir = tmp_path / "fail_atomic"
    fail_dir.mkdir()
    dir_fd = os.open(fail_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:

        def _boom(*args: object, **kwargs: object) -> None:
            del args, kwargs
            raise OSError("injected replace failure")

        monkeypatch.setattr(os, "replace", _boom)
        with pytest.raises(OSError, match="injected replace failure"):
            dafny._atomic_write_in_dir(dir_fd, "file.dfy", "method M() {}\n")
        assert list(fail_dir.iterdir()) == []
    finally:
        os.close(dir_fd)
    monkeypatch.undo()

    # Bounded git timeout and output cap with verified grandchild process-group cleanup.
    for bad_timeout in (
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        dafny.MAX_DAFNY_GIT_TIMEOUT_SECONDS + 1.0,
        10**400,
        cast(Any, True),
    ):
        with pytest.raises(dafny.DafnyBenchError, match="timeout"):
            dafny._run_git(tmp_path, ("status",), timeout_seconds=bad_timeout)

    pid_file = tmp_path / "dafny_grandchild.pid"
    slow_bin = _make_fake_git(
        tmp_path / "slow_dafny",
        f'sleep 30 </dev/null >/dev/null 2>&1 &\nprintf "%s\\n" "$!" > "{pid_file}.tmp"\nmv "{pid_file}.tmp" "{pid_file}"\nwait',
    )
    monkeypatch.setenv("PATH", f"{slow_bin}:{os.defpath}")
    monkeypatch.setattr(dafny, "MAX_DAFNY_GIT_TIMEOUT_SECONDS", 1.0)
    with pytest.raises(dafny.DafnyBenchError, match="timed out"):
        dafny._run_git(tmp_path, ("status",), timeout_seconds=0.35)
    assert pid_file.exists(), "grandchild sleep process did not start before timeout"
    _assert_pid_terminated(int(pid_file.read_text(encoding="utf-8").strip()))
    monkeypatch.undo()

    # Simultaneous 200 KiB stdout + 200 KiB stderr drains cleanly without pipe deadlock.
    dual_bin = _make_fake_git(
        tmp_path / "dual_dafny",
        (
            "dd if=/dev/zero bs=1024 count=100 2>/dev/null | tr '\\0' 'a'\n"
            "dd if=/dev/zero bs=1024 count=200 2>/dev/null | tr '\\0' 'e' >&2\n"
            "dd if=/dev/zero bs=1024 count=100 2>/dev/null | tr '\\0' 'a'"
        ),
    )
    monkeypatch.setenv("PATH", f"{dual_bin}:{os.defpath}")
    drained = dafny._run_git(tmp_path, ("status",), timeout_seconds=5.0)
    assert len(drained) == 200 * 1024
    assert drained == "a" * (200 * 1024)
    monkeypatch.undo()

    noisy_bin = _make_fake_git(tmp_path / "noisy_dafny", "yes x")
    monkeypatch.setenv("PATH", f"{noisy_bin}:{os.defpath}")
    monkeypatch.setattr(dafny, "MAX_DAFNY_GIT_OUTPUT_BYTES", 256)
    with pytest.raises(dafny.DafnyBenchError, match="output limit"):
        dafny._run_git(tmp_path, ("status",), timeout_seconds=2.0)


# ---------------------------------------------------------------------------
# 6. Cross-adapter parser, cardinality, selector-order, and line-count bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("loader", "max_depth"),
    [
        (fp._loads_json_bounded, fp.MAX_JSON_DEPTH),
        (lean4._loads_json_bounded, lean4.MAX_JSON_DEPTH),
        (dafny._loads_json_bounded, dafny.MAX_DAFNY_JSON_DEPTH),
    ],
)
def test_loads_json_bounded_direct_guards(loader: Callable[..., object], max_depth: int) -> None:
    # (a) Finite float check on overflowed literals that stdlib json.loads would accept as inf
    for payload in ('{"x": 1e999}', '{"x": -1e999}'):
        with pytest.raises(ValueError, match="non-finite JSON float"):
            loader(payload)

    # (b) NaN / Infinity constants that stdlib json.loads would accept by default
    for payload in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        with pytest.raises(ValueError, match="non-finite JSON constant"):
            loader(payload)

    # (c) JSON depth cap (exact cap passes; cap + 1 fails with depth error; quoted brackets ignored)
    at_limit = "[" * max_depth + "0" + "]" * max_depth
    assert loader(at_limit) is not None
    over_limit = "[" * (max_depth + 1) + "0" + "]" * (max_depth + 1)
    with pytest.raises(ValueError, match="JSON depth limit exceeded"):
        loader(over_limit)
    quoted_brackets = '{"s": "' + "[" * (max_depth + 5) + '"}'
    assert loader(quoted_brackets) == {"s": "[" * (max_depth + 5)}

    # Duplicate key and key count caps
    with pytest.raises(ValueError, match="duplicate JSON key"):
        loader('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="JSON key limit exceeded"):
        loader('{"a": 1, "b": 2, "c": 3}', max_keys=2)


def test_lazy_sequence_cardinality_rejected_before_materialization() -> None:
    task = dafny.list_dafny_repair_tasks()[0]

    with pytest.raises(lean4.Lean4BenchError):
        lean4._validate_command(_HugeLazySeq(), "cmd")
    lying_lean = _LyingLenSeq()
    with pytest.raises(lean4.Lean4BenchError):
        lean4._validate_command(lying_lean, "cmd")
    assert lying_lean.yielded <= lean4.MAX_CMD_ARGS + 2

    with pytest.raises(dafny.DafnyBenchError, match="Pack task count"):
        dafny.build_dafny_pack_lock(cast(Any, _HugeLazySeq()))
    lying_tasks = _LyingLenSeq()
    with pytest.raises(dafny.DafnyBenchError, match="Pack task count"):
        dafny.build_dafny_pack_lock(cast(Any, lying_tasks))
    assert lying_tasks.yielded <= dafny.MAX_DAFNY_TASK_COUNT + 2

    with pytest.raises(dafny.DafnyBenchError):
        dafny._validate_command_tokens(_HugeLazySeq(), "cmd")
    lying_cmd = _LyingLenSeq()
    with pytest.raises(dafny.DafnyBenchError):
        dafny._validate_command_tokens(lying_cmd, "cmd")
    assert lying_cmd.yielded <= dafny.MAX_DAFNY_CMD_ARGS + 2

    with pytest.raises(dafny.DafnyBenchError, match="hostile_commands"):
        dafny.build_dafny_anti_vacuity_config(task, hostile_commands=cast(Any, _HugeLazySeq()))
    lying_hostile = _LyingLenSeq()
    with pytest.raises(dafny.DafnyBenchError, match="hostile_commands"):
        dafny.build_dafny_anti_vacuity_config(task, hostile_commands=cast(Any, lying_hostile))
    assert lying_hostile.yielded <= dafny.MAX_DAFNY_HOSTILE_COMMANDS + 2

    with pytest.raises(dafny.DafnyBenchError, match="expected_targets"):
        dafny.build_dafny_anti_vacuity_config(task, expected_targets=_HugeLazySeq())
    lying_targets = _LyingLenSeq()
    with pytest.raises(dafny.DafnyBenchError, match="expected_targets"):
        dafny.build_dafny_anti_vacuity_config(task, expected_targets=lying_targets)
    assert lying_targets.yielded <= dafny.MAX_DAFNY_EXPECTED_TARGETS + 2


def test_selector_creation_failure_never_spawns_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_selector() -> object:
        raise OSError("too many open files")

    def _forbid_popen(*args: object, **kwargs: object) -> object:
        raise AssertionError(
            f"subprocess.Popen must not run after selector failure: {args} {kwargs}"
        )

    monkeypatch.setattr(selectors, "DefaultSelector", _fail_selector)
    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)

    with pytest.raises(lean4.Lean4BenchError, match="git execution failed"):
        lean4._run_git(tmp_path, ("status",))
    with pytest.raises(OSError, match="too many open files"):
        lean4._run(("true",), tmp_path, 1.0)
    with pytest.raises(dafny.DafnyBenchError, match="too many open files"):
        dafny._run_git(tmp_path, ("status",))


def test_exact_line_count_boundaries_terminated_unterminated_and_cr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # flashprove lock lines
    problem = fp.build_flashprove_cpu_verifier_problem(BASE_SHA)
    fp_lock_text = fp.render_problem_lock(problem)
    fp_lines = len(fp_lock_text.splitlines())
    fp_terminated = tmp_path / "fp_term.json"
    fp_terminated.write_text(fp_lock_text, encoding="utf-8")
    fp_unterminated = tmp_path / "fp_unterm.json"
    fp_unterminated.write_text(fp_lock_text.rstrip("\n"), encoding="utf-8")
    fp_over_term = tmp_path / "fp_over_term.json"
    fp_over_term.write_text(fp_lock_text + "\n", encoding="utf-8")
    fp_over_unterm = tmp_path / "fp_over_unterm.json"
    fp_over_unterm.write_text(fp_lock_text + " ", encoding="utf-8")
    fp_cr_over = tmp_path / "fp_cr_over.json"
    fp_cr_over.write_bytes(b"{\r" + (b"\r" * fp_lines) + b"}")

    monkeypatch.setattr(fp, "MAX_LOCK_LINES", fp_lines)
    assert fp.verify_problem_lock(problem, fp_terminated).problem_id == problem.problem_id
    assert fp.verify_problem_lock(problem, fp_unterminated).problem_id == problem.problem_id
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.verify_problem_lock(problem, fp_over_term)
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.verify_problem_lock(problem, fp_over_unterm)
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.verify_problem_lock(problem, fp_cr_over)
    monkeypatch.undo()

    # flashprove YAML lines
    yaml_text = FLASHPROVE_FIXTURE.read_text(encoding="utf-8")
    yaml_lines = len(yaml_text.splitlines())
    monkeypatch.setattr(fp, "MAX_YAML_LINES", yaml_lines)
    assert fp.parse_flashprove_results_yaml(yaml_text).schema_version == 1
    assert fp.parse_flashprove_results_yaml(yaml_text.rstrip("\n")).schema_version == 1
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.parse_flashprove_results_yaml(yaml_text + "\n")
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.parse_flashprove_results_yaml(yaml_text + "# extra")
    with pytest.raises(fp.FlashProveAdapterError, match="lines"):
        fp.parse_flashprove_results_yaml("\r" * (yaml_lines + 1))
    monkeypatch.undo()

    # lean4 lock lines and source lines
    lean_lock_text = lean4.render_lean4_pack_lock()
    lean_lock_lines = len(lean_lock_text.splitlines())
    lean_term = tmp_path / "lean_term.json"
    lean_term.write_text(lean_lock_text, encoding="utf-8")
    lean_unterm = tmp_path / "lean_unterm.json"
    lean_unterm.write_text(lean_lock_text.rstrip("\n"), encoding="utf-8")
    lean_over = tmp_path / "lean_over.json"
    lean_over.write_text(lean_lock_text + "\n", encoding="utf-8")
    lean_cr = tmp_path / "lean_cr.json"
    lean_cr.write_bytes(b"{\r" + (b"\r" * lean_lock_lines) + b"}")

    monkeypatch.setattr(lean4, "MAX_LOCK_LINES", lean_lock_lines)
    assert lean4.load_lean4_pack_lock(lean_term) == lean4.build_lean4_pack_lock()
    assert lean4.load_lean4_pack_lock(lean_unterm) == lean4.build_lean4_pack_lock()
    with pytest.raises(lean4.Lean4BenchError, match="line count"):
        lean4.load_lean4_pack_lock(lean_over)
    with pytest.raises(lean4.Lean4BenchError, match="line count"):
        lean4.load_lean4_pack_lock(lean_cr)
    monkeypatch.undo()

    lean_task = lean4.list_lean4_proof_tasks()[0]
    ref_lines = len(lean_task.reference_solution.splitlines())
    monkeypatch.setattr(lean4, "MAX_SOURCE_LINES", ref_lines)
    assert lean4.inspect_lean4_source(lean_task.reference_solution, lean_task) == ()
    assert lean4.inspect_lean4_source(lean_task.reference_solution.rstrip("\n"), lean_task) == ()
    assert lean4.render_lean4_unified_diff(lean_task, lean_task.reference_solution)
    assert lean4.render_lean4_unified_diff(lean_task, lean_task.reference_solution.rstrip("\n"))
    assert lean4.inspect_lean4_source(lean_task.reference_solution + "\n", lean_task) == (
        "invalid source size or content",
    )
    assert lean4.inspect_lean4_source(lean_task.reference_solution + " ", lean_task) == (
        "invalid source size or content",
    )
    assert lean4.inspect_lean4_source("\r" * (ref_lines + 1), lean_task) == (
        "invalid source size or content",
    )
    with pytest.raises(lean4.Lean4BenchError, match="bounds"):
        lean4.render_lean4_unified_diff(lean_task, lean_task.reference_solution + "\n")
    with pytest.raises(lean4.Lean4BenchError, match="bounds"):
        lean4.render_lean4_unified_diff(lean_task, "\r" * (ref_lines + 1))
    monkeypatch.undo()

    # dafny lock lines and source lines
    dafny_lock = dafny.build_dafny_pack_lock()
    dafny_lock_text = dafny.render_dafny_pack_lock(dafny_lock)
    dafny_lock_lines = len(dafny_lock_text.splitlines())
    dafny_term = tmp_path / "dafny_term.json"
    dafny_term.write_text(dafny_lock_text, encoding="utf-8")
    dafny_unterm = tmp_path / "dafny_unterm.json"
    dafny_unterm.write_text(dafny_lock_text.rstrip("\n"), encoding="utf-8")
    dafny_over = tmp_path / "dafny_over.json"
    dafny_over.write_text(dafny_lock_text + "\n", encoding="utf-8")
    dafny_cr = tmp_path / "dafny_cr.json"
    dafny_cr.write_bytes(b"{\r" + (b"\r" * dafny_lock_lines) + b"}")

    monkeypatch.setattr(dafny, "MAX_DAFNY_LOCK_LINES", dafny_lock_lines)
    assert dafny.load_dafny_pack_lock(dafny_term) == dafny_lock
    assert dafny.load_dafny_pack_lock(dafny_unterm) == dafny_lock
    with pytest.raises(dafny.DafnyBenchError, match="lines"):
        dafny.load_dafny_pack_lock(dafny_over)
    with pytest.raises(dafny.DafnyBenchError, match="lines"):
        dafny.load_dafny_pack_lock(dafny_cr)
    monkeypatch.undo()

    dafny_task = dafny.list_dafny_repair_tasks()[0]
    dafny_ref_lines = len(dafny_task.reference_solution.splitlines())
    monkeypatch.setattr(dafny, "MAX_DAFNY_SOURCE_LINES", dafny_ref_lines)
    assert dafny.render_dafny_unified_diff(dafny_task, dafny_task.reference_solution)
    assert dafny.render_dafny_unified_diff(dafny_task, dafny_task.reference_solution.rstrip("\n"))
    with pytest.raises(dafny.DafnyBenchError, match="lines"):
        dafny.render_dafny_unified_diff(dafny_task, dafny_task.reference_solution + "\n")
    with pytest.raises(dafny.DafnyBenchError, match="lines"):
        dafny.render_dafny_unified_diff(dafny_task, dafny_task.reference_solution + " ")
    with pytest.raises(dafny.DafnyBenchError, match="lines"):
        dafny.render_dafny_unified_diff(dafny_task, "\r" * (dafny_ref_lines + 1))
