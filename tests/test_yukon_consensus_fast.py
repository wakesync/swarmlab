"""Offline tests for problems/yukon-consensus-fast and its adapter.

No Lean proof is checked and no simulation runs here. The harness is a fake that writes
reports in the shape defined by upstream's scripts/run.py, verifier/verify.py and
simulator/evaluate.py at the pinned commit.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from swarmlab.adapters import yukon_consensus_fast as adapter
from swarmlab.contracts import MetricDirection

Reports = dict[str, dict[str, Any]]
WRAPPER = adapter.PACK_DIR / "verify_wrapper.py"
SUBMISSION = {
    "Solution.lean": b"import ConsensusCandidate.Proofs\n",
    "ConsensusCandidate/Protocol.lean": b"def protocol := 1\n",
    "ConsensusCandidate/Specs/Das.lean": b"-- plain comment\n",
}
WORST = {
    "honest-behaving": 120_000_001,
    "crash": 130_000_000,
    "withhold": 110_000_000,
    "split-brain": 140_000_000,
}
SCORE = 124_000_001  # ceil(0.4 * 120000001 + 0.2 * 380000000)
# The file .cache/mode holds space-separated words that select the behaviour.
FAKE_HARNESS = """\
import json, os, pathlib, shutil, signal, sys, time
root = pathlib.Path.cwd()
candidate = pathlib.Path(sys.argv[sys.argv.index("--submission") + 1])
control = root / ".cache"
mode = (control / "mode").read_text().split()
# Overflow can trigger stop() during the writes, before we start waiting.
# Queue SIGINT before producing any output, even if pytest inherited SIG_IGN.
if "wait-for-sigint" in mode:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGALRM})
def hang():
    try:
        (control / "started").write_text("x")
        time.sleep(60)
    finally:
        (control / "cleaned").write_text("x")
for word, stream in (("noisy-stderr", sys.stderr), ("noisy-stdout", sys.stdout)):
    if word in mode:
        for _ in range(16):
            stream.write("x" * 2**20)
        stream.write("the end")
        stream.flush()
if "wait-for-sigint" in mode:
    signal.alarm(60)
    if signal.sigwait({signal.SIGINT, signal.SIGALRM}) == signal.SIGINT:
        (control / "interrupted").touch()
    sys.exit(1)
if "close-pipes" in mode:
    os.close(1)
    os.close(2)
if "hang" in mode:
    hang()
if "unavailable" in mode:
    print("no docker")
    sys.exit(3)
if "rejected" in mode:
    print("proof rejected")
    sys.exit(1)
if "tamper" in mode:
    (root / "profiles.json").write_text("changed")
(control / "env.json").write_text(json.dumps(sorted(os.environ)))
shutil.copytree(candidate, control / "seen", dirs_exist_ok=True)
(root / "results").mkdir(exist_ok=True)
for name, folder in (("verification", "results"), ("simulation", "results"), ("score", "scripts")):
    if "skip-" + name not in mode:
        shutil.copy(control / (name + ".json"), root / folder / (name + ".json"))
sys.stdout.write((control / "evaluation.json").read_text())
"""


def _load_wrapper() -> ModuleType:
    spec = importlib.util.spec_from_file_location("yukon_consensus_fast_wrapper", WRAPPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = _load_wrapper()


def _reports() -> Reports:
    inputs = {
        "submission_sha256": wrapper.tree_digest(SUBMISSION),
        "contract_sha256": wrapper.CONTRACT_SHA256,
    }
    bound = {**inputs, "profile_sha256": wrapper.PROFILE_SHA256, "artifact_sha256": "a" * 64}
    scoring = {
        "metric": wrapper.METRIC,
        "aggregation": wrapper.AGGREGATION,
        "profile_compliant": True,
    }
    return {
        "verification": {
            "schema_version": 1,
            "stage": "verification",
            "status": "verified",
            "isolation": "docker",
            "extraction_method": "replayed-kernel-codegen",
            "protocol_artifact": {"path": "protocol.tar", "sha256": "a" * 64},
            "kernel_replay": {
                "schema_version": 1,
                "modules": wrapper.module_names(SUBMISSION),
                "replayed_declarations": 4732,
            },
            **inputs,
        },
        "simulation": {
            "schema_version": 1,
            "stage": "simulation",
            "status": "completed",
            "isolation": "confined",
            "profile_status": "ready",
            "seeds": "public",
            "latency_ns": SCORE,
            "latency_floor_ns": wrapper.FLOOR_NS,
            "scenarios": [
                {
                    "id": f"{name}-n7",
                    "behaviour": name,
                    "weight": 1,
                    "decoys": copy.deepcopy(wrapper.DECOYS),
                    "floor_ns": wrapper.FLOOR_NS,
                    # The maximum is unique and first.
                    "latencies_ns": [worst - k for k in range(21)],
                    "worst_ns": worst,
                    "functionality_requests": 5,
                }
                for name, worst in WORST.items()
            ],
            "behaviours": [
                {"id": name, "weight": weight, "numerator": WORST[name], "denominator": 1}
                for name, weight in wrapper.BEHAVIOURS
            ],
            **scoring,
            **bound,
        },
        "evaluation": {
            "schema_version": 1,
            "stage": "simulation",
            "status": "completed",
            "mode": "dev",
            "seeds": "public",
            "score": SCORE,
            "latency_floor_ns": wrapper.FLOOR_NS,
            **bound,
        },
        "score": {
            "score": SCORE,
            "metrics": {
                "verified": True,
                "unit": "ns",
                "mode": "dev",
                "profile_id": wrapper.PROFILE_ID,
                "seeds": "public",
                "verification_seconds": 216,
                "simulation_seconds": 169,
                **scoring,
                **bound,
            },
        },
    }


def _validate(reports: Reports) -> dict[str, Any]:
    return wrapper.validate_reports(
        reports["evaluation"],
        reports["verification"],
        reports["simulation"],
        reports["score"],
        submission_sha256=wrapper.tree_digest(SUBMISSION),
        modules=wrapper.module_names(SUBMISSION),
    )


def _set(reports: Reports, path: str, value: object) -> None:
    *parents, last = path.split(".")
    target: Any = reports
    for key in parents:
        target = target[int(key) if key.isdigit() else key]
    target[int(last) if last.isdigit() else last] = value


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


@pytest.fixture
def checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A candidate checkout and a baked fake harness that share one frozen tree."""
    frozen = {"scripts/run.py": FAKE_HARNESS.encode(), "profiles.json": b"{}\n"}
    monkeypatch.setattr(wrapper, "FROZEN_TREE_SHA256", wrapper.tree_digest(frozen))
    repo, baked = tmp_path / "repo", tmp_path / "baked"
    for root in (repo, baked):
        _write_tree(root, frozen)
        _write_tree(root / "submission", SUBMISSION)
    # A different submission in the baked checkout must never be the one that is graded.
    (baked / "submission/Solution.lean").write_bytes(b"-- stale\n")
    _write_tree(
        baked / ".cache",
        {f"{name}.json": json.dumps(report).encode() for name, report in _reports().items()}
        | {"mode": b"ok"},
    )
    return repo, baked


def test_valid_reports_give_the_recomputed_score() -> None:
    result = _validate(_reports())
    assert result["score"] == SCORE and type(result["score"]) is int
    assert (result["ok"], result["direction"], result["unit"]) == (True, "minimize", "ns")
    assert result["seeds"] == "public"
    assert result["worst_split_brain_ns"] == WORST["split-brain"]


@pytest.mark.parametrize("value", [-1, 0, 1.0, float(SCORE), str(SCORE), True, None, 2**53, 10])
@pytest.mark.parametrize(
    "path",
    [
        "score.score",
        "evaluation.score",
        "simulation.latency_ns",
        "simulation.scenarios.0.latencies_ns.3",
        "simulation.scenarios.2.worst_ns",
    ],
)
def test_bad_numbers_are_rejected_everywhere(path: str, value: object) -> None:
    reports = _reports()
    _set(reports, path, value)
    with pytest.raises(wrapper.VerificationError):
        _validate(reports)


def test_non_integer_latency_below_the_worst_is_rejected() -> None:
    reports = _reports()
    _set(reports, "simulation.scenarios.0.latencies_ns.3", 119_999_990.0)
    with pytest.raises(wrapper.VerificationError, match="not an integer"):
        _validate(reports)


def test_latency_floor_is_exact_for_every_execution() -> None:
    reports = _reports()
    _set(reports, "simulation.scenarios.1.latencies_ns.7", 50_010_000)
    assert _validate(reports)["score"] == SCORE
    _set(reports, "simulation.scenarios.1.latencies_ns.7", 50_009_999)
    with pytest.raises(wrapper.VerificationError, match="50010000"):
        _validate(reports)


def test_order_of_object_keys_does_not_matter() -> None:
    reports = _reports()
    rows = reports["simulation"]["behaviours"]
    reports["simulation"]["behaviours"] = [dict(reversed(row.items())) for row in rows]
    assert _validate(reports)["score"] == SCORE


def test_consistently_forged_score_is_rejected() -> None:
    reports = _reports()
    for path in ("score.score", "evaluation.score", "simulation.latency_ns"):
        _set(reports, path, 60_000_000)
    with pytest.raises(wrapper.VerificationError, match="latency_ns"):
        _validate(reports)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("verification.status", "rejected"),
        ("verification.status", "completed"),
        ("verification.isolation", "none"),
        ("verification.kernel_replay", None),
        ("verification.kernel_replay.replayed_declarations", 0),
        ("verification.kernel_replay.modules", ["Solution"]),
        ("verification.protocol_artifact.sha256", "b" * 64),
        ("verification.submission_sha256", "b" * 64),
        ("verification.contract_sha256", "b" * 64),
        ("score.metrics.verified", False),
        ("score.metrics.verified", 1),
        ("score.metrics.submission_sha256", "b" * 64),
        ("score.metrics.unit", "ms"),
        ("simulation.profile_compliant", False),
        ("simulation.profile_sha256", "b" * 64),
        ("simulation.status", "failed"),
        ("simulation.seeds", "secret"),
        ("simulation.seed_commitment", "b" * 64),
        ("simulation.behaviours", None),
        ("simulation.behaviours", []),
        ("simulation.behaviours.0.id", "crash"),
        ("simulation.behaviours.0.weight", 41),
        ("simulation.behaviours.1.numerator", 130_000_001),
        ("simulation.behaviours.2.numerator", 110_000_000.0),
        ("simulation.behaviours.3.denominator", 2),
        ("simulation.scenarios", []),
        ("simulation.scenarios.1.latencies_ns", [130_000_000]),
        ("simulation.scenarios.1.decoys.0", [0, 2]),
        ("simulation.scenarios.1.behaviour", "honest-behaving"),
        ("evaluation.status", "failed"),
        ("evaluation.mode", "official"),
    ],
)
def test_uncertified_or_unbound_reports_are_rejected(path: str, value: object) -> None:
    reports = _reports()
    _set(reports, path, value)
    with pytest.raises(wrapper.VerificationError):
        _validate(reports)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"score": 1, "score": 2}',
        b'{"a": {"b": 1, "b": 1}}',
        b'{"score": NaN}',
        b'{"score": Infinity}',
        b'{"score": -Infinity}',
        b'{"score": 1} {"score": 2}',
        b"[1]",
        b"",
        b"\xff",
        b"[" * 200_000,
    ],
)
def test_malformed_json_is_rejected(raw: bytes) -> None:
    with pytest.raises(wrapper.VerificationError):
        wrapper.parse_object(raw, "report")


def test_overflowing_float_is_not_a_score() -> None:
    reports = _reports()
    reports["score"] = {**reports["score"], **wrapper.parse_object(b'{"score": 1e999}', "x")}
    with pytest.raises(wrapper.VerificationError):
        _validate(reports)


@pytest.mark.parametrize(
    "name",
    [
        "lakefile.lean",
        "claim.json",
        "README.md",
        "solution.lean",
        "consensuscandidate/A.lean",
        "ConsensusCandidate/A.olean",
        "ConsensusCandidate/a-b.lean",
        "ConsensusCandidate/.lean",
        "ConsensusCandidate/A.lean\n",
        "Other/A.lean",
    ],
)
def test_unexpected_submission_files_are_rejected(name: str) -> None:
    with pytest.raises(wrapper.VerificationError, match="unexpected file"):
        wrapper.check_submission({**SUBMISSION, name: b""})


@pytest.mark.parametrize("missing", ["Solution.lean", "ConsensusCandidate/Protocol.lean"])
def test_required_submission_files(missing: str) -> None:
    files = {name: data for name, data in SUBMISSION.items() if name != missing}
    with pytest.raises(wrapper.VerificationError, match="missing"):
        wrapper.check_submission(files)


@pytest.mark.parametrize(
    "text",
    [
        "theorem x : False := sorry",
        "theorem x : False := by admit",
        "axiom cheat : False",
        "unsafe def x := 1",
        "@[implemented_by y] def x := 1",
        "set_option debug.skipKernelTC true",
        "#eval 1",
        'macro "x" : term => `(1)',
        # Comments and strings are refused too, so no lexer trick can hide a word.
        "/- sorry -/",
        's!"{"a"}" axiom cheat : False',
    ],
)
def test_text_filter_refuses_words_anywhere(text: str) -> None:
    files = {**SUBMISSION, "ConsensusCandidate/A.lean": f"def a := 1\n{text}\n".encode()}
    with pytest.raises(wrapper.VerificationError, match=r"A\.lean:2: forbidden text"):
        wrapper.check_submission(files)


def test_text_filter_accepts_ordinary_names_and_large_files() -> None:
    text = b"theorem axioms_ok : externalValidity = admitted := by simp only [foo]\n"
    start = time.monotonic()
    wrapper.check_submission({**SUBMISSION, "ConsensusCandidate/A.lean": text * 100_000})
    assert time.monotonic() - start < 20


def test_non_utf8_source_is_rejected() -> None:
    with pytest.raises(wrapper.VerificationError, match="UTF-8"):
        wrapper.check_submission({**SUBMISSION, "Solution.lean": b"\xff"})


def test_read_tree_refuses_links_special_files_and_excess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "submission"
    _write_tree(root, SUBMISSION)
    assert wrapper.read_tree(root) == SUBMISSION

    link = root / "ConsensusCandidate/Link.lean"
    for target in (root / "Solution.lean", tmp_path, tmp_path / "missing"):
        link.symlink_to(target)
        with pytest.raises(wrapper.VerificationError, match="link or special"):
            wrapper.read_tree(root)
        link.unlink()
    os.mkfifo(link)
    with pytest.raises(wrapper.VerificationError, match="link or special"):
        wrapper.read_tree(root)
    link.unlink()

    link.symlink_to(root / "Solution.lean")
    with pytest.raises(OSError):
        wrapper.read_file(link, 100)
    link.unlink()

    alias = tmp_path / "alias"
    alias.symlink_to(root)
    with pytest.raises(wrapper.VerificationError, match="not a real directory"):
        wrapper.read_tree(alias)

    for limit in ("MAX_FILE_BYTES", "MAX_SUBMISSION_BYTES", "MAX_ENTRIES"):
        with monkeypatch.context() as patch:
            patch.setattr(wrapper, limit, 3)
            with pytest.raises(wrapper.VerificationError):
                wrapper.read_tree(root)


def test_read_file_refuses_a_fifo_without_blocking(tmp_path: Path) -> None:
    # A file can be swapped for a FIFO after its directory was listed.
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(wrapper.VerificationError, match="not a regular file"):
        wrapper.read_file(tmp_path / "fifo", 100)


def test_run_grades_the_staged_candidate(
    checkouts: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    repo, baked = checkouts
    monkeypatch.setenv("CONSENSUS_SEED_KEY", "k" * 40)
    monkeypatch.setenv("LEAN_PATH", "/evil")
    assert wrapper.main(["--repo", str(repo), "--baked-repo", str(baked)]) == 0
    first = capsys.readouterr().out
    assert first.count("\n") == 1 and json.loads(first)["score"] == SCORE
    seen = wrapper.read_tree(baked / ".cache/seen")
    assert seen == SUBMISSION
    environment = json.loads((baked / ".cache/env.json").read_text())
    assert not {"CONSENSUS_SEED_KEY", "LEAN_PATH"} & set(environment)
    # The stage is removed, and a second run prints the same bytes.
    assert [path.name for path in (baked / ".work").iterdir()] == ["swarmlab.lock"]
    assert wrapper.main(["--repo", str(repo), "--baked-repo", str(baked)]) == 0
    assert capsys.readouterr().out == first


@pytest.mark.parametrize(
    ("mode", "code"), [("rejected", 1), ("unavailable", 3), ("tamper", 1), ("ok", 0)]
)
def test_exit_codes(checkouts: tuple[Path, Path], capsys: Any, mode: str, code: int) -> None:
    repo, baked = checkouts
    (baked / ".cache/mode").write_text(mode)
    assert wrapper.main(["--repo", str(repo), "--baked-repo", str(baked)]) == code
    assert bool(capsys.readouterr().out) == (code == 0)


@pytest.mark.parametrize(
    ("mode", "code", "message"),
    [
        ("noisy-stderr", 0, ""),
        ("noisy-stderr unavailable", 3, "stderr (truncated, last 2000 of 16777223 bytes): xx"),
        ("noisy-stderr rejected", 1, "stderr (truncated, last 2000 of 16777223 bytes): xx"),
        ("noisy-stdout", 1, "stdout exceeds 1048576 bytes"),
        ("noisy-stdout unavailable", 1, "stdout exceeds 1048576 bytes"),
        ("noisy-stderr noisy-stdout", 1, "stdout exceeds 1048576 bytes"),
    ],
)
def test_noisy_harness_output_is_bounded(
    checkouts: tuple[Path, Path], capsys: Any, mode: str, code: int, message: str
) -> None:
    repo, baked = checkouts
    (baked / ".cache/mode").write_text(mode)
    assert wrapper.main(["--repo", str(repo), "--baked-repo", str(baked)]) == code
    output = capsys.readouterr()
    assert bool(output.out) == (code == 0)
    assert message in output.err and len(output.err) < 5_000
    if "truncated" in message:
        assert "the end" in output.err


@pytest.mark.parametrize(
    "mode", ["noisy-stderr", "noisy-stderr unavailable", "noisy-stdout", "noisy-stdout rejected"]
)
def test_harness_output_stays_off_disk_and_out_of_memory(
    checkouts: tuple[Path, Path], mode: str
) -> None:
    _, baked = checkouts
    (baked / ".cache/mode").write_text(mode)
    stage = baked / "stage"
    stage.mkdir()
    expected = contextlib.nullcontext()
    if mode != "noisy-stderr":
        expected = pytest.raises(wrapper.VerificationError)
    tracemalloc.start()
    try:
        with expected:
            wrapper.run_harness(baked, baked / "submission", stage)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The fake harness writes 16 MiB. The wrapper keeps at most 1 MiB of stdout.
    assert peak < 4 * 2**20
    assert list(stage.iterdir()) == []


def test_stdout_limit_stops_a_harness_that_is_still_running(checkouts: tuple[Path, Path]) -> None:
    repo, baked = checkouts
    (baked / ".cache/mode").write_text("noisy-stdout wait-for-sigint")
    start = time.monotonic()
    with pytest.raises(wrapper.VerificationError, match="stdout exceeds"):
        wrapper.verify(repo, baked)
    assert time.monotonic() - start < 30
    assert (baked / ".cache/interrupted").exists()


@pytest.mark.parametrize("name", ["verification", "simulation", "score"])
def test_reports_of_an_earlier_run_are_never_scored(
    checkouts: tuple[Path, Path], capsys: Any, name: str
) -> None:
    repo, baked = checkouts
    args = ["--repo", str(repo), "--baked-repo", str(baked)]
    assert wrapper.main(args) == 0
    (baked / ".cache/mode").write_text(f"skip-{name}")
    capsys.readouterr()
    # The harness exits 0, and the old report would match this submission exactly.
    assert wrapper.main(args) == 1
    output = capsys.readouterr()
    assert output.out == "" and f"{name}.json" in output.err


def test_submission_changed_after_validation_is_graded_as_validated(
    checkouts: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, baked = checkouts
    check = wrapper.check_submission

    def check_then_change(files: dict[str, bytes]) -> None:
        check(files)
        (repo / "submission/Solution.lean").write_text("axiom cheat : False")
        (repo / "submission/ConsensusCandidate/Late.lean").write_text("axiom cheat : False")

    monkeypatch.setattr(wrapper, "check_submission", check_then_change)
    result = wrapper.verify(repo, baked)
    assert wrapper.read_tree(baked / ".cache/seen") == SUBMISSION
    assert result["submission_sha256"] == wrapper.tree_digest(SUBMISSION)


def test_hard_linked_submission_file_is_staged_as_a_private_copy(
    checkouts: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, baked = checkouts
    outside = tmp_path / "outside.lean"
    outside.write_bytes(SUBMISSION["Solution.lean"])
    (repo / "submission/Solution.lean").unlink()
    (repo / "submission/Solution.lean").hardlink_to(outside)
    run = wrapper.run_harness

    def change_then_run(baked: Path, candidate: Path, stage: Path) -> dict[str, object]:
        assert (candidate / "Solution.lean").stat().st_nlink == 1
        outside.write_text("axiom cheat : False")
        return run(baked, candidate, stage)

    monkeypatch.setattr(wrapper, "run_harness", change_then_run)
    assert wrapper.verify(repo, baked)["score"] == SCORE
    assert wrapper.read_tree(baked / ".cache/seen") == SUBMISSION


def test_case_variants_of_a_module_stay_separate_files() -> None:
    files = {
        **SUBMISSION,
        "ConsensusCandidate/specs/das.lean": b"def b := 2\n",
    }
    wrapper.check_submission(files)
    assert "ConsensusCandidate.specs.das" in wrapper.module_names(files)
    assert wrapper.tree_digest(files) != wrapper.tree_digest(SUBMISSION)


def _edit_harness(repo: Path) -> None:
    (repo / "scripts/run.py").write_text("print('forged')")


def _add_sibling(repo: Path) -> None:
    _write_tree(repo, {"submission-evil/Solution.lean": b""})


def _add_case_variant(repo: Path) -> None:
    _write_tree(repo, {"Submission/Solution.lean": b""})


def _add_build_script(repo: Path) -> None:
    _write_tree(repo, {"submission/lakefile.lean": b""})


def _link_submission(repo: Path) -> None:
    (repo / "submission").rename(repo.parent / "moved")
    (repo / "submission").symlink_to(repo.parent / "moved")


def _link_file(repo: Path) -> None:
    (repo / "submission/ConsensusCandidate/A.lean").symlink_to(repo / "submission/Solution.lean")


def _link_directory(repo: Path) -> None:
    (repo / "submission/ConsensusCandidate/Dir").symlink_to(repo / "scripts")


def _add_fifo(repo: Path) -> None:
    os.mkfifo(repo / "submission/ConsensusCandidate/A.lean")


def _add_case_variant_of_solution(repo: Path) -> None:
    _write_tree(repo, {"submission/solution.lean": b""})


def _add_case_variant_of_directory(repo: Path) -> None:
    _write_tree(repo, {"submission/consensuscandidate/A.lean": b""})


@pytest.mark.parametrize(
    "change",
    [
        _edit_harness,
        _add_sibling,
        _add_case_variant,
        _add_build_script,
        _link_submission,
        _link_file,
        _link_directory,
        _add_fifo,
        _add_case_variant_of_solution,
        _add_case_variant_of_directory,
    ],
)
def test_changes_outside_the_allowed_files_are_rejected(
    checkouts: tuple[Path, Path], change: Callable[[Path], None]
) -> None:
    repo, baked = checkouts
    change(repo)
    with pytest.raises(wrapper.VerificationError):
        wrapper.verify(repo, baked)
    assert not (baked / ".cache/seen").exists(), "the harness must not have run"


def test_tampered_baked_harness_and_overlapping_runs_are_refused(
    checkouts: tuple[Path, Path],
) -> None:
    repo, baked = checkouts
    (baked / ".work").mkdir()
    with (baked / ".work/swarmlab.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(wrapper.HarnessUnavailable, match="another run"):
            wrapper.verify(repo, baked)
    (baked / "profiles.json").write_text("easier")
    with pytest.raises(wrapper.VerificationError, match="baked harness"):
        wrapper.verify(repo, baked)
    assert not (baked / ".cache/seen").exists(), "the harness must not have run"


@pytest.mark.parametrize("mode", ["hang", "close-pipes hang", "noisy-stderr hang"])
def test_timeout_interrupts_the_harness_so_it_can_clean_up(
    checkouts: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    repo, baked = checkouts
    (baked / ".cache/mode").write_text(mode)
    monkeypatch.setattr(wrapper, "HARNESS_TIMEOUT_SECONDS", 3.0)
    with pytest.raises(wrapper.VerificationError, match="time limit"):
        wrapper.verify(repo, baked)
    assert (baked / ".cache/cleaned").exists()


def test_sigterm_interrupts_the_harness_so_it_can_clean_up(
    checkouts: tuple[Path, Path],
) -> None:
    repo, baked = checkouts
    (baked / ".cache/mode").write_text("hang")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import verify_wrapper as w; "
        "w.FROZEN_TREE_SHA256 = sys.argv[2]; "
        "sys.exit(w.main(['--repo', sys.argv[3], '--baked-repo', sys.argv[4]]))"
    )
    argv = [str(WRAPPER.parent), wrapper.FROZEN_TREE_SHA256, str(repo), str(baked)]
    process = subprocess.Popen([sys.executable, "-B", "-c", code, *argv])
    try:
        deadline = time.monotonic() + 30
        while not (baked / ".cache/started").exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        process.kill()
        process.wait()
    assert (baked / ".cache/cleaned").exists()


def _patch(path: str, *, mode: str = "100644") -> str:
    return (
        f"diff --git a/{path} b/{path}\nnew file mode {mode}\n"
        f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+def a := 1\n"
    )


@pytest.mark.parametrize(
    "path", ["submission/Solution.lean", "submission/ConsensusCandidate/Specs/New.lean"]
)
def test_patch_inside_submission_is_accepted(path: str) -> None:
    assert adapter.validate_candidate_patch(_patch(path)).ok


@pytest.mark.parametrize(
    "path",
    [
        "submission-evil/Solution.lean",
        "Submission/Solution.lean",
        "submission/solution.lean",
        "submission/Solution.lean/",
        "submission/Solution.lean/A.lean",
        "submission/lakefile.lean",
        "submission/ConsensusCandidate/a.sh",
        "submission/ConsensusCandidate/../../scripts/run.py",
        "scripts/run.py",
        "simulator/evaluate.py",
        "profiles/dev/profile.json",
        "verifier/verify.py",
        "baseline/submission/Solution.lean",
        "lakefile.lean",
        "new-file.txt",
    ],
)
def test_patch_outside_allowed_files_is_rejected(path: str) -> None:
    assert not adapter.validate_candidate_patch(_patch(path)).ok


def test_symlink_and_empty_patches_are_rejected() -> None:
    path = "submission/ConsensusCandidate/A.lean"
    assert not adapter.validate_candidate_patch(_patch(path, mode="120000")).ok
    assert not adapter.validate_candidate_patch("").ok


def test_problem_spec_manifest_and_wrapper_agree() -> None:
    spec = adapter.build_yukon_consensus_fast_problem()
    manifest = json.loads((adapter.PACK_DIR / "manifest.json").read_text())
    assert spec.verifier.direction is MetricDirection.MINIMIZE
    assert spec.verifier.timeout_seconds > (
        wrapper.HARNESS_TIMEOUT_SECONDS + wrapper.STOP_GRACE_SECONDS
    )
    assert spec.baseline_metric is None
    assert spec.base_sha == manifest["upstream"]["commit"] == wrapper.UPSTREAM_COMMIT
    digests = manifest["digests"]
    assert digests["contract_sha256"] == wrapper.CONTRACT_SHA256
    assert digests["profile_sha256"] == wrapper.PROFILE_SHA256
    assert digests["frozen_tree_sha256"] == wrapper.FROZEN_TREE_SHA256
    scoring = manifest["scoring"]
    assert scoring["behaviour_weights_percent"] == dict(wrapper.BEHAVIOURS)
    assert scoring["executions"] == len(wrapper.BEHAVIOURS) * len(wrapper.DECOYS) == 84
    assert scoring["latency_floor_ns"] == wrapper.FLOOR_NS
    assert (scoring["unit"], scoring["seed_mode"]) == ("ns", wrapper.SEEDS)
    assert {row["evidence"] for row in manifest["reference_scores"]} == {"CLAIMED_ONLY"}


def test_pack_lock_detects_every_kind_of_drift(tmp_path: Path) -> None:
    adapter.verify_yukon_consensus_fast_pack(adapter.PACK_DIR, adapter.PACK_DIR / "lock.json")

    def broken(change: Callable[[Path], object]) -> None:
        pack = tmp_path / "pack"
        shutil.copytree(adapter.PACK_DIR, pack)
        change(pack)
        with pytest.raises(adapter.YukonConsensusFastError):
            adapter.verify_yukon_consensus_fast_pack(pack, pack / "lock.json")
        shutil.rmtree(pack)

    for name in (*adapter.FILE_SHA256, "lock.json"):
        broken(lambda pack, name=name: (pack / name).write_bytes(b"{}"))
        broken(lambda pack, name=name: (pack / name).unlink())
    broken(lambda pack: (pack / "problem.json").write_text("{}"))
    broken(lambda pack: (pack / ".hidden").mkdir())

    def link_readme(pack: Path) -> None:
        (pack / "README.md").unlink()
        (pack / "README.md").symlink_to(adapter.PACK_DIR / "README.md")

    broken(link_readme)
