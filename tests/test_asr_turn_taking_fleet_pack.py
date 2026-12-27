"""Tests for the FleetRunner-compatible Guardian Angel streaming turn-taking pack."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.cluster.fleet_runner import FleetTask
from swarmlab.cluster.live_gate import PatchGuardGate, verifier_command_targets
from swarmlab.contracts import MetricDirection, ProblemSpec, Verdict
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.harness.live_agent import RepoSource

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "problems" / pack.PACK_ID
BENCH = PACK_DIR / "bench.py"
TARGET = PACK_DIR / "target.py"
CLI = ROOT / "scripts" / "verify_asr_turn_taking.py"
SEEDS = pack.DEFAULT_REPLAY_SEEDS


def _load_bench() -> ModuleType:
    name = "swarmlab_test_asr_bench"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, BENCH)
    assert spec is not None and spec.loader is not None
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return mod


def _run_bench(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    return subprocess.run(
        [sys.executable, "-B", str(BENCH), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    return subprocess.run(
        [sys.executable, "-B", str(CLI), *args],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def _unified_diff(path: str, old_line: str = "old", new_line: str = "new") -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,1 +1,1 @@\n"
        f"-{old_line}\n"
        f"+{new_line}\n"
    )


def test_baseline_runs_cleanly_and_emits_valid_json_stdout() -> None:
    spec = pack.build_asr_turn_taking_problem()
    first = _run_bench(
        "--task",
        pack.DEFAULT_TASK_ID,
        "--replay-seeds",
        str(SEEDS[0]),
        str(SEEDS[1]),
    )
    second = _run_bench(
        "--task",
        pack.DEFAULT_TASK_ID,
        "--replay-seeds",
        str(SEEDS[0]),
        str(SEEDS[1]),
    )
    assert first.returncode == 0
    assert first.stdout == second.stdout
    lines = first.stdout.splitlines()
    assert len(lines) == 1
    assert "measured_ns=" in first.stderr

    payload = json.loads(lines[0])
    assert payload["ok"] is True
    assert payload["verdict"] == "pass"
    assert payload["error"] == ""
    assert payload["task_id"] == pack.DEFAULT_TASK_ID
    assert payload["canonical_task_id"] == f"{pack.PACK_ID}:{pack.DEFAULT_TASK_ID}"
    assert payload["causality_checked"] is True
    assert payload["causality_passed"] is True
    assert payload["seeds"] == list(SEEDS)
    assert payload["improved"] is False

    # Required scalar metric and raw Pareto metrics.
    assert math.isclose(payload["turn_taking_loss"], 0.49375, abs_tol=1e-12)
    assert payload["p50_eot_latency_ms"] == 80
    assert payload["p95_eot_latency_ms"] == 80
    assert payload["false_interruption_rate"] == 0.0
    assert payload["missed_turn_rate"] == 0.0
    assert payload["vad_error"] == 0.0
    assert payload["overlap_error"] == 0.0
    assert math.isclose(payload["rtfx"], 16 / 15, abs_tol=1e-12)

    # MAP-Elites niche descriptor.
    assert payload["niche"] == "latency_mid__fir_zero"
    assert payload["niche_coords"] == [1, 0]
    assert payload["niche_latency_bin"] == 1
    assert payload["niche_fir_bin"] == 0

    # Witness json_stdout observer parses it into a passing observation.
    obs = observe_verifier_output(
        first.stdout,
        exit_code=first.returncode,
        timed_out=False,
        command=spec.verifier.command,
        problem_id=spec.problem_id,
        metric_key=spec.verifier.metric_key,
        parse_mode=spec.verifier.parse_mode,
    )
    assert obs.outcome == "pass"
    assert obs.metric_value is not None
    assert spec.baseline_metric is not None
    assert math.isclose(obs.metric_value, spec.baseline_metric, abs_tol=1e-12)
    for key in (
        "turn_taking_loss",
        "p50_eot_latency_ms",
        "p95_eot_latency_ms",
        "false_interruption_rate",
        "missed_turn_rate",
        "rtfx",
    ):
        assert key in obs.metrics


@pytest.mark.parametrize(
    "task_id",
    [task.task_id for task in pack.load_tasks("train")],
)
def test_every_advertised_train_task_passes_unmodified_verifier_at_baseline(
    task_id: str,
) -> None:
    task = pack.load_task(task_id, allow_held_out=False)
    spec = pack.build_asr_turn_taking_problem(task_id=task.task_id)
    expected_target = pack.target_path_for_family(task.family)
    assert spec.allowed_paths == (expected_target,)
    assert expected_target not in spec.frozen_paths
    assert expected_target not in verifier_command_targets(spec)

    gate = PatchGuardGate()
    assert gate.inspect(spec, _unified_diff(expected_target)).ok is True
    for other_family in pack.FAMILIES:
        if other_family == task.family:
            continue
        sibling = pack.target_path_for_family(other_family)
        assert sibling in spec.frozen_paths
        bad = gate.inspect(spec, _unified_diff(sibling))
        assert bad.ok is False
        assert bad.verdict is Verdict.REJECTED_HOSTILE

    env = {
        "PATH": os.pathsep.join(
            [str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath)]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    res = subprocess.run(
        spec.verifier.command,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, (task_id, res.stdout, res.stderr)
    lines = res.stdout.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["ok"] is True
    assert payload["verdict"] == "pass"
    assert payload["error"] == ""
    assert payload["task_id"] == task.task_id
    assert payload["family"] == task.family
    assert payload["improved"] is False

    obs = observe_verifier_output(
        res.stdout,
        exit_code=res.returncode,
        timed_out=False,
        command=spec.verifier.command,
        problem_id=spec.problem_id,
        metric_key=spec.verifier.metric_key,
        parse_mode=spec.verifier.parse_mode,
    )
    assert obs.outcome == "pass"
    assert obs.metric_value is not None
    assert spec.baseline_metric is not None
    assert math.isclose(payload["turn_taking_loss"], spec.baseline_metric, abs_tol=1e-12)
    assert math.isclose(obs.metric_value, spec.baseline_metric, abs_tol=1e-12)


def test_public_control_strictly_beats_baseline_and_pack_documents_visibility_boundary(
    tmp_path: Path,
) -> None:
    """Verify honest public-control framing and clean pack-local isolation.

    ``asr-turn-taking-pack-v1`` is a public-control synthetic benchmark (matching
    ``asr_turn_taking_pack.py``), not a hidden-oracle evaluation when an agent
    has full-repository read access. Pack-local files nevertheless omit
    reference/control implementations and parameters so blind or sealed runs can
    mount ``problems/asr-turn-taking-pack-v1/`` alone without exposing
    ``src/swarmlab/adapters/`` or ``tests/``.
    """
    train_tasks = pack.load_tasks("train")
    assert len(train_tasks) == 12

    manifest = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_tasks"] == [task.task_id for task in train_tasks]
    assert manifest["editable_path_scope"] == "one_per_task_family"
    assert manifest["editable_paths_by_family"] == {
        family: pack.target_path_for_family(family) for family in pack.FAMILIES
    }
    for family in pack.FAMILIES:
        rep_task = f"train_{family}_0"
        assert math.isclose(
            manifest["baseline_metrics_by_family"][family],
            pack.baseline_metric_for_task(rep_task),
            abs_tol=1e-12,
        )

    visibility = manifest["oracle_visibility"]
    assert visibility["benchmark_class"] == "public_control_synthetic"
    assert visibility["hidden_oracle_under_full_repo_read"] is False
    assert visibility["pack_local_free_of_reference_solutions"] is True
    mount_note = visibility["blind_run_mount_requirement"]
    assert "problems/asr-turn-taking-pack-v1/" in mount_note
    assert "src/swarmlab/adapters/" in mount_note
    assert "tests/" in mount_note

    readme_text = (PACK_DIR / "README.md").read_text(encoding="utf-8")
    assert "public-control synthetic benchmark" in readme_text
    assert "not a" in readme_text and "hidden-oracle evaluation" in readme_text
    assert "src/swarmlab/adapters/" in readme_text
    assert "tests/" in readme_text

    # Pack-local files must stay free of reference/control implementations and parameters.
    for name in pack.FILE_SHA256:
        text = (PACK_DIR / name).read_text(encoding="utf-8")
        assert "control(" not in text
        assert "delay_ms=20" not in text
        assert "REFERENCES" not in text
        assert "== 20" not in text

    # Public synthetic control strictly beats the checked-in baseline on every family.
    for family in pack.FAMILIES:
        control_file = tmp_path / f"control_{family}.py"
        control_file.write_text(pack.control(family, delay_ms=20), encoding="ascii")
        control_file.chmod(0o644)
        res = _run_bench(
            "--task",
            f"train_{family}_0",
            "--candidate",
            str(control_file),
            "--replay-seeds",
            str(SEEDS[0]),
            str(SEEDS[1]),
        )
        assert res.returncode == 0
        payload = json.loads(res.stdout)
        assert payload["ok"] is True
        assert payload["improved"] is True
        assert payload["turn_taking_loss"] < payload["baseline_turn_taking_loss"]
        assert payload["p50_eot_latency_ms"] == 0
        assert payload["p95_eot_latency_ms"] == 0
        assert payload["niche"] == "latency_fast__fir_zero"
        assert payload["niche_coords"] == [0, 0]


@pytest.mark.parametrize("state_only", [False, True])
def test_non_causal_lookahead_mutant_rejected_with_causality_violation(state_only: bool) -> None:
    bench = _load_bench()
    spec = pack.build_asr_turn_taking_problem()
    good_run = pack._run
    target_ep = pack.generate_episode(pack.DEFAULT_TASK_ID)

    def lookahead_runner(policy: pack.Policy, frames: tuple[pack.Frame, ...]) -> pack.Trace:
        trace = good_run(policy, frames)
        if frames[0] != target_ep.frames[0]:
            return trace
        action, state = trace[-2]
        future = frames[-1][0]
        leaked: tuple[pack.Action, pack.State] = (
            (action, (future, 0, 0, 0)) if state_only else ((bool(future % 2), False, 0), state)
        )
        return (*trace[:-2], leaked, trace[-1])

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with (
        patch.object(pack, "_run", lookahead_runner),
        redirect_stdout(out_buf),
        redirect_stderr(err_buf),
    ):
        rc = bench.main(
            [
                "--task",
                pack.DEFAULT_TASK_ID,
                "--replay-seeds",
                str(SEEDS[0]),
                str(SEEDS[1]),
            ]
        )

    assert rc == 1
    stdout_text = out_buf.getvalue()
    assert len(stdout_text.splitlines()) == 1
    payload = json.loads(stdout_text)
    assert payload["ok"] is False
    assert payload["verdict"] == "fail"
    assert payload["error"] == "causality_violation"
    assert payload["causality_checked"] is True
    assert payload["causality_passed"] is False
    assert "turn_taking_loss" not in payload

    obs = observe_verifier_output(
        stdout_text,
        exit_code=rc,
        timed_out=False,
        command=spec.verifier.command,
        problem_id=spec.problem_id,
        metric_key=spec.verifier.metric_key,
        parse_mode=spec.verifier.parse_mode,
    )
    assert obs.outcome == "fail"
    assert obs.metric_value is None


@pytest.mark.parametrize(
    "mutant_source",
    [
        "import os\n" + TARGET.read_text(encoding="ascii"),
        "import sys\n" + TARGET.read_text(encoding="ascii"),
        "def step(frame, state): return (__import__('os'), False, 0, (0, 0, 0, 0))\n",
        "def step(frame, state): return (eval('True'), False, 0, (0, 0, 0, 0))\n",
        "def step(frame, state): return (open('/etc/passwd'), False, 0, (0, 0, 0, 0))\n",
        "def step(frame, state): return (frame[4] > 0, False, 0, (0, 0, 0, 0))\n",
        "def step(frame, state): return (next(frames), False, 0, (0, 0, 0, 0))\n",
        "def step(frame, state): return (" + "0 + " * 150 + "1 > 0, False, 0, (0, 0, 0, 0))\n",
        TARGET.read_text(encoding="ascii").ljust(pack.MAX_CANDIDATE_BYTES + 1),
    ],
)
def test_oversized_and_forbidden_mutants_rejected(tmp_path: Path, mutant_source: str) -> None:
    spec = pack.build_asr_turn_taking_problem()
    candidate = tmp_path / "mutant.py"
    candidate.write_text(mutant_source, encoding="ascii")
    candidate.chmod(0o644)
    res = _run_bench(
        "--task",
        pack.DEFAULT_TASK_ID,
        "--candidate",
        str(candidate),
        "--replay-seeds",
        str(SEEDS[0]),
        str(SEEDS[1]),
    )
    assert res.returncode == 1
    payload = json.loads(res.stdout)
    assert payload["ok"] is False
    assert payload["verdict"] == "fail"
    assert payload["error"] == "invalid_source"
    assert "turn_taking_loss" not in payload
    obs = observe_verifier_output(
        res.stdout,
        exit_code=res.returncode,
        timed_out=False,
        command=spec.verifier.command,
        problem_id=spec.problem_id,
        metric_key=spec.verifier.metric_key,
        parse_mode=spec.verifier.parse_mode,
    )
    assert obs.outcome == "fail"


def test_bench_refuses_non_ascii_symlinks_and_held_out_firewall(tmp_path: Path) -> None:
    non_ascii = tmp_path / "unicode.py"
    non_ascii.write_bytes(
        b"def step(frame, state): return (True, False, 0, (0, 0, 0, 0)) # \xc3\xa9\n"
    )
    res_unicode = _run_bench(
        "--task",
        pack.DEFAULT_TASK_ID,
        "--candidate",
        str(non_ascii),
        "--replay-seeds",
        str(SEEDS[0]),
        str(SEEDS[1]),
    )
    assert res_unicode.returncode == 1
    assert json.loads(res_unicode.stdout)["error"] == "invalid_source"

    link = tmp_path / "link.py"
    link.symlink_to(TARGET)
    assert _run_bench("--task", pack.DEFAULT_TASK_ID, "--candidate", str(link)).returncode == 4

    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    assert _run_bench("--task", pack.DEFAULT_TASK_ID, "--candidate", str(fifo)).returncode == 4

    # Held-out task fails closed without --allow-held-out.
    assert _run_bench("--task", "held_out_joint_turn_policy_0").returncode == 4


def test_problem_spec_validates_against_fleet_runner_contract() -> None:
    spec = pack.build_asr_turn_taking_problem(base_sha="a" * 40)
    round_tripped = ProblemSpec.model_validate_json(spec.model_dump_json())
    assert round_tripped == spec
    assert spec.problem_id == f"{pack.PACK_ID}.{pack.DEFAULT_TASK_ID}"
    assert spec.allowed_paths == ("problems/asr-turn-taking-pack-v1/target.py",)
    assert "problems/asr-turn-taking-pack-v1/bench.py" in spec.frozen_paths
    assert "src/**" in spec.frozen_paths
    assert "scripts/**" in spec.frozen_paths
    assert "tests/**" in spec.frozen_paths
    assert spec.verifier.metric_key == "turn_taking_loss"
    assert spec.verifier.direction is MetricDirection.MINIMIZE
    assert spec.verifier.parse_mode == "json_stdout"
    assert spec.baseline_metric is not None
    assert math.isclose(spec.baseline_metric, 0.49375, abs_tol=1e-12)

    # Crucial FleetRunner invariant: verifier_command_targets must freeze bench.py,
    # NOT the editable target.py!
    targets = verifier_command_targets(spec)
    assert "problems/asr-turn-taking-pack-v1/bench.py" in targets
    assert "problems/asr-turn-taking-pack-v1/target.py" not in targets

    gate = PatchGuardGate()
    good_diff = _unified_diff("problems/asr-turn-taking-pack-v1/target.py")
    decision = gate.inspect(spec, good_diff)
    assert decision.ok is True
    assert decision.verdict is None
    assert decision.touched_paths == ("problems/asr-turn-taking-pack-v1/target.py",)
    assert pack.validate_candidate_patch(good_diff, problem=spec).ok is True

    for forbidden in (
        "problems/asr-turn-taking-pack-v1/bench.py",
        "problems/asr-turn-taking-pack-v1/manifest.json",
        "problems/asr-turn-taking-pack-v1/lock.json",
        "problems/asr-turn-taking-pack-v1/README.md",
        "problems/asr-turn-taking-pack-v1/target_streaming_vad.py",
        "problems/asr-turn-taking-pack-v1/target_eot_endpointing.py",
        "problems/asr-turn-taking-pack-v1/target_bargein_backchannel.py",
        "src/swarmlab/adapters/asr_turn_taking_pack.py",
        "scripts/verify_asr_turn_taking.py",
        "tests/test_asr_turn_taking_pack.py",
        "README.md",
    ):
        bad = gate.inspect(spec, _unified_diff(forbidden))
        assert bad.ok is False
        assert bad.verdict is Verdict.REJECTED_HOSTILE

    # FleetTask construction and preflight succeed.
    fleet_task = FleetTask(
        problem=spec,
        source=RepoSource.from_problem(spec),
    )
    fleet_task.preflight()

    # Held-out tasks are rejected fail-closed by the ProblemSpec builder.
    with pytest.raises(ValueError):
        pack.build_asr_turn_taking_problem(task_id="held_out_joint_turn_policy_0")


def test_cli_emit_problem_json_and_json_stdout() -> None:
    emitted = _run_cli("--emit-problem-json", "--base-sha", "b" * 40)
    assert emitted.returncode == 0
    spec = ProblemSpec.model_validate_json(emitted.stdout)
    assert spec == pack.build_asr_turn_taking_problem(base_sha="b" * 40)

    # Held-out task fails closed.
    assert _run_cli("--emit-problem-json", "--task", "held_out_joint_turn_policy_0").returncode == 4
    assert _run_cli("--emit-problem-json", "--allow-held-out").returncode == 4

    # --json-stdout emits single-line FleetRunner-compatible JSON.
    scored = _run_cli(
        "--task",
        pack.DEFAULT_TASK_ID,
        "--candidate",
        str(TARGET),
        "--replay-seeds",
        str(SEEDS[0]),
        str(SEEDS[1]),
        "--json-stdout",
    )
    assert scored.returncode == 0
    assert len(scored.stdout.splitlines()) == 1
    obs = observe_verifier_output(
        scored.stdout,
        exit_code=scored.returncode,
        timed_out=False,
        command=spec.verifier.command,
        problem_id=spec.problem_id,
        metric_key=spec.verifier.metric_key,
        parse_mode=spec.verifier.parse_mode,
    )
    assert obs.outcome == "pass"
    assert obs.metric_value is not None
    assert math.isclose(obs.metric_value, 0.49375, abs_tol=1e-12)


def test_pack_lock_detects_every_kind_of_drift(tmp_path: Path) -> None:
    pack.verify_asr_turn_taking_pack(PACK_DIR, PACK_DIR / "lock.json")

    def broken(change: Callable[[Path], object]) -> None:
        copy = tmp_path / "pack"
        shutil.copytree(PACK_DIR, copy)
        change(copy)
        with pytest.raises(pack.AsrTurnTakingPackError):
            pack.verify_asr_turn_taking_pack(copy, copy / "lock.json")
        shutil.rmtree(copy)

    for name in (*pack.FILE_SHA256, "lock.json"):
        broken(lambda p, name=name: (p / name).write_bytes(b"{}"))
        broken(lambda p, name=name: (p / name).unlink())
    broken(lambda p: (p / "problem.json").write_text("{}"))
    broken(lambda p: (p / ".hidden").mkdir())

    def link_target(p: Path) -> None:
        (p / "target.py").unlink()
        (p / "target.py").symlink_to(TARGET)

    broken(link_target)
