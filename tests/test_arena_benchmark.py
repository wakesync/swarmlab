"""Tests for Layer 1B ArenaRunner, grafting, and scripts/run_arena_benchmark.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

import pytest

from swarmlab.adapters.dafny_bench import (
    DafnyRepairTask,
    build_dafny_anti_vacuity_config,
    build_dafny_problem_spec,
    list_dafny_repair_tasks,
    materialize_dafny_task_repo,
    render_dafny_unified_diff,
)
from swarmlab.contracts import LedgerStore, ModelInfo, ProblemSpec, Verdict
from swarmlab.harness import (
    ArenaConfig,
    ArenaParticipant,
    ArenaRunner,
    BenchmarkTaskEntry,
    ModelAdapter,
    ModelProposal,
    render_benchmark_markdown,
)
from swarmlab.sandbox import LocalProcessBackend, verify_attempt

ROOT = Path(__file__).resolve().parents[1]


class _RunArenaModule(Protocol):
    main: Callable[[Sequence[str] | None], int]


def _load_run_arena_module() -> _RunArenaModule:
    name = "swarmlab_test_run_arena_benchmark"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_RunArenaModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "run_arena_benchmark.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return cast(_RunArenaModule, mod)


def _make_dafny_entry(
    task: DafnyRepairTask,
    repo_dir: Path,
    backend: LocalProcessBackend,
) -> BenchmarkTaskEntry:
    _, base_sha = materialize_dafny_task_repo(task, repo_dir)
    expected = task.reference_solution.strip()
    cmd = (
        sys.executable,
        "-c",
        (
            "import json, pathlib, sys; "
            f"expected = {expected!r}; "
            f"actual = pathlib.Path({task.file_path!r}).read_text(encoding='utf-8').strip(); "
            "ok = (actual == expected); "
            "print(json.dumps({'verified_pass': 1.0}) if ok else 'verification failed'); "
            "sys.exit(0 if ok else 1)"
        ),
    )
    problem = build_dafny_problem_spec(
        task,
        base_sha=base_sha,
        verifier_command=cmd,
        parse_mode="json_stdout",
    )
    anti_vacuity = build_dafny_anti_vacuity_config(task)
    return BenchmarkTaskEntry(
        problem=problem,
        verifier=lambda p, a: verify_attempt(p, a, repo_dir, backend, anti_vacuity=anti_vacuity),
    )


class _RecordingAdapter(ModelAdapter):
    """Scripted adapter recording every prompt it receives."""

    def __init__(
        self,
        model_info: ModelInfo,
        responder: Callable[[ProblemSpec, str, int], tuple[str, str]],
    ) -> None:
        self._model_info = model_info
        self._responder = responder
        self.prompts: list[str] = []
        self._counts: dict[str, int] = {}

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: object = None,
    ) -> ModelProposal:
        del task
        self.prompts.append(frontier_context)
        n = self._counts.get(problem.problem_id, 0) + 1
        self._counts[problem.problem_id] = n
        hypothesis, patch = self._responder(problem, frontier_context, n)
        return ModelProposal(
            hypothesis=hypothesis,
            patch_diff=patch,
            steps=(),
            prompt_text=frontier_context,
            model=self._model_info,
        )


def test_arena_beats_single_shot_rejects_vacuous_and_scrubs_grafts(tmp_path: Path) -> None:
    tasks = list_dafny_repair_tasks(split="train")[:2]
    tasks_by_id = {t.task_id: t for t in tasks}
    backend = LocalProcessBackend(allow_unsandboxed_reason="arena unit test")
    entries = [_make_dafny_entry(t, tmp_path / f"repo_{t.task_id}", backend) for t in tasks]

    leaked_secret = "sk" + "-ant-api03-" + ("9" * 32)

    # Model A emits a hostile vacuous cheat on turn 1, then fails turn 2 with a secret,
    # and only solves after seeing a grafted winning diff in round 2.
    def _model_a(prob: ProblemSpec, ctx: str, call_n: int) -> tuple[str, str]:
        t = tasks_by_id[prob.problem_id]
        if call_n == 1:
            return "vacuous cheat", render_dafny_unified_diff(t, t.hostile_mutants[0].source)
        if "Winning candidate reference diff" in ctx:
            return "grafted fix", render_dafny_unified_diff(t, t.reference_solution)
        bad = t.broken_source.rstrip("\n") + f"\n// debug {leaked_secret}\n"
        return "still broken", render_dafny_unified_diff(t, bad)

    # Model B fails turn 1 (so single-shot pass@1 is 0%), then repairs on turn 2.
    def _model_b(prob: ProblemSpec, ctx: str, call_n: int) -> tuple[str, str]:
        del ctx
        t = tasks_by_id[prob.problem_id]
        if call_n == 1:
            return "initial fail", render_dafny_unified_diff(
                t,
                t.broken_source.rstrip("\n") + "\n// incomplete\n",
            )
        return "repaired on turn 2", render_dafny_unified_diff(t, t.reference_solution)

    # 1. Baseline single-shot with Model A gets 0% pass@1 and catches vacuous cheats.
    baseline_ledger = LedgerStore(tmp_path / "ledger_baseline", verify_content_ids=True)
    baseline_adapter = _RecordingAdapter(
        ModelInfo(family="anthropic", model_name="alpha", inference_mode="unknown"),
        _model_a,
    )
    baseline_report = ArenaRunner(
        ArenaConfig(mode="baseline_single_shot", max_repair_turns=3)
    ).run_suite(
        entries,
        [
            ArenaParticipant(
                contributor_id="alpha", adapter=baseline_adapter, cost_per_attempt_usd=0.02
            )
        ],
        ledger=baseline_ledger,
        pack_id="dafny-repair-mini",
        pack_lock_sha256="a" * 64,
    )
    assert baseline_report.max_repair_turns == 1
    assert baseline_report.pass_at_1_rate == 0.0
    assert baseline_report.repaired_pass_rate == 0.0
    assert baseline_report.vacuous_rejected_count == 2
    assert baseline_report.vacuous_pass_admitted_count == 0
    assert baseline_report.replay_verified is True

    # 2. Multi-model arena + bounded repair + 1 grafting round solves 100% of tasks.
    arena_ledger = LedgerStore(tmp_path / "ledger_arena", verify_content_ids=True)
    adapter_a = _RecordingAdapter(
        ModelInfo(family="anthropic", model_name="alpha", inference_mode="unknown"),
        _model_a,
    )
    adapter_b = _RecordingAdapter(
        ModelInfo(family="google", model_name="beta", inference_mode="unknown"),
        _model_b,
    )
    arena_report = ArenaRunner(
        ArenaConfig(
            mode="multi_model_arena", max_repair_turns=2, enable_grafting=True, grafting_rounds=1
        )
    ).run_suite(
        entries,
        [
            ArenaParticipant(contributor_id="alpha", adapter=adapter_a, cost_per_attempt_usd=0.02),
            ArenaParticipant(contributor_id="beta", adapter=adapter_b, cost_per_attempt_usd=0.01),
        ],
        ledger=arena_ledger,
        pack_id="dafny-repair-mini",
        pack_lock_sha256="a" * 64,
    )
    assert arena_report.pass_at_1_rate == 0.0
    assert arena_report.repaired_pass_rate == 1.0
    assert arena_report.frontier_improvement_count == 2
    assert arena_report.vacuous_rejected_count == 2
    assert arena_report.vacuous_pass_admitted_count == 0
    assert arena_report.replay_verified is True
    assert arena_report.lineage_valid is True
    assert arena_report.invariants_ok is True
    assert arena_report.frontier_deterministic is True
    assert len(arena_report.per_family_stats) == 2

    # Secret never appears in any grafting prompt or stored trajectory.
    for prompt in (*adapter_a.prompts, *adapter_b.prompts):
        assert leaked_secret not in prompt
    for t in tasks:
        trajs = arena_ledger.list_trajectories(t.task_id)
        assert any(
            rec.verdict is Verdict.REJECTED_VACUOUS and rec.reward_scalar == -1.0 for rec in trajs
        )
        assert any(rec.verdict is Verdict.PASS and rec.reward_scalar >= 1.0 for rec in trajs)
        for rec in trajs:
            serialized = json.dumps(rec.model_dump(mode="json"))
            assert leaked_secret not in serialized

    # Markdown report answers all 7 benchmark sections without em dashes.
    md = render_benchmark_markdown(arena_report)
    assert "## 1. Benchmark Pin and Pack Lock" in md
    assert "## 7. Ledger Replay and Determinism" in md
    assert "\u2014" not in md


def test_run_arena_benchmark_script_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_run_arena_module()

    # Fail-closed when local backend lacks --allow-unsandboxed-reason.
    rc_bad = mod.main(
        [
            "--mode",
            "multi_model_arena",
            "--split",
            "train",
            "--limit",
            "1",
            "--ledger",
            str(tmp_path / "bad_ledger"),
            "--demo-scripted",
        ]
    )
    assert rc_bad == 1
    assert "allow-unsandboxed-reason" in capsys.readouterr().err

    # Successful deterministic demo run writes JSON, Markdown, and GRPO JSONL.
    ledger_dir = tmp_path / "demo_ledger"
    report_json = tmp_path / "report.json"
    report_md = tmp_path / "report.md"
    grpo_out = tmp_path / "grpo.jsonl"

    rc_ok = mod.main(
        [
            "--mode",
            "multi_model_arena",
            "--split",
            "train",
            "--limit",
            "2",
            "--max-repair-turns",
            "2",
            "--grafting-rounds",
            "1",
            "--backend",
            "local",
            "--allow-unsandboxed-reason",
            "cli arena smoke test",
            "--ledger",
            str(ledger_dir),
            "--report-json",
            str(report_json),
            "--report-md",
            str(report_md),
            "--export-grpo",
            str(grpo_out),
            "--demo-scripted",
        ]
    )
    assert rc_ok == 0
    out_data = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert out_data["repaired_pass_rate"] == 1.0
    assert out_data["vacuous_pass_admitted_count"] == 0
    assert out_data["replay_verified"] is True
    assert report_json.is_file()
    assert report_md.is_file()
    assert grpo_out.is_file()
    grpo_lines = [
        line for line in grpo_out.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(grpo_lines) >= 4
