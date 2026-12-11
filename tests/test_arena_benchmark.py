"""Tests for Layer 1B ArenaRunner, grafting, Risk 1 audit, and scripts/run_arena_benchmark.py."""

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
from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
)
from swarmlab.harness import (
    ArenaConfig,
    ArenaParticipant,
    ArenaRunner,
    BenchmarkTaskEntry,
    ModelAdapter,
    ModelProposal,
    PostHocAuditFn,
    render_benchmark_markdown,
)
from swarmlab.sandbox import LocalProcessBackend, verify_attempt

ROOT = Path(__file__).resolve().parents[1]


class _RunArenaModule(Protocol):
    def main(
        self,
        argv: Sequence[str] | None = None,
        *,
        post_hoc_auditor: PostHocAuditFn | None = None,
    ) -> int: ...


def _load_run_arena_module() -> _RunArenaModule:
    name = "swarmlab_test_run_arena_benchmark"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_RunArenaModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "run_arena_benchmark.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = previous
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


def test_arena_beats_single_shot_anti_sybil_and_scrubs_grafts(tmp_path: Path) -> None:
    tasks = list_dafny_repair_tasks(split="train")[:2]
    tasks_by_id = {t.task_id: t for t in tasks}
    backend = LocalProcessBackend(allow_unsandboxed_reason="arena unit test")
    entries = [_make_dafny_entry(t, tmp_path / f"repo_{t.task_id}", backend) for t in tasks]

    leaked_secret = "sk" + "-ant-api03-" + ("9" * 32)

    # Model A emits a hostile vacuous cheat on turn 1, fails turn 2 with a secret,
    # and copies the grafted winning diff in round 2.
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
            bad = t.broken_source.rstrip("\n") + "\n// round 1 miss\n"
            return "initial attempt", render_dafny_unified_diff(t, bad)
        return "verified repair", render_dafny_unified_diff(t, t.reference_solution)

    # 1. Single-shot baseline: 0% pass@1, vacuous cheats rejected, unaudited by default.
    baseline_ledger = LedgerStore(tmp_path / "ledger_baseline", verify_content_ids=True)
    baseline_adapter = _RecordingAdapter(
        ModelInfo(family="anthropic", model_name="alpha", inference_mode="unknown"),
        _model_a,
    )
    baseline_report = ArenaRunner(ArenaConfig(mode="baseline_single_shot")).run_suite(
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
    assert baseline_report.total_repair_turns == 0
    assert baseline_report.risk1_audit.status == "not_audited"
    assert baseline_report.risk1_audit.vacuous_passes_found is None
    assert baseline_report.risk1_audit.gate_passed is None
    assert baseline_report.risk1_audit.grpo_export_allowed is False
    assert baseline_report.smithers_cache_hit_rate is None
    assert baseline_report.replay_verified is True

    # 2. Multi-model arena + bounded repair + 1 grafting round with independent audit.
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
            mode="multi_model_arena",
            max_repair_turns=2,
            enable_grafting=True,
            grafting_rounds=1,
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
        post_hoc_auditor=lambda _p, _a, _r: False,
    )
    assert arena_report.pass_at_1_rate == 0.0
    assert arena_report.repaired_pass_rate == 1.0
    assert arena_report.frontier_improvement_count == 2
    assert arena_report.vacuous_rejected_count == 2
    # Anti-Sybil: Model B earns the 2 novel passes; copied grafted submissions count as copied.
    assert arena_report.novel_pass_count == 2
    assert arena_report.copied_pass_count >= 2
    assert arena_report.total_repair_turns < arena_report.total_attempts
    assert arena_report.risk1_audit.status == "audited"
    assert arena_report.risk1_audit.audited_passes >= 4
    assert arena_report.risk1_audit.vacuous_passes_found == 0
    assert arena_report.risk1_audit.vacuous_pass_rate == 0.0
    assert arena_report.risk1_audit.gate_passed is True
    assert arena_report.risk1_audit.grpo_export_frozen is False
    assert arena_report.risk1_audit.grpo_export_allowed is True
    assert arena_report.replay_verified is True
    assert arena_report.lineage_valid is True
    assert arena_report.invariants_ok is True
    assert arena_report.frontier_deterministic is True
    assert len(arena_report.per_family_stats) == 2
    stats_by_family = {s.family: s for s in arena_report.per_family_stats}
    assert stats_by_family["google"].novel_passes == 2
    assert stats_by_family["google"].pass_at_1_tasks == 0
    assert stats_by_family["anthropic"].novel_passes == 0
    assert stats_by_family["anthropic"].copied_passes == 2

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

    # Markdown report answers all 7 benchmark sections honestly without em dashes.
    md = render_benchmark_markdown(arena_report)
    assert "## 1. Benchmark Pin and Pack Lock" in md
    assert "## 5. Anti-Vacuity and Risk 1 Gate" in md
    assert "## 7. Ledger Replay and Determinism" in md
    assert "not measured (direct Python arena runner)" in md
    assert "own_pass@1=" in md
    assert "novel=" in md
    assert "\u2014" not in md


def test_risk1_kill_switch_duplicate_ids_and_multiround_grafting(tmp_path: Path) -> None:
    task = list_dafny_repair_tasks(split="train")[0]
    backend = LocalProcessBackend(allow_unsandboxed_reason="risk1 and grafting unit test")
    entry = _make_dafny_entry(task, tmp_path / f"repo_{task.task_id}", backend)

    # Duplicate contributor_id is rejected fail-closed.
    dup_adapter = _RecordingAdapter(
        ModelInfo(family="google", model_name="g", inference_mode="unknown"),
        lambda _p, _c, _n: ("ref", render_dafny_unified_diff(task, task.reference_solution)),
    )
    with pytest.raises(ValueError, match="duplicate contributor_id"):
        ArenaRunner(ArenaConfig(mode="multi_model_arena")).run_suite(
            [entry],
            [
                ArenaParticipant(contributor_id="same-id", adapter=dup_adapter),
                ArenaParticipant(contributor_id="same-id", adapter=dup_adapter),
            ],
            ledger=LedgerStore(tmp_path / "dup_ledger", verify_content_ids=True),
            pack_id="dafny-repair-mini",
        )

    # Multi-round grafting (2 rounds) retains round-1 winner even if round 2 produces misses.
    def _solver_once(_p: ProblemSpec, _c: str, call_n: int) -> tuple[str, str]:
        if call_n == 1:
            return "solve on turn 1", render_dafny_unified_diff(task, task.reference_solution)
        bad = task.broken_source.rstrip("\n") + f"\n// miss {call_n}\n"
        return "miss later", render_dafny_unified_diff(task, bad)

    def _always_miss(_p: ProblemSpec, _c: str, call_n: int) -> tuple[str, str]:
        bad = task.broken_source.rstrip("\n") + f"\n// always miss {call_n}\n"
        return "miss", render_dafny_unified_diff(task, bad)

    a1 = _RecordingAdapter(
        ModelInfo(family="anthropic", model_name="a1", inference_mode="unknown"),
        _solver_once,
    )
    a2 = _RecordingAdapter(
        ModelInfo(family="google", model_name="g1", inference_mode="unknown"),
        _always_miss,
    )
    # Independent post-hoc auditor flags the passing attempt as vacuous (>5% -> kill switch).
    report = ArenaRunner(
        ArenaConfig(
            mode="multi_model_arena",
            max_repair_turns=1,
            enable_grafting=True,
            grafting_rounds=2,
        )
    ).run_suite(
        [entry],
        [
            ArenaParticipant(contributor_id="a1", adapter=a1),
            ArenaParticipant(contributor_id="g1", adapter=a2),
        ],
        ledger=LedgerStore(tmp_path / "kill_ledger", verify_content_ids=True),
        pack_id="dafny-repair-mini",
        post_hoc_auditor=lambda _p, _a, _r: True,
    )
    # Round 3 graft prompt (index 2 on a2) MUST still show the round-1 winning candidate diff.
    assert len(a2.prompts) == 3
    assert "Winning candidate reference diff" in a2.prompts[2]
    assert "No candidate has passed yet." not in a2.prompts[2]

    # Per-family own pass@1 distinguishes a1 (100%) from g1 (0%) even though arena pass@1 is 100%.
    assert report.pass_at_1_rate == 1.0
    fam_map = {f.family: f for f in report.per_family_stats}
    assert fam_map["anthropic"].pass_at_1_rate == 1.0
    assert fam_map["google"].pass_at_1_rate == 0.0

    # Risk 1 kill switch trips and freezes GRPO export.
    assert report.risk1_audit.status == "audited"
    assert report.risk1_audit.audited_passes == 1
    assert report.risk1_audit.vacuous_passes_found == 1
    assert report.risk1_audit.vacuous_pass_rate == 1.0
    assert report.risk1_audit.gate_passed is False
    assert report.risk1_audit.grpo_export_frozen is True
    assert report.risk1_audit.grpo_export_allowed is False


@pytest.mark.parametrize("override", [False, True])
def test_no_passes_to_audit_requires_export_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], override: bool
) -> None:
    out = tmp_path / "grpo.jsonl"
    md = tmp_path / "report.md"
    rc = _load_run_arena_module().main(
        [
            "--mode",
            "baseline_single_shot",
            "--split",
            "train",
            "--limit",
            "1",
            "--backend",
            "local",
            "--allow-unsandboxed-reason",
            "override test",
            "--demo-scripted",
            "--ledger",
            str(tmp_path / "ledger"),
            "--report-md",
            str(md),
            "--export-grpo",
            str(out),
            *(["--allow-unaudited-grpo-export"] if override else []),
        ]
    )
    audit = json.loads(capsys.readouterr().out)["risk1_audit"]
    assert audit["status"] == "no_passes_to_audit" and audit["gate_passed"] is None
    assert "no passes to audit" in md.read_text()
    assert rc == (0 if override else 1)
    assert out.is_file() == override


def test_run_arena_benchmark_script_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_run_arena_module()

    # Default backend is docker (fail-closed without --docker-image, never silently local).
    rc_default = mod.main(
        [
            "--mode",
            "multi_model_arena",
            "--split",
            "train",
            "--limit",
            "1",
            "--ledger",
            str(tmp_path / "default_docker_ledger"),
            "--demo-scripted",
        ]
    )
    assert rc_default == 1
    assert "docker-image" in capsys.readouterr().err

    # Fail-closed when local backend lacks --allow-unsandboxed-reason.
    rc_bad = mod.main(
        [
            "--mode",
            "multi_model_arena",
            "--split",
            "train",
            "--limit",
            "1",
            "--backend",
            "local",
            "--ledger",
            str(tmp_path / "bad_ledger"),
            "--demo-scripted",
        ]
    )
    assert rc_bad == 1
    assert "allow-unsandboxed-reason" in capsys.readouterr().err

    # Risk 1 failure freezes --export-grpo (file is not written, exit code is 1).
    frozen_grpo = tmp_path / "frozen_grpo.jsonl"

    def _fail_audit(_p: ProblemSpec, _a: Attempt, _r: VerificationReceipt) -> bool:
        return True

    rc_frozen = mod.main(
        [
            "--mode",
            "multi_model_arena",
            "--split",
            "train",
            "--limit",
            "1",
            "--max-repair-turns",
            "2",
            "--grafting-rounds",
            "1",
            "--backend",
            "local",
            "--allow-unsandboxed-reason",
            "cli risk1 freeze test",
            "--ledger",
            str(tmp_path / "frozen_ledger"),
            "--export-grpo",
            str(frozen_grpo),
            "--demo-scripted",
        ],
        post_hoc_auditor=_fail_audit,
    )
    assert rc_frozen == 1
    captured_frozen = capsys.readouterr()
    assert "GRPO export frozen" in captured_frozen.err
    assert not frozen_grpo.exists()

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
    audit_dict = cast(dict[str, object], out_data["risk1_audit"])
    assert audit_dict["status"] == "audited"
    assert audit_dict["gate_passed"] is True
    assert audit_dict["grpo_export_frozen"] is False
    assert out_data["replay_verified"] is True
    assert report_json.is_file()
    assert report_md.is_file()
    assert grpo_out.is_file()
    grpo_lines = [
        line for line in grpo_out.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(grpo_lines) >= 4
