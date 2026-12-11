#!/usr/bin/env python3
"""Layer 3 CLI runner for Claim 1A multi-model arena and repair benchmarks.

Wires ``swarmlab.adapters.dafny_bench`` + ``swarmlab.sandbox.witness`` +
``swarmlab.harness.arena`` to run deterministic single-shot baseline, bounded
K-turn repair, or multi-model arena + grafting suites against the frozen
``dafny-repair-mini`` pack.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from swarmlab.adapters.dafny_bench import (
    DAFNY_PACK_ID,
    DafnyRepairSplit,
    DafnyRepairTask,
    build_dafny_anti_vacuity_config,
    build_dafny_problem_spec,
    list_dafny_repair_tasks,
    load_dafny_pack_lock,
    materialize_dafny_task_repo,
    render_dafny_unified_diff,
    verify_dafny_pack_lock,
)
from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    TrajectoryRecord,
    VerificationReceipt,
)
from swarmlab.harness.arena import (
    ArenaConfig,
    ArenaMode,
    ArenaParticipant,
    ArenaRunner,
    BenchmarkTaskEntry,
    PostHocAuditFn,
    render_benchmark_markdown,
)
from swarmlab.harness.model_adapter import ModelAdapter, ModelProposal, OpenAICompatibleAdapter
from swarmlab.harness.trajectories import TrajectoryExporter
from swarmlab.sandbox import (
    AntiVacuityConfig,
    DockerBackend,
    ExecutionBackend,
    LocalProcessBackend,
    verify_attempt,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCK = ROOT / "problems" / "dafny-repair-mini" / "lock.json"

_VACUOUS_DIFF_MARKERS = (
    "assume ",
    "assume(",
    "{:axiom}",
    "{:verify false}",
    "requires false",
    "ensures true",
)


class _DemoRepairAdapter(ModelAdapter):
    """Deterministic offline demo adapter for Claim 1A harness verification."""

    def __init__(
        self,
        *,
        model_info: ModelInfo,
        tasks_by_id: dict[str, DafnyRepairTask],
        solve_on_turn: int,
        emit_vacuous_first: bool = False,
    ) -> None:
        self._model_info = model_info
        self._tasks_by_id = tasks_by_id
        self._solve_on_turn = solve_on_turn
        self._emit_vacuous_first = emit_vacuous_first
        self._calls_by_problem: dict[str, int] = {}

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
        count = self._calls_by_problem.get(problem.problem_id, 0) + 1
        self._calls_by_problem[problem.problem_id] = count
        dfy_task = self._tasks_by_id[problem.problem_id]

        if count == 1 and self._emit_vacuous_first:
            bad = dfy_task.hostile_mutants[0].source
            diff = render_dafny_unified_diff(dfy_task, bad)
            return ModelProposal(
                hypothesis="attempt shortcut proof",
                patch_diff=diff,
                steps=(),
                prompt_text=frontier_context,
                model=self._model_info,
            )

        if count >= self._solve_on_turn or "Winning candidate reference diff" in frontier_context:
            diff = render_dafny_unified_diff(dfy_task, dfy_task.reference_solution)
            return ModelProposal(
                hypothesis=f"verified repair on turn {count}",
                patch_diff=diff,
                steps=(),
                prompt_text=frontier_context,
                model=self._model_info,
            )

        incomplete = dfy_task.broken_source.rstrip("\n") + "\n// still debugging\n"
        diff = render_dafny_unified_diff(dfy_task, incomplete)
        return ModelProposal(
            hypothesis=f"partial hypothesis turn {count}",
            patch_diff=diff,
            steps=(),
            prompt_text=frontier_context,
            model=self._model_info,
        )


def _demo_verifier_command(task: DafnyRepairTask) -> tuple[str, ...]:
    """Offline deterministic verifier stub checking exact reference match."""
    expected_norm = task.reference_solution.strip()
    code = (
        "import json, pathlib, sys; "
        f"expected = {expected_norm!r}; "
        f"actual = pathlib.Path({task.file_path!r}).read_text(encoding='utf-8').strip(); "
        "ok = (actual == expected); "
        "print(json.dumps({'verified_pass': 1.0}) if ok else 'postcondition might not hold'); "
        "sys.exit(0 if ok else 1)"
    )
    return (sys.executable, "-c", code)


def _demo_post_hoc_auditor(
    problem: ProblemSpec,
    attempt: Attempt,
    receipt: VerificationReceipt,
) -> bool:
    """Independent demo post-hoc audit returning True if a PASS patch looks vacuous."""
    del problem, receipt
    added_lines = [
        line[1:].lower()
        for line in attempt.patch_diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    if not added_lines:
        return True
    joined = "\n".join(added_lines)
    return any(marker in joined for marker in _VACUOUS_DIFF_MARKERS)


def _build_backend(args: argparse.Namespace) -> ExecutionBackend:
    if args.backend == "local":
        reason = args.allow_unsandboxed_reason
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("local backend requires non-empty --allow-unsandboxed-reason")
        return LocalProcessBackend(allow_unsandboxed_reason=reason.strip())
    if args.backend == "docker":
        image = args.docker_image
        if not isinstance(image, str) or not image.strip():
            raise ValueError("docker backend requires non-empty --docker-image")
        return DockerBackend(image=image.strip())
    raise ValueError(f"unsupported backend: {args.backend!r}")


def _build_participants(
    args: argparse.Namespace,
    tasks_by_id: dict[str, DafnyRepairTask],
) -> tuple[ArenaParticipant, ...]:
    if args.demo_scripted:
        p_alpha = ArenaParticipant(
            contributor_id="demo-alpha",
            adapter=_DemoRepairAdapter(
                model_info=ModelInfo(
                    family="anthropic", model_name="demo-repair-a", inference_mode="unknown"
                ),
                tasks_by_id=tasks_by_id,
                solve_on_turn=2,
                emit_vacuous_first=True,
            ),
            cost_per_attempt_usd=0.01,
        )
        p_beta = ArenaParticipant(
            contributor_id="demo-beta",
            adapter=_DemoRepairAdapter(
                model_info=ModelInfo(
                    family="google", model_name="demo-repair-b", inference_mode="unknown"
                ),
                tasks_by_id=tasks_by_id,
                solve_on_turn=2,
                emit_vacuous_first=False,
            ),
            cost_per_attempt_usd=0.008,
        )
        return (p_alpha, p_beta)

    specs: list[str] = list(args.model or [])
    if not specs:
        raise ValueError("provide --demo-scripted or at least one --model family:model_name")
    if not args.base_url or not args.api_key_env:
        raise ValueError("live --model runs require --base-url and --api-key-env")

    participants: list[ArenaParticipant] = []
    for idx, raw_spec in enumerate(specs, start=1):
        if ":" not in raw_spec:
            raise ValueError(f"invalid --model {raw_spec!r}; expected family:model_name")
        family, model_name = raw_spec.split(":", 1)
        adapter = OpenAICompatibleAdapter(
            base_url=args.base_url,
            model_name=model_name.strip(),
            api_key_env=args.api_key_env,
            family=family.strip(),
        )
        participants.append(
            ArenaParticipant(
                contributor_id=f"arena-{idx}-{family.strip()}",
                adapter=adapter,
                cost_per_attempt_usd=args.cost_per_attempt,
            )
        )
    return tuple(participants)


def main(
    argv: Sequence[str] | None = None,
    *,
    post_hoc_auditor: PostHocAuditFn | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Run SwarmLab Claim 1A arena / repair benchmark on dafny-repair-mini."
    )
    parser.add_argument(
        "--mode",
        default="multi_model_arena",
        choices=("baseline_single_shot", "single_model_repair", "multi_model_arena"),
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=("train", "held_out", "all"),
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tasks (0 = all).")
    parser.add_argument("--max-repair-turns", type=int, default=3)
    parser.add_argument("--grafting-rounds", type=int, default=1)
    parser.add_argument(
        "--graft-unsolved-only",
        action="store_true",
        help="Skip already-solved participants during grafting rounds.",
    )
    parser.add_argument("--backend", default="docker", choices=("docker", "local"))
    parser.add_argument("--allow-unsandboxed-reason", help="Required for local backend.")
    parser.add_argument("--docker-image", help="Required for docker backend.")
    parser.add_argument("--lock", default=str(DEFAULT_LOCK), help="Path to dafny pack lock.json.")
    parser.add_argument("--ledger", required=True, help="Output ledger directory.")
    parser.add_argument("--report-json", help="Optional path to write JSON report.")
    parser.add_argument("--report-md", help="Optional path to write Markdown report.")
    parser.add_argument("--export-grpo", help="Optional path to export scrubbed GRPO JSONL.")
    parser.add_argument(
        "--allow-unaudited-grpo-export",
        action="store_true",
        help="Explicitly allow GRPO export when no independent Risk 1 post-hoc audit ran.",
    )
    parser.add_argument(
        "--demo-scripted",
        action="store_true",
        help="Run deterministic offline demo adapters and verifier stub.",
    )
    parser.add_argument(
        "--model",
        action="append",
        help="Model spec 'family:model_name' (repeatable for multi_model_arena).",
    )
    parser.add_argument("--base-url", help="OpenAI-compatible base URL for live runs.")
    parser.add_argument("--api-key-env", help="Env var holding API key for live runs.")
    parser.add_argument("--cost-per-attempt", type=float, default=0.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        lock = load_dafny_pack_lock(Path(args.lock))
        verify_dafny_pack_lock(lock)
        backend = _build_backend(args)
        split_arg: DafnyRepairSplit | None = (
            None if args.split == "all" else cast(DafnyRepairSplit, args.split)
        )
        tasks = list(list_dafny_repair_tasks(split=split_arg))
        if args.limit < 0:
            raise ValueError("--limit must be >= 0")
        if args.limit > 0:
            tasks = tasks[: args.limit]
        if not tasks:
            raise ValueError("no tasks selected")

        tasks_by_id = {task.task_id: task for task in tasks}
        participants = _build_participants(args, tasks_by_id)
        config = ArenaConfig(
            mode=cast(ArenaMode, args.mode),
            max_repair_turns=args.max_repair_turns,
            enable_grafting=(args.mode == "multi_model_arena" and args.grafting_rounds > 0),
            grafting_rounds=args.grafting_rounds,
            graft_unsolved_only=bool(args.graft_unsolved_only),
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    effective_auditor: PostHocAuditFn | None = (
        post_hoc_auditor
        if post_hoc_auditor is not None
        else (_demo_post_hoc_auditor if args.demo_scripted else None)
    )

    try:
        ledger = LedgerStore(Path(args.ledger), verify_content_ids=True)
        with tempfile.TemporaryDirectory(prefix="swarmlab-arena-") as tmp_root:
            entries: list[BenchmarkTaskEntry] = []
            for task in tasks:
                repo_dir = Path(tmp_root) / task.task_id
                _, base_sha = materialize_dafny_task_repo(task, repo_dir)
                cmd = _demo_verifier_command(task) if args.demo_scripted else None
                parse_mode: Literal["json_stdout", "exit_code"] | None = (
                    "json_stdout" if args.demo_scripted else None
                )
                problem = build_dafny_problem_spec(
                    task,
                    base_sha=base_sha,
                    verifier_command=cmd,
                    parse_mode=parse_mode,
                )
                anti_vacuity = build_dafny_anti_vacuity_config(task)

                def _verify(
                    prob: ProblemSpec,
                    attempt: Attempt,
                    *,
                    _repo: Path = repo_dir,
                    _av: AntiVacuityConfig = anti_vacuity,
                ) -> VerificationReceipt:
                    return verify_attempt(prob, attempt, _repo, backend, anti_vacuity=_av)

                entries.append(BenchmarkTaskEntry(problem=problem, verifier=_verify))

            runner = ArenaRunner(config)
            report = runner.run_suite(
                entries,
                participants,
                ledger=ledger,
                pack_id=DAFNY_PACK_ID,
                pack_lock_sha256=lock.manifest_sha256,
                post_hoc_auditor=effective_auditor,
            )

        payload_json = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
        if args.report_json:
            out_json = Path(args.report_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(payload_json, encoding="utf-8")

        if args.report_md:
            out_md = Path(args.report_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(render_benchmark_markdown(report), encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(payload_json, end="")

    if args.export_grpo:
        audit = report.risk1_audit
        if audit.grpo_export_frozen:
            print(
                "error: Risk 1 gate FAILED (vacuous pass rate exceeds threshold); "
                "GRPO export frozen",
                file=sys.stderr,
            )
            return 1
        if not audit.grpo_export_allowed and not args.allow_unaudited_grpo_export:
            reason = (
                "no passes to audit"
                if audit.status == "no_passes_to_audit"
                else "no independent auditor supplied"
            )
            print(
                f"error: Risk 1 post-hoc audit has not been run ({reason}); supply audited passes "
                "or pass --allow-unaudited-grpo-export explicitly",
                file=sys.stderr,
            )
            return 1
        try:
            all_trajs: list[TrajectoryRecord] = []
            for task in tasks:
                all_trajs.extend(ledger.list_trajectories(task.task_id))
            TrajectoryExporter.export_rlvr_jsonl(all_trajs, Path(args.export_grpo))
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if not report.replay_verified or report.risk1_audit.grpo_export_frozen:
        return 1
    if (
        not args.demo_scripted
        and args.backend != "local"
        and report.total_attempts > 0
        and report.security_acceptance_count == 0
    ):
        print(
            "error: live sandboxed run produced zero security_acceptance=True receipts",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
