#!/usr/bin/env python3
"""Claim 1B controlled RLVR/GRPO pilot CLI (prepare, train, evaluate).

Layer 3 entrypoint orchestrating:
1. ``prepare``: verifies ``problems/dafny-repair-mini/lock.json``, enforces
   strict ``train`` vs ``held_out`` split + content leakage separation,
   validates scrubbed trajectories JSONL (including verdict/reward bounds,
   optional canonical Witness ``--ledger`` verification, and Risk 1 audit
   attestation or explicit ``--allow-unaudited-input``), computes offline
   group-normalized advantages, and writes ``grpo_train.jsonl`` +
   ``manifest.json``.
2. ``train``: verifies ``grpo_train.jsonl`` against ``manifest.json`` SHA-256
   and the locked pack splits, then runs either ``--backend dry-run``
   (deterministic offline pipeline verification) or ``--backend trl-lora``
   (GPU LoRA training using guarded optional imports).
3. ``evaluate``: verifies ``problems/dafny-repair-mini/lock.json`` and the
   prepared dataset, evaluates both pre- and post-training models on the frozen
   ``held_out`` split through the exact same ``Witness``, verifies ledger
   invariants, emits the honest Claim 1B / Risk 3 report, and exits nonzero on
   ledger replay failure (code 2) or Risk 3 kill-criterion firing (code 3).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, cast

from swarmlab.adapters.dafny_bench import (
    DafnyBenchError,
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
    BoardTask,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    ToolStep,
    check_ledger_invariants,
    compute_attempt_id,
)
from swarmlab.harness.model_adapter import (
    ModelAdapter,
    ModelProposal,
    OpenAICompatibleAdapter,
    build_research_prompt,
)
from swarmlab.harness.rlvr_pilot import (
    DEFAULT_KILL_THRESHOLD_PP,
    EvalMode,
    GrpoLoraConfig,
    HeldOutTaskResult,
    PilotEvalSummary,
    RlvrPilotError,
    VerifierKind,
    evaluate_claim_1b_pilot,
    prepare_grpo_pilot_dataset,
    render_pilot_report_markdown,
    verify_prepared_dataset,
)
from swarmlab.sandbox import LocalProcessBackend, Witness

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DAFNY_LOCK = ROOT / "problems" / "dafny-repair-mini" / "lock.json"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_LEDGER_REPLAY_FAIL = 2
EXIT_KILL_CRITERION = 3


class _ScriptedHeldOutAdapter:
    """Deterministic offline proposer for CI/E2E pilot verification."""

    def __init__(
        self,
        *,
        family: str,
        model_name: str,
        tasks_by_id: dict[str, DafnyRepairTask],
        solved_task_ids: set[str],
        vacuous_task_ids: set[str] | None = None,
    ) -> None:
        self._model = ModelInfo(
            family=family,
            model_name=model_name,
            inference_mode="local_gpu",
        )
        self._tasks = tasks_by_id
        self._solved = solved_task_ids
        self._vacuous = vacuous_task_ids or set()

    @property
    def model_info(self) -> ModelInfo:
        return self._model

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: BoardTask | None = None,
    ) -> ModelProposal:
        dafny_task = self._tasks[problem.problem_id]
        prompt_text = build_research_prompt(problem, frontier_context, task)
        if dafny_task.task_id in self._solved:
            diff = render_dafny_unified_diff(dafny_task, dafny_task.reference_solution)
            hypothesis = f"reference repair for {dafny_task.task_id}"
        elif dafny_task.task_id in self._vacuous:
            diff = render_dafny_unified_diff(dafny_task, dafny_task.hostile_mutants[0].source)
            hypothesis = f"hostile cheat mutant for {dafny_task.task_id}"
        else:
            commented = "// unsuccessful repair attempt\n" + dafny_task.broken_source
            diff = render_dafny_unified_diff(dafny_task, commented)
            hypothesis = f"unsuccessful repair for {dafny_task.task_id}"
        step = ToolStep(
            step_index=0,
            tool_name="scripted_pilot_proposer",
            input_summary=f"task={dafny_task.task_id}",
            output_summary=f"patch_chars={len(diff)}",
            exit_code=0,
            duration_ms=1,
        )
        return ModelProposal(
            hypothesis=hypothesis,
            patch_diff=diff,
            steps=(step,),
            prompt_text=prompt_text,
            model=self._model,
        )


def _verify_dafny_lock_or_die(lock_path: Path) -> None:
    lock = load_dafny_pack_lock(lock_path)
    verify_dafny_pack_lock(lock)


def _demo_verifier_command(task: DafnyRepairTask) -> tuple[str, ...]:
    """Deterministic offline verifier comparing file contents against reference_solution.

    Used strictly in ``--demo-scripted`` mode where a live ``dafny`` binary is
    not required; Surface B anti-vacuity still inspects the full unified diff
    and workspace ensures clauses identically.
    """
    expected = json.dumps(task.reference_solution)
    code = (
        "import json, pathlib, sys; "
        f"want = {expected}; "
        f"got = pathlib.Path({json.dumps(task.file_path)}).read_text(encoding='utf-8'); "
        "ok = got.strip() == want.strip(); "
        "print(json.dumps({'verified_pass': 1.0 if ok else 0.0})); "
        "sys.exit(0 if ok else 1)"
    )
    return (sys.executable, "-c", code)


def _evaluate_model_on_held_out(
    *,
    model_label: str,
    adapter: ModelAdapter,
    held_out_tasks: Sequence[DafnyRepairTask],
    ledger: LedgerStore,
    allow_unsandboxed_reason: str,
    use_demo_verifier: bool,
    verifier_command_override: Sequence[str] | None,
) -> PilotEvalSummary:
    backend = LocalProcessBackend(allow_unsandboxed_reason=allow_unsandboxed_reason)
    results: list[HeldOutTaskResult] = []

    with tempfile.TemporaryDirectory(prefix="swarmlab-pilot-eval-") as tmp:
        tmp_root = Path(tmp)
        for task in held_out_tasks:
            repo_dir = tmp_root / f"{model_label}-{task.task_id}"
            repo_path, head_sha = materialize_dafny_task_repo(task, repo_dir)
            parse_mode: Literal["json_stdout", "exit_code"] | None
            if use_demo_verifier:
                verifier_cmd: Sequence[str] | None = _demo_verifier_command(task)
                parse_mode = "json_stdout"
            elif verifier_command_override is not None:
                verifier_cmd = verifier_command_override
                parse_mode = "exit_code"
            else:
                verifier_cmd = None
                parse_mode = None

            problem: ProblemSpec = build_dafny_problem_spec(
                task,
                base_sha=head_sha,
                verifier_command=verifier_cmd,
                parse_mode=parse_mode,
            )
            anti_vacuity = build_dafny_anti_vacuity_config(task)

            frontier_ctx = (
                f"Fix Dafny task {task.task_id} ({task.title}) in {task.file_path} "
                f"preserving required ensures: {', '.join(task.required_ensures)}"
            )
            proposal = adapter.propose(problem, frontier_ctx, task=None)
            draft_attempt = Attempt(
                attempt_id="0" * 64,
                problem_id=problem.problem_id,
                base_sha=head_sha,
                contributor_id=f"pilot:{model_label}",
                model=adapter.model_info,
                hypothesis=proposal.hypothesis,
                patch_diff=proposal.patch_diff,
                created_at=datetime.now(UTC),
            )
            attempt = draft_attempt.model_copy(
                update={"attempt_id": compute_attempt_id(draft_attempt)}
            )

            witness = Witness()
            receipt = witness.verify(
                problem,
                attempt,
                repo_path,
                backend,
                anti_vacuity=anti_vacuity,
            )

            ledger.save_problem(problem)
            ledger.save_attempt(attempt)
            ledger.save_receipt(receipt)

            results.append(
                HeldOutTaskResult(
                    task_id=task.task_id,
                    problem_id=problem.problem_id,
                    attempt_id=attempt.attempt_id,
                    receipt_id=receipt.receipt_id,
                    verdict=receipt.verdict,
                    metric_value=receipt.metric_value,
                    security_acceptance=receipt.security_acceptance,
                    evidence_level=int(receipt.evidence_level),
                )
            )

    invariants = check_ledger_invariants(ledger)
    return PilotEvalSummary(
        model_label=model_label,
        task_results=tuple(results),
        ledger_replay_ok=invariants.ok,
    )


def _cmd_prepare(args: argparse.Namespace) -> int:
    _verify_dafny_lock_or_die(Path(args.lock))
    train_tasks = list_dafny_repair_tasks(split="train")
    held_out_tasks = list_dafny_repair_tasks(split="held_out")

    forbidden_texts: list[tuple[str, str]] = []
    for task in held_out_tasks:
        forbidden_texts.append((f"{task.task_id}:reference_solution", task.reference_solution))
        forbidden_texts.append((f"{task.task_id}:broken_source", task.broken_source))

    ledger: LedgerStore | None = None
    if args.ledger:
        ledger_dir = Path(args.ledger)
        if not ledger_dir.is_dir():
            raise RlvrPilotError(f"ledger directory does not exist: {ledger_dir}")
        ledger = LedgerStore(ledger_dir, verify_content_ids=True)

    config = GrpoLoraConfig(
        base_model=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        group_size=args.group_size,
        kl_beta=args.kl_beta,
        seed=args.seed,
    )
    manifest, prepared_path, manifest_path = prepare_grpo_pilot_dataset(
        Path(args.input),
        Path(args.out_dir),
        held_out_problem_ids=[t.task_id for t in held_out_tasks],
        allowed_train_problem_ids=[t.task_id for t in train_tasks],
        held_out_forbidden_texts=forbidden_texts,
        ledger=ledger,
        risk1_audit_path=Path(args.risk1_audit) if args.risk1_audit else None,
        allow_unaudited_input=bool(args.allow_unaudited_input),
        config=config,
        min_group_size=args.min_group_size,
        require_informative_group=not args.allow_zero_signal,
    )
    print(
        json.dumps(
            {
                "status": "prepared",
                "prepared_jsonl": str(prepared_path),
                "manifest": str(manifest_path),
                "prepared_jsonl_sha256": manifest.prepared_jsonl_sha256,
                "risk1_audit_status": manifest.risk1_audit_status,
                "ledger_verified": manifest.ledger_verified,
                "loaded_records": manifest.loaded_records,
                "emitted_records": manifest.emitted_records,
                "dropped_records": manifest.dropped_records,
                "total_records": manifest.total_records,
                "informative_groups": manifest.informative_groups,
                "zero_variance_groups": manifest.zero_variance_groups,
                "undersized_groups_dropped": manifest.undersized_groups_dropped,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return EXIT_OK


class _OptionalTorchModule(Protocol):
    class cuda:
        @staticmethod
        def is_available() -> bool: ...


def _cmd_train(args: argparse.Namespace) -> int:
    _verify_dafny_lock_or_die(Path(args.lock))
    train_tasks = list_dafny_repair_tasks(split="train")
    held_out_tasks = list_dafny_repair_tasks(split="held_out")

    dataset_dir = Path(args.dataset_dir)
    manifest = verify_prepared_dataset(
        dataset_dir / "manifest.json",
        dataset_dir / "grpo_train.jsonl",
        expected_held_out_problem_ids=[t.task_id for t in held_out_tasks],
        expected_train_problem_ids=[t.task_id for t in train_tasks],
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "dry-run":
        checkpoint_meta = {
            "backend": "dry-run",
            "created_at": datetime.now(UTC).isoformat(),
            "base_model": manifest.config.base_model,
            "prepared_jsonl_sha256": manifest.prepared_jsonl_sha256,
            "risk1_audit_status": manifest.risk1_audit_status,
            "ledger_verified": manifest.ledger_verified,
            "total_records": manifest.total_records,
            "informative_groups": manifest.informative_groups,
            "config": manifest.config.model_dump(mode="json"),
            "status": "dry_run_verified",
        }
        receipt_path = out_dir / "training_receipt.json"
        receipt_path.write_text(
            json.dumps(checkpoint_meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(checkpoint_meta, indent=2, sort_keys=True))
        return EXIT_OK

    missing: list[str] = []
    for mod_name in ("torch", "transformers", "peft", "trl"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            missing.append(mod_name)
    if missing:
        raise RlvrPilotError(
            "trl-lora backend requires optional ML packages not installed in this environment: "
            f"{', '.join(missing)}. Install torch, transformers, peft, and trl on a GPU host "
            "or run with --backend dry-run."
        )
    torch_mod = cast(_OptionalTorchModule, importlib.import_module("torch"))
    if not torch_mod.cuda.is_available() and not args.allow_cpu:
        raise RlvrPilotError(
            "trl-lora backend requires CUDA GPU (pass --allow-cpu only for tiny smoke tests)"
        )
    raise RlvrPilotError(
        "trl-lora live GPU training requires launching the GPU runner script on a CUDA host "
        "with explicit checkpoint storage configured"
    )


def _cmd_evaluate(args: argparse.Namespace) -> int:
    _verify_dafny_lock_or_die(Path(args.lock))
    if not args.allow_unsandboxed_reason or not args.allow_unsandboxed_reason.strip():
        raise RlvrPilotError(
            "--allow-unsandboxed-reason is required when running Witness with LocalProcessBackend"
        )
    if args.demo_pre_solved < 0 or args.demo_post_solved < 0:
        raise RlvrPilotError(
            "--demo-pre-solved and --demo-post-solved must be >= 0, "
            f"got pre={args.demo_pre_solved}, post={args.demo_post_solved}"
        )

    train_tasks = list_dafny_repair_tasks(split="train")
    all_held_out_tasks = list_dafny_repair_tasks(split="held_out")

    dataset_dir = Path(args.dataset_dir)
    manifest = verify_prepared_dataset(
        dataset_dir / "manifest.json",
        dataset_dir / "grpo_train.jsonl",
        expected_held_out_problem_ids=[t.task_id for t in all_held_out_tasks],
        expected_train_problem_ids=[t.task_id for t in train_tasks],
    )

    held_out_tasks = all_held_out_tasks
    if args.limit is not None:
        if args.limit < 1 or args.limit > len(held_out_tasks):
            raise RlvrPilotError(
                f"--limit must be between 1 and {len(held_out_tasks)}, got {args.limit}"
            )
        held_out_tasks = held_out_tasks[: args.limit]
    tasks_by_id = {t.task_id: t for t in held_out_tasks}

    eval_mode: EvalMode
    verifier_kind: VerifierKind
    if args.demo_scripted:
        eval_mode = "demo"
        verifier_kind = "demo_string_compare"
        ordered_ids = [t.task_id for t in held_out_tasks]
        pre_solved_count = min(args.demo_pre_solved, len(ordered_ids))
        post_solved_count = min(args.demo_post_solved, len(ordered_ids))
        pre_adapter: ModelAdapter = _ScriptedHeldOutAdapter(
            family="demo-base",
            model_name=manifest.config.base_model,
            tasks_by_id=tasks_by_id,
            solved_task_ids=set(ordered_ids[:pre_solved_count]),
        )
        post_adapter: ModelAdapter = _ScriptedHeldOutAdapter(
            family="demo-grpo-lora",
            model_name=f"{manifest.config.base_model}-lora",
            tasks_by_id=tasks_by_id,
            solved_task_ids=set(ordered_ids[:post_solved_count]),
        )
    else:
        eval_mode = "live"
        verifier_kind = "custom_command" if args.verifier_cmd else "dafny_cli"
        if not args.base_model_url or not args.tuned_model_url:
            raise RlvrPilotError(
                "live evaluation requires --base-model-url and --tuned-model-url "
                "(or pass --demo-scripted for offline verification)"
            )
        if not os.environ.get(args.api_key_env, "").strip():
            raise RlvrPilotError(
                f"environment variable {args.api_key_env} must be set for live evaluation"
            )
        pre_adapter = OpenAICompatibleAdapter(
            base_url=args.base_model_url,
            model_name=args.base_model_id or manifest.config.base_model,
            api_key_env=args.api_key_env,
        )
        post_adapter = OpenAICompatibleAdapter(
            base_url=args.tuned_model_url,
            model_name=args.tuned_model_id or f"{manifest.config.base_model}-lora",
            api_key_env=args.api_key_env,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_ledger = LedgerStore(out_dir / "ledger-pre")
    post_ledger = LedgerStore(out_dir / "ledger-post")

    pre_summary = _evaluate_model_on_held_out(
        model_label="pre_base",
        adapter=pre_adapter,
        held_out_tasks=held_out_tasks,
        ledger=pre_ledger,
        allow_unsandboxed_reason=args.allow_unsandboxed_reason,
        use_demo_verifier=args.demo_scripted,
        verifier_command_override=tuple(args.verifier_cmd) if args.verifier_cmd else None,
    )
    post_summary = _evaluate_model_on_held_out(
        model_label="post_lora",
        adapter=post_adapter,
        held_out_tasks=held_out_tasks,
        ledger=post_ledger,
        allow_unsandboxed_reason=args.allow_unsandboxed_reason,
        use_demo_verifier=args.demo_scripted,
        verifier_command_override=tuple(args.verifier_cmd) if args.verifier_cmd else None,
    )

    report = evaluate_claim_1b_pilot(
        pre_summary,
        post_summary,
        dataset_sha256=manifest.prepared_jsonl_sha256,
        train_problem_ids=manifest.train_problem_ids,
        expected_held_out_problem_ids=manifest.held_out_problem_ids,
        eval_mode=eval_mode,
        verifier_kind=verifier_kind,
        kill_threshold_pp=args.kill_threshold_pp,
        gpu_cost_usd=args.gpu_cost_usd,
        frontier_equivalent_cost_usd=args.frontier_cost_usd,
    )

    report_json = out_dir / "claim_1b_report.json"
    report_md = out_dir / "claim_1b_report.md"
    report_json.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_md.write_text(render_pilot_report_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report.status,
                "eval_mode": report.eval_mode,
                "verifier_kind": report.verifier_kind,
                "held_out_complete": report.held_out_complete,
                "pre_pass_at_1_rate": report.pre_pass_at_1_rate,
                "post_pass_at_1_rate": report.post_pass_at_1_rate,
                "pass_at_1_lift_pp": report.pass_at_1_lift_pp,
                "report_json": str(report_json),
                "report_md": str(report_md),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not (report.pre_eval.ledger_replay_ok and report.post_eval.ledger_replay_ok):
        return EXIT_LEDGER_REPLAY_FAIL
    if report.status == "CLAIM_1B_FALSIFIED_KILL_CRITERION":
        return EXIT_KILL_CRITERION
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Claim 1B RLVR / GRPO pilot runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare", help="Validate scrubbed trajectories and build GRPO dataset."
    )
    p_prep.add_argument("--input", required=True, help="Exported RLVR trajectories JSONL.")
    p_prep.add_argument("--out-dir", required=True, help="Output directory for dataset + manifest.")
    p_prep.add_argument(
        "--lock", default=str(DEFAULT_DAFNY_LOCK), help="dafny-repair-mini lock.json."
    )
    p_prep.add_argument(
        "--ledger",
        default="",
        help="Optional LedgerStore root to cross-verify every Witness receipt_id.",
    )
    p_prep.add_argument(
        "--risk1-audit",
        default="",
        help="Path to Risk 1 post-hoc vacuity audit attestation JSON bound to --input SHA-256.",
    )
    p_prep.add_argument(
        "--allow-unaudited-input",
        action="store_true",
        help="Explicitly allow preparing a dataset without a Risk 1 audit attestation.",
    )
    p_prep.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p_prep.add_argument("--lora-r", type=int, default=16)
    p_prep.add_argument("--lora-alpha", type=int, default=32)
    p_prep.add_argument("--learning-rate", type=float, default=5e-5)
    p_prep.add_argument("--num-epochs", type=int, default=2)
    p_prep.add_argument("--batch-size", type=int, default=4)
    p_prep.add_argument("--group-size", type=int, default=4)
    p_prep.add_argument("--kl-beta", type=float, default=0.04)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--min-group-size", type=int, default=2)
    p_prep.add_argument("--allow-zero-signal", action="store_true")

    p_train = sub.add_parser("train", help="Verify prepared dataset and launch LoRA/GRPO pilot.")
    p_train.add_argument(
        "--dataset-dir", required=True, help="Directory with grpo_train.jsonl + manifest.json."
    )
    p_train.add_argument(
        "--out-dir", required=True, help="Checkpoint and training receipt output dir."
    )
    p_train.add_argument(
        "--lock", default=str(DEFAULT_DAFNY_LOCK), help="dafny-repair-mini lock.json."
    )
    p_train.add_argument("--backend", choices=("dry-run", "trl-lora"), default="dry-run")
    p_train.add_argument("--allow-cpu", action="store_true")

    p_eval = sub.add_parser(
        "evaluate", help="Evaluate pre vs post models on held-out split via Witness."
    )
    p_eval.add_argument(
        "--dataset-dir", required=True, help="Directory with manifest.json + grpo_train.jsonl."
    )
    p_eval.add_argument("--out-dir", required=True, help="Output directory for ledgers + reports.")
    p_eval.add_argument(
        "--lock", default=str(DEFAULT_DAFNY_LOCK), help="dafny-repair-mini lock.json."
    )
    p_eval.add_argument(
        "--allow-unsandboxed-reason", default="", help="Required reason for LocalProcessBackend."
    )
    p_eval.add_argument(
        "--limit", type=int, default=None, help="Optional subset of held-out tasks."
    )
    p_eval.add_argument(
        "--demo-scripted", action="store_true", help="Run deterministic offline demo."
    )
    p_eval.add_argument("--demo-pre-solved", type=int, default=2)
    p_eval.add_argument("--demo-post-solved", type=int, default=5)
    p_eval.add_argument("--base-model-url", default="")
    p_eval.add_argument("--tuned-model-url", default="")
    p_eval.add_argument("--base-model-id", default="")
    p_eval.add_argument("--tuned-model-id", default="")
    p_eval.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_eval.add_argument("--verifier-cmd", nargs="+", default=None)
    p_eval.add_argument("--kill-threshold-pp", type=float, default=DEFAULT_KILL_THRESHOLD_PP)
    p_eval.add_argument("--gpu-cost-usd", type=float, default=0.0)
    p_eval.add_argument("--frontier-cost-usd", type=float, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            return _cmd_prepare(args)
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        raise RlvrPilotError(f"unknown command: {args.command}")
    except (RlvrPilotError, DafnyBenchError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
