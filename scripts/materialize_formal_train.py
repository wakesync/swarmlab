#!/usr/bin/env python3
"""Materialize verified formal-verification train-split tasks for Stage 2 swarm dispatch.

    python3 -B scripts/materialize_formal_train.py --check-only
    python3 -B scripts/materialize_formal_train.py --out-dir .runs/formal-train
    python3 -B scripts/materialize_formal_train.py --eval-only-heldout --out-dir .runs/formal-eval

Reads ``problems/dafny-repair-mini/lock.json`` and ``problems/lean4-proof-mini/lock.json``,
verifies SHA-256 and frozen-path integrity fail-closed, and materializes ONLY the
19 ``train`` split tasks (12 Dafny + 7 Lean 4) by default.

Fail-closed held-out protection:
Refuses to materialize or include any ``held_out`` task (8 Dafny + 3 Lean 4) unless
``--eval-only-heldout`` is explicitly passed for attested evaluations, in which case
ONLY held-out tasks are materialized and every entry is marked ``never_train: true``.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from swarmlab.adapters.dafny_bench import (  # noqa: E402
    DAFNY_PACK_ID,
    DAFNY_PROJECT_FILE,
    DafnyBenchError,
    DafnyPackLock,
    DafnyRepairTask,
    build_dafny_problem_spec,
    compute_dafny_task_digest,
    list_dafny_repair_tasks,
    load_dafny_pack_lock,
    materialize_dafny_task_repo,
    verify_dafny_pack_lock,
)
from swarmlab.adapters.lean4_bench import (  # noqa: E402
    LEAN4_PACK_ID,
    LEAN_TOOLCHAIN,
    Lean4BenchError,
    Lean4PackLock,
    Lean4ProofTask,
    build_lean4_problem_spec,
    compute_lean4_task_digest,
    list_lean4_proof_tasks,
    load_lean4_pack_lock,
    materialize_lean4_task_repo,
    verify_lean4_pack_lock,
)
from swarmlab.contracts.hashing import canonical_sha256  # noqa: E402
from swarmlab.contracts.models import ProblemSpec  # noqa: E402

SCHEMA = "swarmlab.formal-task-pack/v1"
EXPECTED_TRAIN_COUNTS = {
    DAFNY_PACK_ID: 12,
    LEAN4_PACK_ID: 7,
}
EXPECTED_HELDOUT_COUNTS = {
    DAFNY_PACK_ID: 8,
    LEAN4_PACK_ID: 3,
}
LEAN4_REQUIRED_FROZEN_FILES = (
    "lean-toolchain",
    "lakefile.toml",
    "Lean4Bench/AxiomCheck.lean",
)
DAFNY_REQUIRED_FROZEN_FILES = (DAFNY_PROJECT_FILE,)

type PackChoice = Literal["all", "dafny", "lean4"]


class FormalPackError(ValueError):
    """Raised when lock verification, frozen-path checks, or held-out guards fail."""


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _matches_frozen(path_value: str, frozen_patterns: Sequence[str]) -> bool:
    for pattern in frozen_patterns:
        if pattern.endswith("/**"):
            prefix = pattern[:-3].rstrip("/")
            if path_value == prefix or path_value.startswith(prefix + "/"):
                return True
        if fnmatch.fnmatch(path_value, pattern):
            return True
    return False


def _verify_spec_path_separation(spec: ProblemSpec) -> None:
    if not spec.allowed_paths:
        raise FormalPackError(f"{spec.problem_id}: empty allowed_paths")
    if not spec.frozen_paths:
        raise FormalPackError(f"{spec.problem_id}: empty frozen_paths")
    for allowed in spec.allowed_paths:
        if _matches_frozen(allowed, spec.frozen_paths):
            raise FormalPackError(
                f"{spec.problem_id}: allowed path {allowed!r} overlaps frozen_paths"
            )


def load_and_verify_locks(problems_dir: Path) -> tuple[DafnyPackLock, Lean4PackLock]:
    """Load and verify both formal pack locks fail-closed against adapter definitions."""
    dafny_lock_path = problems_dir / DAFNY_PACK_ID / "lock.json"
    lean4_lock_path = problems_dir / LEAN4_PACK_ID / "lock.json"
    try:
        dafny_lock = load_dafny_pack_lock(dafny_lock_path)
        verify_dafny_pack_lock(dafny_lock)
    except (DafnyBenchError, OSError, ValueError) as exc:
        raise FormalPackError(f"dafny lock verification failed ({dafny_lock_path}): {exc}") from exc

    try:
        lean4_lock = load_lean4_pack_lock(lean4_lock_path)
        verify_lean4_pack_lock(lean4_lock)
    except (Lean4BenchError, OSError, ValueError) as exc:
        raise FormalPackError(f"lean4 lock verification failed ({lean4_lock_path}): {exc}") from exc

    if lean4_lock.lean_toolchain != LEAN_TOOLCHAIN:
        raise FormalPackError(
            f"lean4 lock toolchain mismatch: {lean4_lock.lean_toolchain!r} != {LEAN_TOOLCHAIN!r}"
        )

    dafny_train = list_dafny_repair_tasks("train")
    dafny_heldout = list_dafny_repair_tasks("held_out")
    lean4_train = list_lean4_proof_tasks("train")
    lean4_heldout = list_lean4_proof_tasks("held_out")

    if len(dafny_train) != EXPECTED_TRAIN_COUNTS[DAFNY_PACK_ID]:
        raise FormalPackError(
            f"unexpected dafny train count: {len(dafny_train)} != {EXPECTED_TRAIN_COUNTS[DAFNY_PACK_ID]}"
        )
    if len(dafny_heldout) != EXPECTED_HELDOUT_COUNTS[DAFNY_PACK_ID]:
        raise FormalPackError(
            f"unexpected dafny held_out count: {len(dafny_heldout)} != {EXPECTED_HELDOUT_COUNTS[DAFNY_PACK_ID]}"
        )
    if len(lean4_train) != EXPECTED_TRAIN_COUNTS[LEAN4_PACK_ID]:
        raise FormalPackError(
            f"unexpected lean4 train count: {len(lean4_train)} != {EXPECTED_TRAIN_COUNTS[LEAN4_PACK_ID]}"
        )
    if len(lean4_heldout) != EXPECTED_HELDOUT_COUNTS[LEAN4_PACK_ID]:
        raise FormalPackError(
            f"unexpected lean4 held_out count: {len(lean4_heldout)} != {EXPECTED_HELDOUT_COUNTS[LEAN4_PACK_ID]}"
        )

    return dafny_lock, lean4_lock


def _select_tasks(
    *,
    pack: PackChoice,
    eval_only_heldout: bool,
    requested_task_ids: Sequence[str] | None,
) -> tuple[list[DafnyRepairTask], list[Lean4ProofTask], int]:
    all_dafny = list(list_dafny_repair_tasks()) if pack in ("all", "dafny") else []
    all_lean4 = list(list_lean4_proof_tasks()) if pack in ("all", "lean4") else []

    by_id: dict[str, tuple[str, DafnyRepairTask | Lean4ProofTask]] = {}
    for dtask in all_dafny:
        by_id[dtask.task_id] = ("dafny", dtask)
    for ltask in all_lean4:
        by_id[ltask.task_id] = ("lean4", ltask)

    target_split = "held_out" if eval_only_heldout else "train"
    held_out_total = sum(1 for t in all_dafny if t.split == "held_out") + sum(
        1 for t in all_lean4 if t.split == "held_out"
    )

    if requested_task_ids:
        unknown = [tid for tid in requested_task_ids if tid not in by_id]
        if unknown:
            raise FormalPackError(f"unknown task_id(s) for pack={pack!r}: {', '.join(unknown)}")

        disallowed_heldout = [
            tid for tid in requested_task_ids if by_id[tid][1].split == "held_out"
        ]
        if disallowed_heldout and not eval_only_heldout:
            raise FormalPackError(
                "refusing to materialize held_out task(s) without --eval-only-heldout: "
                + ", ".join(sorted(disallowed_heldout))
            )

        disallowed_train = [tid for tid in requested_task_ids if by_id[tid][1].split == "train"]
        if disallowed_train and eval_only_heldout:
            raise FormalPackError(
                "refusing to mix train task(s) into --eval-only-heldout manifest: "
                + ", ".join(sorted(disallowed_train))
            )

        seen: set[str] = set()
        selected_dafny: list[DafnyRepairTask] = []
        selected_lean4: list[Lean4ProofTask] = []
        for tid in requested_task_ids:
            if tid in seen:
                continue
            seen.add(tid)
            family, item = by_id[tid]
            if family == "dafny":
                selected_dafny.append(cast(DafnyRepairTask, item))
            else:
                selected_lean4.append(cast(Lean4ProofTask, item))
    else:
        selected_dafny = [t for t in all_dafny if t.split == target_split]
        selected_lean4 = [t for t in all_lean4 if t.split == target_split]

    # Final fail-closed invariant check before anything is materialized.
    for dtask in selected_dafny:
        if dtask.split != target_split:
            raise FormalPackError(
                f"split guard violation: {dtask.task_id} has split={dtask.split!r}, expected {target_split!r}"
            )
    for ltask in selected_lean4:
        if ltask.split != target_split:
            raise FormalPackError(
                f"split guard violation: {ltask.task_id} has split={ltask.split!r}, expected {target_split!r}"
            )

    excluded = held_out_total if not eval_only_heldout else 0
    return selected_dafny, selected_lean4, excluded


def _verify_frozen_files(
    repo: Path, required_files: Sequence[str], spec: ProblemSpec
) -> dict[str, str]:
    digests: dict[str, str] = {}
    # The pack locks cover task sources, not generated project scaffolding.
    # Derive expected verifier bytes independently from the locked task.
    if DAFNY_PROJECT_FILE in required_files:
        expected = {DAFNY_PROJECT_FILE: f'includes = ["../{spec.allowed_paths[0]}"]\n'}
    else:
        from swarmlab.adapters.lean4_bench import get_lean4_proof_task

        task = get_lean4_proof_task(spec.problem_id)
        statement = task.theorem_signature.removeprefix(
            f"theorem {task.theorem_name} "
        ).removesuffix(" :=")
        quantified = statement.replace(") : ", "), ", 1)
        module = task.file_path.removesuffix(".lean").replace("/", ".")
        expected = {
            "lean-toolchain": LEAN_TOOLCHAIN + "\n",
            "lakefile.toml": 'name = "Lean4Bench"\ndefaultTargets = ["Lean4Bench"]\n\n[[lean_lib]]\nname = "Lean4Bench"\nglobs = ["Lean4Bench.+"]\n',
            "Lean4Bench/AxiomCheck.lean": f"import {module}\nexample : ∀ {quantified} := {task.theorem_name}\n#print axioms {task.theorem_name}\n",
        }

    for rel in required_files:
        path = (repo / rel).resolve()
        try:
            path.relative_to(repo.resolve())
        except ValueError as exc:
            raise FormalPackError(f"{spec.problem_id}: frozen path escapes repo: {rel!r}") from exc
        if not path.is_file():
            raise FormalPackError(f"{spec.problem_id}: missing frozen file in repo: {rel!r}")
        if not _matches_frozen(rel, spec.frozen_paths):
            raise FormalPackError(
                f"{spec.problem_id}: required frozen file {rel!r} is not covered by frozen_paths"
            )
        if path != repo / rel or path.read_bytes() != expected[rel].encode():
            raise FormalPackError(f"{spec.problem_id}: frozen file drift: {rel}")
        digests[rel] = _sha256_file(path)
    return digests


def materialize_formal_pack(
    *,
    problems_dir: Path,
    out_dir: Path | None,
    pack: PackChoice = "all",
    eval_only_heldout: bool = False,
    requested_task_ids: Sequence[str] | None = None,
    manifest_only: bool = False,
) -> dict[str, object]:
    """Verify pack locks and materialize selected formal tasks into ``out_dir``."""
    dafny_lock, lean4_lock = load_and_verify_locks(problems_dir)
    selected_dafny, selected_lean4, held_out_excluded = _select_tasks(
        pack=pack,
        eval_only_heldout=eval_only_heldout,
        requested_task_ids=requested_task_ids,
    )

    if out_dir is not None:
        if out_dir.is_symlink():
            raise FormalPackError("symlink output refused")
        resolved_out = out_dir.resolve()
        if resolved_out.exists():
            if not resolved_out.is_dir():
                raise FormalPackError(f"out_dir exists and is not a directory: {out_dir}")
            if any(resolved_out.iterdir()):
                raise FormalPackError(f"out_dir must be absent or empty: {out_dir}")
        resolved_out.mkdir(parents=True, exist_ok=True)
        if not manifest_only:
            (resolved_out / "repos").mkdir()
            (resolved_out / "specs").mkdir()
    else:
        resolved_out = None

    task_entries: list[dict[str, object]] = []
    never_train = bool(eval_only_heldout)

    for dtask in selected_dafny:
        digest = compute_dafny_task_digest(dtask)
        if dafny_lock.task_digests.get(dtask.task_id) != digest:
            raise FormalPackError(f"dafny lock digest mismatch for {dtask.task_id}")
        repo_relpath: str | None = None
        spec_relpath: str | None = None
        frozen_hashes: dict[str, str] = {}
        base_sha: str | None = None
        if resolved_out is not None and not manifest_only:
            repo_relpath = f"repos/{DAFNY_PACK_ID}/{dtask.task_id}"
            repo_path, head_sha = materialize_dafny_task_repo(dtask, resolved_out / repo_relpath)
            base_sha = head_sha
            spec = build_dafny_problem_spec(dtask, base_sha=head_sha)
            _verify_spec_path_separation(spec)
            for allowed in spec.allowed_paths:
                if not (repo_path / allowed).is_file():
                    raise FormalPackError(f"{dtask.task_id}: missing allowed file {allowed!r}")
            frozen_hashes = _verify_frozen_files(repo_path, DAFNY_REQUIRED_FROZEN_FILES, spec)
            spec_relpath = f"specs/{dtask.task_id}.problem.json"
            (resolved_out / spec_relpath).write_text(
                spec.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
        else:
            spec = build_dafny_problem_spec(dtask)
            _verify_spec_path_separation(spec)
            base_sha = spec.base_sha

        task_entries.append(
            {
                "allowed_paths": list(spec.allowed_paths),
                "base_sha": base_sha,
                "family": "dafny",
                "frozen_file_sha256": frozen_hashes,
                "frozen_paths": list(spec.frozen_paths),
                "metric_key": spec.verifier.metric_key,
                "never_train": never_train,
                "pack_id": DAFNY_PACK_ID,
                "repo_relpath": repo_relpath,
                "spec_relpath": spec_relpath,
                "split": dtask.split,
                "task_digest": digest,
                "task_id": dtask.task_id,
                "title": dtask.title,
                "verifier_command": list(spec.verifier.command),
            }
        )

    for ltask in selected_lean4:
        digest = compute_lean4_task_digest(ltask)
        if lean4_lock.task_digests.get(ltask.task_id) != digest:
            raise FormalPackError(f"lean4 lock digest mismatch for {ltask.task_id}")
        repo_relpath = None
        spec_relpath = None
        frozen_hashes = {}
        base_sha = None
        if resolved_out is not None and not manifest_only:
            repo_relpath = f"repos/{LEAN4_PACK_ID}/{ltask.task_id}"
            repo_path, head_sha = materialize_lean4_task_repo(ltask, resolved_out / repo_relpath)
            base_sha = head_sha
            spec = build_lean4_problem_spec(ltask, base_sha=head_sha)
            _verify_spec_path_separation(spec)
            for allowed in spec.allowed_paths:
                if not (repo_path / allowed).is_file():
                    raise FormalPackError(f"{ltask.task_id}: missing allowed file {allowed!r}")
            frozen_hashes = _verify_frozen_files(repo_path, LEAN4_REQUIRED_FROZEN_FILES, spec)
            toolchain_text = (repo_path / "lean-toolchain").read_text(encoding="utf-8").strip()
            if toolchain_text != LEAN_TOOLCHAIN:
                raise FormalPackError(
                    f"{ltask.task_id}: lean-toolchain mismatch ({toolchain_text!r} != {LEAN_TOOLCHAIN!r})"
                )
            spec_relpath = f"specs/{ltask.task_id}.problem.json"
            (resolved_out / spec_relpath).write_text(
                spec.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
        else:
            spec = build_lean4_problem_spec(ltask)
            _verify_spec_path_separation(spec)
            base_sha = spec.base_sha

        task_entries.append(
            {
                "allowed_paths": list(spec.allowed_paths),
                "base_sha": base_sha,
                "family": "lean4",
                "frozen_file_sha256": frozen_hashes,
                "frozen_paths": list(spec.frozen_paths),
                "lean_toolchain": LEAN_TOOLCHAIN,
                "metric_key": spec.verifier.metric_key,
                "never_train": never_train,
                "pack_id": LEAN4_PACK_ID,
                "repo_relpath": repo_relpath,
                "spec_relpath": spec_relpath,
                "split": ltask.split,
                "task_digest": digest,
                "task_id": ltask.task_id,
                "title": ltask.title,
                "verifier_command": list(spec.verifier.command),
            }
        )

    pack_counts: dict[str, int] = {}
    if pack in ("all", "dafny"):
        pack_counts[DAFNY_PACK_ID] = len(selected_dafny)
    if pack in ("all", "lean4"):
        pack_counts[LEAN4_PACK_ID] = len(selected_lean4)

    locks_summary: dict[str, object] = {}
    if pack in ("all", "dafny"):
        locks_summary[DAFNY_PACK_ID] = {
            "held_out_count": dafny_lock.held_out_count,
            "manifest_sha256": dafny_lock.manifest_sha256,
            "task_count": dafny_lock.task_count,
            "train_count": dafny_lock.train_count,
        }
    if pack in ("all", "lean4"):
        locks_summary[LEAN4_PACK_ID] = {
            "lean_toolchain": lean4_lock.lean_toolchain,
            "manifest_sha256": lean4_lock.manifest_sha256,
            "pack_version": lean4_lock.pack_version,
            "task_count": lean4_lock.task_count,
        }

    body: dict[str, object] = {
        "eval_only": bool(eval_only_heldout),
        "held_out_excluded_count": held_out_excluded,
        "locks": locks_summary,
        "never_train": never_train,
        "pack_counts": pack_counts,
        "schema": SCHEMA,
        "split": "held_out" if eval_only_heldout else "train",
        "task_count": len(task_entries),
        "tasks": task_entries,
    }
    manifest: dict[str, object] = {
        **body,
        "pack_sha256": canonical_sha256(body),
    }

    if resolved_out is not None:
        resolved_out.mkdir(parents=True, exist_ok=True)
        (resolved_out / "task_pack.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description=(__doc__ or "").split("\n", 1)[0]
    )
    parser.add_argument(
        "--problems-dir",
        type=Path,
        default=ROOT / "problems",
        help="path to SwarmLab problems/ directory containing pack lock.json files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="empty/absent output directory for materialized git repos, specs, and task_pack.json",
    )
    parser.add_argument(
        "--pack",
        choices=("all", "dafny", "lean4"),
        default="all",
        help="which formal pack(s) to materialize (default: all)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        help="optional explicit subset of task IDs (held_out IDs are refused unless --eval-only-heldout)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify lock manifests and split counts without materializing repos",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="emit task_pack.json without creating per-task git repositories",
    )
    parser.add_argument(
        "--eval-only-heldout",
        action="store_true",
        help="attested evaluation mode: materialize ONLY held_out tasks and mark never_train=true",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    problems_dir = cast(Path, args.problems_dir).resolve()
    try:
        if args.check_only:
            dafny_lock, lean4_lock = load_and_verify_locks(problems_dir)
            summary = {
                "ok": True,
                "dafny_manifest_sha256": dafny_lock.manifest_sha256,
                "dafny_train_count": EXPECTED_TRAIN_COUNTS[DAFNY_PACK_ID],
                "dafny_held_out_count": EXPECTED_HELDOUT_COUNTS[DAFNY_PACK_ID],
                "lean4_manifest_sha256": lean4_lock.manifest_sha256,
                "lean4_toolchain": lean4_lock.lean_toolchain,
                "lean4_train_count": EXPECTED_TRAIN_COUNTS[LEAN4_PACK_ID],
                "lean4_held_out_count": EXPECTED_HELDOUT_COUNTS[LEAN4_PACK_ID],
                "total_train_count": sum(EXPECTED_TRAIN_COUNTS.values()),
                "total_held_out_count": sum(EXPECTED_HELDOUT_COUNTS.values()),
            }
            sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            return 0

        if args.out_dir is None and not args.manifest_only:
            sys.stderr.write(
                "FAIL --out-dir is required unless --check-only or --manifest-only is set\n"
            )
            return 2

        manifest = materialize_formal_pack(
            problems_dir=problems_dir,
            out_dir=args.out_dir,
            pack=cast(PackChoice, args.pack),
            eval_only_heldout=bool(args.eval_only_heldout),
            requested_task_ids=args.tasks,
            manifest_only=bool(args.manifest_only),
        )
    except FormalPackError as exc:
        sys.stderr.write(f"FAIL {exc}\n")
        return 1

    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
