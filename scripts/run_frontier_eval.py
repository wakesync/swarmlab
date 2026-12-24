#!/usr/bin/env python3
"""CLI for the Phase 2 External Frontier Multi-Pack Evaluation Harness.

Subcommands:
- ``verify-packs [--root PATH] [--json] [--require-all-repo-packs]``
  Runs fail-closed lock, manifest, symlink, and split integrity checks across
  all four Phase 2 frontier packs (``yukon-commit-golf``,
  ``yukon-consensus-fast``, ``yukon-proximity-prize``, ``algo-opt-pack-v1``)
  and outputs a deterministic pinned digest manifest.
- ``summarize --runs PATH [--out-json PATH] [--out-md PATH] [--root PATH]``
  Aggregates multi-arm matched-budget frontier run logs into a split-segregated
  comparison scorecard (JSON and/or Markdown) using safe atomic file writes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = str(ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from swarmlab.adapters.frontier_eval_harness import (  # noqa: E402
    FRONTIER_PACK_IDS,
    FrontierEvalError,
    FrontierPackRegistry,
    atomic_write_json,
    atomic_write_text,
    load_eval_runs,
    render_scorecard_markdown,
    sanitize_display_text,
    summarize_frontier_runs,
    verify_frontier_packs,
)


class _SpecLockProtocol(Protocol):
    def check_all_problem_locks(
        self,
        root: Path = ...,
        *,
        require_pinned_packs: bool = True,
    ) -> list[str]: ...


def _load_spec_lock() -> _SpecLockProtocol:
    module_name = "swarmlab_frontier_cli_spec_lock"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return cast(_SpecLockProtocol, existing)
    spec_lock_path = Path(__file__).resolve().parent / "spec_lock.py"
    spec = importlib.util.spec_from_file_location(module_name, spec_lock_path)
    if spec is None or spec.loader is None:
        raise FrontierEvalError(f"unable to load spec_lock.py from {spec_lock_path}")
    prev_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev_bytecode
    return cast(_SpecLockProtocol, mod)


def _make_spec_lock_checker(
    *,
    require_all_repo_packs: bool,
) -> Callable[[Path], Sequence[str]]:
    spec_lock = _load_spec_lock()

    def _check(root: Path) -> list[str]:
        return spec_lock.check_all_problem_locks(
            root,
            require_pinned_packs=require_all_repo_packs,
        )

    return _check


def _format_verify_human(registry: FrontierPackRegistry) -> str:
    lines = [
        f"PASS frontier-pack verification ({len(registry.pack_ids)} packs)",
        f"registry_sha256: {sanitize_display_text(registry.registry_sha256)}",
    ]
    for pack_id in registry.pack_ids:
        rec = registry.packs[pack_id]
        splits = ",".join(sanitize_display_text(s) for s in rec.splits)
        counts = ", ".join(
            f"{sanitize_display_text(k)}={v}" for k, v in sorted(rec.task_counts.items())
        )
        lines.append(
            f"  - {sanitize_display_text(pack_id)}: lock={rec.lock_sha256[:16]} "
            f"manifest={rec.manifest_sha256[:16]} "
            f"verifier={rec.wrapper_or_bench_sha256[:16]} "
            f"splits=[{splits}] ({counts})"
        )
    return "\n".join(lines)


def _cmd_verify_packs(args: argparse.Namespace) -> int:
    root = Path(cast(str, args.root))
    require_all = bool(cast(bool, args.require_all_repo_packs))
    as_json = bool(cast(bool, args.json))
    try:
        checker = _make_spec_lock_checker(require_all_repo_packs=require_all)
        registry = verify_frontier_packs(
            root,
            pack_ids=FRONTIER_PACK_IDS,
            spec_lock_checker=checker,
        )
    except (FrontierEvalError, ValueError, OSError, RecursionError, OverflowError) as exc:
        print(f"error: verify-packs failed: {sanitize_display_text(str(exc))}", file=sys.stderr)
        return 1

    if as_json:
        print(
            json.dumps(
                registry.to_manifest_dict(),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        print(_format_verify_human(registry))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    runs_path = Path(cast(str, args.runs))
    raw_root = cast(str | None, args.root)
    out_json = cast(str | None, args.out_json)
    out_md = cast(str | None, args.out_md)
    as_json = bool(cast(bool, args.json))
    allow_unmatched_budget = bool(cast(bool, args.allow_unmatched_budget))
    allow_unmatched_targets = bool(cast(bool, args.allow_unmatched_targets))

    try:
        registry: FrontierPackRegistry | None = None
        if raw_root is not None:
            root_path = Path(raw_root)
            registry = verify_frontier_packs(
                root_path,
                pack_ids=FRONTIER_PACK_IDS,
                spec_lock_checker=_make_spec_lock_checker(require_all_repo_packs=False),
            )
        elif (ROOT / "problems").is_dir():
            available = tuple(
                pid for pid in FRONTIER_PACK_IDS if (ROOT / "problems" / pid).is_dir()
            )
            if available:
                registry = verify_frontier_packs(
                    ROOT,
                    pack_ids=available,
                )

        runs = load_eval_runs(runs_path, registry=registry)
        scorecard = summarize_frontier_runs(
            runs,
            registry=registry,
            require_matched_budget=not allow_unmatched_budget,
            require_matched_targets=not allow_unmatched_targets,
        )

        if out_json is not None:
            atomic_write_json(Path(out_json), scorecard.model_dump(mode="json"))
        if out_md is not None:
            atomic_write_text(Path(out_md), render_scorecard_markdown(scorecard))
        if out_json is None and out_md is None:
            if as_json:
                print(
                    json.dumps(
                        scorecard.model_dump(mode="json"),
                        indent=2,
                        sort_keys=True,
                        allow_nan=False,
                    )
                )
            else:
                print(render_scorecard_markdown(scorecard), end="")
    except (FrontierEvalError, ValueError, OSError, RecursionError, OverflowError) as exc:
        print(f"error: summarize failed: {sanitize_display_text(str(exc))}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 External Frontier Multi-Pack Evaluation Harness CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    verify_p = sub.add_parser(
        "verify-packs",
        help="Verify lock, manifest, symlink, and split integrity of all 4 frontier packs.",
    )
    verify_p.add_argument(
        "--root",
        default=str(ROOT),
        help="Repository root containing problems/ (default: repository root).",
    )
    verify_p.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic pinned digest manifest as JSON.",
    )
    verify_p.add_argument(
        "--require-all-repo-packs",
        action="store_true",
        help="Also require every non-frontier pinned pack in scripts/spec_lock.py to exist.",
    )
    verify_p.set_defaults(handler=_cmd_verify_packs)

    sum_p = sub.add_parser(
        "summarize",
        help="Aggregate multi-arm frontier evaluation run logs into a comparison scorecard.",
    )
    sum_p.add_argument(
        "--runs",
        required=True,
        help="Path to a run JSON/JSONL file or directory of run files.",
    )
    sum_p.add_argument(
        "--out-json",
        help="Optional output path for atomic JSON scorecard write.",
    )
    sum_p.add_argument(
        "--out-md",
        help="Optional output path for atomic Markdown scorecard write.",
    )
    sum_p.add_argument(
        "--root",
        help="Optional repository root to cross-verify all 4 frontier packs and split tables.",
    )
    sum_p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON scorecard to stdout when neither --out-json nor --out-md is set.",
    )
    sum_p.add_argument(
        "--allow-unmatched-budget",
        action="store_true",
        help="Allow summarizing runs with differing per-target budgets across arms.",
    )
    sum_p.add_argument(
        "--allow-unmatched-targets",
        action="store_true",
        help="Allow summarizing arms evaluated on non-identical target subsets.",
    )
    sum_p.set_defaults(handler=_cmd_summarize)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = cast(Callable[[argparse.Namespace], int], args.handler)
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
