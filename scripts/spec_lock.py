#!/usr/bin/env python3
"""Verify problem-pack lock files under ``problems/*/lock.json`` (fail-closed).

Prevents silent edits to frozen verifier commands, allowed/frozen path scopes,
optimization directions, baselines, or benchmark task manifests without an
explicit lock update signed off in PR review.

Dispatch is keyed strictly by the pack directory name via a pinned registry
(never by untrusted fields inside ``lock.json``), and all registered packs are
required to exist as real non-symlink directories.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.adapters import oss_ticket_pack, turn_endpoint
from swarmlab.adapters.asr_turn_taking_pack import verify_asr_turn_taking_pack
from swarmlab.adapters.flashprove import (
    FlashProveAdapterError,
    build_flashprove_cpu_verifier_problem,
    verify_problem_lock,
)
from swarmlab.adapters.flashprove2 import FP2_PACKS, build_fp2_problem, fp2_lock
from swarmlab.adapters.rust_perf_pack import verify_rust_perf_lock
from swarmlab.adapters.yukon_proximity_prize import verify_yukon_proximity_prize_pack
from swarmlab.contracts import MetricDirection, ProblemSpec

ROOT = Path(__file__).resolve().parent.parent
MAX_JSON_BYTES = 1024 * 1024
_SYNTHETIC_SHA = "0" * 40


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _ensure_safe_file(path: Path, *, root_bound: Path | None, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"symlinked {label} rejected: {path}")
    if not path.is_file():
        raise ValueError(f"{label} is not a regular file: {path}")
    if root_bound is not None:
        resolved = path.resolve()
        bound = root_bound.resolve()
        if not resolved.is_relative_to(bound):
            raise ValueError(f"{label} escapes problems root: {path}")


def _load_json_dict(
    path: Path, label: str, *, root_bound: Path | None = None, expected_sha256: str | None = None
) -> dict[str, object]:
    _ensure_safe_file(path, root_bound=root_bound, label=label)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {label} {path}: {exc}") from exc
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds {MAX_JSON_BYTES} bytes: {path}")
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{label} drift")
    try:
        parsed: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"malformed {label} {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return cast(dict[str, object], parsed)


def _verify_flashprove_pack(pack_dir: Path, lock_path: Path, *, problems_root: Path) -> None:
    _load_json_dict(lock_path, "lock file", root_bound=problems_root)
    if (pack_dir / "problem.json").exists():
        raise ValueError(
            "pinned pack 'flashprove' must not include a self-attesting sibling problem.json"
        )
    if pack_dir.name in FP2_PACKS:
        if _load_json_dict(lock_path, "FP2 lock", root_bound=problems_root) != fp2_lock(
            build_fp2_problem(pack_dir.name)
        ):
            raise ValueError("FP2 lock mismatch")
        return
    problem = build_flashprove_cpu_verifier_problem(base_sha=_SYNTHETIC_SHA)
    verify_problem_lock(problem, lock_path)


def _verify_dafny_pack(pack_dir: Path, lock_path: Path, *, problems_root: Path) -> None:
    _load_json_dict(lock_path, "lock file", root_bound=problems_root)
    if (pack_dir / "problem.json").exists():
        raise ValueError(
            "pinned pack 'dafny-repair-mini' must not include a self-attesting sibling problem.json"
        )
    try:
        mod = importlib.import_module("swarmlab.adapters.dafny_bench")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"dafny-repair-mini lock present at {lock_path}, but adapter module is missing"
        ) from exc
    loader = cast(Callable[[Path], object], mod.load_dafny_pack_lock)
    verifier = cast(Callable[[object], None], mod.verify_dafny_pack_lock)
    lock_obj = loader(lock_path)
    verifier(lock_obj)


def _verify_lean4_pack(pack_dir: Path, lock_path: Path, *, problems_root: Path) -> None:
    _load_json_dict(lock_path, "lock file", root_bound=problems_root)
    if (pack_dir / "problem.json").exists():
        raise ValueError(
            "pinned pack 'lean4-proof-mini' must not include a self-attesting sibling problem.json"
        )
    try:
        mod = importlib.import_module("swarmlab.adapters.lean4_bench")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"lean4-proof-mini lock present at {lock_path}, but adapter module is missing"
        ) from exc
    loader = cast(Callable[[Path], object], mod.load_lean4_pack_lock)
    verifier = cast(Callable[[object], None], mod.verify_lean4_pack_lock)
    lock_obj = loader(lock_path)
    verifier(lock_obj)


def _verify_yukon_commit_golf_pack(pack_dir: Path, lock_path: Path, *, problems_root: Path) -> None:
    _load_json_dict(lock_path, "lock file", root_bound=problems_root)
    if (pack_dir / "problem.json").exists():
        raise ValueError(
            "pinned pack 'yukon-commit-golf' must not include a self-attesting sibling problem.json"
        )
    try:
        mod = importlib.import_module("swarmlab.adapters.yukon_commit_golf")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"yukon-commit-golf lock present at {lock_path}, but adapter module is missing"
        ) from exc
    verifier = cast(Callable[[Path, Path], None], mod.verify_yukon_commit_golf_pack)
    verifier(pack_dir, lock_path)


def _verify_yukon_consensus_fast_pack(pack_dir: Path, lock_path: Path) -> None:
    mod = importlib.import_module("swarmlab.adapters.yukon_consensus_fast")
    verifier = cast(Callable[[Path, Path], None], mod.verify_yukon_consensus_fast_pack)
    verifier(pack_dir, lock_path)


def _verify_algo_opt_pack(pack_dir: Path, lock_path: Path) -> None:
    try:
        mod = importlib.import_module("swarmlab.adapters.algo_opt_pack")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"algo-opt-pack-v1 lock present at {lock_path}, but adapter module is missing"
        ) from exc
    verifier = cast(Callable[[Path, Path], None], mod.verify_pack_lock)
    verifier(pack_dir, lock_path)


def _verify_cpu_pack(pack_dir: Path, lock_path: Path) -> None:
    try:
        raw = lock_path.read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "72c4d8b26e0c59e22b5b81898572767773c43d77932ed404a59ba06d093c52bb"
        ):
            raise ValueError("CPU lock drift")
        expected: dict[str, str] = json.loads(raw)
        for path in pack_dir.rglob("*"):
            if path.is_symlink() or (
                path.is_file()
                and path != lock_path
                and str(path.relative_to(pack_dir)) not in expected
            ):
                raise ValueError("unexpected CPU pack entry")
        for name, digest in expected.items():
            if hashlib.sha256((pack_dir / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"CPU pack drift: {name}")
    except OSError as exc:
        raise ValueError("unreadable CPU pack") from exc


# To re-pin after review, write _turn_manifest() to manifest.json, then update
# its SHA-256 in both lock.json and the constant below.
_TURN_MANIFEST_SHA256 = "8c1e3e88850522225f3df318994ebbe965f1adb6db737828bfb4d497c9b3cc6a"


def _turn_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _turn_manifest() -> bytes:
    """Rebuild the unsigned scaffold. No real row table or pack writer exists yet."""
    examples, _ = turn_endpoint.synthetic_examples()
    rows = [
        dict(
            example_id=r.example_id,
            split=r.split,
            label=r.label,
            feature_digest_sha256=r.feature_digest_sha256,
        )
        for r in examples
    ]
    # The adapter exposes a report, not a metric key or direction constant. Exercise
    # the actual objective on either side of the inclusive floor: 18/20 ended turns
    # alone suffice, but with 17/20 we must also accept every unfinished turn.
    positives = [r.example_id for r in examples if r.label]
    metric = "fpr_at_tpr_floor.fpr"
    group, field = metric.split(".")
    for count, expected in ((18, "0"), (17, "1")):
        high = set(positives[:count])
        predictions = [
            dict(example_id=r.example_id, score=int(r.example_id in high)) for r in examples
        ]
        report = turn_endpoint.score_raw(_turn_json(rows), _turn_json(predictions))
        if report["verdict"] != "SCORED" or report["scorer_self_test"]["passed"] is not True:
            raise ValueError("turn endpoint scorer self-test failed")
        result = report["metrics"][group]
        if (
            result["tpr_floor"] != str(turn_endpoint.TPR_FLOOR)
            or result[field]["exact"] != expected
        ):
            raise ValueError("turn endpoint objective drift")
    cases = report["scorer_self_test"]["cases"]
    return _turn_json(
        dict(
            schema="turn-endpoint-manifest/v1",
            problem_id="turn-endpoint-v1",
            scorer_provenance=turn_endpoint.PROVENANCE,
            rows_origin="synthetic_fixture",
            metric=metric,
            direction=MetricDirection.MINIMIZE,
            tpr_floor=str(turn_endpoint.TPR_FLOOR),
            hostile_mutants=[case["name"] for case in cases if case["verdict"] == "REFUSED"],
            rows=rows,
        )
    )


def _turn_file(directory: int, name: str) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_JSON_BYTES:
            raise ValueError("unsafe turn endpoint file")
        return stream.read(MAX_JSON_BYTES + 1)


def _verify_turn_pack(pack_dir: Path, _lock_path: Path) -> None:
    # Exact bytes, not JSON object equality: duplicate keys, extra fields and even
    # numeric aliases (true vs 1, rounded decimals) cannot match. Parse no pack input.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent = os.open(pack_dir.parent, flags)
        try:
            directory = os.open(pack_dir.name, flags, dir_fd=parent)
        finally:
            os.close(parent)
        try:
            with os.scandir(directory) as entries:
                if any(entry.name not in {"manifest.json", "lock.json"} for entry in entries):
                    raise ValueError("unexpected turn endpoint pack entry")
            lock = _turn_file(directory, "lock.json")
            manifest = _turn_file(directory, "manifest.json")
        finally:
            os.close(directory)
    except OSError as exc:
        raise ValueError("unreadable turn endpoint pack") from exc
    if lock != _turn_json({"manifest.json": _TURN_MANIFEST_SHA256}):
        raise ValueError("turn endpoint lock drift")
    if hashlib.sha256(manifest).hexdigest() != _TURN_MANIFEST_SHA256:
        raise ValueError("turn endpoint manifest drift")
    try:
        expected = _turn_manifest()
    except (AssertionError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("turn endpoint scorer contract drift") from exc
    if manifest != expected:
        raise ValueError("turn endpoint adapter drift")


def _verify_oss_ticket_pack(pack_dir: Path, lock_path: Path) -> None:
    lock = _load_json_dict(
        lock_path,
        "OSS ticket lock",
        root_bound=pack_dir,
        expected_sha256=oss_ticket_pack.LOCK_SHA256,
    )
    files: dict[str, str] = {}
    for path in pack_dir.rglob("*"):
        if path == lock_path or (not path.is_symlink() and path.is_dir()):
            continue
        _ensure_safe_file(path, root_bound=pack_dir, label="ticket fixture")
        files[path.relative_to(pack_dir).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if lock != {"sha256": files}:
        raise ValueError("OSS ticket fixtures differ from lock.json")


_PackVerifier = Callable[[Path, Path], None]


def _make_pinned_registry(problems_root: Path) -> dict[str, _PackVerifier]:
    return {
        **{
            name: lambda pdir, lpath: _verify_flashprove_pack(
                pdir, lpath, problems_root=problems_root
            )
            for name in ("flashprove", *FP2_PACKS)
        },
        "algo-opt-pack-v1": _verify_algo_opt_pack,
        "asr-turn-taking-pack-v1": verify_asr_turn_taking_pack,
        "cpu-perf-regression-v1": _verify_cpu_pack,
        "rust-perf-pack-v1": lambda pdir, _lpath: verify_rust_perf_lock(pdir),
        "dafny-repair-mini": lambda pdir, lpath: _verify_dafny_pack(
            pdir, lpath, problems_root=problems_root
        ),
        "oss-ticket-pack-v1": _verify_oss_ticket_pack,
        "turn-endpoint-v1": _verify_turn_pack,
        "lean4-proof-mini": lambda pdir, lpath: _verify_lean4_pack(
            pdir, lpath, problems_root=problems_root
        ),
        "yukon-proximity-prize": verify_yukon_proximity_prize_pack,
        "yukon-commit-golf": lambda pdir, lpath: _verify_yukon_commit_golf_pack(
            pdir, lpath, problems_root=problems_root
        ),
        "yukon-consensus-fast": _verify_yukon_consensus_fast_pack,
    }


PINNED_PACK_NAMES: tuple[str, ...] = (
    "algo-opt-pack-v1",
    "asr-turn-taking-pack-v1",
    "cpu-perf-regression-v1",
    "rust-perf-pack-v1",
    "dafny-repair-mini",
    "flashprove",
    "lean4-proof-mini",
    "oss-ticket-pack-v1",
    "turn-endpoint-v1",
    "yukon-commit-golf",
    "yukon-consensus-fast",
    "yukon-proximity-prize",
    *FP2_PACKS,
)


def verify_spec_against_lock(spec_path: Path, lock_path: Path) -> None:
    """Verify an explicit ProblemSpec JSON file against a ``swarmlab.problem_lock.v1`` lock."""
    raw_spec = _load_json_dict(spec_path, "ProblemSpec")
    _load_json_dict(lock_path, "lock file")
    try:
        problem = ProblemSpec.model_validate(raw_spec)
    except ValidationError as exc:
        raise ValueError(f"invalid ProblemSpec {spec_path}: {exc}") from exc
    verify_problem_lock(problem, lock_path)


def check_all_problem_locks(
    root: Path = ROOT,
    *,
    require_pinned_packs: bool = True,
) -> list[str]:
    """Audit every entry under ``root/problems/`` fail-closed against the pinned registry.

    - Rejects missing or symlinked ``problems/`` root.
    - Requires every pinned pack in ``PINNED_PACK_NAMES`` to exist when
      ``require_pinned_packs`` is True (deleting a pack fails closed).
    - Dispatches strictly by directory name; lock file contents cannot select a
      weaker verification branch.
    - Rejects symlinks, dotfiles, unexpected top-level files, and unregistered
      pack directories under ``problems/``.
    """
    problems_dir = root / "problems"
    if problems_dir.is_symlink():
        return ["problems: symlinked problems directory rejected"]
    if not problems_dir.is_dir():
        return ["problems: missing required problems/ directory"]

    registry = _make_pinned_registry(problems_dir)
    violations: list[str] = []
    seen_packs: set[str] = set()

    for entry in sorted(problems_dir.iterdir(), key=lambda p: p.name):
        rel = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            violations.append(f"{rel}: symlink entry under problems/ rejected")
            continue
        if entry.name.startswith("."):
            violations.append(f"{rel}: hidden entry under problems/ rejected")
            continue
        if not entry.is_dir():
            violations.append(f"{rel}: unexpected non-directory entry under problems/")
            continue

        resolved_entry = entry.resolve()
        if not resolved_entry.is_relative_to(problems_dir.resolve()):
            violations.append(f"{rel}: directory escapes problems/ root")
            continue

        verifier = registry.get(entry.name)
        if verifier is None:
            violations.append(
                f"{rel}: unregistered pack directory (add a pinned verifier to scripts/spec_lock.py)"
            )
            continue

        seen_packs.add(entry.name)
        lock_path = entry / "lock.json"
        if lock_path.is_symlink():
            violations.append(f"{rel}/lock.json: symlinked lock.json rejected")
            continue
        if not lock_path.is_file():
            violations.append(f"{rel}: missing required lock.json")
            continue
        try:
            verifier(entry, lock_path)
        except (FlashProveAdapterError, ValueError) as exc:
            violations.append(f"{rel}/lock.json: {exc}")

    if require_pinned_packs:
        for required in PINNED_PACK_NAMES:
            if required not in seen_packs:
                violations.append(f"problems/{required}: missing required pinned problem pack")

    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify SwarmLab problem lock files.")
    parser.add_argument("--root", default=str(ROOT), help="Repository root directory.")
    parser.add_argument("--spec", help="Optional ProblemSpec JSON to verify against --lock.")
    parser.add_argument("--lock", help="Optional lock.json paired with --spec.")
    args = parser.parse_args(argv)

    if args.spec or args.lock:
        if not (args.spec and args.lock):
            print("error: --spec and --lock must be provided together", file=sys.stderr)
            return 2
        try:
            verify_spec_against_lock(Path(args.spec), Path(args.lock))
        except (FlashProveAdapterError, ValueError) as exc:
            print(f"lock verification failed: {exc}", file=sys.stderr)
            return 1
        return 0

    violations = check_all_problem_locks(Path(args.root).resolve())
    for violation in violations:
        print(violation, file=sys.stderr)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
