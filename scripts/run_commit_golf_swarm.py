#!/usr/bin/env python3
"""Plan and run SwarmLab lanes on one yukon-commit-golf track, then export patch bundles.

    python3 -B scripts/run_commit_golf_swarm.py --dry-run-plan
    python3 -B scripts/run_commit_golf_swarm.py --track product --export-only

``--dry-run-plan`` prints the exact fleet_runner command and every launch blocker as JSON.
It uses no network and writes nothing. A real run refuses to start while a blocker remains.

This script never submits anything. It has no submission code path, removes GitHub and Yukon
tokens from its environment, and refuses GitHub and Yukon hosts as endpoints. Exported
bundles are for human review only.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ValidationError

from check_commit_golf_rootfs import CHECK_ERRORS, build_report
from swarmlab.adapters.yukon_commit_golf import (
    DEFAULT_STAGE_ROOT,
    DEFAULT_TRACK,
    MIN_LANDLOCK_ABI,
    MIN_SECURITY_BITS,
    PACK_DIR,
    PINNED_BASE_SHA,
    CommitGolfTrackSpec,
    YukonCommitGolfError,
    build_yukon_commit_golf_problem,
    compute_track_spec_digest,
    get_track,
    list_tracks,
    load_yukon_commit_golf_lock,
    validate_candidate_patch,
    verify_yukon_commit_golf_pack,
)
from swarmlab.cluster import fleet_runner, worker_daemon
from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    sha256_text,
)
from swarmlab.harness.live_agent import VMShape, is_eligible_receipt
from swarmlab.sandbox.firecracker import validate_kernel

PLAN_KIND = "swarmlab.commit_golf_run_plan.v1"
BUNDLE_KIND = "swarmlab.commit_golf_patch_bundle.v1"
ROUTER_KEY_ENV = "SWARMLAB_ROUTER_TOKEN"
WORKER_KEY_ENV = "SWARMLAB_WORKER_TOKEN"
REMOVED_ENV = ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "YUKON_TOKEN", "YUKON_API_KEY")
FORBIDDEN_DOMAINS = ("yukon.org", "commit.golf", "github.com", "githubusercontent.com")
FORBIDDEN_NODE = "robot-swarm-5"
FORBIDDEN_NODE_IP = ipaddress.IPv4Address("10.77.0.5")
# Resolvers read a host whose last label is a number as an IPv4 address, e.g. 10.77.5.
_NUMERIC_HOST_RE = re.compile(r"(?:.*\.)?(?:[0-9]+|0x[0-9a-f]*)")
# Upstream verifier/verify.py allows 24 GiB on two CPUs.
WITNESS_VCPUS = 2
WITNESS_MEM_MIB = 24 * 1024
WORK_MIB = 4096
STAGE_MIB = 32768
MAX_POLICY_BYTES = 64 * 1024
MAX_TOKEN_BYTES = 16 * 1024
SUBMISSION_NOTICE = (
    "Not submitted. External submission needs explicit human approval and is done outside SwarmLab."
)


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IP literal and unwrap IPv4-mapped IPv6. Returns None for a host name."""
    try:
        address = ipaddress.ip_address(host.removeprefix("[").removesuffix("]"))
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _check_host(host: str, name: str) -> None:
    host = host.lower().rstrip(".")
    # HTTP clients decode percent escapes and normalize Unicode, which would hide the real host.
    if not host.isascii() or "%" in host:
        raise ValueError(f"{name} must be a plain ASCII host name or IP address")
    address = _parse_ip(host)
    if address == FORBIDDEN_NODE_IP:
        raise ValueError(f"{name} must not use {FORBIDDEN_NODE} ({FORBIDDEN_NODE_IP})")
    if address is None and _NUMERIC_HOST_RE.fullmatch(host):
        raise ValueError(f"{name} must write IPv4 addresses as four decimal parts")
    if any(host == domain or host.endswith("." + domain) for domain in FORBIDDEN_DOMAINS):
        raise ValueError(f"{name} must not point at a submission host: {host}")
    if host.split(".", 1)[0] == FORBIDDEN_NODE:
        raise ValueError(f"{name} must not use {FORBIDDEN_NODE}")


def _check_url(url: str, name: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{name} must be an http or https URL")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError(f"{name} must not contain credentials, a query or a fragment")
    _check_host(parts.hostname, name)
    return url


def _origin(url: str) -> tuple[str, str, int]:
    """Scheme, host and port, so that spellings of one worker URL compare equal."""
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".")
    return (
        parts.scheme,
        str(_parse_ip(host) or host),
        parts.port or (443 if parts.scheme == "https" else 80),
    )


def _isolation_errors(workers: Sequence[str], witness_hosts: Sequence[str]) -> list[str]:
    """Lanes and the Witness need separate workers, and the Witness must be named."""
    errors: list[str] = []
    names = [name.strip() for value in witness_hosts for name in value.split(",")]
    if not names or not all(names):
        errors.append("pass a non-empty --witness-host to reserve a dedicated Witness")
    if len({_origin(url) for url in workers}) < 2:
        errors.append("pass at least 2 distinct --worker URLs, one of them for the Witness")
    return errors


def _budget_errors(max_usd: float, per_run_usd: float) -> list[str]:
    errors = [
        f"{option} must be finite and greater than 0"
        for option, value in (
            ("--max-budget-usd", max_usd),
            ("--per-run-budget-usd", per_run_usd),
        )
        if not math.isfinite(value) or value <= 0
    ]
    if not errors and per_run_usd > max_usd:
        errors.append("--per-run-budget-usd must not exceed --max-budget-usd")
    return errors


def _read_file(path: Path, name: str, max_bytes: int, *, private: bool = False) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"cannot open {name}: {exc.strerror}") from exc
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{name} must be a regular file")
        if private and info.st_mode & 0o077:
            raise ValueError(f"{name} must not be accessible by group or others (chmod 600)")
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{name} exceeds {max_bytes} bytes")
    return raw


def _read_token(path: Path) -> str:
    raw = _read_file(path, "--token-file", MAX_TOKEN_BYTES, private=True)
    try:
        token = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        token = ""
    if not token or any(ch.isspace() or not ch.isprintable() for ch in token):
        raise ValueError("--token-file must contain exactly one token")
    return token


def fleet_supports(option: str) -> bool:
    """True if this checkout's fleet_runner has ``option``."""
    return option in fleet_runner.build_parser().format_help()


def worker_limit_errors(problem: ProblemSpec) -> list[str]:
    """Validate the Witness request against fleet_runner's VMShape and the /v1/verify schema."""
    errors: list[str] = []
    try:
        VMShape(vcpus=WITNESS_VCPUS, mem_mib=WITNESS_MEM_MIB, work_mib=WORK_MIB)
    except ValueError as exc:
        errors.append(
            f"fleet_runner VMShape rejects the Witness (vcpus={WITNESS_VCPUS}, "
            f"mem_mib={WITNESS_MEM_MIB}, work_mib={WORK_MIB}): {exc}"
        )
    model = cast(type[BaseModel], vars(worker_daemon)["_Verify"])
    request = {
        "repo_url": problem.repo_url,
        "base_sha": problem.base_sha,
        "verify_cmd": shlex.join(problem.verifier.command),
        "timeout_s": problem.verifier.timeout_seconds,
        "vcpus": WITNESS_VCPUS,
        "mem_mib": WITNESS_MEM_MIB,
        "work_mib": WORK_MIB,
    }
    try:
        model.model_validate(request)
    except ValidationError as exc:
        errors += [
            f"worker /v1/verify rejects {'.'.join(map(str, error['loc']))}={error['input']}: "
            f"{error['msg']}"
            for error in exc.errors()
        ]
    return errors


def build_problem(track_name: str) -> ProblemSpec:
    """Build the pinned spec and check the pack, the track digest and the path policy."""
    verify_yukon_commit_golf_pack(PACK_DIR, PACK_DIR / "lock.json")
    track = get_track(track_name)
    lock = load_yukon_commit_golf_lock(PACK_DIR / "lock.json")
    if lock.track_spec_digests.get(track.track_name) != compute_track_spec_digest(track.track_name):
        raise ValueError("track spec differs from lock.json")
    problem = build_yukon_commit_golf_problem(track.track_name)
    siblings = {f"{t.submission_dir}/**" for t in list_tracks() if t != track}
    if (
        problem.allowed_paths != (f"{track.submission_dir}/**",)
        or set(problem.allowed_paths) & set(problem.frozen_paths)
        or not siblings <= set(problem.frozen_paths)
        or problem.baseline_metric != float(track.baseline_product_score)
        or track.baseline_prover_cycles * track.baseline_proof_bytes != track.baseline_product_score
    ):
        raise ValueError("track path policy or baseline is inconsistent")
    return problem


def track_dir(args: argparse.Namespace) -> Path:
    return cast(Path, args.out_dir) / str(args.track)


def build_fleet_argv(args: argparse.Namespace) -> list[str]:
    """Arguments for ``python -m swarmlab.cluster.fleet_runner``."""
    out = track_dir(args)
    argv = ["--problem", str(out / "problem.json"), "--ledger", str(out / "ledger")]
    for option, values in (
        ("--worker", args.worker),
        ("--witness-host", args.witness_host),
        ("--model", args.model),
        ("--price", args.price),
        ("--free-model", args.free_model),
    ):
        for value in cast(list[str], values):
            argv += [option, value]
    if args.router_url:
        argv += ["--llm-url", args.router_url]
    if args.repo_path:
        argv += ["--repo-path", args.repo_path]
    argv += [
        *("--api-key-env", ROUTER_KEY_ENV),
        *("--worker-token-env", WORKER_KEY_ENV),
        *("--episodes", str(args.episodes)),
        *("--concurrency", str(args.concurrency)),
        *("--max-budget-usd", str(args.max_budget_usd)),
        *("--per-run-budget-usd", str(args.per_run_budget_usd)),
        *("--exec-timeout-s", "900"),
        *("--vcpus", "2"),
        *("--mem-mib", "8192"),
        *("--work-mib", str(WORK_MIB)),
        *("--witness-vcpus", str(WITNESS_VCPUS)),
        *("--witness-mem-mib", str(WITNESS_MEM_MIB)),
        *("--board-db", str(out / "board.sqlite3")),
        *("--board-scope", args.board_scope),
        *("--status-path", str(out / "status.json")),
    ]
    # Unset values stay unset so that a harness policy can supply them.
    for option, value in (("--max-turns", args.max_turns), ("--max-tokens", args.max_tokens)):
        if value is not None:
            argv += [option, str(value)]
    if args.niche_archive:
        argv.append("--niche-archive")
    if args.harness_policy is not None and fleet_supports("--harness-policy"):
        argv += ["--harness-policy", str(args.harness_policy)]
    return argv


def _policy_info(path: Path | None) -> dict[str, object] | None:
    if path is None:
        return None
    raw = _read_file(path, "--harness-policy", MAX_POLICY_BYTES)
    try:
        parsed: object = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("--harness-policy is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--harness-policy must contain a JSON object")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "supported_by_fleet_runner": fleet_supports("--harness-policy"),
    }


def _rootfs_info(args: argparse.Namespace) -> tuple[dict[str, object], list[str]]:
    target = cast(Path | None, args.rootfs)
    if target is None:
        return {"checked": False}, ["pass --rootfs so that the guest image can be checked"]
    try:
        report = build_report(target, elan_home=args.elan_home)
    except CHECK_ERRORS as exc:
        return {"checked": False, "error": str(exc)}, [f"--rootfs cannot be checked: {exc}"]
    blockers = [f"rootfs: {item}" for item in cast(list[str], report["remediation"])]
    if report["target_kind"] == "checkout":
        blockers.append("--rootfs is a checkout, but cluster lanes need the guest rootfs")
    return {"checked": True, **report}, blockers


def _kernel_blockers(args: argparse.Namespace) -> list[str]:
    if args.kernel is None or args.kernel_sha256 is None:
        return [
            "pass --kernel and --kernel-sha256: the default worker kernel 6.1.102 has no "
            f"Landlock, and commit.golf needs ABI >= {MIN_LANDLOCK_ABI}"
        ]
    try:
        validate_kernel(args.kernel, args.kernel_sha256)
    except (OSError, ValueError, RuntimeError) as exc:
        return [f"--kernel: {exc}"]
    return []


def witness_worker_argv(args: argparse.Namespace, problem: ProblemSpec) -> list[str]:
    """Options for ``python -m swarmlab.cluster.worker_daemon`` on the Witness host."""
    argv = ["--jailed-verify", "--exclusive-verify", "--stage-mib", str(STAGE_MIB)]
    argv += ["--max-mem-mib", str(WITNESS_MEM_MIB)]
    argv += ["--max-timeout-s", str(math.ceil(problem.verifier.timeout_seconds))]
    for option, value in (
        ("--rootfs", args.rootfs),
        ("--kernel", args.kernel),
        ("--kernel-sha256", args.kernel_sha256),
    ):
        if value is not None:
            argv += [option, str(value)]
    for option, paths in (
        ("--patch-path", problem.allowed_paths),
        ("--frozen-path", problem.frozen_paths),
    ):
        for path in paths:
            argv += [option, path]
    return argv


def build_plan(args: argparse.Namespace) -> dict[str, object]:
    """Validate everything that can be checked offline and list what blocks a launch."""
    for url in cast(list[str], args.worker):
        _check_url(url, "--worker")
    for host in cast(list[str], args.witness_host):
        for name in host.split(","):
            _check_host(name.strip(), "--witness-host")
    if args.router_url:
        _check_url(args.router_url, "--router-url")
    if args.token_file is not None:
        _read_token(args.token_file)
    prices = fleet_runner.parse_price_table(cast(list[str], args.price))
    policy = _policy_info(args.harness_policy)
    track = get_track(args.track)
    problem = build_problem(track.track_name)
    rootfs, blockers = _rootfs_info(args)

    blockers += _kernel_blockers(args)
    blockers += worker_limit_errors(problem)
    if not args.stage_volume_ready:
        blockers.append(
            f"guests get no writable volume at {DEFAULT_STAGE_ROOT}: configure jailed Witness workers "
            "with --stage-mib, then confirm with --stage-volume-ready"
        )
    blockers += _isolation_errors(args.worker, args.witness_host)
    blockers += _budget_errors(args.max_budget_usd, args.per_run_budget_usd)
    if not args.router_url:
        blockers.append("pass --router-url")
    if not args.model:
        blockers.append("pass at least one --model")
    free = set(cast(list[str], args.free_model))
    blockers += [
        f"model {model!r} needs --price MODEL=IN,OUT or --free-model"
        for model in cast(list[str], args.model)
        if model not in prices and model not in free and not model.endswith(":free")
    ]
    if policy is not None and not policy["supported_by_fleet_runner"]:
        blockers.append("this fleet_runner has no --harness-policy option, so it would be ignored")

    return {
        "kind": PLAN_KIND,
        "track": track.model_dump(mode="json"),
        "problem_id": problem.problem_id,
        "problem_spec_sha256": compute_track_spec_digest(track.track_name),
        "base_sha": problem.base_sha,
        "allowed_paths": list(problem.allowed_paths),
        "frozen_paths": list(problem.frozen_paths),
        "direction": problem.verifier.direction.value,
        "baseline_metric": problem.baseline_metric,
        "verifier_command": list(problem.verifier.command),
        "verifier_timeout_seconds": problem.verifier.timeout_seconds,
        "rootfs": rootfs,
        "harness_policy": policy,
        "witness_worker_command": [
            "python3",
            "-m",
            "swarmlab.cluster.worker_daemon",
            *witness_worker_argv(args, problem),
        ],
        "fleet_command": [
            "python3",
            "-m",
            "swarmlab.cluster.fleet_runner",
            *build_fleet_argv(args),
        ],
        "bundle_dir": str(track_dir(args) / "bundles"),
        "external_submission": SUBMISSION_NOTICE,
        "launch_ready": not blockers,
        "blockers": blockers,
    }


def _improvement(track: CommitGolfTrackSpec, receipt: VerificationReceipt) -> dict[str, object]:
    """Exact comparison with the pinned baseline. Raises ValueError on bad metrics."""
    values: dict[str, int] = {}
    for key in ("prover_cycles", "proof_bytes", "binding_security_bits", "hiding_security_bits"):
        raw = receipt.metrics.get(key)
        if raw is None or not raw.is_integer() or raw <= 0:
            raise ValueError(f"receipt has no valid {key}")
        values[key] = int(raw)
    if min(values["binding_security_bits"], values["hiding_security_bits"]) < MIN_SECURITY_BITS:
        raise ValueError(f"receipt security is below {MIN_SECURITY_BITS} bits")
    cycles, size = values["prover_cycles"], values["proof_bytes"]
    if receipt.metric_value != float(cycles * size):
        raise ValueError("receipt score is not prover_cycles * proof_bytes")
    out: dict[str, object] = {
        "prover_cycles": cycles,
        "proof_bytes": size,
        "product_score": cycles * size,
        "product_below_baseline": cycles * size < track.baseline_product_score,
    }
    if track.mode == "pareto":
        out["on_frontier_with_baseline"] = (
            cycles < track.baseline_prover_cycles or size < track.baseline_proof_bytes
        )
    else:
        # Claimed by the upstream API, not replayed here.
        out["product_below_claimed_best"] = cycles * size < track.api_current_best_score
    return out


def _dominated(point: tuple[int, int], others: set[tuple[int, int]]) -> bool:
    return any(o != point and o[0] <= point[0] and o[1] <= point[1] for o in others)


def export_bundles(
    ledger_root: Path, out_dir: Path, track_name: str, *, checkout: Path | None = None
) -> dict[str, object]:
    """Write one bundle per useful verified attempt: candidate.patch, receipt and bundle.json.

    Scalar tracks export patches below the baseline product. Pareto tracks export the
    non-dominated (cycles, bytes) points that the baseline does not dominate either.
    Every eligible PASS receipt of an attempt must name its patch and verifier command, if it
    names any, and agree on the exact metrics. Ineligible receipts are ignored.
    """
    track = get_track(track_name)
    problem = build_problem(track_name)
    store = LedgerStore(ledger_root)
    attempts = {attempt.attempt_id: attempt for attempt in store.list_attempts(problem.problem_id)}
    command = sha256_text(shlex.join(problem.verifier.command))
    skipped: dict[str, str] = {}
    found: dict[str, tuple[Attempt, VerificationReceipt, dict[str, object]]] = {}
    refused: set[str] = set()
    passed: dict[str, list[VerificationReceipt]] = {}
    for receipt in store.list_receipts(problem.problem_id):
        if receipt.verdict is Verdict.PASS:
            passed.setdefault(receipt.attempt_id, []).append(receipt)
        elif receipt.verdict is not Verdict.ERROR:
            refused.add(receipt.attempt_id)
    for attempt_id, receipts in passed.items():
        attempt = attempts.get(attempt_id)
        if attempt is None:
            continue
        if attempt_id in refused:
            skipped[attempt_id] = "another replay rejected this attempt"
            continue
        eligible = [receipt for receipt in receipts if is_eligible_receipt(receipt)]
        if not eligible:
            skipped[attempt_id] = "receipt is not from an accepted Firecracker Witness"
            continue
        # attempt_id is not signed. A proof belongs to the patch and command that it names.
        patch_sha256 = sha256_text(attempt.patch_diff)
        if any(
            r.patch_sha256 not in (None, patch_sha256) or r.command_sha256 not in (None, command)
            for r in eligible
        ):
            skipped[attempt_id] = "receipt is for another patch or verifier command"
            continue
        if {attempt.base_sha, *(r.replayed_from_base_sha for r in eligible)} != {PINNED_BASE_SHA}:
            skipped[attempt_id] = "wrong base commit"
            continue
        measured = {
            (r.metrics.get("prover_cycles"), r.metrics.get("proof_bytes"), r.metric_value)
            for r in eligible
        }
        if len(measured) != 1:
            skipped[attempt_id] = "replicates disagree on prover_cycles, proof_bytes or score"
            continue
        checked = validate_candidate_patch(
            attempt.patch_diff, track_name=track_name, repo_root=checkout
        )
        if not checked.ok:
            skipped[attempt_id] = f"patch policy: {checked.reason}"
            continue
        try:
            # Check every replicate, because security bits may differ between them.
            results = [_improvement(track, receipt) for receipt in eligible]
        except ValueError as exc:
            skipped[attempt_id] = str(exc)
            continue
        key = "on_frontier_with_baseline" if track.mode == "pareto" else "product_below_baseline"
        if not results[0][key]:
            skipped[attempt_id] = "no improvement over the baseline"
            continue
        found[attempt_id] = (attempt, eligible[0], results[0])

    points = {
        name: (cast(int, result["prover_cycles"]), cast(int, result["proof_bytes"]))
        for name, (_, _, result) in found.items()
    }
    exported: list[str] = []
    for name, (attempt, receipt, result) in sorted(found.items()):
        if track.mode == "pareto" and _dominated(points[name], set(points.values())):
            skipped[name] = "dominated by another verified attempt"
            continue
        patch = attempt.patch_diff.encode("utf-8")
        receipt_json = (receipt.model_dump_json(indent=2) + "\n").encode("utf-8")
        bundle = {
            "kind": BUNDLE_KIND,
            "track": track.track_name,
            "mode": track.mode,
            "problem_id": problem.problem_id,
            "problem_spec_sha256": compute_track_spec_digest(track_name),
            "base_sha": PINNED_BASE_SHA,
            "attempt_id": name,
            "receipt_id": receipt.receipt_id,
            "evidence_level": receipt.evidence_level.name,
            "hypothesis": attempt.hypothesis,
            "result": result,
            "files": {
                "candidate.patch": hashlib.sha256(patch).hexdigest(),
                "receipt.json": hashlib.sha256(receipt_json).hexdigest(),
            },
            "external_submission": SUBMISSION_NOTICE,
        }
        target = out_dir / name
        target.mkdir(parents=True, exist_ok=True)
        (target / "candidate.patch").write_bytes(patch)
        (target / "receipt.json").write_bytes(receipt_json)
        # Written last, so a directory with bundle.json is complete.
        (target / "bundle.json").write_text(
            json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        exported.append(str(target))
    return {
        "track": track.track_name,
        "exported": exported,
        "skipped": dict(sorted(skipped.items())),
        "external_submission": SUBMISSION_NOTICE,
    }


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SwarmLab lanes on a yukon-commit-golf track. Never submits externally.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--track", choices=[t.track_name for t in list_tracks()], default=DEFAULT_TRACK
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run-plan", action="store_true", help="Print the plan. No network, no writes."
    )
    mode.add_argument(
        "--export-only",
        action="store_true",
        help="Export bundles from an existing ledger. No Witness keys are pinned here, so a signed "
        "high evidence level shows that the proof is intact, not who signed it.",
    )
    parser.add_argument("--episodes", type=_positive, default=6)
    parser.add_argument("--concurrency", type=_positive, default=2)
    parser.add_argument("--model", action="append", default=[], help="Repeat to rotate models.")
    parser.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT")
    parser.add_argument("--free-model", action="append", default=[])
    parser.add_argument("--router-url", help="OpenAI-compatible base URL")
    parser.add_argument("--token-file", type=Path, help=f"Router token (or set {ROUTER_KEY_ENV})")
    parser.add_argument(
        "--worker", action="append", default=[], help="Worker URL, local or cluster. Repeatable."
    )
    parser.add_argument("--witness-host", action="append", default=[])
    parser.add_argument("--repo-path", help="Worker-side mirror of the upstream repository")
    parser.add_argument("--harness-policy", type=Path, help="HarnessPolicy JSON file")
    parser.add_argument(
        "--board-scope", choices=fleet_runner.BOARD_SCOPE_CHOICES, default="shared_artifacts"
    )
    parser.add_argument("--niche-archive", action="store_true")
    parser.add_argument("--max-turns", type=_positive)
    parser.add_argument("--max-tokens", type=_positive)
    parser.add_argument("--max-budget-usd", type=float, default=5.0)
    parser.add_argument("--per-run-budget-usd", type=float, default=1.0)
    parser.add_argument("--rootfs", type=Path, help="Guest rootfs image or mounted directory")
    parser.add_argument("--kernel", type=Path, help="Guest kernel (vmlinux) of the Witness worker")
    parser.add_argument("--kernel-sha256", help="Required digest of --kernel")
    parser.add_argument("--elan-home", type=Path, help="Only used if --rootfs is a checkout")
    parser.add_argument(
        "--stage-volume-ready",
        action="store_true",
        help=f"State that guests mount a writable volume at {DEFAULT_STAGE_ROOT}.",
    )
    parser.add_argument(
        "--checkout", type=Path, help="Pinned checkout, to scan whole Lean files on export"
    )
    parser.add_argument("--out-dir", type=Path, default=Path(".runs/commit-golf"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = track_dir(args)
    try:
        if not args.export_only:
            plan = build_plan(args)
            if args.dry_run_plan:
                print(json.dumps(plan, indent=2, sort_keys=True))
                return 0
            if not plan["launch_ready"]:
                for blocker in cast(list[str], plan["blockers"]):
                    sys.stderr.write(f"blocked: {blocker}\n")
                return 1
            for name in REMOVED_ENV:
                os.environ.pop(name, None)
            if args.token_file is not None:
                os.environ[ROUTER_KEY_ENV] = _read_token(args.token_file)
            out.mkdir(parents=True, exist_ok=True)
            (out / "problem.json").write_text(
                build_problem(args.track).model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            code = fleet_runner.main(build_fleet_argv(args))
            if code:
                return code
        elif not (out / "ledger").is_dir():
            raise ValueError(f"no ledger at {out / 'ledger'}")
        result = export_bundles(out / "ledger", out / "bundles", args.track, checkout=args.checkout)
    except (ValueError, OSError, YukonCommitGolfError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
