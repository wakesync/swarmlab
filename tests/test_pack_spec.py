"""Tests for DeclarativePackSpec and cross-pack round-trip compatibility."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from swarmlab.adapters.asr_turn_taking_pack import build_asr_turn_taking_problem
from swarmlab.adapters.flashprove2 import FP2_PACKS, build_fp2_problem
from swarmlab.adapters.yukon_commit_golf import build_yukon_commit_golf_problem
from swarmlab.contracts import (
    PACK_SPEC_KIND,
    DeclarativePackSpec,
    MetricDirection,
    PackIsolationSpec,
    PackRepoPin,
    PackSpecError,
    PackVerifySpec,
    ProblemSpec,
    VerifierSpec,
    load_pack_spec,
    parse_pack_spec,
)
from swarmlab.contracts.fp2 import (
    FP2_COMMON_FLOAT_KEYS,
    FP2_COMMON_INT_KEYS,
    FP2_FAST,
    FP2_FAST_FLOAT_KEYS,
    FP2_FAST_INT_KEYS,
)
from swarmlab.sandbox.patch_guard import inspect_unified_diff


def _sample_spec_dict() -> dict[str, Any]:
    return {
        "kind": PACK_SPEC_KIND,
        "problem_id": "video-eval-v1",
        "title": "Video quality eval pack",
        "description": "Maximize temporal consistency score on frozen eval fixtures.",
        "repo_pin": {
            "repo_url": "https://github.com/example/video-eval",
            "base_sha": "a" * 40,
            "allowed_paths": ["pipeline/scheduler.py", "pipeline/filters/**"],
            "frozen_paths": ["eval/**", "scripts/**"],
        },
        "verify": {
            "command": ["python3", "-B", "eval/verify.py", "--json"],
            "timeout_seconds": 600,
            "metric_key": "temporal_score",
            "direction": "maximize",
            "parse_mode": "json_stdout",
            "required_schema_keys": ["schema_version", "frames_checked", "temporal_score"],
        },
        "isolation": {
            "per_rep_tmp": True,
            "network_mode": "none",
            "vcpus": 4,
            "mem_mib": 8192,
            "work_mib": 1024,
        },
        "baseline_metric": 0.75,
        "tags": ["video-eval", "phase2"],
    }


def test_declarative_pack_spec_round_trip_and_deterministic_digest(tmp_path: Path) -> None:
    payload = _sample_spec_dict()
    spec_path = tmp_path / "pack_spec.json"
    spec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    loaded = load_pack_spec(spec_path)
    assert loaded.kind == PACK_SPEC_KIND
    assert loaded.problem_id == "video-eval-v1"
    assert loaded.repo_pin.base_sha == "a" * 40
    assert loaded.verify.direction is MetricDirection.MAXIMIZE
    assert loaded.isolation.per_rep_tmp is True
    assert loaded.isolation.network_mode == "none"
    assert loaded.isolation.vcpus == 4
    assert loaded.isolation.mem_mib == 8192
    assert loaded.isolation.work_mib == 1024

    # Re-ordered JSON keys produce the exact same content digest.
    reordered = {key: payload[key] for key in reversed(list(payload.keys()))}
    reordered_spec = parse_pack_spec(json.dumps(reordered))
    assert reordered_spec == loaded
    assert reordered_spec.spec_sha256() == loaded.spec_sha256()
    assert len(loaded.spec_sha256()) == 64

    # Mutating any semantic field changes spec_sha256.
    changed = loaded.model_copy(
        update={"isolation": loaded.isolation.model_copy(update={"vcpus": 2})}
    )
    assert changed.spec_sha256() != loaded.spec_sha256()

    # Conversion to ProblemSpec preserves all execution boundaries.
    problem = loaded.to_problem_spec()
    assert isinstance(problem, ProblemSpec)
    assert problem.problem_id == loaded.problem_id
    assert problem.base_sha == loaded.repo_pin.base_sha
    assert problem.allowed_paths == loaded.repo_pin.allowed_paths
    assert problem.frozen_paths == loaded.repo_pin.frozen_paths
    assert problem.verifier.command == loaded.verify.command
    assert problem.verifier.timeout_seconds == loaded.verify.timeout_seconds
    assert problem.verifier.metric_key == loaded.verify.metric_key
    assert problem.verifier.direction is MetricDirection.MAXIMIZE
    assert problem.baseline_metric == 0.75
    assert problem.tags == ("video-eval", "phase2")


def test_minimal_spec_defaults_and_immutability() -> None:
    spec = DeclarativePackSpec(
        problem_id="seti-signal-search",
        repo_pin=PackRepoPin(
            repo_url="https://github.com/example/seti-search",
            base_sha="0123456789abcdef0123456789abcdef01234567",
            allowed_paths=("detector/**",),
        ),
        verify=PackVerifySpec(
            command=("python3", "-B", "verify.py"),
            metric_key="snr_db",
            direction=MetricDirection.MAXIMIZE,
        ),
    )
    assert spec.kind == "swarmlab.pack_spec.v1"
    assert spec.isolation.per_rep_tmp is True
    assert spec.isolation.network_mode == "none"
    assert spec.isolation.vcpus == 2
    assert spec.isolation.mem_mib == 2048
    assert spec.isolation.work_mib == 512

    problem = spec.to_problem_spec()
    assert problem.title == "seti-signal-search"
    assert "maximize snr_db" in problem.description

    with pytest.raises(ValidationError):
        cast(Any, spec).problem_id = "other"


def test_output_payload_schema_validation() -> None:
    verify = PackVerifySpec(
        command=("python3", "-B", "verify.py"),
        metric_key="verify_j1_wall_s",
        direction=MetricDirection.MINIMIZE,
        required_schema_keys=("fp2_schema", "altered_rejected"),
    )
    assert verify.effective_required_keys() == (
        "fp2_schema",
        "altered_rejected",
        "verify_j1_wall_s",
    )
    metric = verify.validate_output_payload(
        {"fp2_schema": 1, "altered_rejected": 9, "verify_j1_wall_s": 0.42}
    )
    assert metric == 0.42

    with pytest.raises(PackSpecError, match="missing required keys"):
        verify.validate_output_payload({"fp2_schema": 1, "verify_j1_wall_s": 0.42})

    with pytest.raises(PackSpecError, match="must be a finite number"):
        verify.validate_output_payload(
            {"fp2_schema": 1, "altered_rejected": 9, "verify_j1_wall_s": True}
        )

    with pytest.raises(PackSpecError, match="must be finite"):
        verify.validate_output_payload(
            {"fp2_schema": 1, "altered_rejected": 9, "verify_j1_wall_s": float("inf")}
        )


def test_fail_closed_validation_rejects_bad_inputs() -> None:
    # Extra top-level field rejected.
    extra = _sample_spec_dict()
    extra["unexpected"] = True
    with pytest.raises(PackSpecError, match="invalid declarative pack spec"):
        parse_pack_spec(extra)

    # Missing or wrong kind rejected fail-closed.
    missing_kind = _sample_spec_dict()
    del missing_kind["kind"]
    with pytest.raises(PackSpecError, match="kind"):
        parse_pack_spec(missing_kind)

    wrong_kind = _sample_spec_dict()
    wrong_kind["kind"] = "swarmlab.pack_spec.v99"
    with pytest.raises(PackSpecError, match="kind"):
        parse_pack_spec(wrong_kind)

    # Duplicate JSON keys rejected.
    raw_dup = '{"kind": "swarmlab.pack_spec.v1", "kind": "swarmlab.pack_spec.v1"}'
    with pytest.raises(PackSpecError, match="duplicate JSON key"):
        parse_pack_spec(raw_dup)

    # Non-finite JSON constants rejected.
    raw_nan = json.dumps(_sample_spec_dict()).replace("0.75", "NaN")
    with pytest.raises(PackSpecError, match="non-finite"):
        parse_pack_spec(raw_nan)

    # Unsafe path globs rejected.
    for bad_glob in ("/etc/passwd", "../escape.py", "src//a.py", ".git/config", "a\\b.py"):
        bad = _sample_spec_dict()
        bad["repo_pin"]["allowed_paths"] = [bad_glob]
        with pytest.raises(PackSpecError):
            parse_pack_spec(bad)

    # Exact overlap between allowed_paths and frozen_paths rejected.
    overlap = _sample_spec_dict()
    overlap["repo_pin"]["frozen_paths"] = ["pipeline/scheduler.py"]
    with pytest.raises(PackSpecError, match="both allowed and frozen"):
        parse_pack_spec(overlap)

    # Non-hex or short base_sha rejected.
    bad_sha = _sample_spec_dict()
    bad_sha["repo_pin"]["base_sha"] = "not-a-hex-sha"
    with pytest.raises(PackSpecError):
        parse_pack_spec(bad_sha)

    # Bare string for command or allowed_paths rejected (never split into characters).
    bad_cmd = _sample_spec_dict()
    bad_cmd["verify"]["command"] = "python3 verify.py"
    with pytest.raises(PackSpecError):
        parse_pack_spec(bad_cmd)

    # Bool coerced as int or int coerced as bool in strict fields rejected.
    bad_vcpus = _sample_spec_dict()
    bad_vcpus["isolation"]["vcpus"] = True
    with pytest.raises(PackSpecError):
        parse_pack_spec(bad_vcpus)

    bad_per_rep = _sample_spec_dict()
    bad_per_rep["isolation"]["per_rep_tmp"] = 1
    with pytest.raises(PackSpecError):
        parse_pack_spec(bad_per_rep)

    # Nested extra field rejected (extra="forbid" on every sub-model).
    nested_extra = _sample_spec_dict()
    nested_extra["isolation"]["gpu_count"] = 1
    with pytest.raises(PackSpecError):
        parse_pack_spec(nested_extra)

    # Signed zero canonicalizes identically in spec_sha256.
    neg_zero = _sample_spec_dict()
    neg_zero["baseline_metric"] = -0.0
    pos_zero = _sample_spec_dict()
    pos_zero["baseline_metric"] = 0.0
    assert parse_pack_spec(neg_zero).spec_sha256() == parse_pack_spec(pos_zero).spec_sha256()

    # Open/unknown network_mode rejected.
    bad_net = _sample_spec_dict()
    bad_net["isolation"]["network_mode"] = "host"
    with pytest.raises(PackSpecError):
        parse_pack_spec(bad_net)

    # required_schema_keys rejected with exit_code parse_mode.
    bad_parse = _sample_spec_dict()
    bad_parse["verify"]["parse_mode"] = "exit_code"
    with pytest.raises(PackSpecError, match="required_schema_keys"):
        parse_pack_spec(bad_parse)

    # Bounds on isolation resources enforced.
    for field_name, bad_value in (("vcpus", 0), ("vcpus", 9), ("mem_mib", 64), ("work_mib", 8192)):
        bad_iso = _sample_spec_dict()
        bad_iso["isolation"][field_name] = bad_value
        with pytest.raises(PackSpecError):
            parse_pack_spec(bad_iso)


def test_load_pack_spec_rejects_symlinks_oversize_and_missing(tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    real.write_text(json.dumps(_sample_spec_dict()), encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)

    with pytest.raises(PackSpecError, match="symlink"):
        load_pack_spec(link)

    with pytest.raises(PackSpecError, match="does not exist"):
        load_pack_spec(tmp_path / "absent.json")

    with pytest.raises(PackSpecError, match="exceeds"):
        load_pack_spec(real, max_bytes=32)

    fifo = tmp_path / "spec.fifo"
    os.mkfifo(fifo)
    with pytest.raises(PackSpecError, match="regular file"):
        load_pack_spec(fifo)


def test_existing_fp2_golf_and_asr_packs_round_trip_cleanly(tmp_path: Path) -> None:
    fp2_fast_keys = tuple(
        sorted(
            FP2_COMMON_INT_KEYS | FP2_COMMON_FLOAT_KEYS | FP2_FAST_INT_KEYS | FP2_FAST_FLOAT_KEYS
        )
    )
    cases: list[tuple[ProblemSpec, tuple[str, ...], PackIsolationSpec]] = [
        (
            build_fp2_problem(FP2_FAST),
            fp2_fast_keys,
            PackIsolationSpec(
                per_rep_tmp=True, network_mode="none", vcpus=1, mem_mib=4096, work_mib=1024
            ),
        ),
        *(
            (
                build_fp2_problem(pack_id),
                (),
                PackIsolationSpec(
                    per_rep_tmp=True, network_mode="none", vcpus=2, mem_mib=4096, work_mib=1024
                ),
            )
            for pack_id in sorted(FP2_PACKS)
            if pack_id != FP2_FAST
        ),
        (
            build_yukon_commit_golf_problem(),
            ("product_score", "prover_cycles", "proof_bytes"),
            PackIsolationSpec(
                per_rep_tmp=True, network_mode="none", vcpus=2, mem_mib=24576, work_mib=4096
            ),
        ),
        (
            build_asr_turn_taking_problem(include_baseline_metric=False),
            ("turn_taking_loss", "fir", "mtr"),
            PackIsolationSpec(
                per_rep_tmp=True, network_mode="none", vcpus=2, mem_mib=2048, work_mib=512
            ),
        ),
    ]

    for problem, schema_keys, isolation in cases:
        declarative = DeclarativePackSpec.from_problem_spec(
            problem,
            required_schema_keys=schema_keys,
            isolation=isolation,
        )
        disk_path = tmp_path / f"{problem.problem_id}.pack.json"
        disk_path.write_text(declarative.model_dump_json(indent=2), encoding="utf-8")
        reloaded = load_pack_spec(disk_path)

        assert reloaded == declarative
        assert reloaded.spec_sha256() == declarative.spec_sha256()
        assert reloaded.to_problem_spec() == problem

        # PatchGuard accepts the converted allowed/frozen globs without syntax errors.
        sample_target = problem.allowed_paths[0].replace("**", "sample.txt").replace("*", "x")
        diff = f"--- a/{sample_target}\n+++ b/{sample_target}\n@@ -1 +1 @@\n-old\n+new\n"
        guard = inspect_unified_diff(diff, problem.allowed_paths, problem.frozen_paths)
        assert guard.ok, f"PatchGuard rejected round-tripped {problem.problem_id}: {guard.reason}"


def test_huge_integer_overflow_raises_pack_spec_error_not_overflow_error() -> None:
    for huge in (10**400, -(10**400)):
        payload = _sample_spec_dict()
        payload["baseline_metric"] = huge
        with pytest.raises(PackSpecError, match="overflows finite float range"):
            parse_pack_spec(payload)

        raw_json = json.dumps(_sample_spec_dict()).replace("0.75", str(huge))
        with pytest.raises(PackSpecError, match="overflows finite float range"):
            parse_pack_spec(raw_json)

    verify = PackVerifySpec(
        command=("python3", "-B", "verify.py"),
        metric_key="score",
        direction=MetricDirection.MAXIMIZE,
    )
    for huge in (10**400, -(10**400)):
        with pytest.raises(PackSpecError, match="overflows finite float range"):
            verify.validate_output_payload({"score": huge})


def test_pack_to_problem_spec_lossy_projection_and_from_problem_spec_errors() -> None:
    # Pack -> ProblemSpec -> Pack is explicitly lossy on isolation, required_schema_keys,
    # and None title/description defaults, while preserving the shared execution contract.
    pack = DeclarativePackSpec(
        problem_id="lossy-projection-test",
        title=None,
        description=None,
        repo_pin=PackRepoPin(
            repo_url="https://github.com/example/lossy",
            base_sha="b" * 40,
            allowed_paths=("src/**",),
            frozen_paths=("eval/**",),
        ),
        verify=PackVerifySpec(
            command=("python3", "-B", "eval/run.py"),
            timeout_seconds=120,
            metric_key="loss",
            direction=MetricDirection.MINIMIZE,
            required_schema_keys=("schema_v", "loss"),
        ),
        isolation=PackIsolationSpec(
            per_rep_tmp=False,
            network_mode="allowlist",
            vcpus=4,
            mem_mib=8192,
            work_mib=2048,
        ),
        baseline_metric=1.25,
        tags=("projection",),
    )

    projected = pack.to_problem_spec()
    assert projected.title == "lossy-projection-test"
    assert projected.description == "minimize loss for lossy-projection-test"

    reimported = DeclarativePackSpec.from_problem_spec(projected)
    # Shared fields project faithfully.
    assert reimported.problem_id == pack.problem_id
    assert reimported.repo_pin == pack.repo_pin
    assert reimported.verify.command == pack.verify.command
    assert reimported.verify.timeout_seconds == pack.verify.timeout_seconds
    assert reimported.verify.metric_key == pack.verify.metric_key
    assert reimported.verify.direction == pack.verify.direction
    assert reimported.verify.parse_mode == pack.verify.parse_mode
    assert reimported.baseline_metric == pack.baseline_metric
    assert reimported.tags == pack.tags
    # Dropped / materialized fields revert to defaults or materialized strings.
    assert reimported.isolation == PackIsolationSpec()
    assert reimported.isolation != pack.isolation
    assert reimported.verify.required_schema_keys == ()
    assert reimported.title == "lossy-projection-test"
    assert reimported.description == "minimize loss for lossy-projection-test"
    # Re-projecting the reimported pack is idempotent on ProblemSpec.
    assert reimported.to_problem_spec() == projected

    # Unsupported ProblemSpec instances fail consistently with PackSpecError (never ValidationError).
    base_verifier = VerifierSpec(
        command=("python3", "-B", "verify.py"),
        metric_key="score",
        direction=MetricDirection.MAXIMIZE,
    )
    invalid_problems = [
        # Empty allowed_paths.
        ProblemSpec(
            problem_id="empty-allowed",
            title="Valid title",
            description="Valid description",
            repo_url="https://github.com/example/repo",
            base_sha="a" * 40,
            allowed_paths=(),
            verifier=base_verifier,
        ),
        # Overlong title (>256 chars).
        ProblemSpec(
            problem_id="long-title",
            title="t" * 300,
            description="Valid description",
            repo_url="https://github.com/example/repo",
            base_sha="a" * 40,
            allowed_paths=("src/**",),
            verifier=base_verifier,
        ),
        # Overlong description (>4096 chars).
        ProblemSpec(
            problem_id="long-desc",
            title="Valid title",
            description="d" * 4200,
            repo_url="https://github.com/example/repo",
            base_sha="a" * 40,
            allowed_paths=("src/**",),
            verifier=base_verifier,
        ),
        # Non-hex base_sha.
        ProblemSpec(
            problem_id="non-hex-sha",
            title="Valid title",
            description="Valid description",
            repo_url="https://github.com/example/repo",
            base_sha="not-a-hex-sha",
            allowed_paths=("src/**",),
            verifier=base_verifier,
        ),
        # Non-finite baseline_metric.
        ProblemSpec(
            problem_id="inf-baseline",
            title="Valid title",
            description="Valid description",
            repo_url="https://github.com/example/repo",
            base_sha="a" * 40,
            allowed_paths=("src/**",),
            verifier=base_verifier,
            baseline_metric=float("inf"),
        ),
        # .git glob pattern.
        ProblemSpec(
            problem_id="git-glob",
            title="Valid title",
            description="Valid description",
            repo_url="https://github.com/example/repo",
            base_sha="a" * 40,
            allowed_paths=(".git*",),
            verifier=base_verifier,
        ),
    ]
    for bad_problem in invalid_problems:
        with pytest.raises(PackSpecError, match="cannot be converted"):
            DeclarativePackSpec.from_problem_spec(bad_problem)


def test_git_glob_patterns_rejected_while_safe_globs_allowed() -> None:
    rejected_globs = (
        ".git",
        ".git/config",
        ".GIT/hooks",
        ".git*",
        ".git*/config",
        ".gi?",
        "[.]git",
        ".g[i]t",
        ".*",
        "src/.git*",
        "src/.gi?",
        "src/[.]git",
        "*",
        "**",
    )
    for bad_glob in rejected_globs:
        for field_name in ("allowed_paths", "frozen_paths"):
            payload = _sample_spec_dict()
            payload["repo_pin"][field_name] = [bad_glob]
            with pytest.raises(PackSpecError, match=r"\.git path glob rejected"):
                parse_pack_spec(payload)

    # Legitimate directory wildcards and non-.git dotfiles remain accepted.
    safe_payload = _sample_spec_dict()
    safe_payload["repo_pin"]["allowed_paths"] = [
        "src/**",
        "*/lakefile.lean",
        ".gitignore",
    ]
    safe_payload["repo_pin"]["frozen_paths"] = [
        "eval/**",
        ".github/workflows/ci.yml",
    ]
    parsed = parse_pack_spec(safe_payload)
    assert parsed.repo_pin.allowed_paths == ("src/**", "*/lakefile.lean", ".gitignore")
    assert parsed.repo_pin.frozen_paths == ("eval/**", ".github/workflows/ci.yml")
