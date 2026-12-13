"""Tests for the FlashProve Layer 2 adapter.

Covers strict schema v1 parsing, honest baseline import, the frozen problem lock,
and an offline Witness replay over a tiny synthetic repository that mimics the
``flashprove-cpu-verifier`` layout.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from pydantic import ValidationError

from swarmlab.adapters import flashprove as fp
from swarmlab.adapters._flashprove_verifier import MAX_STDOUT, parse_verifier_stdout
from swarmlab.adapters.flashprove import (
    FlashProveAdapterError,
    FlashProveBaseline,
    ImportedEvidence,
    build_flashprove_cpu_verifier_problem,
    compute_problem_lock_digest,
    extract_cpu_verifier_baseline,
    parse_flashprove_results_yaml,
    render_problem_lock,
    verify_problem_lock,
)
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    Verdict,
)
from swarmlab.sandbox import LocalProcessBackend, verify_attempt

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "flashprove_results_sample.yaml"
LOCK = ROOT / "problems" / "flashprove" / "lock.json"
BASE_SHA = "3439e4851b7c89273548dbf6ff5118487808f41d"


def _fixture_data() -> dict[str, Any]:
    data: object = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return cast(dict[str, Any], data)


def _dump(data: dict[str, Any]) -> str:
    return yaml.safe_dump(data, sort_keys=False)


def _first_metric(data: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], data["results"][0]["metrics"][0])


# Parsing


def test_fixture_parses() -> None:
    parsed = parse_flashprove_results_yaml(FIXTURE)
    assert parsed.schema_version == 1
    assert [r.id for r in parsed.results] == [
        "cpu-reproduction",
        "cpu-verifier-baseline",
        "cpu-verifier-inline-limbs",
    ]
    assert parsed.hardware["cpu-epyc-rome-kvm-16"].kind == "cpu"
    repro = parsed.get_result("cpu-reproduction")
    values = {m.name: (m.value, m.total) for m in repro.metrics}
    assert values["verify_exact_match_wall"] == (1.572, None)
    assert values["verify_clipped_gap_wall"] == (1.571, None)
    assert values["exact_match_altered_sets_rejected"] == (10, 10)
    assert values["clipped_gap_altered_sets_rejected"] == (10, 10)
    baseline = parsed.get_result("cpu-verifier-baseline")
    assert baseline.status == "negative"
    assert {m.name: m.value for m in baseline.metrics} == {
        "verify_wall_upstream": 2.67,
        "verify_wall_fork": 2.68,
    }
    limbs = parsed.get_result("cpu-verifier-inline-limbs")
    lv = {m.name: m for m in limbs.metrics}
    assert limbs.pr == 27
    assert (lv["verify_wall_stock_j1"].value, lv["verify_wall_stock_j1"].n) == (2.61, 12)
    assert (lv["verify_wall_candidate_j1"].value, lv["verify_wall_candidate_j1"].n) == (2.145, 12)
    assert lv["verify_wall_stock_j1_confirm"].value == 2.7
    assert lv["verify_wall_candidate_j1_confirm"].value == 2.215
    assert (lv["differential_cases_identical"].value, lv["differential_cases_identical"].total) == (
        9,
        9,
    )
    assert lv["verify_wall_candidate_j1"].date == "2026-11-03"


def test_parse_accepts_text_and_path_identically() -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    assert parse_flashprove_results_yaml(text) == parse_flashprove_results_yaml(FIXTURE)


def test_parse_accepts_spread_resolution_and_sha256_commit() -> None:
    data = _fixture_data()
    metric = _first_metric(data)
    metric["spread"] = {"resolution": 1}
    metric["commit"] = "ab" * 32
    parsed = parse_flashprove_results_yaml(_dump(data))
    first = parsed.results[0].metrics[0]
    assert first.spread is not None and first.spread.resolution == 1
    assert len(first.commit) == 64


def _assert_rejected(data: dict[str, Any] | str) -> None:
    text = data if isinstance(data, str) else _dump(data)
    with pytest.raises(FlashProveAdapterError):
        parse_flashprove_results_yaml(text)


@pytest.mark.parametrize("version", [2, 0, "1", True, 1.0, None])
def test_rejects_wrong_schema_version(version: object) -> None:
    data = _fixture_data()
    data["schema_version"] = version
    _assert_rejected(data)


def test_rejects_missing_schema_version() -> None:
    data = _fixture_data()
    del data["schema_version"]
    _assert_rejected(data)


@pytest.mark.parametrize("text", ["[]", "- 1\n- 2\n", "just a string", "42", "", "{"])
def test_rejects_non_mapping_or_invalid_yaml(text: str) -> None:
    _assert_rejected(text)


def test_rejects_unknown_hardware_key() -> None:
    data = _fixture_data()
    _first_metric(data)["hardware"] = "cpu-undeclared-box"
    _assert_rejected(data)


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf", "true", "false", "'2.1'"])
def test_rejects_non_finite_and_bool_values(value: str) -> None:
    text = FIXTURE.read_text(encoding="utf-8").replace("value: 1.572", f"value: {value}", 1)
    assert f"value: {value}" in text
    _assert_rejected(text)


@pytest.mark.parametrize(
    ("field", "value"),
    [("n", True), ("n", 0), ("n", -1), ("n", 1.5), ("total", True), ("total", 2.5)],
)
def test_rejects_bad_counts(field: str, value: object) -> None:
    data = _fixture_data()
    _first_metric(data)[field] = value
    _assert_rejected(data)


@pytest.mark.parametrize(
    "spread", [{"sd": float("nan")}, {"sd": True}, {}, {"resolution": 1, "sd": 0}]
)
def test_rejects_bad_spread(spread: dict[str, object]) -> None:
    data = _fixture_data()
    _first_metric(data)["spread"] = spread
    _assert_rejected(data)


@pytest.mark.parametrize(
    "commit",
    [
        "29907e5",
        "29907e5f",
        "29907E5FBE648B9EC246CEBF9D757511A751FCA2",
        "29907e5fbe648b9ec246cebf9d757511a751fca2a",
        "g" * 40,
    ],
)
def test_rejects_short_or_invalid_commit(commit: str) -> None:
    data = _fixture_data()
    _first_metric(data)["commit"] = commit
    _assert_rejected(data)


@pytest.mark.parametrize("date", ["2026-13-01", "11/03/2026", "2026-11-3", "2026-11-03T00:00:00"])
def test_rejects_bad_date(date: str) -> None:
    data = _fixture_data()
    _first_metric(data)["date"] = date
    _assert_rejected(data)


def test_accepts_unquoted_yaml_date() -> None:
    text = FIXTURE.read_text(encoding="utf-8").replace("date: '2026-11-03'", "date: 2026-11-03")
    parsed = parse_flashprove_results_yaml(text)
    assert parsed.results[0].metrics[0].date == "2026-11-03"


def test_rejects_duplicate_result_ids() -> None:
    data = _fixture_data()
    data["results"].append(data["results"][0])
    _assert_rejected(data)


def test_rejects_duplicate_metric_names() -> None:
    data = _fixture_data()
    metrics = data["results"][2]["metrics"]
    metrics.append(dict(metrics[1]))
    _assert_rejected(data)


def test_rejects_duplicate_yaml_keys() -> None:
    text = FIXTURE.read_text(encoding="utf-8").replace(
        "schema_version: 1\n", "schema_version: 1\nschema_version: 1\n", 1
    )
    _assert_rejected(text)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stat", "p99"),
        ("unit", "ms"),
        ("surprise", "extra field"),
    ],
)
def test_rejects_unknown_metric_enum_or_field(field: str, value: object) -> None:
    data = _fixture_data()
    _first_metric(data)[field] = value
    _assert_rejected(data)


def test_rejects_commit_message_source_without_note() -> None:
    data = _fixture_data()
    metric = _first_metric(data)
    metric["source"] = "commit-message"
    metric.pop("note", None)
    _assert_rejected(data)


@pytest.mark.parametrize(
    ("updates", "drop"),
    [
        ({"replication": "replicated"}, ()),
        ({"replication": "n/a"}, ()),
        ({"status": "unknown"}, ()),
        ({"pr": True}, ()),
        ({"pr": "27"}, ()),
        ({"evidence": []}, ()),
        ({}, ("summary",)),
    ],
)
def test_rejects_bad_result_entries(updates: dict[str, object], drop: tuple[str, ...]) -> None:
    data = _fixture_data()
    entry = data["results"][2]
    entry.update(updates)
    for key in drop:
        del entry[key]
    _assert_rejected(data)


def test_rejects_unknown_top_level_key_and_bad_hardware_kind() -> None:
    data = _fixture_data()
    data["extra"] = 1
    _assert_rejected(data)
    data = _fixture_data()
    data["hardware"]["cpu-epyc-rome-kvm-16"]["kind"] = "tpu"
    _assert_rejected(data)


def test_parse_missing_file_is_typed_error(tmp_path: Path) -> None:
    with pytest.raises(FlashProveAdapterError):
        parse_flashprove_results_yaml(tmp_path / "absent.yaml")


def test_parse_rejects_oversized_document() -> None:
    _assert_rejected("x: " + "a" * (fp.MAX_RESULTS_BYTES + 1))


def test_parsed_models_are_frozen() -> None:
    parsed = parse_flashprove_results_yaml(FIXTURE)
    with pytest.raises(ValueError):
        parsed.results[0].metrics[0].__setattr__("value", 0.1)


# Baseline import


def test_default_baseline_is_claimed_only() -> None:
    baseline = extract_cpu_verifier_baseline(parse_flashprove_results_yaml(FIXTURE))
    assert baseline.result_id == "cpu-verifier-inline-limbs"
    assert baseline.metric_name == "verify_wall_candidate_j1"
    assert (baseline.value, baseline.unit, baseline.stat, baseline.n) == (2.145, "s", "median", 12)
    assert baseline.hardware == "cpu-epyc-rome-kvm-16"
    assert baseline.commit == "29907e5fbe648b9ec246cebf9d757511a751fca2"
    assert baseline.source == "research/performance/real/results/single/results.json"
    assert (baseline.status, baseline.replication) == ("measured", "unreplicated")
    assert baseline.evidence_level is ImportedEvidence.CLAIMED_ONLY
    assert baseline.contract_evidence_level < EvidenceLevel.VERIFIED_ORACLE
    assert baseline.imported is True and baseline.witness_verified is False


def test_replicated_baseline_is_measured_replay_at_most() -> None:
    baseline = extract_cpu_verifier_baseline(
        parse_flashprove_results_yaml(FIXTURE), "cpu-reproduction", "verify_exact_match_wall"
    )
    assert baseline.value == 1.572
    assert baseline.evidence_level is ImportedEvidence.MEASURED_REPLAY
    assert baseline.contract_evidence_level is EvidenceLevel.REPLICATED


def test_commit_message_source_is_claimed_only_even_when_replicated() -> None:
    data = _fixture_data()
    metric = _first_metric(data)
    metric["source"] = "commit-message"
    metric["note"] = "reviewer run"
    baseline = extract_cpu_verifier_baseline(
        parse_flashprove_results_yaml(_dump(data)), "cpu-reproduction", "verify_exact_match_wall"
    )
    assert baseline.evidence_level is ImportedEvidence.CLAIMED_ONLY


def test_negative_baseline_imports_honestly() -> None:
    baseline = extract_cpu_verifier_baseline(
        parse_flashprove_results_yaml(FIXTURE), "cpu-verifier-baseline", "verify_wall_fork"
    )
    assert (baseline.value, baseline.status) == (2.68, "negative")
    assert baseline.evidence_level is ImportedEvidence.CLAIMED_ONLY


@pytest.mark.parametrize(
    ("result_id", "metric_name"),
    [
        ("missing-result", "verify_wall_candidate_j1"),
        ("cpu-verifier-inline-limbs", "missing_metric"),
        ("cpu-verifier-inline-limbs", "differential_cases_identical"),
        ("cpu-reproduction", "exact_match_altered_sets_rejected"),
    ],
)
def test_baseline_rejects_unknown_or_non_timing_metrics(result_id: str, metric_name: str) -> None:
    with pytest.raises(FlashProveAdapterError):
        extract_cpu_verifier_baseline(
            parse_flashprove_results_yaml(FIXTURE), result_id, metric_name
        )


def test_baseline_rejects_gpu_and_in_progress() -> None:
    data = _fixture_data()
    for metric in data["results"][2]["metrics"]:
        metric["hardware"] = "gpu-h100-rental-a"
    with pytest.raises(FlashProveAdapterError):
        extract_cpu_verifier_baseline(parse_flashprove_results_yaml(_dump(data)))
    data = _fixture_data()
    data["results"][2]["status"] = "in progress"
    with pytest.raises(FlashProveAdapterError):
        extract_cpu_verifier_baseline(parse_flashprove_results_yaml(_dump(data)))


def test_baseline_model_refuses_verified_oracle_and_upgrades() -> None:
    good = extract_cpu_verifier_baseline(parse_flashprove_results_yaml(FIXTURE))
    fields = good.model_dump()
    for update in (
        {"contract_evidence_level": EvidenceLevel.VERIFIED_ORACLE},
        {"evidence_level": ImportedEvidence.MEASURED_REPLAY},
        {
            "evidence_level": ImportedEvidence.MEASURED_REPLAY,
            "contract_evidence_level": EvidenceLevel.REPLICATED,
        },
        {"witness_verified": True},
        {"imported": False},
        {"value": float("inf")},
    ):
        with pytest.raises(ValueError):
            FlashProveBaseline.model_validate({**fields, **update})


def test_adapter_never_builds_receipts() -> None:
    source = (ROOT / "src" / "swarmlab" / "adapters" / "flashprove.py").read_text(encoding="utf-8")
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    # VERIFIED_ORACLE appears only as the ceiling check that rejects it.
    assert not names & {"VerificationReceipt", "security_acceptance", "compute_receipt_id"}


# Problem spec and lock


def _problem(**overrides: Any) -> ProblemSpec:
    return build_flashprove_cpu_verifier_problem(BASE_SHA, **overrides)


def test_default_problem_spec_shape() -> None:
    problem = _problem()
    assert problem.problem_id == "flashprove-cpu-verifier"
    assert problem.repo_url == "https://github.com/wakesync/flashprove"
    assert problem.allowed_paths == ("verifier/**", "prover/**")
    for frozen in (
        "tests/**",
        "research/**",
        "scripts/**",
        "run_suite.py",
        "run_suite_test.py",
        "examples/**",
        "scales/**",
        "problems/**",
    ):
        assert frozen in problem.frozen_paths
    assert problem.baseline_metric == 2.145
    verifier = problem.verifier
    assert verifier.direction is MetricDirection.MINIMIZE
    assert (verifier.metric_key, verifier.parse_mode) == ("verify_wall_s", "json_stdout")
    assert verifier.command == fp.DEFAULT_VERIFIER_COMMAND
    assert verifier.command[-3:] == ("python3", "-B", "scripts/verify_cpu_hotpath.py")
    assert verifier.timeout_seconds == fp.DEFAULT_TIMEOUT_SECONDS == 1200
    assert verifier.timeout_seconds >= fp.UPSTREAM_TOTAL_TIMEOUT_SECONDS + 120


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_verify.py",
        "research/results.yaml",
        "scripts/verify_cpu_hotpath.py",
        "run_suite.py",
        "run_suite_test.py",
        "examples/accepted-proof/example.proof",
        "scales/small/config.txt",
        "problems/flashprove/lock.json",
        "verifier/build.sh",
        "verifier/tests/known_answers/kit.txt",
        "prover/examples/target_small_f2/KL.bin",
        "prover/tests/configurations/pinned/KL.bin",
        "README.md",
    ],
)
def test_problem_boundaries_reject_frozen_paths(path: str) -> None:
    from swarmlab.sandbox import inspect_unified_diff

    problem = _problem()
    diff = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"
    assert not inspect_unified_diff(diff, problem.allowed_paths, problem.frozen_paths).ok


def test_problem_boundaries_allow_verifier_source() -> None:
    from swarmlab.sandbox import inspect_unified_diff

    problem = _problem()
    diff = "--- a/verifier/src/limbs.h\n+++ b/verifier/src/limbs.h\n@@ -1 +1 @@\n-a\n+b\n"
    assert inspect_unified_diff(diff, problem.allowed_paths, problem.frozen_paths).ok


@pytest.mark.parametrize("sha", ["29907e5", "", "G" * 40, "a" * 41])
def test_problem_rejects_short_base_sha(sha: str) -> None:
    with pytest.raises(FlashProveAdapterError):
        build_flashprove_cpu_verifier_problem(sha)


@pytest.mark.parametrize("baseline", [float("nan"), float("inf"), 0.0, -1.0])
def test_problem_rejects_bad_baseline(baseline: float) -> None:
    with pytest.raises(FlashProveAdapterError):
        _problem(baseline_metric=baseline)


def test_problem_rejects_empty_command_and_bad_timeout() -> None:
    with pytest.raises(FlashProveAdapterError):
        _problem(verifier_command=())
    with pytest.raises(FlashProveAdapterError):
        _problem(timeout_seconds=0)


def test_committed_lock_verifies() -> None:
    lock = verify_problem_lock(_problem(), LOCK)
    assert lock.problem_id == "flashprove-cpu-verifier"
    assert lock.spec_sha256 == compute_problem_lock_digest(_problem())
    assert LOCK.read_text(encoding="utf-8") == render_problem_lock(_problem())


def test_lock_ignores_prose_and_base_sha() -> None:
    problem = _problem()
    for update in (
        {"description": "edited prose"},
        {"title": "renamed"},
        {"tags": ()},
        {"base_sha": "f" * 40},
    ):
        verify_problem_lock(problem.model_copy(update=update), LOCK)


def _mutations() -> list[tuple[str, ProblemSpec]]:
    p = _problem()
    v = p.verifier
    return [
        ("command", _problem(verifier_command=("python3", "-B", "scripts/other.py"))),
        ("timeout", _problem(timeout_seconds=121)),
        ("metric_key", p.model_copy(update={"verifier": v.model_copy(update={"metric_key": "x"})})),
        (
            "parse_mode",
            p.model_copy(update={"verifier": v.model_copy(update={"parse_mode": "exit_code"})}),
        ),
        (
            "direction",
            p.model_copy(
                update={"verifier": v.model_copy(update={"direction": MetricDirection.MAXIMIZE})}
            ),
        ),
        ("frozen_drop", p.model_copy(update={"frozen_paths": p.frozen_paths[1:]})),
        ("frozen_add", p.model_copy(update={"frozen_paths": (*p.frozen_paths, "x/**")})),
        ("allowed_widen", p.model_copy(update={"allowed_paths": ("**",)})),
        ("allowed_order", p.model_copy(update={"allowed_paths": p.allowed_paths[::-1]})),
        ("baseline", _problem(baseline_metric=2.0)),
        ("baseline_none", _problem(baseline_metric=None)),
        ("repo_url", _problem(repo_url="https://example.org/fork")),
        ("problem_id", p.model_copy(update={"problem_id": "flashprove-other"})),
    ]


@pytest.mark.parametrize(("label", "problem"), _mutations(), ids=[m[0] for m in _mutations()])
def test_lock_fails_closed_on_mutation(label: str, problem: ProblemSpec) -> None:
    assert label
    with pytest.raises(FlashProveAdapterError):
        verify_problem_lock(problem, LOCK)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json",
        "[]",
        '{"kind": "swarmlab.problem_lock.v1"}',
        '{"kind":"other","problem_id":"flashprove-cpu-verifier","spec_sha256":"' + "0" * 64 + '"}',
    ],
)
def test_lock_fails_closed_on_malformed_file(tmp_path: Path, content: str) -> None:
    path = tmp_path / "lock.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(FlashProveAdapterError):
        verify_problem_lock(_problem(), path)


def test_lock_fails_closed_on_tampered_fields(tmp_path: Path) -> None:
    original = json.loads(LOCK.read_text(encoding="utf-8"))
    for update in (
        {"spec_sha256": "0" * 64},
        {"spec_sha256": original["spec_sha256"].upper()},
        {"pinned_fields": original["pinned_fields"][:-1]},
        {"extra": 1},
    ):
        path = tmp_path / "lock.json"
        path.write_text(json.dumps({**original, **update}), encoding="utf-8")
        with pytest.raises(FlashProveAdapterError):
            verify_problem_lock(_problem(), path)
    dup = LOCK.read_text(encoding="utf-8").replace(
        '"kind"', '"spec_sha256": "' + "0" * 64 + '",\n  "kind"', 1
    )
    path = tmp_path / "dup.json"
    path.write_text(dup, encoding="utf-8")
    with pytest.raises(FlashProveAdapterError):
        verify_problem_lock(_problem(), path)
    with pytest.raises(FlashProveAdapterError):
        verify_problem_lock(_problem(), tmp_path / "missing.json")


# Frozen verifier output (FlashProve 55c9c0dd)

_SUCCESS: dict[str, int | float] = {
    "verify_wall_s": 2.145,
    "verify_cpu_s": 2.1,
    "altered_rejected": 10,
    "differential_identical": 9,
    "stored_proofs_verified": 4,
    "bench_reps": 5,
    "verify_wall_min_s": 2.0,
    "verify_wall_max_s": 2.3,
    "build_wall_s": 12.0,
    "pinned": 1,
    "heldout_used": 0,
    "heldout_pool_size": 0,
}


@pytest.mark.parametrize("pool_size", [0, 1, 6])
def test_verifier_accepts_shipped_success_schema(pool_size: int) -> None:
    data = {**_SUCCESS, "heldout_used": int(pool_size > 0), "heldout_pool_size": pool_size}
    assert parse_verifier_stdout((json.dumps(data) + "\n").encode()) == data


@pytest.mark.parametrize("missing", sorted(_SUCCESS))
def test_verifier_rejects_missing_field(missing: str) -> None:
    data = _SUCCESS.copy()
    del data[missing]
    with pytest.raises(ValueError):
        parse_verifier_stdout(json.dumps(data).encode())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("verify_wall_s", 0),
        ("verify_wall_s", -1),
        ("verify_wall_s", float("nan")),
        ("verify_wall_s", float("inf")),
        ("verify_wall_s", True),
        ("verify_wall_s", "2.145"),
        ("verify_wall_s", None),
        ("verify_wall_min_s", 3),
        ("verify_wall_max_s", 1),
        ("verify_cpu_s", float("-inf")),
        ("build_wall_s", -0.1),
        ("altered_rejected", 9),
        ("altered_rejected", 11),
        ("altered_rejected", 10.0),
        ("altered_rejected", "10"),
        ("altered_rejected", True),
        ("altered_total", 11),
        ("differential_identical", 8),
        ("differential_identical", 10),
        ("stored_proofs_verified", 3),
        ("stored_proofs_verified", [4]),
        ("pinned", 0),
        ("pinned", True),
        ("bench_reps", 0),
        ("bench_reps", 101),
        ("heldout_used", 1),
        ("heldout_pool_size", -1),
        ("heldout_pool_size", 1),
    ],
)
def test_verifier_rejects_hostile_metrics(key: str, value: object) -> None:
    data = {**_SUCCESS, key: value}
    if key == "verify_wall_s":
        data["verify_wall_min_s"] = 0
    with pytest.raises(ValueError):
        parse_verifier_stdout(json.dumps(data).encode())


def test_verifier_rejects_ambiguous_or_malformed_stdout() -> None:
    valid = json.dumps(_SUCCESS).encode()
    for bad in (
        b"",
        b"[]",
        b"null",
        b"{",
        b"\xff",
        valid + b"\n" + valid,
        valid + b"\n\n",
        valid + b" " * MAX_STDOUT,
        valid.replace(b"2.145", b"1e999"),
        b'{"altered_rejected": 9,' + valid[1:],
        b'{"verify_wall_s": 0,' + valid[1:],
        json.dumps(_SUCCESS, indent=2).encode(),
    ):
        with pytest.raises(ValueError):
            parse_verifier_stdout(bad)


# Offline Witness replay over a synthetic flashprove-cpu-verifier layout

_LIMBS = textwrap.dedent(
    """\
    MOD = 1000000007


    def digest(data, ops):
        acc = 0
        for _ in range(4):
            acc = 0
            for b in data:
                ops[0] += 1
                acc = (acc * 131 + b) % MOD
        return acc


    def verify(proof, claimed, ops):
        return digest(proof, ops) == claimed
    """
)

_WRAPPER = textwrap.dedent(
    """\
    import json
    import os
    import sys

    sys.path.insert(0, os.getcwd())
    from verifier import limbs

    MOD = 1000000007


    def reference(data):
        acc = 0
        for b in data:
            acc = (acc * 131 + b) % MOD
        return acc


    proof = bytes(range(64))
    claimed = reference(proof)
    altered = [
        proof[:7] + bytes([proof[7] ^ 1]) + proof[8:],
        proof[:-1],
        proof + b"\\x00",
        bytes([proof[0] ^ 128]) + proof[1:],
        proof[:32] + bytes([proof[32] ^ 4]) + proof[33:],
        proof[::-1],
        b"",
        proof[:63] + bytes([proof[63] ^ 2]),
        proof[1:] + proof[:1],
        bytes(64),
    ]
    ops = [0]
    stored = sum(limbs.verify(case, reference(case), [0]) for case in (proof, b"a", b"b", b"c"))
    if not limbs.verify(proof, claimed, ops):
        sys.exit("stored proof rejected")
    rejected = sum(1 for bad in altered if not limbs.verify(bad, claimed, [0]))
    if rejected != 10:
        sys.exit("altered proof accepted")
    cases = [bytes([i]) * (i + 1) for i in range(9)]
    identical = sum(1 for c in cases if limbs.digest(c, [0]) == reference(c))
    if identical != 9:
        sys.exit("differential mismatch")
    wall = ops[0] / 1000
    print(json.dumps({"verify_wall_s": wall, "verify_wall_min_s": wall, "verify_wall_max_s": wall,
                      "verify_cpu_s": wall, "build_wall_s": 0, "bench_reps": 1, "pinned": 1,
                      "heldout_used": 0, "heldout_pool_size": 0, "stored_proofs_verified": stored,
                      "altered_rejected": rejected, "differential_identical": identical}))
    """
)


class _Repo:
    def __init__(self, root: Path) -> None:
        self.root = root

    def git(self, *args: str) -> str:
        return subprocess.check_output(
            ("git", "-c", "core.autocrlf=false", *args), cwd=self.root, text=True
        ).strip()

    def diff_for(self, path: str, content: str) -> str:
        target = self.root / path
        original = target.read_text(encoding="utf-8")
        target.write_text(content, encoding="utf-8")
        try:
            return self.git("diff", "--no-color", "--no-ext-diff", "--", path) + "\n"
        finally:
            target.write_text(original, encoding="utf-8")


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[_Repo, ProblemSpec]:
    repo = _Repo(tmp_path / "flashprove")
    repo.root.mkdir()
    repo.git("init", "-q")
    files = {
        "verifier/limbs.py": _LIMBS,
        "scripts/verify_cpu_hotpath.py": _WRAPPER,
        "research/results.yaml": "schema_version: 1\nhardware: {}\nresults: []\n",
        "run_suite.py": "raise SystemExit(0)\n",
    }
    for rel, text in files.items():
        dest = repo.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    repo.git("add", ".")
    repo.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    sha = repo.git("rev-parse", "HEAD")
    problem = build_flashprove_cpu_verifier_problem(
        sha,
        baseline_metric=0.256,
        repo_url="fixture",
        verifier_command=(sys.executable, "-B", "scripts/verify_cpu_hotpath.py"),
        timeout_seconds=30,
    )
    return repo, problem


def _attempt(problem: ProblemSpec, patch: str) -> Attempt:
    return Attempt(
        attempt_id="b" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="test",
        model=ModelInfo(family="human", model_name="test"),
        hypothesis="synthetic",
        patch_diff=patch,
        created_at=datetime.now(UTC),
    )


@pytest.mark.parametrize(
    ("payload", "exit_code"),
    [
        (json.dumps({**_SUCCESS, "altered_rejected": 9}), 0),
        (json.dumps({**_SUCCESS, "verify_wall_s": 0, "verify_wall_min_s": 0}), 0),
        ('{"verify_wall_s": 0.1}', 0),
        (" " * (MAX_STDOUT + 1), 0),
        (json.dumps(_SUCCESS), 1),
    ],
    ids=["altered-accepted", "zero-wall", "missing-checks", "oversized", "failed-child"],
)
def test_witness_rejects_invalid_flashprove_stdout(
    synthetic: tuple[_Repo, ProblemSpec], payload: str, exit_code: int
) -> None:
    repo, _ = synthetic
    # Simulate an upstream regression in the base checkout, not a patch to a frozen path.
    script = repo.root / "scripts/verify_cpu_hotpath.py"
    script.write_text(f"print({payload!r})\nraise SystemExit({exit_code})\n", encoding="utf-8")
    repo.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qam", "bad")
    problem = build_flashprove_cpu_verifier_problem(repo.git("rev-parse", "HEAD"))
    patch = repo.diff_for("verifier/limbs.py", _LIMBS + "\n# no-op\n")
    backend = LocalProcessBackend("offline synthetic fixture in a temporary directory")
    receipt = verify_attempt(problem, _attempt(problem, patch), repo.root, backend)
    assert receipt.verdict is Verdict.FAIL
    assert receipt.metric_value is None and not receipt.metrics


def test_witness_replay_smoke(synthetic: tuple[_Repo, ProblemSpec]) -> None:
    repo, problem = synthetic
    backend = LocalProcessBackend("offline synthetic fixture in a temporary directory")

    base_patch = repo.diff_for("verifier/limbs.py", _LIMBS + "\n# no-op\n")
    base = verify_attempt(problem, _attempt(problem, base_patch), repo.root, backend)
    assert base.verdict is Verdict.PASS, base.failure_reason
    assert base.metrics["altered_rejected"] == 10
    assert base.metrics["differential_identical"] == 9
    assert base.metric_value is not None and abs(base.metric_value - 0.256) < 1e-9

    fast = repo.diff_for("verifier/limbs.py", _LIMBS.replace("range(4)", "range(1)"))
    improved = verify_attempt(problem, _attempt(problem, fast), repo.root, backend)
    assert improved.verdict is Verdict.PASS, improved.failure_reason
    assert improved.metric_value is not None and base.metric_value is not None
    assert improved.metric_value < base.metric_value
    assert abs(improved.metric_value - 0.064) < 1e-9
    assert improved.security_acceptance is False

    for path in ("scripts/verify_cpu_hotpath.py", "research/results.yaml"):
        original = (repo.root / path).read_text(encoding="utf-8")
        hostile = repo.diff_for(path, original + "# tampered\n")
        receipt = verify_attempt(problem, _attempt(problem, hostile), repo.root, backend)
        assert receipt.verdict is Verdict.REJECTED_HOSTILE
        assert receipt.metric_value is None
        assert receipt.evidence_level is EvidenceLevel.UNTESTED

    broken = repo.diff_for(
        "verifier/limbs.py",
        _LIMBS.replace(
            "return digest(proof, ops) == claimed", "digest(proof, ops)\n    return True"
        ),
    )
    failed = verify_attempt(problem, _attempt(problem, broken), repo.root, backend)
    assert failed.verdict is Verdict.FAIL
    assert failed.metric_value is None
    assert failed.evidence_level is EvidenceLevel.UNTESTED


# Hardening regressions (PR #7 review)


def test_rejects_yaml_alias_bomb_fast() -> None:
    lines = ["schema_version: 1", "hardware:", "  cpu:", "    kind: cpu", "    description: test"]
    lines.extend(["results:", "  - id: bomb", "    evidence:"])
    lines.append("      - &a0 [x, x]")
    for i in range(1, 20):
        lines.append(f"      - &a{i} [*a{i - 1}, *a{i - 1}]")
    payload = "\n".join(lines) + "\n"
    started = time.monotonic()
    with pytest.raises(FlashProveAdapterError, match=r"anchor|alias"):
        parse_flashprove_results_yaml(payload)
    assert time.monotonic() - started < 0.5


def test_rejects_yaml_string_alias_amplification() -> None:
    anchor_str = "A" * 10_000
    refs = "\n".join("      - *big" for _ in range(5_000))
    payload = (
        "schema_version: 1\n"
        "hardware:\n"
        "  cpu:\n"
        "    kind: cpu\n"
        "    description: test\n"
        "results:\n"
        "  - id: amp\n"
        "    title: amp\n"
        "    status: measured\n"
        "    replication: unreplicated\n"
        "    summary: amp\n"
        "    conditions: amp\n"
        "    evidence:\n"
        f'      - &big "{anchor_str}"\n'
        f"{refs}\n"
        "    metrics: []\n"
    )
    with pytest.raises(FlashProveAdapterError, match=r"anchor|alias"):
        parse_flashprove_results_yaml(payload)


def test_rejects_yaml_anchors_and_merge_keys() -> None:
    anchored = FIXTURE.read_text(encoding="utf-8").replace("kind: cpu", "kind: &k cpu", 1)
    with pytest.raises(FlashProveAdapterError, match="anchor"):
        parse_flashprove_results_yaml(anchored)

    merged = (
        "schema_version: 1\n"
        "hardware:\n"
        "  cpu:\n"
        "    <<: {kind: cpu, description: merged}\n"
        "results: []\n"
    )
    with pytest.raises(FlashProveAdapterError, match="merge"):
        parse_flashprove_results_yaml(merged)


def test_rejects_deeply_nested_yaml_without_recursion_error() -> None:
    nested = "".join(f"{'  ' * i}a:\n" for i in range(600)) + f"{'  ' * 600}1\n"
    with pytest.raises(FlashProveAdapterError, match="depth"):
        parse_flashprove_results_yaml(nested)


def test_rejects_whitespace_and_case_trust_label_bypasses() -> None:
    # Trailing whitespace on commit-message must be rejected, not promoted to MEASURED_REPLAY.
    data = _fixture_data()
    metric = _first_metric(data)
    metric["source"] = "commit-message "
    metric["note"] = None
    with pytest.raises(FlashProveAdapterError):
        parse_flashprove_results_yaml(_dump(data))

    # Case-variant Commit-Message without a note must be rejected.
    data = _fixture_data()
    metric = _first_metric(data)
    metric["source"] = "Commit-Message"
    metric["note"] = None
    with pytest.raises(FlashProveAdapterError):
        parse_flashprove_results_yaml(_dump(data))

    # Case-variant Commit-Message WITH a note must import as CLAIMED_ONLY, never MEASURED_REPLAY.
    data = _fixture_data()
    entry = cast(dict[str, Any], data["results"][2])
    m = cast(dict[str, Any], entry["metrics"][0])
    m["source"] = "Commit-Message"
    m["note"] = "recorded in commit message only"
    parsed = parse_flashprove_results_yaml(_dump(data))
    baseline = extract_cpu_verifier_baseline(parsed, entry["id"], m["name"])
    assert baseline.evidence_level is ImportedEvidence.CLAIMED_ONLY
    assert baseline.contract_evidence_level is EvidenceLevel.EXPLORATORY

    # Whitespace-only replicated_by must be rejected.
    data = _fixture_data()
    data["results"][0]["replicated_by"] = "   "
    with pytest.raises(FlashProveAdapterError):
        parse_flashprove_results_yaml(_dump(data))

    # Empty hardware key and blank evidence/title/summary/conditions must be rejected.
    data = _fixture_data()
    data["hardware"][""] = {"kind": "cpu", "description": "blank key"}
    with pytest.raises(FlashProveAdapterError):
        parse_flashprove_results_yaml(_dump(data))

    for bad_evidence in ([""], ["   "]):
        data = _fixture_data()
        data["results"][0]["evidence"] = bad_evidence
        with pytest.raises(FlashProveAdapterError):
            parse_flashprove_results_yaml(_dump(data))

    for field in ("title", "summary", "conditions"):
        data = _fixture_data()
        data["results"][0][field] = "   "
        with pytest.raises(FlashProveAdapterError):
            parse_flashprove_results_yaml(_dump(data))


def test_baseline_and_problem_builder_reject_bools_and_bad_types() -> None:
    valid_baseline: dict[str, Any] = {
        "result_id": "cpu-verifier-inline-limbs",
        "metric_name": "verify_wall_candidate_j1",
        "value": 2.145,
        "unit": "s",
        "stat": "median",
        "n": 5,
        "hardware": "cpu-epyc-rome-kvm-16",
        "hardware_kind": "cpu",
        "commit": BASE_SHA,
        "source": "research/inline.json",
        "status": "measured",
        "replication": "replicated",
        "evidence_level": ImportedEvidence.MEASURED_REPLAY,
        "contract_evidence_level": EvidenceLevel.REPLICATED,
    }
    assert FlashProveBaseline.model_validate(valid_baseline).value == 2.145

    for field, bad_val in (
        ("value", True),
        ("value", "2.145"),
        ("n", True),
        ("n", "5"),
        ("n", 5.0),
        ("source", "commit-message "),
    ):
        broken = dict(valid_baseline)
        broken[field] = bad_val
        with pytest.raises(ValidationError):
            FlashProveBaseline.model_validate(broken)

    with pytest.raises(FlashProveAdapterError):
        build_flashprove_cpu_verifier_problem(BASE_SHA, timeout_seconds=True)
    with pytest.raises(FlashProveAdapterError):
        build_flashprove_cpu_verifier_problem(BASE_SHA, baseline_metric=cast(Any, "2.145"))
    with pytest.raises(FlashProveAdapterError):
        build_flashprove_cpu_verifier_problem(cast(Any, 123))
    with pytest.raises(FlashProveAdapterError):
        build_flashprove_cpu_verifier_problem(BASE_SHA, verifier_command=("",))
    with pytest.raises(FlashProveAdapterError):
        build_flashprove_cpu_verifier_problem(BASE_SHA, verifier_command=cast(Any, "python3"))


def test_rejects_binary_tags_yaml11_scalars_bad_spread_and_oversized_lock(tmp_path: Path) -> None:
    # !!binary tag
    binary_doc = FIXTURE.read_text(encoding="utf-8").replace(
        "description:", "description: !!binary R0lGODlh #", 1
    )
    with pytest.raises(FlashProveAdapterError, match="binary"):
        parse_flashprove_results_yaml(binary_doc)

    # YAML 1.1 sexagesimal (1:30) and legacy octal (010)
    data = _fixture_data()
    raw = _dump(data).replace("value: 1.572", "value: 1:30", 1)
    with pytest.raises(FlashProveAdapterError, match="sexagesimal"):
        parse_flashprove_results_yaml(raw)

    raw_float_sexag = _dump(data).replace("value: 1.572", "value: 1:30.5", 1)
    with pytest.raises(FlashProveAdapterError, match="sexagesimal"):
        parse_flashprove_results_yaml(raw_float_sexag)

    raw_octal = _dump(data).replace("n: 5", "n: 010", 1)
    with pytest.raises(FlashProveAdapterError, match="octal"):
        parse_flashprove_results_yaml(raw_octal)

    # Quoted "1:30" inside a text field remains valid.
    data = _fixture_data()
    data["results"][0]["conditions"] = "window 1:30 single thread"
    assert parse_flashprove_results_yaml(_dump(data)).schema_version == 1

    # FlashProveSpread range checks
    for bad_spread in (
        {"sd": -0.1, "min": 1.0, "max": 2.0},
        {"sd": 0.1, "min": 2.0, "max": 1.0},
        {"resolution": 0.0},
        {"resolution": -0.5},
    ):
        data = _fixture_data()
        _first_metric(data)["spread"] = bad_spread
        with pytest.raises(FlashProveAdapterError):
            parse_flashprove_results_yaml(_dump(data))

    # Bounded lock file read
    problem = build_flashprove_cpu_verifier_problem(BASE_SHA)
    huge_lock = tmp_path / "huge.lock.json"
    huge_lock.write_text(" " * (fp.MAX_LOCK_BYTES + 10) + "{}", encoding="utf-8")
    with pytest.raises(FlashProveAdapterError, match="too large"):
        verify_problem_lock(problem, huge_lock)
