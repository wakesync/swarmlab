"""Tests for Layer 1B model adapters, scrubbing, trajectories, and ResearchLoop."""

from __future__ import annotations

import ast
import contextlib
import email.message
import hashlib
import io
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import urllib.response
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from swarmlab.contracts import (
    Attempt,
    BoardTask,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    TaskStatus,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
)
from swarmlab.harness import (
    ExternalCommandAdapter,
    IterationOutcome,
    ModelAdapter,
    ModelAdapterError,
    ModelProposal,
    OpenAICompatibleAdapter,
    ResearchLoop,
    ScriptedAdapter,
    TrajectoryExporter,
    TrajectoryStore,
    _subreaper,
    build_trajectory,
    compute_reward_scalar,
    parse_proposal_json,
    scrub_text,
    scrub_trajectory,
)
from swarmlab.harness import model_adapter as model_adapter_module
from swarmlab.harness.model_adapter import (
    _SameOriginRedirectHandler,
)
from swarmlab.harness.scrub import ScrubError
from swarmlab.harness.trajectories import (
    TrajectoryIntegrityError,
    prompt_sha256,
    validate_trajectory_id,
)

# Synthetic home-path roots, assembled by concatenation so the repository hygiene
# lint (scripts/arch_lint.py) never sees a literal local home path in source.
_HOME = "/ho" + "me/"
_USERS = "/Us" + "ers/"


def _sha(char: str) -> str:
    return char * 64


def _make_problem(
    *,
    problem_id: str = "bench-opt-01",
    direction: MetricDirection = MetricDirection.MAXIMIZE,
    baseline_metric: float | None = 0.50,
    base_sha: str = "abcdef1234567890",
) -> ProblemSpec:
    return ProblemSpec(
        problem_id=problem_id,
        title="Kernel Optimization Benchmark",
        description="Improve throughput while passing all correctness checks.",
        repo_url="https://example.org/org/bench",
        base_sha=base_sha,
        allowed_paths=("src/kernel.py",),
        frozen_paths=("tests/oracle.py",),
        verifier=VerifierSpec(
            command=("python3", "tests/oracle.py"),
            timeout_seconds=60,
            metric_key="throughput",
            direction=direction,
        ),
        baseline_metric=baseline_metric,
    )


def _make_model() -> ModelInfo:
    return ModelInfo(family="open-weights", model_name="qwen-coder-32b", inference_mode="local_gpu")


def _make_receipt(
    attempt: Attempt,
    *,
    verdict: Verdict,
    metric_value: float | None,
    receipt_char: str = "r",
) -> VerificationReceipt:
    return VerificationReceipt(
        receipt_id=_sha(receipt_char),
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        evidence_level=(
            EvidenceLevel.VERIFIED_ORACLE if verdict is Verdict.PASS else EvidenceLevel.UNTESTED
        ),
        sandbox_kind=SandboxKind.DOCKER,
        security_acceptance=False,
        stdout_sha256=_sha("1"),
        stderr_sha256=_sha("2"),
        duration_seconds=0.42,
        environment_digest=_sha("e"),
        replayed_from_base_sha=attempt.base_sha,
        verified_at=datetime.now(UTC),
    )


def test_harness_layer_import_isolation() -> None:
    """Layer 1B harness modules must never import sandbox, adapters, or cli."""
    harness_dir = Path(__file__).resolve().parent.parent / "src" / "swarmlab" / "harness"
    forbidden_prefixes = ("swarmlab.sandbox", "swarmlab.adapters", "swarmlab.cli")
    for py_file in sorted(harness_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_file.name} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{py_file.name} imports from forbidden module {node.module}"
                )


def test_scripted_adapter_fifo_and_exhaustion() -> None:
    problem = _make_problem()
    model = _make_model()
    p1 = ModelProposal(
        hypothesis="Vectorize inner loop",
        patch_diff="--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-x=1\n+x=2\n",
        steps=(),
        prompt_text="prompt-1",
        model=model,
    )
    p2 = ModelProposal(
        hypothesis="Unroll outer loop",
        patch_diff="--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-x=1\n+x=3\n",
        steps=(),
        prompt_text="prompt-2",
        model=model,
    )

    adapter = ScriptedAdapter([p1, p2])
    assert isinstance(adapter, ModelAdapter)
    assert adapter.model_info == model
    assert adapter.remaining == 2

    task = BoardTask(
        task_id="opt-loop",
        problem_id=problem.problem_id,
        title="Optimize loop",
        description="Vectorize the inner loop",
        status=TaskStatus.CLAIMED,
        claimed_by="contrib-1",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    prompt = model_adapter_module.build_research_prompt(problem, "best=0.50", task)
    assert prompt_sha256(prompt) == hashlib.sha256(prompt.encode()).hexdigest()
    assert adapter.propose(problem, "best=0.50", task) == p1
    assert adapter.propose(problem, "best=0.65") == p2
    assert adapter.remaining == 0
    assert adapter.calls == (
        (problem.problem_id, "best=0.50", "opt-loop"),
        (problem.problem_id, "best=0.65", None),
    )

    with pytest.raises(ModelAdapterError, match="exhausted"):
        adapter.propose(problem, "best=0.80")


class _MockHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _MockHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_openai_compatible_adapter_payload_auth_and_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = _make_problem()
    fake_token = "tok_" + "z" * 24
    monkeypatch.setenv("SWARMLAB_TEST_API_KEY", fake_token)

    adapter = OpenAICompatibleAdapter(
        base_url="http://127.0.0.1:8000",
        model_name="local-qwen-72b",
        family="qwen",
        inference_mode="local_gpu",
        api_key_env="SWARMLAB_TEST_API_KEY",
        temperature=0.1,
        max_tokens=1024,
    )
    assert adapter.endpoint_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert isinstance(adapter, ModelAdapter)

    captured_requests: list[urllib.request.Request] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockHTTPResponse:
        captured_requests.append(req)
        assert timeout == 120.0
        content = json.dumps(
            {
                "hypothesis": "Fuse multiply-add operations",
                "patch_diff": "--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-a\n+b\n",
            }
        )
        return _MockHTTPResponse({"choices": [{"message": {"content": content}}]})

    with patch.object(urllib.request.OpenerDirector, "open", side_effect=_fake_urlopen):
        proposal = adapter.propose(problem, "current_best=0.50")

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.full_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert req.get_header("Authorization") == f"Bearer {fake_token}"
    assert isinstance(req.data, bytes)
    sent = json.loads(req.data.decode("utf-8"))
    assert sent["model"] == "local-qwen-72b"
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["temperature"] == 0.1
    assert sent["max_tokens"] == 1024
    assert len(sent["messages"]) == 2
    assert problem.problem_id in sent["messages"][1]["content"]

    assert proposal.hypothesis == "Fuse multiply-add operations"
    assert "+b" in proposal.patch_diff
    assert proposal.model == ModelInfo(
        family="qwen", model_name="local-qwen-72b", inference_mode="local_gpu"
    )
    assert len(proposal.steps) == 1
    assert proposal.steps[0].tool_name == "openai_chat_completions"


def test_openai_compatible_adapter_no_auth_and_fenced_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNSET_TEST_KEY", raising=False)
    adapter = OpenAICompatibleAdapter(
        base_url="http://localhost:8001/v1",
        model_name="vllm-model",
        api_key_env="UNSET_TEST_KEY",
    )
    assert adapter.endpoint_url == "http://localhost:8001/v1/chat/completions"

    seen_auth: list[str | None] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockHTTPResponse:
        seen_auth.append(req.get_header("Authorization"))
        fenced = '```json\n{"hypothesis": "Cache lookup table", "patch_diff": ""}\n```'
        return _MockHTTPResponse({"choices": [{"message": {"content": fenced}}]})

    with patch.object(urllib.request.OpenerDirector, "open", side_effect=_fake_urlopen):
        proposal = adapter.propose(_make_problem(), "none")

    assert seen_auth == [None]
    assert proposal.hypothesis == "Cache lookup table"
    assert proposal.patch_diff == ""


def test_openai_compatible_adapter_http_error() -> None:
    adapter = OpenAICompatibleAdapter(base_url="http://localhost:8000/v1", model_name="test-m")

    def _raise_http(req: urllib.request.Request, timeout: float = 0.0) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            503,
            "Service Unavailable",
            hdrs=email.message.Message(),
            fp=io.BytesIO(b"overloaded"),
        )

    with (
        patch.object(urllib.request.OpenerDirector, "open", side_effect=_raise_http),
        pytest.raises(ModelAdapterError, match="HTTP 503"),
    ):
        adapter.propose(_make_problem(), "none")


def test_parse_proposal_json_validation() -> None:
    with pytest.raises(ModelAdapterError, match="non-empty"):
        parse_proposal_json('{"hypothesis": "   ", "patch_diff": ""}')
    with pytest.raises(ModelAdapterError, match="patch_diff"):
        parse_proposal_json('{"hypothesis": "valid", "patch_diff": 123}')


def test_external_command_adapter_stdin_stdout_and_timeout() -> None:
    problem = _make_problem()
    script = (
        "import json, sys; "
        "req = json.loads(sys.stdin.read()); "
        "assert req['problem']['problem_id'] == 'bench-opt-01'; "
        "print(json.dumps({"
        "'hypothesis': 'CLI proposal for ' + req['frontier_context'], "
        "'patch_diff': '--- a/src/kernel.py\\n+++ b/src/kernel.py\\n', "
        "'steps': [{'step_index': 0, 'tool_name': 'edit', 'input_summary': 'kernel.py', "
        "'output_summary': 'ok', 'exit_code': 0, 'duration_ms': 12}]"
        "}))"
    )
    adapter = ExternalCommandAdapter(
        [sys.executable, "-c", script],
        model_name="byo-cli-agent",
        timeout_seconds=10.0,
    )
    assert isinstance(adapter, ModelAdapter)
    proposal = adapter.propose(problem, "best=0.50")
    assert proposal.hypothesis == "CLI proposal for best=0.50"
    assert proposal.model.inference_mode == "external_cli"
    assert len(proposal.steps) == 1
    assert proposal.steps[0].tool_name == "edit"

    slow_adapter = ExternalCommandAdapter(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        model_name="slow-cli",
        timeout_seconds=0.1,
    )
    with pytest.raises(ModelAdapterError, match="timed out"):
        slow_adapter.propose(problem, "best=0.50")


@pytest.mark.parametrize(
    "text",
    [
        *("xox" + kind + "-123-abc" for kind in "baprs"),
        "eyJ" + "header.payload.signature",
        "password=private",
        'SECRET = "private value"',
    ],
)
def test_scrub_credentials(text: str) -> None:
    scrubbed, count = scrub_text("ordinary text\n" + text)
    assert count == 1
    assert scrubbed.strip().endswith("]") and text.strip() not in scrubbed
    assert "private" not in scrubbed
    assert scrub_text(scrubbed) == (scrubbed, 0)


def test_scrub_text_all_secret_and_pii_patterns() -> None:
    # Construct synthetic test tokens dynamically to avoid tripping static secret scanners.
    openai_key = "sk-" + "a1b2c3d4e5f6g7h8i9j0"
    ant_key = "sk-" + "ant-" + "api03-abcdefgh12345678"
    gh_pat = "gh" + "p_" + "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7R8"
    gh_oauth = "gh" + "o_" + "Z9Y8X7W6V5U4T3S2R1Q0P9O8N7M6L5K4J3I2"
    gh_fine = "github" + "_pat_" + "11ABCDEFG0123456789_xyz987654321"
    google_key = "AIza" + "SyFakeTestKey0123456789ABCDEFGH"
    aws_key = "AK" + "IA" + "0123456789ABCDEF"
    bearer_hdr = "Authorization: Bearer " + "eyJhbGciOiJIUzI1NiJ9.payload.sig"
    pem_block = (
        "-----BEGIN "
        + "RSA PRIVATE KEY-----\n"
        + "MIIEfakeBase64MaterialLineOne1234567890\n"
        + "MIIEfakeBase64MaterialLineTwo0987654321\n"
        + "-----END "
        + "RSA PRIVATE KEY-----"
    )
    linux_path = _HOME + "alice/projects/bench/src/kernel.py"
    macos_path = _USERS + "bob.dev/work/notes.txt"
    email = "researcher.one+lab@example.org"

    sample = "\n".join(
        [
            f"openai={openai_key}",
            f"anthropic={ant_key}",
            f"ghp={gh_pat}",
            f"gho={gh_oauth}",
            f"fine={gh_fine}",
            f"google={google_key}",
            f"aws={aws_key}",
            bearer_hdr,
            pem_block,
            f"linux={linux_path}",
            f"macos={macos_path}",
            f"contact={email}",
        ]
    )

    scrubbed, count = scrub_text(sample)
    assert count == 12

    for raw_secret in (
        openai_key,
        ant_key,
        gh_pat,
        gh_oauth,
        gh_fine,
        google_key,
        aws_key,
        "eyJhbGciOiJIUzI1NiJ9",
        "MIIEfakeBase64MaterialLineOne",
        _HOME + "alice",
        "/Users" + "/bob.dev",
        email,
    ):
        assert raw_secret not in scrubbed

    assert "[REDACTED:api_key]" in scrubbed
    assert "[REDACTED:github_token]" in scrubbed
    assert "[REDACTED:google_api_key]" in scrubbed
    assert "[REDACTED:aws_access_key]" in scrubbed
    assert "[REDACTED:bearer_token]" in scrubbed
    assert "[REDACTED:private_key]" in scrubbed
    assert "[REDACTED:home_path]/projects/bench/src/kernel.py" in scrubbed
    assert "[REDACTED:home_path]/work/notes.txt" in scrubbed
    assert "[REDACTED:email]" in scrubbed

    # Idempotency: re-scrubbing yields zero additional redactions.
    rescrubbed, second_count = scrub_text(scrubbed)
    assert rescrubbed == scrubbed
    assert second_count == 0


def test_scrub_trajectory_redacts_patch_and_steps() -> None:
    secret_tok = "gh" + "p_" + "9876543210ABCDEFGH"
    raw_record = TrajectoryRecord(
        trajectory_id=_sha("t"),
        attempt_id=_sha("a"),
        problem_id="bench-opt-01",
        base_sha="abcdef12",
        prompt_sha256=_sha("p"),
        model=_make_model(),
        steps=(
            ToolStep(
                step_index=0,
                tool_name="read",
                input_summary=_HOME + "alice/repo/config.py",
                output_summary=f"token={secret_tok} contact=dev@example.org",
                exit_code=0,
                duration_ms=5,
            ),
        ),
        patch_diff=f"+KEY = '{secret_tok}'\n+# from {_USERS}bob/tmp\n",
        verdict=Verdict.FAIL,
        metric_value=None,
        marginal_delta=0.0,
        reward_scalar=0.0,
        scrubbed=False,
        recorded_at=datetime.now(UTC),
    )

    cleaned = scrub_trajectory(raw_record)
    assert cleaned.scrubbed is True
    assert secret_tok not in cleaned.patch_diff
    assert "/Users" + "/bob" not in cleaned.patch_diff
    assert _HOME + "alice" not in cleaned.steps[0].input_summary
    assert secret_tok not in cleaned.steps[0].output_summary
    assert "dev@example.org" not in cleaned.steps[0].output_summary
    assert "[REDACTED:github_token]" in cleaned.patch_diff
    assert "[REDACTED:home_path]" in cleaned.steps[0].input_summary


def test_reward_scalar_and_trajectory_export_rlvr_and_dpo(tmp_path: Path) -> None:
    # Improvement is relative to the reference frontier and clipped to (1.0, 2.0].
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 0.35, reference_best=0.70), 1.5)
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 5.0, reference_best=1.0), 2.0)
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 0.0), 0.1)
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 0.0, is_duplicate=True), 0.0)
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 0.0, promoted=True), 1.0)
    with pytest.raises(ValueError, match="reference_best"):
        compute_reward_scalar(Verdict.PASS, 0.35)
    with pytest.raises(ValueError, match="marginal_delta"):
        compute_reward_scalar(Verdict.PASS, -0.1, reference_best=1.0)
    assert math.isclose(compute_reward_scalar(Verdict.REJECTED_VACUOUS, 0.0), -1.0)
    assert math.isclose(compute_reward_scalar(Verdict.FAIL, 0.0), 0.0)
    assert math.isclose(compute_reward_scalar(Verdict.ERROR, 0.0), -0.5)
    assert math.isclose(compute_reward_scalar(Verdict.TIMEOUT, 0.0), -0.5)
    assert math.isclose(compute_reward_scalar(Verdict.REJECTED_HOSTILE, 0.0), -1.0)

    model = _make_model()
    now = datetime.now(UTC)

    def _mk_attempt(char: str, problem_id: str, base_sha: str, patch_diff: str) -> Attempt:
        return Attempt(
            attempt_id=_sha(char),
            problem_id=problem_id,
            base_sha=base_sha,
            contributor_id="alice",
            model=model,
            hypothesis=f"hypothesis-{char}",
            patch_diff=patch_diff,
            created_at=now,
        )

    prompt_with_path = "Optimize " + _HOME + "alice/repo/src/kernel.py"
    expected_prompt_sha = hashlib.sha256(
        b"Optimize [REDACTED:home_path]/repo/src/kernel.py"
    ).hexdigest()

    a_win = _mk_attempt("a", "prob-1", "sha11111", "+win_patch\n")
    a_pass_flat = _mk_attempt("b", "prob-1", "sha11111", "+flat_patch\n")
    a_fail = _mk_attempt("c", "prob-1", "sha11111", "+fail_patch\n")
    a_other_sha = _mk_attempt("d", "prob-1", "sha22222", "+other_sha_fail\n")

    t_win = build_trajectory(
        a_win,
        _make_receipt(a_win, verdict=Verdict.PASS, metric_value=0.90, receipt_char="1"),
        (),
        prompt_with_path,
        marginal_delta=0.40,
        reference_best=0.50,
        promoted=True,
        recorded_at=now,
    )
    t_pass_flat = build_trajectory(
        a_pass_flat,
        _make_receipt(a_pass_flat, verdict=Verdict.PASS, metric_value=0.50, receipt_char="2"),
        (),
        prompt_with_path,
        marginal_delta=0.0,
        recorded_at=now,
    )
    t_fail = build_trajectory(
        a_fail,
        _make_receipt(a_fail, verdict=Verdict.FAIL, metric_value=None, receipt_char="3"),
        (),
        prompt_with_path,
        marginal_delta=0.0,
        recorded_at=now,
    )
    t_other_sha = build_trajectory(
        a_other_sha,
        _make_receipt(a_other_sha, verdict=Verdict.FAIL, metric_value=None, receipt_char="4"),
        (),
        prompt_with_path,
        marginal_delta=0.0,
        recorded_at=now,
    )

    assert t_win.prompt_sha256 == expected_prompt_sha
    assert math.isclose(t_win.reward_scalar, 1.80)
    assert math.isclose(t_pass_flat.reward_scalar, 0.1)
    assert t_win.receipt_id is not None
    assert math.isclose(t_fail.reward_scalar, 0.0)

    # Unscrubbed record is refused by default, allowed with scrub_on_fly=True.
    secret_val = "sk-" + "secretvalue1234567890"
    unscrubbed = t_fail.model_copy(update={"patch_diff": f"+{secret_val}\n", "scrubbed": False})
    rlvr_path = tmp_path / "exports" / "rlvr.jsonl"
    with pytest.raises(ValueError, match="unscrubbed"):
        TrajectoryExporter.export_rlvr_jsonl([unscrubbed], rlvr_path)

    written_fly = TrajectoryExporter.export_rlvr_jsonl([unscrubbed], rlvr_path, scrub_on_fly=True)
    assert written_fly == 1
    assert secret_val not in rlvr_path.read_text(encoding="utf-8")
    assert "[REDACTED:api_key]" in rlvr_path.read_text(encoding="utf-8")

    # Export full scrubbed RLVR dataset.
    all_records = [t_win, t_pass_flat, t_fail, t_other_sha]
    written = TrajectoryExporter.export_rlvr_jsonl(all_records, rlvr_path)
    assert written == 4
    rlvr_lines = [json.loads(line) for line in rlvr_path.read_text(encoding="utf-8").splitlines()]
    assert len(rlvr_lines) == 4
    assert all(row["scrubbed"] is True for row in rlvr_lines)

    # Export DPO preference pairs on same (problem_id, base_sha).
    dpo_path = tmp_path / "exports" / "pairs.jsonl"
    pair_count = TrajectoryExporter.export_preference_pairs_jsonl(
        all_records, dpo_path, direction=MetricDirection.MAXIMIZE
    )
    # Expected pairs on (prob-1, sha11111), ranked by absolute verified quality:
    # PASS-over-non-PASS first (t_win > t_fail, t_pass_flat > t_fail), then the
    # metric pair t_win (0.90) > t_pass_flat (0.50).
    # t_other_sha (sha22222) must NOT be paired with sha11111.
    assert pair_count == 3
    pairs = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines()]
    assert len(pairs) == 3
    assert {(p["chosen_patch"], p["rejected_patch"], p["preference_kind"]) for p in pairs} == {
        ("+win_patch\n", "+fail_patch\n", "pass_over_non_pass"),
        ("+flat_patch\n", "+fail_patch\n", "pass_over_non_pass"),
        ("+win_patch\n", "+flat_patch\n", "metric"),
    }
    assert [p["preference_kind"] for p in pairs] == [
        "pass_over_non_pass",
        "pass_over_non_pass",
        "metric",
    ]
    assert math.isclose(float(pairs[2]["metric_margin"]), 0.40)
    assert all(p["prompt_sha256"] == expected_prompt_sha for p in pairs)
    assert all(p["problem_id"] == "prob-1" for p in pairs)
    assert all(p["rejected_patch"] != "+other_sha_fail\n" for p in pairs)

    # TrajectoryStore roundtrip.
    store = TrajectoryStore(tmp_path)
    saved_path = store.save(t_win)
    assert saved_path.exists()
    loaded = store.load_all()
    assert len(loaded) == 1
    assert loaded[0].trajectory_id == t_win.trajectory_id


def test_research_loop_monotonic_promotion_and_negative_retention() -> None:
    problem = _make_problem(direction=MetricDirection.MAXIMIZE, baseline_metric=0.50)
    model = _make_model()
    secret_in_patch = "AIza" + "SyFakeLeak1234567890ABCDEFGH"

    proposals = [
        # Iter 1: PASS 0.65 -> promotes (+0.15)
        ModelProposal(
            hypothesis="First improvement",
            patch_diff="--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-v=1\n+v=2\n",
            steps=(),
            prompt_text="p1",
            model=model,
        ),
        # Iter 2: FAIL -> retained as negative result, no promotion
        ModelProposal(
            hypothesis="Broken refactor",
            patch_diff=f"--- a/src/kernel.py\n+++ b/src/kernel.py\n+# {secret_in_patch}\n",
            steps=(),
            prompt_text="p2",
            model=model,
        ),
        # Iter 3: PASS 0.60 -> regresses below 0.65, valid non-advancing PASS, no promotion
        ModelProposal(
            hypothesis="Slower variant",
            patch_diff="--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-v=1\n+v=3\n",
            steps=(),
            prompt_text="p3",
            model=model,
        ),
        # Iter 4: PASS 0.65 -> exact tie, anti-Sybil 0.0 marginal delta, no promotion
        ModelProposal(
            hypothesis="Duplicate tie",
            patch_diff="--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-v=1\n+v=4\n",
            steps=(),
            prompt_text="p4",
            model=model,
        ),
        # Iter 5: PASS 0.85 -> advances frontier (+0.20 over 0.65)
        ModelProposal(
            hypothesis="Second improvement",
            patch_diff="--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-v=1\n+v=5\n",
            steps=(),
            prompt_text="p5",
            model=model,
        ),
    ]
    adapter = ScriptedAdapter(proposals)

    verdicts_and_metrics: list[tuple[Verdict, float | None]] = [
        (Verdict.PASS, 0.65),
        (Verdict.FAIL, None),
        (Verdict.PASS, 0.60),
        (Verdict.PASS, 0.65),
        (Verdict.PASS, 0.85),
    ]
    call_idx = 0

    def _verifier(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        nonlocal call_idx
        verdict, metric = verdicts_and_metrics[call_idx]
        char = hex(call_idx + 1)[2:]
        call_idx += 1
        return _make_receipt(attempt, verdict=verdict, metric_value=metric, receipt_char=char)

    streamed: list[IterationOutcome] = []
    loop = ResearchLoop(_verifier, on_outcome=streamed.append)
    outcomes = loop.run_budget(
        problem=problem,
        adapter=adapter,
        contributor_id="researcher-1",
        max_iterations=5,
    )

    # All 5 outcomes retained (including FAIL, regressing PASS, and tie PASS).
    assert len(outcomes) == 5
    assert len(streamed) == 5

    assert [o.promoted for o in outcomes] == [True, False, False, False, True]
    assert math.isclose(outcomes[0].marginal_delta, 0.15)
    assert math.isclose(outcomes[1].marginal_delta, 0.0)
    assert math.isclose(outcomes[2].marginal_delta, 0.0)
    assert math.isclose(outcomes[3].marginal_delta, 0.0)
    assert math.isclose(outcomes[4].marginal_delta, 0.20)

    # Reward scalars reflect RLVR rubric accurately.
    # Relative improvement: 0.15 / 0.50 and 0.20 / 0.65; non-improving PASS earns +0.1.
    assert math.isclose(outcomes[0].trajectory.reward_scalar, 1.30)
    assert math.isclose(outcomes[1].trajectory.reward_scalar, 0.0)
    assert math.isclose(outcomes[2].trajectory.reward_scalar, 0.1)
    assert math.isclose(outcomes[3].trajectory.reward_scalar, 0.1)
    assert math.isclose(outcomes[4].trajectory.reward_scalar, 1.0 + 0.20 / 0.65)

    # Parent attempt tracks monotonic best.
    assert outcomes[0].attempt.parent_attempt_id is None
    assert outcomes[1].attempt.parent_attempt_id == outcomes[0].attempt.attempt_id
    assert outcomes[2].attempt.parent_attempt_id == outcomes[0].attempt.attempt_id
    assert outcomes[4].attempt.parent_attempt_id == outcomes[0].attempt.attempt_id

    # Changed paths extracted from diff and secrets scrubbed in trajectory.
    assert outcomes[0].attempt.changed_paths == ("src/kernel.py",)
    assert outcomes[1].trajectory.scrubbed is True
    assert secret_in_patch not in outcomes[1].trajectory.patch_diff
    assert "[REDACTED:google_api_key]" in outcomes[1].trajectory.patch_diff


def test_research_loop_minimize_direction() -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=10.0)
    model = _make_model()
    proposals = [
        ModelProposal("Reduce latency", "+a\n", (), "p1", model),
        ModelProposal("Regress latency", "+b\n", (), "p2", model),
        ModelProposal("Further reduce latency", "+c\n", (), "p3", model),
    ]
    metrics = [8.5, 9.0, 6.0]
    idx = 0

    def _verifier(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        nonlocal idx
        val = metrics[idx]
        idx += 1
        return _make_receipt(attempt, verdict=Verdict.PASS, metric_value=val, receipt_char=str(idx))

    outcomes = ResearchLoop(_verifier).run_budget(
        problem=problem,
        adapter=ScriptedAdapter(proposals),
        contributor_id="researcher-2",
        max_iterations=3,
    )
    assert [o.promoted for o in outcomes] == [True, False, True]
    assert math.isclose(outcomes[0].marginal_delta, 1.5)
    assert math.isclose(outcomes[1].marginal_delta, 0.0)
    assert math.isclose(outcomes[2].marginal_delta, 2.5)


# ---------------------------------------------------------------------------
# Regression tests for PR #4 cross-family review findings.
# ---------------------------------------------------------------------------


def _mk_pref_record(
    char: str,
    *,
    verdict: Verdict,
    metric_value: float | None,
    problem_id: str = "prob-pref",
    base_sha: str = "sha33333",
) -> TrajectoryRecord:
    attempt = Attempt(
        attempt_id=_sha(char),
        problem_id=problem_id,
        base_sha=base_sha,
        contributor_id="alice",
        model=_make_model(),
        hypothesis=f"hypothesis-{char}",
        patch_diff=f"+patch_{char}\n",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    receipt = _make_receipt(attempt, verdict=verdict, metric_value=metric_value, receipt_char=char)
    return build_trajectory(
        attempt, receipt, (), "prompt", marginal_delta=0.0, recorded_at=attempt.created_at
    )


def test_export_preserves_prompt_like_diff_context() -> None:
    diff = "@@ -1,3 +1,4 @@\n user: str\n system: dict\n task: build\n+extra: true\n"
    record = _mk_pref_record("a", verdict=Verdict.FAIL, metric_value=None)
    assert scrub_text(diff) == (diff, 0)
    assert scrub_trajectory(record.model_copy(update={"patch_diff": diff})).patch_diff == diff


def _pair_set(path: Path) -> set[tuple[str, str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {(str(r["chosen_patch"]), str(r["rejected_patch"])) for r in rows}


def test_preference_pairs_use_absolute_metric_not_marginal_delta(tmp_path: Path) -> None:
    # MAXIMIZE run 0 -> 10 -> 11: marginal deltas are +10 then +1, but 11 is better.
    base = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=0.0)
    ten = _mk_pref_record("b", verdict=Verdict.PASS, metric_value=10.0)
    eleven = _mk_pref_record("c", verdict=Verdict.PASS, metric_value=11.0)
    ten = ten.model_copy(update={"marginal_delta": 10.0, "reward_scalar": 11.0})
    eleven = eleven.model_copy(update={"marginal_delta": 1.0, "reward_scalar": 2.0})
    out = tmp_path / "max.jsonl"
    count = TrajectoryExporter.export_preference_pairs_jsonl(
        [base, ten, eleven], out, direction=MetricDirection.MAXIMIZE
    )
    assert count == 3
    pairs = _pair_set(out)
    assert ("+patch_c\n", "+patch_b\n") in pairs
    assert ("+patch_b\n", "+patch_c\n") not in pairs
    assert ("+patch_c\n", "+patch_a\n") in pairs
    assert ("+patch_b\n", "+patch_a\n") in pairs


def test_preference_pairs_minimize_direction_and_mapping(tmp_path: Path) -> None:
    fast = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=1.5)
    slow = _mk_pref_record("b", verdict=Verdict.PASS, metric_value=3.0)
    out = tmp_path / "min.jsonl"
    count = TrajectoryExporter.export_preference_pairs_jsonl(
        [slow, fast], out, direction={"prob-pref": MetricDirection.MINIMIZE}
    )
    assert count == 1
    assert _pair_set(out) == {("+patch_a\n", "+patch_b\n")}

    with pytest.raises(ValueError, match="No metric direction"):
        TrajectoryExporter.export_preference_pairs_jsonl(
            [slow, fast], out, direction={"other": MetricDirection.MINIMIZE}
        )


def test_preference_pairs_skip_ties_non_finite_and_non_pass_pairs(tmp_path: Path) -> None:
    tie_a = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=5.0)
    tie_b = _mk_pref_record("b", verdict=Verdict.PASS, metric_value=5.0)
    no_metric = _mk_pref_record("c", verdict=Verdict.PASS, metric_value=1.0).model_copy(
        update={"metric_value": None}
    )
    nan_metric = _mk_pref_record("d", verdict=Verdict.PASS, metric_value=1.0).model_copy(
        update={"metric_value": float("nan")}
    )
    fail = _mk_pref_record("e", verdict=Verdict.FAIL, metric_value=None)
    error = _mk_pref_record("f", verdict=Verdict.ERROR, metric_value=None)
    hostile = _mk_pref_record("g", verdict=Verdict.REJECTED_HOSTILE, metric_value=99.0)
    out = tmp_path / "edge.jsonl"
    TrajectoryExporter.export_preference_pairs_jsonl(
        [tie_a, tie_b, no_metric, nan_metric, fail, error, hostile],
        out,
        direction=MetricDirection.MAXIMIZE,
    )
    pairs = _pair_set(out)
    # Ties never pair.
    assert ("+patch_a\n", "+patch_b\n") not in pairs
    assert ("+patch_b\n", "+patch_a\n") not in pairs
    # PASS without a finite metric never pairs as winner or loser.
    assert not any("+patch_c\n" in p or "+patch_d\n" in p for p in pairs)
    # Two non-PASS trajectories never pair.
    non_pass = {"+patch_e\n", "+patch_f\n", "+patch_g\n"}
    assert not any(c in non_pass and r in non_pass for c, r in pairs)
    # PASS beats every non-PASS, even a hostile record carrying a higher metric.
    assert pairs == {(w, loser) for w in ("+patch_a\n", "+patch_b\n") for loser in non_pass}


def test_trajectory_store_identical_retry_is_noop(tmp_path: Path) -> None:
    rec = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=1.0)
    store = TrajectoryStore(tmp_path)
    first = store.save(rec)
    before = first.read_bytes()
    second = store.save(rec)
    assert first == second
    assert second.read_bytes() == before
    assert [p.name for p in store.trajectories_dir.iterdir()] == [first.name]
    assert len(store.load_all()) == 1


def test_trajectory_store_rejects_conflicting_write(tmp_path: Path) -> None:
    rec = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=1.0)
    store = TrajectoryStore(tmp_path)
    path = store.save(rec)
    original = path.read_bytes()
    tampered = rec.model_copy(update={"metric_value": 2.0})
    with pytest.raises(TrajectoryIntegrityError, match="Refusing to overwrite"):
        store.save(tampered)
    assert path.read_bytes() == original
    assert [p.name for p in store.trajectories_dir.iterdir()] == [path.name]


@pytest.mark.parametrize(
    "bad_id",
    [
        "../" + "a" * 61,
        "a" * 30 + "/" + "a" * 33,
        "a" * 30 + "\\" + "a" * 33,
        "." + "a" * 63,
        "a" * 31 + ".." + "a" * 31,
        "a" * 32 + "\x00" + "a" * 31,
        "A" * 64,
        "g" * 64,
        "a" * 63,
        "a" * 16,
    ],
)
def test_trajectory_store_rejects_unsafe_ids(tmp_path: Path, bad_id: str) -> None:
    rec = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=1.0)
    bad = rec.model_copy(update={"trajectory_id": bad_id})
    store = TrajectoryStore(tmp_path)
    with pytest.raises(TrajectoryIntegrityError):
        store.save(bad)
    with pytest.raises(TrajectoryIntegrityError):
        validate_trajectory_id(bad_id)
    assert not store.trajectories_dir.exists() or not any(store.trajectories_dir.iterdir())


def test_scrub_email_sentence_period_and_diff_prefix() -> None:
    scrubbed, count = scrub_text("contact alice@example.com.")
    assert scrubbed == "contact [REDACTED:email]."
    assert count == 1

    diff = "+alice@example.com\n-bob@example.org\n context carol@example.net, ok\n"
    scrubbed_diff, _ = scrub_text(diff)
    assert scrubbed_diff == (
        "+[REDACTED:email]\n-[REDACTED:email]\n context [REDACTED:email], ok\n"
    )


@pytest.mark.parametrize(
    "text",
    [
        f"{_HOME}alice/backup{_HOME}bob/file.txt",
        f"{_HOME}alice{_HOME}bob/x",
        f"cp {_USERS}alice/x {_HOME}bob/y",
        f"{_HOME}alice/backup{_USERS}bob{_HOME}carol",
    ],
)
def test_scrub_nested_home_paths_idempotent(text: str) -> None:
    once, _ = scrub_text(text)
    twice, second_count = scrub_text(once)
    assert twice == once
    assert second_count == 0
    assert "alice" not in once
    assert "bob" not in once
    assert _HOME not in once
    assert "/Users" + "/" not in once


def test_scrub_trajectory_covers_model_metadata_and_rejects_dirty_ids() -> None:
    secret = "sk-" + "metadataleak1234567890"
    rec = _mk_pref_record("a", verdict=Verdict.PASS, metric_value=1.0).model_copy(
        update={
            "model": ModelInfo(
                family=f"family-{secret}",
                model_name=_HOME + "alice/models ops@example.com",
                inference_mode="local_gpu",
            ),
            "scrubbed": False,
        }
    )
    cleaned = scrub_trajectory(rec)
    dumped = json.dumps(cleaned.model_dump(mode="json"))
    assert secret not in dumped
    assert _HOME + "alice" not in dumped
    assert "ops@example.com" not in dumped
    assert cleaned.scrubbed is True

    dirty_problem = rec.model_copy(update={"problem_id": "leak-ops@example.com"})
    with pytest.raises(ScrubError, match="problem_id"):
        scrub_trajectory(dirty_problem)


def test_extra_headers_reject_reserved_credential_headers() -> None:
    for name in ("Authorization", "authorization", "PROXY-AUTHORIZATION", "X-Api-Key", "Cookie"):
        with pytest.raises(ValueError, match="reserved credential header"):
            OpenAICompatibleAdapter(
                base_url="http://localhost:8000",
                model_name="m",
                extra_headers={name: "Bearer leaked"},
            )
    ok = OpenAICompatibleAdapter(
        base_url="http://localhost:8000", model_name="m", extra_headers={"X-Trace": "1"}
    )
    assert ok.endpoint_url.endswith("/v1/chat/completions")


def test_redirect_handler_rejects_cross_origin() -> None:
    handler = _SameOriginRedirectHandler()
    req = urllib.request.Request(
        "https://api.example.org/v1/chat/completions",
        data=b"{}",
        headers={"Authorization": "Bearer secret"},
        method="POST",
    )
    headers = email.message.Message()
    for target in (
        "https://evil.example.net/v1/chat/completions",
        "http://api.example.org/v1/chat/completions",
        "https://api.example.org:8443/v1/chat/completions",
    ):
        with pytest.raises(urllib.error.HTTPError, match="cross-origin"):
            handler.redirect_request(req, io.BytesIO(b""), 307, "Redirect", headers, target)
    same = handler.redirect_request(
        req, io.BytesIO(b""), 302, "Found", headers, "https://api.example.org/v2/chat"
    )
    assert same is not None


class _FakeRedirectResponse(urllib.response.addinfourl):
    msg: str = "Found"


def test_openai_adapter_refuses_cross_origin_redirect_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 302 to another origin must fail before any request reaches that origin."""
    token = "tok_" + "r" * 24
    monkeypatch.setenv("SWARMLAB_REDIRECT_KEY", token)
    adapter = OpenAICompatibleAdapter(
        base_url="https://api.example.org",
        model_name="m",
        api_key_env="SWARMLAB_REDIRECT_KEY",
    )
    sent_hosts: list[str] = []

    def _fake_https_open(self: Any, req: urllib.request.Request) -> Any:
        sent_hosts.append(req.host)
        headers = email.message.Message()
        headers["Location"] = "https://evil.example.net/steal"
        return _FakeRedirectResponse(io.BytesIO(b""), headers, req.full_url, 302)

    with (
        patch.object(urllib.request.HTTPSHandler, "https_open", _fake_https_open),
        pytest.raises(ModelAdapterError, match="HTTP 302") as excinfo,
    ):
        adapter.propose(_make_problem(), "none")
    assert sent_hosts == ["api.example.org"]
    assert token not in str(excinfo.value)


def _pid_gone(pid: int) -> bool:
    """True only once ``pid`` is fully reaped; a zombie still counts as present."""
    if Path(f"/proc/{pid}").exists():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _wait_pid_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _pid_gone(pid):
            return True
        time.sleep(0.05)
    return _pid_gone(pid)


_SPAWN_GRANDCHILD = (
    "import subprocess, sys, time, pathlib; "
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']{extra}); "
    "pathlib.Path({pid_file!r}).write_text(str(child.pid)); "
    "{tail}"
)

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")


@posix_only
def test_external_command_timeout_kills_and_reaps_descendants(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = _SPAWN_GRANDCHILD.format(extra="", pid_file=str(pid_file), tail="time.sleep(60)")
    adapter = ExternalCommandAdapter(
        [sys.executable, "-B", "-c", script],
        model_name="spawning-cli",
        timeout_seconds=1.5,
    )
    with pytest.raises(ModelAdapterError, match="timed out"):
        adapter.propose(_make_problem(), "none")
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    # Strict: the grandchild must be killed AND reaped by the time propose() raises.
    # A zombie (state Z) still has a /proc entry and fails this check.
    assert _pid_gone(child_pid)


@posix_only
def test_external_command_timeout_reaps_setsid_escapee(tmp_path: Path) -> None:
    """A grandchild that leaves the process group is still adopted, killed, and reaped."""
    pid_file = tmp_path / "child.pid"
    script = _SPAWN_GRANDCHILD.format(
        extra=", start_new_session=True", pid_file=str(pid_file), tail="time.sleep(60)"
    )
    adapter = ExternalCommandAdapter(
        [sys.executable, "-B", "-c", script],
        model_name="escaping-cli",
        timeout_seconds=1.5,
    )
    with pytest.raises(ModelAdapterError, match="timed out"):
        adapter.propose(_make_problem(), "none")
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    if sys.platform.startswith("linux"):
        assert _pid_gone(child_pid)
    else:  # pragma: no cover - no subreaper outside Linux; best effort only
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(child_pid, signal.SIGKILL)
        assert _wait_pid_gone(child_pid)


@posix_only
def test_external_command_normal_exit_reaps_background_grandchild(tmp_path: Path) -> None:
    """A command that exits while a background grandchild lingers returns promptly."""
    pid_file = tmp_path / "child.pid"
    payload = json.dumps({"hypothesis": "h", "patch_diff": ""})
    script = _SPAWN_GRANDCHILD.format(
        extra="", pid_file=str(pid_file), tail=f"print({payload!r}, flush=True)"
    )
    adapter = ExternalCommandAdapter(
        [sys.executable, "-B", "-c", script],
        model_name="leaky-cli",
        timeout_seconds=30.0,
    )
    started = time.monotonic()
    proposal = adapter.propose(_make_problem(), "none")
    assert time.monotonic() - started < 15.0
    assert proposal.hypothesis == "h"
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _pid_gone(child_pid)


@posix_only
def test_external_command_preserves_exit_code_and_missing_executable(tmp_path: Path) -> None:
    script = "import sys; sys.stderr.write('boom'); sys.exit(7)"
    adapter = ExternalCommandAdapter([sys.executable, "-c", script], timeout_seconds=10.0)
    with pytest.raises(ModelAdapterError, match="code 7"):
        adapter.propose(_make_problem(), "none")

    missing = ExternalCommandAdapter([str(tmp_path / "no-such-cli")], timeout_seconds=10.0)
    with pytest.raises(
        ModelAdapterError, match=r"Failed to execute external command: FileNotFoundError"
    ):
        missing.propose(_make_problem(), "none")


@posix_only
def test_external_command_passes_env_and_cwd(tmp_path: Path) -> None:
    script = (
        "import json, os; "
        "print(json.dumps({'hypothesis': os.environ['SWARMLAB_ENV_PROBE'] + '|' + os.getcwd(), "
        "'patch_diff': ''}))"
    )
    adapter = ExternalCommandAdapter(
        [sys.executable, "-c", script],
        timeout_seconds=10.0,
        cwd=tmp_path,
        env={**os.environ, "SWARMLAB_ENV_PROBE": "probe-ok"},
    )
    proposal = adapter.propose(_make_problem(), "none")
    assert proposal.hypothesis == f"probe-ok|{tmp_path.resolve()}"


def test_external_command_errors_are_scrubbed_and_bounded() -> None:
    secret = "sk-" + "stderrleak1234567890abcdef"
    script = (
        "import sys; "
        f"sys.stderr.write('auth failed for {secret} at {_HOME}alice/.cfg ' + 'x' * 5000); "
        "sys.exit(3)"
    )
    adapter = ExternalCommandAdapter([sys.executable, "-c", script], timeout_seconds=10.0)
    with pytest.raises(ModelAdapterError) as excinfo:
        adapter.propose(_make_problem(), "none")
    message = str(excinfo.value)
    assert "code 3" in message
    assert secret not in message
    assert _HOME + "alice" not in message
    assert len(message) < 500

    step_secret = "gh" + "p_" + "StepInputLeak0123456789"
    bad_steps = json.dumps(
        {
            "hypothesis": "h",
            "patch_diff": "",
            "steps": [{"step_index": step_secret, "tool_name": "", "input_summary": 1}],
        }
    )
    step_adapter = ExternalCommandAdapter(
        [sys.executable, "-c", f"print({bad_steps!r})"], timeout_seconds=10.0
    )
    with pytest.raises(ModelAdapterError, match="Invalid step 0") as step_exc:
        step_adapter.propose(_make_problem(), "none")
    assert step_secret not in str(step_exc.value)
    assert step_exc.value.__cause__ is None


def test_extract_json_requires_whole_response() -> None:
    good = '{"hypothesis": "h", "patch_diff": ""}'
    assert parse_proposal_json(good) == ("h", "")
    assert parse_proposal_json(f"```json\n{good}\n```") == ("h", "")
    assert parse_proposal_json(f"```\n{good}\n```") == ("h", "")
    for bad in (
        f"Sure, here it is:\n```json\n{good}\n```",
        f"```json\n{good}\n```\nHope that helps",
        f"```json\n{good}\n```\n```json\n{good}\n```",
        f"prefix {good}",
    ):
        with pytest.raises(ModelAdapterError):
            parse_proposal_json(bad)


# Supervisor regression tests. The supervisor runs as a standalone script, so tests
# that need to alter its behaviour run a small launcher that loads it by path, applies
# a patch, and calls ``main``.
_SUBREAPER_PATH = Path(_subreaper.__file__)

_SUPERVISOR_LAUNCHER = """\
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_sr_under_test", {path!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
{patch}
mod.main(sys.argv)
"""


def _leader_exited(pid: int) -> str:
    return "exited"


def _leader_lost(pid: int) -> str:
    return "lost"


def _no_children(exclude: int) -> list[int]:
    return []


def _recorder(sink: list[tuple[int, int]]) -> Callable[[int, int], None]:
    def _record(pgid: int, sig: int) -> None:
        sink.append((pgid, sig))

    return _record


def _waitpid_nothing_ready(pid: int, options: int) -> tuple[int, int]:
    return (0, 0)


class _FakeLibc:
    def prctl(self, *args: int) -> int:
        return -1


def _fake_cdll(*args: object, **kwargs: object) -> _FakeLibc:
    return _FakeLibc()


def _write_launcher(tmp_path: Path, patch_src: str) -> Path:
    launcher = tmp_path / "supervisor_launcher.py"
    launcher.write_text(
        _SUPERVISOR_LAUNCHER.format(path=str(_SUBREAPER_PATH), patch=patch_src),
        encoding="utf-8",
    )
    return launcher


def _open_fd_count() -> int:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    raise AssertionError("no fd directory available")  # pragma: no cover


@posix_only
def test_external_command_embedded_nul_does_not_leak_fds() -> None:
    adapter = ExternalCommandAdapter(
        [sys.executable, "-c", "print('a\x00b')"], timeout_seconds=10.0
    )
    before = _open_fd_count()
    for _ in range(3):
        with pytest.raises(ModelAdapterError, match="Failed to execute external command"):
            adapter.propose(_make_problem(), "none")
    assert _open_fd_count() == before


@posix_only
def test_external_command_cleanup_timeout_is_reported_as_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A descendant that outlives the reap deadline turns a clean exit into a failure."""
    launcher = _write_launcher(
        tmp_path,
        "mod._REAP_DEADLINE_SECONDS = 0.3\nmod._live_children = lambda exclude: []",
    )
    monkeypatch.setattr(model_adapter_module, "_SUBREAPER_SCRIPT", launcher)
    pid_file = tmp_path / "escapee.pid"
    payload = json.dumps({"hypothesis": "h", "patch_diff": ""})
    script = (
        "import subprocess, sys, pathlib; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid)); "
        f"print({payload!r}, flush=True)"
    )
    adapter = ExternalCommandAdapter([sys.executable, "-B", "-c", script], timeout_seconds=30.0)
    try:
        with pytest.raises(ModelAdapterError, match="cleanup timed out"):
            adapter.propose(_make_problem(), "none")
    finally:
        if pid_file.exists():
            child_pid = int(pid_file.read_text(encoding="utf-8"))
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(child_pid, signal.SIGKILL)
            assert _wait_pid_gone(child_pid)


def test_supervisor_reap_deadline_is_not_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """``waitpid`` returning 0 at the deadline is a cleanup timeout, never ECHILD."""
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(_subreaper, "_REAP_DEADLINE_SECONDS", 0.05)
    monkeypatch.setattr(_subreaper, "_TERM_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(_subreaper, "_leader_state", _leader_exited)
    monkeypatch.setattr(_subreaper, "_live_children", _no_children)
    monkeypatch.setattr(_subreaper.os, "killpg", _recorder(killed))
    monkeypatch.setattr(_subreaper.os, "waitpid", _waitpid_nothing_ready)
    status, complete = _subreaper._terminate_and_reap(424242)
    assert status is None
    assert complete is False
    assert killed and all(pgid == 424242 for pgid, _ in killed)


def test_supervisor_never_signals_group_of_lost_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the leader is reaped or ECHILD is seen, its numeric group ID is never signalled."""
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(_subreaper, "_leader_state", _leader_lost)
    monkeypatch.setattr(_subreaper, "_live_children", _no_children)
    monkeypatch.setattr(_subreaper.os, "killpg", _recorder(killed))

    def _echild(pid: int, options: int) -> tuple[int, int]:
        raise ChildProcessError

    monkeypatch.setattr(_subreaper.os, "waitpid", _echild)
    assert _subreaper._signal_owned_group(424242, signal.SIGTERM) is False
    assert _subreaper._terminate_and_reap(424242) == (None, True)
    assert killed == []

    # After the leader is reaped inside the loop, no further group signal is sent.
    killed.clear()
    reaped = iter([(424242, 0)])

    def _reap_leader_then_echild(pid: int, options: int) -> tuple[int, int]:
        try:
            return next(reaped)
        except StopIteration:
            raise ChildProcessError from None

    monkeypatch.setattr(_subreaper, "_leader_state", _leader_exited)
    monkeypatch.setattr(_subreaper, "_TERM_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(_subreaper.os, "waitpid", _reap_leader_then_echild)
    assert _subreaper._terminate_and_reap(424242) == (0, True)
    sent_after_reap = len(killed)
    assert sent_after_reap == 3  # SIGTERM, SIGKILL, one in-loop SIGKILL before the reap


@posix_only
def test_supervisor_handles_inherited_ignored_sigchld(tmp_path: Path) -> None:
    """With SIGCHLD inherited as SIG_IGN, the exit status and reaping stay exact."""
    pid_file = tmp_path / "child.pid"
    script = _SPAWN_GRANDCHILD.format(
        extra=", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL",
        pid_file=str(pid_file),
        tail="sys.exit(7)",
    )
    status_read, status_write = os.pipe()
    starter = (
        "import os, signal, sys; "
        "signal.signal(signal.SIGCHLD, signal.SIG_IGN); "
        "os.execv(sys.executable, sys.argv[1:])"
    )
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                starter,
                sys.executable,
                "-I",
                "-B",
                str(_SUBREAPER_PATH),
                str(status_write),
                sys.executable,
                "-B",
                "-c",
                script,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            pass_fds=(status_write,),
            check=False,
        )
    finally:
        os.close(status_write)
    try:
        status = os.read(status_read, 256)
    finally:
        os.close(status_read)
    assert status == b"X7"
    assert proc.returncode == 7
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    if sys.platform.startswith("linux"):
        assert _pid_gone(child_pid)
    else:  # pragma: no cover - grandchild stays in the group and is killed there
        assert _wait_pid_gone(child_pid)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux subreaper contract")
def test_supervisor_refuses_to_spawn_without_subreaper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _write_launcher(
        tmp_path,
        "def _fail():\n    raise OSError(1, 'denied')\nmod._enable_child_subreaper = _fail",
    )
    monkeypatch.setattr(model_adapter_module, "_SUBREAPER_SCRIPT", launcher)
    marker = tmp_path / "ran.txt"
    script = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')"
    adapter = ExternalCommandAdapter([sys.executable, "-B", "-c", script], timeout_seconds=30.0)
    with pytest.raises(ModelAdapterError, match="could not enable child subreaper"):
        adapter.propose(_make_problem(), "none")
    assert not marker.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux subreaper contract")
def test_enable_child_subreaper_raises_on_prctl_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    monkeypatch.setattr(ctypes, "get_errno", lambda: 1)
    with pytest.raises(OSError):
        _subreaper._enable_child_subreaper()


_IGNORED_SIGCHLD_CALLER = """\
import json, signal, sys
signal.signal(signal.SIGCHLD, signal.SIG_IGN)
from swarmlab.harness import model_adapter as ma
from swarmlab.contracts import ProblemSpec
problem = ProblemSpec.model_validate_json(sys.argv[1])
launcher = sys.argv[2]
assert signal.getsignal(signal.SIGCHLD) is signal.SIG_IGN
results = {}
cases = {
    "ok": ("print(json.dumps({'hypothesis': 'h', 'patch_diff': ''}))", None),
    "exit7": ("import sys; sys.exit(7)", None),
    "exit7_with_output": (
        "import json, sys; print(json.dumps({'hypothesis': 'h', 'patch_diff': ''})); sys.exit(7)",
        None,
    ),
    "sigkill": ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", None),
    "sigterm": ("import os, signal; os.kill(os.getpid(), signal.SIGTERM)", None),
    "supervisor_crash": ("print('never runs')", launcher),
}
for name, (code, script) in cases.items():
    if script is not None:
        ma._SUBREAPER_SCRIPT = ma.Path(script)
    else:
        ma._SUBREAPER_SCRIPT = ma.Path(ma.__file__).with_name("_subreaper.py")
    adapter = ma.ExternalCommandAdapter(
        [sys.executable, "-B", "-c", "import json\\n" + code], timeout_seconds=30.0
    )
    try:
        proposal = adapter.propose(problem, "none")
        results[name] = {"ok": True, "hypothesis": proposal.hypothesis}
    except ma.ModelAdapterError as exc:
        results[name] = {"ok": False, "error": str(exc)}
print(json.dumps(results))
"""


@posix_only
def test_caller_ignoring_sigchld_never_masks_failures_as_success(tmp_path: Path) -> None:
    """A caller with SIGCHLD=SIG_IGN must never see a failed command as rc 0.

    Runs in a fresh interpreter so pytest's own SIGCHLD disposition is untouched.
    The kernel auto-reaps the supervisor there and CPython reports its status as 0,
    so the adapter has to rely on the supervisor's explicit exit record.
    """
    crash_launcher = _write_launcher(tmp_path, "import os\nos._exit(3)")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            _IGNORED_SIGCHLD_CALLER,
            _make_problem().model_dump_json(),
            str(crash_launcher),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    results = json.loads(proc.stdout.strip().splitlines()[-1])

    assert results["ok"] == {"ok": True, "hypothesis": "h"}
    assert results["exit7"]["ok"] is False
    assert "code 7" in results["exit7"]["error"]
    assert results["exit7_with_output"]["ok"] is False
    assert "code 7" in results["exit7_with_output"]["error"]
    assert results["sigkill"]["ok"] is False
    assert f"code -{int(signal.SIGKILL)}" in results["sigkill"]["error"]
    assert results["sigterm"]["ok"] is False
    assert f"code -{int(signal.SIGTERM)}" in results["sigterm"]["error"]
    assert results["supervisor_crash"]["ok"] is False
    assert "without reporting an exit status" in results["supervisor_crash"]["error"]


def test_command_returncode_fails_closed_without_exit_record() -> None:
    returncode = model_adapter_module._command_returncode
    assert returncode("X0", 0) == 0
    assert returncode("X7", 0) == 7
    assert returncode("X7", 7) == 7
    assert returncode("X-9", -9) == -9
    assert returncode("X-9", 137) == -9
    for status in ("", "X", "Xabc", "X7junk", "garbage"):
        with pytest.raises(ModelAdapterError, match="without reporting an exit status"):
            returncode(status, 0)
    with pytest.raises(ModelAdapterError, match="status mismatch"):
        returncode("X0", 3)
    with pytest.raises(ModelAdapterError, match="cleanup timed out"):
        returncode("C", 0)


def test_r6_scrub_bearer_newline_and_long_email_linear() -> None:
    """scrub_text catches newline-split Bearer tokens and >64-char emails in linear time."""
    import time

    from swarmlab.harness.scrub import scrub_pii

    canary = "CANARYabcdefgh12345"
    for payload in (
        f"Bearer\n{canary}",
        f"Bearer\r\n  {canary}",
        f"Authorization: Bearer\n  {canary}",
        f"Authorization: Bearer\n{canary}",
    ):
        scrubbed, count = scrub_text(payload)
        assert count >= 1, f"scrub_text missed {payload!r}"
        assert canary not in scrubbed, f"scrub_text leaked {payload!r} -> {scrubbed!r}"
        assert scrub_text(scrubbed) == (scrubbed, 0)

    # Emails with local parts > 64 chars are redacted (matching cebe1f1) while keeping diff +/- intact.
    long_local = "user_" + ("a" * 80) + ".tag"
    long_email = f"{long_local}@example.org"
    diff_sample = f"+{long_email}\n-{long_email}\n ok {long_email}."
    scrubbed_e, count_e = scrub_text(diff_sample)
    assert count_e == 3
    assert long_local not in scrubbed_e
    assert scrubbed_e == "+[REDACTED:email]\n-[REDACTED:email]\n ok [REDACTED:email]."
    assert scrub_pii(diff_sample) == (scrubbed_e, 3)

    # Linear-time guarantee on pathological inputs.
    t0 = time.monotonic()
    for text in (
        "-a" * 50_000 + "@example.com",
        "a@" * 50_000,
        "Bearer" + " " * 100_000 + "x",
    ):
        _ = scrub_text(text)
    assert time.monotonic() - t0 < 1.0


def test_r7_scrub_emails_valid_start_within_run_and_linear() -> None:
    """Blocker 1: _scrub_emails finds first valid start inside character runs in linear time."""
    import time

    from swarmlab.harness.scrub import scrub_pii

    cases = (
        ("...-jane@example.com", "...-[REDACTED:email]"),
        ("%-jane@example.com", "%-[REDACTED:email]"),
        ("%3C-jane@example.com", "%3C-[REDACTED:email]"),
        ("++--jane@example.com", "++--[REDACTED:email]"),
        ("foo@bar@example.com", "foo@[REDACTED:email]"),
    )
    for raw, expected in cases:
        scrubbed, count = scrub_text(raw)
        assert count == 1, f"scrub_text missed {raw!r}"
        assert "jane@example.com" not in scrubbed and "bar@example.com" not in scrubbed
        assert scrubbed == expected, f"unexpected scrub for {raw!r}: {scrubbed!r}"
        assert scrub_text(scrubbed) == (scrubbed, 0)
        assert scrub_pii(raw) == (expected, 1)
        assert scrub_pii(expected) == (expected, 0)

    # Linear scaling on long non-start prefix runs before an email.
    small = "%3C" * 5_000 + "-jane@example.com"
    large = "%3C" * 20_000 + "-jane@example.com"
    t0 = time.monotonic()
    s_out, s_cnt = scrub_text(small)
    dt_small = max(time.monotonic() - t0, 0.005)
    t1 = time.monotonic()
    l_out, l_cnt = scrub_text(large)
    dt_large = time.monotonic() - t1
    assert s_cnt == 1 and l_cnt == 1
    assert "jane@example.com" not in s_out and "jane@example.com" not in l_out
    assert scrub_text(l_out) == (l_out, 0)
    assert dt_large < 1.0 and (dt_large / dt_small) < 10.0


def test_r8_scrub_emails_class_wrappers_non_emails_and_1mib_linear() -> None:
    """R8 Blocker 2: class-level email scrubbing, non-email @ preservation, and 1 MiB O(N)."""
    import time

    from swarmlab.harness.scrub import scrub_pii

    # All reported survivors plus broader wrapper/suffix class must be scrubbed.
    email_cases = (
        ("_jane@example.com_", "_[REDACTED:email]_"),
        ("...jane@example.com", "...[REDACTED:email]"),
        ("%3Cjane@example.com%3E", "%3C[REDACTED:email]%3E"),
        ("jane@example.com_2026", "[REDACTED:email]_2026"),
        ("__jane@example.com__", "__[REDACTED:email]__"),
        (".jane@example.com.", ".[REDACTED:email]."),
        ("foo..jane@example.com", "foo..[REDACTED:email]"),
        ("%22jane@example.com%22", "%22[REDACTED:email]%22"),
        ("mailto%3Ajane@example.com", "mailto%3A[REDACTED:email]"),
        ("jane%2Btag@example.com", "[REDACTED:email]"),
        ("jane@example.com_backup", "[REDACTED:email]_backup"),
        ("jane@example.com+meta", "[REDACTED:email]+meta"),
        ("jane@example.com-note", "[REDACTED:email]-note"),
        ("jane@example.com/profile", "[REDACTED:email]/profile"),
        # Non-git username with `:owner/repo` and bare `git@example.com` still redact.
        ("alice@example.com:org/repo", "[REDACTED:email]:org/repo"),
        ("git@example.com", "[REDACTED:email]"),
    )
    for raw, expected in email_cases:
        out_t, cnt_t = scrub_text(raw)
        out_p, cnt_p = scrub_pii(raw)
        assert cnt_t == 1 and cnt_p == 1, f"missed {raw!r}: {out_t!r}"
        assert out_t == expected and out_p == expected, f"{raw!r} -> {out_t!r} != {expected!r}"
        assert "jane@example.com" not in out_t and "alice@example.com" not in out_t
        assert scrub_text(out_t) == (out_t, 0)
        assert scrub_pii(out_p) == (out_p, 0)

    # Ordinary non-email uses of `@` stay intact.
    non_emails = (
        "@dataclass\ndef f(): pass",
        "@pytest.mark.parametrize('x', [1, 2])",
        "@app.route('/v1/health')",
        "import type { Foo } from '@types/node';",
        "npm install @scope/pkg.js @babel/core",
        "lodash@4.17.21 react@18.2.0 pkg@1.0.0-alpha.1 actions/checkout@v4 tool@latest",
        "git clone git@example.com:org/repo.git",
        "remote = git@example.com:group/sub/project.git",
    )
    for raw in non_emails:
        assert scrub_text(raw) == (raw, 0), f"false positive on {raw!r}"
        assert scrub_pii(raw) == (raw, 0), f"scrub_pii false positive on {raw!r}"

    # Linear-time scaling on 1 MiB adversarial inputs.
    adversarial_1mib = (
        ("dots_1mib", "." * 1_048_576 + "jane@example.com", 1),
        ("pct_1mib", "%3C" * 349_525 + "jane@example.com%3E", 1),
        ("uscore_1mib", "_" * 1_048_576 + "jane@example.com_2026", 1),
        ("at_1mib", "a@" * 524_288, 0),
    )
    t_total = time.monotonic()
    for label, payload, expected_cnt in adversarial_1mib:
        t0 = time.monotonic()
        cleaned, cnt = scrub_text(payload)
        dt = time.monotonic() - t0
        assert cnt == expected_cnt, f"{label}: expected {expected_cnt}, got {cnt}"
        assert "jane@example.com" not in cleaned
        assert dt < 2.0, f"{label}: too slow ({dt:.2f}s)"
    assert time.monotonic() - t_total < 4.0
