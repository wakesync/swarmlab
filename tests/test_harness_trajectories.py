"""Tests for Layer 1B model adapters, scrubbing, trajectories, and ResearchLoop."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import sys
import urllib.error
import urllib.request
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
    build_trajectory,
    compute_reward_scalar,
    parse_proposal_json,
    scrub_text,
    scrub_trajectory,
)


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

    with patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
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

    with patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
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
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"overloaded"),
        )

    with (
        patch.object(urllib.request, "urlopen", side_effect=_raise_http),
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


def test_scrub_text_all_secret_and_pii_patterns() -> None:
    # Construct synthetic test tokens dynamically to avoid tripping static secret scanners.
    openai_key = "sk-" + "a1b2c3d4e5f6g7h8i9j0"
    ant_key = "sk-" + "ant-" + "api03-abcdefgh12345678"
    gh_pat = "ghp_" + "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7R8"
    gh_oauth = "gho_" + "Z9Y8X7W6V5U4T3S2R1Q0P9O8N7M6L5K4J3I2"
    gh_fine = "github_pat_" + "11ABCDEFG0123456789_xyz987654321"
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
    linux_path = "/home/alice/projects/bench/src/kernel.py"
    macos_path = "/Users/bob.dev/work/notes.txt"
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
        "/home/alice",
        "/Users/bob.dev",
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
    secret_tok = "ghp_" + "9876543210ABCDEFGH"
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
                input_summary="/home/alice/repo/config.py",
                output_summary=f"token={secret_tok} contact=dev@example.org",
                exit_code=0,
                duration_ms=5,
            ),
        ),
        patch_diff=f"+KEY = '{secret_tok}'\n+# from /Users/bob/tmp\n",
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
    assert "/Users/bob" not in cleaned.patch_diff
    assert "/home/alice" not in cleaned.steps[0].input_summary
    assert secret_tok not in cleaned.steps[0].output_summary
    assert "dev@example.org" not in cleaned.steps[0].output_summary
    assert "[REDACTED:github_token]" in cleaned.patch_diff
    assert "[REDACTED:home_path]" in cleaned.steps[0].input_summary


def test_reward_scalar_and_trajectory_export_rlvr_and_dpo(tmp_path: Path) -> None:
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 0.35), 1.35)
    assert math.isclose(compute_reward_scalar(Verdict.PASS, 0.0), 0.25)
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

    prompt_with_path = "Optimize /home/alice/repo/src/kernel.py"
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
    assert math.isclose(t_win.reward_scalar, 1.40)
    assert math.isclose(t_pass_flat.reward_scalar, 0.25)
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
    pair_count = TrajectoryExporter.export_preference_pairs_jsonl(all_records, dpo_path)
    # Expected pairs on (prob-1, sha11111):
    # 1. (t_win 1.40 vs t_fail 0.0) -> margin 1.40
    # 2. (t_win 1.40 vs t_pass_flat 0.25) -> margin 1.15
    # 3. (t_pass_flat 0.25 vs t_fail 0.0) -> margin 0.25
    # t_other_sha (sha22222) must NOT be paired with sha11111.
    assert pair_count == 3
    pairs = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines()]
    expected_margins = [1.40, 1.15, 0.25]
    assert len(pairs) == len(expected_margins)
    for pair_row, expected_margin in zip(pairs, expected_margins, strict=True):
        assert math.isclose(float(pair_row["reward_margin"]), expected_margin)
    assert pairs[0]["chosen_patch"] == "+win_patch\n"
    assert pairs[0]["rejected_patch"] == "+fail_patch\n"
    assert pairs[0]["prompt_sha256"] == expected_prompt_sha
    assert pairs[0]["problem_id"] == "prob-1"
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
    assert math.isclose(outcomes[0].trajectory.reward_scalar, 1.15)
    assert math.isclose(outcomes[1].trajectory.reward_scalar, 0.0)
    assert math.isclose(outcomes[2].trajectory.reward_scalar, 0.25)
    assert math.isclose(outcomes[3].trajectory.reward_scalar, 0.25)
    assert math.isclose(outcomes[4].trajectory.reward_scalar, 1.20)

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
