"""Harness policy, RSI gates, proposer firewall, archive, wiring and runner."""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import sys
import urllib.error
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from email.message import Message as Headers
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from swarmlab.cluster.fleet_runner import build_parser, config_from_args
from swarmlab.cluster.gateway_lease import GatewayChatClient, GatewaySlotLease
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    DEFAULT_HARNESS_POLICY,
    HarnessPolicy,
    canonical_sha256,
    load_harness_policy,
    save_harness_policy_atomic,
)
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatCompletion,
    LiveMicroVMAgent,
    LLMClientError,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    build_live_system_prompt,
)
from swarmlab.rsi.harness_rsi import (
    CPU_PACK,
    TICKET_PACK,
    HoldoutGateResult,
    PairedGateResult,
    RSIArchive,
    RSIGateConfig,
    RSIGenerationRecord,
    Split,
    TaskObservation,
    append_line,
    build_proposer_messages,
    evaluate_holdout_gate,
    evaluate_train_gate,
    paired_randomization_test,
    parse_candidate_proposals,
    score_observation,
)
from test_run1_staging import _fleet_args
from test_two_stage_witness import ScriptedChatClient, StubWorker, _make_problem, _tool_turn

ROOT = Path(__file__).resolve().parents[1]
CONFIG = RSIGateConfig()
CANDIDATE = HarnessPolicy(planning_mode="profile_first")


def _load_runner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_harness_rsi", ROOT / "scripts/run_harness_rsi.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


runner = _load_runner()
approx = cast(Callable[[object], Any], vars(pytest)["approx"])


def _arm(
    policy: HarnessPolicy,
    scores: Sequence[float],
    *,
    split: Split = "train",
    pack: str = CPU_PACK,
    errors: int = 0,
) -> list[TaskObservation]:
    return [
        TaskObservation(
            pack=pack,
            task_id=f"{split}-task-{i}",
            seed=0,
            split=split,
            policy_id=policy.policy_id,
            passed=score > 0 and i >= errors,
            turns=1,
            cost_usd=0.0,
            latency_s=1.0,
            error="infra" if i < errors else "",
            score=score if i >= errors else 0.0,
        )
        for i, score in enumerate(scores)
    ]


def _train(delta: float = 0.5, n: int = 8) -> PairedGateResult:
    return evaluate_train_gate(
        _arm(DEFAULT_HARNESS_POLICY, [1.0] * n), _arm(CANDIDATE, [1.0 + delta] * n), CONFIG
    )


def _holdout(delta: float = 0.0) -> HoldoutGateResult:
    return evaluate_holdout_gate(
        _arm(DEFAULT_HARNESS_POLICY, [1.0] * 4, split="held_out"),
        _arm(CANDIDATE, [1.0 + delta] * 4, split="held_out"),
        CONFIG,
    )


def _record(**changes: Any) -> RSIGenerationRecord:
    fields: dict[str, Any] = {
        "generation": 0,
        "name": "profile",
        "incumbent_policy_id": DEFAULT_HARNESS_POLICY.policy_id,
        "candidate_policy_id": CANDIDATE.policy_id,
        "candidate_policy": CANDIDATE,
        "train_gate": _train(),
        **changes,
    }
    return RSIGenerationRecord(**fields)


# ---------------------------------------------------------------------------
# Policy schema and files
# ---------------------------------------------------------------------------


def test_policy_id_is_content_addressed_and_model_is_frozen() -> None:
    policy = DEFAULT_HARNESS_POLICY
    assert policy.policy_id == "hp-" + canonical_sha256(policy.model_dump(mode="json"))[:16]
    assert policy.policy_id == HarnessPolicy().policy_id != CANDIDATE.policy_id
    with pytest.raises(ValidationError):
        cast(Any, policy).max_turns = 3


@pytest.mark.parametrize(
    "fields",
    [
        {"unknown": 1},
        {"temperature": math.nan},
        {"temperature": 1.3},
        {"refinement_turns": 1},
        {"escalate_model_on_stall": True, "escalation_turn": 7},
        {"system_strategy": "a\x00b"},
        {"system_strategy": "a\x1bb"},
        {"system_strategy": "a\rb"},
        {"system_strategy": "\ud800"},
        {"system_strategy": "x" * 2001},
        {"max_turns": 0},
        {"tool_output_bytes": 1023},
        {"max_tokens": 16385},
        {"schema_version": "v2"},
    ],
)
def test_policy_rejects_invalid_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        HarnessPolicy(**fields)


def test_policy_accepts_boundaries() -> None:
    HarnessPolicy(system_strategy="a\n\tb", continue_after_pass=True, refinement_turns=6)
    HarnessPolicy(escalate_model_on_stall=True, escalation_turn=6, max_turns=6)


def test_policy_save_keeps_rollback_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "new" / "policy.json"
    assert save_harness_policy_atomic(path, DEFAULT_HARNESS_POLICY) is None
    backup = save_harness_policy_atomic(path, CANDIDATE)
    assert backup == path.with_name("policy.json.bak")
    assert backup is not None
    assert load_harness_policy(path) == CANDIDATE
    assert load_harness_policy(backup) == DEFAULT_HARNESS_POLICY
    # Saving the same policy again must not destroy the rollback point.
    assert save_harness_policy_atomic(path, CANDIDATE) is None
    assert load_harness_policy(backup) == DEFAULT_HARNESS_POLICY
    assert sorted(p.name for p in path.parent.iterdir()) == ["policy.json", "policy.json.bak"]


def test_policy_failed_replace_keeps_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "policy.json"
    save_harness_policy_atomic(path, DEFAULT_HARNESS_POLICY)
    real = os.replace

    def fail(src: Path, dst: Path) -> None:
        if dst == path:
            raise OSError("disk")
        real(src, dst)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk"):
        save_harness_policy_atomic(path, CANDIDATE)
    assert load_harness_policy(path) == DEFAULT_HARNESS_POLICY
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(
    "raw",
    [
        b'{"temperature": NaN}',
        b'{"temperature": Infinity}',
        b'{"max_turns": 3, "max_turns": 4}',
        b'{"max_turns": "3"}',
        b"[]",
        b"\xff",
        b"[" * 60_000,
        b" " * 70_000,
    ],
)
def test_policy_loader_rejects_bad_content(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "policy.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_harness_policy(path)


def test_policy_files_refuse_links_fifos_and_absence(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    save_harness_policy_atomic(real / "p.json", DEFAULT_HARNESS_POLICY)
    (tmp_path / "dir").symlink_to(real)
    (tmp_path / "file.json").symlink_to(real / "p.json")
    os.mkfifo(tmp_path / "fifo.json")
    for path in (tmp_path / "dir/p.json", tmp_path / "file.json", tmp_path / "fifo.json"):
        with pytest.raises(ValueError):
            load_harness_policy(path)
        with pytest.raises(ValueError):
            save_harness_policy_atomic(path, CANDIDATE)
    with pytest.raises(ValueError, match="does not exist"):
        load_harness_policy(tmp_path / "none.json")
    (real / "p.json.bak").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="symlink"):
        save_harness_policy_atomic(real / "p.json", CANDIDATE)
    assert load_harness_policy(real / "p.json") == DEFAULT_HARNESS_POLICY


# ---------------------------------------------------------------------------
# Scoring and statistics
# ---------------------------------------------------------------------------


def _score(pack: str = CPU_PACK, **changes: Any) -> float:
    fields: dict[str, Any] = {"passed": True, "speedup": 3.0, "turns": 1, "cost_usd": 0.0}
    return score_observation(pack, **{**fields, **changes}, config=CONFIG)


def test_score_observation() -> None:
    assert _score() == approx(1 + math.log1p(3))
    assert _score(turns=3, cost_usd=2.0) == approx(1 + math.log1p(3) - 0.06 - 0.10)
    assert _score(speedup=1e9) == _score(speedup=1000.0)
    assert _score(TICKET_PACK, speedup=None) == 1.0
    assert _score(TICKET_PACK, speedup=None, turns=100) == 0.0
    assert _score(passed=False) == _score(speedup=None) == _score(speedup=-1.0) == 0.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["speedup", "turns", "cost_usd"])
@pytest.mark.parametrize("passed", [True, False])
def test_score_rejects_non_finite(field: str, bad: float, passed: bool) -> None:
    with pytest.raises(ValueError, match="finite"):
        _score(CPU_PACK, **cast(dict[str, Any], {field: bad, "passed": passed}))


def test_randomization_exact_matches_enumeration() -> None:
    deltas = [0.5, -0.2, 0.3, 0.1, 0.0, 0.7]
    nonzero = [d for d in deltas if d]
    signs = list(itertools.product((1, -1), repeat=len(nonzero)))
    hits = sum(
        sum(s * d for s, d in zip(row, nonzero, strict=True)) >= sum(nonzero) - 1e-9
        for row in signs
    )
    assert paired_randomization_test(deltas) == hits / len(signs)
    assert paired_randomization_test([1.0] * 8) == 1 / 256
    # Repeated decimals sum differently by order, but every tie still counts.
    assert paired_randomization_test([0.1] * 16) == 1 / 2**16


def test_randomization_monte_carlo_is_seeded_and_never_zero() -> None:
    deltas = [0.1 + i / 100 for i in range(17)]
    p = paired_randomization_test(deltas, seed=7, samples=500)
    assert p == paired_randomization_test(deltas, seed=7, samples=500) >= 1 / 501
    noise = [(-1) ** i * 0.1 for i in range(20)] + [0.05]
    assert 0.2 < paired_randomization_test(noise, samples=2000) < 0.8


def test_randomization_degenerate_inputs() -> None:
    assert paired_randomization_test([]) == paired_randomization_test([0.0] * 9) == 1.0
    assert paired_randomization_test([-1.0] * 9) == paired_randomization_test([1.0, -1.0]) == 1.0
    with pytest.raises(ValueError, match="finite"):
        paired_randomization_test([math.nan])
    with pytest.raises(ValueError, match="samples"):
        paired_randomization_test([1.0], samples=0)


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def test_train_gate_promotes_a_clear_win() -> None:
    gate = _train()
    assert (gate.verdict, gate.n_pairs, gate.nonzero_pairs) == ("PROMOTE", 8, 8)
    assert gate.mean_delta == approx(0.5) and gate.p_value == 1 / 256


@pytest.mark.parametrize(
    ("candidate", "verdict"),
    [
        ([1.5] * 7, "INSUFFICIENT_DATA"),
        ([1.5] * 3 + [1.0] * 5, "INSUFFICIENT_DATA"),
        ([1.01] * 8, "REJECT"),
        ([0.5] * 8, "REJECT"),
        ([3.0, 3.0, 3.0, 3.0, 0.1, 0.1, 0.1, 0.1], "REJECT"),
    ],
)
def test_train_gate_refusals(candidate: list[float], verdict: str) -> None:
    left = _arm(DEFAULT_HARNESS_POLICY, [1.0] * len(candidate))
    gate = evaluate_train_gate(left, _arm(CANDIDATE, candidate), CONFIG)
    assert gate.verdict == verdict and gate.reasons


def test_train_gate_rejects_candidate_errors_and_pack_regression() -> None:
    base = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 12)
    errors = evaluate_train_gate(base, _arm(CANDIDATE, [9.0] * 12, errors=2), CONFIG)
    assert errors.verdict == "REJECT" and "error rate" in " ".join(errors.reasons)

    left = base + _arm(DEFAULT_HARNESS_POLICY, [1.0] * 4, pack=TICKET_PACK)
    right = _arm(CANDIDATE, [3.0] * 12) + _arm(CANDIDATE, [0.95] * 4, pack=TICKET_PACK)
    packs = evaluate_train_gate(left, right, CONFIG)
    assert packs.verdict == "REJECT"
    assert packs.reasons == (f"pack {TICKET_PACK} regressed by 0.0500",)


def test_incumbent_errors_never_become_candidate_wins() -> None:
    left = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 8, errors=8)
    gate = evaluate_train_gate(left, _arm(CANDIDATE, [1.0] * 8), CONFIG)
    assert gate.verdict != "PROMOTE" and gate.mean_delta == 0.0
    left = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 12, errors=2)
    gate = evaluate_train_gate(left, _arm(CANDIDATE, [2.0] * 12), CONFIG)
    assert gate.verdict == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("gate", [evaluate_train_gate, evaluate_holdout_gate])
def test_gates_reject_malformed_evidence(gate: Callable[..., object]) -> None:
    split: Split = "train" if gate is evaluate_train_gate else "held_out"
    other: Split = "held_out" if split == "train" else "train"
    left = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 8, split=split)
    right = _arm(CANDIDATE, [2.0] * 8, split=split)
    mixed = [*right[:7], right[7].model_copy(update={"policy_id": "hp-other"})]
    infinite = [*right[:7], right[7].model_copy(update={"score": math.inf})]
    cases = [
        (left, right[:7], "matched"),
        (left, [*right, right[0]], "duplicate"),
        (left, mixed, "single policy_id"),
        (left, infinite, "finite"),
        (left, _arm(CANDIDATE, [2.0] * 8, split=other), "expected only"),
        (_arm(DEFAULT_HARNESS_POLICY, [1.0] * 8, split=other), right, "expected only"),
    ]
    for a, b, message in cases:
        with pytest.raises(ValueError, match=message) as caught:
            gate(a, b, CONFIG)
        assert "task-" not in str(caught.value)


def test_holdout_gate_fails_closed() -> None:
    assert _holdout().verdict == "PASS"
    assert _holdout(-0.001).verdict == "FAIL"
    base = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 4, split="held_out")
    good = _arm(CANDIDATE, [9.0] * 4, split="held_out")
    errored = _arm(CANDIDATE, [9.0] * 4, split="held_out", errors=1)
    assert evaluate_holdout_gate(base, errored, CONFIG).verdict == "FAIL"
    blind = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 4, split="held_out", errors=1)
    assert evaluate_holdout_gate(blind, good, CONFIG).verdict == "FAIL"
    # One pack cannot pay for another.
    left = base + _arm(DEFAULT_HARNESS_POLICY, [1.0], split="held_out", pack=TICKET_PACK)
    right = good + _arm(CANDIDATE, [0.9], split="held_out", pack=TICKET_PACK)
    assert evaluate_holdout_gate(left, right, CONFIG).verdict == "FAIL"
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_holdout_gate([], [], CONFIG)


def test_holdout_result_carries_no_task_or_error_text() -> None:
    text = evaluate_holdout_gate(
        _arm(DEFAULT_HARNESS_POLICY, [1.0] * 4, split="held_out"),
        _arm(CANDIDATE, [1.0] * 4, split="held_out", errors=1),
        CONFIG,
    ).model_dump_json()
    assert "task-" not in text and "infra" not in text


# ---------------------------------------------------------------------------
# Proposer
# ---------------------------------------------------------------------------


def test_proposer_refuses_held_out_observations() -> None:
    observations = _arm(DEFAULT_HARNESS_POLICY, [1.0] * 3)
    observations += _arm(DEFAULT_HARNESS_POLICY, [1.0], split="held_out")
    with pytest.raises(ValueError, match="train observations"):
        build_proposer_messages(DEFAULT_HARNESS_POLICY, [], observations)


def test_proposer_context_has_evidence_but_no_held_out_numbers() -> None:
    holdout = _holdout(-0.4321)
    messages = build_proposer_messages(
        DEFAULT_HARNESS_POLICY,
        [
            _record(name="dead-end", holdout_gate=holdout),
            _record(name="winner", holdout_gate=_holdout(), promoted=True),
        ],
        _arm(DEFAULT_HARNESS_POLICY, [0.0, 2.0, 2.0]),
        num_candidates=3,
    )
    text = str(messages[1]["content"])
    context = json.JSONDecoder().raw_decode(text)[0]
    assert context["weakest_or_most_variable_train_tasks"][0]["task"] == "train-task-0"
    assert context["weakest_or_most_variable_train_tasks"][0]["failures"] == 1
    assert [r["name"] for r in context["promoted_before"]] == ["winner"]
    (dead,) = context["dead_ends"]
    assert dead["holdout_verdict"] == "FAIL"
    assert dead["differs_from_incumbent"] == {"planning_mode": "profile_first"}
    assert "0.4321" not in text and "0.5679" not in text and "exactly 3" in text


def _parse(text: str, seen: set[str] | None = None, **kwargs: Any) -> list[tuple[str, Any]]:
    return parse_candidate_proposals(text, DEFAULT_HARNESS_POLICY, seen or set(), **kwargs)


@pytest.mark.parametrize("wrap", ["{}", "Sure:\n```json\n{}\n```\nDone.", "Result: {} ok"])
def test_proposals_parse_raw_fenced_and_embedded(wrap: str) -> None:
    body = json.dumps({"candidates": [{"name": "p", "patch": {"planning_mode": "profile_first"}}]})
    assert _parse(wrap.replace("{}", body)) == [("p", CANDIDATE)]


def test_proposals_skip_invalid_duplicate_and_noop_entries() -> None:
    patches: list[object] = [
        {"max_turns": 6},
        {"nope": 1},
        {"max_turns": "4"},
        {"refinement_turns": 2},
        {"system_strategy": "\ud800"},
        {},
        [],
        {"max_turns": 4},
        {"max_turns": 4},
        {"max_turns": 5},
        {"max_turns": 7},
    ]
    items = [{"name": "bad\nname", "patch": p} for p in patches]
    text = json.dumps([None, 3, {"name": "x"}, *items])
    found = _parse(text, {HarnessPolicy(max_turns=5).policy_id})
    assert [p.max_turns for _, p in found] == [4, 7]
    assert all(name == "bad-name" for name, _ in found)
    assert len(_parse(text, max_candidates=1)) == 1


@pytest.mark.parametrize("text", ["", "no json", "{", '{"candidates": 3}', "[" * 100_000, "null"])
def test_proposals_survive_garbage(text: str) -> None:
    assert _parse(text) == []


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------


def _archive(tmp_path: Path, **kwargs: Any) -> RSIArchive:
    archive = RSIArchive(tmp_path / "state", **kwargs)
    archive.initialize_incumbent(DEFAULT_HARNESS_POLICY)
    return archive


def test_archive_promotes_and_keeps_rollback(tmp_path: Path) -> None:
    live = tmp_path / "live.json"
    save_harness_policy_atomic(live, DEFAULT_HARNESS_POLICY)
    archive = _archive(tmp_path, live_policy_out=live)
    archive.promote_incumbent(CANDIDATE, train_gate=_train(), holdout_gate=_holdout())
    for path in (archive.incumbent_path, live):
        assert load_harness_policy(path) == CANDIDATE
        assert load_harness_policy(path.with_name(path.name + ".bak")) == DEFAULT_HARNESS_POLICY
    assert archive.initialize_incumbent(DEFAULT_HARNESS_POLICY) == CANDIDATE


def test_archive_refuses_promotion_without_matching_evidence(tmp_path: Path) -> None:
    live = tmp_path / "live.json"
    archive = _archive(tmp_path, live_policy_out=live)
    other = HarnessPolicy(max_turns=9)
    cases: list[tuple[HarnessPolicy, PairedGateResult, HoldoutGateResult | None, str]] = [
        (CANDIDATE, _train(-0.5), _holdout(), "train gate"),
        (CANDIDATE, _train(n=7), _holdout(), "train gate"),
        (CANDIDATE, _train(), None, "holdout gate is required"),
        (CANDIDATE, _train(), _holdout(-1.0), "holdout gate failed"),
        (other, _train(), _holdout(), "other policies"),
    ]
    for policy, train, holdout, message in cases:
        with pytest.raises(ValueError, match=message):
            archive.promote_incumbent(policy, train_gate=train, holdout_gate=holdout)
    assert archive.load_incumbent() == DEFAULT_HARNESS_POLICY and not live.exists()

    relaxed = RSIArchive(tmp_path / "state", config=RSIGateConfig(require_holdout=False))
    with pytest.raises(ValueError, match="holdout gate failed"):
        relaxed.promote_incumbent(CANDIDATE, train_gate=_train(), holdout_gate=_holdout(-1.0))
    relaxed.promote_incumbent(CANDIDATE, train_gate=_train())
    # The same evidence is stale once the incumbent has changed.
    with pytest.raises(ValueError, match="other policies"):
        relaxed.promote_incumbent(CANDIDATE, train_gate=_train())


def test_archive_restores_incumbent_when_live_write_fails(tmp_path: Path) -> None:
    live = tmp_path / "live.json"
    archive = _archive(tmp_path, live_policy_out=live)
    live.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="symlink"):
        archive.promote_incumbent(CANDIDATE, train_gate=_train(), holdout_gate=_holdout())
    assert archive.load_incumbent() == DEFAULT_HARNESS_POLICY


def test_archive_log_round_trip_torn_tail_and_corruption(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    assert archive.records() == []
    first, second = _record(), _record(generation=1, holdout_gate=_holdout(), promoted=True)
    archive.append(first)
    with archive.archive_path.open("ab") as handle:
        handle.write(b'{"torn')
    assert archive.records() == [first]
    archive.append(second)
    assert archive.records() == [first, second]
    assert archive.seen_policy_ids() == {DEFAULT_HARNESS_POLICY.policy_id, CANDIDATE.policy_id}
    with archive.archive_path.open("ab") as handle:
        handle.write(b"{}\n")
    with pytest.raises(ValueError):
        archive.records()


def test_archive_refuses_links_and_collisions(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    archive.archive_path.symlink_to(tmp_path / "target")
    with pytest.raises(ValueError, match="symlink"):
        archive.append(_record())
    with pytest.raises(ValueError, match="symlink"):
        archive.records()
    assert not (tmp_path / "target").exists()
    (tmp_path / "link").symlink_to(tmp_path / "state")
    with pytest.raises(ValueError, match="symlink"):
        RSIArchive(tmp_path / "link")
    with pytest.raises(ValueError, match="archive file"):
        RSIArchive(tmp_path / "state", live_policy_out=tmp_path / "state/incumbent.json")
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises((ValueError, OSError)):
        append_line(tmp_path / "fifo", "x")


def test_record_must_be_consistent() -> None:
    for changes in (
        {"candidate_policy_id": "hp-wrong"},
        {"incumbent_policy_id": "hp-wrong"},
        {"promoted": True, "train_gate": _train(-0.5)},
        {"promoted": True, "holdout_gate": _holdout(-1.0)},
    ):
        with pytest.raises(ValidationError):
            _record(**changes)


# ---------------------------------------------------------------------------
# Live agent and fleet
# ---------------------------------------------------------------------------

PROMPT_POLICY = HarnessPolicy(
    system_strategy="Measure twice.",
    planning_mode="plan_then_edit",
    self_critique_before_submit=True,
    reasoning_effort="high",
)


class EffortClient(ScriptedChatClient):
    def __init__(self, turns: Sequence[ChatCompletion]) -> None:
        super().__init__(turns)
        self.efforts: list[str | None] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatCompletion:
        self.efforts.append(reasoning_effort)
        return super().complete(messages, tools=tools, budget=budget)


def _agent(tmp_path: Path, llm: ScriptedChatClient, policy: HarnessPolicy | None) -> Any:
    problem = _make_problem()
    return LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=cast(RemoteWorkerClient, StubWorker("work", "d-work", problem.base_sha)),
        witness=cast(RemoteWorkerClient, StubWorker("wit", "d-wit", problem.base_sha)),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        harness_policy=policy,
    )


def test_system_prompt_is_unchanged_without_prompt_levers() -> None:
    problem = _make_problem()
    plain = build_live_system_prompt(problem, tool_mode="native")
    for policy in (None, DEFAULT_HARNESS_POLICY):
        assert build_live_system_prompt(problem, tool_mode="native", harness_policy=policy) == plain
    guided = build_live_system_prompt(problem, tool_mode="native", harness_policy=PROMPT_POLICY)
    assert guided.startswith(plain)
    for text in ("Measure twice.", "at most five steps", "review your own change"):
        assert text in guided and text not in plain


@pytest.mark.parametrize(
    ("policy", "effort"),
    [(PROMPT_POLICY, "high"), (DEFAULT_HARNESS_POLICY, None), (None, None)],
)
def test_live_agent_applies_policy(
    tmp_path: Path, policy: HarnessPolicy | None, effort: str | None
) -> None:
    llm = EffortClient([_tool_turn("finish", {"summary": "none"})])
    _agent(tmp_path, llm, policy).run()
    assert llm.efforts == [effort]
    system = str(llm.seen_messages[0][0]["content"])
    assert ("Measure twice." in system) is (policy is PROMPT_POLICY)


def test_live_agent_refuses_a_client_that_would_drop_the_effort(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot send it"):
        _agent(tmp_path, ScriptedChatClient([]), PROMPT_POLICY)


def test_client_payload_reasoning_effort() -> None:
    client = OpenAICompatibleLLMClient("http://127.0.0.1:1/v1", "m", is_free_route=True)
    messages = [{"role": "user", "content": "x"}]
    plain = client.build_payload(messages, None)
    assert "reasoning_effort" not in plain
    assert client.build_payload(messages, None, reasoning_effort="none") == plain
    high = client.build_payload(messages, None, reasoning_effort="high")
    assert high == {**plain, "reasoning_effort": "high"}
    with pytest.raises(ValueError, match="unsupported"):
        client.build_payload(messages, None, reasoning_effort="max")


def test_gateway_client_forwards_or_refuses_effort() -> None:
    lease = GatewaySlotLease("fleet-a", "run", "ep-1", 1, "slot-tok", None, None, nonce="a" * 32)
    inner = EffortClient([_tool_turn("finish", {})])
    client = GatewayChatClient(lease, lambda _token, _headers: inner, retries=0)
    client.complete([], reasoning_effort="low")
    client.complete([])
    assert inner.efforts == ["low", None]
    legacy = GatewayChatClient(
        lease, lambda _token, _headers: ScriptedChatClient([_tool_turn("finish", {})]), retries=0
    )
    with pytest.raises(LLMClientError, match="reasoning_effort"):
        legacy.complete([], reasoning_effort="low")


def test_fleet_cli_policy_defaults_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    path = tmp_path / "policy.json"
    policy = HarnessPolicy(max_turns=9, max_tokens=2048, tool_output_bytes=65536, temperature=0.7)
    save_harness_policy_atomic(path, policy)

    def load(*extra: str) -> tuple[Any, dict[str, object]]:
        config = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, *extra)))
        client = config.llm_factory(0)
        assert isinstance(client, OpenAICompatibleLLMClient)
        return config, client.build_payload([{"role": "user", "content": "x"}], None)

    config, payload = load()
    assert (config.limits.max_turns, config.limits.tool_output_bytes) == (24, 8000)
    assert config.harness_policy is None and payload["max_tokens"] == 4096
    assert "temperature" not in payload

    config, payload = load("--harness-policy", str(path))
    assert config.harness_policy == policy
    assert (config.limits.max_turns, config.limits.tool_output_bytes) == (9, 64_000)
    assert (payload["max_tokens"], payload["temperature"]) == (2048, 0.7)

    flags = ("--max-turns", "24", "--max-tokens", "4096", "--tool-output-bytes", "8000")
    config, payload = load("--harness-policy", str(path), *flags)
    assert (config.limits.max_turns, config.limits.tool_output_bytes) == (24, 8000)
    assert payload["max_tokens"] == 4096
    path.write_text("{")
    with pytest.raises(ValueError):
        load("--harness-policy", str(path))


# ---------------------------------------------------------------------------
# Runner episodes
# ---------------------------------------------------------------------------


def _reply(level: int | None, cost: float = 0.0, meta: dict[str, Any] | None = None) -> Any:
    content = "no code" if level is None else f"```python\nLEVEL = {level}\n```"
    return runner.Reply(content, "because", cost, meta, "req")


class ScriptedChat:
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, tier: str, messages: Sequence[dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append({"tier": tier, "messages": [dict(m) for m in messages], **kwargs})
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _episode(chat: ScriptedChat, pack: str = CPU_PACK, **levers: Any) -> Any:
    return runner.run_episode(
        runner.SmokeTasks().open(pack, "smoke-train-0", Path()),
        HarnessPolicy(**levers),
        0,
        "train",
        chat,
        eval_tier="eval",
        escalate_tier="strong",
        config=CONFIG,
    )


def test_episode_stops_at_first_pass_by_default() -> None:
    chat = ScriptedChat(_reply(2), _reply(9))
    result = _episode(chat)
    assert (result.observation.speedup, result.observation.turns) == (2.0, 1)


def test_episode_refinement_keeps_the_best_candidate() -> None:
    chat = ScriptedChat(_reply(2), _reply(8), _reply(3), _reply(99))
    result = _episode(chat, continue_after_pass=True, refinement_turns=2)
    assert (result.observation.speedup, result.observation.turns) == (8.0, 3)
    assert "+LEVEL = 8" in result.row["diff"]
    # A pass or fail task cannot improve after it passes.
    ticket = _episode(
        ScriptedChat(_reply(1)), TICKET_PACK, continue_after_pass=True, refinement_turns=2
    )
    assert ticket.observation.turns == 1 and ticket.observation.score == 1.0


def test_episode_stall_escalation_and_temperature() -> None:
    chat = ScriptedChat(_reply(None))
    assert _episode(chat, stall_patience=2).observation.turns == 2
    assert {c["tier"] for c in chat.calls} == {"eval"}

    chat = ScriptedChat(_reply(None))
    result = _episode(
        chat,
        escalate_model_on_stall=True,
        escalation_turn=3,
        max_turns=4,
        stall_patience=9,
        temperature=1.0,
        retry_temperature_bump=0.1,
        reasoning_effort="low",
        max_tokens=600,
    )
    assert [c["tier"] for c in chat.calls] == ["eval", "eval", "strong", "strong"]
    assert [c["temperature"] for c in chat.calls] == approx([1.0, 1.1, 1.2, 1.2])
    assert {(c["reasoning_effort"], c["max_tokens"]) for c in chat.calls} == {("low", 600)}
    assert len({c["affinity"] for c in chat.calls}) == 1
    assert result.observation.score == 0.0 and not result.observation.error


def test_episode_router_failure_is_an_error_only_before_a_pass() -> None:
    failure = runner.RouterError("HTTP 502")
    first = _episode(ScriptedChat(failure)).observation
    assert first.error == "HTTP 502" and not first.passed
    later = _episode(
        ScriptedChat(_reply(4), failure), continue_after_pass=True, refinement_turns=2
    ).observation
    assert later.passed and later.speedup == 4.0 and not later.error


def test_opening_and_feedback_levers() -> None:
    task = runner.SmokeTasks().open(CPU_PACK, "smoke-train-0", Path())
    plain = runner.opening_messages(task, HarnessPolicy(turn0_brief_enabled=False))
    assert plain[1]["content"] == task.prompt and "Working method" not in plain[0]["content"]
    guided = runner.opening_messages(task, PROMPT_POLICY)
    assert "Measure twice." in guided[0]["content"] and "Brief:" in guided[1]["content"]

    grade = runner.Grade(False, "failed", None, ({"inputs": [1], "expected": 2},))
    code = "LEVEL = 1\nfor x in y:\n    pass\n"
    marks = {
        "raw": "Turn 1: failed.",
        "diagnostic_diff": "+LEVEL = 1",
        "bottleneck_guided": "nesting depth 1",
        "counterexample_focused": '"expected": 2',
    }
    for style, mark in marks.items():
        text = runner.feedback(task, HarnessPolicy(feedback_style=cast(Any, style)), 1, code, grade)
        assert mark in text
        assert sum(other in text for other in marks.values()) == (1 if style == "raw" else 2)
    huge = HarnessPolicy(feedback_style="diagnostic_diff", tool_output_bytes=1024)
    text = runner.feedback(task, huge, 1, "x = 'é'\n" * 5000, grade)
    assert len(text.encode()) <= 1024 and text.endswith("in one ```python block.")


def test_extract_code_and_hotspots() -> None:
    assert runner.extract_code("```python\na\n```\n```py\nb\n```") == "b\n"
    assert runner.extract_code("none") is None and runner.extract_code("```python\n\n```") is None
    assert runner.extract_code("```python\n'\ud800'\n```") is None
    nested = runner.hotspots("for a in b:\n    c = [d for d in a]\n")
    assert nested.splitlines()[0] == "line 2: comprehension, nesting depth 2"
    assert runner.hotspots("def (") == "The file does not parse."


GREEN = {
    "served_model": "qwen3-32b",
    "provider_model": "qwen3-32b",
    "provider_model_verified": True,
    "rights_class": "open_weight_oss",
}
CLOSED = {**GREEN, "rights_class": "closed_frontier_quarantined"}


@pytest.mark.parametrize(
    ("metas", "lane"),
    [
        ([GREEN, GREEN], "green"),
        ([GREEN, None], "amber"),
        ([None], "amber"),
        ([GREEN, CLOSED], "red"),
    ],
)
def test_exported_rights_lane_fails_closed(metas: list[dict[str, Any] | None], lane: str) -> None:
    replies = [_reply(None, meta=m) for m in metas[:-1]] + [_reply(3, meta=metas[-1])]
    row = _episode(ScriptedChat(*replies)).row
    assert row["data_rights_lane"] == lane and row["swarmlab_meta"] == metas
    assert row["messages"][2]["reasoning_content"] == "because"


# ---------------------------------------------------------------------------
# Router client
# ---------------------------------------------------------------------------


def _call(chat: Any, effort: str = "none") -> Any:
    return chat(
        "tier:x",
        [{"role": "user", "content": "hi"}],
        affinity="a",
        temperature=0.2,
        max_tokens=1000,
        reasoning_effort=effort,
        seed=0,
    )


def _no_sleep(_seconds: float) -> None:
    return None


def _router(
    monkeypatch: pytest.MonkeyPatch, cap: float, *outcomes: Any
) -> tuple[Any, Any, list[dict[str, Any]]]:
    budget = runner.Budget(cap)
    chat = runner.RouterChat(
        "http://127.0.0.1:1/v1", "secret-token", budget, (8.0, 40.0), sleep=_no_sleep
    )
    bodies: list[dict[str, Any]] = []
    queue = list(outcomes)

    def post(body: bytes, affinity: str) -> bytes:
        bodies.append(json.loads(body))
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return json.dumps(outcome).encode()

    monkeypatch.setattr(chat, "_post", post)
    return chat, budget, bodies


def _http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://127.0.0.1", code, "x", Headers(), None)


OK = {
    "id": "r",
    "choices": [{"message": {"content": "ok"}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 1e-9},
}


def test_router_prices_pool_tokens_and_sends_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    chat, budget, bodies = _router(monkeypatch, 1.0, OK, OK)
    assert _call(chat).cost_usd == approx(0.012)
    _call(chat, "high")
    assert "reasoning_effort" not in bodies[0] and bodies[1]["reasoning_effort"] == "high"
    assert budget.spent_usd == approx(0.024)


def test_router_retries_and_charges_ambiguous_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    chat, budget, bodies = _router(monkeypatch, 1.0, _http(429), TimeoutError(), OK)
    reply = _call(chat)
    assert len(bodies) == 3
    # The refused call is free. The timeout may have been billed.
    assert reply.cost_usd == approx(budget.spent_usd) and budget.spent_usd > 0.05
    chat, budget, bodies = _router(monkeypatch, 1.0, _http(403))
    with pytest.raises(runner.RouterError, match="HTTP 403") as caught:
        _call(chat)
    assert "secret-token" not in str(caught.value) and budget.spent_usd == 0.0


def test_router_budget_stops_before_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    chat, budget, bodies = _router(monkeypatch, 0.01, OK)
    with pytest.raises(runner.BudgetExhausted):
        _call(chat)
    assert bodies == [] and budget.spent_usd == 0.0


@pytest.mark.parametrize("url", ["http://example.com/v1", "ftp://127.0.0.1", "https://u:p@h/v1"])
def test_router_refuses_unsafe_urls(url: str) -> None:
    with pytest.raises(ValueError, match="router-url"):
        runner.RouterChat(url, "secret-token", runner.Budget(1), (1.0, 1.0))


# ---------------------------------------------------------------------------
# Loop and CLI
# ---------------------------------------------------------------------------


def _loop(tmp_path: Path, tasks: Any = None, chat: Any = None, cap: float = 1.0) -> Any:
    settings = runner.LoopSettings(
        eval_tier="eval",
        escalate_tier="strong",
        proposer_tiers=("a", "b"),
        seeds=1,
        candidates=2,
        concurrency=4,
        mode="smoke",
    )
    return runner.HarnessRSILoop(
        RSIArchive(tmp_path / "state"),
        tasks or runner.SmokeTasks(),
        chat or runner.smoke_chat,
        runner.Budget(cap),
        settings,
    )


def test_smoke_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = tmp_path / "state"
    live = state / "live.json"
    args = ["--dry-run-smoke", "--state-dir", str(state), "--live-policy-out", str(live)]
    assert runner.main([*args, "--generations", "2"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["promoted"], summary["records"]) == (1, 3)

    records = RSIArchive(state).records()
    assert [r.generation for r in records] == [0, 0, 1]
    assert records[0].promoted and records[0].holdout_verdict == "PASS"
    # Two candidates share one incumbent sample, so alpha is halved.
    assert records[0].train_gate.alpha == 0.025
    assert not records[1].promoted and records[1].holdout_verdict == "NOT_RUN"
    assert load_harness_policy(live) == records[0].candidate_policy
    status = json.loads((state / "status.json").read_text())
    assert status["phase"] == "stopped" and status["promotions"] == 1

    rows = [json.loads(line) for line in (state / "episodes.jsonl").read_text().splitlines()]
    assert rows and all(r["split"] == "train" and r["verified"] for r in rows)
    for path in state.iterdir():
        assert "smoke-held_out" not in path.read_text(), path.name

    # The state directory resumes at the next generation.
    assert runner.main([*args, "--generations", "1"]) == 0
    assert RSIArchive(state).records()[-1].generation == 2


def test_loop_rejects_candidate_that_regresses_on_holdout(tmp_path: Path) -> None:
    class Overfit(runner.SmokeTasks):
        def open(self, pack: str, task_id: str, root: Path, *, allow_held_out: bool = False) -> Any:
            task: Any = runner.SmokeTasks().open(pack, task_id, root, allow_held_out=allow_held_out)
            if "held_out" not in task_id:
                return task

            def grade(source: str) -> Any:
                if "LEVEL = 8" in source:
                    return runner.Grade(False, "held-out detail")
                return task.grade(source)

            return replace(task, grade=grade)

    prompts: list[str] = []

    def chat(tier: str, messages: Any, **kwargs: Any) -> Any:
        if kwargs["affinity"].startswith("hrsi-proposer-"):
            prompts.append(json.dumps(messages))
        return runner.smoke_chat(tier, messages, **kwargs)

    loop = _loop(tmp_path, Overfit(), chat)
    assert loop.run(2) == "generations complete"
    record = loop.archive.records()[0]
    assert record.train_gate.verdict == "PROMOTE" and record.holdout_verdict == "FAIL"
    assert not record.promoted and loop.archive.load_incumbent() == DEFAULT_HARNESS_POLICY
    assert len(prompts) == 2 and "FAIL" in prompts[1]
    assert not any("held_out" in p or "held-out detail" in p for p in prompts)


def test_loop_stops_on_budget_and_keeps_incumbent(tmp_path: Path) -> None:
    def chat(tier: str, messages: Any, **kwargs: Any) -> Any:
        raise runner.BudgetExhausted("budget exhausted")

    loop = _loop(tmp_path, chat=chat)
    assert loop.run(None) == "budget exhausted"
    assert loop.archive.records() == []
    assert loop.archive.load_incumbent() == DEFAULT_HARNESS_POLICY


def test_loop_survives_proposer_failure(tmp_path: Path) -> None:
    tiers: list[str] = []

    def chat(tier: str, messages: Any, **kwargs: Any) -> Any:
        if kwargs["affinity"].startswith("hrsi-proposer-"):
            tiers.append(tier)
            raise runner.RouterError("HTTP 502")
        return runner.smoke_chat(tier, messages, **kwargs)

    assert _loop(tmp_path, chat=chat).run(2) == "generations complete"
    assert tiers == ["a", "b", "b", "a"]


def test_export_refuses_held_out_unverified_and_token(tmp_path: Path) -> None:
    loop = _loop(tmp_path)
    loop._secret = "router-secret"
    good = {"split": "train", "verified": True}
    for bad in (
        {**good, "split": "held_out"},
        {**good, "verified": False},
        {**good, "messages": "router-secret"},
    ):
        with pytest.raises(ValueError):
            loop._export(bad)
    assert not (tmp_path / "state/episodes.jsonl").exists()


def test_cli_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(runner.TOKEN_ENV, raising=False)
    state = ["--state-dir", str(tmp_path / "state")]
    cases = [
        ([*state], "allow-unsandboxed-reason"),
        ([*state, "--allow-unsandboxed-reason", "test"], "router token"),
        ([*state, "--dry-run-smoke", "--live-policy-out", str(tmp_path / "x")], "smoke run"),
    ]
    for argv, message in cases:
        assert runner.main(argv) == 2
        assert message in capsys.readouterr().err
    assert runner.main([*state, "--dry-run-smoke"]) == 0
    monkeypatch.setenv(runner.TOKEN_ENV, "router-secret")
    assert runner.main([*state, "--allow-unsandboxed-reason", "test"]) == 2
    err = capsys.readouterr().err
    assert "live run" in err and "router-secret" not in err


# ---------------------------------------------------------------------------
# Real packs
# ---------------------------------------------------------------------------


def test_pack_tasks_keep_held_out_sealed(tmp_path: Path) -> None:
    tasks = runner.PackTasks(runner.VerifyLanes(1))
    train, held_out = tasks.keys("train"), tasks.keys("held_out")
    assert (len(train), len(held_out)) == (16, 8) and not set(train) & set(held_out)
    for index, (pack, task_id) in enumerate(held_out):
        with pytest.raises(ValueError, match="held"):
            tasks.open(pack, task_id, tmp_path / str(index))


@pytest.mark.slow
def test_pack_tasks_grade_real_candidates(tmp_path: Path) -> None:
    before = os.sched_getaffinity(0)
    tasks = runner.PackTasks(runner.VerifyLanes(1))
    ticket = tasks.open(TICKET_PACK, "query", tmp_path / "ticket")
    broken = ticket.grade(ticket.base)
    assert not broken.passed and broken.counterexamples[0]["suite"] == "regression"
    fixed = ticket.base.replace("parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)")
    assert ticket.grade(fixed).passed
    narrow = ticket.base.replace(
        "return parse_qs(raw)", "return {'x': ['']} if raw == 'x=' else parse_qs(raw)"
    )
    hidden = ticket.grade(narrow)
    assert not hidden.passed and hidden.counterexamples == ()

    cpu = tasks.open(CPU_PACK, "dedup", tmp_path / "cpu", allow_held_out=True)
    fast = "def solve(keys):\n    return list(dict.fromkeys(reversed(keys)))[::-1]\n"
    result = cpu.grade(fast)
    assert result.passed and result.speedup > 1.15
    assert not cpu.grade("def solve(keys):\n    return []\n").passed
    assert os.sched_getaffinity(0) == before
