"""Offline showcase controls and adversarial replay checks."""

import json
from pathlib import Path

import pytest

from swarmlab.adapters.osint.citation_oracle import CitationStatus, EvidenceGraphExport
from swarmlab.adapters.osint.egress_proxy import ReceiptLogTamperedError
from swarmlab.cluster import experiments as ex
from swarmlab.cluster.board import BoardPost, verify_post
from swarmlab.cluster.fleet_board import BoardEpisode, FleetBoard
from swarmlab.contracts import canonical_json, sha256_text


@pytest.mark.parametrize("bad", [0, -1, True])
def test_counts(bad: int) -> None:
    with pytest.raises(ValueError):
        ex.make_collaborative_lift_plan(agents_per_cohort=bad)
    with pytest.raises(ValueError):
        ex.make_evidence_relay_plan(shard_count=bad)
    with pytest.raises(ValueError):
        ex.make_evidence_relay_plan(total_agents=99)


@pytest.fixture(scope="module")
def lift(tmp_path_factory: pytest.TempPathFactory) -> ex.CollaborativeLiftReport:
    return ex.run_collaborative_lift_offline(
        ex.CollaborativeLiftConfig(), tmp_path_factory.mktemp("lift")
    )


def test_signed_lift(
    lift: ex.CollaborativeLiftReport, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[BoardPost] = []
    original = FleetBoard.read_notes

    def read(board: FleetBoard, episode: BoardEpisode) -> tuple[BoardPost, ...]:
        notes = original(board, episode)
        assert all(verify_post(post, board.pubkey_hex) for post in notes)
        seen.extend(notes)
        return notes

    monkeypatch.setattr(FleetBoard, "read_notes", read)
    replay = ex.run_collaborative_lift_offline(lift.config, tmp_path)
    assert any(p.agent_id == "coordinator" and "failure" in p.tags for p in seen)
    assert any("finding" in p.tags for p in seen)
    assert replay.to_canonical_json() == lift.to_canonical_json()
    assert replay.report_sha256 == sha256_text(lift.to_canonical_json())
    assert [c.board_scope for c in lift.plan.cohorts] == ["isolated", "shared", "shared"]
    parity = {(c.agent_count, c.provider, c.model_id, c.seed_offset) for c in lift.plan.cohorts}
    assert len(parity) == 1
    v = lift.verdict
    solo, whisper, fork = v.cohorts
    assert fork.frontier_best > whisper.frontier_best > solo.frontier_best
    assert v.fork_vs_solo_lift > v.whisper_vs_solo_lift > 0
    assert v.fork_vs_whisper_lift > 0
    assert v.dead_end_reduction_whisper == v.dead_end_reduction_fork > 0
    inverted = tuple(
        r.model_copy(update={"metric": -r.metric if r.metric is not None else None})
        for r in lift.outcomes
    )
    lower = ex.verify_collaborative_lift(lift.plan, reversed(inverted), direction="minimize")
    assert lower.fork_vs_solo_lift == v.fork_vs_solo_lift


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -float("inf")])
def test_numbers(lift: ex.CollaborativeLiftReport, value: float) -> None:
    with pytest.raises(ValueError):
        ex.make_collaborative_lift_plan(max_budget_usd=value)
    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(lift.plan, lift.outcomes, baseline_metric=value)
    first, *others = lift.outcomes
    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(
            lift.plan, [first.model_copy(update={"metric": value}), *others]
        )


@pytest.mark.parametrize(
    ("arm", "field", "value"),
    [
        ("solo", "seed", True),
        ("solo", "board_reads", 1),
        ("solo", "cohort_id", "unknown"),
        ("solo", "seed", 999),
        ("whisper_board", "parent_episode_id", "solo-1-0"),
        ("fork_and_compound", "parent_episode_id", "whisper_board-1-0"),
        ("fork_and_compound", "parent_episode_id", "missing"),
        ("fork_and_compound", "parent_episode_id", "fork_and_compound-0-0"),
    ],
)
def test_invalid_rows(
    lift: ex.CollaborativeLiftReport, arm: str, field: str, value: object
) -> None:
    rows = list(lift.outcomes)
    i = next(i for i, r in enumerate(rows) if r.cohort_id == arm and r.round_index == 2)
    rows[i] = rows[i].model_copy(update={field: value})
    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(lift.plan, rows)


def test_unpaired(lift: ex.CollaborativeLiftReport) -> None:
    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(lift.plan, lift.outcomes[:-1])
    a, b, c = lift.plan.cohorts
    for change in ({"cohort_id": a.cohort_id}, {"model_id": "other"}):
        plan = lift.plan.model_copy(update={"cohorts": (a, b.model_copy(update=change), c)})
        with pytest.raises(ValueError):
            ex.verify_collaborative_lift(plan, lift.outcomes)


def test_relay(tmp_path: Path) -> None:
    cfg = ex.EvidenceRelayConfig()
    result = ex.run_evidence_relay_offline(cfg, tmp_path)
    assert result.plan.total_agents == result.verdict.participating_agents == 100
    assert all(c.role == "investigator" and c.agent_count == 25 for c in result.plan.cohorts)
    assert result.verdict.recall == 1
    assert result.verdict.relay_chain_depth == 3
    assert [len(set(h.shards)) for h in result.verdict.hops] == [2, 3, 4]
    assert result.verdict.novelty_credit == 7
    graph = result.export
    graph.verify_provenance()
    assert canonical_json(json.loads(graph.to_canonical_json())) == graph.to_canonical_json()
    assert graph.duplicate_claims == 96
    assert graph.rejected_claims == 16
    assert {v.status for v in graph.verdicts if not v.credit_awarded} == {
        CitationStatus.DUPLICATE_CLAIM,
        CitationStatus.UNKNOWN_RECEIPT,
        CitationStatus.UNGROUNDED_CLAIM,
        CitationStatus.SNIPPET_HASH_MISMATCH,
        CitationStatus.UNVERIFIED_SNIPPET,
    }
    assert all(v.credit_awarded == float(v.is_novel) for v in graph.verdicts)
    replay = ex.run_evidence_relay_offline(cfg, tmp_path)
    assert replay.to_canonical_json() == result.to_canonical_json()
    assert replay.report_sha256 == sha256_text(result.to_canonical_json())


@pytest.mark.parametrize("omit", ["hop-", "local-shard-0-1", "none"])
def test_relay_integrity(omit: str) -> None:
    plan = ex.make_evidence_relay_plan(shard_count=2, agents_per_shard=2, total_agents=4)
    oracle = ex.RelayOracle(plan)
    for claim, _ in ex.relay_claims(plan, oracle.shards):
        if not claim.claim_id.startswith(omit):
            oracle.submit_claim(claim)
    graph = oracle.export_evidence_graph()

    def check(candidate: EvidenceGraphExport) -> None:
        ex.verify_evidence_relay(plan, oracle, candidate, expected_agents=4, expected_shards=2)

    if omit != "none":
        with pytest.raises(ValueError):
            check(graph)
        return
    check(graph)
    forged = graph.verdicts[-1].model_copy(update={"credit_awarded": 1.0})
    with pytest.raises(ValueError):
        check(graph.model_copy(update={"verdicts": (*graph.verdicts[:-1], forged)}))
    ref = oracle.shards[0].citation
    assert oracle.log.receipts[0].raw_text_sha256 == sha256_text(ref.snippet)
    oracle.log._text_by_id[ref.receipt_id] += " "
    with pytest.raises(ReceiptLogTamperedError):
        check(graph)
