"""Offline showcase controls and adversarial replay checks."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters.osint.citation_oracle import CitationStatus, EvidenceGraphExport
from swarmlab.adapters.osint.egress_proxy import ReceiptLogTamperedError
from swarmlab.cluster import experiments as ex
from swarmlab.cluster.board import BoardPost, BoardStore, verify_post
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


def test_failed_metric(lift: ex.CollaborativeLiftReport) -> None:
    first, *rest = lift.outcomes
    assert not first.passed and first.metric is None
    assert ex.verify_collaborative_lift(lift.plan, lift.outcomes) == lift.verdict
    bad = first.model_copy(update={"metric": 1.23})
    with pytest.raises(ValueError, match="failed episode must have a null metric"):
        ex.verify_collaborative_lift(lift.plan, [bad, *rest])
    passed = bad.model_copy(update={"passed": True, "dead_end": None})
    verdict = ex.verify_collaborative_lift(lift.plan, [passed, *rest])
    assert verdict.cohorts[0].pass_rate > lift.verdict.cohorts[0].pass_rate


def test_required_parent(lift: ex.CollaborativeLiftReport) -> None:
    rows = list(lift.outcomes)
    forks = [i for i, r in enumerate(rows) if r.parent_episode_id is not None]
    assert forks
    assert all(rows[i].cohort_id == "fork_and_compound" for i in forks)
    for i in forks:
        cleared = list(rows)
        cleared[i] = rows[i].model_copy(update={"parent_episode_id": None})
        with pytest.raises(ValueError):
            ex.verify_collaborative_lift(lift.plan, cleared)
    every = [r.model_copy(update={"parent_episode_id": None}) for r in rows]
    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(lift.plan, every)
    # Round 0 has no frontier yet: a null parent is the only valid inheritance.
    first = [r for r in rows if r.cohort_id == "fork_and_compound" and r.round_index == 0]
    assert first and all(r.parent_episode_id is None for r in first)
    assert ex.verify_collaborative_lift(lift.plan, rows) == lift.verdict


def test_no_frontier_round(tmp_path: Path) -> None:
    # One agent per arm: round 0 fails, so round 1 still forks from no frontier.
    cfg = ex.CollaborativeLiftConfig(agents_per_cohort=1, rounds=2)
    report = ex.run_collaborative_lift_offline(cfg, tmp_path)
    forks = [r for r in report.outcomes if r.cohort_id == "fork_and_compound"]
    assert all(r.parent_episode_id is None for r in forks if r.round_index == 0)
    assert all(not r.passed for r in forks if r.round_index == 0)
    assert all(r.parent_episode_id is None and r.passed for r in forks if r.round_index == 1)
    assert ex.verify_collaborative_lift(report.plan, report.outcomes) == report.verdict


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
@pytest.mark.parametrize("baseline", [1e15, -1e15, 2.0**52])
def test_large_baseline(tmp_path: Path, baseline: float, direction: ex.Direction) -> None:
    cfg = ex.CollaborativeLiftConfig(baseline_metric=baseline, direction=direction)
    report = ex.run_collaborative_lift_offline(cfg, tmp_path)
    assert report.verdict.fork_vs_solo_lift > report.verdict.whisper_vs_solo_lift > 0
    assert any(r.parent_episode_id for r in report.outcomes)


@pytest.mark.parametrize("rounds", [2, 5])
@pytest.mark.parametrize(("sign", "direction"), [(1, "maximize"), (-1, "minimize")])
def test_workspace_headroom(
    tmp_path: Path, rounds: int, sign: int, direction: ex.Direction
) -> None:
    limit = 2.0**53 - 7 * rounds
    cfg = ex.CollaborativeLiftConfig(
        rounds=rounds, baseline_metric=sign * (limit - 1), direction=direction
    )
    report = ex.run_collaborative_lift_offline(cfg, tmp_path)
    assert report.verdict.cohorts[2].frontier_best == sign * (2.0**53 - 1)
    for baseline in (sign * limit, sign * (limit + 1)):
        with pytest.raises(ValueError, match="baseline_metric"):
            ex.CollaborativeLiftConfig(rounds=rounds, baseline_metric=baseline, direction=direction)
        with pytest.raises(ValueError, match="baseline_metric"):
            ex.verify_collaborative_lift(
                report.plan, report.outcomes, baseline_metric=baseline, direction=direction
            )


@pytest.mark.parametrize("rounds", [1, 2, 5])
@pytest.mark.parametrize(("sign", "direction"), [(1, "maximize"), (-1, "minimize")])
def test_fractional_headroom(
    tmp_path: Path, rounds: int, sign: int, direction: ex.Direction
) -> None:
    limit = 2**52 - 7 * rounds
    baseline = sign * (limit - 0.5)
    cfg = ex.CollaborativeLiftConfig(rounds=rounds, baseline_metric=baseline, direction=direction)
    report = ex.run_collaborative_lift_offline(cfg, tmp_path)
    assert report.verdict.cohorts[2].frontier_best == sign * (2**52 - 0.5)
    replay = ex.verify_collaborative_lift(
        report.plan, report.outcomes, baseline_metric=baseline, direction=direction
    )
    assert replay == report.verdict
    for bad in (sign * (limit + 0.5), sign * (2**52 - 0.5)):
        with pytest.raises(ValueError, match=r"baseline_metric.*2\*\*52"):
            ex.CollaborativeLiftConfig(rounds=rounds, baseline_metric=bad, direction=direction)
        with pytest.raises(ValueError, match=r"baseline_metric.*2\*\*52"):
            ex.verify_collaborative_lift(
                report.plan, report.outcomes, baseline_metric=bad, direction=direction
            )


@pytest.mark.parametrize("baseline", [0.1, 0.3, 12.34, 100.1, 1000.1, 1e-300, -12.34])
def test_decimal_baseline(
    tmp_path: Path, lift: ex.CollaborativeLiftReport, baseline: float
) -> None:
    direction: ex.Direction = "minimize" if baseline < 0 else "maximize"
    cfg = ex.CollaborativeLiftConfig(rounds=4, baseline_metric=baseline, direction=direction)
    report = ex.run_collaborative_lift_offline(cfg, tmp_path)
    actual = ex.verify_collaborative_lift(
        report.plan, report.outcomes, baseline_metric=baseline, direction=direction
    )
    assert actual == report.verdict
    for arm, reference in zip(actual.cohorts, lift.verdict.cohorts, strict=True):
        assert arm.unique_frontier_advances == reference.unique_frontier_advances
    tolerance = math.ulp(actual.cohorts[2].frontier_best)
    assert abs(actual.fork_vs_solo_lift - lift.verdict.fork_vs_solo_lift) <= tolerance


@pytest.mark.parametrize("baseline", [2**52 - 28 - 0.5, 2**51 - 28 - 0.25, 2**52 - 0.25])
def test_exact_frontier_steps(
    tmp_path: Path, lift: ex.CollaborativeLiftReport, baseline: float
) -> None:
    # The last input already rounds to the integer 2**52 before validation.
    cfg = ex.CollaborativeLiftConfig(rounds=4, baseline_metric=baseline)
    verdict = ex.run_collaborative_lift_offline(cfg, tmp_path).verdict
    cohorts = tuple(
        c.model_copy(update={"frontier_best": c.frontier_best - baseline}) for c in verdict.cohorts
    )
    assert verdict.model_copy(update={"cohorts": cohorts}) == lift.verdict


@pytest.mark.parametrize("baseline", [1e20, -1e20, 2.0**53])
def test_unresolvable_baseline(lift: ex.CollaborativeLiftReport, baseline: float) -> None:
    with pytest.raises(ValueError):
        ex.CollaborativeLiftConfig(baseline_metric=baseline)
    with pytest.raises(ValueError):
        ex.verify_collaborative_lift(lift.plan, lift.outcomes, baseline_metric=baseline)


def test_solo_never_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Attribute every reader call (even ones returning nothing) to the open episode.
    current: list[str] = []
    calls: dict[str, int] = {}
    opened, notes, posts = FleetBoard.open_episode, FleetBoard.read_notes, BoardStore.read_posts

    def open_episode(board: FleetBoard, **kwargs: Any) -> BoardEpisode:
        current[:] = [kwargs["agent_id"]]
        calls.setdefault(kwargs["agent_id"], 0)
        return opened(board, **kwargs)

    def count() -> None:
        calls[current[0]] += 1

    def read_notes(board: FleetBoard, episode: BoardEpisode) -> tuple[BoardPost, ...]:
        count()
        return notes(board, episode)

    def read_posts(store: BoardStore, *args: Any, **kwargs: Any) -> tuple[BoardPost, ...]:
        count()
        return posts(store, *args, **kwargs)

    monkeypatch.setattr(FleetBoard, "open_episode", open_episode)
    monkeypatch.setattr(FleetBoard, "read_notes", read_notes)
    monkeypatch.setattr(BoardStore, "read_posts", read_posts)
    report = ex.run_collaborative_lift_offline(ex.CollaborativeLiftConfig(), tmp_path)
    solo = [e for e in calls if e.startswith("solo-")]
    assert len(solo) == 12 and all(calls[e] == 0 for e in solo)
    assert all(calls[e] > 0 for e in calls if not e.startswith("solo-"))
    assert all(r.board_reads == 0 for r in report.outcomes if r.cohort_id == "solo")


def _scored(lift: ex.CollaborativeLiftReport, offset: dict[str, float]) -> list[ex.EpisodeOutcome]:
    return [
        r.model_copy(
            update={
                "metric": float(r.seed) + offset[r.cohort_id],
                "parent_episode_id": None,
                "passed": True,
                "dead_end": None,
            }
        )
        for r in lift.outcomes
    ]


def test_scorer_imposes_no_ordering(lift: ex.CollaborativeLiftReport) -> None:
    # Same per-seed scores in every arm: tied lift. Forks inherit nothing here.
    rows = _reparent(_scored(lift, dict.fromkeys((c.cohort_id for c in lift.plan.cohorts), 0.0)))
    tied = ex.verify_collaborative_lift(lift.plan, rows)
    assert tied.whisper_vs_solo_lift == tied.fork_vs_solo_lift == tied.fork_vs_whisper_lift == 0
    # Solo beats both shared arms: negative lift is reported, not clamped.
    worse = {"solo": 0.0, "whisper_board": -2.0, "fork_and_compound": -1.0}
    rows = _reparent(_scored(lift, worse))
    neg = ex.verify_collaborative_lift(lift.plan, rows)
    assert neg.whisper_vs_solo_lift == -2
    assert neg.fork_vs_solo_lift == -1
    assert neg.fork_vs_whisper_lift == 1
    solo, whisper, fork = neg.cohorts
    assert solo.frontier_best > fork.frontier_best > whisper.frontier_best


def _reparent(rows: list[ex.EpisodeOutcome]) -> list[ex.EpisodeOutcome]:
    """Recompute the exact fork inheritance the verifier expects, round by round."""
    out: list[ex.EpisodeOutcome] = []
    best, frontier = 0.0, None
    for index in sorted({r.round_index for r in rows}):
        parent = frontier
        for r in rows:
            if r.round_index != index:
                continue
            if r.cohort_id != "fork_and_compound":
                out.append(r)
                continue
            out.append(r.model_copy(update={"parent_episode_id": parent}))
            if r.metric is not None and r.metric > best:
                best, frontier = r.metric, r.episode_id
    return out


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
