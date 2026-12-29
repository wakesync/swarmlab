"""Offline, synthetic controls for signed collaboration and citation relay."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.adapters.osint.citation_oracle import (
    CitationRef,
    CitationStatus,
    EvidenceClaim,
    EvidenceGraphExport,
    EvidenceGraphOracle,
    VerifiedCitation,
    compute_claim_fingerprint,
)
from swarmlab.adapters.osint.egress_proxy import ProxyReceiptLog
from swarmlab.adapters.osint.viewport import project_public_id
from swarmlab.contracts import CohortRunPlan, CohortSpec, canonical_json, sha256_text

from ._ops_bounded import write_file
from .board import BoardPost, verify_chain
from .ed25519 import generate_keypair
from .fleet_board import FleetBoard, FleetBoardConfig

_ARMS = ("solo", "whisper_board", "fork_and_compound")
type Direction = Literal["maximize", "minimize"]
_MAX_ROUND_GAIN = 1 + 2 + 4  # 1 + seed % 3 + 4 * hint
MAX_ROUNDS = 100
MAX_ID_CHARS = 256
MAX_WIRE_INT = (1 << 63) - 1
MAX_REPORT_BYTES = 256 << 20


class _Record(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False, revalidate_instances="always"
    )

    def to_canonical_json(self) -> str:
        return canonical_json(self)

    @property
    def report_sha256(self) -> str:
        return sha256_text(self.to_canonical_json())


class _Config(_Record):
    shared_seed: int = Field(default=42, ge=0, le=MAX_WIRE_INT)
    model_id: str = "scripted"
    provider: str = "offline"
    max_budget_usd: float = Field(default=1.0, gt=0)

    def _plan(self, name: str, ids: tuple[str, ...], count: int) -> CohortRunPlan:
        relay = name == "evidence-relay"
        return CohortRunPlan(
            run_id=name,
            arena_id=name,
            shared_seed=self.shared_seed,
            max_budget_usd=self.max_budget_usd,
            total_agents=count * len(ids),
            cohorts=tuple(
                CohortSpec(
                    cohort_id=key,
                    label=key.replace("_", " ").title(),
                    agent_count=count,
                    provider=self.provider,
                    model_id=self.model_id,
                    role="investigator" if relay else "researcher",
                    board_scope="isolated" if key == "solo" else "shared",
                    system_prompt_ref=f"offline/{name}",
                )
                for key in ids
            ),
        )


class CollaborativeLiftConfig(_Config):
    agents_per_cohort: int = Field(default=3, ge=1, le=666)
    rounds: int = Field(default=4, ge=1, le=MAX_ROUNDS)
    direction: Direction = "maximize"
    baseline_metric: float = 0.0

    @model_validator(mode="after")
    def validate_plan(self) -> CollaborativeLiftConfig:
        # Forks extend only the pre-round frontier, never another slot in this round.
        # Compare exactly at the boundary. Fractional scores need spacing <= 0.5
        # so rounding cannot collapse adjacent unit gains into a tie.
        numerator, denominator = abs(self.baseline_metric).as_integer_ratio()
        limit = 2**53 if denominator == 1 else 2**52
        max_delta = self.rounds * _MAX_ROUND_GAIN
        if numerator + max_delta * denominator >= limit * denominator:
            raise ValueError(
                "abs(baseline_metric) + 7 * rounds must be below 2**53 for integers "
                "or 2**52 for non-integers"
            )
        self.plan()
        return self

    def plan(self) -> CohortRunPlan:
        return self._plan("collaborative-lift", _ARMS, self.agents_per_cohort)


def make_collaborative_lift_plan(
    *,
    agents_per_cohort: int = 3,
    shared_seed: int = 42,
    model_id: str = "scripted",
    provider: str = "offline",
    max_budget_usd: float = 1.0,
) -> CohortRunPlan:
    return CollaborativeLiftConfig(
        agents_per_cohort=agents_per_cohort,
        shared_seed=shared_seed,
        model_id=model_id,
        provider=provider,
        max_budget_usd=max_budget_usd,
    ).plan()


class EpisodeOutcome(_Record):
    episode_id: str = Field(pattern=r"^\S+$", max_length=MAX_ID_CHARS)
    cohort_id: str = Field(max_length=MAX_ID_CHARS)
    # The last seed is shared_seed + agent_count - 1, which may pass 2**63.
    seed: int = Field(ge=0, le=2 * MAX_WIRE_INT)
    round_index: int = Field(ge=0, lt=MAX_ROUNDS)
    passed: bool
    verified: bool
    metric: float | None = None
    board_reads: int = Field(default=0, ge=0, le=MAX_WIRE_INT)
    parent_episode_id: str | None = Field(default=None, max_length=MAX_ID_CHARS)
    dead_end: str | None = Field(default=None, pattern=r"^\S+$", max_length=MAX_ID_CHARS)


class CohortLiftMetrics(_Record):
    cohort_id: str
    pass_rate: float
    frontier_best: float
    dead_end_repeat_rate: float
    unique_frontier_advances: int


class CollaborativeLiftVerdict(_Record):
    cohorts: tuple[CohortLiftMetrics, ...]
    whisper_vs_solo_lift: float
    fork_vs_solo_lift: float
    fork_vs_whisper_lift: float
    dead_end_reduction_whisper: float
    dead_end_reduction_fork: float


class CollaborativeLiftReport(_Record):
    config: CollaborativeLiftConfig
    plan: CohortRunPlan
    outcomes: tuple[EpisodeOutcome, ...]
    verdict: CollaborativeLiftVerdict


def verify_collaborative_lift(
    plan: CohortRunPlan,
    outcomes: Iterable[EpisodeOutcome],
    *,
    direction: Direction = "maximize",
    baseline_metric: float = 0.0,
) -> CollaborativeLiftVerdict:
    plan = CohortRunPlan.model_validate(vars(plan))
    first = plan.cohorts[0]
    sign = 1 if direction == "maximize" else -1
    seeds = range(plan.shared_seed, plan.shared_seed + first.agent_count)
    grouped: dict[str, dict[tuple[int, int], EpisodeOutcome]] = {arm: {} for arm in _ARMS}
    ids: set[str] = set()
    for raw in outcomes:
        row = EpisodeOutcome.model_validate(raw)
        arm = row.cohort_id
        key = (row.round_index, row.seed)
        if arm not in grouped or row.seed not in seeds or key in grouped[arm]:
            raise ValueError("unknown cohort, unexpected seed or duplicate slot")
        if row.episode_id in ids or (arm == "solo" and row.board_reads):
            raise ValueError("duplicate episode or isolated board read")
        if row.passed and (row.metric is None or row.dead_end is not None):
            raise ValueError("inconsistent pass")
        if not row.passed and row.metric is not None:
            raise ValueError("failed episode must have a null metric")
        ids.add(row.episode_id)
        grouped[arm][key] = row

    metrics: list[CohortLiftMetrics] = []
    scores: list[list[float]] = []
    rounds, remainder = divmod(len(grouped["solo"]), len(seeds))
    if remainder or not rounds:
        raise ValueError("missing seed coverage")
    config = CollaborativeLiftConfig(
        agents_per_cohort=first.agent_count,
        rounds=rounds,
        model_id=first.model_id,
        provider=first.provider,
        shared_seed=plan.shared_seed,
        max_budget_usd=plan.max_budget_usd,
        baseline_metric=baseline_metric,
        direction=direction,
    )
    if plan != config.plan():
        raise ValueError("cohort parity or scope mismatch")
    for arm, slots in grouped.items():
        if len(slots) != rounds * len(seeds):
            raise ValueError("unpaired cohort")
        best = config.baseline_metric
        frontier: str | None = None
        by_seed = dict.fromkeys(seeds, best)
        dead: set[str] = set()
        repeats = passes = advances = 0
        for index in range(rounds):
            parent = frontier
            for seed in seeds:
                item = slots.get((index, seed))
                if item is None:
                    raise ValueError("missing paired seed or round")
                # Exact inheritance, nulls included: forks must cite the pre-round frontier.
                expected = parent if arm == "fork_and_compound" else None
                if item.parent_episode_id != expected:
                    raise ValueError("invalid parent frontier")
                if not item.verified:
                    continue
                if item.dead_end is not None:
                    repeats += item.dead_end in dead
                    dead.add(item.dead_end)
                if item.passed and item.metric is not None:
                    passes += 1
                    if sign * item.metric > sign * by_seed[seed]:
                        by_seed[seed] = item.metric
                    if sign * item.metric > sign * best:
                        advances += 1
                        best, frontier = item.metric, item.episode_id
        metrics.append(
            CohortLiftMetrics(
                cohort_id=arm,
                pass_rate=passes / len(slots),
                frontier_best=best,
                dead_end_repeat_rate=repeats / len(slots),
                unique_frontier_advances=advances,
            )
        )
        scores.append(list(by_seed.values()))

    def lift(a: int, b: int) -> float:
        return mean(sign * (x - y) for x, y in zip(scores[a], scores[b], strict=True))

    solo, whisper, fork = (m.dead_end_repeat_rate for m in metrics)
    return CollaborativeLiftVerdict(
        cohorts=tuple(metrics),
        whisper_vs_solo_lift=lift(1, 0),
        fork_vs_solo_lift=lift(2, 0),
        fork_vs_whisper_lift=lift(2, 1),
        dead_end_reduction_whisper=solo - whisper,
        dead_end_reduction_fork=solo - fork,
    )


def _simulate(
    config: CollaborativeLiftConfig, spec: CohortSpec, board: FleetBoard
) -> Iterator[EpisodeOutcome]:
    # Immutable workspaces contain the weights of all installed improvements.
    workspaces: dict[str, tuple[int, ...]] = {}
    history: list[BoardPost] = []
    arm = spec.cohort_id
    sign = 1 if config.direction == "maximize" else -1
    # Same frontier rule as the verifier: strict, direction-aware, first winner on ties.
    best = config.baseline_metric
    frontier: str | None = None
    for index in range(config.rounds):
        parent = frontier if arm == "fork_and_compound" else None
        for slot in range(spec.agent_count):
            seed = config.shared_seed + slot
            eid = f"{arm}-{index}-{slot}"
            ep = board.open_episode(
                lease_id=eid, agent_id=eid, vm_id=eid, node_id="offline", slot_index=0
            )
            try:
                notes = board.read_notes(ep) if arm != "solo" else ()
                if arm != "solo":
                    notes += board.store.read_posts(ep.token, channel="dead-ends", limit=1)
                avoid = any(
                    p.agent_id == "coordinator" and "failure" in p.tags and p.body == "trap"
                    for p in notes
                )
                hint = any(p.body == "ridge" and "finding" in p.tags for p in notes)
                failed = not avoid and index % 2 == 0
                if failed:
                    post = board.store.post_coordinator_note(
                        "trap",
                        channel="dead-ends",
                        tags=("failure", "fail"),
                        cohort_id=arm,
                        board_scope=spec.board_scope,
                    )
                    metric = None
                else:
                    base = workspaces[parent] if parent else ()
                    workspace = (*base, 1 + seed % 3 + 4 * hint)
                    workspaces[eid] = workspace
                    metric = config.baseline_metric + sign * sum(workspace)
                    if sign * metric > sign * best:
                        best, frontier = metric, eid
                    post = board.store.post_message(
                        ep.token, "ridge", channel="findings", tags=("finding",)
                    )
                history.append(post)
                yield EpisodeOutcome(
                    episode_id=eid,
                    cohort_id=arm,
                    seed=seed,
                    round_index=index,
                    passed=not failed,
                    verified=True,
                    metric=metric,
                    board_reads=len(notes),
                    parent_episode_id=parent,
                    dead_end="trap" if failed else None,
                )
            finally:
                board.close_episode(ep)
    if not verify_chain(history, board.pubkey_hex, board.store.checkpoint()):
        raise ValueError("invalid signed history")


def run_collaborative_lift_offline(
    config: CollaborativeLiftConfig, tmp_dir: Path
) -> CollaborativeLiftReport:
    config = CollaborativeLiftConfig.model_validate(config)
    plan = config.plan()
    rows: list[EpisodeOutcome] = []
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=tmp_dir) as root:
        for spec in plan.cohorts:
            settings = FleetBoardConfig(
                db_path=Path(root) / spec.cohort_id,
                keypair=generate_keypair(),
                cohort_id=spec.cohort_id,
                board_scope=spec.board_scope,
                read_limit=2,
            )
            with closing(FleetBoard(settings, plan.run_id, lambda s, n: s[:n])) as board:
                rows.extend(_simulate(config, spec, board))
    verdict = verify_collaborative_lift(
        plan, rows, direction=config.direction, baseline_metric=config.baseline_metric
    )
    return CollaborativeLiftReport(config=config, plan=plan, outcomes=tuple(rows), verdict=verdict)


class EvidenceRelayConfig(_Config):
    shard_count: int = Field(default=4, ge=2, le=32)
    agents_per_shard: int = Field(default=25, ge=1, le=1000)
    total_agents: int = Field(default=100, ge=2, le=2000)

    @model_validator(mode="after")
    def validate_plan(self) -> EvidenceRelayConfig:
        if self.plan().total_agents != self.total_agents:
            raise ValueError("shard dimensions must match total_agents")
        return self

    def plan(self) -> CohortRunPlan:
        ids = tuple(f"shard-{i}" for i in range(self.shard_count))
        return self._plan("evidence-relay", ids, self.agents_per_shard)


def make_evidence_relay_plan(
    *,
    total_agents: int = 100,
    shard_count: int = 4,
    agents_per_shard: int = 25,
    shared_seed: int = 42,
    model_id: str = "scripted",
    provider: str = "offline",
    max_budget_usd: float = 1.0,
) -> CohortRunPlan:
    return EvidenceRelayConfig(
        total_agents=total_agents,
        shard_count=shard_count,
        agents_per_shard=agents_per_shard,
        shared_seed=shared_seed,
        model_id=model_id,
        provider=provider,
        max_budget_usd=max_budget_usd,
    ).plan()


class EvidenceShard(_Record):
    cohort_id: str
    citation: CitationRef


class RelayHop(_Record):
    claim_id: str
    shards: tuple[str, ...]


class RelayMetrics(_Record):
    precision: float
    recall: float
    novelty_credit: float
    relay_chain_depth: int


class EvidenceRelayVerdict(RelayMetrics):
    participating_agents: int
    per_shard: dict[str, RelayMetrics]
    hops: tuple[RelayHop, ...]


@dataclass(frozen=True)
class EvidenceRelayReport:
    config: EvidenceRelayConfig
    plan: CohortRunPlan
    export: EvidenceGraphExport
    verdict: EvidenceRelayVerdict

    def to_canonical_json(self) -> str:
        return canonical_json(vars(self))

    @property
    def report_sha256(self) -> str:
        return sha256_text(self.to_canonical_json())


def _corpus(plan: CohortRunPlan) -> tuple[ProxyReceiptLog, tuple[EvidenceShard, ...]]:
    log = ProxyReceiptLog(plan.run_id)
    shards: list[EvidenceShard] = []
    codes = [sha256_text(f"{plan.shared_seed}:{i}")[:10] for i in range(len(plan.cohorts) + 1)]
    for i, spec in enumerate(plan.cohorts):
        url = f"https://{spec.cohort_id}.archive.example/manifest"
        text = f"Parcel {codes[i]} forwarded to {codes[i + 1]}"
        receipt = log.record(
            agent_id=f"{spec.cohort_id}-0",
            url=url,
            final_url=url,
            resolved_ip="192.0.2.1",
            status_code=200,
            ts_ms=1000 + i,
            content_type="text/plain",
            body=text.encode(),
        )
        shards.append(
            EvidenceShard(
                cohort_id=spec.cohort_id, citation=CitationRef.from_receipt(receipt, text)
            )
        )
    return log, tuple(shards)


def _statement(refs: tuple[CitationRef, ...]) -> str:
    return " then ".join(ref.snippet for ref in refs)


class RelayOracle(EvidenceGraphOracle):
    """Expose the same receipt log for independent chain verification."""

    def __init__(self, plan: CohortRunPlan) -> None:
        self._archive, self.shards = _corpus(plan)
        super().__init__(run_id=plan.run_id, receipt_log=self.log, claim_verifier=self._grounded)

    @property
    def log(self) -> ProxyReceiptLog:
        return self._archive

    def _grounded(self, claim: EvidenceClaim, citations: tuple[VerifiedCitation, ...]) -> bool:
        refs = tuple(item.citation for item in citations)
        local = tuple(s.citation for s in self.shards if s.cohort_id == claim.cohort)
        return (
            claim.topic_id == "parcel"
            and (refs == local or refs == tuple(s.citation for s in self.shards[: len(refs)]))
            and refs[-1:] == local
            and all(item.source_text == item.citation.snippet for item in citations)
            and claim.statement.strip().casefold() == _statement(refs).casefold()
        )


def relay_claims(
    plan: CohortRunPlan, shards: tuple[EvidenceShard, ...]
) -> Iterator[tuple[EvidenceClaim, CitationStatus]]:
    """Script plus expected labels, including negative controls for every shard."""
    prefix: tuple[CitationRef, ...] = ()
    for spec, shard in zip(plan.cohorts, shards, strict=True):
        ref = shard.citation
        prefix = (*prefix, ref)
        agent = f"{spec.cohort_id}-0"
        claim = EvidenceClaim(
            claim_id=f"local-{agent}",
            agent_id=agent,
            cohort=spec.cohort_id,
            topic_id="parcel",
            statement=ref.snippet,
            citations=(ref,),
        )
        yield claim, CitationStatus.VERIFIED_NOVEL
        for i in range(1, spec.agent_count):
            peer = f"{spec.cohort_id}-{i}"
            duplicate = claim.model_copy(
                update={
                    "claim_id": f"local-{peer}",
                    "agent_id": peer,
                    "statement": ref.snippet.upper(),
                }
            )
            yield duplicate, CitationStatus.DUPLICATE_CLAIM
        if len(prefix) > 1:
            hop = claim.model_copy(
                update={
                    "claim_id": f"hop-{agent}",
                    "statement": _statement(prefix),
                    "citations": prefix,
                }
            )
            yield hop, CitationStatus.VERIFIED_NOVEL
        fake = "Parcel never arrived"
        controls = (
            (CitationStatus.UNGROUNDED_CLAIM, ref),
            (CitationStatus.UNKNOWN_RECEIPT, ref.model_copy(update={"receipt_id": "0" * 64})),
            (
                CitationStatus.SNIPPET_HASH_MISMATCH,
                ref.model_copy(update={"snippet_sha256": "0" * 64}),
            ),
            (
                CitationStatus.UNVERIFIED_SNIPPET,
                ref.model_copy(update={"snippet": fake, "snippet_sha256": sha256_text(fake)}),
            ),
        )
        for status, bad in controls:
            rejected = claim.model_copy(
                update={"claim_id": f"{status}-{agent}", "statement": fake, "citations": (bad,)}
            )
            yield rejected, status


def verify_evidence_relay(
    plan: CohortRunPlan,
    oracle: EvidenceGraphOracle,
    export: EvidenceGraphExport,
    *,
    expected_agents: int = 100,
    expected_shards: int = 4,
) -> EvidenceRelayVerdict:
    plan = CohortRunPlan.model_validate(vars(plan))
    first = plan.cohorts[0]
    if plan != make_evidence_relay_plan(
        total_agents=expected_agents,
        shard_count=expected_shards,
        agents_per_shard=first.agent_count,
        shared_seed=plan.shared_seed,
        provider=first.provider,
        model_id=first.model_id,
        max_budget_usd=plan.max_budget_usd,
    ):
        raise ValueError("unexpected shard plan")
    if not isinstance(oracle, RelayOracle) or oracle.run_id != plan.run_id:
        raise ValueError("expected a log-bound relay oracle")
    log, shards = _corpus(plan)
    oracle.log.verify_chain_or_raise(expected_head_sha256=log.head_chain_sha256)
    export.verify_provenance()
    if export.to_canonical_json() != oracle.export_evidence_graph().to_canonical_json():
        raise ValueError("stale or foreign graph")
    if (
        len(export.agent_stats) != expected_agents
        or export.receipt_log_head_sha256 != log.head_chain_sha256
    ):
        raise ValueError("missing agents or foreign receipts")
    # Reconstruct the exact challenge from the seed, not from the submitted graph.
    hops: list[RelayHop] = []
    nodes = {n.claim_id: n for n in export.nodes}
    origins = {s.citation.receipt_id: s.cohort_id for s in shards}
    for (claim, status), v in zip(relay_claims(plan, shards), export.verdicts, strict=True):
        valid = status in (CitationStatus.VERIFIED_NOVEL, CitationStatus.DUPLICATE_CLAIM)
        if (
            v.agent_id != project_public_id("agent", claim.agent_id)
            or v.cohort != project_public_id("cohort", claim.cohort)
            or v.claim_id != project_public_id("claim", claim.claim_id)
            or v.claim_fingerprint != compute_claim_fingerprint(claim.topic_id, claim.statement)
            or v.status != status
            or v.claim_verified != valid
            or v.credit_awarded != float(status == CitationStatus.VERIFIED_NOVEL)
        ):
            raise ValueError("unexpected participation, grounding or novelty credit")
        if valid:
            node = nodes.pop(v.claim_id, None)
            ids = tuple(c.receipt_id for c in claim.citations)
            if (
                node is None
                or node.statement != claim.statement
                or node.cited_receipt_ids != ids
                or v.verified_receipt_ids != ids
                or node.snippet_sha256s != tuple(c.snippet_sha256 for c in claim.citations)
            ):
                raise ValueError("unverified source or claim")
            if len(ids) > 1:
                hops.append(RelayHop(claim_id=v.claim_id, shards=tuple(origins[r] for r in ids)))
    if nodes or len(hops) != expected_shards - 1:
        raise ValueError("unexpected nodes or missing relay hops")
    metrics: dict[str, RelayMetrics] = {}
    for i, shard in enumerate(shards):
        stats = export.cohort_stats[project_public_id("cohort", shard.cohort_id)]
        metrics[shard.cohort_id] = RelayMetrics(
            precision=stats.verified_claims / stats.submitted_claims,
            recall=stats.novel_claims / (1 if i == 0 else 2),
            novelty_credit=stats.total_credit,
            relay_chain_depth=i,
        )
    return EvidenceRelayVerdict(
        participating_agents=len(export.agent_stats),
        per_shard=metrics,
        hops=tuple(hops),
        precision=len(export.nodes) / export.total_claims,
        recall=export.verified_novel_claims / (2 * expected_shards - 1),
        novelty_credit=export.total_credit,
        relay_chain_depth=len(hops),
    )


def run_evidence_relay_offline(config: EvidenceRelayConfig, tmp_dir: Path) -> EvidenceRelayReport:
    config = EvidenceRelayConfig.model_validate(config)
    plan = config.plan()
    oracle = RelayOracle(plan)
    relayed: tuple[str, ...] = ()
    for claim, expected in relay_claims(plan, oracle.shards):
        predecessor = tuple(c.receipt_id for c in claim.citations[:-1])
        if predecessor and predecessor != relayed:
            raise ValueError("missing verified predecessor")
        result = oracle.submit_claim(claim)
        if result.status != expected:
            raise ValueError("unexpected oracle verdict")
        if result.is_novel and (not relayed or len(claim.citations) > 1):
            relayed = result.verified_receipt_ids
    export = oracle.export_evidence_graph()
    verdict = verify_evidence_relay(
        plan,
        oracle,
        export,
        expected_agents=config.total_agents,
        expected_shards=config.shard_count,
    )
    report = EvidenceRelayReport(config=config, plan=plan, export=export, verdict=verdict)
    write_file(
        tmp_dir / "evidence-relay.json",
        report.to_canonical_json().encode("utf-8"),
        max_bytes=MAX_REPORT_BYTES,
        what="report",
        mode=0o644,
    )
    return report
