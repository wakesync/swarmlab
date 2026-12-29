"""Private SQLite round journal. Only sealed rounds change agent-visible inputs.

The event table is authoritative. A barrier and all its derived rows share a
single WAL transaction; staged responses and outstanding reservations survive
process loss independently. Scratch files and partial responses are not state.
"""

from __future__ import annotations

import os
import sqlite3
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from swarmlab.cluster.workspace_replay import WorkspaceOracle, apply_delta, workspace_digest
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256
from swarmlab.core import durable_recovery as core
from swarmlab.telemetry.checkpoint import PATCH_BYTES, RecoveryFiles, digest
from swarmlab.telemetry.limits import confined
from swarmlab.telemetry.schema import (
    PRIVATE_JOURNAL_NODE,
    Counter,
    Digest,
    EventKind,
    Identifier,
    SwarmEvent,
    build_event,
    turn_key,
    turn_seed,
)

type Seed = Annotated[int, Field(strict=True, ge=0, lt=2**64)]
type Terminal = Literal["refused", "budget_exhausted", "agent_failed"]
_EMPTY = canonical_sha256(())
MAX_PAUSES_PER_ROUND = 64
_PROFILE_PINS = (
    "provider",
    "model_id",
    "weights_rev8",
    "engine_oci_digest",
    "batch_invariant_mode",
)


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    run_id: Identifier
    run_seed: Seed
    agents: tuple[Identifier, ...] = Field(min_length=1, max_length=4096)
    budget_cap_micro: Counter
    gpu_sku: Identifier
    reproducibility_tier: Literal["execution_exact", "strict_inference"] = "execution_exact"
    oracle: WorkspaceOracle

    @field_validator("agents", mode="before")
    @classmethod
    def _sequence(cls, value: object) -> object:
        if type(value) not in (list, tuple):
            raise ValueError("agents must be an ordered sequence")
        return value

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len(set(self.agents)) != len(self.agents):
            raise ValueError("duplicate agent identity")
        return self


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    round_idx: Counter
    agent_id: Identifier
    turn_key: Digest
    turn_seed: Seed
    prompt_sha256: Digest
    response: str = Field(max_length=1 << 20)
    response_sha256: Digest
    token_ids_sha256: Digest | None = None
    gpu_sku: Identifier
    model_id: str = Field(min_length=1, max_length=256)
    provider: Identifier
    weights_rev8: str = Field(pattern=r"^[a-f0-9]{8}$")
    engine_oci_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    batch_invariant_mode: StrictBool
    finish_reason: Literal["stop", "tool_calls", "function_call", "content_filter"]
    attempt_no: Counter = Field(ge=1)
    preemption_count_at_commit: Counter
    patch_sha256: Digest
    workspace_sha256: Digest
    board_post_draft: str = Field(max_length=65536)
    oracle_verdict: Literal["pass", "fail"]
    cost_micro: Counter

    @model_validator(mode="after")
    def _response(self) -> Self:
        if digest(self.response.encode()) != self.response_sha256:
            raise ValueError("response digest mismatch")
        return self


@dataclass
class _Round:
    """The core state, with what only the host knows about the same events."""

    core: core.Round
    frontier: str
    chains: dict[str, str]
    staged: dict[str, Turn]


def _fact(e: SwarmEvent) -> core.Fact | None:
    """What an event means to the core. Board, verdict and frontier rows add nothing."""
    p = e.payload
    phase = p.get("phase")
    if e.kind is EventKind.LLM_TURN:
        return core.Settled(p["agent_id"], "staged", p["cost_micro"])
    if phase == "turn_reserved" and e.agent_id is not None:
        return core.Reserved(e.agent_id, p["ceiling_micro"])
    if phase == "turn_terminal" and e.agent_id is not None:
        return core.Settled(e.agent_id, "terminal", p["cost_micro"], p["status"])
    if phase == "paused_preemption":
        return core.Paused()
    if phase == "resumed_checkpoint":
        return core.Resumed(p["gpu_sku"])
    if phase == "sku_transition":
        return core.Mixed()
    if phase == "round_checkpoint":
        losses = p["preemption_count"]
        return core.Barrier(e.tick, p["board_seq_watermark"], p["spent_micro"], losses)
    return None


class RoundJournal:
    def __init__(self, root: Path, config: RunConfig | None = None) -> None:
        self.files = RecoveryFiles(root)
        root = confined(self.files.anchor, self.files.relative)
        if config is not None:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif not root.exists():
            raise ValueError("journal not found")
        mode = root.stat()
        if mode.st_uid != os.getuid() or mode.st_mode & 0o077:
            raise ValueError("journal requires a private owner-only directory")
        path = root / "journal.sqlite3"
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = confined(root, Path(path.name + suffix))
            if candidate.exists():
                info = candidate.stat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("unsafe journal file")
        if not path.exists() and config is None:
            raise ValueError("journal not found")
        self._db = sqlite3.connect(path, isolation_level=None)
        self._data_version = -1
        self._changes = 0
        self._invalidate()
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute("PRAGMA trusted_schema=OFF")
            with self.transaction():
                if config is not None:
                    self._db.execute(
                        "CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, tick INTEGER, "
                        "kind TEXT, agent TEXT, phase TEXT, body BLOB NOT NULL)"
                    )
                    self._db.execute("CREATE INDEX IF NOT EXISTS phases ON events(phase,seq)")
                    self._db.execute("CREATE INDEX IF NOT EXISTS turns ON events(kind,agent,tick)")
                first = self._rows("WHERE seq=1")
                if first:
                    if first[0].payload.get("phase") != "round_run_started":
                        raise ValueError("missing journal configuration")
                    self._config = RunConfig.model_validate(first[0].payload.get("config"))
                    if self._config.run_id != first[0].run_id or (
                        config is not None and config != self._config
                    ):
                        raise ValueError("journal configuration mismatch")
                elif config is not None:
                    self._config = RunConfig.model_validate(config.model_dump())
                    self._emit(
                        0,
                        EventKind.RUN_LIFECYCLE,
                        {
                            "phase": "round_run_started",
                            "config": self._config.model_dump(mode="json"),
                        },
                    )
                else:
                    raise ValueError("empty journal")
                self._agents = frozenset(self._config.agents)
                self._ordered_agents = tuple(sorted(self._agents))
                self._rules = core.Rules(
                    self._agents,
                    self._config.budget_cap_micro,
                    self._config.reproducibility_tier == "strict_inference",
                    MAX_PAUSES_PER_ROUND,
                )
        except BaseException:
            self.close()
            raise

    @property
    def config(self) -> RunConfig:
        return self._config.model_copy(deep=True)

    @property
    def in_transaction(self) -> bool:
        return self._db.in_transaction

    def close(self) -> None:
        self._db.close()

    def _invalidate(self) -> None:
        self._state: _Round | None = None
        self._trees: dict[str, dict[str, str]] = {}
        self._staged_trees: dict[str, dict[str, str]] = {}
        self._pins: tuple[object, ...] | None = None
        self._board_head: str | None = None

    @contextmanager
    def transaction(self) -> Generator[None]:
        # Recovery batches its disposable writes; each admission still has an
        # atomic savepoint. Live callers acquire the writer lock before checking
        # data_version, so an external commit cannot race a cache hit.
        nested = self._db.in_transaction
        self._db.execute("SAVEPOINT admission" if nested else "BEGIN IMMEDIATE")
        try:
            version = self._db.execute("PRAGMA data_version").fetchone()[0]
            if version != self._data_version or self._db.total_changes != self._changes:
                self._invalidate()
                self._data_version = version
                self._changes = self._db.total_changes
            yield
            if nested:
                self._db.execute("RELEASE admission")
            else:
                self._db.commit()
        except BaseException:
            if nested:
                self._db.execute("ROLLBACK TO admission")
                self._db.execute("RELEASE admission")
            else:
                self._db.rollback()
            self._invalidate()
            raise

    def _rows(self, clause: str, *args: object) -> tuple[SwarmEvent, ...]:
        events: list[SwarmEvent] = []
        for row in self._db.execute(
            "SELECT seq,tick,kind,agent,phase,body FROM events " + clause, args
        ):
            e = SwarmEvent.model_validate_json(row[5], strict=True)
            if row[:5] != (e.seq, e.tick, e.kind.value, e.agent_id, e.payload.get("phase")):
                raise ValueError("journal index disagrees with event")
            events.append(e)
        return tuple(events)

    def events_after(self, seq: int) -> tuple[SwarmEvent, ...]:
        return self._rows("WHERE seq>? ORDER BY seq", seq)

    def events(self) -> tuple[SwarmEvent, ...]:
        return self.events_after(0)

    def snapshot_events(self, *, max_events: int, max_bytes: int) -> tuple[SwarmEvent, ...]:
        """Caller holds a transaction; bound allocation before loading any rows."""
        count, size = self._db.execute(
            "SELECT count(*), coalesce(sum(length(body)+1),0) FROM events"
        ).fetchone()
        if count > max_events or size > max_bytes:
            raise ValueError("checkpoint event or byte limit exceeded")
        return self.events()

    def _emit(
        self, tick: int, kind: EventKind, payload: dict[str, Any], agent: str | None = None
    ) -> None:
        seq = self._db.execute("SELECT coalesce(max(seq),0)+1 FROM events").fetchone()[0]
        e = build_event(
            run_id=self._config.run_id,
            seq=seq,
            tick=tick,
            ts_ms=0,
            agent_id=agent,
            kind=kind,
            node_id=PRIVATE_JOURNAL_NODE,
            payload=payload,
        )
        self._db.execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?)",
            (seq, tick, kind.value, agent, payload.get("phase"), canonical_json_bytes(e)),
        )

        self._changes = self._db.total_changes
        if self._state is not None:
            self._apply(self._state, e)

    def _round(self) -> _Round:
        if self._state is not None:
            return self._state
        last = self._rows("WHERE phase='round_checkpoint' ORDER BY seq DESC LIMIT 1")
        p = last[0].payload if last else {}
        replacement = self._rows("WHERE phase='resumed_checkpoint' ORDER BY seq DESC LIMIT 1")
        sealed = [fact for e in (*last, *replacement) if (fact := _fact(e))]
        if self._db.execute("SELECT 1 FROM events WHERE phase='sku_transition' LIMIT 1").fetchone():
            sealed.append(core.Mixed())
        tail = self.events_after(last[0].seq if last else 1)
        staged = [Turn.model_validate(e.payload) for e in tail if e.kind is EventKind.LLM_TURN]
        self._state = _Round(
            core.rebuild(self._config.gpu_sku, sealed, [f for e in tail if (f := _fact(e))]),
            p.get("frontier_sha256", _EMPTY),
            p.get("agent_workspaces", {}),
            {t.agent_id: t for t in staged},
        )
        return self._state

    def _apply(self, r: _Round, e: SwarmEvent) -> None:
        fact = _fact(e)
        if fact is None:
            return
        r.core = core.apply(r.core, fact)
        if e.kind is EventKind.LLM_TURN:
            t = Turn.model_validate(e.payload)
            r.staged[t.agent_id] = t
        elif isinstance(fact, core.Barrier):
            r.frontier = e.payload["frontier_sha256"]
            r.chains = e.payload["agent_workspaces"]
            # A reopened journal may have staged turns but no cached trees.
            for agent in r.staged:
                self._trees.pop(agent, None)
            self._trees.update(self._staged_trees)
            self._staged_trees.clear()
            r.staged.clear()

    def _admit(self, request: core.Request) -> tuple[core.Fact, ...]:
        return core.admit(self._round().core, request, self._rules)

    def _pending(self, r: _Round) -> tuple[str, ...]:
        return tuple(a for a in self._ordered_agents if r.core.pending(a))

    def summary_in_transaction(self) -> dict[str, Any]:
        r = self._round()
        return {
            "run_id": self._config.run_id,
            "round_idx": r.core.index,
            "spent_micro": r.core.spent,
            "reserved_micro": r.core.reserved,
            "losses": r.core.losses,
            "tier": "execution_exact_mixed_sku"
            if r.core.mixed
            else self._config.reproducibility_tier,
            "paused": r.core.paused,
            "gpu_sku": r.core.sku,
            "board_seq_watermark": r.core.posts,
            "frontier_sha256": r.frontier,
            "pending_agents": self._pending(r),
        }

    def summary(self) -> dict[str, Any]:
        with self.transaction():
            return self.summary_in_transaction()

    def reserve(self, round_idx: int, agent: str, ceiling: int) -> None:
        if type(ceiling) is not int or not 0 <= ceiling < 2**63 or type(round_idx) is not int:
            raise ValueError("invalid reservation")
        with self.transaction():
            if not self._admit(core.Reserve(round_idx, agent, ceiling)):
                return
            self._emit(
                round_idx,
                EventKind.RUN_LIFECYCLE,
                {"phase": "turn_reserved", "ceiling_micro": ceiling},
                agent,
            )

    def terminal(self, round_idx: int, agent: str, status: Terminal, cost_micro: int = 0) -> None:
        """Finish a round slot without inventing a response, patch or verdict."""
        if (
            type(round_idx) is not int
            or type(cost_micro) is not int
            or cost_micro < 0
            or status not in ("refused", "budget_exhausted", "agent_failed")
        ):
            raise ValueError("invalid terminal outcome")
        with self.transaction():
            if not self._admit(core.Terminal(round_idx, agent, status, cost_micro)):
                return
            self._emit(
                round_idx,
                EventKind.RUN_LIFECYCLE,
                {"phase": "turn_terminal", "status": status, "cost_micro": cost_micro},
                agent,
            )

    def _workspace(self, agent: str, round_idx: int) -> dict[str, str]:
        if agent not in self._agents:
            raise ValueError("unknown agent")
        if agent in self._trees:
            return self._trees[agent]
        tree = self._config.oracle.base_files
        for e in self._rows(
            "WHERE kind='llm.turn' AND agent=? AND tick<? ORDER BY tick", agent, round_idx
        ):
            t = Turn.model_validate(e.payload)
            tree = apply_delta(tree, self.files.patch(t.patch_sha256))
            if workspace_digest(tree) != t.workspace_sha256:
                raise ValueError("workspace digest mismatch")
        self._trees[agent] = tree
        return tree

    def workspace(self, agent: str) -> dict[str, str]:
        with self.transaction():
            return self._workspace(agent, self._round().core.index).copy()

    def stage(self, t: Turn, patch: bytes) -> None:
        t = Turn.model_validate(t.model_dump())
        if len(patch) > PATCH_BYTES or digest(patch) != t.patch_sha256:
            raise ValueError("patch digest mismatch")
        with self.transaction():
            r = self._round()
            request = core.Stage(
                t.round_idx,
                t.agent_id,
                t.cost_micro,
                t.gpu_sku,
                t.preemption_count_at_commit,
                repeat=t.round_idx == r.core.index and r.staged.get(t.agent_id) == t,
            )
            if not self._admit(request):
                return
            seed = turn_seed(self._config.run_seed, t.agent_id, t.round_idx)
            key = turn_key(self._config.run_id, t.agent_id, t.round_idx, 0, t.prompt_sha256, seed)
            if t.turn_seed != seed or t.turn_key != key:
                raise ValueError("turn does not match active reservation or backend")
            if self._config.reproducibility_tier == "strict_inference":
                profile = tuple(getattr(t, k) for k in _PROFILE_PINS)
                if self._pins is None:
                    previous = self._rows("WHERE kind='llm.turn' ORDER BY seq LIMIT 1")
                    self._pins = (
                        tuple(previous[0].payload[k] for k in _PROFILE_PINS)
                        if previous
                        else profile
                    )
                if self._pins != profile:
                    raise ValueError("strict inference profile changed")
            tree = apply_delta(self._workspace(t.agent_id, t.round_idx), patch)
            if (
                workspace_digest(tree) != t.workspace_sha256
                or self._config.oracle.verdict(tree) != t.oracle_verdict
            ):
                raise ValueError("workspace or oracle mismatch")
            self.files.put_patch(patch)
            self._emit(t.round_idx, EventKind.LLM_TURN, t.model_dump(mode="json"), t.agent_id)
            self._staged_trees[t.agent_id] = tree

    def board_chain(self) -> tuple[str, ...]:
        return tuple(
            e.payload["post_sha256"] for e in self._rows("WHERE kind='board.post' ORDER BY seq")
        )

    def seal(self) -> None:
        with self.transaction():
            r = self._round()
            (barrier,) = self._admit(core.Seal())
            assert isinstance(barrier, core.Barrier)
            if self._board_head is None:
                last = self._rows("WHERE kind='board.post' ORDER BY seq DESC LIMIT 1")
                self._board_head = last[0].payload["post_sha256"] if last else _EMPTY
            head, watermark, frontier = self._board_head, r.core.posts, r.frontier
            chains = {a: r.chains.get(a, _EMPTY) for a in self._config.agents}
            for agent, t in sorted(r.staged.items()):
                watermark += 1
                head = canonical_sha256((head, barrier.index, agent, watermark, t.board_post_draft))
                self._emit(
                    barrier.index,
                    EventKind.BOARD_POST,
                    {"text": t.board_post_draft, "board_seq": watermark, "post_sha256": head},
                    agent,
                )
                verdict = {"verdict": t.oracle_verdict, "workspace_sha256": t.workspace_sha256}
                self._emit(barrier.index, EventKind.ORACLE_VERDICT, verdict, agent)
                if t.oracle_verdict == "pass":
                    frontier = canonical_sha256((frontier, barrier.index, agent, verdict))
                    self._emit(
                        barrier.index,
                        EventKind.FRONTIER_UPDATE,
                        {"frontier_sha256": frontier},
                        agent,
                    )
                chains[agent] = canonical_sha256((chains[agent], t.patch_sha256))
            self._board_head = head
            self._emit(
                barrier.index,
                EventKind.RUN_LIFECYCLE,
                {
                    "phase": "round_checkpoint",
                    "round_idx": barrier.index,
                    "board_seq_watermark": barrier.posts,
                    "frontier_sha256": frontier,
                    "agent_workspaces": chains,
                    "spent_micro": barrier.spent,
                    "preemption_count": barrier.losses,
                },
            )

    def pause(self, backend: str, reason: str) -> None:
        with self.transaction():
            r = self._round()
            self._admit(core.Pause())
            self._emit(
                r.core.index,
                EventKind.RUN_LIFECYCLE,
                {
                    "phase": "paused_preemption",
                    "round_idx": r.core.index,
                    "pending_agents": self._pending(r),
                    "lost_backend_id": backend,
                    "reason": reason,
                },
            )

    def replace(
        self, backend: str, sku: str, manifest: str, *, allow_mixed_sku: bool = False
    ) -> bool:
        if type(allow_mixed_sku) is not bool:
            raise ValueError("invalid SKU policy")
        with self.transaction():
            r = self._round()
            facts = self._admit(core.Replace(sku, allow_mixed_sku))
            if not facts:
                return False
            if core.Mixed() in facts:
                self._emit(
                    r.core.index,
                    EventKind.RUN_LIFECYCLE,
                    {
                        "phase": "sku_transition",
                        "from_sku": r.core.sku,
                        "to_sku": sku,
                        "reproducibility_tier": "execution_exact_mixed_sku",
                    },
                )
            self._emit(
                r.core.index,
                EventKind.RUN_LIFECYCLE,
                {
                    "phase": "resumed_checkpoint",
                    "from_round_idx": r.core.index,
                    "resumed_from_manifest_sha256": manifest,
                    "replacement_backend_id": backend,
                    "gpu_sku": sku,
                },
            )
            return True
