"""Loss-curve bridge, on real telemetry stores, real ledgers and really signed receipts."""

import json
import shutil
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import ed25519
from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
)
from swarmlab.contracts.ledger_import import ensure_ledger
from swarmlab.harness.live_agent import RepoSource
from swarmlab.sandbox.witness import AntiVacuityConfig
from swarmlab.telemetry import loss_curve_bridge as m
from swarmlab.telemetry import phase1_packager
from swarmlab.telemetry.loss_curve_inbox import (
    MAX_POINTS_PER_SERIES,
    CostAxis,
    DecisionCategory,
    DecisionInbox,
    DecisionItem,
    DecisionStatus,
    LossCurveDashboard,
    RunKind,
    decision_receipt,
    load_dashboard_json,
)
from swarmlab.telemetry.loss_curve_ingestor import EpisodeKind, IngestError
from swarmlab.telemetry.schema import SourceRuntime
from swarmlab.telemetry.store import TelemetryStore
from test_fleet_dvr_board import CHECK_PY, NoteChat, _git
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker
from witness_signing import REJECT, WITNESS_KEY, seal, sign_receipt

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
START = int(NOW.timestamp() * 1000)
KEY = WITNESS_KEY.public_key_hex
OTHER = ed25519.keypair_from_seed(b"\x09" * 32)
USD, WALL, TOKENS = CostAxis.USD, CostAxis.WALL_S, CostAxis.TOKENS
VACUOUS = Verdict.REJECTED_VACUOUS
type Edit = Callable[[VerificationReceipt], VerificationReceipt]


def spec(name: str = "task-a", baseline: float | None = 10.0) -> ProblemSpec:
    return ProblemSpec(
        problem_id=name,
        title="Task",
        description="A task.",
        repo_url="https://example.com/repo",
        base_sha="a" * 40,
        verifier=VerifierSpec(
            command=("check", "it"), metric_key="loss", direction=MetricDirection.MINIMIZE
        ),
        baseline_metric=baseline,
    )


class Run:
    """Writes a run directory with the same store and ledger classes as the fleet runner."""

    def __init__(
        self,
        root: Path,
        name: str = "run-1",
        *,
        problem: ProblemSpec | None = None,
        ledger: str = "sqlite",
        cap: float = 50.0,
        at: int = 0,
        arm: str | None = "swarm",
        model: str = "model-x",
    ) -> None:
        self.path, self.name, self.model = root / name, name, model
        self.problem = problem or spec()
        self.clock, self.count = START + at * 1000, 0
        self.path.mkdir()
        if arm is not None:
            (self.path / "meta.json").write_text(json.dumps({"arm": arm, "run_id": name}))
        self.book: LedgerStore | None = None
        if ledger != "none":
            if ledger == "sqlite":
                (self.path / "ledger").mkdir()
                ensure_ledger(self.path / "ledger")
            self.book = LedgerStore(self.path / "ledger")
            self.book.save_problem(self.problem)
        self.emit("run.lifecycle", {"phase": "started", "max_budget_usd": cap})

    @property
    def db(self) -> Path:
        return self.path / "telemetry.sqlite"

    def emit(self, kind: str, payload: dict[str, Any], key: str | None = None) -> None:
        if key is not None:
            payload = {"rollout_id": key, "problem_id": self.problem.problem_id, **payload}
        with TelemetryStore(self.db) as store:
            store.append(
                self.name,
                kind=kind,
                tick=0,
                ts_ms=self.clock,
                payload=payload,
                # The runner names no model on a leg.
                model_id=self.model if key and kind != "leg.completed" else None,
            )

    def turn(self, key: str, usd: float = 1.0, source: str = "provider", **more: Any) -> None:
        fields = {"turn": 0, "prompt_tokens": 90, "completion_tokens": 10}
        self.emit("llm.turn", {**fields, "cost_usd": usd, "cost_source": source, **more}, key)

    def attempt(self) -> Attempt:
        draft = Attempt(
            attempt_id="0" * 64,
            problem_id=self.problem.problem_id,
            base_sha=self.problem.base_sha,
            contributor_id="tester",
            model=ModelInfo(family="test", model_name=self.model),
            hypothesis="private hypothesis",
            patch_diff=f"private patch {self.name} {self.count}",
            created_at=NOW,
            metadata={"cost_usd": "1.0", "prompt_tokens": "90", "completion_tokens": "10"},
        )
        return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})

    def receipt(
        self,
        attempt: Attempt,
        score: float | None,
        verdict: Verdict = Verdict.PASS,
        *,
        level: int = 4,
        signed: bool = True,
        key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    ) -> VerificationReceipt:
        passed = verdict is Verdict.PASS
        local = passed and not signed
        draft = VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id=attempt.attempt_id,
            problem_id=self.problem.problem_id,
            verdict=verdict,
            metric_value=score if passed else None,
            evidence_level=EvidenceLevel(level if passed else 0),
            sandbox_kind=SandboxKind.LOCAL_PROCESS if local else SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=not local,
            allow_unsandboxed_reason="test" if local else None,
            stdout_sha256="0" * 64,
            stderr_sha256="0" * 64,
            duration_seconds=1.0,
            environment_digest="e" * 64,
            replayed_from_base_sha=self.problem.base_sha,
            verified_at=datetime.fromtimestamp(self.clock / 1000, UTC),
        )
        return sign_receipt(draft, self.problem, attempt, key=key) if signed else seal(draft)

    def episode(
        self,
        score: float | None = None,
        verdict: Verdict = Verdict.PASS,
        *,
        usd: float = 1.0,
        source: str = "provider",
        stop: str = "no_patch",
        others: tuple[float, ...] = (),
        edit: Edit | None = None,
        told: dict[str, Any] | None = None,
        leg: bool = True,
        turns: bool = True,
        spent: float | None = None,
        **receipt: Any,
    ) -> str:
        """One episode of ten seconds. Without a score or a failed verdict it submits nothing."""
        key = f"{self.name}-0123abcd-{self.count:06d}"
        self.count += 1
        self.clock += 10_000
        if turns:
            self.turn(key, usd, source)
        found = None
        if score is not None or verdict is not Verdict.PASS:
            found = self.attempt()
            if self.book is not None:
                self.book.save_attempt(found)
            proofs = [self.receipt(found, s, verdict, **receipt) for s in (score, *others)]
            proofs = [edit(p) for p in proofs] if edit else proofs
            if self.book is not None:
                for proof in proofs:
                    self.book.save_receipt(proof)
            first = proofs[0]
            event = {
                "attempt_id": found.attempt_id,
                "receipt_id": first.receipt_id,
                "verdict": first.verdict.value,
                "metric_value": first.metric_value,
                "evidence_level": int(first.evidence_level),
                "security_acceptance": first.security_acceptance,
                "replicates": len(proofs),
            }
            self.emit("oracle.verdict", event | (told or {}), key)
        if leg:
            done = {
                "leg_id": key,
                "attempt_id": found.attempt_id if found else None,
                "spent_usd": (usd if turns else 0.0) if spent is None else spent,
                "stop_reason": "submitted" if found else stop,
            }
            self.emit("leg.completed", done, key)
        return found.attempt_id if found else key

    def finish(self, reason: str = "episodes complete") -> None:
        self.emit("run.lifecycle", {"phase": "finished", "summary": {"stop_reason": reason}})


GOALS = {EpisodeKind.REPEAT: m.Goal(0.0), EpisodeKind.TRANSFER: m.Goal(0.0)}


def collect(*runs: Run | m.RunInput, **options: Any) -> LossCurveDashboard:
    given = [r if isinstance(r, m.RunInput) else m.RunInput(r.path) for r in runs]
    goals = options.pop("goals", GOALS)
    options = {"source": "Test runs."} | options
    return m.collect(given, goals, title="Live", **options)


def refused(match: str, *runs: Run | m.RunInput, **options: Any) -> None:
    with pytest.raises(IngestError, match=match) as caught:
        collect(*runs, **options)
    assert "private" not in str(caught.value)


def items(board: LossCurveDashboard, rule: str) -> list[DecisionItem]:
    return [item for item in board.inbox.items if item.item_id.startswith(rule)]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


# Curves --------------------------------------------------------------------


@pytest.mark.parametrize("ledger", ["sqlite", "files"])
def test_signed_run_becomes_one_curve(tmp_path: Path, ledger: str) -> None:
    run = Run(tmp_path, ledger=ledger)
    run.episode(6.0)
    run.episode(usd=2.0)  # Submitted nothing, but was paid for.
    run.episode(None, Verdict.FAIL, usd=0.5)
    run.episode(3.0)
    run.finish()
    (series,) = collect(run, witness_pubkeys=(KEY,)).series
    assert [p.score for p in series.points] == [6.0, None, None, 3.0]
    assert [p.usd for p in series.points] == [1.0, 3.0, 3.5, 4.5]
    assert [p.wall_s for p in series.points] == [10.0, 20.0, 30.0, 40.0]
    assert series.total_cost(TOKENS) == 400
    assert series.best_verified_oracle() == 3.0
    assert (series.ablation_group, series.model_version) == ("swarm", "model-x")
    assert (series.metric.name, series.metric.baseline) == ("loss", 10.0)
    assert series.points[1].note == "No submission: no_patch"


def test_repeat_and_transfer_stay_apart(tmp_path: Path) -> None:
    first, second = Run(tmp_path), Run(tmp_path, "run-2", problem=spec("task-b"))
    first.episode(5.0)
    second.episode(4.0)
    moved = m.RunInput(second.path, EpisodeKind.TRANSFER)
    board = collect(first, moved)
    assert {s.run_kind: s.points[0].score for s in board.series} == {
        RunKind.REPEAT_TASK: 5.0,
        RunKind.TRANSFER: 4.0,
    }
    refused("transfer runs need a target", first, moved, goals={EpisodeKind.REPEAT: m.Goal(0.0)})
    same = Run(tmp_path, "run-3", arm="other")
    same.episode(4.0)
    refused("both repeat and transfer", first, m.RunInput(same.path, EpisodeKind.TRANSFER))


def test_runs_of_one_arm_join_in_time_order(tmp_path: Path) -> None:
    late, early = Run(tmp_path, "late", at=1000), Run(tmp_path, "early")
    late.episode(3.0)
    early.episode(6.0)
    (series,) = collect(late, early).series
    assert [p.score for p in series.points] == [6.0, 3.0]
    clash = Run(tmp_path, "clash", at=5)
    clash.episode(4.0)
    refused("overlaps another run", early, clash)
    refused("same run is given twice", early, early)


def test_worse_middle_replicate_counts(run: Run) -> None:
    run.episode(3.0, others=(5.0,))
    assert collect(run).series[0].points[0].score == 5.0


def test_running_store_is_read_without_a_trace(run: Run) -> None:
    run.episode(6.0)
    run.count += 1
    run.turn("run-1-0123abcd-000009", 0.25)
    with TelemetryStore(run.db) as writer:  # Keeps the WAL open, as a live runner does.
        before = sorted((p, p.stat().st_mtime_ns) for p in run.path.rglob("*"))
        board = collect(run)
        assert sorted((p, p.stat().st_mtime_ns) for p in run.path.rglob("*")) == before
        assert writer.count_events("run-1") == 5
    assert len(board.series[0].points) == 1
    assert "in flight, not shown: 1, with $0.25" in board.source
    run.finish()  # Now the open episode is over, and its cost belongs to the curve.
    points = collect(run).series[0].points
    assert points[-1].usd == 1.25 and points[-1].note == "Abandoned without a result"


def test_too_many_attempts_are_refused_while_runs_are_added(tmp_path: Path) -> None:
    first, second = Run(tmp_path, ledger="none"), Run(tmp_path, "run-2", ledger="none", at=9000)
    for run, count in ((first, MAX_POINTS_PER_SERIES), (second, 1)):
        for _ in range(count):
            run.episode(turns=False)
    goal = m.Goal(0.0, 10.0, "loss", MetricDirection.MINIMIZE)
    options: dict[str, Any] = {"goals": {EpisodeKind.REPEAT: goal}}
    assert len(collect(first, **options).series[0].points) == MAX_POINTS_PER_SERIES
    # The third run does not exist, so the refusal comes before all runs are read.
    missing = m.RunInput(tmp_path / "missing")
    refused("run 2: more than 512 attempts", first, second, missing, **options)


# Cost ----------------------------------------------------------------------


@pytest.mark.parametrize("source", ["free", "held", "unheard-of"])
def test_unmetered_cost_is_not_zero(run: Run, source: str) -> None:
    run.episode(6.0)
    run.episode(5.0, usd=0.0, source=source)
    board = collect(run)
    assert board.series[0].total_cost(USD) is None
    assert board.series[0].total_cost(WALL) == 20.0
    assert "Curves without usd, because an attempt lacks it: 1." in board.source


def test_no_call_costs_a_real_zero(run: Run) -> None:
    run.episode(turns=False, stop="worker_error")
    run.episode(6.0)
    (series,) = collect(run).series
    assert [p.usd for p in series.points] == [0.0, 1.0]
    assert series.points[0].verdict is Verdict.ERROR


def test_lost_or_failed_calls_make_the_price_unknown(tmp_path: Path) -> None:
    cases: dict[str, dict[str, Any]] = {"a": {"spent": 5.0}, "b": {"stop": "llm_error"}}
    for name, options in cases.items():
        run = Run(tmp_path, name)
        run.episode(6.0)
        run.episode(**options)
        assert collect(run).series[0].total_cost(USD) is None


def test_bad_costs_are_refused(tmp_path: Path) -> None:
    cases: dict[str, dict[str, Any]] = {
        "a": {"cost_usd": -1.0},
        "b": {"cost_usd": True},
        "c": {"prompt_tokens": -5},
        "d": {"turn": "0"},
    }
    for name, changes in cases.items():
        run = Run(tmp_path, name)
        run.turn("e", **changes)
        refused("cost_usd|prompt_tokens|turn", run)


# Evidence ------------------------------------------------------------------


def test_forged_signatures_are_refused(tmp_path: Path) -> None:
    def score(proof: VerificationReceipt) -> VerificationReceipt:
        return seal(proof.model_copy(update={"metric_value": 0.5}))

    def strip(proof: VerificationReceipt) -> VerificationReceipt:
        return seal(proof.model_copy(update={"signature_hex": None, "signer_pubkey_hex": None}))

    def flip(proof: VerificationReceipt) -> VerificationReceipt:
        return seal(proof.model_copy(update={"signature_hex": "0" * 128}))

    for number, edit in enumerate((score, strip, flip)):
        run = Run(tmp_path, f"run-{number}")
        run.episode(6.0, edit=edit)
        refused("no valid Witness signature", run)


def test_keys_must_be_trusted(tmp_path: Path) -> None:
    run = Run(tmp_path)
    run.episode(6.0, key=OTHER)
    board = collect(run)
    assert board.series[0].best_verified_oracle() == 6.0
    assert "Witness keys are not pinned: 1 receipts above E2" in board.source
    assert "not pinned" not in collect(run, witness_pubkeys=(OTHER.public_key_hex,)).source
    refused("no valid Witness signature", run, witness_pubkeys=(KEY,))
    refused("expected 64 lowercase hex", run, witness_pubkeys=("private",))
    weak = Run(tmp_path, "weak")
    weak.episode(6.0, signed=False, level=2)
    assert collect(weak).series[0].best_verified_oracle() is None
    refused("no valid Witness signature", weak, witness_pubkeys=(KEY,))


def test_signature_is_bound_to_the_patch(tmp_path: Path) -> None:
    source, target = Run(tmp_path, "a"), Run(tmp_path, "b")
    foreign = source.receipt(source.attempt(), 1.0)
    target.episode(
        6.0,
        edit=lambda p: seal(foreign.model_copy(update={"attempt_id": p.attempt_id})),
    )
    refused("another patch or command", target)


def test_one_replay_cannot_back_two_attempts(run: Run) -> None:
    def reuse(proof: VerificationReceipt) -> VerificationReceipt:
        # Both signatures are valid, so only the shared nonce gives the copy away.
        assert run.book is not None
        attempt = run.book.load_attempt(proof.attempt_id)
        return sign_receipt(proof, run.problem, attempt, nonce="f" * 32)

    run.episode(6.0, edit=reuse)
    assert collect(run)
    run.episode(5.0, edit=reuse)
    refused("share one Witness replay", run)


@pytest.mark.parametrize("pubkeys", [(), (KEY,)])
@pytest.mark.parametrize("levels", [(2, 4), (4, 2)])
def test_replicates_of_mixed_evidence_are_refused(
    run: Run, levels: tuple[int, int], pubkeys: tuple[str, ...]
) -> None:
    left = iter(levels)

    def lower(proof: VerificationReceipt) -> VerificationReceipt:
        return seal(proof.model_copy(update={"evidence_level": EvidenceLevel(next(left))}))

    run.episode(5.0, others=(5.0,), edit=lower)
    refused("replicates differ in evidence_level", run, witness_pubkeys=pubkeys)


def test_replicates_of_mixed_acceptance_are_refused(run: Run) -> None:
    left = iter((True, False))

    def drop(proof: VerificationReceipt) -> VerificationReceipt:
        assert run.book is not None
        changes = {"evidence_level": EvidenceLevel.LIMITED, "security_acceptance": next(left)}
        attempt = run.book.load_attempt(proof.attempt_id)
        return sign_receipt(proof.model_copy(update=changes), run.problem, attempt)

    run.episode(5.0, others=(5.0,), edit=drop)
    refused("replicates differ in security_acceptance", run)


@pytest.mark.parametrize("ledger_only", [False, True])
def test_replicates_must_be_separate_replays_of_one_environment(
    tmp_path: Path, ledger_only: bool
) -> None:
    for name, reason in (("environment", "differ in environment_digest"), ("run", "one run_id")):
        run = Run(tmp_path, name)
        digests = iter("ef")

        def resign(
            proof: VerificationReceipt,
            run: Run = run,
            name: str = name,
            digests: Iterator[str] = digests,
        ) -> VerificationReceipt:
            assert run.book is not None
            attempt = run.book.load_attempt(proof.attempt_id)
            if name == "run":
                return sign_receipt(proof, run.problem, attempt, run_id="same-run")
            moved = proof.model_copy(update={"environment_digest": next(digests) * 64})
            return sign_receipt(moved, run.problem, attempt)

        run.episode(5.0, others=(4.0,), edit=resign)
        if ledger_only:
            run.db.unlink()
        refused(reason, run, ledger_only=ledger_only)


def _second_fails(run: Run, verdict: Verdict) -> Edit:
    """The second replicate did not even start, so it has no evidence or environment."""
    seen = list[str]()

    def edit(proof: VerificationReceipt) -> VerificationReceipt:
        seen.append(proof.receipt_id)
        if len(seen) == 1:
            return proof
        assert run.book is not None
        failed = run.receipt(run.book.load_attempt(proof.attempt_id), None, verdict, signed=False)
        return seal(failed.model_copy(update={"environment_digest": "0" * 64}))

    return edit


def test_a_failed_replicate_decides(tmp_path: Path) -> None:
    run = Run(tmp_path)
    run.episode(5.0, others=(4.0,), edit=_second_fails(run, Verdict.ERROR))
    refused("a replicate failed but the attempt was passed", run)
    run.db.unlink()
    (point,) = collect(run, ledger_only=True).series[0].points
    assert (point.verdict, point.score) == (Verdict.ERROR, None)


def test_replicates_that_fail_differently_are_named_as_such(tmp_path: Path) -> None:
    reasons = set[str]()
    # Receipts are sorted by id, so some of these runs see the other verdict first.
    for number in range(12):
        run = Run(tmp_path, f"run-{number}")
        edit = _second_fails(run, Verdict.TIMEOUT)
        run.episode(None, Verdict.FAIL, others=(0.0,), edit=edit)
        try:
            collect(run)
        except IngestError as error:
            reasons.add(str(error))
    assert reasons == {"run 1: replicates failed with different verdicts"}


@pytest.mark.parametrize("ledger_only", [False, True])
def test_receipt_time_beyond_utc_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ledger_only: bool
) -> None:
    run = Run(tmp_path, ledger="files")
    # An overruled failure is not named by its row, so the ingestor never sees this receipt.
    unsigned = {"signature_hex": None, "signer_pubkey_hex": None}
    run.episode(None, VACUOUS, edit=lambda p: seal(p.model_copy(update=unsigned)))
    # The ledger refuses to write such a time, but the receipt id does not cover it.
    (path,) = (run.path / "ledger" / "receipts").iterdir()
    record = json.loads(path.read_text()) | {"verified_at": "9999-12-31T23:59:59-05:00"}
    path.write_text(json.dumps(record))
    if ledger_only:
        run.db.unlink()
    refused("verified_at is out of range", run, ledger_only=ledger_only)
    args = ["--repeat", str(run.path), "--target", "0", *["--ledger-only"] * ledger_only]
    assert command(tmp_path / "out", *args) == 1
    shown = capsys.readouterr().err
    assert shown.startswith("error: ") and "Traceback" not in shown


def test_self_reported_run_joins_a_run_with_receipts(tmp_path: Path) -> None:
    proven = Run(tmp_path)
    proven.episode(5.0)
    told = Run(tmp_path, "told", ledger="none", arm="other")
    told.episode(6.0, signed=False, level=2)
    told.episode()
    goal = m.Goal(0.0, 10.0, "loss", MetricDirection.MINIMIZE)
    options: dict[str, Any] = {"goals": {EpisodeKind.REPEAT: goal}}
    (alone,) = collect(told, **options).series
    assert [p.score for p in alone.points] == [6.0, None]
    assert alone.points[0].evidence_level is EvidenceLevel.LIMITED
    for order in ((proven, told), (told, proven)):
        series = {s.ablation_group: s for s in collect(*order, **options).series}
        assert series["other"] == alone
        assert series["swarm"].best_verified_oracle() == 5.0
    refused("no receipt to check", proven, told, witness_pubkeys=(KEY,), **options)
    strong = Run(tmp_path, "strong", ledger="none", arm="strong")
    strong.episode(1.0)
    refused("above E2 LIMITED needs its receipt", strong, **options)
    refused("above E2 LIMITED needs its receipt", proven, strong, **options)


def test_self_reported_pass_cannot_name_a_used_receipt(tmp_path: Path) -> None:
    proven, told = Run(tmp_path), Run(tmp_path, "told", ledger="none", arm="other")
    proven.episode(5.0)
    used = collect(proven).series[0].points[0].receipt_id
    told.episode(6.0, signed=False, level=2, told={"receipt_id": used})
    goal = m.Goal(0.0, 10.0, "loss", MetricDirection.MINIMIZE)
    refused("name the same receipt", proven, told, goals={EpisodeKind.REPEAT: goal})


def test_self_reported_pass_cannot_name_an_unselected_replicate(tmp_path: Path) -> None:
    proven, told = Run(tmp_path), Run(tmp_path, "told", ledger="none", arm="other")
    seen = list[str]()

    def note(proof: VerificationReceipt) -> VerificationReceipt:
        seen.append(proof.receipt_id)
        return proof

    proven.episode(3.0, others=(5.0,), edit=note)
    unselected, selected = seen
    assert collect(proven).series[0].points[0].receipt_id == selected
    told.episode(6.0, signed=False, level=2, told={"receipt_id": unselected})
    goal = m.Goal(0.0, 10.0, "loss", MetricDirection.MINIMIZE)
    for order in ((proven, told), (told, proven)):
        with pytest.raises(m.BridgeError, match="name the same receipt"):
            collect(*order, goals={EpisodeKind.REPEAT: goal})


def test_telemetry_must_agree_with_receipts(tmp_path: Path) -> None:
    for number, (told, reason) in enumerate(
        (
            ({"metric_value": 1.0}, "disagree about a verdict"),
            ({"verdict": "fail"}, "disagree about a verdict"),
            ({"replicates": 2}, "are missing"),
            ({"receipt_id": "f" * 64}, "are missing"),
            ({"verdict": "great"}, "unknown verdict"),
            ({"evidence_level": 9}, "invalid evidence"),
        )
    ):
        run = Run(tmp_path, f"run-{number}")
        run.episode(6.0, told=told)
        refused(reason, run)


def test_receipts_that_telemetry_lacks_are_refused(run: Run) -> None:
    run.episode(6.0)
    run.count += 1
    hidden = run.attempt()
    assert run.book is not None
    run.book.save_attempt(hidden)
    run.book.save_receipt(run.receipt(hidden, None, Verdict.FAIL))
    assert collect(run)  # A live run commits the receipt before it reports the verdict.
    run.finish()
    refused("does not show", run)


def test_bare_receipts(tmp_path: Path) -> None:
    run = Run(tmp_path, ledger="none")
    kept = list[VerificationReceipt]()

    def keep(proof: VerificationReceipt) -> VerificationReceipt:
        kept.append(proof)
        return proof

    run.episode(6.0, edit=keep)
    lines = "".join(p.model_dump_json() + "\n" for p in kept)
    (run.path / "receipts.jsonl").write_text(lines)
    refused("lacks baseline", run)
    goal = m.Goal(0.0, 10.0, "loss", MetricDirection.MINIMIZE)
    options: dict[str, Any] = {"goals": {EpisodeKind.REPEAT: goal}, "witness_pubkeys": (KEY,)}
    board = collect(run, **options)
    assert board.series[0].best_verified_oracle() == 6.0
    assert "could not be matched to a patch: 1" in board.source
    (run.path / "receipts.jsonl").write_text(lines * 2)
    refused("duplicate receipt_id", run, **options)
    (run.path / "receipts.jsonl").unlink()
    refused("no receipt to check", run, **options)


def test_given_goal_cannot_contradict_the_ledger(run: Run) -> None:
    run.episode(6.0)
    for goal in (
        m.Goal(0.0, baseline=11.0),
        m.Goal(0.0, metric_name="speed"),
        m.Goal(0.0, direction=MetricDirection.MAXIMIZE),
    ):
        refused("disagrees with the ledger", run, goals={EpisodeKind.REPEAT: goal})
    refused("better than the baseline", run, goals={EpisodeKind.REPEAT: m.Goal(20.0)})


def test_ledger_without_telemetry_is_opt_in(run: Run) -> None:
    run.episode(6.0)
    run.db.unlink()
    refused("no telemetry", run)
    board = collect(run, ledger_only=True)
    assert board.series[0].total_cost(USD) == 1.0
    assert "Runs without telemetry: 1." in board.source


def test_ledger_only_run_cannot_share_a_curve(tmp_path: Path) -> None:
    first, second = Run(tmp_path), Run(tmp_path, "run-2", at=1000)
    traced, other = Run(tmp_path, "run-3", at=2000), Run(tmp_path, "run-4", arm="other")
    for run in (first, second, traced, other):
        run.episode(6.0)
    for run in (first, second, other):
        run.db.unlink()
    # The receipts are far apart in time, but that does not show when the runs were going.
    for pair in ((first, second), (first, traced), (traced, first)):
        refused("cannot join another run of the same arm", *pair, ledger_only=True)
    board = collect(first, other, ledger_only=True)
    assert {s.ablation_group for s in board.series} == {"swarm", "other"}
    moved = Run(tmp_path, "run-5", problem=spec("task-b"))
    moved.episode(4.0)
    moved.db.unlink()
    transfer = m.RunInput(moved.path, EpisodeKind.TRANSFER)
    assert len(collect(first, transfer, ledger_only=True).series) == 2


def test_ledger_jsonl(tmp_path: Path) -> None:
    run = Run(tmp_path, ledger="files")
    run.episode(6.0)
    run.episode(None, Verdict.FAIL)
    run.episode(3.0)
    expected = collect(run, witness_pubkeys=(KEY,))
    lines = [
        json.dumps({"kind": kind, "record": json.loads(file.read_text())})
        for kind in ("problems", "attempts", "receipts")
        for file in sorted((run.path / "ledger" / kind).glob("*.json"))
    ]
    (run.path / "ledger.jsonl").write_text("\n".join(lines) + "\n")
    refused("two ledgers", run)
    shutil.rmtree(run.path / "ledger")
    assert collect(run, witness_pubkeys=(KEY,)) == expected
    (run.path / "ledger" / "transcripts").mkdir(parents=True)  # Holds no records.
    assert collect(run, witness_pubkeys=(KEY,)) == expected
    (run.path / "ledger" / "receipts").mkdir()
    refused("two ledgers", run)
    shutil.rmtree(run.path / "ledger")
    (run.path / "ledger.jsonl").write_text("\n".join([*lines, lines[-1]]) + "\n")
    refused("duplicate ledger record", run)


# Damaged and hostile input -------------------------------------------------


def _sql(path: Path, statement: str) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE events SET event_json = replace(event_json, '1.0', '0.1') WHERE seq = 2",
        "UPDATE events SET event_json = 'private' WHERE seq = 2",
        "UPDATE events SET event_sha256 = 'private' WHERE seq = 2",
        "DELETE FROM events WHERE seq = 2",
        "DROP TABLE events",
        "DELETE FROM run_provenance",
    ],
)
def test_damaged_events_are_refused(run: Run, statement: str) -> None:
    run.episode(6.0)
    _sql(run.db, statement)
    refused("run 1", run)


def test_imported_and_mixed_stores_are_refused(run: Run) -> None:
    run.episode(6.0)
    with TelemetryStore(run.db) as store:
        store.append("run-2", kind="run.lifecycle", tick=0, ts_ms=START)
    refused("more than one run", run)
    _sql(run.db, "DELETE FROM events WHERE run_id = 'run-2'")
    _sql(run.db, "DELETE FROM run_provenance WHERE run_id = 'run-2'")
    assert collect(run)
    _sql(run.db, f"UPDATE run_provenance SET source_runtime = '{SourceRuntime.SYNTHETIC.value}'")
    refused("not from a SwarmLab run", run)


def test_symlinks_are_refused(tmp_path: Path) -> None:
    run = Run(tmp_path)
    run.episode(6.0)
    link = tmp_path / "link"
    link.symlink_to(run.path)
    refused("symlink", m.RunInput(link))
    for name in ("telemetry.sqlite", "meta.json", "ledger"):
        real, away = run.path / name, tmp_path / f"away-{name}"
        real.rename(away)
        real.symlink_to(away)
        refused("symlink|not a plain directory", run)
        real.unlink()
        away.rename(real)
    assert collect(run)


def test_symlinked_receipt_file_is_refused(tmp_path: Path) -> None:
    run = Run(tmp_path, ledger="files")
    run.episode(6.0)
    (path,) = (run.path / "ledger" / "receipts").iterdir()
    away = tmp_path / "away.json"
    path.rename(away)
    path.symlink_to(away)
    refused("symlink", run)


def test_size_and_count_limits(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    run.episode(6.0)
    for name in ("MAX_DB_BYTES", "MAX_EVENTS", "MAX_RECORDS"):
        with monkeypatch.context() as patch:
            patch.setattr(phase1_packager, name, 2)
            refused("limit|too many", run)
    refused("expected 1 to", *[run] * (m.MAX_RUNS + 1))
    refused("expected 1 to")


def test_arm_must_be_known(tmp_path: Path) -> None:
    run = Run(tmp_path, arm=None)
    run.episode(6.0)
    refused("no valid arm", run)
    assert collect(m.RunInput(run.path, arm="solo")).series[0].ablation_group == "solo"
    named = Run(tmp_path, "run-2")
    named.episode(6.0)
    refused("names another arm", m.RunInput(named.path, arm="solo"))
    (named.path / "meta.json").write_text('{"arm": "swarm", "run_id": "private"}')
    refused("names another run", named)


# Decisions -----------------------------------------------------------------


def test_budget_stop_asks_for_the_same_cap(tmp_path: Path) -> None:
    run = Run(tmp_path, cap=2.0)
    run.episode(6.0)
    assert not collect(run).inbox.items
    run.finish("cluster budget exhausted")
    (item,) = collect(run).inbox.items
    assert (item.category, item.cost_usd_micros) == (DecisionCategory.SPEND_GO, 2_000_000)


def test_overrun_keeps_its_identity_while_the_run_goes_on(tmp_path: Path) -> None:
    run = Run(tmp_path, cap=1.5)
    run.episode(6.0)
    assert not items(collect(run), "budget-overrun")
    run.episode()
    (item,) = items(collect(run), "budget-overrun")
    assert item.urgency == 0
    run.episode()
    assert items(collect(run), "budget-overrun") == [item]


def test_vacuous_oracle_asks_once(run: Run) -> None:
    def overrule(proof: VerificationReceipt) -> VerificationReceipt:
        # The coordinator drops the whole proof when it disagrees with the Witness.
        fields = (
            "signature_hex",
            "signer_pubkey_hex",
            "hostile_set_sha256",
            "hostile_attestations",
        )
        return seal(proof.model_copy(update=dict.fromkeys(fields)))

    run.episode(None, VACUOUS, edit=overrule)
    run.episode(None, VACUOUS)
    board = collect(run, witness_pubkeys=(KEY,))
    (item,) = items(board, "vacuous-oracle")
    assert item.category is DecisionCategory.NOVEL_FAILURE
    assert [p.receipt_id is None for p in board.series[0].points] == [True, False]
    assert "Failures without a Witness signature: 1." in board.source


def test_plateau(run: Run) -> None:
    run.episode(6.0)
    for _ in range(m.PLATEAU_ATTEMPTS - 1):
        run.episode()
    assert not items(collect(run), "plateau")
    run.episode(7.0)
    (item,) = items(collect(run), "plateau")
    run.episode()
    assert items(collect(run), "plateau") == [item]
    assert not items(collect(m.RunInput(run.path, EpisodeKind.TRANSFER)), "plateau")
    run.episode(5.0)  # Progress again, so there is nothing left to ask.
    assert not items(collect(run), "plateau")


def test_no_plateau_once_the_target_is_reached(run: Run) -> None:
    run.episode(0.0)
    for _ in range(m.PLATEAU_ATTEMPTS):
        run.episode()
    assert not items(collect(run), "plateau")


def test_unverified_pass_streak(tmp_path: Path) -> None:
    def weak(run: Run, *scores: float) -> None:
        for score in scores:
            run.episode(score, signed=False, level=2)

    run, broken = Run(tmp_path), Run(tmp_path, "broken")
    weak(run, 6.0, 5.0)
    assert not items(collect(run), "unverified")
    weak(run, 4.0)
    (item,) = items(collect(run), "unverified")
    run.episode()  # The three passes are still not verified, so the question stays.
    weak(run, 3.5)
    assert items(collect(run), "unverified") == [item]
    run.episode(3.0)
    assert not items(collect(run), "unverified")

    weak(broken, 6.0, 5.0)
    broken.episode()  # A failure in between ends the streak.
    weak(broken, 4.0)
    assert not items(collect(broken), "unverified")
    broken.episode(None, Verdict.FAIL)
    weak(broken, 3.0, 2.0)
    assert not items(collect(broken), "unverified")
    weak(broken, 1.0)
    assert len(items(collect(broken), "unverified")) == 1


def _stored(path: Path, inbox: DecisionInbox) -> Path:
    path.write_text(inbox.model_dump_json())
    return path


def test_decisions_survive_the_next_export(tmp_path: Path) -> None:
    run = Run(tmp_path, cap=0.5)
    run.episode(6.0)
    board = collect(run)
    (item,) = board.inbox.items
    at = NOW + timedelta(hours=1)
    copied = json.loads(decision_receipt(item, DecisionStatus.APPROVED))
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"at": at.isoformat(), "receipt": copied}) + "\n")
    run.episode(5.0)
    decided = collect(run, receipt_log=log)
    assert [i.status for i in decided.inbox.items] == [DecisionStatus.APPROVED]
    again = collect(run, inbox=_stored(tmp_path / "inbox.json", decided.inbox))
    assert again.inbox == decided.inbox
    data = json.loads(decided.inbox.model_dump_json())
    data["items"][0]["title"] = "Something else"
    (tmp_path / "inbox.json").write_text(json.dumps(data))
    refused("an item differs", run, inbox=tmp_path / "inbox.json")


def test_full_inbox_refuses_instead_of_dropping(tmp_path: Path) -> None:
    run = Run(tmp_path, cap=0.5)
    run.episode(6.0)
    (item,) = collect(run).inbox.items
    other = DecisionItem.model_validate({**dict(item), "item_id": "other"})
    full = _stored(tmp_path / "inbox.json", DecisionInbox(capacity=1, items=(other,)))
    refused("the inbox is full", run, inbox=full)


# Command line --------------------------------------------------------------


def command(out: Path, *args: str) -> int:
    return m.main([*args, "--title", "Live", "--source", "Test runs.", "--out-dir", str(out)])


def test_command_is_deterministic_and_private(tmp_path: Path) -> None:
    run = Run(tmp_path, cap=0.5)
    run.episode(6.0)
    run.episode()
    args = ("--repeat", f"swarm={run.path}", "--target", "0", "--witness-pubkey", KEY)
    pages = list[tuple[bytes, bytes]]()
    for name in ("one", "two"):
        assert command(tmp_path / name, *args) == 0
        files = [(tmp_path / name / f).read_bytes() for f in ("dashboard.json", "index.html")]
        pages.append((files[0], files[1]))
    assert pages[0] == pages[1]
    text = b"".join(pages[0]).decode()
    assert "private" not in text and str(tmp_path) not in text
    assert load_dashboard_json(pages[0][0].decode()) == collect(run, witness_pubkeys=(KEY,))


def test_command_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = Run(tmp_path)
    run.episode(6.0)
    base = ("--repeat", str(run.path), "--target", "0")
    taken = tmp_path / "taken"
    taken.mkdir()
    for out, args in (
        (tmp_path / "out", base[:2]),
        (tmp_path / "out", (*base, "--witness-pubkey", OTHER.public_key_hex)),
        (tmp_path / "out", ("--repeat", str(tmp_path / "missing"), "--target", "0")),
        (tmp_path / "out", (*base, "--as-of", "2020-01-01T00:00:00+00:00")),
        (tmp_path / "out", (*base, "--as-of", "2030-01-01T00:00:00")),
        (run.path / "out", base),
        (taken, base),
    ):
        assert command(out, *args) == 1
        shown = capsys.readouterr().err
        assert shown.startswith("error: ") and str(tmp_path) not in shown
    assert not (tmp_path / "out").exists() and not list(taken.iterdir())
    assert not (run.path / "out").exists()


@pytest.mark.parametrize("option", ["--repeat", "--transfer"])
@pytest.mark.parametrize("value", ["swarm=", ""])
def test_command_refuses_an_empty_run_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], option: str, value: str
) -> None:
    with pytest.raises(SystemExit) as caught:
        command(tmp_path / "out", option, value, "--target", "0")
    assert caught.value.code == 2
    assert "the run directory is empty" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


# The real runner -----------------------------------------------------------


@pytest.fixture
def workers(tmp_path: Path) -> Iterator[list[FakeWorker]]:
    nodes = list[FakeWorker]()
    for number in (1, 2):
        root = tmp_path / f"node{number}"
        root.mkdir()
        node = FakeWorker(node=f"robot-swarm-{number}", root=root, signed=True)
        nodes.append(node.start())
    yield nodes
    for node in nodes:
        node.stop()


@pytest.mark.slow
def test_reads_what_the_fleet_runner_writes(tmp_path: Path, workers: list[FakeWorker]) -> None:
    repo = tmp_path / "mirror"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "value.txt").write_text("1\n")
    (repo / "check.py").write_text(CHECK_PY)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "seed")
    problem = ProblemSpec(
        problem_id="toy-score",
        title="toy",
        description="d",
        repo_url=str(repo),
        base_sha=_git(repo, "rev-parse", "HEAD").strip(),
        allowed_paths=("value.txt",),
        frozen_paths=("check.py",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=1.0,
    )
    gate = PatchGuardGate(AntiVacuityConfig(hostile_commands=(REJECT,)))
    values = [4, -1, 9]
    root = tmp_path / "live"
    FleetRunner(
        FleetConfig(
            tasks=(FleetTask(problem, RepoSource.from_problem(problem), gate),),
            worker_urls=tuple(w.url for w in workers),
            llm_factory=lambda i: NoteChat(values[i % len(values)], []),
            ledger_root=root / "ledger",
            concurrency=1,
            episodes=len(values),
            max_budget_usd=5,
            telemetry_db=root / "telemetry.sqlite",
            status_path=root / "status.json",
            run_id="live-1",
            worker_token=WORKER_TOKEN,
            trusted_witness_pubkeys=(KEY,),
        )
    ).run()
    board = m.collect(
        [m.RunInput(root, arm="swarm")],
        {EpisodeKind.REPEAT: m.Goal(9.0)},
        title="Live",
        source="Fleet run.",
        witness_pubkeys=(KEY,),
    )
    (series,) = board.series
    assert [p.score for p in series.points] == [4.0, None, 9.0]
    assert series.best_verified_oracle() == 9.0
    usd = series.total_cost(USD)
    assert usd is not None and abs(usd - 0.06) < 1e-9
    assert series.total_cost(TOKENS) == 660
    assert not board.inbox.items


# Lost telemetry ------------------------------------------------------------

LIFE = "run.lifecycle"
TRACKED: dict[str, Any] = {"phase": "started", "max_budget_usd": 50.0, "gap_tracking": 1}
HIDES = "May hide lost events: 1 runs."


@pytest.fixture
def tracked(run: Run) -> Run:
    """A run whose runner leaves gaps. The other fixtures write a start from before that."""
    run.db.unlink()
    run.emit(LIFE, TRACKED)
    return run


def test_page_says_what_the_recording_cannot_show(tracked: Run, tmp_path: Path) -> None:
    tracked.episode(6.0)
    assert "Partial runs: 1." in collect(tracked).source
    tracked.finish()

    def page(*runs: Run) -> str:
        return collect(*runs, witness_pubkeys=(KEY,)).source

    assert page(tracked) == "Test runs."
    old = Run(tmp_path, "old", arm="other", at=500)
    old.episode(5.0)
    old.finish()
    assert page(tracked, old) == f"Test runs. {HIDES}"
    tracked.emit(LIFE, {**TRACKED, "gap_tracking": True}, None)
    tracked.finish()
    assert page(tracked) == f"Test runs. {HIDES}"


def test_a_finish_counts_only_as_the_last_row(tracked: Run) -> None:
    tracked.episode(6.0)
    tracked.finish("cluster budget exhausted")
    assert items(collect(tracked), "budget-stop")
    tracked.emit("metric.sample", {"event": "noise"})
    board = collect(tracked)
    assert "Partial runs: 1." in board.source and not items(board, "budget-stop")
    assert len(board.series[0].points) == 1


def test_crash_and_restart_is_refused_and_a_clean_restart_is_not(tracked: Run) -> None:
    tracked.episode(6.0)
    tracked.finish()
    tracked.emit(LIFE, TRACKED)
    tracked.episode(5.0)
    assert len(collect(tracked).series[0].points) == 2
    tracked.emit(LIFE, TRACKED)
    tracked.episode(4.0)
    tracked.finish()
    refused("telemetry_incomplete: restarted without a finish", tracked)


@pytest.mark.parametrize("length", [400, 491, 492, 521, 522, 600])
def test_new_warnings_never_refuse_a_page_that_was_valid(run: Run, length: int) -> None:
    run.episode(6.0)
    run.finish()
    source = ("word " * 120)[: length - 1] + "x"
    # The fixture's keys are not pinned, which already takes some of the room.
    before = "Witness keys are not pinned: 1 receipts above E2 are signed by unchecked keys."
    if len(f"{source} {before}") > 600:
        refused("at most 600 characters", run, source=source)
        pinned = collect(run, source=source, witness_pubkeys=(KEY,)).source
        assert len(pinned) <= 600 and pinned.endswith(f"... {HIDES}" if length == 600 else HIDES)
        return
    text = collect(run, source=source).source
    assert len(text) <= 600 and text.endswith(f"{before} {HIDES}")
    fits = len(f"{source} {before} {HIDES}") <= 600
    assert text.startswith(f"{source} Witness" if fits else source[:400])
    assert ("... Witness" in text) is not fits


def test_the_warnings_fit_beside_every_other_note() -> None:
    proofs = m._Proofs(())
    proofs.unsigned_failures = 2048
    rows = m._Rows({}, proofs, flying=2048, flying_usd=1e15, ledger_only=16, bare=16)
    notes = list(m._notes(rows, {"usd": 16, "tokens": 16, "wall_s": 16}))
    notes.append(
        "Witness keys are not pinned: 2048 receipts above E2 are signed by unchecked keys."
    )
    rows.unfinished = rows.untracked = 16
    room = 600 - len(" ".join(["", *notes]))
    assert room > 1
    text = m._with_warnings(rows, ("ab " * 200)[: room - 1] + "x", notes)
    assert len(text) <= 600 and all(note in text for note in notes)
    assert "Partial runs: 16." in text and "May hide lost events: 16 runs." in text


def test_shortening_hides_neither_a_leak_nor_an_invalid_source(run: Run) -> None:
    run.episode(6.0)
    run.finish()
    secret = "_".join(["ghp", "a1B2" * 9])
    for source, reason in (
        (f"{'word ' * 111}{secret}", "credential"),
        (f"{'word ' * 113}bad\u200bword", "control or invisible"),
        (f"{'word ' * 113}word ", "trailing space"),
    ):
        refused(reason, run, source=source, witness_pubkeys=(KEY,))
