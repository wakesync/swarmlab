"""Tests for S3-B MAP-Elites branched frontier integration in FleetRunner and fleet_dvr."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.cluster.fleet_dvr import FLEET_EVENT_KINDS, project_fleet_payload
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerStore,
    ModelInfo,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    compute_receipt_id,
)
from swarmlab.core.map_elites import NicheArchive, NicheConfig, NicheEntry, describe_unified_diff
from swarmlab.harness import live_agent as live
from swarmlab.telemetry.flusher import flush_bundle, load_and_verify_bundle
from swarmlab.telemetry.schema import DetailLevel, EventKind, SourceRuntime, build_event
from swarmlab.telemetry.scrubber import event_leak_count, project_event_for_export
from swarmlab.telemetry.store import TelemetryStore
from test_fleet_dvr_board import NoteChat, _problem_stub, _receipt
from test_live_agent_and_rlvr import WORKER_TOKEN
from test_referee_wiring import _base_cli_args


def _make_config(
    root: Path,
    *,
    niche_archive: bool = True,
    evidence_floor: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    min_witness_replicates: int = 1,
    concurrency: int = 4,
    handoff: Any = "code+notes",
    telemetry_db: Path | None = None,
    niche_archive_path: Path | None = None,
) -> fleet.FleetConfig:
    problem = _problem_stub().model_copy(update={"allowed_paths": ("a.rs", "b.rs", "c.rs", "d.rs")})
    return fleet.FleetConfig(
        tasks=(fleet.FleetTask(problem, live.RepoSource.from_problem(problem)),),
        worker_urls=("http://127.0.0.1:9",),
        llm_factory=lambda _i: NoteChat(1, []),
        ledger_root=root,
        worker_token=WORKER_TOKEN,
        evidence_floor=evidence_floor,
        min_witness_replicates=min_witness_replicates,
        concurrency=concurrency,
        handoff=handoff,
        telemetry_db=telemetry_db,
        niche_archive=niche_archive,
        niche_archive_path=niche_archive_path,
    )


def _make_outcome(
    cfg: fleet.FleetConfig,
    path: str = "a.rs",
    score: float = 4.0,
    parent: str | None = None,
    *,
    replicates: int = 1,
    scores: list[float] | None = None,
    evidence_level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    security_acceptance: bool = True,
    verdict: Verdict = Verdict.PASS,
    patch_diff: str | None = None,
    save_to_ledger: bool = True,
) -> live.LiveRunOutcome:
    problem = cfg.tasks[0].problem
    diff_text = (
        patch_diff
        if patch_diff is not None
        else f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-1\n+{score}\n"
    )
    attempt = live.build_live_attempt(
        problem,
        contributor_id="fleet",
        model=ModelInfo(family="t", model_name="t"),
        hypothesis=f"optimize {path} to {score}",
        diff=live.DiffResult(diff_text, (path,) if diff_text.strip() else (), problem.base_sha),
        metadata={},
        parent_attempt_id=parent,
    )
    sample_scores = scores if scores is not None else [score] * max(1, replicates)
    receipts: list[VerificationReceipt] = []
    for idx, val in enumerate(sample_scores):
        draft = _receipt(problem, attempt.attempt_id, verdict).model_copy(
            update={
                "security_acceptance": security_acceptance,
                "metric_value": float(val),
                "evidence_level": evidence_level,
                "failure_reason": None if verdict is Verdict.PASS else "failed",
                "duration_ms": 100 + idx,
            }
        )
        receipts.append(draft.model_copy(update={"receipt_id": compute_receipt_id(draft)}))
    if save_to_ledger:
        store = LedgerStore(cfg.ledger_root)
        store.save_problem(problem)
        store.save_attempt(attempt)
        for rec in receipts:
            store.save_receipt(rec)
    candidate = live.measured_candidate(problem, attempt, receipts, cfg.evidence_floor)
    return live.LiveRunOutcome(
        "submitted",
        1,
        0.01,
        10,
        5,
        attempt=attempt,
        receipt=receipts[0],
        replicates=len(receipts),
        candidate=candidate,
        leg_id=attempt.attempt_id,
    )


def test_cli_flags_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    args = _base_cli_args(tmp_path)
    parser = fleet.build_parser()
    defaults = parser.parse_args(args)
    assert not defaults.niche_archive
    assert defaults.niche_axis == "path"
    assert defaults.niche_max_niches == 32
    assert defaults.niche_exploration_c == 1.414
    assert defaults.niche_archive_path is None

    default_cfg = fleet.config_from_args(defaults)
    assert not default_cfg.niche_archive
    assert default_cfg.niche_axis == "path"
    assert default_cfg.niche_max_niches == 32
    assert default_cfg.niche_exploration_c == 1.414
    assert default_cfg.niche_archive_path is None

    for axis in ("path", "path_size", "path_scope", "dir_scope"):
        opts = parser.parse_args(
            [
                *args,
                "--niche-archive",
                "--niche-axis",
                axis,
                "--niche-max-niches",
                "16",
                "--niche-exploration-c",
                "0.75",
                "--niche-archive-path",
                "custom.json",
            ]
        )
        cfg = fleet.config_from_args(opts)
        assert cfg.niche_archive is True
        assert cfg.niche_axis == axis
        assert cfg.niche_max_niches == 16
        assert cfg.niche_exploration_c == 0.75
        assert cfg.niche_archive_path == Path("custom.json")

    for flag, value in [
        ("--niche-max-niches", "0"),
        ("--niche-max-niches", "-4"),
        ("--niche-exploration-c", "nan"),
        ("--niche-exploration-c", "inf"),
        ("--niche-exploration-c", "-1"),
    ]:
        with pytest.raises((ValueError, SystemExit)):
            fleet.config_from_args(parser.parse_args([*args, flag, value]))

    with pytest.raises(SystemExit):
        parser.parse_args([*args, "--niche-axis", "invalid_axis"])

    # Multi-problem fleet with niche_archive=True fails closed.
    p1 = _problem_stub().model_copy(update={"problem_id": "prob-1"})
    p2 = _problem_stub().model_copy(update={"problem_id": "prob-2"})
    with pytest.raises(ValueError, match="single problem"):
        fleet.FleetConfig(
            tasks=(
                fleet.FleetTask(p1, live.RepoSource.from_problem(p1)),
                fleet.FleetTask(p2, live.RepoSource.from_problem(p2)),
            ),
            worker_urls=("http://127.0.0.1:9",),
            llm_factory=lambda _i: NoteChat(1, []),
            ledger_root=tmp_path,
            worker_token=WORKER_TOKEN,
            niche_archive=True,
        )


def test_default_off_compatibility(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, niche_archive=False)
    runner = fleet.FleetRunner(cfg)
    runner._account(cfg.tasks[0].problem, _make_outcome(cfg))
    status = runner.status()
    assert "niche_archive" not in status
    leg_row = runner.leg_table()["legs"][0]
    assert "result_niche_key" not in leg_row
    assert "seed_niche_key" not in leg_row
    summary_legs = runner.summary.to_dict()["legs"]
    assert isinstance(summary_legs, list)
    summary_leg = cast(list[dict[str, object]], summary_legs)[0]
    assert "result_niche_key" not in summary_leg
    assert "seed_niche_key" not in summary_leg
    assert not (tmp_path / "niche_archive.json").exists()


def test_branched_ucb_selection_offspring_tracking_and_reload(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)
    first = _make_outcome(cfg, "a.rs", 4.0)
    runner._account(problem, first)

    hint = runner._episode_frontier_hint(problem)
    assert hint is not None
    assert hint.seed_primary_path == "a.rs"
    assert hint.seed_niche_key == "a.rs"
    assert hint.seed_attempt_id is not None
    assert "Active niches (1/32, axis=path):" in hint.frontier_niches_summary

    prompt = live.build_live_task_prompt(problem, hint)
    assert "Seed niche: a.rs (primary path: a.rs)" in prompt
    assert "Active frontier niches (structural overview):" in prompt

    child = _make_outcome(cfg, "b.rs", 6.0, hint.seed_attempt_id)
    child.leg_hint = hint
    runner._account(problem, child)
    runner._account(problem, _make_outcome(cfg, "c.rs", 5.0))

    archive = runner._archive
    assert archive is not None
    assert len(archive.entries) == 3
    assert hint.seed_niche_key is not None
    assert archive.entries[hint.seed_niche_key].offspring_improvements == 1

    legs = runner.leg_table()["legs"]
    assert legs[0]["seed_niche_key"] is None
    assert legs[0]["result_niche_key"] == "a.rs"
    assert legs[1]["seed_niche_key"] == "a.rs"
    assert legs[1]["result_niche_key"] == "b.rs"
    assert legs[2]["result_niche_key"] == "c.rs"

    restored = fleet.FleetRunner(cfg)
    assert restored._archive == archive

    def pick_slot(slot_idx: int) -> live.FrontierHint | None:
        return restored._episode_frontier_hint(problem, slot_idx)

    with ThreadPoolExecutor(3) as pool:
        hints = list(pool.map(pick_slot, range(3)))
    assert {h.seed_primary_path for h in hints if h is not None} == {"a.rs", "b.rs", "c.rs"}
    persisted = NicheArchive.from_json((tmp_path / "niche_archive.json").read_text())
    assert persisted.total_selections == 4

    status = restored.status()
    assert "niche_archive" in status
    niche_block = status["niche_archive"]
    assert isinstance(niche_block, dict)
    assert niche_block["enabled"] is True
    assert niche_block["axis"] == "path"
    assert niche_block["niche_count"] == 3
    assert niche_block["total_selections"] == 4
    assert niche_block["global_best_metric"] == 6.0


def test_niche_updated_and_telemetry_dvr_bundle(tmp_path: Path) -> None:
    telemetry_path = tmp_path / "telemetry.sqlite"
    cfg = _make_config(tmp_path, telemetry_db=telemetry_path)
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)
    runner._telemetry = fleet._TelemetryWriter(telemetry_path, cfg.run_id)
    try:
        first = _make_outcome(cfg, "a.rs", 4.0)
        runner._account(problem, first)
        hint = runner._episode_frontier_hint(problem, 0)
        assert hint is not None and hint.seed_attempt_id is not None

        better_same_niche = _make_outcome(cfg, "a.rs", 8.0, hint.seed_attempt_id)
        better_same_niche.leg_hint = hint
        runner._account(problem, better_same_niche)
    finally:
        runner._telemetry.close()
        runner._telemetry = None

    assert runner._archive is not None
    assert len(runner._archive.entries) == 1
    assert runner._archive.entries["a.rs"].metric == 8.0

    with TelemetryStore(telemetry_path) as store:
        events = list(store.iter_events(cfg.run_id))
    niche_events = [
        e
        for e in events
        if e.payload.get("event") in ("niche.inserted", "niche.selected", "niche.updated")
    ]
    assert [e.payload["event"] for e in niche_events] == [
        "niche.inserted",
        "niche.selected",
        "niche.updated",
    ]
    assert all(e.kind is EventKind.METRIC_SAMPLE for e in niche_events)
    assert niche_events[0].payload["name"] == "niche_inserted"
    assert niche_events[0].payload["value"] == 4.0
    assert niche_events[1].payload["name"] == "niche_selected"
    assert niche_events[1].payload["value"] == 4.0
    assert niche_events[2].payload["name"] == "niche_updated"
    assert niche_events[2].payload["value"] == 8.0
    assert niche_events[2].payload["reason"] == "replaced_incumbent"

    bundle_dir = tmp_path / "bundle"
    flush_bundle(
        events,
        bundle_dir,
        cfg.run_id,
        detail_level=DetailLevel.FULL,
        source_runtime=SourceRuntime.SYNTHETIC,
    )
    verified = load_and_verify_bundle(bundle_dir, cfg.run_id)
    assert len(verified.events) == len(events)
    exported_names = [
        e.payload.get("name") for e in verified.events if e.kind is EventKind.METRIC_SAMPLE
    ]
    assert "niche_inserted" in exported_names
    assert "niche_selected" in exported_names
    assert "niche_updated" in exported_names


def test_handoff_none_skips_niche_seeding(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, handoff="none")
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)
    runner._account(problem, _make_outcome(cfg, "a.rs", 4.0))
    hint = runner._episode_frontier_hint(problem, 0)
    assert hint is not None
    assert hint.seed_attempt_id is None
    assert hint.seed_patch is None
    assert hint.seed_niche_key is None
    assert runner._archive is not None
    assert runner._archive.total_selections == 0


def test_fallback_when_archive_empty_or_unverified_patch(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)

    # Empty archive falls back gracefully to base frontier hint.
    empty_hint = runner._episode_frontier_hint(problem, 0)
    assert empty_hint is not None
    assert empty_hint.seed_attempt_id is None
    assert empty_hint.seed_niche_key is None

    # Inject a forged archive entry whose attempt does not exist in the ledger.
    fake_diff = "--- a/a.rs\n+++ b/a.rs\n@@ -1 +1 @@\n-1\n+99\n"
    fake_desc = describe_unified_diff(fake_diff, axis="path")
    fake_entry = NicheEntry(
        attempt_id="forged-missing-attempt",
        niche_key=fake_desc.niche_key,
        metric=99.0,
        parent_attempt_id=None,
        descriptor=fake_desc,
        step_added=1,
    )
    assert runner._archive is not None
    forged_archive, res = runner._archive.insert(fake_entry)
    assert res.accepted
    runner._archive = forged_archive

    # With only the unverified entry, selection falls back cleanly without crashing.
    fallback_hint = runner._episode_frontier_hint(problem, 0)
    assert fallback_hint is not None
    assert fallback_hint.seed_attempt_id is None
    assert fallback_hint.seed_niche_key is None
    assert runner._archive.total_selections == 0

    # Once a genuinely verified entry is present, selection skips the forged one and picks the real one.
    runner._account(problem, _make_outcome(cfg, "b.rs", 5.0))
    real_hint = runner._episode_frontier_hint(problem, 0)
    assert real_hint is not None
    assert real_hint.seed_primary_path == "b.rs"
    assert real_hint.seed_niche_key == "b.rs"


@pytest.mark.parametrize(
    "change",
    [
        {"status": "worker_error"},
        {"status": "infra_error"},
        {"status": "no_patch"},
        {"status": "screen_rejected"},
        {"status": "llm_error"},
        {"status": "sensitive_patch"},
        {"status": "witness_unavailable"},
        {"screen_rejected": True},
        {"replicates": 0},
        {"candidate": None},
        {"receipt": None},
        {"attempt": None},
        {"security_acceptance": False},
        {"evidence_level": EvidenceLevel.LIMITED},
        {"evidence_level": EvidenceLevel.EXPLORATORY},
        {"verdict": Verdict.REJECTED_VACUOUS},
        {"verdict": Verdict.REJECTED_HOSTILE},
        {"verdict": Verdict.ERROR},
        {"verdict": Verdict.FAIL},
        {"verdict": Verdict.TIMEOUT},
        {"patch_diff": "   \n"},
        {"patch_diff": "plain text without diff headers\n"},
    ],
)
def test_zero_trust_insertion_gate(tmp_path: Path, change: dict[str, Any]) -> None:
    cfg = _make_config(tmp_path, evidence_floor=EvidenceLevel.VERIFIED_ORACLE)
    result = _make_outcome(cfg)
    runner = fleet.FleetRunner(cfg)
    assert result.receipt is not None and result.attempt is not None
    if set(change) & {"security_acceptance", "evidence_level", "verdict"}:
        result.receipt = result.receipt.model_copy(update=change)
    elif "patch_diff" in change:
        patched_attempt = result.attempt.model_copy(update={"patch_diff": change["patch_diff"]})
        patched_candidate = (
            replace(result.candidate, patch_diff=change["patch_diff"])
            if result.candidate is not None
            else None
        )
        result = replace(result, attempt=patched_attempt, candidate=patched_candidate)
    else:
        result = replace(result, **change)
    assert runner._insert_niche(cfg.tasks[0].problem, result) is None
    assert runner._archive is not None and not runner._archive.entries


def test_witnessed_median_and_quorum_gate(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, min_witness_replicates=3)
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)

    # Fewer than min_witness_replicates must be rejected.
    under_quorum = _make_outcome(cfg, "a.rs", 5.0, scores=[5.0, 6.0])
    assert runner._insert_niche(problem, under_quorum) is None
    assert runner._archive is not None and not runner._archive.entries

    # 3 replicates -> witnessed_median([4.0, 9.0, 7.0], minimize=False) == 7.0.
    quorum_ok = _make_outcome(cfg, "a.rs", 7.0, scores=[4.0, 9.0, 7.0])
    inserted = runner._insert_niche(problem, quorum_ok)
    assert inserted is not None and inserted.accepted
    assert runner._archive.entries["a.rs"].metric == 7.0


def test_persistence_validation_symlink_refusal_and_atomic_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    path = tmp_path / "niche_archive.json"

    # Corrupt JSON fails closed.
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        fleet.FleetRunner(cfg)
    path.unlink()

    # Dangling symlink fails closed.
    path.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="symlink"):
        fleet.FleetRunner(cfg)
    with pytest.raises(ValueError, match="symlink"):
        fleet._save_archive(path, NicheArchive())
    path.unlink()

    # Symlink to real archive fails closed.
    real_target = tmp_path / "real.json"
    real_target.write_text(NicheArchive(direction="maximize").to_json(), encoding="utf-8")
    path.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        fleet.FleetRunner(cfg)
    path.unlink()

    # Symlink ancestor directory fails closed.
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        fleet.FleetRunner(replace(cfg, niche_archive_path=link / "file"))

    # Direction mismatch in persisted archive fails closed.
    wrong_dir_archive = NicheArchive(
        direction="minimize",
        baseline_metric=1.0,
        config=NicheConfig(axis="path"),
    )
    path.write_text(wrong_dir_archive.to_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="direction"):
        fleet.FleetRunner(cfg)
    path.unlink()

    # Axis mismatch in persisted archive fails closed.
    wrong_axis_archive = NicheArchive(
        direction="maximize",
        baseline_metric=1.0,
        config=NicheConfig(axis="dir_scope"),
    )
    path.write_text(wrong_axis_archive.to_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="axis"):
        fleet.FleetRunner(cfg)
    path.unlink()

    # Clean initialization persists atomically; failed os.replace leaves original intact.
    runner = fleet.FleetRunner(cfg)
    original = path.read_bytes()

    def fail(*_args: object) -> None:
        raise OSError("replace")

    monkeypatch.setattr(fleet.os, "replace", fail)
    with pytest.raises(OSError):
        fleet._save_archive(path, NicheArchive(direction="maximize"))
    assert path.read_bytes() == original and runner._archive is not None
    assert not list(tmp_path.glob(".niche-archive-*.tmp"))


def test_live_agent_branched_niche_seed_verification_and_prompt(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    problem: ProblemSpec = cfg.tasks[0].problem
    first = _make_outcome(cfg, "a.rs", 4.0)
    second = _make_outcome(cfg, "b.rs", 9.0)
    assert first.attempt is not None and second.attempt is not None

    worker = live.RemoteWorkerClient("http://127.0.0.1:9", token=WORKER_TOKEN)
    agent = live.LiveMicroVMAgent(
        problem=problem,
        llm=NoteChat(1, []),
        worker=worker,
        witness=worker,
        gate=cfg.tasks[0].gate,
        source=live.RepoSource.from_problem(problem),
        ledger_root=tmp_path,
        evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
    )
    # Non-global-best niche elite (a.rs, score 4.0 vs global best b.rs, score 9.0) verifies cleanly.
    verified = agent._verified_niche_seed_patch(first.attempt.attempt_id, first.attempt.patch_diff)
    assert verified == first.attempt.patch_diff
    # Mismatched patch text or unknown attempt id fails closed.
    assert agent._verified_niche_seed_patch(first.attempt.attempt_id, "tampered") is None
    assert agent._verified_niche_seed_patch("unknown-attempt-id", first.attempt.patch_diff) is None

    hint = live.FrontierHint(
        best_metric=4.0,
        best_attempt_id=first.attempt.attempt_id,
        seed_patch=first.attempt.patch_diff,
        seed_attempt_id=first.attempt.attempt_id,
        seed_niche_key="a.rs",
        seed_primary_path="a.rs",
        frontier_niches_summary="<<<untrusted-frontier-notes>>>\n* a.rs: metric=4.0",
    )
    prompt = live.build_live_task_prompt(problem, hint)
    assert "Seed niche: a.rs (primary path: a.rs)" in prompt
    assert "[REDACTED:fence]" in prompt
    assert "<<<untrusted-frontier-notes>>>" not in prompt


@pytest.mark.parametrize("kind", ["niche.selected", "niche.inserted", "niche.updated"])
def test_dvr_event_mapping_and_scrub(kind: str) -> None:
    assert FLEET_EVENT_KINDS[kind] == EventKind.METRIC_SAMPLE
    projected = project_fleet_payload(
        kind,
        {"metric": 4.0, "niche_key": "a.rs", "step_added": 2},
    )
    assert projected["value"] == 4.0
    assert projected["name"] == kind.replace(".", "_")
    assert projected["step"] == 2

    fallback = project_fleet_payload(kind, {"metric": float("nan"), "niche_key": "a.rs"})
    assert fallback["value"] == 1.0

    event = build_event(
        run_id="fleet-test",
        seq=1,
        tick=1,
        ts_ms=1000,
        kind=FLEET_EVENT_KINDS[kind],
        payload={"event": kind, **projected},
    )
    full = project_event_for_export(event, detail_level=DetailLevel.FULL)
    assert event_leak_count(full) == 0
    assert full.payload["event"] == kind
    assert full.payload["name"] == kind.replace(".", "_")
    assert full.payload["value"] == 4.0
    assert full.payload["step"] == 2

    scrubbed = project_event_for_export(event, detail_level=DetailLevel.SUMMARY_ONLY)
    assert event_leak_count(scrubbed) == 0
    assert isinstance(scrubbed.payload["name"], str)
    assert scrubbed.payload["value"] == 4.0
    assert scrubbed.payload["step"] == 2
