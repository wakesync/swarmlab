"""Offline tests for MC-09a: mission static_export, public loss-curve, and DVR exhibit bundles."""

from __future__ import annotations

import hashlib
import json
import os
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    Verdict,
    mission_control,
)
from swarmlab.contracts.mission_control import (
    MAX_VOCABULARY_BYTES,
    ExhibitDocument,
    ExhibitSignatureCheck,
    ExhibitStage,
    MissionDocument,
    PublicLeakError,
    PublicVocabulary,
    VocabularyEntry,
    canonical_mission_bytes,
    parse_public_vocabulary,
)
from swarmlab.contracts.secret_guard import classify_credential_key
from swarmlab.dashboard import (
    DvrSource,
    WitnessEvidence,
    build_public_exhibit,
    export_public_exhibit,
    export_public_loss_curve,
    export_static_frontier,
    load_public_exhibit,
    load_public_loss_curve,
    verify_static_bundle,
)
from swarmlab.dashboard.loss_curve import (
    MAX_PUBLIC_POINTS,
    MAX_PUBLIC_POINTS_PER_SERIES,
    LossCurveCodec,
    LossCurveError,
    check_public_files,
)
from swarmlab.dashboard.public_exhibit import (
    PUBLISHER_CHECK,
    UNVERIFIED,
    check_witness_evidence,
)
from swarmlab.dashboard.static_export import (
    BUNDLE_FILES,
    LOSS_CURVE_FILES,
    MANIFEST_FILE,
    MISSION_FILE,
    SCHEMA_VERSION,
    StaticExportError,
    StaticExportLeakError,
    publish_new_directory,
)
from swarmlab.telemetry import (
    DetailLevel,
    EventKind,
    SourceRuntime,
    build_event,
    flusher,
    loss_curve_inbox,
)
from swarmlab.telemetry.scrubber import summary_id
from test_dashboard_inbox_server import _board
from test_frontier_static import build_ledger
from test_mission_control_contract import _sample_mission
from witness_signing import WITNESS_KEY, sign_reply

PATCH_SHA = "9a5cccc632d1480d9d6457c2ed758cf1a34b99bc0767b303f7265364233c9806"
BASE_SHA = "1" * 40
ENV_DIGEST = "e" * 64
VERIFY_CMD = 'python3 -c \'print("{\\"verify_wall_s\\": 1.895}")\''

# Canary values assembled cleanly without em dashes.
CANARIES: tuple[tuple[str, str], ...] = (
    ("ipv4_public", "see 203.0.113.42 for output"),
    ("ipv4_cluster", "host 10.77.2.9 unreachable"),
    ("private_host", "rerun on robot-swarm-3 finished"),
    ("home_path", "loaded " + "/" + "home" + "/operator/private.json"),
    ("api_token", "token sk-live-canarysecret9876543210"),
    ("daemon_id", "daemon_id: d99887766554433221100"),
    ("internal_chat", "escalated in #cc-swarmlab"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _flip_byte(path: Path, index: int = -1) -> None:
    raw = bytearray(path.read_bytes())
    raw[index] ^= 0x01
    path.write_bytes(bytes(raw))


def _write_canonical_mission(path: Path, doc: MissionDocument | None = None) -> bytes:
    raw = canonical_mission_bytes(doc or _sample_mission())
    path.write_bytes(raw)
    return raw


def _seed_ledger(path: Path) -> Path:
    build_ledger(path)
    return path


def _populated_inbox_board(
    *,
    title: str = "Verified Frontier",
    source: str = "run-public-01",
    note: str = "cache lookup table",
) -> loss_curve_inbox.LossCurveDashboard:
    """Build a loss-curve dashboard whose DecisionInbox holds internal commands, costs, and context."""
    inbox = loss_curve_inbox.DecisionInbox(
        items=(
            loss_curve_inbox.DecisionItem(
                item_id="dec-v1e06-spend",
                category=loss_curve_inbox.DecisionCategory.SPEND_GO,
                urgency=0,
                title="Approve V1-E-06 spend cap in #cc-swarmlab",
                context="Launch training batch on robot-swarm-4 with internal budget override",
                recommendation="Approve internal budget override for batch run-9912",
                impact="Unblocks training batch in swarmlab-orch",
                created_at=datetime(2026, 12, 30, 12, 0, tzinfo=UTC),
                cost_usd_micros=4_500_000_000,
                command="python3 scripts/launch_rlvr.py --budget-usd 4500 --channel cc-swarmlab",
                receipts=(
                    loss_curve_inbox.ReceiptLink(
                        label="Internal budget memo",
                        href="https://example.invalid/internal/budget-memo",
                    ),
                ),
            ),
        )
    )
    point = loss_curve_inbox.FrontierPoint(
        point_id=_sha256_text("pt-public-1"),
        verdict=Verdict.PASS,
        score=1.895,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        security_acceptance=True,
        receipt_id=_sha256_text("rcpt-public-1"),
        usd=1.25,
        wall_s=12.0,
        tokens=4000,
        note=note,
    )
    series = loss_curve_inbox.FrontierSeries(
        series_id="arm-solo",
        run_kind=loss_curve_inbox.RunKind.REPEAT_TASK,
        ablation_group="solo",
        model_version="model-v1",
        metric=loss_curve_inbox.MetricSpec(
            name="verify_wall_s",
            unit="s",
            direction=MetricDirection.MINIMIZE,
            baseline=2.103,
            target=1.5,
        ),
        points=(point,),
    )
    return _board(title=title, source=source, series=(series,), inbox=inbox)


def _export_loss_curve(
    tmp_path: Path,
    name: str = "lc-src",
    board: loss_curve_inbox.LossCurveDashboard | None = None,
) -> Path:
    dest = tmp_path / name
    loss_curve_inbox.export_dashboard(board or _populated_inbox_board(), dest)
    return dest


def _flush_dvr(
    dvr_root: Path,
    *,
    detail_level: DetailLevel = DetailLevel.SUMMARY_ONLY,
    raw_run_id: str = "run-exhibit-001",
    problem_name: str = "fp2-verifier-indexer-cpu",
    metric_name: str = "verify_wall_s",
) -> tuple[str, str, PublicVocabulary]:
    """Flush a deterministic DVR bundle and return ``(published_run_id, manifest_sha256, vocab)``."""
    events = (
        build_event(
            run_id=raw_run_id,
            seq=1,
            tick=10,
            ts_ms=1000,
            kind=EventKind.RUN_LIFECYCLE,
            payload={"phase": "started"},
        ),
        build_event(
            run_id=raw_run_id,
            seq=2,
            tick=20,
            ts_ms=2000,
            kind=EventKind.VM_LIFECYCLE,
            node_id="robot-swarm-3",
            vm_id="vm-01",
            payload={"state": "running"},
        ),
        build_event(
            run_id=raw_run_id,
            seq=3,
            tick=30,
            ts_ms=3000,
            kind=EventKind.ORACLE_VERDICT,
            node_id="robot-swarm-3",
            payload={"verdict": "pass", "problem_id": problem_name},
        ),
        build_event(
            run_id=raw_run_id,
            seq=4,
            tick=40,
            ts_ms=4000,
            kind=EventKind.METRIC_SAMPLE,
            node_id="robot-swarm-3",
            payload={"name": metric_name, "value": 1.895, "unit": "s"},
        ),
    )
    manifest = flusher.flush_bundle(
        events,
        dvr_root,
        raw_run_id,
        detail_level=detail_level,
        source_runtime=SourceRuntime.SWARMLAB_FIRECRACKER,
        max_events_per_chunk=2,
    )
    vocab = PublicVocabulary(
        entries=(
            VocabularyEntry(
                field="problem_id",
                id=summary_id("problem_id", problem_name),
                label="FlashProve verifier indexer",
            ),
            VocabularyEntry(
                field="name",
                id=summary_id("name", metric_name),
                label="Verification wall time",
            ),
        )
    )
    return manifest.run_id, manifest.manifest_sha256, vocab


def _signed_witness_evidence(
    *,
    patch_sha256: str = PATCH_SHA,
    command: str = VERIFY_CMD,
    nonce: str = "nonce-0001",
    run_id: str = "verify-run-0001",
    node: str = "robot-swarm-3.tail999.ts.net",
    daemon_id: str = "daemon-private-99887766",
    exit_code: int = 0,
    stdout: str = '{"verify_wall_s": 1.895}\n',
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    public_key_hex: str | None = None,
    use_runner_key: bool = True,
    base_sha: str | None = BASE_SHA,
    security_acceptance: bool = True,
    runner: dict[str, Any] | None = None,
) -> WitnessEvidence:
    """Create a real signed Witness /v1/verify envelope containing private node fields.

    ``runner`` overrides receipt fields before signing, so the signatures stay valid.
    """
    request: dict[str, Any] = {
        "verify_cmd": command,
        "problem_id": "demo-verifier-cpu",
        "metric_key": "verify_wall_s",
        "parse_mode": "json_stdout",
        "request_nonce": nonce,
    }
    envelope: dict[str, Any] = {
        "node": node,
        "daemon_id": daemon_id,
        "environment_digest": ENV_DIGEST,
        "base_sha": base_sha,
        "patch_sha256": patch_sha256,
        "verify_cmd_sha256": _sha256_text(command),
        "security_acceptance": security_acceptance,
        "request_nonce": nonce,
        "problem_id": "demo-verifier-cpu",
        "runner_receipt": {
            "run_id": run_id,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": "",
            "timed_out": False,
            "network_mode": "none",
            "rootfs_read_only": True,
            "guest_uid": 1000,
            "network_interfaces": 0,
            "firecracker_rc": 0,
            **(runner or {}),
        },
    }
    sign_reply(request, envelope, key=key)
    if use_runner_key:
        envelope["runner"] = envelope.pop("runner_receipt")
    return WitnessEvidence(
        envelope=envelope,
        public_key_hex=public_key_hex if public_key_hex is not None else key.public_key_hex,
        command=command,
        metric_key="verify_wall_s",
        parse_mode="json_stdout",
    )


def _sample_exhibit(
    *,
    dvr_manifest_sha256: str | None,
    signature_check: ExhibitSignatureCheck = PUBLISHER_CHECK,
    with_seq: bool = True,
) -> ExhibitDocument:
    first_a, last_a = (1, 2) if with_seq else (None, None)
    first_b, last_b = (3, 4) if with_seq else (None, None)
    return ExhibitDocument(
        id="exhibit-001",
        title="One agent, one patch, two reruns",
        dvr_manifest_sha256=dvr_manifest_sha256,
        attempt_public_id="60f7f2e0b526",
        patch_sha256=PATCH_SHA,
        source_pin="12e02cc2",
        recorded_at="2026-12-29",
        stages=(
            ExhibitStage(
                kind="sandbox",
                title="Sealed machine",
                node="node-03",
                fact_id="fact-fp2-node-03",
                first_seq=first_a,
                last_seq=last_a,
            ),
            ExhibitStage(
                kind="rerun",
                title="Separate rerun",
                node="node-04",
                fact_id="fact-fp2-node-04",
                first_seq=first_b,
                last_seq=last_b,
            ),
        ),
        signature_check=signature_check,
        shows=("The recorded source, patch and command were rerun",),
        does_not_show=("That the signing key was pinned in advance",),
    )


# ---------------------------------------------------------------------------
# 1. static_export with and without optional data/mission.json (Spec 4.8)
# ---------------------------------------------------------------------------


def test_static_export_without_mission_stays_v2_compatible(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    out = tmp_path / "site"
    result = export_static_frontier(ledger, out)

    manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == SCHEMA_VERSION == 2
    assert set(manifest["files"]) == set(BUNDLE_FILES)
    assert MISSION_FILE not in manifest["files"]
    assert not (out / MISSION_FILE).exists()
    assert result.manifest.schema_version == 2
    assert verify_static_bundle(out) == []


def test_static_export_with_mission_json_manifest_and_determinism(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    mission_src = tmp_path / "mission.json"
    expected_bytes = _write_canonical_mission(mission_src)

    out_a = tmp_path / "site-a"
    out_b = tmp_path / "site-b"
    res_a = export_static_frontier(
        ledger, out_a, mission_path=mission_src, mission_codec=mission_control
    )
    res_b = export_static_frontier(
        ledger, out_b, mission_path=mission_src, mission_codec=mission_control
    )

    assert (out_a / MISSION_FILE).read_bytes() == expected_bytes
    assert res_a.manifest_sha256 == res_b.manifest_sha256
    manifest = json.loads((out_a / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == SCHEMA_VERSION == 2
    assert set(manifest["files"]) == {*BUNDLE_FILES, MISSION_FILE}
    assert manifest["files"][MISSION_FILE] == {
        "bytes": len(expected_bytes),
        "sha256": _sha256_bytes(expected_bytes),
    }
    assert verify_static_bundle(out_a) == []

    # Re-exporting over a clean bundle with or without mission.json succeeds cleanly.
    export_static_frontier(ledger, out_a)
    assert not (out_a / MISSION_FILE).exists()
    assert verify_static_bundle(out_a) == []
    export_static_frontier(ledger, out_a, mission_path=mission_src, mission_codec=mission_control)
    assert (out_a / MISSION_FILE).exists()
    assert verify_static_bundle(out_a) == []


def test_static_export_rejects_bad_mission_before_writing(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    mission_src = tmp_path / "mission.json"
    raw = _write_canonical_mission(mission_src)

    # Mismatched mission_path / mission_codec arguments.
    with pytest.raises(StaticExportError, match="go together"):
        export_static_frontier(ledger, tmp_path / "out-no-codec", mission_path=mission_src)
    with pytest.raises(StaticExportError, match="go together"):
        export_static_frontier(ledger, tmp_path / "out-no-path", mission_codec=mission_control)
    assert not (tmp_path / "out-no-codec").exists()
    assert not (tmp_path / "out-no-path").exists()

    # Non-canonical JSON (pretty printed).
    pretty = tmp_path / "pretty.json"
    pretty.write_text(json.dumps(json.loads(raw), indent=2) + "\n", encoding="utf-8")
    out_pretty = tmp_path / "out-pretty"
    with pytest.raises(StaticExportError, match="not canonical"):
        export_static_frontier(
            ledger, out_pretty, mission_path=pretty, mission_codec=mission_control
        )
    assert not out_pretty.exists()

    # Schema-invalid JSON.
    bad_schema = tmp_path / "bad.json"
    bad_schema.write_bytes(b'{"schema":"swarmlab.mission.v1"}\n')
    out_bad = tmp_path / "out-bad"
    with pytest.raises(StaticExportError, match="mission document refused"):
        export_static_frontier(
            ledger, out_bad, mission_path=bad_schema, mission_codec=mission_control
        )
    assert not out_bad.exists()

    # Symlink mission_path is refused fail-closed.
    sym = tmp_path / "mission-link.json"
    os.symlink(mission_src, sym)
    out_sym = tmp_path / "out-sym"
    with pytest.raises(StaticExportError, match="unreadable"):
        export_static_frontier(ledger, out_sym, mission_path=sym, mission_codec=mission_control)
    assert not out_sym.exists()


@pytest.mark.parametrize(("label", "canary"), CANARIES)
def test_static_export_rejects_canary_in_mission_without_echo(
    tmp_path: Path, label: str, canary: str
) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    doc = _sample_mission().model_copy(update={"intro": f"Summary note ({label}): {canary}"})
    mission_src = tmp_path / "canary-mission.json"
    mission_src.write_bytes(canonical_mission_bytes(doc))
    out = tmp_path / "site-canary"

    with pytest.raises(StaticExportLeakError) as exc_info:
        export_static_frontier(ledger, out, mission_path=mission_src, mission_codec=mission_control)

    assert not out.exists()
    assert canary not in str(exc_info.value)


def test_static_export_verify_catches_mission_tampering_and_layout_drift(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    mission_src = tmp_path / "mission.json"
    _write_canonical_mission(mission_src)

    # 1. Single byte tampered in data/mission.json.
    out = tmp_path / "site-tamper"
    export_static_frontier(ledger, out, mission_path=mission_src, mission_codec=mission_control)
    _flip_byte(out / MISSION_FILE)
    problems = verify_static_bundle(out)
    assert any("data/mission.json" in p and "sha256" in p for p in problems)

    # 2. Tampered data/mission.json with manifest rewritten to match (leak injected).
    out_leak = tmp_path / "site-rewritten-leak"
    export_static_frontier(
        ledger, out_leak, mission_path=mission_src, mission_codec=mission_control
    )
    dirty_doc = _sample_mission().model_copy(update={"intro": "host robot-swarm-3 leaked"})
    dirty_bytes = canonical_mission_bytes(dirty_doc)
    (out_leak / MISSION_FILE).write_bytes(dirty_bytes)
    manifest = json.loads((out_leak / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["files"][MISSION_FILE] = {
        "bytes": len(dirty_bytes),
        "sha256": _sha256_bytes(dirty_bytes),
    }
    (out_leak / MANIFEST_FILE).write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    problems = verify_static_bundle(out_leak)
    assert any(MISSION_FILE in p for p in problems)
    assert all("robot-swarm-3" not in p for p in problems)

    # 3. Deleted data/mission.json while still listed in manifest.
    out_del = tmp_path / "site-deleted"
    export_static_frontier(ledger, out_del, mission_path=mission_src, mission_codec=mission_control)
    (out_del / MISSION_FILE).unlink()
    assert verify_static_bundle(out_del) != []

    # 4. Unauthorized data/mission.json dropped into bundle without it in manifest.
    out_extra = tmp_path / "site-extra"
    export_static_frontier(ledger, out_extra)
    (out_extra / MISSION_FILE).write_bytes(mission_src.read_bytes())
    assert verify_static_bundle(out_extra) != []


def test_static_export_mission_implies_public_loss_curve_empty_inbox(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    lc_src = _export_loss_curve(tmp_path)
    mission_src = tmp_path / "mission.json"
    _write_canonical_mission(mission_src)
    out = tmp_path / "site-combined"

    export_static_frontier(
        ledger,
        out,
        loss_curve_dir=lc_src,
        loss_curve_codec=loss_curve_inbox,
        mission_path=mission_src,
        mission_codec=mission_control,
    )

    assert verify_static_bundle(out, loss_curve_codec=loss_curve_inbox) == []
    manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert set(manifest["files"]) == {*BUNDLE_FILES, MISSION_FILE, *LOSS_CURVE_FILES}

    for rel in LOSS_CURVE_FILES:
        text = (out / rel).read_text(encoding="utf-8")
        assert "dec-v1e06-spend" not in text
        assert "launch_rlvr.py" not in text
        assert "cc-swarmlab" not in text
        assert "robot-swarm-4" not in text

    # public_loss_curve without loss_curve_dir is rejected.
    with pytest.raises(StaticExportError, match="needs loss_curve_dir"):
        export_static_frontier(ledger, tmp_path / "out-bad-flag", public_loss_curve=True)

    # Replacing the loss-curve view next to data/mission.json with a populated inbox fails verify.
    dirty_view_json = (lc_src / "dashboard.json").read_bytes()
    dirty_view_html = (lc_src / "index.html").read_bytes()
    dirty_payload = json.loads(dirty_view_json)
    dirty_inbox = (
        json.dumps(
            {
                "as_of": dirty_payload["dashboard"]["as_of"],
                "derived": dirty_payload["derived"]["inbox"],
                "inbox": dirty_payload["dashboard"]["inbox"],
                "origin": "dashboard",
                "schema": "swarmlab-decision-inbox-view/v1",
            },
            sort_keys=True,
            indent=1,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    (out / "loss-curve/dashboard.json").write_bytes(dirty_view_json)
    (out / "loss-curve/index.html").write_bytes(dirty_view_html)
    (out / "loss-curve/decision-inbox.json").write_bytes(dirty_inbox)
    for rel, raw in (
        ("loss-curve/dashboard.json", dirty_view_json),
        ("loss-curve/index.html", dirty_view_html),
        ("loss-curve/decision-inbox.json", dirty_inbox),
    ):
        manifest["files"][rel] = {"bytes": len(raw), "sha256": _sha256_bytes(raw)}
    (out / MANIFEST_FILE).write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    problems = verify_static_bundle(out, loss_curve_codec=loss_curve_inbox)
    assert any("loss-curve" in p and "not empty" in p for p in problems)


# ---------------------------------------------------------------------------
# 2. Public Loss-Curve Exporter with Empty DecisionInbox (Spec 4.5)
# ---------------------------------------------------------------------------


def test_public_loss_curve_rebuilds_empty_inbox_and_verifies_byte_for_byte(tmp_path: Path) -> None:
    src = _export_loss_curve(tmp_path, "lc-private")
    # Confirm the private source genuinely contains the inbox item before public export.
    assert "dec-v1e06-spend" in (src / "dashboard.json").read_text(encoding="utf-8")
    assert "launch_rlvr.py" in (src / "index.html").read_text(encoding="utf-8")

    pub = tmp_path / "lc-public"
    view = export_public_loss_curve(loss_curve_inbox, src, pub)

    # Re-verify from disk byte-for-byte.
    loaded = load_public_loss_curve(loss_curve_inbox, pub)
    assert loaded == view

    manifest = json.loads((pub / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["bundle_kind"] == "swarmlab.public_loss_curve"
    assert set(manifest["files"]) == {"dashboard.json", "decision-inbox.json", "index.html"}
    for name, entry in manifest["files"].items():
        data = (pub / name).read_bytes()
        assert entry == {"bytes": len(data), "sha256": _sha256_bytes(data)}

    # Verify byte-for-byte renderer parity (rebuilt, never mutated post-render).
    rebuilt_board = loss_curve_inbox.load_dashboard_json(
        (pub / "dashboard.json").read_text(encoding="utf-8")
    )
    assert rebuilt_board.inbox.items == ()
    assert (
        loss_curve_inbox.render_dashboard_json(rebuilt_board).encode("utf-8")
        == (pub / "dashboard.json").read_bytes()
    )
    assert (
        loss_curve_inbox.render_dashboard_html(rebuilt_board).encode("utf-8")
        == (pub / "index.html").read_bytes()
    )

    # Verify zero inbox items and zero leaked internal commands, costs, or context.
    dash_obj = json.loads((pub / "dashboard.json").read_text(encoding="utf-8"))
    inbox_obj = json.loads((pub / "decision-inbox.json").read_text(encoding="utf-8"))
    assert dash_obj["dashboard"]["inbox"]["items"] == []
    assert dash_obj["derived"]["inbox"] == {
        "item_sha256": {},
        "pending": 0,
        "pending_cost_usd_micros": 0,
    }
    assert inbox_obj["inbox"] == dash_obj["dashboard"]["inbox"]
    assert inbox_obj["derived"] == dash_obj["derived"]["inbox"]

    for name in ("dashboard.json", "decision-inbox.json", "index.html"):
        text = (pub / name).read_text(encoding="utf-8")
        for forbidden in (
            "dec-v1e06-spend",
            "launch_rlvr.py",
            "4500",
            "cc-swarmlab",
            "robot-swarm-4",
            "run-9912",
            "budget-memo",
        ):
            assert forbidden not in text

    # Refuses existing output directory.
    with pytest.raises(StaticExportError, match="already exists"):
        export_public_loss_curve(loss_curve_inbox, src, pub)


def test_public_loss_curve_enforces_point_caps_and_leak_gate(tmp_path: Path) -> None:
    empty_inbox: dict[str, object] = {"capacity": 64, "items": []}
    empty_derived: dict[str, object] = {
        "item_sha256": {},
        "pending": 0,
        "pending_cost_usd_micros": 0,
    }
    inbox_bytes = json.dumps({"inbox": empty_inbox, "derived": empty_derived}).encode("utf-8")

    # Exceeds 512 points in a single series.
    over_series = json.dumps(
        {
            "dashboard": {
                "inbox": empty_inbox,
                "series": [{"points": [{} for _ in range(MAX_PUBLIC_POINTS_PER_SERIES + 1)]}],
            },
            "derived": {"inbox": empty_derived},
        }
    ).encode("utf-8")
    with pytest.raises(LossCurveError, match="too many points"):
        check_public_files(over_series, b"<html></html>", inbox_bytes)

    # Exceeds 2,048 total points across series (5 x 410 = 2,050).
    over_total = json.dumps(
        {
            "dashboard": {
                "inbox": empty_inbox,
                "series": [{"points": [{} for _ in range(410)]} for _ in range(5)],
            },
            "derived": {"inbox": empty_derived},
        }
    ).encode("utf-8")
    assert MAX_PUBLIC_POINTS < 5 * 410
    with pytest.raises(LossCurveError, match="too many points"):
        check_public_files(over_total, b"<html></html>", inbox_bytes)

    # Public leak in curve source/note (caught by public leak gate even if inbox scrubber allowed it).
    canary = "robot-swarm-3"
    dirty_board = _populated_inbox_board(source=f"run from {canary}")
    dirty_src = _export_loss_curve(tmp_path, "lc-dirty-curve", dirty_board)
    pub = tmp_path / "lc-dirty-out"
    with pytest.raises(StaticExportLeakError) as exc_info:
        export_public_loss_curve(loss_curve_inbox, dirty_src, pub)
    assert not pub.exists()
    assert canary not in str(exc_info.value)


@pytest.mark.parametrize(
    "target", ["dashboard.json", "decision-inbox.json", "index.html", "manifest.json"]
)
def test_public_loss_curve_detects_single_byte_tamper_and_extra_file(
    tmp_path: Path, target: str
) -> None:
    src = _export_loss_curve(tmp_path, "lc-src-tamper")
    pub = tmp_path / f"lc-pub-{target}"
    export_public_loss_curve(loss_curve_inbox, src, pub)

    _flip_byte(pub / target)
    with pytest.raises(StaticExportError):
        load_public_loss_curve(loss_curve_inbox, pub)

    pub_extra = tmp_path / f"lc-pub-extra-{target}"
    export_public_loss_curve(loss_curve_inbox, src, pub_extra)
    (pub_extra / "stray.txt").write_bytes(b"extra")
    with pytest.raises(StaticExportError, match="unexpected entry"):
        load_public_loss_curve(loss_curve_inbox, pub_extra)


# ---------------------------------------------------------------------------
# 3. Public DVR Exhibit Bundler & Vocabulary Map (Spec 4.6)
# ---------------------------------------------------------------------------


def test_public_exhibit_full_summary_dvr_vocab_and_publisher_signature(tmp_path: Path) -> None:
    dvr_src = tmp_path / "dvr-src"
    run_id, manifest_sha, vocab = _flush_dvr(dvr_src)
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=PUBLISHER_CHECK)
    evidence = (_signed_witness_evidence(),)

    out = tmp_path / "exhibit-out"
    bundle = export_public_exhibit(
        exhibit,
        out,
        dvr=DvrSource(flusher, dvr_src, run_id),
        vocabulary=vocab,
        evidence=evidence,
    )

    assert bundle.replay_publishable is True
    assert bundle.exhibit == exhibit
    assert bundle.vocabulary == vocab

    loaded = load_public_exhibit(out, flusher)
    assert loaded.exhibit == exhibit
    assert loaded.vocabulary == vocab
    assert loaded.files == bundle.files

    manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["bundle_kind"] == "swarmlab.public_exhibit"
    assert "exhibit.json" in manifest["files"]
    assert "vocabulary.json" in manifest["files"]
    assert f"dvr/runs/{run_id}/manifest.json" in manifest["files"]
    for rel, entry in manifest["files"].items():
        data = (out / rel).read_bytes()
        assert entry == {"bytes": len(data), "sha256": _sha256_bytes(data)}

    # Confirm private Witness envelope fields never enter any published file.
    for rel, data in bundle.files.items():
        if rel.endswith(".gz"):
            continue
        text = data.decode("utf-8")
        for private in (
            "robot-swarm-3",
            "tail999.ts.net",
            "daemon-private-99887766",
            "nonce-0001",
            WITNESS_KEY.public_key_hex,
            "verify-run-0001",
        ):
            assert private not in text


@pytest.mark.parametrize(
    "tamper_kind", ["chunk", "keyframe", "dvr_manifest", "exhibit", "vocab", "bundle_manifest"]
)
def test_public_exhibit_single_changed_byte_prevents_playback(
    tmp_path: Path, tamper_kind: str
) -> None:
    dvr_src = tmp_path / "dvr-src"
    run_id, manifest_sha, vocab = _flush_dvr(dvr_src)
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    out = tmp_path / f"exhibit-{tamper_kind}"
    export_public_exhibit(
        exhibit,
        out,
        dvr=DvrSource(flusher, dvr_src, run_id),
        vocabulary=vocab,
    )

    dvr_run_dir = out / "dvr" / "runs" / run_id
    if tamper_kind == "chunk":
        target = next((dvr_run_dir / "chunks").glob("*.ndjson.gz"))
    elif tamper_kind == "keyframe":
        target = next((dvr_run_dir / "keyframes").glob("*.json.gz"))
    elif tamper_kind == "dvr_manifest":
        target = dvr_run_dir / "manifest.json"
    elif tamper_kind == "exhibit":
        target = out / "exhibit.json"
    elif tamper_kind == "vocab":
        target = out / "vocabulary.json"
    else:
        target = out / MANIFEST_FILE

    _flip_byte(target)
    with pytest.raises(StaticExportError):
        load_public_exhibit(out, flusher)

    # Also verify tampered source DVR fails closed BEFORE writing anything.
    if tamper_kind in ("chunk", "keyframe", "dvr_manifest"):
        src_run = dvr_src / "runs" / run_id
        if tamper_kind == "chunk":
            src_target = next((src_run / "chunks").glob("*.ndjson.gz"))
        elif tamper_kind == "keyframe":
            src_target = next((src_run / "keyframes").glob("*.json.gz"))
        else:
            src_target = src_run / "manifest.json"
        _flip_byte(src_target)
        out_fail = tmp_path / f"exhibit-src-fail-{tamper_kind}"
        with pytest.raises(StaticExportError):
            export_public_exhibit(
                exhibit,
                out_fail,
                dvr=DvrSource(flusher, dvr_src, run_id),
                vocabulary=vocab,
            )
        assert not out_fail.exists()


def test_public_exhibit_rejects_non_summary_only_dvr_bundle(tmp_path: Path) -> None:
    dvr_src = tmp_path / "dvr-full"
    run_id, manifest_sha, _vocab = _flush_dvr(dvr_src, detail_level=DetailLevel.FULL)
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    out = tmp_path / "exhibit-full-out"

    with pytest.raises(StaticExportError, match="summary_only"):
        export_public_exhibit(exhibit, out, dvr=DvrSource(flusher, dvr_src, run_id))
    assert not out.exists()


def test_public_exhibit_null_dvr_blocks_replay_but_allows_receipt_stages(tmp_path: Path) -> None:
    dvr_src = tmp_path / "dvr-src"
    run_id, _manifest_sha, vocab = _flush_dvr(dvr_src)

    # Valid receipt-only exhibit with dvr_manifest_sha256=None.
    exhibit = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=PUBLISHER_CHECK, with_seq=False
    )
    out = tmp_path / "exhibit-receipt-only"
    bundle = export_public_exhibit(exhibit, out, evidence=(_signed_witness_evidence(),))

    assert bundle.replay_publishable is False
    assert set(bundle.files) == {"exhibit.json", "manifest.json"}
    assert not (out / "dvr").exists()
    assert not (out / "vocabulary.json").exists()
    loaded = load_public_exhibit(out, flusher)
    assert loaded.replay_publishable is False
    assert loaded.exhibit == exhibit

    # Supplying DVR or vocabulary while dvr_manifest_sha256 is null fails closed.
    with pytest.raises(StaticExportError, match="blocked while dvr_manifest_sha256 is null"):
        build_public_exhibit(
            exhibit,
            dvr=DvrSource(flusher, dvr_src, run_id),
            evidence=(_signed_witness_evidence(),),
        )
    with pytest.raises(StaticExportError, match="blocked while dvr_manifest_sha256 is null"):
        build_public_exhibit(exhibit, vocabulary=vocab, evidence=(_signed_witness_evidence(),))

    # Sequence range without a replay is refused.
    exhibit_with_seq = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=UNVERIFIED, with_seq=True
    )
    with pytest.raises(StaticExportError, match="sequence range needs a replay"):
        build_public_exhibit(exhibit_with_seq)


def test_public_exhibit_rejects_dvr_symlink_and_unlinked_ranges_or_vocab(tmp_path: Path) -> None:
    dvr_src = tmp_path / "dvr-src"
    run_id, manifest_sha, vocab = _flush_dvr(dvr_src)

    # Unknown vocabulary id not present in replay.
    bad_vocab = PublicVocabulary(
        entries=(
            VocabularyEntry(
                field="problem_id",
                id=summary_id("problem_id", "unknown-problem"),
                label="Unknown problem",
            ),
        )
    )
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    with pytest.raises(StaticExportError, match="unknown to the replay"):
        build_public_exhibit(exhibit, dvr=DvrSource(flusher, dvr_src, run_id), vocabulary=bad_vocab)

    # Stage sequence range missing from replay (seq 99 not recorded).
    bad_range = exhibit.model_copy(
        update={"stages": (ExhibitStage(kind="rerun", node="node-03", first_seq=1, last_seq=99),)}
    )
    with pytest.raises(StaticExportError, match="not in the replay"):
        build_public_exhibit(bad_range, dvr=DvrSource(flusher, dvr_src, run_id), vocabulary=vocab)

    # Mismatched dvr_manifest_sha256.
    wrong_digest = exhibit.model_copy(update={"dvr_manifest_sha256": "0" * 64})
    with pytest.raises(StaticExportError, match="another DVR bundle"):
        build_public_exhibit(wrong_digest, dvr=DvrSource(flusher, dvr_src, run_id))

    # Symlinked dvr/runs inside a published bundle fails closed without traversal.
    out = tmp_path / "exhibit-sym"
    export_public_exhibit(exhibit, out, dvr=DvrSource(flusher, dvr_src, run_id), vocabulary=vocab)
    moved_runs = tmp_path / "moved-runs"
    (out / "dvr" / "runs").rename(moved_runs)
    os.symlink(moved_runs, out / "dvr" / "runs")
    with pytest.raises(StaticExportError):
        load_public_exhibit(out, flusher)


def test_public_exhibit_signature_and_node_alias_enforcement(tmp_path: Path) -> None:
    # node-00 is rejected; node-01 and node-99 are allowed.
    with pytest.raises(ValidationError):
        ExhibitStage(kind="rerun", node="node-00")
    assert ExhibitStage(kind="rerun", node="node-01").node == "node-01"
    assert ExhibitStage(kind="rerun", node="node-99").node == "node-99"

    exhibit = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=PUBLISHER_CHECK, with_seq=False
    )

    # Missing evidence for publisher check.
    with pytest.raises(StaticExportError, match="one Witness envelope"):
        build_public_exhibit(exhibit, evidence=())

    # Stronger signature claim than supported is rejected.
    browser_claim = exhibit.model_copy(
        update={
            "signature_check": ExhibitSignatureCheck(
                checked_by="publisher", key_pinned=True, browser_verifiable=False
            )
        }
    )
    with pytest.raises(StaticExportError, match="stronger signature check"):
        build_public_exhibit(browser_claim, evidence=(_signed_witness_evidence(),))

    # Wrong caller-supplied public key.
    other_key = ed25519.keypair_from_seed(b"\x09" * 32)
    wrong_key_ev = _signed_witness_evidence(public_key_hex=other_key.public_key_hex)
    with pytest.raises(StaticExportError, match="another key, patch or command"):
        build_public_exhibit(exhibit, evidence=(wrong_key_ev,))

    # Tampered signature byte.
    ev = _signed_witness_evidence()
    tampered_env = dict(ev.envelope)
    sig = str(tampered_env["envelope_signature_hex"])
    tampered_env["envelope_signature_hex"] = ("0" if sig[0] != "0" else "1") + sig[1:]
    tampered_ev = WitnessEvidence(
        envelope=tampered_env,
        public_key_hex=ev.public_key_hex,
        command=ev.command,
        metric_key=ev.metric_key,
        parse_mode=ev.parse_mode,
    )
    with pytest.raises(StaticExportError, match="no valid signature"):
        build_public_exhibit(exhibit, evidence=(tampered_ev,))

    # Validly signed failing Witness run cannot back a publisher-verified exhibit.
    failing_ev = _signed_witness_evidence(exit_code=1, stdout="error\n")
    assert check_witness_evidence(failing_ev, PATCH_SHA) == "fail"
    with pytest.raises(StaticExportError, match="did not pass"):
        build_public_exhibit(exhibit, evidence=(failing_ev,))

    # One envelope, also when it is repeated, cannot satisfy two rerun stages.
    two_reruns = exhibit.model_copy(
        update={
            "stages": (
                ExhibitStage(kind="rerun", node="node-03"),
                ExhibitStage(kind="rerun", node="node-04"),
            )
        }
    )
    dup_ev = _signed_witness_evidence(nonce="same-nonce")
    with pytest.raises(StaticExportError, match="one Witness envelope for each rerun"):
        build_public_exhibit(two_reruns, evidence=(dup_ev,))
    with pytest.raises(StaticExportError, match="share one request nonce"):
        build_public_exhibit(two_reruns, evidence=(dup_ev, dup_ev))
    ev_a = _signed_witness_evidence(nonce="nonce-a", run_id="run-a")
    ev_b = _signed_witness_evidence(
        nonce="nonce-b",
        run_id="run-b",
        node="robot-swarm-4.tail999.ts.net",
        daemon_id="daemon-private-11223344",
        use_runner_key=False,
    )
    assert build_public_exhibit(two_reruns, evidence=(ev_a, ev_b)).exhibit == two_reruns

    # UNVERIFIED exhibit refuses ignored evidence.
    unverified_ex = exhibit.model_copy(update={"signature_check": UNVERIFIED})
    with pytest.raises(StaticExportError, match="ignores its Witness envelopes"):
        build_public_exhibit(unverified_ex, evidence=(ev_a,))


@pytest.mark.parametrize(("label", "canary"), CANARIES)
def test_canary_secrets_blocked_in_vocabulary_and_exhibit_without_echo(
    tmp_path: Path, label: str, canary: str
) -> None:
    dvr_src = tmp_path / "dvr-src"
    run_id, manifest_sha, _vocab = _flush_dvr(dvr_src)

    # 1. Canary in vocabulary label.
    bad_vocab = PublicVocabulary(
        entries=(
            VocabularyEntry(
                field="problem_id",
                id=summary_id("problem_id", "fp2-verifier-indexer-cpu"),
                label=canary,
            ),
        )
    )
    with pytest.raises(PublicLeakError) as vocab_exc:
        parse_public_vocabulary(canonical_mission_bytes(bad_vocab))
    assert canary not in str(vocab_exc.value)

    clean_exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    with pytest.raises(StaticExportLeakError) as bundle_vocab_exc:
        build_public_exhibit(
            clean_exhibit, dvr=DvrSource(flusher, dvr_src, run_id), vocabulary=bad_vocab
        )
    assert canary not in str(bundle_vocab_exc.value)

    # 2. Canary in exhibit title.
    dirty_exhibit = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=UNVERIFIED, with_seq=False
    ).model_copy(update={"title": f"Exhibit ({label}): {canary}"})
    with pytest.raises(StaticExportLeakError) as exhibit_exc:
        build_public_exhibit(dirty_exhibit)
    assert canary not in str(exhibit_exc.value)


def test_public_exhibit_tamper_is_refused_with_a_resealed_manifest(tmp_path: Path) -> None:
    """A changed byte is refused in every file, also when the outer manifest was updated."""
    dvr_src = tmp_path / "dvr-src"
    run_id, manifest_sha, vocab = _flush_dvr(dvr_src)
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    out = tmp_path / "exhibit-resealed"
    bundle = export_public_exhibit(
        exhibit, out, dvr=DvrSource(flusher, dvr_src, run_id), vocabulary=vocab
    )
    clean_manifest = bundle.files[MANIFEST_FILE]
    rels = [rel for rel in bundle.files if rel != MANIFEST_FILE]
    assert len(rels) == 7  # exhibit, vocabulary, DVR manifest, two chunks, two keyframes
    for rel in rels:
        _flip_byte(out / rel)
        data = (out / rel).read_bytes()
        manifest = json.loads(clean_manifest)
        manifest["files"][rel] = {"bytes": len(data), "sha256": _sha256_bytes(data)}
        (out / MANIFEST_FILE).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        with pytest.raises(StaticExportError):
            load_public_exhibit(out, flusher)
        (out / rel).write_bytes(bundle.files[rel])
    (out / MANIFEST_FILE).write_bytes(clean_manifest)
    assert load_public_exhibit(out, flusher) == bundle


@pytest.mark.parametrize(("label", "canary"), CANARIES)
@pytest.mark.parametrize("field", ["source_pin", "shows", "does_not_show", "stages"])
def test_canary_in_any_exhibit_text_field_is_refused_before_writing(
    tmp_path: Path, field: str, label: str, canary: str
) -> None:
    text = f"{label}: {canary}"
    value: object = (text,)
    if field == "source_pin":
        value = text
    elif field == "stages":
        value = (ExhibitStage(kind="rerun", title=text),)
    dirty = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=UNVERIFIED, with_seq=False
    ).model_copy(update={field: value})
    out = tmp_path / "exhibit-canary"
    with pytest.raises(StaticExportLeakError) as exc_info:
        export_public_exhibit(dirty, out)
    assert not out.exists()
    assert canary not in "".join(traceback.format_exception(exc_info.value))


def test_refused_loss_curve_never_prints_inbox_text(tmp_path: Path) -> None:
    src = _export_loss_curve(tmp_path)
    path = src / "dashboard.json"
    payload = json.loads(path.read_bytes())
    payload["dashboard"]["inbox"]["items"][0]["command"] = ["launch_rlvr.py"]
    path.write_text(json.dumps(payload))
    with pytest.raises(StaticExportError) as exc_info:
        export_public_loss_curve(loss_curve_inbox, src, tmp_path / "public")
    shown = "".join(traceback.format_exception(exc_info.value))
    for private in ("launch_rlvr.py", "robot-swarm-4", "dec-v1e06-spend"):
        assert private not in shown


# ---------------------------------------------------------------------------
# 4. Round 1 review findings
# ---------------------------------------------------------------------------

_SOURCE_ROW: dict[str, Any] = {"path": "events.jsonl", "row": 1, "clock": "game_ms"}
# Every public field of the event kinds that _flush_dvr does not cover.
_ALL_KIND_PAYLOADS: tuple[tuple[EventKind, dict[str, Any]], ...] = (
    (EventKind.RUN_LIFECYCLE, {"phase": "started", "source": _SOURCE_ROW}),
    (EventKind.VM_LIFECYCLE, {"state": "running"}),
    (
        EventKind.LLM_TURN,
        {
            "prompt_tokens": 1200,
            "completion_tokens": 340,
            "cached_tokens": 800,
            "latency_ms": 950,
            "cost_usd": 0.012,
            "spend_provenance": "reported",
            "source": _SOURCE_ROW,
            "turn_index": 1,
            "stop_reason": "tool_use",
            "refusal_detected": False,
        },
    ),
    (
        EventKind.TOOL_EXEC,
        {"tool": "bash", "category": "shell", "exit_code": 0, "duration_ms": 40},
    ),
    (
        EventKind.BOARD_POST,
        {"post_id": "post-1", "seq": 1, "channel": "main", "reply_to_seq": 0, "tag": "FINDING"},
    ),
    (
        EventKind.BOARD_READ,
        {"after_seq": 0, "kind_filter": "all", "count": 1, "source": "digest"},
    ),
    (EventKind.ORACLE_VERDICT, {"verdict": "pass", "problem_id": "fp2"}),
    (EventKind.FRONTIER_UPDATE, {"problem_id": "fp2", "value": 1.895, "step": 1}),
    (
        EventKind.LEG_COMPLETED,
        {
            "problem_id": "fp2",
            "leg_id": "leg-1",
            "attempt_id": "attempt-2",
            "parent_attempt_id": "attempt-1",
            "seed_attempt_id": "attempt-1",
            "handoff": "code+notes",
            "stretch_tier": "medium",
            "stretch_target": 1.5,
            "metric": 1.895,
            "promoted": True,
            "stalls": 0,
            "replicates": 2,
        },
    ),
    (EventKind.METRIC_SAMPLE, {"name": "verify_wall_s", "value": 1.895, "step": 1}),
    (
        EventKind.ARENA_SIGNAL,
        {
            "source": _SOURCE_ROW,
            "signal": "score",
            "unknown_subtype_count": 0,
            "dropped_field_count": 0,
            "message": {"chars": 12, "has_recipient": False},
            "data": {"points": 1.0, "score": 2.0, "step": 1, "frame": 3},
        },
    ),
)


def test_real_summary_bundle_with_every_event_kind_is_publishable(tmp_path: Path) -> None:
    assert {kind for kind, _ in _ALL_KIND_PAYLOADS} == set(EventKind)
    events = [
        build_event(
            run_id="run-all-kinds",
            seq=seq,
            tick=seq,
            ts_ms=seq * 1000,
            kind=kind,
            node_id="robot-swarm-3",
            vm_id="vm-01",
            agent_id="agent-1",
            cohort="solo",
            model_id="model-a",
            payload=payload,
        )
        for seq, (kind, payload) in enumerate(_ALL_KIND_PAYLOADS, 1)
    ]
    src = tmp_path / "dvr"
    manifest = flusher.flush_bundle(
        events, src, "run-all-kinds", detail_level=DetailLevel.SUMMARY_ONLY, max_events_per_chunk=4
    )
    verified = flusher.load_and_verify_bundle(src, manifest.run_id)
    # The projection drops unknown fields, so prove that nothing was dropped here.
    for event, (_, payload) in zip(verified.events, _ALL_KIND_PAYLOADS, strict=True):
        assert event.payload.keys() == payload.keys()
    exhibit = _sample_exhibit(
        dvr_manifest_sha256=manifest.manifest_sha256, signature_check=UNVERIFIED
    )
    out = tmp_path / "out"
    bundle = export_public_exhibit(exhibit, out, dvr=DvrSource(flusher, src, manifest.run_id))
    assert load_public_exhibit(out, flusher) == bundle


def test_only_the_exact_usage_counters_are_benign_keys() -> None:
    for key in ("completion_tokens", "cached_tokens", "cachedTokens"):
        assert classify_credential_key(key) == "none"
    for key in (
        "completion_token",
        "cached_token",
        "cached_api_tokens",
        "user_cached_tokens",
        "completion_tokens_secret",
        "cached_access_token",
        "cached_secrets",
    ):
        assert classify_credential_key(key) == "strong", key


@pytest.mark.parametrize(
    "changes",
    [
        {"security_acceptance": False},
        {"runner": {"firecracker_rc": 1}},
        {"runner": {"network_mode": "host"}},
        {"runner": {"rootfs_read_only": False}},
        {"runner": {"guest_uid": 0}},
        {"runner": {"network_interfaces": 1}},
    ],
    ids=lambda changes: str(changes),
)
def test_signed_envelope_from_an_unsealed_sandbox_is_refused(changes: dict[str, Any]) -> None:
    exhibit = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=PUBLISHER_CHECK, with_seq=False
    )
    evidence = _signed_witness_evidence(**changes)
    with pytest.raises(StaticExportError, match="not from a sealed sandbox"):
        check_witness_evidence(evidence, PATCH_SHA)
    with pytest.raises(StaticExportError, match="not from a sealed sandbox"):
        build_public_exhibit(exhibit, evidence=(evidence,))


def test_reruns_need_distinct_nodes_and_one_shared_source_and_command() -> None:
    exhibit = _sample_exhibit(
        dvr_manifest_sha256=None, signature_check=PUBLISHER_CHECK, with_seq=False
    ).model_copy(
        update={
            "stages": (
                ExhibitStage(kind="rerun", node="node-03"),
                ExhibitStage(kind="rerun", node="node-04"),
            )
        }
    )
    first = _signed_witness_evidence(nonce="nonce-a")

    def second(**changes: Any) -> WitnessEvidence:
        fields: dict[str, Any] = {"nonce": "nonce-b", "node": "other", "daemon_id": "other-daemon"}
        return _signed_witness_evidence(**{**fields, **changes})

    assert build_public_exhibit(exhibit, evidence=(first, second())).exhibit == exhibit
    refused: list[tuple[str, WitnessEvidence]] = [
        ("share one request nonce", second(nonce="nonce-a")),
        # A restarted daemon has a new id, but it is still the same node.
        ("more nodes than", second(node="robot-swarm-3.tail999.ts.net")),
        ("more nodes than", second(node="")),
        ("more nodes than", second(daemon_id="")),
        ("one source and command", second(base_sha="2" * 40)),
        ("one source and command", second(base_sha=None)),
        ("one source and command", second(base_sha="")),
        ("one source and command", second(command=VERIFY_CMD + " ")),
    ]
    for message, evidence in refused:
        with pytest.raises(StaticExportError, match=message):
            build_public_exhibit(exhibit, evidence=(first, evidence))
    # Without a base_sha the source is unknown, also when all envelopes agree on that.
    one = exhibit.model_copy(update={"stages": exhibit.stages[:1]})
    with pytest.raises(StaticExportError, match="one source and command"):
        build_public_exhibit(one, evidence=(_signed_witness_evidence(base_sha=None),))


SECRET_KEY = "sk-live-" + "secretkey9876543210"


def test_refused_loss_curve_traceback_hides_keys_and_paths(tmp_path: Path) -> None:
    src = _export_loss_curve(tmp_path)
    path = src / "dashboard.json"
    clean = path.read_bytes()
    payload = json.loads(clean)
    payload["dashboard"]["inbox"]["items"][0][SECRET_KEY] = "x"
    path.write_text(json.dumps(payload), encoding="utf-8")
    ledger = _seed_ledger(tmp_path / "ledger")
    out = tmp_path / "out"

    def export_all(source: Path) -> list[Callable[[], object]]:
        return [
            lambda: export_public_loss_curve(loss_curve_inbox, source, out),
            lambda: load_public_loss_curve(loss_curve_inbox, source),
            lambda: export_static_frontier(
                ledger, out, loss_curve_dir=source, loss_curve_codec=loss_curve_inbox
            ),
        ]

    def shown(call: Callable[[], object]) -> str:
        try:
            call()
        except StaticExportError:
            return traceback.format_exc()
        raise AssertionError("not refused")

    for call in export_all(src):
        assert SECRET_KEY not in shown(call)

    # The missing directory is named like a private home, and an OSError would print it.
    private = Path("/" + "home") / "operator-canary" / "loss"
    calls = export_all(private)
    calls.append(
        lambda: export_static_frontier(
            ledger, out, mission_path=private / "m.json", mission_codec=mission_control
        )
    )
    for call in calls:
        assert "operator-canary" not in shown(call)
    assert not out.exists()


def _public_files(tmp_path: Path) -> tuple[bytes, bytes, bytes]:
    src = _export_loss_curve(tmp_path)
    view = export_public_loss_curve(loss_curve_inbox, src, tmp_path / "public")
    return view.dashboard_json, view.page, view.inbox_json


def _replaced(data: bytes, old: bytes, new: bytes) -> bytes:
    assert data.count(old) == 1, old
    return data.replace(old, new)


def test_public_files_are_parsed_strictly(tmp_path: Path) -> None:
    dashboard, page, inbox = _public_files(tmp_path)
    check_public_files(dashboard, page, inbox)
    check_public_files(dashboard, page, inbox, codec=loss_curve_inbox)

    shadow = b'"items": [{"command": "' + SECRET_KEY.encode() + b'"}], "items": []'
    score = b'"score": 1.895'
    cases = [
        (_replaced(dashboard, b'"items": []', shadow), inbox),
        (dashboard, _replaced(inbox, b'"items": []', shadow)),
        *(
            (_replaced(dashboard, score, b'"score": ' + number), inbox)
            for number in (b"NaN", b"Infinity", b"-Infinity", b"1e999", b"9" * 40)
        ),
        (dashboard, _replaced(inbox, b'"pending": 0', b'"pending": NaN')),
        (_replaced(dashboard, b'"capacity": 64', b'"capacity": 65'), inbox),
        (_replaced(dashboard, b'"capacity": 64', b'"capacity": true'), inbox),
        (_replaced(dashboard, b'"items": []', b'"items": {}'), inbox),
        (_replaced(dashboard, b'"items": []', b'"extra": 1, "items": []'), inbox),
        (b"[]", inbox),
        (dashboard, b"[]"),
    ]
    codecs: tuple[LossCurveCodec | None, ...] = (None, loss_curve_inbox)
    for changed_dashboard, changed_inbox in cases:
        for codec in codecs:
            with pytest.raises(LossCurveError, match="malformed") as exc_info:
                check_public_files(changed_dashboard, page, changed_inbox, codec=codec)
            assert SECRET_KEY not in "".join(traceback.format_exception(exc_info.value))


@pytest.mark.parametrize("series", [{}, [1], [{}], [{"points": {}}], [{"points": "abc"}]])
def test_public_files_need_series_with_point_arrays(tmp_path: Path, series: object) -> None:
    dashboard, page, inbox = _public_files(tmp_path)
    payload = json.loads(dashboard)
    payload["dashboard"]["series"] = series
    with pytest.raises(LossCurveError, match="malformed"):
        check_public_files(json.dumps(payload).encode(), page, inbox)


def test_codec_refuses_public_files_that_only_look_right(tmp_path: Path) -> None:
    dashboard, page, inbox = _public_files(tmp_path)
    # The outer structure is fine, so only the codec schema can refuse these.
    bad_point = _replaced(dashboard, b'"score": 1.895', b'"score": "fast"')
    check_public_files(bad_point, page, inbox)
    with pytest.raises(LossCurveError, match="does not verify"):
        check_public_files(bad_point, page, inbox, codec=loss_curve_inbox)
    wrong_origin = _replaced(inbox, b'"origin": "dashboard"', b'"origin": "elsewhere"')
    check_public_files(dashboard, page, wrong_origin)
    with pytest.raises(LossCurveError, match="does not match its own data"):
        check_public_files(dashboard, page, wrong_origin, codec=loss_curve_inbox)
    wrong_page = page + b"\n"
    check_public_files(dashboard, wrong_page, inbox)
    with pytest.raises(LossCurveError, match="does not match its own data"):
        check_public_files(dashboard, wrong_page, inbox, codec=loss_curve_inbox)


def test_mission_bundle_with_a_loss_curve_needs_the_codec_to_verify(tmp_path: Path) -> None:
    mission_src = tmp_path / "mission.json"
    _write_canonical_mission(mission_src)
    out = tmp_path / "site"
    export_static_frontier(
        _seed_ledger(tmp_path / "ledger"),
        out,
        loss_curve_dir=_export_loss_curve(tmp_path),
        loss_curve_codec=loss_curve_inbox,
        mission_path=mission_src,
        mission_codec=mission_control,
    )
    assert verify_static_bundle(out, loss_curve_codec=loss_curve_inbox) == []
    assert verify_static_bundle(out, loss_curve_codec=None) == [
        "loss-curve: cannot be verified without a loss_curve_codec"
    ]


type _Change = Callable[[dict[str, Any], dict[str, bytes]], bytes | None]


def _tampered_dvr(source: DvrSource, change: _Change) -> DvrSource:
    """A codec that vouches for a manifest and artifacts which ``change`` has edited.

    ``change`` may return the exact manifest bytes to use instead.
    """
    real = flusher.load_and_verify_bundle(source.directory, source.run_id)
    artifacts = dict(real.artifacts)
    manifest = json.loads(artifacts["manifest.json"])
    raw = change(manifest, artifacts)
    artifacts["manifest.json"] = json.dumps(manifest).encode() if raw is None else raw
    verified = SimpleNamespace(artifacts=artifacts, events=real.events, keyframes=real.keyframes)

    class Codec:
        def load_and_verify_bundle(self, bundle_dir: Path | str, run_id: str) -> Any:
            return verified

    # str() lets a non-string run_id match what the caller asked for.
    return DvrSource(Codec(), source.directory, str(manifest["run_id"]))


def test_replay_from_a_lying_codec_is_refused(tmp_path: Path) -> None:
    run_id, manifest_sha, _ = _flush_dvr(tmp_path / "dvr")
    source = DvrSource(flusher, tmp_path / "dvr", run_id)
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)

    def move(path: str) -> _Change:
        def change(manifest: dict[str, Any], artifacts: dict[str, bytes]) -> None:
            ref = manifest["chunks"][0]
            artifacts[path] = artifacts.pop(ref["path"])
            ref["path"] = path

        return change

    def repeat(manifest: dict[str, Any], artifacts: dict[str, bytes]) -> None:
        manifest["chunks"].append(manifest["chunks"][0])

    def miscount(manifest: dict[str, Any], artifacts: dict[str, bytes]) -> None:
        manifest["keyframes"][0]["bytes"] += 1

    def rename_run(name: str) -> _Change:
        return lambda manifest, artifacts: manifest.update(run_id=name)

    def append(suffix: str) -> _Change:
        return lambda manifest, artifacts: (json.dumps(manifest)[:-1] + suffix).encode()

    honest = _tampered_dvr(source, lambda manifest, artifacts: None)
    assert build_public_exhibit(exhibit, dvr=honest).replay_publishable
    changes = [
        *(move(p) for p in ("../../../escape", "/tmp/escape", "chunks/../x", "chunks/a\0b", "")),
        repeat,
        miscount,
        *(rename_run(name) for name in ("..", "../up", "a..b", "", "a/b")),
        append(', "run_id": "' + run_id + '"}'),
        append(', "extra": NaN}'),
    ]
    for change in changes:
        lying = _tampered_dvr(source, change)
        with pytest.raises(StaticExportError, match="DVR bundle"):
            export_public_exhibit(exhibit, tmp_path / "site" / "out", dvr=lying)
    assert not (tmp_path / "site").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("run_id", 12345),
        ("run_id", None),
        ("run_id", True),
        ("manifest_sha256", 123),
        ("manifest_sha256", ["abc"]),
        ("manifest_sha256", None),
        ("detail_level", 1),
        ("detail_level", ["summary_only"]),
        ("detail_level", None),
    ],
)
def test_replay_manifest_text_fields_are_never_coerced(
    tmp_path: Path, field: str, value: object
) -> None:
    run_id, manifest_sha, _ = _flush_dvr(tmp_path / "dvr")
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    lying = _tampered_dvr(
        DvrSource(flusher, tmp_path / "dvr", run_id),
        lambda manifest, artifacts: manifest.update({field: value}),
    )
    with pytest.raises(StaticExportError, match="the DVR bundle does not verify") as caught:
        export_public_exhibit(exhibit, tmp_path / "site" / "out", dvr=lying)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert not (tmp_path / "site").exists()


@pytest.mark.parametrize("rel", ["", "/abs", "../up", "a/../b", "./a", "a//b", "a/", "a\0b"])
def test_staging_refuses_unsafe_relative_paths(tmp_path: Path, rel: str) -> None:
    parent = tmp_path / "parent"
    with pytest.raises(StaticExportError, match="plain relative path"):
        publish_new_directory({"ok.txt": b"ok", rel: b"bad"}, parent / "out")
    assert list(parent.iterdir()) == []
    assert list(tmp_path.iterdir()) == [parent]


def test_public_mission_page_and_data_pass_the_public_leak_gate(tmp_path: Path) -> None:
    ledger = _seed_ledger(tmp_path / "ledger")
    mission_src = tmp_path / "mission.json"
    _write_canonical_mission(mission_src)
    title = "Run on robot-swarm-3 (203.0.113.42)"
    out = tmp_path / "site"
    with pytest.raises(StaticExportLeakError) as exc_info:
        export_static_frontier(
            ledger, out, title=title, mission_path=mission_src, mission_codec=mission_control
        )
    shown = "".join(traceback.format_exception(exc_info.value))
    assert "robot-swarm-3" not in shown
    assert "203.0.113.42" not in shown
    assert not out.exists()
    with pytest.raises(StaticExportLeakError):
        export_static_frontier(
            ledger,
            out,
            title=title,
            loss_curve_dir=_export_loss_curve(tmp_path),
            loss_curve_codec=loss_curve_inbox,
            public_loss_curve=True,
        )
    assert not out.exists()

    # A private bundle may hold the title. Adding a mission to it by hand is still caught.
    export_static_frontier(ledger, out, title=title)
    assert verify_static_bundle(out) == []
    mission = mission_src.read_bytes()
    (out / MISSION_FILE).write_bytes(mission)
    manifest = json.loads((out / MANIFEST_FILE).read_bytes())
    manifest["files"][MISSION_FILE] = {"bytes": len(mission), "sha256": _sha256_bytes(mission)}
    (out / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    problems = verify_static_bundle(out)
    assert any("private_hostname" in problem for problem in problems)
    assert "robot-swarm-3" not in "".join(problems)


def test_symlinks_are_not_followed_when_optional_files_are_looked_up(tmp_path: Path) -> None:
    mission_src = tmp_path / "mission.json"
    _write_canonical_mission(mission_src)
    site = tmp_path / "site"
    export_static_frontier(
        _seed_ledger(tmp_path / "ledger"),
        site,
        mission_path=mission_src,
        mission_codec=mission_control,
    )
    (site / "data").rename(tmp_path / "moved")
    os.symlink(tmp_path / "moved", site / "data")
    problems = verify_static_bundle(site)
    assert "data: symlink inside bundle" in problems
    # The file behind the link is not part of the expected set.
    assert not any(MISSION_FILE in problem for problem in problems)

    exhibit = _sample_exhibit(dvr_manifest_sha256=None, signature_check=UNVERIFIED, with_seq=False)
    out = tmp_path / "exhibit"
    export_public_exhibit(exhibit, out)
    for target in (tmp_path / "absent", mission_src):
        os.symlink(target, out / "vocabulary.json")
        with pytest.raises(StaticExportError, match="unreadable"):
            load_public_exhibit(out, flusher)
        (out / "vocabulary.json").unlink()
    (out / "vocabulary.json").write_bytes(b" " * (MAX_VOCABULARY_BYTES + 1))
    with pytest.raises(StaticExportError, match="unreadable"):
        load_public_exhibit(out, flusher)


@pytest.mark.parametrize("pattern", ["manifest.json", "chunks/*.gz", "keyframes/*.gz"])
def test_changed_interior_byte_of_a_dvr_file_is_refused(tmp_path: Path, pattern: str) -> None:
    run_id, manifest_sha, vocab = _flush_dvr(tmp_path / "dvr")
    exhibit = _sample_exhibit(dvr_manifest_sha256=manifest_sha, signature_check=UNVERIFIED)
    out = tmp_path / "out"
    bundle = export_public_exhibit(
        exhibit, out, dvr=DvrSource(flusher, tmp_path / "dvr", run_id), vocabulary=vocab
    )
    targets = sorted((out / "dvr" / "runs" / run_id).glob(pattern))
    assert targets
    for target in targets:
        clean = target.read_bytes()
        # Byte 4 is the gzip timestamp, which decompression ignores.
        for index in (4, len(clean) // 3, len(clean) // 2, len(clean) - 9):
            _flip_byte(target, index)
            with pytest.raises(StaticExportError):
                load_public_exhibit(out, flusher)
            target.write_bytes(clean)
    assert load_public_exhibit(out, flusher) == bundle


def test_public_export_files_have_no_em_dash() -> None:
    package = Path(__file__).resolve().parents[1] / "src" / "swarmlab"
    names = ("__init__", "loss_curve", "public_bundle", "public_exhibit", "static_export")
    files = [package / "dashboard" / f"{name}.py" for name in names]
    for path in (*files, package / "contracts" / "mission_control.py", Path(__file__)):
        assert chr(0x2014) not in path.read_text(encoding="utf-8"), path.name
