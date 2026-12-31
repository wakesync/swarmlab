"""Tests for swarmlab.contracts.mission_control (schema, determinism, fail-closed leak gate)."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from swarmlab.contracts.mission_control import (
    EXHIBIT_SCHEMA_V1,
    MISSION_SCHEMA_V1,
    PULSE_SCHEMA_V1,
    CountProgress,
    CurvePoint,
    CurveSeries,
    ExhibitDocument,
    ExhibitSignatureCheck,
    ExhibitStage,
    Fact,
    FormalSummary,
    MissionDocument,
    OpenItem,
    PackCard,
    PublicLeakError,
    PulseDocument,
    PulseNodes,
    PulseSandboxes,
    PulseStorage,
    PulseWitness,
    ScaleRung,
    SoloVsSwarmSpotlight,
    SourceRecord,
    SpineEdge,
    SpineNode,
    VerticalCard,
    assert_public_safe,
    canonical_mission_bytes,
    mission_sha256,
    parse_exhibit_document,
    parse_mission_document,
    parse_pulse_document,
    scan_public_payload,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
PATCH_SHA = "d" * 64


def _sample_mission() -> MissionDocument:
    return MissionDocument(
        generated_at="2026-12-30T23:20:00Z",
        publisher_seq=1,
        headline="A swarm that has to prove it.",
        intro="SwarmLab checks patches in Firecracker v1.18.0 sandboxes on node-01 through node-06.",
        sources=(
            SourceRecord(
                id="src-replay-node-03",
                kind="receipt",
                as_of="2026-12-29T12:40:57Z",
                sha256=DIGEST_A,
                public_url=None,
            ),
            SourceRecord(
                id="src-density-300",
                kind="report",
                as_of="2026-12-18",
                sha256=DIGEST_B,
                public_url=None,
            ),
            SourceRecord(
                id="src-solo-postmortem",
                kind="report",
                as_of="2026-12-25",
                sha256=DIGEST_C,
                public_url=None,
            ),
        ),
        formal=FormalSummary(
            items_done=22,
            items_total=22,
            spec_files=24,
            fault_total=None,
            fault_total_reason="no_counted_receipt",
        ),
        spine_nodes=(
            SpineNode(
                id="v1",
                kind="vertical",
                title="Sealed machines",
                summary="Agents try anything inside. Nothing counts until rerun outside.",
                statuses=("FORMALIZED", "VERIFIED"),
                vertical_id="V1-CORE",
                strongest_result="9.9% less verification time on node-03.",
                main_limitation="Signing keys are not pinned yet.",
                fact_ids=("fact-fp2-node-03",),
            ),
            SpineNode(
                id="training",
                kind="pipeline",
                title="Training",
                summary="Loop 2 RLVR training is waiting on approval.",
                statuses=("NEXT",),
                blocker="Waiting on V1-E-06 approval.",
                fact_ids=("fact-rlvr-target",),
            ),
            SpineNode(
                id="better-swarm",
                kind="loop_target",
                title="Better swarm",
                summary="Not closed. Training has not produced a verified gain.",
                statuses=("NEXT",),
                blocker="No promoted policy yet.",
                fact_ids=("fact-rlvr-target",),
            ),
        ),
        edges=(
            SpineEdge.model_validate(
                {
                    "from": "v1",
                    "to": "training",
                    "state": "planned",
                    "label": "Checked traces queued for training",
                    "fact_ids": ("fact-fp2-node-03",),
                }
            ),
            SpineEdge.model_validate(
                {
                    "from": "training",
                    "to": "better-swarm",
                    "state": "open_gap",
                    "label": "Open gap: not closed",
                    "fact_ids": (),
                }
            ),
        ),
        verticals=(
            VerticalCard(
                id="V1-CORE",
                slug="sealed-machines",
                title="Sealed machines",
                description="Verification inside isolated microVMs with SETI@home style replay.",
                statuses=("FORMALIZED", "VERIFIED"),
                formal=CountProgress(done=9, total=9),
                shipped=CountProgress(done=3, total=6),
                shipped_label="Engineering items shipped",
                strongest_result="Verification time fell from 2.103 s to 1.895 s on node-03.",
                main_limitation="Build parity receipt across all six nodes is still open.",
                open_items=(
                    OpenItem(
                        id="V1-E-06",
                        status="blocked_on_go",
                        public_title="Prove that checked work trains a better model",
                    ),
                ),
                fact_ids=("fact-fp2-node-03",),
            ),
            VerticalCard(
                id="V2-ORCH",
                slug="the-fleet",
                title="The fleet",
                description="300 sandboxes held at once across five nodes with clean teardown.",
                statuses=("FORMALIZED", "VERIFIED"),
                formal=CountProgress(done=9, total=9),
                shipped=CountProgress(done=3, total=3),
                shipped_label="Engineering items shipped",
                strongest_result="300 sandboxes created and torn down cleanly.",
                main_limitation="Light commands only, no model calls during density run.",
                open_items=(),
                fact_ids=("fact-density-300",),
            ),
        ),
        facts=(
            Fact(
                id="fact-fp2-node-03",
                title="Verification time on node-03",
                value=1.89486483,
                unit="s",
                baseline=2.102727654,
                direction="minimize",
                label="RECEIPT",
                source_id="src-replay-node-03",
                digest=DIGEST_A,
                date="2026-12-29T12:40:57Z",
                scope="One patch, five timed repetitions, one machine",
                caveat="Separate machine, same operator. Signing key was not pinned.",
            ),
            Fact(
                id="fact-density-300",
                title="Sandboxes held together",
                value=300,
                unit="sandboxes",
                label="CALIBRATION",
                source_id="src-density-300",
                digest=DIGEST_B,
                date="2026-12-18",
                scope="60 sandboxes on each of five nodes",
                caveat="Light commands and no model calls; shows density, not 300 active agents.",
            ),
            Fact(
                id="fact-solo-score",
                title="Solo arm best promoted",
                value=1.1394,
                unit="s",
                direction="minimize",
                label="CALIBRATION",
                source_id="src-solo-postmortem",
                digest=DIGEST_C,
                date="2026-12-25",
                scope="One run on earlier source pin",
                caveat="Single run per setup; agents did not see each other's board notes.",
            ),
            Fact(
                id="fact-rlvr-target",
                title="RLVR held-out gain",
                value=None,
                label="TARGET",
                replacement_condition="Trained model beats untrained baseline on held-out tasks and survives rerun.",
                null_reason="not_measured_waiting_on_go",
            ),
        ),
        packs=(
            PackCard(
                id="fp2-verifier-indexer-cpu",
                title="FlashProve, verifier indexer",
                task_summary="Reduce verified batch verification wall time without breaking checks.",
                vertical_ids=("V1-CORE",),
                stage="Repeated",
                status="VERIFIED",
                honest_frontier="Node-03: 2.103 s to 1.895 s on pinned source.",
                caveat="Same operator across nodes; signing key not pinned.",
                next_step="Paired solo-versus-swarm ablation on hardened pin.",
                source_pin="12e02cc2",
                fact_ids=("fact-fp2-node-03",),
            ),
        ),
        rungs=(
            ScaleRung(
                id="rung-1",
                order=1,
                title="Six bare-metal nodes",
                subtitle="300 to 1,000 sandboxes",
                status="NEXT",
                question="Can five builder nodes sustain 1,000 logical sessions with clean teardown?",
                entry_gate="Six nodes pass Firecracker smoke checks.",
                exit_gate="1,000 logical sessions, clean teardown, measured wake p95.",
                limits=(
                    "The 300-sandbox run used light commands and no model calls.",
                    "1,000 resident 2 GiB guests exceed node memory without hibernation.",
                ),
                fact_ids=("fact-density-300",),
            ),
        ),
        exhibits=(
            ExhibitDocument(
                id="exhibit-001",
                title="One agent, one patch, two reruns",
                dvr_manifest_sha256=None,
                attempt_public_id="60f7f2e0b526",
                patch_sha256=PATCH_SHA,
                source_pin="12e02cc2",
                recorded_at="2026-12-29T12:40:57Z",
                stages=(
                    ExhibitStage(
                        kind="rerun",
                        title="Separate rerun on node-03",
                        node="node-03",
                        fact_id="fact-fp2-node-03",
                        first_seq=None,
                        last_seq=None,
                    ),
                ),
                signature_check=ExhibitSignatureCheck(
                    checked_by="publisher",
                    key_pinned=False,
                    browser_verifiable=False,
                ),
                shows=("The recorded source, patch, and command were rerun.",),
                does_not_show=("That a different organization reran them.",),
            ),
        ),
        curves=(
            CurveSeries(
                id="curve-fp2-node-03",
                title="FlashProve verifier indexer on node-03",
                problem_id="fp2-verifier-indexer-cpu",
                source_pin="12e02cc2",
                metric="verify_wall_s",
                unit="s",
                direction="minimize",
                x_label="replay_step",
                points=(CurvePoint(x=1, y=1.89486483, fact_id="fact-fp2-node-03", label="v5-S"),),
            ),
        ),
        spotlight=SoloVsSwarmSpotlight(
            headline="The swarm lost.",
            summary="In our first comparison, one agent working in sequence reached 1.1394 s while six coordinated lanes reached 1.3126 s.",
            caveat="One run per setup, and board notes were disabled by handoff configuration.",
            fact_ids=("fact-solo-score",),
        ),
    )


def _sample_pulse() -> PulseDocument:
    return PulseDocument(
        publisher_seq=418,
        sampled_at="2026-12-30T23:20:14Z",
        nodes=PulseNodes(expected=6, reachable=6, on_target_build=None),
        sandboxes=PulseSandboxes(
            active_exec_slots=0,
            max_active_exec_slots=140,
            logical_sessions=None,
            hibernated_session_slots=None,
            wake_queue_depth=None,
            hibernation_reporting_nodes=0,
        ),
        storage=PulseStorage(worst_state="ok", reporting_nodes=6),
        witness=PulseWitness(active_verifies=0, available_slots=None),
        gateway=None,
        run=None,
    )


# ---------------------------------------------------------------------------
# Schema constants & Fact provenance validation
# ---------------------------------------------------------------------------


def test_schema_constants() -> None:
    assert MISSION_SCHEMA_V1 == "swarmlab.mission.v1"
    assert PULSE_SCHEMA_V1 == "swarmlab.pulse.v1"
    assert EXHIBIT_SCHEMA_V1 == "swarmlab.exhibit.v1"


def test_fact_provenance_valid_for_all_four_labels() -> None:
    receipt = Fact(
        id="f-receipt",
        value=1.895,
        label="RECEIPT",
        digest=DIGEST_A,
        date="2026-12-29T12:40:57Z",
        scope="Five reps on node-03",
    )
    live = Fact(
        id="f-live",
        value=12,
        label="LIVE",
        sampled_at="2026-12-30T23:20:14Z",
    )
    cal = Fact(
        id="f-cal",
        value=300,
        label="CALIBRATION",
        digest=DIGEST_B,
        date="2026-12-18",
        caveat="Light commands, no model calls",
    )
    target = Fact(
        id="f-target",
        value=1000,
        label="TARGET",
        replacement_condition="1,000 logical sessions with clean teardown",
    )
    assert receipt.label == "RECEIPT"
    assert live.label == "LIVE"
    assert cal.label == "CALIBRATION"
    assert target.label == "TARGET"


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        (
            {"id": "r1", "value": 1.0, "label": "RECEIPT", "date": "2026-12-29", "scope": "one"},
            "RECEIPT fact requires digest",
        ),
        (
            {"id": "r2", "value": 1.0, "label": "RECEIPT", "digest": DIGEST_A, "scope": "one"},
            "RECEIPT fact requires date",
        ),
        (
            {
                "id": "r3",
                "value": 1.0,
                "label": "RECEIPT",
                "digest": DIGEST_A,
                "date": "2026-12-29",
            },
            "RECEIPT fact requires scope",
        ),
        (
            {"id": "l1", "value": 4, "label": "LIVE"},
            "LIVE fact requires sampled_at",
        ),
        (
            {
                "id": "c1",
                "value": 300,
                "label": "CALIBRATION",
                "date": "2026-12-18",
                "caveat": "light commands",
            },
            "CALIBRATION fact requires digest",
        ),
        (
            {
                "id": "c2",
                "value": 300,
                "label": "CALIBRATION",
                "digest": DIGEST_B,
                "caveat": "light commands",
            },
            "CALIBRATION fact requires date",
        ),
        (
            {
                "id": "c3",
                "value": 300,
                "label": "CALIBRATION",
                "digest": DIGEST_B,
                "date": "2026-12-18",
            },
            "CALIBRATION fact requires caveat",
        ),
        (
            {"id": "t1", "value": 1000, "label": "TARGET"},
            "TARGET fact requires replacement_condition",
        ),
        (
            {
                "id": "t2",
                "value": 1000,
                "label": "TARGET",
                "baseline": 300,
                "replacement_condition": "pass load test",
            },
            "TARGET fact cannot carry an observed baseline",
        ),
        (
            {
                "id": "n1",
                "value": None,
                "label": "TARGET",
                "replacement_condition": "run baseline",
            },
            "missing fact value requires a non-empty null_reason",
        ),
    ],
)
def test_fact_rejects_missing_or_invalid_provenance(
    kwargs: dict[str, Any], expected_error: str
) -> None:
    with pytest.raises(ValidationError, match=expected_error):
        Fact.model_validate(kwargs)


def test_fact_rejects_non_finite_booleans_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Fact(
            id="nan-fact",
            value=math.nan,
            label="TARGET",
            replacement_condition="finite",
        )
    with pytest.raises(ValidationError):
        Fact(
            id="inf-fact",
            value=math.inf,
            label="TARGET",
            replacement_condition="finite",
        )
    with pytest.raises(ValidationError):
        Fact.model_validate(
            {
                "id": "bool-fact",
                "value": True,
                "label": "TARGET",
                "replacement_condition": "numeric",
            }
        )
    with pytest.raises(ValidationError):
        Fact.model_validate(
            {
                "id": "extra-fact",
                "value": 1,
                "label": "TARGET",
                "replacement_condition": "ok",
                "unknown_field": "nope",
            }
        )


# ---------------------------------------------------------------------------
# MissionDocument cross-field integrity
# ---------------------------------------------------------------------------


def test_mission_document_rejects_live_fact() -> None:
    raw = _sample_mission().model_dump(mode="json", by_alias=True)
    raw["facts"].append(
        {
            "id": "live-fact",
            "value": 1,
            "label": "LIVE",
            "sampled_at": "2026-12-30T23:20:00Z",
        }
    )
    with pytest.raises(ValidationError, match="LIVE fact"):
        MissionDocument.model_validate(raw)


def test_mission_document_rejects_dangling_refs_and_digest_mismatch() -> None:
    raw = _sample_mission().model_dump(mode="json", by_alias=True)
    raw["verticals"][0]["fact_ids"].append("missing-fact-id")
    with pytest.raises(ValidationError, match="unknown id: missing-fact-id"):
        MissionDocument.model_validate(raw)

    raw_mismatch = _sample_mission().model_dump(mode="json", by_alias=True)
    raw_mismatch["facts"][0]["digest"] = "f" * 64
    with pytest.raises(ValidationError, match="digest does not match source"):
        MissionDocument.model_validate(raw_mismatch)


def test_mission_document_rejects_verified_pack_without_receipt_fact() -> None:
    raw = _sample_mission().model_dump(mode="json", by_alias=True)
    raw["packs"][0]["fact_ids"] = ["fact-density-300"]
    with pytest.raises(ValidationError, match="must reference at least one RECEIPT fact"):
        MissionDocument.model_validate(raw)


def test_mission_document_rejects_target_fact_in_curve() -> None:
    raw = _sample_mission().model_dump(mode="json", by_alias=True)
    raw["curves"][0]["points"] = [{"x": 1, "y": 10.0, "fact_id": "fact-rlvr-target", "label": "t"}]
    with pytest.raises(ValidationError, match="cannot use TARGET fact"):
        MissionDocument.model_validate(raw)


def test_mission_document_rejects_duplicate_json_keys_and_nan() -> None:
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        parse_mission_document('{"schema":"swarmlab.mission.v1","schema":"swarmlab.mission.v1"}')
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        parse_mission_document('{"x": NaN}')


# ---------------------------------------------------------------------------
# Deterministic canonicalization & digest stability
# ---------------------------------------------------------------------------


def test_canonical_serialization_and_digest_stability() -> None:
    doc = _sample_mission()
    b1 = canonical_mission_bytes(doc)
    d1 = mission_sha256(doc)

    # Reorder all top-level and nested dict keys; canonical bytes & digest must stay identical.
    raw = json.loads(b1.decode("utf-8"))
    assert raw["schema"] == MISSION_SCHEMA_V1
    assert raw["edges"][0]["from"] == "v1"
    assert raw["edges"][0]["to"] == "training"

    reversed_raw = {k: raw[k] for k in reversed(list(raw.keys()))}
    reparsed = parse_mission_document(json.dumps(reversed_raw, indent=2))
    b2 = canonical_mission_bytes(reparsed)
    d2 = mission_sha256(reparsed)

    assert b1 == b2
    assert d1 == d2
    assert len(d1) == 64

    # Mutating a single field changes the digest.
    mutated = copy.deepcopy(raw)
    mutated["publisher_seq"] = 2
    assert mission_sha256(MissionDocument.model_validate(mutated)) != d1


def test_pulse_and_exhibit_round_trip() -> None:
    pulse = _sample_pulse()
    pulse_bytes = canonical_mission_bytes(pulse)
    reparsed_pulse = parse_pulse_document(pulse_bytes)
    assert canonical_mission_bytes(reparsed_pulse) == pulse_bytes
    assert reparsed_pulse.schema_id == PULSE_SCHEMA_V1

    exhibit = _sample_mission().exhibits[0]
    exhibit_bytes = canonical_mission_bytes(exhibit)
    reparsed_exhibit = parse_exhibit_document(exhibit_bytes)
    assert canonical_mission_bytes(reparsed_exhibit) == exhibit_bytes
    assert reparsed_exhibit.schema_id == EXHIBIT_SCHEMA_V1


# ---------------------------------------------------------------------------
# Fail-closed public-web leak gate & canary injection tests
# ---------------------------------------------------------------------------


def test_clean_sample_mission_and_pulse_pass_leak_gate() -> None:
    doc = _sample_mission()
    assert scan_public_payload(doc) == ()
    assert_public_safe(doc)

    pulse = _sample_pulse()
    assert scan_public_payload(pulse) == ()
    assert_public_safe(pulse)


def _canary_catalog() -> list[tuple[str, str, str]]:
    """Return ``(case_id, expected_rule, canary_value)`` pairs built via concatenation."""
    return [
        ("ipv4_public", "ipv4_address", "136." + "243." + "47.243"),
        ("ipv4_private_10_77", "ipv4_address", "10." + "77." + "0.42"),
        ("ipv6_global", "ipv6_address", "2a01:4f8:c2c:1d5a" + "::1"),
        ("ipv6_loopback", "ipv6_address", "::" + "1"),
        ("host_robot_swarm", "private_hostname", "robot-" + "swarm-3"),
        ("host_shad0wbot", "private_hostname", "shad0w" + "bot"),
        ("host_nyx_node", "private_hostname", "nyx-" + "node"),
        ("host_tailnet", "private_hostname", "box.tail" + "9a8b.ts.net"),
        ("prefix_10_77", "private_hostname", "subnet 10." + "77.9"),
        ("home_path_shad0w", "home_path", "/" + "home" + "/shad0w/secrets/key.txt"),
        ("home_path_nyx", "home_path", "/" + "home" + "/nyx/workspace"),
        ("home_path_users", "home_path", "/" + "Users" + "/alice/Desktop"),
        ("server_id_label", "server_id", "server_" + "id=98765432"),
        ("aws_instance_id", "server_id", "i-" + "0abcdef1234567890"),
        ("ssh_ed25519", "ssh_key", "ssh-" + "ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICanary"),
        ("pem_private_key", "private_key", "-----BEGIN " + "OPENSSH PRIVATE KEY-----"),
        ("email_plain", "email_address", "operator" + "@internal-lab.org"),
        ("email_percent", "email_address", "ops" + "%40example.com"),
        ("token_sk", "api_token", "sk" + "-proj-canaryTokenValue1234567890"),
        ("token_ghp", "api_token", "gh" + "p_canaryTokenValue1234567890"),
        ("token_github_pat", "api_token", "github" + "_pat_canaryTokenValue123456"),
        ("token_akia", "api_token", "AK" + "IAIOSFODNN7EXAMPLE"),
        ("token_bearer", "api_token", "Bearer " + "canarySecretBearerToken999"),
        ("discord_channel_uri", "internal_chat_ref", "discord:" + "channel:1579765692826263616"),
        ("discord_channel_tag", "internal_chat_ref", "#cc-" + "swarmlab"),
        ("internal_handle", "internal_chat_ref", "@0x" + "Solace_"),
        ("private_repo", "private_repo_url", "git@" + "github.com:org/private.git"),
        ("banned_300_vm", "banned_copy_term", "ran 300-" + "VM cluster"),
        ("banned_robot_swarm", "banned_copy_term", "legacy robot-" + "swarm"),
        ("banned_241_faults", "banned_copy_term", "found 241" + "+ faults in suite"),
        ("em_dash", "em_dash", "no em dash " + "\u2014" + " allowed"),
    ]


@pytest.mark.parametrize(("case_id", "expected_rule", "canary"), _canary_catalog())
def test_leak_gate_blocks_every_canary_without_echoing_secret(
    case_id: str, expected_rule: str, canary: str
) -> None:
    payload = {"notes": f"prefix {canary} suffix"}
    with pytest.raises(PublicLeakError) as exc_info:
        assert_public_safe(payload)

    err = exc_info.value
    rules = {f.rule for f in err.findings}
    paths = {f.field_path for f in err.findings}
    assert expected_rule in rules, (case_id, err.findings)
    assert "$.notes" in paths
    # Fail-closed privacy invariant: exception message NEVER echoes the secret!
    msg = str(err)
    assert canary not in msg, f"{case_id} leaked canary into error message"
    for finding in err.findings:
        assert canary not in finding.rule
        assert canary not in finding.field_path


def _mission_field_mutators() -> list[tuple[str, str]]:
    """Every text-bearing path category in MissionDocument for exhaustive canary injection."""
    return [
        ("headline", "$.headline"),
        ("intro", "$.intro"),
        ("formal.fault_total_reason", "$.formal.fault_total_reason"),
        ("spine_nodes[0].summary", "$.spine_nodes[0].summary"),
        ("spine_nodes[0].strongest_result", "$.spine_nodes[0].strongest_result"),
        ("edges[0].label", "$.edges[0].label"),
        ("verticals[0].description", "$.verticals[0].description"),
        ("verticals[0].strongest_result", "$.verticals[0].strongest_result"),
        ("verticals[0].main_limitation", "$.verticals[0].main_limitation"),
        ("verticals[0].open_items[0].public_title", "$.verticals[0].open_items[0].public_title"),
        ("facts[0].scope", "$.facts[0].scope"),
        ("facts[0].caveat", "$.facts[0].caveat"),
        ("facts[3].replacement_condition", "$.facts[3].replacement_condition"),
        ("packs[0].honest_frontier", "$.packs[0].honest_frontier"),
        ("packs[0].caveat", "$.packs[0].caveat"),
        ("rungs[0].exit_gate", "$.rungs[0].exit_gate"),
        ("rungs[0].limits[0]", "$.rungs[0].limits[0]"),
        ("exhibits[0].shows[0]", "$.exhibits[0].shows[0]"),
        ("exhibits[0].does_not_show[0]", "$.exhibits[0].does_not_show[0]"),
        ("spotlight.summary", "$.spotlight.summary"),
    ]


def _set_nested(obj: Any, dotted_path: str, value: str) -> None:
    parts = dotted_path.split(".")
    cur = obj
    for part in parts[:-1]:
        if "[" in part:
            key, idx_str = part[:-1].split("[")
            cur = cur[key][int(idx_str)]
        else:
            cur = cur[part]
    last = parts[-1]
    if "[" in last:
        key, idx_str = last[:-1].split("[")
        cur[key][int(idx_str)] = value
    else:
        cur[last] = value


@pytest.mark.parametrize(("field_spec", "expected_path"), _mission_field_mutators())
def test_canary_injected_into_every_mission_field_fails_closed(
    field_spec: str, expected_path: str
) -> None:
    canary = "sk" + "-ant-fieldCanarySecret987654321"
    raw = _sample_mission().model_dump(mode="json", by_alias=True)
    _set_nested(raw, field_spec, f"injected {canary}")
    doc = MissionDocument.model_validate(raw)

    with pytest.raises(PublicLeakError) as exc_info:
        assert_public_safe(doc)

    assert any(f.field_path == expected_path for f in exc_info.value.findings)
    assert canary not in str(exc_info.value)


def test_leak_gate_catches_split_and_nested_strings_and_forbidden_keys() -> None:
    # Split across list items.
    list_split = {"items": ["robot-", "swarm-5"]}
    with pytest.raises(PublicLeakError) as exc_list:
        assert_public_safe(list_split)
    assert any(f.rule == "private_hostname" for f in exc_list.value.findings)
    assert "swarm-5" not in str(exc_list.value)

    # Split across sibling object fields.
    sibling_split = {"part_a": "sk" + "-proj-", "part_b": "SplitCanarySecretValue99"}
    with pytest.raises(PublicLeakError) as exc_sib:
        assert_public_safe(sibling_split)
    assert any(f.rule == "api_token" for f in exc_sib.value.findings)
    assert "SplitCanarySecretValue99" not in str(exc_sib.value)

    # Split across nested dictionaries.
    nested_split = {"outer_a": {"leaf": "/" + "home" + "/"}, "outer_b": {"leaf": "shad0w/keys"}}
    with pytest.raises(PublicLeakError) as exc_nest:
        assert_public_safe(nested_split)
    assert any(f.rule == "home_path" for f in exc_nest.value.findings)
    assert "shad0w/keys" not in str(exc_nest.value)

    # 3-way split banned copy term.
    triple_split = {"a": "found 241", "b": "+", "c": " faults"}
    with pytest.raises(PublicLeakError) as exc_triple:
        assert_public_safe(triple_split)
    assert any(f.rule == "banned_copy_term" for f in exc_triple.value.findings)

    # Secret placed in a mapping key.
    key_secret = {"136." + "243.47.243": "ok"}
    with pytest.raises(PublicLeakError) as exc_key:
        assert_public_safe(key_secret)
    assert any(f.rule == "ipv4_address" for f in exc_key.value.findings)
    assert "136." + "243.47.243" not in str(exc_key.value)

    # Forbidden metadata key name (e.g., server_id, daemon_id, ip, discord_channel_id).
    for key_name, val in [
        ("server_id", 12345),
        ("daemon_id", "abc"),
        ("ip", "redacted"),
        ("discord_channel_id", "1579765692826263616"),
    ]:
        with pytest.raises(PublicLeakError) as exc_fk:
            assert_public_safe({key_name: val})
        assert any(f.rule == "forbidden_field_name" for f in exc_fk.value.findings)
        assert str(val) not in str(exc_fk.value)


def test_leak_gate_catches_percent_encoded_secrets() -> None:
    encoded_path = "%2F" + "home" + "%2Fshad0w%2Ftoken"
    with pytest.raises(PublicLeakError) as exc_info:
        assert_public_safe({"ref": encoded_path})
    assert any(f.rule == "home_path" for f in exc_info.value.findings)
    assert "shad0w" not in str(exc_info.value)
