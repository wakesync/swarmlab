"""Offline tests for MC-07: the fleet pulse aggregator and its atomic exporter."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import traceback
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster import worker_daemon as wd
from swarmlab.cluster.registry import is_build_sha_mismatch, parse_hibernation_v1
from swarmlab.common import bounded_io
from swarmlab.contracts.mission_control import (
    MAX_PULSE_BYTES,
    PulseDocument,
    PulseGateway,
    PulseNodes,
    PulseRun,
    PulseSandboxes,
    PulseWitness,
    canonical_mission_bytes,
    parse_pulse_document,
)
from swarmlab.dashboard.pulse_export import aggregate_pulse, export_pulse
from swarmlab.dashboard.static_export import StaticExportError, StaticExportLeakError
from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool
from test_mission_control_contract import _canary_catalog

AT = "2026-12-31T08:00:00Z"
SHA = "6acf32e1dfb313d2a8233d744cb7968962deddb1"
MAX_SAFE = 2**53 - 1
MAX_COUNT = 2**20
# Assembled, so that the source lines in a traceback do not hold it.
MARK = "zq7" + "private"

HIBERNATION: dict[str, Any] = {
    "version": 1,
    "worker_epoch": 7,
    "max_active_exec_slots": 4,
    "active_exec_slots": 1,
    "max_hibernated_session_slots": 8,
    "hibernated_session_slots": 3,
    "max_logical_sessions": 12,
    "logical_sessions": 4,
    "wake_queue_depth": 2,
    "admissible_new": 3,
    "pressure_mode": "normal",
    "tier_free_bytes": {"ram_tmpfs": 1},
}
BAD_COUNTS: tuple[object, ...] = (None, True, False, -1, 1.0, "1", [1], {}, MAX_COUNT + 1, 2**70)


def node(**changes: Any) -> dict[str, Any]:
    """A small ordinary worker. ``...`` drops a field."""
    payload: dict[str, Any] = {
        "ok": True,
        "active_slots": 2,
        "max_slots": 8,
        "active_verifies": 1,
        "free_verify_slots": 3,
        "build_sha": SHA,
        "storage_health": {"state": "ok", "volumes": []},
        **changes,
    }
    return {key: value for key, value in payload.items() if value is not ...}


def pulse(*payloads: object, **options: Any) -> PulseDocument:
    health = {f"{MARK}-{index}": payload for index, payload in enumerate(payloads)}
    settings: dict[str, Any] = {"publisher_seq": 1, "sampled_at": AT, **options}
    return aggregate_pulse(health, **settings)


def refused(call: Callable[[], object]) -> StaticExportError:
    """Require a refusal that holds no private text, neither itself nor in a chained error."""
    with warnings.catch_warnings(record=True) as caught, pytest.raises(StaticExportError) as info:
        warnings.simplefilter("always")
        call()
    error = info.value
    assert error.__cause__ is None and error.__context__ is None
    text = "".join(traceback.format_exception(error)) + repr(error)
    assert MARK not in text + "".join(str(item.message) for item in caught)
    return error


# Aggregation ---------------------------------------------------------------


def test_full_mixed_fleet_sums_each_node_once() -> None:
    run = PulseRun(run_id="run-1", problem_id="p-1", status="running", generation=3)
    gateway = PulseGateway(status="ok", success_rate=0.5, p95_wait_ms=12, in_flight=2)
    document = pulse(
        node(),
        node(hibernation_v1=HIBERNATION, active_slots=7),
        node(hibernation_v1=HIBERNATION, active_verifies=2, free_verify_slots=0),
        publisher_seq=9,
        target_build=SHA,
        gateway=gateway,
        run=run,
    )
    assert document.model_dump(mode="json", by_alias=True) == {
        "schema": "swarmlab.pulse.v1",
        "publisher_seq": 9,
        "sampled_at": AT,
        "nodes": {"expected": 3, "reachable": 3, "on_target_build": 3},
        "sandboxes": {
            "active_exec_slots": 2 + 1 + 1,
            "max_active_exec_slots": 8 + 4 + 4,
            "logical_sessions": 8,
            "hibernated_session_slots": 6,
            "wake_queue_depth": 4,
            "hibernation_reporting_nodes": 2,
        },
        "storage": {"worst_state": "ok", "reporting_nodes": 3},
        "witness": {"active_verifies": 4, "available_slots": 6},
        "gateway": gateway.model_dump(mode="json"),
        "run": run.model_dump(mode="json"),
    }


@pytest.mark.parametrize("silent", [0, 3])
def test_empty_and_silent_fleets_show_zeros_and_nulls(silent: int) -> None:
    document = pulse(*[None] * silent)
    assert document.nodes.model_dump() == {
        "expected": silent,
        "reachable": 0,
        "on_target_build": None,
    }
    assert document.sandboxes.model_dump() == {
        "active_exec_slots": 0,
        "max_active_exec_slots": 0,
        "logical_sessions": None,
        "hibernated_session_slots": None,
        "wake_queue_depth": None,
        "hibernation_reporting_nodes": 0,
    }
    assert document.storage.model_dump() == {"worst_state": "unknown", "reporting_nodes": 0}
    assert document.witness.model_dump() == {"active_verifies": 0, "available_slots": None}
    assert document.gateway is None and document.run is None
    assert pulse(*[None] * silent, target_build=SHA).nodes.on_target_build == 0


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [node()],
        "ok",
        1,
        True,
        {},
        node(ok=...),
        node(ok=False),
        node(ok=1),
        node(ok="true"),
        node(active_verifies=...),
        *(node(active_verifies=count) for count in BAD_COUNTS),
    ],
)
def test_unreachable_node_adds_nothing(bad: object) -> None:
    payload = bad
    if isinstance(bad, dict) and bad:
        payload = {**cast(dict[str, Any], bad), "hibernation_v1": HIBERNATION}
    document = pulse(node(), payload, target_build=SHA)
    alone = pulse(node(), target_build=SHA)
    assert document.nodes.expected == 2 and document.nodes.reachable == 1
    assert document.nodes.on_target_build == 1
    assert document.sandboxes == alone.sandboxes
    assert document.storage == alone.storage
    assert document.witness == alone.witness


# hibernation_v1 ------------------------------------------------------------

READ_FIELDS = (
    "active_exec_slots",
    "max_active_exec_slots",
    "logical_sessions",
    "hibernated_session_slots",
    "wake_queue_depth",
)


@pytest.mark.parametrize(
    "block",
    [
        None,
        [],
        "x",
        {},
        *({**HIBERNATION, "version": version} for version in (0, 2, True, 1.0, "1", None)),
        *({k: v for k, v in HIBERNATION.items() if k != name} for name in READ_FIELDS),
        *({**HIBERNATION, name: count} for name in READ_FIELDS for count in BAD_COUNTS),
        {**HIBERNATION, "active_exec_slots": 5},
        {**HIBERNATION, "wake_queue_depth": 4},
    ],
)
def test_malformed_hibernation_falls_back_to_plain_slots(block: object) -> None:
    # The registry refuses each of these blocks too.
    with pytest.raises(ValueError):
        parse_hibernation_v1({"hibernation_v1": block})
    assert pulse(node(hibernation_v1=block)) == pulse(node())


def test_hibernation_limits_match_the_registry() -> None:
    top = MAX_COUNT
    block = {
        **HIBERNATION,
        **dict.fromkeys(("max_active_exec_slots", "active_exec_slots"), top),
        **dict.fromkeys(("max_hibernated_session_slots", "hibernated_session_slots"), top),
        **dict.fromkeys(("max_logical_sessions", "logical_sessions", "wake_queue_depth"), top),
        "added_within_v1": MARK,
    }
    assert parse_hibernation_v1({"hibernation_v1": block}) is not None
    sandboxes = pulse(node(hibernation_v1=block)).sandboxes
    assert sandboxes.hibernation_reporting_nodes == 1
    assert {getattr(sandboxes, name) for name in READ_FIELDS} == {top}


def test_idle_hibernation_fleet_reports_zero_not_null() -> None:
    idle = {**HIBERNATION, **dict.fromkeys(READ_FIELDS, 0), "max_active_exec_slots": 4}
    sandboxes = pulse(node(hibernation_v1=idle), node()).sandboxes
    assert sandboxes.logical_sessions == 0
    assert sandboxes.hibernated_session_slots == 0
    assert sandboxes.wake_queue_depth == 0
    assert sandboxes.hibernation_reporting_nodes == 1


@pytest.mark.parametrize("name", ["active_slots", "max_slots"])
@pytest.mark.parametrize("count", [..., *BAD_COUNTS])
def test_invalid_plain_slots_add_neither_half(name: str, count: object) -> None:
    document = pulse(node(**{name: count}), node())
    assert document.nodes.reachable == 2
    assert document.sandboxes == pulse(node()).sandboxes
    # hibernation_v1 does not need the plain fields.
    slept = pulse(node(**{name: count}, hibernation_v1=HIBERNATION)).sandboxes
    assert (slept.active_exec_slots, slept.max_active_exec_slots) == (1, 4)


def test_more_active_than_maximum_plain_slots_add_neither_half() -> None:
    document = pulse(node(active_slots=9, max_slots=8), node())
    assert document.nodes.reachable == 2
    assert document.sandboxes == pulse(node()).sandboxes
    for active, maximum in ((8, 8), (0, 0), (MAX_COUNT, MAX_COUNT)):
        sandboxes = pulse(node(active_slots=active, max_slots=maximum)).sandboxes
        assert (sandboxes.active_exec_slots, sandboxes.max_active_exec_slots) == (active, maximum)


# Storage, build and Witness ------------------------------------------------


@pytest.mark.parametrize(
    ("states", "worst", "reporting"),
    [
        (["ok"], "ok", 1),
        (["warning"], "warn", 1),
        (["warn"], "warn", 1),
        (["degraded"], "degraded", 1),
        (["critical"], "critical", 1),
        (["ok", "warning"], "warn", 2),
        (["degraded", "warning", "ok"], "degraded", 3),
        (["critical", "degraded", "ok", "warning"], "critical", 4),
        (["unknown"], "unknown", 0),
        (["unknown", "ok"], "ok", 1),
        (["ok", "unknown", "critical"], "critical", 2),
        ([MARK], "unknown", 0),
        ([MARK, "ok"], "ok", 1),
        (["OK", " ok", "", None, True, 1, ["ok"], {"ok": 1}], "unknown", 0),
    ],
)
def test_worst_storage_state(states: list[object], worst: str, reporting: int) -> None:
    document = pulse(*(node(storage_health={"state": state}) for state in states))
    assert document.nodes.reachable == len(states)
    assert document.storage.model_dump() == {"worst_state": worst, "reporting_nodes": reporting}


@pytest.mark.parametrize("block", [..., None, [], ["ok"], "ok", {}, {"volumes": []}])
def test_malformed_storage_block_is_not_reporting(block: object) -> None:
    document = pulse(node(storage_health=block))
    assert document.nodes.reachable == 1
    assert document.storage.model_dump() == {"worst_state": "unknown", "reporting_nodes": 0}


@pytest.mark.parametrize(
    ("worker", "target", "match"),
    [
        (SHA, SHA, True),
        (SHA[:7], SHA, True),
        (SHA, SHA[:7], True),
        (SHA.upper(), SHA[:12], True),
        ("release-1", "release-1", True),
        (SHA[:6], SHA[:6], True),
        (SHA[:6], SHA, False),
        (SHA, SHA[:6], False),
        ("release-1", "release-12", False),
        ("release", "RELEASE", False),
        ("f" * 40, SHA, False),
        (SHA[:39] + "0", SHA, False),
        (None, SHA, False),
    ],
)
def test_build_match_follows_the_registry(worker: str | None, target: str, match: bool) -> None:
    assert is_build_sha_mismatch(worker, target, treat_missing_as_mismatch=True) is not match
    nodes = pulse(node(build_sha=worker), node(build_sha=...), target_build=target).nodes
    assert (nodes.reachable, nodes.on_target_build) == (2, int(match))


@pytest.mark.parametrize("bad", ["", " " + SHA, SHA + "\n", "a b", "a\x7f", "a" * 129])
def test_invalid_build_labels(bad: str) -> None:
    with pytest.raises(ValueError):
        is_build_sha_mismatch(bad, SHA)
    assert pulse(node(build_sha=bad), target_build=SHA).nodes.on_target_build == 0
    refused(lambda: pulse(node(build_sha=bad), target_build=bad))


@pytest.mark.parametrize("bad", [7, True, ["x"], {}])
def test_build_sha_of_another_type_does_not_match(bad: object) -> None:
    assert pulse(node(build_sha=bad), target_build=SHA).nodes.on_target_build == 0


@pytest.mark.parametrize("count", [..., *BAD_COUNTS])
def test_available_slots_need_every_reachable_node(count: object) -> None:
    document = pulse(node(), node(free_verify_slots=count))
    assert document.nodes.reachable == 2
    assert document.witness.active_verifies == 2
    assert document.witness.available_slots is None
    # An unreachable node does not hide the slots of the others.
    assert pulse(node(), node(free_verify_slots=count, ok=False)).witness.available_slots == 3
    assert pulse(node(free_verify_slots=0)).witness.available_slots == 0


# Refusals ------------------------------------------------------------------


@pytest.mark.parametrize("second", [{}, {"ok": False}, {"active_verifies": None}])
def test_one_daemon_under_two_names_is_refused(second: dict[str, Any]) -> None:
    refused(lambda: pulse(node(daemon_id=MARK), None, node(daemon_id=MARK, **second)))
    assert pulse(node(daemon_id=MARK), node(daemon_id=MARK + "2")).nodes.reachable == 2
    assert pulse(node(daemon_id=None), node(daemon_id=[MARK]), node()).nodes.reachable == 3


def test_one_broken_worker_does_not_block_the_export() -> None:
    top = node(active_verifies=MAX_COUNT, free_verify_slots=MAX_COUNT)
    witness = pulse(top, top).witness
    assert (witness.active_verifies, witness.available_slots) == (2 * MAX_COUNT, 2 * MAX_COUNT)
    for count in (MAX_COUNT + 1, MAX_SAFE, 2**70):
        document = pulse(node(), node(active_verifies=count))
        assert document.nodes.reachable == 1
        assert document.witness == pulse(node()).witness
        document = pulse(node(), node(free_verify_slots=count))
        assert document.nodes.reachable == 2
        assert document.witness.available_slots is None


@pytest.mark.parametrize("name", ["active_verifies", "available_slots"])
def test_sums_stay_json_safe(tmp_path: Path, name: str) -> None:
    # A sum of capped worker counts would need 2**33 nodes, so this limit is tested on a finished
    # document. Through aggregate_pulse only the caller's own numbers can reach it.
    output = tmp_path / "pulse.json"
    document = pulse(node())
    fits, over = (
        _document_with(document, witness=document.witness.model_copy(update={name: total}))
        for total in (MAX_SAFE, MAX_SAFE + 1)
    )
    export_pulse(fits, output)
    old = output.read_bytes()
    assert str(MAX_SAFE).encode() in old
    assert "JSON-safe" in str(refused(lambda: export_pulse(over, output)))
    assert output.read_bytes() == old
    assert pulse(node(), publisher_seq=MAX_SAFE).publisher_seq == MAX_SAFE
    assert "JSON-safe" in str(refused(lambda: pulse(node(), publisher_seq=MAX_SAFE + 1)))


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"publisher_seq": 0}, "publisher_seq"),
        ({"publisher_seq": True}, "publisher_seq"),
        ({"publisher_seq": MARK}, "publisher_seq"),
        ({"sampled_at": MARK}, "sampled_at"),
        ({"sampled_at": "2026-12-31T08:00:00+00:00"}, "sampled_at"),
        ({"sampled_at": "2026-02-30T08:00:00Z"}, "sampled_at"),
    ],
)
def test_invalid_caller_values_name_only_the_field(options: dict[str, Any], field: str) -> None:
    assert str(refused(lambda: pulse(node(), **options))) == f"pulse refused: invalid {field}"


def _document_with(document: PulseDocument, **changes: Any) -> PulseDocument:
    return document.model_copy(update=changes)


def _refuse_everywhere(tmp_path: Path, **parts: Any) -> list[StaticExportError]:
    """Both the aggregator and the exporter must refuse ``gateway`` or ``run``."""
    output = tmp_path / "pulse.json"
    output.write_bytes(b"old")
    document = _document_with(pulse(node()), **parts)
    errors = [
        refused(lambda: pulse(node(), **parts)),
        refused(lambda: export_pulse(document, output)),
    ]
    assert output.read_bytes() == b"old" and os.listdir(tmp_path) == ["pulse.json"]
    return errors


@pytest.mark.parametrize("field", ["run_id", "problem_id"])
def test_leak_canaries_in_the_run_are_refused(tmp_path: Path, field: str) -> None:
    leaks = 0
    for _, _, canary in _canary_catalog():
        run = PulseRun(run_id="run-1", status="idle").model_copy(update={field: canary})
        errors = _refuse_everywhere(tmp_path, run=run)
        assert all(canary not in str(error) for error in errors)
        # A canary that is a valid identifier is stopped by the leak gate alone.
        if re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", canary):
            leaks += 1
            assert all(isinstance(error, StaticExportLeakError) for error in errors)
            assert all(f"$.run.{field}" in str(error) for error in errors)
    assert leaks > 5


@pytest.mark.parametrize(
    "changes",
    [
        {"status": MARK},
        {"in_flight": MARK},
        {"in_flight": True},
        {"in_flight": 1.0},
        {"in_flight": "1"},
        {"in_flight": -1},
        {"in_flight": 2**53},
        {"p95_wait_ms": 2**53},
        {"p95_wait_ms": float("nan")},
        {"success_rate": 1.5},
        {"queued": {MARK: MARK}},
        {"queued": object()},
        {"queued": b"\xff" + MARK.encode()},
    ],
)
def test_gateway_changed_by_model_copy_is_validated_again(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    _refuse_everywhere(tmp_path, gateway=PulseGateway(status="ok").model_copy(update=changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"generation": True},
        {"generation": 1.0},
        {"verified_attempts": -1},
        {"rejected_attempts": 2**53},
        {"status": MARK},
        {"started_at": MARK},
        {"problem_id": MARK + " "},
        {"run_id": None},
    ],
)
def test_run_changed_by_model_copy_is_validated_again(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    run = PulseRun(run_id="run-1", status="idle").model_copy(update=changes)
    _refuse_everywhere(tmp_path, run=run)


def test_unknown_gateway_fields_are_never_published(tmp_path: Path) -> None:
    class Wider(PulseGateway):
        account: str = MARK

    output = tmp_path / "pulse.json"
    wider = Wider(status="ok")
    refused(lambda: pulse(node(), gateway=wider))
    # Inside a document only the declared fields are read, so the others are left out.
    extra = PulseGateway(status="ok").model_copy(update={MARK: MARK})
    document = pulse(node(), gateway=extra)
    for gateway in (wider, extra):
        export_pulse(_document_with(document, gateway=gateway, node=MARK), output)
        assert output.read_bytes() == canonical_mission_bytes(document)
        assert MARK.encode() not in output.read_bytes()


def test_output_over_the_size_limit_is_refused(tmp_path: Path) -> None:
    # Text fields are short and counts stay below 2**53, so only huge caller integers get there.
    huge = 10**4000
    gateway = PulseGateway(status="ok", budget_errors=huge, in_flight=huge, queued=huge)
    run = PulseRun(run_id="r", status="idle", generation=huge, verified_attempts=huge)
    assert len(json.dumps([huge] * 5)) > MAX_PULSE_BYTES
    _refuse_everywhere(tmp_path, gateway=gateway, run=run)


def test_largest_possible_pulse_is_far_below_the_limit(tmp_path: Path) -> None:
    top = MAX_SAFE
    gateway = PulseGateway(
        status="degraded",
        success_rate=0.12345678901234567,
        p95_wait_ms=top,
        budget_errors=top,
        in_flight=top,
        queued=top,
    )
    run = PulseRun(
        run_id="r" * 128,
        problem_id="p" * 128,
        status="completed",
        generation=top,
        verified_attempts=top,
        rejected_attempts=top,
        started_at="2026-12-31T08:00:00.123456Z",
    )
    document = _document_with(
        pulse(node(), publisher_seq=top, gateway=gateway, run=run),
        nodes=PulseNodes(expected=top, reachable=top, on_target_build=top),
        sandboxes=PulseSandboxes(
            active_exec_slots=top,
            max_active_exec_slots=top,
            logical_sessions=top,
            hibernated_session_slots=top,
            wake_queue_depth=top,
            hibernation_reporting_nodes=top,
        ),
        witness=PulseWitness(active_verifies=top, available_slots=top),
    )
    output = tmp_path / "pulse.json"
    export_pulse(document, output)
    assert output.stat().st_size < MAX_PULSE_BYTES // 8


# Privacy -------------------------------------------------------------------


@pytest.fixture
def real_health(tmp_path: Path) -> Iterator[dict[str, Any]]:
    """The payload of the real handler. The daemon is never started."""
    daemon = wd.ClusterWorkerDaemon(
        port=0, token="t" * 32, pool=FirecrackerSnapshotPool(ramdisk=tmp_path), repo_root=tmp_path
    )
    try:
        yield json.loads(json.dumps(daemon._health()))
    finally:
        daemon.server.server_close()


PUBLISHED_INPUTS = {
    "ok",
    "active_slots",
    "max_slots",
    "active_verifies",
    "free_verify_slots",
    "build_sha",
    "storage_health",
    "hibernation_v1",
}


def test_real_health_payload_is_read(real_health: dict[str, Any]) -> None:
    assert real_health.keys() >= PUBLISHED_INPUTS - {"hibernation_v1"}
    document = pulse(real_health)
    assert document.nodes.reachable == 1
    assert document.sandboxes.max_active_exec_slots == real_health["max_slots"] > 0
    assert document.witness.available_slots == real_health["free_verify_slots"]
    state = real_health["storage_health"]["state"]
    assert document.storage.reporting_nodes == int(state != "unknown")


def test_private_fields_never_reach_bytes_or_errors(
    tmp_path: Path, real_health: dict[str, Any]
) -> None:
    private = real_health.keys() - PUBLISHED_INPUTS
    assert private >= {
        "node",
        "daemon_id",
        "witness_pubkey_hex",
        "host_cpus",
        "tags",
        "snapshots_cached",
        "hardware",
        "host_pressure",
    }
    secrets = [canary for _, _, canary in _canary_catalog()]

    def poisoned(index: int, **changes: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **node(),
            **{key: [f"{MARK}-{index}-{key}", *secrets, {MARK: MARK}] for key in private},
            "daemon_id": f"{MARK}-{index}",
            "build_sha": f"{MARK}-{index}",
            "storage_health": {"state": "ok", "volumes": [{"label": MARK}], MARK: MARK},
            "hibernation_v1": {
                **HIBERNATION,
                "tier_free_bytes": {MARK: 1},
                "pressure_mode": MARK,
                MARK: MARK,
            },
            MARK: MARK,
        }
        return {**payload, **changes}

    fleet = (poisoned(0), poisoned(1, storage_health={"state": MARK}), poisoned(2, ok=MARK))
    document = pulse(*fleet, target_build=SHA)
    output = tmp_path / "pulse.json"
    export_pulse(document, output)
    data = output.read_bytes()
    assert MARK.encode() not in data and MARK not in repr(document)
    assert all(secret.encode() not in data for secret in secrets)
    assert document.nodes.model_dump() == {"expected": 3, "reachable": 2, "on_target_build": 0}
    assert document.storage.reporting_nodes == 1
    # The same two nodes without any private field give the same bytes.
    clean = node(hibernation_v1=HIBERNATION, build_sha=...)
    twin = pulse(clean, {**clean, "storage_health": None}, None, target_build=SHA)
    assert canonical_mission_bytes(twin) == data

    refused(lambda: pulse(*fleet, poisoned(0)))
    refused(lambda: pulse(*fleet, target_build=MARK + " "))
    refused(lambda: pulse(*fleet, sampled_at=MARK))
    refused(lambda: pulse(*fleet, publisher_seq=MAX_SAFE + 1))


# Export --------------------------------------------------------------------


def test_export_writes_canonical_bytes_and_replaces(tmp_path: Path) -> None:
    output = tmp_path / "pulse.json"
    for seq in (1, 2):
        document = pulse(node(), publisher_seq=seq)
        digest = export_pulse(document, output)
        data = output.read_bytes()
        assert data == canonical_mission_bytes(document)
        assert digest == hashlib.sha256(data).hexdigest()
        assert parse_pulse_document(data) == document
        assert os.listdir(tmp_path) == ["pulse.json"]
        output.chmod(0o640)
    assert output.stat().st_mode & 0o777 == 0o640


def test_relative_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    export_pulse(pulse(node()), Path("pulse.json"))
    assert (tmp_path / "pulse.json").is_file()


def _not_written(output: Path) -> None:
    error = refused(lambda: export_pulse(pulse(node()), output))
    assert "not written" in str(error) and str(output.parent) not in str(error)


def test_symlinked_target_is_neither_replaced_nor_followed(tmp_path: Path) -> None:
    real, link = tmp_path / "real.json", tmp_path / "pulse.json"
    real.write_bytes(b"old")
    link.symlink_to(real)
    _not_written(link)
    assert link.is_symlink() and real.read_bytes() == b"old"
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "absent")
    _not_written(dangling)
    assert dangling.is_symlink() and not (tmp_path / "absent").exists()
    assert len(os.listdir(tmp_path)) == 3


def test_symlinked_parents_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "real" / "deep").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "real")
    _not_written(alias / "pulse.json")
    _not_written(alias / "deep" / "pulse.json")
    # Also when the environment names the link as the temporary directory.
    monkeypatch.setenv("TMPDIR", str(alias))
    _not_written(alias / "pulse.json")
    assert os.listdir(tmp_path / "real") == ["deep"]
    assert os.listdir(tmp_path / "real" / "deep") == []


def test_other_unusable_outputs_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "pulse.json"
    folder.mkdir()
    _not_written(folder)
    _not_written(tmp_path / "absent" / "pulse.json")
    _not_written(folder / ".." / "other.json")
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    _not_written(fifo)
    assert sorted(os.listdir(tmp_path)) == ["fifo", "pulse.json"] and not os.listdir(folder)


@pytest.mark.parametrize("step", ["fsync", "replace", "fchmod"])
def test_failed_write_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    output = tmp_path / "pulse.json"
    export_pulse(pulse(node()), output)
    old = output.read_bytes()

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.ENOSPC, MARK, MARK)

    with monkeypatch.context() as patch:
        patch.setattr(bounded_io.os, step, fail)
        error = refused(lambda: export_pulse(pulse(node(), publisher_seq=2), output))
    assert os.strerror(errno.ENOSPC) in str(error)
    assert output.read_bytes() == old and os.listdir(tmp_path) == ["pulse.json"]
