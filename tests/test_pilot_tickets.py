"""Verification tests for the Ticket Swarm v1 pilot manifest (tickets/pilot-v1.json)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest

from swarmlab.cli import main
from swarmlab.contracts.work_ticket import (
    WorkTicket,
    decode_ticket,
    is_frozen_path,
    lint_payloads,
    lint_tickets,
    load_ticket_payloads,
    ticket_json,
)
from swarmlab.sandbox.ticket_checker import request_for_ticket, validate_request

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_MANIFEST = REPO_ROOT / "tickets" / "pilot-v1.json"
EXPECTED_BASE_SHA = "2a2d8aa72067e02fe87c6aadc59e841887969026"
EXPECTED_IDS = tuple(f"T{n:02}" for n in range(1, 11))


def _load_pilot_tickets() -> tuple[WorkTicket, ...]:
    payloads = load_ticket_payloads(PILOT_MANIFEST)
    return tuple(decode_ticket(raw) for _, raw in payloads)


def _paths_overlap(left: str, right: str) -> bool:
    a = left.casefold().rstrip("/") + "/"
    b = right.casefold().rstrip("/") + "/"
    return a.startswith(b) or b.startswith(a)


def test_pilot_manifest_lints_with_zero_errors() -> None:
    payloads = load_ticket_payloads(PILOT_MANIFEST)
    report = lint_payloads(payloads)
    assert report.ok, f"unexpected lint errors: {report.errors}"
    assert report.errors == ()
    assert report.tickets == EXPECTED_IDS

    tickets = tuple(decode_ticket(raw) for _, raw in payloads)
    set_report = lint_tickets(tickets)
    assert set_report.ok
    assert set_report.errors == ()
    assert set_report.tickets == EXPECTED_IDS


def test_pilot_tickets_structure_dependencies_and_disjoint_ownership() -> None:
    tickets = _load_pilot_tickets()
    assert tuple(ticket.id for ticket in tickets) == EXPECTED_IDS

    by_id = {ticket.id: ticket for ticket in tickets}
    assert by_id["T02"].depends_on == ("T01",)
    for ticket_id, ticket in by_id.items():
        assert ticket.base_sha == EXPECTED_BASE_SHA
        if ticket_id != "T02":
            assert ticket.depends_on == ()
        for owned in ticket.owned_files:
            assert not is_frozen_path(owned), f"{ticket_id} owns frozen path {owned!r}"
        # Canonical round-trip check.
        assert decode_ticket(json.loads(ticket_json(ticket))) == ticket

    # T02 shares owned_files with T01 via depends_on; all non-dependent pairs must be disjoint.
    for left, right in combinations(tickets, 2):
        dependent = right.id in left.depends_on or left.id in right.depends_on
        if dependent:
            continue
        overlaps = [
            (a, b) for a in left.owned_files for b in right.owned_files if _paths_overlap(a, b)
        ]
        assert not overlaps, (
            f"non-dependent tickets {left.id} and {right.id} have overlapping owned_files: "
            f"{overlaps}"
        )


def test_pilot_read_first_files_and_mutations_match_current_head() -> None:
    tickets = _load_pilot_tickets()
    for ticket in tickets:
        for rel_path in ticket.read_first:
            target = REPO_ROOT / rel_path
            assert target.is_file(), f"{ticket.id}: read_first file missing: {rel_path!r}"

        for mutation in ticket.proof.mutations:
            target = REPO_ROOT / mutation.path
            assert target.is_file(), f"{ticket.id}: mutation target missing: {mutation.path!r}"
            data = target.read_bytes()
            needle = mutation.old.encode("utf-8")
            first = data.find(needle)
            assert first >= 0, f"{ticket.id}: mutation snippet not found in {mutation.path!r}"
            # Match ticket_checker._mutate uniqueness rule (including overlapping matches).
            second = data.find(needle, first + 1)
            assert second < 0, (
                f"{ticket.id}: mutation snippet occurs more than once in {mutation.path!r}"
            )


def test_pilot_tickets_build_valid_checker_requests() -> None:
    for ticket in _load_pilot_tickets():
        check_target_is_new = any(not (REPO_ROOT / path).exists() for path in ticket.owned_files)
        request = request_for_ticket(ticket, check_target_is_new=check_target_is_new)
        check, proof = validate_request(request)
        assert ("pytest", *check.targets) == ticket.check
        assert proof is not None
        assert ("pytest", *proof.targets) == (ticket.proof.command or ticket.check)


def test_pilot_cli_tickets_lint_in_process(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["tickets", "lint", str(PILOT_MANIFEST)])
    out = capsys.readouterr()
    assert code == 0
    assert out.err == ""
    payload = json.loads(out.out)
    assert payload == {"ok": True, "tickets": list(EXPECTED_IDS), "errors": []}

    code_text = main(["tickets", "lint", str(PILOT_MANIFEST), "--format", "text"])
    out_text = capsys.readouterr()
    assert code_text == 0
    assert out_text.err == ""
    assert out_text.out == "10 tickets, 0 errors\n"


def test_pilot_cli_tickets_lint_subprocess() -> None:
    env = dict(os.environ)
    src_dir = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "swarmlab.cli", "tickets", "lint", str(PILOT_MANIFEST)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    assert payload == {"ok": True, "tickets": list(EXPECTED_IDS), "errors": []}
