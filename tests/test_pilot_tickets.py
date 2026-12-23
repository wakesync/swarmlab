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
    MAX_TICKET_ATTEMPTS,
    MAX_TICKET_USD,
    MIN_SPEEDUP_PERCENT,
    TicketKind,
    WorkTicket,
    decode_ticket,
    is_frozen_name,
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
# Tickets whose pytest check file is newly created relative to EXPECTED_BASE_SHA.
NEW_CHECK_TARGET_IDS = frozenset({"T03", "T04", "T05", "T06", "T07", "T10"})


def _load_pilot_tickets() -> tuple[WorkTicket, ...]:
    payloads = load_ticket_payloads(PILOT_MANIFEST)
    return tuple(decode_ticket(raw) for _, raw in payloads)


def _paths_overlap(left: str, right: str) -> bool:
    a = left.casefold().rstrip("/") + "/"
    b = right.casefold().rstrip("/") + "/"
    return a.startswith(b) or b.startswith(a)


def _git_commit_available(sha: str) -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        timeout=10,
    )
    return proc.returncode == 0


def _git_show_blob(sha: str, rel_path: str) -> bytes | None:
    proc = subprocess.run(
        ["git", "show", f"{sha}:{rel_path}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        timeout=10,
    )
    return proc.stdout if proc.returncode == 0 else None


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


def test_pilot_tickets_structure_dependencies_budgets_and_disjoint_ownership() -> None:
    tickets = _load_pilot_tickets()
    assert tuple(ticket.id for ticket in tickets) == EXPECTED_IDS

    by_id = {ticket.id: ticket for ticket in tickets}
    assert by_id["T02"].depends_on == ("T01",)
    for ticket_id, ticket in by_id.items():
        assert ticket.base_sha == EXPECTED_BASE_SHA
        if ticket_id != "T02":
            assert ticket.depends_on == ()
        assert 1 <= ticket.budget.attempts <= MAX_TICKET_ATTEMPTS
        assert 0.0 < ticket.budget.usd <= MAX_TICKET_USD
        assert ticket.budget.wall_seconds >= 480
        if ticket.kind is TicketKind.TEST_SPEED:
            assert ticket.proof.min_speedup_percent >= MIN_SPEEDUP_PERCENT
            assert ticket.budget.wall_seconds >= 900
        for owned in ticket.owned_files:
            assert not is_frozen_path(owned), f"{ticket_id} owns frozen path {owned!r}"
            assert not is_frozen_name(owned), f"{ticket_id} owns frozen name {owned!r}"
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


def test_pilot_pinned_base_tree_matches_when_available() -> None:
    """Verify read_first paths, new targets, and mutations against pinned base_sha blobs.

    Reads git object blobs at ``EXPECTED_BASE_SHA`` rather than the live working tree so
    subsequent commits on ``main`` (including landing T01-T10) never break CI. On shallow
    clones where ``EXPECTED_BASE_SHA`` is not fetched locally, this check is a clean no-op.
    """
    if not _git_commit_available(EXPECTED_BASE_SHA):
        return

    for ticket in _load_pilot_tickets():
        for rel_path in ticket.read_first:
            blob = _git_show_blob(ticket.base_sha, rel_path)
            assert blob is not None, (
                f"{ticket.id}: read_first file missing at {ticket.base_sha}: {rel_path!r}"
            )

        if ticket.id in NEW_CHECK_TARGET_IDS:
            check_file = ticket.check[1].partition("::")[0]
            assert _git_show_blob(ticket.base_sha, check_file) is None, (
                f"{ticket.id}: new check target already exists at {ticket.base_sha}: {check_file!r}"
            )

        for mutation in ticket.proof.mutations:
            data = _git_show_blob(ticket.base_sha, mutation.path)
            assert data is not None, (
                f"{ticket.id}: mutation target missing at {ticket.base_sha}: {mutation.path!r}"
            )
            needle = mutation.old.encode("utf-8")
            first = data.find(needle)
            assert first >= 0, (
                f"{ticket.id}: mutation snippet not found in {mutation.path!r} at {ticket.base_sha}"
            )
            # Match ticket_checker._mutate uniqueness rule (including overlapping matches).
            second = data.find(needle, first + 1)
            assert second < 0, (
                f"{ticket.id}: mutation snippet occurs more than once in {mutation.path!r} "
                f"at {ticket.base_sha}"
            )


def test_pilot_pinned_base_tree_check_is_noop_on_shallow_clone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unavailable(_sha: str) -> bool:
        return False

    monkeypatch.setattr(sys.modules[__name__], "_git_commit_available", _unavailable)
    test_pilot_pinned_base_tree_matches_when_available()


def test_pilot_tickets_build_valid_checker_requests() -> None:
    for ticket in _load_pilot_tickets():
        check_target_is_new = ticket.id in NEW_CHECK_TARGET_IDS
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
