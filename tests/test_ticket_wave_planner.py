"""Offline planner against the pilot, the scheduler and hostile input boundaries."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster.ticket_store import Entry, State, candidates
from swarmlab.cluster.ticket_wave_planner import Plan, plan_ticket_wave, write_plan
from swarmlab.contracts.work_ticket import decode_ticket, load_ticket_payloads

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "tickets/pilot-v1.json"


def _ticket(
    name: str, path: str = "", deps: tuple[str, ...] = (), usd: float = 1
) -> dict[str, Any]:
    return dict(
        id=name,
        kind="refactor",
        goal="private note\x1b[3m",
        why="internal",
        base_sha="a" * 40,
        owned_files=[path or f"lib/{name}.py"],
        read_first=[],
        depends_on=list(deps),
        check=["pytest", "tests/test_behavior.py"],
        proof={"rule": "behavior_unchanged", "command": ["pytest", "tests/test_behavior.py"]},
        risk="normal",
        budget=dict(usd=usd, tokens=123, turns=10, attempts=3, wall_seconds=48),
        stop_when={"success": "done", "report": ["blocked"]},
    )


def _save(root: Path, *items: dict[str, Any]) -> Path:
    path = root / "tickets.json"
    path.write_text(json.dumps({"tickets": items}))
    return path


def _verify_claims(path: Path, plan: Plan) -> None:
    entries = {
        t.id: Entry(t, State.READY, 0, 0, 0, "", 0, False, "")
        for _, payload in load_ticket_payloads(path)
        for t in [decode_ticket(payload)]
    }
    for wave in plan.waves:
        assert 0 < len(wave.tickets) <= plan.max_wave_size
        for name in wave.tickets:
            entry = entries[name]
            assert entry in candidates(list(entries.values()), cap=8)
            entries[name] = replace(entry, state=State.LEASED, locked=True)
        for name in wave.tickets:
            entries[name] = replace(entries[name], state=State.MERGED, locked=False)
    assert all(e.state == State.MERGED for e in entries.values())


def test_real_pilot_and_reports(tmp_path: Path) -> None:
    plan = plan_ticket_wave(PILOT)
    _verify_claims(PILOT, plan)
    assert plan.ownership_moves == (("T01", "T02"),)
    assert plan.waves[0].usd == "20.0"
    assert set(plan.checks.values()) == {"not checked"}
    write_plan(plan, tmp_path)
    md = (tmp_path / "plan.md").read_text()
    assert "`T02` after `T01`" in md
    for text in (md, (tmp_path / "plan.json").read_text()):
        for term in (
            "Advice only",
            "not admission",
            "base check",
            "MERGED",
            "max_agents",
            "current main",
            "whole tickets",
            "not checked",
        ):
            assert term in text
        assert "TaskBoard" not in text
    with pytest.raises(ValueError):
        write_plan(plan, tmp_path)


def test_dag_conflicts_and_stable_order(tmp_path: Path) -> None:
    rows = [
        _ticket("Z", "LIB/x"),
        _ticket("A", "lib/X/y", ("Z",)),
        _ticket("B", "lib/X/Y"),
        _ticket("C", deps=("B", "Z")),
        _ticket("D", deps=("C", "A")),
    ]
    path = _save(tmp_path, *rows)
    plan = plan_ticket_wave(path, max_wave_size=2)
    assert [w.tickets for w in plan.waves] == [("B",), ("Z",), ("A", "C"), ("D",)]
    assert plan.ownership_moves == (("B", "Z"), ("B", "A"), ("Z", "A"))
    _verify_claims(path, plan)
    assert plan_ticket_wave(_save(tmp_path, *reversed(rows)), max_wave_size=2) == plan


@pytest.mark.parametrize("count", [20, 60])
def test_scale(tmp_path: Path, count: int) -> None:
    path = _save(
        tmp_path,
        *[_ticket(f"R{i:02}", deps=(f"R{i - 10:02}",) if i >= 10 else ()) for i in range(count)],
    )
    plan = plan_ticket_wave(path, max_wave_size=7)
    assert len(plan.waves[0].tickets) == 7
    _verify_claims(path, plan)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_ticket("A", deps=("B",))],
        [_ticket("A", deps=("A",))],
        [_ticket("A", deps=("B",)), _ticket("B", deps=("A",))],
        [_ticket("A"), _ticket("a")],
        [_ticket("A"), dict(_ticket("B"), base_sha="b" * 40)],
        [_ticket("A", "PROJECT/Conftest.py")],
        [_ticket("A", "Problems/example")],
        [_ticket("A", "lib/../x")],
        [dict(_ticket("A"), check=["sh"])],
        [dict(_ticket("A"), proof={})],
        [_ticket("x`\x1b[0m")],
        [_ticket("sk-" + "x" * 32)],
        [_ticket(f"A{i}") for i in range(61)],
    ],
)
def test_refuse_invalid_sets(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        plan_ticket_wave(_save(tmp_path, *rows))


def test_exact_usd_and_spill(tmp_path: Path) -> None:
    path = _save(tmp_path, _ticket("A", usd=0.1), _ticket("B", usd=0.2), _ticket("C", usd=0.01))
    with localcontext() as ctx:
        ctx.prec = 1
        plan = plan_ticket_wave(path, max_wave_usd="0.30", max_ticket_usd="0.20")
    assert [w.tickets for w in plan.waves] == [("A", "B"), ("C",)]
    assert Decimal(plan.waves[0].usd) == Decimal("0.3")
    assert plan_ticket_wave(path, max_wave_usd="0.299999999999999999").waves[0].tickets == (
        "A",
        "C",
    )
    for cap in ("0.199999999999999999", "NaN", "1e999", "-1", "0", "0x10", "Inf", "1" * 5000):
        with pytest.raises(ValueError):
            plan_ticket_wave(path, max_ticket_usd=cap)
        with pytest.raises(ValueError):
            plan_ticket_wave(path, max_wave_usd=cap)
    for size in (0, 9, -1, True):
        with pytest.raises(ValueError):
            plan_ticket_wave(path, max_wave_size=size)


@pytest.mark.parametrize(
    "pattern",
    [
        "LiB/",
        "lib/?ub/*.PY",
        "LIB/**/t*.py",
        "lib/sub/**/test.py",
        "lib/sub/test.py/*",
        "lib/*/test.py/child",
        "lib/**",
        "**",
        "",
        "/lib",
        "a/../lib",
        "..",
        "x..y",
        "./lib",
        "x//y",
        "lib//",
        "x[ab]",
        "x**y",
        "***",
        "C:/lib",
        r"lib\sub",
        "x/.git",
        "~user",
        "\x1b",
    ],
)
def test_frozen_refusals(tmp_path: Path, pattern: str) -> None:
    listing = tmp_path / "frozen.json"
    listing.write_text(json.dumps([pattern]))
    with pytest.raises(ValueError):
        plan_ticket_wave(_save(tmp_path, _ticket("A", "Lib/Sub/Test.py")), frozen_paths=listing)


def test_external_shapes_and_nonmatches(tmp_path: Path) -> None:
    path = _save(tmp_path, _ticket("A", "lib/sub/test.py"))
    listing = tmp_path / "paths"
    listing.write_text("lib2/\nLIB/*/other.py\nother/**\n")
    plan_ticket_wave(path, frozen_paths=listing)
    listing.write_text("[]")
    plan = plan_ticket_wave(
        path, open_pr_files=listing, active_lane_files=listing, frozen_paths=listing
    )
    assert set(plan.checks.values()) == {"checked"}
    for text in (
        "  ",
        "LIB/sub/\n",
        '{"123":["lib/SUB/test.py/child"]}',
        '["lib/sub/test.PY"]',
        "other/../lib",
        "[3]",
        '{"pr":[],"pr":[]}',
        '["lib/*"]',
    ):
        listing.write_text(text)
        with pytest.raises(ValueError):
            plan_ticket_wave(path, open_pr_files=listing)
        with pytest.raises(ValueError):
            plan_ticket_wave(path, active_lane_files=listing)


@pytest.mark.parametrize(
    "token",
    [
        "NaN",
        "Infinity",
        "1e999",
        "1e-999",
        "1e" + "9" * 100,
        "9" * 5000,
        "1.0000000000000000001",
        '1, "usd": 1',
        "[" * 1200 + "0" + "]" * 1200,
    ],
)
def test_bad_numbers_duplicates_and_depth(tmp_path: Path, token: str) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(_ticket("A")).replace('"usd": 1', f'"usd": {token}'))
    with pytest.raises(ValueError):
        plan_ticket_wave(path)
    path.write_text(f"[{token}]")
    with pytest.raises(ValueError):
        plan_ticket_wave(PILOT, active_lane_files=path)


def _cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, ROOT / "scripts/plan_ticket_wave.py", *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def test_cli_help_outside_worktree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir("/")
    result = _cli("--help")
    assert result.returncode == 0, result.stderr
    assert "--output-dir" in result.stdout


def test_cli_and_safe_errors(tmp_path: Path) -> None:
    path = _save(tmp_path, _ticket("abc_def"))
    result = _cli(path, "--output-dir", tmp_path, "--max-wave-size", "1")
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "plan.json").read_text())["max_wave_size"] == 1
    for file in ("plan.md", "plan.json"):
        text = (tmp_path / file).read_text()
        assert "abc_def" in text and "private note" not in text and "\x1b" not in text
    (tmp_path / "plan.json").unlink()
    result = _cli(path, "--output-dir", tmp_path)
    assert result.returncode == 1 and "new empty directory" in result.stderr
    (tmp_path / "plan.md").unlink()
    for arg in ("--private\x1b", "--max-ticket-usd=0.5"):
        result = _cli(path, "--output-dir", tmp_path, arg)
        assert result.returncode and "private" not in result.stderr and "\x1b" not in result.stderr
    path.write_text("[" * 2000)
    result = _cli(path, "--output-dir", tmp_path)
    assert result.returncode == 1 and "Traceback" not in result.stderr


def test_safe_input_and_output(tmp_path: Path) -> None:
    sub = tmp_path / "real"
    sub.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(sub)
    path = _save(sub, _ticket("A"))
    link = tmp_path / "link"
    link.symlink_to(path)
    large = tmp_path / "large"
    large.write_bytes(path.read_bytes() + b" " * (1 << 20))
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    result = _cli(fifo, "--output-dir", sub)
    assert result.returncode == 1 and "Traceback" not in result.stderr
    for bad in (link, alias / path.name, large, sub):
        with pytest.raises(ValueError):
            plan_ticket_wave(bad)
    plan = plan_ticket_wave(path)
    with pytest.raises(ValueError):
        write_plan(plan, alias)
    target = sub / "plan.md"
    target.symlink_to(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_plan(plan, sub)
    assert not (sub / "plan.json").exists() and path.read_bytes() == before
    target.unlink()
    os.mkfifo(target)
    with pytest.raises(ValueError):
        write_plan(plan, sub)


def test_late_collision_does_not_clobber(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.link

    def collide(src: str, dst: str, **kwargs: Any) -> None:
        (tmp_path / dst).write_text("winner")
        real(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", collide)
    with pytest.raises(FileExistsError):
        write_plan(plan_ticket_wave(PILOT), tmp_path)
    assert (tmp_path / "plan.json").read_text() == "winner"
    assert len(list(tmp_path.iterdir())) == 1


def test_disjoint_dependency_chain(tmp_path: Path) -> None:
    path = _save(tmp_path, _ticket("A"), _ticket("B", deps=("A",)), _ticket("C", deps=("B",)))
    plan = plan_ticket_wave(path)
    assert [w.tickets for w in plan.waves] == [("A",), ("B",), ("C",)]
    _verify_claims(path, plan)


@pytest.mark.parametrize(
    ("pattern", "owned", "blocked"),
    [
        ("lib/**/x.py", "lib/x.py", True),
        ("lib/**/x.py", "lib/a/b/X.py", True),
        ("lib/**/x.py", "lib/a/b/y.py", False),
        ("**/fixture.py", "lib/a/fixture.py", True),
        ("**/fixture.py", "lib/a/other.py", False),
        ("lib/**/x.py", "lib/a", True),
        ("lib/**/x.py", "lib/.hidden.py", True),
        ("lib/**/x.py", "lib/v1.2", True),
        ("lib/**/x.py", "lib/foo.d", False),
        ("lib/a.py/**/x", "lib/a.py", True),
        ("lib/**/x.py/child", "lib/a/x.py", True),
        ("lib/**/x/y.py", "lib/x", True),
        ("**/secrets/**", "lib/secrets/file.py", True),
        ("lib/*/golden.json", "lib/a.py", False),
        ("lib/????/golden.json", "lib/a.py", False),
        ("lib/test_*/golden.json", "lib/test_a.py", False),
        ("lib/**/*/x.py", "lib/a/b.py", False),
        ("lib/*/golden.json", "lib/a", True),
        ("lib/*", "lib/a.py", True),
        ("lib/*/**", "lib/a.py", True),
        ("lib/*.d/x", "lib/foo.d", True),
    ],
)
def test_recursive_patterns(tmp_path: Path, pattern: str, owned: str, blocked: bool) -> None:
    listing = tmp_path / "frozen"
    listing.write_text(pattern)
    path = _save(tmp_path, dict(_ticket("A", owned), risk="sensitive"))
    if blocked:
        with pytest.raises(ValueError, match="frozen pattern overlap: A"):
            plan_ticket_wave(path, frozen_paths=listing)
    else:
        plan_ticket_wave(path, frozen_paths=listing)


def test_pilot_common_freezes_and_reserves(tmp_path: Path) -> None:
    listing = tmp_path / "frozen"
    listing.write_text(
        "**/conftest.py\n**/*.lock\nsrc/**/config.py\n**/secrets/**\ntests/**/fixtures/*.json"
        "\ntests/*/golden.json\ntests/*/conftest.py\n**/*/config.py"
    )
    plan = plan_ticket_wave(PILOT, frozen_paths=listing)
    write_plan(plan, tmp_path)
    assert json.loads((tmp_path / "plan.json").read_text())["total_reserved_usd"] == "40.0"
    md = (tmp_path / "plan.md").read_text()
    assert (
        "Total reserved: 40.0 USD" in md and "not a ceiling on spend" in md and "MAX_AGENTS" in md
    )


def test_diagnostics(tmp_path: Path) -> None:
    path = _save(tmp_path, _ticket("A"), _ticket("B", deps=("missing",)))
    with pytest.raises(ValueError, match="ticket lint: B: missing_dependency"):
        plan_ticket_wave(path)
    with pytest.raises(ValueError, match="differ from A: B"):
        plan_ticket_wave(_save(tmp_path, _ticket("A"), dict(_ticket("B"), base_sha="b" * 40)))
    path = _save(tmp_path, _ticket("A"), _ticket("B", usd=2))
    with pytest.raises(ValueError, match="exceeds budget: B"):
        plan_ticket_wave(path, max_ticket_usd="1")
    listing = tmp_path / "files"
    listing.write_text("lib/b.py")
    with pytest.raises(ValueError, match="B: open_pr_overlap"):
        plan_ticket_wave(path, open_pr_files=listing)
    with pytest.raises(ValueError, match="active lane overlap: B"):
        plan_ticket_wave(path, active_lane_files=listing)
    with pytest.raises(ValueError, match="JSON only"):
        plan_ticket_wave(ROOT / "tests/fixtures/work_tickets/swarmlab-v1.yaml")


def test_unsafe_ids_and_sizes_use_positions(tmp_path: Path) -> None:
    secret = "sk-" + "x" * 32
    for ticket, reason in [
        (_ticket(secret), "looks like a secret"),
        (_ticket("private`"), "invalid ticket schema"),
        (dict(_ticket("A"), owned_files=["a"] * 33), "owned_files exceeds 32"),
        (dict(_ticket("A"), read_first=["a"] * 65), "read_first exceeds 64"),
        (dict(_ticket("A"), depends_on=["Z"] * 61), "depends_on exceeds 60"),
        (dict(_ticket("A"), check=["a"] * 129), "check exceeds 128"),
        (
            dict(_ticket("A"), proof={"rule": "behavior_unchanged", "command": ["a"] * 129}),
            "proof.command exceeds 128",
        ),
        (
            dict(
                _ticket("A"),
                proof={
                    "rule": "catches_mutations",
                    "mutations": [{"path": "x", "old": "x", "new": "y"}] * 65,
                },
            ),
            "proof.mutations exceeds 64",
        ),
    ]:
        with pytest.raises(ValueError) as caught:
            plan_ticket_wave(_save(tmp_path, _ticket("Z"), ticket))
        message = str(caught.value)
        assert reason in message and "position 1" in message
        assert secret not in message and "private" not in message


def test_listing_bounds(tmp_path: Path) -> None:
    listing = tmp_path / "listing"
    for contents, reason in [
        ("x" * 513, "invalid frozen pattern"),
        ("x\n" * 129, "too many frozen patterns"),
        ("x\n" * 2049, "invalid listing"),
    ]:
        listing.write_text(contents)
        with pytest.raises(ValueError, match=reason):
            plan_ticket_wave(PILOT, frozen_paths=listing)
    listing.write_text(("x" * 450 + "\n") * 2048)
    path = _save(tmp_path, *[_ticket(str(i)) for i in range(60)])
    with pytest.raises(ValueError, match="external comparison limit"):
        plan_ticket_wave(path, open_pr_files=listing)
    with pytest.raises(ValueError, match="external comparison limit"):
        plan_ticket_wave(path, active_lane_files=listing)
    with pytest.raises(ValueError, match="parent traversal"):
        plan_ticket_wave(tmp_path / ".." / tmp_path.name / path.name)


def test_every_pattern_and_owned_file_is_checked(tmp_path: Path) -> None:
    listing = tmp_path / "frozen"
    listing.write_text("other/x.py\nlib/b2.py")
    path = _save(tmp_path, _ticket("A"), dict(_ticket("B"), owned_files=["lib/b1.py", "lib/b2.py"]))
    with pytest.raises(ValueError, match=r"frozen pattern overlap: B$"):
        plan_ticket_wave(path, frozen_paths=listing)


def test_grouped_diagnostics_and_both_lock_lists(tmp_path: Path) -> None:
    path = _save(tmp_path, _ticket("A", deps=("missing",)), _ticket("B"), _ticket("C"))
    prs, lanes = tmp_path / "prs", tmp_path / "lanes"
    prs.write_text("lib/a.py\nlib/b.py")
    lanes.write_text("lib/b.py\nlib/c.py")
    with pytest.raises(ValueError) as caught:
        plan_ticket_wave(path, open_pr_files=prs, active_lane_files=lanes)
    assert str(caught.value) == (
        "ticket lint: A: missing_dependency, open_pr_overlap; B: open_pr_overlap; "
        "active lane overlap: B, C"
    )
