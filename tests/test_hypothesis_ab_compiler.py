"""Synthetic cards and catalog, real controlled_ab checks and SRPS audit shape."""

import hashlib
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from swarmlab.rsi import hypothesis_ab_compiler as compiler
from swarmlab.rsi.controlled_ab import Design, Event, Pack, digest, run

type Row = dict[str, Any]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compile_hypothesis_ab.py"


def _card(
    problems: tuple[str, ...] = ("hill",), seeds: tuple[int, ...] = (2, 5, 9), budget: float = 1.0
) -> Row:
    shared: Row = dict(
        target_problems=list(problems),
        episodes_per_arm=len(seeds) * len(problems),
        seeds=list(seeds),
        budget_cap_usd=budget,
    )
    arm = dict(**shared, model_tier="small", tool_set=["search"], max_turns=3)
    return dict(
        **shared,
        hypothesis_id="h1",
        topic="Coordination costs",
        source_ids=["s"],
        independent_variable="board_mode",
        control_arm=dict(**arm, board_mode="solo"),
        treatment_arm=dict(**arm, board_mode="shared"),
        primary_metric="aupc_cost_usd",
        direction="maximize",
        expected_min_effect=0.25,
    )


def _entry(name: str = "hill") -> Row:
    p = Pack(problem=name, witness="v1", content_sha256=digest(name))
    return dict(
        problem_pack=p.model_dump(),
        split="train",
        never_train=False,
        baseline=0,
        max_tokens=2**53 + 1,
        max_wall_seconds=10,
        max_witness_calls=2,
    )


def _audit() -> Row:
    return dict(
        source_id="s",
        phantom_citations_found=0,
        stat_inconsistency_flags=[],
        ablation_present=True,
        replication_status="unverified",
        slop_verdict="pass",
    )


def _write(path: Path, data: object) -> Path:
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    path.chmod(0o644)
    return path


def _pin(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan(
    root: Path, card: object, *, catalog: object | None = None, audit: object | None = None
) -> Row:
    c = _write(root / "card", card)
    p = _write(root / "catalog", [_entry()] if catalog is None else catalog)
    a = _write(root / "audit", [_audit()] if audit is None else audit)
    return compiler.compile_plan(c, catalog=p, catalog_sha256=_pin(p), audit=a)


def test_real_harness_order_and_budget(tmp_path: Path) -> None:
    seeds = (-(2**63), 2**53 + 1, 2**63 - 1)
    card = _card(("hill", "plain"), seeds)
    catalog = [_entry(), _entry("plain")]
    plan = _plan(tmp_path, card, catalog=catalog)
    assert plan == _plan(tmp_path, card, catalog=catalog)
    assert plan.pop("plan_sha256") == digest(plan)
    assert plan["verdict"] == "COMPILED" and plan["order_balance"] == "balanced"
    blocks = plan["blocks"]
    assert [b["order"] for b in blocks] == ["AB", "BA"] * 3
    assert [b["micro_usd_per_arm"] for b in blocks] == [83334] * 2 + [83333] * 4
    calls: list[tuple[str, int, str]] = []
    total = Decimal(0)

    def observe(d: Design, seed: int, arm: str) -> list[Event]:
        nonlocal total
        total += Decimal(str(d.max_cost_usd))
        calls.append((d.problem_pack.problem, seed, arm))
        return [
            Event(
                seed=seed,
                arm=arm,
                pack_lock_sha256=d.pack_lock_sha256,
                step=0,
                cost_usd=d.max_cost_usd,
                tokens=0,
                witness_calls=0,
                wall_seconds=0,
                verified_score=None,
                verified=False,
                receipt_id=arm,
                failure="budget_exhausted",
            )
        ]

    for b in blocks:
        d = Design.model_validate_json(json.dumps(b["design"]))
        d.check()
        assert d.max_tokens == 2**53 + 1 and d.max_wall_seconds == 10 and d.max_witness_calls == 2
        assert Decimal(str(d.max_cost_usd)) * compiler.UNIT == b["micro_usd_per_arm"]
        run(d, observe)
    assert total == 1
    assert calls == [
        (p, s, a)
        for i, (p, s) in enumerate((p, s) for p in ("hill", "plain") for s in seeds)
        for a in ("BA" if i % 2 else "AB")
    ]


@pytest.mark.parametrize("var", ["board_mode", "niche_strategy", "turn0_brief", "routing_policy"])
def test_one_intervention(tmp_path: Path, var: str) -> None:
    card = _card(budget=0.000006)
    card["independent_variable"] = var
    for name in ("treatment_arm", "control_arm"):
        arm = card[name]
        arm[var] = arm.pop("board_mode")
    plan = _plan(tmp_path, card, audit=[dict(_audit(), slop_verdict="warn")])
    assert plan["verdict"] == "COMPILED" and plan["order_balance"] == "one extra AB"
    assert plan["card"] == card
    assert all(b["micro_usd_per_arm"] == 1 for b in plan["blocks"])


@pytest.mark.parametrize("key", list(_card()))
def test_all_required(tmp_path: Path, key: str) -> None:
    card = _card()
    del card[key]
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("tool_set", []),
        ("max_turns", 4),
        ("model_tier", "large"),
        ("budget_cap_usd", 2),
        ("seeds", [2, 9, 5]),
        ("episodes_per_arm", 2),
        ("target_problems", ["plain"]),
        ("board_mode", "solo"),
        ("board_mode", None),
        ("new_sampler", True),
        ("routing_policy", "fast"),
    ],
)
def test_confounders(tmp_path: Path, key: str, bad: object) -> None:
    card = _card()
    card["treatment_arm"][key] = bad
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"


def test_hidden_fields_and_shared_settings(tmp_path: Path) -> None:
    card = _card()
    card["control_arm"]["temperature"] = 1
    card["treatment_arm"]["temperature"] = True
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"
    card = _card()
    for arm in ("control_arm", "treatment_arm"):
        card[arm]["routing_policy"] = "fair"
    assert _plan(tmp_path, card)["verdict"] == "COMPILED"
    card["control_arm"]["routing_policy"] = "biased"
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"
    card["independent_variable"] = "model_tier"
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "card",
    [
        dict(_card(), topic=" "),
        dict(_card(), source_ids=[]),
        dict(_card(), source_ids=["s", "s"]),
        dict(_card(), direction="up"),
        dict(_card(), expected_min_effect=0),
        dict(_card(), expected_min_effect=True),
        dict(_card(), episodes_per_arm=2),
        _card(seeds=(1, 1)),
        _card(seeds=(2**63,)),
        _card(seeds=()),
        _card(("hill", "hill")),
        _card(budget=0.000004),
        _card(budget=0.000007),
        _card(budget=0.0000061),
        _card(budget=0),
        _card(budget=1e14),
        _card(budget=2**53 + 1),
    ],
)
def test_invalid_card(tmp_path: Path, card: Row) -> None:
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "change",
    [
        dict(split="held_out"),
        dict(split="never_train"),
        dict(never_train=True),
        dict(never_train=0),
        dict(split="unknown"),
        dict(max_tokens=True),
        dict(max_wall_seconds=0),
        dict(max_witness_calls=2**63),
        dict(baseline=-1),
        dict(baseline=2**53 + 1),
    ],
)
def test_catalog(tmp_path: Path, change: Row) -> None:
    plan = _plan(tmp_path, _card(("absent", "hill")), catalog=[dict(_entry(), **change)], audit=[])
    assert plan["verdict"] == "REFUSED" and not plan["blocks"]


@pytest.mark.parametrize(
    "change",
    [
        dict(slop_verdict="reject"),
        dict(slop_verdict="GRADE_C_SLOP"),
        dict(grade="GRADE_C_SLOP"),
        dict(phantom_citations_found=1),
        dict(phantom_citations_found=False),
        dict(ablation_present=1),
        dict(stat_inconsistency_flags=["stat"]),
        dict(replication_status="failed_replication"),
        dict(replication_status="unknown"),
    ],
)
def test_audit(tmp_path: Path, change: Row) -> None:
    card = dict(_card(), source_ids=["missing", "s"])
    plan = _plan(tmp_path, card, catalog=[], audit=[dict(_audit(), **change)])
    assert plan["verdict"] == "REFUSED" and not plan["blocks"]


def test_absence_and_precedence(tmp_path: Path) -> None:
    c = _write(tmp_path / "c", _card())
    p = _write(tmp_path / "p", [_entry()])
    a = _write(tmp_path / "a", [_audit()])
    assert compiler.compile_plan(c, catalog=p, audit=a)["verdict"] == "INCOMPLETE"
    assert compiler.compile_plan(c, catalog=p, catalog_sha256=_pin(p))["verdict"] == "INCOMPLETE"
    assert compiler.compile_plan(c, catalog=p, catalog_sha256="a" * 64)["verdict"] == "REFUSED"
    assert compiler.compile_plan(c, catalog_sha256="")["verdict"] == "REFUSED"
    assert compiler.compile_plan(c, catalog=tmp_path / "absent", audit=a)["verdict"] == "INCOMPLETE"
    _write(a, [dict(_audit(), slop_verdict="reject")])
    assert compiler.compile_plan(c, catalog=tmp_path / "absent", audit=a)["verdict"] == "REFUSED"
    assert _plan(tmp_path, _card(), catalog=[])["verdict"] == "INCOMPLETE"
    assert _plan(tmp_path, _card(), audit=[])["verdict"] == "INCOMPLETE"
    assert _plan(tmp_path, _card(), audit=[_audit(), _audit()])["verdict"] == "REFUSED"
    assert _plan(tmp_path, _card(), catalog=[_entry(), _entry()])["verdict"] == "REFUSED"
    assert (
        _plan(
            tmp_path,
            _card(),
            audit=[_audit(), dict(_audit(), source_id="other", slop_verdict="reject")],
        )["verdict"]
        == "COMPILED"
    )


@pytest.mark.parametrize(
    "bad",
    [
        b"NaN",
        b"Infinity",
        b"1e999",
        b"1e-999",
        b"1.500000000000000001",
        b"1000000000000000100.0",
        b"true",
        b"null",
        b'0.25,"expected_min_effect":0.25',
    ],
)
def test_strict_numbers(tmp_path: Path, bad: bytes) -> None:
    raw = json.dumps(_card()).encode().replace(b"0.25", bad)
    assert _plan(tmp_path, raw)["verdict"] == "REFUSED"


def test_limits(tmp_path: Path) -> None:
    raw = json.dumps(_card()).encode().ljust(compiler.LIMIT)
    assert _plan(tmp_path, raw)["verdict"] == "COMPILED"
    for bad in (raw + b" ", b"[" * 2000 + b"]" * 2000, b"\xff", b"null", b"[" * 10 + b"]" * 10):
        assert _plan(tmp_path, bad)["verdict"] == "REFUSED"
    for n, verdict in [(compiler.MAX_BLOCKS, "COMPILED"), (compiler.MAX_BLOCKS + 1, "REFUSED")]:
        assert _plan(tmp_path, _card(seeds=tuple(range(n))))["verdict"] == verdict


def test_unsafe_paths(tmp_path: Path) -> None:
    c = _write(tmp_path / "c", _card())
    link = tmp_path / "link"
    link.symlink_to(c)
    parent = tmp_path / "alias"
    parent.symlink_to(tmp_path)
    pipe = tmp_path / "fifo"
    os.mkfifo(pipe)
    for path in (link, parent / "c", tmp_path / ".." / "c", tmp_path, pipe):
        assert compiler.compile_plan(path)["verdict"] == "REFUSED"
    plan = compiler.compile_plan(c)
    for path in (link, parent / "out", tmp_path / ".." / "out", tmp_path, pipe):
        with pytest.raises((OSError, ValueError)):
            compiler.publish(path, plan)
    assert link.is_symlink() and pipe.is_fifo()


def test_atomic_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    place = compiler.atomic_place_new

    def race(stage: Path, target: Path) -> None:
        assert not out.exists() and stage.stat().st_mode & 0o777 == 0o700
        assert sorted(p.name for p in stage.iterdir()) == ["PLAN.md", "ab_plan.json"]
        out.mkdir()
        place(stage, target)

    monkeypatch.setattr(compiler, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        compiler.publish(out, _plan(tmp_path, _card()))
    assert out.is_dir() and not list(out.iterdir())


def _cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=15,
        env={**os.environ, "PYTHONPATH": ""},
    )


def test_cli(tmp_path: Path) -> None:
    help_text = _cli("--help")
    assert help_text.returncode == 0 and "unsigned" in help_text.stdout
    bad = _cli("--bad\x1b[2J")
    assert bad.returncode == 4 and "bad" not in bad.stderr and "\x1b" not in bad.stderr
    card = _write(tmp_path / "card", dict(_card(), topic="<h1>unsafe</h1>"))
    catalog = _write(tmp_path / "catalog", [_entry()])
    audit = _write(tmp_path / "audit", [_audit()])
    args = (
        "--card",
        card,
        "--catalog",
        catalog,
        "--catalog-sha256",
        _pin(catalog),
        "--audit",
        audit,
        "--out-dir",
    )
    out = tmp_path / "plan"
    result = _cli(*args, out)
    assert result.returncode == 0 and result.stdout == "COMPILED\n" and not result.stderr
    plan = json.loads((out / "ab_plan.json").read_bytes())
    assert plan.pop("plan_sha256") == digest(plan)
    assert "unsafe" not in (out / "PLAN.md").read_text()
    other = tmp_path / "copy"
    assert _cli(*args, other).returncode == 0
    for name in ("PLAN.md", "ab_plan.json"):
        assert (out / name).read_bytes() == (other / name).read_bytes()
    _write(audit, [])
    assert _cli(*args, tmp_path / "missing").returncode == 2
    _write(audit, [dict(_audit(), slop_verdict="reject")])
    assert _cli(*args, tmp_path / "refused").returncode == 1
    assert _cli(*args, out).returncode == 4
    assert (out / "ab_plan.json").read_bytes() == (other / "ab_plan.json").read_bytes()


def test_card_matches_both_arms(tmp_path: Path) -> None:
    for key, value in (
        ("budget_cap_usd", 2),
        ("seeds", [3, 4, 5]),
        ("target_problems", ["another"]),
    ):
        card = _card()
        card[key] = value
        result = _plan(tmp_path, card)
        assert result["verdict"] == "REFUSED" and "arm_card_mismatch" in result["findings"]
    card = _card()
    for key in ("control_arm", "treatment_arm"):
        card[key]["tool_set"] = ["search", "search"]
    assert _plan(tmp_path, card)["verdict"] == "REFUSED"
    card = _card()
    card["topic"] = "sk" + "-" + "x" * 25
    result = _plan(tmp_path, card, audit=[])
    assert result["verdict"] == "REFUSED" and card["topic"] not in json.dumps(result)


def test_srps_negative_evidence(tmp_path: Path) -> None:
    row = dict(_audit(), replication_status="failed_replication", slop_verdict="warn")
    assert _plan(tmp_path, _card(), audit=[row])["verdict"] == "COMPILED"
    for flags in ([""], ["same", "same"], ["stat"]):
        assert (
            _plan(tmp_path, _card(), audit=[dict(row, stat_inconsistency_flags=flags)])["verdict"]
            == "REFUSED"
        )
    for key in row:
        partial = row.copy()
        del partial[key]
        assert _plan(tmp_path, _card(), audit=[partial])["verdict"] == "REFUSED"
    for key in _entry():
        partial = _entry()
        del partial[key]
        assert _plan(tmp_path, _card(), catalog=[partial])["verdict"] == "REFUSED"


def test_limits_catalog_and_audit(tmp_path: Path) -> None:
    entry = dict(
        _entry(), max_tokens=2**63 - 1, max_witness_calls=1, baseline=0, max_wall_seconds=0.01
    )
    assert _plan(tmp_path, _card(), catalog=[entry])["verdict"] == "COMPILED"
    for key in ("max_tokens", "max_witness_calls"):
        for n in (0, 2**63):
            assert (
                _plan(tmp_path, _card(), catalog=[dict(entry, **{key: n})])["verdict"] == "REFUSED"
            )
    for key in (
        "budget_cap_usd",
        "episodes_per_arm",
        "max_turns",
        "seeds",
        "model_tier",
        "tool_set",
        "target_problems",
    ):
        card = _card()
        del card["control_arm"][key]
        assert _plan(tmp_path, card)["verdict"] == "REFUSED"
    assert _plan(tmp_path, _card(), catalog=b"null")["verdict"] == "REFUSED"
    assert _plan(tmp_path, _card(), audit=b"null")["verdict"] == "REFUSED"


@pytest.mark.parametrize("cap", [0, "free", 1e-8, 1e-7])
def test_unusable_cap(tmp_path: Path, cap: object) -> None:
    card = _card(seeds=(1,))
    for row in (card, card["control_arm"], card["treatment_arm"]):
        row["budget_cap_usd"] = cap
    # Refuse at the card boundary, before attempting to split.
    assert _plan(tmp_path, card)["findings"] == ["invalid_card"]


def test_unusable_split(tmp_path: Path) -> None:
    # Five paired blocks would give exactly 1e-7 USD per trial before unit checks.
    seeds = tuple(range(5))
    for cap in (1e-6, 8e-6):
        assert _plan(tmp_path, _card(seeds=seeds, budget=cap))["verdict"] == "REFUSED"
    plan = _plan(tmp_path, _card(seeds=seeds, budget=1e-5))
    assert plan["verdict"] == "COMPILED"
    assert all(block["design"]["max_cost_usd"] == 1e-6 for block in plan["blocks"])


def test_duplicate_catalog_and_audit_keys(tmp_path: Path) -> None:
    for key, row, field in (
        ("catalog", _entry(), "baseline"),
        ("audit", _audit(), "phantom_citations_found"),
    ):
        raw = json.dumps([row]).replace(f'"{field}": 0', f'"{field}": 1, "{field}": 0').encode()
        assert _plan(tmp_path, _card(), **{key: raw})["verdict"] == "REFUSED"


def test_failure_before_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "result"
    plan = _plan(tmp_path, _card())

    def fail_first_sync(fd: int) -> None:
        raise OSError("injected failure")

    monkeypatch.setattr(os, "fsync", fail_first_sync)
    with pytest.raises(OSError, match="injected failure"):
        compiler.publish(out, plan)
    assert not out.exists()
    assert not (tmp_path / "PLAN.md").exists() and not (tmp_path / "ab_plan.json").exists()
    with pytest.raises(FileNotFoundError):
        compiler.publish(tmp_path / "missing" / "result", plan)


def test_episode_count_and_required_settings(tmp_path: Path) -> None:
    for n in (2, 4):
        card = _card()
        for row in (card, card["control_arm"], card["treatment_arm"]):
            row["episodes_per_arm"] = n
        assert _plan(tmp_path, card)["findings"] == ["episode_count_mismatch"]
    for key in ("model_tier", "tool_set", "max_turns"):
        card = _card()
        del card["control_arm"][key], card["treatment_arm"][key]
        assert _plan(tmp_path, card)["verdict"] == "REFUSED"


def test_pack_fields(tmp_path: Path) -> None:
    entry = dict(_entry(), baseline=0.5)
    pack = entry["problem_pack"]
    pack["witness"] = "w" * 256
    result = _plan(tmp_path, _card(), catalog=[entry])
    assert result["blocks"] and all(b["design"]["baseline"] == 0.5 for b in result["blocks"])
    for bad in ("w" * 257, "w\t1"):
        pack["witness"] = bad
        assert _plan(tmp_path, _card(), catalog=[entry])["verdict"] == "REFUSED"
    pack["witness"] = "sk" + "-" + "x" * 25
    assert _plan(tmp_path, _card(), catalog=[entry])["findings"] == ["credential_detected"]


@pytest.mark.parametrize(
    "source", ["doi:10.1016/S0004-3702(98)00023-X", "https://x.org/a?id=1", "Müller 2024"]
)
def test_srps_ids(tmp_path: Path, source: str) -> None:
    card = dict(_card(), source_ids=[source])
    assert _plan(tmp_path, card, audit=[dict(_audit(), source_id=source)])["verdict"] == "COMPILED"


def test_turn0_markdown(tmp_path: Path) -> None:
    card = _card()
    card["independent_variable"] = "turn0_brief"
    for name in ("control_arm", "treatment_arm"):
        del card[name]["board_mode"]
    card["control_arm"]["turn0_brief"] = "Read the board."
    arm = card["treatment_arm"]
    text = "## Brief\n\n" + "a" * 11990
    assert len(text) == 12000
    arm["turn0_brief"] = text
    result = _plan(tmp_path, card)
    assert result["verdict"] == "COMPILED"
    compiler.publish(tmp_path / "out", result)
    assert "## Brief" not in (tmp_path / "out" / "PLAN.md").read_text()
    for bad in (text + "a", "a\rb", "a\tb", "a\x1bb", "", None):
        arm["turn0_brief"] = bad
        assert _plan(tmp_path, card)["verdict"] == "REFUSED"
    arm["turn0_brief"] = "Read.\nThen check.\nsk" + "-" + "x" * 25
    assert _plan(tmp_path, card)["findings"] == ["credential_detected"]
    assert _plan(tmp_path, dict(_card(), topic="One\nTwo"))["verdict"] == "REFUSED"


def test_content_aliases(tmp_path: Path) -> None:
    twin = _entry("twin")
    twin["problem_pack"]["content_sha256"] = _entry()["problem_pack"]["content_sha256"]
    for excluded in (dict(twin, split="held_out"), dict(twin, never_train=True)):
        assert _plan(tmp_path, _card(), catalog=[_entry(), excluded])["findings"] == [
            "excluded_content"
        ]
    assert _plan(tmp_path, _card(), catalog=[_entry(), twin])["verdict"] == "COMPILED"
    both = _card(("hill", "twin"))
    assert _plan(tmp_path, both, catalog=[_entry(), twin])["findings"] == ["duplicate_content"]
    for excluded in (dict(twin, split="held_out"), dict(twin, never_train=True)):
        assert (
            "excluded_problem" in _plan(tmp_path, _card(("twin",)), catalog=[excluded])["findings"]
        )


def test_report_contract(tmp_path: Path) -> None:
    plan = _plan(tmp_path, _card(budget=1.000002))
    assert plan["inputs_sha256"] == {k: _pin(tmp_path / k) for k in ("card", "catalog", "audit")}
    assert plan["notice"] == compiler.NOTICE
    assert "Offline planning only; never triggers live spend." in plan["notice"]
    assert plan["total_cap_usd"] == "1.000002" and plan["cap_per_arm_usd"] == "0.500001"
    compiler.publish(tmp_path / "out", plan)
    report = (tmp_path / "out" / "PLAN.md").read_text()
    assert compiler.NOTICE in report and compiler.RULE in report
    assert "Total cap (both arms), USD: 1.000002" in report
    assert "Cap per arm, USD: 0.500001" in report


def test_changed_or_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path / "card", _card())
    fstat = os.fstat

    def changed(fd: int) -> os.stat_result:
        info = fstat(fd)
        with path.open("ab") as dest:
            dest.write(b" ")
        return info

    def denied(fd: int) -> os.stat_result:
        raise PermissionError

    monkeypatch.setattr(os, "fstat", changed)
    assert compiler.compile_plan(path)["verdict"] == "REFUSED"
    monkeypatch.setattr(os, "fstat", denied)
    with pytest.raises(PermissionError):
        compiler.compile_plan(path)
