"""Synthetic inputs through both real offline tools. All budgets in USD."""

import hashlib
import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from swarmlab.rsi import hypothesis_ab_compiler as compiler
from swarmlab.rsi import multiblock_planner as planner
from swarmlab.rsi import planner_compiler_adapter as adapter
from swarmlab.rsi.controlled_ab import digest

type Row = dict[str, Any]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "adapt_multiblock_ab.py"


def _write(path: Path, data: object) -> Path:
    path.write_bytes(json.dumps(data).encode())
    return path


def _study(
    root: Path,
    *,
    n: int = 12,
    cap: float = 12,
    names: tuple[str, ...] = ("hill",),
    costs: tuple[float, float] = (0.5, 0.5),
    targets: tuple[str, ...] | None = None,
) -> Row:
    targets = targets or names
    shared: Row = dict(
        target_problems=list(targets),
        seeds=list(range(n)),
        episodes_per_arm=n * len(targets),
        budget_cap_usd=cap,
    )
    arm = dict(**shared, model_tier="small", tool_set=[], max_turns=3)
    card = dict(
        **shared,
        hypothesis_id="pair",
        topic="Synthetic costs",
        source_ids=["s"],
        independent_variable="board_mode",
        control_arm=dict(**arm, board_mode="solo"),
        treatment_arm=dict(**arm, board_mode="shared"),
        primary_metric="aupc_cost_usd",
        direction="maximize",
        expected_min_effect=0.25,
    )
    audit = [
        dict(
            source_id="s",
            phantom_citations_found=0,
            stat_inconsistency_flags=[],
            ablation_present=True,
            replication_status="unverified",
            slop_verdict="pass",
        )
    ]
    packs = {
        name: dict(problem=name, witness="v1", content_sha256=digest(name))
        for name in dict.fromkeys(names + targets)
    }
    catalog = _write(
        root / "catalog",
        [
            dict(
                problem_pack=p,
                split="train",
                never_train=False,
                baseline=0,
                max_tokens=4096,
                max_wall_seconds=200,
                max_witness_calls=4,
            )
            for p in packs.values()
        ],
    )
    pair = dict(control="old", treatment="new")
    runs = [
        dict(arm=a, complete=True, spend_usd=c, wall_seconds=100, witness_job_seconds=[10, 20])
        for a, c in zip(("old", "new"), costs, strict=True)
    ]
    hills = [
        dict(
            problem_pack=packs[name],
            planned_blocks=n,
            pilot=[dict(block=0, runs=runs)],
            effects=[dict(**pair, win_probability=0.9, tie_probability=0)],
        )
        for name in names
    ]
    pilot = dict(
        schema="multiblock-pilot/v1",
        arms=["old", "new"],
        comparisons=[pair],
        hills=hills,
        spend_basis="router_total_shared_by_tokens",
        witness_workers=2,
        budget_cap_usd=cap,
    )
    return dict(
        pilot=_write(root / "pilot", pilot),
        card=_write(root / "card", card),
        catalog=catalog,
        catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
        audit=_write(root / "audit", audit),
        control_label="old",
        treatment_label="new",
    )


def _bound(args: Row) -> Row:
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "BOUND" and not result["findings"]
    return result


def _refused(args: Row, *codes: str) -> Row:
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "REFUSED"
    assert set(result["findings"]) == set(codes)
    return result


def test_power_and_analysis(tmp_path: Path) -> None:
    failed = _refused(_study(tmp_path, n=6), "planner:underpowered_for_declared_effect")
    assert failed["compiler"]["verdict"] == "COMPILED"
    args = _study(tmp_path)
    result = _bound(args)
    assert result["hills"][0]["promise"] == "MARGINAL_POWER_FOR_DECLARED_EFFECT"
    assert result["caller_declared_mapping"] == dict(control="old", treatment="new")
    assert result["planner"]["design"] == planner.compile_plan(args["pilot"])["design"]
    assert "not approval" in result["notice"] and "cannot verify" in result["notice"]
    # $12 / 2 arms / 12 blocks = 500000 micro-USD.
    assert [b["micro_usd_per_arm"] for b in result["blocks"]] == [500000] * 12
    args = _study(tmp_path, n=25, cap=25)
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0].pop("effects")
    _write(args["pilot"], pilot)
    hill = _bound(args)["hills"][0]
    assert hill["promise"] == "SIGNIFICANCE_REACHABLE_ONLY"
    assert hill["warnings"] == ["more_blocks_than_ab_report_verifier_accepts"]


@pytest.mark.parametrize(
    ("control", "treatment"), [("new", "old"), ("old", "other"), ("other", "new")]
)
def test_directed_labels(tmp_path: Path, control: str, treatment: str) -> None:
    args = _study(tmp_path)
    _bound(args)
    args.update(control_label=control, treatment_label=treatment)
    _refused(args, "arm_label_mismatch")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("content_sha256", "problem_pack_mismatch"),
        ("witness", "problem_pack_mismatch"),
        ("blocks", "block_count_mismatch"),
        ("cap", "budget_cap_mismatch"),
        ("absent", "missing_pilot_cap"),
        ("third", "unsupported_multi_arm"),
    ],
)
def test_pilot_twins(tmp_path: Path, change: str, code: str) -> None:
    args = _study(tmp_path, cap=24)
    _bound(args)
    pilot = json.loads(args["pilot"].read_bytes())
    hill = pilot["hills"][0]
    if change == "blocks":
        hill["planned_blocks"] = 13
    elif change == "cap":
        pilot["budget_cap_usd"] = 24.0000001
    elif change == "absent":
        pilot.pop("budget_cap_usd")
    elif change == "third":
        pilot["arms"].append("third")
        runs = hill["pilot"][0]["runs"]
        runs.append(dict(runs[0], arm="third"))
    else:
        hill["problem_pack"][change] = digest("other")
    _write(args["pilot"], pilot)
    _refused(args, code)


def test_extra_problem(tmp_path: Path) -> None:
    _bound(_study(tmp_path, cap=24))
    _refused(_study(tmp_path, cap=24, targets=("hill", "extra")), "problem_set_mismatch")


@pytest.mark.parametrize(
    ("cap", "code"),
    [
        (12.000001, "odd_micro_usd"),
        (12.0000001, "fractional_micro_usd"),
        (0.000022, "cap_too_small"),
    ],
)
def test_card_cap_despite_no_schedule(tmp_path: Path, cap: float, code: str) -> None:
    # Each of 24 trials needs at least one unit. 22 cannot cover them.
    args = _study(tmp_path)
    _bound(args)
    card = json.loads(args["card"].read_bytes())
    for trial in (card, card["control_arm"], card["treatment_arm"]):
        trial["budget_cap_usd"] = cap
    _write(args["card"], card)
    result = _refused(args, code, "compiler:unmatchable_cap", "budget_cap_mismatch")
    assert (
        result["schedule_checks"] == "not_evaluated" and result["hills"][0]["affordability"] is None
    )
    if cap > 12:
        _refused(_study(tmp_path, cap=cap), code, "compiler:unmatchable_cap")


def test_arm_max_not_total_or_mean(tmp_path: Path) -> None:
    # $0.75 + $0.25 fits $1 per block but control lacks $0.25.
    args = _study(tmp_path, costs=(0.25, 0.25))
    _bound(args)
    pilot = json.loads(args["pilot"].read_bytes())
    blocks = pilot["hills"][0]["pilot"]
    runs = blocks[0]["runs"]
    blocks.append(dict(block=1, runs=[dict(runs[0], spend_usd=0.75), runs[1]]))
    _write(args["pilot"], pilot)
    result = _refused(args, "arm_cap_shortfall")
    assert result["planner"]["verdict"] == "READY"
    assert result["hills"][0]["affordability"] == dict(
        old=dict(max_usd="3/4", shortfall_usd="1/4"), new=dict(max_usd="1/4", shortfall_usd="0")
    )


def test_smallest_after_remainder(tmp_path: Path) -> None:
    # 6000001 units per arm: 500001 then eleven 500000. The average
    # covers 0.50000005, the last eleven fall short by 1/20000000 USD.
    _bound(_study(tmp_path, cap=12.000002))
    result = _refused(_study(tmp_path, cap=12.000002, costs=(0.5, 0.50000005)), "arm_cap_shortfall")
    assert [b["micro_usd_per_arm"] for b in result["blocks"]] == [500001] + [500000] * 11
    assert result["hills"][0]["affordability"]["new"]["shortfall_usd"] == "1/20000000"


def test_per_problem_not_global_minimum(tmp_path: Path) -> None:
    # First 12 blocks get the 12 extra units per arm. Second pack gets none.
    args = _study(tmp_path, cap=24.000024, names=("z", "a"))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0]["pilot"][0]["runs"][0]["spend_usd"] = 0.500001
    _write(args["pilot"], pilot)
    a, z = _bound(args)["hills"]
    assert a["affordability"]["old"]["max_usd"] == "1/2"
    assert z["affordability"]["old"]["max_usd"] == "500001/1000000"
    pilot["hills"][1]["pilot"][0]["runs"][0]["spend_usd"] = 0.500001
    _write(args["pilot"], pilot)
    result = _refused(args, "arm_cap_shortfall")
    assert result["hills"][0]["affordability"]["old"]["shortfall_usd"] == "1/1000000"


def test_missing_and_refusal(tmp_path: Path) -> None:
    args = _study(tmp_path)
    args["audit"].unlink()
    result = adapter.compile_plan(**args)
    assert (
        result["verdict"] == "INCOMPLETE"
        and result["schedule_checks"] == "no_schedule_refusal_only"
    )
    args["control_label"] = "other"
    _refused(args, "arm_label_mismatch", "compiler:missing_audit", "compiler:unaudited_source")
    args = _study(tmp_path, n=6)
    args["audit"].unlink()
    _refused(
        args,
        "planner:underpowered_for_declared_effect",
        "compiler:missing_audit",
        "compiler:unaudited_source",
    )
    args = _study(tmp_path, cap=12.000001)
    args["pilot"].unlink()
    _refused(args, "planner:missing_pilot", "compiler:unmatchable_cap", "odd_micro_usd")
    args = _study(tmp_path, costs=(0.75, 0.25))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0]["pilot"][0]["runs"][1].pop("spend_usd")
    _write(args["pilot"], pilot)
    _refused(args, "planner:missing_spend", "arm_cap_shortfall")


def test_global_not_local(tmp_path: Path) -> None:
    args = _study(tmp_path, cap=11)
    result = _refused(args, "planner:over_budget_cap", "arm_cap_shortfall")
    assert result["hills"][0]["promise"] == planner.POWERED


def test_invalid_card_no_claim(tmp_path: Path) -> None:
    args = _study(tmp_path)
    raw = args["card"].read_bytes()
    args["card"].write_bytes(b'{"budget_cap_usd":12.000001,' + raw[1:])
    result = _refused(args, "compiler:invalid_card")
    assert result["card_cap_usd"] is None


def test_replaced_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _study(tmp_path)
    _bound(args)
    original = compiler.compile_plan

    def changed(card: Path, **kwargs: Any) -> Row:
        result = original(card, **kwargs)
        card.write_bytes(card.read_bytes() + b" ")
        return result

    monkeypatch.setattr(compiler, "compile_plan", changed)
    assert _refused(args, "input_changed")["card_cap_usd"] is None


def test_digests(tmp_path: Path) -> None:
    args = _study(tmp_path)
    result = _bound(args)
    assert result == _bound(args)
    compiled = compiler.compile_plan(
        args["card"],
        catalog=args["catalog"],
        catalog_sha256=args["catalog_sha256"],
        audit=args["audit"],
    )
    planned = planner.compile_plan(args["pilot"])
    for name, plan, key in [
        ("planner", planned, "input_sha256"),
        ("compiler", compiled, "inputs_sha256"),
    ]:
        assert result[name][key] == plan[key] and result[name]["plan_sha256"] == plan["plan_sha256"]
    for key in ("card", "audit", "catalog"):
        args[key].write_bytes(args[key].read_bytes() + b" ")
        args["catalog_sha256"] = hashlib.sha256(args["catalog"].read_bytes()).hexdigest()
        changed = _bound(args)
        assert changed["planner"] == result["planner"]
        assert changed["compiler"]["inputs_sha256"][key] != result["compiler"]["inputs_sha256"][key]
        assert changed["compiler"]["plan_sha256"] != result["compiler"]["plan_sha256"]
        assert changed["plan_sha256"] != result["plan_sha256"]
        result = changed
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["witness_workers"] = 3
    _write(args["pilot"], pilot)
    changed = _bound(args)
    assert changed["compiler"] == result["compiler"]
    for key in ("plan_sha256", "input_sha256"):
        assert changed["planner"][key] != result["planner"][key]
    assert changed["plan_sha256"] != result["plan_sha256"]
    assert changed.pop("plan_sha256") == digest(changed)


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd="/", capture_output=True, text=True, timeout=20
    )


@pytest.mark.parametrize(("rc", "verdict"), [(0, "BOUND"), (1, "REFUSED"), (2, "INCOMPLETE")])
def test_cli(tmp_path: Path, rc: int, verdict: str) -> None:
    args = _study(tmp_path, n=6 if rc == 1 else 12)
    if rc == 2:
        args["pilot"].unlink()
    out = tmp_path / "output"
    args["out_dir"] = out
    argv = [v for k, value in args.items() for v in ("--" + k.replace("_", "-"), str(value))]
    proc = _cli(*argv)
    assert proc.returncode == rc and proc.stdout.strip() == verdict, proc.stderr
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert sorted(p.name for p in out.iterdir()) == ["PLAN.md", "binding.json"]
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in out.iterdir())
    report = (out / "binding.json").read_bytes()
    assert json.loads(report)["verdict"] == verdict
    assert adapter.NOTICE in (out / "PLAN.md").read_text()
    assert _cli(*argv).returncode == 4
    assert (out / "binding.json").read_bytes() == report


def test_help_and_bad_args() -> None:
    proc = _cli("--help")
    assert (
        proc.returncode == 0
        and "--control-label" in proc.stdout
        and "--treatment-label" in proc.stdout
    )
    assert _cli().returncode == 4


def test_compiler_refusal_over_missing_pilot(tmp_path: Path) -> None:
    args = _study(tmp_path)
    args["pilot"].unlink()
    args["catalog_sha256"] = "0" * 64
    _refused(args, "planner:missing_pilot", "compiler:invalid_catalog_pin")


def test_missing_schedule_still_checks_targets_and_cap(tmp_path: Path) -> None:
    args = _study(tmp_path, targets=("hill", "extra"))
    args["audit"].unlink()
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["budget_cap_usd"] = 13
    _write(args["pilot"], pilot)
    result = _refused(
        args,
        "problem_set_mismatch",
        "arm_cap_shortfall",
        "budget_cap_mismatch",
        "compiler:missing_audit",
        "compiler:unaudited_source",
    )
    assert (
        result["schedule_checks"] == "no_schedule_refusal_only"
        and result["hills"][0]["scheduled_blocks"] is None
    )


def test_no_pair_splitting(tmp_path: Path) -> None:
    args = _study(tmp_path, cap=24)
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0].pop("effects")
    _write(args["pilot"], pilot)
    _bound(args)
    pilot["arms"].append("third")
    pilot["comparisons"].append(dict(control="old", treatment="third"))
    runs = pilot["hills"][0]["pilot"][0]["runs"]
    runs.append(dict(runs[0], arm="third"))
    _write(args["pilot"], pilot)
    result = _refused(args, "unsupported_multi_arm")
    assert result["hills"][0]["affordability"] is None


def test_reopen_rejects_symlink_to_identical_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _study(tmp_path)
    original = compiler.compile_plan

    def swapped(card: Path, **kwargs: Any) -> Row:
        result = original(card, **kwargs)
        card.symlink_to(card.rename(tmp_path / "original"))
        return result

    monkeypatch.setattr(compiler, "compile_plan", swapped)
    _refused(args, "input_changed")


@pytest.mark.parametrize("previous", [False, True])
def test_unfinished_cost_is_lower_bound(tmp_path: Path, previous: bool) -> None:
    # $0.75 already spent exceeds the $0.50 cap by at least $0.25.
    args = _study(tmp_path, costs=(0.30, 0.25))
    pilot = json.loads(args["pilot"].read_bytes())
    blocks = pilot["hills"][0]["pilot"]
    runs = blocks[0]["runs"]
    if not previous:
        blocks.clear()
    blocks.append(dict(block=1, runs=[dict(runs[0], complete=False, spend_usd=0.75), runs[1]]))
    _write(args["pilot"], pilot)
    result = _refused(args, "planner:unfinished_run", "arm_cap_shortfall")
    assert result["schedule_checks"] == "partial"
    costs = result["hills"][0]["affordability"]
    assert costs["old"]["shortfall_usd"] == "1/4" and costs["new"]["shortfall_usd"] is None


@pytest.mark.parametrize("missing", ["spend", "run", "unfinished", "free", "zero"])
def test_missing_cost_cannot_prove_zero_gap(tmp_path: Path, missing: str) -> None:
    args = _study(tmp_path)
    pilot = json.loads(args["pilot"].read_bytes())
    blocks = pilot["hills"][0]["pilot"]
    runs = blocks[0]["runs"]
    second = [dict(runs[0]), runs[1]]
    if missing == "run":
        second.pop(0)
    elif missing == "spend":
        second[0].pop("spend_usd")
    elif missing == "unfinished":
        second[0]["complete"] = False
    else:
        second[0]["spend_usd"] = "free" if missing == "free" else 0
    blocks.append(dict(block=1, runs=second))
    _write(args["pilot"], pilot)
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "INCOMPLETE" and result["schedule_checks"] == "partial"
    assert all(a["shortfall_usd"] is None for a in result["hills"][0]["affordability"].values())


@pytest.mark.parametrize(("position", "names"), [(0, ("a",)), (1, ("a",)), (1, ("a", "b"))])
def test_maximum_before_last(tmp_path: Path, position: int, names: tuple[str, ...]) -> None:
    # Each problem has $12 for 24 trials; only the first has a $0.25 gap.
    args = _study(tmp_path, names=names, cap=12 * len(names), costs=(0.1, 0.25))
    pilot = json.loads(args["pilot"].read_bytes())
    for hill in pilot["hills"]:
        runs = hill["pilot"][0]["runs"]
        hill["pilot"] = [dict(block=i, runs=[dict(runs[0]), runs[1]]) for i in range(3)]
    pilot["hills"][0]["pilot"][position]["runs"][0]["spend_usd"] = 0.75
    _write(args["pilot"], pilot)
    result = _refused(args, "arm_cap_shortfall")
    assert [h["affordability"]["old"]["shortfall_usd"] for h in result["hills"]] == ["1/4"] + [
        "0"
    ] * (len(names) - 1)


def test_pending_router_cost_is_not_confirmed(tmp_path: Path) -> None:
    args = _study(tmp_path, costs=(0.75, 0.25))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["spend_basis"] = "router_total_pending"
    _write(args["pilot"], pilot)
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "INCOMPLETE" and result["schedule_checks"] == "partial"
    assert result["hills"][0]["affordability"] == dict(old=None, new=None)


def test_unusable_cost_boundary(tmp_path: Path) -> None:
    args = _study(tmp_path, costs=(1e-7, 0.25))
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "INCOMPLETE" and result["hills"][0]["affordability"]["old"] is None
    _bound(_study(tmp_path, costs=(1.01e-7, 0.25)))


@pytest.mark.parametrize("deleted", [True, False])
def test_reopen_deleted_or_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deleted: bool
) -> None:
    args = _study(tmp_path)
    original = compiler.compile_plan

    def changed(card: Path, **kwargs: Any) -> Row:
        result = original(card, **kwargs)
        card.unlink()
        if not deleted:
            os.mkfifo(card)
            # Check before opening so a blocking-read fault cannot hang the test.
            original_open = os.open

            def checked_open(path: str, flags: int, *, dir_fd: int | None = None) -> int:
                if path == card.name:
                    assert flags & os.O_NONBLOCK
                return original_open(path, flags, dir_fd=dir_fd)

            monkeypatch.setattr(os, "open", checked_open)
        return result

    monkeypatch.setattr(compiler, "compile_plan", changed)
    _refused(args, "input_changed")


def test_label_and_reporting(tmp_path: Path) -> None:
    args = _study(tmp_path, names=("https://example.invalid/x",))
    result = _bound(args)
    assert result["planner"]["notes"] == list(planner.NOTES)
    text = adapter.render(result)
    assert "## `https://example.invalid/x`" in text
    assert "planner.notes" in text and "binding.json" in text
    args["control_label"] = "not a label"
    with pytest.raises(ValueError, match="invalid label"):
        adapter.compile_plan(**args)


def test_exit_code_help() -> None:
    text = " ".join(_cli("--help").stdout.split())
    for item in ("0 BOUND", "1 REFUSED", "2 INCOMPLETE", "4 invalid arguments or I/O"):
        assert item in text


@pytest.mark.parametrize(
    ("cap", "costs", "caps", "gaps"),
    [
        # E06: 4499999 = 6 * 749999 + 5. Control is one unit short in block 6.
        (8.999998, {"p1": (0.75, 0.25)}, [750000] * 5 + [749999], [("1/1000000", "0")]),
        # E21/E22: 5999994 = 12 * 499999 + 6. Only the first problem gets extras.
        (
            11.999988,
            {"dear": (0.5, 0.3), "cheap": (0.2, 0.1)},
            [500000] * 6 + [499999] * 6,
            [("0", "0"), ("0", "0")],
        ),
        (
            11.999988,
            {"cheap": (0.2, 0.1), "dear": (0.5, 0.3)},
            [500000] * 6 + [499999] * 6,
            [("0", "0"), ("1/1000000", "0")],
        ),
        # E25: 7199999 = 12 * 599999 + 11. Treatment is one unit short on p2.
        (
            14.399998,
            {"p1": (0.6, 0.1), "p2": (0.2, 0.6)},
            [600000] * 11 + [599999],
            [("0", "0"), ("0", "1/1000000")],
        ),
    ],
)
def test_six_block_budgets(
    tmp_path: Path,
    cap: float,
    costs: dict[str, tuple[float, float]],
    caps: list[int],
    gaps: list[tuple[str, str]],
) -> None:
    args = _study(tmp_path, n=6, names=tuple(costs), cap=cap)
    pilot = json.loads(args["pilot"].read_bytes())
    for hill, amounts in zip(pilot["hills"], costs.values(), strict=True):
        hill.pop("effects")
        for run, cost in zip(hill["pilot"][0]["runs"], amounts, strict=True):
            run["spend_usd"] = cost
    _write(args["pilot"], pilot)
    result = (
        _bound(args)
        if all(pair == ("0", "0") for pair in gaps)
        else _refused(args, "arm_cap_shortfall")
    )
    assert [b["micro_usd_per_arm"] for b in result["blocks"]] == caps
    for hill, expected in zip(result["hills"], gaps, strict=True):
        assert tuple(hill["affordability"][a]["shortfall_usd"] for a in ("old", "new")) == expected


def test_exact_third(tmp_path: Path) -> None:
    # E17: 2000000 = 6 * 333333 + 2. Preserve all 24 digits in the pilot.
    args = _study(tmp_path, n=6, names=("p1",), cap=4)
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0].pop("effects")
    args["pilot"].write_text(json.dumps(pilot).replace("0.5", "0.333333333333333333333333"))
    result = _refused(args, "arm_cap_shortfall")
    assert [b["micro_usd_per_arm"] for b in result["blocks"]] == [333334] * 2 + [333333] * 4
    for a in result["hills"][0]["affordability"].values():
        assert a["shortfall_usd"] == "333333333333333333/1000000000000000000000000"


def test_lossy_design(tmp_path: Path) -> None:
    # E40: 5*10^17 = 6 * 83333333333333333 + 2. Float design caps lose units.
    args = _study(tmp_path, n=6, names=("p1",), cap=10**12, costs=(1, 1))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0].pop("effects")
    _write(args["pilot"], pilot)
    result = _refused(args, "compiler:lossy_design_cap")
    assert (
        result["card_cap_usd"] == "1000000000000" and result["schedule_checks"] == "not_evaluated"
    )
    pilot["budget_cap_usd"] = 12
    _write(args["pilot"], pilot)
    _refused(args, "compiler:lossy_design_cap", "budget_cap_mismatch")


def test_both_shortfalls_are_lower_bounds(tmp_path: Path) -> None:
    # Both runs already exceed $0.50, so both gaps are known but not final.
    args = _study(tmp_path, costs=(0.75, 0.75))
    pilot = json.loads(args["pilot"].read_bytes())
    for run in pilot["hills"][0]["pilot"][0]["runs"]:
        run["complete"] = False
    _write(args["pilot"], pilot)
    result = _refused(
        args, "planner:unfinished_run", "planner:over_budget_cap", "arm_cap_shortfall"
    )
    assert result["schedule_checks"] == "partial"
    assert all(a["shortfall_usd"] == "1/4" for a in result["hills"][0]["affordability"].values())


def test_one_incomplete_problem_is_partial(tmp_path: Path) -> None:
    args = _study(tmp_path, names=("a", "b"), costs=(0.1, 0.1))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][1]["pilot"][0]["runs"][0].pop("spend_usd")
    _write(args["pilot"], pilot)
    result = adapter.compile_plan(**args)
    assert result["schedule_checks"] == "partial"
    assert "reported shortfalls are lower bounds" in adapter.render(result)


def test_unchecked_costs_are_partial(tmp_path: Path) -> None:
    args = _study(tmp_path)
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0]["problem_pack"]["witness"] = "v2"
    _write(args["pilot"], pilot)
    assert _refused(args, "problem_pack_mismatch")["schedule_checks"] == "partial"


@pytest.mark.parametrize(
    "missing",
    [("audit",), ("catalog",), ("catalog_sha256",), ("audit", "catalog", "catalog_sha256")],
)
@pytest.mark.parametrize("code", ["arm_cap_shortfall", "block_count_mismatch", None])
def test_refusal_precedence(tmp_path: Path, missing: tuple[str, ...], code: str | None) -> None:
    args = _study(tmp_path, costs=(0.6, 0.4) if code == "arm_cap_shortfall" else (0.3, 0.3))
    if code == "block_count_mismatch":
        pilot = json.loads(args["pilot"].read_bytes())
        pilot["hills"][0]["planned_blocks"] = 13
        _write(args["pilot"], pilot)
    full = _refused(args, code) if code else _bound(args)
    expected = set(full["findings"])
    for key in missing:
        args.pop(key)
        expected.update(
            {
                "audit": ["compiler:missing_audit", "compiler:unaudited_source"],
                "catalog": ["compiler:missing_catalog", "compiler:unknown_problem"],
                "catalog_sha256": ["compiler:missing_catalog_pin"],
            }[key]
        )
    result = adapter.compile_plan(**args)
    assert result["verdict"] == ("REFUSED" if code else "INCOMPLETE")
    assert result["findings"] == sorted(expected)
    assert result["compiler"]["verdict"] == "INCOMPLETE"
    assert result["schedule_checks"] == "no_schedule_refusal_only"
    assert not result["blocks"] and result["hills"][0]["scheduled_blocks"] is None
    assert "No schedule exists. Only refusal checks" in adapter.render(result)
    assert "no pack match is established" in result["notice"]
    costs = result["hills"][0]["affordability"]
    assert costs["new"]["shortfall_usd"] is None
    if code == "arm_cap_shortfall":
        assert costs["old"] == dict(max_usd="3/5", shortfall_usd="1/10")
    else:
        assert costs["old"]["shortfall_usd"] is None


def test_target_order_and_unfinished_without_catalog(tmp_path: Path) -> None:
    # First target gets 12 extras, second gets 11. Both arms lack one unit
    # only at the second target's smallest cap. Planner sorts in reverse order.
    args = _study(
        tmp_path, names=("a", "z"), targets=("z", "a"), cap=24.000046, costs=(0.500001, 0.500001)
    )
    pilot = json.loads(args["pilot"].read_bytes())
    for run in pilot["hills"][0]["pilot"][0]["runs"]:
        run["complete"] = False
    _write(args["pilot"], pilot)
    full = _refused(args, "arm_cap_shortfall", "planner:unfinished_run", "planner:over_budget_cap")
    args.pop("catalog")
    args.pop("audit")
    result = _refused(
        args,
        *full["findings"],
        "compiler:missing_catalog",
        "compiler:unknown_problem",
        "compiler:missing_audit",
        "compiler:unaudited_source",
    )
    a, z = result["hills"]
    assert a["affordability"] == full["hills"][0]["affordability"]
    assert all(v["shortfall_usd"] == "1/1000000" for v in a["affordability"].values())
    assert all(v["shortfall_usd"] is None for v in z["affordability"].values())


def test_no_schedule_no_pack_or_unconfirmed_cost_claim(tmp_path: Path) -> None:
    args = _study(tmp_path, costs=(0.75, 0.25))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["spend_basis"] = "router_total_pending"
    pilot["hills"][0]["problem_pack"]["witness"] = "different"
    _write(args["pilot"], pilot)
    args.pop("audit")
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "INCOMPLETE"
    assert result["hills"][0]["affordability"] == dict(old=None, new=None)
    pilot["arms"].append("third")
    pilot["spend_basis"] = planner.ROUTER_BASES[0]
    _write(args["pilot"], pilot)
    result = _refused(
        args,
        "unsupported_multi_arm",
        "planner:missing_arm_run",
        "planner:arm_without_witness_jobs",
        "compiler:missing_audit",
        "compiler:unaudited_source",
    )
    assert result["hills"][0]["affordability"] is None


@pytest.mark.parametrize("key", ["card", "pilot", "audit", "catalog", "reject"])
def test_invalid_or_rejected_has_no_fallback(tmp_path: Path, key: str) -> None:
    args = _study(tmp_path, costs=(0.6, 0.4))
    if key == "reject":
        audit = json.loads(args["audit"].read_bytes())
        audit[0]["slop_verdict"] = "reject"
        _write(args["audit"], audit)
        code = "compiler:rejected_source"
    else:
        args[key].write_bytes(b"{")
        code = ("planner:" if key == "pilot" else "compiler:") + "invalid_" + key
        if key != "audit":
            args.pop("audit")
    result = adapter.compile_plan(**args)
    assert result["verdict"] == "REFUSED" and code in result["findings"]
    assert result["schedule_checks"] == "not_evaluated"
    assert "arm_cap_shortfall" not in result["findings"]


def test_changed_card_no_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _study(tmp_path, costs=(0.6, 0.4))
    args.pop("audit")
    original = compiler.compile_plan

    def changed(card: Path, **kwargs: Any) -> Row:
        result = original(card, **kwargs)
        card.write_bytes(card.read_bytes() + b" ")
        return result

    monkeypatch.setattr(compiler, "compile_plan", changed)
    result = _refused(args, "input_changed", "compiler:missing_audit", "compiler:unaudited_source")
    assert result["schedule_checks"] == "not_evaluated" and result["card_cap_usd"] is None
    assert result["hills"][0]["affordability"] is None


def test_random_audit_monotonicity(tmp_path: Path) -> None:
    rng = random.Random(78)
    seen: set[str] = set()
    for _ in range(80):
        names = tuple(rng.sample("abcd", rng.randint(1, 4)))
        n = rng.randint(12, 20)
        pairs = n * len(names)
        args = _study(tmp_path, n=n, names=names, cap=pairs + 2 * rng.randrange(pairs) / 10**6)
        pilot = json.loads(args["pilot"].read_bytes())
        for hill in pilot["hills"]:
            hill["planned_blocks"] += rng.choice([0, 0, 0, 1])
            for run in hill["pilot"][0]["runs"]:
                run["spend_usd"] = rng.choice([0.2, 0.5, 0.500001, 0.6])
                run["complete"] = rng.randrange(5) != 0
        _write(args["pilot"], pilot)
        full = adapter.compile_plan(**args)
        args.pop("audit")
        partial = adapter.compile_plan(**args)
        seen.add(full["verdict"])
        assert partial["verdict"] == ("REFUSED" if full["verdict"] == "REFUSED" else "INCOMPLETE")
        assert set(partial["findings"]) == {
            *full["findings"],
            "compiler:missing_audit",
            "compiler:unaudited_source",
        }
        for before, after in zip(partial["hills"], full["hills"], strict=True):
            for arm, amounts in after["affordability"].items():
                assert before["affordability"][arm] == dict(
                    amounts,
                    shortfall_usd=None
                    if amounts["shortfall_usd"] == "0"
                    else amounts["shortfall_usd"],
                )
    assert seen == {"BOUND", "REFUSED", "INCOMPLETE"}


def test_complete_report_bytes(tmp_path: Path) -> None:
    # SHA-256 of binding.json followed by PLAN.md from 064e7a4.
    for costs, expected in [
        ((0.5, 0.5), "23c7c373479751b75eaa07a088e1d9373afb774e06f3b5db8e0939c2cbb44ac1"),
        ((0.6, 0.4), "2ff84e86c08ecd0475aa664e8c13a11e7e1d2101732f93b5f6ac92310c4b5fa2"),
    ]:
        result = adapter.compile_plan(**_study(tmp_path, costs=costs))
        out = tmp_path / result["verdict"]
        adapter.publish(out, result)
        assert (
            hashlib.sha256(
                (out / "binding.json").read_bytes() + (out / "PLAN.md").read_bytes()
            ).hexdigest()
            == expected
        )


@pytest.mark.parametrize("audited", [True, False])
def test_derived_count_must_match_card(tmp_path: Path, audited: bool) -> None:
    # Without planned_blocks the planner needs 12 blocks. The card has 20 seeds.
    args = _study(tmp_path, n=20, cap=20, costs=(0.3, 0.3))
    pilot = json.loads(args["pilot"].read_bytes())
    pilot["hills"][0].pop("planned_blocks")
    _write(args["pilot"], pilot)
    missing: tuple[str, ...] = ()
    if not audited:
        args.pop("audit")
        missing = ("compiler:missing_audit", "compiler:unaudited_source")
    result = _refused(args, "block_count_mismatch", *missing)
    assert result["hills"][0]["planned_blocks"] == 12


def test_label_mismatch_keeps_shortfall_without_audit(tmp_path: Path) -> None:
    args = _study(tmp_path, costs=(0.6, 0.4))
    args.pop("audit")
    args["control_label"] = "other"
    result = _refused(
        args,
        "arm_cap_shortfall",
        "arm_label_mismatch",
        "compiler:missing_audit",
        "compiler:unaudited_source",
    )
    assert "Null shortfalls and counts do not indicate a pass." in result["notice"]
