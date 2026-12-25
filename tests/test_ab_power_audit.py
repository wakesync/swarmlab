"""Synthetic designs, real Phase 1 projection and independent randomization checks."""

import json
import os
import random
import subprocess
import sys
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any

import pytest

from swarmlab.rlvr.gym_eval import sign_flip
from swarmlab.rsi.bakeoff import paired_test
from swarmlab.telemetry import ab_power_audit as p
from swarmlab.telemetry import phase1_packager as package
from test_phase1_packager import build, experiment

type Row = dict[str, Any]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_ab_power.py"
A, B, C = p.ARMS.values()


def pilot(n: int = 20, three: bool = False, **options: Any) -> Row:
    blocks: list[Row] = []
    for i in range(n):
        arms = {
            p.ARMS[key]: dict(
                run_id=f"{key}-{i}",
                complete=True,
                episodes=2000,
                best_metric=j / 2 if three else j,
                spend_basis="router_total_shared_by_tokens",
                spend_usd=1 + i % 2,
            )
            for j, key in enumerate("ABC" if three else "AB")
        }
        blocks.append(dict(seed=i, arms=arms))
    return (
        dict(
            schema="ab-power/v1",
            design="paired",
            comparisons=["AB", "AC", "BC"] if three else ["AB"],
            pilot_span=1,
            pilot_span_basis="predeclared_range",
            target_mde=1,
            stopping="fixed",
            blocks=blocks,
        )
        | options
    )


def check(doc: Row) -> Row:
    return p.audit(json.dumps(doc).encode())


def test_real_packager_projection(tmp_path: Path) -> None:
    root = experiment(tmp_path)
    summary = build(root)
    assert list(package.ARMS) == list(p.ARMS.values())
    doc = pilot(1, True, pilot_span=2)
    for name, arm in summary.arms.items():
        row = doc["blocks"][0]["arms"][name]
        row["run_id"] = json.loads((root / name / "meta.json").read_text())["run_id"]
        for key in row.keys() - {"run_id"}:
            row[key] = getattr(arm, key)
    report = check(doc)
    assert report["verdict"] == "UNDERPOWERED"
    assert report["comparisons"][1]["mean_second_minus_first"] == -2


def test_resolution_by_enumeration() -> None:
    rng = random.Random(67)
    for n in range(1, 10):
        magnitudes = [rng.randrange(4) for _ in range(n)]
        nonzero = sum(x != 0 for x in magnitudes)
        sums = [
            abs(sum(x * s for x, s in zip(magnitudes, signs, strict=True)))
            for signs in product((-1, 1), repeat=n)
        ]
        floor = p.paired_floor(nonzero)
        assert floor == Fraction(sums.count(max(sums)), len(sums))
        assert floor == min(1, 2 * sign_flip(magnitudes))
        assert floor == min(1, 2 * paired_test([float(x) for x in magnitudes])["p_value"])
    for pool in ([1] * 8, list(range(8)), [0, 1, 1, 1, 1, 1, 2, 2], [1, 1, 2, 2]):
        stats = [abs(2 * sum(sample) - sum(pool)) for sample in combinations(pool, len(pool) // 2)]
        assert p.rank_floor(list(map(Fraction, pool))) == Fraction(
            stats.count(max(stats)), len(stats)
        )


@pytest.mark.parametrize("n", [1, 4])
def test_episodes_cannot_rescue_small_pilot(n: int) -> None:
    report = check(pilot(n))
    row = report["comparisons"][0]
    assert row["paired_min_p"] == Fraction(2, 2**n)
    assert not row["paired_resolution"] and row["target_effect_power"] == 0
    assert row["variance_upper"] == 1 and report["verdict"] == "UNDERPOWERED"
    assert row["required_blocks"] == 15
    if n == 1:
        assert row["observed_plugin"] is None


def test_target_not_lucky_pilot_and_costs() -> None:
    report = check(pilot())
    assert report["verdict"] == "POWERED"
    row = report["comparisons"][0]
    assert row["minimum_detectable_effect_squared"] < 1
    assert row["observed_plugin"]["required_blocks"] == 6
    assert row["observed_plugin"]["power"] == 1
    assert row["variance_upper"] == Fraction(7746, 10000)
    k = report["required_common_blocks"]
    assert k > 6
    assert report["projection"]["B"] == dict(
        episodes=k * 2000, usd=Fraction(3 * k, 2), low_usd=k, high_usd=2 * k
    )
    small = check(pilot(target_mde=0.001))
    assert small["verdict"] == "UNDERPOWERED" and small["required_common_blocks"] is None
    assert small["comparisons"][0]["observed_plugin"] == row["observed_plugin"]
    noisy = pilot()
    for block in noisy["blocks"][::2]:
        block["arms"][A]["best_metric"] = 1
        block["arms"][B]["best_metric"] = 0
    other = check(noisy)["comparisons"][0]
    assert other["sample_variance"] == Fraction(20, 19)
    assert other["target_effect_power"] < row["target_effect_power"]
    assert other["observed_plugin"]["required_blocks"] is None


def test_zeros_and_center_ties() -> None:
    doc = pilot()
    for block in doc["blocks"][4:]:
        block["arms"][B]["best_metric"] = 0
    row = check(doc)["comparisons"][0]
    assert row["nonzero"] == 4 and row["paired_min_p"] == Fraction(1, 8)
    assert not row["sufficient"]
    doc["design"] = "independent"
    assert check(doc)["verdict"] == "UNDERPOWERED"
    for block in doc["blocks"]:
        block["arms"][B]["best_metric"] = 0
    row = check(doc)["comparisons"][0]
    assert row["independent_min_p"] == 1 and not row["sufficient"]
    assert row["required_blocks"] is None and row["projection"] is None
    independent = check(doc)
    assert independent["verdict"] == "UNDERPOWERED"
    assert independent["required_common_blocks"] is None and independent["projection"] is None
    doc["design"] = "paired"
    all_ties = check(doc)
    assert all_ties["verdict"] == "UNDERPOWERED"
    assert all_ties["required_common_blocks"] is None and all_ties["projection"] is None


def test_family_size_missing_and_largest_pilot() -> None:
    doc = pilot(p.MAX_N, True, design="independent")
    report = check(doc)
    assert report["verdict"] == "POWERED" and len(report["projection"]) == 3
    assert report["holm_first"] == Fraction(1, 60)
    for block in doc["blocks"]:
        del block["arms"][C]
    incomplete = check(doc)
    assert incomplete["holm_first"] == Fraction(1, 60)
    assert incomplete["verdict"] == "INCOMPLETE" and incomplete["projection"] is None
    assert incomplete["comparisons"] == report["comparisons"][:1]
    with pytest.raises(ValueError):
        check(pilot(p.MAX_N + 1))
    assert check(pilot(22, True, comparisons=["AB", "AC"]))["holm_first"] == Fraction(1, 40)


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("stopping", "peek", "REFUSED"),
        ("stopping", "unadjusted", "REFUSED"),
        ("stopping", "sequential", "REFUSED"),
        ("stopping", None, "INCOMPLETE"),
        ("target_power", 0.99999, "UNDERPOWERED"),
        ("alpha", 0.00001, "UNDERPOWERED"),
        ("pilot_span", 0.5, "REFUSED"),
        ("pilot_span", 10, "UNDERPOWERED"),
        ("blocks", [], "INCOMPLETE"),
    ],
)
def test_plan_mutation(field: str, value: object, expected: str) -> None:
    doc = pilot()
    if value is None:
        del doc[field]
    else:
        doc[field] = value
    assert check(doc)["verdict"] == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("complete", False),
        ("episodes", 1),
        ("run_id", "B-0"),
        ("spend_usd", 1.021),
        ("best_metric", 2),
        ("spend_basis", "telemetry_cost"),
    ],
)
def test_arm_mutation_and_absence(field: str, value: object) -> None:
    doc = pilot()
    arm = doc["blocks"][0]["arms"][A]
    arm[field] = value
    assert check(doc)["verdict"] == ("INCOMPLETE" if field == "complete" else "REFUSED")
    del arm[field]
    assert check(doc)["verdict"] == "INCOMPLETE"


def test_spend_cancellation_and_seed() -> None:
    doc = pilot()
    first, second = doc["blocks"][:2]
    first["arms"][A]["spend_usd"] = 1.02
    assert check(doc)["verdict"] == "POWERED"
    second["arms"][A]["spend_usd"] = 1.98
    doc["spend_tolerance"] = 0.019
    assert check(doc)["reasons"] == ["unmatched_block_spend"]
    second["seed"] = first["seed"]
    del doc["stopping"]
    report = check(doc)
    assert report["verdict"] == "REFUSED" and "duplicate_seed" in report["reasons"]


def _reject(n: int, paired: bool) -> set[tuple[int, int]]:
    if paired:
        return {
            (x, 0)
            for x in range(n + 1)
            if 2 * sign_flip([1] * x + [-1] * (n - x)) <= Fraction(1, 20)
            or 2 * sign_flip([-1] * x + [1] * (n - x)) <= Fraction(1, 20)
        }
    # Enumerate the actual pooled-label permutations for each possible tie count.
    rejecting: set[tuple[int, int]] = set()
    for t in range(2 * n + 1):
        diffs = [
            abs(2 * sum(sample) - t) for sample in combinations([1] * t + [0] * (2 * n - t), n)
        ]
        for x in range(max(0, t - n), min(t, n) + 1):
            if 20 * sum(d >= abs(2 * x - t) for d in diffs) <= len(diffs):
                rejecting.add((x, t - x))
    return rejecting


@pytest.mark.parametrize("paired", [True, False])
def test_simulation(paired: bool) -> None:
    report = check(pilot(4, design="paired" if paired else "independent"))
    n = report["required_common_blocks"]
    assert n == (15 if paired else 8)
    q = report["comparisons"][0]["q"]
    assert q == Fraction(8535, 10000)
    rejects = _reject(n, paired)
    rng = random.Random(911)
    for chance in (q, Fraction(1, 2)):
        probability = float(chance)
        hits = 0
        for _ in range(600000):
            x = sum(rng.random() < probability for _ in range(n))
            y = 0 if paired else sum(rng.random() >= probability for _ in range(n))
            hits += (x, y) in rejects
        rate = hits / 600000
        exact = p.power(n, Fraction(1, 20), paired, int(chance * 10000))
        assert abs(rate - float(exact)) < 0.01
        print(paired, n, chance, hits, rate, float(exact))
        if chance == q:
            assert rate >= 0.8 and exact >= Fraction(4, 5)
            assert all(
                p.power(i, Fraction(1, 20), paired, 8535) < Fraction(4, 5) for i in range(1, n)
            )
        else:
            assert rate < 0.05 and exact <= Fraction(1, 20)


@pytest.mark.parametrize(
    "bad",
    [
        "1e999",
        "1e-999",
        "NaN",
        "Infinity",
        "true",
        "9007199254740993",
        '1,"alpha":0.5,"alpha":0.4',
        "[" * 2000 + "]" * 2000,
    ],
)
def test_strict(bad: str) -> None:
    with pytest.raises(ValueError):
        p.audit(json.dumps(pilot()).replace('"target_mde": 1', f'"target_mde": {bad}').encode())


def put(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    path.chmod(0o644)


def cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_cli(tmp_path: Path) -> None:
    help_text = cli("--help")
    assert help_text.returncode == 0 and "ab-power/v1" in help_text.stdout
    source = tmp_path / "pilot"
    for code, doc in enumerate(
        [pilot(), pilot(4), pilot(stopping="unadjusted"), pilot(stopping=None)]
    ):
        out = tmp_path / str(code)
        put(source, json.dumps(doc).encode())
        result = cli(source, out)
        assert result.returncode == code
        assert result.stdout.strip() == list(p.EXIT)[code]
        expected = p.render(check(doc))
        assert {f.name: f.read_bytes() for f in out.iterdir()} == expected
        assert cli(source, out).returncode == 4
    for args in [("--bad\x1b[31m",), ("bad\x1b[31m", tmp_path / "x")]:
        error = cli(*args)
        assert error.returncode == 4 and "bad" not in error.stderr and "\x1b" not in error.stderr


def test_file_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    put(src, json.dumps(pilot(1)).encode())
    (tmp_path / "link").symlink_to(src)
    (tmp_path / "parent").symlink_to(tmp_path)
    os.mkfifo(tmp_path / "fifo")
    put(tmp_path / "big", b" " * (p.MAX_BYTES + 1))
    for name in ("link", "parent/src", "fifo", "big", ".", "../src"):
        with pytest.raises((OSError, ValueError)):
            p.run(tmp_path / name, tmp_path / "out")
    with pytest.raises(OSError):
        p.run(src, tmp_path / "parent/out")

    def collision(stage: Path, out: Path) -> None:
        assert stage.is_dir()
        out.mkdir()
        put(out / "power.json", b"theirs")
        raise FileExistsError

    monkeypatch.setattr(p, "atomic_place_new", collision)
    with pytest.raises(FileExistsError):
        p.run(src, tmp_path / "out")
    assert (tmp_path / "out/power.json").read_bytes() == b"theirs"


def test_exact_tolerance_and_no_input_echo() -> None:
    doc = pilot()
    arm = doc["blocks"][0]["arms"][A]
    arm["run_id"] = "untrusted-**identifier**"
    arm["spend_usd"] = 1.02
    raw = json.dumps(doc).replace("1.02", "1.02000000000000000001").encode()
    report = p.audit(raw)
    assert report["verdict"] == "REFUSED"
    assert all(b"identifier" not in content for content in p.render(report).values())
    arm["spend_usd"] = 0
    assert check(doc)["verdict"] == "REFUSED"
    doc["blocks"][0]["arms"][B]["spend_usd"] = 0
    assert check(doc)["verdict"] == "POWERED"


def test_family_power_is_not_a_monotone_size_search() -> None:
    # With the variance ceiling binding, the sign test loses power at 16.
    doc = pilot(15, target_power=0.82)
    for block in doc["blocks"][::2]:
        block["arms"][A]["best_metric"] = 1
        block["arms"][B]["best_metric"] = 0
    report = check(doc)
    assert report["verdict"] == "POWERED" and report["required_common_blocks"] == 15
    doc["blocks"].append(pilot(16)["blocks"][-1])
    report = check(doc)
    assert report["verdict"] == "UNDERPOWERED" and report["required_common_blocks"] > 16
    assert report["comparisons"][0]["power_at_required"] >= Fraction(82, 100)


@pytest.mark.parametrize("paired", [True, False])
def test_inverted_grid_threshold(paired: bool) -> None:
    report = check(pilot(design="paired" if paired else "independent"))
    row = report["comparisons"][0]
    level = report["holm_first"]
    first = next(
        q for q in range(5000, 10000) if p.power(20, level, paired, q) >= report["target_power"]
    )
    r = Fraction(2 * first - 10000, 10000)
    assert row["minimum_detectable_effect_squared"] == (1 if paired else 2) * row[
        "variance_upper"
    ] * r * r / (1 - r * r)


def test_missing_phase_one_run() -> None:
    doc = pilot()
    doc["blocks"][0]["arms"][B] = dict(
        complete=False, episodes=0, best_metric=None, spend_usd=None, spend_basis="not_recorded"
    )
    report = check(doc)
    assert report["verdict"] == "INCOMPLETE"
    assert "missing_comparison" in report["reasons"]


@pytest.mark.parametrize("design", ["paired", "independent"])
def test_report_scopes_power_to_the_test(design: str) -> None:
    doc = pilot(40, design=design, pilot_span=12, target_mde=5)
    for i, block in enumerate(doc["blocks"]):
        block["arms"][A]["best_metric"] = 10.25
        block["arms"][B]["best_metric"] = 9.7 if i % 2 else 20.65
    report = check(doc)
    row = report["comparisons"][0]
    assert row["mann_whitney_min_p"] == row["independent_min_p"]
    if design == "independent":
        # All A values lie between the two equally populated B groups:
        # identical mean ranks despite a large difference in means.
        assert report["verdict"] == "POWERED"
    for data in p.render(report).values():
        assert (
            b"sign flip of summed deltas"
            if design == "paired"
            else b"label permutation of the difference in means"
        ) in data
        assert b"Mann-Whitney can have far less power" in data
        assert b"Skewed mean-zero deltas can inflate sign-flip false positives" in data
        assert b"conditional on this count" in data
        assert b"floor(total blocks times pilot nonzero share)" in data
        assert b"Independent sizes assume the pilot tie pattern" in data
        assert b"pilot estimates; plan spare blocks" in data
        assert b"predeclared_range" in data and b"false declaration cannot be detected" in data
    assert "Pilot span: 12" in p.render(report)["POWER.md"].decode()


def test_predeclared_support_not_observed_span() -> None:
    doc = pilot(40, pilot_span=2.36)
    for i, block in enumerate(doc["blocks"]):
        block["arms"][B]["best_metric"] = 2.15 + 0.05 * (i % 5)
    assert check(doc)["verdict"] == "POWERED"
    doc["pilot_span_basis"] = "unknown"
    with pytest.raises(ValueError):
        check(doc)
    del doc["pilot_span_basis"]
    assert check(doc)["verdict"] == "INCOMPLETE"
    doc["pilot_span_basis"] = "observed_range"
    report = check(doc)
    assert report["verdict"] == "INCOMPLETE" and report["projection"] is None
    assert report["reasons"] == ["span_not_predeclared"]
    assert b"observed_range" in p.render(report)["POWER.md"]
    doc.update(pilot_span_basis="predeclared_range", pilot_span=63)
    assert check(doc)["verdict"] == "UNDERPOWERED"
    for mde in (3, 1000):
        rejected = check(pilot(6, target_mde=mde))
        assert rejected["verdict"] == "REFUSED" and rejected["reasons"] == ["target_exceeds_span"]
    assert check(pilot(20, target_mde=1))["verdict"] == "POWERED"


def test_size_reproduces_with_pilot_tie_pattern() -> None:
    def tied(n: int) -> Row:
        doc = pilot(n)
        for i, block in enumerate(doc["blocks"]):
            if i % 5 >= 3:
                block["arms"][B]["best_metric"] = 0
        return check(doc)

    report = tied(20)
    assert report["verdict"] == "UNDERPOWERED"
    row = report["comparisons"][0]
    size = report["required_common_blocks"]
    assert size == row["required_blocks"] == 25 and row["usable_at_required"] == 15
    assert row["power_at_required"] == p.power(15, Fraction(1, 20), True, 8535)
    # Every nonzero delta is +1, so six usable pairs (10 total) suffice.
    assert row["observed_plugin"]["required_blocks"] == 10
    assert row["observed_plugin"]["projection"]["A"]["episodes"] == 20000
    assert report["projection"] == row["projection"]
    assert report["projection"]["A"]["episodes"] == size * 2000
    assert report["projection"]["B"]["usd"] == Fraction(75, 2)
    assert tied(size)["verdict"] == "POWERED"


def _signed_pairs(positive: int, negative: int, ties: int) -> Row:
    doc = pilot(positive + negative + ties, target_mde=0.5)
    for i, block in enumerate(doc["blocks"]):
        block["arms"][A]["best_metric"] = int(positive <= i < positive + negative)
        block["arms"][B]["best_metric"] = int(i < positive)
    return check(doc)


def test_ties_cannot_dilute_the_paired_variance() -> None:
    report = _signed_pairs(24, 8, 96)
    assert report["verdict"] == "UNDERPOWERED" and report["required_common_blocks"] is None
    row = report["comparisons"][0]
    assert row["blocks"] == 128 and row["nonzero"] == 32
    assert row["mean_second_minus_first"] == Fraction(1, 8)
    assert row["estimand_mean"] == Fraction(1, 2)
    assert row["sample_variance"] == Fraction(24, 31) and row["variance_upper"] == 1
    # Exact alternative: +/-1 with conditional mean .5, rejecting at <=9 or >=23.
    exact = p.power(32, Fraction(1, 20), True, 7500)
    assert round(float(exact), 10) == 0.7366590716
    assert row["target_effect_power"] <= exact < report["target_power"]
    assert b"Mean delta among nonzero pairs" in p.render(report)["POWER.md"]
    # Adding ties changes total blocks, never the conditional evidence.
    untied = _signed_pairs(24, 8, 0)["comparisons"][0]
    for key in (
        "estimand_mean",
        "sample_variance",
        "variance_upper",
        "q",
        "target_effect_power",
        "minimum_detectable_effect_squared",
    ):
        assert row[key] == untied[key]
    assert row["observed_plugin"]["power"] == untied["observed_plugin"]["power"]


@pytest.mark.parametrize("nonzero", [0, 1])
def test_too_few_nonzero_pairs_use_the_variance_cap(nonzero: int) -> None:
    report = _signed_pairs(nonzero, 0, 20 - nonzero)
    row = report["comparisons"][0]
    assert report["verdict"] == "UNDERPOWERED" and row["variance_upper"] == 1
    assert row["sample_variance"] is None and row["observed_plugin"] is None
    assert row["estimand_mean"] == (1 if nonzero else None)
    assert p.render(report)


def test_every_comparison_must_pass_and_every_arm_must_match() -> None:
    doc = pilot(30, True)
    for i, block in enumerate(doc["blocks"]):
        block["arms"][B]["best_metric"] = 1
        block["arms"][C]["best_metric"] = int(i >= 18)
    report = check(doc)
    assert report["verdict"] == "UNDERPOWERED"
    # AC has 12 nonzero pairs. BC has 18, all -1, and ties add no variance.
    assert [row["nonzero"] for row in report["comparisons"]] == [30, 12, 18]
    assert [row["sufficient"] for row in report["comparisons"]] == [True, False, True]
    doc["blocks"][2]["arms"][C]["spend_usd"] = 1.03
    assert check(doc)["reasons"] == ["unmatched_block_spend"]


def test_unsupported_and_incomplete_declarations() -> None:
    assert check(pilot(stopping="adjusted"))["verdict"] == "REFUSED"
    doc = pilot()
    del doc["blocks"][0]["seed"]
    assert check(doc)["verdict"] == "INCOMPLETE"
    doc = pilot()
    for block in doc["blocks"]:
        for arm in block["arms"].values():
            arm["episodes"] = 0
    assert check(doc)["verdict"] == "INCOMPLETE"
    doc = pilot()
    doc["blocks"][0]["arms"][A]["spend_basis"] = "router_total_pending"
    assert check(doc)["verdict"] == "INCOMPLETE"


def test_independent_equal_scores_still_count() -> None:
    doc = pilot(design="independent")
    doc["blocks"][0]["arms"][B]["best_metric"] = 0
    row = check(doc)["comparisons"][0]
    assert row["nonzero"] == 19
    assert row["target_effect_power"] == p.power(20, Fraction(1, 20), False, int(row["q"] * p.GRID))


def _binary_pattern(design: str, blocks: int, period: int, different: int, sign: int = 1) -> Row:
    doc = pilot(blocks, design=design)
    for i, block in enumerate(doc["blocks"]):
        block["arms"][B]["best_metric"] = sign * int(i % period < different)
    return check(doc)


def test_independent_resolution_limits_planned_sizes() -> None:
    for sign in (-1, 1):
        for period, required in ((10, 60), (5, 30)):
            report = _binary_pattern("independent", 20, period, 1, sign)
            assert report["verdict"] == "UNDERPOWERED"
            row = report["comparisons"][0]
            assert (
                row["target_effect_power"] >= report["target_power"]
                and not row["independent_resolution"]
            )
            assert report["required_common_blocks"] == row["required_blocks"] == required
            assert report["projection"]["A"]["episodes"] == 2000 * required
            assert report["projection"]["B"]["usd"] == Fraction(3 * required, 2)
            assert _binary_pattern("independent", required, period, 1, sign)["verdict"] == "POWERED"
        # The incomplete last period makes 5/21, not 1/5. Keeping those five
        # extremes at 21 already suffices; at 20 only four are guaranteed.
        partial = _binary_pattern("independent", 21, 5, 1, sign)
        assert partial["verdict"] == "POWERED" and partial["required_common_blocks"] == 21
        assert partial["comparisons"][0]["independent_min_p"] == Fraction(51, 1066)


def test_stretch_rounds_both_tails_toward_the_central_tie() -> None:
    pool = list(map(Fraction, [-1, -1, 0, 0, 0, 0, 0, 0, 0, 1]))
    tails = p._central_tie(pool)
    for k in range(1, 26):
        lower, upper = 2 * k // 5, k // 5
        stretched = (
            [Fraction(-1)] * lower + [Fraction(0)] * (2 * k - lower - upper) + [Fraction(1)] * upper
        )
        assert p._projected_floor(5, tails, k) == p.rank_floor(stretched)
        assert p._projected_floor(5, (tails[1], tails[0]), k) == p.rank_floor(stretched)


@pytest.mark.parametrize("design", ["paired", "independent"])
def test_replicated_binary_pilots_reach_target(design: str) -> None:
    # Sweep every nonempty binary share through period ten. Round up to a
    # complete period so the replication has exactly the same empirical mix.
    for period in range(1, 11):
        for different in range(1, period + 1):
            report = _binary_pattern(design, period, period, different)
            required = report["required_common_blocks"]
            if design == "paired" and different == 1 and period >= 9:
                # The first passing 15 usable pairs would take 135 or 150 blocks.
                assert required is None
                continue
            assert required is not None
            repeated = ((required + period - 1) // period) * period
            result = _binary_pattern(design, repeated, period, different)
            assert result["verdict"] == "POWERED", (period, different, required, repeated)
