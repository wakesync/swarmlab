"""Policy search properties and fail-closed snapshot tests."""

import math
import os
import stat
import sys
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from swarmlab.rsi import policy_archive as pa
from swarmlab.rsi.policy_archive import Bounds, PolicyArchive, PolicyRecord, crossover, mutate


def _row(name: str, score: float, cost: float, turns: float, pack: str = "a") -> PolicyRecord:
    return PolicyRecord(
        policy={"name": name}, score=score, cost_usd=cost, mean_turns=turns, pack_profile=pack
    )


def _archive(*rows: PolicyRecord) -> PolicyArchive:
    archive = PolicyArchive()
    for row in rows:
        archive.add(row)
    return archive


_small = st.integers(0, 5)


@given(st.lists(st.tuples(st.integers(-2, 5), _small, _small, _small), max_size=35))
def test_frontier_matches_all_pairs(points: list[tuple[int, int, int, int]]) -> None:
    rows = [_row(str(name), s, c, t) for s, c, t, name in points]
    expected = {
        p
        for p in points
        if not any(
            q[0] >= p[0] and q[1] <= p[1] and q[2] <= p[2] and p[:3] != q[:3] for q in points
        )
    }
    forward = _archive(*rows)
    backward = _archive(*reversed(rows))
    frontier = forward.pareto_frontier()
    assert frontier == backward.pareto_frontier()
    assert forward.elites(cheap_usd=2, fast_turns=3) == backward.elites(cheap_usd=2, fast_turns=3)
    assert len(frontier) == len(expected)
    assert {
        (r.score, r.cost_usd, r.mean_turns, int(str(r.policy["name"]))) for r in frontier
    } == expected


def test_niches_and_global_tradeoffs_are_independent() -> None:
    low = _row("low", 1, 0, 0)
    edge = _row("edge", 2, 1, 3)
    tie = _row("tie", 2, 1, 3)
    deep = _row("deep", 3, 2, 5)
    dominated = _row("other", 0, 1, 3, "b")
    archive = _archive(tie, deep, edge, low, dominated)
    assert not archive.add(edge)
    assert archive.pareto_frontier() == (deep, edge, tie, low)
    assert archive.elites(cheap_usd=1, fast_turns=3) == {
        ("a", "fast", "cheap"): edge,
        ("a", "deep", "expensive"): deep,
        ("b", "fast", "cheap"): dominated,
    }
    with pytest.raises(ValueError):
        archive.elites(cheap_usd=math.nan, fast_turns=1)


def test_dict_snapshots_do_not_alias() -> None:
    policy = {"flags": [True]}
    archive = PolicyArchive()
    archive.add({"policy": policy, "score": 1, "cost_usd": 0, "mean_turns": 2, "pack_profile": "x"})
    policy["flags"].clear()
    archive.records()[0].policy.clear()
    assert archive.records()[0].policy == {"flags": [True]}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cost_usd", -1),
        ("mean_turns", -1),
        ("score", True),
        ("score", math.nan),
        ("mean_turns", math.inf),
        ("score", "1"),
        ("pack_profile", ""),
        ("policy", {"x": [math.inf]}),
        ("extra", 0),
    ],
)
def test_invalid_rows(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        PolicyArchive().add({**_row("x", 1, 2, 3).model_dump(), field: value})


@given(
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.floats(allow_nan=False, allow_infinity=False),
)
def test_bounded_variation(seed: int, a: float, b: float) -> None:
    left: dict[str, object] = {"n": 1, "f": a, "flag": True, "other": ["x"]}
    right: dict[str, object] = {"f": b, "flag": False, "n": 8, "other": ["y"]}
    bounds: Bounds = {"f": (min(a, b), max(a, b)), "n": (1, 8), "flag": (False, True)}
    reverse = dict(reversed(list(bounds.items())))
    mutation = mutate(left, bounds, seed=seed)
    cross = crossover(left, right, bounds, seed=seed)
    assert mutation == mutate(left, reverse, seed=seed)
    assert cross == crossover(left, right, reverse, seed=seed)
    for child in (mutation, cross):
        assert child.keys() == left.keys()
        assert child["other"] == ["x"] and child["other"] is not left["other"]
        for key, (lo, hi) in bounds.items():
            value = child[key]
            assert type(value) is type(left[key])
            assert isinstance(value, (int, float)) and lo <= value <= hi
            assert cross[key] in (left[key], right[key])


def test_variation_explores_both_parents_and_extreme_ranges() -> None:
    maximum = sys.float_info.max
    bounds: Bounds = {"a": (False, True), "b": (0, 1), "c": (-maximum, maximum)}
    left = {"a": False, "b": 0, "c": -maximum}
    right = {"a": True, "b": 1, "c": maximum}
    children = [crossover(left, right, bounds, seed=i) for i in range(20)]
    assert any(child["a"] is True and child["b"] == 0 for child in children)
    assert any(child["a"] is False and child["b"] == 1 for child in children)
    assert -maximum < cast(float, mutate(left, {"c": bounds["c"]}, seed=7)["c"]) < maximum


@pytest.mark.parametrize(
    ("value", "bounds"),
    [
        (True, {"v": (0, 1)}),
        (1, {"v": (0.0, 2.0)}),
        (1.0, {"v": (0, 2)}),
        (1, {"v": (2, 3)}),
        (1, {"v": (2, 0)}),
        (1.0, {"v": (0.0, math.inf)}),
        (math.nan, {"v": (0.0, 2.0)}),
        (1, {"missing": (0, 2)}),
    ],
)
def test_invalid_variation(value: object, bounds: Bounds) -> None:
    with pytest.raises(ValueError):
        mutate({"v": value}, bounds, seed=1)
    with pytest.raises(ValueError):
        crossover({"v": value}, {"v": value}, bounds, seed=1)


def test_parent_schema_and_second_parent_bounds() -> None:
    for right in ({"n": True}, {"n": 1.0}, {}, {"n": 1, "x": 1}, {"n": 2}):
        with pytest.raises(ValueError):
            crossover({"n": 1}, right, {"n": (0, 1)}, seed=1)


def test_atomic_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "policies.jsonl"
    PolicyArchive().save(path)
    assert PolicyArchive.load(path).records() == ()
    first = _row("δ", 1, 3, 4)
    second = _row("β", 2, 1, 3)
    archive = _archive(first, second)
    events: list[str] = []
    sync = os.fsync

    def observe(fd: int) -> None:
        events.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        sync(fd)

    monkeypatch.setattr(os, "fsync", observe)
    archive.save(path)
    assert events == ["file", "directory"]
    original = path.read_bytes()
    restored = PolicyArchive.load(path)
    assert restored.records() == archive.records()
    assert restored.pareto_frontier() == (second,)
    restored.save(path)
    assert path.read_bytes() == original
    _archive(second, first).save(path)
    assert path.read_bytes() == original

    def fail(fd: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="sync failed"):
        PolicyArchive().save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_corruption_rejected(tmp_path: Path) -> None:
    path = tmp_path / "snapshot"
    _archive(_row("a", 1, 2, 3), _row("b", 2, 3, 4)).save(path)
    data = path.read_bytes()
    header, a, b = data.splitlines(keepends=True)
    for bad in (
        b"",
        data[:-1],
        header + a,
        header + b + a,
        header + a + a,
        data + b"{}\n",
        header + b"\xff\n",
        data.replace(b'"score":1', b'"score":9'),
        data.replace(b'"score":1', b'"score":NaN'),
        data.replace(b'"score":1', b'"score":9,"score":1'),
    ):
        assert bad != data
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="policy archive"):
            PolicyArchive.load(path)


def test_limits_and_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "snapshot"
    _archive(_row("a", 1, 2, 3), _row("b", 2, 3, 4)).save(path)
    link = tmp_path / "link"
    link.symlink_to(path)
    for operation in (PolicyArchive.load, PolicyArchive().save):
        with pytest.raises(ValueError, match="symlink"):
            operation(link)
    monkeypatch.setattr(pa, "_MAX_ROWS", 1)
    with pytest.raises(ValueError, match="line 3"):
        PolicyArchive.load(path)
    monkeypatch.setattr(pa, "_MAX_LINE", 16)
    with pytest.raises(ValueError, match="header"):
        PolicyArchive.load(path)
    monkeypatch.setattr(pa, "_MAX_BYTES", 10)
    with pytest.raises(ValueError, match="size limit"):
        PolicyArchive.load(path)


def test_preserve_numeric_types_and_precision(tmp_path: Path) -> None:
    path = tmp_path / "policies.jsonl"
    archive = PolicyArchive()
    for value in (True, 1, 1.0):
        assert archive.add(
            PolicyRecord(
                policy={"v": value}, score=2**53 + 1, cost_usd=0, mean_turns=1, pack_profile="a"
            )
        )
    archive.add(_row("lower", 2**53, 0, 1))
    archive.save(path)
    frontier = PolicyArchive.load(path).pareto_frontier()
    assert len(frontier) == 3
    assert {type(r.policy["v"]) for r in frontier} == {bool, int, float}


def test_multidigit_order() -> None:
    archive = PolicyArchive()
    for cost, turns in ((9, 1), (10, 1), (9, 10), (9, 9)):
        archive.add(
            {"policy": {}, "score": 1, "cost_usd": cost, "mean_turns": turns, "pack_profile": "a"}
        )
    assert [(r.cost_usd, r.mean_turns) for r in archive.pareto_frontier()] == [(9, 1)]
    assert [(r.cost_usd, r.mean_turns) for r in archive.records()] == [
        (9, 1),
        (9, 9),
        (9, 10),
        (10, 1),
    ]


def test_seeds_explore_local_neighborhood() -> None:
    bounds: Bounds = {"n": (1, 3), "b": (False, True)}
    parent = {"n": 2, "b": False}
    kids = [mutate(parent, bounds, seed=i) for i in range(60)]
    # Both directions, both boolean values, and either key left unselected.
    assert {(k["n"], k["b"]) for k in kids} == {
        (1, False),
        (3, False),
        (2, True),
        (1, True),
        (3, True),
    }
    for i in range(60):
        wide: Bounds = {"n": (0, 100), "f": (0.0, 1.0)}
        left = mutate({"n": 10, "f": 0.1}, wide, seed=i)
        right = mutate({"n": 90, "f": 0.9}, wide, seed=i)
        assert left != right
        assert 0 <= cast(int, left["n"]) <= 30 and 70 <= cast(int, right["n"]) <= 100
        assert 0 <= cast(float, left["f"]) <= 0.31 and 0.69 <= cast(float, right["f"]) <= 1
    assert mutate({"n": 0}, {"n": (0, 1)}, seed=1) == {"n": 1}
    assert mutate({"n": 1}, {"n": (0, 1)}, seed=1) == {"n": 0}
    assert mutate({"b": True}, {"b": (False, True)}, seed=1) == {"b": False}
    fixed = {"n": 2, "f": 0.5, "b": True}
    assert mutate(fixed, {"n": (2, 2), "f": (0.5, 0.5), "b": (True, True)}, seed=1) == fixed
    assert mutate(fixed, {}, seed=1) == fixed


def test_metric_identity_and_snapshot_order(tmp_path: Path) -> None:
    a = _row("p", 1, 2, 3)
    b = _row("p", 1.0, 2.0, 3.0)
    path = tmp_path / "archive"
    archive = _archive(a)
    assert not archive.add(b)
    archive.save(path)
    original = path.read_bytes()
    _archive(b, a).save(path)
    assert path.read_bytes() == original
    assert PolicyArchive.load(path).records() == (a,)


def test_add_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = _row("a", 1, 2, 3), _row("b", 1, 2, 3)
    size = len(pa.canonical_json_bytes(first)) + 1
    archive = PolicyArchive()
    monkeypatch.setattr(pa, "_MAX_LINE", size - 1)
    with pytest.raises(ValueError, match="limit"):
        archive.add(first)
    monkeypatch.setattr(pa, "_MAX_LINE", size)
    monkeypatch.setattr(pa, "_MAX_BYTES", 2 * size - 1)
    assert archive.add(first)
    assert not archive.add(first)
    with pytest.raises(ValueError, match="limit"):
        archive.add(second)
    monkeypatch.setattr(pa, "_MAX_BYTES", 2 * size)
    assert archive.add(second)
    with pytest.raises(ValueError, match="cutoffs"):
        archive.elites(cheap_usd=-1, fast_turns=1)


def test_load_flags_and_parent_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "snapshot"
    PolicyArchive().save(path)
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    for operation in (PolicyArchive.load, PolicyArchive().save):
        with pytest.raises(ValueError, match="symlink"):
            operation(link / path.name)
    real_open = os.open
    flags_seen: list[int] = []

    def observe(target: Path, flags: int) -> int:
        flags_seen.append(flags)
        return real_open(target, flags)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", observe)
        PolicyArchive.load(path)
    assert flags_seen[0] & os.O_NOFOLLOW
    assert flags_seen[0] & os.O_NONBLOCK
