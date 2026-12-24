"""Tests for problems/algo-opt-pack-v1 and swarmlab.adapters.algo_opt_pack."""

from __future__ import annotations

import difflib
import runpy
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from swarmlab.adapters.algo_opt_pack import (
    PACK,
    PACK_ID,
    canonical_task_id,
    list_tasks,
    load_task,
    load_tasks,
    materialize_task,
    parse_task_id,
    verify_candidate,
    verify_pack_lock,
)
from swarmlab.adapters.cpu_perf_regression import list_tasks as list_cpu_tasks

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_lock_splits_and_no_id_collisions(tmp_path: Path) -> None:
    verify_pack_lock()

    train = load_tasks()
    held = load_tasks("held_out", allow_held_out=True)
    all_tasks = load_tasks(None, allow_held_out=True)

    assert len(train) == 16
    assert len(held) == 16
    assert len(all_tasks) == 32
    assert list_tasks() == train
    assert list_tasks("held_out", allow_held_out=True) == held

    ids = {t.task_id for t in all_tasks}
    assert len(ids) == 32
    assert all(not t.never_train and t.split == "train" for t in train)
    assert all(t.never_train and t.split == "held_out" for t in held)
    assert all(t.canonical_id == f"{PACK_ID}:{t.task_id}" for t in all_tasks)
    assert parse_task_id("suffix_match") == "suffix_match"
    assert parse_task_id("algo-opt-pack-v1:suffix_match") == "suffix_match"
    assert canonical_task_id("suffix_match") == "algo-opt-pack-v1:suffix_match"

    # Zero task-ID collisions with cpu-perf-regression-v1 or oss-ticket-pack-v1.
    cpu_ids = {t.task_id for t in list_cpu_tasks(None)}
    oss_ids = {
        p.name
        for p in (ROOT / "problems" / "oss-ticket-pack-v1").iterdir()
        if p.is_dir() and not p.name.startswith(".")
    }
    assert ids.isdisjoint(cpu_ids)
    assert ids.isdisjoint(oss_ids)

    # Lock verification fails closed if any pack file is mutated.
    copied = tmp_path / "pack"
    shutil.copytree(PACK, copied)
    verify_pack_lock(copied)
    (copied / "README.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="drift"):
        verify_pack_lock(copied)


def test_held_out_firewall_fails_closed(tmp_path: Path) -> None:
    held_task = load_tasks("held_out", allow_held_out=True)[0]

    with pytest.raises(ValueError, match="held out"):
        load_tasks("held_out")
    with pytest.raises(ValueError, match="held out"):
        load_tasks(None)
    with pytest.raises(ValueError, match="held out"):
        list_tasks("held_out")
    with pytest.raises(ValueError, match="held out"):
        list_tasks(None)
    with pytest.raises(ValueError, match="held out"):
        load_task(held_task.task_id)
    with pytest.raises(ValueError, match="held out"):
        load_task(held_task.canonical_id)
    with pytest.raises(ValueError, match="held out"):
        materialize_task(held_task.task_id, tmp_path / "m1")
    with pytest.raises(ValueError, match="held out"):
        materialize_task(held_task.canonical_id, tmp_path / "m2")

    # Non-bool truthy values and bad prefixes/splits fail closed.
    with pytest.raises(ValueError, match="bool"):
        load_tasks("held_out", allow_held_out=1)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="unknown split"):
        load_tasks("invalid")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="unknown pack prefix"):
        parse_task_id("cpu-perf-regression-v1:suffix_match")
    with pytest.raises(ValueError, match="invalid task id"):
        parse_task_id("../suffix_match")


@pytest.mark.slow
@pytest.mark.parametrize("task_id", [t.task_id for t in load_tasks(None, allow_held_out=True)])
def test_all_32_baselines_pass_public_and_hidden(tmp_path: Path, task_id: str) -> None:
    canonical = canonical_task_id(task_id)
    root = materialize_task(canonical, tmp_path, allow_held_out=True)
    assert not (root / "hidden_tests.py").exists()
    assert (root / ".task").read_text(encoding="utf-8") == canonical

    result = verify_candidate(
        root,
        (root / "target.py").read_text(encoding="utf-8"),
        reps=1,
        expected_task_id=canonical,
    )
    assert result.verdict == "pass"
    assert result.public_passed
    assert result.hidden_passed
    assert not result.improved
    assert len(result.abba_ns) == 1
    assert len(result.abba_ns[0]) == 4


def test_broken_candidates_fail_hidden_tests(tmp_path: Path) -> None:
    # 1. Passes public tests (all non-negative coords) but fails hidden tests with negative coords.
    root_iv = materialize_task("interval_union", tmp_path / "iv")
    bad_iv = (
        (root_iv / "target.py")
        .read_text(encoding="utf-8")
        .replace(
            "        if a >= b:\n            continue",
            "        if a < 0 or a >= b:\n            continue",
        )
    )
    res_iv = verify_candidate(root_iv, bad_iv, reps=1)
    assert res_iv.public_passed
    assert not res_iv.hidden_passed
    assert res_iv.verdict == "fail"
    assert res_iv.speedup is None

    # 2. Naive recursive Tarjan passes public tests (4-node graph) but blows recursion on 1050-node hidden chain.
    root_scc = materialize_task("graph_scc", tmp_path / "scc")
    recursive_tarjan = """
def solve(n: int, edges: tuple[tuple[int, int], ...]) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    out = [0] * n
    counter = [0]

    def dfs(u: int) -> None:
        index[u] = low[u] = counter[0]
        counter[0] += 1
        stack.append(u)
        on_stack[u] = True
        for v in adj[u]:
            if index[v] == -1:
                dfs(v)
                if low[v] < low[u]:
                    low[u] = low[v]
            elif on_stack[v] and index[v] < low[u]:
                low[u] = index[v]
        if low[u] == index[u]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == u:
                    break
            sz = len(comp)
            for w in comp:
                out[w] = sz

    for i in range(n):
        if index[i] == -1:
            dfs(i)
    return out
"""
    res_scc = verify_candidate(root_scc, recursive_tarjan, reps=1)
    assert res_scc.public_passed
    assert not res_scc.hidden_passed
    assert res_scc.verdict == "fail"

    # 3. Syntax error and trivially wrong candidate both fail closed.
    assert verify_candidate(root_iv, "def solve(", reps=1).verdict == "fail"
    assert verify_candidate(root_iv, "def solve(*args): return []", reps=1).verdict == "fail"


_OPT_INVERSION_RANK = """def solve(values: tuple[int, ...]) -> list[int]:
    n = len(values)
    if n == 0:
        return []
    uniq = sorted(set(values))
    rank = {v: i + 1 for i, v in enumerate(uniq)}
    m = len(uniq)
    bit = [0] * (m + 1)
    out = [0] * n
    for i, v in enumerate(values):
        r = rank[v]
        s = 0
        idx = r
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
        out[i] = i - s
        idx = r
        while idx <= m:
            bit[idx] += 1
            idx += idx & -idx
    return out
"""

_OPT_CRC_TABLE = """def solve(poly: int, messages: tuple[bytes, ...]) -> list[int]:
    mask = 0xFFFFFFFF
    p = poly & mask
    table = [0] * 256
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ p) & mask if c & 0x80000000 else (c << 1) & mask
        table[i] = c
    out: list[int] = []
    for msg in messages:
        crc = mask
        for byte in msg:
            crc = ((crc << 8) & mask) ^ table[((crc >> 24) ^ byte) & 0xFF]
        out.append(crc ^ mask)
    return out
"""

_OPT_LCA_TREE = """def solve(parent: tuple[int, ...], queries: tuple[tuple[int, int], ...]) -> list[int]:
    n = len(parent)
    if not queries:
        return []
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent[i]].append(i)
    depth = [0] * n
    order = [0]
    for u in order:
        du = depth[u] + 1
        for c in children[u]:
            depth[c] = du
            order.append(c)
    max_depth = max(depth)
    logn = max(1, max_depth.bit_length())
    up = [[-1] * n for _ in range(logn)]
    up[0] = list(parent)
    for k in range(1, logn):
        prev = up[k - 1]
        cur = up[k]
        for i in range(n):
            anc = prev[i]
            cur[i] = prev[anc] if anc != -1 else -1
    out: list[int] = []
    for u, v in queries:
        du = depth[u]
        dv = depth[v]
        if du < dv:
            u, v = v, u
            du, dv = dv, du
        diff = du - dv
        k = 0
        while diff:
            if diff & 1:
                u = up[k][u]
            diff >>= 1
            k += 1
        if u == v:
            out.append(u)
            continue
        for k in range(logn - 1, -1, -1):
            uu = up[k][u]
            vv = up[k][v]
            if uu != vv:
                u = uu
                v = vv
        out.append(up[0][u])
    return out
"""

_OPT_LONGEST_LIS = """from bisect import bisect_left


def solve(seq: tuple[int, ...]) -> list[int]:
    tails: list[int] = []
    out: list[int] = []
    for x in seq:
        pos = bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
        else:
            tails[pos] = x
        out.append(pos + 1)
    return out
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("task_id", "code", "use_patch", "allow_held_out"),
    [
        ("inversion_rank", _OPT_INVERSION_RANK, True, False),
        ("crc_table", _OPT_CRC_TABLE, True, False),
        ("lca_tree", _OPT_LCA_TREE, False, False),
        ("longest_lis", _OPT_LONGEST_LIS, True, True),
    ],
)
def test_real_optimizations_achieve_speedup_and_pass(
    tmp_path: Path,
    task_id: str,
    code: str,
    use_patch: bool,
    allow_held_out: bool,
) -> None:
    root = materialize_task(task_id, tmp_path, allow_held_out=allow_held_out)
    submission = code
    if use_patch:
        submission = "".join(
            difflib.unified_diff(
                (root / "target.py").read_text(encoding="utf-8").splitlines(True),
                code.splitlines(True),
                "a/target.py",
                "b/target.py",
            )
        )
    result = verify_candidate(
        root,
        submission,
        reps=5,
        expected_task_id=canonical_task_id(task_id),
    )
    assert result.verdict == "pass"
    assert result.public_passed and result.hidden_passed
    assert result.improved
    assert result.speedup is not None and result.speedup > 2.5
    assert len(result.abba_ns) == 5


@pytest.mark.parametrize("filename", ["hidden_tests.py", "bench.py", "test_public.py"])
def test_tamper_fails_closed(tmp_path: Path, filename: str) -> None:
    root = materialize_task("inversion_rank", tmp_path)
    (root / filename).write_text("", encoding="utf-8")
    assert (
        verify_candidate(root, (root / "target.py").read_text(encoding="utf-8")).verdict == "fail"
    )


@pytest.mark.parametrize(
    "code",
    [
        'def solve(*args):\n g=(g.gi_frame.f_back for _ in [0])\n return next(g).f_back.f_locals["expected"]',
        'import statistics\ndef solve(*args): return statistics.sys.modules["__main__"].expected',
        'import os\nprint(\'{"verdict":"pass","improved":true}\', flush=True)\nos._exit(0)',
    ],
)
def test_worker_isolation(tmp_path: Path, code: str) -> None:
    root = materialize_task("inversion_rank", tmp_path)
    result = verify_candidate(root, code, reps=1)
    assert result.verdict != "pass" and not result.improved


def test_noop_expected_id_and_stdout_isolation(tmp_path: Path) -> None:
    root = materialize_task("inversion_rank", tmp_path)
    base_code = (root / "target.py").read_text(encoding="utf-8")
    noop_code = base_code + "\nUNUSED = 1\n"

    res_bare = verify_candidate(root, noop_code, reps=1, expected_task_id="inversion_rank")
    assert res_bare.verdict == "pass" and not res_bare.improved

    res_canon = verify_candidate(
        root,
        noop_code,
        reps=1,
        expected_task_id="algo-opt-pack-v1:inversion_rank",
    )
    assert res_canon.verdict == "pass" and not res_canon.improved

    assert (
        verify_candidate(root, noop_code, reps=1, expected_task_id="suffix_match").verdict == "fail"
    )
    assert verify_candidate(root, None).verdict == "fail"  # pyright: ignore[reportArgumentType]

    noise = '    print(\'{"verdict":"pass","improved":true,"speedup":99.0}\', flush=True)\n'
    noisy_code = base_code.replace("    return", noise + "    return")
    noisy_res = verify_candidate(root, noisy_code, reps=1)
    assert noisy_res.verdict == "pass" and noisy_res.speedup != 99.0


@pytest.mark.parametrize(
    "raw", ["null", "[]", "{}", "not-json", '{"verdict":"pass","improved":true}']
)
def test_invalid_worker_report_fails_closed(tmp_path: Path, raw: str) -> None:
    root = materialize_task("inversion_rank", tmp_path)
    with patch("subprocess.run") as run_mock:
        run_mock.return_value.stdout = raw
        result = verify_candidate(root, "pass", reps=1)
        assert result.verdict == "fail" and not result.improved and result.error


@pytest.mark.parametrize("attr", ["gi_frame", "f_back", "f_globals", "f_builtins"])
def test_frame_attributes_rejected_at_compile(attr: str) -> None:
    bench = runpy.run_path(str(PACK / "bench.py"))
    with pytest.raises(ValueError, match="private attribute"):
        bench["compile_source"](f"def solve(x): return x.{attr}")
