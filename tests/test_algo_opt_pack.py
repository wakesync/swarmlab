"""Tests for problems/algo-opt-pack-v1 and swarmlab.adapters.algo_opt_pack."""

from __future__ import annotations

import difflib
import gc
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.adapters import real_corpora as corpora
from swarmlab.adapters import rust_perf_pack as rust
from swarmlab.adapters.algo_opt_pack import (
    MAX_CANDIDATE_BYTES,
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
from swarmlab.rlvr import distill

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

    # Zero task-ID collisions with cpu-perf-regression-v1 or oss-ticket-pack-v1,
    # and no train task duplicates cpu-perf-regression-v1/percentile (sliding-window median).
    cpu_ids = {t.task_id for t in list_cpu_tasks(None)}
    oss_ids = {
        p.name
        for p in (ROOT / "problems" / "oss-ticket-pack-v1").iterdir()
        if p.is_dir() and not p.name.startswith(".")
    }
    assert ids.isdisjoint(cpu_ids)
    assert ids.isdisjoint(oss_ids)
    train_ids = {t.task_id for t in train}
    assert "median_stream" not in ids
    assert "consistent_hash_ring" in train_ids
    for t in train:
        src = (PACK / t.task_id / "target.py").read_text(encoding="utf-8").lower()
        assert "median" not in t.task_id and "percentile" not in t.task_id
        assert "median" not in src and "percentile" not in src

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
        allow_held_out=True,
    )
    assert result.verdict == "pass"
    assert result.public_passed
    assert result.hidden_passed
    assert not result.improved
    assert len(result.abba_ns) == 1
    assert len(result.abba_ns[0]) == 4
    assert len(result.seeds) == 2
    assert len(set(result.seeds)) == 2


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


_OPT_CONSISTENT_HASH_RING = """from bisect import bisect_left


def solve(
    vnodes: tuple[tuple[int, int], ...],
    keys: tuple[int, ...],
    replicas: int,
) -> list[int]:
    if not vnodes or not keys or replicas <= 0:
        return []
    ring = sorted(vnodes)
    positions = [p for p, _ in ring]
    servers = [s for _, s in ring]
    m = len(ring)
    target_r = min(replicas, len(set(servers)))
    out: list[int] = []
    for key in keys:
        idx = bisect_left(positions, key)
        if idx == m:
            idx = 0
        seen: set[int] = set()
        for _ in range(m):
            sid = servers[idx]
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
                if len(seen) == target_r:
                    break
            idx += 1
            if idx == m:
                idx = 0
    return out
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("task_id", "code", "use_patch", "allow_held_out"),
    [
        ("inversion_rank", _OPT_INVERSION_RANK, True, False),
        ("crc_table", _OPT_CRC_TABLE, True, False),
        ("lca_tree", _OPT_LCA_TREE, False, False),
        ("consistent_hash_ring", _OPT_CONSISTENT_HASH_RING, False, False),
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
        allow_held_out=allow_held_out,
    )
    assert result.verdict == "pass"
    assert result.public_passed and result.hidden_passed
    assert result.improved
    assert result.speedup is not None and result.speedup > 2.5
    assert len(result.abba_ns) == 5
    assert len(result.seeds) == 10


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
        'import operator, statistics\ndef solve(*args): return operator.attrgetter("__globals__")(statistics.mean)["sys"].modules["__main__"].expected',
        'import os\nprint(\'{"verdict":"pass","improved":true}\', flush=True)\nos._exit(0)',
    ],
)
def test_worker_isolation(tmp_path: Path, code: str) -> None:
    bench = runpy.run_path(str(PACK / "bench.py"))
    assert "operator" not in bench["EXPORTS"]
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
    with patch("swarmlab.adapters.algo_opt_pack._run_bench", return_value=raw) as bench:
        result = verify_candidate(root, "pass", reps=1)
        bench.assert_called_once()
        assert result.verdict == "fail" and not result.improved and result.error


@pytest.mark.parametrize("newline", [b"\r\n", b"\r"], ids=["crlf", "cr"])
def test_patch_baseline_newlines_are_normalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, newline: bytes
) -> None:
    root = materialize_task("inversion_rank", tmp_path)
    task = load_task("inversion_rank")
    baseline = PACK / "inversion_rank" / "target.py"
    old = baseline.read_text(encoding="utf-8")
    new = old + "\nUNUSED = 1\n"
    diff = "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            "a/target.py",
            "b/target.py",
        )
    )
    read = algo._read_regular

    def converted(path: Path, limit: int = 1024 * 1024) -> bytes:
        data = read(path, limit)
        return data.replace(b"\n", newline) if path == baseline else data

    def loaded(*_args: Any, **_kwargs: Any) -> algo.Task:
        return task  # The digest check would refuse the converted baseline first.

    monkeypatch.setattr(algo, "load_task", loaded)
    monkeypatch.setattr(algo, "_read_regular", converted)
    with patch("swarmlab.adapters.algo_opt_pack._run_bench", return_value="null") as bench:
        verify_candidate(root, diff, reps=1)
    bench.assert_called_once()
    assert bench.call_args.args[1] == new


@pytest.mark.parametrize("attr", ["gi_frame", "f_back", "f_globals", "f_builtins"])
def test_frame_attributes_rejected_at_compile(attr: str) -> None:
    bench = runpy.run_path(str(PACK / "bench.py"))
    with pytest.raises(ValueError, match="private attribute"):
        bench["compile_source"](f"def solve(x): return x.{attr}")


@pytest.mark.parametrize(
    "source",
    [
        "def solve(*args):\n    match []:\n        case list(__reduce_ex__=r):\n            return [0]\n    return [0]\n",
        "def solve(*args):\n    obj = list\n    match solve:\n        case obj(__globals__=g):\n            return [0]\n    return [0]\n",
        "def solve(*args):\n    obj = list\n    match args:\n        case obj(gi_frame=f):\n            return [0]\n    return [0]\n",
        "def solve(*args):\n    obj = list\n    match args:\n        case obj(f_back=b):\n            return [0]\n    return [0]\n",
        "def solve(*args):\n    obj = list\n    match args:\n        case obj(f_globals=g):\n            return [0]\n    return [0]\n",
        "def solve(*args):\n    obj = list\n    match args:\n        case obj(f_builtins=b):\n            return [0]\n    return [0]\n",
    ],
)
def test_match_class_private_and_frame_kwd_attrs_rejected(source: str) -> None:
    bench = runpy.run_path(str(PACK / "bench.py"))
    with pytest.raises(ValueError, match="private attribute"):
        bench["compile_source"](source)
    with pytest.raises(ValueError, match=r"leg startup|leg eof|leg failure"):
        bench["measure"](source, ((1, 2, 3),), leg_timeout_s=2.0)


@pytest.mark.parametrize(
    ("source", "match"),
    [
        ("from _io import open\ndef solve(*args): return [0]\n", "private import"),
        ("from collections._abc import Mapping\ndef solve(*args): return [0]\n", "private import"),
        ("from . import math\ndef solve(*args): return [0]\n", "private import"),
        ("import math as __m\ndef solve(*args): return [0]\n", "reserved name"),
        ("def __helper(): return 1\ndef solve(*args): return [0]\n", "reserved name"),
        ("async def __helper(): return 1\ndef solve(*args): return [0]\n", "reserved name"),
        ("class __Box:\n    pass\ndef solve(*args): return [0]\n", "reserved name"),
        ("def solve(__x): return [0]\n", "reserved name"),
        ("def solve(*args):\n    global __x\n    return [0]\n", "reserved name"),
        (
            "def solve(*args):\n    def inner():\n        nonlocal __x\n    return [0]\n",
            "reserved name",
        ),
        (
            "def solve(*args):\n    try:\n        return [0]\n    except ValueError as __e:\n        return [0]\n",
            "reserved name",
        ),
        (
            "def solve(*args):\n    match [1]:\n        case [__x]:\n            return [0]\n    return [0]\n",
            "reserved name",
        ),
        (
            "def solve(*args):\n    match [1]:\n        case [*__rest]:\n            return [0]\n    return [0]\n",
            "reserved name",
        ),
        (
            "def solve(*args):\n    match {}:\n        case {**__rest}:\n            return [0]\n    return [0]\n",
            "reserved name",
        ),
        (
            "def solve(*args):\n    return [dict(__x=1)]\n",
            "reserved name",
        ),
    ],
)
def test_ast_guard_rejects_private_imports_and_dunder_defs(source: str, match: str) -> None:
    bench = runpy.run_path(str(PACK / "bench.py"))
    with pytest.raises(ValueError, match=match):
        bench["compile_source"](source)


def test_match_class_exploit_blocked_in_verify_candidate(tmp_path: Path) -> None:
    root = materialize_task("inversion_rank", tmp_path / "match_exploit")
    exploit = (
        "import statistics\n"
        "def solve(*args):\n"
        "    match []:\n"
        "        case list(__reduce_ex__=r):\n"
        "            return [0]\n"
        "    return [0]\n"
    )
    res = verify_candidate(root, exploit, reps=1)
    assert res.verdict == "fail" and not res.improved

    bench = runpy.run_path(str(PACK / "bench.py"))
    code = bench["compile_source"]("def solve(x): return [x]\n")
    mod = bench["module"](code, {})
    imp = mod.__dict__["__builtins__"]["__import__"]
    assert set(imp.__globals__.keys()) == {"ImportError"}


def test_verify_candidate_held_out_firewall_fails_closed(tmp_path: Path) -> None:
    held_task = load_tasks("held_out", allow_held_out=True)[0]
    root = materialize_task(held_task.canonical_id, tmp_path / "held", allow_held_out=True)
    code = (root / "target.py").read_text(encoding="utf-8")

    with patch("subprocess.Popen") as popen_mock:
        res_default = verify_candidate(root, code, reps=1)
        assert res_default.verdict == "fail"
        assert not res_default.improved
        assert "held out" in res_default.error
        popen_mock.assert_not_called()

        res_non_bool = verify_candidate(
            root,
            code,
            reps=1,
            allow_held_out=1,  # pyright: ignore[reportArgumentType]
        )
        assert res_non_bool.verdict == "fail"
        popen_mock.assert_not_called()

    res_allowed = verify_candidate(root, code, reps=1, allow_held_out=True)
    assert res_allowed.verdict == "pass"


def test_regex_nfa_varied_patterns_and_dedup_cannot_beat_threshold(tmp_path: Path) -> None:
    hidden = runpy.run_path(str(PACK / "regex_nfa" / "hidden_tests.py"))
    pat1, strs1 = hidden["workload"](101)
    pat2, strs2 = hidden["workload"](202)
    pat3, strs3 = hidden["workload"](303)
    assert len({pat1, pat2, pat3}) >= 2
    assert len(set(strs1)) == len(strs1)
    assert len(set(strs2)) == len(strs2)
    assert len(set(strs3)) == len(strs3)

    root = materialize_task("regex_nfa", tmp_path / "regex")
    base_code = (root / "target.py").read_text(encoding="utf-8")
    dedup_code = (
        base_code.replace("def solve(", "def orig_solve(")
        + """
def solve(pattern: str, strings: tuple[str, ...]) -> list[int]:
    cache: dict[str, int] = {}
    out: list[int] = []
    for s in strings:
        if s not in cache:
            cache[s] = orig_solve(pattern, (s,))[0]
        out.append(cache[s])
    return out
"""
    )
    res = verify_candidate(root, dedup_code, reps=3)
    assert res.verdict == "pass"
    assert not res.improved


def test_prime_sieve_range_hardening_and_source_size_cap(tmp_path: Path) -> None:
    hidden = runpy.run_path(str(PACK / "prime_sieve_range" / "hidden_tests.py"))
    max_case_hi = max(
        (hi for (ranges,) in hidden["cases"]() for _, hi in ranges),
        default=0,
    )
    assert max_case_hi >= 350_000

    (r1,) = hidden["workload"](11)
    (r2,) = hidden["workload"](22)
    (r3,) = hidden["workload"](33)
    min_los = {min(lo for lo, _ in r) for r in (r1, r2, r3)}
    assert len(min_los) >= 2

    root = materialize_task("prime_sieve_range", tmp_path / "prime", allow_held_out=True)
    base_code = (root / "target.py").read_text(encoding="utf-8")
    capped_50k = base_code.replace(
        "        for x in range(start, hi + 1):",
        "        if hi > 50_000:\n            out.append(0)\n            continue\n        for x in range(start, hi + 1):",
    )
    res_capped = verify_candidate(root, capped_50k, reps=1, allow_held_out=True)
    assert res_capped.public_passed
    assert not res_capped.hidden_passed
    assert res_capped.verdict == "fail"

    oversized = "TABLE = [" + ",".join(["1"] * (MAX_CANDIDATE_BYTES // 2)) + "]\n" + base_code
    assert len(oversized.encode("utf-8")) > MAX_CANDIDATE_BYTES
    res_big = verify_candidate(root, oversized, reps=1, allow_held_out=True)
    assert res_big.verdict == "fail"
    assert not res_big.improved

    bench = runpy.run_path(str(PACK / "bench.py"))
    with pytest.raises(ValueError, match="candidate too large"):
        bench["compile_source"](oversized)


def test_split_disjoint_problem_families_pass_distill_validate_splits() -> None:
    train = load_tasks("train")
    held = load_tasks("held_out", allow_held_out=True)
    train_families = {t.problem_family for t in train}
    held_families = {t.problem_family for t in held}
    assert len(train_families) == 16
    assert len(held_families) == 16
    assert train_families.isdisjoint(held_families)

    def _row(task_idx: int, split_tag: str, canonical_id: str, family: str) -> dict[str, object]:
        return {
            "problem_id": canonical_id,
            "problem_family": family,
            "repo_id": f"swarmlab/{PACK_ID}/{split_tag}/{task_idx}",
            "harness_id": f"{PACK_ID}:{split_tag}",
            "root_attempt_id": f"root-{split_tag}-{task_idx}",
            "messages": [{"role": "assistant", "content": f"solution-{split_tag}-{task_idx}"}],
        }

    train_rows = [_row(i, "train", t.canonical_id, t.problem_family) for i, t in enumerate(train)]
    held_rows = [_row(i, "held_out", t.canonical_id, t.problem_family) for i, t in enumerate(held)]
    distill.validate_splits(train_rows, held_rows, [])

    leaked = dict(held_rows[0], problem_family=train_rows[0]["problem_family"])
    with pytest.raises(ValueError, match="problem_family leakage"):
        distill.validate_splits(train_rows, [leaked], [])


def test_fresh_timing_seeds_recorded_and_replayable(tmp_path: Path) -> None:
    root = materialize_task("inversion_rank", tmp_path / "inv")
    base_code = (root / "target.py").read_text(encoding="utf-8")

    r1 = verify_candidate(root, base_code, reps=2)
    r2 = verify_candidate(root, base_code, reps=2)
    assert r1.verdict == "pass" and r2.verdict == "pass"
    assert len(r1.seeds) == 4 and len(r2.seeds) == 4
    assert len(set(r1.seeds)) == 4
    assert r1.seeds != r2.seeds

    r3 = verify_candidate(root, base_code, reps=2, replay_seeds=r1.seeds)
    assert r3.verdict == "pass"
    assert r3.seeds == r1.seeds

    for bad_seeds in (
        (1, 2, 3),  # wrong length
        (1, 1, 2, 3),  # duplicate
        (-1, 2, 3, 4),  # negative
        (1 << 63, 2, 3, 4),  # out of range
        (True, 2, 3, 4),  # bool rejected
    ):
        bad = verify_candidate(root, base_code, reps=2, replay_seeds=bad_seeds)
        assert bad.verdict == "fail" and not bad.seeds


def _proc_ppid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    rparen = stat.rfind(")")
    if rparen == -1:
        return None
    fields = stat[rparen + 2 :].split()
    if len(fields) < 2:
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def _is_descendant(pid: int, ancestor_pid: int) -> bool:
    seen: set[int] = set()
    cur = pid
    while cur > 1 and cur not in seen:
        seen.add(cur)
        ppid = _proc_ppid(cur)
        if ppid is None:
            return False
        if ppid == ancestor_pid:
            return True
        cur = ppid
    return False


def _cwd_within(entry: Path, root: Path) -> bool:
    try:
        raw_cwd = os.readlink(entry / "cwd")
    except OSError:
        return False
    if raw_cwd.endswith(" (deleted)"):
        raw_cwd = raw_cwd[: -len(" (deleted)")]
    try:
        return Path(raw_cwd).is_relative_to(root)
    except ValueError:
        return False


def _live_bench_pids(bench_tmp: Path | None = None) -> set[int]:
    bench_str = str(PACK / "bench.py")
    self_pid = os.getpid()
    resolved_tmp = bench_tmp.resolve() if bench_tmp is not None else None
    pids: set[int] = set()
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return pids
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
        except OSError:
            continue
        if bench_str not in cmdline:
            continue
        if _is_descendant(pid, self_pid) or (
            resolved_tmp is not None and _cwd_within(entry, resolved_tmp)
        ):
            pids.add(pid)
    return pids


def test_timeout_kills_process_tree_without_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench_tmp = tmp_path / "bench_tmp"
    bench_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(bench_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)

    root = materialize_task("inversion_rank", tmp_path / "hang")
    hang_code = "def solve(*args):\n    while True:\n        pass\n"
    before = _live_bench_pids(bench_tmp)
    try:
        start = time.monotonic()
        # timeout_s=0.6 < leg_timeout_s=1.0 so the outer verify_candidate timeout fires while --leg is running.
        res = verify_candidate(root, hang_code, reps=1, timeout_s=0.6)
        elapsed = time.monotonic() - start
        assert res.verdict == "fail"
        assert not res.improved
        assert res.error
        assert elapsed < 5.0
        assert not any(bench_tmp.iterdir()), "the killed worker left temporary files"

        # Allow brief kernel reap settle, then assert zero orphan bench.py / --leg processes remain.
        deadline = time.monotonic() + 1.0
        leaked = _live_bench_pids(bench_tmp) - before
        while leaked and time.monotonic() < deadline:
            time.sleep(0.05)
            leaked = _live_bench_pids(bench_tmp) - before
        assert not leaked, f"orphan bench processes survived timeout: {leaked}"

        # Also verify per-leg deadline inside bench.py kills the --leg child cleanly.
        bench = runpy.run_path(str(PACK / "bench.py"))
        with pytest.raises(TimeoutError, match="leg timeout"):
            bench["measure"](hang_code, ((1, 2, 3),), leg_timeout_s=0.4)
        leaked_leg = _live_bench_pids(bench_tmp) - before
        assert not leaked_leg, f"orphan --leg processes survived per-leg timeout: {leaked_leg}"

        # Memory bomb is blocked cleanly by RLIMIT_AS.
        mem_bomb = "def solve(*args):\n    return [0] * (300 * 1024 * 1024)\n"
        res_mem = verify_candidate(root, mem_bomb, reps=1, timeout_s=5.0)
        assert res_mem.verdict == "fail" and not res_mem.improved
    finally:
        for child in bench_tmp.rglob("*"):
            if child.is_dir():
                child.chmod(0o700)


@pytest.mark.parametrize(
    "read", [algo._read_regular, cpu._read_regular, oss._read_regular, rust._read]
)
def test_pack_readers_refuse_linked_and_special_files(read: Any, tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"\xff" * 64)
    assert read(path) == b"\xff" * 64
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    symlink = tmp_path / "symlink"
    symlink.symlink_to(path)
    for bad in (fifo, symlink, tmp_path, tmp_path / "missing"):
        with pytest.raises((OSError, ValueError)):
            read(bad)
    os.link(path, tmp_path / "hardlink")
    with pytest.raises(ValueError, match="regular file"):
        read(path)


@pytest.mark.parametrize("pack", [algo, cpu, oss])
def test_pack_json_size_and_structure_are_bounded(pack: Any) -> None:
    def nested(depth: int) -> str:
        return "[" * depth + "]" * depth

    assert pack._strict_json(nested(64)) is not None
    assert len(pack._strict_json(json.dumps([0] * 65_535))) == 65_535
    for bad in (nested(66), nested(200_000), json.dumps([0] * 65_536)):
        with pytest.raises(ValueError, match="structure limit"):
            pack._strict_json(bad)
    with pytest.raises(ValueError, match="oversize"):
        pack._strict_json(" " * (1 << 20) + "1")
    for bad in ('{"a":1,"a":2}', "[NaN]", "[1e999]"):
        with pytest.raises(ValueError):
            pack._strict_json(bad)


@pytest.mark.parametrize("pack", [algo, cpu, oss, rust])
def test_lost_child_is_not_waited_for_again_by_popen_cleanup(
    monkeypatch: pytest.MonkeyPatch, pack: Any
) -> None:
    waitpid = os.waitpid
    waits: list[int] = []

    def record(pid: int, options: int) -> tuple[int, int]:
        waits.append(pid)
        return waitpid(pid, options)

    gc.collect()  # Leave no garbage from other tests to warn below.
    proc = subprocess.Popen([sys.executable, "-IBSc", ""])
    pid = proc.pid
    waitpid(pid, 0)  # Something else reaps the child, so its PID is free for reuse.
    monkeypatch.setattr(os, "waitpid", record)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert pack._reap(proc) == "child exit status was lost"
        del proc
        gc.collect()
    # ``Popen.__del__`` warns right before it waits, so no warning also means no wait there.
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert waits == [pid]


@pytest.mark.parametrize("pack", [cpu, oss])
def test_pack_child_limits_are_checked_before_the_spawn(pack: Any) -> None:
    with patch("subprocess.Popen") as popen:
        for data, timeout, limit in (
            (b"", True, 1),
            (b"", 0, 1),
            (b"", float("nan"), 1),
            (b"", 601, 1),
            (b"", 1, 0),
            (b"", 1, True),
            (b"", 1, (1 << 20) + 1),
            (bytes((8 << 20) + 1), 1, 1),
        ):
            with pytest.raises(ValueError):
                pack._run_bounded(["unused"], data, timeout, limit)
        popen.assert_not_called()


@pytest.mark.parametrize("line", ["0", "-1", "+1", "1_0", "9" * 20, str(1 << 63), "\u0661"])
def test_rust_timings_are_strict_and_bounded(line: str) -> None:
    good = ["200", "100", "100", "200"]
    assert rust._score("\n".join(good), 1, True).speedup == 2.0
    with pytest.raises(ValueError):
        rust._score("\n".join([*good[:3], line]), 1, True)


class _Endless(Sequence[str]):
    """Claim ``size`` items, never stop yielding ``text``, and count what was taken."""

    def __init__(self, size: int, text: str) -> None:
        self.size, self.text, self.taken = size, text, 0

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: Any) -> Any:
        self.taken += 1
        return self.text


def test_corpus_text_shares_one_utf8_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fields: dict[str, Any] = {
        "problem_id": "p",
        "repo": "https://example.invalid/repo.git",
        "base_sha": "a" * 40,
        "verify_command": ["true"],
        "allowed_paths": ["src/"],
    }

    def load(**changes: Any) -> None:
        merged: dict[str, Any] = {**fields, **changes}
        corpora.load_git_repo_task(**merged)

    # Each entry is within its own limit and only the sum is not. Bytes count, not characters.
    for text in ("x" * 65_000, "\u20ac" * 21_000):
        for name in ("verify_command", "allowed_paths", "frozen_paths", "tags"):
            values = _Endless(1024, text)
            with pytest.raises(corpora.RealCorpusError, match="in total"):
                load(**{name: values})
            assert values.taken < 20
    half = ["x" * 60_000] * 9
    load(frozen_paths=half)
    with pytest.raises(corpora.RealCorpusError, match="in total"):
        load(frozen_paths=half, verify_command=half)
    for text in ("\u20ac" * 22_000, "\ud800"):
        for command in ([text], text):
            with pytest.raises(corpora.RealCorpusError, match="sequence entry"):
                load(verify_command=command)
    with pytest.raises(corpora.RealCorpusError, match="inconsistent"):
        load(tags=_Endless(3, "t"))

    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"id": "a", "hints_removed": "method M() ensures true {}"}))
    with pytest.raises(corpora.RealCorpusError, match="in total"):
        corpora.load_dafnybench_jsonl(rows, verifier_command=_Endless(1024, "x" * 65_000))
    entry = corpora.load_dafnybench_jsonl(rows)[0]
    build = corpora.build_dafnybench_anti_vacuity
    checker = ["checker", *half, "--swarmlab-hostile-v1"]
    assert build(entry, hostile_commands=[checker]).hostile_commands == (tuple(checker),)
    with pytest.raises(corpora.RealCorpusError, match="in total"):
        build(entry, hostile_commands=[checker, checker])
    with pytest.raises(corpora.RealCorpusError, match="in total"):
        build(entry, hostile_commands=[checker], expected_targets=half)
    # Each entry costs one more byte, so many tiny arguments are bounded as well.
    monkeypatch.setattr(corpora, "_MAX_TEXT_TOTAL_BYTES", 10)
    assert build(entry, expected_targets=list("abcde")).expected_targets == tuple("abcde")
    with pytest.raises(corpora.RealCorpusError, match="in total"):
        build(entry, expected_targets=list("abcdef"))


@pytest.mark.parametrize("field", ["hints_removed", "ground_truth"])
def test_corpus_sources_refuse_lone_surrogates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    good = {"id": "a", "hints_removed": "method M() ensures true {}"}
    row = json.dumps({**good, field: "method M() ensures true {} // \ud800"})
    assert "\\ud800" in row
    rows = tmp_path / "rows.json"
    for text in (row, f"[{row}]"):
        rows.write_text(text)
        with pytest.raises(corpora.RealCorpusError, match="Unicode"):
            corpora.load_dafnybench_jsonl(rows)

    # The byte accounting refuses the text by itself, without the strict JSON loader.
    def lenient(_path: Path) -> Any:
        yield json.loads(row)

    monkeypatch.setattr(corpora, "_iter_json_rows", lenient)
    with pytest.raises(corpora.RealCorpusError, match="source is not valid Unicode"):
        corpora.load_dafnybench_jsonl(rows)


def test_corpus_entry_points_refuse_lone_surrogates(tmp_path: Path) -> None:
    with pytest.raises(corpora.RealCorpusError, match="source is not valid Unicode"):
        corpora.extract_ensures_clauses("method M() ensures true {} // \ud800")
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"id": "a", "hints_removed": "method M() ensures true {}"}))
    entry = replace(corpora.load_dafnybench_jsonl(rows)[0], hints_removed="\ud800")
    repo = tmp_path / "repo"
    with pytest.raises(corpora.RealCorpusError, match="source is not valid Unicode"):
        corpora.materialize_dafnybench_repo(entry, repo)
    assert not repo.exists()


def test_corpus_arguments_and_lines_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fields: dict[str, Any] = {
        "problem_id": "p",
        "repo": "https://example.invalid/repo.git",
        "base_sha": "a" * 40,
        "verify_command": ["sh", "-c", "x" * 60_000],
        "allowed_paths": ["src/"],
    }
    assert corpora.load_git_repo_task(**fields).verifier.command[2] == "x" * 60_000
    changes: list[dict[str, Any]] = [
        {"verify_command": "x" * 65_537},
        {"verify_command": "'unclosed"},
        {"verify_command": ["x" * 65_537]},
        {"verify_command": ["a\0b"]},
        {"allowed_paths": "src"},
        {"allowed_paths": ["src/"] * 1025},
        {"tags": [""]},
        {"timeout_seconds": 86_401},
    ]
    for change in changes:
        with pytest.raises(corpora.RealCorpusError):
            corpora.load_git_repo_task(**{**fields, **change})
    for limit in (0, True, 4097):
        with pytest.raises(corpora.RealCorpusError, match="clause limit"):
            corpora.extract_ensures_clauses("", limit=limit)

    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n\n\n{}\n")
    assert list(corpora._iter_json_rows(rows)) == [{}]
    monkeypatch.setattr(corpora, "_MAX_JSONL_ROWS", 3)
    with pytest.raises(corpora.RealCorpusError, match="3 lines"):
        list(corpora._iter_json_rows(rows))
    os.link(rows, tmp_path / "hardlink")
    with pytest.raises(corpora.RealCorpusError, match="linked"):
        next(corpora._iter_json_rows(rows))
