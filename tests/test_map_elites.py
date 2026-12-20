"""Unit and property tests for Layer-0 deterministic MAP-Elites archive."""

from __future__ import annotations

import hashlib
import json
import math
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from swarmlab.core.map_elites import (
    ARCHIVE_SCHEMA_VERSION,
    DiffDescriptor,
    Direction,
    NicheArchive,
    NicheAxis,
    NicheConfig,
    NicheEntry,
    _sha256_hex,
    compute_niche_key,
    describe_unified_diff,
)


def _make_diff(files: list[tuple[str, int, int]]) -> str:
    """Build a valid git unified diff touching each `(path, removed, added)`."""
    chunks: list[str] = []
    for path, removed, added in files:
        chunks.append(f"diff --git a/{path} b/{path}")
        chunks.append(f"--- a/{path}")
        chunks.append(f"+++ b/{path}")
        chunks.append(f"@@ -1,{removed} +1,{added} @@")
        for i in range(removed):
            chunks.append(f"-old line {i}")
        for i in range(added):
            chunks.append(f"+new line {i}")
    return "\n".join(chunks) + ("\n" if chunks else "")


def _make_entry(
    attempt_id: str,
    path: str,
    metric: float,
    *,
    axis: NicheAxis = "path_scope",
    parent_attempt_id: str | None = None,
    step_added: int = 0,
    added: int = 4,
    removed: int = 2,
    extra_files: list[tuple[str, int, int]] | None = None,
    selections: int = 0,
    offspring_improvements: int = 0,
) -> NicheEntry:
    files = [(path, removed, added)]
    if extra_files:
        files.extend(extra_files)
    descriptor = describe_unified_diff(_make_diff(files), axis=axis)
    return NicheEntry(
        attempt_id=attempt_id,
        niche_key=descriptor.niche_key,
        metric=metric,
        parent_attempt_id=parent_attempt_id,
        descriptor=descriptor,
        selections=selections,
        offspring_improvements=offspring_improvements,
        step_added=step_added,
    )


# ---------------------------------------------------------------------------
# 1. Pure-Python SHA-256 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "abc",
        "0:att-1",
        "42:attempt-with-unicode-\u03bb-\u2600",
        "a" * 55,
        "a" * 56,
        "a" * 63,
        "a" * 64,
        "a" * 65,
        "a" * 128,
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
    ],
)
def test_pure_sha256_matches_hashlib(text: str) -> None:
    expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert _sha256_hex(text) == expected


# ---------------------------------------------------------------------------
# 2. Unified diff parser & DiffDescriptor
# ---------------------------------------------------------------------------


def test_describe_single_file_diff_ignores_headers_and_context() -> None:
    diff = """\
diff --git a/src/simd.rs b/src/simd.rs
index 1111111..2222222 100644
--- a/src/simd.rs
+++ b/src/simd.rs
@@ -1,4 +1,5 @@
 fn unchanged() {}
-fn old_impl() {
-    todo!();
-}
+fn fast_impl() {
+    // vectorized
+    let x = 1;
+}
\\ No newline at end of file
"""
    desc = describe_unified_diff(diff)
    assert desc.touched_paths == ("src/simd.rs",)
    assert desc.primary_path == "src/simd.rs"
    assert desc.primary_paths == ("src/simd.rs",)
    assert desc.churn_lines == 7
    assert desc.size_bucket == "tiny"
    assert desc.scope_bucket == "single_file"
    assert desc.niche_key == "src/simd.rs|single_file"


def test_describe_multi_file_and_primary_path_ranking_with_tie_break() -> None:
    diff = _make_diff(
        [
            ("src/zebra.rs", 5, 5),  # 10 churn
            ("src/alpha.rs", 5, 5),  # 10 churn (ties zebra -> alpha wins lexicographically)
            ("src/minor.rs", 1, 1),  # 2 churn
        ]
    )
    desc = describe_unified_diff(diff, max_primary_paths=2)
    assert desc.touched_paths == ("src/alpha.rs", "src/minor.rs", "src/zebra.rs")
    assert desc.primary_path == "src/alpha.rs"
    assert desc.primary_paths == ("src/alpha.rs", "src/zebra.rs")
    assert desc.churn_lines == 22
    assert desc.size_bucket == "small"
    assert desc.scope_bucket == "focused_multi"
    assert desc.niche_key == "src/alpha.rs|focused_multi"

    broad_diff = _make_diff(
        [
            ("a.rs", 1, 1),
            ("b.rs", 10, 10),
            ("c.rs", 2, 2),
            ("d.rs", 3, 3),
        ]
    )
    broad = describe_unified_diff(broad_diff, max_primary_paths=3)
    assert broad.scope_bucket == "broad"
    assert broad.primary_path == "b.rs"
    assert broad.primary_paths == ("b.rs", "d.rs", "c.rs")


def test_describe_dev_null_added_and_deleted_files() -> None:
    diff = """\
--- /dev/null
+++ b/src/created.py
@@ -0,0 +1,3 @@
+def hello():
+    return 1
+
--- a/src/removed.py
+++ /dev/null
@@ -1,5 +0,0 @@
-a = 1
-b = 2
-c = 3
-d = 4
-e = 5
"""
    desc = describe_unified_diff(diff)
    assert desc.touched_paths == ("src/created.py", "src/removed.py")
    assert desc.primary_path == "src/removed.py"
    assert desc.churn_lines == 8
    assert desc.scope_bucket == "focused_multi"


def test_describe_binary_file_headers_and_git_binary_patch() -> None:
    diff = """\
diff --git a/assets/logo.png b/assets/logo.png
index 0000000..1111111 100644
Binary files /dev/null and b/assets/logo.png differ
diff --git a/assets/old.bin b/assets/old.bin
deleted file mode 100644
Binary files a/assets/old.bin and /dev/null differ
diff --git a/assets/data.bin b/assets/data.bin
GIT binary patch
literal 12
TcmZQzU|<0R002M$0003100000
+not_a_real_text_line
-not_a_real_removal
"""
    desc = describe_unified_diff(diff)
    assert desc.touched_paths == ("assets/data.bin", "assets/logo.png", "assets/old.bin")
    assert desc.primary_path == "assets/data.bin"
    assert desc.churn_lines == 0
    assert desc.size_bucket == "tiny"
    assert desc.scope_bucket == "focused_multi"


def test_describe_paths_with_spaces_quotes_timestamps_and_ab_prefixes() -> None:
    diff = """\
diff --git a/dir with spaces/my file.py b/dir with spaces/my file.py
--- a/dir with spaces/my file.py\t2026-12-20 00:00:00 +0000
+++ b/dir with spaces/my file.py\t2026-12-20 00:01:00 +0000
@@ -1,1 +1,2 @@
-old
+new1
+new2
diff --git "a/quoted dir/sub file.py" "b/quoted dir/sub file.py"
--- "a/quoted dir/sub file.py"\t2026-12-20 00:00:00 +0000
+++ "b/quoted dir/sub file.py"\t2026-12-20 00:01:00 +0000
@@ -1,1 +1,1 @@
-x
+y
diff --git a/a/nested.py b/a/nested.py
--- a/a/nested.py
+++ b/a/nested.py
@@ -1,1 +1,1 @@
-1
+2
"""
    desc = describe_unified_diff(diff)
    assert desc.touched_paths == (
        "a/nested.py",
        "dir with spaces/my file.py",
        "quoted dir/sub file.py",
    )
    assert desc.primary_path == "dir with spaces/my file.py"
    assert desc.churn_lines == 7


def test_describe_hunk_lines_starting_with_triple_plus_or_minus() -> None:
    diff = """\
diff --git a/docs/sample.md b/docs/sample.md
--- a/docs/sample.md
+++ b/docs/sample.md
@@ -1,2 +1,2 @@
---- a/fake_deleted.py
-old
++++ b/fake_added.py
+new
"""
    desc = describe_unified_diff(diff)
    assert desc.touched_paths == ("docs/sample.md",)
    assert desc.churn_lines == 4


def test_describe_empty_diff_and_all_axes() -> None:
    for empty_text in ("", "   \n\t\n", "plain log line without diff headers\n"):
        desc = describe_unified_diff(empty_text)
        assert desc.touched_paths == ()
        assert desc.primary_path == "<empty>"
        assert desc.primary_paths == ()
        assert desc.churn_lines == 0
        assert desc.size_bucket == "tiny"
        assert desc.scope_bucket == "single_file"
        assert desc.niche_key == "<empty>|single_file"
        assert compute_niche_key(desc, "dir_scope") == "<empty>|single_file"

    nested = _make_diff([("src/core/heap.rs", 10, 10)])  # 20 churn -> small
    assert describe_unified_diff(nested, axis="path").niche_key == "src/core/heap.rs"
    assert describe_unified_diff(nested, axis="path_size").niche_key == "src/core/heap.rs|small"
    assert (
        describe_unified_diff(nested, axis="path_scope").niche_key == "src/core/heap.rs|single_file"
    )
    assert describe_unified_diff(nested, axis="dir_scope").niche_key == "src/core|single_file"

    root_file = _make_diff([("lib.rs", 1, 1)])
    root_desc = describe_unified_diff(root_file, axis="dir_scope")
    assert root_desc.niche_key == ".|single_file"
    axes: tuple[NicheAxis, ...] = ("path", "path_size", "path_scope", "dir_scope")
    for axis in axes:
        assert compute_niche_key(root_desc, axis) == (
            describe_unified_diff(root_file, axis=axis).niche_key
        )


@pytest.mark.parametrize(
    ("churn", "expected_bucket"),
    [
        (0, "tiny"),
        (15, "tiny"),
        (16, "small"),
        (60, "small"),
        (61, "medium"),
        (200, "medium"),
        (201, "large"),
    ],
)
def test_size_bucket_boundaries(churn: int, expected_bucket: str) -> None:
    diff = _make_diff([("src/par.rs", 0, churn)])
    desc = describe_unified_diff(diff, axis="path_size")
    assert desc.churn_lines == churn
    assert desc.size_bucket == expected_bucket
    assert desc.niche_key == f"src/par.rs|{expected_bucket}"


def test_describe_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="patch_diff"):
        describe_unified_diff(cast(str, 123))
    with pytest.raises(ValueError, match="axis"):
        describe_unified_diff("", axis=cast(NicheAxis, "invalid"))
    with pytest.raises(ValueError, match="max_primary_paths"):
        describe_unified_diff("", max_primary_paths=0)
    with pytest.raises(ValueError, match="max_primary_paths"):
        describe_unified_diff("", max_primary_paths=cast(int, True))


# ---------------------------------------------------------------------------
# 3. Elitist replacement, noise floor, min_delta, baseline, duplicates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_elitist_replacement_noise_floor_and_min_delta(direction: Direction) -> None:
    cfg = NicheConfig(axis="path_scope", max_niches=8, noise_floor_ratio=0.05, min_delta=2.0)
    archive = NicheArchive(direction=direction, config=cfg)

    base_metric = 100.0
    e0 = _make_entry("att-0", "src/simd.rs", base_metric, step_added=0)
    archive, res0 = archive.insert(e0)
    assert res0.accepted is True
    assert res0.replaced_attempt_id is None
    assert res0.is_global_best is True
    assert res0.reason == "new_niche"

    # Threshold = max(2.0, abs(100.0) * 0.05) = 5.0.
    # Exact boundary (100 - 5 = 95 for minimize, 100 + 5 = 105 for maximize) is NOT strictly better.
    boundary_metric = 95.0 if direction == "minimize" else 105.0
    e_boundary = _make_entry("att-boundary", "src/simd.rs", boundary_metric, step_added=1)
    archive2, res_b = archive.insert(e_boundary)
    assert archive2 is archive
    assert res_b.accepted is False
    assert res_b.reason == "below_improvement_threshold"
    assert res_b.is_global_best is False

    # Strictly better than threshold (94.99 vs 105.01) replaces incumbent.
    better_metric = 94.99 if direction == "minimize" else 105.01
    e_better = _make_entry(
        "att-1",
        "src/simd.rs",
        better_metric,
        parent_attempt_id="att-0",
        step_added=2,
    )
    archive, res1 = archive.insert(e_better)
    assert res1.accepted is True
    assert res1.replaced_attempt_id == "att-0"
    assert res1.is_global_best is True
    assert res1.reason == "replaced_incumbent"

    # Now test min_delta dominating noise_floor_ratio on a small metric (abs(10.0)*0.05 = 0.5 < 2.0).
    small_incumbent = _make_entry("att-small-0", "src/heap.rs", 10.0, step_added=3)
    archive, res_s0 = archive.insert(small_incumbent)
    assert res_s0.accepted is True

    within_min_delta = 8.0 if direction == "minimize" else 12.0
    e_small_reject = _make_entry("att-small-rej", "src/heap.rs", within_min_delta, step_added=4)
    _, res_s_rej = archive.insert(e_small_reject)
    assert res_s_rej.accepted is False
    assert res_s_rej.reason == "below_improvement_threshold"

    past_min_delta = 7.9 if direction == "minimize" else 12.1
    e_small_ok = _make_entry("att-small-ok", "src/heap.rs", past_min_delta, step_added=5)
    archive, res_s_ok = archive.insert(e_small_ok)
    assert res_s_ok.accepted is True
    assert res_s_ok.replaced_attempt_id == "att-small-0"


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_baseline_floor_rejection_and_override(direction: Direction) -> None:
    archive = NicheArchive(direction=direction, baseline_metric=50.0)

    worse = 50.1 if direction == "minimize" else 49.9
    e_worse = _make_entry("att-worse", "src/a.rs", worse)
    next_arch, res = archive.insert(e_worse)
    assert next_arch is archive
    assert res.accepted is False
    assert res.reason == "worse_than_baseline"

    # Equal to baseline is allowed (not strictly worse).
    e_equal = _make_entry("att-equal", "src/a.rs", 50.0)
    archive, res_eq = archive.insert(e_equal)
    assert res_eq.accepted is True

    # Explicit override permits worse-than-baseline insertion into a new niche.
    archive_override, res_ov = archive.insert(
        _make_entry("att-worse", "src/b.rs", worse),
        allow_worse_than_baseline=True,
    )
    assert res_ov.accepted is True
    assert "src/b.rs|single_file" in archive_override.entries


def test_duplicate_attempt_id_rejected_for_active_and_superseded() -> None:
    archive = NicheArchive(direction="minimize", config=NicheConfig(noise_floor_ratio=0.0))
    archive, r1 = archive.insert(_make_entry("att-1", "src/a.rs", 10.0, step_added=0))
    assert r1.accepted is True

    # Active duplicate rejected.
    same, r_dup = archive.insert(_make_entry("att-1", "src/b.rs", 1.0, step_added=1))
    assert same is archive
    assert r_dup.accepted is False
    assert r_dup.reason == "duplicate_attempt"

    # Replace att-1 with att-2, then attempt to replay att-1.
    archive, r2 = archive.insert(_make_entry("att-2", "src/a.rs", 5.0, step_added=2))
    assert r2.accepted is True
    assert r2.replaced_attempt_id == "att-1"

    same2, r_replay = archive.insert(_make_entry("att-1", "src/c.rs", 2.0, step_added=3))
    assert same2 is archive
    assert r_replay.accepted is False
    assert r_replay.reason == "duplicate_attempt"


def test_global_best_tie_breaking_deterministic() -> None:
    archive = NicheArchive(direction="minimize")
    archive, _ = archive.insert(_make_entry("att-b", "src/b.rs", 5.0, step_added=2))
    archive, _ = archive.insert(_make_entry("att-a", "src/a.rs", 5.0, step_added=2))
    archive, _ = archive.insert(_make_entry("att-c", "src/c.rs", 5.0, step_added=1))
    best = archive.global_best()
    assert best is not None
    # Earliest step_added (1) wins over step_added=2.
    assert best.attempt_id == "att-c"

    # Same step_added ties by attempt_id lexicographically.
    archive2 = NicheArchive(direction="maximize")
    archive2, _ = archive2.insert(_make_entry("att-z", "src/z.rs", 9.0, step_added=3))
    archive2, _ = archive2.insert(_make_entry("att-a", "src/a.rs", 9.0, step_added=3))
    best2 = archive2.global_best()
    assert best2 is not None
    assert best2.attempt_id == "att-a"


# ---------------------------------------------------------------------------
# 4. Capacity (max_niches) eviction policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_eviction_policy_evicts_worst_and_protects_global_best(direction: Direction) -> None:
    cfg = NicheConfig(max_niches=3, noise_floor_ratio=0.05, min_delta=0.0)
    archive = NicheArchive(direction=direction, config=cfg)

    if direction == "minimize":
        m_best, m_mid, m_worst = 10.0, 20.0, 40.0
        m_too_close = 38.0  # 40 - 40*0.05 = 38.0 (on boundary -> reject)
        m_better = 37.0  # beats worst (40.0) beyond noise floor
    else:
        m_best, m_mid, m_worst = 40.0, 20.0, 10.0
        m_too_close = 10.5  # 10 + 10*0.05 = 10.5 (on boundary -> reject)
        m_better = 11.0  # beats worst (10.0) beyond noise floor

    archive, _ = archive.insert(_make_entry("best", "src/best.rs", m_best, step_added=0))
    archive, _ = archive.insert(_make_entry("mid", "src/mid.rs", m_mid, step_added=1))
    archive, _ = archive.insert(_make_entry("worst", "src/worst.rs", m_worst, step_added=2))
    assert len(archive.entries) == 3

    # Candidate that does not strictly beat worst beyond noise floor is rejected.
    same, res_rej = archive.insert(_make_entry("cand-weak", "src/new1.rs", m_too_close))
    assert same is archive
    assert res_rej.accepted is False
    assert res_rej.reason == "archive_full"
    assert len(archive.entries) == 3

    # Candidate strictly beating worst evicts `worst`, never `best`.
    archive, res_evict = archive.insert(_make_entry("cand-good", "src/new2.rs", m_better))
    assert res_evict.accepted is True
    assert res_evict.reason == "evicted_worst_niche"
    assert res_evict.replaced_attempt_id == "worst"
    assert len(archive.entries) == 3
    assert "src/worst.rs|single_file" not in archive.entries
    assert "src/best.rs|single_file" in archive.entries
    assert "src/new2.rs|single_file" in archive.entries
    best_after = archive.global_best()
    assert best_after is not None
    assert best_after.attempt_id == "best"


def test_max_niches_one_never_evicts_global_best_for_other_niche() -> None:
    archive = NicheArchive(direction="minimize", config=NicheConfig(max_niches=1))
    archive, r1 = archive.insert(_make_entry("leader", "src/a.rs", 10.0))
    assert r1.accepted is True

    # Different niche cannot evict the sole global best.
    same, r2 = archive.insert(_make_entry("challenger", "src/b.rs", 1.0))
    assert same is archive
    assert r2.accepted is False
    assert r2.reason == "archive_full"

    # Same niche CAN replace the incumbent when improving.
    archive, r3 = archive.insert(_make_entry("upgrade", "src/a.rs", 5.0))
    assert r3.accepted is True
    assert r3.replaced_attempt_id == "leader"
    assert r3.is_global_best is True


# ---------------------------------------------------------------------------
# 5. Deterministic UCB parent selection & anti-collapse & immutability
# ---------------------------------------------------------------------------


def test_select_parents_anchors_global_best_and_prevents_collapse() -> None:
    cfg = NicheConfig(exploration_c=1.0)
    archive = NicheArchive(direction="minimize", config=cfg)
    archive, _ = archive.insert(_make_entry("leader", "src/simd.rs", 10.0, step_added=0))
    archive, _ = archive.insert(_make_entry("niche-b", "src/heap.rs", 12.0, step_added=1))
    archive, _ = archive.insert(_make_entry("niche-c", "src/par.rs", 14.0, step_added=2))

    # Initially all selections == 0: global best is slot 0, niche-b beats niche-c on rank fitness.
    initial = archive.select_parents(2, seed_step=0)
    assert [e.attempt_id for e in initial] == ["leader", "niche-b"]

    # Repeatedly select leader and niche-b; fresh niche-c MUST overtake over-selected niche-b.
    for _ in range(12):
        archive = archive.record_selection("leader")
        archive = archive.record_selection("niche-b")

    after_explore = archive.select_parents(2, seed_step=0)
    assert after_explore[0].attempt_id == "leader"  # global best still anchored at slot 0
    assert after_explore[1].attempt_id == "niche-c"  # under-explored niche rises!

    # Without reserve_global_best, under-explored niche-c can even overtake the heavily-selected leader.
    unreserved = archive.select_parents(1, seed_step=0, reserve_global_best=False)
    assert unreserved[0].attempt_id == "niche-c"


def test_select_parents_offspring_success_bonus_and_exclusions() -> None:
    archive = NicheArchive(direction="maximize", config=NicheConfig(exploration_c=1.0))
    archive, _ = archive.insert(_make_entry("leader", "src/a.rs", 100.0, step_added=0))
    archive, _ = archive.insert(_make_entry("productive", "src/b.rs", 80.0, step_added=1))
    archive, _ = archive.insert(_make_entry("stalled", "src/c.rs", 80.0, step_added=2))

    archive = archive.record_selection("productive", count=3)
    archive = archive.record_selection("stalled", count=3)
    archive = archive.record_offspring_outcome("productive", improved=True)
    archive = archive.record_offspring_outcome("productive", improved=True)
    archive = archive.record_offspring_outcome("stalled", improved=False)

    picks = archive.select_parents(3, seed_step=0)
    assert [e.attempt_id for e in picks] == ["leader", "productive", "stalled"]

    excluded = archive.select_parents(
        2,
        seed_step=0,
        exclude_attempt_ids=frozenset({"leader", "productive"}),
    )
    assert [e.attempt_id for e in excluded] == ["stalled"]
    assert archive.select_parents(0, seed_step=0) == ()

    # Unknown attempt_id recording is a safe no-op.
    assert archive.record_selection("does-not-exist") is archive
    assert archive.record_offspring_outcome("does-not-exist", improved=True) is archive


def test_select_parents_determinism_and_seed_step_tie_rotation() -> None:
    archive = NicheArchive(direction="minimize", config=NicheConfig(exploration_c=1.0))
    for name in ("att-1", "att-2", "att-3", "att-4"):
        archive, _ = archive.insert(_make_entry(name, f"src/{name}.rs", 10.0, step_added=0))

    # Same state + same seed_step produces identical order.
    first_call = archive.select_parents(4, seed_step=7, reserve_global_best=False)
    second_call = archive.select_parents(4, seed_step=7, reserve_global_best=False)
    assert first_call == second_call

    # Distinct seed_steps rotate ties cleanly across tied candidates.
    distinct_first_picks = {
        archive.select_parents(4, seed_step=step, reserve_global_best=False)[0].attempt_id
        for step in range(32)
    }
    assert len(distinct_first_picks) == 4

    # Even with reserve_global_best=True, slot 0 is fixed while slots 1..3 rotate ties.
    slot0_set = {archive.select_parents(4, seed_step=step)[0].attempt_id for step in range(20)}
    slot1_set = {archive.select_parents(4, seed_step=step)[1].attempt_id for step in range(20)}
    assert slot0_set == {"att-1"}
    assert len(slot1_set) == 3

    # Requesting more parents than available returns all unique elites without duplicates.
    over_requested = archive.select_parents(99, seed_step=0)
    assert len(over_requested) == 4
    assert len({e.attempt_id for e in over_requested}) == 4


def test_select_parents_is_scale_invariant_across_metric_magnitudes() -> None:
    cfg = NicheConfig(exploration_c=1.0)
    small_scale = NicheArchive(direction="minimize", config=cfg)
    large_scale = NicheArchive(direction="minimize", config=cfg)
    for aid, path, metric in (
        ("a", "src/a.rs", 1.0),
        ("b", "src/b.rs", 2.0),
        ("c", "src/c.rs", 5.0),
    ):
        small_scale, _ = small_scale.insert(_make_entry(aid, path, metric * 1e-6))
        large_scale, _ = large_scale.insert(_make_entry(aid, path, metric * 1e6))

    small_scale = small_scale.record_selection("a", count=8).record_selection("b", count=5)
    large_scale = large_scale.record_selection("a", count=8).record_selection("b", count=5)

    assert [e.attempt_id for e in small_scale.select_parents(3, seed_step=3)] == [
        e.attempt_id for e in large_scale.select_parents(3, seed_step=3)
    ]


def test_archive_immutability_and_lineage_summary_isolation() -> None:
    archive = NicheArchive(direction="minimize", baseline_metric=20.0)
    archive1, _ = archive.insert(_make_entry("att-1", "src/a.rs", 15.0, step_added=1))
    archive2 = archive1.record_selection("att-1")

    assert len(archive.entries) == 0
    assert archive1.total_selections == 0
    assert archive2.total_selections == 1

    # Underlying entries mapping is read-only.
    with pytest.raises(TypeError):
        cast(dict[str, NicheEntry], archive2.entries)["hack"] = _make_entry("h", "src/h.rs", 1.0)

    summary = archive2.lineage_summary()
    assert summary["niche_count"] == 1
    assert summary["global_best_metric"] == 15.0
    assert summary["global_best_attempt_id"] == "att-1"
    assert summary["total_selections"] == 1

    niches_list = cast(list[dict[str, object]], summary["niches_by_metric"])
    niches_list[0]["metric"] = -999.0
    niches_list.clear()
    summary["niche_count"] = 999

    fresh = archive2.lineage_summary()
    assert fresh["niche_count"] == 1
    fresh_list = cast(list[dict[str, object]], fresh["niches_by_metric"])
    assert len(fresh_list) == 1
    assert fresh_list[0]["metric"] == 15.0


# ---------------------------------------------------------------------------
# 6. Lossless JSON round-trip & malformed payload rejection
# ---------------------------------------------------------------------------


def test_json_round_trip_lossless_and_deterministic() -> None:
    empty = NicheArchive(direction="minimize")
    assert NicheArchive.from_json(empty.to_json()) == empty

    cfg = NicheConfig(
        axis="dir_scope",
        max_niches=12,
        noise_floor_ratio=0.02,
        min_delta=0.25,
        exploration_c=1.5,
    )
    archive = NicheArchive(direction="maximize", baseline_metric=10.0, config=cfg)
    archive, _ = archive.insert(
        _make_entry(
            "att-0",
            "src/dir with spaces/a.rs",
            12.0,
            axis="dir_scope",
            step_added=1,
        )
    )
    archive, _ = archive.insert(
        _make_entry(
            "att-1",
            "src/dir with spaces/a.rs",
            15.5,
            axis="dir_scope",
            parent_attempt_id="att-0",
            step_added=2,
        )
    )
    archive, _ = archive.insert(
        _make_entry(
            "att-2",
            "bench/eval.py",
            14.25,
            axis="dir_scope",
            parent_attempt_id="att-1",
            step_added=3,
            extra_files=[("bench/helper.py", 1, 1)],
        )
    )
    archive = archive.record_selection("att-1", count=4)
    archive = archive.record_offspring_outcome("att-1", improved=True)

    raw = archive.to_json()
    restored = NicheArchive.from_json(raw)
    assert restored == archive
    assert restored.to_json() == raw
    assert restored.seen_attempt_ids == frozenset({"att-0", "att-1", "att-2"})
    assert restored.total_selections == 4


def test_from_json_rejects_malformed_payloads() -> None:
    archive = NicheArchive(direction="minimize", baseline_metric=10.0)
    archive, _ = archive.insert(_make_entry("att-1", "src/a.rs", 8.0, step_added=1))
    valid_obj = cast(dict[str, object], json.loads(archive.to_json()))

    def dump(obj: object) -> str:
        return json.dumps(obj)

    # Non-str / bad syntax / non-object root.
    with pytest.raises(ValueError, match="raw payload"):
        NicheArchive.from_json(cast(str, 42))
    with pytest.raises(ValueError, match="invalid JSON"):
        NicheArchive.from_json("{not valid json")
    with pytest.raises(ValueError, match="JSON object"):
        NicheArchive.from_json("[]")

    # Non-finite JSON constants.
    for constant in ("NaN", "Infinity", "-Infinity"):
        bad_raw = archive.to_json().replace("8.0", constant)
        with pytest.raises(ValueError, match="non-finite"):
            NicheArchive.from_json(bad_raw)

    # Unknown version / bool-as-int version.
    bad_ver = dict(valid_obj, version=ARCHIVE_SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="version"):
        NicheArchive.from_json(dump(bad_ver))

    bool_ver = dict(valid_obj, version=True)
    with pytest.raises(ValueError, match="version"):
        NicheArchive.from_json(dump(bool_ver))

    # Extra / missing top-level keys.
    with pytest.raises(ValueError, match="unexpected keys"):
        NicheArchive.from_json(dump(dict(valid_obj, extra=1)))
    missing_cfg = dict(valid_obj)
    del missing_cfg["config"]
    with pytest.raises(ValueError, match="missing required keys"):
        NicheArchive.from_json(dump(missing_cfg))

    # Bool-as-int / negative counts in config and entries.
    cfg_bool = dict(
        valid_obj, config=dict(cast(dict[str, object], valid_obj["config"]), max_niches=True)
    )
    with pytest.raises(ValueError, match="max_niches"):
        NicheArchive.from_json(dump(cfg_bool))

    cfg_neg = dict(
        valid_obj,
        config=dict(cast(dict[str, object], valid_obj["config"]), noise_floor_ratio=-0.01),
    )
    with pytest.raises(ValueError, match="noise_floor_ratio"):
        NicheArchive.from_json(dump(cfg_neg))

    entry0 = dict(cast(list[dict[str, object]], valid_obj["entries"])[0])
    for field_name, bad_val in (
        ("selections", -1),
        ("selections", True),
        ("offspring_improvements", -2),
        ("offspring_improvements", False),
        ("step_added", -1),
        ("metric", True),
    ):
        mutated = dict(entry0)
        mutated[field_name] = bad_val
        with pytest.raises(ValueError):
            NicheArchive.from_json(dump(dict(valid_obj, entries=[mutated])))

    # Inconsistent descriptor size_bucket vs churn_lines.
    bad_desc = dict(cast(dict[str, object], entry0["descriptor"]), size_bucket="large")
    bad_entry = dict(entry0, descriptor=bad_desc)
    with pytest.raises(ValueError, match="size_bucket"):
        NicheArchive.from_json(dump(dict(valid_obj, entries=[bad_entry])))

    # Active attempt missing from seen_attempt_ids.
    with pytest.raises(ValueError, match="seen_attempt_ids"):
        NicheArchive.from_json(dump(dict(valid_obj, seen_attempt_ids=[])))

    # Exceeds max_niches.
    tiny_cfg = dict(cast(dict[str, object], valid_obj["config"]), max_niches=1)
    entry_copy = dict(entry0, attempt_id="att-2", niche_key="src/b.rs|single_file")
    with pytest.raises(ValueError, match="max_niches"):
        NicheArchive.from_json(
            dump(
                dict(
                    valid_obj,
                    config=tiny_cfg,
                    entries=[entry0, entry_copy],
                    seen_attempt_ids=["att-1", "att-2"],
                )
            )
        )


def test_direct_constructor_validation_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="noise_floor_ratio"):
        NicheConfig(noise_floor_ratio=math.nan)
    with pytest.raises(ValueError, match="exploration_c"):
        NicheConfig(exploration_c=-1.0)
    with pytest.raises(ValueError, match="metric"):
        _make_entry("att-inf", "src/a.rs", math.inf)
    with pytest.raises(ValueError, match="baseline_metric"):
        NicheArchive(baseline_metric=math.nan)
    with pytest.raises(ValueError, match="direction"):
        NicheArchive(direction=cast(Direction, "sideways"))
    with pytest.raises(ValueError, match="touched_paths"):
        DiffDescriptor(
            touched_paths=("b.py", "a.py"),
            primary_path="a.py",
            churn_lines=2,
            size_bucket="tiny",
            scope_bucket="focused_multi",
            niche_key="a.py|focused_multi",
        )


# ---------------------------------------------------------------------------
# 7. Property-based invariants (Hypothesis)
# ---------------------------------------------------------------------------


@given(
    direction=st.sampled_from(["minimize", "maximize"]),
    max_niches=st.integers(min_value=1, max_value=6),
    baseline=st.one_of(
        st.none(), st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
    ),
    ops=st.lists(
        st.tuples(
            st.sampled_from(
                ["src/a.rs", "src/b.rs", "src/c.rs", "src/d.rs", "src/e.rs", "src/f.rs", "src/g.rs"]
            ),
            st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            st.booleans(),
        ),
        min_size=1,
        max_size=25,
    ),
)
def test_archive_invariants_under_arbitrary_sequences(
    direction: Direction,
    max_niches: int,
    baseline: float | None,
    ops: list[tuple[str, float, bool]],
) -> None:
    cfg = NicheConfig(
        max_niches=max_niches, noise_floor_ratio=0.01, min_delta=0.0, exploration_c=1.0
    )
    archive = NicheArchive(direction=direction, baseline_metric=baseline, config=cfg)

    prev_best_metric: float | None = None
    for idx, (path, metric, record_sel) in enumerate(ops):
        entry = _make_entry(f"att-{idx}", path, metric, step_added=idx)
        next_archive, result = archive.insert(entry)
        assert len(next_archive.entries) <= max_niches

        if result.accepted:
            assert entry.attempt_id in next_archive.seen_attempt_ids
            if baseline is not None:
                if direction == "minimize":
                    assert entry.metric <= baseline
                else:
                    assert entry.metric >= baseline

        best = next_archive.global_best()
        if best is not None and prev_best_metric is not None:
            if direction == "minimize":
                assert best.metric <= prev_best_metric
            else:
                assert best.metric >= prev_best_metric
        if best is not None:
            prev_best_metric = best.metric

        archive = next_archive
        if record_sel and archive.entries:
            picks = archive.select_parents(2, seed_step=idx)
            assert len(picks) <= min(2, len(archive.entries))
            assert len({p.attempt_id for p in picks}) == len(picks)
            assert best is not None and picks[0] == best
            archive = archive.record_selection(picks[0].attempt_id)

    # Lossless round-trip at the end of every sequence.
    assert NicheArchive.from_json(archive.to_json()) == archive
