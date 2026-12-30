"""Regression tests for the offline Yukon adapter boundaries."""

import hashlib
import json
import os
import shutil
from itertools import repeat
from pathlib import Path
from unittest.mock import patch as mock_patch

import pytest

from swarmlab.adapters import yukon_commit_golf as golf
from swarmlab.adapters import yukon_consensus_fast as consensus
from swarmlab.adapters import yukon_proximity_prize as prize


@pytest.mark.parametrize("token", ["1e999", "-1e999", "NaN", "Infinity"])
def test_nonfinite_metadata(token: str) -> None:
    with pytest.raises(golf.YukonCommitGolfError, match="non-finite"):
        golf.parse_and_validate_score_json('{"extra":' + token + "}")


def test_json_structure_limits(tmp_path: Path) -> None:
    with pytest.raises(golf.YukonCommitGolfError, match="nesting"):
        golf.parse_and_validate_score_json('{"x":' + "[" * 33 + "]" * 33 + "}")
    with pytest.raises(golf.YukonCommitGolfError, match="key limit"):
        golf.parse_and_validate_score_json(json.dumps({str(i): i for i in range(257)}))
    raw = b'{"x":' * 10 + b"0" + b"}" * 10
    audit = f"'{prize.get_track().theorem}' does not depend on any axioms".encode()
    with pytest.raises(ValueError, match="nesting"):
        prize.parse_and_validate_score_json(
            raw,
            axiom_report=audit,
            trusted_bundle_sha256=hashlib.sha256(raw + b"\0" + audit).hexdigest(),
            expected_commit="a" * 40,
            repo_root=tmp_path,
        )


def test_patch_line_budget(tmp_path: Path) -> None:
    diff = "\n" * 131073
    for reason in (
        golf.validate_candidate_patch(diff).reason,
        consensus.validate_candidate_patch(diff).reason,
        prize.validate_candidate_patch(diff, repo_root=tmp_path).reason,
    ):
        assert reason and "oversized" in reason


@pytest.mark.parametrize("limit", [True, 0, -1, 2**63])
def test_invalid_limit(limit: int) -> None:
    assert (
        golf.validate_candidate_patch("x", max_bytes=limit).reason == "invalid or oversized patch"
    )


def test_finite_axiom_budget() -> None:
    with pytest.raises(golf.YukonCommitGolfError, match="too many"):
        golf.validate_axioms_used(repeat("propext", 4097))


def test_ancestor_links(tmp_path: Path) -> None:
    link = tmp_path / "linked"
    link.symlink_to(golf.PACK_DIR.parent, target_is_directory=True)
    pack = link / golf.PACK_DIR.name
    with pytest.raises(golf.YukonCommitGolfError, match="symlink"):
        golf.verify_yukon_commit_golf_pack(pack, pack / "lock.json")
    pack = link / consensus.PACK_DIR.name
    with pytest.raises(consensus.YukonConsensusFastError, match="real directory"):
        consensus.verify_yukon_consensus_fast_pack(pack, pack / "lock.json")


def test_lock_hardlink(tmp_path: Path) -> None:
    lock = tmp_path / "lock.json"
    lock.write_text(golf.render_yukon_commit_golf_lock())
    golf.load_yukon_commit_golf_lock(lock)
    (tmp_path / "alias").hardlink_to(lock)
    with pytest.raises(golf.YukonCommitGolfError, match="hardlink"):
        golf.load_yukon_commit_golf_lock(lock)


def test_missing_base_does_not_fall_back_to_added_lines(tmp_path: Path) -> None:
    path = f"{golf.get_track().submission_dir}/Solution.lean"
    patch = (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n--- old\n+-- new\n"
    )
    assert golf.validate_candidate_patch(patch).ok
    result = golf.validate_candidate_patch(patch, repo_root=tmp_path)
    assert not result.ok and result.reason and "missing" in result.reason


def test_oversized_security_parameter() -> None:
    with pytest.raises(golf.YukonCommitGolfError, match="binding security"):
        golf.parse_and_validate_score_json("{}", observed_binding_bits=65537)


def test_insertion_after_comment(tmp_path: Path) -> None:
    path = f"{golf.get_track().submission_dir}/Solution.lean"
    header = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -2,0 +3 @@\n"
    base = {path: "/- doc\n-/\n"}
    safe = header + "+-- safe\n"
    assert golf.validate_candidate_patch(safe, base_files=base).ok
    result = golf.validate_candidate_patch(header + "+axiom bad : False\n", base_files=base)
    assert not result.ok and result.reason and "axiom" in result.reason
    result = golf.validate_candidate_patch(safe, base_files={}, repo_root=None)
    assert not result.ok and result.reason and "missing" in result.reason
    target = tmp_path / path
    target.parent.mkdir()
    real = tmp_path / "real"
    real.write_text(base[path])
    target.symlink_to(real)
    result = golf.validate_candidate_patch(safe, repo_root=tmp_path)
    assert not result.ok and result.reason and "symlink" in result.reason


def test_linked_readme(tmp_path: Path) -> None:
    root = tmp_path / "submission"
    root.mkdir()
    (root / "Solution.lean").touch()
    source = tmp_path / "external"
    source.touch()
    (root / "README.md").hardlink_to(source)
    with pytest.raises(golf.YukonCommitGolfError, match=r"README\.md: hardlink"):
        golf.validate_submission_tree(root)


def test_prize_replacement(tmp_path: Path) -> None:
    path = tmp_path / "file"
    replacement = tmp_path / "replacement"
    path.touch()
    replacement.touch()
    original = os.open

    def swap(name: str, flags: int) -> int:
        replacement.replace(path)
        return original(name, flags)

    with (
        mock_patch.object(os, "open", side_effect=swap),
        pytest.raises(ValueError, match="changed"),
    ):
        prize._read(path, 10)


def test_consensus_open_checks(tmp_path: Path) -> None:
    root = shutil.copytree(consensus.PACK_DIR, tmp_path / "pack")
    lock = root / "lock.json"
    consensus.verify_yukon_consensus_fast_pack(root, lock)
    original = os.fstat

    def link(fd: int) -> os.stat_result:
        (tmp_path / "alias").hardlink_to(root / next(iter(consensus.FILE_SHA256)))
        return original(fd)

    with (
        mock_patch.object(os, "fstat", side_effect=PermissionError),
        pytest.raises(consensus.YukonConsensusFastError, match="cannot read"),
    ):
        consensus.verify_yukon_consensus_fast_pack(root, lock)
    with (
        mock_patch.object(os, "fstat", side_effect=link),
        pytest.raises(consensus.YukonConsensusFastError, match="changed"),
    ):
        consensus.verify_yukon_consensus_fast_pack(root, lock)
    with pytest.raises(consensus.YukonConsensusFastError, match="linked"):
        consensus.verify_yukon_consensus_fast_pack(root, lock)


def test_directory_limits(tmp_path: Path) -> None:
    deep = tmp_path.joinpath(*(["d"] * 32))
    deep.mkdir(parents=True)
    assert len(golf._entries(tmp_path, 32)) == 32
    with pytest.raises(golf.YukonCommitGolfError, match="entry or depth"):
        golf._entries(tmp_path, 31)
    (deep / "file").touch()
    with pytest.raises(golf.YukonCommitGolfError, match="entry or depth"):
        golf._entries(tmp_path, 33)


def test_json_budgets() -> None:
    golf._check_json([0] * 4095)
    with pytest.raises(golf.YukonCommitGolfError, match="node limit"):
        golf._check_json([0] * 4096 + [float("inf")])
    with pytest.raises(ValueError, match="key limit"):
        prize._unique([(str(i), i) for i in range(33)])
