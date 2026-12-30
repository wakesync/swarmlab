"""Regression tests for the offline Yukon adapter boundaries."""

import hashlib
import json
from itertools import repeat
from pathlib import Path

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
