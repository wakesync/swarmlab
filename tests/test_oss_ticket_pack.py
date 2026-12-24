import json
import subprocess
import sys
from difflib import unified_diff
from pathlib import Path

import pytest

from swarmlab.adapters import oss_ticket_pack as pack


def test_split():
    assert len(set(pack.TRAIN)) == len(pack.TRAIN) == 8
    assert len(set(pack.HELD_OUT)) == len(pack.HELD_OUT) == 4
    assert set(pack.TRAIN).isdisjoint(pack.HELD_OUT)
    assert set(json.loads((pack.PACK / "bases.json").read_bytes())) == set(
        pack.TRAIN + pack.HELD_OUT
    )


@pytest.mark.parametrize("ticket", pack.TRAIN + pack.HELD_OUT)
def test_base(ticket: str, tmp_path: Path):
    repo = pack.materialize_ticket(ticket, tmp_path / ticket)
    assert (repo / ".git").is_dir() and not (repo / "hidden.py").exists()
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=repo)
    meta = json.loads((repo / "ticket.json").read_bytes())
    assert meta["ticket_id"] == ticket and meta["never_train"] is (ticket in pack.HELD_OUT)
    assert meta["allowed_paths"] == [ticket + ".py"]
    for name in ("public", "regression", "hidden"):
        path = repo / (name + ".py") if name != "hidden" else pack.PACK / ticket / "hidden.py.txt"
        result = subprocess.run(
            [sys.executable, "-B", "-c", path.read_text()], cwd=repo, capture_output=True
        )
        if name == "public":
            assert result.returncode == 0
        else:
            assert result.returncode == 1, result.stderr
            if name == "regression":
                assert b"AssertionError" in result.stderr


def diff(ticket: str, old: str, new: str, name: str = "") -> str:
    name = name or ticket + ".py"
    base = (pack.PACK / ticket / (name + ".txt")).read_text()
    assert old in base
    return "".join(
        unified_diff(
            base.splitlines(True), base.replace(old, new).splitlines(True), "a/" + name, "b/" + name
        )
    )


@pytest.mark.parametrize(
    ("ticket", "old", "new"),
    [
        ("query", "parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)"),
        ("settings", "parser.read_string", "parser.optionxform = str\n    parser.read_string"),
        ("backoff", "attempt) + jitter", "attempt + jitter)"),
        (
            "chunks",
            "        pending = []",
            "        pending = []\n    if pending:\n        yield pending",
        ),
        (
            "release",
            "default=None",
            'default=None, key=lambda tag: tuple(map(int, tag.split(".")))',
        ),
        ("routes", "s for s in unquote(path)", "unquote(s) for s in path"),
        (
            "records",
            "return [line.rstrip('\\r\\n').split(delimiter) for line in lines]",
            "import csv\n    return list(csv.reader(lines, delimiter=delimiter))",
        ),
        ("patcher", "result = doc.copy()", "import copy\n    result = copy.deepcopy(doc)"),
    ],
)
def test_fix(ticket: str, old: str, new: str):
    assert pack.verify_ticket_patch(ticket, diff(ticket, old, new))


def test_reject():
    good = diff("query", "parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)")
    for name in ("public.py", "regression.py"):
        assert not pack.verify_ticket_patch(
            "query", good + diff("query", "assert", "assert True or", name)
        )
    assert not pack.verify_ticket_patch("query", "bad patch")
    assert not pack.verify_ticket_patch(
        "query",
        diff("query", "return parse_qs(raw)", "return {'x':['']} if raw=='x=' else parse_qs(raw)"),
    )
