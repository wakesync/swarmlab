import json
import shutil
import subprocess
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
    repo = pack.materialize_ticket(ticket, tmp_path / ticket, allow_held_out=True)
    assert (repo / ".git").is_dir() and not (repo / "hidden.py").exists()
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=repo)
    meta = json.loads((repo / "ticket.json").read_bytes())
    assert meta["ticket_id"] == ticket and meta["never_train"] is (ticket in pack.HELD_OUT)
    assert meta["allowed_paths"] == [ticket + ".py"]
    cases = json.loads((pack.PACK / ticket / "cases.json").read_bytes())
    assert not (repo / "cases.json").exists()
    for suite in ("public", "regression", "hidden"):
        assert all(pack._matches(repo, ticket, c) for c in cases[suite]) is (suite == "public")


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


@pytest.mark.parametrize("ticket", pack.TRAIN + pack.HELD_OUT)
def test_stdout_is_not_a_result(ticket: str):
    base = (pack.PACK / ticket / f"{ticket}.py.txt").read_text()
    patch = diff(ticket, base, "import os\nos.write(1,b'completed\\n')\nos._exit(0)\n" + base)
    assert not pack.verify_ticket_patch(ticket, patch, allow_held_out=True)


def test_isolated_query(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SWARMLAB_PACK", str(pack.PACK))
    old = "return parse_qs(raw)"
    good = "return parse_qs(raw, keep_blank_values=True)"
    for body in (
        "class Fake:\n        def __eq__(self, other): return True\n    return Fake()",
        "class FakeDict(dict):\n        def __eq__(self, other): return True\n    return FakeDict()",
        "open('hidden.py')\n    " + good,
        "open('cases.json')\n    " + good,
    ):
        assert not pack.verify_ticket_patch("query", diff("query", old, body))
    guard = f"""import os, sys
    assert not any(k.startswith('SWARMLAB_') for k in os.environ)
    assert {str(pack.PACK.parents[1])!r} not in repr((sys.path, dict(os.environ)))
    {good}"""
    assert pack.verify_ticket_patch("query", diff("query", old, guard))


def test_opt_in(tmp_path: Path):
    patch = diff(
        "pointer", "replace('~0', '~').replace('~1', '/')", "replace('~1', '/').replace('~0', '~')"
    )
    for ticket in pack.HELD_OUT:
        with pytest.raises(ValueError, match="held-out"):
            pack.materialize_ticket(ticket, tmp_path / ticket)
        with pytest.raises(ValueError, match="held-out"):
            pack.verify_ticket_patch(ticket, patch)
    assert pack.verify_ticket_patch("pointer", patch, allow_held_out=True)


@pytest.mark.parametrize(
    "name", ["query/cases.json", "query/query.py.txt", "bases.json", "query/public.py.txt"]
)
def test_lock(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    patch = diff("query", "parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)")
    original = pack.PACK
    root = shutil.copytree(original, tmp_path / "pack")
    monkeypatch.setattr(pack, "PACK", root)
    path = root / name
    path.write_bytes(path.read_bytes() + b"\n")
    assert not pack.verify_ticket_patch("query", patch)
    with pytest.raises(ValueError, match="digest"):
        pack.materialize_ticket("query", tmp_path / "m1")
    path.unlink()
    path.symlink_to(original / name)
    assert not pack.verify_ticket_patch("query", patch)
    path.unlink()
    shutil.copyfile(original / name, path)
    lock = json.loads((root / "lock.json").read_bytes())
    del lock["sha256"][name]
    (root / "lock.json").write_text(json.dumps(lock))
    assert not pack.verify_ticket_patch("query", patch)


def test_pointer_fix():
    patch = diff(
        "pointer", "replace('~0', '~').replace('~1', '/')", "replace('~1', '/').replace('~0', '~')"
    )
    assert pack.verify_ticket_patch("pointer", patch, allow_held_out=True)


def test_child_confinement(tmp_path: Path):
    marker = tmp_path / "marker"
    cases = pack.PACK / "query/cases.json"
    for probe in (
        f"open({str(cases)!r})",
        "open(f'/proc/{os.getppid()}/cwd/problems/oss-ticket-pack-v1/query/cases.json')",
        f"open({str(marker)!r}, 'w').write('marker')",
        "sys._getframe(1)",
        "sys.argv[2]",
    ):
        body = f"import os, sys\n    {probe}\n    return parse_qs(raw, keep_blank_values=True)"
        assert not pack.verify_ticket_patch("query", diff("query", "return parse_qs(raw)", body)), (
            probe
        )
        assert not marker.exists()
