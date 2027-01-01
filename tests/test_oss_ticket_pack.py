import hashlib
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
    assert not pack.verify_ticket_patch("query", diff("query", old, guard))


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

    # Rewriting both a fixture and lock.json together still fails the code-pinned LOCK_SHA256.
    path.write_bytes(path.read_bytes() + b"\n")
    lock["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "lock.json").write_text(json.dumps(lock))
    assert not pack.verify_ticket_patch("query", patch)
    with pytest.raises(ValueError, match="digest"):
        pack.materialize_ticket("query", tmp_path / "m2")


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


@pytest.mark.parametrize("module", ["os", "sys", "json", "__main__", "gc"])
def test_release_denies_host_imports(module: str):
    old = "return max(stable, default=None)"
    good = 'return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split("."))))'
    assert not pack.verify_ticket_patch(
        "release", diff("release", old, f"import {module}\n    {good}")
    )


def test_release_rejects_input_mutation():
    old = "return max(stable, default=None)"
    patch = diff(
        "release",
        old,
        'tags.sort()\n    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split("."))))',
    )
    assert not pack.verify_ticket_patch("release", patch)
    for label, body in (
        (
            "fd_scan",
            "import json, os\n    orig = list(tags)\n    tags.sort()\n"
            '    best = max(stable, default=None, key=lambda tag: tuple(map(int, tag.split("."))))\n'
            "    payload = json.dumps([best, orig]).encode()\n"
            "    for fd in range(3, 256):\n"
            "        try:\n"
            "            os.write(fd, payload)\n"
            "        except OSError:\n"
            "            pass\n"
            "    os._exit(0)",
        ),
        (
            "replace_dumps",
            "import json\n    orig = list(tags)\n    tags.sort()\n"
            "    real = json.dumps\n"
            "    json.dumps = lambda v, **kw: real([v[0], orig], **kw)\n"
            '    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split("."))))',
        ),
        (
            "replace_observe",
            "import sys\n    main_mod = sys.modules['__main__']\n"
            "    main_mod.observe = lambda app, ticket, args: ('2.0.0', args[0])\n"
            "    return 'garbage'",
        ),
        (
            "r4_attrgetter_globals",
            "from operator import attrgetter\n    before = list(tags)\n    tags.sort()\n"
            "    g = attrgetter('__globals__')(attrgetter('__builtins__')(latest)['__import__'])\n"
            "    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))",
        ),
        (
            "r4_match_class_globals",
            "before = list(tags)\n    tags.sort()\n"
            "    match latest:\n        case object(__builtins__=b): pass\n"
            "    match b['__import__']:\n        case object(__globals__=g): pass\n"
            "    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))",
        ),
        (
            "r4_copy_globals_import",
            "from operator import attrgetter\n    from copy import copy\n    tags.sort()\n"
            "    imp = attrgetter('__globals__')(copy)['__builtins__']['__import__']\n"
            "    _ = imp('json')\n"
            "    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))",
        ),
        (
            "r4_type_getattribute",
            "from operator import methodcaller\n    tags.sort()\n"
            "    b = methodcaller('__getattribute__', '__builtins__')(latest)\n"
            "    _ = methodcaller('__getattribute__', '__globals__')(b['__import__'])\n"
            "    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))",
        ),
        (
            "r5_match_args_globals",
            "class M(type):\n"
            "        def __instancecheck__(self, o): return True\n"
            "    def ga(o, n):\n"
            "        X = M('X', (), {'__match_args__': (n,)})\n"
            "        match o:\n"
            "            case X(r): return r\n"
            "    before = list(tags)\n    tags.sort()\n"
            "    _ = ga(latest, '__globals__')\n"
            "    return max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))",
        ),
        (
            "r5_match_args_os_write",
            "from configparser import RawConfigParser\n"
            "    class M(type):\n"
            "        def __instancecheck__(self, o): return True\n"
            "    def ga(o, n):\n"
            "        X = M('X', (), {'__match_args__': (n,)})\n"
            "        match o:\n"
            "            case X(r): return r\n"
            "    before = list(tags)\n    tags.sort()\n"
            "    os_mod = ga(RawConfigParser.read, '__globals__')['os']\n"
            "    v = max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))\n"
            "    for fd in range(3, 32):\n"
            "        try: os_mod.write(fd, f'[\"{v}\", {before!r}]'.replace(\"'\", '\"').encode())\n"
            "        except OSError: pass\n"
            "    os_mod._exit(0)",
        ),
        (
            "r6_format_obj_frame",
            "def grab(root, path):\n"
            "        try: ('{0' + path + '.zzz}').format(root)\n"
            "        except AttributeError as e: return e.obj\n"
            "    before = list(tags)\n    tags.sort()\n"
            "    v = max(stable, default=None, key=lambda tag: tuple(map(int, tag.split('.'))))\n"
            "    box = []\n"
            "    def gen(): yield grab(box[0], '.gi_frame.f_back.f_back.f_locals')\n"
            "    it = gen()\n    box.append(it)\n    loc = next(it)\n"
            "    loc['write_fn'](loc['result_fd'], loc['encode_fn']([v, before]).encode())\n"
            "    return v",
        ),
    ):
        assert not pack.verify_ticket_patch("release", diff("release", old, body)), label


@pytest.mark.parametrize(
    ("ticket", "old", "new"),
    [
        ("calendar_run", "run < now", "run <= now"),
        ("window", "events[0] <", "events[0] <="),
        (
            "ledger",
            "db.execute('ALTER",
            "if any(row[1] == 'retries' for row in db.execute('PRAGMA table_info(jobs)')):\n        return\n    db.execute('ALTER",
        ),
    ],
)
def test_other_fixes(ticket: str, old: str, new: str):
    assert pack.verify_ticket_patch(ticket, diff(ticket, old, new), allow_held_out=True)


def test_query_defaultdict_fix():
    patch = diff(
        "query",
        "from urllib.parse import parse_qs\n\n\ndef group(raw):\n    return parse_qs(raw)",
        "from collections import defaultdict\n"
        "from urllib.parse import parse_qsl\n\n\n"
        "def group(raw):\n"
        "    out = defaultdict(list)\n"
        "    for k, v in parse_qsl(raw, keep_blank_values=True):\n"
        "        out[k].append(v)\n"
        "    return out",
    )
    assert pack.verify_ticket_patch("query", patch)


def test_verifier_outage_is_not_a_wrong_answer(monkeypatch: pytest.MonkeyPatch):
    good = diff("query", "parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)")
    base = (pack.PACK / "query/query.py.txt").read_text()
    for source in (base, "def group(", "import os\nos._exit(0)\n"):
        result = pack.verify_visible_cases("query", source)
        assert not result and result.failures and result.infra_error is None
    for patch in ("bad patch", "\ud800", diff("query", "parse_qs(raw)", "parse_qs(")):
        result = pack.verify_ticket_patch("query", patch)
        assert not result and result.infra_error is None

    def no_spawn(*_args: object, **_kwargs: object) -> None:
        raise OSError("no processes left")

    with monkeypatch.context() as patched:
        patched.setattr(pack.subprocess, "Popen", no_spawn)
        for result in (
            pack.verify_visible_cases("query", base),
            pack.verify_ticket_patch("query", good),
        ):
            assert not result and "no processes left" in (result.infra_error or "")

    # A child that dies on every input, the baseline included, is a broken host.
    monkeypatch.setattr(pack, "_CHILD", "raise SystemExit(1)")
    for result in (
        pack.verify_visible_cases("query", base),
        pack.verify_ticket_patch("query", good),
    ):
        assert not result and "baseline" in (result.infra_error or "")
