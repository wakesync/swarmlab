import ast
import difflib
import hashlib
import json
import random
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import cast

import pytest

from swarmlab.contracts.models import ProblemSpec
from swarmlab.harness.live_agent import build_live_system_prompt, openai_tool_schemas
from swarmlab.harness.reference_bench import bench_guidance
from swarmlab.rlvr import decontamination as d

ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "problems/cpu-perf-regression-v1"
OSS = ROOT / "problems/oss-ticket-pack-v1"
FUNCTION = 'def increment(value):\n    """old docs"""\n    return value + 12'
RENAMED = "def raise_by( x ):\n    return (x+90)"
OTHER = "def norm(seq):\n    return sum(abs(x) for x in seq)"


def prompt(char: str = "a", mode: str = "native", board: bool = False) -> str:
    return build_live_system_prompt(
        ProblemSpec.model_construct(base_sha=char * 40), tool_mode=mode, allow_board_read=board
    )


def row(content: str) -> str:
    return (
        json.dumps(
            {
                "metadata": {"pack_id": "exercise", "problem_id": "ledger"},
                "messages": [
                    {"role": "system", "content": prompt()},
                    {"role": "user", "content": d._GOAL},
                    {"role": "assistant", "content": content},
                ],
            }
        )
        + "\n"
    )


def cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, ROOT / "scripts/check_gym_decontamination.py", *args],
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_cli_exact_clean_template_and_redaction(tmp_path: Path) -> None:
    train, held = tmp_path / "a", tmp_path / "b"
    train.write_text(row("list transaction dates"))
    held.write_text(row("privateheldout parse input"))
    args = ["--train", str(train), "--held-out", str(held)]
    clean = cli(*args)
    assert clean.returncode == 0 and json.loads(clean.stdout)["matches"] == []
    train.write_text(row(" PRIVATEHELDOUT    parse Input "))
    leak = cli(*args)
    assert leak.returncode == 1 and not leak.stderr
    assert "privateheldout" not in leak.stdout.casefold()
    assert cli(*args).stdout == leak.stdout
    report = json.loads(leak.stdout)
    assert report["train"][0]["id"] == "exercise:ledger@1:1"
    assert report["held_out"][0]["system_messages_excluded"] == 1
    assert report["held_out"][0]["template_lines_excluded"] == 1
    assert report["matches"][0]["tokens"] == {"containment": 1, "jaccard": 1}
    assert report["matches"][0]["signals"] == ["tokens"]
    assert report["train"][0]["exact_tokens"]
    train.write_text(row("privateheldout parse Input") + '{"bad":"privateheldout"}\n')
    incomplete = cli(*args)
    assert (
        incomplete.returncode == 2
        and not incomplete.stdout
        and "privateheldout" not in incomplete.stderr
    )


@pytest.mark.parametrize("value", ["nan", "inf", "0", "1.01", "not-a-number"])
def test_cli_threshold(value: str) -> None:
    result = cli("--train", CPU / "ledger", "--held-out", OSS / "ledger", "--threshold", value)
    assert result.returncode == 2


def test_real_packs_and_colliding_ids() -> None:
    report = d.check([CPU], [OSS])
    assert not report["matches"]
    assert len(cast(list[d.Row], report["train"])) == 36
    assert len(cast(list[d.Row], report["held_out"])) == 60
    assert cli("--train", CPU / "ledger", "--held-out", OSS / "ledger").returncode == 0
    assert cli("--train", CPU / "frequency", "--held-out", CPU / "percentile").returncode == 1


def task(path: Path, text: str) -> None:
    path.mkdir(parents=True)
    (path / "target.py").write_text(text)
    for name in ("test_public.py", "hidden_tests.py"):
        (path / name).write_text(f"# {path.parent.name} {name}")


def test_cross_pack_ast_reorder_and_reformat(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for root, text in [(a, FUNCTION + "\n" + OTHER), (b, OTHER + "\n" + RENAMED)]:
        task(root / "ledger", text)
    result = d.check([a], [b], 1)
    hit = cast(list[d.Row], result["matches"])[0]
    assert hit["signals"] == ["ast"] and hit["ast"] == {"containment": 1, "jaccard": 1}


@pytest.mark.parametrize(
    "wrapper",
    ["```python\n{}\n```", "```diff\n--- a/src.py\n+++ b/src.py\n@@ -0,0 +1,2 @@\n+{}\n```"],
)
def test_fence_and_tool_patch(tmp_path: Path, wrapper: str) -> None:
    patch = wrapper.format(RENAMED.replace("\n", "\n+") if "diff" in wrapper else RENAMED)
    data = {
        "problem_id": "other:task",
        "messages": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "finish", "arguments": {"patch": patch}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "accepted"},
        ],
    }
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(data))
    held = tmp_path / "pack" / "task"
    task(held, FUNCTION)
    result = d.check([path], [held], 1)
    assert cast(list[d.Row], result["matches"])[0]["signals"] == ["ast"]


def test_containment_not_jaccard() -> None:
    solution = "one two three four five six seven eight nine ten"
    short = d.fingerprint("held", [solution])
    long = d.fingerprint("train", [" ".join(map(str, range(200))), solution, "end of row"])
    hit = next(d.matches([long], [short], 1))
    scores = cast(dict[str, float], hit["tokens"])
    assert scores["containment"] == 1 and scores["jaccard"] < 0.1
    assert not list(d.matches([long], [d.fingerprint("tiny", ["one two"])], 0.01))


@pytest.mark.parametrize("exc", [SyntaxError, ValueError, RecursionError, MemoryError])
def test_fallback(monkeypatch: pytest.MonkeyPatch, exc: type[Exception]) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise exc

    with monkeypatch.context() as patch:
        patch.setattr(ast, "parse", fail)
        item = d.fingerprint("task", [FUNCTION], source=True)
    assert item.tokens and not item.syntax and item.info["python_fallbacks"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{}",
        "[]",
        "\n",
        row("done") + "\n",
        row("done").replace('"done"', "false"),
        row("done").replace('"done"', '"done", "content":"again"'),
        row("done").replace('"done"', '"done", "value":1e999'),
        row("done").replace('"done"', '"done", "value":NaN'),
    ],
)
def test_invalid_input(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad"
    path.write_text(text)
    with pytest.raises(ValueError):
        d.check([path], [OSS / "window"])


def test_limits_and_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = tmp_path / "link"
    link.symlink_to(CPU)
    assert cli("--train", link / "ledger", "--held-out", OSS).returncode == 2
    path = tmp_path / "large"
    with path.open("wb") as stream:
        stream.truncate(d.MAX_FILE + 1)
    assert cli("--train", path, "--held-out", OSS).returncode == 2
    with pytest.raises(ValueError, match="depth"):
        d.fingerprint("deep", ["v = " + "+".join(["1"] * 130)], source=True)
    for train, held in (([], [CPU]), ([OSS], [])):
        with pytest.raises(ValueError):
            d.check(train, held)
    monkeypatch.setattr(d, "MAX_PAIRS", 1)
    with pytest.raises(ValueError, match="corpus size"):
        d.check([CPU / "ledger"], [OSS / "ledger"])
    path.write_text(row("done") * 3)
    monkeypatch.setattr(d, "MAX_ITEMS", 2)
    with pytest.raises(ValueError, match="corpus too large"):
        d.check([path], [path])


def test_index_equals_brute_force() -> None:
    rng = random.Random(765)

    def sample() -> d.Item:
        text = " ".join(rng.choices("abcde", k=rng.randrange(2, 25)))
        return d.fingerprint("id", [text, rng.choice([FUNCTION, RENAMED, OTHER, text])])

    for _ in range(15):
        train = [sample() for _ in range(12)]
        held = [sample() for _ in range(9)]
        for threshold in (0.001, 0.35, 0.8, 1):
            expected = {
                (i, j)
                for i, a in enumerate(train)
                for j, b in enumerate(held)
                if any(
                    x and y and len(x & y) / min(len(x), len(y)) >= threshold
                    for x, y in ((a.tokens, b.tokens), (a.syntax, b.syntax))
                )
            }
            assert {
                (m["train"], m["held_out"]) for m in d.matches(train, held, threshold)
            } == expected


def test_system_code_is_not_treated_as_template(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    held = tmp_path / "held.jsonl"
    train.write_text(
        json.dumps(
            {
                "problem_id": "train",
                "messages": [
                    {"role": "system", "content": f"Instructions\n```python\n{FUNCTION}\n```"},
                    {"role": "assistant", "content": "ready"},
                ],
            }
        )
    )
    held.write_text(row(RENAMED))
    assert d.check([train], [held])["matches"]


def test_invalid_python_warning_and_fallback_are_private(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    held = tmp_path / "held.jsonl"
    train.write_text(row("other"))
    held.write_text(
        row("```python\nif privateheldout is 1: pass\n```\n```python\ndef privateheldout(\n```")
    )
    result = cli("--train", train, "--held-out", held)
    assert result.returncode == 0 and not result.stderr
    assert "privateheldout" not in result.stdout
    assert json.loads(result.stdout)["held_out"][0]["python_fallbacks"] == 1


def test_configured_cutoff(tmp_path: Path) -> None:
    train = tmp_path / "a"
    held = tmp_path / "b"
    train.write_text(row("one two three four five six seven eight"))
    held.write_text(row("one two three four five six seven nine"))
    args = ["--train", str(train), "--held-out", str(held), "--threshold"]
    assert cli(*args, "0.75").returncode == 1
    assert cli(*args, "0.751").returncode == 0


def test_default_edited_solution_and_widths() -> None:
    original = (CPU / "ledger" / "target.py").read_text()
    lines = original.splitlines()
    lines.insert(2, "    count = 0")
    edited = d.fingerprint("t", ["\n".join(lines)], source=True)
    held = d.fingerprint("h", [original], source=True)
    assert d.DEFAULT_THRESHOLD == 0.8
    assert list(d.matches([edited], [held], d.DEFAULT_THRESHOLD))
    assert not list(d.matches([edited], [held], 0.95))
    assert {len(x) for x in held.syntax} == {12}
    assert {len(x) for x in held.tokens} == {5}
    assert held.info["ast_shingles"] == len(held.syntax)
    assert held.info["token_shingles"] == len(held.tokens)
    assert d.fingerprint("tiny", ["one two three four five six seven"]).tokens == frozenset(
        {("", "one", "two", "three", "four", "five", "six", "seven")}
    )


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("rename", [False, True])
def test_patch_context_and_retry(tmp_path: Path, position: int, rename: bool) -> None:
    before = (
        "def first(a):\n    total = 0\n    for x in a:\n        total += x\n    return total\n\n\n"
    )
    after = "def last(b):\n    if not b:\n        return None\n    return b[-1]\n"
    original = (CPU / "percentile" / "target.py").read_text()
    pasted = (
        original.replace("samples", "numbers")
        .replace("result", "answer")
        .replace("window", "region")
        if rename
        else original
    )
    chunks = [before, after]
    chunks.insert(position, pasted + "\n\n")
    patch = "".join(
        difflib.unified_diff(
            (before + after).splitlines(True),
            "".join(chunks).splitlines(True),
            "a/main.py",
            "b/main.py",
        )
    )
    path = tmp_path / "train"
    path.write_text(
        json.dumps(
            {
                "problem_id": "abc",
                "messages": [{"role": "assistant", "content": "done"}],
                "patch_diff": patch,
            }
        )
    )
    report = d.check([path], [CPU / "percentile"])
    hit = next(m for m in cast(list[d.Row], report["matches"]) if m["held_out"] == 1)
    assert "ast" in cast(list[str], hit["signals"])
    if not rename:
        assert cast(dict[str, float], hit["tokens"])["containment"] == 1
    if position == 1:
        assert cast(dict[str, dict[str, int]], report["fallbacks"])["train"] == {
            "total": 1,
            "code": 1,
            "prose_guesses": 0,
        }


def test_context_dedent_and_prose_fallback() -> None:
    hunk = "@@ -3,1 +3,2 @@\n     def raise_by( x ):\n+        return (x+90)"
    src = d.fingerprint("h", [FUNCTION], source=True)
    for text in (hunk, textwrap.indent("```python\n" + RENAMED + "\n```", "    ")):
        item = d.fingerprint("t", [text])
        assert item.syntax == src.syntax
        assert item.info["python_fallbacks"] == 0
    prose = d.fingerprint("mixed", ["Here is the solution:\n" + RENAMED])
    assert prose.syntax == src.syntax
    assert prose.info["prose_guess_fallbacks"] == 1


@pytest.mark.parametrize(
    "field", ["reasoning_content", "tool", "json", "fenced_json", "nested_call"]
)
def test_embedded_code(tmp_path: Path, field: str) -> None:
    src = (CPU / "percentile" / "target.py").read_text()
    code = src.replace("samples", "values").replace("window", "region")
    encoded = json.dumps({"code": code})
    turn: d.Row = {"role": "assistant", "content": "done"}
    messages = [turn]
    if field == "tool":
        messages.append({"role": "tool", "content": code})
    elif field == "reasoning_content":
        turn[field] = code
    elif field == "nested_call":
        turn["tool_calls"] = [{"name": "write", "arguments": {"payload": json.dumps([encoded])}}]
    else:
        turn["content"] = encoded if field == "json" else f"```json\n{encoded}\n```"
    path = tmp_path / "train"
    path.write_text(json.dumps({"problem_id": "train", "messages": messages}))
    report = d.check([path], [CPU / "percentile"])
    assert any(
        "ast" in cast(list[str], hit["signals"]) for hit in cast(list[d.Row], report["matches"])
    )


@pytest.mark.parametrize("n", [1, 2])
def test_system_ticket_not_hidden(tmp_path: Path, n: int) -> None:
    ticket = json.loads((OSS / "ledger/ticket.json").read_text())
    text = ticket["title"] + "\n" + ticket["description"]
    path = tmp_path / "train"
    path.write_text(
        (
            json.dumps(
                {
                    "problem_id": "task",
                    "messages": [
                        {"role": "system", "content": text},
                        {"role": "assistant", "content": "ok"},
                    ],
                }
            )
            + "\n"
        )
        * n
    )
    report = d.check([path], [OSS / "ledger"])
    assert report["matches"]
    assert text not in json.dumps(report)
    assert report["repeated_systems"] == (
        [] if n == 1 else [{"sha256": hashlib.sha256(text.encode()).hexdigest(), "rows": 2}]
    )


def test_licence_exclusions_are_limited() -> None:
    assert d.fingerprint("doc", ["# ordinary comment\ntext"]).info["template_lines_excluded"] == 0
    item = d.fingerprint(
        "doc",
        ["# SPDX-License-Identifier: MIT\n# Copyright 123\n# Copyright 456\n# ordinary comment"],
    )
    assert item.info["template_lines_excluded"] == 2
    assert d._grams(["#", "copyright", "456", "#", "ordinary", "comment"], 5) == item.tokens


@pytest.mark.parametrize("bad", ["missing", "manifest", "bases", "extra", "link", "unknown", "git"])
def test_refuse_incomplete_pack(tmp_path: Path, bad: str) -> None:
    pack = tmp_path / "copy"
    t = pack / "ledger"
    task(t, FUNCTION)
    if bad == "missing":
        (t / "hidden_tests.py").unlink()
    elif bad == "manifest":
        (pack / "manifest.json").write_text('{"tasks":[{"task_id":"other"}]}')
    elif bad == "bases":
        (pack / "bases.json").write_text('{"other":"abc"}')
    elif bad == "extra":
        (pack / "extra.md").write_text("extra")
    elif bad == "link":
        (pack / "other").symlink_to(CPU / "ledger")
    else:
        other = pack / (".git" if bad == "git" else "unknown")
        other.mkdir()
        (other / "README").write_text("text")
    with pytest.raises(ValueError):
        d.check([pack], [OSS / "window"])


def test_relative_pack_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task(tmp_path / "copy" / "ledger", FUNCTION)
    monkeypatch.chdir(tmp_path / "copy")
    result = d.check([Path(".")], [OSS / "ledger"])
    assert cast(list[d.Row], result["train"])[1]["id"] == "copy:ledger/target.py"
    assert cast(list[d.Row], result["held_out"])[0]["id"] == "oss-ticket-pack-v1:ledger/cases.json"


@pytest.mark.parametrize("limit", ["MAX_FEATURES", "MAX_WORK", "MAX_HITS", "MAX_BYTES"])
def test_fail_closed_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    path = tmp_path / "input"
    path.write_text(row("same words"))
    monkeypatch.setattr(d, limit, 0)
    with pytest.raises(ValueError):
        d.check([path], [path])


def test_row_item_and_stat_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "input"
    path.write_text(
        json.dumps(
            {
                "problem_id": "p",
                "metadata": {"extra": "x" * 500},
                "messages": [{"role": "assistant", "content": "ok"}],
            }
        )
    )
    monkeypatch.setattr(d, "MAX_ITEM", 250)
    with pytest.raises(ValueError, match="row too large"):
        d.check([path], [path])
    with pytest.raises(ValueError, match="item too large"):
        d.fingerprint("t", ["x" * 251])
    monkeypatch.setattr(d, "MAX_FILE", 128)
    with pytest.raises(ValueError, match="unsupported file"):
        d.check([path], [path])


def test_redacted_cli_failures(tmp_path: Path) -> None:
    path = tmp_path / "privateheldout"
    for content in (None, "[" * 50_000 + "]" * 50_000):
        if content:
            path.write_text(content)
        result = cli("--train", path, "--held-out", CPU)
        assert result.returncode == 2 and not result.stdout
        assert result.stderr == '{"error":"invalid input or resource limit; audit incomplete"}\n'
    bad = cli("--privateheldout")
    assert bad.returncode == 2 and bad.stderr == '{"error":"invalid arguments"}\n'


def chat(path: Path, system: str, user: str, answer: str) -> None:
    path.write_text(
        json.dumps(
            {
                "problem_id": path.name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    )


@pytest.mark.parametrize("train_role", ["system", "user"])
@pytest.mark.parametrize("held_role", ["system", "user"])
def test_chat_tickets_are_compared_without_answers(
    tmp_path: Path, train_role: str, held_role: str
) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    for ticket in OSS.glob("*/ticket.json"):
        data = json.loads(ticket.read_text())
        text = data["title"] + "\n" + data["description"]
        for path, role in ((train, train_role), (held, held_role)):
            # No newline before the task: only the prompt fragment may disappear.
            chat(
                path,
                prompt() + (text if role == "system" else ""),
                text if role == "user" else path.name,
                " ".join(f"{path.name}{i}" for i in range(400)),
            )
        report = d.check([train], [held])
        hits = cast(list[d.Row], report["matches"])
        assert any(
            m["signals"] == ["tokens"]
            and cast(list[d.Row], report["train"])[cast(int, m["train"])]["kind"] == "task"
            for m in hits
        )


@pytest.mark.parametrize(
    "mode,board", [("native", False), ("json", False), ("native", True), ("json", True)]
)
def test_prompt_modes_and_shas_are_not_tasks(tmp_path: Path, mode: str, board: bool) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    chat(train, prompt("c", mode, board), "sum the monthly totals", "summed")
    chat(held, prompt("B", mode, board), "validate a unix date", "validated")
    assert not d.check([train], [held])["matches"]


def test_identical_unknown_system_text_is_not_discarded(tmp_path: Path) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    for path in (train, held):
        chat(path, "common instruction " * 120, path.name, path.name + " answer")
    assert d.check([train], [held])["matches"]


@pytest.mark.parametrize("role", ["system", "user"])
def test_prompt_code_contributes_only_to_row_structure(tmp_path: Path, role: str) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    chat(
        train,
        prompt() + ("\n" + FUNCTION if role == "system" else ""),
        FUNCTION if role == "user" else "fix the helper",
        "finished",
    )
    chat(held, prompt("b"), "different request", RENAMED)
    report = d.check([train], [held])
    assert any(m["signals"] == ["ast"] for m in cast(list[d.Row], report["matches"]))
    for item in cast(list[d.Row], report["train"]):
        if item["kind"] == "task":
            assert item["ast_shingles"] == 0


def test_recover_inner_definition_in_partial_hunk() -> None:
    code = textwrap.indent(RENAMED, "    ")
    patch = (
        "@@ -1,4 +1,6 @@\n class Store:\n+"
        + code.replace("\n", "\n+")
        + "\n     def later(self):\n         if self.ready:"
    )
    item = d.fingerprint("patch", [patch])
    assert item.info["python_fallbacks"] == 1
    assert item.syntax == d.fingerprint("original", [FUNCTION], source=True).syntax


@pytest.mark.parametrize(
    "text", ['{"loss": NaN}', '{"key":1,"key":2}', r'{"x":"\ud800"}', 'Result: {"n": 1e999}']
)
def test_invalid_embedded_json_is_counted_not_fatal(tmp_path: Path, text: str) -> None:
    path = tmp_path / "input"
    path.write_text(
        json.dumps(
            {
                "problem_id": "task",
                "messages": [
                    {"role": "assistant", "content": "ok"},
                    {"role": "tool", "content": text},
                ],
            }
        )
    )
    result = cli("--train", path, "--held-out", CPU / "ledger")
    assert result.returncode == 0 and not result.stderr
    assert json.loads(result.stdout)["embedded_json"]["train"] == {
        "fallbacks": 1,
        "limit_reached": 0,
    }
    assert d.fingerprint("raw", [text]).tokens


@pytest.mark.parametrize(
    "prefix,suffix", [("Result: ", ""), ("", " Done."), ('{"id":1}\n', '\n{"id":2}')]
)
def test_json_adjacent_to_prose_or_another_document(prefix: str, suffix: str) -> None:
    item = d.fingerprint("text", [prefix + json.dumps({"code": RENAMED}) + suffix])
    assert item.syntax == d.fingerprint("original", [FUNCTION], source=True).syntax


def test_decoding_limits_keep_plain_text_and_bound_work(monkeypatch: pytest.MonkeyPatch) -> None:
    nested = "value"
    for _ in range(6):
        nested = json.dumps({"inner": nested})
    item = d.fingerprint("nested", [nested])
    assert item.tokens and item.info["embedded_json_limit_reached"]
    assert item.info["embedded_json_fallbacks"] == 1
    monkeypatch.setattr(d, "MAX_JSON_ATTEMPTS", 3)
    item = d.fingerprint("starts", ["[" * 200])
    assert item.tokens and item.info["embedded_json_limit_reached"]
    assert item.info["embedded_json_fallbacks"] == 4
    payload: object = "value"
    for _ in range(33):
        payload = [payload]
    with pytest.raises(ValueError, match="argument depth"):
        list(d._arguments(payload))


def test_system_items_consume_feature_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for path in (a, b):
        chat(path, "additional task description", d._GOAL, path.name)
    monkeypatch.setattr(d, "MAX_FEATURES", 2)
    with pytest.raises(ValueError, match="corpus too large"):
        d.check([a], [b])


def test_message_granularity_and_posting_scores(tmp_path: Path) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    for path, answer in ((train, FUNCTION), (held, RENAMED)):
        path.write_text(
            json.dumps(
                {
                    "problem_id": path.name,
                    "messages": [
                        {"role": "system", "content": prompt()},
                        {"role": "user", "content": "import and sort a log by its last timestamp"},
                        {"role": "assistant", "content": answer},
                        {"role": "tool", "content": OTHER},
                    ],
                }
            )
        )
    report = d.check([train], [held])
    assert report["pairs"] == 2
    assert [item["kind"] for item in cast(list[d.Row], report["train"])] == ["row", "task"]
    hits = cast(list[d.Row], report["matches"])
    assert len(hits) == 2
    left, right = (list(d._load(path, 1, d._Budget())) for path in (train, held))
    for i, hit in enumerate(hits):
        assert hit["train"] == hit["held_out"] == i
        assert hit["ast"] == d.score(left[i].syntax, right[i].syntax)
        assert hit["tokens"] == d.score(left[i].tokens, right[i].tokens)


def test_prompt_variants_preserve_same_line_tasks(tmp_path: Path) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    ticket = "Keep a running sum for each account without altering the original entries."
    guidance = [""] + [
        bench_guidance(indexer=indexer, seeded=seeded)
        for indexer in (False, True)
        for seeded in (False, True)
    ]
    for length in (7, 40, 64):
        for mode in ("native", "json"):
            for board in (False, True):
                problem = ProblemSpec.model_construct(base_sha="b" * length)
                base = build_live_system_prompt(problem, tool_mode=mode, allow_board_read=board)
                for suffix in guidance:
                    system = base + suffix
                    assert d._strip_prompt(system) == ""
                    assert d._strip_prompt(system + ticket) == ticket
                    assert d._strip_prompt(ticket + system) == ticket
    chat(train, prompt("e", "json", True) + guidance[-1] + ticket, "prepare the change", "ready")
    chat(held, prompt("d", "json", True), ticket, "checking")
    assert d.check([train], [held])["matches"]


@pytest.mark.parametrize(
    "system", ["Use the available tools and call finish when done.", "Be brief."]
)
def test_bridge_and_brevity_are_not_tasks(tmp_path: Path, system: str) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    for path in (train, held):
        chat(path, system, path.name, path.name + " answer")
    assert not d.check([train], [held])["matches"]
    task_text = "Group decoded form values in encounter order keeping blank values intact."
    chat(train, system + " " + task_text, "train text", "train answer")
    chat(held, prompt("f"), task_text, "held answer")
    assert d.check([train], [held])["matches"]


def test_later_user_task_and_system_token_isolation(tmp_path: Path) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    task_text = "Sort all input rows stably using the final column as the key."
    chat(train, "separate system text", "first request", " ".join(str(i) for i in range(200)))
    row_data = json.loads(train.read_text())
    row_data["messages"].append({"role": "user", "content": task_text})
    train.write_text(json.dumps(row_data))
    chat(held, prompt("f"), task_text, " ".join(str(i) for i in range(300, 500)))
    report = d.check([train], [held])
    assert any(
        cast(list[d.Row], report["train"])[cast(int, hit["train"])]["id"] == "train@1:1/user1"
        for hit in cast(list[d.Row], report["matches"])
    )
    parts = ["plain assistant response"]
    assert (
        d.fingerprint("row", parts, systems=[task_text]).tokens
        == d.fingerprint("row", parts).tokens
    )


def test_pair_limit_excludes_cross_kind_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    for path in (train, held):
        chat(path, prompt(), path.name, path.name + " answer")
    monkeypatch.setattr(d, "MAX_PAIRS", 2)
    assert d.check([train], [held])["pairs"] == 2
    monkeypatch.setattr(d, "MAX_PAIRS", 1)
    with pytest.raises(ValueError, match="corpus size"):
        d.check([train], [held])


@pytest.mark.parametrize(
    "tamper",
    [
        "empty_manifest",
        "empty_manifest_and_drop_task",
        "drop_task_cpu_lock",
        "drop_task_oss_lock",
        "empty_lock",
        "modified_locked_file",
    ],
)
def test_manifest_and_lock_inventory_fail_closed_cli(tmp_path: Path, tamper: str) -> None:
    train = tmp_path / "train.jsonl"
    train.write_text(row("unrelated training note"))
    if tamper == "drop_task_oss_lock":
        pack = tmp_path / "oss"
        shutil.copytree(OSS, pack)
        shutil.rmtree(pack / "window")
        (pack / "bases.json").unlink()
    else:
        pack = tmp_path / "cpu"
        shutil.copytree(CPU, pack)
        if tamper == "empty_manifest":
            (pack / "manifest.json").write_text("{}")
            (pack / "lock.json").unlink()
        elif tamper == "empty_manifest_and_drop_task":
            (pack / "manifest.json").write_text("{}")
            shutil.rmtree(pack / "percentile")
        elif tamper == "drop_task_cpu_lock":
            (pack / "manifest.json").unlink()
            shutil.rmtree(pack / "percentile")
        elif tamper == "empty_lock":
            (pack / "lock.json").write_text("{}")
        elif tamper == "modified_locked_file":
            (pack / "percentile" / "target.py").write_text("def stub():\n    return 0\n")
    result = cli("--train", train, "--held-out", pack)
    assert result.returncode == 2
    assert not result.stdout


@pytest.mark.parametrize("mode", ["attempts", "depth"])
def test_embedded_json_limit_exits_incomplete_not_clean(tmp_path: Path, mode: str) -> None:
    held = tmp_path / "held"
    task(held / "ledger", FUNCTION)
    train = tmp_path / "train.jsonl"
    if mode == "attempts":
        payload = "[" * (d.MAX_JSON_ATTEMPTS + 10) + json.dumps({"code": RENAMED})
    else:
        payload = RENAMED
        for _ in range(d.MAX_JSON_DEPTH + 1):
            payload = json.dumps({"inner": payload})
    train.write_text(row(payload))
    result = cli("--train", train, "--held-out", held)
    assert result.returncode == 2
    report = json.loads(result.stdout)
    assert report["status"] == "incomplete"
    assert report["incomplete"] is True
    assert report["matches"] == []
    assert report["embedded_json"]["train"]["limit_reached"] == 1


@pytest.mark.parametrize("same_message", [False, True])
def test_realistic_raw_source_plus_embedded_json_still_detects(
    tmp_path: Path, same_message: bool
) -> None:
    held_src = (CPU / "percentile" / "target.py").read_text()
    renamed_src = (
        held_src.replace("samples", "values")
        .replace("result", "output")
        .replace("window", "region")
    )
    raw_source = "\n".join(
        f"val_{i} = data[key_{i}] + len({{item_{i}: arr[idx_{i}]}}) + len([]) + len({{}})"
        for i in range(180)
    )
    encoded_copy = json.dumps({"code": renamed_src})
    train = tmp_path / "train.jsonl"
    if same_message:
        messages = [
            {"role": "assistant", "content": raw_source + "\n" + encoded_copy},
        ]
    else:
        messages = [
            {"role": "assistant", "content": "reading files"},
            {"role": "tool", "content": "[" * (d.MAX_JSON_ATTEMPTS + 10) + "\n" + raw_source},
            {"role": "assistant", "content": encoded_copy},
        ]
    train.write_text(json.dumps({"problem_id": "train:task", "messages": messages}) + "\n")
    result = cli("--train", train, "--held-out", CPU / "percentile")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "contaminated"
    assert any("ast" in cast(list[str], m["signals"]) for m in report["matches"])
    assert report["incomplete"] is (not same_message)


@pytest.mark.parametrize(
    "text",
    [
        RENAMED + "\n--- end\n",
        RENAMED + "\n```text\nsmall note\n```\n",
        "```text\nsmall note\n```\n" + RENAMED,
        "+++ fake/header.py\n" + RENAMED,
    ],
)
def test_fence_or_diff_marker_does_not_suppress_outside_ast(tmp_path: Path, text: str) -> None:
    held = tmp_path / "held"
    task(held / "ledger", FUNCTION)
    train = tmp_path / "train.jsonl"
    train.write_text(row(text))
    result = cli("--train", train, "--held-out", held)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert any("ast" in cast(list[str], m["signals"]) for m in report["matches"])


def test_multiline_signature_recovery_after_prose_cli(tmp_path: Path) -> None:
    original = (
        "def accumulate(items, factor, cap):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item * factor\n"
        "    return min(total, cap)\n"
    )
    multiline = (
        "Here is the rewritten helper:\n"
        "def tally(\n"
        "    rows,\n"
        "    scale,\n"
        "    limit,\n"
        "):\n"
        "    acc = 0\n"
        "    for row in rows:\n"
        "        acc += row * scale\n"
        "    return min(acc, limit)\n"
        "Summary: returns the bounded weighted total.\n"
    )
    annotated = (
        "Explanation before code:\n"
        "def tally(\n"
        "    rows: list[int],  # ): comment inside signature\n"
        "    scale: int = 1,\n"
        "    limit: int = 10,\n"
        ") -> int:\n"
        "    acc = 0\n"
        "    for row in rows:\n"
        "        acc += row * scale\n"
        "    return min(acc, limit)\n"
    )
    held = tmp_path / "held"
    task(held / "ledger", original)
    train = tmp_path / "train.jsonl"
    for candidate in (multiline, annotated):
        train.write_text(row(candidate))
        result = cli("--train", train, "--held-out", held)
        assert result.returncode == 1
        report = json.loads(result.stdout)
        assert any("ast" in cast(list[str], m["signals"]) for m in report["matches"])


@pytest.mark.parametrize(
    "field",
    ["diff", "prompt", "completion", "reasoning", "function_call"],
)
def test_supported_extra_content_fields_detect_contamination_cli(
    tmp_path: Path, field: str
) -> None:
    held_src = (CPU / "percentile" / "target.py").read_text()
    train = tmp_path / "train.jsonl"
    record: d.Row
    if field == "diff":
        patch = "--- a/target.py\n+++ b/target.py\n@@ -0,0 +1,2 @@\n" + "\n".join(
            f"+{line}" for line in held_src.splitlines()
        )
        record = {
            "problem_id": "train:task",
            "messages": [{"role": "assistant", "content": "done"}],
            "diff": patch,
        }
    elif field == "prompt":
        record = {
            "problem_id": "train:task",
            "prompt": held_src,
            "completion": "ready",
        }
    elif field == "completion":
        record = {
            "problem_id": "train:task",
            "prompt": "implement the helper",
            "completion": held_src,
        }
    elif field == "reasoning":
        record = {
            "problem_id": "train:task",
            "messages": [{"role": "assistant", "content": "done", "reasoning": held_src}],
        }
    else:
        record = {
            "problem_id": "train:task",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {
                        "name": "write_file",
                        "arguments": json.dumps({"code": held_src}),
                    },
                }
            ],
        }
    train.write_text(json.dumps(record) + "\n")
    result = cli("--train", train, "--held-out", CPU / "percentile")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "contaminated"
    assert report["matches"]


@pytest.mark.parametrize(
    "record",
    [
        {
            "problem_id": "train:task",
            "messages": [{"role": "assistant", "content": "ok"}],
            "solution": FUNCTION,
        },
        {
            "problem_id": "train:task",
            "messages": [{"role": "assistant", "content": "ok"}],
            "chosen": [{"role": "assistant", "content": FUNCTION}],
        },
        {
            "problem_id": "train:task",
            "messages": [{"role": "assistant", "content": "ok", "thinking": FUNCTION}],
        },
        {
            "problem_id": "train:task",
            "messages": [
                {"role": "user", "content": "hi", "reasoning": FUNCTION},
                {"role": "assistant", "content": "ok"},
            ],
        },
        {
            "problem_id": "train:task",
            "metadata": {"notes": FUNCTION},
            "messages": [{"role": "assistant", "content": "ok"}],
        },
    ],
)
def test_unknown_content_bearing_fields_fail_closed_cli(tmp_path: Path, record: d.Row) -> None:
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(record) + "\n")
    result = cli("--train", train, "--held-out", CPU / "ledger")
    assert result.returncode == 2
    assert not result.stdout


@pytest.mark.parametrize(
    "header",
    [
        "@@ -1,1 +1,9 @@\n\n",
        "@@ -1,2 +1,9 @@\n-old = 1\n\n",
    ],
)
def test_diff_hunk_blank_first_context_line_detects_ast_cli(tmp_path: Path, header: str) -> None:
    held = tmp_path / "held"
    task(held / "ledger", FUNCTION)
    train = tmp_path / "train.jsonl"
    renamed_patch = header + "\n".join(f"+{line}" for line in RENAMED.splitlines()) + "\n"
    train.write_text(row(renamed_patch))
    result = cli("--train", train, "--held-out", held)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert any("ast" in cast(list[str], m["signals"]) for m in report["matches"])

    for task_name in ("lru", "percentile", "scheduler"):
        held_src = (CPU / task_name / "target.py").read_text()
        patch = header + "\n".join(f"+{line}" for line in held_src.splitlines()) + "\n"
        train.write_text(row(patch))
        res = cli("--train", train, "--held-out", CPU / task_name)
        assert res.returncode == 1
        task_report = json.loads(res.stdout)
        assert any("ast" in cast(list[str], m["signals"]) for m in task_report["matches"])


def test_corpus_bridge_tools_and_token_count_method_cli(tmp_path: Path) -> None:
    canonical_tools = openai_tool_schemas(include_board_read=True, bench=True)
    base_row: d.Row = {
        "messages": [
            {"role": "system", "content": prompt()},
            {"role": "user", "content": "Optimize unrelated alpha helper."},
            {
                "role": "assistant",
                "content": "Updated alpha helper.",
                "reasoning_content": "Checked alpha loop bounds.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "finish", "arguments": {"summary": "done"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "finish", "content": "ok"},
        ],
        "tools": canonical_tools,
        "token_count": 128,
        "token_count_method": "student_tokenizer",
        "metadata": {
            "record_id": "rec_1",
            "problem_id": "cpu-perf-regression-v1:postings",
            "attempt_id": "att_1",
            "parent_attempt_id": None,
            "root_attempt_id": "att_1",
            "split_key": "cpu-perf-regression-v1:postings:att_1",
            "receipt_id": "rcpt_1",
            "run_id": "run_1",
            "base_sha": "a" * 40,
            "metric": 0.42,
            "baseline_metric": 1.0,
            "improvement_ratio": 0.58,
            "delta_pct": -58.0,
            "evidence_level": 2,
            "replicates": 3,
            "model_id": "qwen4",
            "provider_model": "qwen4",
            "served_model": "qwen4",
            "rights_class": "open_weight_oss",
            "provenance": "router_attested",
        },
    }
    train = tmp_path / "sft_train.jsonl"
    train.write_text(json.dumps(base_row) + "\n")
    clean_pack = cli("--train", train, "--held-out", CPU / "percentile")
    assert clean_pack.returncode == 0
    assert json.loads(clean_pack.stdout)["matches"] == []

    # Two unrelated corpus_bridge rows sharing canonical tools must not falsely collide.
    peer_row = json.loads(json.dumps(base_row))
    peer_row["messages"][1]["content"] = "Refactor unrelated beta scheduler."
    peer_row["messages"][2]["content"] = "Completed beta change."
    peer_row["messages"][2]["reasoning_content"] = "Verified beta invariants."
    peer_row["metadata"]["problem_id"] = "cpu-perf-regression-v1:nearest"
    held_jsonl = tmp_path / "sft_val.jsonl"
    held_jsonl.write_text(json.dumps(peer_row) + "\n")
    clean_pair = cli("--train", train, "--held-out", held_jsonl)
    assert clean_pair.returncode == 0
    assert json.loads(clean_pair.stdout)["matches"] == []

    # Held-out code hidden inside top-level tools must be detected (including AST).
    held_src = (CPU / "percentile" / "target.py").read_text()
    tainted_row = json.loads(json.dumps(base_row))
    tainted_row["tools"][0]["function"]["description"] = held_src
    train.write_text(json.dumps(tainted_row) + "\n")
    leaked = cli("--train", train, "--held-out", CPU / "percentile")
    assert leaked.returncode == 1
    leaked_report = json.loads(leaked.stdout)
    assert leaked_report["status"] == "contaminated"
    assert any("ast" in cast(list[str], m["signals"]) for m in leaked_report["matches"])

    # Malformed tools payloads must fail closed.
    for bad_tools in (
        "not-a-list",
        [{"type": "function", "function": {"name": "x"}, "extra": "y"}],
    ):
        bad_row = json.loads(json.dumps(base_row))
        bad_row["tools"] = bad_tools
        train.write_text(json.dumps(bad_row) + "\n")
        bad_res = cli("--train", train, "--held-out", CPU / "percentile")
        assert bad_res.returncode == 2
        assert not bad_res.stdout


@pytest.mark.parametrize("tamper", ["target", "malformed_digest", "bench"])
def test_manifest_only_pack_verifies_sha256_digests_cli(tmp_path: Path, tamper: str) -> None:
    pack = tmp_path / "cpu"
    shutil.copytree(CPU, pack)
    (pack / "lock.json").unlink()
    train = tmp_path / "train.jsonl"
    train.write_text(row("unrelated training note"))

    # Untampered manifest-only pack passes cleanly.
    ok = cli("--train", train, "--held-out", pack)
    assert ok.returncode == 0

    if tamper == "target":
        (pack / "percentile" / "target.py").write_text("def unrelated_valid():\n    return 42\n")
    elif tamper == "malformed_digest":
        manifest = json.loads((pack / "manifest.json").read_text())
        manifest["tasks"][0]["sha256"]["target.py"] = "not-a-valid-sha256"
        (pack / "manifest.json").write_text(json.dumps(manifest))
    else:
        (pack / "bench.py").write_text("# tampered bench\n")

    failed = cli("--train", train, "--held-out", pack)
    assert failed.returncode == 2
    assert not failed.stdout
