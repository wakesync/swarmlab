"""Validate board/tasks/*.yaml against BoardTask and check local Markdown links.

The link checker covers two Markdown link forms in docs/ and board/:

- Inline links: ``[text](target)``, optionally ``[text](<target> "title")``.
- Reference-style link definitions: ``[label]: target`` at the start of a line,
  optionally indented up to three spaces and followed by a title.

Links inside fenced code blocks and inline code spans are ignored. External
targets (any URI scheme such as ``https:`` or ``mailto:``), site-absolute
paths (``/...``), and same-page anchors (``#...``) are skipped. For relative
targets, ``#fragment`` and ``?query`` suffixes are dropped and the remaining
path must exist relative to the Markdown file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import cast

import pytest
import yaml

from swarmlab.contracts import BoardTask

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "board" / "tasks"
LINK_DIRS = (ROOT / "docs", ROOT / "board")

_FENCE = re.compile(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)")
_INLINE_CODE = re.compile(r"(`+)[^`\n]+\1")
_LINK = re.compile(r"(?<!\\)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_REF_DEF = re.compile(r"(?m)^ {0,3}\[(?!\^)[^\]\n]+\]:[ \t]*<?([^\s>]+)>?")
_EXTERNAL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:|^/|^#")


def _task_files() -> list[Path]:
    return sorted(TASKS_DIR.glob("*.yaml"))


def _load_task(path: Path) -> BoardTask:
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"{path.name}: not a YAML mapping"
    return BoardTask.model_validate(cast(dict[str, object], raw))


def _markdown_files() -> list[Path]:
    files: list[Path] = []
    for base in LINK_DIRS:
        files.extend(p for p in base.rglob("*.md") if p.is_file())
    return sorted(files)


def _relative_links(text: str) -> list[str]:
    stripped = _INLINE_CODE.sub(" ", _FENCE.sub(" ", text))
    targets = [m.group(1) for m in _LINK.finditer(stripped)]
    targets.extend(m.group(1) for m in _REF_DEF.finditer(stripped))
    links: list[str] = []
    for target in targets:
        if _EXTERNAL.match(target):
            continue
        path = target.split("#", 1)[0].split("?", 1)[0]
        if path:
            links.append(path)
    return links


def test_board_has_tasks() -> None:
    assert _task_files(), "board/tasks/ must contain at least one task"


@pytest.mark.parametrize("path", _task_files(), ids=lambda p: p.name)
def test_task_validates_against_board_task(path: Path) -> None:
    task = _load_task(path)
    assert task.task_id == path.stem, f"{path.name}: task_id must match file name"
    assert task.created_at.utcoffset() is not None, f"{path.name}: created_at must be tz-aware"
    assert task.updated_at.utcoffset() is not None, f"{path.name}: updated_at must be tz-aware"
    assert task.updated_at >= task.created_at, f"{path.name}: updated_at precedes created_at"
    assert "\u2014" not in path.read_text(encoding="utf-8"), f"{path.name}: contains em-dash"


def test_task_ids_unique_and_dependencies_resolve() -> None:
    tasks = [_load_task(p) for p in _task_files()]
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids)), f"duplicate task_id values: {ids}"
    known = set(ids)
    for task in tasks:
        assert task.task_id not in task.depends_on, f"{task.task_id}: depends on itself"
        missing = [dep for dep in task.depends_on if dep not in known]
        assert not missing, f"{task.task_id}: unknown depends_on {missing}"


def test_task_dependency_graph_is_acyclic() -> None:
    graph = {t.task_id: t.depends_on for t in (_load_task(p) for p in _task_files())}
    done: set[str] = set()
    visiting: set[str] = set()

    def visit(node: str) -> None:
        if node in done:
            return
        assert node not in visiting, f"dependency cycle through {node}"
        visiting.add(node)
        for dep in graph.get(node, ()):
            visit(dep)
        visiting.discard(node)
        done.add(node)

    for node in sorted(graph):
        visit(node)


def test_relative_markdown_links_exist() -> None:
    broken: list[str] = []
    for page in _markdown_files():
        for link in _relative_links(page.read_text(encoding="utf-8")):
            if not (page.parent / link).exists():
                broken.append(f"{page.relative_to(ROOT)}: {link}")
    assert not broken, f"broken relative links: {broken}"


def test_link_extractor_ignores_code_and_external() -> None:
    sample = (
        "[a](ok.md) [b](https://example.com) [c](#anchor)\n"
        "`[d](inline.md)`\n"
        "```\n[e](fenced.md)\n```\n"
        "[f](dir/page.md#section)\n"
    )
    assert _relative_links(sample) == ["ok.md", "dir/page.md"]


def test_link_extractor_handles_inline_variants() -> None:
    sample = '[a](<spaced.md>) [b](titled.md "Title") [c](mailto:x@example.com) [d](/abs.md)\n'
    assert _relative_links(sample) == ["spaced.md", "titled.md"]


def test_link_extractor_handles_reference_definitions() -> None:
    sample = (
        "See [the guide][guide] and [ext][ext].\n"
        "\n"
        "[guide]: docs/AGENT_GUIDE.md#orient\n"
        '   [titled]: <other.md> "Title"\n'
        "[ext]: https://example.com\n"
        "[anchor]: #section\n"
        "    [code]: indented-code.md\n"
        "```\n[fenced]: fenced.md\n```\n"
        "`[span]: span.md`\n"
    )
    assert _relative_links(sample) == ["docs/AGENT_GUIDE.md", "other.md"]


def test_broken_reference_definition_is_reported(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text("[ok]: page.md\n[missing]: nope.md\n", encoding="utf-8")
    links = _relative_links(page.read_text(encoding="utf-8"))
    broken = [link for link in links if not (page.parent / link).exists()]
    assert broken == ["nope.md"]
