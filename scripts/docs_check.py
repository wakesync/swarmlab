#!/usr/bin/env python3
"""Check Markdown link targets and discoverability of docs pages.

Validation of #anchor heading targets is currently deferred.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

INDEXES = ("README.md", "docs/ARCHITECTURE.md", "CONTRIBUTING.md")
DESTINATION = r"<([^>\n]*)>|((?:\\.|\([^()\n]*\)|[^\s()])*)"
INLINE = re.compile(
    r"(?<!\\)\]\(\s*(?:" + DESTINATION + r""")(?:\s+(?:"[^"\n]*"|'[^'\n]*'|\([^()\n]*\)))?\s*\)"""
)
REFERENCE = re.compile(r"^ {0,3}\[[^\]\n]+\]:[ \t]*(?:" + DESTINATION + r")", re.MULTILINE)
NON_LINK_TEXT = re.compile(
    r"(?ms)^(?: {4}|\t)[^\n]*|^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)|<!--.*?-->|(`+)[^`]+\2"
)
EXTERNAL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:|^/")


def _relative_links(text: str) -> Iterator[tuple[int, str]]:
    # Blank out code and comments while preserving original line numbers.
    text = NON_LINK_TEXT.sub(lambda m: " " + "\n" * m[0].count("\n"), text)
    matches = sorted((*INLINE.finditer(text), *REFERENCE.finditer(text)), key=lambda m: m.start())
    for match in matches:
        destination = match[1] if match[1] is not None else match[2]
        if not destination or EXTERNAL.match(destination):
            continue
        path = destination.split("#", 1)[0].split("?", 1)[0]
        path = unquote(re.sub(r"\\([ !-~])", r"\1", path))
        if path:
            yield text.count("\n", 0, match.start()) + 1, path


def check_docs(root: Path) -> list[str]:
    """Report broken local links and docs pages missing from all entry points."""
    violations: list[str] = []
    docs = {p for p in (root / "docs").rglob("*.md") if p.is_file()}
    pages = docs | set(root.glob("*.md")) | set((root / "board").rglob("*.md"))
    indexes = {root / name for name in INDEXES}
    linked: set[Path] = set()
    for page in sorted(pages):
        if not page.is_file():
            continue
        for line, destination in _relative_links(page.read_text(encoding="utf-8")):
            target = page.parent / destination
            if not target.exists():
                violations.append(
                    f"{page.relative_to(root)}:{line}: broken local link: {destination}"
                )
            elif page in indexes:
                linked.add(target.resolve())

    # The architecture page is itself an index, so it need not link to itself.
    for page in sorted(docs - indexes):
        if page.resolve() not in linked:
            violations.append(f"{page.relative_to(root)}: not linked from {', '.join(INDEXES)}")
    return violations


def main() -> int:
    violations = check_docs(Path(__file__).resolve().parents[1])
    for violation in violations:
        print(violation)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
