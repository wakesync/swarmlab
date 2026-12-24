"""Accept a conservative, unambiguous subset of Git unified diffs."""

import fnmatch
import re
from dataclasses import dataclass

PATH_TOO_LONG = "path too long for a checkout (over 4094 characters)"
OVERSIZED_PATCH = "oversized patch"


class PatchGuardViolation(ValueError):
    pass


@dataclass(frozen=True)
class PatchGuardResult:
    ok: bool
    touched_paths: tuple[str, ...]
    reason: str | None = None


def parse_hunk_header(line: str) -> tuple[int, int, int, int]:
    match = re.fullmatch(
        r"@@ -([0-9]{1,8})(?:,([0-9]{1,8}))? \+([0-9]{1,8})(?:,([0-9]{1,8}))? @@(?: .*)?", line
    )
    if not match or any(n > "10000000" for n in match.groups("1") if len(n) == 8):
        raise PatchGuardViolation("invalid hunk header")
    old, left, new, right = match.groups("1")
    return int(old), int(left), int(new), int(right)


def inspect_unified_diff(
    patch_diff: str,
    allowed_paths: tuple[str, ...],
    frozen_paths: tuple[str, ...],
    max_bytes: int = 1_048_576,
    *,
    verifier_targets: tuple[str, ...] = (),
) -> PatchGuardResult:
    paths: set[str] = set()

    def normalize(patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            if (
                not pattern.rstrip("/")
                or pattern.startswith("/")
                or ".." in pattern
                or "." in pattern.split("/")
                or "//" in pattern
                or "\\" in pattern
                or not pattern.isprintable()
            ):
                raise PatchGuardViolation("invalid path pattern")
        return tuple(pattern.rstrip("/").casefold() for pattern in patterns)

    def path(raw: str, prefix: str = "") -> str:
        if prefix and not raw.startswith(prefix):
            raise PatchGuardViolation("invalid file prefix")
        p = raw.removeprefix(prefix)
        if len(p) > 4094:
            raise PatchGuardViolation(PATH_TOO_LONG)
        if not re.fullmatch(r"[A-Za-z0-9_+./@-]+", p) or any(
            s.lower() in ("", ".", "..", ".git") for s in p.split("/")
        ):
            raise PatchGuardViolation("unsafe path")

        def matches(patterns: tuple[str, ...]) -> bool:
            # The path, any parent directory or "." may match. Adding "/" and "/*" tests
            # every parent at once; one by one is quadratic in the path's depth.
            whole = p.casefold() + "/"
            return any(
                fnmatch.fnmatchcase(whole, pat + "/*") or fnmatch.fnmatchcase(".", pat)
                for pat in patterns
            )

        if matches(frozen_paths) or p.casefold() in targets:
            raise PatchGuardViolation("frozen path")
        if not matches(allowed_paths):
            raise PatchGuardViolation("outside allowed paths")
        paths.add(p)
        return p

    try:
        allowed_paths = normalize(allowed_paths)
        frozen_paths = normalize(frozen_paths)
        targets = {p.casefold() for p in verifier_targets}
        sections: set[str] = set()
        if len(patch_diff.encode()) > max_bytes:
            raise PatchGuardViolation(OVERSIZED_PATCH)
        if "\0" in patch_diff or "\r" in patch_diff:
            raise PatchGuardViolation("invalid control character")
        lines = patch_diff.removesuffix("\n").split("\n")
        i = 0
        while i < len(lines):
            gitpaths: tuple[str, str] | None = None
            if lines[i].startswith("diff --git "):
                a, b = lines[i][11:].split(" ")
                gitpaths = (path(a, "a/"), path(b, "b/"))
                i += 1
                while i < len(lines) and not lines[i].startswith("--- "):
                    line = lines[i]
                    i += 1
                    if line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
                        path(line.split(" ", 2)[2])
                        raise PatchGuardViolation("unsupported path move")
                    if re.fullmatch(
                        r"(?:(?:old|new) mode|(?:deleted|new) file mode|index [0-9a-f]+\.\.[0-9a-f]+) 120000",
                        line,
                    ):
                        raise PatchGuardViolation("symlink mode")
                    if not re.fullmatch(
                        r"(?:index [0-9a-f]+\.\.[0-9a-f]+(?: 100(?:644|755))?|(?:new|deleted) file mode 100(?:644|755))",
                        line,
                    ):
                        raise PatchGuardViolation("unsupported or binary metadata")
            a, b = lines[i : i + 2]
            i += 2
            if not a.startswith("--- ") or not b.startswith("+++ "):
                raise PatchGuardViolation("invalid file headers")
            old = None if a == "--- /dev/null" else path(a[4:], "a/")
            new = None if b == "+++ /dev/null" else path(b[4:], "b/")
            if (
                not (old or new)
                or (old and new and old != new)
                or (gitpaths and gitpaths != (old or new, new or old))
            ):
                raise PatchGuardViolation("inconsistent targets")
            target = (old or new or "").casefold()
            if target in sections:
                raise PatchGuardViolation("duplicate diff section")
            sections.add(target)
            hunks = 0
            while i < len(lines) and lines[i].startswith("@@ "):
                _, left, _, right = parse_hunk_header(lines[i])
                i += 1
                hunks += 1
                while left or right:
                    tag = lines[i][0]
                    i += 1
                    if tag not in " +-":
                        raise PatchGuardViolation("invalid hunk body")
                    left -= tag != "+"
                    right -= tag != "-"
                    if min(left, right) < 0:
                        raise PatchGuardViolation("invalid line counts")
                    if i < len(lines) and lines[i] == r"\ No newline at end of file":
                        i += 1
            if not hunks:
                raise PatchGuardViolation("missing hunk")
    except (ValueError, IndexError) as exc:
        return PatchGuardResult(
            False,
            tuple(sorted(paths)),
            str(exc) if isinstance(exc, PatchGuardViolation) else "malformed diff",
        )
    return PatchGuardResult(True, tuple(sorted(paths)))
