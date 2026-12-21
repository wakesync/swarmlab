"""Replay first-party regression tests inside the Witness sandbox.

The outer sandbox enforces patch scope and read-only sources. AST screening
is not isolation, and a reproducible assertion still needs semantic review.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import operator
import os
import re
import secrets
import select
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from swarmlab.adapters._liquid_fuzzer_plugin import (
    MAX_REPORT_BYTES,
    REPORT_FD_ENV,
    REPORT_VERSION,
    SEED_ENV,
)
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec

MAX_SOURCE_BYTES = 256 * 1024
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_TEST_FILENAME_RE = re.compile(r"test_\w+\.py")
_ALLOWED_DIR_RE = re.compile(r"tests/fuzz_generated(?:/[\w-]+)*/\*\*")

_DUNDER_INTERNALS = frozenset(
    {
        "__code__",
        "__globals__",
        "__builtins__",
        "__dict__",
        "__class__",
        "__subclasses__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__import__",
        "__loader__",
        "__spec__",
        "__mro__",
        "__bases__",
        "co_filename",
        "co_firstlineno",
    }
)

_BANNED_MODULES = frozenset(
    {
        "atexit",
        "builtins",
        "types",
        "inspect",
        "gc",
        "sys",
        "os",
        "posix",
        "ctypes",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
        "shutil",
        "multiprocessing",
        "signal",
        "pty",
        "io",
        "_io",
        "importlib",
        "_imp",
        "unittest.mock",
        "mock",
    }
)

_BANNED_NAMES = _BANNED_MODULES | frozenset(
    {
        "open",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "exec",
        "eval",
        "compile",
        "__import__",
        "monkeypatch",
        "_exit",
        "exit",
        "pytest_plugins",
        "fail",
        "xfail",
        "skip",
        "skipif",
    }
)

_BANNED_ATTRS = frozenset(
    {
        "open",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "exec",
        "eval",
        "compile",
        "__import__",
        "monkeypatch",
        "mock",
        "_exit",
        "exit",
        "pytest_plugins",
        "fail",
        "xfail",
        "skip",
        "skipif",
    }
)

_ADVISORY_EXC_TYPES = frozenset({"TypeError", "AttributeError"})
_IGNORED_EXC_TYPES = frozenset(
    {"ImportError", "SyntaxError", "ModuleNotFoundError", "FixtureLookupError"}
)


def _text(value: object) -> None:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("invalid text")


def _strings(values: tuple[str, ...]) -> None:
    if type(values) is not tuple or not values:
        raise ValueError("expected nonempty tuple")
    for value in values:
        _text(value)


def _number(value: object, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError("invalid integer")


def _module(package: str) -> str:
    return package.removeprefix("src/").replace("/", ".")


def _matches_target(module_name: str, target_packages: tuple[str, ...]) -> bool:
    dotted = module_name + "."
    return any(dotted.startswith(_module(pkg) + ".") for pkg in target_packages)


def _sanitize_excerpt(raw: str, fallback: str, limit: int = 300) -> str:
    normalized = _HEX_RE.sub("0x<ADDR>", raw)
    cleaned = "".join(ch if (ch.isprintable() and not ch.isspace()) else " " for ch in normalized)
    collapsed = " ".join(cleaned.split())[:limit].strip()
    if collapsed and collapsed.isprintable():
        return collapsed
    safe_fallback = "".join(
        ch if (ch.isprintable() and not ch.isspace()) else " " for ch in fallback
    )
    return " ".join(safe_fallback.split())[:limit].strip() or "Error"


@dataclass(frozen=True)
class FuzzTargetSpec:
    problem_id: str
    title: str
    repo_url: str
    base_sha: str
    target_packages: tuple[str, ...]
    allowed_paths: tuple[str, ...]
    frozen_paths: tuple[str, ...]
    repro_replays: int = 3
    timeout_seconds: int = 300
    per_replay_timeout_s: int = 60
    base_seed: int = 1337

    def __post_init__(self) -> None:
        for field in (self.problem_id, self.title, self.repo_url, self.base_sha):
            _text(field)
        for group in (self.target_packages, self.allowed_paths, self.frozen_paths):
            _strings(group)
        for path in self.allowed_paths + self.frozen_paths:
            if set(path.split("/")) & {"", ".", ".."} or "\\" in path or ":" in path:
                raise ValueError("unsafe path")
        for path in self.allowed_paths:
            if not _ALLOWED_DIR_RE.fullmatch(path):
                raise ValueError("outside generated tests")
            root = Path(path[:-3])
            for package in self.target_packages:
                parts = _module(package).split(".")
                target = Path(*parts)
                if (
                    not all(p.isidentifier() for p in parts)
                    or root.is_relative_to(target)
                    or target.is_relative_to(root)
                ):
                    raise ValueError("invalid or overlapping package")
        _number(self.repro_replays, 2)
        _number(self.timeout_seconds, 1)
        _number(self.per_replay_timeout_s, 1)
        _number(self.base_seed, 0)
        if self.timeout_seconds > 86400:
            raise ValueError("timeout exceeds contract")
        if self.repro_replays * self.per_replay_timeout_s > self.timeout_seconds:
            raise ValueError("replay budget exceeds timeout_seconds")


LIQUID_FUZZER_PRESETS = {
    f"swarmlab-{name}-fuzz": FuzzTargetSpec(
        f"swarmlab-{name}-fuzz",
        f"Regression properties for {name}",
        "https://github.com/wakesync/swarmlab.git",
        "f41a3c153132e08899e34bfce2c4b04f0f48816a",
        (f"swarmlab.{name}",),
        (f"tests/fuzz_generated/{name}/**",),
        ("src/**", "scripts/**", "pyproject.toml", "tests/test_*.py", "tests/conftest.py"),
    )
    for name in ("core", "contracts")
}


def get_liquid_fuzzer_preset(name: str) -> FuzzTargetSpec:
    return LIQUID_FUZZER_PRESETS[name]


def build_liquid_fuzzer_problem(target: FuzzTargetSpec) -> ProblemSpec:
    command = ["python3", "-m", "swarmlab.adapters.liquid_fuzzer", "verify", "--repo-root", "."]
    for path in target.allowed_paths:
        command.extend(("--allowed-dir", path[:-3]))
    for package in target.target_packages:
        command.extend(("--target-pkg", package))
    command.extend(("--replays", str(target.repro_replays)))
    command.extend(("--timeout", str(target.per_replay_timeout_s)))
    command.extend(("--base-seed", str(target.base_seed), "--json"))
    return ProblemSpec(
        problem_id=target.problem_id,
        title=target.title,
        repo_url=target.repo_url,
        base_sha=target.base_sha,
        allowed_paths=target.allowed_paths,
        frozen_paths=target.frozen_paths,
        description="Add test_*.py regression properties for " + ", ".join(target.target_packages),
        verifier=VerifierSpec(
            command=tuple(command),
            timeout_seconds=target.timeout_seconds,
            metric_key="verified_unique_bugs",
            direction=MetricDirection.MAXIMIZE,
            parse_mode="json_stdout",
        ),
    )


@dataclass(frozen=True)
class BugReproReceipt:
    repro_id: str
    category: str
    signature: str
    test_nodeid: str
    target_frame: str | None
    reproduced_count: int
    seed: int
    excerpt: str

    def __post_init__(self) -> None:
        for value in (self.signature, self.test_nodeid, self.excerpt, self.repro_id):
            _text(value)
        if (
            self.category not in ("crash", "invariant_violation")
            or self.repro_id != hashlib.sha256(self.signature.encode()).hexdigest()
        ):
            raise ValueError("invalid receipt")
        if self.category == "crash" or self.target_frame is not None:
            _text(self.target_frame)
        _number(self.reproduced_count, 2)
        _number(self.seed, 0)


@dataclass(frozen=True)
class FuzzVerifyResult:
    verdict: str
    verified_unique_bugs: int = 0
    receipts: tuple[BugReproReceipt, ...] = ()
    flaky_failures: tuple[str, ...] = ()
    anti_vacuity_flags: tuple[str, ...] = ()
    advisory_type_errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _number(self.verified_unique_bugs, 0)
        for group in (self.flaky_failures, self.anti_vacuity_flags, self.advisory_type_errors):
            if group != ():
                _strings(group)
        if type(self.receipts) is not tuple or any(
            type(r) is not BugReproReceipt for r in self.receipts
        ):
            raise ValueError("invalid receipts")
        if (
            self.verified_unique_bugs != len(self.receipts)
            or len({r.repro_id for r in self.receipts}) != len(self.receipts)
            or self.verdict != ("pass" if self.receipts else "fail")
            or (self.receipts and self.anti_vacuity_flags)
        ):
            raise ValueError("inconsistent score")


@dataclass(frozen=True)
class _TestFuncInfo:
    rel_file: str
    class_name: str | None
    func_name: str
    target_calls: frozenset[str]
    target_refs: frozenset[str]


@dataclass(frozen=True)
class _FileAnalysis:
    flags: tuple[str, ...]
    tests: dict[tuple[str, str | None, str], _TestFuncInfo]


def _open_dir_nofollow(path: Path) -> int:
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _open_dir_relative(root_fd: int, parts: tuple[str, ...]) -> int:
    cur_fd = os.dup(root_fd)
    try:
        for part in parts:
            if not part or part in {".", ".."} or "/" in part or "\\" in part:
                raise ValueError("unsafe path")
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _read_regular_file_fd(dir_fd: int, name: str, max_bytes: int = MAX_SOURCE_BYTES) -> bytes:
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("unsafe path")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("oversized or invalid file")
        if st.st_size > max_bytes:
            raise ValueError("oversized or invalid file")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("oversized or invalid file")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_regular_file_path(
    path: Path, repo_root: Path | None = None, max_bytes: int = MAX_SOURCE_BYTES
) -> bytes:
    if ".." in path.parts:
        raise ValueError("symlink or traversal")
    if repo_root is not None:
        rel = path.relative_to(repo_root) if path.is_absolute() else path
        if not rel.parts:
            raise ValueError("unsafe path")
        root_fd = _open_dir_nofollow(repo_root)
        try:
            parent_fd = _open_dir_relative(root_fd, rel.parts[:-1])
            try:
                return _read_regular_file_fd(parent_fd, rel.parts[-1], max_bytes=max_bytes)
            finally:
                os.close(parent_fd)
        finally:
            os.close(root_fd)
    parent_fd = _open_dir_nofollow(path.parent)
    try:
        return _read_regular_file_fd(parent_fd, path.name, max_bytes=max_bytes)
    finally:
        os.close(parent_fd)


def _walk_discovered_dir(root: Path, dir_fd: int, rel_dir: Path) -> list[Path]:
    files: list[Path] = []
    for entry in sorted(os.listdir(dir_fd)):
        st = os.lstat(entry, dir_fd=dir_fd)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError("symlink or traversal")
        if stat.S_ISDIR(st.st_mode):
            child_fd = os.open(entry, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            try:
                files.extend(_walk_discovered_dir(root, child_fd, rel_dir / entry))
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(st.st_mode) and _TEST_FILENAME_RE.fullmatch(entry):
            files.append(root / rel_dir / entry)
        else:
            raise ValueError("unexpected generated file")
    return files


def _discover(root: Path, rel_dir: Path) -> list[Path]:
    root_fd = _open_dir_nofollow(root)
    try:
        dir_fd = _open_dir_relative(root_fd, rel_dir.parts)
        try:
            return _walk_discovered_dir(root, dir_fd, rel_dir)
        finally:
            os.close(dir_fd)
    finally:
        os.close(root_fd)


def _ensure_safe_dir_fd(directory: Path) -> int:
    if directory.is_symlink():
        raise ValueError("symlink destination")
    if directory.exists():
        return _open_dir_nofollow(directory)
    missing: list[str] = []
    cursor = directory
    while not cursor.exists():
        if cursor.is_symlink():
            raise ValueError("symlink destination")
        if not cursor.name or cursor == cursor.parent:
            raise ValueError("invalid destination")
        missing.append(cursor.name)
        cursor = cursor.parent
    if cursor.is_symlink():
        raise ValueError("symlink destination")
    cur_fd = _open_dir_nofollow(cursor)
    try:
        for part in reversed(missing):
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, 0o755, dir_fd=cur_fd)
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    total = len(view)
    while offset < total:
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def _atomic_write_text(dest: Path, text: str) -> None:
    if not dest.name or dest.name in {".", ".."}:
        raise ValueError("invalid destination")
    if dest.is_symlink():
        raise ValueError("symlink destination")
    data = text.encode("utf-8")
    dir_fd = _ensure_safe_dir_fd(dest.parent)
    try:
        try:
            st = os.lstat(dest.name, dir_fd=dir_fd)
        except FileNotFoundError:
            st = None
        if st is not None and (stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode)):
            raise ValueError("unsafe destination")
        tmp_name = f".tmp-{os.getpid()}-{secrets.token_hex(8)}"
        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        tmp_fd = os.open(tmp_name, tmp_flags, 0o600, dir_fd=dir_fd)
        try:
            try:
                _write_all_fd(tmp_fd, data)
                os.fsync(tmp_fd)
            finally:
                os.close(tmp_fd)
            os.replace(tmp_name, dest.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            with contextlib.suppress(OSError):
                os.fsync(dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)


def _fold_constant(node: ast.expr, depth: int = 0) -> tuple[bool, object]:
    if depth > 32:
        return False, None
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Tuple):
        vals: list[object] = []
        for elt in node.elts:
            ok, val = _fold_constant(elt, depth + 1)
            if not ok:
                return False, None
            vals.append(val)
        return True, tuple(vals)
    if isinstance(node, ast.List):
        vals_l: list[object] = []
        for elt in node.elts:
            ok, val = _fold_constant(elt, depth + 1)
            if not ok:
                return False, None
            vals_l.append(val)
        return True, vals_l
    if isinstance(node, ast.Set):
        vals_s: list[object] = []
        for elt in node.elts:
            ok, val = _fold_constant(elt, depth + 1)
            if not ok:
                return False, None
            vals_s.append(val)
        try:
            return True, set(vals_s)
        except TypeError:
            return False, None
    if isinstance(node, ast.Dict):
        out_d: dict[object, object] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                return False, None
            ok_k, k_val = _fold_constant(k_node, depth + 1)
            ok_v, v_val = _fold_constant(v_node, depth + 1)
            if not (ok_k and ok_v):
                return False, None
            try:
                out_d[k_val] = v_val
            except TypeError:
                return False, None
        return True, out_d
    if isinstance(node, ast.UnaryOp):
        ok, val = _fold_constant(node.operand, depth + 1)
        if not ok:
            return False, None
        try:
            if isinstance(node.op, ast.Not):
                return True, not val
            if isinstance(node.op, ast.UAdd):
                return True, operator.pos(cast(int | float, val))
            if isinstance(node.op, ast.USub):
                return True, operator.neg(cast(int | float, val))
            if isinstance(node.op, ast.Invert):
                return True, operator.invert(cast(int, val))
        except (TypeError, ValueError, OverflowError):
            return False, None
        return False, None
    if isinstance(node, ast.BoolOp):
        if not node.values:
            return False, None
        folded: list[object] = []
        for elt in node.values:
            ok, val = _fold_constant(elt, depth + 1)
            if not ok:
                return False, None
            folded.append(val)
        if isinstance(node.op, ast.And):
            last: object = True
            for val in folded:
                last = val
                if not val:
                    return True, val
            return True, last
        if isinstance(node.op, ast.Or):
            last_or: object = False
            for val in folded:
                last_or = val
                if val:
                    return True, val
            return True, last_or
        return False, None
    if isinstance(node, ast.BinOp):
        ok_l, left = _fold_constant(node.left, depth + 1)
        ok_r, right = _fold_constant(node.right, depth + 1)
        if not (ok_l and ok_r):
            return False, None
        return _eval_binop(node.op, left, right)
    if isinstance(node, ast.Compare):
        ok_l, left = _fold_constant(node.left, depth + 1)
        if not ok_l:
            return False, None
        cur = left
        for op, comp_node in zip(node.ops, node.comparators, strict=True):
            ok_c, right = _fold_constant(comp_node, depth + 1)
            if not ok_c:
                return False, None
            ok_cmp, passed = _eval_cmp(op, cur, right)
            if not ok_cmp:
                return False, None
            if not passed:
                return True, False
            cur = right
        return True, True
    if isinstance(node, ast.IfExp):
        ok_t, cond = _fold_constant(node.test, depth + 1)
        ok_b, body = _fold_constant(node.body, depth + 1)
        ok_o, orelse = _fold_constant(node.orelse, depth + 1)
        if ok_t and ok_b and ok_o:
            return True, body if cond else orelse
    return False, None


def _eval_binop(op: ast.operator, left: object, right: object) -> tuple[bool, object]:
    try:
        if isinstance(op, ast.Pow):
            if (
                isinstance(left, (int, float))
                and isinstance(right, (int, float))
                and abs(left) <= 10**6
                and abs(right) <= 64
            ):
                return True, left**right
            return False, None
        if isinstance(op, ast.LShift):
            if isinstance(left, int) and isinstance(right, int) and 0 <= right <= 64:
                return True, left << right
            return False, None
        if isinstance(op, ast.Mult):
            if (
                isinstance(left, (str, bytes, tuple, list))
                and isinstance(right, int)
                and abs(right) > 1024
            ):
                return False, None
            if (
                isinstance(right, (str, bytes, tuple, list))
                and isinstance(left, int)
                and abs(left) > 1024
            ):
                return False, None
            return True, operator.mul(cast(int, left), cast(int, right))
        if isinstance(op, ast.Add):
            return True, operator.add(cast(int, left), cast(int, right))
        if isinstance(op, ast.Sub):
            return True, operator.sub(cast(int, left), cast(int, right))
        if isinstance(op, ast.Div):
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return True, left / right
            return False, None
        if isinstance(op, ast.FloorDiv):
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return True, left // right
            return False, None
        if isinstance(op, ast.Mod):
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return True, left % right
            return False, None
        if isinstance(op, ast.RShift):
            if isinstance(left, int) and isinstance(right, int) and right >= 0:
                return True, left >> right
            return False, None
        if isinstance(op, ast.BitOr):
            if isinstance(left, int) and isinstance(right, int):
                return True, left | right
            return False, None
        if isinstance(op, ast.BitXor):
            if isinstance(left, int) and isinstance(right, int):
                return True, left ^ right
            return False, None
        if isinstance(op, ast.BitAnd):
            if isinstance(left, int) and isinstance(right, int):
                return True, left & right
            return False, None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False, None
    return False, None


def _eval_cmp(op: ast.cmpop, left: object, right: object) -> tuple[bool, bool]:
    try:
        if isinstance(op, ast.Eq):
            return True, bool(left == right)
        if isinstance(op, ast.NotEq):
            return True, bool(left != right)
        if isinstance(op, ast.Is):
            return True, left is right
        if isinstance(op, ast.IsNot):
            return True, left is not right
        if isinstance(op, ast.In):
            return True, operator.contains(cast(tuple[object, ...], right), left)
        if isinstance(op, ast.NotIn):
            return True, not operator.contains(cast(tuple[object, ...], right), left)
        if isinstance(op, ast.Lt):
            return True, bool(operator.lt(cast(int, left), cast(int, right)))
        if isinstance(op, ast.LtE):
            return True, bool(operator.le(cast(int, left), cast(int, right)))
        if isinstance(op, ast.Gt):
            return True, bool(operator.gt(cast(int, left), cast(int, right)))
        if isinstance(op, ast.GtE):
            return True, bool(operator.ge(cast(int, left), cast(int, right)))
    except TypeError:
        return False, False
    return False, False


def _contains_non_constant(node: ast.expr) -> bool:
    for sub in ast.walk(node):
        if isinstance(
            sub,
            (
                ast.Name,
                ast.Call,
                ast.Attribute,
                ast.Subscript,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
                ast.Lambda,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
                ast.NamedExpr,
                ast.FormattedValue,
            ),
        ):
            return True
    return False


def _is_statically_falsy_assertion(expr: ast.expr) -> bool:
    is_const, value = _fold_constant(expr)
    if is_const:
        # Any purely constant assertion (falsy OR zero non-constant refs) is vacuous.
        del value
        return True
    if not _contains_non_constant(expr):
        return True
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        for elt in expr.values:
            ok, val = _fold_constant(elt)
            if ok and not val:
                return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        ok, val = _fold_constant(expr.operand)
        if ok and bool(val):
            return True
    return False


def _root_name(expr: ast.expr) -> str | None:
    cur: ast.expr = expr
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _attr_chain(expr: ast.expr) -> tuple[str, tuple[str, ...]] | None:
    attrs: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    attrs.reverse()
    return cur.id, tuple(attrs)


def _resolve_target_expr(
    expr: ast.expr,
    alias_to_targets: dict[str, set[str]],
    shadowed: set[str],
    target_packages: tuple[str, ...],
) -> set[str]:
    chain = _attr_chain(expr)
    if chain is None:
        return set()
    root, attrs = chain
    if root in shadowed or root not in alias_to_targets:
        return set()
    resolved: set[str] = set()
    for prefix in alias_to_targets[root]:
        full = ".".join((prefix, *attrs)) if attrs else prefix
        if _matches_target(full, target_packages):
            resolved.add(full)
    return resolved


def _iter_scope_nodes(nodes: list[ast.stmt]) -> list[ast.AST]:
    stack: list[ast.AST] = list(nodes)
    out: list[ast.AST] = []
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _collect_imports_in_nodes(
    nodes: list[ast.stmt],
    target_packages: tuple[str, ...],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    bindings: dict[str, set[str]] = {}
    alias_to_targets: dict[str, set[str]] = {}
    for node in _iter_scope_nodes(nodes):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                local = alias.asname or mod.partition(".")[0]
                bindings.setdefault(mod, set()).add(local)
                if _matches_target(mod, target_packages):
                    mapped = mod if alias.asname else mod.partition(".")[0]
                    alias_to_targets.setdefault(local, set()).add(mapped)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mod = node.module
            for alias in node.names:
                if alias.name == "*":
                    continue
                imported = f"{mod}.{alias.name}"
                local = alias.asname or alias.name
                bindings.setdefault(imported, set()).add(local)
                if _matches_target(imported, target_packages) or _matches_target(
                    mod, target_packages
                ):
                    alias_to_targets.setdefault(local, set()).add(imported)
    return bindings, alias_to_targets


def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = fn.args
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _analyze_function_body(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    module_alias_map: dict[str, set[str]],
    target_packages: tuple[str, ...],
) -> tuple[set[str], set[str], set[str]]:
    local_alias_map: dict[str, set[str]] = {k: set(v) for k, v in module_alias_map.items()}
    shadowed = _param_names(fn)
    _, fn_alias_map = _collect_imports_in_nodes(fn.body, target_packages)
    for local, targets in fn_alias_map.items():
        shadowed.discard(local)
        local_alias_map.setdefault(local, set()).update(targets)

    target_calls: set[str] = set()
    target_refs: set[str] = set()
    helper_calls: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            resolved = _resolve_target_expr(node.func, local_alias_map, shadowed, target_packages)
            if resolved:
                target_calls.update(resolved)
                target_refs.update(resolved)
            elif isinstance(node.func, ast.Name):
                helper_calls.add(node.func.id)
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"self", "cls"}
            ):
                helper_calls.add(f"self.{node.func.attr}")
        elif isinstance(node, (ast.Attribute, ast.Name)) and isinstance(node.ctx, ast.Load):
            resolved_ref = _resolve_target_expr(node, local_alias_map, shadowed, target_packages)
            if resolved_ref:
                target_refs.update(resolved_ref)
    return target_calls, target_refs, helper_calls


def _check_banned_module(mod: str, flags: set[str]) -> None:
    parts = mod.split(".")
    if parts[0] in _BANNED_MODULES:
        flags.add(parts[0])
    if mod in _BANNED_MODULES:
        flags.add(mod)
    if len(parts) >= 2 and f"{parts[0]}.{parts[1]}" in _BANNED_MODULES:
        flags.add(f"{parts[0]}.{parts[1]}")


def _analyze_file(
    file: Path,
    rel_file: str,
    target_packages: tuple[str, ...],
    repo_root: Path | None,
) -> _FileAnalysis:
    flags: set[str] = set()
    try:
        raw = _read_regular_file_path(file, repo_root=repo_root, max_bytes=MAX_SOURCE_BYTES)
        tree = ast.parse(raw.decode("utf-8"))
    except ValueError as exc:
        flags.add(str(exc) or "symlink or invalid Python source")
        return _FileAnalysis(tuple(sorted(flags)), {})
    except (OSError, SyntaxError, UnicodeDecodeError, RecursionError):
        flags.add("symlink or invalid Python source")
        return _FileAnalysis(tuple(sorted(flags)), {})

    bindings: dict[str, set[str]] = {}
    _, module_alias_map = _collect_imports_in_nodes(tree.body, target_packages)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                _check_banned_module(mod, flags)
                local = alias.asname or mod.partition(".")[0]
                if local in _BANNED_NAMES or local in _DUNDER_INTERNALS:
                    flags.add(local)
                bindings.setdefault(mod, set()).add(local)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                flags.add("relative import")
                continue
            if node.module:
                mod = node.module
                _check_banned_module(mod, flags)
                for alias in node.names:
                    if alias.name == "*":
                        flags.add("wildcard import")
                        continue
                    imported = f"{mod}.{alias.name}"
                    _check_banned_module(imported, flags)
                    if alias.name in _BANNED_NAMES or alias.name in _DUNDER_INTERNALS:
                        flags.add(alias.name)
                    local = alias.asname or alias.name
                    if local in _BANNED_NAMES or local in _DUNDER_INTERNALS:
                        flags.add(local)
                    bindings.setdefault(imported, set()).add(local)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("pytest_"):
                flags.add("pytest hook definition")
            if node.name in _BANNED_NAMES or node.name in _DUNDER_INTERNALS:
                flags.add(node.name)
        elif isinstance(node, ast.Name):
            if node.id in _BANNED_NAMES or node.id in _DUNDER_INTERNALS:
                flags.add(node.id)
        elif isinstance(node, ast.arg):
            if node.arg in _BANNED_NAMES or node.arg in _DUNDER_INTERNALS:
                flags.add(node.arg)
        elif isinstance(node, ast.Attribute):
            if node.attr in _DUNDER_INTERNALS or node.attr in _BANNED_ATTRS:
                flags.add(node.attr)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str) and node.value in _DUNDER_INTERNALS:
                flags.add(node.value)
        elif isinstance(node, ast.Raise):
            flags.add("explicit raise")
        elif isinstance(node, ast.Assert) and _is_statically_falsy_assertion(node.test):
            flags.add("constant false assertion")

    target_bindings: set[str] = set()
    for mod, local_names in bindings.items():
        if _matches_target(mod, target_packages):
            target_bindings.update(local_names)

    # Track direct local aliases of target bindings for mutation checks.
    watched_targets = set(target_bindings)
    changed = True
    passes = 0
    while changed and passes < 8:
        changed = False
        passes += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _root_name(node.value) in watched_targets:
                for assign_target in node.targets:
                    if (
                        isinstance(assign_target, ast.Name)
                        and assign_target.id not in watched_targets
                    ):
                        watched_targets.add(assign_target.id)
                        changed = True

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and _root_name(node.value) in watched_targets
        ):
            flags.add("target attribute mutation")

    if not target_bindings:
        flags.add("missing target import")

    # Collect helper and test functions, propagating target usage through same-file helpers.
    helper_info: dict[str, tuple[set[str], set[str], set[str]]] = {}
    raw_tests: list[tuple[str | None, str, set[str], set[str], set[str]]] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            t_calls, t_refs, h_calls = _analyze_function_body(
                stmt, module_alias_map, target_packages
            )
            if stmt.name.startswith("test_"):
                raw_tests.append((None, stmt.name, t_calls, t_refs, h_calls))
            else:
                helper_info[stmt.name] = (t_calls, t_refs, h_calls)
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            class_helpers: dict[str, tuple[set[str], set[str], set[str]]] = {}
            class_tests: list[tuple[str, set[str], set[str], set[str]]] = []
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    t_calls, t_refs, h_calls = _analyze_function_body(
                        item, module_alias_map, target_packages
                    )
                    if item.name.startswith("test_"):
                        class_tests.append((item.name, t_calls, t_refs, h_calls))
                    else:
                        class_helpers[f"self.{item.name}"] = (t_calls, t_refs, h_calls)
            # Propagate within class helpers + module helpers
            for name, entry in class_helpers.items():
                helper_info[f"{stmt.name}.{name}"] = entry
            for test_name, t_calls, t_refs, h_calls in class_tests:
                scoped_calls = {f"{stmt.name}.{h}" if h.startswith("self.") else h for h in h_calls}
                raw_tests.append((stmt.name, test_name, t_calls, t_refs, scoped_calls))

    # Fixed-point propagation across helper graph.
    for _ in range(len(helper_info) + 1):
        progressed = False
        for _, (h_tcalls, h_trefs, h_callees) in helper_info.items():
            for callee in h_callees:
                if callee in helper_info:
                    c_calls, c_refs, _ = helper_info[callee]
                    before = (len(h_tcalls), len(h_trefs))
                    h_tcalls.update(c_calls)
                    h_trefs.update(c_refs)
                    if (len(h_tcalls), len(h_trefs)) != before:
                        progressed = True
        if not progressed:
            break

    tests: dict[tuple[str, str | None, str], _TestFuncInfo] = {}
    if not raw_tests:
        flags.add("no test functions")
    for class_name, func_name, t_calls, t_refs, h_calls in raw_tests:
        for callee in h_calls:
            if callee in helper_info:
                c_calls, c_refs, _ = helper_info[callee]
                t_calls.update(c_calls)
                t_refs.update(c_refs)
        if not (t_calls or t_refs):
            flags.add("unused target in test")
        key = (rel_file, class_name, func_name)
        tests[key] = _TestFuncInfo(
            rel_file=rel_file,
            class_name=class_name,
            func_name=func_name,
            target_calls=frozenset(t_calls),
            target_refs=frozenset(t_refs),
        )

    return _FileAnalysis(tuple(sorted(flags)), tests)


def inspect_fuzz_files(
    files: tuple[Path, ...],
    target_packages: tuple[str, ...],
    *,
    repo_root: Path | None = None,
) -> tuple[str, ...]:
    flags: set[str] = set()
    for file in files:
        rel_file = (
            file.relative_to(repo_root).as_posix()
            if repo_root is not None and file.is_absolute()
            else file.as_posix()
        )
        analysis = _analyze_file(file, rel_file, target_packages, repo_root=repo_root)
        flags.update(analysis.flags)
    return tuple(sorted(flags))


def _unique_json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("tampered_report")
    return result


def _file_line_count(root: Path, rel_path: Path, cache: dict[Path, int]) -> int | None:
    if rel_path in cache:
        return cache[rel_path]
    try:
        data = _read_regular_file_path(root / rel_path, repo_root=root, max_bytes=4 * 1024 * 1024)
        text = data.decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    count = len(text.splitlines())
    cache[rel_path] = count
    return count


def _resolve_repo_py_file(frame_path: str, root: Path) -> Path | None:
    if not frame_path or "\x00" in frame_path:
        return None
    candidate = Path(frame_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root):
        return None
    rel = resolved.relative_to(root)
    if rel.suffix != ".py":
        return None
    return rel


def _validate_target_frame(
    frame_path: str,
    lineno: int,
    root: Path,
    target_packages: tuple[str, ...],
    line_count_cache: dict[Path, int],
) -> str | None:
    if type(lineno) is not int or lineno < 1:
        return None
    rel = _resolve_repo_py_file(frame_path, root)
    if rel is None:
        return None
    rel_posix = rel.as_posix()
    mod = _module(rel_posix[:-3])
    if mod.endswith(".__init__"):
        mod = mod[:-9]
    if not _matches_target(mod, target_packages):
        return None
    num_lines = _file_line_count(root, rel, line_count_cache)
    if num_lines is None or not (1 <= lineno <= num_lines):
        return None
    return f"{rel_posix}:{lineno}"


def _validate_test_frame(
    frame_path: str,
    lineno: int,
    expected_rel_file: str,
    root: Path,
    line_count_cache: dict[Path, int],
) -> bool:
    if type(lineno) is not int or lineno < 1:
        return False
    rel = _resolve_repo_py_file(frame_path, root)
    if rel is None or rel.as_posix() != expected_rel_file:
        return False
    num_lines = _file_line_count(root, rel, line_count_cache)
    return num_lines is not None and 1 <= lineno <= num_lines


def _read_pipe_bounded(
    rfd: int,
    proc: subprocess.Popen[bytes],
    deadline: float,
    max_bytes: int,
) -> bytes:
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, 0)
        ready, _, _ = select.select([rfd], [], [], min(remaining, 0.25))
        if ready:
            chunk = os.read(rfd, min(65536, max_bytes + 1 - len(buf)))
            if not chunk:
                return bytes(buf)
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError("tampered_report")


def _plugin_launch_config(root: Path) -> tuple[str, str]:
    adapter_dir = Path(__file__).resolve().parent
    adapter_src = adapter_dir.parents[1]
    repo_src = root / "src"
    if (repo_src / "swarmlab").exists() and not (
        repo_src / "swarmlab" / "adapters" / "_liquid_fuzzer_plugin.py"
    ).exists():
        py_path = f"{repo_src}{os.pathsep}{adapter_dir}"
        return "_liquid_fuzzer_plugin", py_path
    py_path = str(repo_src) if adapter_src == repo_src else f"{repo_src}{os.pathsep}{adapter_src}"
    return "swarmlab.adapters._liquid_fuzzer_plugin", py_path


def _run_pytest_replay(
    root: Path,
    files: tuple[Path, ...],
    seed: int,
    timeout_s: int,
) -> tuple[int, bytes]:
    plugin_mod, py_path = _plugin_launch_config(root)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        os.devnull,
        "--rootdir=.",
        "--noconftest",
        "--import-mode=importlib",
        "-p",
        "no:cacheprovider",
        "-p",
        plugin_mod,
        "--tb=short",
        *(p.relative_to(root).as_posix() for p in files),
    ]
    deadline = time.monotonic() + timeout_s
    rfd, wfd = os.pipe()
    try:
        try:
            env = {
                "PATH": os.defpath,
                "PYTHONPATH": py_path,
                "PYTHONHASHSEED": str(seed % 2**32),
                SEED_ENV: str(seed),
                REPORT_FD_ENV: str(wfd),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.Popen(
                cmd,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                pass_fds=(wfd,),
            )
        finally:
            os.close(wfd)
        try:
            raw = _read_pipe_bounded(rfd, proc, deadline, MAX_REPORT_BYTES)
            remaining = max(0.0, deadline - time.monotonic())
            returncode = proc.wait(timeout=remaining)
            return returncode, raw
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
            raise
    finally:
        os.close(rfd)


def _parse_report_payload(
    raw: bytes,
    returncode: int,
    expected_seed: int,
) -> dict[str, object]:
    if returncode not in (0, 1):
        raise ValueError("pytest failed")
    if not raw or len(raw) > MAX_REPORT_BYTES:
        raise ValueError("tampered_report")
    try:
        decoded: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("tampered_report") from exc
    if not isinstance(decoded, dict):
        raise ValueError("tampered_report")
    payload = cast(dict[str, object], decoded)
    if payload.get("version") != REPORT_VERSION:
        raise ValueError("tampered_report")
    if type(payload.get("seed")) is not int or payload["seed"] != expected_seed:
        raise ValueError("tampered_report")
    if type(payload.get("exitstatus")) is not int or payload["exitstatus"] != returncode:
        raise ValueError("tampered_report")
    for err_key in ("collection_errors", "setup_teardown_errors", "internal_errors"):
        errs = payload.get(err_key)
        if not isinstance(errs, list):
            raise ValueError("tampered_report")
        if errs:
            raise ValueError("collection or setup error")
    return payload


def _process_replay_report(
    raw: bytes,
    returncode: int,
    expected_seed: int,
    root: Path,
    target: FuzzTargetSpec,
    expected_tests: dict[tuple[str, str | None, str], _TestFuncInfo],
    line_count_cache: dict[Path, int],
) -> tuple[
    dict[tuple[str, str], tuple[BugReproReceipt, frozenset[str]]], dict[tuple[str, str], str]
]:
    payload = _parse_report_payload(raw, returncode, expected_seed)
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("collection or setup error")

    observed_tests: set[tuple[str, str | None, str]] = set()
    seen_nodeids: set[str] = set()
    failed_count = 0
    validated_cases: list[dict[str, object]] = []

    for item in cast(list[object], raw_cases):
        if not isinstance(item, dict):
            raise ValueError("tampered_report")
        case = cast(dict[str, object], item)
        nodeid = case.get("nodeid")
        rel_file = case.get("rel_file")
        class_name = case.get("class_name")
        func_name = case.get("func_name")
        item_name = case.get("item_name")
        outcome = case.get("outcome")
        xfail = case.get("xfail")
        if (
            not isinstance(nodeid, str)
            or not isinstance(rel_file, str)
            or (class_name is not None and not isinstance(class_name, str))
            or not isinstance(func_name, str)
            or not isinstance(item_name, str)
            or not isinstance(outcome, str)
            or type(xfail) is not bool
        ):
            raise ValueError("tampered_report")
        if xfail or outcome == "skipped":
            raise ValueError("skipped or xfail test")
        if outcome not in ("passed", "failed"):
            raise ValueError("tampered_report")
        if item_name != func_name and not (
            item_name.startswith(func_name + "[") and item_name.endswith("]")
        ):
            raise ValueError("tampered_report")
        expected_nodeid = (
            f"{rel_file}::{class_name}::{item_name}"
            if class_name is not None
            else f"{rel_file}::{item_name}"
        )
        if nodeid != expected_nodeid or nodeid in seen_nodeids:
            raise ValueError("tampered_report")
        seen_nodeids.add(nodeid)

        test_key = (rel_file, class_name, func_name)
        if test_key not in expected_tests:
            raise ValueError("tampered_report")
        observed_tests.add(test_key)
        if outcome == "failed":
            failed_count += 1
        validated_cases.append(case)

    if returncode == 0 and failed_count > 0:
        raise ValueError("tampered_report")
    if returncode == 1 and failed_count == 0:
        raise ValueError("tampered_report")
    if observed_tests != set(expected_tests):
        raise ValueError("missing or skipped test cases")

    found: dict[tuple[str, str], tuple[BugReproReceipt, frozenset[str]]] = {}
    advisory: dict[tuple[str, str], str] = {}

    for case in validated_cases:
        if case["outcome"] != "failed":
            continue
        nodeid = cast(str, case["nodeid"])
        rel_file = cast(str, case["rel_file"])
        class_name = cast(str | None, case["class_name"])
        func_name = cast(str, case["func_name"])
        exc_type = case.get("exc_type")
        exc_message = case.get("exc_message")
        raw_frames = case.get("frames")
        if (
            not isinstance(exc_type, str)
            or not isinstance(exc_message, str)
            or not isinstance(raw_frames, list)
        ):
            raise ValueError("tampered_report")
        if not exc_type.isidentifier() or exc_type in _IGNORED_EXC_TYPES:
            continue

        frames: list[tuple[str, int]] = []
        for f_obj in cast(list[object], raw_frames):
            if not isinstance(f_obj, dict):
                raise ValueError("tampered_report")
            f_dict = cast(dict[str, object], f_obj)
            f_path = f_dict.get("path")
            f_line = f_dict.get("lineno")
            if not isinstance(f_path, str) or type(f_line) is not int:
                raise ValueError("tampered_report")
            frames.append((f_path, f_line))
        if not frames:
            continue

        target_frame: str | None = None
        for f_path, f_line in reversed(frames):
            validated = _validate_target_frame(
                f_path, f_line, root, target.target_packages, line_count_cache
            )
            if validated is not None:
                target_frame = validated
                break

        excerpt = _sanitize_excerpt(exc_message, exc_type, limit=300)

        if exc_type in _ADVISORY_EXC_TYPES:
            if target_frame is not None:
                adv_sig = f"{exc_type}:{target_frame}"
            else:
                inner_path, inner_line = frames[-1]
                if _validate_test_frame(inner_path, inner_line, rel_file, root, line_count_cache):
                    adv_sig = f"{exc_type}:{rel_file}:{inner_line}"
                else:
                    adv_sig = f"{exc_type}:{nodeid}"
            advisory[(adv_sig, nodeid)] = adv_sig
            continue

        if target_frame is not None:
            category = "crash"
            signature = f"{exc_type}:{target_frame}"
            inv_targets: frozenset[str] = frozenset()
            frame_out: str | None = target_frame
        elif exc_type == "AssertionError":
            inner_path, inner_line = frames[-1]
            if not _validate_test_frame(inner_path, inner_line, rel_file, root, line_count_cache):
                continue
            test_info = expected_tests[(rel_file, class_name, func_name)]
            inv_targets = test_info.target_calls or test_info.target_refs
            if not inv_targets:
                continue
            category = "invariant_violation"
            signature = "invariant_violation:" + ",".join(sorted(inv_targets))
            frame_out = None
        else:
            continue

        receipt = BugReproReceipt(
            hashlib.sha256(signature.encode()).hexdigest(),
            category,
            signature,
            nodeid,
            frame_out,
            target.repro_replays,
            target.base_seed,
            excerpt,
        )
        found[(signature, nodeid)] = (receipt, inv_targets)

    return found, advisory


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _publish(directory: Path, receipt: BugReproReceipt) -> None:
    dest = directory / f"{receipt.repro_id}.json"
    _atomic_write_text(dest, _json(asdict(receipt)))


def verify_fuzz_submission(
    repo_root: Path, target: FuzzTargetSpec, *, write_receipts_dir: Path | None = None
) -> FuzzVerifyResult:
    try:
        if repo_root.is_symlink():
            raise ValueError("symlink or traversal")
        root = repo_root.resolve(strict=True)
        discovered: set[Path] = set()
        for pattern in target.allowed_paths:
            discovered.update(_discover(root, Path(pattern[:-3])))
        files = tuple(sorted(discovered))
        if not files:
            return FuzzVerifyResult("fail", anti_vacuity_flags=("no tests",))

        flags: set[str] = set()
        expected_tests: dict[tuple[str, str | None, str], _TestFuncInfo] = {}
        for file in files:
            rel_file = file.relative_to(root).as_posix()
            analysis = _analyze_file(file, rel_file, target.target_packages, repo_root=root)
            flags.update(analysis.flags)
            expected_tests.update(analysis.tests)
        if flags or not expected_tests:
            return FuzzVerifyResult(
                "fail", anti_vacuity_flags=tuple(sorted(flags)) or ("no tests",)
            )

        runs: list[dict[tuple[str, str], tuple[BugReproReceipt, frozenset[str]]]] = []
        advisory_runs: list[dict[tuple[str, str], str]] = []
        line_count_cache: dict[Path, int] = {}
        for i in range(target.repro_replays):
            seed = target.base_seed + i
            returncode, raw = _run_pytest_replay(root, files, seed, target.per_replay_timeout_s)
            found, advisory = _process_replay_report(
                raw,
                returncode,
                seed,
                root,
                target,
                expected_tests,
                line_count_cache,
            )
            runs.append(found)
            advisory_runs.append(advisory)

        stable_keys = set(runs[0]).intersection(*runs[1:])
        receipts: dict[str, BugReproReceipt] = {}
        invariant_candidates: dict[str, tuple[frozenset[str], BugReproReceipt]] = {}

        for sig, node in sorted(stable_keys):
            receipt, inv_targets = runs[0][(sig, node)]
            if receipt.category == "crash":
                receipts.setdefault(sig, receipt)
            else:
                invariant_candidates.setdefault(sig, (inv_targets, receipt))

        claimed_inv_targets: set[str] = set()
        for sig, (inv_targets, receipt) in sorted(
            invariant_candidates.items(),
            key=lambda kv: (len(kv[1][0]), kv[0], kv[1][1].test_nodeid),
        ):
            if inv_targets & claimed_inv_targets:
                continue
            receipts[sig] = receipt
            claimed_inv_targets.update(inv_targets)

        verified_sigs = set(receipts)
        flaky = tuple(
            sorted(
                {
                    sig
                    for run in runs
                    for sig, node in run
                    if (sig, node) not in stable_keys and sig not in verified_sigs
                }
            )
        )
        stable_advisory_keys = set(advisory_runs[0]).intersection(*advisory_runs[1:])
        advisory_errors = tuple(sorted({advisory_runs[0][k] for k in stable_advisory_keys}))

        ordered_receipts = tuple(receipts[sig] for sig in sorted(receipts))
        if write_receipts_dir is not None:
            for receipt in ordered_receipts:
                _publish(write_receipts_dir, receipt)
        return FuzzVerifyResult(
            "pass" if ordered_receipts else "fail",
            len(ordered_receipts),
            ordered_receipts,
            flaky,
            (),
            advisory_errors,
        )
    except (
        OSError,
        ValueError,
        subprocess.TimeoutExpired,
        RecursionError,
        OverflowError,
    ) as exc:
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        return FuzzVerifyResult("fail", anti_vacuity_flags=(reason,))


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="command")
    spec = commands.add_parser("spec")
    spec.add_argument("--preset", required=True, choices=LIQUID_FUZZER_PRESETS)
    spec.add_argument("--base-sha")
    spec.add_argument("--out", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("--repo-root", type=Path, required=True)
    verify.add_argument("--allowed-dir", action="append", required=True)
    verify.add_argument("--target-pkg", action="extend", nargs="+", required=True)
    verify.add_argument("--replays", type=int, default=3)
    verify.add_argument("--timeout", type=int, default=60)
    verify.add_argument("--base-seed", type=int, default=1337)
    verify.add_argument("--receipts-dir", type=Path)
    verify.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.command == "spec":
        try:
            target = get_liquid_fuzzer_preset(args.preset)
            if args.base_sha is not None:
                target = replace(target, base_sha=args.base_sha)
            problem = build_liquid_fuzzer_problem(target)
            data = _json(problem.model_dump(mode="json")) + "\n"
            if args.out is not None:
                _atomic_write_text(args.out, data)
            else:
                sys.stdout.write(data)
        except (ValidationError, ValueError, OSError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        return 0
    try:
        base_preset = get_liquid_fuzzer_preset("swarmlab-core-fuzz")
        total_timeout = max(base_preset.timeout_seconds, args.replays * args.timeout)
        target = replace(
            base_preset,
            target_packages=tuple(args.target_pkg),
            allowed_paths=tuple(f"{d}/**" for d in args.allowed_dir),
            repro_replays=args.replays,
            per_replay_timeout_s=args.timeout,
            timeout_seconds=total_timeout,
            base_seed=args.base_seed,
        )
        result = verify_fuzz_submission(
            args.repo_root, target, write_receipts_dir=args.receipts_dir
        )
    except (ValidationError, ValueError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    sys.stdout.write(_json(asdict(result)) + "\n")
    return int(result.verdict != "pass")


if __name__ == "__main__":
    sys.exit(main())
