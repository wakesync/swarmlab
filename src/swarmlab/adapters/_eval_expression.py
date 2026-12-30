"""Interpret a tiny integer-only Python subset. Never execute submitted code."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from typing import cast

MAX_ASSERTIONS = 256
MAX_EXPRESSION_CHARS = 512
MAX_EXPRESSION_BYTES = 512
MAX_AST_NODES = 64
MAX_AST_DEPTH = 32
MAX_INT_BITS = 128
MAX_ASSERTION_CHARS = 64

_MAX_CHARS = MAX_EXPRESSION_CHARS
_MAX_NODES = MAX_AST_NODES
_MAX_DEPTH = MAX_AST_DEPTH

_OPS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: operator.mod,
}
_ALLOWED_OP_NODES = tuple(_OPS)
_CHECK = re.compile(r"assert f\((-?\d{1,8})\) == (-?\d{1,16})", re.ASCII)


def valid_assertion(text: str) -> bool:
    if type(text) is not str or len(text) > MAX_ASSERTION_CHARS or "\0" in text:
        return False
    return _CHECK.fullmatch(text) is not None


def _check_int(value: object) -> int:
    if type(value) is not int:
        raise ValueError("non-integer value")
    if value.bit_length() > MAX_INT_BITS:
        raise ValueError("oversize integer")
    return value


def _integer(node: ast.expr, x: int) -> int:
    """Evaluate a validated integer expression iteratively with strict bit bounds."""
    checked_x = _check_int(x)
    frames: list[tuple[ast.expr, bool, int]] = [(node, False, 1)]
    values: list[int] = []
    steps = 0
    max_steps = _MAX_NODES * 2
    while frames:
        steps += 1
        if steps > max_steps:
            raise ValueError("expression exceeds node limit")
        current, expanded, depth = frames.pop()
        if depth > _MAX_DEPTH:
            raise ValueError("expression nesting too deep")
        if isinstance(current, ast.Constant):
            values.append(_check_int(current.value))
        elif isinstance(current, ast.Name) and current.id == "x":
            values.append(checked_x)
        elif isinstance(current, ast.UnaryOp) and isinstance(current.op, ast.USub):
            if not expanded:
                frames.append((current, True, depth))
                frames.append((current.operand, False, depth + 1))
            else:
                values.append(_check_int(-values.pop()))
        elif isinstance(current, ast.BinOp) and type(current.op) in _OPS:
            if not expanded:
                frames.append((current, True, depth))
                frames.append((current.right, False, depth + 1))
                frames.append((current.left, False, depth + 1))
            else:
                right = values.pop()
                left = values.pop()
                if isinstance(current.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                    raise ValueError("division by zero")
                values.append(_check_int(_OPS[type(current.op)](left, right)))
        else:
            raise ValueError("unsupported expression")
    if len(values) != 1:
        raise ValueError("invalid evaluation state")
    return values[0]


def _within_bounds(tree: ast.AST) -> bool:
    """Enforce node count, nesting depth, allowed AST nodes, and literal bounds iteratively."""
    pending: list[tuple[ast.AST, int]] = [(tree, 1)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            return False
        if isinstance(node, ast.Expression | ast.Load | ast.USub):
            pass
        elif isinstance(node, ast.Constant):
            if type(node.value) is not int or node.value.bit_length() > MAX_INT_BITS:
                return False
        elif isinstance(node, ast.Name):
            if node.id != "x" or not isinstance(node.ctx, ast.Load):
                return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ast.USub):
                return False
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _OPS:
                return False
        elif isinstance(node, _ALLOWED_OP_NODES):
            pass
        else:
            return False
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return True


def run_assertions(text: str, assertions: tuple[str, ...]) -> bool:
    """Response is an expression in x; cases have form `assert f(3) == 9`."""
    if type(text) is not str or len(text) > _MAX_CHARS or "\0" in text:
        return False
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if len(encoded) > MAX_EXPRESSION_BYTES:
        return False
    if (
        not isinstance(cast(object, assertions), tuple)
        or not 1 <= len(assertions) <= MAX_ASSERTIONS
    ):
        return False
    parsed_cases: list[tuple[int, int]] = []
    for case in assertions:
        if type(case) is not str or len(case) > MAX_ASSERTION_CHARS or "\0" in case:
            return False
        match = _CHECK.fullmatch(case)
        if not match:
            return False
        parsed_cases.append((int(match[1]), int(match[2])))
    try:
        tree = ast.parse(text, mode="eval")
        if not _within_bounds(tree):
            return False
        return all(_integer(tree.body, arg) == expected for arg, expected in parsed_cases)
    except (SyntaxError, ValueError, ArithmeticError, RecursionError, MemoryError):
        return False
