"""Interpret a tiny integer-only Python subset. Never execute submitted code."""

import ast
import operator
import re
from collections.abc import Callable

MAX_ASSERTIONS = 256
_MAX_CHARS = 512
_MAX_NODES = 64
_MAX_DEPTH = 32

_OPS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: operator.mod,
}
_CHECK = re.compile(r"assert f\((-?\d{1,8})\) == (-?\d{1,16})")


def valid_assertion(text: str) -> bool:
    return _CHECK.fullmatch(text) is not None


def _integer(node: ast.expr, x: int) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.Name) and node.id == "x":
        value = x
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = -_integer(node.operand, x)
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        value = _OPS[type(node.op)](_integer(node.left, x), _integer(node.right, x))
    else:
        raise ValueError("unsupported expression")
    if value.bit_length() > 128:
        raise ValueError("oversize integer")
    return value


def _within_bounds(tree: ast.AST) -> bool:
    """Stop at the first node past either cap, without recursion."""
    pending = [(tree, 1)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            return False
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return True


def run_assertions(text: str, assertions: tuple[str, ...]) -> bool:
    """Response is an expression in x; cases have form `assert f(3) == 9`."""
    if len(text) > _MAX_CHARS or len(assertions) > MAX_ASSERTIONS:
        return False
    try:
        tree = ast.parse(text, mode="eval")
        if not _within_bounds(tree):
            return False
        for case in assertions:
            match = _CHECK.fullmatch(case)
            if not match or _integer(tree.body, int(match[1])) != int(match[2]):
                return False
        return bool(assertions)
    except (SyntaxError, ValueError, ArithmeticError, RecursionError, MemoryError):
        return False
