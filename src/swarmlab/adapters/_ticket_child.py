"""Standalone input adapter. Sent as source, never given an oracle or pack path."""

import ast
import builtins
import ctypes
import importlib
import json
import os
import resource
import sqlite3
import sys
from collections import deque
from datetime import datetime
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Any


class FrozenNamespace(SimpleNamespace):
    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(name)

    def __delattr__(self, name: str) -> None:
        raise AttributeError(name)


EXPORTS: dict[str, tuple[str, ...]] = {
    "bisect": ("bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"),
    "collections": ("Counter", "OrderedDict", "defaultdict", "deque", "namedtuple"),
    "configparser": (
        "ConfigParser",
        "RawConfigParser",
        "Interpolation",
        "BasicInterpolation",
        "ExtendedInterpolation",
        "NoOptionError",
        "NoSectionError",
        "DuplicateOptionError",
        "DuplicateSectionError",
        "ParsingError",
    ),
    "copy": ("copy", "deepcopy"),
    "csv": (
        "DictReader",
        "DictWriter",
        "QUOTE_ALL",
        "QUOTE_MINIMAL",
        "QUOTE_NONE",
        "QUOTE_NONNUMERIC",
        "reader",
        "writer",
    ),
    "dataclasses": ("asdict", "astuple", "dataclass", "field", "replace"),
    "datetime": ("date", "datetime", "time", "timedelta", "timezone"),
    "decimal": ("Decimal", "ROUND_HALF_EVEN", "ROUND_HALF_UP"),
    "enum": ("Enum", "IntEnum", "StrEnum", "auto"),
    "fractions": ("Fraction",),
    "functools": ("cache", "cmp_to_key", "lru_cache", "partial", "reduce"),
    "heapq": (
        "heapify",
        "heappop",
        "heappush",
        "heappushpop",
        "heapreplace",
        "merge",
        "nlargest",
        "nsmallest",
    ),
    "ipaddress": (
        "IPv4Address",
        "IPv4Network",
        "IPv6Address",
        "IPv6Network",
        "ip_address",
        "ip_network",
    ),
    "itertools": (
        "accumulate",
        "chain",
        "combinations",
        "compress",
        "count",
        "cycle",
        "dropwhile",
        "filterfalse",
        "groupby",
        "islice",
        "pairwise",
        "permutations",
        "product",
        "repeat",
        "starmap",
        "takewhile",
        "tee",
        "zip_longest",
    ),
    "math": (
        "ceil",
        "comb",
        "copysign",
        "dist",
        "e",
        "exp",
        "fabs",
        "factorial",
        "floor",
        "fmod",
        "fsum",
        "gcd",
        "hypot",
        "inf",
        "isclose",
        "isfinite",
        "isinf",
        "isnan",
        "isqrt",
        "lcm",
        "log",
        "log10",
        "log2",
        "nan",
        "perm",
        "pi",
        "pow",
        "prod",
        "sin",
        "cos",
        "tan",
        "sqrt",
        "tau",
        "trunc",
    ),
    "operator": ("attrgetter", "itemgetter", "methodcaller"),
    "re": (
        "ASCII",
        "DOTALL",
        "IGNORECASE",
        "MULTILINE",
        "compile",
        "escape",
        "findall",
        "finditer",
        "fullmatch",
        "match",
        "search",
        "split",
        "sub",
        "subn",
    ),
    "sqlite3": ("DatabaseError", "Error", "IntegrityError", "OperationalError", "ProgrammingError"),
    "string": (
        "ascii_letters",
        "ascii_lowercase",
        "ascii_uppercase",
        "digits",
        "hexdigits",
        "punctuation",
        "whitespace",
    ),
    "typing": ("Any", "Callable", "Iterable", "Iterator", "Mapping", "Sequence"),
    "urllib.parse": (
        "parse_qs",
        "parse_qsl",
        "quote",
        "quote_plus",
        "unquote",
        "unquote_plus",
        "urljoin",
        "urlparse",
        "urlsplit",
        "urlunparse",
        "urlunsplit",
    ),
}

FRAME_ATTRIBUTES = frozenset(
    [
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "tb_frame",
        "tb_next",
        "f_code",
    ]
)

SAFE_BUILTIN_NAMES = (
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "BaseException",
    "Exception",
    "IndexError",
    "KeyError",
    "LookupError",
    "NotImplementedError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
    "__build_class__",
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
)


def _build_proxies() -> dict[str, FrozenNamespace]:
    proxies: dict[str, FrozenNamespace] = {}
    for mod_name, attrs in EXPORTS.items():
        mod = importlib.import_module(mod_name)
        proxies[mod_name] = FrozenNamespace(**{k: getattr(mod, k) for k in attrs})
    proxies["urllib"] = FrozenNamespace(parse=proxies["urllib.parse"])
    return proxies


def _compile_candidate(source: str, allowed_modules: frozenset[str]) -> Any:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("reserved name")
        if isinstance(node, ast.alias) and node.name.startswith("_"):
            raise ValueError("private import")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_modules:
                    raise ImportError(alias.name)
        if isinstance(node, ast.ImportFrom) and (
            node.level != 0 or not node.module or node.module not in allowed_modules
        ):
            raise ImportError(node.module or "")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in FRAME_ATTRIBUTES
        ):
            raise ValueError("unsupported introspection")
    return compile(tree, "<candidate>", "exec")


def observe(app: ModuleType, ticket: str, args: list[Any]) -> Any:
    match ticket:
        case "ledger":
            schema, row, repeats = args
            db = sqlite3.connect(":memory:")
            if schema:
                db.execute(f"CREATE TABLE jobs({schema})")
            if row:
                db.execute("INSERT INTO jobs VALUES (" + ",".join("?" for _ in row) + ")", row)
            observations: list[Any] = []
            for _ in range(repeats):
                try:
                    app.migrate(db)
                except sqlite3.OperationalError:
                    observations.append("OperationalError")
                else:
                    observations.append(db.execute("SELECT * FROM jobs").fetchall())
            return observations
        case "window":
            items, times, width, limit = args
            queue = deque(items)
            return [app.admit(queue, t, width, limit) for t in times], list(queue)
        case "calendar_run":
            return app.upcoming(datetime.fromisoformat(args[0]), args[1]).isoformat()
        case "chunks":
            source = iter(args[0])
            batches = app.batch(source, args[1])
            if len(args) == 3:
                return next(batches), next(source), list(batches)
            return list(batches)
        case "patcher":
            try:
                result = app.replace(*args)
            except KeyError:
                result = "KeyError"
            return result, args[0]
        case "release":
            return app.latest(*args), args[0]
        case "records":
            return app.read(iter(args[0]), *args[1:])
        case _:
            methods = {
                "query": "group",
                "settings": "load",
                "backoff": "delay",
                "pointer": "resolve",
                "routes": "parts",
            }
            return getattr(app, methods[ticket])(*args)


def confine() -> None:
    sys.argv[:] = [""]
    sys.orig_argv[:] = [""]
    os.environ.clear()
    sys.path.clear()
    if sys.platform == "linux" and ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) != 0:
        raise RuntimeError("PR_SET_NO_NEW_PRIVS failed")
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    abort = os._exit

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event.startswith(
            ("os.", "socket.", "ctypes.", "subprocess.", "shutil.", "tempfile.")
        ) or event in {
            "open",
            "import",
            "compile",
            "exec",
            "sys._getframe",
            "sys._current_frames",
            "sys.settrace",
            "sys.setprofile",
            "object.__getattr__",
        }:
            abort(99)

    sys.addaudithook(audit)


def main() -> None:
    # Build allowlisted pure-stdlib proxies before confinement locks file descriptors.
    proxies = _build_proxies()
    allowed_modules = frozenset(proxies)

    def restricted_import(
        name: str,
        globals_dict: object = None,
        locals_dict: object = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> FrozenNamespace:
        if level != 0 or name not in proxies:
            raise ImportError(name)
        if fromlist or "." not in name:
            return proxies[name]
        return proxies[name.split(".", 1)[0]]

    safe_builtins: dict[str, object] = {
        **{name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES},
        "__import__": restricted_import,
    }
    source, args = json.load(sys.stdin)
    ticket, result_fd = sys.argv[1], int(sys.argv[2])
    code = _compile_candidate(source, allowed_modules)
    # Bind grading functions locally before confinement and candidate execution.
    observe_fn = observe
    dumps_fn = json.dumps
    write_fn = os.write
    app = ModuleType(ticket)
    app.__dict__["__builtins__"] = safe_builtins
    confine()
    # Run precompiled candidate code without triggering an exec audit event.
    FunctionType(code, app.__dict__)()
    value = observe_fn(app, ticket, args)
    payload = dumps_fn(value, allow_nan=False).encode()
    if len(payload) > 4096 or write_fn(result_fd, payload) != len(payload):
        raise ValueError("invalid result length")


if __name__ == "__main__":
    main()
