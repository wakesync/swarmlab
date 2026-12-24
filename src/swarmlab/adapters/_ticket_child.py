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
from collections import Counter, OrderedDict, defaultdict, deque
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
    "operator": ("itemgetter",),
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
        "format",
        "format_map",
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
        if isinstance(node, ast.Match):
            raise ValueError("unsupported match statement")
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


def _make_restricted_import(proxies: dict[str, FrozenNamespace]) -> Any:
    code = compile(
        "def _imp(name, globals_dict=None, locals_dict=None, fromlist=(), level=0):\n"
        "    if level != 0 or name not in proxies:\n"
        "        raise ImportError(name)\n"
        "    if fromlist or '.' not in name:\n"
        "        return proxies[name]\n"
        "    return proxies[name.split('.', 1)[0]]\n",
        "<restricted_import>",
        "exec",
    )
    ns: dict[str, object] = {"proxies": proxies, "ImportError": ImportError}
    FunctionType(code, ns)()
    return ns["_imp"]


def _make_blocked_import() -> Any:
    code = compile(
        "def _deny(*args, **kwargs):\n    raise ImportError('imports disabled')\n",
        "<blocked_import>",
        "exec",
    )
    ns: dict[str, object] = {"ImportError": ImportError}
    FunctionType(code, ns)()
    return ns["_deny"]


def _make_json_encoder(nonce: str) -> Any:
    # Self-contained serializer independent of json.JSONEncoder module globals.
    encode_str = json.encoder.encode_basestring
    isfinite = importlib.import_module("math").isfinite
    nonce_json = encode_str(nonce)
    code = compile(
        "def _enc(value):\n"
        "    if value is None:\n"
        "        return 'null'\n"
        "    if value is True:\n"
        "        return 'true'\n"
        "    if value is False:\n"
        "        return 'false'\n"
        "    t = type(value)\n"
        "    if t is int:\n"
        "        return str(value)\n"
        "    if t is float:\n"
        "        if not isfinite(value):\n"
        "            raise ValueError('non-finite float')\n"
        "        return repr(value)\n"
        "    if t is str:\n"
        "        return encode_str(value)\n"
        "    if t is list or t is tuple:\n"
        "        return '[' + ', '.join(_enc(item) for item in value) + ']'\n"
        "    if t is dict or t is defaultdict or t is OrderedDict or t is Counter:\n"
        "        items = []\n"
        "        for k, v in dict_items(value):\n"
        "            if type(k) is not str:\n"
        "                raise TypeError('dict keys must be str')\n"
        "            items.append(encode_str(k) + ': ' + _enc(v))\n"
        "        return '{' + ', '.join(items) + '}'\n"
        "    raise TypeError('unsupported json type')\n"
        "def _wrap(value):\n"
        "    return '{\"nonce\": ' + nonce_json + ', \"value\": ' + _enc(value) + '}'\n",
        "<json_encoder>",
        "exec",
    )
    ns: dict[str, object] = {
        "encode_str": encode_str,
        "isfinite": isfinite,
        "nonce_json": nonce_json,
        "type": type,
        "int": int,
        "float": float,
        "str": str,
        "repr": repr,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "defaultdict": defaultdict,
        "OrderedDict": OrderedDict,
        "Counter": Counter,
        "dict_items": dict[str, object].items,
        "ValueError": ValueError,
        "TypeError": TypeError,
    }
    FunctionType(code, ns)()
    return ns["_wrap"]


def _make_observe() -> Any:
    ns: dict[str, object] = {
        "sqlite3": FrozenNamespace(
            connect=sqlite3.connect, OperationalError=sqlite3.OperationalError
        ),
        "deque": deque,
        "datetime": FrozenNamespace(fromisoformat=datetime.fromisoformat),
        "getattr": getattr,
        "iter": iter,
        "next": next,
        "list": list,
        "len": len,
        "range": range,
        "KeyError": KeyError,
    }
    return FunctionType(observe.__code__, ns)


def main() -> None:
    # Build allowlisted pure-stdlib proxies before confinement locks file descriptors.
    proxies = _build_proxies()
    allowed_modules = frozenset(proxies)
    restricted_import = _make_restricted_import(proxies)
    blocked_import = _make_blocked_import()
    safe_builtins: dict[str, object] = {
        **{name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES},
        "__import__": restricted_import,
    }
    source, args, nonce = json.load(sys.stdin)
    sys.stdin.close()
    ticket, result_fd = sys.argv[1], int(sys.argv[2])
    code = _compile_candidate(source, allowed_modules)
    # Bind isolated grading helpers locally before confinement and clearing host modules.
    observe_fn = _make_observe()
    encode_fn = _make_json_encoder(nonce)
    del nonce
    write_fn = os.write
    func_type = FunctionType
    len_fn = len
    val_err = ValueError
    app = ModuleType(ticket)
    app.__dict__["__builtins__"] = safe_builtins
    confine()
    sys.modules.clear()
    builtins.__import__ = blocked_import
    globals().clear()
    # Run precompiled candidate code without triggering an exec audit event.
    func_type(code, app.__dict__)()
    value = observe_fn(app, ticket, args)
    payload = encode_fn(value).encode()
    if len_fn(payload) > 4096 or write_fn(result_fd, payload) != len_fn(payload):
        raise val_err("invalid result length")


if __name__ == "__main__":
    main()
