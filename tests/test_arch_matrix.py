"""Fail-closed allowed-dependency matrix in shadow-stack.toml (audit E-03)."""

import ast
from graphlib import TopologicalSorter
from pathlib import Path

import pytest

from governance import LINT as _LINT
from governance import MATRIX, ROOT, check_layer_imports

LOWER_THAN_RLVR = ("core", "contracts", "telemetry", "sandbox", "harness", "adapters", "cluster")


def _write(root: Path, name: str, body: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_matrix_registers_every_real_top_level_module() -> None:
    base = ROOT / "src" / "swarmlab"
    real = {p.stem for p in base.glob("*.py")} | {
        p.name for p in base.iterdir() if p.is_dir() and p.name != "__pycache__"
    }
    assert real <= set(MATRIX), sorted(real - set(MATRIX))
    assert "rlvr" in MATRIX


def test_matrix_has_no_unused_edges() -> None:
    assert check_layer_imports(ROOT) == []


def test_matrix_is_acyclic_and_only_names_registered_layers() -> None:
    assert set(TopologicalSorter(MATRIX).static_order()) == set(MATRIX)


def test_no_lower_layer_may_import_rlvr_or_cli() -> None:
    for layer in (*LOWER_THAN_RLVR, "dashboard"):
        assert "rlvr" not in MATRIX[layer], layer
        assert "cli" not in MATRIX[layer], layer


@pytest.mark.parametrize("layer", [*LOWER_THAN_RLVR, "dashboard"])
@pytest.mark.parametrize(
    "statement",
    ["from swarmlab.rlvr import RLVREnvServer", "import swarmlab.rlvr.env_server"],
)
def test_lower_layer_importing_rlvr_fails(tmp_path: Path, layer: str, statement: str) -> None:
    name = f"src/swarmlab/{layer}/module.py"
    _write(tmp_path, name, statement + "\n")
    assert check_layer_imports(tmp_path) == [f"{name}:1: forbidden {layer} -> rlvr"]


def test_relative_and_root_imports_of_rlvr_fail(tmp_path: Path) -> None:
    _write(tmp_path, "src/swarmlab/harness/a.py", "from .. import rlvr\n")
    _write(tmp_path, "src/swarmlab/cluster/sub/b.py", "from ...rlvr import env_server\n")
    _write(tmp_path, "src/swarmlab/adapters/c.py", "from swarmlab import rlvr as r\n")
    assert check_layer_imports(tmp_path) == [
        "src/swarmlab/adapters/c.py:1: forbidden adapters -> rlvr",
        "src/swarmlab/cluster/sub/b.py:1: forbidden cluster -> rlvr",
        "src/swarmlab/harness/a.py:1: forbidden harness -> rlvr",
    ]


@pytest.mark.parametrize(
    ("layer", "statement", "blocked"),
    [
        ("rlvr", "import swarmlab.cli", "swarmlab.cli"),
        ("rlvr", "from swarmlab.dashboard import server", "swarmlab.dashboard"),
        ("adapters", "from swarmlab.cluster import fleet_runner", "swarmlab.cluster"),
        ("harness", "from swarmlab.cluster.config import NodeConfig", "swarmlab.cluster"),
        ("harness", "from swarmlab.adapters import flashprove", "swarmlab.adapters"),
        ("sandbox", "from swarmlab.adapters import flashprove", "swarmlab.adapters"),
        ("telemetry", "from swarmlab.rlvr import x", "swarmlab.rlvr"),
        ("contracts", "from swarmlab import harness", "swarmlab.harness"),
        ("cluster", "from swarmlab.future_pkg import thing", "swarmlab.future_pkg"),
        ("harness", "from swarmlab import __version__", "swarmlab"),
        ("harness", "import swarmlab", "swarmlab"),
    ],
)
def test_matrix_rejects_unlisted_dependencies(
    tmp_path: Path, layer: str, statement: str, blocked: str
) -> None:
    name = f"src/swarmlab/{layer}/module.py"
    _write(tmp_path, name, statement + "\n")
    assert check_layer_imports(tmp_path) == [
        f"{name}:1: forbidden {layer} -> {blocked.removeprefix('swarmlab.') if blocked != 'swarmlab' else '__init__'}"
    ]


def test_matrix_allows_listed_dependencies(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/swarmlab/rlvr/env_server.py",
        "from swarmlab.cluster.fleet_runner import NodePool\n"
        "from swarmlab.harness.live_agent import LiveMicroVMAgent\n"
        "from swarmlab.contracts import ProblemSpec\n"
        "from swarmlab.rlvr import other\n",
    )
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        "from swarmlab.adapters import flashprove\nfrom ..sandbox import witness\n",
    )
    _write(
        tmp_path,
        "src/swarmlab/cli.py",
        "from swarmlab import __version__\nfrom swarmlab.cluster import fleet_runner\n",
    )
    assert check_layer_imports(tmp_path) == []


@pytest.mark.parametrize("name", ["src/swarmlab/newpkg/mod.py", "src/swarmlab/tool.py"])
def test_unregistered_layer_fails_closed(tmp_path: Path, name: str) -> None:
    _write(tmp_path, name, "import json\n")
    layer = Path(name).parent.name if name.count("/") > 2 else Path(name).stem
    assert check_layer_imports(tmp_path) == [f"unknown module {layer}"]


def test_unregistered_empty_package_directory_fails(tmp_path: Path) -> None:
    (tmp_path / "src" / "swarmlab" / "ghost").mkdir(parents=True)
    _write(tmp_path, "src/swarmlab/contracts/ok.py", "import json\n")
    assert check_layer_imports(tmp_path) == ["unknown module ghost"]


def test_bytecode_directories_are_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "src/swarmlab/__pycache__/junk.py", "import swarmlab.cli\n")
    _write(tmp_path, "src/swarmlab/harness/__pycache__/junk.py", "import swarmlab.cli\n")
    assert check_layer_imports(tmp_path) == []


@pytest.mark.parametrize(
    "module",
    [
        "threading",
        "multiprocessing",
        "concurrent",
        "asyncio",
        "subprocess",
        "os",
        "signal",
        "socket",
        "http",
        "urllib",
        "httpx",
        "requests",
        "ssl",
        "time",
        "datetime",
        "random",
        "tempfile",
        "shutil",
        "pathlib",
        "sqlite3",
        "swarmlab.contracts",
    ],
)
def test_core_purity(tmp_path: Path, module: str) -> None:
    _write(tmp_path, "src/swarmlab/core/x.py", f"from {module} import x as y")
    assert any("core ->" in error for error in check_layer_imports(tmp_path))


@pytest.mark.parametrize(
    "body",
    [
        "def cb(*args):\n with self._lock: pass\nsignal.signal(1,self.cb)",
        "from signal import signal as register\nregister(1,lambda *_: mutex.acquire())",
        "a,b=os.pipe()",
        "a,b=os.pipe()\nwork()\ntry: work()\nfinally: os.close(a);os.close(b)",
        "from os import pipe\ntry: a,b=pipe()\nfinally: os.close(a)",
    ],
)
def test_handler_and_pipe_violations(tmp_path: Path, body: str) -> None:
    _write(tmp_path, "src/swarmlab/cluster/x.py", body)
    assert check_layer_imports(tmp_path)


@pytest.mark.parametrize("body", ["a,b=os.pipe()\ntry: work()", "try: a,b=os.pipe()"])
def test_safe_cleanup(tmp_path: Path, body: str) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        body + "\nfinally: os.close(a);os.close(b)\nsignal.signal(1,lambda *_: notify())",
    )
    assert not check_layer_imports(tmp_path)


@pytest.mark.parametrize(
    "body",
    [
        "if False: os.close(a); os.close(b)",
        "os.close(b)\n if cond: os.close(a)",
        "if cond: return\n os.close(a); os.close(b)",
    ],
)
def test_conditional_cleanup(tmp_path: Path, body: str) -> None:
    _write(tmp_path, "src/swarmlab/cluster/x.py", f"a,b=os.pipe()\ntry: work()\nfinally:\n {body}")
    assert check_layer_imports(tmp_path)


@pytest.mark.parametrize(
    "body",
    [
        "mutex=threading.Lock()\n with mutex: pass",
        "mutex=asyncio.Lock()\n m=mutex\n with m: pass",
        "helper()",
    ],
)
def test_handler_mutex(tmp_path: Path, body: str) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        f"def helper(): mutex.acquire()\ndef cb():\n {body}\nsignal.signal(1,cb)",
    )
    assert check_layer_imports(tmp_path)


def test_unrelated_method(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        "class Other:\n def cb(self): self.lock.acquire()\ndef cb(): pass\nsignal.signal(1,cb)",
    )
    assert not check_layer_imports(tmp_path)


def test_core_builtin_alias(tmp_path: Path) -> None:
    _write(tmp_path, "src/swarmlab/core/x.py", "emit=print\nemit(1)\nf=open")
    assert len(check_layer_imports(tmp_path)) == 3


def test_cleanup_both_branches_and_nested_finally(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        """a,b=os.pipe()
try: work()
finally:
    if cond: os.close(a)
    else: os.close(a)
    try: notify()
    finally: os.close(b)
""",
    )
    assert not check_layer_imports(tmp_path)


def test_close_before_pipe_does_not_guard_writer(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        """import os
def f():
    w = os.dup(1)
    try:
        try:
            pass
        finally:
            os.close(w)
        r, w = os.pipe()
    finally:
        os.close(r)
""",
    )
    assert any("os.pipe requires" in error for error in check_layer_imports(tmp_path))


@pytest.mark.parametrize("registration", ["self.cb", "h", "self.handler"])
def test_instance_handler(tmp_path: Path, registration: str) -> None:
    mutex = "self.mu" if registration == "self.cb" else "m"
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        f"""class C:
    def __init__(self):
        self.mu = threading.Lock()
        self.handler = self.cb
    def cb(self, *args):
        m = self.mu
        with {mutex}: pass
    def install(self):
        h = self.cb
        signal.signal(signal.SIGTERM, {registration})
""",
    )
    assert any("signal handler" in error for error in check_layer_imports(tmp_path))


@pytest.mark.parametrize(
    "ctor",
    [
        "threading.Lock",
        "threading.Condition",
        "asyncio.Semaphore",
        "multiprocessing.BoundedSemaphore",
    ],
)
def test_module_handler_alias(tmp_path: Path, ctor: str) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        f"""mu = {ctor}()
def cb(*args):
    with mu: pass
handler = cb
signal.signal(signal.SIGTERM, handler)
""",
    )
    assert any("signal handler" in error for error in check_layer_imports(tmp_path))


def test_unrelated_instance_handler(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/swarmlab/cluster/x.py",
        """class Other:
    def __init__(self): self.mu = threading.Lock()
    def cb(self, *args):
        with self.mu: pass
class C:
    def cb(self, *args): pass
    def install(self): signal.signal(signal.SIGTERM, self.cb)
""",
    )
    assert not check_layer_imports(tmp_path)


@pytest.mark.parametrize(
    "binding",
    [
        "reader = -1",
        "del reader",
        "reader += 1",
        "(reader := -1)",
        "for reader in []: pass",
        "with lock as reader: pass",
    ],
)
def test_dispatch_reader_rebinding(binding: str) -> None:
    path = Path("src/swarmlab/cluster/fleet_runner.py")
    source = (ROOT / path).read_text()
    mutant = source.replace("os.close(reader)", f"{binding}\n            os.close(reader)")
    checks = _LINT["_runtime_checks"]
    assert not list(checks(ast.parse(source), path))
    assert any("os.pipe requires" in error for error in checks(ast.parse(mutant), path))
