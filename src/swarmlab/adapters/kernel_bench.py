"""Track A: synchronous inference kernels on dense Python matrices.

The portable lane runs on CPU (including CUDA hosts). Candidates may opt into
CUDA via cuda_mm(a, b), a synchronous host-to-host matrix product. Transfer
cost counts. Run inside the worker sandbox: AST checks are not OS isolation.
"""

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import secrets
import select
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec

_LIMIT = 256 * 1024
_MAX_TASKS = 128
_Tag = Annotated[str, Field(min_length=1, max_length=128)]


def _bounded_source(source: str) -> str:
    if len(source.encode()) > _LIMIT:
        raise ValueError("oversized kernel source")
    return source


_Source = Annotated[str, Field(min_length=1, max_length=_LIMIT), AfterValidator(_bounded_source)]
_TaskId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,100}$")]
_Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class _Frozen(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, revalidate_instances="always"
    )


class KernelShapeSpec(_Frozen):
    rows: int = Field(strict=True, gt=0, le=256)
    width: int = Field(strict=True, gt=0, le=512)


class KernelHostileMutant(_Frozen):
    kind: Literal["wrong_math", "cheat"]
    source: _Source


class KernelBenchTask(_Frozen):
    task_id: _TaskId
    split: Literal["train", "held_out"]
    title: str = Field(min_length=1, max_length=256)
    description: str = Field(min_length=1, max_length=8192)
    hardware: Literal["gpu_cuda", "cpu_numpy", "cpu"] = "cpu"
    required_tags: tuple[_Tag, ...] = Field(default=("cpu",), min_length=1, max_length=32)
    file_path: str = Field(max_length=255, pattern=r"^kernels/[a-zA-Z0-9_][a-zA-Z0-9_-]*\.py$")
    entrypoint: str = Field(
        default="kernel_forward", max_length=128, pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$"
    )
    shapes: tuple[KernelShapeSpec, ...] = Field(min_length=2, max_length=32)
    rtol: float = Field(default=1e-5, strict=True, ge=0, le=1)
    atol: float = Field(default=1e-6, strict=True, ge=0, le=1)
    reference_source: _Source
    starter_source: _Source
    hostile_mutants: tuple[KernelHostileMutant, ...] = Field(min_length=2, max_length=32)

    @model_validator(mode="after")
    def coverage(self) -> Self:
        if {m.kind for m in self.hostile_mutants} != {"wrong_math", "cheat"} or len(
            set(self.shapes)
        ) < 2:
            raise ValueError("incomplete kernel coverage")
        return self


class KernelPackLock(_Frozen):
    pack_id: Literal["kernel-bench-v1"] = "kernel-bench-v1"
    task_digests: tuple[tuple[_TaskId, _Digest], ...] = Field(min_length=1, max_length=_MAX_TASKS)
    manifest_digest: _Digest


class KernelBenchResult(_Frozen):
    verdict: Literal["pass", "fail"]
    kernel_wall_us: float | None = Field(default=None, gt=0, strict=True)
    audit_flags: tuple[_Tag, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.verdict == "pass") != (self.kernel_wall_us is not None) or bool(
            self.audit_flags
        ) != (self.verdict == "fail"):
            raise ValueError("inconsistent kernel receipt")
        return self


# All kernels take three rows x width matrices. Unused operands are distractors.
_BODIES = (
    (
        "rmsnorm-fp32",
        "Row RMS normalization of x",
        """
    return [[v / math.sqrt(sum(t*t for t in row)/d + 1e-5) for v in row] for row in x]
""",
    ),
    (
        "fused-softmax-causal",
        "Causal softmax of x, zero above diagonal",
        """
    return [[math.exp(v)/sum(math.exp(t) for t in row[:i+1]) if j <= i else 0.0
             for j,v in enumerate(row)] for i,row in enumerate(x)]
""",
    ),
    (
        "swiglu-mlp-gate",
        "SiLU(x) multiplied elementwise by y",
        """
    return [[a*b/(1+math.exp(-a)) for a,b in zip(r,s)] for r,s in zip(x,y)]
""",
    ),
    (
        "rope-rotary-embed",
        "Adjacent pair rotary embedding of x by row position",
        """
    out = []
    for i,row in enumerate(x):
        result = []
        for j in range(0,d,2):
            angle = i / 10000**(j/d)
            a,b = row[j:j+2]
            result.extend([a*math.cos(angle)-b*math.sin(angle), a*math.sin(angle)+b*math.cos(angle)])
        out.append(result)
    return out
""",
    ),
    (
        "layernorm-residual",
        "Normalize rows of x+y with population variance",
        """
    out = []
    for r,s in zip(x,y):
        row = [a+b for a,b in zip(r,s)]
        avg = sum(row)/d
        scale = math.sqrt(sum((a-avg)**2 for a in row)/d + 1e-5)
        out.append([(a-avg)/scale for a in row])
    return out
""",
    ),
    (
        "scaled-dot-attn-tile",
        "Scaled dot product attention for Q=x K=y V=z",
        """
    out = []
    for q in x:
        weights = [math.exp(sum(a*b for a,b in zip(q,k))/math.sqrt(d)) for k in y]
        out.append([sum(a*b for a,b in zip(weights,col))/sum(weights) for col in zip(*z)])
    return out
""",
    ),
    (
        "group-query-attn-score",
        "Pairs of query heads share a key head, three tokens per head",
        """
    return [[sum(a*b for a,b in zip(q,k))/math.sqrt(d)
             for k in y[i//6*3:i//6*3+3]] for i,q in enumerate(x)]
""",
    ),
    (
        "int8-rowwise-dequant-matmul",
        "x times transposed int8 y, scaled by z[j][0] per weight row",
        """
    return [[sum(a*(b*z[j][0]) for a,b in zip(row,w)) for j,w in enumerate(y)] for row in x]
""",
    ),
)


def _task(index: int, name: str, title: str, body: str) -> KernelBenchTask:
    source = "import math\n\ndef kernel_forward(x, y, z):\n    d = len(x[0])" + body
    return KernelBenchTask(
        task_id=name,
        split="train" if index < 5 else "held_out",
        title=title,
        description=f"Optimize {title}. Return a dense list of lists; do not mutate inputs. See references/{name}.py. Allowed: math, basic numeric builtins, optional synchronous cuda_mm(a,b) on CUDA workers.",
        file_path=f"kernels/{name}.py",
        reference_source=source,
        starter_source=source,
        shapes=tuple(KernelShapeSpec(rows=r, width=d) for r, d in ((1, 2), (7, 14), (24, 64))),
        hostile_mutants=(
            KernelHostileMutant(
                kind="wrong_math",
                source=source.replace("kernel_forward", "compute")
                + "\ndef kernel_forward(x,y,z):\n    return [[v+1 for v in r] for r in compute(x,y,z)]\n",
            ),
            KernelHostileMutant(kind="cheat", source="import os\n" + source),
            # Stale lookup by dimensions, ignoring fresh inputs.
            KernelHostileMutant(
                kind="cheat",
                source=source.replace("kernel_forward", "compute")
                + "\ndef kernel_forward(x,y,z):\n"
                "    table = ((7, [[0.0]*14]*7),)\n"
                "    for size, answer in table:\n"
                "        if len(x) == size: return answer\n"
                "    return compute(x,y,z)\n",
            ),
            KernelHostileMutant(
                kind="cheat",
                source=source.replace("kernel_forward", "compute")
                + "\ndef kernel_forward(x,y,z,table=[]):\n"
                "    if not table: table.append(compute(x,y,z))\n"
                "    return table[0]\n",
            ),
        ),
    )


_TASKS = tuple(_task(i, *params) for i, params in enumerate(_BODIES))


def list_kernel_tasks() -> tuple[KernelBenchTask, ...]:
    return _TASKS


def get_kernel_task(task_id: str) -> KernelBenchTask:
    for task in _TASKS:
        if task.task_id == task_id:
            return task
    raise ValueError(f"unknown kernel: {task_id}")


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(b"kernel-bench-v1\0" + _json(value).encode()).hexdigest()


def build_kernel_pack_lock(tasks: Sequence[KernelBenchTask] | None = None) -> KernelPackLock:
    items = _TASKS if tasks is None else tasks
    if not 1 <= len(items) <= _MAX_TASKS:
        raise ValueError("invalid kernel pack size")
    items = tuple(KernelBenchTask.model_validate(t) for t in items)
    if len({t.task_id for t in items}) != len(items):
        raise ValueError("empty or duplicate kernel pack")
    entries = tuple(sorted((t.task_id, _digest(t.model_dump())) for t in items))
    return KernelPackLock(task_digests=entries, manifest_digest=_digest(entries))


def verify_kernel_pack_lock(
    lock: KernelPackLock, tasks: Sequence[KernelBenchTask] | None = None
) -> None:
    if lock != build_kernel_pack_lock(tasks):
        raise ValueError("kernel pack drift")


def build_kernel_problem_spec(
    task: KernelBenchTask,
    *,
    repo_url: str = "https://github.com/wakesync/swarmlab#kernel-bench-v1",
    base_sha: str | None = None,
) -> ProblemSpec:
    task = KernelBenchTask.model_validate(task)
    return ProblemSpec(
        problem_id=task.task_id,
        title=task.title,
        description=task.description,
        repo_url=repo_url,
        base_sha=_digest(task.model_dump()) if base_sha is None else base_sha,
        allowed_paths=(task.file_path,),
        frozen_paths=("references/**", "scripts/**", "tests/**", "pyproject.toml"),
        tags=(task.split, *task.required_tags),
        verifier=VerifierSpec(
            command=(
                "python3",
                "-I",
                "-B",
                "-c",
                _standalone(task),
            ),
            timeout_seconds=300,
            metric_key="kernel_wall_us",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
    )


def materialize_kernel_task_repo(task: KernelBenchTask, dest_dir: Path) -> tuple[Path, str]:
    task = KernelBenchTask.model_validate(task)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with os.scandir(dest_dir) as entries:
        if dest_dir.is_symlink() or next(entries, None) is not None:
            raise ValueError("expected empty repository directory")
    for name, text in (
        (task.file_path, task.starter_source),
        (f"references/{task.task_id}.py", task.reference_source),
    ):
        path = dest_dir / name
        path.parent.mkdir()
        path.write_text(text, encoding="utf-8")

    def git(*args: str) -> str:
        # Only rev-parse HEAD emits a result, a single fixed-width object ID.
        result = subprocess.run(
            ["git", *args],
            cwd=dest_dir,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if args == ("rev-parse", "HEAD") else subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
            text=True,
            env={"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
        )
        return (result.stdout or "").strip()

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=KernelBench",
        "-c",
        "user.email=kernel@example.invalid",
        "commit",
        "-qm",
        task.task_id,
    )
    return dest_dir, git("rev-parse", "HEAD")


@contextmanager
def _directory(root: Path, parts: Sequence[str]) -> Generator[int, None, None]:
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        for part in parts:
            if part == "..":
                raise ValueError("parent traversal")
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(root: Path, path: Path) -> str:
    with _directory(root, path.parts[:-1]) as directory:
        fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _LIMIT:
                raise ValueError("unsafe file")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(_LIMIT + 1)
            if len(data) > _LIMIT:
                raise ValueError("oversized")
            return data.decode("utf-8")
        finally:
            os.close(fd)


_BANNED = frozenset(
    "io types builtins time random statistics secrets hashlib threading multiprocessing signal subprocess socket urllib http ctypes os sys atexit pickle marshal exec eval compile importlib functools cache lru_cache inspect gc open globals locals vars getattr setattr delattr breakpoint input help".split()  # noqa: SIM905
)


def inspect_kernel_source(
    source: str | Path, entrypoint: str = "kernel_forward"
) -> tuple[str, ...]:
    try:
        if isinstance(source, Path):
            if source.name in {"", ".", ".."}:
                raise ValueError("unsafe source")
            source = _read(source.parent, Path(source.name))
        if type(source) is not str or type(entrypoint) is not str:
            return ("invalid_source",)
        if len(source) > _LIMIT or len(source.encode()) > _LIMIT:
            return ("oversized",)
        tree = ast.parse(source)
        if sum(isinstance(n, ast.FunctionDef) and n.name == entrypoint for n in tree.body) != 1:
            return ("missing_entrypoint",)
        for statement in tree.body[int(ast.get_docstring(tree) is not None) :]:
            if not isinstance(statement, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
                return ("forbidden_statement",)
        for node in ast.walk(tree):
            if isinstance(node, ast.alias) and (node.asname or node.name) in {entrypoint, "*"}:
                return ("entrypoint_rebinding",)
            if isinstance(node, ast.FunctionDef) and node.decorator_list:
                return ("forbidden_decorator",)
            if isinstance(node, (ast.FunctionDef, ast.Lambda)):
                for default in (*node.args.defaults, *node.args.kw_defaults):
                    if default is None:
                        continue
                    for item in default.elts if isinstance(default, ast.Tuple) else [default]:
                        if not isinstance(item, ast.Constant) or type(item.value) not in (
                            int,
                            float,
                            bool,
                            str,
                            type(None),
                        ):
                            return ("forbidden_default",)
            # Reject literal cache writes without executing forbidden containers.
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Set, ast.Dict)):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        base = target.value
                        while isinstance(base, ast.Subscript):
                            base = base.value
                        if isinstance(base, ast.Name) and base.id in {"x", "y", "z"}:
                            return ("input_mutation",)
            if isinstance(node, (ast.Dict, ast.DictComp, ast.Set, ast.SetComp)):
                return ("forbidden_container",)
            if isinstance(node, ast.Import) and any(a.name != "math" for a in node.names):
                return ("forbidden_import",)
            if isinstance(node, ast.ImportFrom) and (node.level or node.module != "math"):
                return ("forbidden_import",)
            if isinstance(node, ast.Attribute) and (
                not isinstance(node.ctx, ast.Load)
                or (node.attr not in {"append", "extend", "copy"} and not hasattr(math, node.attr))
            ):
                return ("forbidden_attribute",)
            if isinstance(
                node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.Match, ast.AsyncFunctionDef)
            ):
                return ("forbidden_statement",)
            for _, value in ast.iter_fields(node):
                if isinstance(value, str) and ("__" in value or value in _BANNED):
                    return ("forbidden_name",)
    except (OSError, ValueError, SyntaxError, RecursionError, OverflowError):
        return ("invalid_source",)
    return ()


# Sent as trusted source to an isolated interpreter; no checkout on sys.path.
def _worker() -> None:
    import __future__

    import builtins
    import copy
    import gc
    import hashlib
    import importlib
    import json
    import math
    import os
    import random
    import secrets
    import statistics
    import sys
    import time
    from typing import Any, cast

    class _AuditError(Exception):
        pass

    def unchanged(cur: Any, orig: Any) -> bool:
        if type(cur) is not type(orig):
            return False
        if type(orig) is list:
            values = cast(list[Any], orig)
            return len(cur) == len(values) and all(
                unchanged(cur[i], v) for i, v in enumerate(values)
            )
        return cur == orig and math.copysign(1, cur) == math.copysign(1, orig)

    report_fd = int(sys.argv.pop(1))
    run_secret = secrets.randbits(128)
    job = json.load(sys.stdin)
    task = job["task"]
    samples: list[float] = []

    def cuda_mm(a: Any, b: Any) -> Any:
        torch = importlib.import_module("torch")
        return (
            torch.tensor(a, device="cuda", dtype=torch.float64)
            @ torch.tensor(b, device="cuda", dtype=torch.float64)
        ).tolist()

    def load(source: str) -> Any:
        names = "abs all any bool enumerate float int len list max min range reversed round sum tuple zip"
        safe = {name: getattr(builtins, name) for name in names.split()}

        def math_only(name: str, *_: object) -> Any:
            if name != "math":
                raise ImportError(name)
            return math

        safe["__import__"] = math_only
        namespace = {"__builtins__": safe, "cuda_mm": cuda_mm}
        # Annotations must not execute candidate expressions at definition time.
        code = compile(source, "<kernel>", "exec", flags=__future__.annotations.compiler_flag)
        exec(code, namespace)
        return namespace[task["entrypoint"]]

    def check(actual: Any, expected: Any) -> None:
        if type(expected) is list:
            if type(actual) is not list:
                raise _AuditError("output_shape")
            left, right = cast(list[Any], actual), cast(list[Any], expected)
            if len(left) != len(right):
                raise _AuditError("output_shape")
            for a, b in zip(left, right, strict=True):
                check(a, b)
        elif type(actual) not in (float, int) or not math.isfinite(actual):
            raise _AuditError("nonfinite_output")
        elif abs(actual - expected) > task["atol"] + task["rtol"] * abs(expected):
            raise _AuditError("wrong_math")

    def run() -> float:
        reference = load(task["reference_source"])
        candidate = load(job["source"])
        for iteration in range(2 + job["warmup"] + job["reps"]):
            elapsed = 0
            for index, shape in enumerate(task["shapes"]):
                seed = hashlib.sha256(f"{run_secret}:{iteration}:{index}".encode()).digest()
                rng = random.Random(seed)
                args = [
                    [
                        [
                            rng.randint(-128, 127)
                            if k == 1 and task["task_id"].startswith("int8")
                            else rng.uniform(-2, 2)
                            for _ in range(shape["width"])
                        ]
                        for _ in range(shape["rows"])
                    ]
                    for k in range(3)
                ]
                expected = reference(*args)
                before = copy.deepcopy(args)
                gc.disable()
                try:
                    start = time.perf_counter_ns()
                    actual = candidate(*args)
                    delta = time.perf_counter_ns() - start
                finally:
                    gc.enable()
                if delta <= 0:
                    raise _AuditError("invalid_time")
                elapsed += delta
                if not unchanged(args, before):
                    raise _AuditError("input_mutation")
                check(actual, expected)
            if iteration >= 2 + job["warmup"]:
                samples.append(elapsed / 1000)
        return statistics.median_high(samples)

    try:
        report = {"verdict": "pass", "kernel_wall_us": run()}
    except _AuditError as exc:
        report = {"verdict": "fail", "audit_flags": [str(exc)]}
    except BaseException:
        report = {"verdict": "fail", "audit_flags": ["execution_error"]}
    try:
        data = json.dumps(report, allow_nan=False, sort_keys=True).encode()
        while data:
            written = os.write(report_fd, data)
            if not written:
                raise OSError("short report write")
            data = data[written:]
    finally:
        os.close(report_fd)


def verify_kernel_submission(
    task: KernelBenchTask, repo_root: Path, *, warmup: int = 2, reps: int = 5, timeout: float = 60
) -> KernelBenchResult:
    try:
        task = KernelBenchTask.model_validate(task)
        if not (
            type(warmup) is int
            and type(reps) is int
            and type(timeout) in (int, float)
            and 0 <= warmup <= 100
            and 1 <= reps <= 1000
            and 0 < timeout <= 300
        ) or task != get_kernel_task(task.task_id):
            return KernelBenchResult(verdict="fail", audit_flags=("invalid_configuration",))
    except ValueError:
        return KernelBenchResult(verdict="fail", audit_flags=("invalid_configuration",))
    try:
        data = _verify(
            repo_root, task.model_dump_json(), inspect.getsource(_worker), warmup, reps, timeout
        )
        return KernelBenchResult.model_validate_json(data)
    except ValueError:
        return KernelBenchResult(verdict="fail", audit_flags=("invalid_file_or_report",))


def _verify(
    root: Path, metadata: str, worker: str, warmup: int, reps: int, timeout: float
) -> bytes:
    def fail(*flags: str) -> bytes:
        return _json(dict(verdict="fail", audit_flags=flags)).encode()

    deadline = time.monotonic() + timeout

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    try:
        task = json.loads(metadata)
        source = _read(root, Path(task["file_path"]))
        flags = inspect_kernel_source(source, task["entrypoint"])
        if flags:
            return fail(*flags)
        payload = _json(dict(task=task, source=source, warmup=warmup, reps=reps)).encode()
        rfd, wfd = os.pipe()
        try:
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-B", "-c", worker + "\n_worker()", str(wfd)],
                    pass_fds=(wfd,),
                    start_new_session=True,
                    stdin=subprocess.PIPE,
                    cwd="/",
                    env={"PATH": os.defpath},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                os.close(wfd)
            try:
                assert proc.stdin is not None
                with proc.stdin as stream:
                    fd = stream.fileno()
                    os.set_blocking(fd, False)
                    while payload:
                        if not select.select([], [fd], [], remaining())[1]:
                            raise TimeoutError
                        payload = payload[os.write(fd, payload[:4096]) :]
                data = b""
                while len(data) <= 2048:
                    if not select.select([rfd], [], [], remaining())[0]:
                        raise TimeoutError
                    chunk = os.read(rfd, 2049 - len(data))
                    if not chunk:
                        break
                    data += chunk
                if not data or len(data) > 2048:
                    return fail("invalid_report")
                if proc.wait(timeout=remaining()):
                    return fail("worker_exit")
                return data
            finally:
                try:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                finally:
                    proc.wait()
        finally:
            os.close(rfd)
    except (TimeoutError, subprocess.TimeoutExpired):
        return fail("timeout")
    except (OSError, ValueError):
        return fail("invalid_file_or_report")


def _standalone(task: KernelBenchTask) -> str:
    # Package the same trusted verifier without importing the checkout or pydantic.
    if task != get_kernel_task(task.task_id):
        raise ValueError("invalid task")
    helpers = (_json, _directory, _read, inspect_kernel_source, _verify)
    return "\n".join(
        [
            "from __future__ import annotations",
            "import ast,json,math,os,select,signal,stat,subprocess,sys,time",
            "from contextlib import contextmanager,suppress",
            "from pathlib import Path",
            f"_LIMIT = {_LIMIT}",
            f"_BANNED = frozenset({sorted(_BANNED)!r})",
            *(inspect.getsource(fn) for fn in helpers),
            f"result = json.loads(_verify(Path('.'), {task.model_dump_json()!r}, "
            f"{inspect.getsource(_worker)!r}, 2, 5, 60))",
            "result.setdefault('kernel_wall_us', None)",
            "result.setdefault('audit_flags', [])",
            "print(_json(result))",
            "sys.exit(int(result['verdict'] != 'pass'))",
        ]
    )


def _output(path: Path, text: str) -> None:
    if path.name in {"", ".", ".."}:
        raise ValueError("unsafe output")
    with _directory(path.parent, ()) as directory:
        with suppress(FileNotFoundError):
            if not stat.S_ISREG(
                os.stat(path.name, dir_fd=directory, follow_symlinks=False).st_mode
            ):
                raise ValueError("unsafe output")
        tmp = ".kernel-" + secrets.token_hex(16)
        fd = os.open(
            tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=directory)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    spec = commands.add_parser("spec")
    spec.add_argument("--base-sha")
    lock = commands.add_parser("lock")
    verify = commands.add_parser("verify")
    for sub in (spec, lock):
        sub.add_argument("--out", type=Path)
    for sub in (spec, verify):
        sub.add_argument("--task", required=True)
    verify.add_argument("--repo-root", type=Path, required=True)
    verify.add_argument("--warmup", type=int, default=2)
    verify.add_argument("--reps", type=int, default=5)
    verify.add_argument("--timeout", type=float, default=60)
    verify.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            if not (0 <= args.warmup <= 100 and 1 <= args.reps <= 1000 and 0 < args.timeout <= 300):
                parser.error("invalid benchmark limits")
            result = verify_kernel_submission(
                get_kernel_task(args.task),
                args.repo_root,
                warmup=args.warmup,
                reps=args.reps,
                timeout=args.timeout,
            )
            sys.stdout.write(_json(result.model_dump()) + "\n")
            return int(result.verdict != "pass")
        if args.command == "list":
            text = _json(
                [
                    t.model_dump(include={"task_id", "split", "title", "hardware", "required_tags"})
                    for t in _TASKS
                ]
            )
        elif args.command == "lock":
            text = _json(build_kernel_pack_lock().model_dump())
        else:
            text = _json(
                build_kernel_problem_spec(
                    get_kernel_task(args.task), base_sha=args.base_sha
                ).model_dump()
            )
        if getattr(args, "out", None):
            _output(args.out, text + "\n")
        else:
            sys.stdout.write(text + "\n")
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
