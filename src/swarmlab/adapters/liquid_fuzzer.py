"""Replay first-party regression tests inside the Witness sandbox.

The outer sandbox enforces patch scope and read-only sources. AST screening
is not isolation, and a reproducible assertion still needs semantic review.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec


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
            if not re.fullmatch(r"tests/fuzz_generated(?:/[\w-]+)*/\*\*", path):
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

    def __post_init__(self) -> None:
        _number(self.verified_unique_bugs, 0)
        for group in (self.flaky_failures, self.anti_vacuity_flags):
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


_BANNED = {
    "monkeypatch",
    "mock",
    "_exit",
    "exit",
    "subprocess",
    "socket",
    "urllib",
    "ctypes",
    "exec",
    "eval",
    "compile",
    "__import__",
    "importlib",
    "fail",
    "xfail",
    "skip",
    "skipif",
    "pytest_plugins",
}


def _safe(path: Path) -> None:
    if any(p.is_symlink() for p in (path, *path.parents)) or ".." in path.parts:
        raise ValueError("symlink or traversal")


def inspect_fuzz_files(
    files: tuple[Path, ...], target_packages: tuple[str, ...]
) -> tuple[str, ...]:
    flags: set[str] = set()
    for file in files:
        try:
            _safe(file)
            if not file.is_file() or file.stat().st_size > 256 * 1024:
                flags.add("oversized or invalid file")
                continue
            tree = ast.parse(file.read_bytes().decode("utf-8"))
        except (OSError, SyntaxError, ValueError, RecursionError):
            flags.add("symlink or invalid Python source")
            continue
        modules: set[str] = set()
        bindings: dict[str, str] = {}
        loaded: set[str] = set()
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name)
                    bindings[alias.name] = alias.asname or alias.name.partition(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules.add(node.module)
                for alias in node.names:
                    imported = f"{node.module}.{alias.name}"
                    modules.add(imported)
                    bindings[imported] = alias.asname or alias.name
            elif isinstance(node, ast.Name):
                names.add(node.id)
                if isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif (
                isinstance(node, ast.Assert)
                and isinstance(node.test, ast.Constant)
                and not node.test.value
            ):
                flags.add("constant false assertion")
            elif isinstance(node, ast.Raise):
                flags.add("explicit raise")
        for module in modules:
            names.update(module.split("."))
            if module.startswith("http.client"):
                flags.add("http.client")
        flags.update(names & _BANNED)
        targets = {
            name
            for module, name in bindings.items()
            if any((module + ".").startswith(_module(pkg) + ".") for pkg in target_packages)
        }
        if not targets:
            flags.add("missing target import")
        elif not targets.intersection(loaded):
            flags.add("unused target import")
    return tuple(sorted(flags))


def _discover(root: Path, directory: Path) -> list[Path]:
    _safe(directory)
    if not directory.resolve(strict=True).is_relative_to(root):
        raise ValueError("outside repository")
    files: list[Path] = []
    for entry in sorted(directory.iterdir()):
        _safe(entry)
        if entry.is_dir():
            files.extend(_discover(root, entry))
        elif entry.is_file() and re.fullmatch(r"test_\w+\.py", entry.name):
            files.append(entry)
        else:
            raise ValueError("unexpected generated file")
    return files


def _failures(
    report: Path, root: Path, files: tuple[Path, ...], target: FuzzTargetSpec
) -> dict[tuple[str, str], BugReproReceipt]:
    xml = ET.parse(report)
    if xml.find(".//error") is not None or xml.find(".//testcase") is None:
        raise ValueError("collection or setup error")
    found: dict[tuple[str, str], BugReproReceipt] = {}
    for case in xml.iter("testcase"):
        failure = case.find("failure")
        if failure is None:
            continue
        trace = (failure.text or "").replace(str(root) + "/", "")
        frames = re.findall(r"^([^\n:]+\.py):(\d+): (.+)$", trace, re.M)
        if not frames:
            continue
        path, line, _ = frames[-1]
        raw = failure.get("message") or ""
        kind = raw.partition(":")[0].split(".")[-1]
        if raw.startswith("assert ") or "\nassert " in raw:
            kind = "AssertionError"
        if (
            kind in {"ImportError", "SyntaxError", "ModuleNotFoundError", "FixtureLookupError"}
            or not kind.isidentifier()
        ):
            continue
        test = next((p for p, _, _ in frames if root / p in files), None)
        if not test:
            continue
        node = test + "::" + case.get("name", "")
        message = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", " ".join(raw.split())) or kind
        frame = None
        module = _module(path[:-3])
        if any((module + ".").startswith(_module(pkg) + ".") for pkg in target.target_packages):
            frame = f"{path}:{line}"
            category = "crash"
            signature = f"{kind}:{frame}"
        elif kind == "AssertionError" and path == test:
            category = "invariant_violation"
            prefix = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", message)[:120]
            signature = f"{test}:{kind}:{prefix}"
        else:
            continue
        found[signature, node] = BugReproReceipt(
            hashlib.sha256(signature.encode()).hexdigest(),
            category,
            signature,
            node,
            frame,
            target.repro_replays,
            target.base_seed,
            message[:300],
        )
    return found


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _publish(directory: Path, receipt: BugReproReceipt) -> None:
    dest = directory / f"{receipt.repro_id}.json"
    _safe(dest)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(_json(asdict(receipt)))
            stream.flush()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)


def verify_fuzz_submission(
    repo_root: Path, target: FuzzTargetSpec, *, write_receipts_dir: Path | None = None
) -> FuzzVerifyResult:
    try:
        _safe(repo_root)
        root = repo_root.resolve(strict=True)
        discovered: set[Path] = set()
        for pattern in target.allowed_paths:
            discovered.update(_discover(root, root / pattern[:-3]))
        files = tuple(sorted(discovered))
        flags = inspect_fuzz_files(files, target.target_packages)
        if flags or not files:
            return FuzzVerifyResult("fail", anti_vacuity_flags=flags or ("no tests",))
        runs: list[dict[tuple[str, str], BugReproReceipt]] = []
        for i in range(target.repro_replays):
            seed = target.base_seed + i
            with tempfile.TemporaryDirectory() as tmp:
                report = Path(tmp) / "report.xml"
                result = subprocess.run(
                    [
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
                        "--tb=short",
                        f"--junitxml={report}",
                        *(str(p.relative_to(root)) for p in files),
                    ],
                    cwd=root,
                    timeout=target.per_replay_timeout_s,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={
                        "PATH": os.defpath,
                        "PYTHONPATH": str(root / "src"),
                        "PYTHONHASHSEED": str(seed % 2**32),
                        "SWARMLAB_FUZZ_SEED": str(seed),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    },
                )
                if result.returncode not in (0, 1) or report.is_symlink():
                    raise ValueError("pytest failed")
                runs.append(_failures(report, root, files, target))
        stable = set(runs[0]).intersection(*runs[1:])
        receipts = {sig: runs[0][sig, node] for sig, node in sorted(stable)}
        flaky = tuple(
            sorted({sig for run in runs for sig, node in run if (sig, node) not in stable})
        )
        if write_receipts_dir is not None:
            for receipt in receipts.values():
                _publish(write_receipts_dir, receipt)
        return FuzzVerifyResult(
            "pass" if receipts else "fail", len(receipts), tuple(receipts.values()), flaky
        )
    except (
        OSError,
        ValueError,
        ET.ParseError,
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
        target = get_liquid_fuzzer_preset(args.preset)
        if args.base_sha is not None:
            target = replace(target, base_sha=args.base_sha)
        data = _json(build_liquid_fuzzer_problem(target).model_dump(mode="json")) + "\n"
        if args.out:
            args.out.write_text(data, encoding="utf-8")
        else:
            sys.stdout.write(data)
        return 0
    try:
        target = replace(
            get_liquid_fuzzer_preset("swarmlab-core-fuzz"),
            target_packages=tuple(args.target_pkg),
            allowed_paths=tuple(f"{d}/**" for d in args.allowed_dir),
            repro_replays=args.replays,
            per_replay_timeout_s=args.timeout,
            base_seed=args.base_seed,
        )
        result = verify_fuzz_submission(
            args.repo_root, target, write_receipts_dir=args.receipts_dir
        )
    except ValueError:
        result = FuzzVerifyResult("fail", anti_vacuity_flags=("invalid target",))
    sys.stdout.write(_json(asdict(result)) + "\n")
    return int(result.verdict != "pass")


if __name__ == "__main__":
    sys.exit(main())
