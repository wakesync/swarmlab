"""Plan independent batches against one base. Re-plan after landing each batch.

Receipt directories use ID.json. Verification replays the recorded policy;
use a trusted plan source, since plans are not signed policy attestations.
"""

import argparse
import hashlib
import json
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
from itertools import combinations
from pathlib import Path
from types import ModuleType
from typing import Any, cast

_MISSING = object()


def load_metal() -> Any:
    path = Path(__file__).resolve().with_name("metal_receipt.py")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("invalid receipt module")
        source = f.read((4 << 20) + 1)
    if len(source) > 4 << 20:
        raise ValueError("oversized receipt module")
    module = ModuleType(__name__ + "._metal_receipt")
    module.__file__ = str(path)
    name = module.__name__
    previous = sys.modules.get(name, _MISSING)
    sys.modules[name] = module  # dataclasses resolves annotations here
    try:
        exec(compile(source, str(path), "exec"), vars(module))
    except BaseException:
        if previous is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = cast(Any, previous)
        raise
    return module


metal = load_metal()
MAX_PLAN = 8 << 20
MAX_FILES = 10000
# Popen.returncode for a lost status. No real exit code or signal has this value.
LOST_STATUS = sys.maxsize
Record = dict[str, Any]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def wait_status(proc: subprocess.Popen[bytes], timeout: float) -> int | None:
    """Like Popen.wait, but return None for a lost status, which Popen reports as 0.

    A lost status is recorded as LOST_STATUS. While returncode is None, Popen's own
    cleanup would wait again for a PID that may already belong to another process.
    """
    if proc.returncode is not None:
        return None if proc.returncode == LOST_STATUS else proc.returncode
    end = time.monotonic() + timeout
    delay = 0.0005
    while True:
        try:
            pid, status = os.waitpid(proc.pid, os.WNOHANG)
        except ChildProcessError:
            proc.returncode = LOST_STATUS
            return None
        if pid:
            # Already reaped: an interrupt during conversion must not leave returncode None.
            proc.returncode = LOST_STATUS
            proc.returncode = os.waitstatus_to_exitcode(status)
            return proc.returncode
        left = end - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        delay = min(delay * 2, left, 0.05)
        time.sleep(delay)


def git(
    repo: Path,
    *args: str,
    limit: int = metal.MAX_GIT_OUTPUT_BYTES,
    entries: int = MAX_FILES,
    timeout: float = 30,
    alternate: str = "",
    input_file: Any = subprocess.DEVNULL,
    conflict: bool = False,
) -> tuple[int, bytes]:
    env = dict(
        PATH=os.defpath,
        LC_ALL="C",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_ATTR_NOSYSTEM="1",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_LAZY_FETCH="1",
    )
    if alternate:
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = alternate
        env["GIT_OBJECT_DIRECTORY"] = str(repo.resolve() / "objects")
    for role in ("AUTHOR", "COMMITTER"):
        env.update(
            {
                f"GIT_{role}_NAME": "train",
                f"GIT_{role}_EMAIL": "train@localhost",
                f"GIT_{role}_DATE": "@1000000000 +0000",
            }
        )
    cmd = [
        "git",
        "-c",
        "protocol.allow=never",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        *args,
    ]
    # Refuse early if statuses are sure to be unreliable. wait_status catches later changes.
    require(
        signal.getsignal(signal.SIGCHLD) is signal.SIG_DFL,
        "SIGCHLD must be SIG_DFL to reliably collect git exit status",
    )
    end = time.monotonic() + timeout
    data = bytearray()
    with (
        selectors.DefaultSelector() as sel,
        subprocess.Popen(
            cmd,
            cwd=repo,
            env=env,
            start_new_session=True,
            stdin=input_file,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc,
    ):
        try:
            assert proc.stdout and proc.stderr
            for pipe in (proc.stdout, proc.stderr):
                os.set_blocking(pipe.fileno(), False)
                sel.register(pipe, selectors.EVENT_READ)
            while sel.get_map():
                left = end - time.monotonic()
                if left <= 0 or not (events := sel.select(left)):
                    raise TimeoutError("git timeout")
                for key, _ in events:
                    try:
                        chunk = os.read(key.fd, min(limit + 1, 65536))
                    except (BlockingIOError, InterruptedError):
                        continue
                    except OSError as exc:
                        raise ValueError("git read failed") from exc
                    if not chunk:
                        sel.unregister(key.fd)
                        continue
                    limit -= len(chunk)
                    entries -= chunk.count(b"\0")
                    require(limit >= 0 and entries >= 0, "git output limit exceeded")
                    require(key.fd == proc.stdout.fileno(), "git diagnostic: " + repr(chunk[:256]))
                    data.extend(chunk)
            code = wait_status(proc, max(0, end - time.monotonic()))
        except BaseException:
            if proc.returncode is None:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
    # Checked after the block above: a reaped PID may be reused and must not be signaled.
    if code is None:
        raise ValueError(f"git {args[0]} exit status was lost")
    require(code == 0 or (conflict and code == 1), f"git {args[0]} exited {code}")
    return code, bytes(data)


def oid(raw: bytes) -> str:
    require(bool(re.fullmatch(rb"[a-f0-9]{40}\n?", raw)), "expected unique SHA")
    return raw.decode().strip()


def mapping(items: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        name, _, value = item.partition("=")
        require(
            bool(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name))
            and name not in result
            and bool(value.strip()),
            "invalid or duplicate assignment",
        )
        result[name] = value
    return dict(sorted(result.items()))


def normalize(pattern: str) -> str:
    pattern = pattern.removeprefix("./")
    if pattern.endswith("/"):
        pattern += "**"
    require(
        pattern == pattern.strip()
        and len(pattern) <= 4096
        and "\\" not in pattern
        and not {"", ".", ".."}.intersection(pattern.split("/")),
        "invalid freeze glob",
    )
    return pattern


def matches(path: str, pattern: str) -> bool:
    # Reachable path offsets after consuming each pattern segment (also on 3.12).
    parts = path.split("/")
    offsets: set[int] = {0}
    for token in pattern.split("/"):
        if not offsets:
            return False
        if token == "**":
            offsets = set(range(min(offsets), len(parts) + 1))
        else:
            offsets = {i + 1 for i in offsets if i < len(parts) and fnmatchcase(parts[i], token)}
    return len(parts) in offsets


@dataclass
class Policy:
    base: str
    candidate: list[str]
    freeze_glob: list[str]
    allow_frozen_candidate: list[str]
    max_batch_size: int
    require_disjoint_files: bool
    receipts_dir: str | None
    receipt: list[str]

    def validate(self) -> None:
        for group in (self.candidate, self.freeze_glob, self.allow_frozen_candidate, self.receipt):
            require(
                type(group) is list
                and len(group) <= 128
                and all(
                    type(s) is str and 0 < len(s) <= 4096 and s == s.strip() and "\0" not in s
                    for s in group
                ),
                "invalid policy list",
            )
        self.candidate = sorted(self.candidate)
        self.receipt = sorted(self.receipt)
        self.allow_frozen_candidate = sorted(self.allow_frozen_candidate)
        self.freeze_glob = sorted(map(normalize, self.freeze_glob))
        require(
            type(self.base) is str
            and type(self.require_disjoint_files) is bool
            and (
                self.receipts_dir is None
                or (
                    type(self.receipts_dir) is str
                    and bool(self.receipts_dir.strip())
                    and len(self.receipts_dir) <= 4096
                    and "\0" not in self.receipts_dir
                )
            ),
            "invalid policy",
        )
        require(
            type(self.max_batch_size) is int
            and 1 <= self.max_batch_size <= 32
            and 1 <= len(self.candidate) <= 32,
            "invalid batch or candidate count",
        )
        refs = mapping(self.candidate)
        require(
            len(set(refs.values())) == len(refs)
            and set(self.allow_frozen_candidate) <= refs.keys()
            and mapping(self.receipt).keys() <= refs.keys(),
            "duplicate ref or unknown ID",
        )
        for ref in [self.base, *refs.values()]:
            require(
                bool(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./+-]{0,255}", ref)) and ".." not in ref,
                "unsafe ref",
            )


def receipt_status(policy: Policy, name: str, head: str) -> str:
    paths = mapping(policy.receipt)
    if name in paths:
        path = Path(paths[name])
    elif policy.receipts_dir:
        path = Path(policy.receipts_dir) / f"{name}.json"
    else:
        return "missing" if paths else "not_requested"
    try:
        metal.verify_receipt_file(path, expected_sha=head)
    except metal.MetalReceiptError as exc:
        return exc.reason
    return "verified"


class Simulation:
    """Bare scratch repository: no target config, drivers, index, refs or object writes."""

    def __init__(self, repo: Path, tmp: Path):
        self.tmp = tmp

        def query(*args: str) -> str:
            return git(repo, "rev-parse", *args)[1].decode().removesuffix("\n")

        require(query("--show-toplevel") == str(repo.resolve()), "expected repository root")
        require(query("--is-shallow-repository") == "false", "shallow repo")
        self.objects = query("--path-format=absolute", "--git-path", "objects")
        require(not any(c in self.objects for c in ":\r\n"), "unsafe object path")
        git(tmp, "init", "--quiet", "--bare", "--template=", "--initial-branch=train")
        self.repo = repo

    def resolve(self, ref: str) -> str:
        return oid(
            git(self.repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")[1]
        )

    def run(self, *args: str) -> bytes:
        return git(self.tmp, *args, alternate=self.objects)[1]

    def check_attributes(self, tree: str, paths: set[str]) -> None:
        if not paths:
            return
        # Let Git read the committed attribute blobs and expand nested rules/macros.
        with tempfile.TemporaryFile() as stream:
            for path in sorted(paths):
                stream.write(path.encode() + b"\0")
            stream.seek(0)
            raw = git(
                self.tmp,
                "check-attr",
                "--source=" + tree,
                "--stdin",
                "-z",
                "merge",
                alternate=self.objects,
                input_file=stream,
                entries=3 * MAX_FILES,
            )[1]
        fields = raw.split(b"\0")
        require(
            len(fields) == 3 * len(paths) + 1 and all(v == b"unspecified" for v in fields[2::3]),
            "unsupported .gitattributes merge rule",
        )

    def merge(self, a: str, b: str) -> str | None:
        code, raw = git(
            self.tmp,
            "merge-tree",
            "--write-tree",
            "--no-messages",
            a,
            b,
            alternate=self.objects,
            conflict=True,
        )
        tree = oid(raw.split(b"\n", 1)[0])
        if code:
            return None
        return oid(self.run("commit-tree", tree, "-p", a, "-p", b, "-m", "train")) if a != b else a


def plan(sim: Simulation, p: Policy) -> Record:
    p.validate()
    base = sim.resolve(p.base)
    refs = mapping(p.candidate)
    heads = {k: sim.resolve(v) for k, v in refs.items()}
    files: dict[str, set[str]] = {}
    candidates: dict[str, Record] = {}
    frozen: dict[str, Record] = {}
    unverified: dict[str, str] = {}
    blocked: list[str] = []
    ready: dict[str, str] = {}
    budget = metal.MAX_GIT_OUTPUT_BYTES
    merged_heads: dict[str, str | None] = {}

    def changed(left: str, right: str) -> set[str]:
        nonlocal budget
        raw = sim.run("diff", "--no-renames", "--name-only", "-z", left + ".." + right, "--")
        budget -= len(raw)
        require(budget >= 0 and (not raw or raw.endswith(b"\0")), "invalid or excessive path data")
        return set(raw.decode().split("\0")[:-1])

    def frozen_paths(paths: set[str]) -> list[str]:
        return sorted(path for path in paths if any(matches(path, g) for g in p.freeze_glob))

    for name, head in heads.items():
        ancestor = oid(sim.run("merge-base", "--all", base, head))
        paths = changed(ancestor, head)
        merged = merged_heads[name] = sim.merge(base, head)
        if merged:
            paths.update(changed(base, merged))
        files[name] = paths
        hits = frozen_paths(paths)
        status = receipt_status(p, name, head)
        candidates[name] = dict(
            ref=refs[name],
            head_sha=head,
            merge_base_sha=ancestor,
            touched_files=sorted(paths),
            frozen_hits=hits,
            receipt=status,
            base_conflict=merged is None,
        )
        if hits and name not in p.allow_frozen_candidate:
            frozen[name] = dict(reason="frozen", paths=hits)
        elif status not in ("verified", "not_requested"):
            unverified[name] = status
        elif merged is None:
            blocked.append(name)
        else:
            ready[name] = merged
    touched = set[str]().union(*files.values())
    for tree in {base, *heads.values(), *ready.values()}:
        sim.check_attributes(tree, touched)
    pairs: list[Record] = []
    incompatible: set[tuple[str, str]] = set()
    for a, b in combinations(heads, 2):
        overlap = sorted(files[a] & files[b])
        left = merged_heads[a]
        conflict = left is None or merged_heads[b] is None or sim.merge(left, heads[b]) is None
        pairs.append(dict(left=a, right=b, overlap=overlap, conflict=conflict))
        if conflict or (overlap and p.require_disjoint_files):
            incompatible.add((a, b))
    batches: list[list[str]] = []
    tips: list[str] = []
    allowed_tips: list[str] = []
    batch_paths: list[set[str]] = []
    cumulative: list[Record] = []
    for name, first in ready.items():
        for i, batch in enumerate(batches):
            if len(batch) >= p.max_batch_size or any((k, name) in incompatible for k in batch):
                continue
            before = batch_paths[i] | files[name]
            sim.check_attributes(tips[i], before)
            tip = sim.merge(tips[i], heads[name])
            if tip is None:
                cumulative.append(dict(prefix=batch.copy(), candidate=name))
                continue
            delta = changed(tips[i], tip)
            total = changed(base, tip)
            affected = delta | (total - batch_paths[i]) | files[name]
            sim.check_attributes(tip, batch_paths[i] | affected)
            if (p.require_disjoint_files and batch_paths[i] & affected) or (
                name not in p.allow_frozen_candidate and frozen_paths(affected)
            ):
                continue
            sim.check_attributes(tips[i], affected - before)
            if extra := affected - touched:
                for tree in [base, heads[name]]:
                    sim.check_attributes(tree, extra)
            # A later allowlisted rename must not carry earlier edits into frozen files.
            # Compare against a parallel tip containing only allowlisted changes.
            if p.freeze_glob and name in p.allow_frozen_candidate:
                allowed = sim.merge(allowed_tips[i], heads[name])
                if allowed is None or frozen_paths(changed(allowed, tip)):
                    continue
                allowed_tips[i] = allowed
            batch_paths[i].update(total | affected)
            tips[i] = tip
            batch.append(name)
            break
        else:
            batches.append([name])
            tips.append(first)
            allowed_tips.append(first if name in p.allow_frozen_candidate else base)
            batch_paths.append(files[name].copy())
    require(
        base == sim.resolve(p.base) and all(sim.resolve(refs[n]) == h for n, h in heads.items()),
        "refs moved",
    )
    return dict(
        schema="swarm-merge-plan/v1",
        policy=asdict(p),
        policy_digest=hashlib.sha256(encode(asdict(p))).hexdigest(),
        base_sha=base,
        candidates=candidates,
        pairwise=pairs,
        cumulative_conflicts=cumulative,
        held_frozen=frozen,
        held_unverified=unverified,
        held_conflicts=blocked,
        batches=batches,
    )


def encode(obj: object) -> bytes:
    data = (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()
    require(len(data) <= MAX_PLAN, "oversized plan")
    return data


def publish(path: Path, data: bytes) -> None:
    metal.refuse_symlinks(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "plan"
        with os.fdopen(
            os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600), "wb"
        ) as f:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), 0o644)
            os.fsync(f.fileno())
        metal.refuse_symlinks(path)
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def common_dir(repo: Path) -> Path:
    def query(flag: str) -> Path:
        return Path(
            git(repo, "rev-parse", "--path-format=absolute", flag)[1].decode().removesuffix("\n")
        )

    require(query("--show-toplevel") == repo.resolve(), "expected repository root")
    common = query("--git-common-dir").resolve(strict=True)
    require(common.is_dir(), "invalid git common directory")
    return common


def read_plan(path: Path) -> Record:
    raw = metal.read_regular_file(path, max_bytes=MAX_PLAN)
    recorded = cast(Record, metal.loads_strict_json(raw.decode(), max_bytes=MAX_PLAN))
    require(
        type(recorded) is dict
        and recorded.get("schema") == "swarm-merge-plan/v1"
        and isinstance(recorded.get("policy"), dict)
        and isinstance(recorded.get("candidates"), dict)
        and isinstance(recorded.get("batches"), list),
        "not a merge plan",
    )
    return recorded


def check_output(out: Path, common: Path) -> tuple[int, ...] | None:
    metal.refuse_symlinks(out)
    target = out.resolve()
    require(".git" not in target.parts and not target.is_relative_to(common), "protected output")
    # Include outer worktrees even when a nested repository masks them.
    for parent in target.parents:
        if not parent.exists():
            continue
        if (parent / "HEAD").exists() and (parent / "objects").is_dir():
            raise ValueError("protected Git directory")
        if os.path.lexists(parent / ".git"):
            require(not target.is_relative_to(common_dir(parent)), "protected output")
            tracked = git(
                parent,
                "--literal-pathspecs",
                "ls-files",
                "-z",
                "--",
                str(target.relative_to(parent)),
            )[1]
            require(not tracked, "refusing tracked output")
    if not out.exists():
        return None
    info = out.lstat()
    require(stat.S_ISREG(info.st_mode), "not regular")
    read_plan(out)
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def enforce(args: argparse.Namespace, policy: Policy, digest: str) -> None:
    if args.policy_digest is not None:
        require(args.policy_digest == digest, "policy digest mismatch")
    expected = asdict(policy)
    for key in expected:
        if (value := getattr(args, key, None)) is not None:
            expected[key] = value
    if args.freeze_glob is not None and args.allow_frozen_candidate is None:
        expected["allow_frozen_candidate"] = []
    if args.receipts_dir is not None and args.receipt is None:
        expected["receipt"] = []
    if args.receipt is not None and args.receipts_dir is None:
        expected["receipts_dir"] = None
    pinned = Policy(**expected)
    pinned.validate()
    require(pinned == policy, "policy mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for mode in ("plan", "analyze", "verify-plan"):
        sub = subs.add_parser(mode, allow_abbrev=False)
        sub.add_argument("--repo-dir", "--repo", type=Path, default=Path.cwd())
        sub.add_argument("--json", action="store_true")
        verifying = mode == "verify-plan"
        if verifying:
            sub.add_argument("--plan", type=Path, required=True)
            sub.add_argument("--policy-digest")
        sub.add_argument("--base", required=not verifying)
        for flag in ("candidate", "receipt", "freeze-glob", "allow-frozen-candidate"):
            sub.add_argument("--" + flag, action="append", default=None if verifying else [])
        sub.add_argument("--receipts-dir")
        sub.add_argument("--max-batch-size", type=int, default=None if verifying else 6)
        group = sub.add_mutually_exclusive_group()
        group.add_argument(
            "--require-disjoint-files", action="store_true", default=None if verifying else True
        )
        group.add_argument(
            "--allow-overlapping-files",
            "--no-require-disjoint-files",
            dest="require_disjoint_files",
            action="store_false",
            default=argparse.SUPPRESS,
        )
        if mode == "plan":
            sub.add_argument("--out", type=Path)
            for flag in ("held", "conflicts"):
                sub.add_argument("--fail-on-" + flag, action="store_true")
    args = parser.parse_args(argv)
    out: Path | None = getattr(args, "out", None)
    stale = None
    common: Path | None = None
    try:
        common = common_dir(args.repo_dir)
        if out:
            stale = check_output(out, common)
        snapshot = None
        if args.command == "verify-plan":
            recorded = read_plan(args.plan)
            snapshot = encode(recorded)
            policy = Policy(**recorded["policy"])
        else:
            policy = Policy(**{key: vars(args)[key] for key in Policy.__annotations__})
        with tempfile.TemporaryDirectory() as tmp:
            report = plan(Simulation(args.repo_dir, Path(tmp)), policy)
        data = encode(report)
        if snapshot is not None:
            enforce(args, policy, report["policy_digest"])
            require(data == snapshot, "stale or inconsistent plan")
        if args.json or args.command == "plan":
            print(data.decode(), end="")
        else:
            for key, value in report.items():
                print(key, json.dumps(value, sort_keys=True))
        if args.command == "plan":
            if args.fail_on_held and any(
                report["held_" + k] for k in ("frozen", "unverified", "conflicts")
            ):
                return 1
            if args.fail_on_conflicts and (
                report["held_conflicts"]
                or report["cumulative_conflicts"]
                or any(row["conflict"] for row in report["pairwise"])
                or any(row["base_conflict"] for row in report["candidates"].values())
            ):
                return 1
            if out:
                require(check_output(out, common) == stale, "output changed")
                publish(out, data)
                stale = None
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if stale and out and common:
            try:
                if check_output(out, common) == stale:
                    out.unlink(missing_ok=True)
            except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as exc:
                print(f"could not remove stale plan: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
