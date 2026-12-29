"""Plan independent batches against one base. Re-plan after landing each batch.

Receipt directories use ID.json. Verification replays the recorded policy;
use a trusted plan source, since plans are not signed policy attestations.
"""

import argparse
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
from typing import Any, cast

if __package__:
    from . import metal_receipt as metal
else:
    import metal_receipt as metal

MAX_PLAN = 8 << 20
MAX_FILES = 10000
Record = dict[str, Any]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def git(
    repo: Path,
    *args: str,
    limit: int = metal.MAX_GIT_OUTPUT_BYTES,
    entries: int = MAX_FILES,
    timeout: float = 30,
    alternate: str = "",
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
    end = time.monotonic() + timeout
    data = bytearray()
    with (
        selectors.DefaultSelector() as sel,
        subprocess.Popen(
            cmd,
            cwd=repo,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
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
            code = proc.wait(timeout=max(0, end - time.monotonic()))
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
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
                    type(s) is str and 0 < len(s.strip()) <= 4096 and "\0" not in s for s in group
                ),
                "invalid policy list",
            )
            group.sort()
        require(
            type(self.base) is str
            and type(self.require_disjoint_files) is bool
            and (
                self.receipts_dir is None
                or (type(self.receipts_dir) is str and bool(self.receipts_dir.strip()))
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
    for name, head in heads.items():
        ancestor = oid(sim.run("merge-base", "--all", base, head))
        raw = sim.run("diff", "--no-renames", "--name-only", "-z", ancestor + ".." + head, "--")
        budget -= len(raw)
        require(budget >= 0 and (not raw or raw.endswith(b"\0")), "invalid or excessive path data")
        paths = set(raw.decode().split("\0")[:-1])
        files[name] = paths
        hits = sorted(path for path in paths if any(fnmatchcase(path, g) for g in p.freeze_glob))
        status = receipt_status(p, name, head)
        merged = sim.merge(base, head)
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
    pairs: list[Record] = []
    incompatible: set[tuple[str, str]] = set()
    for a, b in combinations(heads, 2):
        overlap = sorted(files[a] & files[b])
        conflict = sim.merge(heads[a], heads[b]) is None
        pairs.append(dict(left=a, right=b, overlap=overlap, conflict=conflict))
        if conflict or (overlap and p.require_disjoint_files):
            incompatible.add((a, b))
    batches: list[list[str]] = []
    tips: list[str] = []
    cumulative: list[Record] = []
    for name, first in ready.items():
        for i, batch in enumerate(batches):
            if len(batch) >= p.max_batch_size or any((k, name) in incompatible for k in batch):
                continue
            tip = sim.merge(tips[i], heads[name])
            if tip is None:
                cumulative.append(dict(prefix=batch.copy(), candidate=name))
                continue
            tips[i] = tip
            batch.append(name)
            break
        else:
            batches.append([name])
            tips.append(first)
    require(
        base == sim.resolve(p.base) and all(sim.resolve(refs[n]) == h for n, h in heads.items()),
        "refs moved",
    )
    return dict(
        schema="swarm-merge-plan/v1",
        policy=asdict(p),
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for mode in ("plan", "analyze", "verify-plan"):
        sub = subs.add_parser(mode, allow_abbrev=False)
        sub.add_argument("--repo-dir", "--repo", type=Path, default=Path.cwd())
        sub.add_argument("--json", action="store_true")
        if mode == "verify-plan":
            sub.add_argument("--plan", type=Path, required=True)
            continue
        sub.add_argument("--base", required=True)
        for flag in ("candidate", "receipt", "freeze-glob", "allow-frozen-candidate"):
            sub.add_argument("--" + flag, action="append", default=[])
        sub.add_argument("--receipts-dir")
        sub.add_argument("--max-batch-size", type=int, default=6)
        sub.add_argument(
            "--require-disjoint-files", action=argparse.BooleanOptionalAction, default=True
        )
        if mode == "plan":
            sub.add_argument("--out", type=Path)
            for flag in ("held", "conflicts"):
                sub.add_argument("--fail-on-" + flag, action="store_true")
    args = parser.parse_args(argv)
    out: Path | None = getattr(args, "out", None)
    stale = False
    try:
        if out:
            metal.refuse_symlinks(out)
            target = out.resolve()
            root = args.repo_dir.resolve()
            require(".git" not in target.parts, "protected output")
            if target.is_relative_to(root):
                tracked = git(
                    root,
                    "--literal-pathspecs",
                    "ls-files",
                    "-z",
                    "--",
                    str(target.relative_to(root)),
                )[1]
                require(not tracked, "refusing tracked output")
            if out.exists():
                require(stat.S_ISREG(out.lstat().st_mode), "not regular")
                stale = True
        recorded: Record | None = None
        if args.command == "verify-plan":
            raw = metal.read_regular_file(args.plan, max_bytes=MAX_PLAN)
            recorded = cast(Record, metal.loads_strict_json(raw.decode(), max_bytes=MAX_PLAN))
            policy = Policy(**recorded["policy"])
        else:
            policy = Policy(**{key: vars(args)[key] for key in Policy.__annotations__})
        with tempfile.TemporaryDirectory() as tmp:
            report = plan(Simulation(args.repo_dir, Path(tmp)), policy)
        data = encode(report)
        if recorded is not None:
            require(data == encode(recorded), "stale or inconsistent plan")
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
                publish(out, data)
                stale = False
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
        if stale and out:
            try:
                metal.refuse_symlinks(out)
                out.unlink(missing_ok=True)
            except (OSError, ValueError) as exc:
                print(f"could not remove stale plan: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
