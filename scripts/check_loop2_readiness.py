#!/usr/bin/env python3
"""Check whether the Loop 2 Gym is ready to collect training attempts. Fails closed.

    python3 -B scripts/check_loop2_readiness.py --oss-backends-config oss_backends.json \\
        --router-url http://127.0.0.1:18900 --router-events-dir router-state \\
        --witness-url http://127.0.0.1:18950 --json

Checks:

- ``packs.*``: Gym pack locks (scripts/spec_lock.py) and train/held-out separation
- ``oss_backends.*``: every configured backend is a known, declared open-weight model
- ``router.*``: the router mints ``swr-`` request IDs and logs verified GREEN provenance
- ``witness.*``: a jailed Firecracker Witness, or else a working local bubblewrap

HTTP goes only to literal loopback addresses, never through a proxy or redirect. The router
probe is an unauthenticated POST to a path that does not exist, so it cannot reach a model.
Provenance is therefore read from the router's own event log, not from a live completion.

A missing input is a NO_GO. The verdict is one of:

- ``GO``: every check is GREEN with a Firecracker Witness. Only this sets ``production_go``.
- ``DEV_ONLY``: every check is GREEN, but the Witness is local bubblewrap. Exits 1 unless
  ``--allow-dev-witness`` is given.
- ``OFFLINE_PASS``: ``--offline`` skipped the live router probes and the rest is GREEN.
- ``NO_GO``: at least one check failed.

Exit 0 means GO, OFFLINE_PASS or an allowed DEV_ONLY. Exit 1 means anything else.
"""

import argparse
import http.client
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from email.message import Message
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spec_lock import check_all_problem_locks
from swarmlab.harness._secret_guard import refuse_symlinks_in_path
from swarmlab.rlvr.distill import (
    DataRightsLane,
    classify_data_rights,
    read_rows,
    validate_splits,
)
from swarmlab.rsi.promotion_gate import load_strict_json_file

Row = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
KIND = "swarmlab.loop2_readiness.v1"
CPU = "cpu-perf-regression-v1"
OSS = "oss-ticket-pack-v1"
ALGO = "algo-opt-pack-v1"
REQUIRED_PACKS = (CPU, OSS, ALGO)
WORKER_TOKEN_ENV = "SWARMLAB_WORKER_TOKEN"
# The path scripts/witness_verify_pack.py runs.
BWRAP = Path("/usr/bin/bwrap")
PROBE_PATH = "/v1/loop2-readiness-probe"
TIMEOUT_S = 5.0
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_PACK_FILE_BYTES = 1024 * 1024
CLOCK_SKEW_S = 300
PROVENANCE_KEYS = ("served_model", "provider_model", "provider_model_verified", "rights_class")
_REQUEST_ID = re.compile(r"swr-[A-Za-z0-9_.:-]{1,240}")
# No separators and no leading dot, so a name is always one visible path component.
_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}")


@dataclass(frozen=True)
class Check:
    id: str
    status: str
    detail: str


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list[Check])
    not_requested: list[str] = field(default_factory=list[str])
    warnings: list[str] = field(default_factory=list[str])
    witness_mode: str | None = None
    offline: bool = False
    allow_dev_witness: bool = False

    def run(self, check_id: str, probe: Callable[[], str]) -> None:
        """Record GREEN only if ``probe`` returns. Any exception is a NO_GO."""
        try:
            status, detail = "GREEN", probe()
        except ValueError as exc:
            status, detail = "NO_GO", str(exc)
        except Exception as exc:
            status, detail = "NO_GO", f"{type(exc).__name__}: {exc}"
        line = "".join(c if c.isprintable() else " " for c in detail)
        self.checks.append(Check(check_id, status, line[:1000]))

    @property
    def failing(self) -> list[str]:
        return [check.id for check in self.checks if check.status != "GREEN"]

    @property
    def verdict(self) -> str:
        if not self.checks or self.failing:
            return "NO_GO"
        if self.offline:
            return "OFFLINE_PASS"
        if self.not_requested:
            return "NO_GO"
        return "GO" if self.witness_mode == "firecracker" else "DEV_ONLY"

    @property
    def production_go(self) -> bool:
        return self.verdict == "GO"

    @property
    def exit_code(self) -> int:
        passing = {"GO", "OFFLINE_PASS"} | ({"DEV_ONLY"} if self.allow_dev_witness else set[str]())
        return 0 if self.verdict in passing else 1

    def to_dict(self) -> Row:
        return dict(
            kind=KIND,
            verdict=self.verdict,
            production_go=self.production_go,
            mode="offline" if self.offline else "live",
            checks=[asdict(check) for check in self.checks],
            failing=self.failing,
            not_requested=self.not_requested,
            witness_mode=self.witness_mode,
            warnings=self.warnings,
        )

    def render(self) -> str:
        lines = [f"Loop 2 readiness: {self.verdict}"]
        if not self.production_go:
            lines.append("  Not a production GO")
        lines += [f"  [{c.status}] {c.id}: {c.detail}" for c in self.checks]
        lines += [f"  [NOT CHECKED] {check_id}" for check_id in self.not_requested]
        lines += [f"  WARNING: {warning}" for warning in self.warnings]
        if self.failing:
            lines.append("Failing: " + ", ".join(self.failing))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loopback HTTP
# ---------------------------------------------------------------------------


def loopback_endpoint(url: str) -> tuple[str, str, int | None]:
    """Return scheme, host and port, or refuse anything but a bare loopback origin.

    Only literal addresses are accepted, because a name such as ``localhost`` can resolve
    elsewhere. The raw text is checked first: ``urlsplit`` silently drops control characters.
    """
    if not url or any(not "!" <= c <= "~" for c in url) or any(c in url for c in "\\@?#%"):
        raise ValueError("unsafe URL: control, space, credential, query or escape characters")
    try:
        parsed = urlsplit(url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        raise ValueError("unsafe URL: malformed host or port") from None
    if parsed.scheme not in ("http", "https"):
        raise ValueError("unsafe URL: expected http or https")
    if host not in ("127.0.0.1", "::1"):
        raise ValueError("unsafe URL: only 127.0.0.1 and [::1] may be probed")
    if port == 0 or parsed.path not in ("", "/"):
        raise ValueError("unsafe URL: expected scheme://host:port with no path")
    return parsed.scheme, host, port


def _request(
    url: str, method: str, path: str, headers: dict[str, str]
) -> tuple[int, Message, bytes]:
    scheme, host, port = loopback_endpoint(url)
    kind = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = kind(host, port, timeout=TIMEOUT_S)
    try:
        conn.request(method, path, headers=headers)
        response = conn.getresponse()
        body = response.read(MAX_BODY_BYTES + 1)
        if len(body) > MAX_BODY_BYTES:
            raise ValueError(f"{path} reply is too large")
        return response.status, response.headers, body
    finally:
        conn.close()


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def _get_object(url: str, path: str, headers: dict[str, str]) -> Row:
    status, _, body = _request(url, "GET", path, headers)
    if status != 200:
        raise ValueError(f"GET {path} returned HTTP {status}")
    value: object = json.loads(body, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError(f"GET {path} did not return a JSON object")
    return cast(Row, value)


# ---------------------------------------------------------------------------
# Packs
# ---------------------------------------------------------------------------


def _read_source(path: Path) -> str:
    """Read a small regular file without following links or blocking on a FIFO."""
    refuse_symlinks_in_path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"not a regular file: {path}")
        data = stream.read(MAX_PACK_FILE_BYTES + 1)
    if len(data) > MAX_PACK_FILE_BYTES:
        raise ValueError(f"file is too large: {path}")
    return data.decode("utf-8")


def _refuse_unsafe_tree(problems: Path) -> None:
    """Refuse files that spec_lock, which hashes whole files, could block on or exhaust.

    Links inside the tree are left to spec_lock, which names the pack that holds them.
    """
    refuse_symlinks_in_path(problems)

    def fail(exc: OSError) -> None:
        raise exc

    for folder, _, files in os.walk(problems, onerror=fail):
        for name in files:
            path = Path(folder, name)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"not a regular file: {path}")
            if info.st_size > MAX_PACK_FILE_BYTES:
                raise ValueError(f"file is too large: {path}")


def _task_dir(base: Path, name: object) -> Path:
    """Join a task name from a pack file only once it is known to stay inside the pack."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"{base.name}: invalid task name {name!r}")
    path = base / name
    if path.resolve().parent != base.resolve():
        raise ValueError(f"{base.name}: task {name!r} escapes the pack")
    return path


def _pack_tasks(root: Path, pack: str) -> list[Row]:
    base = root / "problems" / pack
    if pack == OSS:
        tickets = sorted(load_strict_json_file(base / "bases.json")[0])
        folders = [_task_dir(base, name) for name in tickets]
        rows = [load_strict_json_file(folder / "ticket.json")[0] for folder in folders]
        if [row["ticket_id"] for row in rows] != tickets:
            raise ValueError(f"{pack}: ticket_id does not match its directory")
        return [{**row, "task_id": row["ticket_id"]} for row in rows]
    return cast(list[Row], load_strict_json_file(base / "manifest.json")[0]["tasks"])


def check_splits(root: Path, packs: Sequence[str]) -> str:
    """Run the corpus leakage rule over the task definitions themselves."""
    splits: dict[str, list[Row]] = {"train": [], "held_out": []}
    seen: set[str] = set()
    for pack in packs:
        found: set[str] = set()
        for task in _pack_tasks(root, pack):
            name, split = task["task_id"], task["split"]
            folder = _task_dir(root / "problems" / pack, name)
            problem = f"{pack}:{name}"
            if split not in splits or task["never_train"] is not (split == "held_out"):
                raise ValueError(f"{problem}: split and never_train disagree")
            if problem in seen:
                raise ValueError(f"{problem}: duplicate task")
            seen.add(problem)
            found.add(split)
            source = f"{name}.py.txt" if pack == OSS else "target.py"
            text = _read_source(folder / source)
            splits[split].append(
                dict(
                    problem_id=problem,
                    problem_family=task.get("problem_family", problem),
                    repo_id=problem,
                    root_attempt_id=problem,
                    harness_id=f"loop2-readiness-{split}",
                    # Equal task sources in both splits would be content leakage.
                    messages=[dict(role="user", content=text)],
                )
            )
        if found != set(splits):
            raise ValueError(f"{pack}: needs both train and held-out tasks")
    validate_splits(splits["train"], splits["held_out"], [])
    return f"{len(splits['train'])} train and {len(splits['held_out'])} held-out tasks are disjoint"


def check_packs(report: Report, root: Path) -> None:
    violations: list[str] = []
    failure: Exception | None = None
    try:
        _refuse_unsafe_tree(root / "problems")
        violations = check_all_problem_locks(root, require_pinned_packs=True)
    except Exception as exc:
        failure = exc

    def owned(violation: str, pack: str) -> bool:
        return violation.startswith((f"problems/{pack}:", f"problems/{pack}/"))

    def verify(problems: list[str], detail: str) -> str:
        if failure is not None:
            raise ValueError(f"cannot check locks: {type(failure).__name__}: {failure}")
        if problems:
            raise ValueError("; ".join(problems))
        return detail

    for pack in REQUIRED_PACKS:
        mine = [v for v in violations if owned(v, pack)]
        if not mine and not (root / "problems" / pack).is_dir():
            mine.append(f"problems/{pack}: missing pack")
        report.run(f"packs.lock.{pack}", lambda mine=mine: verify(mine, "matches lock.json"))
    rest = [v for v in violations if not any(owned(v, pack) for pack in REQUIRED_PACKS)]
    report.run("packs.lock.other", lambda: verify(rest, "no other lock violations"))
    report.run("packs.splits", lambda: check_splits(root, REQUIRED_PACKS))


# ---------------------------------------------------------------------------
# Open-weight backends
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pool:
    """Every configured backend, because the router also serves the disabled ones."""

    backends: dict[str, Row]
    enabled: frozenset[str]

    def model(self, name: str) -> object:
        return self.backends[name].get("upstream_model")


def _model_lane(name: str, model: object, rights: object) -> DataRightsLane:
    """Classify the best provenance this backend could ever produce.

    The router logs ``rights_class`` as declared in its config, so an undeclared backend can
    never yield a GREEN row. ``model`` carries the backend name, which must not look closed.
    """
    return classify_data_rights(
        dict(
            model=name,
            served_model=model,
            provider_model=model,
            rights_class=rights,
            provider_model_verified=True,
        )
    )


def load_backends(path: Path) -> dict[str, Row]:
    config, _, _ = load_strict_json_file(path.absolute())
    backends = config.get("backends")
    if not isinstance(backends, dict) or not backends:
        raise ValueError("no open-weight backends configured")
    for name, entry in cast(dict[str, object], backends).items():
        if not _NAME.fullmatch(name) or not isinstance(entry, dict):
            raise ValueError("invalid backend name or entry")
    tiers = config.get("tiers", {})
    if not isinstance(tiers, dict):
        raise ValueError("tiers must be an object")
    for tier, targets in cast(dict[str, object], tiers).items():
        # Mixed tiers may exist for other work. A tier named as open-weight may not be mixed.
        if tier.startswith("tier:oss") and (
            not isinstance(targets, list)
            or not all(
                isinstance(t, str) and t.startswith("oss:") and t[4:] in backends
                for t in cast(list[object], targets)
            )
        ):
            raise ValueError(f"open-weight tier {tier!r} has a target outside the OSS backends")
    return cast(dict[str, Row], backends)


def _enabled(name: str, entry: Row) -> bool:
    flag, inflight = entry.get("enabled", True), entry.get("inflight", 32)
    if type(flag) is not bool or type(inflight) is not int or not 0 <= inflight <= 1024:
        raise ValueError(f"{name}: invalid enabled or inflight")
    return flag and inflight > 0


def check_rights(backends: dict[str, Row]) -> str:
    """Audit every backend, because the router serves entries that say ``enabled: false``."""
    problems: list[str] = []
    for name, entry in backends.items():
        model = entry.get("upstream_model")
        lane = _model_lane(name, model, entry.get("rights_class"))
        if lane is DataRightsLane.RED:
            problems.append(f"{name}: closed or frontier name or model {model!r}")
        elif lane is not DataRightsLane.GREEN:
            known = _model_lane(name, model, "open_weight_oss") is DataRightsLane.GREEN
            reason = "rights_class is not open_weight_oss" if known else f"unknown model {model!r}"
            problems.append(f"{name}: {reason}")
    if problems:
        raise ValueError("; ".join(problems))
    return f"{len(backends)} backends are GREEN"


def check_backends(report: Report, path: Path | None) -> Pool | None:
    """Return the configured pool, or None if the config is unusable."""
    backends: dict[str, Row] = {}
    enabled: set[str] = set()

    def config() -> str:
        if path is None:
            raise ValueError("--oss-backends-config was not given")
        backends.update(load_backends(path))
        live = {name for name, entry in backends.items() if _enabled(name, entry)}
        if not live:
            raise ValueError("no enabled open-weight backend")
        enabled.update(live)
        return f"{len(live)} of {len(backends)} backends enabled"

    def rights() -> str:
        if not backends:
            raise ValueError("no backends to audit")
        return check_rights(backends)

    report.run("oss_backends.config", config)
    report.run("oss_backends.rights", rights)
    return Pool(backends, frozenset(enabled)) if enabled else None


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def check_live_request_id(url: str) -> str:
    status, headers, _ = _request(url, "POST", PROBE_PATH, {"Content-Length": "0"})
    ids = headers.get_all("X-Swarmlab-Request-Id") or []
    if status != 404:
        raise ValueError(f"expected HTTP 404 from the probe path, got {status}")
    if len(ids) != 1 or not _REQUEST_ID.fullmatch(ids[0]):
        raise ValueError("router reply has no swr- request ID; deploy the build that mints them")
    return "router mints swr- request IDs"


def check_live_pool(url: str, pool: Pool | None) -> str:
    """Require the running pool to be exactly the audited config, disabled entries included.

    ``/health`` does not report ``rights_class``, so rights come only from the config. A
    backend that is not in the config has none.
    """
    running: object = _get_object(url, "/health", {}).get("oss_backends")
    if pool is None:
        raise ValueError("no usable OSS backends config to compare with")
    if not isinstance(running, dict) or not running:
        raise ValueError("the running router has no OSS backends")
    models: dict[str, object] = {}
    for name, entry in cast(dict[str, object], running).items():
        if not isinstance(entry, dict):
            raise ValueError("malformed oss_backends in /health")
        models[name] = cast(Row, entry).get("upstream_model")
    shared = models.keys() & pool.backends.keys()
    rights = {name: pool.backends[name].get("rights_class") for name in shared}
    faults = {
        "not in the config": models.keys() - shared,
        "configured but not running": pool.backends.keys() - shared,
        "model differs from the config": {n for n in shared if models[n] != pool.model(n)},
        "not GREEN": {
            n for n in shared if _model_lane(n, models[n], rights[n]) is not DataRightsLane.GREEN
        },
    }
    problems = [f"{why}: {', '.join(sorted(names))}" for why, names in faults.items() if names]
    if problems:
        raise ValueError("running router: " + "; ".join(problems))
    return f"{len(models)} running OSS backends match the audited config"


def _event_gaps(event: Row, max_age_s: float, now: float) -> list[str]:
    gaps: list[str] = []
    request_id, ts = event.get("request_id"), event.get("ts")
    if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
        gaps.append("no swr- request_id")
    if type(ts) not in (int, float) or not math.isfinite(cast(float, ts)):
        gaps.append("no valid timestamp")
    elif not -CLOCK_SKEW_S <= now - cast(float, ts) <= max_age_s:
        gaps.append("too old, or dated in the future")
    return gaps


def check_event_request_id(events: list[Row], max_age_s: float, now: float) -> str:
    """Judge the newest event only. Lines from before a router upgrade stay in the log."""
    if not events:
        raise ValueError("router event log is empty")
    if gaps := _event_gaps(events[-1], max_age_s, now):
        raise ValueError(f"newest router event: {', '.join(gaps)}")
    return "newest router event has a swr- request_id"


def _concrete(value: object) -> bool:
    """The identifier rule in ``swarmlab.rlvr.distill``. A test keeps the two equal."""
    if not isinstance(value, str):
        return False
    text = value.strip().lower()
    return text not in ("", "unknown", "null", "none", "n/a") and not text.startswith("tier:")


def _flat(event: Row) -> Row:
    """Merge ``metadata`` as distill does, so nested fields cannot escape the audit."""
    meta: object = event.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("router event metadata is not an object")
    fields = cast(Row, meta)
    if any(key in event and event[key] != value for key, value in fields.items()):
        raise ValueError("router event has conflicting metadata")
    return {**fields, **event}


def _rights_gaps(event: Row) -> list[str]:
    gaps: list[str] = []
    if event.get("provider_model_verified") is not True:
        gaps.append("provider_model_verified is not true")
    lane = classify_data_rights(event)
    if lane is not DataRightsLane.GREEN:
        gaps.append(f"data rights are {lane.value}, not green")
    return gaps


def check_event_provenance(
    events: list[Row], pool: Pool | None, max_age_s: float, now: float
) -> str:
    """Audit every OSS event, then require fresh evidence from every enabled backend.

    Rights are judged on all events of any age, so a log with an old unverified success
    must be rotated. A failed upstream call proves nothing, and the router logs it without
    provenance. If it does carry any, or looks closed, it must be GREEN like the rest.
    """
    if pool is None:
        raise ValueError("no usable OSS backends config to audit against")
    problems: Counter[str] = Counter()
    newest: dict[str, Row] = {}
    for event in map(_flat, events):
        backend, status = event.get("backend"), event.get("http")
        if not isinstance(backend, str):
            problems["event names no backend"] += 1
            continue
        if type(status) is not int:
            problems[f"{backend}: http status is not an integer"] += 1
        if not backend.strip().lower().startswith("oss") and event.get("provider") != "oss":
            continue
        name = backend.removeprefix("oss-")
        if name == backend or name not in pool.backends:
            problems[f"{backend}: not in the OSS backends config"] += 1
        elif type(status) is int and status != 200:
            claimed = any(event.get(key) is not None for key in PROVENANCE_KEYS)
            if claimed or classify_data_rights(event) is DataRightsLane.RED:
                problems.update(f"{name}: {gap}" for gap in _rights_gaps(event))
        else:
            problems.update(f"{name}: {gap}" for gap in _rights_gaps(event))
            newest[name] = event
    for name, event in newest.items():
        gaps: list[str] = []
        if event.get("served_model") != pool.model(name):
            gaps.append("served_model differs from the config")
        if name in pool.enabled:
            gaps += _event_gaps(event, max_age_s, now)
            # distill refuses to attest a row from an event that names no usable attempt.
            owners = [event.get(key) for key in ("attempt_id", "episode_id")]
            owners = [owner for owner in owners if owner is not None]
            if not owners or not all(map(_concrete, owners)):
                gaps.append("no attempt_id or episode_id that distill accepts")
        problems.update(f"{name}: newest success: {gap}" for gap in gaps)
    for name in sorted(pool.enabled - newest.keys()):
        problems[
            f"{name}: no successful OSS event; make one call that sends X-Swarmlab-Attempt-Id"
        ] += 1
    if problems:
        raise ValueError(
            "; ".join(f"{text} ({n} events)" if n > 1 else text for text, n in problems.items())
        )
    return (
        f"verified GREEN provenance from every enabled backend: {', '.join(sorted(pool.enabled))}"
    )


def check_router(
    report: Report,
    url: str | None,
    events_dir: Path | None,
    pool: Pool | None,
    max_age_s: float,
) -> None:
    """Run all four router checks. Only ``report.offline`` lets a missing input skip any."""

    def missing(flag: str) -> str:
        raise ValueError(f"{flag} was not given; only --offline may skip this check")

    live = ["router.live_request_id", "router.live_pool"]
    logged = ["router.event_request_id", "router.event_provenance"]
    if url is not None:
        report.run(live[0], lambda: check_live_request_id(url))
        report.run(live[1], lambda: check_live_pool(url, pool))
    elif report.offline:
        report.not_requested += live
    else:
        for check_id in live:
            report.run(check_id, lambda: missing("--router-url"))
    if events_dir is None:
        if report.offline:
            report.not_requested += logged
        else:
            for check_id in logged:
                report.run(check_id, lambda: missing("--router-events-dir"))
        return

    # Read once, so both checks judge the same snapshot of a log that is still growing.
    rows: list[Row] = []
    failure: Exception | None = None
    try:
        path = events_dir.absolute() / "events.jsonl"
        refuse_symlinks_in_path(path)
        if not path.is_file():
            raise ValueError("events.jsonl is missing or not a regular file")
        # The reader that enrich-provenance uses, so a log it would refuse is a NO_GO here.
        rows = read_rows(path)
    except Exception as exc:
        failure = exc

    def events() -> list[Row]:
        if failure is not None:
            raise failure
        return rows

    now = time.time()
    report.run(logged[0], lambda: check_event_request_id(events(), max_age_s, now))
    report.run(logged[1], lambda: check_event_provenance(events(), pool, max_age_s, now))


# ---------------------------------------------------------------------------
# Witness
# ---------------------------------------------------------------------------


def check_firecracker(url: str) -> str:
    token = os.environ.get(WORKER_TOKEN_ENV, "")
    if token and not all("!" <= c <= "~" for c in token):
        raise ValueError(f"{WORKER_TOKEN_ENV} has invalid characters")
    health = _get_object(url, "/v1/health", {"X-Swarmlab-Worker-Token": token} if token else {})
    slots = health.get("verify_slots", 1)
    gaps = [
        reason
        for failed, reason in (
            (health.get("ok") is not True, "ok is not true"),
            (health.get("jailed_verify") is not True, "jailed_verify is not true"),
            (health.get("draining", False) is not False, "worker is draining"),
            (type(slots) is not int or slots < 1, "no verify slots"),
            (
                not isinstance(health.get("daemon_id"), str) or not health["daemon_id"],
                "no daemon_id",
            ),
        )
        if failed
    ]
    if gaps:
        raise ValueError("; ".join(gaps))
    return "Witness worker is healthy and reports jailed_verify=true"


def check_bwrap() -> str:
    """Start a sandbox. The binary alone proves little: many hosts forbid user namespaces."""
    if not BWRAP.is_file() or not os.access(BWRAP, os.X_OK):
        raise ValueError(f"{BWRAP} is missing or not executable; use --witness-url")
    flags = "--die-with-parent --new-session --unshare-all --cap-drop ALL --ro-bind /usr /usr"
    links = "--symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64"
    mounts = "--dev /dev --tmpfs /tmp --chdir /tmp"
    guest = ("/usr/bin/python3", "-IBS", "-c", "print('ready')")
    proc = subprocess.run(
        [str(BWRAP), *f"{flags} {links} {mounts}".split(), *guest],
        env={"PATH": "/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0 or proc.stdout != "ready\n":
        raise ValueError(f"bubblewrap cannot start a sandbox: {proc.stderr.strip()[:200]}")
    return "local bubblewrap works (development fallback, not production-ready)"


def check_witness(report: Report, url: str | None) -> None:
    if url is not None:
        report.run("witness.firecracker", lambda: check_firecracker(url))
        mode = "firecracker"
        warning = (
            "worker health does not test the receipt endpoint that "
            "witness_verify_pack.py --worker-url needs"
        )
    else:
        report.run("witness.bwrap", check_bwrap)
        mode = "bwrap-dev"
        warning = (
            "bubblewrap is a development fallback, not production-ready; "
            "its receipts carry security_acceptance=false"
        )
    if report.checks[-1].status == "GREEN":
        report.witness_mode = mode
        report.warnings.append(warning)


def _hours(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("expected a positive number")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--oss-backends-config", type=Path, help="router OSS backends JSON")
    parser.add_argument("--router-url", help="loopback router origin")
    parser.add_argument("--router-events-dir", type=Path, help="directory with events.jsonl")
    parser.add_argument("--router-events-max-age-hours", type=_hours, default=24.0)
    parser.add_argument(
        "--witness-url",
        help=f"loopback worker origin, token from {WORKER_TOKEN_ENV}; default: local bubblewrap",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip the live router probes; the best verdict is OFFLINE_PASS, never GO",
    )
    parser.add_argument(
        "--allow-dev-witness",
        action="store_true",
        help="exit 0 for DEV_ONLY, when bubblewrap is the only Witness; never a production GO",
    )
    parser.add_argument(
        "--json", action="store_true", help="JSON on stdout, with the checklist on stderr"
    )
    args = parser.parse_args(argv)
    if args.offline and args.router_url is not None:
        parser.error("--offline cannot be combined with --router-url")
    report = Report(offline=args.offline, allow_dev_witness=args.allow_dev_witness)
    check_packs(report, args.root.absolute())
    pool = check_backends(report, args.oss_backends_config)
    check_router(
        report,
        args.router_url,
        args.router_events_dir,
        pool,
        args.router_events_max_age_hours * 3600,
    )
    check_witness(report, args.witness_url)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    print(report.render(), file=sys.stderr if args.json else sys.stdout)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
