#!/usr/bin/env python3
"""Check whether the Loop 2 Gym is ready to collect training attempts. Fails closed.

    python3 -B scripts/check_loop2_readiness.py --oss-backends-config oss_backends.json \\
        --router-url http://127.0.0.1:18900 --router-events-dir router-state --json

Checks:

- ``packs.*``: Gym pack locks (scripts/spec_lock.py) and train/held-out separation
- ``oss_backends.*``: every configured backend is a known, declared open-weight model
- ``router.*``: the router mints ``swr-`` request IDs and logs verified GREEN provenance
- ``witness.*``: a jailed Firecracker Witness, or else a working local bubblewrap

HTTP goes only to literal loopback addresses, never through a proxy or redirect. The router
probe is an unauthenticated POST to a path that does not exist, so it cannot reach a model.
Provenance is therefore read from the router's own event log, not from a live completion.

Router checks run only when requested. Everything else always runs, and a missing input is
a NO-GO. Exit 0 means every requested check is GREEN, 1 means at least one is NO-GO.
"""

import argparse
import http.client
import json
import math
import os
import re
import subprocess
import sys
import time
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
REQUIRED_PACKS = (CPU, OSS)
# Checked only when the directory exists.
OPTIONAL_PACKS = ("algo-opt-pack-v1",)
WORKER_TOKEN_ENV = "SWARMLAB_WORKER_TOKEN"
# The path scripts/witness_verify_pack.py runs.
BWRAP = Path("/usr/bin/bwrap")
PROBE_PATH = "/v1/loop2-readiness-probe"
TIMEOUT_S = 5.0
MAX_BODY_BYTES = 4 * 1024 * 1024
CLOCK_SKEW_S = 300
_REQUEST_ID = re.compile(r"swr-[A-Za-z0-9_.:-]{1,240}")
_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")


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

    def run(self, check_id: str, probe: Callable[[], str]) -> None:
        """Record GREEN only if ``probe`` returns. Any exception is a NO-GO."""
        try:
            status, detail = "GREEN", probe()
        except ValueError as exc:
            status, detail = "NO-GO", str(exc)
        except Exception as exc:
            status, detail = "NO-GO", f"{type(exc).__name__}: {exc}"
        line = "".join(c if c.isprintable() else " " for c in detail)
        self.checks.append(Check(check_id, status, line[:1000]))

    @property
    def failing(self) -> list[str]:
        return [check.id for check in self.checks if check.status != "GREEN"]

    @property
    def go(self) -> bool:
        return bool(self.checks) and not self.failing

    def to_dict(self) -> Row:
        return dict(
            kind=KIND,
            verdict="GO" if self.go else "NO-GO",
            checks=[asdict(check) for check in self.checks],
            failing=self.failing,
            not_requested=self.not_requested,
            witness_mode=self.witness_mode,
            warnings=self.warnings,
        )

    def render(self) -> str:
        lines = [f"Loop 2 readiness: {'GO' if self.go else 'NO-GO'}"]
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


def _gym_packs(root: Path) -> list[str]:
    # is_symlink too: a dangling link must be checked and refused, not skipped.
    found = [root / "problems" / name for name in OPTIONAL_PACKS]
    return [*REQUIRED_PACKS, *(p.name for p in found if p.exists() or p.is_symlink())]


def _pack_tasks(root: Path, pack: str) -> list[Row]:
    base = root / "problems" / pack
    if pack == OSS:
        tickets = sorted(load_strict_json_file(base / "bases.json")[0])
        rows = [load_strict_json_file(base / name / "ticket.json")[0] for name in tickets]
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
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ValueError(f"{pack}: invalid task_id")
            problem = f"{pack}:{name}"
            if split not in splits or task["never_train"] is not (split == "held_out"):
                raise ValueError(f"{problem}: split and never_train disagree")
            if problem in seen:
                raise ValueError(f"{problem}: duplicate task")
            seen.add(problem)
            found.add(split)
            source = f"{name}.py.txt" if pack == OSS else "target.py"
            text = (root / "problems" / pack / name / source).read_text(encoding="utf8")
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
    packs = _gym_packs(root)
    violations: list[str] = []
    failure: Exception | None = None
    try:
        violations = check_all_problem_locks(root, require_pinned_packs=False)
    except Exception as exc:
        failure = exc

    def owned(violation: str, pack: str) -> bool:
        return violation.startswith((f"problems/{pack}:", f"problems/{pack}/"))

    def verify(problems: list[str], detail: str) -> str:
        if failure is not None:
            raise ValueError(f"spec_lock failed: {type(failure).__name__}: {failure}")
        if problems:
            raise ValueError("; ".join(problems))
        return detail

    for pack in packs:
        mine = [v for v in violations if owned(v, pack)]
        if not (root / "problems" / pack).is_dir():
            mine.append(f"problems/{pack}: missing pack")
        report.run(f"packs.lock.{pack}", lambda mine=mine: verify(mine, "matches lock.json"))
    rest = [v for v in violations if not any(owned(v, pack) for pack in packs)]
    report.run("packs.lock.other", lambda: verify(rest, "no other lock violations"))
    report.run("packs.splits", lambda: check_splits(root, packs))


# ---------------------------------------------------------------------------
# Open-weight backends
# ---------------------------------------------------------------------------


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


def check_backends(report: Report, path: Path | None) -> dict[str, str] | None:
    """Return the enabled backends and their models, or None if the config is unusable."""
    backends: dict[str, Row] = {}
    enabled: dict[str, str] = {}

    def config() -> str:
        if path is None:
            raise ValueError("--oss-backends-config was not given")
        backends.update(load_backends(path))
        live = {n: str(e.get("upstream_model")) for n, e in backends.items() if _enabled(n, e)}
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
    return enabled or None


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


def check_live_pool(url: str, enabled: dict[str, str] | None) -> str:
    pool: object = _get_object(url, "/health", {}).get("oss_backends")
    if not isinstance(pool, dict) or not pool:
        raise ValueError("the running router has no OSS backends")
    models: dict[str, object] = {}
    for name, entry in cast(dict[str, object], pool).items():
        if not isinstance(entry, dict):
            raise ValueError("malformed oss_backends in /health")
        models[name] = cast(Row, entry).get("upstream_model")
    # /health does not report rights_class, so this covers the model names only.
    bad = [
        name
        for name, model in models.items()
        if _model_lane(name, model, "open_weight_oss") is not DataRightsLane.GREEN
    ]
    if bad:
        raise ValueError(f"running router serves non-open models on: {', '.join(sorted(bad))}")
    stale = [name for name, model in (enabled or {}).items() if models.get(name) != model]
    if stale:
        raise ValueError(f"running router does not match the config for: {', '.join(stale)}")
    return f"{len(models)} running OSS backends serve open-weight models"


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


def check_event_provenance(
    events: list[Row], enabled: dict[str, str] | None, max_age_s: float, now: float
) -> str:
    """Require GREEN evidence in the newest success of every OSS backend that has one."""
    newest: dict[str, Row] = {}
    for event in events:
        backend, status = event.get("backend"), event.get("http")
        if isinstance(backend, str) and backend.startswith("oss-") and type(status) is int:
            name = backend[4:]
            if status == 200 and (enabled is None or name in enabled):
                newest[name] = event
    if not newest:
        raise ValueError(
            "no successful OSS event; make one call that sends X-Swarmlab-Attempt-Id first"
        )
    problems: list[str] = []
    for name, event in newest.items():
        gaps = _event_gaps(event, max_age_s, now)
        if event.get("provider_model_verified") is not True:
            gaps.append("provider_model_verified is not true")
        lane = classify_data_rights(event)
        if lane is not DataRightsLane.GREEN:
            gaps.append(f"data rights are {lane.value}, not green")
        # distill refuses to attest a row from an event that names no attempt.
        if not any(event.get(key) for key in ("attempt_id", "episode_id")):
            gaps.append("no attempt_id or episode_id")
        if enabled is not None and event.get("served_model") != enabled[name]:
            gaps.append("served_model differs from the config")
        if gaps:
            problems.append(f"{name}: {', '.join(gaps)}")
    if problems:
        raise ValueError("; ".join(problems))
    unproven = sorted(set(enabled or ()) - set(newest))
    note = f"; no evidence yet for: {', '.join(unproven)}" if unproven else ""
    return f"verified GREEN provenance from: {', '.join(sorted(newest))}{note}"


def check_router(
    report: Report,
    url: str | None,
    events_dir: Path | None,
    enabled: dict[str, str] | None,
    max_age_s: float,
) -> None:
    if url is not None:
        report.run("router.live_request_id", lambda: check_live_request_id(url))
        report.run("router.live_pool", lambda: check_live_pool(url, enabled))
    else:
        report.not_requested += ["router.live_request_id", "router.live_pool"]
    if events_dir is None:
        report.not_requested.append("router.event_request_id")
        if url is None:
            report.not_requested.append("router.event_provenance")
            return

    def events() -> list[Row]:
        if events_dir is None:
            raise ValueError("--router-url alone cannot prove provenance; add --router-events-dir")
        path = events_dir.absolute() / "events.jsonl"
        refuse_symlinks_in_path(path)
        if not path.is_file():
            raise ValueError("events.jsonl is missing or not a regular file")
        # The reader that enrich-provenance uses, so a log it would refuse is a NO-GO here.
        return read_rows(path)

    now = time.time()
    if events_dir is not None:
        report.run(
            "router.event_request_id", lambda: check_event_request_id(events(), max_age_s, now)
        )
    report.run(
        "router.event_provenance",
        lambda: check_event_provenance(events(), enabled, max_age_s, now),
    )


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
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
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
        "--json", action="store_true", help="JSON on stdout, with the checklist on stderr"
    )
    args = parser.parse_args(argv)
    report = Report()
    check_packs(report, args.root.absolute())
    enabled = check_backends(report, args.oss_backends_config)
    check_router(
        report,
        args.router_url,
        args.router_events_dir,
        enabled,
        args.router_events_max_age_hours * 3600,
    )
    check_witness(report, args.witness_url)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    print(report.render(), file=sys.stderr if args.json else sys.stdout)
    return 0 if report.go else 1


if __name__ == "__main__":
    raise SystemExit(main())
