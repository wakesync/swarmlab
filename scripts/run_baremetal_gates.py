"""Run zero-skip release gates on a provisioned, idle Linux host.

Use uv run python scripts/run_baremetal_gates.py all --json. Configure the
Firecracker images, SWARMLAB_JAILED_SMOKE=1, SWARMLAB_OPENSWARM_VERIFIER,
FLASHPROVE_REPO and Noble dependencies first. Run hibernation as non-root;
select suites separately when host privilege requirements differ.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "kvm": (
        "tests/test_firecracker_cluster.py",
        "tests/test_openswarm_runner.py",
        "tests/test_run1_staging.py",
    ),
    "hibernation": ("tests/test_hibernation_guest_helper.py",),
    "network": ("tests/test_network_pep.py", "tests/test_authz_dns_pep.py"),
    "fp2-mirror": ("tests/test_fp2_packs.py",),
    "noble": ("tests/test_public_witness_receipt.py",),
}
TIMEOUT = 1800


def parse_report(path: Path) -> dict[str, int]:
    """Read pytest's single testsuite, with or without the testsuites wrapper."""
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("oversized report")
    suite = ET.parse(path).getroot()
    if suite.tag == "testsuites" and len(suite) == 1:
        suite = suite[0]
    if suite.tag != "testsuite":
        raise ValueError("unexpected report structure")
    tests, failed, skipped, errors = (
        int(suite.attrib[key]) for key in ("tests", "failures", "skipped", "errors")
    )
    passed = tests - failed - skipped - errors
    if min(passed, failed, skipped, errors) < 0 or len(suite.findall("testcase")) != tests:
        raise ValueError("inconsistent counts")
    for tag, count in (("failure", failed), ("skipped", skipped), ("error", errors)):
        if len(suite.findall(f"testcase/{tag}")) != count:
            raise ValueError("inconsistent outcomes")
    return dict(tests=tests, passed=passed, failed=failed, skipped=skipped, errors=errors)


def run_suite(name: str) -> dict[str, object]:
    start = time.monotonic()
    result: dict[str, object] = {"suite": name, "ok": False, "exit_code": None}
    try:
        with TemporaryDirectory() as directory:
            report = Path(directory) / "pytest.xml"
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "--junitxml", str(report), *SUITES[name]],
                cwd=ROOT,
                env={**os.environ, "PYTEST_ADDOPTS": ""},
                timeout=TIMEOUT,
                stdout=sys.stderr,
                check=False,
            )
            result["exit_code"] = proc.returncode
            counts = parse_report(report)
            result.update(counts)
            result["ok"] = (
                proc.returncode == 0 and counts["tests"] > 0 and counts["passed"] == counts["tests"]
            )
    except subprocess.TimeoutExpired:
        result["reason"] = "timeout"
    except (OSError, ValueError, KeyError, ET.ParseError, LookupError):
        result["reason"] = "execution failed or invalid JUnit report"
    result["duration_seconds"] = round(time.monotonic() - start, 3)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("suites", nargs="*", metavar="SUITE", help="named suites or all")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    requested: set[str] = set(args.suites)
    if not requested and not (args.list or args.dry_run):
        parser.error("select a suite or all")
    if requested - set(SUITES) - {"all"}:
        parser.error("unknown suite; use --list")
    plan = {
        name: files
        for name, files in SUITES.items()
        if not requested or "all" in requested or name in requested
    }
    for files in plan.values():
        for file in files:
            if not (ROOT / file).is_file():
                parser.error(f"missing test file: {file}")
    if args.list or args.dry_run:
        mode = "list" if args.list else "dry-run"
        print(
            json.dumps({"mode": mode, "suites": plan})
            if args.json
            else "\n".join(f"{name}: {', '.join(files)}" for name, files in plan.items())
        )
        return 0
    results = [run_suite(name) for name in plan]
    ok = bool(results) and all(item["ok"] for item in results)
    if args.json:
        print(json.dumps({"ok": ok, "suites": results}))
    else:
        for result in results:
            print(" ".join(f"{key}={value}" for key, value in result.items()))
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
