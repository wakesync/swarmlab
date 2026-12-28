#!/usr/bin/env python3
"""Plan a ticket, run it explicitly, or exercise the full offline evidence path."""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import TCPServer
from tempfile import TemporaryDirectory
from threading import Thread
from typing import cast

from pydantic import ValidationError

from swarmlab.adapters.osint import egress_proxy as proxy
from swarmlab.cluster.research_swarm import (
    JobError,
    private_directory,
    run_research_ticket,
    ticket_policy,
    write_private,
)
from swarmlab.contracts import ModelInfo, canonical_json, canonical_sha256
from swarmlab.contracts.research_ticket import ResearchTicket
from swarmlab.contracts.work_ticket import (
    TicketKind,
    WorkTicket,
    decode_ticket,
    lint_tickets,
    load_ticket_payloads,
    ticket_json,
)
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatCompletion,
    LLMUsage,
    ModelPricing,
    OpenAICompatibleLLMClient,
)

_PAGE = "The orchard lists 42 pears in stock."


class _PageHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(_PAGE)))
        self.end_headers()
        self.wfile.write(_PAGE.encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


class _LocalTransport:
    def __init__(self, port: int):
        self.port = port

    @contextmanager
    def open_stream(
        self, request: proxy.TransportRequest
    ) -> Generator[proxy.TransportStreamResponse]:
        local = replace(request, resolved_ip="127.0.0.1", port=self.port, scheme="http")
        with proxy.PinnedHttpTransport().open_stream(local) as stream:
            yield stream


class _Scripted:
    is_free_route = True
    pricing = ModelPricing(0, 0)
    model_info = ModelInfo(family="offline", model_name="scripted")

    def __init__(self, scenario: str, output: Path):
        self.scenario = scenario
        self.output = output

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        data = json.loads(str(messages[-1]["content"]))
        result: dict[str, object] = {"summary": "orchard inventory"}
        if "pages" in data:
            if self.scenario == "tampered_log":
                (self.output / "fetch_log.jsonl").write_text("changed")
            quote = {
                "receipt_id": data["pages"][0]["receipt_id"],
                "quote": "No pears are in stock." if self.scenario == "false_quote" else _PAGE,
            }
            if self.scenario in ("scrape", "invented_value"):
                fields = {"count": "99" if self.scenario == "invented_value" else "42"}
                result = {"records": [{"fields": fields, "citations": [quote]}]}
            else:
                result = {"claims": [{"claim": "Pears are stocked.", **quote}]}
        return ChatCompletion(
            json.dumps(result), (), LLMUsage(0, 0, 0, 0, "free"), "stop", 0, "scripted"
        )


def smoke() -> int:
    expected = {
        "research": None,
        "scrape": None,
        "false_quote": "unattested_quote",
        "invented_value": "unsupported_value",
        "tampered_log": "log_mismatch",
    }
    actual: dict[str, str | None] = {}
    with TemporaryDirectory() as tmp, TCPServer(("127.0.0.1", 0), _PageHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            transport = _LocalTransport(server.server_address[1])
            for scenario in expected:
                scrape = scenario in ("scrape", "invented_value")
                ticket = ResearchTicket(
                    kind="scrape" if scrape else "research",
                    objective="Count pears",
                    allowed_urls=("http://example.org/fruit",),
                    max_fetches=1,
                    max_agents=1,
                    max_budget_usd=1,
                    output_mode="structured_records" if scrape else "markdown_brief",
                    required_fields=("count",) if scrape else None,
                    min_records=1 if scrape else None,
                    min_verified_citations=None if scrape else 1,
                )
                output = Path(tmp) / scenario
                receipt = run_research_ticket(
                    ticket,
                    output,
                    _Scripted(scenario, output),
                    resolver=lambda host, port: ("93.184.216.34",),
                    transport=transport,
                )
                actual[scenario] = None if receipt.passed else receipt.error or "unexpected_failure"
        finally:
            server.shutdown()
            thread.join()
    print(canonical_json({"smoke_passed": actual == expected, "errors": actual}))
    return int(actual != expected)


def _load(path: Path, requested: str | None) -> tuple[str, ResearchTicket | tuple[WorkTicket, ...]]:
    payloads = load_ticket_payloads(path)
    first = payloads[0][1]
    if isinstance(first, dict) and (
        cast(dict[str, object], first).get("kind") in ("research", "scrape")
        or "allowed_urls" in first
    ):
        if len(payloads) != 1:
            raise JobError("expected_one_ticket")
        ticket = ResearchTicket.model_validate_json(canonical_json(cast(dict[str, object], first)))
        if requested and requested != ticket.kind:
            raise JobError("type_mismatch")
        return ticket.kind, ticket
    work = tuple(decode_ticket(value) for _, value in payloads)
    if requested in ("research", "scrape") or (
        requested == "ci"
        and any(t.kind not in (TicketKind.NEW_TEST, TicketKind.TEST_SPEED) for t in work)
    ):
        raise JobError("type_mismatch")
    if not lint_tickets(work).ok:
        raise JobError("work_lint_failed")
    return requested or "code", work


def _work(
    args: argparse.Namespace, work: tuple[WorkTicket, ...], options: list[str]
) -> tuple[int, object]:
    root: Path = args.output
    if not args.open_pr_files:
        raise JobError("open_pr_files_required")
    split = options.index("--run-only") if "--run-only" in options else len(options)
    common, run_only = options[:split], options[split + 1 :]
    # The child CLI permits option abbreviations. Never let forwarded flags replace the store.
    if any(o.startswith("--") and "--run-dir".startswith(o.split("=")[0]) for o in options):
        raise JobError("reserved_run_dir")
    private_directory(root, parents=True)
    snapshot = root / "tickets.json"
    write_private(snapshot, '{"tickets":[' + ",".join(ticket_json(t) for t in work) + "]}")
    base = [sys.executable, "-B", "-m", "swarmlab.cli", "tickets"]
    store = ["--run-dir", str(root / "store")]
    admit = [str(snapshot), "--open-pr-files", args.open_pr_files]
    for path in args.frozen_path:
        admit.extend(["--frozen-path", path])
    for action, extra in (("admit", admit), ("run", run_only)):
        result = subprocess.run(
            [*base, action, *store, *common, *extra], stdout=sys.stderr, check=False
        )
        if result.returncode:
            break
    status = subprocess.run([*base, "status", *store, "--json"], capture_output=True, check=False)
    states = None
    if not status.returncode:
        states = {row["id"]: row["state"] for row in json.loads(status.stdout)["tickets"]}
    return result.returncode or status.returncode, {
        "action": action,
        "exit_code": result.returncode,
        "status_exit_code": status.returncode,
        "states": states,
    }


def _chat(args: argparse.Namespace) -> tuple[OpenAICompatibleLLMClient, str | None]:
    key = os.getenv(args.api_key_env, "").strip() if args.api_key_env is not None else None
    if key == "":
        raise JobError("missing_api_key")
    if not args.model or not args.base_url:
        raise JobError("model_and_base_url_required")
    prices = None
    if args.price:
        if args.free or args.model.endswith(":free"):
            raise JobError("conflicting_pricing")
        prices = ModelPricing(*args.price)
    elif not args.free:
        raise JobError("price_or_free_required")
    return OpenAICompatibleLLMClient(
        args.base_url,
        args.model,
        api_key=key,
        max_tokens=args.max_tokens or 4096,
        pricing=prices,
        is_free_route=args.free,
    ), key


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="code/ci: after -- pass shared tickets options, then --run-only and run options.",
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke-offline", action="store_true")
    modes.add_argument("--dry-run-plan", action="store_true")
    modes.add_argument(
        "--live",
        action="store_true",
        help="Allow network and spend; code/ci can push branches and open PRs.",
    )
    parser.add_argument("ticket", nargs="?", type=Path)
    parser.add_argument("--type", choices=("code", "ci", "research", "scrape"))
    parser.add_argument("--output", type=Path, help="New directory for a live job")
    parser.add_argument("--open-pr-files")
    parser.add_argument("--frozen-path", action="append", default=[])
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    parser.add_argument("--max-tokens", type=int, help="Response token ceiling (default: 4096)")
    parser.add_argument(
        "--price", nargs=2, type=float, metavar=("INPUT_PER_MTOK", "OUTPUT_PER_MTOK")
    )
    parser.add_argument("--free", action="store_true")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    options = argv[split + 1 :]
    if args.smoke_offline:
        if argv != ["--smoke-offline"]:
            parser.error("use --smoke-offline alone")
        return smoke()
    if not args.ticket or (args.live and not args.output):
        parser.error("ticket required; --live also requires --output")
    kind, ticket = _load(args.ticket, args.type)
    research = isinstance(ticket, ResearchTicket)
    if research and (options or args.open_pr_files or args.frozen_path):
        parser.error("work options are for code/ci only")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if not research and (
        args.max_tokens
        or args.model
        or args.base_url
        or args.api_key_env
        or args.price
        or args.free
    ):
        parser.error("code/ci model options must follow -- and --run-only")
    if args.dry_run_plan:
        if isinstance(ticket, ResearchTicket):
            ticket_policy(ticket)
            plan = {"steps": ["scout", "analyst", "attest"], "ticket": ticket, "concurrency": 1}
        else:
            plan = {
                "steps": ["admit", "run", "status"],
                "tickets": [t.id for t in ticket],
                "may_push": True,
            }
        print(canonical_json({"kind": kind, "plan": plan}))
        return 0
    payload: object
    if isinstance(ticket, ResearchTicket):
        chat, key = _chat(args)
        receipt = run_research_ticket(ticket, args.output, chat, refuse_key=key)
        code, payload = int(not receipt.passed), receipt
    else:
        code, payload = _work(args, ticket, options)
    envelope = canonical_json(
        {"kind": kind, "receipt": payload, "content_sha256": canonical_sha256(payload)}
    )
    write_private(args.output / "job.json", envelope)
    print(envelope)
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except ValidationError as exc:
        problem = exc.errors(include_input=False, include_context=False)[0]
        field = ".".join(map(str, problem["loc"])) or "ticket"
        sys.exit(f"{field}: {problem['msg']}")
    except (ValueError, OSError, proxy.EgressError) as exc:
        sys.exit(str(exc) if isinstance(exc, JobError) else type(exc).__name__)
