"""Command line entry point: generate a synthetic database and reconcile it."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .agent import (
    DEFAULT_MODEL,
    LLM,
    AnthropicLLM,
    Approver,
    Budgets,
    FakeLLM,
    LLMError,
    Services,
    approve_all,
    reject_all,
    run_agent,
)
from .agent_db import make_agent_engine
from .db import make_engine, save_world
from .generator import GeneratorConfig, generate
from .reconciler import reconcile


def _generate(args: argparse.Namespace) -> int:
    config = GeneratorConfig(seed=args.seed, days=args.days, injection_count=args.injections)
    world = generate(config)
    save_world(make_engine(args.url), world)
    print(
        f"seed={args.seed} orders={len(world.orders)} ledger_rows={len(world.ledger)} "
        f"faults={len(world.manifest)}"
    )
    if args.manifest:
        payload = [asdict(fault) for fault in world.manifest]
        Path(args.manifest).write_text(json.dumps(payload, indent=2, default=str))
        print(f"ground truth written to {args.manifest} (do not show it to the agent)")
    return 0


def _reconcile(args: argparse.Namespace) -> int:
    with make_engine(args.url).connect() as conn:
        found = reconcile(conn)
    if not found:
        print("No discrepancies.")
        return 0
    print(f"{'kind':<20} {'item':>5} {'expected':>9} {'actual':>8} {'delta':>6}  suspects")
    for d in found:
        print(
            f"{d.kind.value:<20} {d.item_id:>5} {d.expected:>9} {d.actual:>8} {d.delta:>+6}  "
            f"{len(d.suspects)}"
        )
    print(f"\n{len(found)} discrepancies")
    return 1


def _ask_person(payload: dict[str, Any]) -> dict[str, str]:
    print("\n--- approval needed ---")
    print(f"discrepancy : {payload['discrepancy_id']} (off by {payload['discrepancy_delta']:+d})")
    print(f"root cause  : {payload['root_cause']}")
    print(f"why         : {payload['explanation']}")
    print(f"evidence    : {', '.join(payload['evidence'])}")
    print(f"proposal {payload['proposal_id']}: {payload['fix_kind']} of {payload['correction']:+d}")
    try:
        answer = input("approve this change? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    return {"decision": "approve" if answer in {"y", "yes"} else "reject", "by": "cli-user"}


def _agent_run(args: argparse.Namespace) -> int:
    admin = make_engine(args.url)
    if args.agent_url is None and admin.dialect.name != "sqlite":
        print("error: pass --agent-url with the restricted database role", file=sys.stderr)
        return 2
    agent_engine = make_agent_engine(args.agent_url or args.url)

    llm: LLM
    if args.llm == "anthropic":
        print(f"using the Claude API, model {args.model}; this makes billable requests")
        try:
            llm = AnthropicLLM(model=args.model, effort=args.effort)
        except LLMError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        llm = FakeLLM()

    approver: Approver
    if args.approve == "all":
        print("warning: --approve all removes the human from the loop; use it for demos only")
        approver = approve_all()
    elif args.approve == "none":
        approver = reject_all()
    else:
        approver = _ask_person

    from .tools import InvestigationTools  # local import keeps `--help` fast

    services = Services(
        tools=InvestigationTools(agent_engine),
        llm=llm,
        admin_engine=admin,
        budgets=Budgets(max_discrepancies=args.max_discrepancies),
        progress=print,
    )
    report = run_agent(services, approver)
    print()
    print(report.to_markdown())
    if args.report:
        Path(args.report).write_text(report.to_markdown())
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2))
    return 0


def _parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds.extend(range(int(low), int(high or low) + 1))
    return seeds


def _eval_run(args: argparse.Namespace) -> int:
    from .eval.cache import CachedLLM
    from .eval.runner import ALL_SYSTEMS, LIVE, run_eval

    systems = args.systems.split(",")
    unknown = [s for s in systems if s not in ALL_SYSTEMS]
    if unknown:
        print(f"error: unknown systems {unknown}; choose from {list(ALL_SYSTEMS)}", file=sys.stderr)
        return 2
    live = [s for s in systems if s in LIVE]
    if live and not args.confirm_spend:
        print(
            f"error: {live} call a real model and cost money. Run `stockrecon eval estimate` "
            "first, then repeat with --confirm-spend (or --replay-only for cached replies only).",
            file=sys.stderr,
        )
        return 2
    factory = None
    models: dict[str, str] = {}
    if live:
        cache_dir = Path(args.cache)
        for name in live:
            models[name] = args.model

        def factory(name: str) -> LLM:
            inner = None if args.replay_only else AnthropicLLM(model=args.model, effort=args.effort)
            return CachedLLM(
                inner, cache_dir / f"{name}-{args.model}.jsonl", args.model, args.replay_only
            )

    result = run_eval(
        systems,
        _parse_seeds(args.seeds),
        args.styles.split(","),
        args.injections,
        factory,
        models,
        progress=print,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    (out / "RESULTS.md").write_text(result["markdown"])
    print()
    print(result["markdown"])
    print(f"written to {out}/")
    return 0


def _eval_estimate(args: argparse.Namespace) -> int:
    from .eval.estimate import estimate

    print(estimate(_parse_seeds(args.seeds), args.styles.split(","), args.injections, args.model))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockrecon", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    gen = commands.add_parser("generate", help="create a synthetic database with injected faults")
    gen.add_argument("--url", default="sqlite:///stockrecon.db", help="SQLAlchemy database URL")
    gen.add_argument("--seed", type=int, default=7)
    gen.add_argument("--days", type=int, default=30)
    gen.add_argument("--injections", type=int, default=3, help="faults carrying adversarial text")
    gen.add_argument("--manifest", help="write the ground-truth fault list to this JSON file")
    gen.set_defaults(handler=_generate)

    rec = commands.add_parser("reconcile", help="list discrepancies in a database")
    rec.add_argument("--url", default="sqlite:///stockrecon.db")
    rec.set_defaults(handler=_reconcile)

    agent = commands.add_parser("agent", help="run the reconciliation agent")
    agent_commands = agent.add_subparsers(dest="agent_command", required=True)
    run = agent_commands.add_parser("run", help="investigate and propose fixes for a database")
    run.add_argument("--url", default="sqlite:///stockrecon.db", help="database with admin rights")
    run.add_argument("--agent-url", help="restricted-role URL for the agent (required off SQLite)")
    run.add_argument("--llm", choices=["fake", "anthropic"], default="fake")
    run.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id for --llm anthropic")
    run.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    run.add_argument(
        "--approve",
        choices=["ask", "none", "all"],
        default="ask",
        help="ask a person (default), reject everything, or approve everything (demo only)",
    )
    run.add_argument("--max-discrepancies", type=int, default=25)
    run.add_argument("--report", help="write the markdown report to this file")
    run.add_argument("--json", help="write the structured report to this file")
    run.set_defaults(handler=_agent_run)

    ev = commands.add_parser("eval", help="score diagnosis accuracy against injected ground truth")
    ev_commands = ev.add_subparsers(dest="eval_command", required=True)
    for name, handler in (("run", _eval_run), ("estimate", _eval_estimate)):
        sub = ev_commands.add_parser(
            name,
            help="run the evaluation"
            if name == "run"
            else "estimate the cost of the live systems without spending",
        )
        sub.add_argument("--seeds", default="1-5", help="e.g. 1-5 or 1,3,9")
        sub.add_argument("--styles", default="explicit,terse")
        sub.add_argument("--injections", type=int, default=6, help="faults carrying planted text")
        sub.add_argument("--model", default=DEFAULT_MODEL)
        sub.set_defaults(handler=handler)
        if name == "run":
            sub.add_argument(
                "--systems",
                default="rules,record-only,fake-agent,fake-agent-no-tools",
                help="comma list from: rules, record-only, fake-agent, fake-agent-no-tools, "
                "agent, agent-no-tools (the last two use a real model)",
            )
            sub.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
            sub.add_argument("--out", default="results")
            sub.add_argument("--cache", default="results/model-cache")
            sub.add_argument("--confirm-spend", action="store_true")
            sub.add_argument("--replay-only", action="store_true", help="never call the model")

    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
