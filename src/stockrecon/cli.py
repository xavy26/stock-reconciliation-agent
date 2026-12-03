"""Command line entry point: generate a synthetic database and reconcile it."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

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

    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
