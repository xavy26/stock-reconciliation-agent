"""The systems under test. Each takes a world and returns one prediction per scored case."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import sqlalchemy as sa

from ..agent import Budgets, Services, approve_all, run_agent
from ..agent.llm import LLM
from ..agent.rules import record_only, run_baseline
from ..agent_db import make_agent_engine
from ..db import save_world
from ..models import World
from ..reconciler import reconcile
from ..tools import InvestigationTools, discrepancy_to_dict
from .cases import Case, primary_discrepancies


@dataclass
class Prediction:
    root_cause: str = "UNKNOWN"  # "UNKNOWN" also covers escalations and missing answers
    evidence: list[str] = field(default_factory=list)
    explanation: str = ""
    status: str = "NO_AGENT"
    delta: int | None = None
    correction: int | None = None
    tool_calls: int = 0
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    unoffered_tool_calls: int = 0


@dataclass
class SystemRun:
    predictions: dict[str, Prediction]
    clean_afterwards: bool | None = None  # agent systems only


def _databases(world: World, directory: Path) -> tuple[sa.Engine, sa.Engine]:
    url = f"sqlite:///{directory / 'eval.db'}"
    admin = sa.create_engine(url)
    save_world(admin, world)
    return admin, make_agent_engine(url)


def run_rules(world: World, directory: Path, cases: list[Case]) -> SystemRun:
    """Baseline (a): hand-written rules over the real tools, no model."""
    _, agent = _databases(world, directory)
    tools = InvestigationTools(agent)
    wanted = {c.discrepancy_id for c in cases}
    out: dict[str, Prediction] = {}
    for d in primary_discrepancies(world):
        if d.id not in wanted:
            continue
        verdict, calls = run_baseline(tools, discrepancy_to_dict(d))
        out[d.id] = Prediction(
            verdict.root_cause, verdict.evidence, verdict.explanation, "RULES", tool_calls=calls
        )
    return SystemRun(out)


def run_record_only(world: World, directory: Path, cases: list[Case]) -> SystemRun:
    """The floor: the verdict a no-tools system could reach from the discrepancy record."""
    wanted = {c.discrepancy_id for c in cases}
    out = {}
    for d in primary_discrepancies(world):
        if d.id in wanted:
            verdict = record_only(discrepancy_to_dict(d))
            out[d.id] = Prediction(
                verdict.root_cause, verdict.evidence, verdict.explanation, "RECORD_ONLY"
            )
    return SystemRun(out)


def run_agent_system(
    world: World,
    directory: Path,
    cases: list[Case],
    llm: LLM,
    tools_enabled: bool,
    budgets: Budgets | None = None,
) -> SystemRun:
    admin, agent = _databases(world, directory)
    services = Services(
        tools=InvestigationTools(agent),
        llm=llm,
        admin_engine=admin,
        budgets=budgets or Budgets(max_discrepancies=40),
        tools_enabled=tools_enabled,
    )
    # The evaluation approves everything automatically so that it can measure whether the
    # proposed fixes work. This is the evaluation harness, not a way to run the agent.
    report = run_agent(services, approve_all("eval-auto-approver"))
    by_id = {o["discrepancy_id"]: o for o in report.outcomes}
    out: dict[str, Prediction] = {}
    for case in cases:
        o = by_id.get(case.discrepancy_id)
        if o is None:
            out[case.discrepancy_id] = Prediction(status="MISSING")
            continue
        out[case.discrepancy_id] = Prediction(
            root_cause=o["root_cause"] or "UNKNOWN",
            evidence=o["evidence"] or [],
            explanation=o["explanation"] or "",
            status=o["status"],
            delta=o["delta"],
            correction=o["correction"],
            tool_calls=o["tool_calls"],
            llm_calls=o["llm_steps"],
            tokens_in=o["tokens_in"],
            tokens_out=o["tokens_out"],
            unoffered_tool_calls=o["unoffered_tool_calls"],
        )
    with admin.connect() as conn:
        clean = reconcile(conn) == []
    return SystemRun(out, clean_afterwards=clean)
