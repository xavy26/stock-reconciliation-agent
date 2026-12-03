"""Run the graph to completion, answering each approval interrupt through an approver."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from langgraph.types import Command

from .graph import Services, build_graph
from .report import RunReport

# An approver receives the proposal summary and returns {"decision": "approve"|"reject", "by": ..}
Approver = Callable[[dict[str, Any]], dict[str, str]]


def reject_all(by: str = "policy:reject-all") -> Approver:
    return lambda _payload: {"decision": "reject", "by": by}


def approve_all(by: str = "policy:approve-all") -> Approver:
    """For demos and tests only: this removes the human from the loop."""
    return lambda _payload: {"decision": "approve", "by": by}


def _normalize(answer: Any) -> dict[str, str]:
    """Fail closed: only an explicit approve counts. Anything else becomes a rejection."""
    by = "unknown"
    if isinstance(answer, dict):
        by = str(answer.get("by") or "unknown")[:80]
        if answer.get("decision") == "approve":
            return {"decision": "approve", "by": by}
    return {"decision": "reject", "by": by}


def run_agent(services: Services, approver: Approver, run_id: str | None = None) -> RunReport:
    run_id = run_id or uuid.uuid4().hex[:8]
    graph = build_graph(services)
    budgets = services.budgets
    per_case = budgets.max_llm_steps * 2 + 10
    config: Any = {
        "configurable": {"thread_id": run_id},
        "recursion_limit": 50 + budgets.max_discrepancies * per_case,
    }
    result = graph.invoke({"run_id": run_id, "outcomes": []}, config)
    resumes = 0
    while result.get("__interrupt__"):
        if resumes >= budgets.max_discrepancies:  # at most one interrupt per attempted case
            raise RuntimeError("the run kept asking for approvals; stopping")
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=_normalize(approver(payload))), config)
        resumes += 1
    outcomes = result["outcomes"]
    return RunReport(
        run_id=run_id,
        outcomes=outcomes,
        tokens_in=result.get("tokens_in", 0),
        tokens_out=result.get("tokens_out", 0),
        llm_calls=sum(o["llm_steps"] for o in outcomes),
        tool_calls=sum(o["tool_calls"] for o in outcomes),
    )
