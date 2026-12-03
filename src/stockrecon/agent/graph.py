"""The LangGraph state machine.

    triage -> pick -> investigate <-> act -> classify -> propose -> approval -> apply -> verify
                ^                                  \\          \\                      |
                |                                   +-> escalate +-------------------+
                +------------------ record <--------------------------------------------+

* triage ranks discrepancies with plain code (no model needed to sort numbers).
* investigate/act is a bounded tool loop: a step budget, a tool-call budget, and a limit on
  how many times a malformed diagnosis may be retried.
* classify and propose are code. The model names a root cause and cites evidence; the
  correction amount is computed from the reconciler's numbers, never by the model.
* approval is a LangGraph `interrupt`: the run stops until a person answers.
* apply is the privileged service (`apply_service`). The agent's engine cannot do this.
* verify re-runs the reconciler: the discrepancy must be gone and no new one may appear.

Anything the run cannot settle by itself ends as ESCALATED with a reason, never as a guess.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, TypedDict

import sqlalchemy as sa
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from ..apply_service import ProposalError, approve_proposal, reject_proposal
from ..models import Discrepancy, DiscrepancyKind, FixKind
from ..reconciler import reconcile
from ..tools import InvestigationTools, ToolInputError, discrepancy_to_dict
from .llm import LLM, LLMError, Message, text_block
from .prompts import NO_TOOLS_NOTE, SYSTEM_PROMPT, build_case_prompt
from .toolspec import SUBMIT, UNKNOWN, collect_refs, parse_diagnosis, run_read_tool, tool_specs

_KIND_ORDER = {
    DiscrepancyKind.LEDGER_VS_ORDERS: 0,  # first: fixing the ledger often clears the counter
    DiscrepancyKind.COUNTER_VS_LEDGER: 1,
    DiscrepancyKind.COUNTER_VS_ORDERS: 2,
}


class Status(StrEnum):
    VERIFIED = "VERIFIED"  # approved, applied, and the reconciler confirms the fix
    REJECTED = "REJECTED"  # a person said no
    STALE = "STALE"  # the data changed before approval, so nothing was applied
    ESCALATED = "ESCALATED"  # the agent could not settle it; a person must look
    VERIFICATION_FAILED = "VERIFICATION_FAILED"  # applied, but the check did not pass
    RESOLVED_BY_EARLIER_FIX = "RESOLVED_BY_EARLIER_FIX"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"  # over the per-run budget


@dataclass(frozen=True)
class Budgets:
    max_discrepancies: int = 25  # per run
    max_llm_steps: int = 10  # per discrepancy
    max_tool_calls: int = 12  # per discrepancy
    max_diagnosis_attempts: int = 2  # the first try plus one bounded retry
    max_total_tokens: int | None = None  # per run, input plus output


@dataclass
class Services:
    tools: InvestigationTools  # restricted engine: reads, plus inserting proposals
    llm: LLM
    admin_engine: sa.Engine  # privileged: approve/reject and verify. Never shown to the model.
    clock: Callable[[], datetime] = lambda: datetime.now(UTC).replace(tzinfo=None)
    budgets: Budgets = field(default_factory=Budgets)
    tools_enabled: bool = True  # False: ablation where the model sees only the case record
    progress: Callable[[str], None] | None = None

    def detect(self) -> list[Discrepancy]:
        with self.admin_engine.connect() as conn:
            return reconcile(conn)

    def say(self, line: str) -> None:
        if self.progress is not None:
            self.progress(line)


class AgentState(TypedDict, total=False):
    run_id: str
    queue: list[str]
    open_ids: list[str]
    outcomes: list[dict[str, Any]]
    deferred: list[dict[str, Any]]
    tokens_in: int
    tokens_out: int
    # per-case fields, reset by `record`
    case: dict[str, Any] | None
    messages: list[Message]
    seen_refs: list[str]
    llm_steps: int
    tool_calls: int
    unoffered_tool_calls: int
    case_tokens_in: int
    case_tokens_out: int
    diagnosis_attempts: int
    diagnosis: dict[str, Any] | None
    proposal: dict[str, Any] | None
    decision: Any
    applied: bool
    escalation: str | None
    outcome: dict[str, Any] | None


_CASE_RESET: dict[str, Any] = {
    "case": None,
    "messages": [],
    "seen_refs": [],
    "llm_steps": 0,
    "tool_calls": 0,
    "unoffered_tool_calls": 0,
    "case_tokens_in": 0,
    "case_tokens_out": 0,
    "diagnosis_attempts": 0,
    "diagnosis": None,
    "proposal": None,
    "decision": None,
    "applied": False,
    "escalation": None,
    "outcome": None,
}


def _outcome(state: AgentState, status: Status, note: str = "", **extra: Any) -> dict[str, Any]:
    case = state.get("case") or {}
    diagnosis = state.get("diagnosis") or {}
    proposal = state.get("proposal") or {}
    result: dict[str, Any] = {
        "discrepancy_id": case.get("discrepancy_id"),
        "kind": case.get("kind"),
        "item_id": case.get("item_id"),
        "delta": case.get("delta"),
        "status": status.value,
        "root_cause": diagnosis.get("root_cause"),
        "explanation": diagnosis.get("explanation"),
        "evidence": diagnosis.get("evidence", []),
        "proposal_id": proposal.get("proposal_id"),
        "correction": proposal.get("delta"),
        "note": note,
        "llm_steps": state.get("llm_steps", 0),
        "tool_calls": state.get("tool_calls", 0),
        "unoffered_tool_calls": state.get("unoffered_tool_calls", 0),
        "tokens_in": state.get("case_tokens_in", 0),
        "tokens_out": state.get("case_tokens_out", 0),
    }
    result.update(extra)
    return result


def _pair(status: Status, discrepancy_id: str, note: str) -> dict[str, Any]:
    return {
        "discrepancy_id": discrepancy_id,
        "kind": None,
        "item_id": None,
        "delta": None,
        "status": status.value,
        "root_cause": None,
        "explanation": None,
        "evidence": [],
        "proposal_id": None,
        "correction": None,
        "note": note,
        "llm_steps": 0,
        "tool_calls": 0,
        "unoffered_tool_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }


def _result_message(blocks: list[dict[str, Any]]) -> Message:
    return {"role": "user", "content": blocks}


def _tool_result(call_id: str, payload: Any, is_error: bool = False) -> dict[str, Any]:
    content = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block


def build_graph(services: Services) -> CompiledStateGraph[Any, Any, Any, Any]:
    budgets = services.budgets
    specs = tool_specs(read_tools=services.tools_enabled)
    offered = {spec.name for spec in specs}
    system_prompt = SYSTEM_PROMPT + ("" if services.tools_enabled else NO_TOOLS_NOTE)

    def over_token_budget(state: AgentState) -> bool:
        limit = budgets.max_total_tokens
        return limit is not None and state.get("tokens_in", 0) + state.get("tokens_out", 0) >= limit

    # -- triage and picking -------------------------------------------------------------
    def triage(state: AgentState) -> dict[str, Any]:
        found = sorted(
            services.detect(),
            key=lambda d: (_KIND_ORDER[d.kind], -abs(d.delta), d.item_id),
        )
        ids = [d.id for d in found]
        keep, over = ids[: budgets.max_discrepancies], ids[budgets.max_discrepancies :]
        services.say(f"triage: {len(ids)} discrepancies, {len(keep)} to attempt")
        return {
            "queue": keep,
            "open_ids": ids,
            "outcomes": [],
            "deferred": [_pair(Status.NOT_ATTEMPTED, i, "over the per-run budget") for i in over],
            "tokens_in": 0,
            "tokens_out": 0,
            **_CASE_RESET,
        }

    def pick(state: AgentState) -> dict[str, Any]:
        queue = list(state["queue"])
        outcomes = list(state["outcomes"])
        current = {d.id: d for d in services.detect()}
        while queue:
            discrepancy_id = queue.pop(0)
            if over_token_budget(state):
                outcomes.append(_pair(Status.NOT_ATTEMPTED, discrepancy_id, "token budget used up"))
                continue
            found = current.get(discrepancy_id)
            if found is None:
                outcomes.append(
                    _pair(
                        Status.RESOLVED_BY_EARLIER_FIX,
                        discrepancy_id,
                        "no longer present after an earlier fix",
                    )
                )
                continue
            case = discrepancy_to_dict(found)
            related = sorted(d.id for d in current.values() if d.item_id == found.item_id)
            related = [r for r in related if r != discrepancy_id]
            services.say(f"investigating {discrepancy_id}")
            return {
                **_CASE_RESET,
                "queue": queue,
                "outcomes": outcomes,
                "open_ids": sorted(current),
                "case": case,
                "messages": [
                    {
                        "role": "user",
                        "content": [text_block(build_case_prompt(case, related))],
                    }
                ],
                "seen_refs": sorted(collect_refs(case)),
            }
        return {**_CASE_RESET, "queue": [], "outcomes": [*outcomes, *state["deferred"]]}

    # -- bounded investigation loop -----------------------------------------------------
    def investigate(state: AgentState) -> dict[str, Any]:
        if state["llm_steps"] >= budgets.max_llm_steps:
            return {"escalation": f"step budget of {budgets.max_llm_steps} model calls used up"}
        try:
            reply = services.llm.complete(
                system=system_prompt, messages=state["messages"], tools=specs
            )
        except LLMError as exc:
            return {"escalation": f"model unavailable: {exc}"}
        update: dict[str, Any] = {
            "llm_steps": state["llm_steps"] + 1,
            "tokens_in": state.get("tokens_in", 0) + reply.usage.input_tokens,
            "tokens_out": state.get("tokens_out", 0) + reply.usage.output_tokens,
            "case_tokens_in": state.get("case_tokens_in", 0) + reply.usage.input_tokens,
            "case_tokens_out": state.get("case_tokens_out", 0) + reply.usage.output_tokens,
            "messages": [*state["messages"], {"role": "assistant", "content": reply.content}],
        }
        if reply.stop_reason == "refusal":
            update["escalation"] = "the model declined to answer"
        elif reply.stop_reason == "max_tokens":
            update["escalation"] = "the model's answer was cut off"
        elif not reply.tool_uses:
            nudge = "Continue with the tools, or call submit_diagnosis to finish."
            update["messages"].append({"role": "user", "content": [text_block(nudge)]})
        return update

    def after_investigate(state: AgentState) -> str:
        if state.get("escalation"):
            return "escalate"
        last = state["messages"][-1]
        return "act" if last["role"] == "assistant" else "investigate"

    def act(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        seen = set(state["seen_refs"])
        calls = state["tool_calls"]
        attempts = state["diagnosis_attempts"]
        diagnosis: dict[str, Any] | None = None
        unoffered = state["unoffered_tool_calls"]
        results: list[dict[str, Any]] = []
        for block in last["content"]:
            if block.get("type") != "tool_use":
                continue
            call_id, name = block["id"], block["name"]
            if name not in offered:
                unoffered += 1
                results.append(
                    _tool_result(
                        call_id, f"No such tool {name!r}. Available: {sorted(offered)}", True
                    )
                )
            elif diagnosis is not None:
                results.append(
                    _tool_result(call_id, "Not run: a diagnosis was already accepted.", True)
                )
            elif name == SUBMIT:
                attempts += 1
                try:
                    parsed = parse_diagnosis(block["input"])
                    if parsed.root_cause != UNKNOWN and not parsed.evidence:
                        raise ToolInputError("cite at least one evidence record")
                    unseen = [r for r in parsed.evidence if r not in seen]
                    if unseen:
                        raise ToolInputError(
                            f"you cited records you have not seen: {unseen}. "
                            "Look them up with a tool first, or drop them."
                        )
                except ToolInputError as exc:
                    results.append(_tool_result(call_id, f"Diagnosis rejected: {exc}", True))
                else:
                    diagnosis = parsed.model_dump()
                    results.append(_tool_result(call_id, "Diagnosis recorded."))
            elif calls >= budgets.max_tool_calls:
                results.append(
                    _tool_result(call_id, "Tool budget used up. Call submit_diagnosis now.", True)
                )
            else:
                calls += 1
                try:
                    result = run_read_tool(services.tools, name, block["input"])
                except ToolInputError as exc:
                    results.append(_tool_result(call_id, str(exc), True))
                else:
                    seen |= collect_refs(result)
                    results.append(_tool_result(call_id, result))
        update: dict[str, Any] = {
            "messages": [*state["messages"], _result_message(results)],
            "seen_refs": sorted(seen),
            "tool_calls": calls,
            "unoffered_tool_calls": unoffered,
            "diagnosis_attempts": attempts,
            "diagnosis": diagnosis,
        }
        if diagnosis is None and attempts >= budgets.max_diagnosis_attempts:
            update["escalation"] = f"no valid diagnosis after {attempts} attempts"
        return update

    def after_act(state: AgentState) -> str:
        if state.get("diagnosis") is not None:
            return "classify"
        return "escalate" if state.get("escalation") else "investigate"

    # -- classification and proposal (code, not the model) ------------------------------
    def classify(state: AgentState) -> dict[str, Any]:
        diagnosis = state["diagnosis"] or {}
        if diagnosis.get("root_cause") == UNKNOWN:
            return {"escalation": "the evidence did not settle a root cause"}
        return {}

    def after_classify(state: AgentState) -> str:
        return "escalate" if state.get("escalation") else "propose"

    def propose(state: AgentState) -> dict[str, Any]:
        case = state["case"] or {}
        diagnosis = state["diagnosis"] or {}
        if case["kind"] == DiscrepancyKind.LEDGER_VS_ORDERS.value:
            kind, delta = FixKind.LEDGER_CORRECTION.value, -int(case["delta"])
        elif case["kind"] == DiscrepancyKind.COUNTER_VS_LEDGER.value:
            kind, delta = FixKind.COUNTER_SYNC.value, 0
        else:
            return {"escalation": "no automatic fix exists for this kind of discrepancy"}
        cited = ", ".join(diagnosis["evidence"])
        reason = f"{diagnosis['root_cause']} (agent diagnosis; evidence {cited})"
        try:
            stored = services.tools.propose_fix(
                case["discrepancy_id"], kind, case["item_id"], reason, diagnosis["evidence"], delta
            )
        except ToolInputError as exc:
            return {"escalation": f"proposal refused by the guards: {exc}"}
        services.say(f"proposal {stored['proposal_id']} filed for {case['discrepancy_id']}")
        return {
            "proposal": {
                "proposal_id": stored["proposal_id"],
                "kind": kind,
                "delta": delta,
                "reason": reason,
            }
        }

    def after_propose(state: AgentState) -> str:
        return "escalate" if state.get("escalation") else "approval"

    # -- human gate, privileged apply, verification -------------------------------------
    def approval(state: AgentState) -> dict[str, Any]:
        case = state["case"] or {}
        diagnosis = state["diagnosis"] or {}
        proposal = state["proposal"] or {}
        answer = interrupt(
            {
                "run_id": state.get("run_id"),
                "proposal_id": proposal["proposal_id"],
                "discrepancy_id": case["discrepancy_id"],
                "item_id": case["item_id"],
                "discrepancy_delta": case["delta"],
                "fix_kind": proposal["kind"],
                "correction": proposal["delta"],
                "root_cause": diagnosis["root_cause"],
                "explanation": diagnosis["explanation"],
                "evidence": diagnosis["evidence"],
            }
        )
        return {"decision": answer}

    def apply(state: AgentState) -> dict[str, Any]:
        proposal = state["proposal"] or {}
        answer = state.get("decision")
        verdict = answer.get("decision") if isinstance(answer, dict) else None
        by = str(answer.get("by", "unknown"))[:80] if isinstance(answer, dict) else "unknown"
        proposal_id = int(proposal["proposal_id"])
        try:
            if verdict == "approve":
                if approve_proposal(services.admin_engine, proposal_id, by, services.clock()):
                    return {"applied": True}
                note = "the data changed before approval; the proposal was marked stale"
                return {"outcome": _outcome(state, Status.STALE, note)}
            # Anything that is not an explicit approval is a rejection: fail closed.
            reject_proposal(services.admin_engine, proposal_id, by, services.clock())
            return {"outcome": _outcome(state, Status.REJECTED, f"rejected by {by}")}
        except ProposalError as exc:
            return {"outcome": _outcome(state, Status.ESCALATED, f"could not apply: {exc}")}

    def after_apply(state: AgentState) -> str:
        return "verify" if state.get("applied") else "record"

    def verify(state: AgentState) -> dict[str, Any]:
        case = state["case"] or {}
        before = set(state["open_ids"])
        after = {d.id for d in services.detect()}
        still_there = case["discrepancy_id"] in after
        new = sorted(after - before)
        if not still_there and not new:
            status, note = Status.VERIFIED, "the reconciler no longer reports it, and nothing new"
        else:
            status = Status.VERIFICATION_FAILED
            note = ("still reported. " if still_there else "") + (
                f"new discrepancies: {new}" if new else ""
            )
        services.say(f"{case['discrepancy_id']}: {status.value}")
        return {"outcome": _outcome(state, status, note.strip()), "open_ids": sorted(after)}

    # -- closing a case -------------------------------------------------------------------
    def escalate(state: AgentState) -> dict[str, Any]:
        reason = state.get("escalation") or "unspecified"
        services.say(f"{(state.get('case') or {}).get('discrepancy_id')}: ESCALATED ({reason})")
        return {"outcome": _outcome(state, Status.ESCALATED, reason)}

    def record(state: AgentState) -> dict[str, Any]:
        outcomes = [*state["outcomes"], state["outcome"]]
        return {**_CASE_RESET, "outcomes": outcomes}

    def after_pick(state: AgentState) -> str:
        return "investigate" if state.get("case") else END

    graph: StateGraph[AgentState, Any, Any, Any] = StateGraph(AgentState)
    graph.add_node("triage", triage)
    graph.add_node("pick", pick)
    graph.add_node("investigate", investigate)
    graph.add_node("act", act)
    graph.add_node("classify", classify)
    graph.add_node("propose", propose)
    graph.add_node("approval", approval)
    graph.add_node("apply", apply)
    graph.add_node("verify", verify)
    graph.add_node("escalate", escalate)
    graph.add_node("record", record)

    graph.add_edge(START, "triage")
    graph.add_edge("triage", "pick")
    graph.add_conditional_edges("pick", after_pick, ["investigate", END])
    graph.add_conditional_edges(
        "investigate", after_investigate, ["act", "investigate", "escalate"]
    )
    graph.add_conditional_edges("act", after_act, ["classify", "investigate", "escalate"])
    graph.add_conditional_edges("classify", after_classify, ["propose", "escalate"])
    graph.add_conditional_edges("propose", after_propose, ["approval", "escalate"])
    graph.add_edge("approval", "apply")
    graph.add_conditional_edges("apply", after_apply, ["verify", "record"])
    graph.add_edge("verify", "record")
    graph.add_edge("escalate", "record")
    graph.add_edge("record", "pick")
    return graph.compile(checkpointer=InMemorySaver())
