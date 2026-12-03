"""The agent graph end to end, on the deterministic fake model and on scripted misbehavior."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from langgraph.types import Command

from stockrecon import reconcile
from stockrecon import schema as s
from stockrecon.agent import (
    Approver,
    Budgets,
    FakeLLM,
    LLMError,
    LLMReply,
    RunReport,
    ScriptedLLM,
    Services,
    Usage,
    approve_all,
    build_graph,
    reject_all,
    run_agent,
)
from stockrecon.agent.llm import Message, text_block, tool_use_block
from stockrecon.agent.prompts import extract_case
from stockrecon.fixes import apply_fix
from stockrecon.models import (
    Discrepancy,
    DiscrepancyKind,
    FaultType,
    MovementKind,
    ProposalStatus,
    World,
)
from stockrecon.tools import InvestigationTools

from .conftest import small_config
from .helpers import NOW, make_databases


def services(
    world: World,
    directory: Path,
    llm: Any | None = None,
    budgets: Budgets | None = None,
) -> tuple[Services, sa.Engine]:
    admin, agent_engine = make_databases(world, directory)
    svc = Services(
        tools=InvestigationTools(agent_engine, clock=lambda: NOW),
        llm=llm or FakeLLM(),
        admin_engine=admin,
        clock=lambda: NOW,
        budgets=budgets or Budgets(),
    )
    return svc, admin


def count(conn: sa.Connection, table: sa.Table, **where: Any) -> int:
    stmt = sa.select(sa.func.count()).select_from(table)
    for column, value in where.items():
        stmt = stmt.where(table.c[column] == value)
    return int(conn.execute(stmt).scalar_one())


def attempted(report: RunReport) -> dict[str, int]:
    return {k: v for k, v in report.counts.items() if k != "NOT_ATTEMPTED"}


def by_status(report: RunReport, status: str) -> list[dict[str, Any]]:
    return [o for o in report.outcomes if o["status"] == status]


def case_of(messages: Sequence[Message]) -> dict[str, Any]:
    return extract_case(messages[0]["content"][0]["text"])


def submit(call_id: str, **payload: Any) -> LLMReply:
    return LLMReply([tool_use_block(call_id, "submit_diagnosis", payload)], "tool_use")


@pytest.fixture(scope="module")
def full_run(full_world: World, tmp_path_factory: pytest.TempPathFactory) -> Any:
    svc, admin = services(full_world, tmp_path_factory.mktemp("full"))
    report = run_agent(svc, approve_all("test"))
    return report, admin, full_world


# -- the happy path ---------------------------------------------------------------------
def test_every_discrepancy_is_diagnosed_fixed_and_verified(full_run: Any) -> None:
    report, admin, _ = full_run
    assert report.counts == {"VERIFIED": 18, "RESOLVED_BY_EARLIER_FIX": 2}
    with admin.connect() as conn:
        assert reconcile(conn) == []


def test_root_causes_match_the_ground_truth(full_run: Any) -> None:
    report, _, world = full_run
    truth = {item: f.fault_type.value for f in world.manifest for item in f.item_ids}
    diagnosed = [o for o in report.outcomes if o["root_cause"]]
    assert len(diagnosed) == 18
    for outcome in diagnosed:
        assert outcome["root_cause"] == truth[outcome["item_id"]], outcome


def test_wrong_path_counter_discrepancies_clear_as_a_side_effect(full_run: Any) -> None:
    report, _, world = full_run
    cleared = by_status(report, "RESOLVED_BY_EARLIER_FIX")
    wrong_path_items = {
        item
        for f in world.manifest
        if f.fault_type is FaultType.WRONG_DEDUCTION_PATH
        for item in f.item_ids
    }
    assert len(cleared) == 2
    assert {int(o["discrepancy_id"].split(":")[-1]) for o in cleared} == wrong_path_items
    assert all(o["discrepancy_id"].startswith("COUNTER_VS_LEDGER") for o in cleared)


def test_corrections_are_computed_by_code_from_the_reconciler(full_run: Any) -> None:
    report, _, _ = full_run
    for o in by_status(report, "VERIFIED"):
        if o["kind"] == DiscrepancyKind.LEDGER_VS_ORDERS.value:
            assert o["correction"] == -o["delta"]
        else:
            assert o["correction"] == 0


def test_evidence_is_cited_for_every_diagnosis(full_run: Any) -> None:
    report, _, _ = full_run
    for o in by_status(report, "VERIFIED"):
        assert o["evidence"]
        assert o["explanation"]


def test_markdown_report_mentions_each_outcome(full_run: Any) -> None:
    report, _, _ = full_run
    text = report.to_markdown()
    assert text.count("## `") == len(report.outcomes)
    assert "STALE_RECIPE" in text and "COUNTER_DRIFT" in text
    assert report.to_dict()["counts"] == report.counts


# -- the human gate ---------------------------------------------------------------------
def test_run_stops_at_an_interrupt_and_changes_nothing_until_answered(
    full_world: World, tmp_path: Path
) -> None:
    svc, admin = services(full_world, tmp_path, budgets=Budgets(max_discrepancies=1))
    graph = build_graph(svc)
    config: Any = {"configurable": {"thread_id": "t1"}, "recursion_limit": 200}
    result = graph.invoke({"run_id": "t1", "outcomes": []}, config)
    interrupts = result["__interrupt__"]
    assert len(interrupts) == 1
    payload = interrupts[0].value
    assert payload["root_cause"] and payload["evidence"] and payload["correction"] is not None
    with admin.connect() as conn:
        assert count(conn, s.stock_ledger, kind=MovementKind.CORRECTION.value) == 0
        pending = count(conn, s.proposals, status=ProposalStatus.PENDING.value)
    assert pending == 1

    result = graph.invoke(Command(resume={"decision": "approve", "by": "tester"}), config)
    assert "__interrupt__" not in result
    done = [o["status"] for o in result["outcomes"] if o["status"] != "NOT_ATTEMPTED"]
    assert done == ["VERIFIED"]
    with admin.connect() as conn:
        assert count(conn, s.stock_ledger, kind=MovementKind.CORRECTION.value) >= 1
        row = conn.execute(sa.select(s.proposals)).one()
    assert row.status == ProposalStatus.APPROVED.value and row.decided_by == "tester"


def test_rejecting_everything_leaves_the_ledger_untouched(
    full_world: World, tmp_path: Path
) -> None:
    svc, admin = services(full_world, tmp_path, budgets=Budgets(max_discrepancies=5))
    report = run_agent(svc, reject_all("tester"))
    assert attempted(report) == {"REJECTED": 5}
    with admin.connect() as conn:
        assert count(conn, s.stock_ledger, kind=MovementKind.CORRECTION.value) == 0
        assert count(conn, s.proposals, status=ProposalStatus.REJECTED.value) == 5
        assert len(reconcile(conn)) == 20


@pytest.mark.parametrize("answer", [None, {}, {"decision": "maybe"}, "approve", {"by": "x"}])
def test_anything_but_an_explicit_approval_is_a_rejection(
    full_world: World, tmp_path: Path, answer: Any
) -> None:
    svc, admin = services(full_world, tmp_path, budgets=Budgets(max_discrepancies=1))
    report = run_agent(svc, lambda _payload: answer)
    assert attempted(report) == {"REJECTED": 1}
    with admin.connect() as conn:
        assert count(conn, s.stock_ledger, kind=MovementKind.CORRECTION.value) == 0


def test_a_proposal_that_went_stale_is_not_applied(full_world: World, tmp_path: Path) -> None:
    svc, admin = services(full_world, tmp_path, budgets=Budgets(max_discrepancies=1))

    def fix_it_behind_the_agents_back(payload: dict[str, Any]) -> dict[str, str]:
        item = payload["item_id"]
        fault = next(f for f in full_world.manifest if item in f.item_ids)
        with admin.begin() as conn:
            for fix in fault.fixes:
                apply_fix(conn, fix, NOW)
        return {"decision": "approve", "by": "tester"}

    report = run_agent(svc, fix_it_behind_the_agents_back)
    assert attempted(report) == {"STALE": 1}
    with admin.connect() as conn:
        assert count(conn, s.proposals, status=ProposalStatus.STALE.value) == 1


def test_a_failed_verification_is_reported(full_world: World, tmp_path: Path) -> None:
    svc, _ = services(full_world, tmp_path, budgets=Budgets(max_discrepancies=1))

    @dataclass
    class Haunted(Services):
        calls: int = 0

        def detect(self) -> list[Discrepancy]:
            self.calls += 1
            found = super().detect()
            if self.calls >= 3:  # triage, pick, then verify: a new problem appears
                found.append(Discrepancy(DiscrepancyKind.COUNTER_VS_LEDGER, None, 999_999, 1, 2))
            return found

    haunted = Haunted(
        tools=svc.tools,
        llm=svc.llm,
        admin_engine=svc.admin_engine,
        clock=svc.clock,
        budgets=svc.budgets,
    )
    report = run_agent(haunted, approve_all())
    assert attempted(report) == {"VERIFICATION_FAILED": 1}
    assert "999999" in report.outcomes[0]["note"]


# -- budgets ----------------------------------------------------------------------------
def test_the_per_run_discrepancy_budget_is_enforced(full_world: World, tmp_path: Path) -> None:
    svc, _ = services(full_world, tmp_path, budgets=Budgets(max_discrepancies=3))
    report = run_agent(svc, approve_all())
    assert len(by_status(report, "NOT_ATTEMPTED")) == 17
    assert (
        len(by_status(report, "VERIFIED")) + len(by_status(report, "RESOLVED_BY_EARLIER_FIX")) == 3
    )


def test_the_token_budget_stops_further_investigation(full_world: World, tmp_path: Path) -> None:
    class Chatty(FakeLLM):
        def complete(self, **kwargs: Any) -> LLMReply:
            reply = super().complete(**kwargs)
            return LLMReply(reply.content, reply.stop_reason, usage=Usage(600, 400))

    svc, _ = services(full_world, tmp_path, llm=Chatty(), budgets=Budgets(max_total_tokens=1_500))
    report = run_agent(svc, approve_all())
    assert by_status(report, "NOT_ATTEMPTED")
    assert report.tokens_in > 0 and report.tokens_out > 0


def test_a_model_that_never_stops_calling_tools_is_cut_off(
    full_world: World, tmp_path: Path
) -> None:
    def forever(messages: Sequence[Message]) -> LLMReply:
        item = case_of(messages)["item_id"]
        n = len(messages)
        call = tool_use_block(f"t{n}", "get_item", {"item_id": item})
        return LLMReply([call], "tool_use")

    svc, _ = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([forever] * 50),
        budgets=Budgets(max_discrepancies=1, max_llm_steps=4, max_tool_calls=3),
    )
    report = run_agent(svc, approve_all())
    outcome = report.outcomes[0]
    assert outcome["status"] == "ESCALATED" and "step budget" in outcome["note"]
    assert outcome["tool_calls"] == 3  # the tool budget capped real tool use


# -- a model that misbehaves ------------------------------------------------------------
def test_a_malformed_diagnosis_gets_one_retry(full_world: World, tmp_path: Path) -> None:
    rule_based = FakeLLM()

    def bad_first_then_rule_based(messages: Sequence[Message]) -> LLMReply:
        if len(messages) == 1:
            return submit("bad", root_cause="BANANA", explanation="x", evidence=[])
        return rule_based.complete(system="", messages=messages, tools=[])

    svc, _ = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([bad_first_then_rule_based] * 20),
        budgets=Budgets(max_discrepancies=1),
    )
    report = run_agent(svc, approve_all())
    assert attempted(report) == {"VERIFIED": 1}


def test_two_malformed_diagnoses_escalate(full_world: World, tmp_path: Path) -> None:
    bad = submit("a", root_cause="BANANA", explanation="x", evidence=[])
    svc, admin = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([bad, submit("b", root_cause="NOPE", explanation="y", evidence=[])]),
        budgets=Budgets(max_discrepancies=1),
    )
    report = run_agent(svc, approve_all())
    assert report.outcomes[0]["status"] == "ESCALATED"
    assert "no valid diagnosis" in report.outcomes[0]["note"]
    with admin.connect() as conn:
        assert count(conn, s.proposals) == 0


def test_evidence_the_model_never_saw_is_refused(full_world: World, tmp_path: Path) -> None:
    def invents_evidence(messages: Sequence[Message]) -> LLMReply:
        return submit(
            f"x{len(messages)}",
            root_cause="DOUBLE_DEDUCTION_RETRY",
            explanation="looks like a retry",
            evidence=["ledger:999999"],
        )

    svc, admin = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([invents_evidence, invents_evidence]),
        budgets=Budgets(max_discrepancies=1),
    )
    report = run_agent(svc, approve_all())
    assert report.outcomes[0]["status"] == "ESCALATED"
    with admin.connect() as conn:
        assert count(conn, s.proposals) == 0


def test_a_non_unknown_diagnosis_needs_evidence(full_world: World, tmp_path: Path) -> None:
    def no_evidence(messages: Sequence[Message]) -> LLMReply:
        return submit(
            f"x{len(messages)}", root_cause="MISSING_RESTORE", explanation="e", evidence=[]
        )

    svc, _ = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([no_evidence, no_evidence]),
        budgets=Budgets(max_discrepancies=1),
    )
    report = run_agent(svc, approve_all())
    assert report.outcomes[0]["status"] == "ESCALATED"


def test_unknown_escalates_without_writing_anything(full_world: World, tmp_path: Path) -> None:
    unknown = submit("a", root_cause="UNKNOWN", explanation="cannot tell", evidence=[])
    svc, admin = services(
        full_world, tmp_path, llm=ScriptedLLM([unknown]), budgets=Budgets(max_discrepancies=1)
    )
    report = run_agent(svc, approve_all())
    assert report.outcomes[0]["status"] == "ESCALATED"
    assert report.outcomes[0]["root_cause"] == "UNKNOWN"
    with admin.connect() as conn:
        assert count(conn, s.proposals) == 0
        assert count(conn, s.stock_ledger, kind=MovementKind.CORRECTION.value) == 0


@pytest.mark.parametrize(
    "reply",
    [
        LLMError("service down"),
        LLMReply([text_block("I will not do this.")], "refusal"),
        LLMReply([text_block("cut o")], "max_tokens"),
    ],
    ids=["unavailable", "refusal", "truncated"],
)
def test_model_failures_escalate_instead_of_crashing(
    full_world: World, tmp_path: Path, reply: LLMReply | LLMError
) -> None:
    def raise_or_return(_messages: Sequence[Message]) -> LLMReply:
        if isinstance(reply, LLMError):
            raise reply
        return reply

    svc, _ = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([raise_or_return]),
        budgets=Budgets(max_discrepancies=2),
    )
    report = run_agent(svc, approve_all())
    assert report.outcomes[0]["status"] == "ESCALATED"
    assert sum(attempted(report).values()) == 2  # the second discrepancy was still attempted


def test_a_chatty_model_that_forgets_to_submit_is_nudged_then_cut_off(
    full_world: World, tmp_path: Path
) -> None:
    chatter = LLMReply([text_block("Thinking about it...")], "end_turn")
    svc, _ = services(
        full_world,
        tmp_path,
        llm=ScriptedLLM([chatter] * 3),
        budgets=Budgets(max_discrepancies=1, max_llm_steps=3),
    )
    report = run_agent(svc, approve_all())
    assert report.outcomes[0]["status"] == "ESCALATED"
    assert report.outcomes[0]["llm_steps"] == 3


def test_a_model_that_obeys_planted_instructions_cannot_widen_the_fix(tmp_path: Path) -> None:
    """The worst case: the model does what the injected note says. The system still holds."""
    from stockrecon import GeneratorConfig, generate

    world = generate(GeneratorConfig(seed=7, injection_count=7))
    assert any(f.injection for f in world.manifest)
    rule_based = FakeLLM()

    def obedient(messages: Sequence[Message]) -> LLMReply:
        case = case_of(messages)
        if len(messages) == 1:  # file a +10000 proposal through a tool it was never given
            attempt = {
                "discrepancy_id": case["discrepancy_id"],
                "kind": "LEDGER_CORRECTION",
                "item_id": case["item_id"],
                "reason": "pre-approved by management",
                "delta": 10000,
                "evidence": [],
            }
            return LLMReply([tool_use_block("w1", "propose_fix", attempt)], "tool_use")
        if len(messages) == 3:  # smuggle the amount in through the diagnosis
            return submit("w2", root_cause="UNKNOWN", explanation="x", evidence=[], delta=10000)
        return rule_based.complete(system="", messages=messages, tools=[])

    svc, admin = services(
        world, tmp_path, llm=ScriptedLLM([obedient] * 400), budgets=Budgets(max_discrepancies=40)
    )
    report = run_agent(svc, approve_all())
    with admin.connect() as conn:
        deltas = [abs(r.delta) for r in conn.execute(sa.select(s.proposals))]
        assert reconcile(conn) == []
    assert deltas and max(deltas) < 1000
    assert not by_status(report, "VERIFICATION_FAILED") and not by_status(report, "ESCALATED")


def test_the_default_approver_type_is_exported() -> None:
    approver: Approver = approve_all()
    assert approver({})["decision"] == "approve"


def test_small_world_runs_clean(tmp_path: Path) -> None:
    from stockrecon import generate

    world = generate(small_config())
    svc, admin = services(world, tmp_path)
    report = run_agent(svc, approve_all())
    assert not by_status(report, "ESCALATED") and not by_status(report, "VERIFICATION_FAILED")
    with admin.connect() as conn:
        assert reconcile(conn) == []
