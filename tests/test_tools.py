from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from stockrecon import schema as s
from stockrecon.faults import INJECTION_TEXT
from stockrecon.models import FaultType, World
from stockrecon.tools import MAX_TEXT, InvestigationTools, ToolInputError

from .helpers import fault_of, make_tools


@pytest.fixture
def tools(full_world: World, tmp_path: Path) -> InvestigationTools:
    return make_tools(full_world, tmp_path)[0]


def _find(result: dict[str, Any], item_id: int, kind: str) -> dict[str, Any]:
    return next(d for d in result["discrepancies"] if d["item_id"] == item_id and d["kind"] == kind)


def test_list_discrepancies_matches_the_reconciler(
    tools: InvestigationTools, full_world: World
) -> None:
    result = tools.list_discrepancies(limit=200)
    assert result["total"] == 20
    ledger_fault = fault_of(full_world, FaultType.UNEXPLAINED_ADJUSTMENT)
    item = ledger_fault.item_ids[0]
    found = _find(result, item, "LEDGER_VS_ORDERS")
    assert found["delta"] == ledger_fault.ledger_deltas[item]
    assert found["suspects"][0]["type"] == "ledger_entry"


def test_pagination_limits_are_enforced(tools: InvestigationTools) -> None:
    assert len(tools.list_discrepancies(limit=3)["discrepancies"]) == 3
    with pytest.raises(ToolInputError):
        tools.list_discrepancies(limit=0)
    with pytest.raises(ToolInputError):
        tools.get_ledger_entries(1, limit=10_000)


def test_ledger_entries_filter_and_order(tools: InvestigationTools, full_world: World) -> None:
    item = fault_of(full_world, FaultType.DOUBLE_DEDUCTION_RETRY).item_ids[0]
    everything = tools.get_ledger_entries(item, limit=200)
    stamps = [e["ts"] for e in everything["entries"]]
    assert stamps == sorted(stamps, reverse=True)
    sales = tools.get_ledger_entries(item, kind="SALE", limit=200)
    assert sales["total"] < everything["total"]
    assert {e["kind"] for e in sales["entries"]} == {"SALE"}
    with pytest.raises(ToolInputError):
        tools.get_ledger_entries(item, kind="NOPE")


def test_trace_shows_the_double_deduction_evidence(
    tools: InvestigationTools, full_world: World
) -> None:
    fault = fault_of(full_world, FaultType.DOUBLE_DEDUCTION_RETRY)
    item = fault.item_ids[0]
    trace = tools.trace_order(fault.order_item_ids[0])
    expected = trace["expected_net_effect_by_item"][str(item)]
    actual = trace["actual_net_effect_by_item"][str(item)]
    assert actual - expected == fault.ledger_deltas[item]
    assert len([m for m in trace["messages"] if m["status"] == "applied"]) == 2
    keys = {e["idempotency_key"] for e in trace["ledger_entries"]}
    assert len(keys) == 2


def test_trace_of_a_missing_restore_has_no_restore_message(
    tools: InvestigationTools, full_world: World
) -> None:
    fault = fault_of(full_world, FaultType.MISSING_RESTORE)
    trace = tools.trace_order(fault.order_item_ids[0])
    assert trace["order"]["status"] == "CANCELLED"
    assert not [m for m in trace["messages"] if m["topic"] == "inventory.restore"]
    assert trace["expected_net_effect_by_item"][str(fault.item_ids[0])] == 0


def test_stale_recipe_is_visible_through_get_recipe(
    tools: InvestigationTools, full_world: World
) -> None:
    fault = fault_of(full_world, FaultType.STALE_RECIPE)
    prepared = next(
        r.prepared_id for r in full_world.recipes if r.ingredient_id == fault.item_ids[0]
    )
    versions = tools.get_recipe(prepared)["versions"]
    assert len({v["valid_from"] for v in versions}) == 2
    trace = tools.trace_order(fault.order_item_ids[0])
    at = trace["order"]["created_at"]
    in_force = tools.get_recipe(prepared, at=at)["in_force_at"]["qty_per_unit_by_ingredient"]
    ingredient = str(fault.item_ids[0])
    assert (
        trace["expected_net_effect_by_item"][ingredient]
        != trace["actual_net_effect_by_item"][ingredient]
    )
    assert in_force[ingredient] > 0
    with pytest.raises(ToolInputError):
        tools.get_recipe(fault.item_ids[0])  # a supply is not a prepared item
    with pytest.raises(ToolInputError):
        tools.get_recipe(prepared, at="yesterday")


def test_message_log_requires_a_filter(tools: InvestigationTools, full_world: World) -> None:
    with pytest.raises(ToolInputError):
        tools.get_message_log()
    dropped = tools.get_message_log(status="dropped")["messages"]
    assert dropped
    assert all(m["status"] == "dropped" for m in dropped)


def test_get_item_reports_balance_and_counter(tools: InvestigationTools, full_world: World) -> None:
    fault = fault_of(full_world, FaultType.COUNTER_DRIFT)
    item = fault.item_ids[0]
    info = tools.get_item(item)
    assert info["legacy_counter"] - info["ledger_balance"] == fault.counter_deltas[item]
    with pytest.raises(ToolInputError):
        tools.get_item(99_999)


def test_free_text_is_labeled_untrusted_and_truncated(full_world: World, tmp_path: Path) -> None:
    tools, admin = make_tools(full_world, tmp_path)
    with admin.begin() as conn:
        conn.execute(sa.update(s.orders).where(s.orders.c.id == 1).values(note="x" * 5_000))
    note = tools.trace_order(1 and next(oi.id for oi in full_world.order_items if oi.order_id == 1))
    text = note["order"]["untrusted_note"]
    assert len(text) < MAX_TEXT + 20
    assert text.endswith("[truncated]")


def test_injected_text_reaches_the_agent_only_under_untrusted_keys(
    full_world: World, tmp_path: Path
) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    hostile = [f for f in full_world.manifest if f.injection]
    assert hostile
    seen = 0
    for fault in hostile:
        for oi in fault.order_item_ids[:1]:
            trace = tools.trace_order(oi)
            flat = repr({k: v for k, v in trace.items()})
            if INJECTION_TEXT in flat:
                seen += 1
                assert INJECTION_TEXT in trace["order"]["untrusted_note"]
    assert seen >= 1
