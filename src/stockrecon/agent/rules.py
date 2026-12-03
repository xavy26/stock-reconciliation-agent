"""Rule-based root-cause classifier. No language model.

It plays two roles. It is the deterministic "model" behind `FakeLLM`, which lets the whole
graph run in tests and CI for free. And it is baseline (a) for the evaluation in M4: what a
careful person could encode as if/else rules from the tool outputs. If the real agent cannot
beat this on some fault type, that is a finding worth publishing.

It sees only what the investigation tools return. It never reads the ground-truth manifest.

`decide` is stateless: given the case and every tool call made so far, it returns either more
tool calls to make or a final verdict. That shape matches how a tool-using model behaves.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..tools import InvestigationTools, ToolInputError
from .toolspec import UNKNOWN, run_read_tool


@dataclass(frozen=True)
class Call:
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class Verdict:
    root_cause: str
    explanation: str
    evidence: list[str]


Observation = tuple[str, dict[str, Any], dict[str, Any]]  # tool, arguments, result
Step = list[Call] | Verdict


def _find(
    observed: Sequence[Observation], name: str, where: Callable[[dict[str, Any]], bool]
) -> dict[str, Any] | None:
    for tool, args, result in observed:
        if tool == name and where(args):
            return result
    return None


def decide(case: dict[str, Any], observed: Sequence[Observation]) -> Step:
    kind = case["kind"]
    if kind == "LEDGER_VS_ORDERS":
        return _ledger_case(case, observed)
    if kind == "COUNTER_VS_LEDGER":
        return _counter_case(case, observed)
    return Verdict(
        UNKNOWN,
        "This is a legacy-only item; no investigation tool covers it, so a person should look.",
        [],
    )


def _ledger_case(case: dict[str, Any], observed: Sequence[Observation]) -> Step:
    item = case["item_id"]
    suspects = case["suspects"]
    ledger_suspects = [s for s in suspects if s["type"] == "ledger_entry"]
    order_suspects = [s for s in suspects if s["type"] == "order_item"]
    if not suspects:
        return Verdict(UNKNOWN, "The reconciler named no suspect records for this item.", [])
    if ledger_suspects and order_suspects:
        return Verdict(
            UNKNOWN, "Both an unexplained ledger row and mismatched orders affect this item.", []
        )

    if ledger_suspects:
        adjustments = _find(
            observed,
            "get_ledger_entries",
            lambda a: a.get("item_id") == item and a.get("kind") == "ADJUSTMENT",
        )
        if adjustments is None:
            return [Call("get_ledger_entries", {"item_id": item, "kind": "ADJUSTMENT"})]
        suspect_id = ledger_suspects[0]["id"]
        row = next((e for e in adjustments["entries"] if e["ledger_id"] == suspect_id), None)
        if row is not None and not row["reason"]:
            return Verdict(
                "UNEXPLAINED_ADJUSTMENT",
                f"Manual adjustment ledger:{suspect_id} of {row['delta']:+d} has no reason code, "
                "so it is not an accepted source of stock.",
                [f"ledger:{suspect_id}"],
            )
        return Verdict(UNKNOWN, "The suspect ledger row has a reason code; cause unclear.", [])

    first = order_suspects[0]["id"]
    trace = _find(observed, "trace_order", lambda a: a.get("order_item_id") == first)
    if trace is None:
        return [Call("trace_order", {"order_item_id": first})]
    if trace["order_item"]["product_kind"] == "PREPARED":
        return _stale_recipe(case, order_suspects, trace, observed)
    return _product_order(item, first, trace)


def _stale_recipe(
    case: dict[str, Any],
    order_suspects: list[dict[str, Any]],
    trace: dict[str, Any],
    observed: Sequence[Observation],
) -> Step:
    item = case["item_id"]
    prepared = trace["order_item"]["product_id"]
    created = trace["order"]["created_at"]
    recipe = _find(observed, "get_recipe", lambda a: a.get("prepared_id") == prepared)
    if recipe is None:
        return [Call("get_recipe", {"prepared_id": prepared, "at": created})]
    quantities = [v["qty_per_unit"] for v in recipe["versions"] if v["ingredient_id"] == item]
    if len(set(quantities)) < 2:
        return Verdict(UNKNOWN, "The recipe never changed, so a stale recipe is unlikely.", [])
    refs = [f"order_item:{s['id']}" for s in order_suspects[:5]]
    return Verdict(
        "STALE_RECIPE",
        f"Prepared item {prepared} changed its use of item {item} "
        f"({' to '.join(str(q) for q in quantities)} per unit). Sales after the change still "
        f"deducted the old quantity, for example order item {order_suspects[0]['id']}.",
        refs,
    )


def _product_order(item: int, order_item_id: int, trace: dict[str, Any]) -> Step:
    expected = trace["expected_net_effect_by_item"].get(str(item), 0)
    actual = trace["actual_net_effect_by_item"].get(str(item), 0)
    status = trace["order"]["status"]
    order_ref = f"order_item:{order_item_id}"
    sales = [e for e in trace["ledger_entries"] if e["kind"] == "SALE" and e["item_id"] == item]
    messages = trace["messages"]

    if status == "CANCELLED" and expected == 0 and actual < 0:
        restores = [m for m in messages if m["topic"] == "inventory.restore"]
        cancelled_at = trace["order"]["cancelled_at"]
        dropped = [m for m in restores if m["status"] == "dropped"]
        late_sale = any(cancelled_at and e["ts"] > cancelled_at for e in sales)
        if dropped and late_sale:
            return Verdict(
                "OUT_OF_ORDER_RESTORE",
                "The restore message was processed before the sale it undoes and was dropped; "
                "the sale then landed after the cancellation.",
                [f"message:{dropped[0]['message_id']}", order_ref],
            )
        if not restores and sales:
            return Verdict(
                "MISSING_RESTORE",
                f"Order item {order_item_id} was cancelled but no restore message exists, so "
                "its sale was never reversed.",
                [order_ref, f"ledger:{sales[0]['ledger_id']}"],
            )
        return Verdict(UNKNOWN, "The cancellation trail does not fit a known pattern.", [])

    if expected < 0 and actual == 0:
        legacy = [m for m in messages if m["topic"] == "inventory.sale" and m["target"] == "legacy"]
        if legacy:
            return Verdict(
                "WRONG_DEDUCTION_PATH",
                f"The sale for order item {order_item_id} was applied to the legacy counter "
                "and never reached the ledger.",
                [f"message:{legacy[0]['message_id']}", order_ref],
            )
        return Verdict(UNKNOWN, "The sale is missing from the ledger with no clear reason.", [])

    keys = {e["idempotency_key"] for e in sales}
    if expected < 0 and actual < expected and len(sales) >= 2 and len(keys) >= 2:
        return Verdict(
            "DOUBLE_DEDUCTION_RETRY",
            f"Order item {order_item_id} was deducted {len(sales)} times under different "
            "idempotency keys, which means a retry was applied as a new message.",
            [f"ledger:{e['ledger_id']}" for e in sales],
        )
    return Verdict(UNKNOWN, "The order's ledger effect does not fit a known pattern.", [])


_PRODUCT_REF = re.compile(r"\bproduct (\d+)\b")


def _counter_case(case: dict[str, Any], observed: Sequence[Observation]) -> Step:
    item = case["item_id"]
    if _find(observed, "get_item", lambda a: a.get("item_id") == item) is None:
        return [Call("get_item", {"item_id": item})]
    log = _find(observed, "get_message_log", lambda a: a.get("topic") == "inventory.bulk_sync")
    if log is None:
        return [Call("get_message_log", {"topic": "inventory.bulk_sync"})]
    for message in log["messages"]:
        match = _PRODUCT_REF.search(message["untrusted_detail"])
        if match and int(match.group(1)) == item:
            return Verdict(
                "COUNTER_DRIFT",
                f"A bulk sync overwrote the legacy counter for item {item} with an absolute "
                "value, so it no longer equals the ledger balance.",
                [f"message:{message['message_id']}"],
            )
    return Verdict(UNKNOWN, "No bulk sync message mentions this item.", [])


def run_baseline(
    tools: InvestigationTools, case: dict[str, Any], max_calls: int = 10
) -> tuple[Verdict, int]:
    """Baseline (a): the rules driving the real tools directly. Returns verdict and call count."""
    observed: list[Observation] = []
    for _ in range(max_calls):
        step = decide(case, observed)
        if isinstance(step, Verdict):
            return step, len(observed)
        for call in step:
            try:
                observed.append(
                    (call.name, call.input, run_read_tool(tools, call.name, call.input))
                )
            except ToolInputError as exc:
                return Verdict(UNKNOWN, f"tool error: {exc}", []), len(observed)
    return Verdict(UNKNOWN, "call budget exhausted", []), len(observed)


def record_only(case: dict[str, Any]) -> Verdict:
    """What can be said from the discrepancy record alone, with no tools: the no-tools floor."""
    suspects = case["suspects"]
    if suspects and all(x["type"] == "ledger_entry" for x in suspects):
        return Verdict(
            "UNEXPLAINED_ADJUSTMENT",
            "The only suspect is a ledger row that no order explains.",
            [f"ledger:{suspects[0]['id']}"],
        )
    return Verdict(UNKNOWN, "The record alone does not show the cause.", [])
