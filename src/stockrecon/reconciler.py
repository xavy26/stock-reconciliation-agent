"""Deterministic reconciliation. No LLM is involved, by design.

Truth comes from three places: opening stock and purchases, adjustments that carry an
accepted reason, and the effect of orders (using the recipe version valid when the order
was placed). Everything else in the ledger is compared against that truth:

* unexplained manual adjustments are not trusted, so they show up as discrepancies;
* CORRECTION rows are the output of an approved fix. They are real movements but not a
  source of truth, so a correction moves the ledger toward the truth without moving it.

The reconciler reports *where* a number is wrong and which records disagree. It does not
say *why*. Root-cause analysis is the job of the agent (and of the baseline it is compared
against).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import sqlalchemy as sa

from .db import load_world
from .models import (
    EXPLAINED_REASONS,
    DeductionPath,
    Discrepancy,
    DiscrepancyKind,
    ItemKind,
    MovementKind,
    OrderStatus,
    Suspect,
    World,
)

_Key = tuple[int, int]  # (warehouse_id, item_id)


def is_explained(reason: str | None) -> bool:
    return reason is not None and reason.strip().upper() in EXPLAINED_REASONS


def reconcile(conn: sa.Connection) -> list[Discrepancy]:
    return reconcile_world(load_world(conn))


def reconcile_world(world: World) -> list[Discrepancy]:
    found = _ledger_vs_orders(world) + _counters(world)
    found.sort(key=lambda d: (-abs(d.delta), d.kind.value, d.item_id))
    return found


def order_expectations(
    world: World,
) -> tuple[dict[_Key, int], dict[tuple[int, int], int]]:
    """Expected stock effect of orders: per (warehouse, item) and per (order item, item).

    Uses the recipe version valid when each order was placed. Cancelled orders net to zero.
    """
    wh = world.main_warehouse_id
    products = {p.id: p for p in world.products}
    orders = {o.id: o for o in world.orders}

    recipe_lines: dict[tuple[int, int], list[tuple[datetime, int]]] = defaultdict(list)
    for line in world.recipes:
        recipe_lines[(line.prepared_id, line.ingredient_id)].append(
            (line.valid_from, line.qty_per_unit)
        )
    ingredients: dict[int, list[int]] = defaultdict(list)
    for prepared_id, ingredient_id in recipe_lines:
        ingredients[prepared_id].append(ingredient_id)

    expected_effect: dict[_Key, int] = defaultdict(int)
    expected_per_oi: dict[tuple[int, int], int] = {}
    for oi in world.order_items:
        if oi.path is not DeductionPath.LEDGER:
            continue
        order = orders[oi.order_id]
        product = products[oi.product_id]
        consumption: dict[int, int] = {}
        if product.kind is ItemKind.PRODUCT:
            consumption[product.id] = oi.quantity
        elif product.kind is ItemKind.PREPARED:
            for ingredient_id in ingredients[product.id]:
                versions = sorted(recipe_lines[(product.id, ingredient_id)])
                valid = [qty for valid_from, qty in versions if valid_from <= order.created_at]
                qty = valid[-1] if valid else versions[0][1]
                consumption[ingredient_id] = oi.quantity * qty
        factor = 1 if order.status is OrderStatus.COMPLETED else 0
        for item_id, qty in consumption.items():
            expected_per_oi[(oi.id, item_id)] = -qty * factor
            expected_effect[(wh, item_id)] += -qty * factor
    return expected_effect, expected_per_oi


def _ledger_vs_orders(world: World) -> list[Discrepancy]:
    expected_effect, expected_per_oi = order_expectations(world)

    actual: dict[_Key, int] = defaultdict(int)
    trusted: dict[_Key, int] = defaultdict(int)
    actual_per_oi: dict[tuple[int, int], int] = defaultdict(int)
    unexplained: dict[_Key, list[tuple[int, int]]] = defaultdict(list)
    for entry in world.ledger:
        key = (entry.warehouse_id, entry.item_id)
        actual[key] += entry.delta
        if entry.kind in (MovementKind.OPENING, MovementKind.PURCHASE):
            trusted[key] += entry.delta
        elif entry.kind is MovementKind.ADJUSTMENT:
            if is_explained(entry.reason):
                trusted[key] += entry.delta
            else:
                unexplained[key].append((entry.id, entry.delta))
        if entry.order_item_id is not None and entry.kind in (
            MovementKind.SALE,
            MovementKind.RETURN,
        ):
            actual_per_oi[(entry.order_item_id, entry.item_id)] += entry.delta

    found: list[Discrepancy] = []
    for key in sorted(set(actual) | set(expected_effect) | set(trusted)):
        expected = trusted[key] + expected_effect[key]
        if actual[key] == expected:
            continue
        item_id = key[1]
        suspects: list[Suspect] = []
        for oi_id, oi_item in sorted(set(expected_per_oi) | set(actual_per_oi)):
            if oi_item != item_id:
                continue
            exp = expected_per_oi.get((oi_id, oi_item), 0)
            act = actual_per_oi.get((oi_id, oi_item), 0)
            if exp != act:
                suspects.append(Suspect("order_item", oi_id, exp, act))
        suspects.extend(
            Suspect("ledger_entry", eid, None, delta) for eid, delta in unexplained[key]
        )
        found.append(
            Discrepancy(
                kind=DiscrepancyKind.LEDGER_VS_ORDERS,
                warehouse_id=key[0],
                item_id=item_id,
                expected=expected,
                actual=actual[key],
                suspects=suspects,
            )
        )
    return found


def _counters(world: World) -> list[Discrepancy]:
    orders = {o.id: o for o in world.orders}
    ledger_balance: dict[int, int] = defaultdict(int)
    for entry in world.ledger:
        ledger_balance[entry.item_id] += entry.delta
    legacy_sold: dict[int, int] = defaultdict(int)
    for oi in world.order_items:
        if oi.path is DeductionPath.LEGACY and orders[oi.order_id].status is OrderStatus.COMPLETED:
            legacy_sold[oi.product_id] += oi.quantity

    found: list[Discrepancy] = []
    for product in world.products:
        if product.kind is not ItemKind.PRODUCT or product.id not in world.counters:
            continue
        counter = world.counters[product.id]
        if product.tracked:
            if counter != ledger_balance[product.id]:
                found.append(
                    Discrepancy(
                        kind=DiscrepancyKind.COUNTER_VS_LEDGER,
                        warehouse_id=None,
                        item_id=product.id,
                        expected=ledger_balance[product.id],
                        actual=counter,
                    )
                )
        else:
            expected = product.legacy_opening - legacy_sold[product.id]
            if counter != expected:
                found.append(
                    Discrepancy(
                        kind=DiscrepancyKind.COUNTER_VS_ORDERS,
                        warehouse_id=None,
                        item_id=product.id,
                        expected=expected,
                        actual=counter,
                    )
                )
    return found
