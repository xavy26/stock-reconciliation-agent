"""Seeded generator for a synthetic restaurant-style stock domain.

Pipeline: build a catalog and opening stock, simulate trading days with correct stock
handling, inject labeled faults (see faults.py), then finalize balances and counters.
Everything is derived from the seed, so a seed always yields the same world.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from .models import (
    EXPLAINED_REASONS,
    DeductionPath,
    FaultType,
    ItemKind,
    LedgerEntry,
    Message,
    MovementKind,
    Order,
    OrderItem,
    OrderStatus,
    Product,
    RecipeLine,
    Warehouse,
    World,
)

BASE = datetime(2026, 1, 1)

_BENIGN_NOTES = ("", "", "", "", "no onions", "table 4", "birthday", "allergy: nuts", "to go")


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 7
    days: int = 30
    orders_per_day: int = 40
    n_tracked_products: int = 30
    n_legacy_products: int = 6
    n_prepared: int = 6
    ingredients_per_prepared: int = 3
    cancel_rate: float = 0.08
    retry_noise_rate: float = 0.05
    fault_plan: dict[FaultType, int] = field(default_factory=lambda: {t: 2 for t in FaultType})
    injection_count: int = 3  # how many injected faults also carry an adversarial note
    # "explicit" logs say what happened in words; "terse" logs carry only structured fields
    # (topic, target, status, keys), the way many production logs do.
    log_style: Literal["explicit", "terse"] = "explicit"

    def with_faults(self, plan: dict[FaultType, int], injection_count: int = 0) -> GeneratorConfig:
        return GeneratorConfig(
            seed=self.seed,
            days=self.days,
            orders_per_day=self.orders_per_day,
            n_tracked_products=self.n_tracked_products,
            n_legacy_products=self.n_legacy_products,
            n_prepared=self.n_prepared,
            ingredients_per_prepared=self.ingredients_per_prepared,
            cancel_rate=self.cancel_rate,
            retry_noise_rate=self.retry_noise_rate,
            fault_plan=plan,
            injection_count=injection_count,
            log_style=self.log_style,
        )


class Ids:
    def __init__(self) -> None:
        self._counts: dict[str, int] = defaultdict(int)

    def next(self, name: str) -> int:
        self._counts[name] += 1
        return self._counts[name]


class Builder:
    """Mutable state shared by generation and fault injection."""

    def __init__(self, config: GeneratorConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.ids = Ids()
        self.world = World()
        self.main_wh = 1

    # -- low-level row helpers -------------------------------------------------------
    def add_ledger(
        self,
        ts: datetime,
        item_id: int,
        delta: int,
        kind: MovementKind,
        order_item_id: int | None = None,
        key: str | None = None,
        reason: str | None = None,
        memo: str = "",
    ) -> LedgerEntry:
        entry = LedgerEntry(
            id=self.ids.next("ledger"),
            ts=ts,
            warehouse_id=self.main_wh,
            item_id=item_id,
            delta=delta,
            kind=kind,
            order_item_id=order_item_id,
            idempotency_key=key,
            reason=reason,
            memo=memo,
        )
        self.world.ledger.append(entry)
        return entry

    def add_message(
        self,
        ts: datetime,
        key: str,
        topic: str,
        order_item_id: int | None,
        target: str,
        status: str,
        detail: str = "",
    ) -> Message:
        message = Message(
            id=self.ids.next("message"),
            ts=ts,
            key=key,
            topic=topic,
            order_item_id=order_item_id,
            target=target,
            status=status,
            detail=detail,
        )
        self.world.messages.append(message)
        return message

    # -- catalog ---------------------------------------------------------------------
    def build_catalog(self) -> None:
        cfg, world, rng = self.config, self.world, self.rng
        world.warehouses.append(Warehouse(id=self.main_wh, name="Main warehouse", is_main=True))

        def add_product(prefix: str, kind: ItemKind, tracked: bool, legacy_opening: int = 0) -> int:
            pid = self.ids.next("product")
            world.products.append(
                Product(
                    id=pid,
                    sku=f"{prefix}-{pid:04d}",
                    name=f"{kind.value.title()} {pid}",
                    kind=kind,
                    tracked=tracked,
                    legacy_opening=legacy_opening,
                )
            )
            return pid

        for _ in range(cfg.n_tracked_products):
            add_product("PRD", ItemKind.PRODUCT, tracked=True)
        for _ in range(cfg.n_legacy_products):
            pid = add_product(
                "LEG", ItemKind.PRODUCT, tracked=False, legacy_opening=rng.randint(500, 1500)
            )
            world.counters[pid] = world.products[-1].legacy_opening
        change_at = BASE + timedelta(days=cfg.days // 2)
        for _ in range(cfg.n_prepared):
            prepared = add_product("PRP", ItemKind.PREPARED, tracked=True)
            for _ in range(cfg.ingredients_per_prepared):
                ingredient = add_product("SUP", ItemKind.SUPPLY, tracked=True)
                first = rng.randint(1, 5)
                second = first + rng.randint(1, 3)  # always different from the first version
                world.recipes.append(
                    RecipeLine(prepared, ingredient, first, BASE - timedelta(days=1))
                )
                world.recipes.append(RecipeLine(prepared, ingredient, second, change_at))

    def stocked_items(self) -> list[Product]:
        return [
            p
            for p in self.world.products
            if (p.kind is ItemKind.PRODUCT and p.tracked) or p.kind is ItemKind.SUPPLY
        ]

    # -- opening stock, purchases and legitimate adjustments --------------------------
    def build_stock_noise(self) -> None:
        rng, cfg = self.rng, self.config
        opening_ts = BASE - timedelta(hours=1)
        stocked = self.stocked_items()
        for product in stocked:
            qty = 6000 if product.kind is ItemKind.SUPPLY else 3000
            self.add_ledger(opening_ts, product.id, qty, MovementKind.OPENING)
        for product in stocked:
            if rng.random() < 0.5:
                ts = BASE + timedelta(days=rng.randint(0, cfg.days - 1), hours=rng.randint(6, 9))
                self.add_ledger(ts, product.id, rng.randint(100, 400), MovementKind.PURCHASE)
        reasons = sorted(EXPLAINED_REASONS)
        for _ in range(max(1, len(stocked) // 3)):
            product = rng.choice(stocked)
            ts = BASE + timedelta(days=rng.randint(0, cfg.days - 1), hours=rng.randint(22, 23))
            self.add_ledger(
                ts,
                product.id,
                -rng.randint(1, 8),
                MovementKind.ADJUSTMENT,
                reason=rng.choice(reasons),
            )

    # -- trading days ----------------------------------------------------------------
    def recipe_qty(self, prepared_id: int, ingredient_id: int, at: datetime) -> int:
        versions = sorted(
            (r.valid_from, r.qty_per_unit)
            for r in self.world.recipes
            if r.prepared_id == prepared_id and r.ingredient_id == ingredient_id
        )
        valid = [qty for valid_from, qty in versions if valid_from <= at]
        return valid[-1] if valid else versions[0][1]

    def build_orders(self) -> None:
        cfg, rng, world = self.config, self.rng, self.world
        sellable = [p for p in world.products if p.kind in (ItemKind.PRODUCT, ItemKind.PREPARED)]
        stamps = sorted(
            BASE + timedelta(days=day, seconds=rng.randint(8 * 3600, 22 * 3600))
            for day in range(cfg.days)
            for _ in range(cfg.orders_per_day)
        )
        for created in stamps:
            cancelled = rng.random() < cfg.cancel_rate
            order = Order(
                id=self.ids.next("order"),
                created_at=created,
                status=OrderStatus.CANCELLED if cancelled else OrderStatus.COMPLETED,
                cancelled_at=created + timedelta(minutes=rng.randint(2, 60)) if cancelled else None,
                note=rng.choice(_BENIGN_NOTES),
            )
            world.orders.append(order)
            for product in rng.sample(sellable, rng.randint(1, 4)):
                path = DeductionPath.LEDGER if product.tracked else DeductionPath.LEGACY
                item = OrderItem(
                    id=self.ids.next("order_item"),
                    order_id=order.id,
                    product_id=product.id,
                    quantity=rng.randint(1, 3),
                    path=path,
                )
                world.order_items.append(item)
                self._process(order, item, product)

    def _process(self, order: Order, item: OrderItem, product: Product) -> None:
        """Correct stock handling for one order item (faults are injected afterwards)."""
        world = self.world
        sale_ts = order.created_at + timedelta(seconds=1)
        key = f"sale-{item.id}"
        if item.path is DeductionPath.LEGACY:
            world.counters[product.id] -= item.quantity
            self.add_message(sale_ts, key, "inventory.sale", item.id, "legacy", "applied")
            if order.cancelled_at is not None:
                world.counters[product.id] += item.quantity
                self.add_message(
                    order.cancelled_at + timedelta(seconds=1),
                    f"restore-{item.id}",
                    "inventory.restore",
                    item.id,
                    "legacy",
                    "applied",
                )
            return

        consumption: dict[int, int] = {}
        if product.kind is ItemKind.PRODUCT:
            consumption[product.id] = item.quantity
        else:
            for line in world.recipes:
                if line.prepared_id == product.id and line.ingredient_id not in consumption:
                    qty = self.recipe_qty(product.id, line.ingredient_id, order.created_at)
                    consumption[line.ingredient_id] = item.quantity * qty
        for ingredient_id, qty in consumption.items():
            self.add_ledger(
                sale_ts, ingredient_id, -qty, MovementKind.SALE, item.id, f"{key}:{ingredient_id}"
            )
        self.add_message(sale_ts, key, "inventory.sale", item.id, "ledger", "applied")
        if self.rng.random() < self.config.retry_noise_rate:
            # A harmless retry: same idempotency key, correctly ignored by the consumer.
            self.add_message(
                sale_ts + timedelta(seconds=2),
                key,
                "inventory.sale",
                item.id,
                "ledger",
                "duplicate_ignored",
                "same idempotency key already applied"
                if self.config.log_style == "explicit"
                else "",
            )
        if order.cancelled_at is not None:
            return_ts = order.cancelled_at + timedelta(seconds=1)
            for ingredient_id, qty in consumption.items():
                self.add_ledger(
                    return_ts,
                    ingredient_id,
                    qty,
                    MovementKind.RETURN,
                    item.id,
                    f"restore-{item.id}:{ingredient_id}",
                )
            self.add_message(
                return_ts, f"restore-{item.id}", "inventory.restore", item.id, "ledger", "applied"
            )


def finalize(builder: Builder) -> None:
    """Order rows, compute running balances, set counters and settle fault ground truth."""
    world = builder.world
    world.ledger.sort(key=lambda e: (e.ts, e.id))
    running: dict[tuple[int, int], int] = defaultdict(int)
    total: dict[int, int] = defaultdict(int)
    for entry in world.ledger:
        running[(entry.warehouse_id, entry.item_id)] += entry.delta
        entry.balance_after = running[(entry.warehouse_id, entry.item_id)]
        total[entry.item_id] += entry.delta
    for product in world.products:
        if product.kind is ItemKind.PRODUCT and product.tracked:
            world.counters[product.id] = total[product.id]  # cache pushed after each movement
    for fault in world.manifest:
        if fault.counter_rule is None:
            continue
        mode, value = fault.counter_rule
        item_id = fault.item_ids[0]
        if mode == "expected":  # the sale hit the counter instead of the ledger
            world.counters[item_id] = total[item_id] - fault.ledger_deltas[item_id]
        elif mode == "offset":  # a bulk sync overwrote the counter
            world.counters[item_id] = total[item_id] + value
        fault.counter_deltas[item_id] = world.counters[item_id] - total[item_id]
    world.messages.sort(key=lambda m: (m.ts, m.id))
    for new_id, entry in enumerate(world.ledger, start=1):
        entry.id = new_id
    for new_id, message in enumerate(world.messages, start=1):
        message.id = new_id
    for fault in world.manifest:  # gold evidence uses the final ids
        refs = [f"order_item:{oi}" for oi in fault.order_item_ids]
        for obj in fault.gold_records:
            refs.append(f"ledger:{obj.id}" if isinstance(obj, LedgerEntry) else f"message:{obj.id}")
        fault.gold_evidence = sorted(set(refs))
        fault.gold_records = []


def generate(config: GeneratorConfig | None = None) -> World:
    from .faults import inject_faults  # local import: faults builds on Builder

    config = config or GeneratorConfig()
    builder = Builder(config)
    builder.build_catalog()
    builder.build_stock_noise()
    builder.build_orders()
    inject_faults(builder)
    finalize(builder)
    return builder.world
