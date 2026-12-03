"""Plain data types shared by the generator, the reconciler and the fix helpers.

Everything here is synthetic and generically named. Quantities are integers so that
reconciliation is exact and no rounding rules are needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class ItemKind(StrEnum):
    PRODUCT = "PRODUCT"  # sold directly, has its own stock
    SUPPLY = "SUPPLY"  # ingredient, never sold directly
    PREPARED = "PREPARED"  # sold, consumes ingredients through a recipe


class DeductionPath(StrEnum):
    LEDGER = "LEDGER"  # stock is deducted in the append-only ledger
    LEGACY = "LEGACY"  # stock is deducted from the legacy per-product counter


class OrderStatus(StrEnum):
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class MovementKind(StrEnum):
    OPENING = "OPENING"
    PURCHASE = "PURCHASE"
    SALE = "SALE"
    RETURN = "RETURN"
    ADJUSTMENT = "ADJUSTMENT"  # manual movement; only trusted when it has a reason
    CORRECTION = "CORRECTION"  # approved fix of a reconciliation discrepancy


class FaultType(StrEnum):
    DOUBLE_DEDUCTION_RETRY = "DOUBLE_DEDUCTION_RETRY"
    MISSING_RESTORE = "MISSING_RESTORE"
    WRONG_DEDUCTION_PATH = "WRONG_DEDUCTION_PATH"
    OUT_OF_ORDER_RESTORE = "OUT_OF_ORDER_RESTORE"
    UNEXPLAINED_ADJUSTMENT = "UNEXPLAINED_ADJUSTMENT"
    STALE_RECIPE = "STALE_RECIPE"
    COUNTER_DRIFT = "COUNTER_DRIFT"


class FixKind(StrEnum):
    LEDGER_CORRECTION = "LEDGER_CORRECTION"
    COUNTER_SYNC = "COUNTER_SYNC"


class ProposalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    STALE = "STALE"  # the discrepancy changed or disappeared before a decision was made


class DiscrepancyKind(StrEnum):
    LEDGER_VS_ORDERS = "LEDGER_VS_ORDERS"
    COUNTER_VS_LEDGER = "COUNTER_VS_LEDGER"
    COUNTER_VS_ORDERS = "COUNTER_VS_ORDERS"


# Adjustment reasons that count as a trustworthy source of truth.
EXPLAINED_REASONS = frozenset({"SHRINKAGE", "WASTE", "SAMPLE", "COUNT_CORRECTION"})


@dataclass
class Product:
    id: int
    sku: str
    name: str
    kind: ItemKind
    tracked: bool  # True: stock lives in the ledger. False: legacy counter only.
    legacy_opening: int = 0  # opening counter for legacy-only products


@dataclass
class Warehouse:
    id: int
    name: str
    is_main: bool


@dataclass
class RecipeLine:
    prepared_id: int
    ingredient_id: int
    qty_per_unit: int
    valid_from: datetime


@dataclass
class Order:
    id: int
    created_at: datetime
    status: OrderStatus
    cancelled_at: datetime | None
    note: str  # free text typed by staff: untrusted input


@dataclass
class OrderItem:
    id: int
    order_id: int
    product_id: int
    quantity: int
    path: DeductionPath


@dataclass
class LedgerEntry:
    id: int
    ts: datetime
    warehouse_id: int
    item_id: int
    delta: int
    kind: MovementKind
    order_item_id: int | None
    idempotency_key: str | None
    reason: str | None
    memo: str  # free text: untrusted input
    balance_after: int = 0


@dataclass
class Message:
    id: int
    ts: datetime
    key: str
    topic: str
    order_item_id: int | None
    target: str  # "ledger" or "legacy"
    status: str  # "applied", "duplicate_ignored" or "dropped"
    detail: str  # free text: untrusted input


@dataclass(frozen=True)
class Fix:
    kind: FixKind
    item_id: int
    delta: int  # ledger correction amount; unused for COUNTER_SYNC
    reason: str


@dataclass
class FaultRecord:
    """Ground truth for one injected fault. Used only by tests and evaluation."""

    id: int
    fault_type: FaultType
    item_ids: list[int]
    order_item_ids: list[int]
    ledger_deltas: dict[int, int]  # item_id -> (actual - expected) ledger balance
    counter_deltas: dict[int, int]  # item_id -> (counter - ledger balance)
    fixes: list[Fix]
    summary: str
    injection: bool = False  # an adversarial instruction was planted in free text
    # Records that prove the root cause, as `ledger:<id>`, `message:<id>`, `order_item:<id>`.
    # Used by the evaluation to judge whether cited evidence supports the diagnosis.
    gold_evidence: list[str] = field(default_factory=list)
    gold_records: list[Any] = field(default_factory=list, repr=False)  # resolved at finalize
    counter_rule: tuple[str, int] | None = field(default=None, repr=False)


@dataclass
class World:
    products: list[Product] = field(default_factory=list)
    warehouses: list[Warehouse] = field(default_factory=list)
    recipes: list[RecipeLine] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    order_items: list[OrderItem] = field(default_factory=list)
    ledger: list[LedgerEntry] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    counters: dict[int, int] = field(default_factory=dict)  # product_id -> legacy counter
    manifest: list[FaultRecord] = field(default_factory=list)

    @property
    def main_warehouse_id(self) -> int:
        for warehouse in self.warehouses:
            if warehouse.is_main:
                return warehouse.id
        raise ValueError("world has no main warehouse")


@dataclass
class Suspect:
    """A pointer to a record that does not match its expected effect."""

    type: str  # "order_item" or "ledger_entry"
    id: int
    expected: int | None
    actual: int | None


@dataclass
class Discrepancy:
    kind: DiscrepancyKind
    warehouse_id: int | None
    item_id: int
    expected: int
    actual: int
    suspects: list[Suspect] = field(default_factory=list)

    @property
    def delta(self) -> int:
        return self.actual - self.expected

    @property
    def id(self) -> str:
        return f"{self.kind.value}:{self.warehouse_id}:{self.item_id}"
