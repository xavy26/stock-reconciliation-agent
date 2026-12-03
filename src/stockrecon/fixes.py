"""Apply an approved fix. In the finished system this is the separate apply service the
agent cannot call directly; here it is used by the evaluation harness and by tests."""

from __future__ import annotations

from datetime import datetime

import sqlalchemy as sa

from . import schema as s
from .models import Fix, FixKind, MovementKind


def _ledger_balance(conn: sa.Connection, item_id: int) -> int:
    total = conn.execute(
        sa.select(sa.func.coalesce(sa.func.sum(s.stock_ledger.c.delta), 0)).where(
            s.stock_ledger.c.item_id == item_id
        )
    ).scalar_one()
    return int(total)


def _push_counter(conn: sa.Connection, item_id: int) -> None:
    """Mirror the production behavior: every ledger movement pushes the new balance to the
    legacy counter, which is a read cache for ledger-tracked products."""
    conn.execute(
        sa.update(s.basic_stock)
        .where(s.basic_stock.c.product_id == item_id)
        .values(counter=_ledger_balance(conn, item_id))
    )


def apply_fix(conn: sa.Connection, fix: Fix, now: datetime) -> None:
    if fix.kind is FixKind.LEDGER_CORRECTION:
        warehouse_id = conn.execute(
            sa.select(s.warehouses.c.id).where(s.warehouses.c.is_main.is_(True))
        ).scalar_one()
        conn.execute(
            sa.insert(s.stock_ledger).values(
                ts=now,
                warehouse_id=warehouse_id,
                item_id=fix.item_id,
                delta=fix.delta,
                kind=MovementKind.CORRECTION.value,
                order_item_id=None,
                idempotency_key=None,
                reason=None,
                memo=fix.reason,
                balance_after=_ledger_balance(conn, fix.item_id) + fix.delta,
            )
        )
        _push_counter(conn, fix.item_id)
    elif fix.kind is FixKind.COUNTER_SYNC:
        _push_counter(conn, fix.item_id)
