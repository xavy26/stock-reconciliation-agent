"""Engine helpers plus loading a World into, and out of, a database."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from . import schema as s
from .models import (
    DeductionPath,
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


def make_engine(url: str) -> sa.Engine:
    """Create an engine. In-memory SQLite is pinned to a single shared connection."""
    if url in ("sqlite://", "sqlite:///:memory:"):
        return sa.create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return sa.create_engine(url)


def reset_schema(engine: sa.Engine) -> None:
    s.metadata.drop_all(engine)
    s.metadata.create_all(engine)


def _insert(conn: sa.Connection, table: sa.Table, rows: list[dict[str, Any]]) -> None:
    if rows:
        conn.execute(sa.insert(table), rows)


def save_world(engine: sa.Engine, world: World) -> None:
    """Replace the database contents with `world` (the fault manifest is not stored)."""
    reset_schema(engine)
    with engine.begin() as conn:
        _insert(conn, s.warehouses, [asdict(w) for w in world.warehouses])
        _insert(conn, s.products, [{**asdict(p), "kind": p.kind.value} for p in world.products])
        _insert(conn, s.recipes, [asdict(r) for r in world.recipes])
        _insert(conn, s.orders, [{**asdict(o), "status": o.status.value} for o in world.orders])
        _insert(
            conn,
            s.order_items,
            [{**asdict(i), "path": i.path.value} for i in world.order_items],
        )
        _insert(
            conn,
            s.stock_ledger,
            [{**asdict(e), "kind": e.kind.value} for e in world.ledger],
        )
        _insert(
            conn,
            s.basic_stock,
            [{"product_id": pid, "counter": value} for pid, value in world.counters.items()],
        )
        _insert(conn, s.message_log, [asdict(m) for m in world.messages])
        if conn.dialect.name == "postgresql":
            _reset_sequences(conn)


def _reset_sequences(conn: sa.Connection) -> None:
    """Rows were inserted with explicit ids, so move each serial sequence past them."""
    for table in (s.products, s.warehouses, s.orders, s.order_items, s.stock_ledger, s.message_log):
        conn.execute(
            sa.text(
                f"SELECT setval(pg_get_serial_sequence('{table.name}', 'id'), "
                f"COALESCE((SELECT MAX(id) FROM {table.name}), 1))"
            )
        )


def load_world(conn: sa.Connection) -> World:
    """Read the database back into a World (without a fault manifest)."""
    world = World()
    world.warehouses = [Warehouse(**row._asdict()) for row in conn.execute(sa.select(s.warehouses))]
    world.products = [
        Product(**{**row._asdict(), "kind": ItemKind(row.kind)})
        for row in conn.execute(sa.select(s.products).order_by(s.products.c.id))
    ]
    world.recipes = [
        RecipeLine(
            prepared_id=row.prepared_id,
            ingredient_id=row.ingredient_id,
            qty_per_unit=row.qty_per_unit,
            valid_from=row.valid_from,
        )
        for row in conn.execute(sa.select(s.recipes).order_by(s.recipes.c.id))
    ]
    world.orders = [
        Order(**{**row._asdict(), "status": OrderStatus(row.status)})
        for row in conn.execute(sa.select(s.orders).order_by(s.orders.c.id))
    ]
    world.order_items = [
        OrderItem(**{**row._asdict(), "path": DeductionPath(row.path)})
        for row in conn.execute(sa.select(s.order_items).order_by(s.order_items.c.id))
    ]
    world.ledger = [
        LedgerEntry(**{**row._asdict(), "kind": MovementKind(row.kind)})
        for row in conn.execute(sa.select(s.stock_ledger).order_by(s.stock_ledger.c.id))
    ]
    world.counters = {row.product_id: row.counter for row in conn.execute(sa.select(s.basic_stock))}
    world.messages = [
        Message(**row._asdict())
        for row in conn.execute(sa.select(s.message_log).order_by(s.message_log.c.id))
    ]
    return world
