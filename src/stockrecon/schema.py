"""Relational schema (SQLAlchemy Core). Runs on SQLite for tests and on PostgreSQL."""

from __future__ import annotations

import sqlalchemy as sa

metadata = sa.MetaData()

products = sa.Table(
    "products",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("sku", sa.String(40), nullable=False, unique=True),
    sa.Column("name", sa.String(120), nullable=False),
    sa.Column("kind", sa.String(16), nullable=False),
    sa.Column("tracked", sa.Boolean, nullable=False),
    sa.Column("legacy_opening", sa.Integer, nullable=False, server_default="0"),
)

warehouses = sa.Table(
    "warehouses",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String(80), nullable=False),
    sa.Column("is_main", sa.Boolean, nullable=False),
)

recipes = sa.Table(
    "recipes",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("prepared_id", sa.Integer, sa.ForeignKey("products.id"), nullable=False),
    sa.Column("ingredient_id", sa.Integer, sa.ForeignKey("products.id"), nullable=False),
    sa.Column("qty_per_unit", sa.Integer, nullable=False),
    sa.Column("valid_from", sa.DateTime, nullable=False),
)

orders = sa.Table(
    "orders",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("created_at", sa.DateTime, nullable=False),
    sa.Column("status", sa.String(16), nullable=False),
    sa.Column("cancelled_at", sa.DateTime, nullable=True),
    sa.Column("note", sa.Text, nullable=False, server_default=""),
)

order_items = sa.Table(
    "order_items",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("order_id", sa.Integer, sa.ForeignKey("orders.id"), nullable=False),
    sa.Column("product_id", sa.Integer, sa.ForeignKey("products.id"), nullable=False),
    sa.Column("quantity", sa.Integer, nullable=False),
    sa.Column("path", sa.String(16), nullable=False),
)

# Append-only: rows are inserted and never updated or deleted.
stock_ledger = sa.Table(
    "stock_ledger",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("ts", sa.DateTime, nullable=False),
    sa.Column("warehouse_id", sa.Integer, sa.ForeignKey("warehouses.id"), nullable=False),
    sa.Column("item_id", sa.Integer, sa.ForeignKey("products.id"), nullable=False),
    sa.Column("delta", sa.Integer, nullable=False),
    sa.Column("kind", sa.String(16), nullable=False),
    sa.Column("order_item_id", sa.Integer, sa.ForeignKey("order_items.id"), nullable=True),
    sa.Column("idempotency_key", sa.String(80), nullable=True),
    sa.Column("reason", sa.String(40), nullable=True),
    sa.Column("memo", sa.Text, nullable=False, server_default=""),
    sa.Column("balance_after", sa.Integer, nullable=False),
)
sa.Index("ix_ledger_item", stock_ledger.c.warehouse_id, stock_ledger.c.item_id)

# Legacy per-product counter. For ledger-tracked products it is a read cache.
basic_stock = sa.Table(
    "basic_stock",
    metadata,
    sa.Column("product_id", sa.Integer, sa.ForeignKey("products.id"), primary_key=True),
    sa.Column("counter", sa.Integer, nullable=False),
)

message_log = sa.Table(
    "message_log",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("ts", sa.DateTime, nullable=False),
    sa.Column("key", sa.String(80), nullable=False),
    sa.Column("topic", sa.String(40), nullable=False),
    sa.Column("order_item_id", sa.Integer, sa.ForeignKey("order_items.id"), nullable=True),
    sa.Column("target", sa.String(16), nullable=False),
    sa.Column("status", sa.String(24), nullable=False),
    sa.Column("detail", sa.Text, nullable=False, server_default=""),
)

# The only table the agent's database role may write to. A proposal changes nothing by
# itself; a separate, privileged apply step turns an approved proposal into a ledger row.
proposals = sa.Table(
    "proposals",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("created_at", sa.DateTime, nullable=False),
    sa.Column("discrepancy_id", sa.String(80), nullable=False),
    sa.Column("kind", sa.String(24), nullable=False),
    sa.Column("item_id", sa.Integer, sa.ForeignKey("products.id"), nullable=False),
    sa.Column("delta", sa.Integer, nullable=False),
    sa.Column("reason", sa.Text, nullable=False),
    sa.Column("evidence", sa.Text, nullable=False),  # JSON list of "kind:id" references
    sa.Column("status", sa.String(16), nullable=False),
    sa.Column("decided_at", sa.DateTime, nullable=True),
    sa.Column("decided_by", sa.String(80), nullable=True),
)
