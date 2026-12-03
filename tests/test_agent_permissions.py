"""The agent's database access must be unable to change stock, whatever the code above does."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy import exc

from stockrecon import schema as s
from stockrecon.models import World

from .helpers import make_databases

NOW = datetime(2026, 3, 1)


def _proposal_values() -> dict[str, object]:
    return {
        "created_at": NOW,
        "discrepancy_id": "x",
        "kind": "COUNTER_SYNC",
        "item_id": 1,
        "delta": 0,
        "reason": "r",
        "evidence": "[]",
        "status": "PENDING",
    }


def test_agent_can_read_everything(full_world: World, tmp_path: Path) -> None:
    _, agent = make_databases(full_world, tmp_path)
    with agent.connect() as conn:
        for table in s.metadata.sorted_tables:
            conn.execute(sa.select(sa.func.count()).select_from(table)).scalar_one()


def test_agent_can_insert_a_proposal(full_world: World, tmp_path: Path) -> None:
    _, agent = make_databases(full_world, tmp_path)
    with agent.begin() as conn:
        conn.execute(sa.insert(s.proposals).values(**_proposal_values()))
    with agent.connect() as conn:
        assert conn.execute(sa.select(sa.func.count()).select_from(s.proposals)).scalar_one() == 1


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE stock_ledger SET delta = delta + 1",
        "DELETE FROM stock_ledger",
        "INSERT INTO stock_ledger (ts, warehouse_id, item_id, delta, kind, memo, balance_after)"
        " VALUES ('2026-01-01', 1, 1, 10000, 'CORRECTION', '', 0)",
        "UPDATE basic_stock SET counter = 0",
        "UPDATE orders SET status = 'COMPLETED'",
        "DELETE FROM message_log",
        "UPDATE proposals SET status = 'APPROVED'",
        "DELETE FROM proposals",
        "DROP TABLE stock_ledger",
        "CREATE TABLE sneaky (id INTEGER)",
        "ALTER TABLE stock_ledger ADD COLUMN x INTEGER",
        "CREATE TRIGGER t AFTER INSERT ON proposals BEGIN DELETE FROM stock_ledger; END",
        "ATTACH DATABASE ':memory:' AS other",
    ],
)
def test_agent_connection_rejects_every_other_write(
    full_world: World, tmp_path: Path, statement: str
) -> None:
    admin, agent = make_databases(full_world, tmp_path)
    with admin.connect() as conn:
        before = conn.execute(sa.text("SELECT COUNT(*), SUM(delta) FROM stock_ledger")).one()
    with pytest.raises(exc.DatabaseError), agent.begin() as conn:
        conn.execute(sa.text(statement))
    with admin.connect() as conn:
        after = conn.execute(sa.text("SELECT COUNT(*), SUM(delta) FROM stock_ledger")).one()
    assert before == after
