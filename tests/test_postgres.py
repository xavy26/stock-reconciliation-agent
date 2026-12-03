"""Runs the same checks against PostgreSQL when STOCKRECON_TEST_PG_URL is set (CI does)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest
import sqlalchemy as sa

from stockrecon import reconcile
from stockrecon.agent import Budgets, FakeLLM, Services, approve_all, run_agent
from stockrecon.db import make_engine, save_world
from stockrecon.fixes import apply_fix
from stockrecon.models import World
from stockrecon.tools import InvestigationTools

URL = os.environ.get("STOCKRECON_TEST_PG_URL")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(URL is None, reason="STOCKRECON_TEST_PG_URL is not set"),
]


def test_postgres_round_trip_and_fixes(full_world: World) -> None:
    assert URL is not None
    engine = make_engine(URL)
    save_world(engine, full_world)
    with engine.begin() as conn:
        assert len(reconcile(conn)) == 20
        for fault in full_world.manifest:
            for fix in fault.fixes:
                apply_fix(conn, fix, datetime(2026, 3, 1))
    with engine.connect() as conn:
        assert reconcile(conn) == []


@contextmanager
def restricted_agent_engine(admin: sa.Engine) -> Iterator[sa.Engine]:
    """Create the `agent_ro` role from sql/agent_role.sql, yield an engine that uses it."""
    password = "agent-test-only"
    role_sql = (Path(__file__).parent.parent / "sql" / "agent_role.sql").read_text()
    statements = [
        line
        for line in role_sql.split(";")
        if line.strip() and not all(x.startswith("--") for x in line.strip().splitlines())
    ]
    with admin.begin() as conn:
        if _role_exists(conn):
            conn.execute(sa.text("DROP OWNED BY agent_ro"))
        conn.execute(sa.text("DROP ROLE IF EXISTS agent_ro"))
        for statement in statements:
            conn.execute(sa.text(statement.replace(":agent_password", f"'{password}'")))
    assert URL is not None
    agent = sa.create_engine(sa.make_url(URL).set(username="agent_ro", password=password))
    try:
        yield agent
    finally:
        agent.dispose()
        with admin.begin() as conn:
            conn.execute(sa.text("DROP OWNED BY agent_ro"))
            conn.execute(sa.text("DROP ROLE agent_ro"))


def test_postgres_agent_role_can_only_read_and_insert_proposals(full_world: World) -> None:
    assert URL is not None
    admin = make_engine(URL)
    save_world(admin, full_world)
    with restricted_agent_engine(admin) as agent:
        with agent.connect() as conn:
            assert conn.execute(sa.text("SELECT COUNT(*) FROM stock_ledger")).scalar_one() > 0
        with agent.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO proposals (created_at, discrepancy_id, kind, item_id, delta, "
                    "reason, evidence, status) VALUES (now(), 'x', 'COUNTER_SYNC', 1, 0, 'r', "
                    "'[]', 'PENDING')"
                )
            )
        for statement in (
            "UPDATE stock_ledger SET delta = 0",
            "DELETE FROM stock_ledger",
            "INSERT INTO stock_ledger (ts, warehouse_id, item_id, delta, kind, memo, "
            "balance_after) VALUES (now(), 1, 1, 9999, 'CORRECTION', '', 0)",
            "UPDATE basic_stock SET counter = 0",
            "UPDATE proposals SET status = 'APPROVED'",
            "DELETE FROM proposals",
            "DROP TABLE stock_ledger",
        ):
            with pytest.raises(sa.exc.ProgrammingError), agent.begin() as conn:
                conn.execute(sa.text(statement))


def test_postgres_the_agent_runs_end_to_end_with_the_restricted_role(full_world: World) -> None:
    assert URL is not None
    admin = make_engine(URL)
    save_world(admin, full_world)
    with restricted_agent_engine(admin) as agent:
        services = Services(
            tools=InvestigationTools(agent),
            llm=FakeLLM(),
            admin_engine=admin,
            budgets=Budgets(max_discrepancies=40),
        )
        report = run_agent(services, approve_all("pg-test"))
    assert report.counts == {"VERIFIED": 18, "RESOLVED_BY_EARLIER_FIX": 2}
    with admin.connect() as conn:
        assert reconcile(conn) == []


def _role_exists(conn: sa.Connection) -> bool:
    return bool(conn.execute(sa.text("SELECT 1 FROM pg_roles WHERE rolname = 'agent_ro'")).first())
