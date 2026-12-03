"""Runs the same checks against PostgreSQL when STOCKRECON_TEST_PG_URL is set (CI does)."""

from __future__ import annotations

import os
from datetime import datetime

import pytest

from stockrecon import reconcile
from stockrecon.db import make_engine, save_world
from stockrecon.fixes import apply_fix
from stockrecon.models import World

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
