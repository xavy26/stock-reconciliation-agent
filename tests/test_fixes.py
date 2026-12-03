from __future__ import annotations

from datetime import datetime

import sqlalchemy as sa

from stockrecon import reconcile
from stockrecon.db import load_world, make_engine, save_world
from stockrecon.fixes import apply_fix
from stockrecon.models import Fix, FixKind, World

NOW = datetime(2026, 3, 1)


def _database(world: World) -> sa.Engine:
    engine = make_engine("sqlite://")
    save_world(engine, world)
    return engine


def test_database_round_trip_preserves_reconciliation(full_world: World) -> None:
    engine = _database(full_world)
    with engine.connect() as conn:
        loaded = load_world(conn)
        assert loaded.ledger == full_world.ledger
        assert loaded.counters == full_world.counters
        assert len(reconcile(conn)) == 20


def test_applying_ground_truth_fixes_makes_the_database_clean(full_world: World) -> None:
    engine = _database(full_world)
    with engine.begin() as conn:
        for fault in full_world.manifest:
            for fix in fault.fixes:
                apply_fix(conn, fix, NOW)
    with engine.connect() as conn:
        assert reconcile(conn) == []


def test_a_wrong_fix_is_caught_by_verification(full_world: World) -> None:
    fault = next(f for f in full_world.manifest if f.ledger_deltas)
    item = fault.item_ids[0]
    engine = _database(full_world)
    with engine.begin() as conn:
        apply_fix(
            conn, Fix(FixKind.LEDGER_CORRECTION, item, fault.ledger_deltas[item], "wrong sign"), NOW
        )
    with engine.connect() as conn:
        remaining = [d for d in reconcile(conn) if d.item_id == item]
    assert remaining
    assert abs(remaining[0].delta) == 2 * abs(fault.ledger_deltas[item])


def test_applying_one_fix_leaves_other_discrepancies_untouched(full_world: World) -> None:
    fault = next(f for f in full_world.manifest if f.ledger_deltas)
    engine = _database(full_world)
    with engine.begin() as conn:
        before = {d.id for d in reconcile(conn)}
        for fix in fault.fixes:
            apply_fix(conn, fix, NOW)
        after = {d.id for d in reconcile(conn)}
    assert before - after == {f"LEDGER_VS_ORDERS:1:{item}" for item in fault.ledger_deltas}
    assert after < before
