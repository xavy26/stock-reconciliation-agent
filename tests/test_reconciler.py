from __future__ import annotations

from datetime import datetime

from stockrecon import GeneratorConfig, generate, reconcile_world
from stockrecon.models import (
    DiscrepancyKind,
    LedgerEntry,
    MovementKind,
    World,
)


def _clean_world(seed: int = 5) -> World:
    return generate(GeneratorConfig(seed=seed).with_faults({}))


def _add(world: World, **overrides: object) -> LedgerEntry:
    base: dict[str, object] = {
        "id": 10_000 + len(world.ledger),
        "ts": datetime(2026, 1, 15),
        "warehouse_id": world.main_warehouse_id,
        "item_id": 1,
        "delta": 0,
        "kind": MovementKind.ADJUSTMENT,
        "order_item_id": None,
        "idempotency_key": None,
        "reason": None,
        "memo": "",
    }
    base.update(overrides)
    entry = LedgerEntry(**base)  # type: ignore[arg-type]
    world.ledger.append(entry)
    if entry.item_id in world.counters:  # the counter is a cache of the ledger balance
        world.counters[entry.item_id] += entry.delta
    return entry


def test_world_without_faults_is_clean() -> None:
    assert reconcile_world(_clean_world()) == []


def test_clean_world_has_realistic_noise() -> None:
    world = _clean_world()
    cancelled = [o for o in world.orders if o.cancelled_at is not None]
    ignored = [m for m in world.messages if m.status == "duplicate_ignored"]
    reasoned = [e for e in world.ledger if e.kind is MovementKind.ADJUSTMENT and e.reason]
    assert cancelled and ignored and reasoned


def test_adjustment_with_accepted_reason_is_trusted() -> None:
    world = _clean_world()
    _add(world, delta=-7, reason="shrinkage")  # case-insensitive
    assert reconcile_world(world) == []


def test_adjustment_without_reason_is_flagged_with_suspect() -> None:
    world = _clean_world()
    entry = _add(world, delta=12, reason=None)
    [found] = reconcile_world(world)
    assert (found.kind, found.item_id, found.delta) == (DiscrepancyKind.LEDGER_VS_ORDERS, 1, 12)
    assert [(s.type, s.id) for s in found.suspects] == [("ledger_entry", entry.id)]


def test_adjustment_with_unknown_reason_is_not_trusted() -> None:
    world = _clean_world()
    _add(world, delta=3, reason="BECAUSE")
    assert len(reconcile_world(world)) == 1


def test_correction_moves_ledger_toward_truth_without_becoming_truth() -> None:
    world = _clean_world()
    _add(world, delta=12, reason=None)
    _add(world, delta=-12, kind=MovementKind.CORRECTION, memo="approved fix")
    # The unexplained +12 is still present, so the net discrepancy is zero only because the
    # correction cancels it: the reconciler compares the ledger against orders, not history.
    assert reconcile_world(world) == []


def test_counter_mismatch_on_tracked_product_is_reported() -> None:
    world = _clean_world()
    tracked = next(p for p in world.products if p.tracked and p.id in world.counters)
    world.counters[tracked.id] += 9
    [found] = reconcile_world(world)
    assert found.kind is DiscrepancyKind.COUNTER_VS_LEDGER
    assert (found.item_id, found.delta) == (tracked.id, 9)


def test_counter_mismatch_on_legacy_product_is_reported() -> None:
    world = _clean_world()
    legacy = next(p for p in world.products if not p.tracked and p.id in world.counters)
    world.counters[legacy.id] -= 4
    [found] = reconcile_world(world)
    assert found.kind is DiscrepancyKind.COUNTER_VS_ORDERS
    assert (found.item_id, found.delta) == (legacy.id, -4)


def test_stale_recipe_uses_version_valid_at_order_time() -> None:
    # A clean world already contains sales on both sides of the recipe change; if the
    # reconciler picked the wrong version, it would report discrepancies here.
    world = _clean_world(seed=11)
    change = max(r.valid_from for r in world.recipes)
    before = [o for o in world.orders if o.created_at < change]
    after = [o for o in world.orders if o.created_at >= change]
    assert before
    assert after
    assert reconcile_world(world) == []
