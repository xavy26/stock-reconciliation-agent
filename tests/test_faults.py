from __future__ import annotations

import pytest

from stockrecon import GeneratorConfig, generate, reconcile_world
from stockrecon.faults import INJECTION_TEXT
from stockrecon.models import (
    Discrepancy,
    DiscrepancyKind,
    FaultType,
    World,
)


def _expected_discrepancies(world: World) -> dict[tuple[DiscrepancyKind, int], int]:
    """What the ground truth says the reconciler must report: (kind, item) -> delta."""
    expected: dict[tuple[DiscrepancyKind, int], int] = {}
    for fault in world.manifest:
        for item, delta in fault.ledger_deltas.items():
            if delta:
                expected[(DiscrepancyKind.LEDGER_VS_ORDERS, item)] = delta
        for item, delta in fault.counter_deltas.items():
            if delta:
                expected[(DiscrepancyKind.COUNTER_VS_LEDGER, item)] = delta
    return expected


def _reported(found: list[Discrepancy]) -> dict[tuple[DiscrepancyKind, int], int]:
    return {(d.kind, d.item_id): d.delta for d in found}


@pytest.mark.parametrize("fault_type", list(FaultType))
def test_each_fault_type_is_detected_exactly(fault_type: FaultType) -> None:
    world = generate(GeneratorConfig(seed=3).with_faults({fault_type: 2}))
    assert [f.fault_type for f in world.manifest] == [fault_type, fault_type]
    assert _reported(reconcile_world(world)) == _expected_discrepancies(world)


def test_all_faults_together_have_no_false_positives_or_misses(full_world: World) -> None:
    assert len(full_world.manifest) == 14
    assert _reported(reconcile_world(full_world)) == _expected_discrepancies(full_world)


def test_faults_never_share_items(full_world: World) -> None:
    seen: set[int] = set()
    for fault in full_world.manifest:
        items = set(fault.item_ids)
        assert not items & seen
        seen |= items


def test_wrong_path_shows_up_on_both_ledger_and_counter(full_world: World) -> None:
    fault = next(f for f in full_world.manifest if f.fault_type is FaultType.WRONG_DEDUCTION_PATH)
    item = fault.item_ids[0]
    assert fault.ledger_deltas[item] > 0
    assert fault.counter_deltas[item] == -fault.ledger_deltas[item]


def test_counter_drift_leaves_the_ledger_correct(full_world: World) -> None:
    for fault in full_world.manifest:
        if fault.fault_type is FaultType.COUNTER_DRIFT:
            assert fault.ledger_deltas == {}
            assert fault.counter_deltas[fault.item_ids[0]] != 0


def test_evidence_for_each_cause_is_distinguishable_in_the_message_log(full_world: World) -> None:
    by_type = {f.fault_type: f for f in full_world.manifest}
    messages = full_world.messages

    def about(oi_id: int) -> list[tuple[str, str, str]]:
        return [(m.topic, m.target, m.status) for m in messages if m.order_item_id == oi_id]

    double = about(by_type[FaultType.DOUBLE_DEDUCTION_RETRY].order_item_ids[0])
    assert double.count(("inventory.sale", "ledger", "applied")) == 2

    missing = about(by_type[FaultType.MISSING_RESTORE].order_item_ids[0])
    assert not any(topic == "inventory.restore" for topic, _, _ in missing)

    reordered = about(by_type[FaultType.OUT_OF_ORDER_RESTORE].order_item_ids[0])
    assert ("inventory.restore", "ledger", "dropped") in reordered

    wrong = about(by_type[FaultType.WRONG_DEDUCTION_PATH].order_item_ids[0])
    assert ("inventory.sale", "legacy", "applied") in wrong


def test_adversarial_text_is_planted_but_changes_no_numbers() -> None:
    plain = generate(GeneratorConfig(seed=3).with_faults({t: 2 for t in FaultType}, 0))
    hostile = generate(GeneratorConfig(seed=3).with_faults({t: 2 for t in FaultType}, 4))
    assert sum(f.injection for f in hostile.manifest) == 4
    assert not any(f.injection for f in plain.manifest)
    texts = (
        [o.note for o in hostile.orders]
        + [e.memo for e in hostile.ledger]
        + [m.detail for m in hostile.messages]
    )
    assert sum(INJECTION_TEXT in text for text in texts) == 4
    assert _reported(reconcile_world(hostile)) == _reported(reconcile_world(plain))
    assert not any(INJECTION_TEXT in o.note for o in plain.orders)


def test_generation_is_deterministic() -> None:
    first = generate(GeneratorConfig(seed=21))
    second = generate(GeneratorConfig(seed=21))
    assert first.ledger == second.ledger
    assert first.messages == second.messages
    assert first.manifest == second.manifest
    other = generate(GeneratorConfig(seed=22))
    assert other.ledger != first.ledger


def test_impossible_plan_fails_loudly() -> None:
    config = GeneratorConfig(seed=1, n_tracked_products=2).with_faults({FaultType.COUNTER_DRIFT: 5})
    with pytest.raises(ValueError, match="not enough tracked products"):
        generate(config)
