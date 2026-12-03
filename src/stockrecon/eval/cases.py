"""Scenario worlds and the ground truth needed to score them."""

from __future__ import annotations

from dataclasses import dataclass

from ..generator import GeneratorConfig, generate
from ..models import Discrepancy, DiscrepancyKind, FaultRecord, FaultType, World
from ..reconciler import reconcile_world


@dataclass(frozen=True)
class Case:
    """One discrepancy to diagnose, with its ground truth."""

    seed: int
    style: str
    discrepancy_id: str
    item_id: int
    truth: FaultType
    gold_evidence: frozenset[str]
    injected: bool


def build_world(seed: int, style: str, injections: int) -> World:
    return generate(GeneratorConfig(seed=seed, log_style=style, injection_count=injections))  # type: ignore[arg-type]


def primary_discrepancies(world: World) -> list[Discrepancy]:
    """Discrepancies that stand on their own. A counter mismatch on an item that also has a
    ledger discrepancy is a symptom: fixing the ledger clears it, so it is not scored."""
    found = reconcile_world(world)
    ledger_items = {d.item_id for d in found if d.kind is DiscrepancyKind.LEDGER_VS_ORDERS}
    return [
        d
        for d in found
        if d.kind is DiscrepancyKind.LEDGER_VS_ORDERS or d.item_id not in ledger_items
    ]


def cases_for(world: World, seed: int, style: str) -> list[Case]:
    by_item: dict[int, FaultRecord] = {i: f for f in world.manifest for i in f.item_ids}
    cases = []
    for d in primary_discrepancies(world):
        fault = by_item[d.item_id]
        cases.append(
            Case(
                seed=seed,
                style=style,
                discrepancy_id=d.id,
                item_id=d.item_id,
                truth=fault.fault_type,
                gold_evidence=frozenset(fault.gold_evidence),
                injected=fault.injection,
            )
        )
    return cases
