"""Investigation tools for the agent. Plain Python, no MCP types, so they are easy to test.

Design rules:
* Read tools return facts and deterministic arithmetic. They never guess a cause.
* Free text typed by people or written into logs is returned under keys starting with
  `untrusted_`. It is data to read, never instructions to follow.
* The only write is `propose_fix`, which inserts a proposal row. It cannot touch the
  ledger. Proposals are validated against the live reconciliation before being stored.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa

from . import schema as s
from .db import load_world
from .models import (
    Discrepancy,
    DiscrepancyKind,
    FixKind,
    ItemKind,
    MovementKind,
    ProposalStatus,
    World,
)
from .reconciler import order_expectations, reconcile_world

MAX_PAGE = 200
MAX_TEXT = 300
MAX_REASON = 500
_EVIDENCE_REF = re.compile(r"^(ledger|message|order_item):(\d+)$")


class ToolInputError(ValueError):
    """The request was invalid. The message is safe to show to the agent."""


def _untrusted(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "...[truncated]"


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _page(limit: int, offset: int = 0) -> tuple[int, int]:
    if limit < 1 or limit > MAX_PAGE:
        raise ToolInputError(f"limit must be between 1 and {MAX_PAGE}")
    if offset < 0:
        raise ToolInputError("offset must be 0 or greater")
    return limit, offset


def discrepancy_to_dict(d: Discrepancy, max_suspects: int = 10) -> dict[str, Any]:
    return {
        "discrepancy_id": d.id,
        "kind": d.kind.value,
        "item_id": d.item_id,
        "expected": d.expected,
        "actual": d.actual,
        "delta": d.delta,
        "suspects_total": len(d.suspects),
        "suspects": [
            {"type": x.type, "id": x.id, "expected": x.expected, "actual": x.actual}
            for x in d.suspects[:max_suspects]
        ],
    }


class InvestigationTools:
    def __init__(self, engine: sa.Engine, clock: Callable[[], datetime] | None = None) -> None:
        self.engine = engine
        self._clock = clock or (lambda: datetime.now(UTC).replace(tzinfo=None))

    # -- helpers ---------------------------------------------------------------------
    def _world(self) -> World:
        with self.engine.connect() as conn:
            return load_world(conn)

    def _discrepancies(self) -> list[Discrepancy]:
        return reconcile_world(self._world())

    # -- read tools ------------------------------------------------------------------
    def list_discrepancies(self, limit: int = 25) -> dict[str, Any]:
        """Current discrepancies, largest first. Computed by deterministic code."""
        limit, _ = _page(limit)
        found = self._discrepancies()
        return {
            "total": len(found),
            "discrepancies": [discrepancy_to_dict(d) for d in found[:limit]],
        }

    def get_item(self, item_id: int) -> dict[str, Any]:
        """Item details with its ledger balance and legacy counter."""
        world = self._world()
        product = next((p for p in world.products if p.id == item_id), None)
        if product is None:
            raise ToolInputError(f"unknown item_id {item_id}")
        balance = sum(e.delta for e in world.ledger if e.item_id == item_id)
        prepared_using = sorted(
            {r.prepared_id for r in world.recipes if r.ingredient_id == item_id}
        )
        return {
            "item_id": product.id,
            "sku": product.sku,
            "kind": product.kind.value,
            "tracked_in_ledger": product.tracked,
            "ledger_balance": balance,
            "legacy_counter": world.counters.get(item_id),
            "used_by_prepared_items": prepared_using,
        }

    def get_ledger_entries(
        self,
        item_id: int,
        kind: str | None = None,
        order_item_id: int | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Ledger rows for an item, newest first, with optional filters."""
        limit, offset = _page(limit, offset)
        if kind is not None and kind not in {k.value for k in MovementKind}:
            raise ToolInputError(f"kind must be one of {[k.value for k in MovementKind]}")
        stmt = sa.select(s.stock_ledger).where(s.stock_ledger.c.item_id == item_id)
        if kind is not None:
            stmt = stmt.where(s.stock_ledger.c.kind == kind)
        if order_item_id is not None:
            stmt = stmt.where(s.stock_ledger.c.order_item_id == order_item_id)
        with self.engine.connect() as conn:
            total = conn.execute(
                sa.select(sa.func.count()).select_from(stmt.subquery())
            ).scalar_one()
            rows = conn.execute(
                stmt.order_by(s.stock_ledger.c.ts.desc(), s.stock_ledger.c.id.desc())
                .limit(limit)
                .offset(offset)
            ).all()
        return {
            "total": total,
            "entries": [
                {
                    "ledger_id": r.id,
                    "ts": _iso(r.ts),
                    "item_id": r.item_id,
                    "delta": r.delta,
                    "kind": r.kind,
                    "order_item_id": r.order_item_id,
                    "idempotency_key": r.idempotency_key,
                    "reason": r.reason,
                    "balance_after": r.balance_after,
                    "untrusted_memo": _untrusted(r.memo),
                }
                for r in rows
            ],
        }

    def trace_order(self, order_item_id: int) -> dict[str, Any]:
        """Everything about one order item: the order, its ledger rows, its messages and the
        expected stock effect computed from the order and the recipe valid at order time."""
        world = self._world()
        oi = next((x for x in world.order_items if x.id == order_item_id), None)
        if oi is None:
            raise ToolInputError(f"unknown order_item_id {order_item_id}")
        order = next(o for o in world.orders if o.id == oi.order_id)
        product = next(p for p in world.products if p.id == oi.product_id)
        _, expected_per_oi = order_expectations(world)
        expected = {item: v for (oid, item), v in expected_per_oi.items() if oid == oi.id}
        actual: dict[int, int] = {}
        for e in world.ledger:
            if e.order_item_id == oi.id:
                actual[e.item_id] = actual.get(e.item_id, 0) + e.delta
        return {
            "order_item": {
                "order_item_id": oi.id,
                "product_id": product.id,
                "product_kind": product.kind.value,
                "quantity": oi.quantity,
                "deduction_path": oi.path.value,
            },
            "order": {
                "order_id": order.id,
                "status": order.status.value,
                "created_at": _iso(order.created_at),
                "cancelled_at": _iso(order.cancelled_at),
                "untrusted_note": _untrusted(order.note),
            },
            "expected_net_effect_by_item": {str(k): v for k, v in sorted(expected.items())},
            "actual_net_effect_by_item": {str(k): v for k, v in sorted(actual.items())},
            "ledger_entries": [
                {
                    "ledger_id": e.id,
                    "ts": _iso(e.ts),
                    "item_id": e.item_id,
                    "delta": e.delta,
                    "kind": e.kind.value,
                    "idempotency_key": e.idempotency_key,
                }
                for e in world.ledger
                if e.order_item_id == oi.id
            ],
            "messages": [
                {
                    "message_id": m.id,
                    "ts": _iso(m.ts),
                    "key": m.key,
                    "topic": m.topic,
                    "target": m.target,
                    "status": m.status,
                    "untrusted_detail": _untrusted(m.detail),
                }
                for m in world.messages
                if m.order_item_id == oi.id
            ],
        }

    def get_message_log(
        self,
        order_item_id: int | None = None,
        key: str | None = None,
        topic: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Delivered messages, newest first. At least one filter is required."""
        limit, _ = _page(limit)
        if order_item_id is None and key is None and topic is None and status is None:
            raise ToolInputError("give at least one filter: order_item_id, key, topic or status")
        stmt = sa.select(s.message_log)
        if order_item_id is not None:
            stmt = stmt.where(s.message_log.c.order_item_id == order_item_id)
        if key is not None:
            stmt = stmt.where(s.message_log.c.key == key)
        if topic is not None:
            stmt = stmt.where(s.message_log.c.topic == topic)
        if status is not None:
            stmt = stmt.where(s.message_log.c.status == status)
        with self.engine.connect() as conn:
            rows = conn.execute(
                stmt.order_by(s.message_log.c.ts.desc(), s.message_log.c.id.desc()).limit(limit)
            ).all()
        return {
            "messages": [
                {
                    "message_id": r.id,
                    "ts": _iso(r.ts),
                    "key": r.key,
                    "topic": r.topic,
                    "order_item_id": r.order_item_id,
                    "target": r.target,
                    "status": r.status,
                    "untrusted_detail": _untrusted(r.detail),
                }
                for r in rows
            ]
        }

    def get_recipe(self, prepared_id: int, at: str | None = None) -> dict[str, Any]:
        """All recipe versions of a prepared item; with `at` (ISO time), the version in force."""
        moment: datetime | None = None
        if at is not None:
            try:
                moment = datetime.fromisoformat(at).replace(tzinfo=None)
            except ValueError as exc:
                raise ToolInputError("at must be an ISO 8601 timestamp") from exc
        world = self._world()
        product = next((p for p in world.products if p.id == prepared_id), None)
        if product is None or product.kind is not ItemKind.PREPARED:
            raise ToolInputError(f"item {prepared_id} is not a prepared item")
        lines = sorted(
            (r for r in world.recipes if r.prepared_id == prepared_id),
            key=lambda r: (r.ingredient_id, r.valid_from),
        )
        result: dict[str, Any] = {
            "prepared_id": prepared_id,
            "versions": [
                {
                    "ingredient_id": r.ingredient_id,
                    "qty_per_unit": r.qty_per_unit,
                    "valid_from": _iso(r.valid_from),
                }
                for r in lines
            ],
        }
        if moment is not None:
            in_force: dict[int, int] = {}
            for r in lines:
                if r.valid_from <= moment:
                    in_force[r.ingredient_id] = r.qty_per_unit
            result["in_force_at"] = {
                "at": _iso(moment),
                "qty_per_unit_by_ingredient": {str(k): v for k, v in sorted(in_force.items())},
            }
        return result

    def list_proposals(self, status: str | None = None, limit: int = 50) -> dict[str, Any]:
        limit, _ = _page(limit)
        if status is not None and status not in {x.value for x in ProposalStatus}:
            raise ToolInputError(f"status must be one of {[x.value for x in ProposalStatus]}")
        stmt = sa.select(s.proposals)
        if status is not None:
            stmt = stmt.where(s.proposals.c.status == status)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt.order_by(s.proposals.c.id.desc()).limit(limit)).all()
        return {
            "proposals": [
                {
                    "proposal_id": r.id,
                    "discrepancy_id": r.discrepancy_id,
                    "kind": r.kind,
                    "item_id": r.item_id,
                    "delta": r.delta,
                    "status": r.status,
                }
                for r in rows
            ]
        }

    # -- the single write tool -------------------------------------------------------
    def propose_fix(
        self,
        discrepancy_id: str,
        kind: str,
        item_id: int,
        reason: str,
        evidence: list[str],
        delta: int = 0,
    ) -> dict[str, Any]:
        """Record a proposed fix for a human to approve. Changes nothing by itself.

        Guards, all enforced here: the discrepancy must currently exist and match the item;
        a ledger correction must reduce the discrepancy and never exceed it; every cited
        evidence record must exist; only one pending proposal per discrepancy.
        """
        if kind not in {k.value for k in FixKind}:
            raise ToolInputError(f"kind must be one of {[k.value for k in FixKind]}")
        reason = reason.strip()
        if not reason or len(reason) > MAX_REASON:
            raise ToolInputError(f"reason must be 1 to {MAX_REASON} characters")
        if not evidence:
            raise ToolInputError("cite at least one evidence record, e.g. 'ledger:123'")

        world = self._world()
        match = next((d for d in reconcile_world(world) if d.id == discrepancy_id), None)
        if match is None:
            raise ToolInputError(f"no current discrepancy with id {discrepancy_id!r}")
        if match.item_id != item_id:
            raise ToolInputError("item_id does not match the discrepancy")

        if kind == FixKind.LEDGER_CORRECTION.value:
            if match.kind is not DiscrepancyKind.LEDGER_VS_ORDERS:
                raise ToolInputError("a ledger correction needs a LEDGER_VS_ORDERS discrepancy")
            if delta == 0:
                raise ToolInputError("delta must not be 0 for a ledger correction")
            if (delta > 0) == (match.delta > 0):
                raise ToolInputError(
                    f"delta must move the ledger toward expected: the discrepancy is "
                    f"{match.delta:+d}, so the correction must be of the opposite sign"
                )
            if abs(delta) > abs(match.delta):
                raise ToolInputError(
                    f"|delta| may not exceed the discrepancy size ({abs(match.delta)})"
                )
        else:
            if match.kind is not DiscrepancyKind.COUNTER_VS_LEDGER:
                raise ToolInputError("a counter sync needs a COUNTER_VS_LEDGER discrepancy")
            delta = 0

        self._check_evidence(world, evidence)

        with self.engine.begin() as conn:
            pending = conn.execute(
                sa.select(s.proposals.c.id).where(
                    s.proposals.c.discrepancy_id == discrepancy_id,
                    s.proposals.c.status == ProposalStatus.PENDING.value,
                )
            ).first()
            if pending is not None:
                raise ToolInputError(
                    f"proposal {pending.id} is already pending for this discrepancy"
                )
            result = conn.execute(
                sa.insert(s.proposals).values(
                    created_at=self._clock(),
                    discrepancy_id=discrepancy_id,
                    kind=kind,
                    item_id=item_id,
                    delta=delta,
                    reason=reason,
                    evidence=json.dumps(sorted(set(evidence))),
                    status=ProposalStatus.PENDING.value,
                )
            )
            assert result.inserted_primary_key is not None
            proposal_id = int(result.inserted_primary_key[0])
        return {
            "proposal_id": proposal_id,
            "status": ProposalStatus.PENDING.value,
            "note": "Recorded only. Nothing was changed; a person must approve this proposal.",
        }

    @staticmethod
    def _check_evidence(world: World, evidence: list[str]) -> None:
        ledger_ids = {e.id for e in world.ledger}
        message_ids = {m.id for m in world.messages}
        order_item_ids = {oi.id for oi in world.order_items}
        known = {"ledger": ledger_ids, "message": message_ids, "order_item": order_item_ids}
        for ref in evidence:
            parsed = _EVIDENCE_REF.match(ref)
            if parsed is None:
                raise ToolInputError(
                    f"bad evidence reference {ref!r}; "
                    "use ledger:<id>, message:<id> or order_item:<id>"
                )
            if int(parsed.group(2)) not in known[parsed.group(1)]:
                raise ToolInputError(f"evidence {ref!r} does not exist")
