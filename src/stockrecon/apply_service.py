"""The privileged half of the human-in-the-loop gate.

The agent can only insert proposals. Turning a proposal into a ledger row happens here, with
a connection the agent never receives, and only after a person approves. The proposal is
re-checked against the live data first, because the world may have changed since it was made.
"""

from __future__ import annotations

from datetime import datetime

import sqlalchemy as sa

from . import schema as s
from .fixes import apply_fix
from .models import DiscrepancyKind, Fix, FixKind, ProposalStatus
from .reconciler import reconcile


class ProposalError(ValueError):
    pass


def _load_pending(conn: sa.Connection, proposal_id: int) -> sa.Row[tuple[object, ...]]:
    row = conn.execute(sa.select(s.proposals).where(s.proposals.c.id == proposal_id)).first()
    if row is None:
        raise ProposalError(f"unknown proposal {proposal_id}")
    if row.status != ProposalStatus.PENDING.value:
        raise ProposalError(f"proposal {proposal_id} is {row.status}, not PENDING")
    return row


def _decide(
    conn: sa.Connection, proposal_id: int, status: ProposalStatus, by: str, now: datetime
) -> None:
    conn.execute(
        sa.update(s.proposals)
        .where(s.proposals.c.id == proposal_id)
        .values(status=status.value, decided_by=by, decided_at=now)
    )


def approve_proposal(engine: sa.Engine, proposal_id: int, decided_by: str, now: datetime) -> bool:
    """Apply an approved proposal. Returns False (and marks it STALE) if it no longer fits."""
    with engine.begin() as conn:
        row = _load_pending(conn, proposal_id)
        current = {d.id: d for d in reconcile(conn)}
        match = current.get(row.discrepancy_id)
        still_valid = match is not None and match.item_id == row.item_id
        if still_valid and row.kind == FixKind.LEDGER_CORRECTION.value:
            assert match is not None
            still_valid = (
                match.kind is DiscrepancyKind.LEDGER_VS_ORDERS
                and (row.delta > 0) != (match.delta > 0)
                and abs(row.delta) <= abs(match.delta)
            )
        if not still_valid:
            _decide(conn, proposal_id, ProposalStatus.STALE, decided_by, now)
            return False
        apply_fix(conn, Fix(FixKind(row.kind), row.item_id, row.delta, row.reason), now)
        _decide(conn, proposal_id, ProposalStatus.APPROVED, decided_by, now)
        return True


def reject_proposal(engine: sa.Engine, proposal_id: int, decided_by: str, now: datetime) -> None:
    with engine.begin() as conn:
        _load_pending(conn, proposal_id)
        _decide(conn, proposal_id, ProposalStatus.REJECTED, decided_by, now)
