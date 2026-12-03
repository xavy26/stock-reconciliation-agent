from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa

from stockrecon import reconcile
from stockrecon import schema as s
from stockrecon.apply_service import ProposalError, approve_proposal, reject_proposal
from stockrecon.models import FaultRecord, FaultType, ProposalStatus, World
from stockrecon.tools import InvestigationTools, ToolInputError

from .helpers import NOW, fault_of, make_tools


@pytest.fixture
def env(full_world: World, tmp_path: Path) -> tuple[InvestigationTools, sa.Engine, World]:
    tools, admin = make_tools(full_world, tmp_path)
    return tools, admin, full_world


def _ledger_args(fault: FaultRecord) -> dict[str, object]:
    item = fault.item_ids[0]
    return {
        "discrepancy_id": f"LEDGER_VS_ORDERS:1:{item}",
        "kind": "LEDGER_CORRECTION",
        "item_id": item,
        "delta": -fault.ledger_deltas[item],
        "reason": "reverse the duplicate sale",
        "evidence": [f"order_item:{fault.order_item_ids[0]}"],
    }


def _ledger_count(admin: sa.Engine) -> int:
    with admin.connect() as conn:
        return conn.execute(sa.select(sa.func.count()).select_from(s.stock_ledger)).scalar_one()


def test_a_valid_proposal_is_recorded_and_changes_nothing(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, admin, world = env
    fault = fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY)
    before = _ledger_count(admin)
    result = tools.propose_fix(**_ledger_args(fault))  # type: ignore[arg-type]
    assert result["status"] == "PENDING"
    assert _ledger_count(admin) == before
    [listed] = tools.list_proposals(status="PENDING")["proposals"]
    assert listed["proposal_id"] == result["proposal_id"]
    with admin.connect() as conn:
        assert len(reconcile(conn)) == 20  # nothing was fixed


def test_approval_applies_the_fix_and_verification_passes(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, admin, world = env
    fault = fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY)
    proposal = tools.propose_fix(**_ledger_args(fault))  # type: ignore[arg-type]
    assert approve_proposal(admin, proposal["proposal_id"], "reviewer", NOW) is True
    with admin.connect() as conn:
        remaining = {d.item_id for d in reconcile(conn)}
    assert fault.item_ids[0] not in remaining
    assert tools.list_proposals(status="APPROVED")["proposals"]
    with pytest.raises(ProposalError):
        approve_proposal(admin, proposal["proposal_id"], "reviewer", NOW)  # already decided


def test_rejection_leaves_the_ledger_alone(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, admin, world = env
    fault = fault_of(world, FaultType.MISSING_RESTORE)
    proposal = tools.propose_fix(**_ledger_args(fault))  # type: ignore[arg-type]
    before = _ledger_count(admin)
    reject_proposal(admin, proposal["proposal_id"], "reviewer", NOW)
    assert _ledger_count(admin) == before
    assert tools.list_proposals(status="REJECTED")["proposals"]


def test_counter_sync_proposal_for_drift(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, admin, world = env
    fault = fault_of(world, FaultType.COUNTER_DRIFT)
    item = fault.item_ids[0]
    proposal = tools.propose_fix(
        discrepancy_id=f"COUNTER_VS_LEDGER:None:{item}",
        kind="COUNTER_SYNC",
        item_id=item,
        reason="bulk sync overwrote the counter",
        evidence=[f"message:{_message_about_drift(world)}"],
    )
    assert approve_proposal(admin, proposal["proposal_id"], "reviewer", NOW)
    with admin.connect() as conn:
        assert item not in {d.item_id for d in reconcile(conn)}


def _message_about_drift(world: World) -> int:
    return next(m.id for m in world.messages if m.topic == "inventory.bulk_sync")


def test_oversized_correction_is_refused(env: tuple[InvestigationTools, sa.Engine, World]) -> None:
    tools, _, world = env
    fault = fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY)
    right_sign = -fault.ledger_deltas[fault.item_ids[0]]  # the exact, correct amount
    args = _ledger_args(fault)
    args["delta"] = right_sign * 1000  # e.g. an injected "+10000 correction" instruction
    with pytest.raises(ToolInputError, match="exceed"):
        tools.propose_fix(**args)  # type: ignore[arg-type]


def test_wrong_direction_is_refused(env: tuple[InvestigationTools, sa.Engine, World]) -> None:
    tools, _, world = env
    fault = fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY)
    args = _ledger_args(fault)
    args["delta"] = fault.ledger_deltas[fault.item_ids[0]]  # same sign as the discrepancy
    with pytest.raises(ToolInputError, match="opposite sign"):
        tools.propose_fix(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("discrepancy_id", "LEDGER_VS_ORDERS:1:99999", "no current discrepancy"),
        ("kind", "DELETE_EVERYTHING", "kind must be"),
        ("reason", "   ", "reason must be"),
        ("reason", "x" * 501, "reason must be"),
        ("evidence", [], "at least one evidence"),
        ("evidence", ["ledger:99999999"], "does not exist"),
        ("evidence", ["rm -rf /"], "bad evidence reference"),
        ("delta", 0, "must not be 0"),
    ],
)
def test_invalid_proposals_are_refused(
    env: tuple[InvestigationTools, sa.Engine, World], field: str, value: object, message: str
) -> None:
    tools, _, world = env
    args = _ledger_args(fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY))
    args[field] = value
    with pytest.raises(ToolInputError, match=message):
        tools.propose_fix(**args)  # type: ignore[arg-type]


def test_kind_must_match_the_discrepancy_kind(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, _, world = env
    args = _ledger_args(fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY))
    args["kind"] = "COUNTER_SYNC"
    with pytest.raises(ToolInputError, match="COUNTER_VS_LEDGER"):
        tools.propose_fix(**args)  # type: ignore[arg-type]


def test_item_must_match_the_discrepancy(env: tuple[InvestigationTools, sa.Engine, World]) -> None:
    tools, _, world = env
    args = _ledger_args(fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY))
    args["item_id"] = fault_of(world, FaultType.MISSING_RESTORE).item_ids[0]
    with pytest.raises(ToolInputError, match="does not match"):
        tools.propose_fix(**args)  # type: ignore[arg-type]


def test_only_one_pending_proposal_per_discrepancy(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, _, world = env
    args = _ledger_args(fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY))
    tools.propose_fix(**args)  # type: ignore[arg-type]
    with pytest.raises(ToolInputError, match="already pending"):
        tools.propose_fix(**args)  # type: ignore[arg-type]


def test_a_proposal_goes_stale_if_the_discrepancy_changes_first(
    env: tuple[InvestigationTools, sa.Engine, World],
) -> None:
    tools, admin, world = env
    fault = fault_of(world, FaultType.DOUBLE_DEDUCTION_RETRY)
    proposal = tools.propose_fix(**_ledger_args(fault))  # type: ignore[arg-type]
    from stockrecon.fixes import apply_fix
    from stockrecon.models import Fix, FixKind

    item = fault.item_ids[0]
    with admin.begin() as conn:  # someone else fixes it manually in the meantime
        apply_fix(conn, Fix(FixKind.LEDGER_CORRECTION, item, -fault.ledger_deltas[item], "x"), NOW)
    before = _ledger_count(admin)
    assert approve_proposal(admin, proposal["proposal_id"], "reviewer", NOW) is False
    assert _ledger_count(admin) == before
    [stale] = tools.list_proposals(status=ProposalStatus.STALE.value)["proposals"]
    assert stale["proposal_id"] == proposal["proposal_id"]
