"""End-to-end through the MCP protocol, using the SDK's in-memory transport."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from mcp import Client

from stockrecon.mcp_server import build_server
from stockrecon.models import FaultType, World

from .helpers import fault_of, make_tools

EXPECTED_TOOLS = {
    "list_discrepancies",
    "get_item",
    "get_ledger_entries",
    "trace_order",
    "get_message_log",
    "get_recipe",
    "list_proposals",
    "propose_fix",
}


def _structured(result: Any) -> dict[str, Any]:
    assert result.structured_content is not None
    return dict(result.structured_content)


def test_server_exposes_only_the_expected_tools_with_correct_hints(
    full_world: World, tmp_path: Path
) -> None:
    tools, _ = make_tools(full_world, tmp_path)

    async def run() -> None:
        async with Client(build_server(tools)) as client:
            listed = (await client.list_tools()).tools
            assert {t.name for t in listed} == EXPECTED_TOOLS
            by_name = {t.name: t for t in listed}
            for name in EXPECTED_TOOLS - {"propose_fix"}:
                annotations = by_name[name].annotations
                assert annotations is not None
                assert annotations.read_only_hint is True
            propose = by_name["propose_fix"].annotations
            assert propose is not None
            assert propose.read_only_hint is False
            assert propose.destructive_hint is False

    asyncio.run(run())


def test_investigate_and_propose_through_the_protocol(full_world: World, tmp_path: Path) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    fault = fault_of(full_world, FaultType.DOUBLE_DEDUCTION_RETRY)
    item = fault.item_ids[0]

    async def run() -> None:
        async with Client(build_server(tools)) as client:
            found = _structured(await client.call_tool("list_discrepancies", {"limit": 200}))
            assert found["total"] == 20
            trace = _structured(
                await client.call_tool("trace_order", {"order_item_id": fault.order_item_ids[0]})
            )
            assert len(trace["messages"]) >= 2
            proposed = _structured(
                await client.call_tool(
                    "propose_fix",
                    {
                        "discrepancy_id": f"LEDGER_VS_ORDERS:1:{item}",
                        "kind": "LEDGER_CORRECTION",
                        "item_id": item,
                        "delta": -fault.ledger_deltas[item],
                        "reason": "reverse duplicate sale",
                        "evidence": [f"order_item:{fault.order_item_ids[0]}"],
                    },
                )
            )
            assert proposed["status"] == "PENDING"

    asyncio.run(run())


def test_tool_errors_come_back_as_errors_not_crashes(full_world: World, tmp_path: Path) -> None:
    tools, _ = make_tools(full_world, tmp_path)

    async def run() -> None:
        async with Client(build_server(tools)) as client:
            result = await client.call_tool("get_item", {"item_id": 99999})
            assert result.is_error is True
            bad = await client.call_tool(
                "propose_fix",
                {
                    "discrepancy_id": "nope",
                    "kind": "LEDGER_CORRECTION",
                    "item_id": 1,
                    "delta": -1,
                    "reason": "r",
                    "evidence": ["ledger:1"],
                },
            )
            assert bad.is_error is True
            # The server keeps working after an error.
            again = await client.call_tool("list_discrepancies", {"limit": 1})
            assert again.is_error is False

    asyncio.run(run())
