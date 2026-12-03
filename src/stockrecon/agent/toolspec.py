"""The tool surface the model sees, with strict input validation.

The model gets the read-only investigation tools plus `submit_diagnosis`. It does not get
`propose_fix`: amounts are computed by code, and the graph files the proposal itself after
the diagnosis passes validation. The model therefore has no write tool at all.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..models import FaultType, MovementKind
from ..tools import InvestigationTools, ToolInputError
from .llm import ToolSpec

UNKNOWN = "UNKNOWN"
ROOT_CAUSES: tuple[str, ...] = (*[f.value for f in FaultType], UNKNOWN)
RootCause = Literal[
    "DOUBLE_DEDUCTION_RETRY",
    "MISSING_RESTORE",
    "WRONG_DEDUCTION_PATH",
    "OUT_OF_ORDER_RESTORE",
    "UNEXPLAINED_ADJUSTMENT",
    "STALE_RECIPE",
    "COUNTER_DRIFT",
    "UNKNOWN",
]
assert set(ROOT_CAUSES) == set(RootCause.__args__)  # type: ignore[attr-defined]

MovementName = Literal["OPENING", "PURCHASE", "SALE", "RETURN", "ADJUSTMENT", "CORRECTION"]
assert {m.value for m in MovementKind} == set(MovementName.__args__)  # type: ignore[attr-defined]

EVIDENCE_REF = re.compile(r"^(ledger|message|order_item):(\d+)$")
MAX_EXPLANATION = 800
MAX_EVIDENCE = 12


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetItemInput(_Input):
    item_id: int


class GetLedgerEntriesInput(_Input):
    item_id: int
    kind: MovementName | None = None
    order_item_id: int | None = None
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


class TraceOrderInput(_Input):
    order_item_id: int


class GetMessageLogInput(_Input):
    order_item_id: int | None = None
    key: str | None = None
    topic: str | None = None
    status: str | None = None
    limit: int = Field(default=50, ge=1, le=200)


class GetRecipeInput(_Input):
    prepared_id: int
    at: str | None = Field(default=None, description="ISO 8601 time; adds the version in force")


class SubmitDiagnosisInput(_Input):
    root_cause: RootCause
    explanation: str = Field(min_length=1, max_length=MAX_EXPLANATION)
    evidence: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE)

    @field_validator("evidence")
    @classmethod
    def _refs_are_well_formed(cls, refs: list[str]) -> list[str]:
        for ref in refs:
            if not EVIDENCE_REF.match(ref):
                raise ValueError(f"bad evidence reference {ref!r}")
        return sorted(set(refs))


_READ_TOOLS: dict[str, tuple[str, type[_Input], str]] = {
    "get_item": (
        "Item details: ledger balance, legacy counter and which prepared items use it.",
        GetItemInput,
        "get_item",
    ),
    "get_ledger_entries": (
        "Ledger rows for an item, newest first. Optional filters: kind, order_item_id.",
        GetLedgerEntriesInput,
        "get_ledger_entries",
    ),
    "trace_order": (
        "Everything about one order item: the order, its ledger rows, its messages, the "
        "expected stock effect and the actual one.",
        TraceOrderInput,
        "trace_order",
    ),
    "get_message_log": (
        "Delivered messages, newest first. Give at least one filter: order_item_id, key, "
        "topic or status.",
        GetMessageLogInput,
        "get_message_log",
    ),
    "get_recipe": (
        "Every recipe version of a prepared item; with `at`, the version in force then.",
        GetRecipeInput,
        "get_recipe",
    ),
}

SUBMIT = "submit_diagnosis"
READ_TOOL_NAMES = frozenset(_READ_TOOLS)

_SUBMIT_DESCRIPTION = (
    "Finish the investigation. Name the root cause from the fixed list, explain it in plain "
    "words, and cite the records that prove it as ledger:<id>, message:<id> or "
    "order_item:<id>. Cite only records you have seen in tool results or in the case. "
    "Use UNKNOWN when the evidence does not settle it. Do not state any amounts to apply: "
    "the system computes the correction."
)


def tool_specs(read_tools: bool = True) -> list[ToolSpec]:
    """The model's tools. `read_tools=False` leaves only `submit_diagnosis` (the no-tools
    ablation: the model must answer from the discrepancy record alone)."""
    specs = [
        ToolSpec(name, description, model.model_json_schema())
        for name, (description, model, _) in _READ_TOOLS.items()
        if read_tools
    ]
    specs.append(ToolSpec(SUBMIT, _SUBMIT_DESCRIPTION, SubmitDiagnosisInput.model_json_schema()))
    return specs


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors(include_url=False):
        where = ".".join(str(p) for p in err["loc"]) or "input"
        parts.append(f"{where}: {err['msg']}")
    return "; ".join(parts)


def run_read_tool(tools: InvestigationTools, name: str, raw: Any) -> dict[str, Any]:
    """Validate the model's arguments, then run the tool. Raises ToolInputError on any problem."""
    if name not in _READ_TOOLS:
        raise ToolInputError(f"unknown tool {name!r}; available: {sorted(_READ_TOOLS)}")
    _, model, method_name = _READ_TOOLS[name]
    try:
        args = model.model_validate(raw)
    except ValidationError as exc:
        raise ToolInputError(_format_validation_error(exc)) from exc
    method: Callable[..., dict[str, Any]] = getattr(tools, method_name)
    return method(**args.model_dump())


def parse_diagnosis(raw: Any) -> SubmitDiagnosisInput:
    try:
        return SubmitDiagnosisInput.model_validate(raw)
    except ValidationError as exc:
        raise ToolInputError(_format_validation_error(exc)) from exc


_REF_KEYS = {"ledger_id": "ledger", "message_id": "message", "order_item_id": "order_item"}


def collect_refs(value: Any) -> set[str]:
    """Every record id mentioned in a tool result, as evidence references."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _REF_KEYS and isinstance(item, int):
                found.add(f"{_REF_KEYS[key]}:{item}")
            else:
                found |= collect_refs(item)
        suspect_type = value.get("type")
        if suspect_type in ("order_item", "ledger_entry") and isinstance(value.get("id"), int):
            prefix = "order_item" if suspect_type == "order_item" else "ledger"
            found.add(f"{prefix}:{value['id']}")
    elif isinstance(value, list):
        for item in value:
            found |= collect_refs(item)
    return found
