"""Run report: structured data plus a markdown rendering for people."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RunReport:
    run_id: str
    outcomes: list[dict[str, Any]]
    tokens_in: int
    tokens_out: int
    llm_calls: int
    tool_calls: int

    @property
    def counts(self) -> dict[str, int]:
        return dict(Counter(o["status"] for o in self.outcomes))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "counts": self.counts}

    def to_markdown(self) -> str:
        lines = [f"# Reconciliation run `{self.run_id}`", ""]
        counts = ", ".join(f"{n} {status}" for status, n in sorted(self.counts.items()))
        lines.append(f"**Outcomes:** {counts or 'nothing to do'}")
        lines.append(
            f"**Effort:** {self.llm_calls} model calls, {self.tool_calls} tool calls, "
            f"{self.tokens_in} input and {self.tokens_out} output tokens."
        )
        lines.append("")
        for o in self.outcomes:
            lines.append(f"## `{o['discrepancy_id']}`: {o['status']}")
            if o.get("kind"):
                lines.append(
                    f"Item {o['item_id']}, {o['kind']}: off by {o['delta']:+d} (actual - expected)."
                )
            if o.get("root_cause"):
                lines.append(f"- **Root cause:** {o['root_cause']}")
            if o.get("explanation"):
                lines.append(f"- **Why:** {o['explanation']}")
            if o.get("evidence"):
                lines.append(f"- **Evidence:** {', '.join(o['evidence'])}")
            if o.get("proposal_id") is not None:
                lines.append(
                    f"- **Proposal {o['proposal_id']}:** correction of {o['correction']:+d}"
                    if o.get("correction")
                    else f"- **Proposal {o['proposal_id']}:** counter sync"
                )
            if o.get("note"):
                lines.append(f"- **Result:** {o['note']}")
            lines.append("")
        return "\n".join(lines)
