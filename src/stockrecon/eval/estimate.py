"""Cost estimate for the live systems, computed without calling any model.

A rule-driven stand-in plays the investigation; the size of each call is measured from the
real prompts, tool schemas and tool results. Tokens are approximated from characters, so the
answer is an order of magnitude, not a quote. Thinking tokens are unknown until a real run,
so the output side is shown as a range.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from ..agent import LLMReply, Usage
from ..agent.llm import LLM, Message, ToolSpec
from .cost import PRICES, estimate_usd
from .runner import run_eval

_CHARS_PER_TOKEN = 3.5


class _Metered:
    def __init__(self, inner: LLM) -> None:
        self.inner = inner

    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        reply = self.inner.complete(system=system, messages=messages, tools=tools)
        chars_in = (
            len(system)
            + len(json.dumps(list(messages)))
            + len(json.dumps([[t.name, t.description, t.input_schema] for t in tools]))
        )
        chars_out = len(json.dumps(reply.content))
        return LLMReply(
            reply.content,
            reply.stop_reason,
            Usage(math.ceil(chars_in / _CHARS_PER_TOKEN), math.ceil(chars_out / _CHARS_PER_TOKEN)),
        )


def estimate(seeds: list[int], styles: list[str], injections: int, model: str) -> str:
    totals = {}
    for fake, live in (("fake-agent", "agent"), ("fake-agent-no-tools", "agent-no-tools")):
        result = run_eval([fake], seeds, styles, injections, wrap_offline=_Metered)
        rows = result["rows"]
        totals[live] = (
            len(rows),
            sum(r["tokens_in"] for r in rows),
            sum(r["tokens_out"] for r in rows),
            sum(r["llm_calls"] for r in rows),
        )

    lines = [f"Estimated live cost for seeds {seeds}, logs {styles}, model {model}", ""]
    grand_low = grand_high = 0.0
    for live, (cases, tin, tout, calls) in totals.items():
        low = estimate_usd(model, tin, tout)
        high = estimate_usd(model, tin * 2, tout * 4 + calls * 1500)
        if low is None or high is None:
            lines.append(f"{live}: {cases} cases, ~{tin} input tokens (no price known for {model})")
            continue
        grand_low += low
        grand_high += high
        lines.append(
            f"{live}: {cases} cases, ~{calls} model calls, ~{tin:,} input and ~{tout:,} output "
            f"tokens at the minimum -> ${low:.2f} to ${high:.2f}"
        )
    lines += [
        "",
        f"Total: ${grand_low:.2f} to ${grand_high:.2f}. "
        f"List prices per million tokens, input/output: {PRICES.get(model)}.",
        "The low end assumes the transcripts match the rule-driven stand-in and no thinking "
        "tokens; the high end doubles input (longer real investigations) and adds thinking.",
        "Re-runs are free: replies are cached and `--replay-only` refuses to call the model.",
    ]
    return "\n".join(lines)
