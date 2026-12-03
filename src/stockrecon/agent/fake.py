"""A deterministic stand-in for the model, driven by the rule-based classifier.

It speaks the same protocol as a real model: it reads the transcript, asks for tool calls,
and finishes by calling `submit_diagnosis`. This lets the full graph (tool loop, validation,
approval, verification) run in CI quickly and for free. It says nothing about how well a real
model performs; that is what the M4 evaluation is for.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from .llm import LLMReply, Message, ToolSpec, Usage, text_block, tool_use_block
from .prompts import extract_case
from .rules import Call, Observation, Verdict, decide, record_only
from .toolspec import SUBMIT


def _first_text(message: Message) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] for b in content if b.get("type") == "text")


class FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        self.calls += 1
        case = extract_case(_first_text(messages[0]))
        pending: dict[str, tuple[str, dict[str, object]]] = {}
        observed: list[Observation] = []
        failed: set[tuple[str, str]] = set()
        issued = 0
        for message in messages[1:]:
            if not isinstance(message["content"], list):
                continue
            for block in message["content"]:
                if block["type"] == "tool_use":
                    issued += 1
                    pending[block["id"]] = (block["name"], block["input"])
                elif block["type"] == "tool_result":
                    name, args = pending[block["tool_use_id"]]
                    if block.get("is_error"):
                        failed.add((name, json.dumps(args, sort_keys=True)))
                    elif name != SUBMIT:
                        observed.append((name, args, json.loads(block["content"])))

        step = decide(case, observed)
        if isinstance(step, Verdict):
            return self._submit(step, issued)
        if any((c.name, json.dumps(c.input, sort_keys=True)) in failed for c in step):
            return self._submit(Verdict("UNKNOWN", "A needed tool call was rejected.", []), issued)
        return self._calls(step, issued)

    @staticmethod
    def _calls(step: list[Call], issued: int) -> LLMReply:
        blocks = [text_block("Checking the records.")]
        for offset, call in enumerate(step):
            blocks.append(
                tool_use_block(f"toolu_fake_{issued + offset + 1}", call.name, call.input)
            )
        return LLMReply(blocks, "tool_use", Usage())

    @staticmethod
    def _submit(verdict: Verdict, issued: int) -> LLMReply:
        payload = {
            "root_cause": verdict.root_cause,
            "explanation": verdict.explanation,
            "evidence": verdict.evidence,
        }
        blocks = [
            text_block("I have enough to decide."),
            tool_use_block(f"toolu_fake_{issued + 1}", SUBMIT, payload),
        ]
        return LLMReply(blocks, "tool_use", Usage())


class RecordOnlyFake:
    """Stand-in for the no-tools ablation: answers from the case record and nothing else."""

    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        case = extract_case(_first_text(messages[0]))
        return FakeLLM._submit(record_only(case), 0)
