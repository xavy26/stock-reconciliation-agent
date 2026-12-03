"""A thin provider interface for the language model.

The graph talks to `LLM.complete` and nothing else. Messages use Anthropic-style content
blocks (`text`, `tool_use`, `tool_result`) because that is the most expressive common shape;
other providers can be adapted behind the same protocol.

Two implementations:

* `AnthropicLLM` calls the Claude API. It needs `pip install 'stock-reconciliation-agent[llm]'`
  and credentials from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
  It is never constructed unless a caller asks for it, so tests and CI never spend money.
* `ScriptedLLM` replays a fixed list of replies. Tests use it to simulate a model that
  misbehaves, including one that obeys instructions planted in free-text fields.

The deterministic rule-driven model used in CI lives in `fake.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

Block = dict[str, Any]
Message = dict[str, Any]

DEFAULT_MODEL = "claude-opus-5-5"


class LLMError(RuntimeError):
    """The model could not be reached or refused to answer. The run escalates, not crashes."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class LLMReply:
    content: list[Block]
    stop_reason: str  # "tool_use", "end_turn", "max_tokens" or "refusal"
    usage: Usage = field(default_factory=Usage)

    @property
    def tool_uses(self) -> list[Block]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class LLM(Protocol):
    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply: ...


def text_block(text: str) -> Block:
    return {"type": "text", "text": text}


def tool_use_block(call_id: str, name: str, tool_input: dict[str, Any]) -> Block:
    return {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}


class ScriptedLLM:
    """Replays replies in order. Each item is a reply or a function of the transcript."""

    def __init__(self, script: Sequence[LLMReply | Callable[[Sequence[Message]], LLMReply]]):
        self._script = list(script)
        self.calls = 0

    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        if self.calls >= len(self._script):
            raise LLMError("script exhausted")
        item = self._script[self.calls]
        self.calls += 1
        return item(messages) if callable(item) else item


class AnthropicLLM:
    """Claude through the official SDK. Thinking blocks are kept and replayed unchanged."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 4096,
        effort: str | None = None,
        client: Any | None = None,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the optional extra
                raise LLMError("the anthropic package is missing; install the 'llm' extra") from exc
            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort

    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": list(messages),
            "tools": [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ],
            # Forced tool choice is rejected by the newest models, so the system prompt
            # and the graph (which re-prompts) steer the model instead.
            "tool_choice": {"type": "auto"},
        }
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        try:
            response = self._client.messages.create(**request)
        except Exception as exc:  # SDK errors already carry retries; surface one clean error
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        content = [block.model_dump(mode="json", exclude_none=True) for block in response.content]
        return LLMReply(
            content=content,
            stop_reason=str(response.stop_reason),
            usage=Usage(response.usage.input_tokens, response.usage.output_tokens),
        )
