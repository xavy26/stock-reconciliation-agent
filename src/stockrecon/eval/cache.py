"""Record and replay model calls so a published evaluation can be re-run for free."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from ..agent.llm import LLM, LLMError, LLMReply, Message, ToolSpec, Usage


def _key(model: str, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> str:
    payload = json.dumps(
        {
            "model": model,
            "system": system,
            "messages": list(messages),
            "tools": [[t.name, t.description, t.input_schema] for t in tools],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class CachedLLM:
    """Wraps a model. Hits are served from a JSONL file; misses call the model and are saved.

    With `replay_only=True` a miss is an error, so a re-run can never spend money by accident.
    """

    def __init__(self, inner: LLM | None, path: Path, model: str, replay_only: bool = False):
        self.inner, self.path, self.model, self.replay_only = inner, path, model, replay_only
        self.hits = self.misses = 0
        self._store: dict[str, dict[str, object]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self._store[row["key"]] = row

    def complete(
        self, *, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        key = _key(self.model, system, messages, tools)
        row = self._store.get(key)
        if row is not None:
            self.hits += 1
            usage = row["usage"]
            assert isinstance(usage, list)
            return LLMReply(row["content"], str(row["stop_reason"]), Usage(*usage))  # type: ignore[arg-type]
        if self.replay_only or self.inner is None:
            raise LLMError("cache miss in replay-only mode")
        reply = self.inner.complete(system=system, messages=messages, tools=tools)
        self.misses += 1
        row = {
            "key": key,
            "content": reply.content,
            "stop_reason": reply.stop_reason,
            "usage": [reply.usage.input_tokens, reply.usage.output_tokens],
        }
        self._store[key] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        return reply
