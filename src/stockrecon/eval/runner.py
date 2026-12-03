"""Run systems over seeded scenario worlds and collect scored rows."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..agent import FakeLLM, RecordOnlyFake
from ..agent.llm import LLM
from .cases import build_world, cases_for
from .metrics import render_markdown, summarize
from .systems import SystemRun, run_agent_system, run_record_only, run_rules

# Systems that never call a language model. `fake-*` are the rule-driven stand-ins (they test
# the graph, not a model). `agent` and `agent-no-tools` need a real model.
OFFLINE = ("rules", "record-only", "fake-agent", "fake-agent-no-tools")
LIVE = ("agent", "agent-no-tools")
ALL_SYSTEMS = (*OFFLINE, *LIVE)

LLMFactory = Callable[[str], LLM]


def _run_system(
    name: str,
    world: Any,
    directory: Path,
    cases: list[Any],
    llm_factory: LLMFactory | None,
    wrap_offline: Callable[[LLM], LLM],
) -> SystemRun:
    if name == "rules":
        return run_rules(world, directory, cases)
    if name == "record-only":
        return run_record_only(world, directory, cases)
    if name == "fake-agent":
        return run_agent_system(
            world, directory, cases, wrap_offline(FakeLLM()), tools_enabled=True
        )
    if name == "fake-agent-no-tools":
        return run_agent_system(
            world, directory, cases, wrap_offline(RecordOnlyFake()), tools_enabled=False
        )
    if name in LIVE:
        if llm_factory is None:
            raise ValueError(f"system {name!r} needs a model; none was provided")
        return run_agent_system(
            world, directory, cases, llm_factory(name), tools_enabled=name == "agent"
        )
    raise ValueError(f"unknown system {name!r}; choose from {ALL_SYSTEMS}")


def run_eval(
    systems: list[str],
    seeds: list[int],
    styles: list[str],
    injections: int,
    llm_factory: LLMFactory | None = None,
    models: dict[str, str] | None = None,
    progress: Callable[[str], None] | None = None,
    wrap_offline: Callable[[LLM], LLM] = lambda llm: llm,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for style in styles:
        for seed in seeds:
            world = build_world(seed, style, injections)
            cases = cases_for(world, seed, style)
            for name in systems:
                if progress:
                    progress(f"seed {seed} logs={style} system={name} ({len(cases)} cases)")
                with tempfile.TemporaryDirectory() as tmp:
                    run = _run_system(name, world, Path(tmp), cases, llm_factory, wrap_offline)
                for case in cases:
                    p = run.predictions[case.discrepancy_id]
                    rows.append(
                        {
                            "system": name,
                            "seed": seed,
                            "style": style,
                            "discrepancy_id": case.discrepancy_id,
                            "truth": case.truth.value,
                            "gold_evidence": sorted(case.gold_evidence),
                            "injected": case.injected,
                            "clean_afterwards": run.clean_afterwards,
                            **asdict(p),
                        }
                    )
    config = {
        "seeds": seeds,
        "styles": styles,
        "injections": injections,
        "systems": systems,
        "models": models or {},
    }
    summary = summarize(rows, models)
    return {
        "config": config,
        "summary": summary,
        "rows": rows,
        "markdown": render_markdown(summary, config),
    }
