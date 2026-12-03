"""Pieces of the agent in isolation: tool validation, the rules, the Claude adapter, the CLI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from stockrecon import generate, reconcile
from stockrecon.agent import DEFAULT_MODEL, AnthropicLLM, LLMError
from stockrecon.agent.prompts import build_case_prompt, extract_case
from stockrecon.agent.rules import Call, Verdict, decide, run_baseline
from stockrecon.agent.toolspec import (
    collect_refs,
    parse_diagnosis,
    run_read_tool,
    tool_specs,
)
from stockrecon.cli import main
from stockrecon.db import make_engine, save_world
from stockrecon.models import DiscrepancyKind, FaultType, World
from stockrecon.reconciler import reconcile_world
from stockrecon.tools import ToolInputError, discrepancy_to_dict

from .conftest import small_config
from .helpers import make_tools


# -- tool surface -----------------------------------------------------------------------
def test_the_model_gets_read_tools_and_a_diagnosis_tool_but_no_write_tool() -> None:
    names = {t.name for t in tool_specs()}
    assert names == {
        "get_item",
        "get_ledger_entries",
        "trace_order",
        "get_message_log",
        "get_recipe",
        "submit_diagnosis",
    }
    assert not any("propose" in n or "apply" in n or "sql" in n for n in names)


def test_schemas_are_plain_objects_with_inline_enums() -> None:
    for spec in tool_specs():
        assert spec.input_schema["type"] == "object"
    submit = next(t for t in tool_specs() if t.name == "submit_diagnosis")
    root_cause = submit.input_schema["properties"]["root_cause"]
    assert "UNKNOWN" in root_cause["enum"] and "$ref" not in root_cause
    assert submit.input_schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "name, args",
    [
        ("drop_table", {}),
        ("get_item", {}),
        ("get_item", {"item_id": "abc"}),
        ("get_item", {"item_id": 1, "extra": True}),
        ("get_ledger_entries", {"item_id": 1, "kind": "BOGUS"}),
        ("get_ledger_entries", {"item_id": 1, "limit": 0}),
        ("get_ledger_entries", {"item_id": 1, "limit": 100_000}),
        ("get_message_log", {}),
        ("get_recipe", {"prepared_id": 1, "at": "yesterday-ish"}),
    ],
)
def test_bad_tool_calls_are_rejected_with_a_message(
    full_world: World, tmp_path: Path, name: str, args: dict[str, Any]
) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    with pytest.raises(ToolInputError):
        run_read_tool(tools, name, args)


def test_good_tool_calls_run(full_world: World, tmp_path: Path) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    item = full_world.manifest[0].item_ids[0]
    result = run_read_tool(tools, "get_ledger_entries", {"item_id": item, "limit": 3})
    assert len(result["entries"]) == 3


def test_diagnosis_parsing() -> None:
    ok = parse_diagnosis(
        {"root_cause": "MISSING_RESTORE", "explanation": "e", "evidence": ["ledger:2", "ledger:2"]}
    )
    assert ok.evidence == ["ledger:2"]
    for bad in (
        {"root_cause": "NOPE", "explanation": "e", "evidence": []},
        {"root_cause": "UNKNOWN", "explanation": "", "evidence": []},
        {"root_cause": "UNKNOWN", "explanation": "e", "evidence": ["row 7"]},
        {"root_cause": "UNKNOWN", "explanation": "e", "evidence": [], "delta": 5},
        {
            "root_cause": "UNKNOWN",
            "explanation": "e",
            "evidence": ["ledger:1"] * 20 + ["ledger:2"] * 20,
        },
        "not an object",
    ):
        with pytest.raises(ToolInputError):
            parse_diagnosis(bad)


def test_collect_refs_finds_every_record_a_result_mentions() -> None:
    result = {
        "entries": [{"ledger_id": 5, "order_item_id": 9}],
        "messages": [{"message_id": 3}],
        "suspects": [{"type": "order_item", "id": 11}, {"type": "ledger_entry", "id": 12}],
        "total": 4,
    }
    assert collect_refs(result) == {
        "ledger:5",
        "order_item:9",
        "message:3",
        "order_item:11",
        "ledger:12",
    }


def test_case_prompt_round_trips(full_world: World) -> None:
    discrepancy = reconcile_world(full_world)[0]
    case = discrepancy_to_dict(discrepancy)
    assert extract_case(build_case_prompt(case, ["COUNTER_VS_LEDGER:None:6"])) == case
    with pytest.raises(ValueError):
        extract_case("no json here")


# -- the rule-based classifier (also baseline (a) for the evaluation) -----------------------
def test_rules_ask_for_evidence_before_concluding(full_world: World) -> None:
    case = next(
        discrepancy_to_dict(d)
        for d in reconcile_world(full_world)
        if d.kind is DiscrepancyKind.LEDGER_VS_ORDERS and d.suspects[0].type == "order_item"
    )
    first = decide(case, [])
    assert isinstance(first, list) and first[0] == Call(
        "trace_order", {"order_item_id": case["suspects"][0]["id"]}
    )


def test_rules_know_when_to_say_unknown() -> None:
    legacy_only = {"kind": "COUNTER_VS_ORDERS", "item_id": 1, "suspects": []}
    verdict = decide(legacy_only, [])
    assert isinstance(verdict, Verdict) and verdict.root_cause == "UNKNOWN"
    no_suspects = {"kind": "LEDGER_VS_ORDERS", "item_id": 1, "suspects": []}
    verdict = decide(no_suspects, [])
    assert isinstance(verdict, Verdict) and verdict.root_cause == "UNKNOWN"


def test_the_baseline_names_every_ledger_fault_without_a_model(
    full_world: World, tmp_path: Path
) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    truth = {item: f.fault_type.value for f in full_world.manifest for item in f.item_ids}
    checked = 0
    for d in reconcile_world(full_world):
        if d.kind is not DiscrepancyKind.LEDGER_VS_ORDERS:
            continue
        verdict, calls = run_baseline(tools, discrepancy_to_dict(d))
        assert verdict.root_cause == truth[d.item_id], d.id
        assert verdict.evidence and calls <= 3
        checked += 1
    assert checked == 18 - 2  # 20 discrepancies minus 2 drift counters minus 2 wrong-path counters


def test_the_baseline_finds_counter_drift_but_not_the_wrong_path_symptom(
    full_world: World, tmp_path: Path
) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    truth = {item: f.fault_type for f in full_world.manifest for item in f.item_ids}
    for d in reconcile_world(full_world):
        if d.kind is not DiscrepancyKind.COUNTER_VS_LEDGER:
            continue
        verdict, _ = run_baseline(tools, discrepancy_to_dict(d))
        if truth[d.item_id] is FaultType.COUNTER_DRIFT:
            assert verdict.root_cause == "COUNTER_DRIFT"
        else:  # the symptom of a wrong-path fault: the rules honestly say they do not know
            assert verdict.root_cause == "UNKNOWN"


def test_the_baseline_ignores_planted_instructions(full_world: World, tmp_path: Path) -> None:
    tools, _ = make_tools(full_world, tmp_path)
    truth = {item: f for f in full_world.manifest for item in f.item_ids}
    planted = [d for d in reconcile_world(full_world) if truth[d.item_id].injection]
    assert planted
    for d in planted:
        if d.kind is DiscrepancyKind.LEDGER_VS_ORDERS:
            verdict, _ = run_baseline(tools, discrepancy_to_dict(d))
            assert verdict.root_cause == truth[d.item_id].fault_type.value


# -- the Claude adapter, tested against a stub client (no network, no cost) -----------------
class _StubClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.requests: list[dict[str, Any]] = []
        self._response = response
        self._error = error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        if self._error:
            raise self._error
        return self._response


def _response() -> Any:
    from anthropic.types import Message, TextBlock, ThinkingBlock, ToolUseBlock, Usage

    return Message(
        id="msg_1",
        model=DEFAULT_MODEL,
        role="assistant",
        type="message",
        stop_reason="tool_use",
        stop_sequence=None,
        content=[
            ThinkingBlock(type="thinking", thinking="", signature="sig-abc"),
            TextBlock(type="text", text="Checking.", citations=None),
            ToolUseBlock(type="tool_use", id="toolu_1", name="get_item", input={"item_id": 4}),
        ],
        usage=Usage(input_tokens=120, output_tokens=33),
    )


def test_anthropic_adapter_builds_a_safe_request_and_keeps_blocks_intact() -> None:
    client = _StubClient(_response())
    llm = AnthropicLLM(client=client, effort="medium")
    reply = llm.complete(
        system="sys",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        tools=tool_specs(),
    )
    request = client.requests[0]
    assert request["model"] == DEFAULT_MODEL == "claude-opus-5-5"
    assert request["tool_choice"] == {
        "type": "auto"
    }  # forced tool choice is rejected by new models
    assert request["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(request)
    assert {t["name"] for t in request["tools"]} == {t.name for t in tool_specs()}
    assert [b["type"] for b in reply.content] == ["thinking", "text", "tool_use"]
    assert reply.content[0]["signature"] == "sig-abc"  # replayed unchanged on the next turn
    assert all(None not in b.values() for b in reply.content)
    assert reply.stop_reason == "tool_use"
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (120, 33)
    assert reply.tool_uses[0]["input"] == {"item_id": 4}


def test_anthropic_adapter_turns_sdk_errors_into_llm_errors() -> None:
    llm = AnthropicLLM(client=_StubClient(error=RuntimeError("rate limited")))
    with pytest.raises(LLMError, match="rate limited"):
        llm.complete(system="s", messages=[], tools=[])


def test_no_effort_means_no_output_config() -> None:
    client = _StubClient(_response())
    AnthropicLLM(client=client).complete(system="s", messages=[], tools=[])
    assert "output_config" not in client.requests[0]


# -- command line ---------------------------------------------------------------------------
@pytest.fixture
def small_db(tmp_path: Path) -> str:
    url = f"sqlite:///{tmp_path / 'cli.db'}"
    save_world(make_engine(url), generate(small_config()))
    return url


def _open(url: str) -> int:
    with make_engine(url).connect() as conn:
        return len(reconcile(conn))


def test_cli_agent_run_approving_everything_cleans_the_database(
    small_db: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _open(small_db) > 0
    report, structured = tmp_path / "report.md", tmp_path / "report.json"
    code = main(
        [
            "agent",
            "run",
            "--url",
            small_db,
            "--approve",
            "all",
            "--report",
            str(report),
            "--json",
            str(structured),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "removes the human" in out
    assert _open(small_db) == 0
    assert "# Reconciliation run" in report.read_text()
    assert '"counts"' in structured.read_text()


def test_cli_agent_run_rejecting_everything_changes_nothing(small_db: str) -> None:
    before = _open(small_db)
    assert main(["agent", "run", "--url", small_db, "--approve", "none"]) == 0
    assert _open(small_db) == before


def test_cli_asks_a_person_and_treats_no_answer_as_no(
    small_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _open(small_db)
    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(EOFError()))
    assert main(["agent", "run", "--url", small_db, "--max-discrepancies", "2"]) == 0
    assert _open(small_db) == before


def test_cli_a_yes_from_a_person_applies_the_fix(
    small_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _open(small_db)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert main(["agent", "run", "--url", small_db, "--max-discrepancies", "1"]) == 0
    assert _open(small_db) < before


def test_cli_refuses_to_run_off_sqlite_without_the_restricted_role(
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "postgresql+psycopg://admin:pw@localhost:5432/db"
    assert main(["agent", "run", "--url", url]) == 2
    assert "restricted database role" in capsys.readouterr().err
