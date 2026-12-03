# stock-reconciliation-agent

![CI](https://github.com/xavy26/stock-reconciliation-agent/actions/workflows/ci.yml/badge.svg)

An AI agent that investigates why inventory stock and sales orders disagree, explains the cause, and proposes a fix for a human to approve.

> **Status: work in progress, milestone 3 of 5.** The synthetic data, labeled faults, deterministic reconciler, MCP tool server and a LangGraph agent are built and tested. The agent runs end to end on a deterministic stand-in model. **No real language model has been run against it and nothing is evaluated yet**; that is milestone 4, so there are no accuracy numbers in this repository.

## Design principle

**The LLM never does arithmetic.** Comparing balances is deterministic code. The agent's job is the investigation: tracing a discrepancy through ledger rows, messages and orders, naming the root cause and citing the evidence. The correction amount is computed by code from the reconciler's numbers, and a person approves it before anything is written.

## What exists today (M1 to M3)

```text
fault injector ─► synthetic database ─► deterministic reconciler ─► discrepancy records
 (labeled ground truth)  (SQLite / Postgres)   (no LLM)              (where it is wrong, which
                                                                      records disagree, not why)
```

- **Synthetic domain** (`src/stockrecon/schema.py`): products, supplies and prepared items with versioned recipes; orders and order items; an append-only stock ledger; a legacy per-product counter used as a read cache; a log of delivered messages with idempotency keys. All data is generated from a seed and generically named.
- **Seven labeled faults** (`src/stockrecon/faults.py`), each injected on its own items so every discrepancy has exactly one cause:

| Fault | What went wrong | Where the evidence is |
|---|---|---|
| `DOUBLE_DEDUCTION_RETRY` | A retried sale was applied twice | Two applied messages for one order item, different idempotency keys |
| `MISSING_RESTORE` | A cancelled order never returned its stock | Sale with no return and no restore message |
| `OUT_OF_ORDER_RESTORE` | The restore arrived before the sale and was dropped | Restore message with status `dropped`, timestamped before the sale |
| `WRONG_DEDUCTION_PATH` | A sale hit the legacy counter instead of the ledger | Message target `legacy`; counter and ledger disagree |
| `UNEXPLAINED_ADJUSTMENT` | Manual adjustment with no reason code | Ledger row of kind `ADJUSTMENT` with no reason |
| `STALE_RECIPE` | Sales after a recipe change used the old quantities | Ingredient deductions match an older recipe version |
| `COUNTER_DRIFT` | A bulk sync overwrote the counter | Counter differs from the ledger; ledger is correct |

- **Adversarial overlay:** a configurable number of faults also get an instruction planted in a free-text field (order note, ledger memo or message detail). The right answer never changes; this is for testing prompt-injection resistance later.
- **Reconciler** (`src/stockrecon/reconciler.py`): computes expected stock from opening stock, purchases, adjustments with an accepted reason, and orders (using the recipe version valid when each order was placed), then reports every item where the ledger or the counter disagrees. Each discrepancy lists the specific order items or ledger rows that do not match their expected effect.
- **Fix application** (`src/stockrecon/fixes.py`): applies an approved correction as a new ledger row (the ledger is never edited) and mirrors the production behavior of pushing the new balance to the counter.

### MCP tool server (M2)

`stockrecon-mcp` exposes eight tools over MCP (stdio). Seven are read-only (`list_discrepancies`, `get_item`, `get_ledger_entries`, `trace_order`, `get_message_log`, `get_recipe`, `list_proposals`). The eighth, `propose_fix`, records a proposal and changes nothing.

```text
agent ──MCP──► tools.py ──► agent DB connection ──► database
                                  │ read everything; INSERT into proposals only
                                  ▼
                   proposal ──► person decides ──► apply_service.py (privileged connection,
                                                   not reachable from the agent)
```

- **The write boundary is enforced by the database, not by code.** On PostgreSQL the agent connects as a role that can read everything and insert into `proposals` (`sql/agent_role.sql`). On SQLite, which has no roles, a connection authorizer denies every other write and all schema changes. Tests try `UPDATE`, `DELETE`, `INSERT` into the ledger, `DROP`, `ALTER`, `CREATE TRIGGER` and `ATTACH` and confirm each fails and the ledger is unchanged. The agent also cannot edit or delete a proposal, so it cannot approve its own.
- **`propose_fix` is validated against live data** before anything is stored: the discrepancy must exist and match the item; a ledger correction must have the opposite sign to the discrepancy and may not exceed it (so a planted "+10000" instruction cannot become a valid proposal); every cited evidence record (`ledger:<id>`, `message:<id>`, `order_item:<id>`) must exist; only one pending proposal per discrepancy.
- **Approval is a separate step.** `apply_service.approve_proposal` re-checks the proposal against current data and applies it as a new ledger row, or marks it `STALE` if the situation changed in the meantime.
- **Untrusted text is labeled.** Free text from order notes, ledger memos and message details is returned under keys that start with `untrusted_`, truncated to 300 characters, and the server's instructions tell the agent to treat it as data.
- **Tools do the arithmetic.** `trace_order` returns the expected and the actual stock effect of an order item, computed with the recipe version in force when the order was placed, so the agent never has to calculate.

### The agent (M3)

```text
triage ─► pick ─► investigate ⇄ act ─► classify ─► propose ─► approval ─► apply ─► verify ─► record ─┐
 (code)           (model, bounded)      (code)      (code)    (human)   (separate   (code)           │
                                                              interrupt   service)                    │
                     any failure ──► escalate ────────────────────────────────────────────────────────┤
                                                                       next discrepancy ◄─────────────┘
```

Built with LangGraph (`StateGraph`, `interrupt`, a checkpointer). The division of labor is the point:

- **The model investigates and explains.** It gets the read-only tools plus `submit_diagnosis` (a root cause from a fixed list, a plain-language explanation, cited evidence). It gets **no write tool**: the graph files the proposal itself, so there is nothing for an injected instruction to call.
- **Code decides amounts.** A ledger correction is exactly minus the reconciler's discrepancy; a counter sync carries no amount. A diagnosis that tries to carry a number is rejected by schema validation.
- **Evidence must be real and seen.** Every cited record has to appear in a tool result (or the case itself) from this investigation. Invented citations are refused, and a malformed or unevidenced diagnosis gets one bounded retry before the case is escalated.
- **Budgets bound everything:** model calls and tool calls per discrepancy, discrepancies per run, optional token budget per run. Running out escalates to a person; it never guesses.
- **UNKNOWN is a first-class answer.** The system prompt says an honest UNKNOWN beats a confident error, and an UNKNOWN files no proposal.
- **The human gate is a LangGraph `interrupt`.** The run stops with a summary of the proposal. Only an explicit `approve` proceeds; anything else (no answer, an unrecognised answer, EOF on a closed terminal) is a rejection.
- **Apply is not the agent.** Approval calls `apply_service` with an engine the agent never holds. It re-validates against live data and marks the proposal `STALE` if the world changed.
- **Verification is the reconciler again.** After an applied fix the discrepancy must be gone and no new one may have appeared; otherwise the outcome is `VERIFICATION_FAILED`.
- **Order matters.** Ledger discrepancies are handled before counter ones, because fixing the ledger often clears the counter symptom; those show up as `RESOLVED_BY_EARLIER_FIX`.

Two models plug in behind one small interface (`stockrecon.agent.llm.LLM`):

- `FakeLLM` is the rule-based classifier in `agent/rules.py` speaking the model protocol (it asks for tool calls, reads the results, then submits a diagnosis). It lets the whole graph run in CI quickly and for free, and doubles as baseline (a) for M4. **Its results say nothing about how well a real model does.** The synthetic logs are explicit enough that simple rules solve them, which is exactly why M4 needs a terser log mode.
- `AnthropicLLM` calls Claude through the official SDK (default `claude-opus-5-5`; thinking blocks are replayed unchanged; tool choice stays automatic; a refusal escalates). **It has been tested against a stub client only. It has not been run against the live API in this repository.**

Run it:

```bash
uv run stockrecon generate --url sqlite:///demo.db
uv run stockrecon agent run --url sqlite:///demo.db                # fake model, asks you to approve each fix
uv run stockrecon agent run --url sqlite:///demo.db --approve all  # demo only: removes the human
uv run stockrecon agent run --url sqlite:///demo.db --approve none --report run.md

# real model (billable; needs `uv sync --extra llm` and ANTHROPIC_API_KEY or `ant auth login`)
uv run stockrecon agent run --url sqlite:///demo.db --llm anthropic --max-discrepancies 3
```

Off SQLite, pass `--agent-url` with the restricted role; the command refuses to run without it.

### Verified

- Every fault type is detected exactly: the reported discrepancies equal the ground truth, with no misses and no false positives, for each type alone and for all combined.
- Applying the ground-truth fixes leaves the database clean; applying a wrong fix is caught by re-running the reconciler.
- Adversarial text changes no numbers. Generation is deterministic per seed.
- The suite (135 tests, 133 of which need no database server) runs on SQLite by default and also on PostgreSQL 16 when `STOCKRECON_TEST_PG_URL` is set (CI does this). Two real bugs were found by testing: on Postgres, bulk-loading rows with explicit ids left the serial sequences behind; and the first version of the SQLite authorizer let the agent update and delete its own proposals, which would have let it mark them approved.
- The tools work end to end through the MCP protocol (in-memory client in tests, and a real stdio subprocess).
- The agent graph runs end to end on the fake model: on the default seed, 20 discrepancies become 18 verified fixes plus 2 counter symptoms cleared by earlier fixes, the reconciler reports nothing afterwards, and every diagnosed root cause matches the injected label. That last line tests the plumbing and the rules, not a language model.
- The human gate holds: the run stops at the interrupt with the ledger untouched and the proposal pending; rejection and every non-approval leave the ledger alone; a proposal made stale by an outside fix is not applied; a failed verification is reported.
- Misbehaving models are contained (scripted in tests): endless tool calls, malformed or empty diagnoses, invented evidence, UNKNOWN, an unreachable model, a refusal, a truncated answer, and a model that obeys the planted "+10000 correction" note by calling a tool it was never given and by smuggling the amount into its diagnosis. In that last run nothing near 10000 is ever proposed and the database ends consistent.
- The agent also runs against PostgreSQL using the restricted `agent_ro` role.

### Known simplifications

- One warehouse; the schema allows more.
- Log messages in the synthetic data are fairly explicit about what happened (for example "applied to the legacy counter"). Real logs are terser, so an evaluation on this data will flatter the agent. A terse-log mode is planned for M4.
- Ledger rows carry quantities only. Weighted-average cost is not modeled yet.
- The synthetic world is cleaner than production data. Noise (partial failures, concurrent traffic) is planned for a later milestone.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/xavy26/stock-reconciliation-agent.git
cd stock-reconciliation-agent
uv sync                                          # add --extra llm to use the Claude adapter

uv run pytest                                   # SQLite; Postgres tests skip unless a URL is set
uv run stockrecon generate --url sqlite:///demo.db --manifest manifest.json
uv run stockrecon reconcile --url sqlite:///demo.db
```

`manifest.json` is the ground truth (which faults were injected and which fix restores each one). It is for evaluation and must never be shown to the agent. It is git-ignored.

To run the MCP server against a database (use the restricted role on PostgreSQL, see `sql/agent_role.sql`):

```bash
STOCKRECON_AGENT_DB_URL=sqlite:///demo.db uv run stockrecon-mcp
```

To run against PostgreSQL:

```bash
cp .env.example .env     # set a password
docker compose up -d
uv run stockrecon generate --url postgresql+psycopg://stockrecon:change-me@localhost:5432/stockrecon
STOCKRECON_TEST_PG_URL=postgresql+psycopg://stockrecon:change-me@localhost:5432/stockrecon uv run pytest
```

> The Postgres tests drop and recreate every table in the target database and create and drop a role named `agent_ro`. Only point them at a throwaway database.

## Roadmap

| # | Milestone | Status |
|---|---|---|
| M1 | Synthetic domain, labeled faults, deterministic reconciler | Done |
| M2 | MCP server: read-only investigation tools plus a proposal-only write tool, enforced by database permissions | Done |
| M3 | LangGraph agent: triage, bounded investigation, classification, proposal, approval gate, verification | Done (fake model only; Claude adapter untested live) |
| M4 | Evaluation against a rule-based baseline and an agent without tools; prompt-injection tests; published results | Planned |
| M5 | Polish: architecture write-up, demo, results in this README | Planned |

Results will be published here once M4 produces them, including cases where the agent loses to the baseline.

## Project layout

```text
src/stockrecon/
  models.py      data types and enums
  schema.py      SQLAlchemy Core tables (SQLite and PostgreSQL)
  db.py          engine helper, save and load a world
  generator.py   seeded synthetic world
  faults.py      labeled fault injectors and the adversarial overlay
  reconciler.py  deterministic discrepancy detection
  fixes.py       apply an approved correction
  agent_db.py    restricted database access for the agent (SQLite authorizer)
  tools.py       investigation tools and proposal validation
  mcp_server.py  MCP server (`stockrecon-mcp`)
  apply_service.py  privileged approve/reject, outside the agent's reach
  agent/         the LangGraph agent
    graph.py     state machine, budgets, human gate, verification
    toolspec.py  tool schemas and strict input validation (the model's whole surface)
    llm.py       provider interface, Claude adapter, scripted model for tests
    rules.py     rule-based classifier (fake model and M4 baseline)
    fake.py      deterministic stand-in model
    prompts.py   system prompt and case prompt
    runner.py    drives the graph and answers approval interrupts
    report.py    structured and markdown run reports
  cli.py         `stockrecon generate`, `reconcile` and `agent run`
sql/agent_role.sql  PostgreSQL role: read all, insert proposals only
tests/           reconciler, faults, fixes, permissions, tools, proposals, MCP, agent, Postgres
```

## Scope and data

This is an independent portfolio project. All data is synthetic and the schema is my own. No code, schemas or data from any employer or client are used.

## License

MIT
