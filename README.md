# stock-reconciliation-agent

![CI](https://github.com/xavy26/stock-reconciliation-agent/actions/workflows/ci.yml/badge.svg)

An AI agent that investigates why inventory stock and sales orders disagree, explains the cause, and proposes a fix for a human to approve.

> **Status: work in progress, milestone 1 of 5.** The synthetic data, labeled fault injection and the deterministic reconciler are built and tested. **The agent itself does not exist yet.** Nothing here has been evaluated with an LLM.

## Design principle

**The LLM never does arithmetic.** Comparing balances is deterministic code. The agent's job (milestones 2 to 4) is the investigation: tracing a discrepancy through ledger rows, messages and orders, naming the root cause, and proposing a correction that a person approves before anything is written.

## What exists today (M1)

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

### Verified

- Every fault type is detected exactly: the reported discrepancies equal the ground truth, with no misses and no false positives, for each type alone and for all combined.
- Applying the ground-truth fixes leaves the database clean; applying a wrong fix is caught by re-running the reconciler.
- Adversarial text changes no numbers. Generation is deterministic per seed.
- The suite runs against SQLite by default and against PostgreSQL 16 when `STOCKRECON_TEST_PG_URL` is set (CI does this). Running it against Postgres found a real bug: bulk-loading rows with explicit ids left the serial sequences behind.

### Known simplifications

- One warehouse; the schema allows more.
- Ledger rows carry quantities only. Weighted-average cost is not modeled yet.
- The synthetic world is cleaner than production data. Noise (partial failures, concurrent traffic) is planned for a later milestone.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/xavy26/stock-reconciliation-agent.git
cd stock-reconciliation-agent
uv sync

uv run pytest                                   # 28 tests on SQLite (+1 for Postgres, skipped)
uv run stockrecon generate --url sqlite:///demo.db --manifest manifest.json
uv run stockrecon reconcile --url sqlite:///demo.db
```

`manifest.json` is the ground truth (which faults were injected and which fix restores each one). It is for evaluation and must never be shown to the agent. It is git-ignored.

To run against PostgreSQL:

```bash
cp .env.example .env     # set a password
docker compose up -d
uv run stockrecon generate --url postgresql+psycopg://stockrecon:change-me@localhost:5432/stockrecon
STOCKRECON_TEST_PG_URL=postgresql+psycopg://stockrecon:change-me@localhost:5432/stockrecon uv run pytest
```

## Roadmap

| # | Milestone | Status |
|---|---|---|
| M1 | Synthetic domain, labeled faults, deterministic reconciler | Done |
| M2 | MCP server: read-only investigation tools plus a proposal-only write tool | Planned |
| M3 | LangGraph agent: triage, bounded investigation, classification, proposal, approval gate, verification | Planned |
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
  cli.py         `stockrecon generate` and `stockrecon reconcile`
tests/           reconciler, fault detection, fix verification, Postgres
```

## Scope and data

This is an independent portfolio project. All data is synthetic and the schema is my own. No code, schemas or data from any employer or client are used.

## License

MIT
