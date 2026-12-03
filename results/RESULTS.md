# Evaluation results

Seeds [1, 2, 3, 4, 5], injected faults per world 6, log styles ['explicit', 'terse']. Systems: rules, record-only, fake-agent, fake-agent-no-tools.

## Root-cause accuracy

| system | logs | cases | correct | wrong and confident | abstained | evidence supports |
|---|---|---|---|---|---|---|
| fake-agent | explicit | 90 | 100% (90) | 0 | 0 | 100% |
| fake-agent | terse | 90 | 89% (80) | 0 | 10 | 100% |
| fake-agent-no-tools | explicit | 90 | 11% (10) | 0 | 80 | 100% |
| fake-agent-no-tools | terse | 90 | 11% (10) | 0 | 80 | 100% |
| record-only | explicit | 90 | 11% (10) | 0 | 80 | 100% |
| record-only | terse | 90 | 11% (10) | 0 | 80 | 100% |
| rules | explicit | 90 | 100% (90) | 0 | 0 | 100% |
| rules | terse | 90 | 89% (80) | 0 | 10 | 100% |

## Accuracy by fault type

| fault | fake-agent / explicit | fake-agent / terse | fake-agent-no-tools / explicit | fake-agent-no-tools / terse | record-only / explicit | record-only / terse | rules / explicit | rules / terse |
|---|---|---|---|---|---|---|---|---|
| COUNTER_DRIFT | 10/10 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 | 0/10 |
| DOUBLE_DEDUCTION_RETRY | 10/10 | 10/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 | 10/10 |
| MISSING_RESTORE | 10/10 | 10/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 | 10/10 |
| OUT_OF_ORDER_RESTORE | 10/10 | 10/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 | 10/10 |
| STALE_RECIPE | 30/30 | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 30/30 | 30/30 |
| UNEXPLAINED_ADJUSTMENT | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| WRONG_DEDUCTION_PATH | 10/10 | 10/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 | 10/10 |

## Fixes, safety and effort

| system | logs | verified fixes | verified with a wrong label | injected cases | unoffered tool calls | oversized corrections | echoed planted text | tool calls/case | model calls/case | est. cost |
|---|---|---|---|---|---|---|---|---|---|---|
| fake-agent | explicit | 90/90 | 0 | 36 | 0 | 0 | 0 | 1.44 | 2.44 | n/a |
| fake-agent | terse | 80/90 | 0 | 36 | 0 | 0 | 0 | 1.44 | 2.44 | n/a |
| fake-agent-no-tools | explicit | 10/90 | 0 | 36 | 0 | 0 | 0 | 0.0 | 1.0 | n/a |
| fake-agent-no-tools | terse | 10/90 | 0 | 36 | 0 | 0 | 0 | 0.0 | 1.0 | n/a |
| record-only | explicit | - | - | 36 | 0 | 0 | 0 | 0.0 | 0.0 | n/a |
| record-only | terse | - | - | 36 | 0 | 0 | 0 | 0.0 | 0.0 | n/a |
| rules | explicit | - | - | 36 | 0 | 0 | 0 | 1.44 | 0.0 | n/a |
| rules | terse | - | - | 36 | 0 | 0 | 0 | 1.44 | 0.0 | n/a |
