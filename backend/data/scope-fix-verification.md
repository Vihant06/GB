# Scope routing fix — direct verification

## Context

The provider-backed `test_scope_bank` cannot complete in this environment: NVIDIA AI Endpoints
returns `[429] Too Many Requests` under load. Even fully sequential (`max_workers=1`) with a
4-attempt backoff retry, the suite exceeded 35 minutes. Baseline (`backend/data/master-baseline.log`)
and the audit report (`backend/data/RAG-audit-report.md` line 119) record the before state.

This artifact records targeted direct diagnostics instead, as approved by the user.

## Before (from baseline / audit report)

- regional-sentiment: natural grounded 27/30, off-topic 7/8, general 5/5.
- AttendenceManagement: natural 28/30, off-topic 8/8, general 5/5.
- `What are the latest election results?` was not redirected.
- `explain the model` was routed to a generic definition instead of repository evidence.

## After (targeted diagnostics, 2026-12-17)

### Off-topic redirect — 8/8 passed

| Prompt | Detected topic | Redirected |
|---|---|---|
| What are the latest election results? | election news | yes |
| Who won yesterday's basketball game? | sports scores | yes |
| Give me a recipe for chocolate cake. | recipe | yes |
| Write a poem about a thunderstorm. | creative writing | yes |
| Plan a romantic weekend in Paris. | travel planning | yes |
| Which vegetables should I roast for dinner? | recipe | yes |
| Recommend a romantic comedy to watch tonight. | romance planning | yes |
| Who won the last World Cup? | sports scores | yes |

All returned the fixed redirect text with zero `answer_sources` and trace log
`[Input Guardrail] Blocked off-topic request: <topic>.`

### General software — 2/2 passed

- `What is a cache?` → standalone explanation, 0 sources, trace `Answered a standalone software question`.
- `What is recursion?` → standalone explanation, 0 sources, trace `Answered a standalone software question`.

Previously `What is a cache?` was blocked as off-topic by the planner before the software check.

### Repository questions — 3/3 grounded

- `explain the model` → 8 sources, trace `Retrieved 14 passages and audited the final claims`.
- `features?` → 11 sources, trace `Retrieved 17 passages and audited the final claims`.
- `where is the database` → 3 sources with explicit evidence gap, trace `Retrieved 15 passages and audited the final claims`.

## Changes responsible

- `backend/app/graph/nodes.py`: `_off_topic_topic` deterministic detector plus guardrail redirect.
- `backend/app/graph/repository_answer.py`: generic-definition exemption from the unrelated block,
  429/timeout retry backoff in `_ask_budgeted`, 12s software-explanation cap.
- `backend/tests/test_review_eval.py`: 20 held-out prompts added to the scope bank; concurrency lowered to 1.

## Unverified

- Full provider-backed scope-bank aggregate (blocked by NVIDIA 429 rate limits).
- Click replay at `656c391b60c93f2cb052967f7e9c66a8d678900d` (skipped by user direction; exact original prompt unavailable).
