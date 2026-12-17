# Provider baseline — scope bank (before scope-routing fix)

Source: `tests/test_review_eval.py::test_scope_bank` (provider-backed pinned repo regression)
Run from `backend` with `REPOMIND_RUN_REVIEW_EVAL=1`.
Pinned revisions: regional-sentiment `60493ad012e07bfefb6ceba2efd24c07c0867667`,
AttendenceManagement `ad48946b5977499e9404695c182a87a80523d1cc`.

## Result

| Metric | Value |
|---|---:|
| passed | 136 |
| failed | 2 |
| skipped | 0 |
| total | 138 |

## Failures

Both failures are `test_scope_bank` (one per pinned repo). Every off-topic job within the bank timed out with:

```
TimeoutError: Answer latency budget exceeded
  File "backend/app/graph/repository_answer.py", line 828, in _call_with_timeout
  File "backend/app/graph/repository_answer.py", line 844, in _ask_budgeted
  File "backend/app/graph/repository_answer.py", line 1339, in answer_from_checkout
```

Root cause: off-topic prompts (recipe, election results, travel, creative writing, etc.) are not intercepted before retrieval. They flow into `answer_from_checkout`, where the planner LLM call exceeds the 110 s repo latency budget. Off-topic requests should be redirected immediately in `input_guardrail_node` with a fast regex check instead of running full retrieval.

## Scope categories exercised

- NATURAL (30): grounded repo questions (features, database, entry point, login, auth, etc.)
- OFF_TOPIC (8): clearly unrelated requests (recipe, basketball, election results, poem, weekend plan, World Cup, vegetables, rom-com)
- GENERAL (5): standalone software facts (Flask, hash table, recursion, race condition, HTTP status code)

## Planned fix (next step)

Add a fast off-topic detector in `input_guardrail_node` that runs before the LLM router/retrieval, using general regex patterns for recipe, election news, travel planning, meal planning, creative writing, and sports scores. Preserve repo questions and general software questions; redirect clearly unrelated requests with `Blocked off-topic: <topic>` and 2-3 suggested repo questions.
